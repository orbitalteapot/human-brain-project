"""Tools: what the being can do besides perceive and answer.

The end of this project is someone to talk to that can act — run things, write its own
tools, and ask a stronger model when it does not know. This is the registry those go
through, and the boundary is drawn here rather than at each call site.

**Every tool is declared, not discovered.** A tool is a Python callable with a schema,
registered by name. Nothing is reachable because it happens to be importable, so the
set of things the being can do is a list you can read, and adding to it is a deliberate
act rather than an emergent one.

**Self-written tools are quarantined until approved.** The being can author a tool —
that is the point — but an authored tool lands in ``pending`` and does not execute until
a human approves it. This is not ceremony: a model writing code that runs unreviewed on
the machine holding thirty years of someone's life is the one failure here that cannot
be undone. Approval is a function call, so it can be automated by someone who
understands what they are automating; the default is that it is not.

**Code the being wrote never runs in this process.** An approved tool runs in a fresh
interpreter started for each call — ``python -I``, so no site customisation, no import
paths from the environment, and nothing in its directory can shadow the standard
library — which receives the source and the arguments as JSON on stdin and hands back a
JSON result. Approval works the same way: finding the entry point means executing the
module's top level, and that happens in a child too, so even code outside any function
never touches the brain's memory. Arguments and return values therefore have to be
JSON: tuples arrive as lists and dictionary keys as strings, and a value that cannot be
encoded comes back as its ``repr`` with a note saying so.

**Execution is bounded**, and it is worth being exact about how far:

* A **timeout.** The child leads its own process group, and when time is up the whole
  group is killed — the tool and anything it started that stayed in the group. The
  conversation continues with a result that says it timed out. Whatever it printed
  before that is kept, because that is usually how you find out where it got stuck.
* A **working directory** of its own, ``workspace/sandbox/<tool>/``, which is also its
  HOME and holds its TMPDIR. Relative paths land there, so an ordinary tool's files end
  up somewhere you can find and delete, not in the repository.
* **Resource limits** (enforced on Linux, best effort elsewhere): address space, CPU
  seconds about equal to the timeout, the size of any one file it writes, and no core
  dumps. A runaway allocation raises ``MemoryError`` inside the tool instead of pushing
  the machine into swap; a file written past the limit fails with "File too large".
* **No network unless a person grants it** when approving the tool
  (``approve(name, needs_network=True)``), never on the being's say-so. Otherwise
  proxy variables are dropped and ``no_proxy=*`` is set, which stops every client that
  honours them; and where the kernel allows it (running as root, or unprivileged user
  namespaces enabled) the child is also moved into an empty network namespace, which
  stops everything else: it has no interface but a loopback that is down, so not even
  localhost answers. Whether that happened is recorded in
  ``ToolBox.sandbox["network_isolated"]``. A granted tool gets this process's proxy
  settings and certificate bundle, and nothing more of its environment.
* A **minimal environment**: PATH, HOME, TMPDIR, a few thread-count settings, and
  nothing else, so tokens and keys kept in environment variables are not handed to code
  the being wrote.

None of that is a security boundary against code written to get out. The child runs as
the same user with the same filesystem permissions: an absolute path reaches anything
this user can read or write — including SSH keys and the brain's checkpoints — a process
that calls ``setsid()`` leaves the group the timeout kills, nothing limits how many
processes it forks or how much disk it fills across many files, and as root it can raise
its own limits and rejoin the host's network. What these measures stop are the mistakes
a model makes when it writes code: the infinite loop, the runaway allocation, the file
dropped into the working tree, the call to an API nobody approved. The human approval
step is what stands between the being and the rest, and beyond that, run the whole thing
as a user that owns nothing you would miss, or inside a container or VM.

**Built-in tools run in this process**, because they are closures over the live
session — ``recall`` searches the episodic store that is in memory right now, and a
child process would not have it. They are code shipped with the project rather than
code the being wrote, and they still respect the timeout: each call runs in a worker
thread and the conversation stops waiting when time is up. Python cannot kill a thread,
so a built-in that never returns keeps running in the background; the result says so,
and further calls to that tool are refused until the stuck one finishes, rather than
piling up threads behind it.
"""

from __future__ import annotations

import contextvars
import hashlib
import io
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

#: The most text kept from what a sandboxed tool printed, per stream, and from its
#: encoded return value. The being reads a couple of thousand characters of a result at
#: most; this only has to stop a tool that prints forever from filling the brain's memory.
OUTPUT_LIMIT = 1_000_000

#: How many results of its calls a toolbox keeps (``ToolBox.history``), the newest: what it
#: called lately, for a person to look at. Every one its life made, each with up to two
#: streams of ``OUTPUT_LIMIT``, was kept for as long as the process lived.
HISTORY = 256

#: Where approvals are kept between sessions: name -> hash of the exact source a person
#: approved, with its description, parameters and network grant. Written only from
#: ``approve()``; never inferred from anything the being wrote.
MANIFEST = "approved.json"

#: Variables a tool granted ``needs_network`` gets from this process: how to reach the
#: network here, and which certificate authorities to trust on the way.
_NETWORK_VARIABLES = (
    "HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy",
    "NO_PROXY", "no_proxy", "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
)


@dataclass
class ToolResult:
    """What came back. Never raises into the conversation."""

    name: str
    ok: bool
    value: Any = None
    output: str = ""
    error: str = ""
    seconds: float = 0.0
    timed_out: bool = False         # stopped by the timeout rather than failing by itself
    note: str = ""                  # something about the value the being should know

    def render(self, limit: int = 2_000) -> str:
        """How the result is written back into the being's context."""
        if not self.ok:
            return f"[{self.name} failed] {self.error[:limit]}"
        body = self.output.strip() or (
            json.dumps(self.value, default=str) if self.value is not None else "done"
        )
        if self.note:                   # kept whole: it says how to read what precedes it
            note = f"\n({self.note})"
            return f"[{self.name}] {body[:max(limit - len(note), 0)]}{note}"
        return f"[{self.name}] {body[:limit]}"


@dataclass
class Tool:
    """One thing the being can do."""

    name: str
    description: str
    run: Callable[..., Any]
    parameters: Dict[str, str] = field(default_factory=dict)
    needs_network: bool = False     # authored: granted at approval; built-in: a label
    authored: bool = False          # written by the being rather than shipped
    approved: bool = True
    source: str = ""                # the code, for an authored tool
    contained: bool = False         # runs inside containment.py's namespaces, always
    approved_by: str = "owner"      # "owner", or "self" for a tool it approved itself

    def signature(self) -> str:
        """How the tool is shown to the being: ``name(arg: type, ...) — description``."""
        arguments = ", ".join(f"{k}: {v}" for k, v in self.parameters.items())
        return f"{self.name}({arguments}) — {self.description}"


class ToolBox:
    """The declared set of things the being can do."""

    def __init__(
        self,
        workspace: Optional[Path] = None,
        timeout: float = 20.0,
        memory_bytes: Optional[int] = 2 * 1024 ** 3,
        file_bytes: Optional[int] = 128 * 1024 ** 2,
    ):
        self.tools: Dict[str, Tool] = {}
        self.pending: Dict[str, Tool] = {}
        self.workspace = Path(workspace) if workspace else Path("workspace")
        self.timeout = timeout
        self.memory_bytes = memory_bytes        # address space of an authored tool's child
        self.file_bytes = file_bytes            # largest single file it may write
        self.history: List[ToolResult] = []      # the newest ``HISTORY`` results
        # What the last sandboxed run actually got, so nobody has to take the docstring's
        # word for it: whether the network namespace was entered, and which limits the
        # platform refused.
        self.sandbox: Dict[str, Any] = {}
        self._stuck: Dict[str, threading.Thread] = {}
        self._approved_here: set = set()        # names that went through approve()
        self.refused: Dict[str, str] = {}        # why restore() passed a tool over
        # The owner's choice: may the being approve its own helpers? Only ever takes
        # effect where containment holds, and such tools always run contained.
        self.self_approval = False
        self.hidden: List[Path] = []             # paths a contained tool must never see

    # ------------------------------------------------------------- registry
    def register(self, tool: Tool) -> None:
        """Add ``tool`` to the box. Raises ValueError if one with its name is already there."""
        if tool.name in self.tools:
            raise ValueError(f"a tool named {tool.name!r} is already registered")
        self.tools[tool.name] = tool

    def add(
        self,
        name: str,
        description: str,
        run: Callable[..., Any],
        /,
        needs_network: bool = False,
        **parameters: str,
    ) -> Tool:
        """Make a tool from a function and register it; ``parameters`` are its arguments' names
        and types. Returns it."""
        tool = Tool(name=name, description=description, run=run,
                    parameters=parameters, needs_network=needs_network)
        self.register(tool)
        return tool

    def remove(self, name: str) -> Optional[Tool]:
        """Take a shipped tool out of the set (one that is only there some of the time,
        like its computer's look-ups while it sits at the desk). Returns it, or None."""
        tool = self.tools.get(name)
        if tool is None or tool.authored:
            return None
        return self.tools.pop(name)

    def catalogue(self) -> str:
        """What the being is told it can do."""
        lines = [t.signature() for t in sorted(self.tools.values(), key=lambda t: t.name)]
        if self.pending:
            lines.append(
                f"({len(self.pending)} tool(s) you wrote are waiting for approval: "
                + ", ".join(sorted(self.pending)) + ")"
            )
        return "\n".join(lines) if lines else "No tools are available."

    def __contains__(self, name: str) -> bool:
        return name in self.tools

    def __len__(self) -> int:
        return len(self.tools)

    # ------------------------------------------------------------ execution
    def call(self, name: str, /, **arguments) -> ToolResult:
        """Run one tool. Failure is a result, not an exception.

        A tool that raises must not end a conversation — the being needs to read what
        went wrong and try something else, which is the whole value of having tools at
        all. The same holds for a tool that never returns: the timeout turns it into a
        result too. ``name`` is positional-only because the arguments come from what
        the being wrote, and one of them may well be called ``name``.
        """
        if not isinstance(name, str):
            return ToolResult(name=repr(name), ok=False,
                              error=f"a tool name must be a string, not {type(name).__name__}")
        if name in self.pending:
            return ToolResult(
                name=name, ok=False,
                error=f"{name!r} is a tool you wrote and it has not been approved yet. "
                      f"A human must approve it before it can run.",
            )
        tool = self.tools.get(name)
        if tool is None:
            close = ", ".join(sorted(self.tools)[:8])
            return ToolResult(name=name, ok=False,
                              error=f"no such tool. Available: {close}")
        if not tool.approved:
            return ToolResult(name=name, ok=False, error=f"{name!r} is not approved.")

        unknown = set(arguments) - set(tool.parameters)
        if unknown and tool.parameters:
            return ToolResult(
                name=name, ok=False,
                error=f"unexpected argument(s) {sorted(unknown)}; expected "
                      f"{sorted(tool.parameters)}",
            )

        if tool.authored:
            result = self._call_sandboxed(tool, arguments)
        else:
            result = self._call_in_process(tool, arguments)
        self.history.append(result)
        del self.history[:-HISTORY]
        return result

    def _call_in_process(self, tool: Tool, arguments: Dict[str, Any]) -> ToolResult:
        """A shipped tool, in a worker thread so the conversation can stop waiting.

        The capture of printed output is installed by the waiting thread and removed
        when it stops waiting, never by the worker: a worker that hangs inside a
        ``redirect_stdout`` would otherwise keep every later ``print`` in the program
        pointed at a buffer nobody reads. The cost is that output from other threads
        during the call is captured with it, and output from an abandoned worker goes
        to the console.
        """
        stuck = self._stuck.get(tool.name)
        if stuck is not None:
            if stuck.is_alive():
                return ToolResult(
                    name=tool.name, ok=False,
                    error=f"an earlier call to {tool.name!r} timed out and is still "
                          f"running; it cannot be stopped, so it is not being started "
                          f"again until that one finishes.",
                )
            del self._stuck[tool.name]

        outcome: Dict[str, Any] = {}

        def work() -> None:
            try:
                outcome["value"] = tool.run(**arguments)
            # BaseException: a tool's SystemExit must not end the conversation either.
            except BaseException as error:  # noqa: BLE001
                outcome["error"] = error

        context = contextvars.copy_context()
        worker = threading.Thread(target=context.run, args=(work,),
                                  name=f"tool:{tool.name}", daemon=True)
        stdout, stderr = io.StringIO(), io.StringIO()
        started = time.monotonic()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            worker.start()
            worker.join(self.timeout)
        seconds = time.monotonic() - started
        output = stdout.getvalue() + stderr.getvalue()

        if worker.is_alive():
            self._stuck[tool.name] = worker
            return ToolResult(
                name=tool.name, ok=False, output=output, seconds=seconds, timed_out=True,
                error=f"timed out after {self.timeout:g}s. It runs inside the brain and a "
                      f"thread cannot be killed, so it is still going in the background; "
                      f"whatever it returns will be ignored.",
            )
        if "error" in outcome:
            return ToolResult(name=tool.name, ok=False, output=output, seconds=seconds,
                              error=_describe(outcome["error"]))
        return ToolResult(name=tool.name, ok=True, value=outcome.get("value"),
                          output=output, seconds=seconds)

    def _call_sandboxed(self, tool: Tool, arguments: Dict[str, Any]) -> ToolResult:
        """A tool the being wrote, in a child process in its own directory."""
        try:
            json.dumps(arguments)
        except (TypeError, ValueError) as error:
            return ToolResult(
                name=tool.name, ok=False,
                error=f"a tool you wrote runs in its own process and can only be given "
                      f"JSON (strings, numbers, booleans, None, lists, dicts): {error}",
            )
        try:
            report = self._run_child(tool, arguments, self.sandbox_directory(tool.name),
                                     check=False)
        except OSError as error:                 # the sandbox, not the tool, failed
            return ToolResult(name=tool.name, ok=False,
                              error=f"the tool's sandbox could not be set up: {error}")
        return ToolResult(
            name=tool.name, ok=bool(report["ok"]), value=report["value"],
            output=report["output"], error=report["error"], seconds=report["seconds"],
            timed_out=report["timed_out"], note=report["note"],
        )

    def sandbox_directory(self, name: str) -> Path:
        """Where an authored tool runs: its cwd and HOME, created on first use."""
        directory = (self.workspace / "sandbox" / name).resolve()
        (directory / ".tmp").mkdir(parents=True, exist_ok=True)
        return directory

    # -------------------------------------------------- tools it writes itself
    def propose(self, name: str, description: str, source: str, /,
                **parameters: str) -> Tool:
        """Accept a tool the being wrote. It does not run until approved.

        The source is compiled now so a syntax error is reported while the being is
        still in the conversation that produced it, rather than hours later when
        something tries to call it. Compiling executes nothing. Everything here comes
        from what the being wrote, so anything malformed is a ``ValueError`` — which
        the Mind reports back to it — never a ``TypeError`` that ends the turn; and the
        leading parameters are positional-only so a tool parameter called ``source``
        or ``name`` is just a parameter.
        """
        for label, value in (("name", name), ("description", description),
                             ("source", source)):
            if not isinstance(value, str):
                raise ValueError(f"the tool's {label} must be text, not "
                                 f"{type(value).__name__}")
        if not all(isinstance(k, str) and k.isidentifier() for k in parameters):
            raise ValueError(f"parameter names must be identifiers: {sorted(map(str, parameters))}")
        parameters = {k: str(v) for k, v in parameters.items()}
        if name in self.tools:
            raise ValueError(f"a tool named {name!r} already exists")
        if not name.isidentifier():
            raise ValueError(f"{name!r} is not a usable tool name")
        try:
            compile(source, f"<tool {name}>", "exec")
        except (SyntaxError, ValueError) as error:
            raise ValueError(f"the tool does not compile: {error}") from error

        tool = Tool(name=name, description=description, run=_unbuilt(name),
                    parameters=parameters, authored=True, approved=False, source=source)
        self.pending[name] = tool
        return tool

    def approve(self, name: str, *, needs_network: bool = False) -> Tool:
        """A human says yes. Only now is the code bound to anything callable.

        Deliberately a separate step from ``propose``, and deliberately not callable by
        the being: the being can write code, and a person decides whether it runs — and,
        with ``needs_network``, whether it may reach the network. That is granted here
        rather than declared in ``propose`` because ``propose`` takes its arguments from
        what the being wrote, and a grant it could write for itself would not be one.

        Finding the entry point means running the module's top level, so that happens
        in a sandboxed child, in a throwaway directory, under the same limits as a call.
        A tool that does not load stays pending, with the reason, so it can be fixed.
        """
        tool = self.pending.pop(name, None)
        if tool is None:
            raise KeyError(f"no pending tool named {name!r}")
        tool.needs_network = bool(needs_network)
        try:
            scratch = Path(tempfile.mkdtemp(prefix=f"tool-check-{name}-"))
        except OSError as error:
            self.pending[name] = tool
            raise ValueError(f"the tool could not be checked: {error}") from error
        try:
            (scratch / ".tmp").mkdir()
            report = self._run_child(tool, {}, scratch, check=True)
        except OSError as error:                 # raised as what callers already catch
            self.pending[name] = tool
            raise ValueError(f"the tool could not be checked: {error}") from error
        except BaseException:
            self.pending[name] = tool
            raise
        finally:
            shutil.rmtree(scratch, ignore_errors=True)

        if not report["ok"]:
            self.pending[name] = tool
            if report["missing_entry"]:
                raise ValueError(
                    f"the tool defines no callable named {name!r} or 'run'; it defines "
                    f"{report['defined']}"
                )
            if report["timed_out"]:
                raise ValueError(
                    f"loading the tool took longer than {self.timeout:g}s. Its top level "
                    f"runs on every call, so it should only define things."
                )
            raise ValueError(f"the tool failed while loading: {report['error']}")

        tool.run = _sandboxed_entry(self, tool)
        tool.approved = True
        self.tools[name] = tool
        self._approved_here.add(name)
        return tool

    def self_approve(self, name: str) -> Tool:
        """The being approves a helper it wrote — only where the owner allowed it and
        containment holds, and never with the network.

        The tool is checked and then always run inside ``containment.py``: your files
        hidden, nothing writable but its own directory, no network, its own process
        tree. That is what makes it safe to skip the person: a helper approved this way
        can compute and write its own files, and nothing else.
        """
        from ..guard import containment

        if not self.self_approval:
            raise PermissionError("the owner has not allowed it to approve its own tools")
        held, why = containment.available()
        if not held:
            raise PermissionError(f"containment does not hold on this machine ({why})")
        tool = self.pending.get(name)
        if tool is None:
            raise KeyError(f"no pending tool named {name!r}")
        tool.contained = True
        approved = self.approve(name, needs_network=False)
        approved.approved_by = "self"
        return approved

    def reject(self, name: str) -> None:
        """Turn down a pending tool (nothing if there is none by that name)."""
        self.pending.pop(name, None)

    def save_authored(self, directory: Optional[Path] = None) -> List[Path]:
        """Write authored tools to disk so they survive the session, source included.

        Whether a tool is approved is not something the files say: it is the manifest,
        ``approved.json``, which records the hash of the exact source a person approved
        and is written only from tools that went through ``approve()``. The header on
        each file is for a person reading it; ``restore`` ignores it. That separation is
        the point — the old loader trusted the words "Approved: True" anywhere in a
        file, and the being writes the description and the source, so it could approve
        itself at the next start. Tools still waiting go in ``directory/pending`` for
        review and are never restored as approved. Descriptions are escaped so one
        cannot close the header's docstring and put code above the reviewed source.

        Each file is written whole beside its place and then put there, the manifest last:
        a save cut short (a full disk, a crash) leaves the files and the approvals of the save
        before, never half a manifest, which reads as none and lost every approval for good.

        Returns the tool files written, approved first.
        """
        directory = Path(directory or (self.workspace / "tools"))
        directory.mkdir(parents=True, exist_ok=True)
        manifest = _read_manifest(directory / MANIFEST)
        written: List[Path] = []
        for tool in list(self.tools.values()) + list(self.pending.values()):
            if not tool.authored:
                continue
            waiting = directory / "pending" / f"{tool.name}.py"
            approved = tool.approved and tool.name in self._approved_here
            if approved:
                path = directory / f"{tool.name}.py"
                waiting.unlink(missing_ok=True)
                manifest[tool.name] = {
                    "sha256": _digest(tool.source), "description": tool.description,
                    "parameters": dict(tool.parameters),
                    "needs_network": bool(tool.needs_network),
                    "contained": bool(tool.contained), "approved_by": tool.approved_by,
                }
            else:
                path = waiting
                path.parent.mkdir(parents=True, exist_ok=True)
            header = _header(tool.description, approved, tool.needs_network)
            _replace(path, (header + tool.source).encode("utf-8"))
            written.append(path)
        if manifest:
            _replace(directory / MANIFEST, json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8"))
        return written

    def restore(self, directory: Optional[Path] = None) -> List[str]:
        """Re-approve the tools a person approved in an earlier session, and nothing else.

        Only manifest entries count, and only when the file still holds exactly the
        source whose hash was recorded: a file edited since — by hand, or by a tool
        writing through an absolute path — is refused, as is anything in ``pending``.
        Each is approved again through ``approve()``, so its top level is checked in a
        child as before. Returns the names restored; reasons for the rest are kept in
        ``self.refused``.
        """
        directory = Path(directory or (self.workspace / "tools"))
        self.refused = {}
        restored: List[str] = []
        for name, entry in sorted(_read_manifest(directory / MANIFEST).items()):
            proposed = False
            try:
                if not name.isidentifier() or name in self.tools or name in self.pending:
                    self.refused[name] = "the name is unusable or already taken"
                    continue
                description = str(entry["description"])
                parameters = {str(k): str(v)
                              for k, v in dict(entry.get("parameters") or {}).items()}
                network = bool(entry.get("needs_network"))
                text = (directory / f"{name}.py").read_bytes().decode("utf-8")
                header = _header(description, True, network)
                source = text[len(header):] if text.startswith(header) else None
                if source is None or _digest(source) != entry["sha256"]:
                    self.refused[name] = "the file is not the source that was approved"
                    continue
                self.propose(name, description, source, **parameters)
                proposed = True
                if entry.get("contained"):
                    # A tool it approved itself comes back only as it was approved:
                    # contained, and only where containment still holds.
                    from ..guard import containment

                    held, why = containment.available()
                    if not held:
                        raise ValueError(f"it was approved to run contained, and containment "
                                         f"does not hold here ({why})")
                    self.pending[name].contained = True
                    self.approve(name, needs_network=False)
                    self.tools[name].approved_by = str(entry.get("approved_by", "self"))
                else:
                    self.approve(name, needs_network=network)
                restored.append(name)
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
                if proposed:
                    self.pending.pop(name, None)
                self.refused[name] = f"{type(error).__name__}: {error}"
        return restored

    # ------------------------------------------------------------ the child
    def _limits(self) -> Dict[str, int]:
        """Resource limits by ``resource`` constant name; the child applies them.

        CPU time is the timeout plus a second: a tool on one core meets the wall clock
        first, and one that spreads across every core is stopped by CPU time instead,
        before it has had the machine for the whole timeout.
        """
        limits = {
            "RLIMIT_CPU": int(math.ceil(self.timeout)) + 1,
            "RLIMIT_CORE": 0,
        }
        if self.memory_bytes:
            limits["RLIMIT_AS"] = int(self.memory_bytes)
        if self.file_bytes:
            limits["RLIMIT_FSIZE"] = int(self.file_bytes)
        return limits

    def _environment(self, tool: Tool, home: Path) -> Dict[str, str]:
        """Built from nothing rather than filtered, so a new secret is not inherited."""
        environment = {
            "PATH": os.environ.get("PATH", os.defpath),
            "HOME": str(home),
            "TMPDIR": str(home / ".tmp"),
            # Numerical libraries start a thread per core and reserve memory for each;
            # under an address-space limit that alone can make an import fail.
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "MALLOC_ARENA_MAX": "2",
        }
        if os.name == "nt":                      # the interpreter cannot start without it
            environment["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", "")
        if tool.needs_network:
            environment.update(
                {k: os.environ[k] for k in _NETWORK_VARIABLES if k in os.environ}
            )
        else:
            environment["no_proxy"] = environment["NO_PROXY"] = "*"
        return environment

    def _run_child(self, tool: Tool, arguments: Dict[str, Any], directory: Path,
                   check: bool) -> Dict[str, Any]:
        """Start the runner, wait at most ``timeout``, and say what happened.

        Plumbing — the request, the result, the captured streams — lives in a private
        temporary directory, not the tool's own, so nothing the tool does to its
        directory can stand in for its result. It is made with ``mkdtemp`` and removed
        ignoring errors because the tool can see the path, and whatever it leaves there
        must not turn cleanup into an exception in the conversation.
        """
        report: Dict[str, Any] = {
            "ok": False, "value": None, "error": "", "note": "", "output": "",
            "timed_out": False, "missing_entry": False, "defined": [], "seconds": 0.0,
        }
        if not sys.executable:
            report["error"] = "no Python interpreter is known to run the tool in"
            return report

        plumbing = Path(tempfile.mkdtemp(prefix="tool-run-"))
        try:
            result_path = plumbing / "result.json"
            argv = [sys.executable, "-I", "-u", "-c", _RUNNER]
            seen_result = str(result_path)
            if tool.contained:
                from ..guard import containment

                argv = containment.command(argv, directory, hide=self.hidden,
                                           tmp_size="256m", writable=[plumbing])
                seen_result = containment.inside(1) + "/result.json"
            request = {
                "name": tool.name, "source": tool.source, "arguments": arguments,
                "check": check, "limits": self._limits(),
                "isolate_network": not tool.needs_network,
                "result_path": seen_result, "output_limit": OUTPUT_LIMIT,
            }
            with tempfile.TemporaryFile(dir=plumbing) as stdin, \
                    tempfile.TemporaryFile(dir=plumbing) as stdout, \
                    tempfile.TemporaryFile(dir=plumbing) as stderr:
                stdin.write(json.dumps(request).encode("utf-8"))
                stdin.seek(0)
                started = time.monotonic()
                try:
                    process = subprocess.Popen(
                        argv,
                        stdin=stdin, stdout=stdout, stderr=stderr, cwd=str(directory),
                        env=self._environment(tool, directory), close_fds=True,
                        start_new_session=(os.name == "posix"),
                    )
                except OSError as error:
                    report["error"] = f"the tool's process could not start: {error}"
                    return report
                try:
                    finished = _wait(process, self.timeout)
                finally:
                    # Also on Ctrl-C: in its own session the child never sees the
                    # terminal's interrupt, so nothing else would stop it.
                    _stop_group(process)
                report["seconds"] = time.monotonic() - started
                report["output"] = _read_capped(stdout) + _read_capped(stderr)

            if not finished:
                report["timed_out"] = True
                report["error"] = (f"timed out after {self.timeout:g}s; its process was "
                                   f"stopped")
                return report
            try:
                child = json.loads(result_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                report["error"] = _why_it_died(process.returncode, self._limits(),
                                               report["output"])
                return report
        finally:
            shutil.rmtree(plumbing, ignore_errors=True)

        self.sandbox = {
            "network_isolated": bool(child.get("network_isolated")),
            "unenforced_limits": list(child.get("unenforced", [])),
        }
        for key in ("ok", "value", "error", "note", "missing_entry", "defined"):
            if key in child:
                report[key] = child[key]
        return report


# ------------------------------------------------------------------- helpers
def _unbuilt(name: str):
    def refuse(**_):
        raise RuntimeError(f"{name!r} has not been approved, so it has no body yet")
    return refuse


def _sandboxed_entry(box: ToolBox, tool: Tool) -> Callable[..., Any]:
    """``tool.run`` for an approved authored tool: the child, never an in-process body.

    ``ToolBox.call`` does not go through this, but anything that reaches for
    ``tool.run`` directly still gets the sandbox rather than a way around it.
    """
    def run(**arguments):
        result = box._call_sandboxed(tool, arguments)
        if not result.ok:
            raise RuntimeError(result.error)
        return result.value
    run.__name__ = tool.name
    return run


def _describe(error: BaseException) -> str:
    try:
        message = str(error)
    except Exception:  # noqa: BLE001 — a broken __str__ must not hide the type
        message = ""
    return f"{type(error).__name__}: {message}" if message else type(error).__name__


def _digest(source: str) -> str:
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def _header(description: str, approved: bool, needs_network: bool) -> str:
    """The human-readable header on a saved tool. Never read to decide anything."""
    network = " Needs network: True." if needs_network else ""
    return (f'"""{_inert(description)}\n\nWritten by the being. '
            f'Approved: {approved}.{network}\n"""\n\n')


def _replace(path: Path, data: bytes) -> None:
    """``data`` at ``path``, written whole beside it and then renamed over it."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)


def _read_manifest(path: Path) -> Dict[str, Dict[str, Any]]:
    try:
        manifest = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    if not isinstance(manifest, dict):
        return {}
    return {k: v for k, v in manifest.items() if isinstance(k, str) and isinstance(v, dict)}


def _inert(text: str) -> str:
    """Text that stays inside a triple-quoted docstring whatever it contains."""
    return text.replace("\x00", "").replace("\\", "\\\\").replace('"', '\\"')


def _wait(process: subprocess.Popen, timeout: float) -> bool:
    """Whether the child ended within ``timeout``.

    Where the platform allows it the child is left unreaped, so its process-group id
    cannot be handed to an unrelated process before ``_stop_group`` uses it.
    """
    deadline = time.monotonic() + timeout
    if hasattr(os, "waitid") and hasattr(os, "WNOWAIT"):
        pause = 0.001
        while True:
            try:
                state = os.waitid(os.P_PID, process.pid,
                                  os.WEXITED | os.WNOHANG | os.WNOWAIT)
            except ChildProcessError:
                return True
            if state is not None:
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            time.sleep(min(pause, remaining))
            pause = min(pause * 2, 0.02)
    try:
        process.wait(timeout=timeout)
        return True
    except subprocess.TimeoutExpired:
        return False


def _stop_group(process: subprocess.Popen) -> None:
    """Kill the child's whole process group — after it ends as well as on a timeout,
    so nothing it started in the background outlives the call — then reap it."""
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    else:
        try:
            process.kill()
        except OSError:
            pass
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass


def _read_capped(handle) -> str:
    handle.flush()
    size = os.fstat(handle.fileno()).st_size
    handle.seek(0)
    text = handle.read(OUTPUT_LIMIT).decode("utf-8", errors="replace")
    if size > OUTPUT_LIMIT:
        text += f"\n[... {size - OUTPUT_LIMIT} more bytes of output not kept]\n"
    return text


def _why_it_died(returncode: Optional[int], limits: Dict[str, int], printed: str) -> str:
    """A process that left no result: say what is known, in the being's terms."""
    tail = printed.strip()[-500:]
    if returncode is not None and returncode < 0:
        number = -returncode
        if number == getattr(signal, "SIGXCPU", None):
            reason = (f"it used more than {limits['RLIMIT_CPU']}s of CPU time and was "
                      f"stopped")
        elif number == getattr(signal, "SIGKILL", None):
            reason = "it was killed (out of memory, or past its CPU limit)"
        else:
            try:
                label = signal.Signals(number).name
            except ValueError:
                label = f"signal {number}"
            reason = f"its process crashed ({label})"
    elif returncode:
        reason = f"its process exited with status {returncode} before returning"
    else:
        reason = "its process ended without returning a result"
    return reason + (f". Last output: {tail}" if tail else "")


# The program the child runs. It is passed with ``-c`` and imports only the standard
# library, so the child never imports the brain (or torch) and starts in milliseconds.
# Limits and the network namespace are applied by the child to itself, after it starts
# and before it compiles a line of the tool. That is equivalent, for the tool, to a
# ``preexec_fn`` in the parent, without forking a large multi-threaded process through
# Python code — which the subprocess documentation warns can deadlock.
_RUNNER = r'''
import json, os, sys


def apply_limits(limits):
    """Lower this process's limits; return the names the platform would not take."""
    refused = []
    try:
        import resource, signal
    except ImportError:
        return sorted(limits)
    for name, value in sorted(limits.items()):
        kind = getattr(resource, name, None)
        if kind is None:
            refused.append(name)
            continue
        try:
            _, hard = resource.getrlimit(kind)
            ceiling = value + 1 if name == "RLIMIT_CPU" else value
            if hard != resource.RLIM_INFINITY:
                ceiling = min(ceiling, hard)
            resource.setrlimit(kind, (min(value, ceiling), ceiling))
        except (ValueError, OSError):
            refused.append(name)
    if hasattr(signal, "SIGXFSZ"):
        # A write past the size limit then fails with an error the tool can see,
        # instead of the signal ending the process without a word.
        signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    return refused


def isolate_network():
    """Move into an empty network namespace where the kernel allows it."""
    unshare = getattr(os, "unshare", None)
    if unshare is None:
        return False
    try:
        unshare(os.CLONE_NEWNET)             # enough with CAP_SYS_ADMIN, e.g. as root
        return True
    except (OSError, AttributeError):
        pass
    uid, gid = os.geteuid(), os.getegid()
    try:                                     # otherwise through a user namespace
        unshare(os.CLONE_NEWUSER | os.CLONE_NEWNET)
    except (OSError, AttributeError):
        return False
    # Map the user to itself so ids, and the owner of files it creates, stay as before.
    for path, text in (("/proc/self/setgroups", "deny"),
                       ("/proc/self/uid_map", "%d %d 1" % (uid, uid)),
                       ("/proc/self/gid_map", "%d %d 1" % (gid, gid))):
        try:
            with open(path, "w") as handle:
                handle.write(text)
        except OSError:
            pass
    return True


def describe(error, filename):
    try:
        message = str(error)
    except Exception:
        message = ""
    text = "%s: %s" % (type(error).__name__, message) if message else type(error).__name__
    import traceback
    lines = [frame.lineno for frame in traceback.extract_tb(error.__traceback__)
             if frame.filename == filename]
    if lines:
        text += " (line %d)" % lines[-1]
    return text


def encode(value, limit):
    try:
        text = json.dumps(value)
    except (TypeError, ValueError, RecursionError):
        try:
            shown = repr(value)
        except Exception:
            shown = "<%s object>" % type(value).__name__
        return {"value": shown[:limit],
                "note": "it returned a %s, which is not JSON, so this is its repr"
                        % type(value).__name__}
    if len(text) > limit:
        return {"value": text[:limit],
                "note": "the value was %d characters of JSON; this is the first %d, as text"
                        % (len(text), limit)}
    return {"value": value}


def run(request):
    name = request["name"]
    filename = "<tool %s>" % name
    namespace = {"__name__": "tool_" + name}
    try:
        exec(compile(request["source"], filename, "exec"), namespace)
    except BaseException as error:
        return {"error": describe(error, filename)}
    entry = namespace.get(name) or namespace.get("run")
    if not callable(entry):
        return {"missing_entry": True,
                "error": "it defines no callable named %r or 'run'" % name,
                "defined": sorted(k for k in namespace if not k.startswith("__"))}
    if request["check"]:
        return {"ok": True}
    try:
        value = entry(**request["arguments"])
    except BaseException as error:
        return {"error": describe(error, filename)}
    outcome = encode(value, request["output_limit"])
    outcome["ok"] = True
    return outcome


def main():
    request = json.loads(sys.stdin.buffer.read().decode("utf-8"))
    report = {"ok": False, "value": None, "error": "", "note": "",
              "missing_entry": False, "defined": [],
              "unenforced": apply_limits(request["limits"]),
              "network_isolated": False}
    if request["isolate_network"]:
        report["network_isolated"] = isolate_network()
    try:
        report.update(run(request))
    except BaseException as error:
        report["error"] = describe(error, "")
    text = json.dumps(report)
    with open(request["result_path"], "w", encoding="utf-8") as channel:
        channel.write(text)
    # Leave now: a thread the tool started must not hold the call open.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:
            pass
    os._exit(0)


main()
'''
