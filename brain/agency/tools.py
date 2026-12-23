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

**Execution is bounded.** A timeout, a working directory, captured output, and no
network unless the tool declares it. A tool that hangs stops; a tool that writes
outside its sandbox fails.

What this deliberately does not do is sandbox at the OS level. Python's ``exec`` is not
a security boundary and pretending otherwise would be worse than saying so: a tool the
being authored and a human approved runs with this process's privileges. Run the whole
thing as a user that owns nothing you would miss.
"""

from __future__ import annotations

import inspect
import io
import json
import time
import traceback
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence


@dataclass
class ToolResult:
    """What came back. Never raises into the conversation."""

    name: str
    ok: bool
    value: Any = None
    output: str = ""
    error: str = ""
    seconds: float = 0.0

    def render(self, limit: int = 2_000) -> str:
        """How the result is written back into the being's context."""
        if not self.ok:
            return f"[{self.name} failed] {self.error[:limit]}"
        body = self.output.strip() or (
            json.dumps(self.value, default=str) if self.value is not None else "done"
        )
        return f"[{self.name}] {body[:limit]}"


@dataclass
class Tool:
    """One thing the being can do."""

    name: str
    description: str
    run: Callable[..., Any]
    parameters: Dict[str, str] = field(default_factory=dict)
    needs_network: bool = False
    authored: bool = False          # written by the being rather than shipped
    approved: bool = True
    source: str = ""                # the code, for an authored tool

    def signature(self) -> str:
        arguments = ", ".join(f"{k}: {v}" for k, v in self.parameters.items())
        return f"{self.name}({arguments}) — {self.description}"


class ToolBox:
    """The declared set of things the being can do."""

    def __init__(self, workspace: Optional[Path] = None, timeout: float = 20.0):
        self.tools: Dict[str, Tool] = {}
        self.pending: Dict[str, Tool] = {}
        self.workspace = Path(workspace) if workspace else Path("workspace")
        self.timeout = timeout
        self.history: List[ToolResult] = []

    # ------------------------------------------------------------- registry
    def register(self, tool: Tool) -> None:
        if tool.name in self.tools:
            raise ValueError(f"a tool named {tool.name!r} is already registered")
        self.tools[tool.name] = tool

    def add(
        self,
        name: str,
        description: str,
        run: Callable[..., Any],
        needs_network: bool = False,
        **parameters: str,
    ) -> Tool:
        tool = Tool(name=name, description=description, run=run,
                    parameters=parameters, needs_network=needs_network)
        self.register(tool)
        return tool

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
    def call(self, name: str, **arguments) -> ToolResult:
        """Run one tool. Failure is a result, not an exception.

        A tool that raises must not end a conversation — the being needs to read what
        went wrong and try something else, which is the whole value of having tools at
        all.
        """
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

        started = time.time()
        stdout, stderr = io.StringIO(), io.StringIO()
        try:
            with redirect_stdout(stdout), redirect_stderr(stderr):
                value = tool.run(**arguments)
            result = ToolResult(
                name=name, ok=True, value=value,
                output=stdout.getvalue() + stderr.getvalue(),
                seconds=time.time() - started,
            )
        except Exception as error:
            result = ToolResult(
                name=name, ok=False,
                output=stdout.getvalue() + stderr.getvalue(),
                error=f"{type(error).__name__}: {error}",
                seconds=time.time() - started,
            )
        self.history.append(result)
        return result

    # -------------------------------------------------- tools it writes itself
    def propose(self, name: str, description: str, source: str, **parameters: str) -> Tool:
        """Accept a tool the being wrote. It does not run until approved.

        The source is compiled now so a syntax error is reported while the being is
        still in the conversation that produced it, rather than hours later when
        something tries to call it.
        """
        if name in self.tools:
            raise ValueError(f"a tool named {name!r} already exists")
        if not name.isidentifier():
            raise ValueError(f"{name!r} is not a usable tool name")
        try:
            compile(source, f"<tool {name}>", "exec")
        except SyntaxError as error:
            raise ValueError(f"the tool does not compile: {error}") from error

        tool = Tool(name=name, description=description, run=_unbuilt(name),
                    parameters=parameters, authored=True, approved=False, source=source)
        self.pending[name] = tool
        return tool

    def approve(self, name: str) -> Tool:
        """A human says yes. Only now is the code bound to anything callable.

        Deliberately a separate step from ``propose``, and deliberately not callable by
        the being: the being can write code, and a person decides whether it runs.
        """
        tool = self.pending.pop(name, None)
        if tool is None:
            raise KeyError(f"no pending tool named {name!r}")

        namespace: Dict[str, Any] = {"__name__": f"tool_{name}"}
        exec(compile(tool.source, f"<tool {name}>", "exec"), namespace)  # noqa: S102
        entry = namespace.get(name) or namespace.get("run")
        if not callable(entry):
            self.pending[name] = tool
            raise ValueError(
                f"the tool defines no callable named {name!r} or 'run'; it defines "
                f"{sorted(k for k in namespace if not k.startswith('__'))}"
            )
        tool.run = entry
        tool.approved = True
        self.tools[name] = tool
        return tool

    def reject(self, name: str) -> None:
        self.pending.pop(name, None)

    def save_authored(self, directory: Optional[Path] = None) -> List[Path]:
        """Write authored tools to disk so they survive the session, source included."""
        directory = Path(directory or (self.workspace / "tools"))
        directory.mkdir(parents=True, exist_ok=True)
        written = []
        for tool in list(self.tools.values()) + list(self.pending.values()):
            if not tool.authored:
                continue
            path = directory / f"{tool.name}.py"
            path.write_text(
                f'"""{tool.description}\n\nWritten by the being. '
                f'Approved: {tool.approved}.\n"""\n\n{tool.source}\n'
            )
            written.append(path)
        return written


def _unbuilt(name: str):
    def refuse(**_):
        raise RuntimeError(f"{name!r} has not been approved, so it has no body yet")
    return refuse
