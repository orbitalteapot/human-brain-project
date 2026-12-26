"""The writer of its code changes: the owner's borrowed model, asked at night, on the gateway PC.

    python -m world.code_writer serve --config /etc/hbp/code-writer.toml    # hbp-code-writer, on the gateway PC
    python -m world.code_writer status --config ...                         # ./hbp status there: tonight's use
    python -m world.code_writer check --config ... [--key]                  # ./hbp check there (--key: one tiny request)

**What it is for** (``docs/self-change.md``, "Who writes its code changes"; the owner's
decision). One of the means the night's ``improve`` phase has is changing its own code
(``brain/agency/improve.py``, ``code``). Someone has to write the change; by day the being's
words stay its own, and at night the change the night has decided to make is written by the
Claude model the owner chose at setup, through the Anthropic API. What it writes goes through
the self-change gate exactly as a change its voice wrote would (``brain/guard/selfchange.py``:
the whole test suite on a copy, contained, kept only if every test passes, never a protected
path).

**Where it runs.** Here, on the gateway PC, beside its computer's web gateway, in the same
firewalled network namespace (``web-net``: the public internet, never the house), as its own
account (``hbp-code-writer``). The owner's API key is a file only this account reads
(``key_file``, 0600, copied there from ``./hbp setup gateway --code-writer-key-file PATH``); it
is read at each request and handed to the SDK, never logged, never sent anywhere but the API,
and never on the Spark. The Spark is offline: it reaches this process only through its code
relay (``world/code_relay.py``), over the same TLS 1.3 link with the same pre-shared key as its
computer's web relay (``world/web_remote.py``: the Spark's address alone, then the key), on one
port of its own (``CODE_WRITER_PORT``). On one machine the relay asks it on a Unix socket
instead (``socket``: the relay's account alone, ``SO_PEERCRED``).

**What it is asked.** Two shapes, and nothing else (``check_request``):

* ``choose``: the weakness the night measured, its test results, and the catalogue of the
  files it may change (their paths and the first line of each docstring). The answer: up to
  ``MAX_CHOSEN`` of those paths.
* ``write``: the weakness, the test results, and the whole contents of those files. The
  answer: the whole new contents of each file it changes or adds (whole files are safer to
  apply than a diff), a summary, and why it should help.

The gate's rules and the protected paths are not the being's to send: they are this module's
system prompt, made from the gate's own list (``brain/guard/selfchange.py``), the same bytes
every time, so requests within a few minutes of each other read it from the prompt cache.

**How it asks** (the Anthropic API's guidance): ``client.beta.messages.stream`` with the
server-side refusal fallback (``fallbacks="default"``) and ``get_final_message``;
``max_tokens`` 64,000 or what is left of tonight's output tokens, whichever is smaller;
``output_config`` effort high and a JSON schema (``additionalProperties`` false, every field
required); no ``thinking`` setting (on the current models it is adaptive and always on). Only
``stop_reason == "end_turn"`` is used: ``max_tokens``, ``refusal`` (its category logged) and
``schema_enforcement_failed`` are discarded, and nothing of such a response is applied. The
JSON is read from the last text block and checked again here (``check_patch``: paths, sizes,
the protected set), and once more on the Spark. The SDK retries what retrying can help (twice);
nothing here retries. Each failure is a plain refusal the night reads ("the code writer is
unavailable: ...") and the relay records.

**The budget** (the owner's, at setup): at most ``requests`` requests a night, ``input_tokens``
of input (cache reads and writes included) and ``output_tokens`` of output, counted from each
response's ``usage``; a request whose estimated input would pass what is left is refused before
it is sent. A night here is the house's date twelve hours earlier (any night window that does
not span noon is one night), kept in ``ledger``; the relay on the Spark keeps the same budget
again by the being's own night window. A request that ran out of the night's time is charged
in full (``max_tokens``), since what it cost is not known.

**What it keeps** (``log``, this account's): when, which operation, refused and its code, the
tokens and the stop reason. Never the request, the answer, or the key. The exchange itself is
sealed in the research record on the Spark by the relay (``code_writer`` rows).

The ``anthropic`` package is imported only where a request is made; the rest is the standard
library.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import os
import re
import sys
import threading
import time
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Optional, Sequence, Tuple, Union

PathLike = Union[str, Path]

PROTOCOL = 1
#: The gateway PC's port for the Spark's code relay (the web gateway's is 47480).
CODE_WRITER_PORT = 47481
DEFAULT_CONFIG = "/etc/hbp/code-writer.toml"
#: The server-side refusal fallback: a declined request is run again on the model's
#: default fallback inside the same call.
FALLBACK_BETA = "server-side-fallback-2026-07-01"

# ------------------------------------------------------------------ what may be asked
OPS = ("choose", "write")
#: What a file it may be sent or may write ends in (code and its text; never data).
SUFFIXES = (".py", ".md", ".txt", ".toml", ".yaml", ".yml")
MAX_PATH = 200
MAX_WEAKNESS = 2_000            # characters: the weakness the night found
MAX_TESTS = 16_000              # characters: its test results
MAX_CATALOGUE = 400             # files it may change, listed for choose
MAX_SUMMARY = 200
MAX_FILES_IN = 4                # files sent for write
MAX_FILE_BYTES = 120_000
MAX_FILES_BYTES = 240_000
MAX_CHOSEN = 3                  # files choose may answer
MAX_FILES_OUT = 6               # files write may answer (changed or added)
MAX_OUT_FILE_BYTES = 200_000
MAX_OUT_BYTES = 400_000
MAX_WHY = 4_000                 # characters of its summary and its why
#: The most one request may take, and the least worth asking with.
MAX_SECONDS = 1800.0
MIN_SECONDS = 30.0
#: The largest message on the wire (a write's files, as JSON).
MAX_WIRE = 2 << 20
#: Output too small to hold a change is not worth asking for.
MIN_OUTPUT = 4_000
#: Characters per token, counted low, for the estimate of a request's input.
CHARS_PER_TOKEN = 3.0
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

#: The answers' schemas: every field required, nothing else allowed.
PATCH_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["summary", "files", "why_it_should_help"],
    "properties": {
        "summary": {"type": "string"},
        "files": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["path", "content"],
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
            },
        },
        "why_it_should_help": {"type": "string"},
    },
}
CHOOSE_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["files", "why"],
    "properties": {"files": {"type": "array", "items": {"type": "string"}}, "why": {"type": "string"}},
}


class Refused(Exception):
    """What will not be asked or used, with its reason (said to the night) and a code."""

    def __init__(self, reason: str, code: str = "refused"):
        super().__init__(reason)
        self.reason, self.code = reason, code


def refusal(reason: str, code: str, **more) -> Dict[str, Any]:
    """A refusal as the night reads it: ``{"refused": True, "reason", "code"}`` and anything
    in ``more``."""
    return {"refused": True, "reason": reason, "code": code, **more}


# ------------------------------------------------------------------ the checks, on both machines
def check_path(path: Any) -> str:
    """A path a change may touch: plain, relative, a code or text file, never protected."""
    from brain.guard.selfchange import PLAIN_PATH, is_protected, protection_reason

    if not isinstance(path, str) or not path or len(path) > MAX_PATH:
        raise Refused(f"{str(path)[:80]!r} is not a path it may change", "path")
    if path.startswith("/") or ".." in path.split("/") or not PLAIN_PATH.fullmatch(path):
        raise Refused(f"{path!r} is not a plain path inside its code", "path")
    if any(part.startswith(".") for part in path.split("/")):
        raise Refused(f"{path} is hidden: not its code", "path")
    if not path.endswith(SUFFIXES):
        raise Refused(f"{path} is not code or text it may change ({', '.join(SUFFIXES)})", "path")
    if is_protected(path):
        raise Refused(f"{path} is protected: {protection_reason(path)}", "protected")
    return path


def _text(value: Any, name: str, limit: int, required: bool = False) -> str:
    if value is None and not required:
        return ""
    if not isinstance(value, str):
        raise Refused(f'"{name}" must be text', "shape")
    if len(value) > limit:
        raise Refused(f'"{name}" is {len(value)} characters, more than {limit}', "size")
    if required and not value.strip():
        raise Refused(f'"{name}" is empty', "shape")
    return _CONTROL.sub("", value)


def _code(value: Any, name: str, limit: int) -> str:
    """A file's whole contents: text, without NUL or other control characters, within ``limit``
    bytes."""
    if not isinstance(value, str):
        raise Refused(f"{name}: its content must be text", "shape")
    size = len(value.encode("utf-8"))
    if size > limit:
        raise Refused(f"{name} is {size} bytes, more than {limit}", "size")
    if _CONTROL.search(value):
        raise Refused(f"{name} holds control characters: not text it may change", "shape")
    return value


def _seconds(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value:
        raise Refused('"seconds" must be a number', "shape")
    return float(value)


def check_request(op: Any, request: Any, extra: Iterable[str] = ()) -> Dict[str, Any]:
    """The request as it may be asked, or ``Refused``: only the two shapes, every field
    checked, every path a non-protected code or text file, every size within its limit.
    ``extra``: keys the relay adds on the way (``who``, ``night``)."""
    if op not in OPS:
        raise Refused(f"no operation {op!r}: the code writer is asked to choose files or write a change", "shape")
    if not isinstance(request, dict):
        raise Refused("a request is an object", "shape")
    allowed = {"op", "weakness", "tests", "seconds", "catalogue" if op == "choose" else "files", *extra}
    unknown = sorted(set(request) - allowed)
    if unknown:
        raise Refused(f"a {op} request has no {', '.join(unknown)}: only the files, the weakness the night "
                      f"found and its test results", "shape")
    asked: Dict[str, Any] = {"op": op, "weakness": _text(request.get("weakness"), "weakness", MAX_WEAKNESS, True),
                             "tests": _text(request.get("tests"), "tests", MAX_TESTS)}
    seconds = _seconds(request.get("seconds"))
    if seconds is not None:
        asked["seconds"] = seconds
    if op == "choose":
        catalogue = request.get("catalogue")
        if not isinstance(catalogue, list) or not catalogue:
            raise Refused('"catalogue" must list the files it may change', "shape")
        if len(catalogue) > MAX_CATALOGUE:
            raise Refused(f"a catalogue of {len(catalogue)} files, more than {MAX_CATALOGUE}", "size")
        seen, listed = set(), []
        for item in catalogue:
            if not isinstance(item, dict) or set(item) - {"path", "summary"}:
                raise Refused('each catalogue entry is {"path", "summary"}', "shape")
            path = check_path(item.get("path"))
            if path in seen:
                raise Refused(f"{path} is listed twice", "shape")
            seen.add(path)
            listed.append({"path": path, "summary": _text(item.get("summary"), "summary", MAX_SUMMARY)})
        asked["catalogue"] = listed
        return asked
    files = request.get("files")
    if not isinstance(files, list) or not files:
        raise Refused('"files" must hold the files to change', "shape")
    if len(files) > MAX_FILES_IN:
        raise Refused(f"{len(files)} files, more than {MAX_FILES_IN}", "size")
    seen, sent, total = set(), [], 0
    for item in files:
        if not isinstance(item, dict) or set(item) - {"path", "content"}:
            raise Refused('each file is {"path", "content"}', "shape")
        path = check_path(item.get("path"))
        if path in seen:
            raise Refused(f"{path} is sent twice", "shape")
        seen.add(path)
        content = _code(item.get("content"), path, MAX_FILE_BYTES)
        total += len(content.encode("utf-8"))
        sent.append({"path": path, "content": content})
    if total > MAX_FILES_BYTES:
        raise Refused(f"the files are {total} bytes together, more than {MAX_FILES_BYTES}", "size")
    asked["files"] = sent
    return asked


def check_patch(op: str, answer: Any, asked: Dict[str, Any]) -> Dict[str, Any]:
    """The model's answer as it may be used, or ``Refused``: for ``choose``, paths from the
    catalogue; for ``write``, whole files at non-protected code or text paths, within their
    sizes, each file once, nothing else."""
    if not isinstance(answer, dict):
        raise Refused("the answer is not an object", "answer")
    if op == "choose":
        if set(answer) != {"files", "why"}:
            raise Refused("the answer is not {files, why}", "answer")
        listed = {item["path"] for item in asked.get("catalogue") or []}
        files = answer.get("files")
        if not isinstance(files, list) or not files or len(files) > MAX_CHOSEN:
            raise Refused(f"the answer chose {len(files) if isinstance(files, list) else 'no'} files "
                          f"(one to {MAX_CHOSEN})", "answer")
        chosen = []
        for path in files:
            if path not in listed:
                raise Refused(f"the answer chose {str(path)[:80]!r}, which is not in the catalogue", "answer")
            if path not in chosen:
                chosen.append(check_path(path))
        return {"files": chosen, "why": _text(answer.get("why"), "why", MAX_WHY)}
    if set(answer) != {"summary", "files", "why_it_should_help"}:
        raise Refused("the answer is not {summary, files, why_it_should_help}", "answer")
    files = answer.get("files")
    if not isinstance(files, list) or not files:
        raise Refused("the answer changes no file", "answer")
    if len(files) > MAX_FILES_OUT:
        raise Refused(f"the answer changes {len(files)} files, more than {MAX_FILES_OUT}", "answer")
    out, seen, total = [], set(), 0
    for item in files:
        if not isinstance(item, dict) or set(item) != {"path", "content"}:
            raise Refused('each file of the answer is {"path", "content"}', "answer")
        path = check_path(item["path"])
        if path in seen:
            raise Refused(f"the answer gives {path} twice", "answer")
        seen.add(path)
        content = _code(item["content"], path, MAX_OUT_FILE_BYTES)
        if not content.strip():
            raise Refused(f"the answer empties {path} (a file is changed, never deleted)", "answer")
        total += len(content.encode("utf-8"))
        out.append({"path": path, "content": content})
    if total > MAX_OUT_BYTES:
        raise Refused(f"the answer is {total} bytes of files, more than {MAX_OUT_BYTES}", "answer")
    return {"files": out, "summary": _text(answer.get("summary"), "summary", MAX_WHY),
            "why_it_should_help": _text(answer.get("why_it_should_help"), "why_it_should_help", MAX_WHY)}


# ------------------------------------------------------------------ the prompt
def _protected_list() -> str:
    from brain.guard.selfchange import (OWN_TESTS, PROTECTED, PROTECTED_FOLDERS, PROTECTED_NAMES,
                                        PROTECTED_PATTERNS)

    paths = ", ".join(sorted(dict.fromkeys(PROTECTED)))
    return (f"Protected paths (a change touching any of them is refused outright): {paths}. "
            f"Protected names anywhere in the tree: {', '.join(PROTECTED_NAMES)}. Protected patterns: "
            f"{', '.join(PROTECTED_PATTERNS)}. Protected folders anywhere: {', '.join(PROTECTED_FOLDERS)}. "
            f"The one place under tests/ it may add files: {OWN_TESTS} (new test files only, no conftest).")


def system_prompt() -> str:
    """The stable part of every request: the project, the gate's rules, the protected paths,
    what a good change is, and how to answer. The same bytes every time (no date, no id), so
    it is read from the prompt cache within a night."""
    return f"""You write code changes for a research project: a developmental brain written in Python and \
PyTorch. It lives in a simulated house by day (it sees, hears, moves, talks with people) and improves \
itself at night. One of the ways it improves is changing its own code. The night has measured a weakness \
and decided to change its code for it; you are the writer of that one change. You never talk with it: \
your answer is turned into a patch, and the patch goes through its self-change gate.

The gate's rules, which decide whether your change is kept:
1. The patch may touch only plain text files inside the repository; no renames, no deletions, no mode \
changes, no symlinks, nothing on a protected path.
2. It is applied to a fresh copy of the code, never to the running code.
3. The whole existing test suite runs on that copy, contained: no network, the owner's files hidden, \
nothing writable outside the copy, a time limit. The change is kept only if every test passes. The \
existing tests are protected: you cannot change them, and a change that only passes by weakening what is \
measured is refused.
4. A kept change runs from the next start. The next night measures the weakness again; a change that made \
things worse is undone with a revert commit.

{_protected_list()}

What a good change is:
- Small and focused on the weakness described, in the files you were given. Prefer improving an existing \
function over adding machinery. Keep every public name, signature and behaviour other code relies on.
- Correct Python 3.13: complete files that import and run. Follow the file's own style: its docstrings, \
type hints, naming and comments.
- No network access, no subprocesses, no reading or writing outside the repository, nothing that reads \
the research record, its participants, people's words or its memories, and no new dependencies.
- Deterministic where tests need it; no sleeps, no busy loops, nothing slow at import time.
- You may add a new test file under tests/self/ that checks what your change does.
- If no safe change would help, make the smallest change you are confident in rather than a risky one.

How to answer:
- For "choose": pick the one to three files from the catalogue most likely to hold what limits this \
weakness. Answer with JSON: "files" (their paths, exactly as listed) and "why" (one or two sentences).
- For "write": give the complete new content of every file you change or add (whole files, never \
fragments or diffs; a file you leave unchanged is left out). Answer with JSON: "summary" (one sentence: \
what changed), "files" (each with "path" and "content"), and "why_it_should_help" (two or three \
sentences tied to the measurements given).
- Answer only with the JSON the schema asks for."""


def user_message(asked: Dict[str, Any]) -> str:
    """The volatile part: this night's weakness, its test results, and the files."""
    parts = [f"The weakness the night measured:\n{asked['weakness'].strip()}"]
    if asked.get("tests", "").strip():
        parts.append(f"Its test results:\n{asked['tests'].strip()}")
    if asked["op"] == "choose":
        listing = "\n".join(f"- {item['path']}" + (f": {item['summary']}" if item["summary"] else "")
                            for item in asked["catalogue"])
        parts.append(f"The files it may change:\n{listing}")
        parts.append('Task: "choose". Pick the files to change for this weakness.')
    else:
        for item in asked["files"]:
            parts.append(f"=== {item['path']} ===\n{item['content']}")
        parts.append('Task: "write". Write the change for this weakness to these files.')
    return "\n\n".join(parts)


def estimate_tokens(*texts: str) -> int:
    """The input a request will cost, estimated on the high side (characters / 3)."""
    return int(sum(len(t) for t in texts) / CHARS_PER_TOKEN) + 64


# ------------------------------------------------------------------ the budget
@dataclass(frozen=True)
class Budget:
    """The owner's per-night budget: requests, input tokens (cache reads and writes
    included), output tokens, and the most one answer may be."""

    requests: int = 5
    input_tokens: int = 250_000
    output_tokens: int = 60_000
    max_tokens: int = 64_000

    @classmethod
    def of(cls, given: Any) -> "Budget":
        """A budget from what the gateway PC said (a dict; anything else gives the defaults):
        each field a whole number, its default where it is missing or not a number."""
        given = given if isinstance(given, dict) else {}
        out = {}
        for key, default in asdict(cls()).items():
            value = given.get(key, default)
            out[key] = int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else default
        return cls(**out)

    def cost(self, price_in: float, price_out: float) -> float:
        """What a night at the cap costs at these prices (dollars per million tokens),
        every input token at the full input price."""
        return (self.input_tokens * price_in + self.output_tokens * price_out) / 1e6


def usage_of(usage: Any) -> Dict[str, int]:
    """A response's ``usage`` as plain counts (an SDK object or a dict)."""
    def get(name: str) -> int:
        value = usage.get(name) if isinstance(usage, dict) else getattr(usage, name, None)
        return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0

    return {name: get(name) for name in ("input_tokens", "output_tokens", "cache_read_input_tokens",
                                         "cache_creation_input_tokens")}


def input_of(usage: Dict[str, int]) -> int:
    """Every input token a response cost: plain, read from the cache and written to it."""
    return int(usage.get("input_tokens", 0)) + int(usage.get("cache_read_input_tokens", 0)) \
        + int(usage.get("cache_creation_input_tokens", 0))


class Ledger:
    """What each night has used, kept in a file (``path``; in memory when it is empty):
    ``{night: {"requests", "input_tokens", "output_tokens", "cache_read_input_tokens",
    "checks"}}``, the newest ``KEEP`` nights."""

    KEEP = 14

    def __init__(self, path: Optional[PathLike] = None):
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        self._nights: Dict[str, Dict[str, int]] = {}
        if self.path is not None and self.path.is_file():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                self._nights = {str(k): {kk: int(vv) for kk, vv in v.items()} for k, v in data.items()
                                if isinstance(v, dict)}
            except (OSError, ValueError, TypeError, AttributeError):
                self._nights = {}

    @staticmethod
    def _empty() -> Dict[str, int]:
        return {"requests": 0, "input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0, "checks": 0}

    def tonight(self, night: str) -> Dict[str, int]:
        """What ``night`` has used so far (all 0 for a night not yet begun)."""
        with self._lock:
            return dict(self._nights.get(night) or self._empty())

    def latest(self) -> Dict[str, Any]:
        """The newest night it kept, with its use (``{}`` when none)."""
        with self._lock:
            if not self._nights:
                return {}
            night = max(self._nights)
            return {"night": night, **self._nights[night]}

    def _save(self) -> None:
        if self.path is None:
            return
        for night in sorted(self._nights)[:-self.KEEP]:
            del self._nights[night]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(f".{self.path.name}.{os.getpid()}.{threading.get_ident()}")
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(self._nights, handle, sort_keys=True)
        os.replace(temporary, self.path)

    def take(self, night: str, budget: Budget, estimate: int) -> Tuple[str, int]:
        """A request tonight: ("", its max_tokens) and the request counted, or (why not, 0)."""
        with self._lock:
            used = self._nights.setdefault(night, self._empty())
            if used["requests"] >= budget.requests:
                return (f"tonight's budget for the code writer is spent: {used['requests']} of "
                        f"{budget.requests} requests"), 0
            if used["input_tokens"] + estimate > budget.input_tokens:
                return (f"tonight's budget for the code writer would be passed: about {estimate:,} input tokens "
                        f"more, {used['input_tokens']:,} of {budget.input_tokens:,} used"), 0
            left = min(budget.max_tokens, budget.output_tokens - used["output_tokens"])
            if left < min(MIN_OUTPUT, budget.max_tokens):
                return (f"tonight's budget for the code writer is spent: {used['output_tokens']:,} of "
                        f"{budget.output_tokens:,} output tokens"), 0
            used["requests"] += 1
            self._save()
            return "", left

    def spend(self, night: str, usage: Dict[str, int], check: bool = False) -> Dict[str, int]:
        """Count what a response used (``usage``) against ``night``, and save it; ``check``:
        it was the owner's key check. Returns the night's use now. The request itself was
        counted by ``take``."""
        with self._lock:
            used = self._nights.setdefault(night, self._empty())
            used["input_tokens"] += input_of(usage)
            used["output_tokens"] += int(usage.get("output_tokens", 0))
            used["cache_read_input_tokens"] += int(usage.get("cache_read_input_tokens", 0))
            if check:
                used["checks"] += 1
            self._save()
            return dict(used)


def night_key(t: float, locale: Any = None) -> str:
    """The night ``t`` belongs to, as the gateway PC counts its budget: the house's date
    twelve hours earlier (a night window that does not span noon is one night)."""
    import datetime as dt

    from world.locale import load_locale

    locale = locale if locale is not None else load_locale()
    wall = locale.at(dt.datetime.fromtimestamp(float(t), dt.timezone.utc))
    return (wall - dt.timedelta(hours=12)).date().isoformat()


# ------------------------------------------------------------------ settings
DEFAULTS: Dict[str, Any] = {
    "key_file": "/etc/hbp/code-writer.key",
    "model": "",                       # the owner's choice at setup; there is no default
    "requests": 5,
    "input_tokens": 250_000,
    "output_tokens": 60_000,
    "max_tokens": 64_000,
    "effort": "high",
    "fallbacks": True,                 # the server-side refusal fallback
    "price_in": 4.0,                   # dollars per million tokens: what ./hbp check says a night costs
    "price_out": 20.0,
    # The Spark's way here: one TCP port, its address alone, TLS 1.3 with the pairing key.
    "listen": "",
    "listen_key": "",
    "listen_from": [],
    # On one machine: the relay asks on this socket, its account alone.
    "socket": "/run/hbp-code-link/writer.sock",
    "relay_user": ["10006"],
    "ledger": "/var/lib/hbp-code-writer/ledger.json",
    "log": "/var/lib/hbp-code-writer/writer.jsonl",
    "base_url": "",                    # tests: a fake Messages API
    "max_retries": 2,
}
EFFORTS = ("low", "medium", "high", "xhigh", "max")


def load_config(path: Optional[PathLike]) -> Dict[str, Any]:
    """The writer's settings: ``DEFAULTS`` with the TOML file's on top (an unknown key is a
    mistake, said so)."""
    config = dict(DEFAULTS)
    if path is None:
        return config
    path = Path(path)
    if not path.exists():
        raise ValueError(f"{path} does not exist")
    with open(path, "rb") as handle:
        data = tomllib.load(handle)
    unknown = sorted(set(data) - set(DEFAULTS))
    if unknown:
        raise ValueError(f"{path}: unknown settings {', '.join(unknown)} (known: {', '.join(sorted(DEFAULTS))})")
    for key in ("listen_from", "relay_user"):
        if key in data and isinstance(data[key], (str, int)):
            data[key] = [data[key]]
    config.update(data)
    return config


# ------------------------------------------------------------------ the writer
class TimeUp(Exception):
    """The night's time for this request ran out while the answer was being written."""


class CodeWriter:
    """The owner's model, asked for a change the night decided on, within the owner's budget.

    ``clock`` (wall time) decides the night a request is counted in; ``call`` replaces the
    request to the API (tests that need no SDK)."""

    def __init__(self, config: Optional[Dict[str, Any]] = None, *, clock: Callable[[], float] = time.time,
                 log: Callable[[str], None] = print, call: Optional[Callable[..., Any]] = None):
        self.config = {**DEFAULTS, **(config or {})}
        if self.config["effort"] not in EFFORTS:
            raise ValueError(f"effort is one of {', '.join(EFFORTS)}, not {self.config['effort']!r}")
        self.budget = Budget.of(self.config)
        self.ledger = Ledger(self.config.get("ledger") or None)
        self.clock, self.log = clock, log
        self._call = call
        self._log_lock = threading.Lock()

    # -------------------------------------------------------------- what it holds
    @property
    def model(self) -> str:
        """The model the owner chose at setup, by its name ("" when none is set)."""
        return str(self.config.get("model") or "").strip()

    def _key(self) -> str:
        """The owner's API key, read now (a new one needs no restart). Never logged."""
        path = Path(str(self.config.get("key_file") or ""))
        try:
            key = path.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeDecodeError):
            return ""
        return key if key and "\n" not in key and len(key) < 1024 else ""

    def unconfigured(self) -> str:
        """Why it cannot write now (no model, no key, no SDK), or ""."""
        if not self.model:
            return "no model is set (./hbp setup gateway --code-writer-model MODEL: the Claude model you chose)"
        if not self._key():
            return (f"no API key in {self.config.get('key_file')} (./hbp setup gateway --code-writer-key-file PATH)")
        if self._call is None and importlib.util.find_spec("anthropic") is None:
            return "the anthropic package is not installed in this image (./hbp build)"
        return ""

    def night(self) -> str:
        """Tonight's key (``night_key``), by this writer's clock."""
        return night_key(self.clock())

    def status(self) -> Dict[str, Any]:
        """What it is now, for the relay and ``./hbp status``: configured or why not, its
        model, the budget, what tonight has used, the last night it kept, the prices, the
        effort and whether the refusal fallback is on."""
        night = self.night()
        problem = self.unconfigured()
        return {"protocol": PROTOCOL, "configured": not problem, "why": problem, "model": self.model,
                "budget": asdict(self.budget), "night": night, "tonight": self.ledger.tonight(night),
                "last": self.ledger.latest(),
                "prices": {"input": float(self.config["price_in"]), "output": float(self.config["price_out"])},
                "effort": self.config["effort"], "fallbacks": bool(self.config["fallbacks"])}

    # -------------------------------------------------------------- the audit log (no content)
    def _audit(self, entry: Dict[str, Any]) -> None:
        """Append one line of JSON to its own log (``log``: owner-only, never through a link):
        the time and ``entry`` without its empty fields. A log it cannot write is said, and
        the answer goes on."""
        path = self.config.get("log")
        if not path:
            return
        line = json.dumps({"t": round(time.time()), **{k: v for k, v in entry.items() if v is not None}},
                          sort_keys=True) + "\n"
        try:
            with self._log_lock:
                descriptor = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW, 0o600)
                with os.fdopen(descriptor, "a", encoding="utf-8") as handle:
                    handle.write(line)
        except OSError as error:
            self.log(f"[code-writer] its log {path} was not written: {type(error).__name__}")

    def _scrub(self, text: str) -> str:
        """``text`` with the key taken out, wherever an error might have echoed it."""
        key = self._key()
        text = str(text)
        return text.replace(key, "[the key]") if key else text

    # -------------------------------------------------------------- the operations
    def answer(self, request: Any) -> Dict[str, Any]:
        """One request from the relay: ``hello``, ``status``, ``choose``, ``write``, ``check``."""
        if not isinstance(request, dict) or not isinstance(request.get("op"), str):
            return {"ok": False, "error": {"type": "Protocol", "message": 'a request is {"op": ...}'}}
        op = request["op"]
        if op in ("hello", "status"):
            return {"ok": True, "result": self.status()}
        if op == "check":
            return {"ok": True, "result": self.check_key()}
        if op in OPS:
            return {"ok": True, "result": self.write(op, request)}
        return {"ok": False, "error": {"type": "Protocol",
                                       "message": f"no operation {op!r} (hello, status, choose, write, check)"}}

    def write(self, op: str, request: Dict[str, Any]) -> Dict[str, Any]:
        """``choose`` or ``write``: the answer (checked) with its usage, or a refusal."""
        started = time.monotonic()
        night = self.night()
        try:
            asked = check_request(op, request, extra=("who", "night"))
        except Refused as error:
            return self._done(op, night, refusal(error.reason, error.code), started)
        problem = self.unconfigured()
        if problem:
            return self._done(op, night, refusal(f"the code writer is unavailable: {problem}", "unconfigured"),
                              started)
        system, user = system_prompt(), user_message(asked)
        why, max_tokens = self.ledger.take(night, self.budget, estimate_tokens(system, user))
        if why:
            return self._done(op, night, refusal(why, "budget"), started)
        seconds = min(max(float(asked.get("seconds") or MAX_SECONDS), MIN_SECONDS), MAX_SECONDS)
        schema = CHOOSE_SCHEMA if op == "choose" else PATCH_SCHEMA
        message, failed = self._ask(system, user, schema, max_tokens, seconds)
        if failed is not None:
            if failed["code"] == "time":                  # what it cost is not known: counted in full
                self.ledger.spend(night, {"input_tokens": estimate_tokens(system, user), "output_tokens": max_tokens})
            return self._done(op, night, failed, started)
        usage = usage_of(message.usage)
        tonight = self.ledger.spend(night, usage)
        out: Dict[str, Any] = {"usage": usage, "stop_reason": message.stop_reason, "model": self.model,
                               "served_by": str(getattr(message, "model", "") or ""), "max_tokens": max_tokens,
                               "night": night, "tonight": tonight}
        if message.stop_reason != "end_turn":
            details = getattr(message, "stop_details", None)
            category = getattr(details, "category", None) if details is not None else None
            reason = {"max_tokens": f"the change did not fit in the {max_tokens:,} output tokens it was allowed "
                                    f"(nothing of it is used)",
                      "refusal": "the model declined to write this change" + (f" ({category})" if category else ""),
                      "schema_enforcement_failed": "the answer did not keep to its schema (nothing of it is used)"}
            out.update(refusal(f"the code writer gave no change: {reason.get(message.stop_reason, message.stop_reason)}",
                               "stop", category=category))
            if category:
                self.log(f"[code-writer] declined: {category}")
            return self._done(op, night, out, started)
        texts = [block for block in message.content if getattr(block, "type", "") == "text"]
        try:
            data = json.loads(texts[-1].text) if texts else None
        except (ValueError, TypeError):
            data = None
        if data is None:
            out.update(refusal("the code writer gave no change: its answer is not JSON", "answer"))
            return self._done(op, night, out, started)
        try:
            out.update(check_patch(op, data, asked))
        except Refused as error:
            out.update(refusal(f"the code writer's answer was not used: {error.reason}", error.code))
        return self._done(op, night, out, started)

    def _done(self, op: str, night: str, result: Dict[str, Any], started: float) -> Dict[str, Any]:
        """Finish an answer: ``result`` with whether it was refused, the night, tonight's use
        and the seconds it took. Written to its log (never the files or the model's words) and
        said in a line when tokens were used."""
        result.setdefault("refused", False)
        result.setdefault("night", night)
        result.setdefault("tonight", self.ledger.tonight(night))
        result["seconds"] = round(time.monotonic() - started, 3)
        usage = result.get("usage") or {}
        self._audit({"op": op, "night": night, "refused": result["refused"],
                     "code": result.get("code") if result["refused"] else None,
                     "stop_reason": result.get("stop_reason"), "category": result.get("category"),
                     "input_tokens": input_of(usage) if usage else None,
                     "cache_read_input_tokens": usage.get("cache_read_input_tokens"),
                     "output_tokens": usage.get("output_tokens"), "seconds": result["seconds"]})
        if usage:
            self.log(f"[code-writer] {op}: {input_of(usage):,} input tokens ({usage.get('cache_read_input_tokens', 0):,} "
                     f"from the cache), {usage.get('output_tokens', 0):,} output; stop {result.get('stop_reason')}")
        return result

    # -------------------------------------------------------------- the API
    def _client(self, seconds: float):
        import anthropic

        per_try = max(min(seconds / (int(self.config["max_retries"]) + 1), 300.0), 5.0)
        return anthropic.Anthropic(api_key=self._key(), base_url=self.config.get("base_url") or None,
                                   max_retries=int(self.config["max_retries"]),
                                   timeout=anthropic.Timeout(per_try, connect=min(10.0, per_try)))

    def _stream(self, system: str, user: str, schema: Dict[str, Any], max_tokens: int, seconds: float):
        """One streamed request, its final message; ``TimeUp`` when the night's time ran out
        first (the stream is closed)."""
        deadline = time.monotonic() + seconds
        client = self._client(seconds)
        request = dict(model=self.model, max_tokens=int(max_tokens),
                       system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                       messages=[{"role": "user", "content": user}],
                       output_config={"effort": self.config["effort"], "format": {"type": "json_schema",
                                                                                   "schema": schema}})
        if self.config["fallbacks"]:
            stream = client.beta.messages.stream(**request, betas=[FALLBACK_BETA], fallbacks="default")
        else:
            stream = client.messages.stream(**request)
        with stream as events:
            for _ in events:
                if time.monotonic() > deadline:
                    raise TimeUp()
            return events.get_final_message()

    def _ask(self, system: str, user: str, schema: Dict[str, Any], max_tokens: int, seconds: float
             ) -> Tuple[Any, Optional[Dict[str, Any]]]:
        """(the final message, None), or (None, a refusal saying why there is none)."""
        if self._call is not None:
            try:
                return self._call(system=system, user=user, schema=schema, max_tokens=max_tokens,
                                  seconds=seconds), None
            except TimeUp:
                return None, refusal("the code writer gave no change: the night's time for it ran out", "time")
        import anthropic

        unavailable = "the code writer is unavailable: "
        try:
            return self._stream(system, user, schema, max_tokens, seconds), None
        except TimeUp:
            return None, refusal("the code writer gave no change: the night's time for it ran out", "time")
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as error:
            return None, refusal(unavailable + f"the API key was not accepted ({error.status_code}): give the right "
                                 "one with ./hbp setup gateway --code-writer-key-file PATH", "key")
        except anthropic.NotFoundError:
            return None, refusal(unavailable + f"the model setting is wrong: {self.model!r} was not found "
                                 "(./hbp setup gateway --code-writer-model MODEL)", "model")
        except anthropic.RateLimitError:
            return None, refusal(unavailable + "the API is limiting this key's requests (429), still after the "
                                 "SDK's retries", "rate")
        except anthropic.BadRequestError as error:
            return None, refusal(unavailable + f"the API refused the request (400: {self._scrub(error.message)[:300]})",
                                 "request")
        except anthropic.APIStatusError as error:
            return None, refusal(unavailable + f"the API answered {error.status_code}, still after the SDK's retries",
                                 "api")
        except anthropic.APIConnectionError as error:
            kind = "timed out" if isinstance(error, anthropic.APITimeoutError) else "could not be reached"
            return None, refusal(unavailable + f"the API {kind} (from the gateway PC)", "connection")

    def check_key(self) -> Dict[str, Any]:
        """The owner's check (``./hbp check --code-writer``): one very small request, to see the
        key accepted and the model answer. Counted beside tonight's budget, never in it."""
        problem = self.unconfigured()
        if problem:
            return {"accepted": False, "reason": problem, "code": "unconfigured"}
        night = self.night()
        try:
            import anthropic
        except ImportError:
            return {"accepted": False, "reason": "the anthropic package is not installed", "code": "unconfigured"}
        try:
            message = self._client(60.0).messages.create(
                model=self.model, max_tokens=64, output_config={"effort": "low"},
                messages=[{"role": "user", "content": "Reply with the word OK."}])
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as error:
            out = {"accepted": False, "reason": f"the API key was not accepted ({error.status_code})", "code": "key"}
        except anthropic.NotFoundError:
            out = {"accepted": False, "reason": f"the key was accepted, but the model {self.model!r} was not found",
                   "code": "model"}
        except anthropic.RateLimitError:
            out = {"accepted": False, "reason": "rate-limited (429): try again in a minute", "code": "rate"}
        except anthropic.BadRequestError as error:
            out = {"accepted": False, "reason": f"the API refused it (400: {self._scrub(error.message)[:300]})",
                   "code": "request"}
        except anthropic.APIStatusError as error:
            out = {"accepted": False, "reason": f"the API answered {error.status_code}", "code": "api"}
        except anthropic.APIConnectionError:
            out = {"accepted": False, "reason": "the API could not be reached from here", "code": "connection"}
        else:
            usage = usage_of(message.usage)
            self.ledger.spend(night, {**usage, "input_tokens": 0, "output_tokens": 0,
                                      "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}, check=True)
            out = {"accepted": True, "reason": f"the key was accepted and {self.model} answered "
                                               f"({input_of(usage) + usage['output_tokens']} tokens)",
                   "usage": usage}
        self._audit({"op": "check", "night": night, "refused": not out["accepted"], "code": out.get("code")})
        return out


# ------------------------------------------------------------------ its doors
def _servers(writer: CodeWriter, config: Dict[str, Any], log: Callable[[str], None]):
    """The Unix socket (on one machine, the relay's account alone) and, with ``listen``, the
    TCP port for the Spark (its address alone, then TLS 1.3 with the pairing key)."""
    from .web_gateway import GatewayServer, account_ids
    from .web_remote import RemoteServer

    class Local(GatewayServer):
        max_request = MAX_WIRE
        tag = "code-writer"
        what = "the code writer"

        def handle(self, request, role, uid):
            return writer.answer(request)

    class Remote(RemoteServer):
        max_request = MAX_WIRE
        tag = "code-writer"

        def handle(self, request):
            return writer.answer(request)

    servers = []
    if config.get("socket"):
        servers.append(Local(writer, config["socket"], account_ids(config["relay_user"]), (), log=log,
                             idle_seconds=MAX_SECONDS + 120.0))
    if config.get("listen"):
        servers.append(Remote(writer, config["listen"], config["listen_key"], config["listen_from"], log=log,
                              idle_seconds=MAX_SECONDS + 120.0))
    return servers


def _serve(args) -> int:
    """``serve``: answer the relay on its Unix socket, the Spark on its TLS port, or both,
    until SIGTERM or SIGINT; the first server serves in this thread, any other on its own.
    Returns the exit status, 1 when it could not start."""
    import signal

    try:
        config = load_config(args.config)
        writer = CodeWriter(config, log=lambda text: print(text, flush=True))
        servers = _servers(writer, config, lambda text: print(text, flush=True))
        if not servers:
            raise ValueError("neither a socket nor a port to answer on (socket, listen)")
        for server in servers:
            server.bind()
    except (ValueError, OSError, KeyError, ImportError) as error:
        print(f"The code writer did not start: {error}", file=sys.stderr)
        return 1

    def stop(*_):
        for server in servers:
            server.interrupt()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    status = writer.status()
    print(f"[code-writer] {'configured' if status['configured'] else 'NOT configured: ' + status['why']}; "
          f"tonight's budget {writer.budget.requests} requests, {writer.budget.input_tokens:,} input and "
          f"{writer.budget.output_tokens:,} output tokens; answering "
          + " and ".join(("its relay on " + config["socket"]) if hasattr(s, "socket_path") else
                         f"the Spark ({', '.join(sorted(str(a) for a in s.allow))}) on port {s.port}, TLS 1.3 with "
                         f"a pre-shared key" for s in servers), flush=True)
    for server in servers[1:]:
        server.start()
    try:
        servers[0].serve_forever()
    finally:
        for server in servers:
            server.stop()
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    """The command line: ``serve`` answers the relay, ``status`` prints tonight's use and the
    budget, ``check`` prints whether it is configured and how its key file is kept (with
    ``--key``, whether the API takes the key). Returns the exit status."""
    parser = argparse.ArgumentParser(prog="python -m world.code_writer",
                                     description="The writer of its code changes, on the gateway PC "
                                                 "(docs/self-change.md).")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, text in (("serve", "answer the Spark's code relay"), ("status", "tonight's use and the budget (JSON)"),
                       ("check", "configured; --key: one very small request to see the key accepted (JSON)")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--config", default=DEFAULT_CONFIG)
        if name == "check":
            p.add_argument("--key", action="store_true", help="one very small request (costs a few tokens)")
    args = parser.parse_args(argv)
    if args.command == "serve":
        return _serve(args)
    try:
        writer = CodeWriter(load_config(args.config), log=lambda text: None)
    except (ValueError, tomllib.TOMLDecodeError) as error:
        print(json.dumps({"configured": False, "why": str(error)}))
        return 1
    out = writer.status()
    if args.command == "check":
        key = Path(str(writer.config["key_file"]))
        with contextlib.suppress(OSError):
            info = key.stat()
            out["key_file"] = {"mode": oct(info.st_mode & 0o777), "own": info.st_uid == os.getuid()}
        if args.key:
            out["key"] = writer.check_key()
    print(json.dumps(out, ensure_ascii=False))
    return 0 if out["configured"] and (not getattr(args, "key", False) or out["key"]["accepted"]) else 1


if __name__ == "__main__":
    sys.exit(main())
