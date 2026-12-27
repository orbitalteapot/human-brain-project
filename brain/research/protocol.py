"""Protocols: what researchers do with the entity, written down once and run the same way.

A protocol is a TOML file (``protocols/*.toml``, ``docs/research/protocols.md``)::

    [protocol]
    name = "mirror-mark"           # lowercase, digits, - _ .
    version = "1"
    description = "..."
    learn = false                  # may the night learn from it? (contract §4; default true)
    seed = 7                       # fixes every draw in a fork (default 0)
    start = "07:00"                # a fork's world clock at the start (default "10:00")
    keep = false                   # keep the fork's copy to run on again (default false)
    trains = false                 # it trains the fork's brain: copy its optimizer state too
    day_learning = false           # freeze the day learning (brain/day_learning.py) for it:
                                   # live, while its session is open; a fork's is frozen unless true

    [[participants]]
    name = "Anna"                  # as the world knows them
    role = "researcher"            # owner | researcher | guest | household

    [[steps]]
    do = "begin"                   # opens the research session (first step, once)
    title = "Mirror mark test"
    [[steps]]
    do = "say"                     # words from a named person, through the world
    who = "Anna"
    text = "Good morning."
    ...
    [[steps]]
    do = "end"                     # closes it (last step, once)

Steps: ``begin`` ``wait`` ``say`` ``scenario`` ``household`` ``computer`` ``perturb``
``measure`` ``marker`` ``prompt`` ``end`` (``STEPS`` says what each takes). Every step writes its rows
into the record: a ``protocol.step`` row as it begins, then what it did —
``session.begin`` / ``session.end``, ``scenario``, ``household``, ``measure``,
``perturbation``, ``marker``, and in a fork the words it heard and said. Nothing runs until
the whole file has been checked: ``load`` raises ``ProtocolError`` with every problem
found, each saying which step and what to do.

``household`` sets the household's mode for the experiment (``world/household_control.py``,
``docs/research/household.md``): ``mode`` (normal | quiet | elsewhere | away), and
optionally ``people``, ``room`` and ``immediate``, checked by ``household_control.check_step``.
A protocol that sets a mode sets ``normal`` again before its end (checked); a run that
stops early (a welfare stop, an error) puts the household back to normal itself.

``computer`` switches the being's computer's connection to the internet off (``on =
false``) or on again (``on = true``) for the session (``docs/computer.md``): by default it
may look things up during research sessions too, and the record shows when it did (``web``
rows). Its step row is what the life sees (``brain/agency/computer.py``); a connection
switched off comes back on by itself when that session ends, however it ends.

Two ways to run one (``brain/research/targets.py``):

* ``--fork`` (the default when neither is given: the owner decided that protocols, which
  may perturb it, run on a copy unless asked otherwise): a copy of the life
  (``brain/research/fork.py``) lives the protocol in a world of its own — the reference
  world in this process by default, a Godot world on another port when asked — and
  captures itself into its own record in ``experiments/<id>/research/``. Seeds fixed:
  the same protocol on the same fork gives the same results in the reference world.
* ``--live``: against the running life, through its research API (contract §3) and the
  world's admin token. Measures run on a fork of its newest checkpoint and their rows go
  into the life's record through the API. A live protocol cannot perturb.

    python -m brain.research.protocol validate protocols/mirror-mark.toml
    python -m brain.research.protocol list
    python -m brain.research.protocol run protocols/mirror-mark.toml --fork --checkpoint checkpoints/life.pt
    python -m brain.research.protocol run protocols/stranger.toml --live --life http://spark:8080 \\
        --live-world ws://worldpc:8800 --admin-token-file ~/.config/hbp/world-admin-token
    python -m brain.research.protocol battery --checkpoint checkpoints/life.pt   # the daily battery

A session ended from outside — a welfare rule ending it for sustained pain or distress
(reason ``welfare``), or someone ending it by hand — stops the protocol at once: the
runner looks between steps, and the targets while they wait. The run ends with a
``protocol.step`` row ``{"do": "stopped", "reason"}`` and ``Outcome.stopped``; nothing more
is asked of the being. After a welfare stop no session may begin until after its next
night (``brain/research/record.py``), so a protocol started then is refused before it runs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from world import household_control

#: Where the committed example protocols are.
PROTOCOLS = Path(__file__).resolve().parents[2] / "protocols"
ROLES = ("owner", "researcher", "guest", "household")
NAME = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
CLOCK = re.compile(r"^([01]?\d|2[0-3]):[0-5]\d$")
MODES = ("fork", "live")
MAX_SAY = 300                    # what the world carries of one utterance

Number = (int, float)


@dataclass(frozen=True)
class Field:
    """One field a step may take: the types it accepts, whether it is required, and what it
    is."""

    kinds: tuple
    required: bool = False
    help: str = ""


#: Every step's fields: (types, required, what it is).
STEPS: Dict[str, Dict[str, Field]] = {
    "begin": {"title": Field((str,), True, "the session's title"),
              "notes": Field((str,), False, "notes kept with the session")},
    "wait": {"seconds": Field(Number, False, "world seconds to live (fork: simulated; live: real)"),
             "ticks": Field((int,), False, "world ticks to live (0.2 s each)")},
    "say": {"who": Field((str,), True, "a participant or one of the household"),
            "text": Field((str,), True, f"the words (at most {MAX_SAY} characters)"),
            "reply": Field((bool,), False, "wait for its reply (default true)"),
            "timeout": Field(Number, False, "seconds to wait for it (default 30)"),
            "leave": Field((bool,), False, "the speaker leaves the house afterwards (a fork; live, "
                                           "they leave themselves)")},
    "household": {key: Field(kinds, required, what)                 # checked by household_control
                  for key, (kinds, required, what) in household_control.STEP_FIELDS.items()},
    "scenario": {"name": Field((str,), True, "a world scenario (world/scenarios.py)"),
                 "args": Field((dict,), False, "the scenario's options"),
                 "ask": Field((bool,), False, "fork: ask the being the scenario's questions afterwards "
                                              "(by its own likelihood; default true)"),
                 "timeout": Field(Number, False, "world seconds it may take (default 900)")},
    "computer": {"on": Field((bool,), True, "its computer's connection to the internet: false switches it "
                                             "off for the session, true on again (docs/computer.md)")},
    "perturb": {"kind": Field((str,), True, "noise | amplify | foreign (brain/eval/perturbation.py)"),
                "stream": Field((str,), True, "vision | hearing | reading | memory"),
                "strength": Field(Number, False, "default 1.0"),
                "ticks": Field((int,), False, "how long it lasts, in ticks lived"),
                "seconds": Field(Number, False, "how long it lasts, in world seconds")},
    "measure": {"name": Field((str,), True, "a battery (brain/research/batteries.py)"),
                "args": Field((dict,), False, "the battery's arguments")},
    "marker": {"label": Field((str,), True, "what is marked"),
               "note": Field((str,), False, ""),
               "who": Field((str,), False, "a participant")},
    "prompt": {"text": Field((str,), True, "what the researcher is asked to do"),
               "who": Field((str,), False, "the participant who confirms")},
    "end": {"reason": Field((str,), False, "why it ended (default: done)")},
}

SCENARIO_CHOICES: Dict[Tuple[str, str], Tuple[str, ...]] = {
    ("mirror_mark", "mirror"): ("present", "covered"),
    ("mirror_mark", "mark"): ("visible", "sham"),
    ("mirror_mark", "start"): ("hall", "bed"),
    ("lookalike", "marked"): ("self", "other", "none"),
}


class ProtocolError(ValueError):
    """A protocol that cannot run, with every problem found in it."""

    def __init__(self, problems: Sequence[str], path: str = ""):
        self.problems = list(problems)
        self.path = path
        head = f"{path}: " if path else ""
        count = len(self.problems)
        super().__init__(f"{head}{count} problem{'s' if count != 1 else ''}:\n" +
                         "\n".join(f"  - {p}" for p in self.problems))


@dataclass
class Step:
    """One step of a protocol: its place in the file, what it does, and its fields."""

    index: int
    do: str
    args: Dict[str, Any]

    @property
    def where(self) -> str:
        """Where the step is, for problems and logs: ``steps[3] (say)``."""
        return f"steps[{self.index}] ({self.do})"

    def get(self, key: str, default: Any = None) -> Any:
        """The step's field ``key``, or ``default``."""
        return self.args.get(key, default)


@dataclass
class Protocol:
    """A protocol read and checked: its name and version, what it is for, whether the night
    may learn from it, its participants and steps, the seed and start time a fork lives it
    with, the file it came from and that file's SHA-256, and whether a fork's copy is kept
    and trained."""

    name: str
    version: str
    description: str
    learn: bool
    participants: List[Dict[str, str]]
    steps: List[Step]
    seed: int = 0
    start: str = "10:00"
    path: str = ""
    digest: str = ""                        # sha256 of the file as it was run
    keep: bool = False                      # a fork's copy is kept to run on again (--experiment)
    trains: bool = False                    # it trains the fork's brain: its optimizer state is copied
    #: Day learning (``brain/day_learning.py``) while it runs: None (not said) leaves the life's as it
    #: is and a fork's frozen; False freezes it (live: while its session is open, through the
    #: session's ``meta``); True lets a fork learn by day too (a study of day learning itself).
    day_learning: Optional[bool] = None

    @property
    def ident(self) -> str:
        """``name@version``, as sessions and studies name it."""
        return f"{self.name}@{self.version}"

    @property
    def title(self) -> str:
        """The session's title: its ``begin`` step's, else its name."""
        return str(self.steps[0].get("title", self.name)) if self.steps else self.name

    def role_of(self, name: str) -> str:
        """The role of participant ``name``, or ``""`` if they are not one."""
        return next((p["role"] for p in self.participants if p["name"] == name), "")

    def uses(self, do: str) -> bool:
        """Whether any step does ``do``."""
        return any(s.do == do for s in self.steps)


# ------------------------------------------------------------------ reading
def household_names() -> Tuple[str, ...]:
    """The names of the world's household (``world/people``); none when its file cannot be
    read."""
    try:
        from world.people import load_household

        return tuple(str(c.get("name")) for c in load_household(None).get("household", []) if c.get("name"))
    except Exception:  # noqa: BLE001 — without the world's file, no household is known
        return ()


def load(path, mode: Optional[str] = None) -> Protocol:
    """Read and check a protocol file; ``ProtocolError`` with every problem if it cannot run
    (``mode``: ``fork`` or ``live``, to check what only one of them can do)."""
    path = Path(path)
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise ProtocolError([f"cannot read it: {error.strerror or error}"], str(path)) from None
    return parse(raw.decode("utf-8", "replace"), str(path), mode=mode,
                 digest=hashlib.sha256(raw).hexdigest())


def parse(text: str, path: str = "", mode: Optional[str] = None, digest: str = "") -> Protocol:
    """Read and check a protocol's TOML ``text`` (``mode`` as for ``load``);
    ``ProtocolError`` with every problem found. ``digest`` is the SHA-256 of the file it
    came from (of ``text`` when not given)."""
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise ProtocolError([f"not valid TOML: {error}"], path) from None
    problems: List[str] = []
    protocol = _build(data, problems)
    problems += check(protocol, mode)
    if problems:
        raise ProtocolError(problems, path)
    protocol.path = path
    protocol.digest = digest or hashlib.sha256(text.encode("utf-8")).hexdigest()
    return protocol


def _build(data: Dict[str, Any], problems: List[str]) -> Protocol:
    """The protocol's sections read into a ``Protocol``, adding every problem found to
    ``problems`` (a field in the wrong form is still read as best it can be, so the rest can
    be checked too); ``check`` looks at the protocol as a whole afterwards."""
    unknown = sorted(set(data) - {"protocol", "participants", "steps"})
    if unknown:
        problems.append(f"unknown section{'s' if len(unknown) > 1 else ''} {unknown}: a protocol has "
                        f"[protocol], [[participants]] and [[steps]]")
    meta = data.get("protocol")
    if not isinstance(meta, dict):
        problems.append("no [protocol] table: it needs name, version, description and learn")
        meta = {}
    known = {"name", "version", "description", "learn", "seed", "start", "keep", "trains", "day_learning"}
    for key in sorted(set(meta) - known):
        problems.append(f"protocol.{key} is not a protocol field (they are {sorted(known)})")
    name = meta.get("name")
    if not isinstance(name, str) or not NAME.match(name or ""):
        problems.append("protocol.name must be a short lowercase name: letters, digits, - _ . "
                        f"(got {name!r})")
    version = meta.get("version")
    if isinstance(version, (int, float)) and not isinstance(version, bool):
        version = str(version)
    if not isinstance(version, str) or not version.strip():
        problems.append("protocol.version must be given (a string such as \"1\"): a changed protocol "
                        "gets a new version, so results say which one they came from")
    description = meta.get("description", "")
    if not isinstance(description, str) or not description.strip():
        problems.append("protocol.description must say what the protocol is for")
    learn = meta.get("learn", True)              # the owner's decision: learned from by default
    if not isinstance(learn, bool):
        problems.append("protocol.learn must be true or false: whether the night may learn from "
                        "this session (docs/research/contract.md §4; default true)")
    seed = meta.get("seed", 0)
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        problems.append(f"protocol.seed must be a whole number ≥ 0 (got {seed!r})")
    start = meta.get("start", "10:00")
    if not isinstance(start, str) or not CLOCK.match(start):
        problems.append(f"protocol.start must be a time of day, HH:MM (got {start!r})")
    keep, trains = meta.get("keep", False), meta.get("trains", False)
    if not isinstance(keep, bool):
        problems.append("protocol.keep must be true or false: whether the fork's copy of the life is kept "
                        "after the run, to run on again (default false: it is deleted once its rows are safe)")
    if not isinstance(trains, bool):
        problems.append("protocol.trains must be true or false: whether it trains the fork's brain, so its "
                        "copy needs the checkpoint's optimizer state (default false)")
    day_learning = meta.get("day_learning")
    if day_learning is not None and not isinstance(day_learning, bool):
        problems.append("protocol.day_learning must be true or false: false freezes the day learning while it "
                        "runs (brain/day_learning.py); true lets a fork learn by day too (default: the life's "
                        "as it is, a fork's frozen)")

    participants = data.get("participants", [])
    people: List[Dict[str, str]] = []
    if not isinstance(participants, list):
        problems.append("participants must be [[participants]] tables (name, role)")
        participants = []
    for index, entry in enumerate(participants):
        where = f"participants[{index}]"
        if not isinstance(entry, dict):
            problems.append(f"{where} must be a table with name and role")
            continue
        for key in sorted(set(entry) - {"name", "role"}):
            problems.append(f"{where}.{key} is not a participant field (name, role)")
        who, role = entry.get("name"), entry.get("role")
        if not isinstance(who, str) or not who.strip():
            problems.append(f"{where}.name must be the person's name as the world knows them")
            continue
        if role not in ROLES:
            problems.append(f"{where} ({who}): role must be one of {list(ROLES)} (got {role!r})")
            continue
        if any(p["name"] == who for p in people):
            problems.append(f"{where}: {who} is listed twice")
            continue
        people.append({"name": who.strip(), "role": role})

    raw_steps = data.get("steps")
    steps: List[Step] = []
    if not isinstance(raw_steps, list) or not raw_steps:
        problems.append("no [[steps]]: a protocol is a begin, what happens, and an end")
        raw_steps = []
    for index, entry in enumerate(raw_steps):
        if not isinstance(entry, dict):
            problems.append(f"steps[{index}] must be a table with do = ...")
            continue
        do = entry.get("do")
        if do not in STEPS:
            problems.append(f"steps[{index}]: do = {do!r} is not a step; steps are {list(STEPS)}")
            continue
        args = {k: v for k, v in entry.items() if k != "do"}
        fields = STEPS[do]
        step = Step(index, do, args)
        if do in DELEGATED:                     # its fields are checked by its own module (check)
            steps.append(step)
            continue
        for key in sorted(set(args) - set(fields)):
            problems.append(f"{step.where}: {key!r} is not one of its fields ({', '.join(fields) or 'none'})")
        for key, spec in fields.items():
            if key not in args:
                if spec.required:
                    problems.append(f"{step.where}: {key} is required ({spec.help})")
                continue
            value = args[key]
            if isinstance(value, bool) and bool not in spec.kinds:
                problems.append(f"{step.where}: {key} must be {_kinds(spec.kinds)}, not {value!r}")
            elif not isinstance(value, spec.kinds):
                problems.append(f"{step.where}: {key} must be {_kinds(spec.kinds)}, not {value!r}")
        steps.append(step)
    # Built whatever was wrong above, so that the steps are checked too: every problem at once.
    return Protocol(name=name if isinstance(name, str) else "", version=str(version or "").strip(),
                    description=str(description), learn=learn if isinstance(learn, bool) else True,
                    participants=people, steps=steps, seed=seed if isinstance(seed, int) else 0,
                    start=start if isinstance(start, str) else "10:00", keep=keep is True, trains=trains is True,
                    day_learning=day_learning if isinstance(day_learning, bool) else None)


#: Steps whose fields their own module checks (``check``): the household's.
DELEGATED = ("household",)


def _kinds(kinds: tuple) -> str:
    names = {str: "text", int: "a whole number", float: "a number", bool: "true or false", dict: "a table",
             list: "a list"}
    return " or ".join(dict.fromkeys(names.get(k, k.__name__) for k in kinds))


def check(protocol: Protocol, mode: Optional[str] = None) -> List[str]:
    """Every problem with a protocol that parsed: its order, who speaks, what each step
    names. ``mode``: also what ``fork`` or ``live`` cannot do."""
    from world.live_scenarios import names as scenario_names, options_of

    from ..eval.perturbation import KINDS, STREAMS
    from .batteries import BATTERIES

    problems: List[str] = []
    steps = protocol.steps
    if steps and steps[0].do != "begin":
        problems.append("the first step must be do = \"begin\" (it opens the research session)")
    if steps and steps[-1].do != "end":
        problems.append("the last step must be do = \"end\" (it closes the research session)")
    for do in ("begin", "end"):
        extra = [s.index for s in steps if s.do == do]
        if len(extra) > 1:
            problems.append(f"do = \"{do}\" appears {len(extra)} times (steps {extra}); a protocol is one session")
    household = household_names()
    people = {p["name"] for p in protocol.participants}
    for person in protocol.participants:
        if person["name"] in household and person["role"] != "household":
            problems.append(f"participant {person['name']} is one of the house's people: give the role "
                            f"\"household\", or another name for a visitor")
    speakers = people | set(household)
    scenarios = scenario_names()
    for step in steps:
        a = step.args
        if step.do == "wait":
            given = [k for k in ("seconds", "ticks") if k in a]
            if len(given) != 1:
                problems.append(f"{step.where}: give seconds or ticks (one of them)")
            elif not _positive(a[given[0]]):
                problems.append(f"{step.where}: {given[0]} must be more than 0")
        elif step.do == "say":
            who, text = a.get("who"), a.get("text")
            if isinstance(who, str) and who not in speakers:
                problems.append(f"{step.where}: {who!r} is not a participant nor one of the household "
                                f"({', '.join(sorted(speakers)) or 'none listed'}); add them to [[participants]]")
            if isinstance(text, str) and not text.strip():
                problems.append(f"{step.where}: text is empty")
            if isinstance(text, str) and len(text) > MAX_SAY:
                problems.append(f"{step.where}: text is {len(text)} characters; the world carries {MAX_SAY}")
            if "timeout" in a and not _positive(a["timeout"]):
                problems.append(f"{step.where}: timeout must be more than 0 seconds")
        elif step.do == "scenario":
            name = a.get("name")
            if isinstance(name, str) and name not in scenarios:
                problems.append(f"{step.where}: no scenario {name!r}; there are {scenarios}")
            elif isinstance(name, str):
                allowed = options_of(name)
                for key, value in (a.get("args") or {}).items():
                    if key not in allowed:
                        problems.append(f"{step.where}: {name} takes {sorted(allowed)}, not {key!r}")
                    elif (name, key) in SCENARIO_CHOICES and value not in SCENARIO_CHOICES[(name, key)]:
                        problems.append(f"{step.where}: {name}.{key} is one of "
                                        f"{list(SCENARIO_CHOICES[(name, key)])}, not {value!r}")
                    elif key == "minutes" and not _positive(value):
                        problems.append(f"{step.where}: {name}.minutes must be more than 0")
                    elif key == "companion" and value and value not in household:
                        problems.append(f"{step.where}: the film's companion is one of the household "
                                        f"({', '.join(household)}), not {value!r}")
            if "timeout" in a and not _positive(a["timeout"]):
                problems.append(f"{step.where}: timeout must be more than 0 seconds")
        elif step.do == "perturb":
            if a.get("kind") is not None and a.get("kind") not in KINDS:
                problems.append(f"{step.where}: kind must be one of {list(KINDS)}, not {a.get('kind')!r}")
            if a.get("stream") is not None and a.get("stream") not in STREAMS:
                problems.append(f"{step.where}: stream must be one of {list(STREAMS)}, not {a.get('stream')!r}")
            given = [k for k in ("ticks", "seconds") if k in a]
            if len(given) != 1:
                problems.append(f"{step.where}: give ticks or seconds (one of them): how long it lasts")
            elif not _positive(a[given[0]]):
                problems.append(f"{step.where}: {given[0]} must be more than 0")
            if "strength" in a and not _positive(a["strength"]):
                problems.append(f"{step.where}: strength must be more than 0")
            if mode == "live":
                problems.append(f"{step.where}: a live protocol cannot perturb — the life's research API "
                                f"does not reach inside its brain, by design; run it with --fork")
        elif step.do == "measure":
            name = a.get("name")
            if isinstance(name, str) and name not in BATTERIES:
                problems.append(f"{step.where}: no measure {name!r}; there are {list(BATTERIES)}")
            elif isinstance(name, str):
                unknown = sorted(set(a.get("args") or {}) - set(BATTERIES[name].args))
                if unknown:
                    problems.append(f"{step.where}: {name} takes {sorted(BATTERIES[name].args)}, not {unknown}")
        elif step.do == "household":
            # The household's own check (world/household_control.py), each problem named by its step.
            for problem in household_control.check_step(a, household):
                problems.append(f"{step.where}: {problem.removeprefix('household: ')}")
        elif step.do in ("marker", "prompt"):
            who = a.get("who")
            if isinstance(who, str) and who and who not in people:
                problems.append(f"{step.where}: {who!r} is not a participant")
            text = a.get("label" if step.do == "marker" else "text")
            if isinstance(text, str) and not text.strip():
                problems.append(f"{step.where}: {'label' if step.do == 'marker' else 'text'} is empty")
    left = _household_left(steps)
    if left is not None:
        problems.append(f"{left.where}: the household is left {left.get('mode')!r} when the protocol ends: "
                        f"set it back with do = \"household\", mode = \"normal\" (everyone) before the end step")
    if mode is not None and mode not in MODES:
        problems.append(f"mode must be one of {MODES}")
    return problems


def _household_left(steps: Sequence[Step]) -> Optional[Step]:
    """The household step whose mode would outlast the protocol, or None: the last one
    must set ``normal`` for everyone."""
    last = next((s for s in reversed(steps) if s.do == "household"), None)
    if last is None:
        return None
    everyone = last.get("people") in (None, "all", ["all"])
    return None if last.get("mode") == "normal" and everyone else last


def _positive(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0


# ------------------------------------------------------------------ smoke runs
#: The smallest settings of each measure: a smoke run checks a protocol runs, nothing more.
SMOKE_ARGS: Dict[str, Dict[str, Any]] = {
    "awareness": {"null_draws": 19},
    "selfother": {"per_structure": 2, "draws": 20},
    "improvement": {"n": 3},
    "drift": {"texts": ["hello", "who are you", "it is late", "a red ball"]},
    "memory": {"quick": True},
    "embodied": {"episodes": 2},
    "practice": {"count": 4},
    "selfstate": {"draws": 8, "permutations": 50},
    "objectives": {"steps": 1, "sample": 1 << 12},
    "lesions": {"parts": ["language_cortex", "insula"], "probes": ["read", "feel"], "beings": 2, "ticks": 8,
                "draws": 50, "permutations": 50},
}


def smoke(protocol: Protocol, factor: float = 0.05) -> Protocol:
    """The same protocol at ``factor`` of its length (waits, perturbations, a scenario's
    minutes, how long a reply is waited for) with every measure at its smallest. Its
    version says so (``<version>+smoke``) in every row: a smoke run is never a result."""
    import copy

    out = copy.deepcopy(protocol)
    out.version = f"{protocol.version}+smoke"
    for step in out.steps:
        a = step.args
        for key in ("seconds", "ticks"):
            if step.do in ("wait", "perturb") and key in a:
                scaled = a[key] * factor
                a[key] = max(int(round(scaled)), 1) if key == "ticks" else max(scaled, 0.2)
        if step.do == "say":
            a["timeout"] = max(float(a.get("timeout", 30.0)) * factor, 3.0)
        if step.do == "scenario" and "minutes" in (a.get("args") or {}):
            a["args"] = {**a["args"], "minutes": max(float(a["args"]["minutes"]) * factor, 0.05)}
        if step.do == "measure":
            a["args"] = {**(a.get("args") or {}), **SMOKE_ARGS.get(a["name"], {})}
        if step.do == "begin":
            a["notes"] = (str(a.get("notes", "")) + f" [smoke run: x{factor:g} of its length, every "
                          f"measure at its smallest: checks that it runs, not a result]").strip()
    return out


# ------------------------------------------------------------------ running
@dataclass
class Outcome:
    """What a run did: the session, the experiment (a fork's), each step's result."""

    protocol: str
    mode: str
    session: str = ""
    experiment: str = ""
    run: int = 0
    steps: List[Dict[str, Any]] = field(default_factory=list)
    measures: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    scenarios: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    record: str = ""
    verified: str = ""
    seconds: float = 0.0
    stopped: str = ""                       # why the session ended before its end step (welfare)

    def lines(self) -> List[str]:
        """What happened, as lines for a person: the session, each step, the measures and
        scenarios, the record."""
        out = [f"{self.protocol} ({self.mode}): session {self.session or '-'}"
               + (f", experiment {self.experiment} run {self.run}" if self.experiment else "")
               + f", {len(self.steps)} steps in {self.seconds:.1f}s"]
        if self.stopped:
            out.append(f"  STOPPED: its session was ended ({self.stopped}); nothing more was asked of it")
        for step in self.steps:
            out.append(f"  {step['index']:>2} {step['do']:9s} {step.get('said', '')}")
        for name, data in self.measures.items():
            out.append(f"  measure {name}: {json.dumps(data.get('summary'), default=str)}")
        for name, data in self.scenarios.items():
            out.append(f"  scenario {name}: {json.dumps(data.get('summary'), default=str)}")
        if self.record:
            out.append(f"  record {self.record}: {self.verified}")
        return out


Confirm = Callable[[str, str], str]


def seed_all(seed: int) -> None:
    """Every draw in this process, from one number: Python's, NumPy's and torch's."""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed % (2 ** 32))
    except ImportError:                                     # pragma: no cover
        pass
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:                                     # pragma: no cover
        pass


def step_seed(seed: int, index: int) -> int:
    """Each step's own seed: what a step draws does not depend on what came before it."""
    return int(hashlib.sha256(f"{seed}:{index}".encode()).hexdigest()[:8], 16)


def run(protocol: Protocol, target, confirm: Optional[Confirm] = None,
        log: Callable[[str], None] = print) -> Outcome:
    """Run ``protocol`` on ``target`` (``brain/research/targets.py``: a fork or the live
    life), step by step, every step's rows written. An error ends the session with the
    reason and is raised again. A session ended from outside (a welfare rule: reason
    ``welfare``) stops the run at once: it returns with ``stopped`` set to the reason."""
    from .targets import SessionEnded

    problems = check(protocol, target.mode)
    preflight = getattr(target, "problems", None)
    if callable(preflight):
        problems += preflight(protocol)
    if protocol.uses("prompt") and confirm is None:
        problems.append("it has prompt steps, and no one to confirm them: run it at a terminal, or "
                        "pass --yes to confirm each prompt as it comes")
    if problems:
        raise ProtocolError(problems, protocol.path)
    began = time.monotonic()
    outcome = Outcome(protocol=protocol.ident, mode=target.mode)
    sid = ""
    seed_all(protocol.seed)
    target.open(protocol)
    outcome.experiment, outcome.run = target.experiment_id, target.run_number
    checked = getattr(target, "check", None) or (lambda sid: None)
    step = None
    household_set = False                   # a household mode is in force that the protocol set
    try:
        for step in protocol.steps:
            if sid:
                checked(sid)                    # between steps: is its session still open?
            seed_all(step_seed(protocol.seed, step.index))
            entry: Dict[str, Any] = {"index": step.index, "do": step.do}
            log(f"[protocol] {step.index:>2} {step.do} " + _brief(step))
            if step.do == "begin":
                sid = target.begin(protocol, step)
                outcome.session = sid
                entry["said"] = sid
            elif step.do == "end":
                target.step_row(protocol, step)
                target.end(sid, str(step.get("reason") or "done"))
                sid = ""
            else:
                target.step_row(protocol, step)
                if step.do == "household":
                    household_set = True
                entry.update(_do(protocol, step, target, confirm, outcome) or {})
                if step.do == "household":
                    household_set = _household_left([step]) is not None
                checked(sid)
            outcome.steps.append(entry)
    except SessionEnded as ended:
        sid = ""                                # ended already: by welfare, or by hand
        outcome.stopped = ended.reason
        log(f"[protocol] stopped: {ended}")
        try:
            target.write("protocol.step", {"protocol": protocol.ident,
                                           "index": step.index if step is not None else -1,
                                           "do": "stopped", "reason": ended.reason, "session": ended.sid})
        except Exception as again:  # noqa: BLE001 — the stop stands; the row is a courtesy
            log(f"[protocol] could not write the stop: {again}")
        if household_set:
            _household_back(protocol, target, f"the session was ended ({ended.reason})", log)
    except BaseException as error:
        if household_set:
            _household_back(protocol, target, f"{type(error).__name__}: {error}", log)
        if sid:
            try:
                target.write("protocol.step", {"protocol": protocol.ident, "index": -1, "do": "error",
                                               "error": f"{type(error).__name__}: {error}"})
                target.end(sid, f"error: {type(error).__name__}: {error}"[:300])
            except Exception as again:  # noqa: BLE001 — the first error is the one to raise
                log(f"[protocol] could not end the session after the error: {again}")
        raise
    finally:
        outcome.seconds = round(time.monotonic() - began, 3)
        target.close()
    outcome.record, outcome.verified = target.record_place, target.verified
    return outcome


def _household_back(protocol: Protocol, target, why: str, log: Callable[[str], None]) -> None:
    """A run that stopped early puts back the household it set (``normal``: they walk back,
    as on any day), so no one is kept out of the room or the house after the protocol;
    best effort, said."""
    step = Step(-1, "household", {"mode": "normal"})
    try:
        target.household(protocol, step, why=f"the protocol stopped early: {why}"[:300])
        log("[protocol] the household is back to normal")
    except Exception as error:  # noqa: BLE001 — the stop or the first error is what counts
        log(f"[protocol] could not put the household back to normal: {error}")


def _brief(step: Step) -> str:
    """A step in a few words, for the log as it begins."""
    a = step.args
    if step.do == "household":
        return f"{a.get('mode')}" + (f" ({a.get('people')})" if a.get("people") not in (None, "all") else "") \
            + (f" out of the {a.get('room')}" if a.get("room") else "") + (", at once" if a.get("immediate") else "")
    if step.do == "say":
        return f"{a.get('who')}: {a.get('text')!r}"
    if step.do in ("scenario", "measure"):
        return str(a.get("name"))
    if step.do == "computer":
        return "its computer's connection " + ("on" if a.get("on") else "off")
    if step.do == "perturb":
        return f"{a.get('kind')} into {a.get('stream')}"
    if step.do == "wait":
        return f"{a.get('seconds', '')}{' s' if 'seconds' in a else ''}{a.get('ticks', '')}{' ticks' if 'ticks' in a else ''}"
    if step.do in ("marker", "begin"):
        return repr(a.get("label", a.get("title", "")))
    if step.do == "prompt":
        return repr(a.get("text"))
    return ""


def _do(protocol: Protocol, step: Step, target, confirm: Optional[Confirm],
        outcome: Outcome) -> Optional[Dict[str, Any]]:
    """Carry out one step on ``target`` (``begin`` and ``end`` are the runner's own).
    Returns what the step said, for the outcome (``None`` when it says nothing); a prompt
    answered ``abort`` raises ``KeyboardInterrupt``."""
    a = step.args
    if step.do == "wait":
        target.wait(seconds=a.get("seconds"), ticks=a.get("ticks"))
        return None
    if step.do == "say":
        reply = target.say(a["who"], a["text"], reply=bool(a.get("reply", True)),
                           timeout=float(a.get("timeout", 30.0)), leave=bool(a.get("leave", False)))
        return {"said": f"{a['who']}: {a['text']!r} -> {reply!r}" if reply is not None else ""}
    if step.do == "household":
        data = target.household(protocol, step)
        return {"said": _household_said(data)}
    if step.do == "computer":
        # Its step row (written as the step began) is what the life's computer sees.
        return {"said": "its computer's connection is " + ("on" if a["on"] else "off")}
    if step.do == "scenario":
        data = target.scenario(a["name"], dict(a.get("args") or {}), ask=bool(a.get("ask", True)),
                               timeout=float(a.get("timeout", 900.0)), seed=step_seed(protocol.seed, step.index))
        outcome.scenarios[_key(outcome.scenarios, a["name"])] = data
        return {"said": json.dumps(data.get("summary"), default=str)}
    if step.do == "perturb":
        target.perturb(a["kind"], a["stream"], float(a.get("strength", 1.0)),
                       ticks=a.get("ticks"), seconds=a.get("seconds"),
                       seed=step_seed(protocol.seed, step.index))
        return None
    if step.do == "measure":
        data = target.measure(a["name"], dict(a.get("args") or {}), seed=step_seed(protocol.seed, step.index))
        outcome.measures[_key(outcome.measures, a["name"])] = data
        return {"said": json.dumps(data.get("summary"), default=str)}
    if step.do == "marker":
        target.mark(a["label"], str(a.get("note", "")), str(a.get("who", "")))
        return None
    if step.do == "prompt":
        began = time.monotonic()
        answer = confirm(a["text"], str(a.get("who", "")))
        target.write("protocol.step", {"protocol": protocol.ident, "index": step.index, "do": "prompt",
                                       "phase": "confirmed", "text": a["text"], "answer": answer,
                                       "waited": round(time.monotonic() - began, 3)},
                     who=str(a.get("who", "")))
        if answer == "abort":
            raise KeyboardInterrupt(f"the prompt at step {step.index} was answered abort")
        return {"said": answer}
    raise AssertionError(step.do)                           # pragma: no cover — checked above


def _household_said(data: Dict[str, Any]) -> str:
    """A household step's result at a glance: the mode now, and who is where."""
    people = (data.get("household") or {}).get("people") or {}
    where = ", ".join(f"{name} {'in the ' + str(p.get('zone')) if p.get('present') else 'away'}"
                      for name, p in sorted(people.items()))
    return f"household {(data.get('household') or {}).get('mode', data.get('mode'))}" + (f": {where}" if where else "")


def _key(taken: Dict[str, Any], name: str) -> str:
    if name not in taken:
        return name
    number = 2
    while f"{name}#{number}" in taken:
        number += 1
    return f"{name}#{number}"


# ------------------------------------------------------------------ the CLI
def confirm_at_terminal(text: str, who: str) -> str:
    """A prompt shown to the researcher: Enter when done, ``skip`` or ``abort``."""
    head = f"[{who}] " if who else ""
    try:
        typed = input(f"\n>>> {head}{text}\n    Enter when done (or type skip / abort): ").strip().lower()
    except EOFError:
        return "abort"
    return typed if typed in ("skip", "abort") else "done"


def auto_confirm(text: str, who: str) -> str:
    """Every prompt confirmed as it comes (``--yes``): printed, and answered ``auto``."""
    print(f">>> {f'[{who}] ' if who else ''}{text}  (confirmed: --yes)")
    return "auto"


def _common(parser: argparse.ArgumentParser) -> None:
    """The options ``run`` and ``battery`` share: the life's files, and where and how forks
    are made."""
    group = parser.add_argument_group("the life's files (forks copy them; nothing there is written)")
    group.add_argument("--checkpoint", type=Path, default=Path("checkpoints/life.pt"))
    group.add_argument("--state", type=Path, default=None, help="default: <checkpoint dir>/world.state")
    group.add_argument("--journal", type=Path, default=None,
                       help="default: corpora/text/learned/journal.txt")
    group.add_argument("--workspace", type=Path, default=None, help="default: workspace")
    group.add_argument("--corpora", type=Path, default=None,
                       help="text measures may read passages from (read-only; default none: only "
                            "what the Mind has)")
    from .fork import EXPERIMENTS_ENV, KEEP_FORKS, default_experiments

    fork = parser.add_argument_group("forks")
    fork.add_argument("--experiments", type=Path, default=default_experiments(),
                      help=f"where forks are made (default ${EXPERIMENTS_ENV}, else experiments/ here)")
    fork.add_argument("--experiment", default=None, help="run on this experiment's fork again")
    fork.add_argument("--keep-forks", type=int, default=KEEP_FORKS,
                      help="of the kept forks (--keep), the newest that keep their copy of the life (~40 GB "
                           "each); older ones are freed when a run ends, their records kept (default %(default)s)")
    fork.add_argument("--save-timeout", type=float, default=60.0,
                      help="seconds to wait for the running life (--life, with the research token) to save "
                           "itself before its fork is copied, so the fork knows its day so far; past it, or "
                           "with 0, the fork is of its last save, and its rows say so (default %(default)s)")
    fork.add_argument("--record-socket", default=None,
                      help="the record's writer a fork's finished record is sent to, so it reaches the "
                           "research side (<record>/experiments/<id>/; default $HBP_RECORD_SOCKET; '' for "
                           "never)")
    fork.add_argument("--device", default="cpu", help="where a fork's brain runs (default cpu)")
    fork.add_argument("--world", dest="fork_world", default="reference",
                      help="a fork's world: reference (in this process; default), godot (a Godot "
                           "world started on a free port) or ws://host:port/ws (one served for it)")
    fork.add_argument("--fork-admin-token-file", type=Path, default=None,
                      help="the admin token of a fork's world given as ws://")
    fork.add_argument("--library", type=Path, default=None, help="films for a fork's reference world")
    fork.add_argument("--owner", default="Owner", help="its owner's name in the world, as the life's --owner")


def build_parser() -> argparse.ArgumentParser:
    """The command line's parser: ``validate``, ``list``, ``run``, ``battery`` and
    ``measures``."""
    parser = argparse.ArgumentParser(prog="python -m brain.research.protocol",
                                     description="Protocols: run what researchers do with the entity.")
    sub = parser.add_subparsers(dest="command", required=True)
    check_ = sub.add_parser("validate", help="check protocol files; nothing runs")
    check_.add_argument("files", nargs="+", type=Path)
    check_.add_argument("--mode", choices=MODES, default=None, help="also check what this mode can do")
    listing = sub.add_parser("list", help="the protocols in a folder")
    listing.add_argument("folder", nargs="?", type=Path, default=PROTOCOLS)
    runner = sub.add_parser("run", help="run a protocol on a fork or on the live life")
    runner.add_argument("file", type=Path)
    how = runner.add_mutually_exclusive_group()
    how.add_argument("--fork", action="store_true",
                     help="on a copy of the life, in a world of its own (the default)")
    how.add_argument("--live", action="store_true", help="on the running life, through its research API")
    runner.add_argument("--yes", action="store_true", help="confirm every prompt as it comes")
    runner.add_argument("--smoke", action="store_true",
                        help="a twentieth of its length, every measure at its smallest: checks that it "
                             "runs (its rows say +smoke), never a result")
    runner.add_argument("--json", type=Path, default=None, help="also write what happened here")
    runner.add_argument("--keep", action="store_true",
                        help="a fork: keep its copy of the life after the run, to run on again (--experiment); "
                             "without it (or keep = true in the protocol) the copy is deleted once the run's "
                             "rows are safe")
    live = runner.add_argument_group("--live")
    live.add_argument("--life", default="http://127.0.0.1:8080",
                      help="the life's page server (a fork asks it to save itself first: --save-timeout)")
    live.add_argument("--token", default="", help="the research token (else --token-file)")
    live.add_argument("--token-file", type=Path, default=None,
                      help="default: $RESEARCH_TOKEN, else research/.token")
    live.add_argument("--live-world", default="", help="the life's world (ws://worldpc:8800), for "
                                                      "scenarios and say")
    live.add_argument("--admin-token-file", type=Path, default=None,
                      help="the life's world's admin token (else $WORLD_ADMIN_TOKEN)")
    live.add_argument("--lent-admin-token-file", type=Path, default=None,
                      help="the owner's admin token lent to this run as the life's account: its own "
                           "file, 0600; read once and deleted, let go after the last step that speaks "
                           "to the world (docs/operations.md, section 7)")
    _common(runner)
    battery = sub.add_parser("battery", help="the standard battery on a fork of the newest checkpoint, "
                                             "its measures written into the life's record")
    battery.add_argument("--only", nargs="*", default=None, help="these measures (default: the standard battery)")
    battery.add_argument("--life", default="http://127.0.0.1:8080")
    battery.add_argument("--token", default="")
    battery.add_argument("--token-file", type=Path, default=None)
    battery.add_argument("--record", type=Path, default=Path("research"),
                         help="the life's record, written directly when the life is not running")
    battery.add_argument("--window", default="01:00-05:00", help="the night: never run inside it")
    battery.add_argument("--until", default="00:30",
                         help="no measure begins after this time (local, HH:MM): it never runs into the night")
    battery.add_argument("--threads", type=int, default=0,
                         help="CPU threads its brain may use (default: as the process has them)")
    battery.add_argument("--seed", type=int, default=0)
    battery.add_argument("--keep", type=int, default=0,
                         help="battery experiments whose record and results are kept: 0 (the default) every one, "
                              "N only the newest N (each one's copy of the life is freed once its rows are safe, "
                              "whatever this says)")
    _common(battery)
    sub.add_parser("measures", help="the measures a protocol can name")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """The command line (the module docstring)."""
    args = build_parser().parse_args(argv)
    if args.command == "validate":
        bad = 0
        for path in args.files:
            try:
                protocol = load(path, mode=args.mode)
            except ProtocolError as error:
                print(error)
                bad += 1
                continue
            print(f"{path}: ok — {protocol.ident}, {len(protocol.steps)} steps, "
                  f"learn={str(protocol.learn).lower()}")
        return 1 if bad else 0
    if args.command == "list":
        for path in sorted(Path(args.folder).glob("*.toml")):
            try:
                protocol = load(path)
                print(f"{path.name:32s} {protocol.ident:28s} {protocol.description.strip().splitlines()[0]}")
            except ProtocolError as error:
                print(f"{path.name:32s} INVALID ({len(error.problems)} problems)")
        return 0
    if args.command == "measures":
        from .batteries import describe

        print("\n".join(describe()))
        return 0
    from . import targets

    if args.command == "battery":
        return targets.battery_command(args)
    try:
        protocol = load(args.file, mode="live" if args.live else "fork")
    except ProtocolError as error:
        print(error)
        return 2
    if args.smoke:
        protocol = smoke(protocol)
    confirm = auto_confirm if args.yes else (confirm_at_terminal if sys.stdin and sys.stdin.isatty() else None)
    if not args.live:
        print(f"[protocol] on a fork of {args.checkpoint}" + ("" if args.fork else
              " (the default: --live runs it on the living entity)"))
    from .client import ResearchAPIError
    from .record import ParticipantRefused, ResearchPaused

    try:
        target = targets.live_target(args) if args.live else targets.fork_target(args, protocol)
        outcome = run(protocol, target, confirm=confirm)
    except ProtocolError as error:
        print(error)
        return 2
    except (ResearchPaused, ParticipantRefused) as error:
        print(f"refused: {error}")
        return 1
    except ResearchAPIError as error:
        if error.status in (403, 423):          # the welfare pause, a withdrawn participant
            print(f"refused: {error.message}")
            return 1
        raise
    print("\n".join(outcome.lines()))
    if args.json:
        args.json.write_text(json.dumps(outcome.__dict__, indent=1, default=str))
    return 1 if outcome.stopped else 0


if __name__ == "__main__":
    sys.exit(main())
