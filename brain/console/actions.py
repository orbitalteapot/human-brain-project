"""What the console may ask for: a fixed list of ``./hbp`` commands, each with its arguments checked.

The console's page runs nothing itself. The manager (``manager.py``) takes a request naming
one of ``ACTIONS`` with its arguments, checks every argument against that action's rules
(``Arg``: a choice from a fixed set, a name, a number in a range, a flag), and only then makes
the ``./hbp`` command line from them (``command``), as a list of words that is never passed
to a shell. There is no way to send a command, a path or a word that the rules did not
produce: anything else is refused, saying why (``Refused``).

Each action needs two steps from the page: ``propose`` (checked, its command and what it will
do shown, a confirmation id given) and ``confirm`` (that id, and for the actions that cannot be
taken back without a cost, ``typed``: the word the page asks the owner to type). Every step is
written to the console's log (``Log``: ``HBP_HOME/console/actions.jsonl``, owner-only, one JSON
line each, never rewritten), and the decision and its outcome to the research record as the
owner's (``brain/console/record.py``, through ``./hbp owner``, as ``./hbp resume`` and ``./hbp
trip`` write theirs).
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import secrets
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .. import placement as P

#: How long a proposal waits for its confirmation, in seconds.
CONFIRM_SECONDS = 300.0
#: A rented machine for a trip: USER@HOST, as ./hbp trip out takes it.
USER_HOST = re.compile(r"^[a-z_][a-z0-9_-]{0,31}@[A-Za-z0-9][A-Za-z0-9.-]{0,252}$")
#: A change of the self-change gate's (``./hbp changes``): its id.
CHANGE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
#: A brain preset's name (``brain/config.py``'s PRESETS).
PRESET = re.compile(r"^[a-z0-9][a-z0-9-]{0,39}$")
#: A time on the house's clock for ``trip out --until``: ``08:00`` or ``2027-01-10 08:00``.
UNTIL = re.compile(r"^(\d{4}-\d{2}-\d{2} )?\d{2}:\d{2}$")
#: The nightly backup's machine and folder, as ``./hbp backup --schedule nightly --to`` takes it (``brain/backup.py``
#: ``parse_target``): [USER@]HOST:PATH, no ``..``, nothing that could be an option.
BACKUP_TO = re.compile(r"^(?!.*\.\.)([a-z_][a-z0-9_-]{0,31}@)?[A-Za-z0-9][A-Za-z0-9.-]{0,252}:[A-Za-z0-9._/~-]{1,200}$")
#: The folder full backups go to: absolute, no ``..``.
FOLDER = re.compile(r"^(?!.*\.\.)/[A-Za-z0-9._/-]{1,200}$")
#: A full backup's name in that folder (``./hbp backup --list``), and a night of the nightly backup.
FULL_BACKUP = re.compile(r"^hbp-\d{4}-\d{2}-\d{2}(-\d{6})?$")
NIGHT = re.compile(r"^\d{4}-\d{2}-\d{2}(\.\d{1,3})?$")


class Refused(ValueError):
    """A request the console does not take: the message says why, in words."""


@dataclass
class Arg:
    """One argument of an action: its ``kind`` (``choice`` from ``choices``, ``choices``: a list of
    them, each once; ``name`` matching ``pattern``, ``int`` or ``float`` within ``low``..``high``,
    ``flag``), whether it is ``required``, and what it is in words."""

    kind: str
    words: str
    required: bool = False
    choices: Tuple[str, ...] = ()
    pattern: Optional[re.Pattern] = None
    low: float = 0.0
    high: float = 0.0

    def check(self, name: str, value):
        """``value`` as this argument takes it, or ``Refused`` saying why."""
        if value is None or value == "":
            if self.required:
                raise Refused(f"{name}: {self.words} is needed")
            return None
        if self.kind == "flag":
            if value is not True and value is not False:
                raise Refused(f"{name}: true or false")
            return value
        if self.kind == "choices":
            if not isinstance(value, list) or not value or len(value) > len(self.choices) or \
                    len(set(map(str, value))) != len(value) or any(v not in self.choices for v in value):
                raise Refused(f"{name}: some of {', '.join(self.choices)}, each once")
            return list(value)
        if self.kind in ("int", "float"):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise Refused(f"{name}: a number")
            if self.kind == "int" and int(value) != value:
                raise Refused(f"{name}: a whole number")
            if not self.low <= value <= self.high:
                raise Refused(f"{name}: from {self.low:g} to {self.high:g}")
            return int(value) if self.kind == "int" else float(value)
        if not isinstance(value, str) or len(value) > 256:
            raise Refused(f"{name}: text")
        if self.kind == "choice":
            if value not in self.choices:
                raise Refused(f"{name}: one of {', '.join(self.choices)}")
            return value
        if self.kind == "name":
            if not self.pattern.match(value):
                raise Refused(f"{name}: {self.words} ({self.pattern.pattern})")
            return value
        raise Refused(f"{name}: not an argument this action takes")


@dataclass
class Action:
    """One thing the console may ask for: its ``args``, the ``./hbp`` words they make
    (``build``), what it does in words, whether it needs a typed confirmation (``typed``: a
    function of the arguments giving the word to type), and whether it runs long (``long``: the
    page follows its output)."""

    name: str
    words: str
    args: Dict[str, Arg]
    build: Callable[[Dict[str, object]], List[str]]
    typed: Optional[Callable[[Dict[str, object]], str]] = None
    long: bool = False
    takes_back: str = ""

    def check(self, given: object) -> Dict[str, object]:
        """The arguments as checked, or ``Refused``: an object with only this action's names."""
        if not isinstance(given, dict):
            raise Refused("the arguments are an object")
        unknown = sorted(set(given) - set(self.args))
        if unknown:
            raise Refused(f"{self.name} takes no {', '.join(unknown)} (it takes: {', '.join(self.args) or 'nothing'})")
        return {name: arg.check(name, given.get(name)) for name, arg in self.args.items()}


def _place(args: Dict[str, object]) -> List[str]:
    """``./hbp place ROLE MACHINE[:CARD] [--mode M] --yes``."""
    card = args.get("card")
    target = f"{args['machine']}:{'cpu' if card is None else card}"
    return ["place", str(args["role"]), target, *(["--mode", str(args["mode"])] if args.get("mode") else []), "--yes"]


def _move(args: Dict[str, object]) -> List[str]:
    """``./hbp move ROLE MACHINE[:CARD] [--mode M] --yes``."""
    card = args.get("card")
    target = f"{args['machine']}" + ("" if card is None else f":{card}")
    return ["move", str(args["role"]), target, *(["--mode", str(args["mode"])] if args.get("mode") else []), "--yes"]


def _trip_out(args: Dict[str, object]) -> List[str]:
    """``./hbp trip out --host USER@HOST [--hours N | --until T] [--via NAME]``, or for a newborn
    ``--infancy --days N`` (it grows up there, at the rented card's speed): never another person's
    biometrics (that choice stays at the terminal)."""
    if args.get("hours") and args.get("until"):
        raise Refused("hours or until, not both")
    if args.get("days") and not args.get("infancy"):
        raise Refused("days are an infancy's: with infancy")
    return ["trip", "out", "--host", str(args["host"]),
            *(["--infancy", "--days", str(args.get("days") or 2)] if args.get("infancy") else []),
            *(["--hours", f"{args['hours']:g}"] if args.get("hours") else []),
            *(["--until", str(args["until"])] if args.get("until") else []),
            *(["--via", str(args["via"])] if args.get("via") else [])]


def _grow(args: Dict[str, object]) -> List[str]:
    """``./hbp grow --per-night N [--sight]``."""
    return ["grow", "--per-night", str(args.get("per_night") or 1), *(["--sight"] if args.get("sight") else [])]


def _add(args: Dict[str, object]) -> List[str]:
    """``./hbp add NAME [--roles A,B] [--card PLAN]``: pairs a new machine; its output is the join code
    and the line to run on it."""
    return ["add", str(args["name"]), *(["--roles", ",".join(args["roles"])] if args.get("roles") else []),
            *(["--card", str(args["card"])] if args.get("card") else [])]


def _main(args: Dict[str, object]) -> List[str]:
    """``./hbp main MACHINE[:CARD] [--mode M] --yes``: the main role handed over to that machine."""
    card = args.get("card")
    target = f"{args['machine']}" + ("" if card is None else f":{card}")
    return ["main", target, *(["--mode", str(args["mode"])] if args.get("mode") else []), "--yes"]


def _restore(args: Dict[str, object]) -> List[str]:
    """``./hbp restore --backup NAME | --night N [--force] --yes``: a full backup from the folder set for them, or a
    night of the nightly backup, back; over a life that is here only with ``replace`` (``--force``)."""
    if bool(args.get("backup")) == bool(args.get("night")):
        raise Refused("a full backup (backup) or a night (night): one of them")
    which = ["--backup", str(args["backup"])] if args.get("backup") else ["--night", str(args["night"])]
    return ["restore", *which, *(["--force"] if args.get("replace") else [])]


def _restore_typed(args: Dict[str, object]) -> str:
    """The word a restore asks for: the backup's own name, or, over a life that is here, a plainer one."""
    if args.get("replace"):
        return "replace the life"
    return str(args.get("backup") or args.get("night") or "")


def _backup_nightly(args: Dict[str, object]) -> List[str]:
    """``./hbp backup --schedule nightly --to USER@HOST:PATH --yes``, or ``./hbp backup --off``."""
    if bool(args.get("to")) == bool(args.get("off")):
        raise Refused("where the nightly backup goes (to), or none (off): one of them")
    return ["backup", "--off"] if args.get("off") else ["backup", "--schedule", "nightly", "--to", str(args["to"]),
                                                         "--yes"]


#: ``./hbp add``'s roles for a machine (hbp's MACHINE_ROLES) and the card plans it knows
#: (``brain/machines.py`` GPU_PCS).
ADD_ROLES = ("encoders", "teacher", "asr", "people", "aux", "gateway", "core")
ADD_CARDS = ("32gb", "16gb", "12gb", "8gb-pascal")

ROLE = Arg("choice", "the part", required=True, choices=P.PARTS)
MACHINE = Arg("name", "a machine's name", required=True, pattern=P.NAME)
CARD = Arg("int", "the card's index, or none for the CPU", low=0, high=P.MAX_CARDS - 1)
MODE = Arg("choice", "how the brain is held", choices=P.MODES)

#: Every action the console may ask for. Nothing else is ever run.
ACTIONS: Dict[str, Action] = {a.name: a for a in (
    Action("place", "move a part to a machine and card (./hbp place)",
           {"role": ROLE, "machine": MACHINE, "card": CARD, "mode": MODE}, _place,
           typed=lambda a: str(a["machine"]) if a["role"] in P.STATEFUL else "", long=True),
    Action("move", "move the life or the world to another machine, with everything it keeps (./hbp move)",
           {"role": Arg("choice", "the part", required=True, choices=P.STATEFUL), "machine": MACHINE, "card": CARD,
            "mode": MODE}, _move, typed=lambda a: str(a["machine"]), long=True,
           takes_back="If anything fails before it runs there, it runs here again, as it was; here its volumes are "
                      "kept untouched either way."),
    Action("night_teacher", "where its teacher by night runs, beside the advisor, or off (./hbp place night-teacher)",
           {"machine": Arg("name", "a machine's name, or off", required=True, pattern=P.NAME), "card": CARD},
           lambda a: ["place", "night-teacher", "off" if a["machine"] == "off" else
                      f"{a['machine']}:{'cpu' if a.get('card') is None else a['card']}", "--yes"]),
    Action("place_auto", "place every part as ./hbp fit would (./hbp place --auto)", {},
           lambda a: ["place", "--auto", "--yes"], long=True),
    Action("fit_apply", "set the size a new brain is born with (./hbp fit --apply)",
           {"preset": Arg("name", "a preset", required=True, pattern=PRESET)},
           lambda a: ["fit", "--apply", "--yes", "--preset", str(a["preset"])], long=True),
    Action("grow", "ask the brain to grow into the room it has, over the next nights (./hbp grow)",
           {"per_night": Arg("int", "steps a night", low=1, high=8), "sight": Arg("flag", "sharper sight too")},
           _grow, takes_back="growth is kept only where the night measures it better"),
    Action("trip_out", "send the whole life to a rented machine to train (./hbp trip out)",
           {"host": Arg("name", "the rented machine, USER@HOST", required=True, pattern=USER_HOST),
            "hours": Arg("float", "hours to train there", low=0.5, high=24 * 30),
            "until": Arg("name", "until this time on the house's clock", pattern=UNTIL),
            "via": Arg("name", "the machine with the internet to go through", pattern=P.NAME),
            "infancy": Arg("flag", "a newborn grows up there (its accelerated infancy)"),
            "days": Arg("int", "its accelerated days there", low=1, high=14)},
           _trip_out, typed=lambda a: "grow up there" if a.get("infancy") else "send it away", long=True),
    Action("trip_home", "bring the life home from its trip (./hbp trip home)", {},
           lambda a: ["trip", "home"], typed=lambda a: "bring it home", long=True),
    Action("backup_now", "back everything up now (./hbp backup)", {}, lambda a: ["backup", "--now"], long=True),
    Action("add_machine", "pair a new machine: its join code and what to run on it (./hbp add)",
           {"name": Arg("name", "the new machine's name", required=True, pattern=P.NAME),
            "roles": Arg("choices", "what it may run", choices=ADD_ROLES),
            "card": Arg("choice", "its card's plan", choices=ADD_CARDS)}, _add),
    Action("changes_approve", "let a change to its own code that waits for you be kept (./hbp changes approve)",
           {"id": Arg("name", "the change's id", required=True, pattern=CHANGE_ID)},
           lambda a: ["changes", "approve", str(a["id"])], typed=lambda a: str(a["id"])),
    Action("changes_undo", "undo a change it made to its own code (./hbp changes undo)",
           {"id": Arg("name", "the change's id", required=True, pattern=CHANGE_ID)},
           lambda a: ["changes", "undo", str(a["id"])], typed=lambda a: str(a["id"])),
    Action("main", "make another machine the main one: the life with all it keeps, and the console with its keys "
                   "(./hbp main)",
           {"machine": MACHINE, "card": CARD, "mode": MODE}, _main, typed=lambda a: str(a["machine"]), long=True,
           takes_back="If anything fails before the life runs there, everything stays here, as it was; the life's "
                      "volumes here are kept either way, and every other machine finds the new main one by itself."),
    Action("remove_machine", "take a machine out of the house: its parts placed again, its keys revoked (./hbp remove)",
           {"name": Arg("name", "the machine's name", required=True, pattern=P.NAME),
            "parts": Arg("choice", "its parts: where fit places them, or nowhere for now", choices=("fit", "none"))},
           lambda a: ["remove", str(a["name"]), "--parts", str(a.get("parts") or "fit"), "--yes"],
           typed=lambda a: str(a["name"]), long=True,
           takes_back="It can be added again (Add a machine): it is paired anew. Its own data there is not touched."),
    Action("restore", "bring the life back from a backup (./hbp restore): everything it lived since is lost",
           {"backup": Arg("name", "a full backup's name", pattern=FULL_BACKUP),
            "night": Arg("name", "a night of the nightly backup", pattern=NIGHT),
            "replace": Arg("flag", "over the life that is here")},
           _restore, typed=_restore_typed, long=True),
    Action("start", "start everything this machine runs (./hbp up)", {}, lambda a: ["up"], long=True),
    Action("backup_folder_now", "a full backup now, the machines' keys included, into the folder set for them "
                                "(./hbp backup --folder): the life pauses while it is made",
           {}, lambda a: ["backup", "--folder"], long=True),
    Action("backup_nightly", "where the nightly backup goes, or none (./hbp backup --schedule nightly --to)",
           {"to": Arg("name", "the backup machine and folder, USER@HOST:PATH", pattern=BACKUP_TO),
            "off": Arg("flag", "no nightly backup any more")}, _backup_nightly),
    Action("backup_folder", "where full backups go (./hbp backup --set-folder)",
           {"folder": Arg("name", "an absolute folder: a disk of yours, a NAS mounted on the main machine",
                          required=True, pattern=FOLDER)},
           lambda a: ["backup", "--set-folder", str(a["folder"])]),
)}


def command(name: str, given: object) -> Tuple[Action, Dict[str, object], List[str]]:
    """The action called ``name``, its arguments as checked, and the ``./hbp`` words they make;
    ``Refused`` for any other name or argument."""
    if not isinstance(name, str) or name not in ACTIONS:
        raise Refused(f"the console does not do {str(name)[:40]!r}: only " + ", ".join(ACTIONS))
    action = ACTIONS[name]
    args = action.check(given if given is not None else {})
    return action, args, action.build(args)


def describe() -> List[Dict[str, object]]:
    """The actions for the page: each one's name, words, arguments and whether it asks for a
    typed confirmation."""
    return [{"name": a.name, "words": a.words, "long": a.long, "typed": a.typed is not None,
             "args": {n: {"kind": g.kind, "words": g.words, "required": g.required, "choices": list(g.choices),
                          **({"low": g.low, "high": g.high} if g.kind in ("int", "float") else {})}
                      for n, g in a.args.items()}} for a in ACTIONS.values()]


# ------------------------------------------------------------------ the two steps
@dataclass
class Proposal:
    """An action checked and waiting for its confirmation: its id, words, the command, the word
    to type (if any), and until when it waits."""

    id: str
    action: str
    args: Dict[str, object]
    words: List[str]
    typed: str
    expires: float
    preview: Dict[str, object] = field(default_factory=dict)

    def public(self) -> Dict[str, object]:
        """What the page is told of it."""
        return {"id": self.id, "action": self.action, "args": self.args, "command": "./hbp " + " ".join(self.words),
                "typed": self.typed, "expires": self.expires, "preview": self.preview,
                "words": ACTIONS[self.action].words, "takes_back": ACTIONS[self.action].takes_back}


class Proposals:
    """The proposals waiting for a confirmation, each used once (``take``), forgotten after
    ``CONFIRM_SECONDS``."""

    def __init__(self, clock: Callable[[], float] = time.time):
        self._waiting: Dict[str, Proposal] = {}
        self._lock = threading.Lock()
        self.clock = clock

    def add(self, name: str, given: object, preview: Optional[Dict[str, object]] = None) -> Proposal:
        """Check ``name`` and ``given`` (``command``) and keep the proposal; ``Refused`` otherwise."""
        action, args, words = command(name, given)
        proposal = Proposal(secrets.token_hex(16), name, args, words, action.typed(args) if action.typed else "",
                            self.clock() + CONFIRM_SECONDS, preview or {})
        with self._lock:
            now = self.clock()
            self._waiting = {k: v for k, v in self._waiting.items() if v.expires > now}
            self._waiting[proposal.id] = proposal
        return proposal

    def take(self, pid: object, typed: object = "") -> Proposal:
        """The proposal ``pid``, once: ``Refused`` when there is none (or it expired), or when the
        word it asks for was not typed exactly."""
        with self._lock:
            proposal = self._waiting.get(str(pid)) if isinstance(pid, str) else None
            if proposal is None or proposal.expires <= self.clock():
                self._waiting.pop(str(pid), None)
                raise Refused("nothing waits for that confirmation (it was used, it expired, or it never was): "
                              "ask again")
            if proposal.typed and (not isinstance(typed, str) or typed.strip() != proposal.typed):
                raise Refused(f"type {proposal.typed!r} to confirm")
            del self._waiting[proposal.id]
        return proposal


class Log:
    """The console's own log: ``actions.jsonl`` in ``folder`` (owner-only), one line a step, appended
    and never rewritten."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.path = self.folder / "actions.jsonl"
        self._lock = threading.Lock()

    def write(self, step: str, **data) -> Dict[str, object]:
        """Append one step (``proposed``, ``confirmed``, ``refused``, ``done``, ``recorded``...) with
        its time; returns the line written."""
        line = {"t": round(time.time(), 3), "at": dt.datetime.now().isoformat(timespec="seconds"), "step": step,
                **data}
        with self._lock:
            self.folder.mkdir(parents=True, exist_ok=True)
            os.chmod(self.folder, 0o700)
            fd = os.open(str(self.path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(line, default=str) + "\n")
        return line

    def last(self, count: int = 50) -> List[Dict[str, object]]:
        """The newest ``count`` lines, oldest first."""
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines()[-count:]
        except OSError:
            return []
        out = []
        for line in lines:
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
        return out


def record_words(step: str, proposal: Proposal, outcome: Optional[Dict[str, object]] = None,
                 who: str = "") -> List[str]:
    """The command (run as the owner, through ``./hbp owner``) that writes one step of an action to
    the research record (``brain/console/record.py``): the action, its arguments and command, and
    for ``done`` its outcome."""
    data = {"action": proposal.action, "args": proposal.args, "command": "./hbp " + " ".join(proposal.words),
            "id": proposal.id}
    if outcome is not None:
        data["outcome"] = {k: outcome.get(k) for k in ("ok", "code", "summary") if k in outcome}
    return ["owner", "python", "-m", "brain.console.record", step, "--data", json.dumps(data, sort_keys=True),
            *(["--who", who] if who else [])]


def needs_typed(names: Sequence[str]) -> List[str]:
    """The actions among ``names`` that ask for a typed confirmation (for the docs and the tests)."""
    return [n for n in names if ACTIONS[n].typed is not None]
