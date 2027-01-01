"""What the console may ask for: a fixed list of ``./hbp`` commands, each with its arguments checked.

The console's page runs nothing itself. The manager (``manager.py``) takes a request naming
one of ``ACTIONS`` with its arguments, checks every argument against that action's rules
(``Arg``: a choice from a fixed set, a name, a number in a range, a flag), and only then makes
the ``./hbp`` command line from them (``command``), as a list of words that is never passed
to a shell. There is no way to send a command, a path or a word that the rules did not
produce: anything else is refused, saying why (``Refused``).

Each action needs two steps from the page: ``propose`` (checked, its command and what it will
do shown, a confirmation id given) and ``confirm`` (that id, and for the actions that cannot be
taken back without a cost, ``typed``: the word the page asks the owner to type). A file an action
takes (``enrol``: a recording of a voice, a photo of a face) is uploaded first (``Uploads``: checked
as what it says it is, size-limited, kept owner-only in the console's folder under an id), and the
action names it by that id alone: the command gets the manager's own path for it. Every step is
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
#: Words the owner types (a welfare pause's reason): one line of printable text, not an option.
TEXT = re.compile(r"^(?!-)[^\x00-\x1f\x7f]{10,300}$")
#: A person's name as the world knows them (a visitor's --name), and a participant's pseudonym or name.
PERSON = re.compile(r"^[A-Za-z][A-Za-z .'-]{0,39}$")
WHO = re.compile(r"^[A-Za-z][A-Za-z0-9 .'-]{0,39}$")
#: The version of the consent text they read (docs/research/consent.md).
CONSENT = re.compile(r"^\d{1,3}$")
#: A model's name as the code writer takes it (hbp's WRITER_MODEL).
MODEL_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:@-]{0,79}$")
#: The anchors' machine, as ./hbp setup spark --anchors takes it: [USER@]HOST[:PORT].
ANCHORS = re.compile(r"^([a-z_][a-z0-9_-]{0,31}@)?[A-Za-z0-9][A-Za-z0-9.-]{0,252}(:\d{1,5})?$")
#: An uploaded file's id (``Uploads``).
UPLOAD_ID = re.compile(r"^[0-9a-f]{32}$")
#: What a participant agreed may be recorded (brain/research/participants.py RECORDED).
RECORDED = ("words", "voice", "face", "movement")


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
        """``value`` as this argument takes it, or ``Refused`` saying why. ``text``: one line the owner typed
        (``pattern``); ``upload``: the id of a file uploaded first (``Uploads``), of the kind in ``choices``."""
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
        if self.kind == "text":
            value = " ".join(value.split())
            if not self.pattern.match(value):
                raise Refused(f"{name}: {self.words} (one line, 10 to 300 characters, not beginning with -)")
            return value
        if self.kind == "upload":
            if not UPLOAD_ID.match(value):
                raise Refused(f"{name}: {self.words}: upload it first")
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


def _enrol(args: Dict[str, object]) -> List[str]:
    """``./hbp enrol [--voice WAV] [--face PHOTO] [--name NAME] --role R``: a voice and a face into the life's people
    memory (the owner's by default), from files uploaded first (their paths the manager's own)."""
    if not args.get("voice") and not args.get("face"):
        raise Refused("a recording of the voice (voice), a photo of the face (face), or both")
    if args.get("role") not in (None, "owner") and not args.get("name"):
        raise Refused("whose: a researcher's or a guest's name (name)")
    return ["enrol", *(["--voice", str(args["voice"])] if args.get("voice") else []),
            *(["--face", str(args["face"])] if args.get("face") else []),
            *(["--name", str(args["name"])] if args.get("name") else []), "--role", str(args.get("role") or "owner")]


def _participant_add(args: Dict[str, object]) -> List[str]:
    """``./hbp participants add NAME --role R --consent-version V [--recorded=A,B]``: a researcher or a guest
    registered, under the consent they read."""
    return ["participants", "add", str(args["name"]), "--role", str(args["role"]), "--consent-version",
            str(args["consent_version"]), *([f"--recorded={','.join(args['recorded'])}"] if args.get("recorded") else [])]


def _world(args: Dict[str, object]) -> List[str]:
    """``./hbp setup world --yes --no-build [--library=FOLDER | --library=] [--people | --no-people]``: the world's
    library and its person-runner, set (applied by Start: ./hbp up)."""
    if args.get("library") and args.get("no_library"):
        raise Refused("a library folder (library), or none (no_library): one of them")
    if not (args.get("library") or args.get("no_library") or args.get("people")):
        raise Refused("what to set: the library (library or no_library), the person-runner (people), or both")
    return ["setup", "world", "--yes", "--no-build",
            *([f"--library={args['library']}"] if args.get("library") else ["--library="] if args.get("no_library") else []),
            *({"on": ["--people"], "off": ["--no-people"]}.get(str(args.get("people") or ""), []))]


def _code_writer(args: Dict[str, object]) -> List[str]:
    """``./hbp code-writer [--on --model M | --off] [--requests N] [--input-tokens N] [--output-tokens N]
    [--home | --no-home]``: who writes its code changes at night (never the API key: that is the terminal's)."""
    if args.get("on") and args.get("off"):
        raise Refused("on or off, not both")
    words = ["code-writer", *(["--on"] if args.get("on") else []), *(["--off"] if args.get("off") else [])]
    if args.get("model"):
        words += ["--model", str(args["model"])]
    for name in ("requests", "input_tokens", "output_tokens"):
        if args.get(name):
            words += [f"--{name.replace('_', '-')}", str(args[name])]
    words += {"on": ["--home"], "off": ["--no-home"]}.get(str(args.get("home") or ""), [])
    if len(words) == 1:
        raise Refused("what to change: on or off, its model, its budget, or its home advisor")
    return words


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
    Action("restore", "bring the life back from a backup (./hbp restore): what it lived since is kept aside, not lost "
           "(./hbp moved lists the copy; only you remove it)",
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
    Action("resume", "lift the welfare pause: research may begin again (./hbp resume); your reason is kept in the "
                     "record",
           {"reason": Arg("text", "why it may begin again, in your words", required=True, pattern=TEXT)},
           lambda a: ["resume", f"--reason={a['reason']}", "--who=owner (console)"], typed=lambda a: "resume research"),
    Action("enrol", "a voice and a face into the life's people memory, yours by default (./hbp enrol): the life "
                    "pauses while it is done",
           {"voice": Arg("upload", "a recording of 10-30 s of the person speaking (WAV)", choices=("voice",)),
            "face": Arg("upload", "a photo of the person's face (JPEG or PNG)", choices=("face",)),
            "name": Arg("name", "whose (default: yours)", pattern=PERSON),
            "role": Arg("choice", "who they are", choices=("owner", "researcher", "guest"))},
           _enrol, typed=lambda a: "enrol", long=True),
    Action("participant_add", "register a researcher or a guest, under the consent they read (./hbp participants add)",
           {"name": Arg("name", "their name as the world knows them", required=True, pattern=PERSON),
            "role": Arg("choice", "researcher or guest", required=True, choices=("researcher", "guest")),
            "consent_version": Arg("name", "the version of the consent text they read and signed", required=True,
                                   pattern=CONSENT),
            "recorded": Arg("choices", "what they agreed may be recorded", choices=RECORDED)},
           _participant_add, typed=lambda a: str(a["name"])),
    Action("participant_consent", "they read the consent text as it is now and agreed again (./hbp participants consent)",
           {"who": Arg("name", "their name or pseudonym", required=True, pattern=WHO),
            "consent_version": Arg("name", "the version they read", required=True, pattern=CONSENT)},
           lambda a: ["participants", "consent", str(a["who"]), "--consent-version", str(a["consent_version"])],
           typed=lambda a: str(a["who"])),
    Action("participant_handover", "a researcher's two files (their join token, the research token) into ~/hbp-handover "
                                   "on the main machine, owner-only, to give them (./hbp participants handover)",
           {"who": Arg("name", "their pseudonym (R01)", required=True, pattern=WHO)},
           lambda a: ["participants", "handover", str(a["who"]), "~/hbp-handover"]),
    Action("participant_withdraw", "forget a person everywhere: the record, its memory, its nights' corpora "
                                   "(./hbp participants withdraw); the life must be stopped first (Stop)",
           {"who": Arg("name", "their name or pseudonym", required=True, pattern=WHO)},
           lambda a: ["participants", "withdraw", str(a["who"]), "--yes"], typed=lambda a: str(a["who"]), long=True,
           takes_back="Nothing brings them back: a backup made before still holds them (its restore says so)."),
    Action("visitors", "the world's visitors file written again from the registry, and given to the world, here or on "
                       "the world PC through its agent (./hbp visitors)", {}, lambda a: ["visitors"]),
    Action("fit_measure", "time the brain here on each path, with random weights (./hbp fit --measure): the life must "
                          "be stopped first (Stop); an hour or so", {}, lambda a: ["fit", "--measure"], long=True),
    Action("world_settings", "the world's library and its person-runner (./hbp setup world); Start applies them",
           {"library": Arg("name", "your library folder on this machine (films, books, music)", pattern=FOLDER),
            "no_library": Arg("flag", "no library"),
            "people": Arg("choice", "the household acting on their own (the person-runner)", choices=("on", "off"))},
           _world),
    Action("world_fresh", "start the house fresh: the world sets the house it kept aside (the garden, where things were "
                          "left, the doors and lamps, where the people and the being were) and starts again with a "
                          "fresh one (./hbp world fresh)", {}, lambda a: ["world", "fresh", "--yes"],
           typed=lambda a: "fresh house",
           takes_back="The kept house is renamed in the world's volume, never deleted (./hbp world lists it): put it "
                      "back by hand to have it again."),
    Action("code_writer", "who writes its code changes at night: the code writer on or off, its model and budget, "
                          "its home advisor (./hbp code-writer); your API key stays a terminal step",
           {"on": Arg("flag", "on"), "off": Arg("flag", "off"),
            "model": Arg("name", "the Claude model you chose", pattern=MODEL_NAME),
            "requests": Arg("int", "requests a night", low=1, high=50),
            "input_tokens": Arg("int", "input tokens a night", low=1000, high=5_000_000),
            "output_tokens": Arg("int", "output tokens a night", low=1000, high=1_000_000),
            "home": Arg("choice", "its home advisor where the code writer is not there", choices=("on", "off"))},
           _code_writer, typed=lambda a: str(a.get("model") or "on") if a.get("on") else "", long=True,
           takes_back="Off again: Off here. Where who writes changes, the life starts again (a save first, about two "
                      "minutes)."),
    Action("anchors", "the anchors' machine, which keeps the record's daily fingerprint (./hbp setup spark --anchors); "
                      "then its key is let in there, and Start applies it",
           {"host": Arg("name", "the machine, [USER@]HOST[:PORT]", required=True, pattern=ANCHORS)},
           lambda a: ["setup", "spark", "--yes", "--no-build", "--anchors", str(a["host"])]),
    Action("life_embodied", "the embodied self-awareness measures in held-out rooms, recorded (./hbp life embodied)",
           {}, lambda a: ["life", "embodied"], long=True),
    Action("update", "your new commit into the images and the life's own clone (./hbp update): everything here starts "
                     "again on it", {}, lambda a: ["update"], typed=lambda a: "update", long=True),
    Action("stop", "stop everything this machine runs (./hbp down): the life saves and stops; its volumes are kept",
           {}, lambda a: ["down"], typed=lambda a: "stop everything", long=True,
           takes_back="Start (./hbp up) starts everything again, the life where it stopped."),
)}


def command(name: str, given: object, uploads: Optional["Uploads"] = None) -> Tuple[Action, Dict[str, object], List[str]]:
    """The action called ``name``, its arguments as checked, and the ``./hbp`` words they make;
    ``Refused`` for any other name or argument. An uploaded file is named by its id; the words get the
    manager's own path for it (``uploads``), which must hold it, of the kind the argument takes."""
    if not isinstance(name, str) or name not in ACTIONS:
        raise Refused(f"the console does not do {str(name)[:40]!r}: only " + ", ".join(ACTIONS))
    action = ACTIONS[name]
    args = action.check(given if given is not None else {})
    built = dict(args)
    for key, arg in action.args.items():
        if arg.kind == "upload" and args.get(key):
            if uploads is None:
                raise Refused(f"{key}: this console takes no files")
            built[key] = str(uploads.path(str(args[key]), arg.choices[0]))
    return action, args, action.build(built)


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

    def __init__(self, clock: Callable[[], float] = time.time, uploads: Optional["Uploads"] = None):
        self._waiting: Dict[str, Proposal] = {}
        self._lock = threading.Lock()
        self.clock = clock
        self.uploads = uploads

    def add(self, name: str, given: object, preview: Optional[Dict[str, object]] = None) -> Proposal:
        """Check ``name`` and ``given`` (``command``) and keep the proposal; ``Refused`` otherwise."""
        action, args, words = command(name, given, self.uploads)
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


# ------------------------------------------------------------------ files an action takes
#: What may be uploaded: each kind's content types and its largest size, in bytes.
UPLOAD_KINDS: Dict[str, Tuple[Tuple[str, ...], int]] = {
    "voice": (("audio/wav", "audio/x-wav", "audio/wave", "audio/vnd.wave"), 16 << 20),
    "face": (("image/jpeg", "image/png"), 8 << 20)}
#: How long an upload is kept for the action that names it, in seconds.
UPLOAD_SECONDS = 3600.0
#: A recording's length, in seconds (an enrolment wants 10-30), and a photo's sides, in pixels.
VOICE_SECONDS = (5.0, 60.0)
PHOTO_PIXELS = (32, 12000)


def wav_facts(data: bytes) -> Dict[str, object]:
    """A WAV recording's rate, channels, sample width and length, as the enrolment reads it (PCM through
    Python's ``wave``); ``Refused`` for anything else, or a length outside ``VOICE_SECONDS``."""
    import io
    import wave

    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise Refused("voice: not a WAV recording (RIFF/WAVE)")
    try:
        with wave.open(io.BytesIO(data), "rb") as handle:
            rate, channels, width, frames = (handle.getframerate(), handle.getnchannels(), handle.getsampwidth(),
                                             handle.getnframes())
    except (wave.Error, EOFError, ValueError) as error:
        raise Refused(f"voice: the WAV does not read ({error}): PCM, 8, 16 or 32 bits") from None
    if width not in (1, 2, 4) or channels not in (1, 2) or not 8000 <= rate <= 96000:
        raise Refused("voice: PCM of 8, 16 or 32 bits, one or two channels, 8 to 96 kHz")
    seconds = frames / float(rate)
    if not VOICE_SECONDS[0] <= seconds <= VOICE_SECONDS[1]:
        raise Refused(f"voice: {seconds:.1f} s; 10 to 30 s of the person speaking (at least {VOICE_SECONDS[0]:g}, at "
                      f"most {VOICE_SECONDS[1]:g})")
    return {"seconds": round(seconds, 1), "rate": rate, "channels": channels, "bits": 8 * width}


def image_facts(data: bytes) -> Dict[str, object]:
    """A photo's format and size in pixels, read from its header (a JPEG's frame, a PNG's IHDR); ``Refused`` for
    anything else, or sides outside ``PHOTO_PIXELS``."""
    import struct

    if data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR":
        kind, (width, height) = "png", struct.unpack(">II", data[16:24])
    elif data[:3] == b"\xff\xd8\xff":
        kind, width, height, at = "jpeg", 0, 0, 2
        while at + 9 < len(data):
            if data[at] != 0xFF:
                raise Refused("face: the JPEG does not read")
            marker, size = data[at + 1], struct.unpack(">H", data[at + 2:at + 4])[0]
            if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                height, width = struct.unpack(">HH", data[at + 5:at + 9])
                break
            at += 2 + size
        if not width:
            raise Refused("face: the JPEG has no frame")
    else:
        raise Refused("face: not a JPEG or a PNG photo")
    if not all(PHOTO_PIXELS[0] <= side <= PHOTO_PIXELS[1] for side in (width, height)):
        raise Refused(f"face: {width}x{height} pixels; a photo of {PHOTO_PIXELS[0]} to {PHOTO_PIXELS[1]} a side")
    return {"format": kind, "width": width, "height": height}


class Uploads:
    """The files actions take, uploaded first: each checked as what it says it is (``wav_facts``,
    ``image_facts``) and within its size (``UPLOAD_KINDS``), kept owner-only in ``folder`` (0700, each 0600) under
    a random id for ``UPLOAD_SECONDS``, then removed; an action names one by its id (``path``)."""

    SUFFIX = {"voice": ".wav", "jpeg": ".jpg", "png": ".png"}

    def __init__(self, folder: Path, clock: Callable[[], float] = time.time):
        self.folder = Path(folder)
        self.clock = clock
        self._lock = threading.Lock()

    def add(self, kind: str, content_type: str, data: bytes) -> Dict[str, object]:
        """One file of ``kind``, checked and kept; what it is (its id, kind, size and facts), or ``Refused``."""
        if kind not in UPLOAD_KINDS:
            raise Refused(f"a file of {str(kind)[:20]!r}: only {', '.join(UPLOAD_KINDS)}")
        types, largest = UPLOAD_KINDS[kind]
        if str(content_type or "").split(";")[0].strip().lower() not in types:
            raise Refused(f"{kind}: send {' or '.join(types)}")
        if not data or len(data) > largest:
            raise Refused(f"{kind}: a file of at most {largest >> 20} MB")
        facts = wav_facts(data) if kind == "voice" else image_facts(data)
        ident = secrets.token_hex(16)
        name = ident + self.SUFFIX["voice" if kind == "voice" else str(facts["format"])]
        with self._lock:
            self.sweep()
            self.folder.mkdir(parents=True, exist_ok=True)
            os.chmod(self.folder, 0o700)
            fd = os.open(str(self.folder / name), os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
                         0o600)
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
        return {"id": ident, "kind": kind, "bytes": len(data), **facts}

    def _find(self, ident: str) -> Optional[Path]:
        """The kept file of id ``ident``, or None."""
        if not UPLOAD_ID.match(str(ident)):
            return None
        for suffix in set(self.SUFFIX.values()):
            path = self.folder / f"{ident}{suffix}"
            if path.is_file() and not path.is_symlink():
                return path
        return None

    def path(self, ident: str, kind: str) -> Path:
        """Where the upload ``ident`` of ``kind`` is kept; ``Refused`` when there is none (or it expired)."""
        path = self._find(ident)
        wanted = (".wav",) if kind == "voice" else (".jpg", ".png")
        if path is None or path.suffix not in wanted or self.clock() - path.stat().st_mtime > UPLOAD_SECONDS:
            raise Refused(f"{kind}: no such upload here (it expired after an hour, or was used): upload it again")
        return path

    def forget(self, ident: str) -> None:
        """The upload ``ident`` removed (its action ran)."""
        path = self._find(ident)
        if path is not None:
            path.unlink(missing_ok=True)

    def sweep(self) -> None:
        """Every upload older than ``UPLOAD_SECONDS`` removed."""
        try:
            listed = list(self.folder.iterdir())
        except OSError:
            return
        for path in listed:
            try:
                if self.clock() - path.lstat().st_mtime > UPLOAD_SECONDS:
                    path.unlink()
            except OSError:
                continue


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
