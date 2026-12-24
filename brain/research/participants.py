"""Who takes part in research, under which pseudonym, and what they agreed to.

    python -m brain.research.participants add Anna --role researcher --consent-version 1
    python -m brain.research.participants add Anna --role researcher --consent-version 1 \\
        -- --voice anna.wav --encode-on-coordinator           # and enrol her voice
    python -m brain.research.participants list
    python -m brain.research.participants show R01 --holdings  # what is kept about her
    python -m brain.research.participants withdraw R01 --dry-run
    python -m brain.research.participants withdraw R01         # forget her, for good

The registry is ``research/participants.json`` (``docs/research/contract.md`` §2): one
entry per person, keyed by their name as the world knows them, with a **pseudonym**
given by role — ``O01`` the owner, ``R01..`` researchers, ``G01..`` guests, ``H01..`` the
household (the house's small models, not people) — that is stable and never given to
anyone else, even after they withdraw (``issued`` remembers the highest number of each
letter); a **consent record** (the date, the version of ``docs/research/consent.md``
they read, and what they agreed may be recorded: ``words``, ``voice``, ``face``,
``movement``); and ``withdrawn``. Researchers and guests need a consent record; the
household has none.

Enrolling a researcher's voice (or look) into the people memory, so the entity knows
them from their first visit, is ``scripts/enrol_owner.py --role researcher``: everything
after ``--`` on an ``add`` goes to it. It refuses anyone who is not in the registry, has
withdrawn, or did not agree to their voice being recorded.

**Withdrawing** forgets the person across the record and every store the life keeps
(``brain/research/governance.py``), then re-keys their entry ``[forgotten] R01``: their
name is kept nowhere, their pseudonym stays taken. It needs the life to be stopped.

The file holds names, so it is written owner-only (0600), like the API token. Nothing
here touches the network.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from .record import DEFAULT_ROOT, FORGOTTEN

PathLike = Union[str, Path]

REGISTRY_NAME = "participants.json"
#: Role -> pseudonym letter.
ROLES: Dict[str, str] = {"owner": "O", "researcher": "R", "guest": "G", "household": "H"}
#: What a person may agree to have recorded (``docs/research/consent.md``).
RECORDED: Tuple[str, ...] = ("words", "voice", "face", "movement")
#: The version of ``docs/research/consent.md`` this code was written with.
CONSENT_VERSION = "1"
#: Roles that take part only with a consent record.
NEEDS_CONSENT = ("researcher", "guest")


class RegistryError(ValueError):
    """A registry entry that cannot be made or found as asked."""


def today_utc() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")


def forgotten_key(pseudonym: str) -> str:
    """The key a withdrawn person's entry is kept under: no name, the pseudonym."""
    return f"{FORGOTTEN} {pseudonym}"


class Registry:
    """``research/participants.json``, read and written whole."""

    def __init__(self, path: PathLike):
        self.path = Path(path)
        if self.path.exists():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
        else:
            self.data = {"version": 1, "people": {}}
        self.data.setdefault("version", 1)
        self.data.setdefault("people", {})

    @classmethod
    def at(cls, root: PathLike = DEFAULT_ROOT) -> "Registry":
        return cls(Path(root) / REGISTRY_NAME)

    @property
    def people(self) -> Dict[str, Dict[str, Any]]:
        return self.data["people"]

    # -------------------------------------------------------------- reading
    def find(self, who: str) -> Tuple[str, Dict[str, Any]]:
        """``(key, entry)`` for a name (any case) or a pseudonym. KeyError if neither."""
        wanted = str(who).strip()
        for key, entry in self.people.items():
            if key.casefold() == wanted.casefold():
                return key, entry
        for key, entry in self.people.items():
            if str(entry.get("pseudonym", "")).casefold() == wanted.casefold():
                return key, entry
        raise KeyError(f"nobody called or pseudonymised {wanted!r} is in {self.path}")

    def pseudonym(self, name: str) -> Optional[str]:
        """The pseudonym of a name, or None: what exports put in place of names."""
        try:
            return str(self.find(name)[1]["pseudonym"])
        except KeyError:
            return None

    def active(self) -> Dict[str, Dict[str, Any]]:
        return {k: e for k, e in self.people.items() if not e.get("withdrawn")}

    def allows(self, name: str, what: Optional[str] = None) -> Tuple[bool, str]:
        """Whether ``name`` is registered, has not withdrawn, has a consent record if
        their role needs one, and (``what``, one of ``RECORDED``) agreed that it may be
        recorded; if not, why not, in words."""
        try:
            key, entry = self.find(name)
        except KeyError as error:
            return False, str(error.args[0])
        if entry.get("withdrawn"):
            return False, f"{entry['pseudonym']} withdrew on {entry['withdrawn']}"
        if entry.get("role") not in NEEDS_CONSENT:
            return True, ""
        consent = entry.get("consent") or {}
        if not consent:
            return False, f"{key} ({entry['pseudonym']}) has no consent record"
        if what is not None and what not in (consent.get("recorded") or []):
            return False, (f"{key} ({entry['pseudonym']}) did not agree that their {what} may "
                           f"be recorded (consent: {', '.join(consent.get('recorded') or []) or 'nothing'})")
        return True, ""

    # -------------------------------------------------------------- writing
    def next_pseudonym(self, role: str) -> str:
        letter = ROLES[role]
        issued = int((self.data.get("issued") or {}).get(letter, 0))
        for entry in self.people.values():
            pseudonym = str(entry.get("pseudonym", ""))
            if pseudonym[:1] == letter and pseudonym[1:].isdigit():
                issued = max(issued, int(pseudonym[1:]))
        return f"{letter}{issued + 1:02d}"

    def add(self, name: str, role: str, consent_date: Optional[str] = None,
            text_version: Optional[str] = None, recorded: Optional[Sequence[str]] = None) -> Dict[str, Any]:
        """A new participant with a pseudonym of their own. Researchers and guests need
        a consent text version; ``recorded`` defaults to everything in ``RECORDED``."""
        name = str(name).strip()
        if not name:
            raise RegistryError("a participant needs a name (the one the world knows them by)")
        if name.startswith(FORGOTTEN):
            raise RegistryError(f"{name!r} is how a withdrawn entry is kept, not a name")
        if role not in ROLES:
            raise RegistryError(f"role must be one of {', '.join(ROLES)}, not {role!r}")
        try:
            key, entry = self.find(name)
        except KeyError:
            pass
        else:
            raise RegistryError(f"{key} is already registered as {entry['pseudonym']}")
        consent = None
        if role in NEEDS_CONSENT or text_version:
            if not text_version:
                raise RegistryError(f"a {role} takes part only with a consent record: give the "
                                    f"version of docs/research/consent.md they read "
                                    f"(--consent-version {CONSENT_VERSION})")
            what = list(RECORDED if recorded is None else recorded)
            unknown = [w for w in what if w not in RECORDED]
            if unknown:
                raise RegistryError(f"cannot record {', '.join(unknown)}: one of {', '.join(RECORDED)}")
            date = consent_date or today_utc()
            dt.date.fromisoformat(date)                      # a date, or ValueError
            consent = {"date": date, "text_version": str(text_version),
                       "recorded": [w for w in RECORDED if w in what]}
        pseudonym = self.next_pseudonym(role)
        entry = {"pseudonym": pseudonym, "role": role, "consent": consent, "withdrawn": None}
        self.people[name] = entry
        letter = ROLES[role]
        issued = self.data.setdefault("issued", {})
        issued[letter] = max(int(issued.get(letter, 0)), int(pseudonym[1:]))
        return entry

    def record_withdrawn(self, role: str, date: Optional[str] = None,
                         pseudonym: Optional[str] = None) -> str:
        """Someone forgotten who was never registered (a visitor who asked afterwards):
        an entry with a pseudonym of their own, no name and no consent record, so the
        ``forget`` row can say who without saying who. Returns the pseudonym."""
        pseudonym = pseudonym or self.next_pseudonym(role)
        self.people[forgotten_key(pseudonym)] = {"pseudonym": pseudonym, "role": role,
                                                 "consent": None, "withdrawn": date or today_utc()}
        issued = self.data.setdefault("issued", {})
        issued[pseudonym[0]] = max(int(issued.get(pseudonym[0], 0)), int(pseudonym[1:]))
        return pseudonym

    def withdraw(self, key: str, date: Optional[str] = None) -> str:
        """Mark ``key`` withdrawn on ``date`` and re-key it without the name. Returns the
        new key."""
        entry = self.people.pop(key)
        entry["withdrawn"] = date or today_utc()
        new = forgotten_key(entry["pseudonym"])
        self.people[new] = entry
        return new

    def save(self) -> None:
        """Owner-only (0600) — or 0640 in a record shared with its readers' group
        (``record.shared_with_group``: the research page reads names when asked)."""
        from .record import file_mode

        self.path.parent.mkdir(parents=True, exist_ok=True)
        mode = file_mode(self.path.parent)
        temporary = self.path.with_name(self.path.name + ".tmp")
        handle = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
        with os.fdopen(handle, "w", encoding="utf-8") as out:
            out.write(json.dumps(self.data, ensure_ascii=False, indent=1) + "\n")
            out.flush()
            os.fsync(out.fileno())
        os.chmod(temporary, mode)
        os.replace(temporary, self.path)


# ------------------------------------------------------------------ enrolment
def enrol_script() -> Path:
    return Path(__file__).resolve().parents[2] / "scripts" / "enrol_owner.py"


def enrol(name: str, role: str, registry: Path, arguments: Sequence[str]) -> int:
    """Run ``scripts/enrol_owner.py --role <role> --name <name> <arguments>``: the same
    enrolment its owner had, for someone in the registry."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("enrol_owner", enrol_script())
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return int(module.main(["--name", name, "--role", role, "--registry", str(registry),
                            *arguments]) or 0)


# ------------------------------------------------------------------ the command line
def _print_list(registry: Registry) -> None:
    if not registry.people:
        print(f"Nobody is registered in {registry.path}.")
        return
    print(f"{'pseudonym':<10} {'role':<11} {'consent':<22} {'withdrawn':<11} name")
    for key, entry in sorted(registry.people.items(), key=lambda item: item[1].get("pseudonym", "")):
        consent = entry.get("consent") or {}
        agreed = (f"{consent.get('date', '?')} v{consent.get('text_version', '?')}" if consent else "-")
        print(f"{entry.get('pseudonym', '?'):<10} {entry.get('role', '?'):<11} {agreed:<22} "
              f"{entry.get('withdrawn') or '-':<11} {key}")


def _stores(args):
    from .governance import Stores

    return Stores(record=args.root, checkpoint=Path(args.checkpoint) if args.checkpoint else None,
                  household=Path(args.household_memory) if args.household_memory else None,
                  journal=Path(args.journal) if args.journal else None,
                  sweep=[Path(f) for f in getattr(args, "sweep", []) if f])


def _store_arguments(parser: argparse.ArgumentParser) -> None:
    # Text, not Path: Path("") is ".", and '' must mean "none", not this folder.
    parser.add_argument("--checkpoint", default="checkpoints/brain.pt",
                        help="the brain checkpoint the life lives on: its folder holds the "
                             "mind state, memory and diary (default %(default)s)")
    parser.add_argument("--household-memory", default="world/.people",
                        help="what the people of the house remember ('' for none; "
                             "default %(default)s)")
    parser.add_argument("--journal", default="corpora/text/learned/journal.txt",
                        help="the journal its nights learn from ('' for none; default %(default)s)")
    parser.add_argument("--sweep", action="append", default=[], metavar="FOLDER",
                        help="another folder to clean and scan, such as workspace/ or exports kept "
                             "elsewhere (repeatable)")


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    passed: List[str] = []
    if "--" in argv:
        at = argv.index("--")
        argv, passed = argv[:at], argv[at + 1:]
    parser = argparse.ArgumentParser(prog="python -m brain.research.participants",
                                     description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="the record's folder")
    sub = parser.add_subparsers(dest="command", required=True)

    add = sub.add_parser("add", help="register a participant (anything after -- enrols them: "
                                     "scripts/enrol_owner.py arguments)")
    add.add_argument("name", help="their name as the world knows them (a visitor's --name)")
    add.add_argument("--role", choices=sorted(ROLES), required=True)
    add.add_argument("--consent-version", default=None,
                     help=f"the version of docs/research/consent.md they read and agreed to "
                          f"(this code's: {CONSENT_VERSION}); required for researchers and guests")
    add.add_argument("--date", default=None, help="the date they consented (default: today, UTC)")
    add.add_argument("--recorded", default=",".join(RECORDED),
                     help="what they agreed may be recorded, comma-separated (default %(default)s)")

    sub.add_parser("list", help="everyone registered")

    show = sub.add_parser("show", help="one participant's entry")
    show.add_argument("who", help="a name or a pseudonym")
    show.add_argument("--holdings", action="store_true",
                      help="also count what the record and the life's stores keep about them")
    _store_arguments(show)

    withdraw = sub.add_parser("withdraw", help="forget a person everywhere (the life must be stopped)")
    withdraw.add_argument("who", help="a name or a pseudonym")
    withdraw.add_argument("--dry-run", action="store_true", help="count what would be removed; change nothing")
    withdraw.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    withdraw.add_argument("--also", action="append", default=[],
                          help="another name they were known by (repeatable)")
    withdraw.add_argument("--role", choices=sorted(ROLES), default="guest",
                          help="for someone who was never registered: the role their new "
                               "pseudonym is given (default %(default)s)")
    withdraw.add_argument("--case-sensitive", action="store_true",
                          help="match their name only as written (for names that are also words)")
    withdraw.add_argument("--report", type=Path, default=None,
                          help="also write the report (numbers, no names) to this file as JSON")
    _store_arguments(withdraw)
    args = parser.parse_args(argv)

    registry = Registry.at(args.root)
    if args.command == "add":
        recorded = [w.strip() for w in args.recorded.split(",") if w.strip()]
        try:
            entry = registry.add(args.name, args.role, consent_date=args.date,
                                 text_version=args.consent_version, recorded=recorded)
        except (RegistryError, ValueError) as error:
            print(f"Not added: {error}")
            return 2
        registry.save()
        print(f"{args.name} is {entry['pseudonym']} ({args.role}) in {registry.path}.")
        if passed:
            code = enrol(args.name, args.role, registry.path, passed)
            if code:
                print(f"Enrolment failed ({code}); the registry entry stands.")
                return code
            registry = Registry.at(args.root)
            key, entry = registry.find(args.name)
            wanted = [w for flag, w in (("--voice", "voice"), ("--record", "voice"), ("--look", "look"))
                      if flag in passed]
            entry["enrolled"] = {"date": today_utc(), "with": sorted(set(wanted))}
            registry.save()
        return 0
    if args.command == "list":
        _print_list(registry)
        return 0
    if args.command == "show":
        try:
            key, entry = registry.find(args.who)
        except KeyError as error:
            print(error.args[0])
            return 1
        print(json.dumps({"key": key, **entry}, ensure_ascii=False, indent=1))
        if args.holdings:
            from .governance import forget_person

            report = forget_person(args.who, _stores(args), dry_run=True, log=lambda line: None)
            print(report.describe())
        return 0

    from .governance import AlreadyWithdrawn, LifeIsRunning, forget_person

    if not (args.yes or args.dry_run):
        try:
            key, entry = registry.find(args.who)
            label = entry["pseudonym"]
        except KeyError:
            key, label = args.who, args.who
        answer = input(f"Forget {key} for good, everywhere the life keeps them? This cannot be "
                       f"undone. Type {label} to go on: ")
        if answer.strip() != label:
            print("Nothing was changed.")
            return 1
    try:
        report = forget_person(args.who, _stores(args), also=args.also, dry_run=args.dry_run,
                               role=args.role, case_sensitive=True if args.case_sensitive else None)
    except (LifeIsRunning, AlreadyWithdrawn) as error:
        print(str(error))
        return 3
    print(report.describe())
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report.as_dict(), indent=1))
    return 0 if (args.dry_run or report.complete) else 4


if __name__ == "__main__":
    sys.exit(main())
