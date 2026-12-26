"""Who takes part in research, under which pseudonym, and what they agreed to.

    python -m brain.research.participants add Anna --role researcher --consent-version 2
    python -m brain.research.participants add Anna --role researcher --consent-version 2 \\
        -- --voice anna.wav --encode-on-coordinator           # and enrol her voice
    python -m brain.research.participants consent R01 --consent-version 2 --recorded words  # she agreed again, to less
    python -m brain.research.participants list
    python -m brain.research.participants show R01 --holdings  # what is kept about her
    python -m brain.research.participants withdraw R01 --dry-run
    python -m brain.research.participants withdraw R01         # forget her, for good
    python -m brain.research.participants token R01            # a new join token (the old one stops)
    python -m brain.research.participants visitors             # write the world's visitors file again

The registry is ``research/participants.json`` (``docs/research/contract.md`` §2): one
entry per person, keyed by their name as the world knows them, with a **pseudonym**
given by role — ``O01`` the owner, ``R01..`` researchers, ``G01..`` guests, ``H01..`` the
household (the house's small models, not people) — that is stable and never given to
anyone else, even after they withdraw (``issued`` remembers the highest number of each
letter); a **consent record** (the date, the version of ``docs/research/consent.md``
they read, and what they agreed may be recorded: ``words``, ``voice``, ``face``,
``movement``); and ``withdrawn``. Researchers and guests need a consent record; the
household has none. The text says the life, their data with it, may go on training trips to a
rented machine (``./hbp trip``): anyone with a consent record goes with it whole
(``trip_consent``). When the text changes, ``CONSENT_VERSION`` changes with it, and anyone who
agreed to an earlier text takes part again only once they have read the new one and agreed
(``consent_outdated``; ``list`` marks them ``(old)``).

Enrolling a researcher's voice (or look) into the people memory, so the entity knows
them from their first visit, is ``scripts/enrol_owner.py --role researcher``: everything
after ``--`` on an ``add`` goes to it. It refuses anyone who is not in the registry, has
withdrawn, or did not agree to their voice being recorded.

**Withdrawing** forgets the person across the record and every store the life keeps
(``brain/research/governance.py``), then re-keys their entry ``[forgotten] R01``: their
name is kept nowhere in clear, their pseudonym stays taken. What is kept is a salted
digest of the name (``withdrawn_names``: ``{"salt", "names"}``, ``world.join_tokens.
name_digest``), apart from their entry: neither their pseudonym nor the date beside it. It
is what lets a session (``check``) or a join (the visitors file) that names them be
refused, saying they withdrew, instead of taking them for a stranger. They come back only
by consenting again (``add``), which gives them a new pseudonym, never the old one, and
takes the digest of their name away: their old data was forgotten, and their old pseudonym
may still label finished pseudonymised analyses (``consent.md``), so nothing may tie the
new registration to it. It needs the life to be stopped. With
a record's writer (``--socket``, or ``$HBP_RECORD_SOCKET``: the life under its own account,
``deploy/accounts.sh``) it runs in two passes, each by the account that owns what it
changes: the life's stores as ``--life-account`` (through ``deploy/as_life.py``, in the life's
service's sandbox; ``--no-sandbox`` where systemd does not run; relative store paths are in
``--life-dir``), then the record inside its writer, which lets only the
owner's account ask. Without one, both run here, as before.

**Join tokens** (``world/join_tokens.py``, ``docs/research/visiting.md``): adding someone who
visits (the owner, a researcher, a guest) issues them a *join token*, so nobody can speak in
the world under their name but them. The token is written for them, owner-only, to
``research/join/<pseudonym>.token`` (give them that file: the visit client's
``--join-token-file``); the registry keeps only its SHA-256 (``"join"``). The world learns
who may join from the *visitors file* (``--visitors-file``, default ``visitors.json`` in the
record's folder, beside the registry: names and digests, no tokens), written again whenever
someone is added, given a new token or withdraws, by the account that writes the registry —
copy it to the world PC (``world/visitors.json`` there) as you copy the admin token. A
withdrawn person's name leaves the visitors file; copy it again so it leaves the world PC
too. The registry and the visitors file are written together: if either cannot be written,
neither changes (nor the person's join token file), and the command says so.

The file holds names, so it is written owner-only (0600), like the API token. Nothing
here touches the network.
"""

from __future__ import annotations

import argparse
import datetime as dt
import errno
import json
import os
import stat
import sys
from pathlib import Path
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple, Union

from .record import DEFAULT_ROOT, FORGOTTEN

PathLike = Union[str, Path]

REGISTRY_NAME = "participants.json"
#: Role -> pseudonym letter.
ROLES: Dict[str, str] = {"owner": "O", "researcher": "R", "guest": "G", "household": "H"}
#: What a person may agree to have recorded (``docs/research/consent.md``).
RECORDED: Tuple[str, ...] = ("words", "voice", "face", "movement")
#: What a person may agree to, ticked apart, from version 2 of the text: short clips of their
#: voice and small crops of their face kept as they are (not only as numbers), so that when its
#: senses' encoders are upgraded their voice print and face views can be made again
#: (``brain/memory/clips.py``, ``brain/growth/senses.py``). Never a default: only ticked.
KEPT_RAW: Tuple[str, ...] = ("voice_clips", "face_crops")
#: The version of ``docs/research/consent.md`` this code was written with. When the text
#: changes, this changes with it (a test keeps the two in step).
CONSENT_VERSION = "2"
#: The consent text versions a person takes part under, and may agree to. Someone who agreed
#: to a version not listed here takes part again only once they have read one of these and
#: agreed (``consent_outdated``, ``participants consent``). Version 1 promised that a change of
#: the text is read and agreed to again before anything more is recorded, so version 2 (which
#: adds only what may be ticked apart, ``KEPT_RAW``) is the only one: a version 1 consent is out
#: of date, what was kept under it stays, and nothing of ``KEPT_RAW`` is ever kept for anyone who
#: did not read version 2 and tick it (``keeps``).
AGREEABLE: Tuple[str, ...] = ("2",)
#: The first version under which ``KEPT_RAW`` may be agreed to.
RAW_FROM = "2"
#: Roles that take part only with a consent record.
NEEDS_CONSENT = ("researcher", "guest")
#: Roles that visit the world in person, and so are given a join token.
VISITS = ("owner", "researcher", "guest")
#: Where a person's join token is written for them, in the record's folder.
JOIN_FOLDER = "join"
#: The world's visitors file, written beside the registry unless told otherwise.
VISITORS_NAME = "visitors.json"
#: Where the registry keeps the salted digests of the names of people who withdrew.
WITHDRAWN_NAMES = "withdrawn_names"


class RegistryError(ValueError):
    """A registry entry that cannot be made or found as asked."""


def _recordable(what: Sequence[str], text_version) -> None:
    """``RegistryError`` unless every kind in ``what`` may be agreed to under ``text_version``: one of
    ``RECORDED``, or of ``KEPT_RAW`` under version ``RAW_FROM`` or later."""
    unknown = [w for w in what if w not in RECORDED + KEPT_RAW]
    if unknown:
        raise RegistryError(f"cannot record {', '.join(unknown)}: one of {', '.join(RECORDED + KEPT_RAW)}")
    raw = [w for w in what if w in KEPT_RAW]
    if raw and not (str(text_version).isdigit() and int(text_version) >= int(RAW_FROM)):
        raise RegistryError(f"{', '.join(raw)} may be agreed to only under version {RAW_FROM} of the consent "
                            f"text or later (docs/research/consent.md): version {text_version} does not say it")


def _in_containers() -> bool:
    """Run by ./hbp in a container (the image sets HBP_CONTAINER): the record's files are inside
    volumes, and what the owner does next is an ./hbp command, not a path to copy."""
    return bool(os.environ.get("HBP_CONTAINER"))


def today_utc() -> str:
    """Today's date in UTC, as ``YYYY-MM-DD``."""
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")


def withdrew_message(name: str) -> str:
    """What a session that names someone who withdrew is refused with."""
    return (f"{name} withdrew from the research and was forgotten, and takes part no more: they "
            f"come back only by consenting again, which registers them anew with a new pseudonym "
            f"(python -m brain.research.participants add, with their consent)")


def consent_outdated(entry: Dict[str, Any]) -> str:
    """Why ``entry``'s consent is to a text older than any they may take part under
    (``AGREEABLE``; "" when it is not, or their role needs none): they consent again before
    they take part again."""
    consent = (entry or {}).get("consent") or {}
    if entry.get("role") not in NEEDS_CONSENT or not consent:
        return ""
    version = str(consent.get("text_version", ""))
    if version in AGREEABLE:
        return ""
    return (f"{entry.get('pseudonym', '?')} consented to version {version or '?'} of the consent text; "
            f"it is now version {CONSENT_VERSION} (docs/research/consent.md). They take part again once "
            f"they have read it and agreed, and the owner has recorded that as the account that writes "
            f"the registry: python -m brain.research.participants consent NAME --consent-version "
            f"{CONSENT_VERSION} (on the Spark with its own accounts: sudo -u hbp-record ... --root "
            f"/srv/hbp/research; docs/operations.md, section 6)")


def keeps(entry: Optional[Dict[str, Any]], kind: str) -> bool:
    """Whether ``kind`` (``KEPT_RAW``: ``voice_clips``, ``face_crops``) may be kept for ``entry``: the
    owner, whose decision it is, and the household (small models, not people) always; a researcher
    or guest only under a consent to version ``RAW_FROM`` or later with ``kind`` ticked, not
    withdrawn. No entry (a stranger, someone met before their name was known): never."""
    if not entry or entry.get("withdrawn") or kind not in KEPT_RAW:
        return False
    if entry.get("role") not in NEEDS_CONSENT:
        return True
    consent = entry.get("consent") or {}
    version = str(consent.get("text_version", ""))
    return version.isdigit() and int(version) >= int(RAW_FROM) and kind in (consent.get("recorded") or [])


def trip_consent(entry: Dict[str, Any]) -> bool:
    """Whether the life may take ``entry``'s voice prints and face views with it on a training
    trip outside the house (``./hbp trip``): the owner (whose decision trips are) and the
    household (small models, not people) always; a researcher or guest whenever they have a
    consent record, since the consent text includes trips. Their biometric data was kept under
    that consent, so it goes even while their consent is out of date (``consent_outdated``
    stops anything new being recorded about them, not what already was)."""
    entry = entry or {}
    return entry.get("role") not in NEEDS_CONSENT or bool(entry.get("consent"))


# ------------------------------------------------------------------ what may be recorded
#: Kinds of row whose ``text`` is the words of the one who acted (``who``; a heard line's
#: ``speaker``): what a person who did not agree that their words may be recorded leaves
#: out of the record.
WORD_KINDS = ("heard", "request")


def not_recorded(scope: str) -> str:
    """What stands where a person's ``scope`` (one of ``RECORDED``) would have been
    recorded but was not, for want of their consent: the record says so, and no more."""
    return f"[not recorded: no consent to record their {scope}]"


def withheld(entry: Dict[str, Any]) -> FrozenSet[str]:
    """What may not be recorded about a registered person (of ``RECORDED``;
    ``docs/research/consent.md``, "Anything you do not tick is not recorded about you, or
    you cannot take part in that way"): nothing for the owner and the household (they take
    part without a consent record); for a researcher or guest, every scope their consent
    does not list, and every scope while they have no consent record or theirs is to an
    older text (``consent_outdated``: nothing about them is recorded until they agree to
    the current one); everything for one who withdrew."""
    entry = entry or {}
    if entry.get("withdrawn"):
        return frozenset(RECORDED)
    if entry.get("role") not in NEEDS_CONSENT:
        return frozenset()
    consent = entry.get("consent") or {}
    if not consent or consent_outdated(entry):
        return frozenset(RECORDED)
    return frozenset(RECORDED) - set(consent.get("recorded") or [])


def visit_refused(entry: Dict[str, Any]) -> str:
    """Why a registered person may not visit the world in person, or "" when they may.
    Their body's movement in the world is recorded and perceived wherever they go: one
    who did not agree that their movement may be recorded cannot take part that way, and
    neither can one whose consent is to an older text, until they agree to the current
    one (``withheld``). They may still take part without a body of their own."""
    entry = entry or {}
    if "movement" not in withheld(entry) or entry.get("withdrawn"):
        return ""
    who = entry.get("pseudonym", "?")
    outdated = consent_outdated(entry)
    if outdated or not entry.get("consent"):
        return (f"{who} visits again once they have read the consent text as it is now and agreed "
                f"(version {CONSENT_VERSION}, docs/research/consent.md): until then nothing about them is "
                f"recorded, and in the world their movement would be")
    return (f"{who} did not agree that their movement in the world may be recorded, so they cannot visit it "
            f"in person (docs/research/consent.md); they take part without a body of their own")


class Consents:
    """What may not be recorded about whom (``withheld``), by name: each registered name
    and the nicknames its entry lists (``aliases``), found in any spelling of it
    (``world.join_tokens.fold_name``). A name the registry does not have is withheld
    nothing: it may take part, and its session says so (``contract.md`` §3).

    ``row`` applies it to a record row as the record's writer is given it; the life reads
    ``withheld`` for what reaches its memories (``brain/research/capture.py``,
    ``withhold``)."""

    def __init__(self, table: Optional[Dict[str, Iterable[str]]] = None,
                 kept: Optional[Dict[str, Iterable[str]]] = None):
        from world.join_tokens import fold_name

        #: ``{name: withheld scopes}``, only names withheld something.
        self.table: Dict[str, FrozenSet[str]] = {str(n): frozenset(str(s) for s in scopes)
                                                 for n, scopes in (table or {}).items() if scopes}
        self._folded = {fold_name(n): scopes for n, scopes in self.table.items() if fold_name(n)}
        #: ``{name: kinds of KEPT_RAW that may be kept}``: what is kept as it is, by consent only
        #: (``keeps``); a name not here keeps nothing.
        self.kept: Dict[str, FrozenSet[str]] = {str(n): frozenset(str(k) for k in kinds)
                                                for n, kinds in (kept or {}).items() if kinds}
        self._kept_folded = {fold_name(n): kinds for n, kinds in self.kept.items() if fold_name(n)}
        self._finders: Dict[str, Any] = {}

    @classmethod
    def of(cls, people: Dict[str, Dict[str, Any]]) -> "Consents":
        """The consents of a registry's people (``{name: entry}``)."""
        table: Dict[str, FrozenSet[str]] = {}
        kept: Dict[str, FrozenSet[str]] = {}
        for key, entry in (people or {}).items():
            if str(key).startswith(FORGOTTEN):
                continue                          # withdrawn: their name is nowhere
            scopes = withheld(entry or {})
            kinds = frozenset(k for k in KEPT_RAW if keeps(entry or {}, k))
            for name in [key, *[str(a) for a in (entry or {}).get("aliases") or []]]:
                if scopes and str(name).strip():
                    table[str(name).strip()] = scopes
                if kinds and str(name).strip():
                    kept[str(name).strip()] = kinds
        return cls(table, kept)

    def keeps(self, name: Any, kind: str) -> bool:
        """Whether ``kind`` (of ``KEPT_RAW``) may be kept about ``name``: only by their consent."""
        from world.join_tokens import fold_name

        return isinstance(name, str) and bool(name) and kind in self._kept_folded.get(fold_name(name), frozenset())

    def kept_table(self) -> Dict[str, List[str]]:
        """``{name: [kinds]}`` as JSON holds it (the record's writer gives the life this too)."""
        return {name: sorted(kinds) for name, kinds in sorted(self.kept.items())}

    def __bool__(self) -> bool:
        return bool(self.table)

    def withheld(self, name: Any) -> FrozenSet[str]:
        """The scopes not recorded about ``name`` (empty for anyone else)."""
        from world.join_tokens import fold_name

        return self._folded.get(fold_name(name), frozenset()) if isinstance(name, str) and name else frozenset()

    def names(self, scope: str) -> List[str]:
        """Every name withheld ``scope``."""
        return sorted(n for n, scopes in self.table.items() if scope in scopes)

    def as_table(self) -> Dict[str, List[str]]:
        """``{name: [scopes]}`` as JSON holds it (the record's writer gives the life this)."""
        return {name: sorted(scopes) for name, scopes in sorted(self.table.items())}

    def _finder(self, scope: str):
        if scope not in self._finders:
            from .names import NameFinder

            self._finders[scope] = NameFinder(self.names(scope))
        return self._finders[scope]

    def row(self, kind: str, data: Dict[str, Any], who: str = "") -> Dict[str, Any]:
        """A record row's ``data`` as it may be recorded: the words of one who did not agree
        that their words may be (a heard line they spoke, a request they made) and a
        world event that names one who did not agree that their movement may be, each
        replaced by ``not_recorded``, with ``withheld`` saying which. Anything else as it
        is (the entity's own words and state are its own)."""
        if not self.table or not isinstance(data, dict):
            return data
        out, kept = dict(data), set()
        actor = data.get("speaker") if kind == "heard" and data.get("speaker") else who
        if kind in WORD_KINDS and "words" in self.withheld(actor) and isinstance(out.get("text"), str):
            out["text"] = not_recorded("words")
            kept.add("words")
        if kind == "world" and isinstance(out.get("text"), str) and self._finder("movement").holds(out["text"]):
            out["text"] = not_recorded("movement")
            kept.add("movement")
        if kept:
            out["withheld"] = sorted(set(out.get("withheld") or []) | kept)
        return out


def forgotten_key(pseudonym: str) -> str:
    """The key a withdrawn person's entry is kept under: no name, the pseudonym."""
    return f"{FORGOTTEN} {pseudonym}"


def _current(text_version: str) -> None:
    """Only a consent text one may take part under (``AGREEABLE``) can be agreed to: anyone
    who read an older one reads this one first."""
    if str(text_version) not in AGREEABLE:
        raise RegistryError(f"version {text_version} is not the consent text as it is now: they read "
                            f"version {CONSENT_VERSION} (docs/research/consent.md) and agree to it "
                            f"(--consent-version {CONSENT_VERSION})")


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
        """The registry of the record at ``root`` (``participants.json``)."""
        return cls(Path(root) / REGISTRY_NAME)

    @classmethod
    def from_text(cls, text: str, label: str = "<standard input>") -> "Registry":
        """A registry read from text (``show NAME --as-registry``, piped to an account that
        cannot read the record's folder); it is not saved anywhere."""
        registry = cls(Path("/nonexistent") / label)
        data = json.loads(text)
        if not isinstance(data, dict) or not isinstance(data.get("people"), dict):
            raise ValueError(f"{label} is not a registry")
        registry.data = data
        return registry

    @property
    def people(self) -> Dict[str, Dict[str, Any]]:
        """Every entry, by its key (a name, or ``[forgotten] R01`` for one withdrawn)."""
        return self.data["people"]

    # -------------------------------------------------------------- reading
    def find(self, who: str) -> Tuple[str, Dict[str, Any]]:
        """``(key, entry)`` for a name or a pseudonym, in any spelling of it
        (``world.join_tokens.fold_name``: letter case, folded letters, accents). KeyError
        if neither."""
        from world.join_tokens import fold_name

        wanted = str(who).strip()
        folded = fold_name(wanted)
        for key, entry in self.people.items():
            if fold_name(key) == folded:
                return key, entry
        for key, entry in self.people.items():
            if fold_name(str(entry.get("pseudonym", ""))) == folded:
                return key, entry
        raise KeyError(f"nobody called or pseudonymised {wanted!r} is in {self.path}")

    def pseudonym(self, name: str) -> Optional[str]:
        """The pseudonym of a name, or None: what exports put in place of names."""
        try:
            return str(self.find(name)[1]["pseudonym"])
        except KeyError:
            return None

    def active(self) -> Dict[str, Dict[str, Any]]:
        """The entries of everyone who has not withdrawn."""
        return {k: e for k, e in self.people.items() if not e.get("withdrawn")}

    def allows(self, name: str, what: Optional[str] = None) -> Tuple[bool, str]:
        """Whether ``name`` is registered, has not withdrawn, has a consent record if
        their role needs one, and (``what``, one of ``RECORDED``) agreed that it may be
        recorded; if not, why not, in words."""
        try:
            key, entry = self.find(name)
        except KeyError as error:
            if self.withdrew(name):
                return False, withdrew_message(str(name).strip())
            return False, str(error.args[0])
        if entry.get("withdrawn"):
            return False, f"{entry['pseudonym']} withdrew on {entry['withdrawn']}"
        if entry.get("role") not in NEEDS_CONSENT:
            return True, ""
        consent = entry.get("consent") or {}
        if not consent:
            return False, f"{key} ({entry['pseudonym']}) has no consent record"
        outdated = consent_outdated(entry)
        if outdated:
            return False, outdated
        if what is not None and what not in (consent.get("recorded") or []):
            return False, (f"{key} ({entry['pseudonym']}) did not agree that their {what} may "
                           f"be recorded (consent: {', '.join(consent.get('recorded') or []) or 'nothing'})")
        return True, ""

    def check(self, participants: Sequence[Dict[str, str]]) -> List[str]:
        """A session's participants against the registry (``record.check_participants``):
        ``ParticipantRefused`` for one who withdrew, found by pseudonym or, once their name
        is kept nowhere, by the digest of it (``withdrew``); and for one whose role says
        they are someone else than the registry's entry of that name — a person of the
        house given a registered person's name, or a visitor given the name of one of the
        house — since the record knows people by name and would take one for the other.
        Returns the names it does not have (they may take part; ``begin`` notes it)."""
        from .record import ParticipantRefused

        unknown: List[str] = []
        for person in participants:
            name = str((person or {}).get("name", "") or "").strip()
            role = str((person or {}).get("role", "") or "").strip()
            if not name:
                continue
            try:
                key, entry = self.find(name)
            except KeyError:
                if self.withdrew(name):
                    hint = (f" If {name} here is one of the house who shares their name, register them as "
                            f"such first (participants add {name} --role household)." if role == "household" else "")
                    raise ParticipantRefused(withdrew_message(name) + "." + hint) from None
                unknown.append(name)
                continue
            if entry.get("withdrawn"):
                raise ParticipantRefused(f"{entry.get('pseudonym', name)} withdrew on {entry['withdrawn']} "
                                         f"and takes part no more")
            outdated = consent_outdated(entry)
            if outdated:
                raise ParticipantRefused(outdated)
            registered = str(entry.get("role") or "")
            if role and registered and (role == "household") != (registered == "household"):
                if role == "household":
                    raise ParticipantRefused(
                        f"{key} is in the participants registry as a {registered} ({entry.get('pseudonym')}), "
                        f"not one of the house: a person of the house who shares their name would be taken "
                        f"for them in the record and its exports. Name the participants as the registry has "
                        f"them, or give the person of the house another name.")
                raise ParticipantRefused(
                    f"{key} is one of the house in the participants registry ({entry.get('pseudonym')}), not "
                    f"a {role}: a visitor who shares their name would be taken for them in the record and "
                    f"its exports. Visit under the name you are registered by.")
        return unknown

    # -------------------------------------------------------------- who withdrew
    def withdrawn_names(self) -> Dict[str, Any]:
        """``{"salt", "names"}``: the salted digest (``world.join_tokens.name_digest``) of
        the name of each person who withdrew, sorted, with nothing else beside it (no
        pseudonym, no date); {} when nobody has. The visitors file carries the same."""
        value = self.data.get(WITHDRAWN_NAMES)
        return dict(value) if isinstance(value, dict) else {}

    def withdrew(self, name: str) -> bool:
        """Whether ``name`` is the name of someone who withdrew (by its digest)."""
        from world.join_tokens import withdrawn_names, withdrew

        return withdrew(name, withdrawn_names(self.data.get(WITHDRAWN_NAMES)))

    def keep_withdrawn(self, name: str) -> None:
        """Keep ``name`` among the names of people who withdrew: its salted digests only
        (``world.join_tokens.name_digests``: as the realistic world computes it, and of its
        folded form, which every spelling of it shares). The salt is made with the first
        (random, 16 bytes) and kept, so a name can be checked again later."""
        import secrets

        from world.join_tokens import name_digests

        name = str(name or "").strip()
        if not name or name.startswith(FORGOTTEN):
            return
        kept = self.data.get(WITHDRAWN_NAMES)
        kept = dict(kept) if isinstance(kept, dict) else {}
        salt = str(kept.get("salt") or "") or secrets.token_hex(16)
        names = {str(n) for n in kept.get("names") or []}
        names.update(name_digests(name, salt))
        self.data[WITHDRAWN_NAMES] = {"salt": salt, "names": sorted(names)}

    def unkeep_withdrawn(self, name: str) -> bool:
        """Take ``name``'s digests away (they registered again). Returns whether one was
        there."""
        from world.join_tokens import name_digests

        kept = self.withdrawn_names()
        mine = [d for d in name_digests(name, str(kept.get("salt") or "")) if d]
        names = [str(n) for n in kept.get("names") or []]
        if not any(d in names for d in mine):
            return False
        names = [n for n in names if n not in mine]
        if names:
            self.data[WITHDRAWN_NAMES] = {"salt": kept["salt"], "names": names}
        else:
            self.data.pop(WITHDRAWN_NAMES, None)
        return True

    # -------------------------------------------------------------- writing
    def next_pseudonym(self, role: str) -> str:
        """The next pseudonym for ``role``: its letter and the number after the highest ever
        issued for it (kept in ``issued``, so a withdrawn person's number is never given
        again)."""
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
        a consent text version; ``recorded`` defaults to everything in ``RECORDED``.

        Someone who withdrew comes back this way only: a new entry and a new pseudonym,
        never their old one (their old data was forgotten, and the old pseudonym may still
        label finished pseudonymised analyses: nothing may tie the two together). The
        digest of their name is taken away, so the name is refused no more, and nothing in
        the registry links the name to the withdrawal. The same for one of the house given
        that name: the registry then knows the name as theirs."""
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
            _current(text_version)
            what = list(RECORDED if recorded is None else recorded)
            _recordable(what, text_version)
            date = consent_date or today_utc()
            dt.date.fromisoformat(date)                      # a date, or ValueError
            consent = {"date": date, "text_version": str(text_version),
                       "recorded": [w for w in RECORDED + KEPT_RAW if w in what]}
        pseudonym = self.next_pseudonym(role)
        entry = {"pseudonym": pseudonym, "role": role, "consent": consent, "withdrawn": None}
        self.unkeep_withdrawn(name)
        self.people[name] = entry
        letter = ROLES[role]
        issued = self.data.setdefault("issued", {})
        issued[letter] = max(int(issued.get(letter, 0)), int(pseudonym[1:]))
        return entry

    def consent(self, who: str, text_version: str, consent_date: Optional[str] = None,
                recorded: Optional[Sequence[str]] = None) -> Dict[str, Any]:
        """``who`` (a name or pseudonym, not withdrawn) read the consent text as it is now
        and agreed again: their consent record becomes the new one, and the one before is
        kept in ``consent_history``. Same entry, same pseudonym: they never left. Only a text
        one takes part under (``AGREEABLE``) can be agreed to; ``recorded`` defaults to what
        they agreed to before."""
        key, entry = self.find(who)
        if entry.get("withdrawn"):
            raise RegistryError(f"{entry['pseudonym']} withdrew: they come back only as a new "
                                f"registration (participants add)")
        if entry.get("role") not in NEEDS_CONSENT:
            raise RegistryError(f"{key} is {entry.get('role')}: that role takes part without a consent record")
        _current(text_version)
        before = entry.get("consent") or {}
        what = list(before.get("recorded") or RECORDED) if recorded is None else list(recorded)
        _recordable(what, text_version)
        date = consent_date or today_utc()
        dt.date.fromisoformat(date)                      # a date, or ValueError
        if before:
            entry.setdefault("consent_history", []).append(before)
        entry["consent"] = {"date": date, "text_version": str(text_version),
                            "recorded": [w for w in RECORDED + KEPT_RAW if w in what]}
        return entry

    def record_withdrawn(self, role: str, date: Optional[str] = None,
                         pseudonym: Optional[str] = None, name: Optional[str] = None) -> str:
        """Someone forgotten who was never registered (a visitor who asked afterwards):
        an entry with a pseudonym of their own, no name and no consent record, so the
        ``forget`` row can say who without saying who; and the digest of ``name``
        (``keep_withdrawn``), so a session that names them is refused from now on. Returns
        the pseudonym."""
        pseudonym = pseudonym or self.next_pseudonym(role)
        self.people[forgotten_key(pseudonym)] = {"pseudonym": pseudonym, "role": role,
                                                 "consent": None, "withdrawn": date or today_utc()}
        issued = self.data.setdefault("issued", {})
        issued[pseudonym[0]] = max(int(issued.get(pseudonym[0], 0)), int(pseudonym[1:]))
        if name:
            self.keep_withdrawn(name)
        return pseudonym

    def withdraw(self, key: str, date: Optional[str] = None) -> str:
        """Mark ``key`` withdrawn on ``date`` and re-key it without the name, keeping only
        the digest of the name (``keep_withdrawn``) apart from the entry. The nicknames the
        entry lists (``aliases``) are names too: they leave the entry, and their digests are
        kept beside the name's, so a session naming them by one is refused as well.
        Returns the new key."""
        entry = self.people.pop(key)
        entry["withdrawn"] = date or today_utc()
        nicknames = [str(a) for a in entry.pop("aliases", None) or []]
        new = forgotten_key(entry["pseudonym"])
        self.people[new] = entry
        for name in [key, *nicknames]:
            self.keep_withdrawn(name)
        return new

    def save(self) -> None:
        """Owner-only (0600) — or 0640 in a record shared with its readers' group
        (``record.shared_with_group``: the research page reads names when asked); whole or
        not at all (``record.write_atomically``)."""
        from .record import file_mode, write_atomically

        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Through a temporary file made new, never through a link (one planted there would
        # take every name in the registry elsewhere), synced before it replaces the file.
        written = write_atomically(self.path, json.dumps(self.data, ensure_ascii=False, indent=1) + "\n",
                                   mode=file_mode(self.path.parent))
        os.chmod(written, file_mode(self.path.parent))


# ------------------------------------------------------------------ join tokens
def join_token_path(root: PathLike, pseudonym: str) -> Path:
    """Where the join token file of ``pseudonym`` is kept:
    ``<root>/join/<pseudonym>.token``."""
    return Path(root) / JOIN_FOLDER / f"{pseudonym}.token"


def issue_join_token(registry: Registry, who: str, root: PathLike) -> Tuple[str, Path]:
    """A new join token for ``who`` (a name or a pseudonym): its SHA-256 goes into their
    entry (``"join"``), the token itself into ``research/join/<pseudonym>.token`` (0600, in a
    0700 folder, never through a link) for them. Returns ``(token, path)``; the registry is
    not saved here."""
    import secrets

    from world.join_tokens import digest

    key, entry = registry.find(who)
    if entry.get("withdrawn"):
        raise RegistryError(f"{entry['pseudonym']} withdrew: no join token")
    if entry.get("role") not in VISITS:
        raise RegistryError(f"{key} is {entry.get('role')}: only people who visit get a join token")
    token = secrets.token_urlsafe(32)
    path = join_token_path(root, entry["pseudonym"])
    path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    if path.is_symlink():
        path.unlink()
    handle = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(handle, "w", encoding="utf-8") as out:
        os.fchmod(out.fileno(), 0o600)
        out.write(token + "\n")
    entry["join"] = {"sha256": digest(token), "issued": today_utc()}
    return token, path


def visitors(registry: Registry) -> Dict[str, Dict[str, str]]:
    """Who may join the world under their own name: everyone active with a join token who
    may visit in person (``visit_refused``)."""
    return {key: {"sha256": entry["join"]["sha256"], "pseudonym": entry.get("pseudonym", "")}
            for key, entry in registry.active().items()
            if isinstance(entry.get("join"), dict) and entry["join"].get("sha256") and not visit_refused(entry)}


def refused_visitors(registry: Registry) -> Dict[str, str]:
    """``{name: why}`` for everyone active who may not visit in person (``visit_refused``):
    the visitors file lists them so, and the world refuses a join under their name (or a
    nickname of theirs), saying why, with any token and whether or not guests are let in."""
    out: Dict[str, str] = {}
    for key, entry in registry.active().items():
        why = visit_refused(entry)
        if why and entry.get("role") in VISITS:
            for name in [key, *[str(a) for a in entry.get("aliases") or []]]:
                if name.strip():
                    out[name.strip()] = why
    return out


def visitors_file(root: PathLike, given: Optional[PathLike] = None) -> Path:
    """Where the visitors file is written: ``given``, else ``visitors.json`` in the record's
    folder (written by the account that writes the registry; the owner copies it to the
    world PC)."""
    return Path(given) if given else Path(root) / VISITORS_NAME


def write_visitors_file(registry: Registry, path: PathLike) -> Path:
    """The world's visitors file (``world/join_tokens.py``): names and token digests, the
    digests of the names of people who withdrew (``Registry.withdrawn_names``), so the
    world refuses a join under one of them, and those who may not visit in person with why
    (``refused_visitors``: no consent to their movement being recorded, or consent to an
    older text), whose joins it refuses too. Owner-only — or 0640 in a record shared with
    its readers' group, as the registry (``record.file_mode``), so the owner can copy it to
    the world PC."""
    from world.join_tokens import write_visitors

    from .record import file_mode

    written = write_visitors(path, visitors(registry), withdrawn=registry.withdrawn_names(),
                             refused=refused_visitors(registry))
    mode = file_mode(written.parent)
    if mode != 0o600:
        os.chmod(written, mode)
    return written


def _kept(path: PathLike) -> Optional[Tuple[bytes, int]]:
    """A file's bytes and mode as they are now (never through a link), or None if there
    is none: what ``save_with_visitors`` puts back."""
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        return None
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(fd, "rb") as handle:
        return handle.read(), stat.S_IMODE(os.fstat(handle.fileno()).st_mode)


def _put_back(path: Path, kept: Optional[Tuple[bytes, int]]) -> None:
    """Put a file back as ``_kept`` read it: its bytes and mode, through a temporary file,
    never through a link; ``None`` (there was none) removes it."""
    if kept is None:
        if path.is_symlink() or path.exists():
            path.unlink()
        return
    data, mode = kept
    temporary = path.with_name(path.name + ".back")
    if temporary.is_symlink() or temporary.exists():
        temporary.unlink()
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), mode)
    with os.fdopen(fd, "wb") as out:
        os.fchmod(out.fileno(), mode)
        out.write(data)
        out.flush()
        os.fsync(out.fileno())
    os.replace(temporary, path)


def save_with_visitors(registry: Registry, path: PathLike,
                       restore: Sequence[Tuple[PathLike, Optional[Tuple[bytes, int]]]] = ()) -> Path:
    """Save the registry and write the world's visitors file from it, as one change: if
    either cannot be written (a folder this account may not write), both stay as they were
    on disk, and so does each file in ``restore`` (``(path, _kept(path))`` taken before the
    change: a join token file written for it), and the error is raised. Returns the
    visitors file."""
    path = Path(path)
    before = _kept(path)
    try:
        written = write_visitors_file(registry, path)
        registry.save()                     # atomic: on failure the old registry stands
    except BaseException:
        for where, kept in [(path, before), *restore]:
            try:
                _put_back(Path(where), kept)
            except OSError:
                pass
        raise
    return written


def forget_join_tokens(registry: Registry, root: PathLike) -> int:
    """Drop the join tokens of everyone withdrawn (their digest, their token file). Returns
    how many."""
    dropped = 0
    for entry in registry.people.values():
        if entry.get("withdrawn") and entry.pop("join", None) is not None:
            dropped += 1
        if entry.get("withdrawn"):
            path = join_token_path(root, str(entry.get("pseudonym", "")))
            if path.exists() or path.is_symlink():
                path.unlink()
    return dropped


# ------------------------------------------------------------------ enrolment
def enrol_script() -> Path:
    """The owner's enrolment script, ``scripts/enrol_owner.py``."""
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
_WRITER_HINT = ("Run it as the account that writes the record (on the Spark with its own "
                "accounts: sudo -u hbp-record ... --root /srv/hbp/research; docs/operations.md, section 6).")


def _print_list(registry: Registry) -> None:
    """Print the registry as a table (``list``): pseudonym, role, consent, withdrawal and
    name."""
    if not registry.people:
        print(f"Nobody is registered in {registry.path}.")
        return
    print(f"{'pseudonym':<10} {'role':<11} {'consent':<22} {'withdrawn':<11} name")
    for key, entry in sorted(registry.people.items(), key=lambda item: item[1].get("pseudonym", "")):
        consent = entry.get("consent") or {}
        agreed = (f"{consent.get('date', '?')} v{consent.get('text_version', '?')}" if consent else "-")
        agreed += " (old)" if consent_outdated(entry) else ""
        print(f"{entry.get('pseudonym', '?'):<10} {entry.get('role', '?'):<11} {agreed:<22} "
              f"{entry.get('withdrawn') or '-':<11} {key}")
    if registry.withdrawn_names().get("names"):
        print("The names of people who withdrew are kept as salted digests, not as written (a name may have "
              "two, one for each way it is compared): a session or a join that names them is refused.")


#: Where the stores are in one account's checkout, unless told otherwise.
STORE_DEFAULTS = {"checkpoint": "checkpoints/life.pt", "household_memory": "world/.people",
                  "journal": "corpora/text/learned/journal.txt", "experiments": "experiments"}


def _stores(args):
    """The stores the arguments name, in this checkout (one account: a single-user setup).
    An argument not given is its default (``STORE_DEFAULTS``); ``''`` is none."""
    from .governance import Stores

    def given(name: str) -> Optional[Path]:
        value = getattr(args, name, "")
        if value is None and name == "experiments":         # where forks are made: fork.default_experiments
            value = os.environ.get("HBP_EXPERIMENTS", "").strip() or None
        value = STORE_DEFAULTS[name] if value is None else value
        return Path(value) if value else None

    return Stores(record=args.root, checkpoint=given("checkpoint"), household=given("household_memory"),
                  journal=given("journal"), sweep=[Path(f) for f in getattr(args, "sweep", []) if f],
                  experiments=given("experiments"))


def _life_paths(args):
    """Between two accounts: where the life pass finds the life's stores. What is not
    given it takes from the life's own settings (``--life-env``) in its checkout
    (``--life-dir``), as the life's account: the owner cannot read them."""
    from .governance import LifePaths

    return LifePaths(life_dir=str(args.life_dir), life_env=str(args.life_env), checkpoint=args.checkpoint,
                     household=args.household_memory, journal=args.journal,
                     experiments=getattr(args, "experiments", None), sweep=list(getattr(args, "sweep", [])))


def _writer_socket(args) -> Optional[str]:
    """The record's writer to forget through, if there is one (``--socket``, else
    ``$HBP_RECORD_SOCKET``): then forgetting runs in two passes."""
    from .recorder import writer_socket

    return writer_socket(getattr(args, "socket", None))


def _writer_elsewhere(args) -> str:
    """Why forgetting must go through the record's writer, when the record at ``--root`` is
    held by a writer running as another account (``.writer``, its lock, is that account's)
    and no socket was given; "" otherwise. Without the socket it would count the record as
    a reader and the life's stores where this process looks (not the life's): nothing."""
    lock = Path(args.root) / ".writer"
    try:
        holder = lock.stat().st_uid
    except OSError:
        return ""
    if holder == os.getuid():
        return ""
    try:
        import pwd

        account = pwd.getpwuid(holder).pw_name
    except (KeyError, ImportError):
        account = f"uid {holder}"
    return (f"Nothing was changed: the record at {args.root} is written by its own writer ({account}), so "
            f"forgetting runs in two passes through it. Give --socket /run/hbp-record/record.sock (or "
            f"export HBP_RECORD_SOCKET=/run/hbp-record/record.sock), as yourself (docs/operations.md, "
            f"section 6).")


def _withdraw_between_accounts(args, socket: str, who: str, dry_run: bool, log=print):
    """``governance.withdraw_split``: the life pass as ``--life-account``, the record pass
    in the writer at ``socket``."""
    from .governance import LifeRunner, withdraw_split

    runner = LifeRunner(_life_paths(args), account=args.life_account,
                        sandbox=not getattr(args, "no_sandbox", False))
    return withdraw_split(who, socket, runner, also=getattr(args, "also", []), role=getattr(args, "role", "guest"),
                          case_sensitive=True if getattr(args, "case_sensitive", False) else None,
                          dry_run=dry_run, log=log)


def _store_arguments(parser: argparse.ArgumentParser) -> None:
    """The options ``withdraw`` takes for where the life keeps what it keeps."""
    # Text, not Path: Path("") is ".", and '' must mean "none", not this folder. None (not
    # given): the default here, or, between two accounts, what the life's settings say.
    parser.add_argument("--checkpoint", default=None,
                        help="the checkpoint the life lives on: its folder holds the mind state, "
                             f"memory and diary (default {STORE_DEFAULTS['checkpoint']}; between two "
                             "accounts, CHECKPOINT in the life's settings)")
    parser.add_argument("--household-memory", default=None,
                        help="what the people of the house remember, if it is on this machine ('' for "
                             f"none; default {STORE_DEFAULTS['household_memory']}, when it is there; on "
                             "the world PC: python -m brain.research.governance household)")
    parser.add_argument("--journal", default=None,
                        help="the journal its nights learn from ('' for none; default "
                             f"{STORE_DEFAULTS['journal']}, in CORPORA between two accounts)")
    parser.add_argument("--experiments", default=None,
                        help="the life's fork experiments, each a copy of its memory with a record of its "
                             f"own ('' for none; default $HBP_EXPERIMENTS, else {STORE_DEFAULTS['experiments']}; "
                             "between two accounts, HBP_EXPERIMENTS in the life's settings)")
    parser.add_argument("--sweep", action="append", default=[], metavar="FOLDER",
                        help="another folder to clean and scan, such as workspace/ or exports kept "
                             "elsewhere (repeatable; between two accounts, the life's workspace/ by default)")
    parser.add_argument("--socket", default=None,
                        help="the record's writer (default $HBP_RECORD_SOCKET): given, forgetting runs in "
                             "two passes, the record's inside the writer and the life's as --life-account")
    parser.add_argument("--life-account", default="hbp-life",
                        help="between two accounts: the life's account, which the life pass runs as "
                             "(through deploy/as_life.py, in its service's sandbox; default %(default)s)")
    parser.add_argument("--no-sandbox", action="store_true",
                        help="between two accounts, where systemd does not run: the life pass through "
                             "sudo -u, without the life's sandbox (said and logged by deploy/as_life.py)")
    parser.add_argument("--life-dir", type=Path, default=Path("/srv/hbp/life/human-brain-project"),
                        help="between two accounts: the life's checkout, where relative --checkpoint, "
                             "--household-memory, --journal and --sweep are (default %(default)s)")
    parser.add_argument("--life-env", type=Path, default=Path("/etc/hbp/life.env"),
                        help="between two accounts: the life's settings, read by the life pass as the "
                             "life's account (default %(default)s)")


def main(argv: Optional[Sequence[str]] = None) -> int:
    """The command line (the module docstring). Arguments after ``--`` are passed to the
    enrolment script."""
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
    parser.add_argument("--visitors-file", type=Path, default=None,
                        help="the world's visitors file, written again on every change with the "
                             "registry (names and join-token digests; copy it to the world PC's "
                             f"world/visitors.json; default {VISITORS_NAME} in the record's folder)")

    again = sub.add_parser("consent", help="they read the consent text as it is now and agreed again "
                                           "(same pseudonym; the consent before is kept in its history)")
    again.add_argument("who", help="a name or a pseudonym")
    again.add_argument("--consent-version", required=True,
                       help=f"the version of docs/research/consent.md they read (this code's: {CONSENT_VERSION})")
    again.add_argument("--date", default=None, help="the date they consented (default: today, UTC)")
    again.add_argument("--recorded", default=None,
                       help="what they agreed may be recorded, comma-separated (default: as before)")

    sub.add_parser("list", help="everyone registered")

    token = sub.add_parser("token", help="a new join token for someone who visits (the old one stops "
                                         "working once the visitors file reaches the world PC)")
    token.add_argument("who", help="a name or a pseudonym")

    sub.add_parser("visitors", help="write the world's visitors file again (to --visitors-file)")

    show = sub.add_parser("show", help="one participant's entry")
    show.add_argument("who", help="a name or a pseudonym")
    show.add_argument("--holdings", action="store_true",
                      help="also count what the record and the life's stores keep about them")
    show.add_argument("--as-registry", action="store_true",
                      help="print a registry holding their entry alone (no join digest), for "
                           "scripts/enrol_owner.py --registry - run as the life's account")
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
    args.visitors_file = visitors_file(args.root, args.visitors_file)

    registry = Registry.at(args.root)
    if args.command == "add":
        recorded = [w.strip() for w in args.recorded.split(",") if w.strip()]
        again = registry.withdrew(args.name)
        try:
            entry = registry.add(args.name, args.role, consent_date=args.date,
                                 text_version=args.consent_version, recorded=recorded)
        except (RegistryError, ValueError) as error:
            print(f"Not added: {error}")
            return 2
        restore = []
        try:
            if args.role in VISITS:
                token_path = join_token_path(args.root, entry["pseudonym"])
                restore.append((token_path, _kept(token_path)))
                _, path = issue_join_token(registry, args.name, args.root)
            written = save_with_visitors(registry, args.visitors_file, restore)
        except OSError as error:
            print(f"Not added, nothing changed: {error}. {_WRITER_HINT}")
            return 1
        print(f"{args.name} is {entry['pseudonym']} ({args.role}) in {registry.path}.")
        if again:
            print(f"Someone called {args.name} withdrew before. This is a new registration with a new "
                  f"pseudonym: what was forgotten stays forgotten, and nothing here ties {entry['pseudonym']} "
                  f"to the old one. The name is no longer refused.")
        if args.role in VISITS and _in_containers():
            print(f"Their join token stays in the record: `./hbp participants handover {entry['pseudonym']} DIR` "
                  f"gives it to you, with the research token, to hand to them.")
        elif args.role in VISITS:
            print(f"Their join token: {path} (readable only by the record's account; give them the file, "
                  f"for the visit client's --join-token-file). The world learns it from {written}: "
                  f"copy that to the world PC (world/visitors.json there).")
        if passed:
            code = enrol(args.name, args.role, registry.path, passed)
            if code:
                print(f"Enrolment failed ({code}); the registry entry stands.")
                return code
            registry = Registry.at(args.root)
            key, entry = registry.find(args.name)
            wanted = [w for flag, w in (("--voice", "voice"), ("--record", "voice"), ("--look", "look"),
                                        ("--face", "face"), ("--face-camera", "face"))
                      if flag in passed]
            entry["enrolled"] = {"date": today_utc(), "with": sorted(set(wanted))}
            registry.save()
        return 0
    if args.command == "consent":
        recorded = (None if args.recorded is None
                    else [w.strip() for w in args.recorded.split(",") if w.strip()])
        try:
            entry = registry.consent(args.who, args.consent_version, consent_date=args.date, recorded=recorded)
            registry.save()
        except KeyError as error:
            print(f"Not changed: {error.args[0] if error.args else error}")
            return 1
        except (RegistryError, ValueError) as error:
            print(f"Not changed: {error}")
            return 2
        except OSError as error:
            print(f"Not changed: {error}. {_WRITER_HINT}")
            return 1
        consent = entry["consent"]
        print(f"{entry['pseudonym']} agreed to version {consent['text_version']} of the consent text on "
              f"{consent['date']} (may be recorded: {', '.join(consent['recorded']) or 'nothing'}); "
              f"they may take part again.")
        return 0
    if args.command == "list":
        _print_list(registry)
        return 0
    if args.command == "token":
        try:
            token_path = join_token_path(args.root, registry.find(args.who)[1]["pseudonym"])
            before = _kept(token_path)
            _, path = issue_join_token(registry, args.who, args.root)
            written = save_with_visitors(registry, args.visitors_file, [(token_path, before)])
        except (KeyError, RegistryError) as error:
            print(f"No token: {error.args[0] if error.args else error}")
            return 1
        except OSError as error:
            print(f"No new token, nothing changed: {error}. {_WRITER_HINT}")
            return 1
        if _in_containers():
            who = registry.find(args.who)[1]["pseudonym"]
            print(f"A new join token for {who}: `./hbp participants handover {who} DIR` gives it to you to hand "
                  f"over. The old one stops working once the world has the new visitors file.")
        else:
            print(f"A new join token: {path} (readable only by the record's account; give them the file). "
                  f"The old one stops working once {written} is copied to the world PC.")
        return 0
    if args.command == "visitors":
        try:
            path = write_visitors_file(registry, args.visitors_file)
        except OSError as error:
            print(f"The visitors file was not written: {error}. {_WRITER_HINT}")
            return 1
        count = len(visitors(registry))
        print(f"The visitors file: {count} {'person' if count == 1 else 'people'} may join under their own name"
              if _in_containers() else                # ./hbp takes it to the world, and says where
              f"{path}: {count} people may join under their own name. Copy it to the world PC.")
        return 0
    if args.command == "show":
        try:
            key, entry = registry.find(args.who)
        except KeyError as error:
            print(withdrew_message(args.who.strip()) + "; only a salted digest of the name is kept."
                  if registry.withdrew(args.who) else error.args[0])
            return 1
        if args.as_registry:
            alone = {k: v for k, v in entry.items() if k != "join"}
            print(json.dumps({"version": 1, "people": {key: alone}}, ensure_ascii=False, indent=1))
            return 0
        print(json.dumps({"key": key, **entry}, ensure_ascii=False, indent=1))
        if args.holdings:
            from .governance import AlreadyWithdrawn, LifeIsRunning, LifePassFailed, forget_person
            from .recorder import RECORDER_ERRORS

            socket = _writer_socket(args)
            if not socket and _writer_elsewhere(args):
                print(_writer_elsewhere(args))
                return 3
            try:
                report = (_withdraw_between_accounts(args, socket, args.who, True, log=lambda line: None)
                          if socket else forget_person(args.who, _stores(args), dry_run=True, log=lambda line: None))
            except (LifeIsRunning, AlreadyWithdrawn, LifePassFailed, *RECORDER_ERRORS) as error:
                print(str(error))
                return 3
            print(report.describe())
        return 0

    from .governance import DONE, AlreadyWithdrawn, LifeIsRunning, LifePassFailed, forget_person
    from .recorder import RECORDER_ERRORS

    if not _writer_socket(args) and _writer_elsewhere(args):
        print(_writer_elsewhere(args))
        return 3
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
    socket = _writer_socket(args)
    try:
        if socket:
            report = _withdraw_between_accounts(args, socket, args.who, args.dry_run)
        else:
            report = forget_person(args.who, _stores(args), also=args.also, dry_run=args.dry_run,
                                   role=args.role, case_sensitive=True if args.case_sensitive else None)
    except (LifeIsRunning, AlreadyWithdrawn, LifePassFailed, *RECORDER_ERRORS) as error:
        print(f"Nothing was changed. {error}" if not str(error).startswith("Nothing") else str(error))
        return 3
    print(report.describe())
    if not args.dry_run and report.passes.get("record") == DONE:
        # The record pass took their join token (file and digest) with the registry entry;
        # the world's visitors file is written here, from the registry as it is now.
        root = Path(report.record_root) if report.record_root else args.root
        try:
            path = write_visitors_file(Registry.at(root), args.visitors_file)
        except OSError as error:
            if _in_containers() and error.errno == errno.EROFS:
                # ./hbp withdraw runs this in the owner's container, where the record is read-only:
                # ./hbp writes the file next, as the record's account.
                print("The visitors file is the record's account's to write: ./hbp writes it again without them.")
            else:
                print(f"The visitors file was not written ({error}): python -m brain.research.participants "
                      f"--root {root} visitors, then copy it to the world PC. {_WRITER_HINT}")
        else:
            if _in_containers():
                print("Their join token is gone, and so is their name from the visitors file: `./hbp "
                      "visitors` takes it to the world, so it leaves there too.")
            else:
                print(f"Their join token is gone, and so is their name from {path}: copy it to the world PC "
                      f"(world/visitors.json there) so it leaves there too.")
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report.as_dict(), indent=1))
    return 0 if (args.dry_run or report.complete) else 4


if __name__ == "__main__":
    sys.exit(main())
