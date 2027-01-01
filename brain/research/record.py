"""The research record: everything the entity lived, in one tamper-evident log.

Researchers visit the entity to see how it reacts, and analyse what happened afterwards.
This is what they analyse. One append-only log, written by the living process, holds
what it heard, said and did, its internal state sampled through the day, the
researchers' sessions and markers, its measurements, its nights and its changes to
itself. Every row is chained to the one before it by a SHA-256 hash, across days and
restarts, so an edit to any row, a deleted row or a reordered row is found by
``verify``. The entity may change much of its own code; it may not change this file or
the record's folder (``brain/guard/selfchange.py``), and the chain shows if anything
did.

Layout under the root (``research/`` by default, never committed)::

    days/2027-01-05.jsonl     the chain, one file per UTC day, one JSON row per line
    sessions/<id>.json        one file per research session: who, what protocol, when
    head.json                 the last row's seq and hash (an anchor researchers can copy)
    anchors.jsonl             the local copy of the daily anchors (``anchor.py``)
    verified.jsonl            the verified prefix: closed days walked, with their digests
                              (``verified.py``)

The folder holds people's words and names: the writer makes it, and ``days/`` and
``sessions/``, readable by their owner only (0700), and every file it writes 0600, so
another account on the machine cannot read the record. A file is never written through
a symbolic link. A folder made setgid to a readers' group (``deploy/accounts.sh``: 2750,
group ``hbp-research``) is shared with that group: the writer then makes its folders 2750
and its files 0640 (``shared_with_group``), so researchers and the research page read
what only the writer's account writes.

On the Spark set up with ``deploy/accounts.sh`` the writer is not the living process but
a small process under its own account (``recorder.py``), which the life sends its rows
to; ``anchor.py`` copies the newest hash to another machine each day, and
``verify(anchors=...)`` checks the chain still passes through every copy. Routine checks
(``verify(incremental=True)``) confirm the closed days an anchored *verified prefix*
vouches for by the SHA-256 of their bytes and walk only the rest (``verified.py``); the
whole walk stays the default, and runs weekly.

A **row** is::

    {"seq": 1234, "t": 1767600000.25, "day": "2027-01-05", "kind": "heard",
     "who": "Anna", "tick": 5120, "session": "s-20270105-1402-a1b2", "data": {...},
     "prev": "<hash of row 1233>", "hash": "<sha256 of this row without 'hash'>"}

``seq`` counts from 0 over the whole record; ``t`` is Unix time (seconds, UTC); ``tick``
the world's tick when there is one; ``session`` the research sessions open at that
moment (one id, or a list when several overlap; absent when none). ``who`` is who
acted: a name as the world knows it, ``"entity"`` for the entity, ``""`` for the
system. A row the record's writer process wrote for a request that carried an id
(``recorder.py``: ``event``, ``mark``, ``note``) keeps it in ``request``, outside the
hash as ``salt`` is: the writer's own bookkeeping, read back as it starts, so a request
sent again after a broken connection is answered with its row and never written twice.

**Kinds** and their ``data`` (every field optional unless marked; readers must accept
fields they do not know, and the writer may add more):

* ``record.open`` — a process began writing: ``{"pid", "host", "provenance", "paused"}``
  (``provenance()``: code commit, whether the tree was dirty, the checkpoint's
  fingerprint; ``paused``: the welfare pause as the writer held it then, or null).
* ``day.begin`` — the first row of a day file: ``{"previous_day"}``.
* ``life.start`` / ``life.stop`` — the life began or ended: ``{"name", "world",
  "preset", "modalities", "provenance"}``.
* ``session.begin`` — ``{"id"*, "title"*, "protocol", "participants": [{"name", "role"}],
  "learn": bool, "notes", "live": bool, "meta": {...}}``; ``session.end`` — ``{"id"*, "reason"}``
  (``id``: the session this row opens or closes, also when sessions overlap).
* ``marker`` — a researcher's mark: ``{"label"*, "note"}``.
* ``note`` — free text from a researcher or the system: ``{"text"*}``.
* ``heard`` — words it heard: ``{"text"*, "speaker", "media": bool, "distance",
  "loudness"}`` (``media``: a film's line, not someone in the room).
* ``said`` — words it said: ``{"text"*, "to", "kind": "reply"|"speech"|"thought"}``.
* ``action`` — what it did: ``{"verb", "target", "move", "turn", "guided": bool}``
  (``target`` is personal: it can be a person's name).
* ``state`` — its inside, sampled: ``{"needs": {name: value}, "interoception":
  {channel: value}, "valence", "arousal", "confidence", "disturbance",
  "policy": {action: probability}, "regions": {region: activity}, "asleep": bool,
  "night": str, "place", "posture", "holding"}``; a body's also ``"compass"``: its inner
  compass's parts' readings (``Compass.readings``: ``heading`` in degrees and
  ``heading_certainty``, ``x`` and ``y`` in metres, all in its own frame where its life
  began, ``at_known_place``, ``places``, ``goals``, ``way_back``, ``gain``, ``stride``,
  ``silenced``). Its world's true position and heading are ground truth for measuring it
  (a world's snapshots, ``replay``), never anything the brain was given.
* ``world`` — something that happened in the world: ``{"text"*, "kind"}``.
* ``request`` — friendship (``docs/friendship.md``): a line said to it that looks like a
  request, labelled for the record only (nothing in its brain reads it), ``{"direction":
  "asked", "text" (their words), "kind", "action", "thing", "reply" (its own words, "" for
  none), "silent", "label_only": true, "answers"}`` (``who``: the asker); what it then did is
  in its ``action`` rows. Older records also hold what a hand-made appraisal chose for it
  (``"choice"``, ``"reason"``, ``"because"``, ``"values"``, ``"probabilities"``, and the
  ``"kept_later"``, ``"proposed"`` and ``"after_help"`` directions): no longer written, no
  longer read. ``state`` rows also carry ``"bonds"`` (``{name: {"warmth",
  "trust", "familiarity", "hurt", "care"}}``, sealed: ``MAY_NAME``) and
  ``"felt_for_others"``.
* ``scenario`` — a scenario a protocol ran: ``{"name"*, "args", "live": bool}``.
* ``measure`` — a measurement: ``{"name"*, "version", "result": {...}, "fork"}``.
* ``night`` — a night or one of its phases: ``{"phase", "summary", "kept",
  "provenance"}``.
* ``selfchange`` — a change to its own code: ``{"id", "status", "files", "reason"}``.
* ``tool`` — a tool it used or wrote: ``{"name", "ok", "approved_by"}``.
* ``web`` — a look-up on its computer (``brain/agency/computer.py``, ``docs/computer.md``):
  ``{"op": "search"|"open", "query"`` (as it asked it; sealed: ``MAY_NAME``), ``"url"``
  (sealed), ``"title"``, ``"chars"``, ``"sha256"`` (of the text it read), ``"results"``,
  ``"refused": bool``, ``"reason"``, ``"sanitised": bool`` (the gateway took names, emails
  or phone numbers out before it left the house), ``"removed"`` (how many of each, never
  what), ``"truncated"``, ``"at_computer"``, ``"shown"`` (it reached its screen),
  ``"seconds"`` (how long the gateway took)}``. The text itself is in its life memory, not
  here.
* ``advice`` — a consultation of its advisor (``brain/agency/advisor.py``, ``docs/advisor.md``),
  written when its answer, or its failure, is taken in: ``{"advisor", "asked"`` (when it was
  asked, Unix time), ``"answered": bool, "seconds"`` (wall time it took), ``"text"`` (the
  question the being asked: sealed), ``"reply"`` (the answer: sealed), ``"chars", "reason"``
  (why it did not answer: sealed), ``"tokens"`` (``read``, ``written``), ``"model"}``.
* ``code_writer`` — an exchange with the writer of its code changes (``world/code_relay.py``,
  ``docs/self-change.md``), written by the code relay's account alone: ``{"op": "choose"|"write"|
  "check", "night", "refused": bool, "code", "reason"`` (sealed), ``"by"`` (who answered or refused:
  ``relay``, ``gateway PC``, ``owner``), ``"paths"``, ``"answered"`` (the paths that came back),
  ``"removed"`` (names, emails and phones stripped before it left, how many of each), ``"model"``,
  ``"served_by"``, ``"usage"`` (``input_tokens``, ``output_tokens``, ``cache_read_input_tokens``,
  ``cache_creation_input_tokens``), ``"tonight"`` (the night's use after it), ``"stop_reason"``,
  ``"category"`` (a refusal's), ``"summary"`` (sealed), ``"seconds"``, ``"exchange"`` (sealed:
  ``{"request": what left the house, "answer": the files that came back}``)}``. A refusal by the
  relay keeps no exchange.
* ``welfare`` — a welfare rule fired: ``{"channel", "value", "rule", "action"}``; and
  (governance, ``brain/research/welfare.py``) ``"threshold"``, ``"seconds"`` (how long
  it held), ``"sessions"`` (the research sessions open then; ended when ``action`` is
  ``"end_sessions"``) and ``"message"`` (the same in words).
* ``safety`` — the robot bridge's hard safety layer refused or stopped something
  (``world/robot/safety.py``): ``{"rule", "action", "target", "text", "repeats"}``
  (``target`` and ``text`` are personal; the same refusal within a second is folded
  into one row with ``repeats``).
* ``welfare.resume`` — the owner lifted the welfare pause (below) before the entity's
  next night: ``{"reason"*, "paused_by": seq of the welfare row, "rule"}``.
* ``welfare.lifted`` — the writer lifted the welfare pause (below): the entity's next
  night reported, inside its night by the writer's own clock: ``{"by": "night", "night"
  (the date its window opened, on the house's wall clock), "report" (the night row's
  seq), "at" (the house's wall clock when it arrived), "zone", "window", "paused_by", "rule"}``.
  The writer's own row, never the life's.
* ``trip.out`` — the owner sent the life on a training trip to a rented machine
  (``./hbp trip out``, ``docs/trips.md``): ``{"host"*, "why"* ("a training trip to HOST"),
  "path", "until", "goes", "held_back": [{"pseudonym", "role", "views"}] (people whose
  biometric data stayed at home: by pseudonym, never by name), "held_back_unregistered"
  (people it met who are not registered: counts only), "include_all_biometrics": bool,
  "unconsented", "unregistered_records", "words_go", "sessions"`` (the research sessions it
  ended)``}``. It pauses research sessions like a welfare row (below), and no night lifts
  that pause: only the life's return does. The writer's own row, on the owner's word.
* ``trip.arrived`` — the life arrived on the rented machine and its record goes on there,
  its own writer continuing the chain: ``{"host", "machine", "gpus", "stretch"}``.
* ``trip.home`` — the life came home (``./hbp trip home``): ``{"host"*, "why"* ("returned
  from HOST"), "verified": {...}, "remote": "to be deleted" | "kept", "away_hours", "kept_before"}``,
  written once the copy that came back, checked, is in place and the life has started; it lifts
  the trip's pause. The writer's own row, on the owner's word.
* ``trip.cleared`` — what became of the life's copy on the rented machine after its return:
  ``{"host"*, "remote": "deleted" | "not deleted: ..."}``. The writer's own row, on the owner's word.
* ``record.verified`` — the writer rewrote closed days the verified prefix holds
  (``rewrite_rows``, to forget someone), walked each again and added an entry for its new
  bytes (``verified.py``): ``{"after": "rewrite", "days": {day: {"sha256", "bytes", "rows",
  "ok", "problem"}}, "prefix"`` (the prefix's newest entry then)``}``.
* ``forget`` — a person was forgotten on request: ``{"pseudonym", "rows": n}``; and
  (governance, ``brain/research/governance.py``) ``"fields"`` (personal fields of
  other rows that named them or quoted them), ``"sessions"``, ``"redacted"``
  (``{seq: sha256}`` of each redacted copy no earlier ``forget`` row committed to,
  below), ``"stores"`` (what was removed from each of the life's other stores, as
  numbers, summed over the life pass's runs), ``"passes"`` (``{"life", "record"}``: how
  each pass ended) and ``"date"``; in a fork experiment's own record, ``"fork": true``.
  Between two accounts the record's writer writes it, in its record pass.
* ``prereg`` — a study's plan registered before its first session
  (``brain/research/prereg.py``, ``docs/research/rigour.md``): ``{"action"*:
  "register"|"amend", "study"*, "sha256"* (of the plan file), "plan"* (its full text),
  "plan_file", "protocols": {ref: {"ident", "sha256", "file"}}, "schemes": {id: sha256},
  "hypotheses": [id], "planned_sessions", "membership", "rationale" (an amendment's why),
  "supersedes" (the sha256 it amends)}``; ``who`` is the registrant's pseudonym. A plan
  names nobody, so none of it is personal and it is never forgotten.
* ``coding`` — blind coding (``brain/research/coding.py``): ``{"action"*: "prepare",
  "scheme"*, "scheme_sha256", "scheme_text", "segments": [{"id", "record", "session",
  "start", "end", "anchor"}]}`` cuts sessions into segments with opaque ids;
  ``{"action"*: "judge", "scheme"*, "scheme_sha256", "segment"*, "codes"*: {code: value},
  "note", "seconds"}`` is one coder's judgement (``who``: the coder's pseudonym; their
  latest judgement of a segment counts); ``{"action"*: "resolve", "scheme"*, "segment"*,
  "codes"*, "note"}`` settles a disagreement.
* ``replay`` — a world snapshot file sealed into the chain (session replay,
  ``brain/research/replay.py``, ``docs/research/replay.md``): ``{"path", "file"*,
  "hash"* (SHA-256 of the file's bytes), "bytes", "frames", "keyframes", "first_tick",
  "last_tick", "t0", "t1", "sessions", "world", "format", "version"}``; a file rewritten
  to forget someone gets a new row with ``"supersedes"`` (the old hash) and ``"reason":
  "forget"``. The latest row for a file counts. The file holds names and movement (it is
  forgotten in place, ``replay.forget``); the row holds neither.

Written through the life's research API by a life that does not take these kinds yet,
a ``prereg`` or ``coding`` row is a ``note`` whose text is ``[prereg] {"kind", "data"}``
(``brain/research/_rigour.py``: ``tagged`` reads both).

Text in ``heard``/``said`` is exactly what was said. **A person can be forgotten
without breaking the chain.** A row's hash covers its personal fields (``PERSONAL``:
words, names, notes; and ``who``) only through a salted digest of each, and each row
keeps its own random salts (``salt``). Forgetting a field (``erase``) replaces its value
with ``FORGOTTEN``, deletes its salt and keeps its digest (``erased``): the hash and the
chain are unchanged, and without the salt the words cannot be recovered by guessing.
A ``forget`` row says who and how many rows. Fields that may name a person in passing
(``MAY_NAME``: a reason, a summary, who approved...) are sealed the same way in rows
written since they were listed.

When a field is forgotten only because it *named* or *quoted* the person (the entity's
"hello Anna"), governance keeps a **redacted copy** beside the row:
``"redacted": {field: value with the name and their words replaced by FORGOTTEN}``.
It is outside the row's hash; the ``forget`` row that made it commits to it
(``redacted``: ``{seq: sha256}``), and ``governance.verify_redactions`` checks every copy
against the latest ``forget`` row that names its row. ``rewrite_rows`` is the only way
rows already written change, and only in ways that keep their hashes.

**The welfare pause** (the owner's decision, ``docs/research/governance.md``): once a
``welfare`` row has ended research sessions (``action: "end_sessions"``), no new session
may begin until after the entity's next night. ``begin`` raises ``ResearchPaused``. Only
rows the writer writes itself decide it, never one the life sends: the pause is read from
the record (``pause_of``) as the newest such ``welfare`` row unless a ``welfare.lifted`` or
a ``welfare.resume`` row came after it. So it survives restarts, and it is lifted by the
entity's next night or by the owner (``resume``: ``python -m brain.research.recorder resume
--reason TEXT`` with the record's own writer, else ``python -m brain.research resume --life
... --reason TEXT``). A training trip pauses research the same way (``trip.out``, rule
``trip``) for as long as the life is away: no night lifts it, only its return (``trip.home``)
or the owner's ``resume``.

**The night that lifts it** is decided by the writer as a night ``report`` row
(``{"phase": "report"}``) arrives, by **its own clock** (``clock``; never a time the row's
sender gives) on the house's wall clock (``HouseNight``: ``world/locale.json``'s zone,
Europe/Oslo, and the night's window, 01:00-05:00 unless the writer is given another). The
report lifts the pause only when it arrives inside the night, after the ``welfare`` row
that paused, and is the first report of that night; the writer then writes a
``welfare.lifted`` row. Any other report is kept as the plain row it is, and the writer
adds a ``note`` saying that it did not lift the pause, and why. A life whose code writes a
report by day (faulty, or changed by itself) so lifts nothing.

**Consent.** What a registered participant did not agree may be recorded
(``participants.withheld``; everything while their consent is to an older text) never
reaches the file: the writer replaces the words of a ``heard`` line they spoke or a
``request`` they made, and the text of a ``world`` event that names one who did not agree
to their movement, with ``participants.not_recorded`` and says which in the row's
``"withheld"`` (``participants.Consents.row``), whoever sent the row.

**Participants** given to ``begin`` are checked against ``participants.json`` in the
record's folder when it exists (``brain/research/participants.py``): one who withdrew is
refused (``ParticipantRefused``), by pseudonym or by the salted digest the registry keeps
of their name; so is one of the house given a registered person's name, and the other way
round; a name the registry does not have may take part, and a ``note`` row in the session
says so.

No external services: the standard library and files.
"""

from __future__ import annotations

import datetime as dt
import fcntl
import hashlib
import json
import os
import re
import socket
import stat
import subprocess
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

PathLike = Union[str, Path]

#: Where the record lives unless told otherwise (relative to the repository).
DEFAULT_ROOT = Path("research")
#: The hash a record's first row chains to.
GENESIS = "0" * 64
#: Row fields covered by a row's hash as they are (``who`` and personal data fields are
#: covered through their salted digests: ``sealed``).
_FIELDS = ("seq", "t", "day", "kind", "tick", "session", "prev")
#: Data fields that may hold a person's words or name: committed to by a salted digest,
#: so they can be forgotten without breaking the chain. ``@who`` stands for the row's
#: ``who``.
PERSONAL = ("text", "speaker", "to", "note", "label", "title", "notes", "participants",
            "heard", "name", "reply", "target")
#: Data fields that may name a person in passing (a session's end reason, a night's
#: summary, who approved a tool, a scenario's arguments, a result): sealed like
#: ``PERSONAL`` in every row written since they were listed here, so that governance can
#: forget a name in them too. A row written before keeps them plain, and its hash covers
#: them as they are: a field is sealed in a row exactly when the row has a salt (or an
#: ``erased`` digest) for it. New fields that may hold a name go here, not into
#: ``PERSONAL``: adding one here leaves every older row verifying.
MAY_NAME = ("reason", "summary", "approved_by", "args", "result", "with", "present",
            "people", "by", "about", "meta",
            "bonds",                       # friendship: its bonds, by the names it knows
            "query", "url",                # computer: what it looked up, and where (``web``)
            "exchange")                    # what left for the writer of its code changes, and came back
WHO = "@who"
#: What a forgotten field reads as.
FORGOTTEN = "[forgotten]"
#: The row that says the owner lifted the welfare pause before the entity's next night.
RESUME = "welfare.resume"
#: The row that says the entity's next night lifted the welfare pause: the writer's own,
#: written when the night's first report arrived inside the night by the writer's clock.
LIFTED = "welfare.lifted"
#: The rows that say the life left on a training trip and came home (``./hbp trip``): the
#: first pauses research sessions until the second (rule ``TRIP_RULE``); no night lifts it.
TRIP_OUT = "trip.out"
TRIP_ARRIVED = "trip.arrived"
TRIP_HOME = "trip.home"
TRIP_CLEARED = "trip.cleared"
TRIP_STEPS = {"out": TRIP_OUT, "arrived": TRIP_ARRIVED, "home": TRIP_HOME, "cleared": TRIP_CLEARED}
TRIP_RULE = "trip"
#: The entity's night on the house's wall clock (``brain/agency/night.py``'s ``Window``),
#: unless the writer is given another: ``--night-window`` or ``$HBP_NIGHT_WINDOW``.
NIGHT_WINDOW = "01:00-05:00"
NIGHT_ENV = "HBP_NIGHT_WINDOW"
#: The requests (with an id) whose rows a writer remembers, newest first kept: one sent
#: again is answered with its row, never written twice (``ResearchRecord.event``).
REQUESTS_KEPT = 1024
#: The participants registry, in the record's folder (``brain/research/participants.py``).
REGISTRY = "participants.json"
#: The kinds of row a walk notes the place of, day by day, with every row that holds a
#: redacted copy (``indexed``): the checks of forgetting read only these
#: (``governance.verify_redactions``, ``system_check``'s withdrawals), and the verified
#: prefix keeps where they are in each closed day, so those checks need not read the rest.
INDEXED_KINDS = ("forget", "note")


def indexed(row: Dict[str, Any]) -> bool:
    """Whether a walk notes where ``row`` is: a forget row, a note, or a row that holds a
    redacted copy."""
    return row.get("kind") in INDEXED_KINDS or "redacted" in row


def _dumps(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False, default=_plain)


def personal_keys(row: Dict[str, Any]) -> List[str]:
    """The personal fields of a row: its data fields that are ``PERSONAL`` or were salted
    when it was sealed, ``who`` when it names someone, and every field already erased."""
    salted = row.get("salt") or {}
    keys = [k for k in (row.get("data") or {}) if k in PERSONAL or k in salted]
    if row.get("who") or WHO in (row.get("erased") or {}):
        keys.append(WHO)
    return sorted(set(keys) | set(row.get("erased") or {}))


def field_digest(row: Dict[str, Any], key: str) -> str:
    """The commitment to one personal field: kept as it was when the field is forgotten,
    otherwise ``sha256(salt + value)`` with the row's own random salt for that field."""
    erased = row.get("erased") or {}
    if key in erased:
        return erased[key]
    value = row.get("who") if key == WHO else (row.get("data") or {}).get(key)
    salt = (row.get("salt") or {}).get(key, "")
    return hashlib.sha256((salt + _dumps(value)).encode("utf-8")).hexdigest()


def canonical(row: Dict[str, Any]) -> bytes:
    """A row as the bytes its hash covers: the plain fields, the data that is not
    personal, and a salted digest of each personal field."""
    personal = personal_keys(row)
    body = {key: row.get(key) for key in _FIELDS}
    body["data"] = {k: v for k, v in (row.get("data") or {}).items() if k not in personal}
    body["sealed"] = {k: field_digest(row, k) for k in personal}
    return _dumps(body).encode("utf-8")


def row_hash(row: Dict[str, Any]) -> str:
    """The row's hash: SHA-256 of its canonical bytes (``canonical``)."""
    return hashlib.sha256(canonical(row)).hexdigest()


def seal(row: Dict[str, Any]) -> Dict[str, Any]:
    """Give a new row a salt for each personal field (``PERSONAL``, ``MAY_NAME``, who),
    then its hash."""
    keys = set(personal_keys(row)) | {k for k in (row.get("data") or {}) if k in MAY_NAME}
    row["salt"] = {k: os.urandom(16).hex() for k in sorted(keys)}
    if not row["salt"]:
        del row["salt"]
    row["hash"] = row_hash(row)
    return row


def erase(row: Dict[str, Any], keys: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Forget a row's personal fields (all of them, or ``keys``; ``@who`` for who acted):
    each value becomes ``FORGOTTEN``, its salt is deleted and its digest kept, so the
    row's hash, and the chain, are unchanged and the words cannot be recovered from
    what is left. Returns the row, changed in place."""
    keys = personal_keys(row) if keys is None else list(keys)
    erased = dict(row.get("erased") or {})
    salts = dict(row.get("salt") or {})
    for key in keys:
        if key in erased or (key != WHO and key not in (row.get("data") or {})) or \
                (key == WHO and not row.get("who")):
            continue
        erased[key] = field_digest(row, key)
        salts.pop(key, None)
        if key == WHO:
            row["who"] = FORGOTTEN
        else:
            row["data"][key] = FORGOTTEN
    row["erased"] = erased
    if salts:
        row["salt"] = salts
    else:
        row.pop("salt", None)
    return row


def _plain(value: Any) -> Any:
    """What JSON cannot hold, made plain: numpy and torch scalars and arrays, paths."""
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, (set, tuple)):
        return list(value)
    if isinstance(value, Path):
        return str(value)
    return str(value)


def _clean(value: Any) -> Any:
    """Data as it will read back: JSON-plain, floats finite (NaN and infinities: None)."""
    text = json.dumps(value, default=_plain, ensure_ascii=False)
    return _finite(json.loads(text))


def _finite(value: Any) -> Any:
    if isinstance(value, float):
        return value if value == value and abs(value) != float("inf") else None
    if isinstance(value, dict):
        return {str(k): _finite(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_finite(v) for v in value]
    return value


def shared_with_group(folder: PathLike) -> bool:
    """Whether a record's folder is shared with a readers' group: it was made setgid
    (``deploy/accounts.sh`` makes ``research/`` 2750, group ``hbp-research``, for the
    record's writer process, ``recorder.py``). Then the writer makes its files 0640 and
    its folders 2750, so researchers and the research page read the record while only
    the writer's account writes it; otherwise everything stays owner-only."""
    try:
        return bool(os.stat(folder).st_mode & stat.S_ISGID)
    except OSError:
        return False


def file_mode(folder: PathLike) -> int:
    """The mode of a new file in ``folder``: 0640 in a folder shared with a readers'
    group (``shared_with_group``), else 0600."""
    return 0o640 if shared_with_group(folder) else 0o600


def _owner_only(path: str, flags: int) -> int:
    """An ``open`` opener: files made readable by their owner only (0600), never through
    a symbolic link — or, in a record shared with its readers' group, 0640."""
    return os.open(path, flags | getattr(os, "O_NOFOLLOW", 0), file_mode(os.path.dirname(path) or "."))


def private_folder(path: PathLike) -> Path:
    """Make ``path`` (and its parents, as needed) and make it owner-only (0700) — or,
    inside a folder shared with a readers' group, 0750 and setgid like it."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        info = path.stat()
        mine = not hasattr(os, "getuid") or info.st_uid == os.getuid()
        if info.st_mode & stat.S_ISGID:               # shared: the readers' group reads it
            if stat.S_IMODE(info.st_mode) & 0o2777 != 0o2750 and mine:
                os.chmod(path, 0o2750)
        elif info.st_mode & 0o077 and mine:
            os.chmod(path, 0o700)
    except OSError:
        pass
    return path


def utc_day(t: float) -> str:
    """The UTC day of Unix time ``t``, as ``YYYY-MM-DD``: the name of the day file it goes
    in."""
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%d")


# ------------------------------------------------------------------ provenance
def provenance(repo: Optional[PathLike] = None, checkpoint: Optional[PathLike] = None) -> Dict[str, Any]:
    """What produced the rows that follow: the code's commit (and whether the working
    tree had uncommitted changes) and the checkpoint's fingerprint. A fingerprint reads
    the file's size, modification time and its first and last MiB, not all of it: a
    checkpoint is tens of GB, and this is taken at every session."""
    out: Dict[str, Any] = {}
    repo = Path(repo) if repo is not None else Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True,
                                text=True, timeout=10)
        dirty = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, timeout=10)
        if commit.returncode == 0:
            out["commit"] = commit.stdout.strip()
            out["dirty"] = bool(dirty.stdout.strip())
    except Exception:  # noqa: BLE001 — no git here: provenance says less, the record goes on
        pass
    if checkpoint is not None:
        out["checkpoint"] = str(checkpoint)
        out["checkpoint_fingerprint"] = fingerprint(checkpoint)
    return out


def fingerprint(path: PathLike, edge: int = 1 << 20) -> Optional[str]:
    """A quick fingerprint of a large file (a checkpoint): its size, modification time and
    first and last ``edge`` bytes, hashed; ``None`` when there is no such file."""
    path = Path(path)
    if not path.is_file():
        return None
    stat = path.stat()
    hasher = hashlib.sha256(f"{stat.st_size}:{int(stat.st_mtime)}".encode())
    with path.open("rb") as handle:
        hasher.update(handle.read(edge))
        if stat.st_size > edge:
            handle.seek(max(edge, stat.st_size - edge))
            hasher.update(handle.read(edge))
    return hasher.hexdigest()[:24]


# ------------------------------------------------------------------ writing
class RecordLocked(RuntimeError):
    """Another process is writing this record."""


class ResearchPaused(RuntimeError):
    """No research session may begin: a welfare rule ended sessions, and the entity has
    not had a night since (nor has the owner lifted the pause). ``pause``: as
    ``pause_of`` gives it; the message says it plainly."""

    def __init__(self, pause: Dict[str, Any]):
        self.pause = pause
        super().__init__(pause["message"])


class ParticipantRefused(ValueError):
    """Someone given as a participant may not take part: the registry says they withdrew."""


class HouseNight:
    """The entity's night as the record's writer keeps it: ``window`` (``HH:MM-HH:MM``,
    ``brain/agency/night.py``'s ``Window``; it may cross midnight) on the house's wall
    clock, in the house's time zone (``locale``: ``world/locale.json``, Europe/Oslo with
    its summer time; the file's rule where the machine has no zone database). Only the
    writer's own clock is read against it."""

    def __init__(self, window: Any = NIGHT_WINDOW, locale: Any = None):
        from brain.agency.night import Window
        from world.locale import load_locale

        self.window = window if isinstance(window, Window) else Window.parse(str(window))
        self.locale = locale if locale is not None else load_locale()

    @classmethod
    def configured(cls, window: Optional[str] = None) -> "HouseNight":
        """The night a writer keeps: ``window``, else ``$HBP_NIGHT_WINDOW``, else 01:00-05:00."""
        return cls(window or os.environ.get(NIGHT_ENV, "").strip() or NIGHT_WINDOW)

    @property
    def zone(self) -> str:
        """The house's time zone's name."""
        return str(self.locale.timezone)

    def wall(self, t: float) -> dt.datetime:
        """The house's wall clock at Unix time ``t`` (aware, in its zone)."""
        return self.locale.at(dt.datetime.fromtimestamp(float(t), dt.timezone.utc))

    def night_of(self, t: float) -> Optional[str]:
        """The night Unix time ``t`` falls in, named by the date on the house's wall clock
        when its window opened (``2027-01-06``), or None when ``t`` is in no night."""
        return self.window.opened_on(self.wall(t))

    def __str__(self) -> str:
        return f"{self.window} {self.zone}"


class ResearchRecord:
    """The writer: one per record, in the living process. Thread-safe (the tick loop,
    the page's API and the night all write). Rows are flushed and fsynced in batches:
    ``sync_every`` rows or ``sync_seconds``, whichever comes first, and at ``close``.

    ``event(kind, data, who, tick)`` appends a row and returns it; ``begin``/``end``
    open and close a research session; ``mark`` and ``note`` are a researcher's.

    ``clock`` is the writer's own clock: it gives each row its time, and it alone says
    whether a night's report arrived inside the night (``night``: a ``HouseNight``,
    default ``$HBP_NIGHT_WINDOW``, else 01:00-05:00, in the house's zone) and so lifts the
    welfare pause."""

    def __init__(self, root: PathLike = DEFAULT_ROOT, clock: Callable[[], float] = time.time,
                 sync_every: int = 50, sync_seconds: float = 2.0,
                 provenance_of: Optional[Dict[str, Any]] = None,
                 night: Optional[HouseNight] = None):
        self.root = Path(root)
        self.clock = clock
        self.night = night if night is not None else HouseNight.configured()
        self.sync_every, self.sync_seconds = int(sync_every), float(sync_seconds)
        for folder in (self.root, self.root / "days", self.root / "sessions"):
            private_folder(folder)
        self._lock = threading.RLock()
        self._writer = open(self.root / ".writer", "a+", opener=_owner_only)
        try:
            fcntl.flock(self._writer.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            self._writer.close()
            raise RecordLocked(f"{self.root} is being written by another process") from error
        self._handle = None
        self._day = ""
        self._unsynced = 0
        self._synced_at = time.monotonic()
        self.seq, self.prev = self._resume()
        #: The welfare pause in force (``pause_of``), or None; kept up to date row by row.
        self.paused: Optional[Dict[str, Any]] = pause_of(self.root)
        #: The newest night that has reported (``HouseNight.night_of``), or None: only a
        #: night's first report may lift the pause. ``lived_night``: the newest whose report
        #: was a real night's, not an accelerated day's (``accelerated``): a life started
        #: again inside its window reads it to know tonight's night already ran
        #: (``brain/agency/night.py``, ``NightLedger``; docs/night.md, "One night a night").
        self.reported_night, self.lived_night = newest_reported_nights(self.root, self.night)
        self.open_sessions: Dict[str, Dict[str, Any]] = {
            info["id"]: info for info in list_sessions(self.root) if not info.get("ended")}
        self.closed = False
        #: Called with each row just written (welfare rules, live views). A listener may
        #: write rows itself; one that raises is dropped, with a ``note`` saying so.
        self.listeners: List[Callable[[Dict[str, Any]], None]] = []
        #: What may not be recorded about whom (``participants.Consents``), as read from the
        #: registry in the record's folder, and that file's identity when it was read.
        self._consents: Any = None
        self._consents_of: Optional[Tuple] = None
        #: The newest row written for a request that carried an id (``request``).
        self.answered: Optional[Dict[str, Any]] = None
        #: The rows written for the newest requests that carried an id, by that id (read back
        #: from the end of the record as it opens): the same request again is answered with
        #: its row, never written twice, whichever writer it reaches (``event``).
        self._requested: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self._recall_requests()
        # ``paused``: the pause as this writer found it, so reading back stops here (pause_of).
        self.event("record.open", {"pid": os.getpid(), "host": socket.gethostname(),
                                   "provenance": provenance_of if provenance_of is not None
                                   else provenance(), "paused": self.paused})

    # -------------------------------------------------------------- the chain
    def _resume(self) -> Tuple[int, str]:
        """Continue the chain: the last complete row of the newest day file. A line cut
        short by a crash is cut off (it was never committed)."""
        days = sorted((self.root / "days").glob("*.jsonl"))
        self._latest_day = days[-1].stem if days else ""
        for path in reversed(days):
            last = _repair_tail(path)
            if last is not None:
                return int(last["seq"]) + 1, str(last["hash"])
        return 0, GENESIS

    def _file_for(self, day: str):
        """The open day file for ``day``, switching to it when the day changed (the old one
        synced and closed); a new day file begins with a ``day.begin`` row naming the day
        before."""
        if day != self._day:
            previous = self._day
            if self._handle is not None:
                self._sync(force=True)
                self._handle.close()
            path = self.root / "days" / f"{day}.jsonl"
            fresh = not path.exists() or path.stat().st_size == 0
            self._handle = open(path, "a", encoding="utf-8", opener=_owner_only)
            self._day = day
            if fresh:
                self._append("day.begin", {"previous_day": previous or _previous_day(self.root, day)},
                             who="", tick=None, t=None)
        return self._handle

    def _append(self, kind: str, data: Optional[Dict[str, Any]], who: str,
                tick: Optional[int], t: Optional[float], request: Optional[str] = None) -> Dict[str, Any]:
        """Write one row: number it, link it to the previous row, seal it (salts and hash),
        append it to today's file and sync as due. A row that pauses research or lifts the
        pause changes ``paused``. Returns the row."""
        t = float(self.clock() if t is None else t)
        row: Dict[str, Any] = {"seq": self.seq, "t": round(t, 6), "day": self._day, "kind": str(kind),
                               "who": str(who or ""), "tick": None if tick is None else int(tick),
                               "session": self._session_field(), "data": _clean(data or {}),
                               "prev": self.prev}
        if request:
            row["request"] = str(request)      # outside the hash (canonical): the writer's bookkeeping
        seal(row)
        self._handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"),
                                      allow_nan=False) + "\n")
        self.seq, self.prev = self.seq + 1, row["hash"]
        if request:
            # Written, whatever fails after it (a sync, head.json): the writer process answers
            # a request sent again with this row, never a second one (recorder.Recorder.handle).
            self.answered = row
            self._requested[str(request)] = row
            while len(self._requested) > REQUESTS_KEPT:
                self._requested.popitem(last=False)
        self._unsynced += 1
        self._sync()
        effect = _pausing(row)
        if effect is not None:
            self.paused = _pause(row) if effect else None
        return row

    def _session_field(self):
        ids = sorted(self.open_sessions)
        return None if not ids else ids[0] if len(ids) == 1 else ids

    def _sync(self, force: bool = False) -> None:
        if self._handle is None or not self._unsynced:
            return
        if force or self._unsynced >= self.sync_every or \
                time.monotonic() - self._synced_at >= self.sync_seconds:
            self._handle.flush()
            os.fsync(self._handle.fileno())
            self._unsynced, self._synced_at = 0, time.monotonic()
            # head.json is said again at every sync (and the newest row says the same): it
            # is replaced whole, but not synced each time.
            _write_json(self.root / "head.json", {"seq": self.seq - 1, "hash": self.prev,
                                                  "day": self._day, "t": self.clock()}, durable=False)

    # -------------------------------------------------------------- writing rows
    def event(self, kind: str, data: Optional[Dict[str, Any]] = None, who: str = "",
              tick: Optional[int] = None, t: Optional[float] = None,
              request: Optional[str] = None) -> Dict[str, Any]:
        """Append a row and return it. ``request``: the id of the request it answers (the
        record's writer process, ``recorder.py``; a measure delivered to the life's record,
        ``targets.Deliverer``), kept in the row outside its hash: a request whose row this
        record already holds (among the newest ``REQUESTS_KEPT``) is answered with that row,
        and nothing is written."""
        with self._lock:
            if self.closed:
                raise RuntimeError("the research record is closed")
            if request and str(request) in self._requested:
                return self._requested[str(request)]
            when = float(self.clock() if t is None else t)
            # When it arrived, by the writer's own clock: what a night's report is judged
            # by, whatever time a caller gave the row.
            arrived = when if t is None else float(self.clock())
            # Days only move forward: a clock set back across midnight (a time sync)
            # keeps writing the newest day, so the files stay in the chain's order. The
            # row's own ``t`` says what the clock said.
            day = max(utc_day(when), self._latest_day)
            self._latest_day = day
            # Nothing a participant did not agree may be recorded reaches the file: whoever
            # sent the row, the writer leaves it out (participants.Consents.row).
            data = self.consents().row(str(kind), data or {}, str(who or ""))
            self._file_for(day)
            row = self._append(kind, data, who, tick, when, request=request)
            for listener in list(self.listeners):
                if listener not in self.listeners:          # dropped while this row was out
                    continue
                try:
                    listener(row)
                except Exception as error:  # noqa: BLE001 — a listener never costs a row
                    if listener not in self.listeners:
                        continue
                    self.listeners.remove(listener)
                    self._append("note", {"text": f"listener {getattr(listener, '__name__', listener)!s} "
                                                  f"dropped: {type(error).__name__}: {error}"},
                                 "", None, None)
            if night_report(row):
                self._night_reported(row, arrived)
            return row

    def consents(self):
        """What may not be recorded about whom (``participants.Consents``), from the
        participants registry in the record's folder, read again whenever that file
        changes. No registry: nothing is withheld. A registry that cannot be read leaves
        the consents last read in force (none, if it never could be)."""
        from .participants import Consents, Registry

        path = self.root / REGISTRY
        try:
            info = path.stat()
            identity: Optional[Tuple] = (info.st_ino, info.st_size, info.st_mtime_ns)
        except OSError:
            identity = None
        if identity != self._consents_of or self._consents is None:
            if identity is None:
                self._consents = Consents()
            else:
                try:
                    self._consents = Consents.of(Registry(path).people)
                except (OSError, ValueError):
                    self._consents = self._consents or Consents()
            self._consents_of = identity
        return self._consents

    def _recall_requests(self) -> None:
        """The rows of the newest requests that carried an id, read back from the end of the
        two newest day files (a writer before this one may have written one and stopped
        before its answer left)."""
        from .recorder import last_rows

        found: List[Dict[str, Any]] = []
        count = REQUESTS_KEPT
        for path in sorted((self.root / "days").glob("*.jsonl"), reverse=True)[:2]:
            tail = last_rows(path, count)
            count -= len(tail)
            found = [row for row in tail if isinstance(row.get("request"), str)] + found
            if count <= 0:
                break
        for row in found[-REQUESTS_KEPT:]:
            self._requested[row["request"]] = row

    def _night_reported(self, row: Dict[str, Any], arrived: float) -> None:
        """A night's ``report`` row arrived at ``arrived`` (the writer's clock). It lifts
        the welfare pause in force only when it arrived inside the night (``self.night``)
        and is the first report of that night (the pause came before it, since it is in
        force): then a ``welfare.lifted`` row. Otherwise the report stays a plain row, and
        a ``note`` says why it lifted nothing."""
        night = self.night.night_of(arrived)
        first = night is not None and night != self.reported_night
        if night is not None:
            self.reported_night = night
            if not (row.get("data") or {}).get("accelerated"):
                self.lived_night = night
        pause = self.paused
        if pause is None:
            return
        at = self.night.wall(arrived).strftime("%Y-%m-%d %H:%M")
        if pause.get("rule") == TRIP_RULE:
            # Away on a training trip: its nights go on there, and lift nothing; said once a night.
            if first:
                self.event("note", {"text": f"A night report (row {row['seq']}) did not lift the pause: the "
                                            f"life is away on a training trip (row {pause.get('seq')}); only "
                                            f"its return lifts it (./hbp trip home)."})
            return
        if first:
            self.event(LIFTED, {"by": "night", "night": night, "report": row["seq"], "at": at,
                                "zone": self.night.zone, "window": str(self.night.window),
                                "paused_by": pause.get("seq"), "rule": pause.get("rule")})
            return
        why = (f"it arrived at {at} ({self.night.zone}) by the record's writer's clock, outside "
               f"the night ({self.night.window})" if night is None
               else f"the night of {night} had already reported (only a night's first report counts)")
        self.event("note", {"text": f"A night report (row {row['seq']}) did not lift the welfare pause: "
                                    f"{why}. Research stays paused (rule {pause.get('rule')!r}, row "
                                    f"{pause.get('seq')}) until a night's first report arrives inside "
                                    f"its night, or the owner lifts it."})

    def mark(self, label: str, note: str = "", who: str = "", request: Optional[str] = None) -> Dict[str, Any]:
        """A researcher's marker row (``label``, ``note``); the row."""
        return self.event("marker", {"label": label, "note": note}, who=who, request=request)

    def note(self, text: str, who: str = "", request: Optional[str] = None) -> Dict[str, Any]:
        """A note row; the row."""
        return self.event("note", {"text": text}, who=who, request=request)

    def begin(self, title: str, protocol: str = "", participants: Sequence[Dict[str, str]] = (),
              learn: bool = True, notes: str = "", live: bool = True, who: str = "",
              meta: Optional[Dict[str, Any]] = None) -> str:
        """Open a research session and return its id. Rows written while it is open
        carry its id; ``learn=False`` asks the night not to learn from them.

        Refused (nothing written) while the welfare pause holds (``ResearchPaused``), or
        when a participant withdrew (``ParticipantRefused``); a participant the registry
        does not have gets a ``note`` row in the session."""
        with self._lock:
            if self.paused is not None:
                raise ResearchPaused(self.paused)
            unknown = check_participants(self.root, participants)
            when = self.clock()
            sid = "s-" + dt.datetime.fromtimestamp(when, dt.timezone.utc).strftime("%Y%m%d-%H%M%S") \
                + "-" + uuid.uuid4().hex[:4]
            info = {"id": sid, "title": title, "protocol": protocol,
                    "participants": [dict(p) for p in participants], "learn": bool(learn),
                    "notes": notes, "live": bool(live), "started": when, "ended": None,
                    "meta": _clean(meta or {})}
            self.open_sessions[sid] = info
            try:
                row = self.event("session.begin", {k: info[k] for k in
                                                   ("id", "title", "protocol", "participants", "learn",
                                                    "notes", "live", "meta")}, who=who)
            except BaseException:
                # Its row was not written (a full disk): the session was never begun, and no
                # row after this may carry its id.
                self.open_sessions.pop(sid, None)
                raise
            info["first_seq"] = row["seq"]
            _write_json(self.root / "sessions" / f"{sid}.json", info)
            for name in unknown:
                self.event("note", {"text": f"{name} is not in the participants registry "
                                            f"({REGISTRY}): taking part without a pseudonym or "
                                            f"a consent record there"}, who="")
            return sid

    def resume(self, reason: str, who: str = "") -> Optional[Dict[str, Any]]:
        """The owner lifts the welfare pause before the entity's next night: a
        ``welfare.resume`` row with ``reason`` (required). Returns the row, or None when
        nothing was paused (nothing is written)."""
        if not str(reason or "").strip():
            raise ValueError("lifting the welfare pause needs a reason, in words")
        with self._lock:
            pause = self.paused
            if pause is None:
                return None
            return self.event(RESUME, {"reason": str(reason), "paused_by": pause["seq"],
                                       "rule": pause.get("rule")}, who=who)

    def trip(self, step: str, data: Optional[Dict[str, Any]] = None, who: str = "") -> Dict[str, Any]:
        """A training trip's row, on the owner's word (``./hbp trip``): ``step`` ``"out"``
        (``trip.out``: it ends the open research sessions, reason ``trip``, and pauses research
        until the life is home), ``"arrived"`` (``trip.arrived``, on the rented machine) or
        ``"home"`` (``trip.home``: it lifts the trip's pause) or ``"cleared"`` (``trip.cleared``:
        what became of its copy there). ``data`` must say ``host`` and, for out and home, ``why``
        in words. Returns the row."""
        kind = TRIP_STEPS.get(str(step))
        if kind is None:
            raise ValueError(f"a trip's step is one of {', '.join(TRIP_STEPS)}, not {step!r}")
        data = dict(data or {})
        if not str(data.get("host") or "").strip():
            raise ValueError("a trip's row names the machine it goes to (host)")
        if kind in (TRIP_OUT, TRIP_HOME) and not str(data.get("why") or "").strip():
            raise ValueError("a trip's row says why, in words")
        with self._lock:
            if kind == TRIP_OUT:
                ended = sorted(self.open_sessions)
                for sid in ended:
                    self.end(sid, reason=TRIP_RULE)
                data["sessions"] = ended
            return self.event(kind, data, who=who)

    def end(self, sid: str, reason: str = "", who: str = "") -> Dict[str, Any]:
        """Close open session ``sid`` with ``reason``: its ``session.end`` row, and its file
        updated; its info."""
        with self._lock:
            info = self.open_sessions.get(sid)
            if info is None:
                raise KeyError(f"no open session {sid}")
            row = self.event("session.end", {"id": sid, "reason": reason}, who=who)
            del self.open_sessions[sid]
            info.update(ended=row["t"], last_seq=row["seq"], end_reason=reason)
            _write_json(self.root / "sessions" / f"{sid}.json", info)
            return info

    def learning(self) -> bool:
        """Whether what happens now may be learned from at night: false while any open
        session asked not to be."""
        return all(info.get("learn", True) for info in self.open_sessions.values())

    def rewrite_rows(self, change: Callable[[Dict[str, Any]], bool]) -> int:
        """Change rows already written, to forget a person and for nothing else:
        ``change(row)`` edits a row in place and returns whether it did. A change must
        leave the row's hash as it was (``erase`` does; a top-level ``redacted`` copy is
        outside the hash); one that does not is refused with ``ValueError`` before its
        day file is replaced. Each day file that changes is written beside itself and
        renamed over it, under the writer's lock, and the day file being written is
        reopened. Returns how many rows changed.

        A closed day the verified prefix holds (``verified.py``) is walked again as
        rewritten, and an entry for its new bytes (``why: rewritten``) is added before
        the new copy replaces it; then a ``record.verified`` row says which days were
        walked again and what was found. So the next checks find each day as an entry
        says, and the next anchor vouches for the new entries."""
        from .verified import day_entry, read as read_prefix

        with self._lock:
            if self.closed:
                raise RuntimeError("the research record is closed")
            self._sync(force=True)
            changed = 0
            held = {e["day"]: e for e in read_prefix(self.root).entries if day_entry(e)}
            redone: Dict[str, Dict[str, Any]] = {}
            for path in day_files(self.root):
                temporary = path.with_name(path.name + ".rewrite")
                touched = 0
                try:
                    with path.open("r", encoding="utf-8") as source, \
                            open(temporary, "w", encoding="utf-8", opener=_owner_only) as out:
                        for line in source:
                            row = json.loads(line) if line.endswith("\n") else None
                            if row is not None and change(row):
                                if row_hash(row) != row.get("hash"):
                                    raise ValueError(f"changing row {row.get('seq')} would "
                                                     f"break the chain: refused")
                                line = json.dumps(row, ensure_ascii=False, separators=(",", ":"),
                                                  allow_nan=False) + "\n"
                                touched += 1
                            out.write(line)
                        out.flush()
                        os.fsync(out.fileno())
                except BaseException:
                    temporary.unlink(missing_ok=True)
                    raise
                if touched:
                    if path.stem in held and path.stem != self._day:
                        redone[path.stem] = self._walk_again(temporary, held[path.stem])
                    os.replace(temporary, path)
                    changed += touched
                else:
                    temporary.unlink()
            if changed and self._handle is not None:
                self._handle.close()
                self._handle = open(self.root / "days" / f"{self._day}.jsonl", "a", encoding="utf-8",
                                    opener=_owner_only)
            if redone:
                self.event("record.verified", {"after": "rewrite", "days": redone,
                                               "prefix": read_prefix(self.root).head})
            return changed

    def _walk_again(self, copy: Path, entry: Dict[str, Any]) -> Dict[str, Any]:
        """Walk a rewritten day's new copy from where its verified entry says it begins:
        it must hold the same rows, ending at the same hash (forgetting keeps every hash).
        If it does, add an entry for its bytes; either way, say what was found."""
        from .verified import SAME, append

        day = entry["day"]
        walker = _Walk(collect=[int(s) for s in entry["anchors"]])
        walker.prev, walker.seq = entry["start"], entry["first"]
        hasher = hashlib.sha256()
        problem = walker.day(copy, digest=hasher, as_day=day)
        size = copy.stat().st_size
        now = {"kind": "day", "day": day, "bytes": size, "sha256": hasher.hexdigest(), "rows": walker.count,
               "first": entry.get("first"), "start": entry.get("start"), "head": walker.prev,
               "anchors": {str(s): walker.hashes.get(s) for s in sorted(walker.hashes)},
               "indexed": {str(s): at for s, at in sorted(walker.indexed.items())}, "why": "rewritten"}
        if not problem and any(now[k] != entry.get(k) for k in SAME):
            problem = (f"it now holds {now['rows']} rows ending at {now['head'][:16]}, not the {entry.get('rows')} "
                       f"ending at {str(entry.get('head'))[:16]} it was verified with")
        if not problem and now["anchors"] != entry.get("anchors"):
            problem = "an anchored row in it changed"
        said = {"sha256": now["sha256"], "bytes": size, "rows": now["rows"], "ok": not problem}
        if problem:
            said["problem"] = problem[:300]
            return said
        try:
            append(self.root, [now], clock=self.clock)
        except OSError as error:
            said.update(ok=False, problem=f"its new entry could not be written: {error}"[:300])
        return said

    def close(self) -> None:
        """Sync and close the day file, and let the writer's lock go. Closing twice does
        nothing."""
        with self._lock:
            if self.closed:
                return
            self._sync(force=True)
            if self._handle is not None:
                self._handle.close()
            self.closed = True
            fcntl.flock(self._writer.fileno(), fcntl.LOCK_UN)
            self._writer.close()

    def __enter__(self) -> "ResearchRecord":
        return self

    def __exit__(self, *_) -> None:
        self.close()


# ------------------------------------------------------------------ the welfare pause
#: What a line must hold to be read for the pause: only rows the writer writes itself.
_PAUSE_MARKS = ('"kind":"welfare"', f'"kind":"{LIFTED}"', f'"kind":"{RESUME}"', f'"kind":"{TRIP_OUT}"',
                f'"kind":"{TRIP_HOME}"')
_OPEN_MARK = '"kind":"record.open"'


def night_report(row: Dict[str, Any]) -> bool:
    """Whether ``row`` is a night's ``report`` (``{"kind": "night", "data": {"phase": "report"}}``)."""
    return row.get("kind") == "night" and (row.get("data") or {}).get("phase") == "report"


def _pausing(row: Dict[str, Any]) -> Optional[bool]:
    """True for a row that pauses research sessions (a ``welfare`` row that ended
    sessions; ``trip.out``, the life leaving on a training trip), False for one that lifts the
    pause (the writer's ``welfare.lifted``: the entity's next night; the owner's
    ``welfare.resume``; ``trip.home``, the life back from its trip), None for any other. A
    night's ``report`` itself decides nothing: the writer judges it as it arrives
    (``ResearchRecord._night_reported``)."""
    kind, data = row.get("kind"), row.get("data") or {}
    if kind == "welfare":
        return True if data.get("action") == "end_sessions" and data.get("sessions") else None
    if kind == TRIP_OUT:
        return True
    if kind in (LIFTED, RESUME, TRIP_HOME):
        return False
    return None


def _pause(row: Dict[str, Any]) -> Dict[str, Any]:
    """The pause a pausing row puts in force: its row, time, rule and sessions, with the
    message a refused ``begin`` gives (saying how the owner can lift it)."""
    data = row.get("data") or {}
    when = time.strftime("%Y-%m-%d %H:%M", time.gmtime(float(row.get("t") or 0.0)))
    said = f" ({data['message']})" if data.get("message") else ""
    # In the containers (the writer's image sets HBP_CONTAINER) the owner's command is ./hbp's.
    how = ("./hbp resume --reason TEXT (it runs python -m brain.research.recorder resume --reason TEXT "
           "in the owner's container)" if os.environ.get("HBP_CONTAINER") else
           "python -m brain.research.recorder resume --reason TEXT where the record has its own writer, else "
           "python -m brain.research resume --life http://127.0.0.1:8080 --reason TEXT")
    if row.get("kind") == TRIP_OUT:
        host = str(data.get("host") or "?")
        message = (f"No research session may begin while the life is away: {data.get('why') or 'a training trip'} "
                   f"(since {when} UTC). ./hbp trip home brings it back and lifts this (docs/trips.md)")
        return {"seq": row.get("seq"), "t": row.get("t"), "rule": TRIP_RULE, "host": host,
                "sessions": data.get("sessions"), "message": message}
    message = (f"No research session may begin until after its next night: the welfare rule "
               f"{data.get('rule', '?')!r} ended the research sessions at {when} UTC{said}. "
               f"The owner can lift this sooner, on the Spark: {how} (docs/operations.md, section 5)")
    return {"seq": row.get("seq"), "t": row.get("t"), "rule": data.get("rule"),
            "sessions": data.get("sessions"), "message": message}


def _held(row: Dict[str, Any]) -> Optional[Tuple[Optional[Dict[str, Any]]]]:
    """What a row says of the pause, as ``(pause or None,)``, or None when it says nothing:
    a pausing or lifting row (``_pausing``), or a ``record.open`` row, which says the pause
    as its writer held it then (``"paused"``), so that reading back stops there."""
    effect = _pausing(row)
    if effect is not None:
        return (_pause(row) if effect else None,)
    data = row.get("data") or {}
    if row.get("kind") == "record.open" and "paused" in data:
        held = data["paused"]
        return (dict(held) if isinstance(held, dict) and "seq" in held else None,)
    return None


def pause_of(root: PathLike = DEFAULT_ROOT) -> Optional[Dict[str, Any]]:
    """The welfare pause in force in the record at ``root``, or None: the newest
    ``welfare`` row that ended sessions, unless a ``welfare.lifted`` (its next night) or a
    ``welfare.resume`` (the owner) came after it. ``{"seq", "t", "rule", "sessions",
    "message"}``. Only rows the writer writes itself are read: a night's ``report`` is
    the life's, and lifts nothing by being there. Reads day files newest first and stops
    at the first that decides; each writer's ``record.open`` row says the pause as it held
    it, so that is usually the newest file."""
    for path in reversed(day_files(root)):
        decided = None
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.endswith("\n") or not (any(mark in line for mark in _PAUSE_MARKS)
                                                    or (_OPEN_MARK in line and '"paused":' in line)):
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                held = _held(row)
                if held is not None:
                    decided = held
        if decided is not None:
            return decided[0]
    return None


def newest_reported_night(root: PathLike, night: HouseNight) -> Optional[str]:
    """The newest night (``night.night_of``) a ``report`` row arrived in, by the rows' own
    times (the writer's clock), among the two newest day files: a night lasts less than a
    day, so a report of the night now going on is in them. None when there is none."""
    return newest_reported_nights(root, night)[0]


def newest_reported_nights(root: PathLike, night: HouseNight) -> Tuple[Optional[str], Optional[str]]:
    """``newest_reported_night``, and the newest whose report was a real night's (not an
    accelerated day's, ``"accelerated": true``), in one reading."""
    newest = lived = None
    for path in day_files(root)[-2:]:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.endswith("\n") or '"kind":"night"' not in line or '"report"' not in line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if night_report(row):
                    found = night.night_of(float(row.get("t") or 0.0))
                    if found is not None:
                        newest = found
                        if not (row.get("data") or {}).get("accelerated"):
                            lived = found
    return newest, lived


def check_participants(root: PathLike, participants: Sequence[Dict[str, str]]) -> List[str]:
    """Participants against the registry in ``root`` (``participants.json``), when it
    exists (``participants.Registry.check``): ``ParticipantRefused`` for one who withdrew
    (found by pseudonym, or by the salted digest the registry keeps of their name) and for
    one whose role makes them someone the registry has under that name as another (one of
    the house, or a registered person); returns the names it does not have (they may take
    part; ``begin`` notes it)."""
    path = Path(root) / REGISTRY
    names = [str((p or {}).get("name", "")).strip() for p in participants]
    if not any(names) or not path.exists():
        return []
    from .participants import Registry

    try:
        registry = Registry(path)
    except (OSError, ValueError) as error:
        raise ParticipantRefused(f"the participants registry {path} cannot be read ({error}): "
                                 f"no one can be checked against it") from error
    return registry.check(participants)


def _previous_day(root: Path, day: str) -> str:
    earlier = [p.stem for p in (root / "days").glob("*.jsonl") if p.stem < day]
    return max(earlier) if earlier else ""


def _repair_tail(path: Path) -> Optional[Dict[str, Any]]:
    """The last complete row of a day file, after cutting off a line a crash left
    unfinished. None if the file holds no complete row."""
    data = path.read_bytes()
    if not data:
        return None
    end = len(data)
    if not data.endswith(b"\n"):
        end = data.rfind(b"\n") + 1
        with path.open("r+b") as handle:
            handle.truncate(end)
        data = data[:end]
    lines = data.rstrip(b"\n").split(b"\n")
    for line in reversed(lines):
        if line.strip():
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                return None
    return None


def write_atomically(path: PathLike, data: Union[str, bytes], mode: Optional[int] = None,
                     durable: bool = True) -> Path:
    """Write ``data`` to ``path`` whole or not at all: into a temporary file beside it (a
    leftover one, or a link planted there, removed first; made new, never through a link;
    ``mode``, default the folder's, ``file_mode``), synced, then renamed over ``path``, and
    the folder synced so the rename itself survives a crash (``durable``; a file written
    again every few seconds, such as ``head.json``, may pass False). Returns ``path``."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    if temporary.is_symlink() or temporary.exists():
        temporary.unlink()
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(temporary, flags, file_mode(path.parent) if mode is None else mode)
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(data.encode("utf-8") if isinstance(data, str) else bytes(data))
            out.flush()
            if durable:
                os.fsync(out.fileno())
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    os.replace(temporary, path)
    if durable:
        try:
            folder = os.open(path.parent, os.O_RDONLY)
        except OSError:
            return path
        try:
            os.fsync(folder)
        except OSError:
            pass                                       # a folder that cannot be synced (some filesystems)
        finally:
            os.close(folder)
    return path


def _write_json(path: Path, value: Dict[str, Any], durable: bool = True) -> None:
    write_atomically(path, json.dumps(value, ensure_ascii=False, indent=1, default=_plain), durable=durable)


# ------------------------------------------------------------------ reading
def day_files(root: PathLike = DEFAULT_ROOT) -> List[Path]:
    """The record's day files, oldest first."""
    return sorted((Path(root) / "days").glob("*.jsonl"))


#: A row's time, read from the start of its line without parsing the rest: the writer
#: writes ``seq`` first and ``t`` second (``_append``).
_TIME = re.compile(rb'^\{"seq":\d+,"t":(-?[0-9][0-9.eE+-]*)[,}]')


def rows(root: PathLike = DEFAULT_ROOT, start: Optional[float] = None, end: Optional[float] = None,
         kinds: Optional[Sequence[str]] = None, session: Optional[str] = None) -> Iterator[Dict[str, Any]]:
    """Rows in order, optionally within ``[start, end)`` (Unix seconds), of some kinds,
    or written while a session was open. Reading never needs the writer's lock.

    A row's time need not be after the row before it (a time sync may step the writer's
    clock back), and a row is in the day file of its time or a later one (days only move
    forward: a clock set back across midnight keeps writing the newest day). So the day
    files before ``start``'s day are not read, and every one from it on is, the days after
    ``end``'s too (a clock set back may have left rows of the window there): each line's
    time is read from its start (``_TIME``), and only the lines inside the window are
    parsed."""
    wanted = set(kinds) if kinds else None
    first = utc_day(start) if start is not None else None
    for path in day_files(root):
        if first and path.stem < first:
            continue
        with path.open("rb") as handle:
            for raw in handle:
                if not raw.endswith(b"\n"):
                    break                                   # being written: not committed yet
                if start is not None or end is not None:
                    found = _TIME.match(raw)
                    if found is not None:
                        t = float(found.group(1))
                        if (start is not None and t < start) or (end is not None and t >= end):
                            continue
                row = json.loads(raw)
                if start is not None and row["t"] < start:
                    continue
                if end is not None and row["t"] >= end:
                    continue
                if wanted and row["kind"] not in wanted:
                    continue
                if session is not None and not _in_session(row, session):
                    continue
                yield row


def _in_session(row: Dict[str, Any], sid: str) -> bool:
    value = row.get("session")
    return value == sid or (isinstance(value, list) and sid in value)


def list_sessions(root: PathLike = DEFAULT_ROOT) -> List[Dict[str, Any]]:
    """Every session file of the record, in the order the sessions began (unreadable ones
    skipped)."""
    out = []
    for path in sorted((Path(root) / "sessions").glob("*.json")):
        try:
            out.append(json.loads(path.read_text()))
        except (OSError, json.JSONDecodeError):
            continue
    return sorted(out, key=lambda info: info.get("started") or 0)


def session_info(root: PathLike, sid: str) -> Dict[str, Any]:
    """Session ``sid``'s file (``KeyError`` if there is none)."""
    path = Path(root) / "sessions" / f"{sid}.json"
    if not path.exists():
        raise KeyError(f"no session {sid} in {root}")
    return json.loads(path.read_text())


def session_rows(root: PathLike, sid: str, kinds: Optional[Sequence[str]] = None) -> Iterator[Dict[str, Any]]:
    """The rows written while session ``sid`` was open, its begin and end included
    (``rows_of_session``)."""
    yield from rows_of_session(root, session_info(root, sid), kinds)


def rows_of_session(root: PathLike, info: Dict[str, Any],
                    kinds: Optional[Sequence[str]] = None) -> Iterator[Dict[str, Any]]:
    """The rows written while the session ``info`` describes (its session file) was open,
    its begin and end included, in chain order: those carrying its id from its
    ``session.begin`` row (``first_seq``) to its ``session.end`` row (``last_seq``; to the
    end of the record while it is open). Found by seq, not by time: a clock stepped back
    while it was open (a time sync) leaves rows whose ``t`` is before its start, or after
    its end. ``begin`` writes ``first_seq`` into the file as it begins and ``end``
    ``last_seq`` as it ends; nothing is yielded for info without ``first_seq``."""
    sid = str(info["id"])
    first, last = info.get("first_seq"), info.get("last_seq")
    started = info.get("started")
    if not isinstance(first, int):
        return
    wanted = set(kinds) if kinds else None
    # Its begin row is in the day file of its start or a later one: days only move forward.
    since = utc_day(float(started)) if started is not None else None
    for path in day_files(root):
        if since and path.stem < since:
            continue
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.endswith("\n"):
                    return                                  # being written: not committed yet
                row = json.loads(line)
                seq = int(row["seq"])
                if seq < first:
                    continue
                if last is not None and seq > last:
                    return
                if (wanted and row["kind"] not in wanted) or not _in_session(row, sid):
                    continue
                yield row


# ------------------------------------------------------------------ checking
@dataclass
class Verdict:
    """What a walk of the chain found: whether it is intact, how many good rows it walked,
    the head hash it reached, and the first problem."""

    ok: bool
    rows: int
    head: str
    problem: str = ""
    #: How the rows were checked when not every one was walked (``verified.py``): said
    #: after an intact verdict.
    how: str = ""

    def describe(self) -> str:
        """The verdict in one line."""
        if self.ok:
            return f"intact: {self.rows} rows, head {self.head[:16]}" + (f" ({self.how})" if self.how else "")
        return f"BROKEN after {self.rows} good rows: {self.problem}"


def verify(root: PathLike = DEFAULT_ROOT, anchor: Optional[str] = None,
           live: bool = False, anchors: Optional[Sequence[Any]] = None,
           incremental: bool = False, cache=None) -> Verdict:
    """Walk the whole chain: every row's hash, every link, every seq in order, days in
    order. ``anchor``: a head hash copied earlier (``head.json``); the chain must still
    pass through it. ``anchors``: many such, each a hash or ``{"seq", "hash"}`` (the
    daily anchors kept on another machine, ``anchor.py``): the chain must pass through
    every one, a ``{"seq", "hash"}`` at that very row; the first it no longer passes
    through, in the chain's order, is the problem. ``live``: the record is being written
    now, so an unfinished last line of the newest day (a row being written) is not yet
    part of it; anywhere else, an unfinished line is a break.

    ``incremental``: the routine check (``verified.py``). Closed days that the anchored
    *verified prefix* (``verified.jsonl``) vouches for are confirmed by the SHA-256 of
    their bytes, and only the rest is walked row by row; the anchors that vouch for the
    prefix are ``anchors`` when given, else the local copy (``anchors.jsonl``). Without a
    prefix, or one that no longer matches its anchors, it is the whole walk (and, in the
    second case, a problem). The default stays the whole walk. ``cache``: closed days'
    digests kept between routine checks (``verified.DigestCache``: the research page's)."""
    if incremental:
        from .verified import walk

        return walk(root, anchor=anchor, live=live, anchors=anchors, cache=cache).as_verdict()
    walker = _Walk(anchor, anchors)
    files = day_files(root)
    for path in files:
        problem = walker.day(path, live=live and path == files[-1])
        if problem:
            return walker.broken(problem)
    return walker.finish()


def _anchored(anchor: Optional[str], anchors: Optional[Sequence[Any]]) -> Tuple[Dict[int, str], List[str]]:
    """``verify``'s anchors: ``{seq: hash}`` for those that know their row, and the hashes
    of those that do not."""
    wanted: Dict[int, str] = {}
    loose: List[str] = [anchor] if anchor is not None else []
    for given in anchors or ():
        if isinstance(given, dict):
            if given.get("seq") is None:
                loose.append(str(given.get("hash")))
            else:
                wanted[int(given["seq"])] = str(given.get("hash"))
        else:
            loose.append(str(given))
    return wanted, loose


class _Walk:
    """The chain, walked in order one day file at a time: where it has got to (the last
    hash, the next seq, the rows counted), and what the anchors ask of it. ``verify``
    walks every day file; ``verified.walk`` walks only those it cannot confirm by their
    digest, with exactly these checks, and steps over the others (``step``).
    ``collect``: seqs whose hashes to keep (``hashes``), without asking anything of them.
    ``indexed``: after each ``day``, where its ``indexed`` rows begin (``{seq: byte
    offset}``), which the verified prefix keeps with the day."""

    def __init__(self, anchor: Optional[str] = None, anchors: Optional[Sequence[Any]] = None,
                 collect: Iterable[int] = ()):
        self.wanted, self.loose = _anchored(anchor, anchors)
        self.looking, self.seen = set(self.loose), set()
        self.keep = {int(s) for s in collect} | set(self.wanted)
        self.hashes: Dict[int, str] = {}
        self.indexed: Dict[int, int] = {}
        self.prev, self.seq, self.count = GENESIS, 0, 0

    def day(self, path: Path, live: bool = False, digest: Any = None, as_day: Optional[str] = None) -> str:
        """Walk the rows of one day file on from here; the first problem, or "". ``live``:
        an unfinished last line is a row being written, not a break. ``digest``: a hasher
        given every complete line's bytes, in order (what the file's digest is made of).
        ``as_day``: the day the file holds, when its name does not say it (a rewrite's
        new copy, walked before it replaces the day)."""
        prev, seq, count = self.prev, self.seq, self.count
        wanted, keep, looking = self.wanted, self.keep, self.looking
        stem = as_day or path.stem
        name = f"{as_day}.jsonl" if as_day else path.name
        loads, update = json.loads, digest.update if digest is not None else None
        number, problem, offset = 0, "", 0
        places = self.indexed = {}
        try:
            with path.open("rb") as handle:
                for number, raw in enumerate(handle, 1):
                    if not raw.endswith(b"\n"):
                        if not (live and not handle.read()):       # else: a row being written
                            problem = "is unfinished"
                        break
                    if update is not None:
                        update(raw)
                    try:
                        row = loads(raw.decode("utf-8"))
                    except ValueError:
                        problem = "is not JSON"
                        break
                    if not isinstance(row, dict):
                        problem = "is not a row"
                        break
                    if row.get("seq") != seq:
                        problem = f": seq {row.get('seq')}, expected {seq}"
                        break
                    if row.get("prev") != prev:
                        problem = ": does not link to the row before"
                        break
                    if row.get("day") != stem:
                        problem = f": belongs to day {row.get('day')}"
                        break
                    value = row.get("hash")
                    if row_hash(row) != value:
                        problem = ": its contents do not match its hash"
                        break
                    if seq in keep:
                        if seq in wanted and wanted[seq] != value:
                            return (f"row {seq} ({name} line {number}) is not the row anchored there "
                                    f"(anchor {wanted[seq][:16]}, now {value[:16]}): rewritten since")
                        self.hashes[seq] = value
                    if row.get("kind") in INDEXED_KINDS or "redacted" in row:
                        places[seq] = offset
                    offset += len(raw)
                    prev, seq, count = value, seq + 1, count + 1
                    if prev in looking:
                        self.seen.add(prev)
        finally:
            self.prev, self.seq, self.count = prev, seq, count
        if problem:
            return f"{name} line {number}{'' if problem.startswith(':') else ' '}{problem}"
        return ""

    def step(self, rows: int, head: str, known: Dict[int, str]) -> None:
        """Go past a day confirmed without walking it: ``rows`` rows ending at ``head``,
        with ``known`` the hashes it is known to hold (its anchored rows)."""
        for seq, value in known.items():
            if seq in self.keep:
                self.hashes[seq] = value
            if value in self.looking:
                self.seen.add(value)
        self.prev, self.seq, self.count = head, self.seq + rows, self.count + rows
        if head in self.looking:
            self.seen.add(head)

    def broken(self, problem: str) -> Verdict:
        """The verdict that the chain breaks here, with ``problem``, after the rows walked
        so far."""
        return Verdict(False, self.count, self.prev, problem)

    def finish(self) -> Verdict:
        """The verdict once every day file was walked or stepped over: the anchors beyond
        the chain's end and those it never passed through are the problem."""
        beyond = sorted(s for s in self.wanted if s >= self.seq)
        if beyond:
            return self.broken(f"the anchor at row {beyond[0]} ({self.wanted[beyond[0]][:16]}) is beyond the "
                               f"chain's end (row {self.seq - 1}): rows were removed")
        for given in self.loose:
            if given not in self.seen:
                return self.broken(f"the anchor {given[:16]} is no longer in the chain")
        return Verdict(True, self.count, self.prev)
