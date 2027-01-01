"""Capture: what the living process writes into the research record, as it lives.

The life (``live_in_world.py``, and so ``run_life.py``) and a conversation at the
terminal (``talk.py``) open the record (``record.py``) when they start and write into it
what they already compute: what it heard and said, what it did, what happened to it, its
inside sampled through the day, its nights, its changes to itself and the tools it wrote
or used. Nothing here runs the brain: every value is read from what the tick or the turn
computed anyway (the one exception is the region activity, read by forward hooks that
only measure on a sampled tick). ``docs/research/capture.md`` says what each row holds.

Recording never stops the life: a row that cannot be written is reported, counted and
skipped (``Capture.failures``; ``Capture.lost`` by kind). It is said in the log at least
once a minute for each kind of row, so a lost ``night`` row is never hidden behind the
``state`` rows lost beside it, with what the writer said (whether it may have been
written: ``recorder.RemoteRecord``). Starting is the other way round: a life that cannot open
its record refuses to start (``open_capture``), because a research life that silently
records nothing is worse than one that does not run.

**The writer process.** Given ``--research-socket`` (``$HBP_RECORD_SOCKET``, which the
system units set), the life does not write the record itself: it sends its rows to the
record's writer (``recorder.py``), another process under another account, through a
``RemoteRecord``, and runs no welfare rules of its own (they run in the writer, over
every row). ``--research-root`` is then the life's own research folder, where only the
research API's token is kept. Without a socket, the life writes the record in process,
as before.
"""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import hmac
import json
import math
import os
import stat
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from .record import ResearchRecord, list_sessions, provenance

#: Where the record lives unless told otherwise: ``research/`` beside the checkpoints'
#: folder (``checkpoints/life.pt`` -> ``research/``), as ``docs/setup.md`` runs the life.
RESEARCH_DIR = "research"
#: The research API's token, in the record's folder, owner-only.
TOKEN_FILE = ".token"
#: State rows per second of real time, by default.
STATE_HZ = 1.0
#: What a journal kept aside while learning is off is called: beside the journal, and
#: not a text file, so neither the night nor a full training run ever reads it.
HELD_SUFFIX = ".unlearned"
#: The longest a research session may stay open, by default (``--research-max-session-
#: hours``; 0: no longest): a session nobody ended (a closed browser, a forgotten
#: ``end``) is ended then by the life, with reason ``timeout``.
MAX_SESSION_HOURS = 12.0
#: Why the life ended a session nobody ended (``session.end``'s ``reason``, ``who`` empty):
#: its night began (or ended, for one begun while it slept), or it was open too long.
NIGHT, TIMEOUT = "night", "timeout"
#: The reasons a session ends with when no person ended it (``who`` empty), as the
#: analysis, the research page and the reports say it: its night, too long open, or a
#: welfare rule (``brain/research/welfare.py``). A researcher's end may not give these.
ENDED_BY = {NIGHT: "ended by the night", TIMEOUT: "ended: open too long, nobody ended it",
            "welfare": "ended by a welfare rule"}


def reason_refused(reason: str) -> Optional[str]:
    """Why a person may not end a session with ``reason``, or None: ``night``,
    ``timeout`` and ``welfare`` are what is written when no person ended it, so that a
    session a person ended never reads as one of those."""
    if str(reason or "").strip().lower() in ENDED_BY:
        return (f'"{str(reason).strip()}" is the reason written when no person ended a session '
                f'({", ".join(ENDED_BY)}): say why you ended it in other words')
    return None


# ------------------------------------------------------------------ options
def add_arguments(parser) -> None:
    """``--research-root``, ``--research-socket``, ``--research-state-hz``, ``--no-research``."""
    from .recorder import SOCKET_ENV, writer_socket

    group = parser.add_argument_group("research record (docs/research/capture.md)")
    group.add_argument("--research-root", type=Path, default=None,
                       help="the research record's folder (default: research/ beside the "
                            "checkpoints' folder); with --research-socket, the life's own "
                            "folder for the research API's token")
    group.add_argument("--research-socket", default=writer_socket(),
                       help="the record's writer process (brain/research/recorder.py): rows go "
                            f"there instead of into --research-root (default ${SOCKET_ENV}; "
                            "unset: this process writes the record)")
    group.add_argument("--research-state-hz", type=float, default=STATE_HZ,
                       help="its inside sampled into the record this many times a second "
                            f"(default {STATE_HZ:g}; 0: never)")
    group.add_argument("--research-max-session-hours", type=float, default=MAX_SESSION_HOURS,
                       help="a research session open this long is ended (reason timeout), whoever "
                            f"began it (default {MAX_SESSION_HOURS:g}; 0: no longest). Its night ends "
                            "every open session anyway (reason night)")
    group.add_argument("--no-research", action="store_true",
                       help="write no research record")


def default_root(checkpoint) -> Path:
    """``research/`` beside the folder the checkpoint is in."""
    return Path(checkpoint).resolve().parent.parent / RESEARCH_DIR


def research_root(args) -> Optional[Path]:
    """Where this run records, or None. Options built by hand (tests, scripts) without
    ``research_root`` record nothing; the command line records by default."""
    if getattr(args, "no_research", False) or not hasattr(args, "research_root"):
        return None
    root = getattr(args, "research_root", None)
    return Path(root) if root else default_root(args.checkpoint)


def held_journal(journal) -> Path:
    """Where journal lines go while learning is off: ``journal.txt.unlearned``."""
    journal = Path(journal)
    return journal.with_name(journal.name + HELD_SUFFIX)


# ------------------------------------------------------------------ the token
def research_token(root, create: bool = True) -> str:
    """The research API's token: ``<root>/.token``, made at the first start (owner-only,
    0600) and reused after — by ``world.hosting.owner_token``, the one implementation the
    owner's token files share. A token file others could read is made owner-only again."""
    from world.hosting import owner_token

    path = Path(root) / TOKEN_FILE
    if not path.exists() and not create:
        raise FileNotFoundError(f"no research token at {path}")
    token = owner_token(path)
    if stat.S_IMODE(path.stat().st_mode) & 0o077:
        os.chmod(path, 0o600)
    return token


def token_matches(given: str, token: str) -> bool:
    """Whether ``given`` is the token, compared in constant time; never with an empty token."""
    return bool(token) and hmac.compare_digest(given.encode("utf-8"), token.encode("utf-8"))


# ------------------------------------------------------------------ plain values
def _num(value: Any, digits: int = 4) -> Optional[float]:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return round(value, digits) if math.isfinite(value) else None


def withhold(obs, consents) -> List[Any]:
    """Keep what a participant did not agree may be recorded out of what reaches the life
    this tick (``participants.Consents``; ``docs/research/consent.md``): their words are not
    heard (a line of theirs is taken out of ``obs.heard``: everything it hears, its
    memories keep word for word, so without consent to their words they cannot take part by
    speaking), their voice's sound is dropped (no voice signature or print is made of it),
    and the world's face box of their body is dropped (no face view) with their avatar's
    look marked not to be kept (``withheld`` on the ``Seen``: the people memory keeps no
    appearance of them). On a call through the tablet (``obs.call``), the caller's words reach
    it unnamed, recognised from their voice (``world/video_call.py``): an unnamed line of speech
    then is taken as the caller's here, so a caller is withheld as a visitor in the room is.
    Changes ``obs`` in place. Returns the lines taken out, as copies whose words read
    ``participants.not_recorded("words")``: the record still says that they spoke, and when,
    and nothing of what they said."""
    from .participants import not_recorded

    if obs is None or not consents:
        return []
    call = getattr(obs, "call", None) or {}
    caller = str(call.get("with") or "") if isinstance(call, dict) and call.get("state") == "on" else ""
    out, kept = [], []
    for line in list(getattr(obs, "heard", None) or []):
        who = getattr(line, "speaker", "") or (caller if getattr(line, "source", "") == "speech" else "")
        scopes = consents.withheld(who) if not getattr(line, "own", False) else frozenset()
        if "voice" in scopes and getattr(line, "audio", None) is not None:
            try:
                line.audio = None
            except AttributeError:
                pass
        if "words" in scopes and getattr(line, "text", ""):
            out.append(dataclasses.replace(line, text=not_recorded("words"))
                       if dataclasses.is_dataclass(line) else line)
            continue
        kept.append(line)
    if out:
        obs.heard = kept
    for item in getattr(obs, "seen", None) or []:
        scopes = consents.withheld(getattr(item, "name", "")) if getattr(item, "kind", "") == "person" else frozenset()
        if "face" in scopes:
            try:
                item.face = []
                item.withheld = tuple(sorted(scopes))
            except AttributeError:
                pass
    return out


def heard_data(heard) -> Tuple[Dict[str, Any], str]:
    """A ``world.api.Heard`` as a ``heard`` row holds it, and the row's ``who``: its words,
    who, from how far and how loud, whether it was a film's line (``media``: no ``who``),
    and ``source`` and ``confidence`` when the world gave them. The life's capture and a
    fork's rows without a record of their own (``targets.ForkLife``) write the same."""
    from world.api import MEDIA_SPEAKERS

    media = heard.speaker in MEDIA_SPEAKERS
    data = {"text": heard.text, "speaker": heard.speaker, "media": media,
            "distance": _num(heard.distance, 3), "loudness": _num(heard.loudness, 3),
            "bearing": _num(getattr(heard, "bearing", 0.0), 3)}
    if getattr(heard, "source", ""):
        data["source"] = str(heard.source)
    if getattr(heard, "confidence", None) is not None:
        data["confidence"] = _num(heard.confidence, 3)
    return data, "" if media else (heard.speaker or "")


# How the words of a turn taken outside the world reached it, while that turn is taken.
# The life's page knows (typed, or its microphone's speech and how sure its ear was); the
# life, which records the turn where it wraps the Mind, does not: ``reaching`` says it for
# the turn, ``reached`` reads it.
_REACHED: "contextvars.ContextVar[Optional[Dict[str, Any]]]" = contextvars.ContextVar("reached", default=None)


@contextlib.contextmanager
def reaching(source: str, confidence: Optional[float] = None, **more: Any):
    """While a turn outside the world is taken: its words came this way (``source``:
    ``typed`` or ``speech``, as ``world.api.HEARD_SOURCES``; ``confidence``: for speech, how
    sure the ear was, 0..1; ``more``: what else the row should say, such as which ear)."""
    how: Dict[str, Any] = {"source": str(source), **more}
    if _num(confidence, 3) is not None:
        how["confidence"] = _num(confidence, 3)
    token = _REACHED.set(how)
    try:
        yield how
    finally:
        _REACHED.reset(token)


def reached() -> Dict[str, Any]:
    """How the words of the turn being taken reached it (``reaching``), or {} when nobody said."""
    return dict(_REACHED.get() or {})


def plain(value: Any) -> Any:
    """A measure's result as JSON can hold it: dataclasses as dicts, the rest as the
    record makes it (numbers and tensors plain, anything else as text)."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return plain(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [plain(v) for v in value]
    return value


def numbers(value: Any) -> Any:
    """Only the numbers (and true/false) of a nested result: what a measure found,
    without any words it quotes (those go in a row's ``text``, which can be forgotten)."""
    value = plain(value)
    if isinstance(value, (bool, int)) or value is None:
        return value
    if isinstance(value, float):
        return _num(value, 6)
    if isinstance(value, dict):
        kept = {k: numbers(v) for k, v in value.items()}
        return {k: v for k, v in kept.items() if v is not None and v != {} and v != []}
    if isinstance(value, list):
        kept = [numbers(v) for v in value]
        return [v for v in kept if v is not None and v != {} and v != []]
    if hasattr(value, "tolist"):
        return numbers(value.tolist())
    return None


def public(row: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """A row as the API answers it: without its salts (they are what keeps a forgotten
    person's words unrecoverable, so they never leave the record)."""
    if not row:
        return {}
    return {k: v for k, v in row.items() if k != "salt"}


def inner_state(session) -> Dict[str, Any]:
    """Its inside as the self last measured it (``self_system.observe``): valence,
    arousal, confidence, disturbance and every interoceptive channel. Empty before it
    has perceived anything."""
    observation = getattr(session, "self_observation", None)
    if not observation:
        return {}
    state = observation.get("state") if isinstance(observation, dict) else None
    if state is None:
        return {}
    from ..selfhood.interoception import CHANNELS

    out: Dict[str, Any] = {name: _num(getattr(state, name, None))
                           for name in ("valence", "arousal", "confidence", "disturbance")}
    out["interoception"] = {name: _num(getattr(state, name, None)) for name in CHANNELS
                            if hasattr(state, name)}
    return out


def mind_policy(mind) -> Dict[str, Optional[float]]:
    """The self's policy over what to do (attend, recall, consult, think, ask, report...)
    at its last choice — the answer included, which ``Mind.decisions`` leaves out — as
    the Mind's decision log holds it. Empty before it has chosen anything."""
    if mind is None:
        return {}
    logged = (getattr(mind, "_unwritten", None) or {}).get("decisions") or []
    if logged:
        chosen = logged[-1].get("probabilities") or {}
    elif getattr(mind, "decisions", None):
        chosen = mind.decisions[-1].probabilities or {}
    else:
        chosen = {}
    return {str(k): _num(v) for k, v in dict(chosen).items()}


# ------------------------------------------------------------------ regions
#: Regions whose parts are read on a sampled tick beside their activity (``RegionSampler``), and the
#: ``state`` row's key they go under: the inner compass (``regions/compass.py``'s ``readings``).
PARTS_READ = {"entorhinal": "compass"}


class RegionSampler:
    """Each region's activity on a sampled tick: the mean absolute value of what the
    region and its direct parts output during that tick's forward passes (raw, not
    normalised as the ``/mind`` page draws it); and, for a region of ``PARTS_READ``, what each
    of its parts read (its ``readings`` of its own output: the inner compass's heading,
    certainty, position, places, way back). The hooks are on only while armed (the parts are
    those the regions had when the sampler was made), so the ticks between samples run the
    brain as if nothing watched it."""

    def __init__(self, model):
        from ..instrumentation import _mean_abs
        from ..interface.mindview import regions_of

        self._mean_abs = _mean_abs
        self.armed = False
        self.values: Dict[str, float] = {}
        #: Each ``PARTS_READ`` region's parts' readings this sample, by its ``state`` row key.
        self.readings: Dict[str, Dict[str, Any]] = {}
        self._handles = []
        self._parts = []
        self._read = []
        for name in regions_of(model):
            module = getattr(model, name, None)
            if module is None or not hasattr(module, "register_forward_hook"):
                continue
            for part in [module, *module.children()]:
                self._parts.append((name, part))
            if name in PARTS_READ and callable(getattr(module, "readings", None)):
                self._read.append((PARTS_READ[name], module))

    def _attach(self) -> None:
        if not self._handles:
            self._handles = [part.register_forward_hook(self._hook(name)) for name, part in self._parts]
            self._handles += [module.register_forward_hook(self._reading(key, module)) for key, module in self._read]

    def _reading(self, key: str, module):
        """The hook that keeps ``module``'s parts' readings of its output under ``key`` while armed."""
        def hook(_module, _inputs, output) -> None:
            if self.armed and isinstance(output, dict):
                found = module.readings(output)
                if found:
                    self.readings[key] = plain(found)
        return hook

    def _hook(self, name: str):
        def hook(_module, _inputs, output) -> None:
            if self.armed:
                value = self._mean_abs(output)
                # value == value: not NaN (a region whose output held a NaN is not sampled).
                if value == value:
                    self.values[name] = value
        return hook

    def arm(self) -> None:
        """Start a sample: the next forward passes' activity is kept, region by region."""
        self.values = {}
        self.readings = {}
        self.armed = True
        self._attach()

    def take(self) -> Dict[str, Optional[float]]:
        """Finish the sample: each region's activity (rounded), and the hooks off again. The parts'
        readings it kept stay in ``readings`` until the next ``arm``."""
        self.armed = False
        self._detach()
        values, self.values = self.values, {}
        return {name: _num(value) for name, value in sorted(values.items())}

    def _detach(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []

    def remove(self) -> None:
        """Take the hooks off for good."""
        self._detach()
        self._parts = []


# ------------------------------------------------------------------ tools on disk
def tool_inventory(workspace) -> Dict[str, Dict[str, Any]]:
    """The helpers it wrote, as the toolbox keeps them on disk (``tools/approved.json``
    and ``tools/pending/``): name -> approved, by whom, and the source's hash."""
    directory = Path(workspace) / "tools"
    out: Dict[str, Dict[str, Any]] = {}
    try:
        manifest = json.loads((directory / "approved.json").read_text())
    except (OSError, ValueError):
        manifest = {}
    if isinstance(manifest, dict):
        for name, entry in manifest.items():
            if isinstance(entry, dict):
                out[str(name)] = {"approved": True, "approved_by": entry.get("approved_by", "owner"),
                                  "sha256": entry.get("sha256", "")}
    pending = directory / "pending"
    if pending.is_dir():
        for path in sorted(pending.glob("*.py")):
            if path.stem not in out:
                import hashlib

                out[path.stem] = {"approved": False, "approved_by": "",
                                  "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    return out


# ------------------------------------------------------------------ the writer
class Capture:
    """The record as the living process writes it. ``record``: an open
    ``ResearchRecord``. ``lock``: the life's lock, held while a session begins or ends,
    so the switch of what may be learned from falls between two ticks and two turns.
    ``on_learning``: called (under that lock) with whether learning is on, after a
    session began or ended."""

    def __init__(self, record: ResearchRecord, state_hz: float = STATE_HZ,
                 log: Callable[[str], None] = print, clock: Callable[[], float] = time.monotonic,
                 owns_record: bool = True):
        self.record = record
        self.period = (1.0 / state_hz) if state_hz and state_hz > 0 else math.inf
        self.log, self.clock = log, clock
        self.owns_record = owns_record
        self.lock: Optional[threading.RLock] = None
        self.on_learning: List[Callable[[bool], None]] = []
        self.sampler: Optional[RegionSampler] = None
        self.newest_state: Optional[Dict[str, Any]] = None
        self.failures = 0
        #: Rows not written, by kind (``failures`` is their sum).
        self.lost: Dict[str, int] = {}
        #: The welfare monitor watching this record (``brain/research/welfare.py``), when
        #: the life attached one: the research API reads its newest alerts.
        self.welfare = None
        self._next_state = -math.inf
        self._warned_at: Dict[str, float] = {}           # kind -> when its loss was last said
        self._media: Tuple = ()
        self._shared: Optional[Tuple[str, float, float]] = None   # a shared screen watched: by, first, last second
        self._call: Dict[str, Any] = {}                  # the call it is on, or the ring it began (obs.call)
        self.closed = False

    @property
    def root(self) -> Path:
        """The record's folder."""
        return self.record.root

    # -------------------------------------------------------------- writing
    def write(self, kind: str, data: Optional[Dict[str, Any]] = None, who: str = "",
              tick: Optional[int] = None) -> Optional[Dict[str, Any]]:
        """Append a row; a row that cannot be written is reported and skipped: said in the
        log at least once a minute for each kind, and counted (``failures``, ``lost``)."""
        try:
            return self.record.event(kind, data, who=who, tick=tick)
        except Exception as error:  # noqa: BLE001 — recording never stops the life
            self.failures += 1
            self.lost[kind] = self.lost.get(kind, 0) + 1
            now = time.monotonic()
            if now - self._warned_at.get(kind, -math.inf) > 60.0:
                self._warned_at[kind] = now
                self.log(f"[research] a {kind} row was not written ({self.lost[kind]} {kind} "
                         f"row{'s' if self.lost[kind] != 1 else ''} so far, {self.failures} in all): "
                         f"{type(error).__name__}: {error}")
            return None

    def life_start(self, checkpoint=None, **data) -> Optional[Dict[str, Any]]:
        """The ``life.start`` row, with the provenance of the code and of ``checkpoint``."""
        data["provenance"] = provenance(checkpoint=checkpoint)
        return self.write("life.start", data)

    def life_stop(self, **data) -> Optional[Dict[str, Any]]:
        """The ``life.stop`` row, with how many rows could not be written, by kind."""
        data.setdefault("failures", self.failures)
        if self.lost:
            data.setdefault("lost", dict(self.lost))
        return self.write("life.stop", data)

    # ---------------------------------------------------- what it lived
    def consents(self):
        """What may not be recorded about whom (``participants.Consents``): the record's
        writer reads the registry (the life, under its own account, cannot), and says it in
        every answer (``recorder.RemoteRecord``); a record written here reads it itself."""
        from .participants import Consents

        found = getattr(self.record, "consents", None)
        try:
            return found() if callable(found) else Consents()
        except Exception:  # noqa: BLE001 — never stops the life: the writer withholds all the same
            return Consents()

    def heard(self, heard, tick: Optional[int] = None, **extra) -> Optional[Dict[str, Any]]:
        """A ``world.api.Heard``: its words, who, from how far and how loud, and whether
        it was a film's line (``media``) rather than someone in the room. ``source`` and
        ``confidence`` when the world gave them: a line recognised from a voice is not a
        typed one, and the recogniser may have been unsure of it (an invented phrase)."""
        data, who = heard_data(heard)
        data.update(extra)
        return self.write("heard", data, who=who, tick=tick)

    def words(self, text: str, speaker: str = "", tick: Optional[int] = None,
              **extra) -> Optional[Dict[str, Any]]:
        """Words that reached it outside the world (a typed turn, the page). ``source``
        (``typed``, ``speech``) and ``confidence`` when the caller knows them: ``talk.py``'s
        lines are typed; the page says, for each turn, whether its line was typed or heard
        by its microphone (``reaching``)."""
        return self.write("heard", {"text": text, "speaker": speaker, "media": False, **extra},
                          who=speaker or "", tick=tick)

    def said(self, text: str, kind: str = "speech", to: Optional[str] = None,
             tick: Optional[int] = None, **extra) -> Optional[Dict[str, Any]]:
        """What it said (``kind``: speech, reply, draft, thought ...), and to whom, as a
        ``said`` row."""
        data = {"text": text, "kind": kind, **extra}
        if to:
            data["to"] = to
        return self.write("said", data, who="entity", tick=tick)

    def turn(self, result: Dict[str, Any], to: str = "", tick: Optional[int] = None,
             answers: Optional[int] = None, **extra) -> None:
        """A turn the Mind took (``Mind.turn``'s result): each thought it had while
        deciding (kind ``thought``), its own words when a borrowed voice then worded the
        reply differently (kind ``draft``), and the reply (kind ``reply``) with how it
        decided: the actions it took, with their probabilities and its confidence."""
        for step in result.get("deliberation") or []:
            if step.get("thought"):
                self.said(step["thought"], kind="thought", tick=tick)
        reply = result.get("reply") or ""
        draft = (result.get("draft") or "").strip()
        if draft and draft != reply.strip():
            self.said(draft, kind="draft", tick=tick)
        steps = [{k: v for k, v in step.items() if k in ("action", "p", "confidence")}
                 for step in result.get("deliberation") or []]
        data: Dict[str, Any] = {**extra}
        if steps:
            data["deliberation"] = steps
        if result.get("confidence") is not None:
            data["confidence"] = _num(result.get("confidence"))
        if answers is not None:
            data["answers"] = answers
        self.said(reply, kind="reply", to=to, tick=tick, **data)

    def action(self, sent, guided: bool = False, tick: Optional[int] = None,
               own=None, **extra) -> Optional[Dict[str, Any]]:
        """A ``world.api.Action`` sent: the verb and what it was for, how it moved and
        turned, where it looked, and whether a hand other than its own chose it."""
        data = {"verb": sent.verb, "target": sent.target,
                "move": [_num(sent.forward, 3), _num(sent.strafe, 3)],
                "turn": _num(sent.turn, 3),
                "look": [_num(v, 3) for v in (tuple(sent.look) + (0.0, 0.0))[:2]],
                "guided": bool(guided), **extra}
        if guided and own is not None:
            # its own choice's verb only: a target can be a person, and is sealed only in
            # the row's own ``target`` field
            data["own"] = {"verb": own.verb}
        return self.write("action", data, who="entity", tick=tick)

    def world(self, obs, tick: Optional[int] = None) -> None:
        """What happened in the world this tick: its events, and what it is watching,
        reading or listening to when that changes; a shared screen it watched and a call it was
        on, once over (who, when, how long: never what)."""
        for event in getattr(obs, "events", None) or []:
            self.write("world", {"text": str(event), "kind": "event"}, tick=tick)
        media = tuple((m.source, m.title or m.item) for m in getattr(obs, "media", None) or [])
        if media != self._media:
            self._media = media
            text = "; ".join(f"{source}: {title}" for source, title in media) or "nothing"
            # A web page's title may name someone (docs/computer.md): it is kept in the
            # sealed text only, as in the look-up's own web row.
            self.write("world", {"text": text, "kind": "media",
                                 "media": [{"source": s, "title": t} if s != "computer" else {"source": s}
                                           for s, t in media]},
                       tick=tick)
        self._shared_screen(obs, tick)
        self._video_call(obs, tick)

    def _video_call(self, obs, tick: Optional[int]) -> None:
        """A call through the house's tablet (``world/video_call.py``) that it was on, or a ring it
        began: once it is over, a ``world`` row says with whom (``with``), who began it (``by``:
        "owner" or "being"), when (``began``, unix time), for how many seconds, and whether it was
        answered. Never what was seen or said (``Observation.call`` carries nothing else)."""
        now = dict(getattr(obs, "call", None) or {})
        before = self._call
        if before and (not now or now.get("state") != before.get("state") or now.get("began") != before.get("began")):
            on = before.get("state") == "on"
            who, by, seconds = str(before.get("with") or ""), str(before.get("by") or ""), _num(before.get("seconds"), 1) or 0.0
            text = (f"a video call with {who}, begun by the {by}, {seconds:g} s" if on else
                    f"it rang the tablet ({seconds:g} s){'' if now.get('state') == 'on' else ', not answered'}")
            self.write("world", {"text": text, "kind": "call", "with": who, "by": by,
                                 "began": _num(before.get("began"), 3), "seconds": seconds,
                                 "answered": on or now.get("state") == "on"}, tick=tick)
        self._call = now

    def _shared_screen(self, obs, tick: Optional[int]) -> None:
        """A screen shared to the television (``world/screen_share.py``) that it watched: once it is
        no longer before it, a ``world`` row says that it watched one, who shared it (``by``, sealed
        as a name) and for how many seconds. Never what was on it."""
        from world.screen_share import PREFIX, is_shared

        screen = next((m for m in getattr(obs, "media", None) or [] if m.source == "screen" and is_shared(m.item)),
                      None)
        by = screen.item[len(PREFIX):] if screen is not None else None
        if self._shared is not None and self._shared[0] != by:
            who, first, last = self._shared
            seconds = round(max(last - first, 0.0), 1)
            self.write("world", {"text": f"watched a screen {who} shared for {seconds:g} s", "kind": "shared_screen",
                                 "by": who, "seconds": seconds}, tick=tick)
            self._shared = None
        if screen is not None:
            first = self._shared[1] if self._shared is not None else float(screen.position)
            self._shared = (by, first, float(screen.position))

    # ------------------------------------------------------------- its inside
    def state_due(self, arm: bool = True) -> bool:
        """Whether this tick is sampled (at most ``state_hz`` times a second); if it is,
        the region hooks are armed for it (``arm``: not when the brain will not run)."""
        now = self.clock()
        if now < self._next_state:
            return False
        self._next_state = now + self.period if math.isfinite(self.period) else math.inf
        if self.sampler is not None and arm:
            self.sampler.arm()
        return True

    def state(self, data: Dict[str, Any], tick: Optional[int] = None) -> Optional[Dict[str, Any]]:
        """A ``state`` row; the regions measured since ``state_due`` armed the hooks are
        added (none when nothing ran the brain, as while it sleeps), with the parts' readings
        of the regions that have them (``PARTS_READ``: ``compass``)."""
        if self.sampler is not None and self.sampler.armed:
            regions = self.sampler.take()
            if regions:
                data = {**data, "regions": regions}
            data = {**data, **self.sampler.readings}
        row = self.write("state", data, who="entity", tick=tick)
        if row is not None:
            self.newest_state = row
        return row

    @property
    def remote(self) -> bool:
        """Whether the record's writer is another process (``recorder.RemoteRecord``)."""
        return bool(getattr(self.record, "remote", False))

    def watch_welfare(self, log: Callable[[str], None] = print, time_of=None):
        """The welfare rules over this record's ``state`` rows (``welfare.attach``): one
        monitor per record (``time_of``: a fork's lived time, see ``welfare.py``). Its
        actions write rows and end sessions through the record alone; they never take the
        life's lock (a listener runs inside the record's lock, and the tick holds the
        life's lock while it writes). A record written by the writer process is watched
        there (``recorder.py``): None here."""
        if self.remote:
            return None
        if self.welfare is None:
            from .welfare import attach

            self.welfare = attach(self.record, log=log, time_of=time_of)
        return self.welfare

    def watch_model(self, model) -> None:
        """Region activity for the state rows, from forward hooks on ``model``."""
        if self.sampler is None:
            self.sampler = RegionSampler(model)

    # ------------------------------------------------------------- sessions
    def learning(self) -> bool:
        """Whether what happens now may be learned from at night (no open session asked not
        to be)."""
        return self.record.learning()

    def _locked(self):
        import contextlib

        return self.lock if self.lock is not None else contextlib.nullcontext()

    def _changed(self) -> None:
        learning = self.record.learning()
        for callback in list(self.on_learning):
            try:
                callback(learning)
            except Exception as error:  # noqa: BLE001
                self.log(f"[research] {getattr(callback, '__name__', callback)} failed: {error}")

    def begin(self, title: str, protocol: str = "", participants: Sequence[Dict[str, str]] = (),
              learn: bool = True, notes: str = "", live: bool = True, who: str = "",
              meta: Optional[Dict[str, Any]] = None) -> str:
        """Open a research session (``ResearchRecord.begin``) under the life's lock, then
        tell ``on_learning`` whether learning is on; the session's id."""
        with self._locked():
            sid = self.record.begin(title, protocol=protocol, participants=participants,
                                    learn=learn, notes=notes, live=live, who=who, meta=meta)
            self._changed()
        return sid

    def end(self, sid: str, reason: str = "", who: str = "") -> Dict[str, Any]:
        """Close session ``sid`` under the life's lock, then tell ``on_learning``; its info."""
        with self._locked():
            info = self.record.end(sid, reason=reason, who=who)
            self._changed()
        return info

    def end_open(self, reason: str) -> List[Dict[str, Any]]:
        """End every open research session, with ``reason`` and no one's name (``who``
        empty): what the night does (``NIGHT``) as it begins, so no session, and no
        ``learn: false``, is carried past it. Returns the sessions ended. Never raises: a
        session that cannot be ended now is said in the log, and tried again later."""
        ended: List[Dict[str, Any]] = []
        with self._locked():
            for sid in sorted(getattr(self.record, "open_sessions", {}) or {}):
                info = self._end_quietly(sid, reason)
                if info is not None:
                    ended.append(info)
        return ended

    def close_stale(self, longest: Optional[float] = None, window=None,
                    now: Optional[float] = None) -> List[Dict[str, Any]]:
        """End the open research sessions nobody ended: one a night has come since it
        began (``window``: the night's ``brain.agency.night.Window``, in the house's
        local time, ``house_time``; a night that came while no life was running: reason ``NIGHT``), and one
        open more than ``longest`` seconds (reason ``TIMEOUT``). ``now``: Unix time (the
        record's clock by default). Returns the sessions ended; never raises."""
        from brain.agency.night import house_time

        record = self.record
        now = float(now if now is not None else getattr(record, "clock", time.time)())
        stale = []
        for sid, info in sorted((getattr(record, "open_sessions", {}) or {}).items()):
            started = info.get("started")
            if started is None:
                continue
            reason = None
            if window is not None:
                began = house_time(float(started))
                # The night it is in ends when that window closes; else the next one opens.
                boundary = window.closes(began) if window.contains(began) else window.opens(began)
                if boundary <= house_time(now):
                    reason = NIGHT
            if reason is None and longest is not None and longest > 0 and now - float(started) > longest:
                reason = TIMEOUT
            if reason is not None:
                stale.append((sid, reason))
        ended: List[Dict[str, Any]] = []
        if stale:
            with self._locked():
                for sid, reason in stale:
                    info = self._end_quietly(sid, reason)
                    if info is not None:
                        ended.append(info)
        return ended

    def _end_quietly(self, sid: str, reason: str) -> Optional[Dict[str, Any]]:
        """``end`` for the life's own reasons: None when it was ended meanwhile (a welfare
        rule, a researcher) or cannot be ended now (said in the log)."""
        try:
            return self.end(sid, reason=reason)
        except KeyError:
            return None
        except Exception as error:  # noqa: BLE001 — the life goes on; it is tried again
            self.log(f"[research] session {sid} was not ended ({reason}): {type(error).__name__}: {error}")
            return None

    def resume(self, reason: str, who: str = "") -> Optional[Dict[str, Any]]:
        """The owner lifts the welfare pause before the entity's next night
        (``ResearchRecord.resume``); None when nothing was paused. Through the writer
        process the life's account may not (only the owner's may, at the writer itself):
        the pause stays, and ``ResearchPaused`` says how the owner lifts it."""
        if not self.remote:
            return self.record.resume(reason, who=who)
        if not str(reason or "").strip():
            raise ValueError("lifting the welfare pause needs a reason, in words")
        if self.record.paused is None:
            return None
        from .recorder import RecorderRefused
        from .record import ResearchPaused

        try:
            return self.record.resume(reason, who=who)
        except RecorderRefused:
            pause = dict(self.record.paused or {})
            pause["message"] = ((pause.get("message") or "Research sessions are paused.") +
                                " The life cannot lift it: the owner does, at the record's writer "
                                "(python -m brain.research.recorder resume --reason TEXT, as the "
                                "owner on the life's machine).")
            raise ResearchPaused(pause) from None

    @property
    def paused(self) -> Optional[Dict[str, Any]]:
        """The welfare pause in force (no session may begin until after its next
        night), or None."""
        return self.record.paused

    @property
    def lived_night(self) -> Optional[str]:
        """The newest night (``HouseNight.night_of``: the date its window opened) whose real
        night's report arrived inside it, by the writer's clock; None if none."""
        return getattr(self.record, "lived_night", None)

    def alerts(self, count: int = 20) -> List[Dict[str, Any]]:
        """The newest welfare alerts, newest last: the monitor's, else those kept in
        ``<root>/alerts.jsonl``."""
        if self.welfare is not None:
            return self.welfare.newest(count)
        if self.remote:
            return self.record.alerts(count)
        from .welfare import read_alerts

        return read_alerts(self.root, count)

    def mark(self, label: str, note: str = "", who: str = "") -> Optional[Dict[str, Any]]:
        """A researcher's marker row."""
        return self.record.mark(label, note=note, who=who)

    def note(self, text: str, who: str = "") -> Optional[Dict[str, Any]]:
        """A note row."""
        return self.record.note(text, who=who)

    def sessions(self) -> List[Dict[str, Any]]:
        """Every session's file: read here, or asked of the writer process when it writes
        the record."""
        if self.remote:
            return self.record.sessions()
        return list_sessions(self.root)

    def head(self) -> Dict[str, Any]:
        """The record's head now: seq, hash, day, and the wall clock's time."""
        record = self.record
        with record._lock:
            return {"seq": record.seq - 1, "hash": record.prev, "day": record._day,
                    "t": time.time()}

    def unlearned_spans(self, now: Optional[float] = None) -> List[Tuple[float, float]]:
        """The times (Unix seconds) sessions that asked not to be learned from were open;
        an open one runs to ``now``."""
        now = time.time() if now is None else now
        spans = []
        for info in self.sessions():
            if info.get("learn", True) is False and info.get("started") is not None:
                end = info.get("ended")
                spans.append((float(info["started"]), float(end) if end is not None else now))
        return spans

    # ------------------------------------------------------------- nights, measures
    def night(self, phase: str, **data) -> Optional[Dict[str, Any]]:
        """A ``night`` row for one phase of its night (``report`` among them), written as
        the entity's."""
        return self.write("night", {"phase": phase, **data}, who="entity")

    def measure(self, name: str, result: Any = None, version: str = "", fork=None,
                lines: Optional[Sequence[str]] = None, **extra) -> Optional[Dict[str, Any]]:
        """A ``measure`` row: ``result`` keeps only the numbers of what was found;
        ``lines``, what it printed, go in ``text`` (they can quote people, so they are
        sealed and can be forgotten like any words)."""
        data = {"name": name, "result": numbers(result) if result is not None else {}, **extra}
        if lines is not None:
            data["text"] = "\n".join(str(line) for line in lines)
        if version:
            data["version"] = version
        if fork is not None:
            data["fork"] = fork
        return self.write("measure", data, who="entity")

    # ------------------------------------------------------------- the gate, its tools
    def watch_gate(self, gate) -> None:
        """A ``selfchange`` row for every decision the self-change gate records: its id,
        status, the files, the reason, the gate's detail and the commit. The gate itself
        is not touched (it is protected); its record keeper is observed on this one
        instance."""
        if gate is None or getattr(gate, "_research_watched", False):
            return
        save = gate._save

        def saved(change) -> None:
            save(change)
            self.write("selfchange", {"id": change.id, "status": change.status,
                                      "files": list(change.files), "reason": change.reason,
                                      "detail": change.detail, "commit": change.commit},
                       who="entity")
        gate._save = saved
        gate._research_watched = True

    def watch_toolbox(self, box) -> None:
        """``tool`` rows for what happens to its helpers by day: written (``propose``),
        approved (by its owner or, where allowed, itself), rejected, and every call."""
        if box is None or getattr(box, "_research_watched", False):
            return
        call, propose, approve = box.call, box.propose, box.approve
        self_approve, reject = box.self_approve, box.reject
        inside = threading.local()

        def called(name, /, **arguments):
            result = call(name, **arguments)
            tool = box.tools.get(name) if isinstance(name, str) else None
            self.write("tool", {"name": str(name), "event": "used", "ok": bool(result.ok),
                                "seconds": _num(result.seconds, 3),
                                "timed_out": bool(result.timed_out),
                                "error": (result.error or "")[:300],
                                "approved_by": getattr(tool, "approved_by", "")},
                       who="entity")
            return result

        def proposed(name, description, source, /, **parameters):
            tool = propose(name, description, source, **parameters)
            self.write("tool", {"name": str(name), "event": "written", "ok": True,
                                "approved_by": "", "parameters": sorted(parameters)},
                       who="entity")
            return tool

        def approved(name, *, needs_network: bool = False):
            tool = approve(name, needs_network=needs_network)
            if not getattr(inside, "self", False):
                self.write("tool", {"name": str(name), "event": "approved", "ok": True,
                                    "approved_by": tool.approved_by,
                                    "network": bool(needs_network)}, who="")
            return tool

        def self_approved(name):
            inside.self = True
            try:
                tool = self_approve(name)
            finally:
                inside.self = False
            self.write("tool", {"name": str(name), "event": "approved", "ok": True,
                                "approved_by": "self", "network": False}, who="entity")
            return tool

        def rejected(name):
            reject(name)
            self.write("tool", {"name": str(name), "event": "rejected", "ok": True,
                                "approved_by": ""}, who="")

        box.call, box.propose, box.approve = called, proposed, approved
        box.self_approve, box.reject = self_approved, rejected
        box._research_watched = True

    def tools_changed(self, before: Dict[str, Dict[str, Any]],
                      after: Dict[str, Dict[str, Any]], when: str = "night") -> int:
        """``tool`` rows for helpers written or approved between two inventories (the
        night's improve phase uses a toolbox of its own, seen only on disk)."""
        count = 0
        for name, now in sorted(after.items()):
            was = before.get(name)
            if was is not None and was == now:
                continue
            event = ("written" if was is None and not now["approved"] else
                     "approved" if now["approved"] and (was is None or not was["approved"]) else
                     "rewritten")
            self.write("tool", {"name": name, "event": event, "ok": True,
                                "approved_by": now.get("approved_by", ""), "when": when},
                       who="entity")
            count += 1
        return count

    # ------------------------------------------------------------- closing
    def flush(self) -> None:
        """Every row written so far on disk now (the record otherwise syncs every 50
        rows or 2 seconds), for a reader that needs the newest."""
        record = self.record
        with record._lock:
            if not record.closed:
                record._sync(force=True)

    def close(self) -> None:
        """Take the region hooks off and close the record when this capture opened it.
        Closing twice does nothing."""
        if self.closed:
            return
        self.closed = True
        if self.sampler is not None:
            self.sampler.remove()
        if self.owns_record:
            self.record.close()


def open_capture(root, state_hz: float = STATE_HZ, log: Callable[[str], None] = print,
                 token: bool = True, welfare: bool = False, socket=None,
                 night: Optional[str] = None) -> Capture:
    """Open the record at ``root`` for writing (``RecordLocked`` if another process
    writes it) and, for a life, make its API token if there is none yet. ``welfare``:
    attach the welfare rules to it (``brain/research/welfare.py``; ``<root>/welfare.toml``
    or the defaults), as a life does.

    ``socket``: the record's writer process (``recorder.py``) writes it instead; ``root``
    is then this process's own research folder (the token's). Its errors
    (``recorder.RECORDER_ERRORS``) say why it did not answer or refused. A writer that
    watches no welfare rules is refused when ``welfare`` is asked (``ValueError``).

    ``night``: the life's night window (``--window``), which a record written here judges
    a night's report by (``record.HouseNight``); the writer process keeps its own."""
    if socket:
        from .record import private_folder
        from .recorder import RemoteRecord

        record = RemoteRecord(socket, root=root)
        try:
            if welfare and not record.welfare:
                raise ValueError(f"the record's writer at {socket} watches no welfare rules (it was "
                                 f"started with --no-welfare): a life's welfare is watched")
            if token:
                private_folder(root)
                research_token(root)
            return Capture(record, state_hz=state_hz, log=log)
        except BaseException:
            record.close()
            raise
    from .record import HouseNight

    record = ResearchRecord(root, night=HouseNight.configured(night))
    try:
        if token:
            research_token(root)
        capture = Capture(record, state_hz=state_hz, log=log)
        if welfare:
            capture.watch_welfare(log=log)
    except BaseException:
        record.close()
        raise
    return capture


def spans_contain(spans: Iterable[Tuple[float, float]], t: float) -> bool:
    """Whether Unix time ``t`` lies in any of ``spans`` (ends included)."""
    return any(start <= t <= end for start, end in spans)
