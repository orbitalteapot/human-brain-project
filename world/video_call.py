"""A video call through the house's tablet: the owner calls the being, and the being can ring the owner.

The tablet is a thing in the house (``kind`` "tablet", on the kitchen counter: it does not take
the television's place). Its screen shows whoever is on a call through it; its speaker gives
their voice; what the being's eyes see and what it says go back to them (``docs/calls.md``).

**The owner calls the being** from the world's call page (``/call``, ``world/static/call.html``:
the browser's camera and microphone, ``getUserMedia``), over the world's one WebSocket. Both
worlds speak it (``world/server.py``, ``world/realistic/scripts/net_server.gd``)::

    -> {"type": "call", "op": "start", "name": "Owner", "token": T, "rate": 16000}
    <- {"type": "call", "ok": true, "calling": "Owner", "item": "call:Owner", "by": "owner"}
    -> binary b"F" + a JPEG of the caller's camera | b"A" + PCM16 mono at "rate"   (live, never kept)
    <- binary b"V" + a JPEG of the being's eye view (a few a second)
    <- binary b"A" + the rate (uint32 little-endian) + PCM16 mono: the being's voice
    <- {"type": "call", "said": "..."}         the words it said near the tablet
    -> {"type": "call", "op": "stop"}          <- {"type": "call", "ok": true, "ended": {...}}

**The being rings the owner.** Nothing in it knows what the tablet is for: touching it (or
opening it) while no call is on makes it ring the people it may ring, and whether it learns that
the tablet brings the owner is its own learning. It rings the owner, and the visitors the
visitors file lists only when the owner allows it (``visitors``); never more than
``rings_per_hour`` times in any hour (``RingLimit``); a ring no one answers in ``RING_SECONDS``
is missed. Who called, when and the calls before are told only to the owner (its admin token: on
``GET /api/call`` and ``/api/state`` as ``Authorization: Bearer``) and to the one on the call; anyone
else (a guest, a listed visitor, a page without the owner's token) is told only whether it rings and
whether a call is on (``told``). The page (and the console, from ``GET /api/call``) is told::

    -> {"type": "call", "op": "listen", "name": "Owner", "token": T}
    <- {"type": "call", "ok": true, "listening": "Owner", "ring": {...} | null}
    <- {"type": "call", "ring": {"by": "<the being>", "since": <unix time>}}    it rings
    <- {"type": "call", "ring": null, "why": "missed" | "declined" | "answered"}
    -> {"type": "call", "op": "answer", "name", "token", "rate"}   (then as a call the owner began)
    -> {"type": "call", "op": "decline", "name", "token"}

**Who may call or be rung** (``admit``): the owner (the admin token, under any name) and a
visitor the visitors file lists, with their own join token; never a guest, never without a
token (as a shared screen's, ``world/screen_share.py``). One call at a time.

**The caller's words** reach the being as anyone's voice in earshot does: their voice is cut into
utterances (``Utterances``: a pause ends one), and each goes to the speech recogniser
(``recogniser``: the reference world's ``--asr``, as the Godot world's visitors' voices go to its
own), whose words are said from the tablet, unnamed, as speech with how sure the recogniser was
(``Heard.source`` "speech", ``confidence``), heard by the beings in earshot alone. Without a
recogniser the voice is sound only. **The being hangs up** by touching (or opening) the tablet
while a call is on: it is told only that it touched the tablet, and the call ends (``why``
"hung_up").

**What is kept: nothing of it.** The caller's newest picture is held in memory while the call
is on (and the eye-sized copy made of it for the being), and let go when the next comes and when
the call ends; their voice is put into the ears of the beings in earshot of the tablet (never
the household's: the people of the house do not hear a call) and not kept; an utterance waiting
for the recogniser is held in memory until its words come (or the call ends), and its words are
kept no more than any heard line is. The world's snapshots
and history say *that* a call was on, with whom, who began it and for how long. The being's day
frames during a call are archived black (``docs/data.md``), and its research record keeps who,
when, how long and who began it (``Observation.call``, a field the brain never reads).
"""

from __future__ import annotations

import io
import json
import time
import uuid
import wave
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Deque, Dict, List, Optional, Tuple

import numpy as np

from .api import TICK_SECONDS, Media
from .screen_share import BUDGET, IDLE_SECONDS, check_audio, decode_picture, eye_frame

__all__ = ["BUDGET", "IDLE_SECONDS", "PREFIX", "Call", "Calls", "Ring", "RingLimit", "Utterances", "admit",
           "bearer", "is_call", "recogniser", "state_for", "told"]

#: The item a call is on the tablet as (``Media.item``): ``call:<who>``.
PREFIX = "call:"
#: What the tablet is (``ThingSpec.kind``).
TABLET = "tablet"
#: Seconds (of real time: the owner's) a ring waits to be answered before it is missed.
RING_SECONDS = 45.0
#: Rings at most in any hour of real time, unless the owner sets another number.
RINGS_PER_HOUR = 4
#: Metres from the tablet its picture is seen from (its screen is small) and its voice heard.
CALL_RANGE = 4.0
#: How loud the caller's voice is at the tablet's speaker (a voice is 1.0).
CALL_VOLUME = 0.8
#: The ringing tone, at the tablet.
RING_LOUDNESS = 0.6
#: The being's eye view sent back to the caller: at most this many a second, this side.
EYE_FPS = 5.0
EYE_SIDE = 320
#: What the caller is sent that has not gone yet (its voice, its words), at most.
OUT_KEPT = 64
#: The caller's voice cut into utterances for the recogniser (``Utterances``; video_call.gd the same): a
#: piece this loud (its RMS, of full scale) is voice; an utterance ends after ``PAUSE_SECONDS`` of quiet, or
#: at ``UTTERANCE_SECONDS``; one with less voice than ``VOICED_SECONDS`` (a cough, a click) is not sent.
VOICE_RMS = 0.02
PAUSE_SECONDS = 0.6
UTTERANCE_SECONDS = 15.0
VOICED_SECONDS = 0.3
#: Utterances waiting for the recogniser at most (as a visitor's, net_server.gd ASR_WAITING): one more is
#: heard as sound only.
ASR_WAITING = 8
#: The longest line the recogniser's words are said as (as a visitor's recognised line).
WORDS_MAX = 300
#: The call page's headers (``world/static/call.html``; both worlds serve it): its script from
#: itself alone, its sockets to itself alone, nothing framed, the camera and the microphone for
#: this page alone, and nothing cached.
PAGE_HEADERS = {
    "Content-Security-Policy": ("default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                                "img-src 'self' data: blob:; media-src 'self' blob:; connect-src 'self'; "
                                "frame-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"),
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "camera=(self), microphone=(self), display-capture=(), geolocation=()",
    "X-Content-Type-Options": "nosniff",
    "Cache-Control": "no-store",
}


def item_of(who: str) -> str:
    """The tablet's item while a call with ``who`` is on."""
    return PREFIX + who


def is_call(item: Optional[str]) -> bool:
    """Whether a ``Media.item`` is a call on the tablet."""
    return bool(item) and str(item).startswith(PREFIX)


def admit(rules, name: str, token: Optional[str]) -> Tuple[bool, str, str]:
    """``(ok, name, why not)``: the owner (the admin token) under any name, a listed visitor with
    their own join token; never a guest, never without a token (``world.join_tokens.JoinRules``)."""
    if not str(token or "").strip():
        return False, "", "a call wants your join token (the owner's, or a visitor's own)"
    admission = rules.admit("visitor", str(name or "").strip()[:40], str(token))
    if not admission.ok or admission.guest:
        return False, "", admission.error or "a call wants your join token"
    return True, admission.name, ""


def told(snapshot: Dict[str, object]) -> Dict[str, object]:
    """What anyone but the owner and the one on the call is told of the tablet (``Calls.snapshot``):
    whether it rings and whether a call is on, true or false; never who, when, nor the calls before."""
    return {"ringing": bool(snapshot.get("ringing")), "on": bool(snapshot.get("on"))}


def state_for(state: Dict[str, object], whole: bool) -> Dict[str, object]:
    """A world snapshot as one client is sent it: ``whole`` to the owner and to the one on the call;
    anyone else is told only whether the tablet rings and a call is on (``told``: the snapshot's
    ``activities.call``), the rest as it is."""
    activities = state.get("activities") if isinstance(state, dict) else None
    if whole or not isinstance(activities, dict) or not isinstance(activities.get("call"), dict):
        return state
    return {**state, "activities": {**activities, "call": told(activities["call"])}}


def bearer(headers) -> str:
    """The token a request carries (``Authorization: Bearer <token>``), or ""."""
    value = str(headers.get("authorization") or "")
    return value[7:].strip() if value[:7].lower() == "bearer " else ""


def eye_jpeg(view: bytes, size: int, side: int = EYE_SIDE, quality: int = 70) -> bytes:
    """The being's eye view (``size`` x ``size`` RGB bytes) as a JPEG at most ``side`` a side,
    for the caller's page. It goes down the caller's socket and is kept nowhere."""
    from PIL import Image

    image = Image.frombytes("RGB", (size, size), bytes(view))
    if size > side:
        image = image.resize((side, side), Image.BILINEAR)
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=quality)
    return buffer.getvalue()


def voice_message(pcm: bytes, rate: int) -> bytes:
    """The being's voice as the caller is sent it: ``b"A"``, the rate (uint32 little-endian),
    then PCM16 mono."""
    return b"A" + int(rate).to_bytes(4, "little") + bytes(pcm)


class Utterances:
    """A caller's voice cut into utterances, as a visitor's push-to-talk cuts theirs: a piece at least
    ``VOICE_RMS`` loud begins one (quiet before it is not kept), quiet after it is kept until
    ``PAUSE_SECONDS`` of it end the utterance, and one ``UTTERANCE_SECONDS`` long is cut there."""

    def __init__(self, rate: int):
        self.rate = int(rate)
        self.pcm = bytearray()
        self.voiced = 0.0
        self.quiet = 0.0

    def take(self, pcm: bytes) -> Optional[bytes]:
        """A piece of the voice (PCM16 mono at ``rate``); the utterance it ends, or None."""
        samples = np.frombuffer(bytes(pcm[: len(pcm) // 2 * 2]), "<i2").astype(np.float32) / 32768.0
        if not len(samples):
            return None
        loud = float(np.sqrt(np.mean(samples * samples))) >= VOICE_RMS
        if not loud and not self.pcm:
            return None                                   # quiet, and nothing said yet
        self.pcm += bytes(pcm[: len(samples) * 2])
        seconds = len(samples) / self.rate
        if loud:
            self.voiced, self.quiet = self.voiced + seconds, 0.0
        else:
            self.quiet += seconds
        if self.quiet >= PAUSE_SECONDS or len(self.pcm) / 2 / self.rate >= UTTERANCE_SECONDS:
            return self.flush()
        return None

    def flush(self) -> Optional[bytes]:
        """The utterance so far, ended (None when it had too little voice to be words); the next begins."""
        done, voiced = bytes(self.pcm), self.voiced
        self.pcm, self.voiced, self.quiet = bytearray(), 0.0, 0.0
        return done if voiced >= VOICED_SECONDS else None


def _wav(pcm: bytes, rate: int) -> bytes:
    """PCM16 mono as a WAV file's bytes."""
    out = io.BytesIO()
    with wave.open(out, "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(int(rate))
        file.writeframes(pcm)
    return out.getvalue()


def recogniser(url: str, timeout: float = 30.0) -> Callable[[bytes, int], Dict[str, object]]:
    """The speech recogniser at ``url`` (``python -m world.asr_host``, or any OpenAI-compatible
    ``/audio/transcriptions``), on the home network only (``home_network.check_url`` as each utterance
    is sent, so a name not resolving yet is tried again next time; its requests through
    ``home_network.opener``: no proxy, no redirect, every connection's address checked), as the Godot
    world's ``--asr`` asks it: a function of (PCM16 mono, rate) giving ``{"text", "confidence"}``
    (``confidence`` None where it says none). It keeps nothing. ValueError for what is not an http(s)
    address."""
    from urllib.parse import urlsplit

    from .home_network import check_url, opener

    parts = urlsplit(str(url))
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(f"the speech recogniser {url!r} is not an http(s) address")
    base = str(url).rstrip("/")
    ask = opener()

    def recognise(pcm: bytes, rate: int) -> Dict[str, object]:
        """The words of one utterance, and how sure the recogniser was."""
        import urllib.request

        check_url(base, "speech recogniser")

        boundary = "----hbp" + uuid.uuid4().hex
        body = io.BytesIO()
        body.write(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="speech.wav"\r\n'
                   f"Content-Type: audio/wav\r\n\r\n".encode())
        body.write(_wav(pcm, rate))
        for name, value in (("model", "whisper-1"), ("response_format", "verbose_json")):
            body.write(f'\r\n--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}'.encode())
        body.write(f"\r\n--{boundary}--\r\n".encode())
        request = urllib.request.Request(f"{base}/audio/transcriptions", data=body.getvalue(), method="POST",
                                         headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        with ask.open(request, timeout=timeout) as answer:
            said = json.loads(answer.read(1 << 20).decode("utf-8"))
        sure = said.get("confidence") if isinstance(said, dict) else None
        return {"text": str(said.get("text") or "") if isinstance(said, dict) else "",
                "confidence": float(sure) if isinstance(sure, (int, float)) and np.isfinite(sure) else None}

    return recognise


class RingLimit:
    """At most ``per_hour`` rings in any hour of ``clock``'s time (the owner's real time)."""

    def __init__(self, per_hour: int = RINGS_PER_HOUR, clock: Callable[[], float] = time.time):
        self.per_hour, self.clock = max(0, int(per_hour)), clock
        self.rang: Deque[float] = deque()

    def _recent(self) -> Deque[float]:
        now = self.clock()
        while self.rang and now - self.rang[0] >= 3600.0:
            self.rang.popleft()
        return self.rang

    def left(self) -> int:
        """Rings it may still make this hour."""
        return max(0, self.per_hour - len(self._recent()))

    def take(self) -> bool:
        """One ring, if the hour has one left (True); otherwise nothing is taken (False)."""
        if self.left() <= 0:
            return False
        self.rang.append(self.clock())
        return True


@dataclass
class Ring:
    """The tablet ringing: which being rang, since when (unix time and the world's tick)."""

    by: str
    since: float
    tick: int

    def public(self) -> Dict[str, object]:
        """What the people it rings are told: who rang, and since when."""
        return {"by": self.by, "since": round(self.since, 3)}


@dataclass
class Call:
    """One call through the tablet: with whom, who began it (``"owner"``: they called;
    ``"being"``: it rang, and they answered), with which being, since when, and the caller's newest
    picture (in memory only, while it is on)."""

    who: str
    by: str
    being: str
    started: int                                     # the world's tick it began
    began: float = field(default_factory=time.time)  # unix time it began
    rate: int = 16000
    picture: Optional[np.ndarray] = None
    seen_at: float = field(default_factory=time.monotonic)
    frames: int = 0
    sounds: int = 0
    out: Deque[Tuple[str, object]] = field(default_factory=lambda: deque(maxlen=OUT_KEPT))
    eye_at: float = 0.0
    _eyes: Dict[int, bytes] = field(default_factory=dict)
    utterances: Optional[Utterances] = None          # their voice, cut for the recogniser

    @property
    def item(self) -> str:
        """``call:<who>``."""
        return item_of(self.who)

    def take(self, data: bytes, now: Optional[float] = None) -> None:
        """A new picture of the caller: decoded, kept in place of the last."""
        self.picture = decode_picture(data)
        self._eyes.clear()
        self.frames += 1
        self.seen_at = time.monotonic() if now is None else now

    def frame(self, size: int) -> Optional[bytes]:
        """The caller's newest picture at a watcher's eye ``size`` (letterboxed, made once)."""
        if self.picture is None or size <= 0:
            return None
        found = self._eyes.get(size)
        if found is None:
            found = self._eyes[size] = eye_frame(self.picture, size)
        return found

    def idle(self, now: Optional[float] = None) -> bool:
        """Whether no picture has come for ``IDLE_SECONDS``."""
        return (time.monotonic() if now is None else now) - self.seen_at > IDLE_SECONDS

    def drop(self) -> None:
        """Let go of the picture, its copies, what was not sent yet and the utterance being cut (the
        call has ended)."""
        self.picture = None
        self._eyes.clear()
        self.out.clear()
        self.utterances = None


class Calls:
    """The tablet's calls in the reference world (``world/activities.py`` keeps one):
    ``start``, ``answer``, ``decline``, ``frame``, ``audio`` and ``stop`` from the server;
    ``touched`` from the being's hand; ``tick`` each tick; ``media``, ``thing_state`` and ``note``
    for what is perceived and recorded. ``notices`` holds what the people it rings must be told
    (``("ring", Ring)``, ``("ring_end", why)``, ``("ended", what)``), taken by the server.
    ``recognise`` (``hear_with``) is the speech recogniser a caller's utterances go to, or None
    (their voice is then sound only)."""

    def __init__(self, world, rings_per_hour: int = RINGS_PER_HOUR, visitors: bool = False,
                 clock: Callable[[], float] = time.time):
        self.world = world
        self.limit = RingLimit(rings_per_hour, clock)
        self.visitors = bool(visitors)
        self.clock = clock
        self.call: Optional[Call] = None
        self.ring: Optional[Ring] = None
        self.notices: Deque[Tuple[str, object]] = deque(maxlen=32)
        self.history: Deque[Dict[str, object]] = deque(maxlen=200)
        self.recognise: Optional[Callable[[bytes, int], Dict[str, object]]] = None
        self._ear: Optional[ThreadPoolExecutor] = None
        self._asked: Deque[Tuple[str, float, Future]] = deque()   # (who, began, its words to come), in order

    # ------------------------------------------------------------------ the tablet --
    def tablet(self):
        """The house's tablet (the first thing of kind ``TABLET``), or None."""
        return next((t for t in self.world.things.values() if t.kind == TABLET), None)

    def where(self) -> Tuple[float, float, float]:
        """Where the tablet is (its screen and speaker); far below the house without one."""
        tablet = self.tablet()
        return self.world.thing_position(tablet) if tablet is not None else (0.0, 0.0, -100.0)

    def may_ring(self, who: str, owner: bool) -> bool:
        """Whether ``who`` is one the being's ring reaches: the owner, and a listed visitor only
        when the owner allows it (``visitors``)."""
        return bool(who) and (owner or self.visitors)

    # ------------------------------------------------------------------ the owner's side --
    def configure(self, rings_per_hour: int = RINGS_PER_HOUR, visitors: bool = False) -> None:
        """The owner's settings: rings at most this many an hour; ring listed visitors too."""
        self.limit.per_hour = max(0, int(rings_per_hour))
        self.visitors = bool(visitors)

    def _being(self, wanted: str = "") -> str:
        """The being a call is with: the one named, else the first present, else the first."""
        beings = [a for a in self.world.agents.values() if a.kind == "being"]
        named = [a for a in beings if a.name == wanted]
        chosen = (named or [a for a in beings if a.present] or beings or [None])[0]
        return chosen.name if chosen is not None else ""

    def start(self, who: str, rate: int = 16000, being: str = "", by: str = "owner") -> Dict[str, object]:
        """``who`` (admitted already: ``admit``) calls through the tablet: the call is on at once,
        with ``being`` (the being of the house when not named). Refused without a tablet, while
        another's call is on, or at a rate the sound cannot have. A ring waiting is answered by it
        (``by`` "being")."""
        if self.tablet() is None:
            return {"ok": False, "error": "there is no tablet in this house"}
        if self.call is not None and self.call.who != who:
            return {"ok": False, "error": f"{self.call.who} is on a call through the tablet"}
        try:
            check_audio(b"", rate)
        except ValueError as error:
            return {"ok": False, "error": str(error)}
        if self.call is not None:                       # the same caller again: one call
            return {"ok": True, "calling": who, "item": self.call.item, "by": self.call.by}
        if self.ring is not None:
            by, being = "being", self.ring.by
            self._ring_over("answered")
        self.call = Call(who, by, self._being(being), self.world.tick, self.clock(), rate,
                         utterances=Utterances(rate) if self.recognise is not None else None)
        self._log(who, f"call ({by})")
        return {"ok": True, "calling": who, "item": self.call.item, "by": by}

    def answer(self, who: str, rate: int = 16000) -> Dict[str, object]:
        """``who`` (admitted, and one the ring reaches) answers the tablet's ring."""
        if self.ring is None:
            return {"ok": False, "error": "the tablet is not ringing"}
        return self.start(who, rate)

    def decline(self, who: str) -> Dict[str, object]:
        """``who`` (admitted, and one the ring reaches) declines the tablet's ring."""
        if self.ring is None:
            return {"ok": False, "error": "the tablet is not ringing"}
        self._log(who, "declined")
        self._ring_over("declined")
        return {"ok": True, "declined": True}

    def frame(self, who: str, data: bytes) -> Optional[str]:
        """A new picture of ``who``'s camera (``Call.take``); why it was refused, or None."""
        if self.call is None or self.call.who != who:
            return "you are not on a call (start first)"
        try:
            self.call.take(data)
        except ValueError as error:
            return str(error)
        return None

    def hear_with(self, recognise: Optional[Callable[[bytes, int], Dict[str, object]]]) -> None:
        """The speech recogniser a caller's utterances go to (``recogniser``; None: sound only). Its
        answers are waited for on a thread of their own: the world never waits for them."""
        self.recognise = recognise
        if recognise is not None and self._ear is None:
            self._ear = ThreadPoolExecutor(max_workers=1, thread_name_prefix="call-ear")

    def audio(self, who: str, pcm: bytes) -> Optional[str]:
        """A piece of ``who``'s voice: heard from the tablet by the beings in earshot (``World.audio``:
        as loud as it is where each one is, from where), never by the people of the house; a
        sleeper only when it is loud enough to wake it; and cut into utterances for the recogniser
        (``Utterances``, ``_ask``), whose words are said from the tablet. Not kept. Why it was
        refused, or None."""
        from .world import AUDIO_KEEP, SOUND_LOUDNESS, WAKE_LOUDNESS, _r

        call = self.call
        if call is None or call.who != who:
            return "you are not on a call (start first)"
        try:
            pcm = check_audio(pcm, call.rate)
        except ValueError as error:
            return str(error)
        if not pcm:
            return None
        world = self.world
        x, y, _ = self.where()
        call.sounds += 1
        for listener in world.agents.values():
            if not listener.present or listener.kind != "being":
                continue                                  # the household cannot listen in
            level = world.loudness(x, y, listener.x, listener.y, CALL_VOLUME)
            if level < SOUND_LOUDNESS or (listener.asleep and level < WAKE_LOUDNESS):
                continue
            distance = float(np.hypot(x - listener.x, y - listener.y))
            bearing = world._bearing(listener, x, y) if distance > 1e-6 else 0.0
            heard = world.audio.setdefault(listener.name, [])
            heard.append(({"speaker": "", "rate": call.rate, "loudness": _r(level), "bearing": _r(bearing),
                           "distance": _r(distance), "voice": True}, pcm))
            del heard[:-AUDIO_KEEP]
        if call.utterances is not None:
            utterance = call.utterances.take(pcm)
            if utterance:
                self._ask(call, utterance)
        return None

    def _ask(self, call: Call, utterance: bytes) -> None:
        """One of ``call``'s utterances to the recogniser, behind those still waiting; past
        ``ASR_WAITING`` of them it is heard as sound only."""
        if self.recognise is None or self._ear is None or len(self._asked) >= ASR_WAITING:
            return
        self._asked.append((call.who, call.began, self._ear.submit(self.recognise, utterance, call.rate)))

    def _answers(self) -> None:
        """The recogniser's words that have come, in the order they were said: said from the tablet
        while the call they were said in is still on (``_words``); a failed answer, or one for a
        call that ended, is let go."""
        while self._asked and self._asked[0][2].done():
            who, began, answer = self._asked.popleft()
            call = self.call
            failed = "cancelled" if answer.cancelled() else (type(answer.exception()).__name__
                                                              if answer.exception() is not None else "")
            if failed:
                print(f"ASR: the speech recogniser did not answer ({failed}): {who}'s utterance was heard as "
                      "sound only", flush=True)
                continue
            if call is None or (call.who, call.began) != (who, began):
                continue
            said = answer.result() or {}
            self._words(str(said.get("text") or ""), said.get("confidence"))

    def _words(self, text: str, confidence) -> None:
        """The caller's recognised words, said from the tablet at a call's loudness: heard as any voice
        in earshot is (``World._deliver``), unnamed, as speech with how sure the recogniser was, by the
        beings alone (the people of the house never hear a call)."""
        from .world import Speech

        text = " ".join(text.split())[:WORDS_MAX]
        if not text:
            return
        sure = float(confidence) if isinstance(confidence, (int, float)) and np.isfinite(confidence) else None
        x, y, z = self.where()
        self.world._speech.append(Speech("", text, x, y, z, CALL_VOLUME, source="speech",
                                         confidence=None if sure is None else round(min(max(sure, 0.0), 1.0), 3),
                                         beings_only=True))

    def stop(self, who: str, why: str = "stopped") -> Optional[Dict[str, object]]:
        """``who``'s call ends (``why``: stopped, left, idle, hung_up: the being touched the tablet): the
        picture and any utterance waiting let go. What it was (who,
        who began it, when, for how many seconds, how many pictures), or None when none was on."""
        call = self.call
        if call is None or call.who != who:
            return None
        self.call = None
        seconds = self._seconds(call)
        call.drop()
        ended = {"with": call.who, "by": call.by, "began": round(call.began, 3), "seconds": seconds,
                 "frames": call.frames, "why": why}
        self.history.append(ended)
        self.notices.append(("ended", ended))
        self._log(who, f"call ended ({why}, {seconds:g} s)")
        return ended

    # ------------------------------------------------------------------ the being's side --
    def touched(self, agent) -> None:
        """``touch`` (or ``open``) on the tablet: the being is told only that it touched the tablet.
        While a call is on, a being's touch ends it (``why`` "hung_up"); while no call is on and it is
        not ringing, it rings, if the hour has a ring left."""
        world = self.world
        world._event(agent, "you touched the tablet")
        if agent.kind == "being" and self.call is not None:
            self.stop(self.call.who, "hung_up")              # it hangs up: as data, no words
            return
        if agent.kind != "being" or self.call is not None or self.ring is not None:
            return
        if not self.limit.take():
            return                                         # too many this hour: nothing happens
        self.ring = Ring(agent.name, self.clock(), world.tick)
        self.notices.append(("ring", self.ring))
        self._log(agent.name, "ring")

    def _ring_over(self, why: str) -> None:
        if self.ring is not None:
            self.history.append({"with": "", "by": "being", "began": round(self.ring.since, 3), "seconds": 0.0,
                                 "rang": self.ring.by, "why": why})
        self.ring = None
        self.notices.append(("ring_end", why))

    def tick(self) -> None:
        """One tick: a ring not answered in ``RING_SECONDS`` is missed, and rings meanwhile (its
        tone, at the tablet); the recogniser's words that have come are said (``_answers``); a call
        whose picture has not come for ``IDLE_SECONDS`` ends."""
        self._answers()
        if self.ring is not None:
            if self.clock() - self.ring.since > RING_SECONDS:
                self._log(self.ring.by, "missed")
                self._ring_over("missed")
            else:
                from .activities import _noise

                x, y, _ = self.where()
                tablet = self.tablet()
                self.world._noises.append(_noise("ring", x, y, RING_LOUDNESS, tablet.id if tablet else ""))
        if self.call is not None and self.call.idle():
            self.stop(self.call.who, "idle")

    def _seconds(self, call: Call) -> float:
        return round((self.world.tick - call.started) * TICK_SECONDS, 3)

    def media(self, agent, seen) -> Optional[Media]:
        """What a being takes in of a call while the tablet is in view and within ``CALL_RANGE``:
        ``Media(source="call", item="call:<who>", title=<who>)``, ``position`` the seconds since it
        began, ``duration`` 0 (live), and the caller's newest picture as the frame."""
        call = self.call
        tablet = self.tablet()
        if call is None or tablet is None or agent.kind != "being":
            return None
        entry = next((s for s in seen if s.id == tablet.id and not s.reflection), None)
        if entry is None or entry.distance > CALL_RANGE:
            return None
        size = self.world.activities.frame_size_of(agent)
        frame = call.frame(size) if size > 0 else None
        return Media("call", call.who, call.item, self._seconds(call), 0.0, "", True, frame,
                     size if frame is not None else 0, [])

    def thing_state(self, thing) -> Dict[str, object]:
        """The tablet's ``Seen.state``: lit while it rings or a call is on, ``ringing``, ``call``."""
        if thing.kind != TABLET:
            return {}
        return {"lit": self.call is not None or self.ring is not None, "ringing": self.ring is not None,
                "call": self.call is not None}

    def note(self, agent) -> Dict[str, object]:
        """``Observation.call`` for ``agent``: the call it is on, or the ring it began, as the
        research record keeps it (with whom, who began it, when, how long; never what was seen or
        said). Empty for anyone else. The brain never reads it."""
        call = self.call
        if call is not None and agent.kind == "being" and call.being == agent.name:
            return {"state": "on", "with": call.who, "by": call.by, "began": round(call.began, 3),
                    "seconds": self._seconds(call)}
        ring = self.ring
        if ring is not None and ring.by == agent.name:
            return {"state": "ringing", "with": "", "by": "being", "began": round(ring.since, 3),
                    "seconds": round((self.world.tick - ring.tick) * TICK_SECONDS, 3)}
        return {}

    def heard_from(self, speaker, text: str, loudness: float) -> None:
        """The being on the call said ``text``: its words go to the caller when they are loud
        enough at the tablet (``WORDS_LOUDNESS``)."""
        from .world import WORDS_LOUDNESS

        call = self.call
        if call is None or speaker.name != call.being:
            return
        x, y, _ = self.where()
        if self.world.loudness(speaker.x, speaker.y, x, y, loudness) >= WORDS_LOUDNESS:
            call.out.append(("said", text))

    def voice_from(self, speaker, pcm: bytes, rate: int, loudness: float) -> None:
        """The being on the call's voice, once made: to the caller as loud as it is at the tablet
        (``SOUND_LOUDNESS`` at least), at most as loud as it was said."""
        from .world import SOUND_LOUDNESS

        call = self.call
        if call is None or speaker is None or speaker.name != call.being:
            return
        x, y, _ = self.where()
        level = self.world.loudness(speaker.x, speaker.y, x, y, loudness)
        if level < SOUND_LOUDNESS:
            return
        samples = np.frombuffer(bytes(pcm[: len(pcm) // 2 * 2]), "<i2").astype(np.float32) * min(1.0, level)
        call.out.append(("voice", (np.clip(samples, -32768, 32767).astype("<i2").tobytes(), int(rate))))

    def eye_due(self, now: Optional[float] = None) -> bool:
        """Whether the caller is due a new picture of the being's eyes (``EYE_FPS``); marks it sent."""
        call = self.call
        now = time.monotonic() if now is None else now
        if call is None or now - call.eye_at < 1.0 / EYE_FPS:
            return False
        call.eye_at = now
        return True

    # ------------------------------------------------------------------ the record --
    def _log(self, who: str, what: str) -> None:
        log = getattr(self.world.activities, "_log", None)
        if log is not None:
            log(who, what, item_of(self.call.who) if self.call is not None else "", "tablet")

    def snapshot(self) -> Dict[str, object]:
        """For the snapshots, ``/api/call`` and the console: the ring (who rang, since when), the
        call on (with whom, who began it, when, how long), the rings left this hour, and the last
        calls. Never a picture or a sound."""
        call = self.call
        return {"ringing": self.ring.public() if self.ring is not None else None,
                "on": ({"with": call.who, "by": call.by, "began": round(call.began, 3),
                        "seconds": self._seconds(call)} if call is not None else None),
                "rings_left": self.limit.left(), "visitors": self.visitors,
                "last": list(self.history)[-5:]}

    def take_notices(self) -> List[Tuple[str, object]]:
        """What happened that the people rung must be told (taken: told once)."""
        out = list(self.notices)
        self.notices.clear()
        return out
