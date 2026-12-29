"""A screen shared to the house's television, live: the owner's (or a visitor's) own screen.

YouTube and other services the house may not fetch from (their terms forbid downloading, and
automated access) are watched *together*: the owner plays what they like in their own
browser, on their own PC, and shares that screen or tab to the television, as one would cast
it to a television at home. The being watches what the owner watches, from the sofa. Nothing
here, nor anywhere in the house, reaches the service: the house is given the shared picture
and sound only, live, as they happen (``docs/films.md``, "Watching together").

**How it arrives** (both worlds speak it on their one WebSocket, ``world/server.py`` and
``world/realistic/scripts/net_server.gd``)::

    -> {"type": "share", "op": "start", "name": "Owner", "token": T, "rate": 16000}
    <- {"type": "share", "ok": true, "sharing": "Owner", "item": "shared:Owner"}
    -> binary: b"F" + a JPEG (or PNG) of the screen, at most MAX_SIDE a side, MAX_FRAME bytes
    -> binary: b"A" + PCM16 little-endian mono at "rate" (8-48 kHz), at most a second a piece
    -> {"type": "share", "op": "stop"}       (or the connection closes, or no picture comes
    <- {"type": "share", "ok": true, "ended": {"by", "seconds", "frames"}}   for IDLE_SECONDS)

**Who may share** (``admit``): the owner (the admin token, under any name) and a visitor the
visitors file lists, with their own join token; never a guest, never without a token. One share
at a time: another's is refused while one is on.

**What is kept: nothing of it.** The newest picture is held in memory while the share is on
(and the eye-sized copies made of it for those watching), and dropped when the next one comes
and when the share ends; the sound is passed to the ears in earshot and not kept. The world's
snapshots and history say *that* a screen was shared, by whom and for how long, never what was
on it. The being keeps what it keeps of anything it watches: what it perceived, as its own
memory (``brain/embodiment/activities.py``); the frames its eyes took in while a shared screen
was in front of them are never put in the day-frames archive (``docs/data.md``).
"""

from __future__ import annotations

import io
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional, Tuple

import numpy as np

from .library import frame_shape, letterbox

#: The item a shared screen is on the television as: ``shared:<who>`` (``Media.item``).
PREFIX = "shared:"
#: The largest picture taken, pixels a side, and its largest file: a screen sent at 640 x 360
#: as a JPEG is 30-80 KB; anything bigger is refused, not decoded.
MAX_SIDE = 1920
MAX_FRAME = 240 * 1024
#: The picture kept for the eyes and the television is at most this wide or high (the eyes take
#: at most 448 px; the television's picture is 320 px wide).
KEEP_SIDE = 640
#: The sound: its rates, and the longest piece taken at once (seconds).
RATES = (8000, 48000)
MAX_AUDIO_SECONDS = 1.0
#: A share whose picture has not come for this long (seconds of real time) has ended: the tab
#: was closed, the computer slept.
IDLE_SECONDS = 15.0
#: Bytes a second a share may send (pictures and sound), and at once.
BUDGET = (2.0 * 1024 * 1024, 4.0 * 1024 * 1024)
#: YouTube's privacy-enhanced embed: the one page the share page may frame (its official player,
#: played in the owner's own browser; the house never fetches anything from it).
EMBED = "https://www.youtube-nocookie.com"
#: The share page's headers (``world/static/share.html``; both worlds serve it): its script from
#: itself alone, its sockets to itself alone, YouTube's embed the one frame, the referrer the embed
#: needs (the page's origin, nothing of its path), the screen capture for this page alone, and
#: nothing cached.
PAGE_HEADERS = {
    "Content-Security-Policy": ("default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                                "img-src 'self' data:; media-src 'self' blob:; connect-src 'self'; "
                                f"frame-src {EMBED}; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"),
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Permissions-Policy": "display-capture=(self), camera=(), microphone=(), geolocation=()",
    "X-Content-Type-Options": "nosniff",
    "Cache-Control": "no-store",
}


def item_of(who: str) -> str:
    """The television's item while ``who`` shares a screen."""
    return PREFIX + who


def title_of(who: str) -> str:
    """What the television says while ``who`` shares a screen (the title a watcher is given)."""
    return f"Shared screen: {who}"


def is_shared(item: Optional[str]) -> bool:
    """Whether a ``Media.item`` (or a player's) is a shared screen, not a film."""
    return bool(item) and str(item).startswith(PREFIX)


def decode_picture(data: bytes, keep: int = KEEP_SIDE) -> np.ndarray:
    """A shared screen's picture (JPEG or PNG bytes) as ``[h, w, 3]`` uint8, at most ``keep``
    a side. ValueError for anything else, too big a file or too large a picture (its size is
    read from its header before anything is decoded)."""
    from PIL import Image

    if not data or len(data) > MAX_FRAME:
        raise ValueError(f"a shared picture is at most {MAX_FRAME // 1024} KB")
    try:
        image = Image.open(io.BytesIO(bytes(data)))
        if image.format not in ("JPEG", "PNG"):
            raise ValueError("a shared picture is a JPEG or a PNG")
        width, height = image.size
        if not (0 < width <= MAX_SIDE and 0 < height <= MAX_SIDE):
            raise ValueError(f"a shared picture is at most {MAX_SIDE} pixels a side")
        image = image.convert("RGB")
        if max(width, height) > keep:
            image.thumbnail((keep, keep))
        return np.ascontiguousarray(np.asarray(image, dtype=np.uint8))
    except ValueError:
        raise
    except Exception as error:                       # a broken file: refused, never half-read
        raise ValueError(f"not a picture: {type(error).__name__}") from None


def eye_frame(picture: np.ndarray, size: int) -> bytes:
    """The picture as a watcher of ``size`` pixels takes it in: the whole picture, its long side
    ``size``, letterboxed in the square its eyes take (``library.EYES_FIT``), as RGB bytes."""
    from PIL import Image

    height, width = picture.shape[:2]
    scaled = frame_shape(width, height, size, "letterbox")
    image = np.asarray(Image.fromarray(picture).resize(scaled, Image.BILINEAR), dtype=np.uint8)
    return letterbox(image, size).tobytes()


def check_audio(pcm: bytes, rate: int) -> bytes:
    """A piece of shared sound as it is taken: PCM16 mono at a rate in ``RATES``, at most
    ``MAX_AUDIO_SECONDS``, an even number of bytes. ValueError otherwise."""
    if not isinstance(rate, int) or isinstance(rate, bool) or not RATES[0] <= rate <= RATES[1]:
        raise ValueError(f"the shared sound's rate is {RATES[0]}-{RATES[1]} Hz")
    if len(pcm) > int(rate * MAX_AUDIO_SECONDS) * 2:
        raise ValueError(f"a piece of shared sound is at most {MAX_AUDIO_SECONDS:g} s")
    return bytes(pcm[: len(pcm) // 2 * 2])


@dataclass
class Share:
    """One screen being shared: who shares it, on which screen, since which tick, the newest
    picture (in memory only, while it is on) and how much came."""

    who: str
    screen: str
    started: int                                     # the world's tick it began
    rate: int = 16000
    picture: Optional[np.ndarray] = None
    seen_at: float = field(default_factory=time.monotonic)   # when the last picture (or the start) came
    frames: int = 0
    sounds: int = 0
    _eyes: Dict[int, bytes] = field(default_factory=dict)

    @property
    def item(self) -> str:
        """``shared:<who>``."""
        return item_of(self.who)

    @property
    def title(self) -> str:
        """``Shared screen: <who>``."""
        return title_of(self.who)

    def take(self, data: bytes, now: Optional[float] = None) -> None:
        """A new picture: decoded, kept in place of the last; the eyes' copies of the last let go."""
        self.picture = decode_picture(data)
        self._eyes.clear()
        self.frames += 1
        self.seen_at = time.monotonic() if now is None else now

    def frame(self, size: int) -> Optional[bytes]:
        """The newest picture at a watcher's eye ``size`` (made once a picture and size)."""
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
        """Let go of the picture and its copies (the share has ended)."""
        self.picture = None
        self._eyes.clear()


def admit(rules, name: str, token: Optional[str]) -> Tuple[bool, str, str]:
    """``(ok, name to share as, why not)``: the owner (the admin token) under any name, a listed
    visitor with their own join token; never a guest, never without a token
    (``world.join_tokens.JoinRules``)."""
    if not str(token or "").strip():
        return False, "", "sharing a screen wants your join token (the owner's, or a visitor's own)"
    admission = rules.admit("visitor", str(name or "").strip()[:40], str(token))
    if not admission.ok or admission.guest:
        return False, "", admission.error or "sharing a screen wants your join token"
    return True, admission.name, ""


class Budget:
    """Bytes a second a sharer may send (``BUDGET``)."""

    def __init__(self, rate: float = BUDGET[0], burst: float = BUDGET[1], clock: Callable[[], float] = time.monotonic):
        self.rate, self.burst, self.clock = float(rate), float(burst), clock
        self.left, self.at = float(burst), clock()

    def spend(self, size: int) -> bool:
        """Take ``size`` bytes; False (nothing taken) when the budget has not that much left."""
        now = self.clock()
        self.left = min(self.burst, self.left + (now - self.at) * self.rate)
        self.at = now
        if self.left < size:
            return False
        self.left -= size
        return True
