"""Its computer at a real desk: what its look-ups bring back, on a screen it reads.

In the worlds (``world/activities.py``, ``docs/computer.md``) the being sits at the study
desk and opens its computer; the pages its look-ups bring back through the house's web
gateway come with its next action (``Action.page``) and go on the screen, and its
observation carries the screen (``Media(source="computer")``), a screenful at a time,
turning at reading pace. A robot at a real desk does the same through the bridge, and
``DeskComputer`` is that screen. Its look-ups stay the life's, through the same gateway:
the bridge never reaches the internet, it shows what the life gives it.

The robot's hands do not work the computer. Opening it, closing it and touching its keys
move nothing, so the safety layer has nothing to check: the bridge switches the screen on
for a body that sits with the computer within ``DESK_RANGE``, puts on it what the life
sends, and gives the being the text, as the worlds give it a book's page (the camera
sees the screen; nothing reads the words off it). Standing up, falling asleep, moving
away from it or leaving closes it, as in the worlds, and the being is told so in the
worlds' words.

``screen``: the real screen at the desk, when there is one (``[computer] screen =
"package.module:Class"`` in the driver configuration, ``docs/robot.md``): anything with
``show(state)``, called with what the screen shows whenever that changes (``{"on",
"title", "url", "text", "screen", "screens"}``), so the people in the house see what it
reads. A screen that fails is logged and the being reads on. Without one, only the being
reads it.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..activities import (MIN_PAGE_SECONDS, PAGE_LIMITS, SCREEN_WAITING, WORDS_PER_MINUTE, Computer,
                          screens_of)
from ..api import TICK_SECONDS, Media

#: How near the computer must stand to a body sitting at it (metres, along the floor): a
#: desk's depth, the screen at its back and the keys within reach.
DESK_RANGE = 1.2
#: The verbs that work it (``world/activities.py``: ``open`` or ``touch`` switch it on).
VERBS = ("open", "close", "touch")


class DeskComputer:
    """The screen of the computer at its desk, for a robot body (see the module's
    docstring). ``screen``: the real one, if any; ``log``: where a failing screen is said."""

    def __init__(self, screen: Any = None, log: Callable[[str], None] = print):
        self.machine = Computer("computer")      # on, the page, its screens (world/activities.py)
        self.screen = screen
        self.log = log
        self.target: Optional[str] = None                     # the being's id for it
        self.where: Optional[Tuple[float, float]] = None      # where it stood when opened (map)

    @property
    def on(self) -> bool:
        """Whether the computer's screen is on."""
        return self.machine.on

    # ------------------------------------------------------------------ the being
    def use(self, verb: str, target, posture: str, pose: Tuple[float, float]) -> str:
        """``open``, ``close`` or ``touch`` on its computer (``target``, a tracked thing of
        kind ``computer``), sitting or not, from ``pose`` (x, y): what it is told."""
        c = self.machine
        if verb == "close":
            if not c.on:
                return "the computer is already closed"
            self._close()
            return "you closed the computer"
        if c.on:
            return "you touched the computer's keys" if verb == "touch" else "the computer is already open"
        if posture != "sitting":
            return "sit at the desk to use the computer"
        where = _floor(getattr(target, "position", None))
        if where is None or math.dist(where, pose) > DESK_RANGE:
            return "it is too far to reach"
        c.on, c.user = True, "self"
        c.title, c.url, c.screens, c.screen, c.seconds, c.digest, c.shown = "", "", [], 1, 0.0, "", 0
        self.target, self.where = getattr(target, "id", None), where
        self._tell()
        return "you opened the computer: its screen lit up"

    def show(self, page: Any) -> Optional[str]:
        """``Action.page``: put a page its look-up brought back on the screen. What it is
        told, or None when it is the same page again (it stays where it is). Anything but
        an open computer, or a page that is not ``{"title", "text", "url"}`` text, is
        refused in the worlds' words."""
        if not isinstance(page, dict):
            return "your computer cannot show that"
        values: Dict[str, str] = {}
        for key, limit in PAGE_LIMITS.items():
            value = page.get(key, "")
            value = "" if value is None else value
            if not isinstance(value, str):
                return "your computer cannot show that"
            values[key] = value[:limit]
        c = self.machine
        if not c.on:
            return "your computer is not open: sit at the desk and open it first"
        digest = hashlib.sha256(json.dumps(values, sort_keys=True).encode("utf-8")).hexdigest()
        if digest == c.digest:
            return None
        c.title, c.url = " ".join(values["title"].split()), values["url"].strip()
        c.screens, c.screen, c.seconds, c.digest = screens_of(values["text"]), 1, 0.0, digest
        c.shown += 1
        self._tell()
        return f"your computer shows {c.title or c.url or 'a page'}"

    # ------------------------------------------------------------------ each tick
    def live(self, posture: str, asleep: bool, pose: Tuple[float, float],
             seconds: float = TICK_SECONDS) -> List[str]:
        """A tick of its computer: it closes when the body stands up, falls asleep or moves
        away from it; its pages turn at reading pace and stay on the last."""
        c = self.machine
        if not c.on:
            return []
        if asleep or posture != "sitting" or self.where is None or math.dist(self.where, pose) > DESK_RANGE:
            self._close()
            return ["the computer closed: you left the desk"]
        if c.screens and c.screen < len(c.screens):
            c.seconds += seconds
            words = len(c.screens[c.screen - 1].split())
            if c.seconds >= max(MIN_PAGE_SECONDS, words / WORDS_PER_MINUTE * 60.0):
                c.screen += 1
                c.seconds = 0.0
                self._tell()
        return []

    def media(self) -> List[Media]:
        """What its observation carries while the computer is open: the screen."""
        c = self.machine
        if not c.on:
            return []
        if c.screens and (c.title or c.url):
            return [Media("computer", c.title, c.url, float(c.screen), float(len(c.screens)),
                          c.screens[c.screen - 1], True, url=c.url)]
        return [Media("computer", "", "", 0.0, 0.0, SCREEN_WAITING, True)]

    def close(self) -> None:
        """The body leaves: its computer closes with it."""
        if self.machine.on:
            self._close()

    # ------------------------------------------------------------------ the screen
    def _close(self) -> None:
        c = self.machine
        c.on, c.user = False, ""
        c.title, c.url, c.screens, c.screen, c.seconds, c.digest = "", "", [], 1, 0.0, ""
        self.target, self.where = None, None
        self._tell()

    def _tell(self) -> None:
        if self.screen is None:
            return
        try:
            self.screen.show(self.machine.state())
        except Exception as error:  # noqa: BLE001 — a screen that fails does not stop it reading
            self.log(f"[robot] the computer's screen failed: {type(error).__name__}: {error}")


def _floor(position) -> Optional[Tuple[float, float]]:
    if position is None or len(position) < 2:
        return None
    return float(position[0]), float(position[1])
