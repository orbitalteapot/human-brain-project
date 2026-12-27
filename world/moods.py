"""How the people of the house feel: a mood each, known to the world, shown and never told.

The being learns to read how someone feels (``brain/selfhood/empathy.py``) the way a
child does: from what it perceives of them — their face, their voice, their words,
what they do — and it learns that here, in the simulation, where how each person
feels is known. This module is that knowledge: one ``Mood`` per simulated person,
moved by what happens to them, and shown the way people show it.

**What moves a mood** (all of it the world's own truth, none of it given to the being):

* it drifts back to the person's own resting mood (their temperament, ``set_point``)
  over about ten minutes;
* now and then something happens in their day that the being cannot see (good or bad
  news): a pulse of ±0.25–0.45, about once in fifteen minutes;
* being answered when they speak to the being lifts it a little, being ignored lowers
  it a little; being helped with something they asked for lifts it (``helped``); a
  request that nobody took up lowers it (``let_down``); being bumped into hurts
  (``hurt``); a thing they wanted given to them pleases them;
* their own needs (hungry, tired) pull it down.

**How it is shown** — what a body in the room can perceive, with real-world noise:

* the face (``expression``): ``smiling`` / ``neutral`` / ``frowning`` / ``crying``,
  read from valence (and arousal, for crying); about one look in six shows nothing
  (``neutral``) whatever the mood — people hide it, faces are ambiguous;
* sounds now and then (``sound``): a laugh when happy, a sigh when low, a sob when
  very low;
* words (``line``): what they say is coloured by how they feel ("what a lovely day" /
  "ugh, I'm worn out"), and a mood shows in words only sometimes.

A real robot reads a face with a camera's expression model and hears a sigh with a
microphone; the brain only ever receives these as cues on a person's token
(``Seen.state["expression"]``, ``Sound`` kinds, the words heard). The valence itself is
read by training alone (``moods()`` on a world), never perceived.

No external services: the standard library.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Optional

EXPRESSIONS = ("smiling", "neutral", "frowning", "crying")
#: Seconds over which a mood returns halfway to its resting value.
SETTLE_SECONDS = 420.0
#: Seconds between unseen good or bad things in their day, on average.
NEWS_SECONDS = 900.0
#: The share of looks that show nothing whatever the mood.
POKER_FACE = 1.0 / 6.0

GOOD_LINES = ("what a lovely day", "I feel great today", "ha, that's funny",
              "I'm in such a good mood", "this is nice")
LOW_LINES = ("ugh, what a day", "I'm worn out", "I feel awful",
             "I'm so tired of this", "leave me be for a bit")
VERY_LOW_LINES = ("I can't do this anymore", "everything is going wrong",
                  "I just want to cry")


@dataclass
class Mood:
    """One person's mood: valence (-1 miserable .. 1 delighted) and arousal (0 .. 1)."""

    set_point: float = 0.2
    valence: float = 0.2
    arousal: float = 0.3
    seed: int = 0
    rng: random.Random = field(default=None, repr=False)   # type: ignore[assignment]
    #: Seconds between unseen good or bad things in their day, on average (``NEWS_SECONDS``;
    #: a moodier person's day has more of them).
    news_seconds: float = NEWS_SECONDS
    #: Seconds within which being answered again lifts them no further (0: every answer lifts):
    #: a lift habituates (Frederick & Loewenstein 1999), so a chatty afternoon is not bliss.
    answer_spacing: float = 0.0
    #: Their own clock, the seconds their mood has lived (``step``), and when an answer last lifted it.
    clock: float = 0.0
    lifted_at: float = -1e9
    #: Seconds over which their mood returns halfway to its resting value (``SETTLE_SECONDS``;
    #: a person who gets over things quickly has fewer).
    settle_seconds: float = SETTLE_SECONDS

    def __post_init__(self) -> None:
        if self.rng is None:
            self.rng = random.Random(self.seed)

    @classmethod
    def of(cls, seed: int, set_point: Optional[float] = None,
           news_seconds: float = NEWS_SECONDS, answer_spacing: float = 0.0,
           settle_seconds: float = SETTLE_SECONDS) -> "Mood":
        """A person's mood on its own random stream, from ``seed``: their resting mood is
        ``set_point`` when given, else drawn between -0.05 and 0.4 (most people a little
        content), and the mood starts there; ``news_seconds``: how often something unseen
        happens in their day; ``answer_spacing``: how long being answered takes to lift them
        again; ``settle_seconds``: how fast they come back to their resting mood."""
        rng = random.Random(seed)
        point = rng.uniform(-0.05, 0.4) if set_point is None else float(set_point)
        return cls(set_point=point, valence=point, arousal=0.3, seed=seed, rng=rng,
                   news_seconds=float(news_seconds), answer_spacing=float(answer_spacing),
                   settle_seconds=float(settle_seconds))

    # ---------------------------------------------------------------- moving
    def feel(self, change: float, arousal: float = 0.1) -> None:
        """Something happened to them: valence moves by ``change`` (bounded), arousal rises."""
        self.valence = max(-1.0, min(1.0, self.valence + float(change)))
        self.arousal = max(0.0, min(1.0, self.arousal + abs(float(arousal))))

    def step(self, seconds: float, hunger: float = 0.0, fatigue: float = 0.0) -> None:
        """Time passes: back toward their resting mood, pulled down by their needs, and
        now and then something unseen happens."""
        self.clock += float(seconds)
        settle = 1.0 - math.exp(-seconds * math.log(2.0) / self.settle_seconds)
        target = self.set_point - 0.4 * max(hunger, 0.0) - 0.3 * max(fatigue, 0.0)
        self.valence += (target - self.valence) * settle
        self.arousal += (0.3 - self.arousal) * settle
        if self.rng.random() < seconds / self.news_seconds:
            self.feel(self.rng.choice((-1.0, 1.0)) * self.rng.uniform(0.25, 0.45), 0.3)

    # The things the world knows happened to them.
    def answered(self) -> None:
        """They spoke to the being and it answered: a small lift (none again within
        ``answer_spacing`` seconds of the last)."""
        if self.clock - self.lifted_at < self.answer_spacing:
            return
        self.lifted_at = self.clock
        self.feel(0.05, 0.02)

    def ignored(self) -> None:
        """They spoke to the being and it did not answer: a small fall."""
        self.feel(-0.05, 0.02)

    def helped(self, amount: float = 0.35) -> None:
        """Someone did what they asked for: a lift of ``amount``."""
        self.feel(amount, 0.2)

    def let_down(self, amount: float = 0.12) -> None:
        """A request of theirs that nobody took up: a fall of ``amount``."""
        self.feel(-amount, 0.1)

    def hurt(self, amount: float = 0.25) -> None:
        """They were bumped into or hurt: a fall of ``amount``, and roused."""
        self.feel(-amount, 0.4)

    # ---------------------------------------------------------------- showing
    def expression(self) -> str:
        """What their face shows this look (noisy: sometimes nothing)."""
        if self.rng.random() < POKER_FACE:
            return "neutral"
        v = self.valence + self.rng.gauss(0.0, 0.08)
        if v < -0.55 and self.arousal > 0.35:
            return "crying"
        if v < -0.15:
            return "frowning"
        if v > 0.3:
            return "smiling"
        return "neutral"

    def sound(self, seconds: float = 0.2) -> Optional[str]:
        """A laugh, a sigh or a sob now and then (about once a minute when it shows)."""
        if self.rng.random() > seconds / 60.0:
            return None
        if self.valence > 0.45:
            return "laugh"
        if self.valence < -0.6:
            return "sob"
        if self.valence < -0.2:
            return "sigh"
        return None

    def line(self) -> Optional[str]:
        """Something that says how they feel, or None when their words do not show it."""
        if self.valence > 0.35 and self.rng.random() < 0.6:
            return self.rng.choice(GOOD_LINES)
        if self.valence < -0.55 and self.rng.random() < 0.6:
            return self.rng.choice(VERY_LOW_LINES)
        if self.valence < -0.15 and self.rng.random() < 0.6:
            return self.rng.choice(LOW_LINES)
        return None

    def state(self) -> dict:
        """The mood as plain numbers, rounded: valence, arousal and the resting mood."""
        return {"valence": round(self.valence, 4), "arousal": round(self.arousal, 4),
                "set_point": round(self.set_point, 4)}
