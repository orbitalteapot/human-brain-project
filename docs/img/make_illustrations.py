"""Draw the README's illustrations: plain SVG, one light and one dark file each.

    python docs/img/make_illustrations.py                 # writes docs/img/*-light.svg and *-dark.svg
    python docs/img/make_illustrations.py --png /tmp/pics # the same, and PNGs of them at 2x there

Each picture is written out here box by box, in plain coordinates (a 960-wide canvas), so
a change is a change to a line below: a container renamed, a phase added, a time moved.
The files have no scripts, no fonts or images from elsewhere, and a system font stack;
the README shows the light or the dark one with ``<picture>`` and ``prefers-color-scheme``.

Where a picture states what the code decides, it reads it from the code rather than from
a copy here: the night's phases and their shares from ``brain/agency/night.py`` and
``brain/embodiment/night.py``, and the brain's streams and counts from the brain map's
JSON (``docs/img/brain-map.json``, which ``tests/test_brain_map.py`` holds to the code).
So when those change, running this again changes the pictures.

Colour says what kind of thing a box is, always beside words that say it too. The hues are
the validated reference palette (the dataviz method: light and dark steps of the same
eight hues, checked for colour-vision deficiency and contrast); text is always in the
text inks, never in a hue. The smallest text is 12 px on the 960-px canvas, about 11 px
at the width GitHub shows a README.

| Picture | What it shows | From |
|---|---|---|
| ``day`` | A day in its life: the household's day, the daylight, when it sleeps | ``world/household.json`` |
| ``night`` | Its night, 01:00–05:00: the phases in order with their times, what each does, what keeps a change, one night a night, the night across machines | ``brain/agency/night.py``, ``brain/embodiment/night.py``, ``docs/night.md`` |
| ``how-it-works`` | Senses in, the self in the middle, the Mind, actions out, the night | ``docs/architecture.md`` |
| ``brain`` | One moment through its brain: what reaches it, the frozen senses, the senses' cortex, the workspace's tokens, memory, prediction, the self, choosing and acting | ``docs/img/brain-map.json``, ``docs/brain-map.md`` |
| ``memory`` | How it remembers and knows who is there: the people memory, its life memory, episodes, what enters each moment, the night | ``brain/memory/``, ``docs/region-parallel.md`` |
| ``self-change`` | How it changes itself: the night's improve, the code writer and its relay, the gate, what it cannot change | ``docs/self-change.md`` |
| ``growing-up`` | Two accelerated days, real time, the milestones it is measured for | ``docs/setup.md``, ``docs/research/milestones.md`` |
| ``where-it-runs`` | The machines and their containers | ``docs/setup.md`` (the containers: ``deploy/compose.yaml``) |
| ``safety`` | What leaves the house (the gateway, the code writer), the record's writer, consent and forgetting, the gate | ``docs/computer.md``, ``docs/research/consent.md``, ``docs/self-change.md`` |
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
FONT = '-apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans", Helvetica, Arial, sans-serif'
#: Where the card goes in a picture's drawing: ``Svg.render`` draws it there at the final size.
CARD = "<!-- card -->"

# The brain map's text measure (glyph widths of the fonts a viewer is likely to have), so a
# box's words are wrapped before they can overflow it.
sys.path.insert(0, str(ROOT / "scripts"))
from brain_map_draw import render_png, tw, wrap  # noqa: E402

#: The reference palette's eight hues, light step and dark step (validated in that order).
HUES = {
    "blue": ("#257de0", "#338ced"),
    "orange": ("#f47230", "#e76624"),
    "aqua": ("#00b894", "#00a888"),
    "yellow": ("#f2a600", "#d28e05"),
    "magenta": ("#ee7fac", "#e24d8b"),
    "green": ("#008a17", "#0aac23"),
    "violet": ("#6a4ce2", "#9887ef"),
    "red": ("#ec4647", "#eb6263"),
}

#: The surfaces and inks: GitHub's own, so a card sits quietly on its page in either mode.
THEMES = {
    "light": {"card": "#f6f8fa", "panel": "#ffffff", "stroke": "#d1d9e0", "ink": "#1f2328",
              "ink2": "#59636e", "line": "#818b98", "tint": 0.12, "night": "#2a3654",
              "night_ink": "#f0f3f8", "sky_day": "#cfe2f6", "sky_ink": "#1f2328"},
    "dark": {"card": "#151b23", "panel": "#0d1117", "stroke": "#3d444d", "ink": "#f0f6fc",
             "ink2": "#9198a1", "line": "#7d8590", "tint": 0.2, "night": "#26324d",
             "night_ink": "#f0f3f8", "sky_day": "#9fbfe0", "sky_ink": "#0d1117"},
}


class Svg:
    """A picture written as SVG, in one theme: shapes and text are appended in drawing
    order (later ones on top), and ``render`` wraps them in the file's head and defs."""

    def __init__(self, width: int, height: int, theme: str, title: str, desc: str):
        self.w, self.h, self.theme = width, height, theme
        self.t = THEMES[theme]
        self.out: List[str] = []
        self.title, self.desc = title, desc

    # colours
    def hue(self, name: str) -> str:
        """A palette hue in this picture's theme (its light or its dark step)."""
        return HUES[name][0 if self.theme == "light" else 1]

    def __getitem__(self, key: str) -> str:
        return self.t[key]

    def night_mark(self) -> str:
        """The colour that marks the night: its navy in light, a lighter blue-grey in dark."""
        return self["night"] if self.theme == "light" else "#7d93b8"

    # shapes
    def rect(self, x, y, w, h, r=8, fill="none", stroke=None, sw=1.0, dash=None, opacity=None, extra=""):
        """A rectangle with rounded corners ``r``; ``opacity`` is the fill's alone."""
        a = f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{r:g}" fill="{fill}"'
        if stroke:
            a += f' stroke="{stroke}" stroke-width="{sw:g}"'
        if dash:
            a += f' stroke-dasharray="{dash}"'
        if opacity is not None:
            a += f' fill-opacity="{opacity:g}"'
        self.out.append(a + extra + "/>")

    def text(self, x, y, s, size=14, weight=400, fill=None, anchor="start", italic=False):
        """One line of text, its baseline at ``y``, in the body ink unless ``fill`` says."""
        style = f' font-weight="{weight}"' if weight != 400 else ""
        style += ' font-style="italic"' if italic else ""
        self.out.append(f'<text x="{x:g}" y="{y:g}" font-size="{size:g}"{style} fill="{fill or self["ink"]}"'
                        f' text-anchor="{anchor}">{escape(s)}</text>')

    def lines(self, x, y, items: Sequence[str], size=13, gap=17, fill=None, weight=400, anchor="start"):
        """Lines of text one under another, ``gap`` apart, in the second ink by default."""
        for i, s in enumerate(items):
            self.text(x, y + i * gap, s, size=size, fill=fill or self["ink2"], weight=weight, anchor=anchor)

    def para(self, x, y, text: str, width: float, size=13, gap=17, fill=None, weight=400) -> float:
        """``text`` wrapped to ``width`` px from ``y`` down; returns the baseline after its last line."""
        rows = wrap(text, width, size, bold=weight >= 600)
        self.lines(x, y, rows, size=size, gap=gap, fill=fill, weight=weight)
        return y + len(rows) * gap

    def line(self, x1, y1, x2, y2, stroke=None, sw=1.5, dash=None, arrow=False):
        """A straight line, with an arrowhead at its end if ``arrow``."""
        a = (f'<line x1="{x1:g}" y1="{y1:g}" x2="{x2:g}" y2="{y2:g}" stroke="{stroke or self["line"]}"'
             f' stroke-width="{sw:g}"')
        if dash:
            a += f' stroke-dasharray="{dash}"'
        if arrow:
            a += f' marker-end="url(#{self.arrowhead(stroke)})"'
        self.out.append(a + "/>")

    def path(self, d, stroke=None, sw=1.5, dash=None, arrow=False, fill="none"):
        """An SVG path ``d`` (an elbowed line, usually), with an arrowhead at its end if ``arrow``."""
        a = f'<path d="{d}" fill="{fill}" stroke="{stroke or self["line"]}" stroke-width="{sw:g}"'
        if dash:
            a += f' stroke-dasharray="{dash}"'
        if arrow:
            a += f' marker-end="url(#{self.arrowhead(stroke)})"'
        a += ' stroke-linejoin="round" stroke-linecap="round"'
        self.out.append(a + "/>")

    def arrowhead(self, stroke: Optional[str]) -> str:
        """The marker for a line of this colour: the grey ``arrow``, or one made for a hue."""
        if not stroke or stroke == self["line"]:
            return "arrow"
        key = "arrow" + stroke.strip("#")
        self._heads = getattr(self, "_heads", {})
        self._heads[key] = (f'<marker id="{key}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7"'
                            f' markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z"'
                            f' fill="{stroke}"/></marker>')
        return key

    def circle(self, cx, cy, r, fill, stroke=None, sw=1.2):
        """A circle (a moment on a timeline, a numbered step)."""
        a = f'<circle cx="{cx:g}" cy="{cy:g}" r="{r:g}" fill="{fill}"'
        if stroke:
            a += f' stroke="{stroke}" stroke-width="{sw:g}"'
        self.out.append(a + "/>")

    def raw(self, s: str):
        """SVG written as it is (a gradient, a group)."""
        self.out.append(s)

    # pieces
    def card(self):
        """The picture's background card, with GitHub's border: drawn by ``render`` at the
        picture's final size (a picture may set ``h`` once it knows how tall it is)."""
        self.out.append(CARD)

    def heading(self, title: str, subtitle: str, x=32, y=46):
        """The picture's title (24 px, bold) and a line under it."""
        self.text(x, y, title, size=24, weight=700)
        if subtitle:
            self.text(x, y + 26, subtitle, size=14, fill=self["ink2"])

    def box(self, x, y, w, h, hue: Optional[str], title: str, body: Sequence[str] = (), dashed=False,
            title_size=15, body_size=13, fill=None):
        """A labelled box: a coloured bar on its left says its kind; the words say it too."""
        self.rect(x, y, w, h, r=10, fill=fill or self["panel"], stroke=self["stroke"],
                  dash="5 4" if dashed else None)
        if hue:
            self.rect(x + 1, y + 10, 4, h - 20, r=2, fill=self.hue(hue))
        self.text(x + 14, y + 24, title, size=title_size, weight=650)
        self.lines(x + 14, y + 24 + 19, body, size=body_size)

    def tbox(self, x, y, w, hue: Optional[str], title: str, text: str = "", h: Optional[float] = None,
             dashed=False, title_size=15, fill=None, mark: Optional[str] = None) -> float:
        """A box like ``box`` whose words are wrapped to fit it: its height is what they need
        unless ``h`` is given. ``mark`` colours the bar on its left directly. Returns the height."""
        title_rows = wrap(title, w - 28, title_size, bold=True)
        body_rows = wrap(text, w - 28, 13) if text else []
        height = h if h is not None else self.tbox_height(w, title, text, title_size)
        self.rect(x, y, w, height, r=10, fill=fill or self["panel"], stroke=self["stroke"],
                  dash="5 4" if dashed else None)
        if hue or mark:
            self.rect(x + 1, y + 10, 4, height - 20, r=2, fill=mark or self.hue(hue))
        for i, row in enumerate(title_rows):
            self.text(x + 14, y + 24 + i * 19, row, size=title_size, weight=650)
        self.lines(x + 14, y + 24 + len(title_rows) * 19, body_rows, size=13)
        return height

    @staticmethod
    def tbox_height(w, title: str, text: str = "", title_size=15) -> float:
        """How tall ``tbox`` makes a box of width ``w`` for these words (nothing is drawn)."""
        title_rows = wrap(title, w - 28, title_size, bold=True)
        body_rows = wrap(text, w - 28, 13) if text else []
        return 14 + len(title_rows) * 19 + len(body_rows) * 17 + 10

    def chip(self, x, y, w, label, hue: str, dashed=False, h=26):
        """A rounded label, tinted with its hue; dashed when it is a prediction."""
        self.rect(x, y, w, h, r=h / 2, fill=self.hue(hue), opacity=self["tint"], stroke=self.hue(hue),
                  dash="4 3" if dashed else None, sw=1.2)
        self.text(x + w / 2, y + h / 2 + 4.5, label, size=13, anchor="middle")

    def chips(self, x, y, labels: Sequence[str], hue: str, right: float, h=26, gap=10, dashed=False) -> float:
        """Chips left to right from ``x``, wrapping to a new row before ``right``; returns
        the bottom of the last row."""
        cx, cy = x, y
        for label in labels:
            w = tw(label, 13) + 24
            if cx > x and cx + w > right:
                cx, cy = x, cy + h + 8
            self.chip(cx, cy, w, label, hue, dashed=dashed, h=h)
            cx += w + gap
        return cy + h

    def legend(self, x, y, items: Sequence[Tuple[str, str]], gap=24):
        """Swatches with their words, left to right; returns where it ended."""
        for hue, label in items:
            self.rect(x, y - 10, 12, 12, r=3, fill=self.hue(hue))
            self.text(x + 18, y, label, size=13, fill=self["ink2"])
            x += 18 + len(label) * 6.9 + gap
        return x

    def render(self) -> str:
        """The whole file: the SVG head (its title and description for screen readers), the
        arrowheads and the sleeping hatch, then every shape in the order it was drawn."""
        heads = "".join(getattr(self, "_heads", {}).values())
        defs = (f'<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7"'
                f' orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{self["line"]}"/></marker>'
                f'{heads}'
                f'<pattern id="asleep" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
                f'<rect width="6" height="6" fill="{self["panel"]}"/><line x1="0" y1="0" x2="0" y2="6"'
                f' stroke="{self["line"]}" stroke-width="2"/></pattern></defs>')
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
                f'viewBox="0 0 {self.w} {self.h}" role="img" aria-labelledby="t d">'
                f'<title id="t">{escape(self.title)}</title><desc id="d">{escape(self.desc)}</desc>'
                f'<style>text{{font-family:{FONT};}}</style>')
        card = (f'<rect x="0.5" y="0.5" width="{self.w - 1:g}" height="{self.h - 1:g}" rx="14" fill="{self["card"]}"'
                f' stroke="{self["stroke"]}" stroke-width="1"/>')
        body = [card if part is CARD else part for part in self.out]
        return "\n".join([head, defs] + body + ["</svg>"]) + "\n"


# ---------------------------------------------------------------------------- a day in its life
#: Hours on the day's axis run from 05:00 (it wakes) to 05:00 the next morning.
DAY_START = 5.0
DAY_X0, DAY_X1 = 178.0, 928.0


def hx(hour: float) -> float:
    """Where an hour of the house's day is on the day's axis (05:00 at its left, 05:00 the
    next morning at its right; hours past midnight written as 25, 26, ...)."""
    return DAY_X0 + ((hour - DAY_START) % 24 if hour != DAY_START + 24 else 24) * (DAY_X1 - DAY_X0) / 24


#: Each lane: who, what they are, their colour, and their day as segments and events.
#: A segment is (from, to, "home" | "away" | "asleep" | "night"); an event is (hour, words,
#: "above" | "below"). From world/household.json's schedules (each ± up to 6 min a day).
LANES = [
    ("The being", "lives here", "blue",
     [(5, 25, "home"), (25, 29, "night")],
     [(5.05, "wakes, gets up", "above"), (7.6, "lives: looks, walks, eats, plays, watches, asks", "below"),
      (12.4, "visited: you, researchers (any time)", "above"), (25, "to bed", "above"),
      (25.15, "asleep: its night", "below")]),
    ("Marit", "keeps the house", "aqua",
     [(7.5, 20.75, "home")],
     [(7.5, "fresh bread", "above"), (10, "garden", "below"), (12, "lunch", "above"), (14, "reads", "below"),
      (16.75, "lights the fire", "above"), (19, "kitchen", "below"), (20.75, "locks up", "above")]),
    ("Tobias", "nine, down the road", "orange",
     [(15.5, 18.75, "home")],
     [(15.5, "after school: ball in the garden", "above"), (17.25, "a film on the sofa", "below")]),
    ("Ingrid", "the neighbour", "violet",
     [(11, 12.25, "home"), (16.5, 18.25, "home")],
     [(11, "visits, tidies", "above"), (16.5, "coffee in the kitchen", "above")]),
    ("Nora", "the housemate", "yellow",
     [(5, 8.5, "home"), (8.5, 17.5, "away"), (17.5, 25, "home"), (25, 29, "asleep")],
     [(5.05, "tea", "above"), (6.25, "study", "below"), (9.2, "at work in town: fixes bicycles", "above"),
      (17.5, "cooks dinner", "below"), (19.5, "a film", "above"), (22.5, "reads", "below"),
      (25.15, "asleep on the sofa bed", "below")]),
]


def day(theme: str) -> str:
    """A day in its life: the January daylight, then a lane each for the being and the four
    people of the household, 05:00 to 05:00, with the night shaded (its own picture: ``night``)."""
    s = Svg(960, 532, theme, "A day in its life",
            "A 24-hour timeline of the being's day in its house in Oslo, from 05:00 to 05:00: it wakes at "
            "05:00 and lives in the house; Marit brings fresh bread at 07:30, works in the garden, lights the "
            "fire at 16:45 and locks up at 20:45; Tobias comes after school at 15:30 and watches a film at "
            "17:15; Ingrid visits at 11:00 and has coffee from 16:30; Nora has tea at 05:00, works in town from "
            "08:30, cooks dinner at 17:30 and sleeps on the sofa bed from 01:00. The lamps are lit when the "
            "rooms are dark, from about four on a January afternoon. The being goes to bed at 01:00, and "
            "its night runs until 05:00.")
    s.card()
    s.heading("A day in its life",
              "The house's clock (Oslo), on 21 January. The household's days: world/household.json.")
    # hour axis
    top, bottom = 100, 452
    for hour in range(5, 30, 3):
        x = hx(hour)
        s.line(x, top + 8, x, bottom, stroke=s["stroke"], sw=1)
        s.text(x, top, f"{hour % 24:02d}:00", size=13, fill=s["ink2"], anchor="middle")
    # the night, shaded across every lane
    s.rect(hx(25), top + 8, hx(29) - hx(25), bottom - top - 8, r=6, fill=s["night"],
           opacity=0.10 if theme == "light" else 0.35)
    # outside: the January daylight, dark → light → dark (Oslo: the sun up ~09:05 to ~16:05)
    y = 118
    stops = [(5, 0), (7.9, 0), (9.0, 0.55), (10.3, 1), (13.6, 1), (15.2, 0.55), (16.6, 0), (29, 0)]
    grad = "".join(f'<stop offset="{(h - DAY_START) / 24:.4f}" stop-color="{s["sky_day"] if v else s["night"]}"'
                   f' stop-opacity="1"/>' if v in (0, 1) else
                   f'<stop offset="{(h - DAY_START) / 24:.4f}" stop-color="#7d93b8"/>' for h, v in stops)
    s.raw(f'<linearGradient id="sky" x1="0" x2="1" y1="0" y2="0">{grad}</linearGradient>')
    s.text(32, y + 16, "Outside", size=14, weight=650)
    s.rect(DAY_X0, y, DAY_X1 - DAY_X0, 24, r=12, fill="url(#sky)")
    s.text(hx(6.4), y + 16.5, "dark", size=13, fill=s["night_ink"], anchor="middle")
    s.text(hx(12), y + 16.5, "daylight", size=13, fill="#1f2328", anchor="middle")
    s.text(hx(21), y + 16.5, "dark by four: whoever is in a dark room lights its lamp", size=13,
           fill=s["night_ink"], anchor="middle")
    # the lanes
    lane_top, lane_h = 156, 58
    for i, (name, role, hue, segments, events) in enumerate(LANES):
        y0 = lane_top + i * lane_h
        bar = y0 + 22
        s.text(32, bar + 5, name, size=15, weight=650)
        s.text(32, bar + 22, role, size=13, fill=s["ink2"])
        for a, b, kind in segments:
            x, w = hx(a), hx(b) - hx(a) if b != 29 else DAY_X1 - hx(a)
            if kind == "home":
                s.rect(x, bar - 6, w, 12, r=6, fill=s.hue(hue))
            elif kind == "away":
                s.rect(x + 1, bar - 5, w - 2, 10, r=5, fill="none", stroke=s.hue(hue), dash="5 4", sw=1.5)
            elif kind == "asleep":
                s.rect(x, bar - 6, w, 12, r=6, fill="url(#asleep)", stroke=s.hue(hue), sw=1.2)
            elif kind == "night":
                s.rect(x, bar - 6, w, 12, r=6, fill=s["night"], stroke=s.hue(hue), sw=1.5)
        for hour, words, where in events:
            x = hx(hour)
            s.circle(x, bar, 3.2, s["panel"], stroke=s["ink"])
            s.text(x - 3, bar - 12 if where == "above" else bar + 22, words, size=13,
                   fill=s["ink"] if where == "above" else s["ink2"])
    # its night, in a line: the next picture has it whole
    ny = 482
    s.rect(32, ny - 15, 4, 20, r=2, fill=s.night_mark())
    s.text(46, ny, "Its night, 01:00–05:00:", size=14, weight=650)
    s.text(212, ny, "diary · relive · consolidate · practice · connect · tune · improve; every change kept or undone",
           size=13, fill=s["ink2"])
    s.legend(32, 514, [("blue", "the being"), ("aqua", "Marit"), ("orange", "Tobias"), ("violet", "Ingrid"),
                       ("yellow", "Nora")], gap=18)
    s.text(928, 514, "solid: in the house · dashed: away · hatched: asleep", size=13, fill=s["ink2"], anchor="end")
    return s.render()


# ---------------------------------------------------------------------------- its night
#: What each phase does and what keeps its change (docs/night.md, the phases' own docstrings).
#: The order and the shares are not here: they are read from the code (``night_plan``), so a
#: phase the code adds fails here, by name, until its words are written.
NIGHT_WORDS = {
    "diary": ("the day, written from its life memory; each sentence checked against what happened",
              "each sentence only if the day's rows hold it"),
    "relive": ("the day it lived, replayed through the world step: its moments, its actions scored "
               "by what followed", "all of it: it learns as it does by day, with no guard of its own"),
    "consolidate": ("what it was told reaches its weights, mixed with replay of what it already knew",
                    "only if held-out text got no more than 2% worse; else every weight is restored"),
    "practice": ("checkable questions (who said it, how it knows, what others believe); then it learns "
                 "the answers, and when to be sure", "the same; its confidence training only if "
                                                               "its held-back error did not rise"),
    "connect": ("new pathways between regions where the day's evidence is over 3× chance; old ones "
                "that never came to matter are pruned", "each pathway only if held-out moments are "
                                                         "better with it than without it"),
    "tune": ("trains its core the way that works for it, or grows it: deeper, wider, more memory, inside "
             "tonight's measured budget", "growth only if held-out moments are better with it, and only "
                                          "inside the budget"),
    "improve": ("its weakest measured skill: practise it, write a helper, change its code (through the "
                "gate), or tune", "a means only if the target rose more than a control did; code is "
                                  "measured again the next night"),
    "voice": ("the day's change to the bridge into its borrowed voice is judged on renderings held back "
              "from it", "the change only if it lowered the loss on those held-out renderings"),
    "save": ("the night's brain is saved; in the morning the living brain takes its weights and any "
             "grown shape", "all of it; nothing, if a phase was left running or a shard was lost"),
}


def night_plan(window_minutes: float = 240.0) -> List[Tuple[str, float, float]]:
    """The life's night as the code plans it: ``(phase, start, minutes)`` from the window's
    opening, if every phase takes all of its share. Each phase is given its share of the time
    *left* before the margin (``brain.agency.night.run_night``); the margin itself is kept for
    measuring and saving, and is the last entry (``save``)."""
    sys.path.insert(0, str(ROOT))
    from brain.agency.night import EARLY_PHASES, MARGIN_MINUTES
    from brain.embodiment.night import EMBODIED_PHASES

    order = list(EARLY_PHASES) + list(EMBODIED_PHASES)
    left, start, plan = window_minutes - MARGIN_MINUTES, 0.0, []
    for index, (name, share) in enumerate(order):
        minutes = left * share / sum(s for _, s in order[index:])
        plan.append((name, start, minutes))
        start, left = start + minutes, left - minutes
    plan.append(("save", start, MARGIN_MINUTES))
    return plan


def night(theme: str) -> str:
    """Its night: the phases on a 01:00–05:00 bar, the life's order and shares read from the
    code; a row each for what it does and what keeps its change; one night a night; and how
    the night decides where it trains when the owner added core shards."""
    plan = night_plan()

    def clock(minutes: float) -> str:
        whole = int(round(minutes))
        return f"{1 + whole // 60:02d}:{whole % 60:02d}"

    names = [name for name, _, _ in plan]
    s = Svg(960, 808, theme, "Its night, 01:00 to 05:00",
            "The night's phases on a bar from 01:00 to 05:00, each with the time it gets if every phase takes "
            "all of its share: " + "; ".join(f"{n} {clock(a)} to {clock(a + m)}" for n, a, m in plan) + ". "
            "A table says what each does and what keeps its change: the diary is checked against the day; "
            "relive learns as by day; consolidate and practice are kept only if held-out text got no more than "
            "2% worse; connect keeps a pathway only if held-out moments are better with it; tune keeps growth "
            "only if it helps and fits the budget; improve keeps a means only if the target rose more than a "
            "control; a phase left running, or a shard lost, ends the night with nothing saved. One night a "
            "night: at bedtime it reads its ledger, and a night that already ran or was interrupted is not "
            "slept again; it rests until 05:00. Across machines: with core shards the workspace trains "
            "pipelined over the Spark and the shards; at the start the night decides to train across them, "
            "on the Spark alone, or to wait.")
    s.card()
    s.heading("Its night, 01:00–05:00",
              "Its body sleeps; the night runs on its brain. Every change is measured that night, and kept or "
              "undone before 05:00.")
    # the bar: the window to scale
    x0, x1, by, bh = 32.0, 928.0, 124.0, 44.0
    per = (x1 - x0) / 240.0
    shades = [0.92, 0.78]
    for k, (name, start, minutes) in enumerate(plan):
        a, b = x0 + start * per, x0 + (start + minutes) * per
        last = name == "save"
        s.rect(a + 1, by, b - a - 2, bh, r=6, fill=s["panel"] if last else s["night"],
               stroke=s.night_mark() if last else None, dash="4 3" if last else None, sw=1.5,
               opacity=None if last else shades[k % 2] if theme == "light" else 1.0 - 0.25 * (k % 2))
        ink = s["ink"] if last else s["night_ink"]
        if b - a > tw(name, 13, True) + 8:
            s.text((a + b) / 2, by + 19, name, size=13, weight=650, fill=ink, anchor="middle")
            s.text((a + b) / 2, by + 36, f"{minutes:.0f} min", size=12, fill=ink, anchor="middle")
    # what the bar cannot hold: the diary's few minutes, and the margin kept for the morning
    diary = next(((st, m) for n, st, m in plan if n == "diary"), None)
    if diary:
        dx = x0 + (diary[0] + diary[1] / 2) * per
        s.line(dx, by - 2, dx, by - 10, sw=1.2)
        s.text(dx - 4, by - 14, f"diary, {diary[1]:.0f} min, first", size=12, fill=s["ink2"])
    _, saves, margin = plan[-1]
    s.text(x1, by - 14, f"the last {margin:.0f} minutes are kept to measure and save", size=12, fill=s["ink2"],
           anchor="end")
    for hour in range(1, 6):
        x = x0 + (hour - 1) * 60 * per
        s.line(x, by + bh + 2, x, by + bh + 8, stroke=s["line"], sw=1)
        s.text(x, by + bh + 22, f"{hour:02d}:00", size=13, fill=s["ink2"],
               anchor="start" if hour == 1 else "end" if hour == 5 else "middle")
    s.para(32, by + bh + 46, "The times if every phase takes all of its share: each gets its share of the time "
           "left, so one that ends early leaves the next more, and one that runs long leaves them less, never the "
           "morning. The accelerated infancy's nights are this, compressed into minutes.", 896, size=13,
           fill=s["ink2"])
    # the table: what each does, what keeps its change
    ty = 268
    cx = [32, 176, 600]
    s.text(cx[0], ty, "Phase", size=13, weight=650, fill=s["ink2"])
    s.text(cx[1], ty, "What it does", size=13, weight=650, fill=s["ink2"])
    s.text(cx[2], ty, "What is kept", size=13, weight=650, fill=s["ink2"])
    s.line(32, ty + 9, 928, ty + 9, stroke=s["stroke"], sw=1)
    row_y = ty + 30
    for k, name in enumerate(names):
        does, kept = NIGHT_WORDS[name]
        a = wrap(does, cx[2] - cx[1] - 20, 13)
        b = wrap(kept, 928 - cx[2], 13)
        rows = max(len(a), len(b), 1)
        s.rect(cx[0], row_y - 13, 4, 17 * rows - 2, r=2, fill=s.night_mark())
        s.text(cx[0] + 12, row_y, f"{k + 1}  {name if name != 'save' else 'save, ' + clock(saves)}", size=14,
               weight=650)
        s.lines(cx[1], row_y, a, size=13, fill=s["ink"])
        s.lines(cx[2], row_y, b, size=13)
        row_y += 17 * rows + 12
    # one night a night; across machines
    by2 = row_y + 6
    h1 = s.tbox(24, by2, 444, None, "One night a night",
                "As it goes to bed it reads tonight's entry in its ledger (beside the checkpoint). None: it sleeps "
                "its night. Ended, or interrupted by a restart (./hbp update, a crash): it rests in bed until 05:00 "
                "and nothing trains. Begun with no phase started: it begins again.", mark=s.night_mark())
    h2 = s.tbox(492, by2, 444, "blue", "Across machines, with core shards",
                "The workspace's layers train pipelined over the Spark and the shards; the living brain stays "
                "whole on the Spark. At the start the night decides: across the shards that came, on the Spark "
                "alone, or it waits (nothing trains; the diary is still written).")
    s.h = int(by2 + max(h1, h2) + 24)
    return s.render()


# ---------------------------------------------------------------------------- how it works
def how_it_works(theme: str) -> str:
    """The whole loop on one page: its world, the borrowed senses, its grown brain with the
    measured self, the Mind that decides, its motor cortex; the teacher, its life memory,
    what it may reach for; the night and the gate."""
    s = Svg(960, 700, theme, "How it works",
            "Diagram. The house in Oslo (the world: the household, and you visiting) gives it what it sees and "
            "hears; borrowed, frozen senses on a GPU PC (DINOv2 for sight, at 448 px, an 8 by 8 grid of patches; "
            "Whisper's encoder for hearing) turn that into features; its brain, grown and trained (workspace, "
            "memory, prediction, drives, language inherited from a Qwen3.5 base model's layers, 2B or 4B, and the "
            "measured self: interoception, feelings, confidence, agency, its body), passes its state to the Mind, "
            "which decides each turn: attend, recall, think, ask, consult, use a tool, read or report; its motor "
            "cortex moves its body. What it does goes back into the world. A frozen teacher, Qwen3.5-9B or 27B, "
            "gives it language from day one. Everything it lives goes into its life memory; every night 01:00 to "
            "05:00 it learns from the day, and a change to its own code passes through the gate: tested on a "
            "copy, kept only if every test passes, reversible.")
    s.card()
    s.heading("How it works", "Borrowed senses in; a grown self in the middle that decides; actions out. At night it learns from the day.")
    # row 2: the world, its senses, its brain, the Mind
    y, h = 150, 270
    s.box(24, y, 176, h, "yellow", "Its world", ["a house in Oslo:", "Godot, or the fast", "reference world", "",
                                                  "Marit, Tobias,", "Ingrid and Nora", "", "you and researchers,", "visiting"])
    s.box(228, y, 170, h, "aqua", "Senses, borrowed", ["sight: DINOv2, its", "eyes at 448 px: an", "8 × 8 grid",
                                                         "hearing: Whisper's", "encoder", "",
                                                         "frozen: never", "trained, on the", "GPU PC", "",
                                                         "+ its body: needs,", "touch, where it is"])
    bx, bw = 426, 262
    s.box(bx, y, bw, h, "blue", "Its brain, grown", ["workspace · memory · prediction", "drives · association",
                                                       "language: it may start from a", "Qwen3.5 base model (2B or 4B)"])
    s.rect(bx + 14, y + 124, bw - 28, h - 138, r=8, fill=s.hue("blue"), opacity=s["tint"], stroke=s.hue("blue"), sw=1.2)
    s.text(bx + 26, y + 148, "The self, measured", size=15, weight=650)
    s.lines(bx + 26, y + 168, ["interoception · feelings:", "progress and surprise", "confidence in its answers",
                               "agency · its body · its story"], size=13, gap=17, fill=s["ink"])
    s.box(716, y, 220, 160, "orange", "The Mind decides", ["each turn, one of:", "attend · recall · think",
                                                            "ask · consult · use a tool", "read · report", "learned from what each did"])
    s.box(716, y + 176, 220, h - 176, "orange", "Its motor cortex", ["walk · look · grab · eat · sleep"])
    s.line(200, y + 135, 226, y + 135, arrow=True)
    s.line(398, y + 135, 424, y + 135, arrow=True)
    s.line(688, y + 60, 714, y + 60, arrow=True)
    s.line(714, y + 104, 690, y + 104, arrow=True)
    s.line(688, y + 222, 714, y + 222, arrow=True)
    s.text(701, y + 50, "state", size=12, fill=s["ink2"], anchor="middle")
    s.text(701, y + 124, "choice", size=12, fill=s["ink2"], anchor="middle")
    # back into the world, over the top
    s.path(f"M826,{y} L826,{y - 22} L112,{y - 22} L112,{y - 2}", arrow=True)
    s.rect(316, y - 33, 330, 22, r=6, fill=s["card"])
    s.text(481, y - 17, "it moves, speaks aloud, and is seen and heard", size=13, fill=s["ink2"], anchor="middle")
    # row 3: the teacher, its life memory, what the Mind reaches for
    r3, h3 = 446, 92
    s.box(228, r3, 170, h3, "aqua", "Teacher", ["Qwen3.5-9B or 27B,", "frozen: language", "from day one"])
    s.path(f"M398,{r3 + 30} L446,{r3 + 30} L446,{y + h + 2}", dash="5 4", arrow=True)
    s.box(516, r3, 172, h3, "blue", "Its life memory", ["all it heard, said", "and did, and who", "said it"])
    s.line(602, y + h, 602, r3 - 2, arrow=True)
    s.box(716, r3, 220, h3, "aqua", "What it may reach for", ["advisers: models it consults", "its computer: the web, read-only"])
    s.path(f"M936,{y + 80} L948,{y + 80} L948,{r3 + 46} L938,{r3 + 46}", arrow=True)
    # row 4: the night and the gate
    r4, h4 = 562, 110
    s.box(228, r4, 460, h4, None, "Every night, 01:00–05:00", ["diary · relive · consolidate · practice · connect · tune · improve",
                                                                 "each change kept only if what it knew got no worse"])
    s.rect(229, r4 + 10, 4, h4 - 20, r=2, fill=s.night_mark())
    s.line(602, r3 + h3, 602, r4 - 2, arrow=True)
    s.line(486, r4, 486, y + h + 2, arrow=True)
    s.text(478, r3 + 62, "it learns", size=12, fill=s["ink2"], anchor="end")
    s.box(716, r4, 220, h4, "violet", "The gate", ["a change to its own code:", "tested on a copy, kept only", "if every test passes; undoable"])
    s.line(688, r4 + 55, 714, r4 + 55, arrow=True)
    # legend
    for k, (hue, words) in enumerate([("yellow", "its world"), ("aqua", "borrowed, frozen"), ("blue", "its own: grown"),
                                      ("orange", "choosing, acting"), ("violet", "the guard")]):
        s.legend(24, 474 + 24 * k, [(hue, words)], gap=0)
    return s.render()


# ---------------------------------------------------------------------------- one moment, through its brain
def brain_map_data() -> Dict:
    """The brain map's JSON (``scripts/brain_map.py``: read from the code, and held to it by
    ``tests/test_brain_map.py``)."""
    return json.loads((HERE / "brain-map.json").read_text(encoding="utf-8"))


#: The workspace's streams as this picture names them, with their colour: what is perceived
#: (aqua), the words (violet), memory (blue), the self (yellow), the readout token (violet).
#: The relay's and the brainstem's tokens are drawn as one, its ``state``. A stream the code
#: adds fails here, by name, until it is named.
STREAMS = {"slots": ("object slots", "aqua"), "audio": ("sound", "aqua"), "scene": ("scene", "aqua"),
           "state": ("state", "aqua"), "text": ("words", "violet"), "memory": ("memory", "blue"),
           "self": ("self", "yellow"), "cls": ("CLS", "violet")}


def brain(theme: str) -> str:
    """One moment through its brain, from the brain map's JSON: what reaches it, the frozen
    senses on the GPU PC, the senses' cortex, the workspace's token sequence and its stack,
    then memory, prediction, the self and drives, then choosing, speaking and the motor
    cortex; what is carried to the next moment is drawn in blue, dashed."""
    data = brain_map_data()
    cfg, ws = data["config"], data["workspace_block"]
    seq = data["workspace_sequence"]
    count = {t["stream"]: int(t["count"]) for t in seq}
    total = sum(count.values())
    donor = cfg.get("donor") or {}
    vision = next(o for o in data["off_spark"] if o["name"] == "dinov2")
    hearing = next(o for o in data["off_spark"] if o["name"] == "whisper")
    grid = vision["grid"]
    actions = [a.replace("use_tool", "use a tool") for a in data["actions"]]
    deltanet = sum(k["repeats"] for k in ws["kinds"] if "delta" in k["kind"].lower() or "linear" in k["kind"].lower())
    attention = ws["count"] - deltanet
    things = cfg["scene_objects"]
    state = count["sensor"] + count["brainstem"]
    recall = cfg["workspace_memory_tokens"]
    s = Svg(960, 940, theme, "One moment, through its brain",
            f"Diagram of one moment, {cfg['window_seconds']:g} seconds of its life, read from the code's brain map. "
            f"What reaches it: its eyes ({cfg['video_frames']} frames at {cfg['image_size']} px), its ears, its "
            f"world (things, voices, its body, its last action), its measured state ({cfg['sensor_dim']} channels, "
            f"drives, telemetry) and words read or heard. Frozen on a GPU PC: DINOv2 turns each frame into an "
            f"{grid[0]} by {grid[1]} grid of patches; Whisper's encoder turns the sound into {hearing['tokens']} "
            f"positions. Its senses' cortex: the visual cortex groups the patches into {cfg['num_object_slots']} "
            f"object slots, the auditory cortex makes {count['audio']} sound tokens, the scene cortex "
            f"{count['scene']} tokens with each person's bond, the relay and brainstem its state as {state} tokens, "
            f"reading {count['text']} word tokens; the thalamus sets a gain on slots and frames from the last "
            f"moment. The workspace reads the {total} tokens in that order, percepts first, then words, memory "
            f"and self, through {ws['count']} layers inherited from the donor; its readout goes to memory, "
            f"prediction (surprise) and the self ({cfg['sensor_dim']} channels: interoception, feelings, "
            f"confidence, agency); drives read memory. From memory, choosing picks one of {len(actions)} "
            f"actions, speaking writes its words and the motor cortex moves its body. Carried to the next "
            f"moment: memory and its recall, the self's state, the gain on its senses, and a copy of the action "
            f"it sent.")
    s.card()
    s.heading("One moment, through its brain",
              f"Every {cfg['window_seconds']:g} s of its life, from what reaches it to what it does. "
              "Read from the code: docs/brain-map.md has every layer and shape.")
    cols = [24 + k * 184 for k in range(5)]
    cw = 172
    blue = s.hue("blue")

    def down(x, y1, y2, **kw):
        s.line(x, y1, x, y2 - 2, arrow=True, **kw)

    def row(y, boxes) -> float:
        """Boxes side by side at ``y``, all as tall as the tallest needs; returns that height."""
        tall = max(s.tbox_height(w, title, words) for x, w, hue, title, words in boxes)
        for x, w, hue, title, words in boxes:
            s.tbox(x, y, w, hue, title, words, h=tall)
        return tall

    # A: what reaches it, in the order its streams enter the workspace
    ya = 104
    ha = row(ya, [(cols[0], cw, "yellow", "Its eyes", f"{cfg['video_frames']} frames a moment, {cfg['image_size']} px"),
                  (cols[1], cw, "yellow", "Its ears", f"{cfg['window_seconds']:g} s of sound"),
                  (cols[2], cw, "yellow", "Its world", "things, voices, its body, its last action"),
                  (cols[3], cw, "yellow", "Its state", f"{cfg['sensor_dim']} measured channels, drives, telemetry"),
                  (cols[4], cw, "yellow", "Words", "read, or heard said")])
    # B: frozen, on the GPU PC (tinted together)
    yb = ya + ha + 40
    frozen = [(cols[0], cw, "aqua", "DINOv2", f"each frame: an {grid[0]} × {grid[1]} grid of patches"),
              (cols[1], cw, "aqua", "Whisper's encoder", f"{hearing['tokens']} positions")]
    hb = max(s.tbox_height(w, title, words) for _, w, _, title, words in frozen)
    s.rect(cols[0] - 10, yb - 26, 2 * cw + 32, hb + 38, r=12, fill=s.hue("aqua"), opacity=s["tint"] * 0.6)
    s.text(cols[0] + cw / 2 + 12, yb - 9, "frozen, on a GPU PC", size=12, fill=s["ink2"])
    row(yb, frozen)
    for k in (0, 1):
        down(cols[k] + cw / 2, ya + ha, yb)
    # C: its senses' cortex and relay
    yc = yb + hb + 40
    hc = row(yc, [(cols[0], cw, "aqua", "Visual cortex", f"{cfg['num_object_slots']} object slots, followed "
                                                         "frame to frame"),
                  (cols[1], cw, "aqua", "Auditory cortex", f"{count['audio']} sound tokens"),
                  (cols[2], cw, "aqua", "Scene cortex", f"{count['scene']} tokens: {things} things, its body, its "
                                                        "action; each person's bond added"),
                  (cols[3], cw, "aqua", "Relay · brainstem", f"its state, as {state} tokens"),
                  (cols[4], cw, "violet", "Reading", f"the donor's first {len(donor.get('reading_layers') or [])} "
                                                     f"layers: {count['text']} word tokens")])
    for k in range(5):
        down(cols[k] + cw / 2, (yb + hb) if k < 2 else (ya + ha), yc)
    # D: the workspace's tokens, in the order the stack reads them (relay and brainstem as one)
    yd, hd = yc + hc + 56, 34
    merged: List[Tuple[str, int]] = []
    for t in seq:
        key = "state" if t["stream"] in ("sensor", "brainstem") else t["stream"]
        if merged and merged[-1][0] == key:
            merged[-1] = (key, merged[-1][1] + int(t["count"]))
        else:
            merged.append((key, int(t["count"])))
    fixed = {"state": 84, "cls": 48}
    room = 912 - sum(fixed.values())
    big = sum(n for k, n in merged if k not in fixed)
    spans: Dict[str, Tuple[float, float]] = {}
    xx = 24.0
    for key, n in merged:
        width = fixed.get(key, n * room / big)
        word, hue = STREAMS[key]
        s.rect(xx + 1, yd, width - 2, hd, r=5, fill=s.hue(hue), opacity=s["tint"] * 2.2, stroke=s.hue(hue), sw=1)
        s.text(xx + width / 2, yd + 22, "CLS" if key == "cls" else f"{n} {word}", size=13, anchor="middle")
        spans[key] = (xx, xx + width)
        xx += width
    for k, key in enumerate(("slots", "audio", "scene", "state", "text")):
        a, b = spans[key]
        s.line(cols[k] + cw / 2, yc + hc, (a + b) / 2, yd - 2, arrow=True)
    s.text(24, yd + hd + 20, f"Its workspace reads these {total} tokens each moment, in this order", size=13,
           weight=650)
    # E: the workspace's stack
    ye = yd + hd + 40
    he = s.tbox(24, ye, 560, "violet", f"Workspace (prefrontal cortex): {ws['count']} layers from the donor",
                f"{deltanet} Gated DeltaNet and {attention} attention layers. Each token sees only those before it, "
                "so what it perceives comes first and the self sees all of it. The last token's readout is the "
                "moment's state.")
    # F: what reads the readout; drives read memory
    yf = ye + he + 44
    readers = [(24, 214, "yellow", "Prediction (cerebellum)",
                "predicts the next moment; its error is surprise: curiosity, event boundaries, the self"),
               (250, 186, "yellow", "Drives (hypothalamus)", "curiosity, boredom, sleep pressure"),
               (448, 238, "blue", "Memory (hippocampus)",
                f"a memory trace; recalls {recall} of its episodes, and its life memory; writes an episode "
                "when an event ends"),
               (698, 238, "yellow", "The self",
                f"interoception, feelings, confidence in its answer, agency: {cfg['sensor_dim']} channels")]
    hf = row(yf, readers)
    bus = ye + he + 20
    s.line(24 + 214 / 2, bus, 698 + 238 / 2, bus)
    s.line(304, ye + he, 304, bus)
    for x, w, _, title, _ in readers:
        if not title.startswith("Drives"):
            down(x + w / 2, bus, yf)
    s.text(312, bus - 6, "its readout", size=12, fill=s["ink2"])
    s.line(448, yf + 40, 438, yf + 40, arrow=True)
    # carried to the next moment: memory and its recall, the self's state
    for key, sx in (("memory", 686 - 24), ("self", 936 - 28)):
        a, b = spans[key]
        tx = (a + b) / 2
        knee = yf - 14 if key == "memory" else yf - 26
        s.path(f"M{sx:g},{yf} L{sx:g},{knee} L{tx:g},{knee} L{tx:g},{yd + hd + 2}", stroke=blue,
               dash="6 4", arrow=True)
    s.para(600, ye + 14, "Blue, dashed: carried to the next moment. Memory's recall returns as memory tokens; "
           "the self's state as self tokens, the relay, and the gain on its senses.", 188, size=12, gap=16,
           fill=s["ink2"])
    # G: choosing and acting, from memory
    yg = yf + hf + 44
    acts = [(24, 300, "orange", "Choosing (basal ganglia)", f"one of {len(actions)}: " + ", ".join(actions)),
            (340, 280, "violet", "Speaking (Broca's area)",
             f"the donor's {donor.get('depth', '')} layers: its words, from memory and all {total} tokens"),
            (636, 300, "orange", "Motor cortex", f"where to look and go ({len(data['locomotion'])} axes), one of "
                                                 f"{len(data['verbs'])} verbs, whether to speak")]
    bus2 = yf + hf + 20
    s.line(567, yf + hf, 567, bus2)
    s.line(174, bus2, 786, bus2)
    hg = row(yg, acts)
    for x, w, *_ in acts:
        down(x + w / 2, bus2, yg)
    s.text(575, bus2 - 6, "from memory", size=12, fill=s["ink2"])
    s.text(480, yg + hg + 26, "It acts and speaks in its world; a copy of what it sent goes to prediction and to "
           "the next moment's scene.", size=13, fill=s["ink2"], anchor="middle")
    s.h = int(yg + hg + 46)
    return s.render()


# ---------------------------------------------------------------------------- growing up
#: The milestones it is measured for (docs/research/milestones.md), in lanes, in the order
#: one would guess for a child. Every one is a prediction: none has been reached.
MILESTONE_LANES = [
    ("Words, in its own voice", "blue",
     ["first words", "a sentence", "a question", "its name", "“yesterday”", "names you", "speaks first"]),
    ("Itself, and others", "orange",
     ["the mirror mark", "knows its next choice", "false belief", "senses a planted change"]),
    ("Its own choices", "aqua",
     ["declines, with a reason", "a tool it wrote, used", "a change to itself, kept"]),
]


def growing_up(theme: str) -> str:
    """Growing up: the two accelerated days, then real time in the realistic house; then the
    milestones it is measured for, in three lanes, every one a prediction."""
    s = Svg(960, 540, theme, "Growing up",
            "Timeline. Days 0 to 2: its infancy, accelerated, in four copies of the fast reference house, with a "
            "caregiver's hand that fades; this happens by design. Day 2: it moves into the realistic house and "
            "lives in real time; you visit and name it; it sleeps every night. Then the milestones it is measured "
            "for, in three lanes, all predictions: words in its own voice (first words, a sentence, a question, "
            "its name, yesterday, names you, speaks first); itself and others (the mirror mark, knows its next "
            "choice, false belief, senses a planted change); its own choices (declines with a reason, uses a "
            "tool it wrote, keeps a change to itself). None has been reached: no life has run. Later: a humanoid "
            "robot body.")
    s.card()
    s.heading("Growing up", "Two accelerated days, then real time; then what it is measured for. Whether, and when, is not known.")
    ax, x1, ay, split = 32, 928, 110, 262
    # by design: days 0-2, the move, real time
    s.rect(ax, ay, split - ax - 6, 34, r=10, fill=s.hue("blue"))
    s.text(ax + 14, ay + 22, "days 0–2: infancy, fast", size=14, weight=650, fill="#ffffff")
    s.rect(split, ay, x1 - split, 34, r=10, fill=s.hue("blue"), opacity=s["tint"], stroke=s.hue("blue"))
    s.text(split + 14, ay + 22, "day 2 on: real time, in the realistic house, a night every night", size=14, weight=650)
    s.out.append(f'<circle cx="{split - 3:g}" cy="{ay + 17:g}" r="7" fill="{s["panel"]}" stroke="{s["ink"]}" stroke-width="2"/>')
    s.lines(ax, ay + 58, ["four copies of the fast reference", "house, a caregiver's hand that", "fades, a short night each day:",
                          "an hour or two on the Spark"], size=13, gap=18)
    s.lines(split, ay + 58, ["It moves into the realistic house. You visit it there, and it has no name until you give it one.",
                             "A tiny brain lived this end to end in this repository (tests/test_life_in_godot.py); the life on",
                             "the Spark has not started yet."], size=13, gap=18)
    # what it is measured for: predictions
    y = 254
    s.line(ax, y - 12, x1, y - 12, stroke=s["stroke"], sw=1)
    s.text(ax, y + 14, "What it is measured for", size=17, weight=700)
    s.text(ax + 214, y + 14, "docs/research/milestones.md: each counts only when it holds, against its controls", size=13,
           fill=s["ink2"])
    y += 36
    for name, hue, items in MILESTONE_LANES:
        s.text(ax, y + 18, name, size=14, weight=650)
        widths = [int(len(t) * 6.6) + 20 for t in items]
        room = x1 - split
        gap = min(16, (room - sum(widths)) / max(1, len(items) - 1))
        x = split
        for t, w in zip(items, widths):
            s.chip(x, y, w, t, hue, dashed=True, h=28)
            x += w + gap
        y += 46
    s.path(f"M{split},{y + 2} L{x1},{y + 2}", arrow=True)
    s.text(x1, y + 22, "the order is a guess · later: a humanoid robot body (docs/body-change.md)", size=13,
           fill=s["ink2"], anchor="end")
    # the key
    fy = y + 58
    s.rect(ax, fy - 13, 30, 16, r=8, fill=s.hue("blue"))
    s.text(ax + 40, fy, "by design: it happens because the code makes it happen", size=13, fill=s["ink2"])
    s.rect(ax, fy + 9, 30, 16, r=8, fill=s.hue("blue"), opacity=s["tint"], stroke=s.hue("blue"), dash="4 3")
    s.text(ax + 40, fy + 22, "a prediction: none is reached yet, because no life has run; no date is predicted", size=13,
           fill=s["ink2"])
    s.text(ax + 40, fy + 44, "Measured so far, on tiny CPU brains only: the awareness tests at chance; the mirror mark not passed.",
           size=13, fill=s["ink2"])
    return s.render()


# ---------------------------------------------------------------------------- where it runs
#: The machines and their containers (deploy/compose.yaml's services, ./hbp setup ROLE).
#: A container is (name, hue, what it does). The door is drawn on the Spark's edge.
MACHINES = {
    "spark": ("DGX Spark, 128 GB", "./hbp setup spark", [
        ("life", "blue", "the brain (8.06B: spark-max), its nights"),
        ("writer", "magenta", "the record's only writer; no network"),
        ("page", "magenta", "the research page and its API"),
        ("record-jobs", "magenta", "anchors the record, daily at 06:10"),
        ("web-relay", "red", "its look-ups: names stripped here"),
        ("code-relay", "violet", "its code writer: by night, budgeted"),
    ]),
    "world": ("World PC, 16 GB", "setup world gpu --card 16gb", [
        ("world", "yellow", "the house, in Godot (GPU)"),
        ("asr", "aqua", "visitors' speech: Whisper large-v3"),
        ("people", "aqua", "the person-runner"),
        ("library", "yellow", "films, books and music"),
    ]),
    "gpu": ("GPU PC, 32 GB", "setup gpu gateway --card 32gb", [
        ("features", "aqua", "DINOv2-L, Whisper's encoder"),
        ("teacher", "aqua", "Qwen3.5-27B, in 4-bit"),
        ("gateway", "red", "+ searxng: its computer's web"),
        ("code-writer", "violet", "writes its code changes, at night"),
    ]),
}


def where_it_runs(theme: str) -> str:
    """The machines on the home network and their containers: the Spark (with its door),
    the world PC, the 32 GB GPU PC with the gateway and the code writer, the anchors'
    machine, a core shard, the phones, you, and the one way out to the internet."""
    s = Svg(960, 820, theme, "Where it runs",
            "Diagram of the machines on the home network, each running containers set up with ./hbp. The DGX "
            "Spark, 128 GB, runs life (the brain, 8.06 billion parameters with spark-max, its body and nights, "
            "on the GPU), writer (the research record's only writer, with no network), page (the research page), "
            "record-jobs (the daily anchor), web-relay (its computer's look-ups, names stripped on the Spark) and "
            "code-relay (the night's way to the writer of its code changes: by night only, within the owner's "
            "budget, names stripped); door (nginx) is the only way in from the home network, and the way out to "
            "its world, the anchors' machine and the gateway PC. The Spark has no internet once set up. The world "
            "PC, a 16 GB GPU PC, runs world (Godot: the house and the being's eyes), asr (visitors' speech, Whisper "
            "large-v3), people (the person-runner) and library. The 32 GB GPU PC runs features (DINOv2-L, "
            "Whisper's encoder), teacher (Qwen3.5-27B in 4-bit), gateway with SearXNG (its computer's read-only "
            "web) and code-writer (the owner's API key; at night it asks the Anthropic API for the code change "
            "the night chose): the only containers that reach the internet, answering the Spark alone over TLS "
            "with a pre-shared key. The anchors' machine keeps an append-only log of the record's anchors. A "
            "core shard, a second Spark on a direct cable, may train part of the workspace at night. Phones run "
            "the people's small models as apps. You visit with a browser and the Godot visit client.")
    s.card()
    s.heading("Where it runs", "Every part a container on your home network (./hbp and Docker Compose); only the gateway PC's web-net reaches the internet.")

    def machine(x, y, w, key, door=0):
        title, cmd, items = MACHINES[key]
        h = 52 + len(items) * 46
        s.rect(x, y, w, h, r=12, fill=s["panel"], stroke=s["stroke"], sw=1.2)
        s.text(x + 16, y + 30, title, size=17, weight=700)
        s.text(x + w - 16 - door, y + 30, cmd, size=13, fill=s["ink2"], anchor="end")
        for k, (name, hue, words) in enumerate(items):
            cy = y + 46 + k * 46
            cw = w - 32 - door
            s.rect(x + 16, cy, cw, 38, r=8, fill=s["card"], stroke=s["stroke"])
            s.rect(x + 17, cy + 8, 4, 22, r=2, fill=s.hue(hue))
            s.text(x + 30, cy + 24, name, size=14, weight=650)
            s.text(x + 128, cy + 24, words, size=13, fill=s["ink2"])
        return h

    hs = machine(24, 100, 516, "spark", door=86)
    # the door: the Spark's one way in from the home network, and its ways out: to its world, the
    # anchors' machine and its computer's gateway and code writer on the GPU PC
    dx, dy, dh = 454, 146, hs - 62
    s.rect(dx, dy, 70, dh, r=8, fill=s["card"], stroke=s["ink2"], sw=1.5)
    s.text(dx + 35, dy + 26, "door", size=14, weight=650, anchor="middle")
    s.lines(dx + 35, dy + 48, ["nginx:", "the only", "way in", "and out:", "its world,", "the", "anchors,",
                               "the", "gateway", "PC"], size=12, gap=16, anchor="middle")
    hw = machine(564, 100, 372, "world")
    gy0 = 100 + hw + 18
    hg = machine(564, gy0, 372, "gpu")
    # beyond: you, the anchors' machine, a core shard; the internet; the phones
    by, ry = 100 + hs + 46, gy0 + hg + 26
    s.box(24, by, 170, 112, "blue", "A core shard", ["a second Spark on", "the direct cable:", "part of the workspace,",
                                                    "trained at night"], dashed=True)
    s.box(206, by, 154, 112, "magenta", "Anchors' machine", ["an append-only log", "of the record's", "anchors"])
    s.box(372, by, 168, 112, None, "You", ["a browser: /mind and", "the research page;", "the visit client"], dashed=True)
    s.box(564, ry, 180, 112, "red", "The internet", ["only from web-net:", "search and pages;", "the Anthropic API,",
                                                    "by night"], dashed=True)
    s.box(756, ry, 180, 112, "aqua", "Phones, small PCs", ["the people's small", "models: apps, not", "containers"], dashed=True)
    # links: its world (ws), the GPU PC's hosts (TLS)
    s.line(524, 186, 562, 186, arrow=True)
    s.line(562, 206, 526, 206, arrow=True)
    s.text(543, 178, "ws", size=12, fill=s["ink2"], anchor="middle")
    hosts = gy0 + 70
    s.line(562, hosts, 526, hosts, arrow=True)
    s.text(543, hosts - 8, "TLS", size=12, fill=s["ink2"], anchor="middle")
    # the relays' requests, through the door, to the gateway and the code writer (TLS, the Spark alone)
    gate_y = gy0 + 46 + 2 * 46 + 19
    code_y = gy0 + 46 + 3 * 46 + 19
    out_y = dy + dh - 40
    s.path(f"M524,{out_y} L548,{out_y} L548,{code_y} L562,{code_y}", arrow=True)
    s.path(f"M548,{gate_y} L562,{gate_y}", arrow=True)
    s.text(543, out_y - 8, "TLS", size=12, fill=s["ink2"], anchor="middle")
    s.path(f"M654,{code_y + 19} L654,{ry - 2}", arrow=True)
    s.path(f"M936,170 L948,170 L948,{ry + 56} L938,{ry + 56}", arrow=True)
    s.text(940, ry - 8, "the people's minds", size=12, fill=s["ink2"], anchor="end")
    s.path(f"M470,{dy + dh} L470,{by - 14} L283,{by - 14} L283,{by - 2}", arrow=True)
    s.text(376, by - 20, "the daily anchor", size=12, fill=s["ink2"], anchor="middle")
    s.line(508, by - 2, 508, dy + dh + 2, arrow=True)
    s.path(f"M109,{100 + hs} L109,{by - 2}", dash="5 4", arrow=True)
    s.text(117, 100 + hs + 26, "the core link, at night", size=12, fill=s["ink2"])
    fy = ry + 148
    s.text(32, fy, "The Spark reaches its world, the anchors' machine and the gateway PC only through the door; the GPU PC's hosts",
           size=13, fill=s["ink2"])
    s.text(32, fy + 20, "and its web-net speak TLS with a pre-shared key; the world PC hears visitors through its own ASR host and asks the phones.",
           size=13, fill=s["ink2"])
    s.text(32, fy + 40, "Dashed: not a container, or not there until you add it. The names are deploy/compose.yaml's services.",
           size=13, fill=s["ink2"])
    s.legend(24, by + 144, [("blue", "the being")], gap=0)
    s.legend(24, by + 168, [("red", "the internet")], gap=0)
    s.legend(162, by + 144, [("aqua", "borrowed models")], gap=0)
    s.legend(162, by + 168, [("yellow", "its world")], gap=0)
    s.legend(330, by + 144, [("magenta", "its record")], gap=0)
    s.legend(330, by + 168, [("violet", "its code writer")], gap=0)
    return s.render()


# ---------------------------------------------------------------------------- how it remembers
def memory(theme: str) -> str:
    """How it remembers and knows who is there: what it lives, the people memory with its
    cues (a voice print, a face from a full-resolution crop, both through models on the GPU
    PC), its life memory, the episodes; what enters each moment; the night; forgetting."""
    data = brain_map_data()
    cfg = data["config"]
    recalled = cfg["workspace_memory_tokens"]
    count = {t["stream"]: int(t["count"]) for t in data["workspace_sequence"]}
    life = count["memory"] - recalled - 1
    s = Svg(960, 700, theme, "How it remembers, and knows who is there",
            "Diagram. What it lives (someone speaking, someone seen, a name heard or told, what it does, reads and "
            "watches) goes to three memories. The people memory knows who is there from the second meeting on, by "
            "a look-up, not training: a voice print from a speaker model on the GPU PC, a face from a crop of its "
            f"own eyes' full {cfg['image_size']}-pixel view through DINOv2 on the GPU PC, the look of their body and "
            "the name they gave, each against that person's stored views, with a threshold calibrated on the "
            "people it has met; when it is not sure, it is someone it does not know yet. Its life memory keeps "
            "every turn word for word, with who, when and where, and whether it was told or saw it; recall is by "
            "meaning, exact words, names, time and place. The episodic store keeps a moment's summary when an "
            f"event ends (surprise above its own 85th percentile), up to {cfg['episodic_capacity']:,} episodes. "
            f"Each moment {count['memory']} memory tokens enter the workspace: {recalled} recalled episodes, "
            f"{life} from its life memory (who it is with, moments it recalls), 1 from the narrative. At night "
            "the diary is written from its life memory and checked, the day is relived, and what it was told "
            "reaches its weights. A visitor who withdraws consent is forgotten.")
    s.card()
    s.heading("How it remembers, and knows who is there",
              "Knowing someone is a look-up, not training: from the second meeting on. Nothing it remembers "
              "leaves the house.")
    top = 104
    # middle: the three memories, as tall as their words
    mx, mw = 270, 384
    h1 = s.tbox(mx, top, mw, "blue", "Who is it? The people memory",
                "Each cue against every person's stored views (a voice tired and rested, a face in two lights), "
                "with a threshold calibrated on the people it has met. Not sure: someone it does not know yet.",
                h=208)
    cue_y = top + 112
    s.chips(mx + 14, cue_y, ["voice print", "face", "body's look", "name"], "blue", mx + mw - 14)
    s.para(mx + 14, cue_y + 48, f"The voice print and the face come from models on the GPU PC: a speaker model, "
           f"and DINOv2 on a crop of its own eyes' full {cfg['image_size']}-px view.", mw - 28, size=12, gap=16,
           fill=s["ink2"])
    y2 = top + h1 + 16
    h2 = s.tbox(mx, y2, mw, "blue", "Its life memory",
                "Every turn word for word, with who, when and where, told or seen; what it did, read and watched. "
                "Recalled by meaning, exact words and names, time, place and person.")
    y3 = y2 + h2 + 16
    h3 = s.tbox(mx, y3, mw, "blue", "Episodes (hippocampus)",
                "When surprise passes its own 85th percentile an event ends, and the moment's summary is written "
                f"to the store (up to {cfg['episodic_capacity']:,}).")
    bottom = y3 + h3
    # left: what it lives, into all three
    lx, lw = 24, 200
    lived = [("Someone speaks", "their words; their voice, when its sound reaches it"),
             ("Someone is seen", "their body's look; their face, turned towards it"),
             ("A name", "heard, or told: “I'm Ingrid”"),
             ("What it does", "where it is, what it did, read and watched, how it felt")]
    each = (bottom - top - 3 * 12) / 4
    bus = lx + lw + 22
    for k, (title, words) in enumerate(lived):
        y = top + k * (each + 12)
        s.tbox(lx, y, lw, "yellow", title, words, h=each)
        s.line(lx + lw, y + each / 2, bus, y + each / 2)
    s.line(bus, top + each / 2, bus, top + 3 * (each + 12) + each / 2)
    for y, h in ((top, h1), (y2, h2), (y3, h3)):
        s.line(bus, y + h / 2, mx - 2, y + h / 2, arrow=True)
    # right: into each moment, from all three (a bus, as on the left)
    rx, rw = 712, 224
    words = (f"{count['memory']} memory tokens in its workspace: {recalled} recalled episodes, the nearest to "
             f"this moment; {life} from its life memory: who it is with, and moments it recalls; 1 from the "
             "narrative, its slow story.")
    need = s.tbox_height(rw, "Into each moment", words)
    ry = (top + bottom) / 2 - need / 2
    s.tbox(rx, ry, rw, "violet", "Into each moment", words)
    bus2 = mx + mw + 26
    for y, h in ((top, h1), (y2, h2), (y3, h3)):
        s.line(mx + mw, y + h / 2, bus2, y + h / 2)
    s.line(bus2, top + h1 / 2, bus2, y3 + h3 / 2)
    s.line(bus2, ry + need / 2, rx - 2, ry + need / 2, arrow=True)
    # below: the night, and forgetting
    yb = bottom + 30
    hn = s.tbox(24, yb, 444, None, "At night",
                "The diary is written from its life memory, and every sentence checked against it; the day is "
                "relived; what it was told is consolidated into its weights.", mark=s.night_mark())
    hfg = s.tbox(492, yb, 444, "magenta", "Forgetting",
                 "A visitor who withdraws is forgotten: their words, name, voice prints and face views leave every "
                 "store and the record. What its weights already learned stays.")
    s.h = int(yb + max(hn, hfg) + 24)
    return s.render()


# ---------------------------------------------------------------------------- how it changes itself
def self_change(theme: str) -> str:
    """How it changes itself: the night's improve (aim, choose, keep or undo); a change to its
    code from the night through the code relay and the code writer to the Anthropic API and
    back to the gate, a process of its own (the life only asks it); what the gate decides; what
    it cannot change."""
    s = Svg(960, 776, theme, "How it changes itself",
            "Diagram. Every night the improve phase surveys it and aims at its weakest measured skill, chooses a "
            "means (practise it, write a helper, change its code, or tune its core: untried first, then what "
            "worked), and keeps it only if the target rose more than a control did, undoing it to the bit "
            "otherwise. A change to its code: on the Spark, the night chooses up to three files and asks for them "
            "whole; the code relay, by night only and within the owner's budget, strips names, emails and phone "
            "numbers and refuses a request carrying a participant's name; through the door, over TLS with a "
            "pre-shared key, the code writer on the gateway PC, holding the owner's API key, checks the request "
            "again and asks the Anthropic Messages API with the model the owner chose; the whole files come back "
            "and the night sends them, as a diff, to the gate: a process of its own, under an account of its own, "
            "the only one that may write its code (the life cannot write it, and only asks). The gate refuses a "
            "protected path by its own list and runs the whole test suite on a copy, contained. A change that "
            "passes is committed by the gate as Self-change, runs from the next start and is never pushed; it is "
            "measured the next night and undone, by the gate, if it made things worse. Every exchange is a "
            "sealed row in the research record. It cannot change the gate and the sandbox, how it is measured, "
            "its world and rewards, the code relay and writer, the keys to other machines, or the record, nor "
            "write a file of its code but through the gate.")
    s.card()
    s.heading("How it changes itself",
              "At night, for the weakness it measured. Every change tested, kept only if it helps, and undoable.")
    # 1: the night's improve
    y1, h1 = 104, 132
    s.tbox(24, y1, 280, None, "1  It aims",
           "improve, the night's last phase, surveys every skill it is measured on and aims at the weakest, "
           "with its reason in a sentence.", h=h1, mark=s.night_mark())
    s.tbox(340, y1, 280, "orange", "2  It chooses a means", "untried first, then what has worked", h=h1)
    s.chips(354, y1 + 64, ["practise it", "write a helper", "change its code", "tune its core"], "orange", 606)
    s.tbox(656, y1, 280, "violet", "3  Kept, or undone",
           "Kept only if the target rose more than a control did and nothing else it measured fell; otherwise "
           "undone, to the bit.", h=h1)
    s.line(304, y1 + h1 / 2, 338, y1 + h1 / 2, arrow=True)
    s.line(620, y1 + h1 / 2, 654, y1 + h1 / 2, arrow=True)
    # 2: a change to its code, out and back
    y2 = 286
    s.path(f"M412,{y1 + h1} L412,{y2 - 34} L134,{y2 - 34} L134,{y2 + 34}", arrow=True)
    s.text(152, y2 - 10, "A change to its code", size=17, weight=700)
    s.text(334, y2 - 10, "(by day, /improve's change is written by its own voice; the gate judges it the same)",
           size=13, fill=s["ink2"])
    s.rect(24, y2, 452, 196, r=12, fill=s["panel"], stroke=s["stroke"], sw=1.2)
    s.text(40, y2 + 24, "The Spark (no internet)", size=14, weight=650)
    s.rect(492, y2, 444, 196, r=12, fill=s["panel"], stroke=s["stroke"], sw=1.2)
    s.text(508, y2 + 24, "The gateway PC (web-net)", size=14, weight=650)
    bh = 150
    s.tbox(36, y2 + 36, 196, "blue", "The night", "chooses up to 3 of the files it may change, then asks for "
           "them written whole, with the weakness and its test results", h=bh, fill=s["card"])
    s.tbox(256, y2 + 36, 208, "violet", "Code relay", "by night only; your budget a night; names, emails and "
           "phones stripped; a participant's name refuses it; every exchange a sealed row", h=bh, fill=s["card"])
    s.tbox(504, y2 + 36, 200, "violet", "Code writer", "your API key, in its own file; checks paths, sizes and "
           "the protected set again, and your budget", h=bh, fill=s["card"])
    s.tbox(726, y2 + 36, 198, "red", "Anthropic Messages API", "the model you chose; an answer that did not "
           "finish, or broke the form, is discarded", h=bh, fill=s["card"], dashed=True)
    s.line(232, y2 + 80, 254, y2 + 80, arrow=True)
    s.line(464, y2 + 80, 502, y2 + 80, arrow=True)
    s.text(483, y2 + 72, "TLS", size=12, fill=s["ink2"], anchor="middle")
    s.line(704, y2 + 80, 724, y2 + 80, arrow=True)
    s.line(724, y2 + 140, 706, y2 + 140, arrow=True)
    s.line(502, y2 + 140, 466, y2 + 140, arrow=True)
    s.line(254, y2 + 140, 234, y2 + 140, arrow=True)
    s.text(483, y2 + 132, "files", size=12, fill=s["ink2"], anchor="middle")
    # 3: the gate
    y3 = 528
    s.path(f"M134,{y2 + 186} L134,{y3 - 2}", arrow=True)
    s.text(142, y2 + 214, "the files, as a diff, over its socket", size=12, fill=s["ink2"])
    s.tbox(24, y3, 320, "violet", "The gate's own process",
           "Its own account, the only one that may write its code; the life only asks. A protected path refused "
           "by its own list; the whole suite run on a copy, contained.", h=124)
    s.tbox(396, y3, 250, "green", "Kept", "committed by the gate as Self-change; it runs from the next start; "
           "never pushed", h=124)
    s.tbox(680, y3, 256, None, "The next night", "measured; undone by the gate if it made things worse (or "
           "/changes undo ID)", h=124, mark=s.night_mark())
    s.line(344, y3 + 62, 394, y3 + 62, arrow=True)
    s.line(646, y3 + 62, 678, y3 + 62, arrow=True)
    s.text(369, y3 + 54, "all pass", size=12, fill=s["ink2"], anchor="middle")
    # what it cannot change
    y4 = 682
    s.text(32, y4 + 18, "Out of its reach:", size=14, weight=650)
    s.chips(168, y4, ["the gate and the sandbox", "how it is measured", "its world and its rewards",
                      "the code relay and writer", "the keys to your machines", "the record",
                      "a file of its code, but through the gate"], "violet", 936)
    return s.render()


# ---------------------------------------------------------------------------- safety and privacy
def safety(theme: str) -> str:
    """Safety and privacy: what leaves the house (its computer's read-only look-ups; the code
    writer, by night), the record's one writer, consent and forgetting, the gate."""
    s = Svg(960, 560, theme, "Safety and privacy",
            "Diagram. The being's container has no route to the internet. Two things leave the house, both from "
            "the gateway PC: its computer's look-ups, through a read-only web gateway that searches and reads pages "
            "with names stripped and records every look-up; and, at night only, the code writer's requests, which "
            "carry the code a change is for, its test output and the weakness, sanitised, within the owner's "
            "budget, every exchange recorded. The research record is written only by its writer, which has no "
            "network; every row is chained by hash to the one before and the chain is anchored daily on another "
            "machine. Visitors consent first (the consent text says what is kept); a visitor who withdraws is "
            "forgotten: their words and name become [forgotten], and only a salted fingerprint of their name is "
            "kept, to turn them away by name. A change the being makes to its own code passes the gate; it cannot "
            "change the gate, how it is measured, the record or the keys.")
    s.card()
    s.heading("Safety and privacy", "What leaves the house, who writes its record, what visitors agree to, and what it cannot change.")
    y = 106
    s.box(24, y, 210, 128, "blue", "The being", ["its container: no route", "to the internet; its", "world only through",
                                                 "the door"])
    s.box(270, y, 210, 128, "red", "Its computer's gateway", ["search and read pages,", "read-only; names", "stripped; every look-up",
                                                              "in its record"])
    s.box(516, y, 162, 290, "red", "The internet", ["only from the", "gateway PC's", "web-net, behind", "a firewall that",
                                                    "refuses the", "house"], dashed=True)
    s.line(234, y + 64, 268, y + 64, arrow=True)
    s.line(480, y + 64, 514, y + 64, arrow=True)
    yc = y + 162
    s.box(24, yc, 210, 128, None, "Its night's improve", ["a change to its code:", "the files it chose,", "its test results,",
                                                          "the weakness"])
    s.rect(25, yc + 10, 4, 108, r=2, fill=s.night_mark())
    s.box(270, yc, 210, 128, "violet", "The code writer", ["by night only, your budget;", "names, emails, phones",
                                                           "out first; every exchange", "in its record"])
    s.line(234, yc + 64, 268, yc + 64, arrow=True)
    s.line(480, yc + 64, 514, yc + 64, arrow=True)
    s.box(722, y, 214, 128, "magenta", "The record's writer", ["the only writer; no", "network; every row",
                                                               "chained by hash,", "anchored daily elsewhere"])
    s.path(f"M234,{y + 20} L252,{y + 20} L252,{y - 14} L829,{y - 14} L829,{y - 2}", arrow=True)
    s.rect(560, y - 24, 260, 20, r=6, fill=s["card"])
    s.text(690, y - 10, "a socket: it adds rows; the writer chains them", size=12, fill=s["ink2"], anchor="middle")
    s.box(722, yc, 214, 128, "violet", "The gate", ["a change to its own code", "is tested on a copy and",
                                                    "kept only if all passes;", "it cannot change the gate,",
                                                    "the measures or the keys"])
    s.line(678, yc + 64, 720, yc + 64, arrow=True)
    s.text(699, yc + 56, "files", size=12, fill=s["ink2"], anchor="middle")
    y2 = 444
    s.box(24, y2, 440, 92, "magenta", "Visitors consent first", ["the consent text says what is kept: words, and only",
                                                              "with consent their voice and face; tick what you agree to"])
    s.box(496, y2, 440, 92, "magenta", "Withdraw, and be forgotten", ["your words and name become [forgotten]; a salted",
                                                                       "fingerprint of your name is kept, only to turn you",
                                                                       "away by name"])
    s.line(464, y2 + 46, 494, y2 + 46, arrow=True)
    return s.render()


PICTURES = {"day": day, "night": night, "how-it-works": how_it_works, "brain": brain, "memory": memory,
            "self-change": self_change, "growing-up": growing_up, "where-it-runs": where_it_runs,
            "safety": safety}


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Write every picture in both themes beside this file; with ``--png DIR``, also PNGs of
    them at 2x in DIR (Playwright and Chromium, through node), to look at before committing."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--png", default="", help="a folder for PNGs of the pictures, at 2x")
    parser.add_argument("names", nargs="*", help="only these pictures (default: all of them)")
    args = parser.parse_args(argv)
    written = []
    for name, draw in PICTURES.items():
        if args.names and name not in args.names:
            continue
        for theme in THEMES:
            path = HERE / f"{name}-{theme}.svg"
            path.write_text(draw(theme), encoding="utf-8")
            written.append(path)
            print(path.relative_to(ROOT), path.stat().st_size, "bytes")
    if args.png:
        folder = Path(args.png)
        folder.mkdir(parents=True, exist_ok=True)
        copies = [Path(shutil.copy(path, folder / path.name)) for path in written]
        for png in render_png(copies):
            print(png)


if __name__ == "__main__":
    main()
