"""Draw the README's illustrations: plain SVG, one light and one dark file each.

    python docs/img/make_illustrations.py          # writes docs/img/*-light.svg and *-dark.svg

Each picture is written out here box by box, in plain coordinates (a 960-wide canvas), so
a change is a change to a line below: a container renamed, a phase added, a time moved.
The files have no scripts, no fonts or images from elsewhere, and a system font stack;
the README shows the light or the dark one with ``<picture>`` and ``prefers-color-scheme``.

Colour says what kind of thing a box is, always beside words that say it too. The hues are
the validated reference palette (the dataviz method: light and dark steps of the same
eight hues, checked for colour-vision deficiency and contrast); text is always in the
text inks, never in a hue.

| Picture | What it shows | From |
|---|---|---|
| ``day`` | A day in its life: the household's day and its night | ``world/household.json``, ``docs/night.md`` |
| ``how-it-works`` | Senses in, the self in the middle, the Mind, actions out, the night | ``docs/architecture.md`` |
| ``growing-up`` | Two accelerated days, real time, the milestones it is measured for | ``docs/setup.md``, ``docs/research/milestones.md`` |
| ``where-it-runs`` | The machines and their containers | ``docs/setup.md`` (the containers: ``deploy/compose.yaml``) |
| ``safety`` | No internet but the gateway, the record's writer, consent and forgetting, the gate | ``docs/computer.md``, ``docs/research/consent.md``, ``docs/self-change.md`` |
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
FONT = '-apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans", Helvetica, Arial, sans-serif'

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
    """A picture written as SVG, in one theme."""

    def __init__(self, width: int, height: int, theme: str, title: str, desc: str):
        self.w, self.h, self.theme = width, height, theme
        self.t = THEMES[theme]
        self.out: List[str] = []
        self.title, self.desc = title, desc

    # colours
    def hue(self, name: str) -> str:
        return HUES[name][0 if self.theme == "light" else 1]

    def __getitem__(self, key: str) -> str:
        return self.t[key]

    # shapes
    def rect(self, x, y, w, h, r=8, fill="none", stroke=None, sw=1.0, dash=None, opacity=None, extra=""):
        a = f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{r:g}" fill="{fill}"'
        if stroke:
            a += f' stroke="{stroke}" stroke-width="{sw:g}"'
        if dash:
            a += f' stroke-dasharray="{dash}"'
        if opacity is not None:
            a += f' fill-opacity="{opacity:g}"'
        self.out.append(a + extra + "/>")

    def text(self, x, y, s, size=14, weight=400, fill=None, anchor="start", italic=False):
        style = f' font-weight="{weight}"' if weight != 400 else ""
        style += ' font-style="italic"' if italic else ""
        self.out.append(f'<text x="{x:g}" y="{y:g}" font-size="{size:g}"{style} fill="{fill or self["ink"]}"'
                        f' text-anchor="{anchor}">{escape(s)}</text>')

    def lines(self, x, y, items: Sequence[str], size=13, gap=17, fill=None, weight=400, anchor="start"):
        for i, s in enumerate(items):
            self.text(x, y + i * gap, s, size=size, fill=fill or self["ink2"], weight=weight, anchor=anchor)

    def line(self, x1, y1, x2, y2, stroke=None, sw=1.5, dash=None, arrow=False):
        a = (f'<line x1="{x1:g}" y1="{y1:g}" x2="{x2:g}" y2="{y2:g}" stroke="{stroke or self["line"]}"'
             f' stroke-width="{sw:g}"')
        if dash:
            a += f' stroke-dasharray="{dash}"'
        if arrow:
            a += ' marker-end="url(#arrow)"'
        self.out.append(a + "/>")

    def path(self, d, stroke=None, sw=1.5, dash=None, arrow=False, fill="none"):
        a = f'<path d="{d}" fill="{fill}" stroke="{stroke or self["line"]}" stroke-width="{sw:g}"'
        if dash:
            a += f' stroke-dasharray="{dash}"'
        if arrow:
            a += ' marker-end="url(#arrow)"'
        a += ' stroke-linejoin="round" stroke-linecap="round"'
        self.out.append(a + "/>")

    def raw(self, s: str):
        self.out.append(s)

    # pieces
    def card(self):
        self.rect(0.5, 0.5, self.w - 1, self.h - 1, r=14, fill=self["card"], stroke=self["stroke"])

    def heading(self, title: str, subtitle: str, x=32, y=46):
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

    def chip(self, x, y, w, label, hue: str, dashed=False, h=26):
        self.rect(x, y, w, h, r=h / 2, fill=self.hue(hue), opacity=self["tint"], stroke=self.hue(hue),
                  dash="4 3" if dashed else None, sw=1.2)
        self.text(x + w / 2, y + h / 2 + 4.5, label, size=13, anchor="middle")

    def legend(self, x, y, items: Sequence[Tuple[str, str]], gap=24):
        """Swatches with their words, left to right; returns where it ended."""
        for hue, label in items:
            self.rect(x, y - 10, 12, 12, r=3, fill=self.hue(hue))
            self.text(x + 18, y, label, size=13, fill=self["ink2"])
            x += 18 + len(label) * 6.9 + gap
        return x

    def render(self) -> str:
        defs = (f'<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7"'
                f' orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{self["line"]}"/></marker>'
                f'<pattern id="asleep" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
                f'<rect width="6" height="6" fill="{self["panel"]}"/><line x1="0" y1="0" x2="0" y2="6"'
                f' stroke="{self["line"]}" stroke-width="2"/></pattern></defs>')
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
                f'viewBox="0 0 {self.w} {self.h}" role="img" aria-labelledby="t d">'
                f'<title id="t">{escape(self.title)}</title><desc id="d">{escape(self.desc)}</desc>'
                f'<style>text{{font-family:{FONT};}}</style>')
        return "\n".join([head, defs] + self.out + ["</svg>"]) + "\n"


# ---------------------------------------------------------------------------- a day in its life
#: Hours on the day's axis run from 05:00 (it wakes) to 05:00 the next morning.
DAY_START = 5.0
DAY_X0, DAY_X1 = 178.0, 928.0


def hx(hour: float) -> float:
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

NIGHT = [
    ("diary", "", ["the day, written from", "its life memory"]),
    ("relive", "", ["the day, replayed", "through the world"]),
    ("consolidate", "20%", ["what it was told,", "into its weights"]),
    ("practice", "25%", ["checkable questions,", "then the right answers"]),
    ("connect", "25%", ["new connections where", "the day says they help"]),
    ("tune", "15%", ["trains its core,", "or grows it a layer"]),
    ("improve", "15%", ["its weakest skill; a change", "to its code, through the gate"]),
    ("measure and save", "", ["the last 15 minutes,", "kept for it"]),
]


def day(theme: str) -> str:
    s = Svg(960, 750, theme, "A day in its life",
            "A 24-hour timeline of the being's day in its house in Oslo, from 05:00 to 05:00: it wakes at "
            "05:00 and lives in the house; Marit brings fresh bread at 07:30, works in the garden, lights the "
            "fire at 16:45 and locks up at 20:45; Tobias comes after school at 15:30 and watches a film at "
            "17:15; Ingrid visits at 11:00 and has coffee from 16:30; Nora has tea at 05:00, works in town from "
            "08:30, cooks dinner at 17:30 and sleeps on the sofa bed from 01:00. The lamps are lit when the "
            "rooms are dark, from about four on a January afternoon. The being goes to bed at 01:00, and "
            "its night runs until 05:00: diary, relive, consolidate, practice, connect, tune, improve, "
            "then every change is checked, kept or undone.")
    s.card()
    s.heading("A day in its life",
              "The house's clock (Oslo), on 21 January. The household's days: world/household.json; its night: docs/night.md.")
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
            s.out.append(f'<circle cx="{x:g}" cy="{bar:g}" r="3.2" fill="{s["panel"]}" stroke="{s["ink"]}" stroke-width="1.2"/>')
            s.text(x - 3, bar - 12 if where == "above" else bar + 22, words, size=13,
                   fill=s["ink"] if where == "above" else s["ink2"])
    # the night, below: what runs while it sleeps
    ny = 480
    s.path(f"M{hx(27):g},{bottom - 4:g} L{hx(27):g},{ny - 6:g}", arrow=True)
    s.text(32, ny + 14, "The night, 01:00–05:00: it sleeps, and learns from the day", size=17, weight=700)
    s.text(32, ny + 36, "Each phase gets its share of the time left. Every change is measured that night,"
           " and kept or undone before 05:00.", size=13, fill=s["ink2"])
    cw, ch, gx, gy = 215, 82, 12, 12
    for k, (phase, share, words) in enumerate(NIGHT):
        cx = 32 + (k % 4) * (cw + gx)
        cy = ny + 52 + (k // 4) * (ch + gy)
        s.rect(cx, cy, cw, ch, r=10, fill=s["panel"], stroke=s["stroke"])
        s.rect(cx + 1, cy + 10, 4, ch - 20, r=2, fill=s["night"] if theme == "light" else "#7d93b8")
        s.text(cx + 14, cy + 25, f"{k + 1}  {phase}", size=15, weight=650)
        if share:
            s.text(cx + cw - 12, cy + 25, share, size=13, fill=s["ink2"], anchor="end")
        s.lines(cx + 14, cy + 47, words, size=13, gap=18)
    s.legend(32, 732, [("blue", "the being"), ("aqua", "Marit"), ("orange", "Tobias"), ("violet", "Ingrid"),
                       ("yellow", "Nora")], gap=18)
    s.text(928, 732, "solid: in the house · dashed: away · hatched: asleep", size=13, fill=s["ink2"], anchor="end")
    return s.render()


# ---------------------------------------------------------------------------- how it works
def how_it_works(theme: str) -> str:
    s = Svg(960, 700, theme, "How it works",
            "Diagram. The house in Oslo (the world: the household, and you visiting) gives it what it sees and "
            "hears; borrowed, frozen senses (DINOv2 for sight, Whisper's encoder for hearing) turn that into "
            "features; its brain, grown and trained (workspace, memory, prediction, drives, language inherited "
            "from Qwen3.5-2B, and the measured self: interoception, feelings, confidence, agency, its body), "
            "passes its state to the Mind, which decides each turn: attend, recall, think, ask, consult, use a "
            "tool, read or report; its motor cortex moves its body. What it does goes back into the world. A "
            "frozen teacher, Qwen3.5-9B, gives it language from day one. Everything it lives goes into its life "
            "memory; every night 01:00 to 05:00 it learns from the day, and a change to its own code passes "
            "through the gate: tested on a copy, kept only if every test passes, reversible.")
    s.card()
    s.heading("How it works", "Borrowed senses in; a grown self in the middle that decides; actions out. At night it learns from the day.")
    # row 2: the world, its senses, its brain, the Mind
    y, h = 150, 270
    s.box(24, y, 176, h, "yellow", "Its world", ["a house in Oslo:", "Godot, or the fast", "reference world", "",
                                                  "Marit, Tobias,", "Ingrid and Nora", "", "you and researchers,", "visiting"])
    s.box(228, y, 170, h, "aqua", "Senses, borrowed", ["sight: DINOv2", "hearing: Whisper's", "encoder", "",
                                                         "frozen: never", "trained, on the", "GPU PC", "",
                                                         "+ its body: needs,", "touch, where it is"])
    bx, bw = 426, 262
    s.box(bx, y, bw, h, "blue", "Its brain, grown", ["workspace · memory · prediction", "drives · association",
                                                       "language: it may start from", "Qwen3.5-2B's layers"])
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
    s.box(228, r3, 170, h3, "aqua", "Teacher", ["Qwen3.5-9B, frozen:", "language from day one"])
    s.path(f"M398,{r3 + 30} L446,{r3 + 30} L446,{y + h + 2}", dash="5 4", arrow=True)
    s.box(516, r3, 172, h3, "blue", "Its life memory", ["all it heard, said", "and did, and who", "said it"])
    s.line(602, y + h, 602, r3 - 2, arrow=True)
    s.box(716, r3, 220, h3, "aqua", "What it may reach for", ["advisers: models it consults", "its computer: the web, read-only"])
    s.path(f"M936,{y + 80} L948,{y + 80} L948,{r3 + 46} L938,{r3 + 46}", arrow=True)
    # row 4: the night and the gate
    r4, h4 = 562, 110
    s.box(228, r4, 460, h4, None, "Every night, 01:00–05:00", ["diary · relive · consolidate · practice · connect · tune · improve",
                                                                 "each change kept only if what it knew got no worse"])
    s.rect(229, r4 + 10, 4, h4 - 20, r=2, fill=s["night"] if theme == "light" else "#7d93b8")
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
        ("life", "blue", "the brain (8B: spark-max), its nights"),
        ("writer", "magenta", "the record's only writer; no network"),
        ("page", "magenta", "the research page and its API"),
        ("record-jobs", "magenta", "anchors the record, daily at 06:10"),
        ("web-relay", "red", "names stripped here; asks the gateway PC"),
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
    ]),
}


def where_it_runs(theme: str) -> str:
    s = Svg(960, 760, theme, "Where it runs",
            "Diagram of the machines on the home network, each running containers set up with ./hbp. The DGX "
            "Spark, 128 GB, runs life (the brain, 8 billion parameters with spark-max, its body and nights, on "
            "the GPU), writer (the research record's only writer, with no network), page (the research page), "
            "record-jobs (the daily anchor) and web-relay (its computer's way to the gateway: names stripped on the "
            "Spark); door (nginx) is the only way in from the home network, and the way out to its world, the "
            "anchors' machine and the gateway. The world PC, a 16 GB GPU PC, runs world (Godot: the house and the "
            "being's eyes), asr (visitors' speech, Whisper large-v3), people (the person-runner) and library. The "
            "32 GB GPU PC runs features (DINOv2-L, Whisper's encoder), teacher (Qwen3.5-27B in 4-bit), and gateway "
            "with SearXNG (its computer's read-only web, the only containers that reach the internet, answering the "
            "Spark alone over TLS with a pre-shared key). The anchors' machine keeps an append-only log of the "
            "record's anchors. Phones run the people's small models as apps. You visit with a browser and the "
            "Godot visit client.")
    s.card()
    s.heading("Where it runs", "Every part a container on your home network (./hbp and Docker Compose); only its computer's gateway reaches the internet.")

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
    # anchors' machine and its computer's gateway on the GPU PC
    dx, dy, dh = 454, 146, hs - 62
    s.rect(dx, dy, 70, dh, r=8, fill=s["card"], stroke=s["ink2"], sw=1.5)
    s.text(dx + 35, dy + 26, "door", size=14, weight=650, anchor="middle")
    s.lines(dx + 35, dy + 48, ["nginx:", "the only", "way in", "and out:", "its world,", "the", "anchors,",
                               "its web"], size=12, gap=16, anchor="middle")
    hw = machine(564, 100, 372, "world")
    hg = machine(564, 100 + hw + 18, 372, "gpu")
    # beyond: the internet, the anchors' machine, you; the phones
    by, ry = 100 + hs + 46, 100 + hw + 18 + hg + 26
    s.box(24, by, 170, 96, None, "All on one machine", ["./hbp setup all: the", "machines' containers", "together"])
    s.box(206, by, 154, 96, "magenta", "Anchors' machine", ["an append-only log", "of the record's", "anchors"])
    s.box(372, by, 168, 96, None, "You", ["a browser: /mind and", "the research page;", "the visit client"], dashed=True)
    s.box(564, ry, 180, 96, "red", "The internet", ["reached only by the", "gateway, through its", "own firewall"], dashed=True)
    s.box(756, ry, 180, 96, "aqua", "Phones, small PCs", ["the people's small", "models: apps, not", "containers"], dashed=True)
    # links
    s.line(524, 186, 562, 186, arrow=True)
    s.line(562, 206, 526, 206, arrow=True)
    s.text(543, 178, "ws", size=12, fill=s["ink2"], anchor="middle")
    gy = 100 + hw + 18 + 70
    s.line(562, gy, 526, gy, arrow=True)
    s.text(543, gy - 8, "TLS", size=12, fill=s["ink2"], anchor="middle")
    # the web relay's look-ups, through the door, to the gateway on the GPU PC (TLS, the Spark alone)
    gx = 100 + hw + 18 + 46 + 2 * 46 + 19
    s.path(f"M524,{dy + dh - 12} L548,{dy + dh - 12} L548,{gx} L562,{gx}", arrow=True)
    s.text(552, gx + 16, "TLS", size=12, fill=s["ink2"])
    s.path(f"M654,{gx + 19} L654,{ry - 2}", arrow=True)
    s.path(f"M936,170 L948,170 L948,{ry + 48} L938,{ry + 48}", arrow=True)
    s.text(940, ry - 8, "the people's minds", size=12, fill=s["ink2"], anchor="end")
    s.path(f"M470,{dy + dh} L470,{by - 14} L283,{by - 14} L283,{by - 2}", arrow=True)
    s.text(376, by - 20, "the daily anchor", size=12, fill=s["ink2"], anchor="middle")
    s.line(508, by - 2, 508, dy + dh + 2, arrow=True)
    fy = ry + 126
    s.text(32, fy, "The Spark reaches its world, the anchors' machine and its computer's gateway only through the door; the GPU PC's hosts",
           size=13, fill=s["ink2"])
    s.text(32, fy + 20, "and its gateway speak TLS with a pre-shared key; the world PC hears visitors through its own ASR host and asks the phones.",
           size=13, fill=s["ink2"])
    s.text(32, fy + 40, "Dashed: not a container. The names are deploy/compose.yaml's services. After set-up, only the gateway keeps the internet.",
           size=13, fill=s["ink2"])
    s.legend(24, by + 128, [("blue", "the being")], gap=0)
    s.legend(24, by + 152, [("red", "the internet")], gap=0)
    s.legend(162, by + 128, [("aqua", "borrowed models")], gap=0)
    s.legend(162, by + 152, [("yellow", "its world")], gap=0)
    s.legend(330, by + 128, [("magenta", "its record")], gap=0)
    return s.render()


# ---------------------------------------------------------------------------- safety and privacy
def safety(theme: str) -> str:
    s = Svg(960, 440, theme, "Safety and privacy",
            "Diagram. The being's container has no route to the internet: its one way out is its computer's "
            "read-only web gateway, which searches and reads pages with names stripped and records every look-up. "
            "The research record is written only by its writer, which has no network; every row is chained by hash "
            "to the one before and the chain is anchored daily on another machine. Visitors consent first "
            "(consent text v2 says what is kept); a visitor who withdraws is forgotten: their words and name become "
            "[forgotten], and only a salted fingerprint of their name is kept, to turn them away by name. A change "
            "the being makes to its own code passes the gate; it cannot change the gate, how it is measured, the "
            "record or the keys.")
    s.card()
    s.heading("Safety and privacy", "What it can reach, who writes its record, what visitors agree to, and what it cannot change.")
    y = 106
    s.box(24, y, 210, 128, "blue", "The being", ["its container: no route", "to the internet; its", "world only through", "the door"])
    s.box(270, y, 210, 128, "red", "Its computer's gateway", ["search and read pages,", "read-only; names", "stripped; every look-up", "in its record"])
    s.box(516, y, 180, 128, "red", "The internet", ["behind a firewall", "that refuses the", "house"], dashed=True)
    s.line(234, y + 64, 268, y + 64, arrow=True)
    s.line(480, y + 64, 514, y + 64, arrow=True)
    s.box(722, y, 214, 128, "magenta", "The record's writer", ["the only writer; no", "network; every row", "chained by hash,", "anchored daily elsewhere"])
    s.path(f"M129,{y + 128} L129,{y + 150} L829,{y + 150} L829,{y + 130}", arrow=True)
    s.rect(320, y + 140, 320, 20, r=6, fill=s["card"])
    s.text(480, y + 155, "a socket: it adds rows; the writer stamps and chains them", size=12, fill=s["ink2"], anchor="middle")
    y2 = 284
    s.box(24, y2, 300, 128, "magenta", "Visitors consent first", ["the consent text (v2) says what is kept:",
                                                               "words, and only with consent their voice", "and face; tick what you agree to"])
    s.box(340, y2, 300, 128, "magenta", "Withdraw, and be forgotten", ["your words and name become [forgotten];",
                                                                        "a salted fingerprint of your name is kept,", "only to turn you away by name"])
    s.box(656, y2, 280, 128, "violet", "The gate", ["a change to its own code is tested on", "a copy and kept only if all passes;",
                                                  "it cannot change the gate, how it is", "measured, the record or the keys"])
    s.line(324, y2 + 64, 338, y2 + 64, arrow=True)
    return s.render()


PICTURES = {"day": day, "how-it-works": how_it_works, "growing-up": growing_up, "where-it-runs": where_it_runs,
            "safety": safety}


def main() -> None:
    for name, draw in PICTURES.items():
        for theme in THEMES:
            path = HERE / f"{name}-{theme}.svg"
            path.write_text(draw(theme), encoding="utf-8")
            print(path.relative_to(HERE.parent.parent), path.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
