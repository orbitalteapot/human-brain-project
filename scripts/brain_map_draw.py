"""Draw the brain's map from ``scripts/brain_map.py``'s JSON: plain SVG, light and dark.

    python scripts/brain_map.py --preset spark-donor --out docs/img/     # maps the brain, draws all five
    python scripts/brain_map_draw.py                                     # redraws from docs/img/brain-map.json
    python scripts/brain_map_draw.py anatomy --png /tmp/pics             # one picture, and PNGs of it at 2x

Five pictures, each a light and a dark file:

| Picture | What it shows |
|---|---|
| ``brain-map-perception`` | the world and the frozen senses, the senses' cortex, the thalamus, and every stream entering the workspace, as the workspace's token sequence |
| ``brain-map-mind`` | from the workspace on: memory, the narrative, prediction, the self, drives, choosing, speaking and the motor cortex; what carries to the next moment; the instruments; the night's pathways |
| ``brain-map-block`` | inside one block of the workspace (both kinds the donor has) and the grown block, every matrix with its shape |
| ``brain-map-parameters`` | where the parameters are, region by region, grown, inherited and frozen, for two presets |
| ``brain-anatomy`` | the brain drawn as a human brain, from the side and cut down the middle: every region at the place it stands for, every connection as a tract (``scripts/brain_anatomy_draw.py``); ``brain-anatomy-narrow`` is the same with one view above the other, for a phone |

Every number and shape is read from the JSON; the positions are written here. An arrow
stands for the traced connections between two nodes (``data-pairs`` names them), and its
label is the shape one of them carries for one moment of one being. Nothing is fetched,
nothing runs: no scripts, a system font stack, colour always beside words that say it too.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from xml.sax.saxutils import escape, quoteattr

FONT = '-apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans", Helvetica, Arial, sans-serif'
W = 1280

#: The validated reference palette (``docs/img/make_illustrations.py``): light and dark steps.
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
THEMES = {
    "light": {"card": "#f6f8fa", "panel": "#ffffff", "stroke": "#d1d9e0", "ink": "#1f2328",
              "ink2": "#59636e", "line": "#818b98", "tint": 0.13, "band": "#eef1f4"},
    "dark": {"card": "#151b23", "panel": "#0d1117", "stroke": "#3d444d", "ink": "#f0f6fc",
             "ink2": "#9198a1", "line": "#7d8590", "tint": 0.22, "band": "#1b222c"},
}
#: What a box is, by colour (always written beside it too).
KIND_HUE = {"grown": "aqua", "inherited": "violet", "frozen": "orange", "store": "blue",
            "process": "yellow", "instrument": "magenta", "world": None, "matrix": "violet"}
#: How a line is drawn: this moment, carried to the next, top-down, an instrument or training.
LINE_STYLE = {"data": (None, None), "next": ("blue", "7 5"), "topdown": ("magenta", "7 5"),
              "instrument": ("orange", "2 4"), "training": ("orange", "2 4")}

# Advance widths per 1000 units: the wider of Liberation Sans (Arial's metrics) and Inter,
# glyph by glyph, so text is measured as wide as the fonts a viewer is likely to have draw
# it, and wrapped before it can overflow.
_CHARS = (' !"#$%&\'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnop'
          'qrstuvwxyz{|}~×·→←↔≤≥−⊙σθ√…’“”–—°▸◂⟲∑βλ')
_REGULAR = [281, 288, 466, 633, 642, 982, 667, 300, 365, 365, 501, 662, 288, 460, 288, 360, 631, 556,
            610, 618, 646, 608, 620, 566, 619, 620, 288, 302, 662, 662, 662, 556, 1015, 690, 667, 730,
            722, 667, 611, 778, 743, 278, 571, 672, 565, 903, 753, 778, 667, 778, 722, 667, 646, 744,
            690, 985, 682, 679, 629, 365, 360, 365, 471, 556, 333, 562, 612, 571, 612, 583, 370, 613,
            591, 242, 242, 549, 242, 876, 591, 600, 612, 612, 376, 528, 327, 591, 562, 818, 546, 562,
            552, 426, 333, 426, 662, 662, 333, 1000, 1000, 1341, 662, 662, 662, 750, 624, 621, 629,
            1000, 261, 440, 440, 556, 1000, 456, 750, 750, 750, 713, 596, 642]
_BOLD = [278, 338, 552, 649, 655, 1016, 722, 339, 377, 377, 559, 679, 334, 468, 334, 388, 674, 556,
         630, 646, 676, 639, 649, 582, 651, 649, 334, 343, 679, 679, 679, 611, 1016, 747, 722, 740, 722,
         667, 611, 778, 747, 281, 584, 722, 611, 932, 762, 778, 667, 778, 722, 667, 667, 732, 747,
         1038, 738, 731, 664, 377, 388, 377, 584, 556, 365, 581, 630, 588, 630, 596, 398, 632, 623,
         278, 278, 580, 278, 913, 623, 613, 630, 630, 407, 560, 366, 623, 600, 850, 580, 602, 573, 469,
         372, 469, 679, 679, 334, 1000, 1000, 1341, 679, 679, 679, 750, 684, 627, 669, 1002, 311, 540,
         532, 556, 1000, 459, 750, 750, 750, 739, 610, 683]
_WIDTH = {False: dict(zip(_CHARS, _REGULAR)), True: dict(zip(_CHARS, _BOLD))}
#: The slack every measured width is given beyond that.
SLACK = 1.03


def tw(text: str, size: float, bold: bool = False) -> float:
    """The width ``text`` takes at ``size`` px, with slack."""
    table = _WIDTH[bool(bold)]
    return sum(table.get(c, 600) for c in text) * size / 1000.0 * SLACK


def wrap(text: str, width: float, size: float, bold: bool = False) -> List[str]:
    """``text`` in lines no wider than ``width`` (breaking at spaces, then at '·')."""
    lines: List[str] = []
    for paragraph in str(text).split("\n"):
        words = paragraph.split(" ")
        line = ""
        for word in words:
            trial = word if not line else line + " " + word
            if tw(trial, size, bold) <= width or not line:
                line = trial
            else:
                lines.append(line)
                line = word
        lines.append(line)
    return [line for line in lines if line.strip()] or [""]


def fit(text: str, width: float, size: float, bold: bool = False) -> str:
    """``text`` cut with an ellipsis to fit ``width``."""
    if tw(text, size, bold) <= width:
        return text
    while text and tw(text + "…", size, bold) > width:
        text = text[:-1]
    return text.rstrip(" ,·(") + "…"


def count(n: Optional[float]) -> str:
    """4.08B, 949.2M, 30,720."""
    if n is None:
        return "?"
    n = float(n)
    if n >= 1e9:
        return f"{n / 1e9:.2f}B"
    if n >= 1e6:
        return f"{n / 1e6:.1f}M"
    if n >= 1e4:
        return f"{n / 1e3:.1f}k"
    return f"{int(n):,}"


def dims(shape: Sequence[int]) -> str:
    """``[12, 2048]`` as ``12 × 2048``; a scalar as ``1``."""
    if not shape:
        return "1"
    return " × ".join(f"{int(d):,}" if int(d) >= 10000 else str(int(d)) for d in shape)


# ------------------------------------------------------------------------------ the canvas
class Box:
    """A box's name and place on the canvas, so lines can be drawn to its sides."""

    def __init__(self, name: str, x: float, y: float, w: float, h: float):
        self.name, self.x, self.y, self.w, self.h = name, x, y, w, h

    @property
    def cx(self) -> float:
        """The x of its centre."""
        return self.x + self.w / 2

    @property
    def bottom(self) -> float:
        """The y of its bottom edge."""
        return self.y + self.h

    @property
    def right(self) -> float:
        """The x of its right edge."""
        return self.x + self.w

    def at(self, side: str, along: float = 0.5) -> Tuple[float, float]:
        """A point on a side: ``along`` is a fraction of it, or pixels from its start if > 1."""
        span = self.w if side in ("top", "bottom") else self.h
        offset = along * span if along <= 1 else along
        if side == "top":
            return self.x + offset, self.y
        if side == "bottom":
            return self.x + offset, self.bottom
        if side == "left":
            return self.x, self.y + offset
        return self.right, self.y + offset


class Svg:
    """One picture, in one theme, in layers: bands, lines, boxes, labels."""

    def __init__(self, width: int, height: int, theme: str, title: str, desc: str):
        self.w, self.h, self.theme = width, height, theme
        self.t = THEMES[theme]
        self.title, self.desc = title, desc
        self.layers: Dict[str, List[str]] = {k: [] for k in ("back", "lines", "boxes", "labels")}
        self.markers: Dict[str, str] = {}
        self.boxes: Dict[str, Box] = {}
        self._card = False
        self.min_text = 99.0

    def hue(self, name: Optional[str]) -> str:
        """A palette hue in this picture's theme; the line grey when ``name`` is empty."""
        if not name:
            return self.t["line"]
        return HUES[name][0 if self.theme == "light" else 1]

    def __getitem__(self, key: str) -> str:
        return self.t[key]

    # primitives
    def rect(self, x, y, w, h, r=8, fill="none", stroke=None, sw=1.0, dash=None, opacity=None,
             layer="boxes", extra=""):
        """A rounded rectangle on ``layer``; ``opacity`` is the fill's alone."""
        a = f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{r:g}" fill="{fill}"'
        if stroke:
            a += f' stroke="{stroke}" stroke-width="{sw:g}"'
        if dash:
            a += f' stroke-dasharray="{dash}"'
        if opacity is not None:
            a += f' fill-opacity="{opacity:g}"'
        self.layers[layer].append(a + extra + "/>")

    def text(self, x, y, s, size=12.5, weight=400, fill=None, anchor="start", layer="boxes",
             halo=False, italic=False):
        """One line of text, its baseline at ``y``; ``halo`` outlines it in the card's colour
        so it reads over a line it crosses. The smallest size used is kept (``min_text``)."""
        self.min_text = min(self.min_text, size)
        style = f' font-weight="{weight}"' if weight != 400 else ""
        if italic:
            style += ' font-style="italic"'
        if halo:
            style += (f' stroke="{self["card"]}" stroke-width="4" stroke-linejoin="round"'
                      f' paint-order="stroke"')
        self.layers[layer].append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size:g}"{style} fill="{fill or self["ink"]}"'
            f' text-anchor="{anchor}">{escape(str(s))}</text>')

    def marker(self, colour: str) -> str:
        """The id of an arrowhead in ``colour``, made once per colour."""
        key = "m" + colour.strip("#")
        if key not in self.markers:
            self.markers[key] = (f'<marker id="{key}" viewBox="0 0 10 10" refX="9" refY="5" '
                                 f'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
                                 f'<path d="M0,0 L10,5 L0,10 z" fill="{colour}"/></marker>')
        return key

    def path(self, points: Sequence[Tuple[float, float]], style: str = "data", arrow=True,
             sw=1.6, pairs: Iterable[str] = (), start_arrow=False):
        """A line through ``points`` in a ``LINE_STYLE`` (this moment, the next, top-down,
        an instrument); ``pairs`` names the traced connections it stands for (``data-pairs``)."""
        hue, dash = LINE_STYLE[style]
        colour = self.hue(hue) if hue else self["line"]
        d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in points)
        attrs = f'd="{d}" fill="none" stroke="{colour}" stroke-width="{sw:g}" stroke-linejoin="round"'
        if dash:
            attrs += f' stroke-dasharray="{dash}"'
        if arrow:
            attrs += f' marker-end="url(#{self.marker(colour)})"'
        if start_arrow:
            attrs += f' marker-start="url(#{self.marker(colour)})"'
        pairs = sorted(set(pairs))
        group = f' data-pairs="{" ".join(pairs)}"' if pairs else ""
        self.layers["lines"].append(f"<g{group}><path {attrs}/></g>")

    def label(self, x, y, lines: Sequence[str], size=11.5, anchor="start", fill=None, bold_first=False):
        """Lines of haloed text on the label layer, above every line and box: an arrow's shape."""
        for i, line in enumerate(lines):
            self.text(x, y + i * (size + 2.5), line, size=size, anchor=anchor, layer="labels",
                      halo=True, fill=fill or self["ink"], weight=600 if (bold_first and i == 0) else 400)

    # pieces
    def card(self):
        """The picture's card, drawn at the picture's final size."""
        self._card = True

    def heading(self, title: str, subtitles: Sequence[str], x=28, y=42, width: float = 760):
        """The title and its lines, wrapped short of the legend on the right."""
        self.text(x, y, title, size=22, weight=700, layer="back")
        lines = [piece for line in subtitles for piece in wrap(line, width, 13.5)]
        for i, line in enumerate(lines):
            self.text(x, y + 24 + i * 19, line, size=13.5, fill=self["ink2"], layer="back")

    def band(self, y: float, h: float, label: str, x: float = 12, w: Optional[float] = None,
             corner: str = "top"):
        """A band of the picture, its name in its top-right corner (boxes start 26 below), or
        its bottom-right."""
        w = w if w is not None else self.w - 24
        self.rect(x, y, w, h, r=10, fill=self["band"], layer="back")
        ty = y + 17 if corner == "top" else y + h - 8
        self.min_text = min(self.min_text, 11.5)
        self.layers["labels"].append(
            f'<text x="{x + w - 12:.1f}" y="{ty:.1f}" font-size="11.5" font-weight="700" fill="{self["ink2"]}" '
            f'stroke="{self["band"]}" stroke-width="4" stroke-linejoin="round" paint-order="stroke" '
            f'text-anchor="end">{escape(label.upper())}</text>')

    def row(self, y: float, specs: Sequence[Dict[str, Any]]) -> Tuple[Dict[str, Box], float]:
        """Boxes side by side at ``y``; returns them and the lowest bottom."""
        boxes = {}
        for spec in specs:
            spec = dict(spec)
            name = spec.pop("name")
            boxes[name] = self.box(name, spec.pop("x"), y, spec.pop("w"), spec.pop("title"), **spec)
        return boxes, max(b.bottom for b in boxes.values())

    def tallest(self, specs: Sequence[Dict[str, Any]]) -> float:
        """How tall the tallest of these boxes would be (nothing is drawn)."""
        return max(self.box(sp["name"], sp["x"], 0, sp["w"], sp["title"],
                            **{k: v for k, v in sp.items() if k not in ("name", "x", "w", "title")},
                            measure=True).h for sp in specs)

    def box(self, name: str, x: float, y: float, w: float, title: str, lines: Sequence[Tuple[str, str]] = (),
            kind: Optional[str] = "grown", subtitle: str = "", share: Optional[Tuple[float, float]] = None,
            dashed=False, min_h: float = 0, hatch=False, title_size=14.0, measure=False) -> Box:
        """A box: its title (and the area it stands for), its lines, a status bar if mixed.
        ``lines``: ``(text, style)`` with style ``ink``, ``ink2``, ``bold`` or ``small``.
        ``measure``: only how tall it would be (nothing is drawn)."""
        pad = 9
        inner = w - 2 * pad - 4
        body: List[Tuple[str, float, bool, str, Tuple[str, ...]]] = []
        for text in wrap(title, inner, title_size, True):
            body.append((text, title_size, True, "ink", ()))
        if subtitle:
            for text in wrap(subtitle, inner, 12, False):
                body.append((text, 12, False, "ink2", ()))
        for line in lines:
            text, style = line[0], line[1]
            pairs = tuple(line[2]) if len(line) > 2 else ()
            size = 11.5 if style in ("small", "next", "in") else 12
            ink = {"ink2": "ink2", "small": "ink2", "next": "next", "in": "ink2"}.get(style, "ink")
            for piece in wrap(text, inner, size, style == "bold"):
                body.append((piece, size, style == "bold", ink, pairs))
        height = pad + sum(b[1] + 4.5 for b in body) + pad - 1 + (11 if share else 0)
        height = max(height, min_h)
        if measure:
            return Box(name, x, y, w, height)
        hue = KIND_HUE.get(kind) if kind else None
        fill = self.hue(hue) if hue else self["panel"]
        self.layers["boxes"].append(f"<g data-node={quoteattr(name)}>")
        self.rect(x, y, w, height, r=9, fill=self["panel"], stroke=self["stroke"],
                  dash="5 4" if dashed else None)
        if hue:
            self.rect(x, y, w, height, r=9, fill=fill, opacity=self["tint"], stroke=self.hue(hue),
                      sw=1.2, dash="5 4" if dashed else None)
        if hatch:
            self.rect(x, y, w, height, r=9, fill="url(#hatch)", opacity=0.55)
        cursor = y + pad
        for text, size, bold, ink, pairs in body:
            cursor += size + 1.5
            if pairs:
                self.layers["boxes"].append(f'<g data-pairs="{" ".join(sorted(set(pairs)))}">')
            colour = self.hue("blue") if ink == "next" else self[ink]
            self.text(x + pad + 2, cursor, text, size=size, weight=700 if bold else 400, fill=colour)
            if pairs:
                self.layers["boxes"].append("</g>")
            cursor += 3
        if share:
            grown, inherited = share
            total = max(grown + inherited, 1)
            bx, by, bw = x + pad + 2, y + height - 9, w - 2 * pad - 4
            first = bw * inherited / total
            self.rect(bx, by, first, 4, r=1.5, fill=self.hue("violet"))
            self.rect(bx + first, by, bw - first, 4, r=1.5, fill=self.hue("aqua"))
        self.layers["boxes"].append("</g>")
        b = Box(name, x, y, w, height)
        self.boxes[name] = b
        return b

    def render(self) -> str:
        """The whole file: the head (title and description for screen readers), the hatch and
        arrowheads, the card, then the layers bottom to top: bands, lines, boxes, labels."""
        hatch = (f'<pattern id="hatch" width="7" height="7" patternUnits="userSpaceOnUse" '
                 f'patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="7" '
                 f'stroke="{self.hue("orange")}" stroke-width="1.4" stroke-opacity="0.35"/></pattern>')
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
                f'viewBox="0 0 {self.w} {self.h}" role="img" aria-labelledby="t d">'
                f'<title id="t">{escape(self.title)}</title><desc id="d">{escape(self.desc)}</desc>'
                f'<style>text{{font-family:{FONT};}}</style>')
        defs = "<defs>" + hatch + "".join(self.markers.values()) + "</defs>"
        body = []
        if self._card:
            body.append(f'<rect x="0.5" y="0.5" width="{self.w - 1}" height="{self.h - 1}" rx="14" '
                        f'fill="{self["card"]}" stroke="{self["stroke"]}" stroke-width="1"/>')
        for name in ("back", "lines", "boxes", "labels"):
            body += self.layers[name]
        return "\n".join([head, defs] + body + ["</svg>"]) + "\n"


# --------------------------------------------------------------------------- reading the map
class Map:
    """The JSON, read for drawing."""

    def __init__(self, data: Dict[str, Any]):
        self.data = data
        self.regions = {r["name"]: r for r in data["regions"]}
        self.off = {o["name"]: o for o in data["off_spark"]}
        self.config = data["config"]
        self.pairs: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
        for edge in data["connections"]:
            self.pairs[(edge["from"], edge["to"])].append(edge)
        self.outputs: Dict[Tuple[str, str], Dict[str, List[int]]] = {
            (o["region"], o["via"]): o["outputs"] for o in data.get("outputs", [])}

    def edges(self, a: str, b: str, arg: Optional[str] = None, delayed: Optional[bool] = None):
        """The traced connections from ``a`` to ``b``: those carrying ``arg`` (an argument's name
        or its last part) and of this moment or the last (``delayed``), when given."""
        found = [e for e in self.pairs.get((a, b), []) if (arg is None or e["arg"] == arg
                                                          or e["arg"].endswith("." + arg))
                 and (delayed is None or e["delayed"] == delayed)]
        return found

    def shape(self, a: str, b: str, arg: Optional[str] = None, delayed: Optional[bool] = None,
              moment: Optional[int] = None) -> List[int]:
        """The shape the largest float connection from ``a`` to ``b`` carries for one moment of
        one being (at ``moment``, when it differs between moments); a KeyError if none was traced."""
        found = self.edges(a, b, arg, delayed)
        if not found:
            raise KeyError(f"no traced connection {a} -> {b} ({arg})")
        edge = max(found, key=lambda e: _numel(e["shape"]) if e["dtype"].startswith(("float", "bfloat")) else -1)
        if moment is not None:
            return edge["shapes"].get(str(moment), edge["shapes"].get(moment, edge["shape"]))
        return edge["shape"]

    def flow(self, name: str, skip: Sequence[str] = (), loop: bool = True) -> List[Tuple[str, str, List[str]]]:
        """A region's traced connections as two box lines, each carrying its pairs: what comes in
        (``in: ...``) and where it goes (``→ ...``), by the regions' titles (``skip``: drawn
        elsewhere already; ``loop``: say what it hands itself next moment, where no loop is drawn)."""
        def title(key: str) -> str:
            region = self.regions.get(key)
            return region["title"] if region else key.replace("_", " ")

        sources = sorted({a for a, b in self.pairs if b == name and a != name and a not in skip})
        targets = sorted({b for a, b in self.pairs if a == name and b != name and b not in skip})
        lines: List[Tuple[str, str, List[str]]] = []
        if sources:
            lines.append(("in: " + ", ".join(title(a) for a in sources), "in", [pair(a, name) for a in sources]))
        if targets:
            lines.append(("→ " + ", ".join(title(b) for b in targets), "in", [pair(name, b) for b in targets]))
        if loop and (name, name) in self.pairs:
            lines.append(("↺ and itself, next moment", "next", [pair(name, name)]))
        return lines

    def has(self, a: str, b: str) -> bool:
        """Whether any connection from ``a`` to ``b`` was traced."""
        return bool(self.pairs.get((a, b)))

    def region_lines(self, name: str, parts: int = 2) -> List[Tuple[str, str]]:
        """A region's layers: its stack line, else its biggest parts."""
        region = self.regions[name]
        lines: List[Tuple[str, str]] = []
        for stack in region["stacks"]:
            lines.append((stack["line"], "ink"))
        if not lines:
            ranked = sorted((p for p in region["parts"] if p["parameters"]), key=lambda p: -p["parameters"])
            for part in ranked[:parts]:
                lines.append((f"{part['path']}: {part['describe']}", "ink"))
        return lines

    def status_line(self, name: str) -> Tuple[str, str]:
        """A region's bold last line: its parameters, and how many are inherited and grown."""
        region = self.regions[name]
        total = region["parameters"]
        if region["status"] == "mixed":
            return (f"{count(total)}: {count(region['inherited'])} inherited, "
                    f"{count(region['grown'])} grown", "bold")
        word = {"grown": "grown", "inherited": "inherited", "frozen": "frozen", "empty": "none at birth"}
        return f"{count(total)} · {word.get(region['status'], region['status'])}", "bold"

    def kind(self, name: str) -> str:
        """What colours a region's box: grown, inherited (where most of a mixed one came from) or frozen."""
        status = self.regions[name]["status"]
        if status == "mixed":
            return "inherited" if self.regions[name]["inherited"] >= self.regions[name]["grown"] else "grown"
        return {"empty": "grown"}.get(status, status)

    def share(self, name: str) -> Optional[Tuple[float, float]]:
        """A mixed region's grown and inherited parameters, for its status bar; None otherwise."""
        region = self.regions[name]
        if region["status"] != "mixed":
            return None
        return float(region["grown"]), float(region["inherited"])

    #: What each workspace stream is called on the pictures.
    STREAM_WORDS = {"slots": "object slots", "audio": "audio", "text": "words", "memory": "memory",
                    "self": "self", "scene": "scene", "sensor": "relay", "brainstem": "brainstem",
                    "cls": "CLS"}

    def tokens(self) -> List[Tuple[str, int, str]]:
        """The workspace's token sequence, stream by stream in the code's order, as the
        traced pass built it (``workspace_sequence``: the brain's ``workspace_order``)."""
        return [(t["stream"], int(t["count"]), self.STREAM_WORDS.get(t["stream"], t["stream"]))
                for t in self.data["workspace_sequence"] if t["count"]]


def _numel(shape) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n


def pair(a: str, b: str) -> str:
    """The name of a traced pair of nodes, as a line's ``data-pairs`` lists it."""
    return f"{a}->{b}"


# ------------------------------------------------------------------------- 1: perception
def token_bar(svg: Svg, m: Map, x: float, y: float, w: float, h: float = 34) -> Dict[str, Tuple[float, float]]:
    """The workspace's tokens as one bar, each stream's share of it; returns each segment's
    left and right edge."""
    tokens = m.tokens()
    # A single token is as wide as its name needs (at least 50); the rest share what is left.
    single = {key: max(50.0, tw(word, 11) + 12) for key, n, word in tokens if n == 1}
    fixed = sum(single.values())
    big = sum(t[1] for t in tokens if t[1] > 1)
    per = (w - fixed) / max(big, 1)
    spans: Dict[str, Tuple[float, float]] = {}
    cursor = x
    palette = {"slots": "aqua", "audio": "aqua", "text": "violet", "memory": "blue", "self": "yellow",
               "scene": "green", "sensor": "aqua", "brainstem": "aqua", "cls": "violet"}
    for key, n, word in tokens:
        width = single[key] if n == 1 else n * per
        svg.rect(cursor, y, width - 2, h, r=4, fill=svg.hue(palette[key]), opacity=svg["tint"] * 2.2,
                 stroke=svg.hue(palette[key]), sw=1)
        text = f"{n} {word}" if n > 1 else word
        size = 12 if tw(text, 12) < width - 6 else 11
        if tw(text, size) > width - 4:
            text = str(n)
        svg.text(cursor + width / 2 - 1, y + h / 2 + 4.5, text, size=size, anchor="middle")
        spans[key] = (cursor, cursor + width - 2)
        cursor += width
    return spans


def frozen_title(item: Dict[str, Any], default: str) -> str:
    """``DINOv2-B`` for facebook/dinov2-base, ``DINOv2-L`` for -large, ``Whisper`` for Whisper."""
    name = str(item.get("title", "")).lower()
    if "dinov2" in name:
        size = {"small": "S", "base": "B", "large": "L", "giant": "g"}.get(name.rsplit("-", 1)[-1], "")
        return "DINOv2" + (f"-{size}" if size else "")
    if "whisper" in name:
        return "Whisper"
    return default


def draw_perception(data: Dict[str, Any], theme: str) -> Svg:
    """Picture 1: the world and the frozen senses, the senses' cortex, the thalamus and its
    gain, and every stream entering the workspace's token sequence, each arrow with its shape."""
    m = Map(data)
    c = m.config
    D = c["model_dim"]
    vision, hearing = m.off.get("dinov2"), m.off.get("whisper")
    total = data["totals"]
    svg = Svg(W, 900, theme, "The brain's map, 1 of 4: perception, into the workspace",
              "Read from the code by scripts/brain_map.py: the world and the frozen senses (on a GPU PC), "
              "the senses' trainable cortex, the thalamus, and every stream entering the workspace as its "
              "token sequence, each arrow labelled with the shape it carries for one moment of one being.")
    svg.card()
    donor = c.get("donor") or {}
    svg.heading("Perception: from the world into the workspace",
                [f"{data['preset']} · the brain, on the Spark: {count(total['parameters'])} "
                 f"({count(total['inherited'])} inherited, {count(total['grown'])} grown) · frozen on a GPU PC: "
                 f"{count(total['frozen_off_spark'])}",
                 "Read from the code (scripts/brain_map.py). A shape is one moment of one being. "
                 "Picture 1 of 4."])
    legend(svg, 806, 30)

    # Columns in the order the workspace's sequence takes its streams (``workspace_sequence``):
    # sight, hearing, the world's scene, its measured state (relay, brainstem), then the
    # words — so each sense drops to its place in the sequence below it.
    V, H, Wc, S, T = (24, 210), (249, 210), (474, 300), (789, 202), (1006, 250)
    thalamus_parts = {p["path"]: p for p in m.regions["thalamus"]["parts"]}
    gain_part = next(p for k, p in thalamus_parts.items() if k.endswith("_gain"))
    lp = m.regions["language_production"]
    lex_part = next((p for p in lp["parts"] if p["path"] == "embedding"), None)

    row1 = [
        dict(name="camera", x=V[0], w=V[1], title="Its eyes", kind="world",
             lines=[(f"{c['video_frames']} frames a window, {c['image_size']} px square", "ink2")]),
        dict(name="microphone", x=H[0], w=H[1], title="Its ears", kind="world",
             lines=[(f"{c['window_seconds']:g} s windows of sound, {c['sample_rate'] // 1000} kHz", "ink2")]),
        dict(name="text", x=T[0], w=150, title="Words", kind="world",
             lines=[("what it reads, or hears said", "ink2")]),
        dict(name="world", x=Wc[0], w=Wc[1], title="Its world", kind="world",
             lines=[("the things, voices and sounds it perceives; its body; what it did last", "ink2")]),
        dict(name="body_state", x=S[0], w=S[1], title="Its measured state", kind="world",
             lines=[("telemetry, drives, age; its own state in 24 channels, its body's among them", "ink2")]),
    ]
    row2 = [
        dict(name="dinov2", x=V[0], w=V[1], title=frozen_title(vision or {}, "DINOv2") + " encoder",
             kind="frozen", hatch=True,
             lines=[(f"{vision['title']} · {count(vision.get('parameters'))}", "small"),
                    (f"{vision['grid'][0]} × {vision['grid'][1]} patch grid (pooled {vision['pool']} × "
                     f"{vision['pool']}) + CLS, width {vision['feature_width']}", "ink2")] if vision else []),
        dict(name="whisper", x=H[0], w=180, title=frozen_title(hearing or {}, "Whisper") + " encoder",
             kind="frozen", hatch=True,
             lines=[(f"{hearing['title'].split('/')[-1]} · {count(hearing.get('parameters'))}", "small"),
                    (f"{hearing['tokens']} positions a window, width {hearing['feature_width']}", "ink2")]
             if hearing else []),
        dict(name="lexicon", x=T[0] + 106, w=138, title="Shared lexicon",
             kind="inherited" if (lex_part or {}).get("status") == "inherited" else "grown",
             lines=[(f"{c['vocab_size']:,} × {D}", "bold"),
                    ("reading, writing (its head is tied to it), the scene's words", "ink2")]),
        dict(name="thalamus", x=S[0], w=166, title="Thalamus · relay", kind="grown",
             lines=[("relay: " + thalamus_parts["relay"]["describe"], "ink"),
                    (f"{count(m.regions['thalamus']['parameters'])} with its gains · grown", "bold")]),
    ]
    row3 = [
        dict(name="visual_cortex", x=V[0], w=V[1], title="Visual cortex", subtitle="occipital lobe",
             kind=m.kind("visual_cortex"),
             lines=[(f"grouping: slot attention, {c['num_object_slots']} slots carried frame to frame", "ink"),
                    (m.region_lines("visual_cortex")[0][0] + " over the frames", "ink"),
                    m.status_line("visual_cortex")]),
        dict(name="auditory_cortex", x=H[0], w=H[1], title="Auditory cortex", subtitle="temporal lobe",
             kind=m.kind("auditory_cortex"),
             lines=m.region_lines("auditory_cortex") + [("and the waveform's log-mel, for prosody", "ink2"),
                                                        m.status_line("auditory_cortex")]),
        dict(name="language_cortex", x=T[0], w=T[1], title="Reading", kind=m.kind("language_cortex"),
             subtitle="Wernicke's area · the donor's first layers", share=m.share("language_cortex"),
             lines=m.region_lines("language_cortex") + [m.status_line("language_cortex")]),
        dict(name="scene_cortex", x=Wc[0], w=182, title="Scene cortex", subtitle="what a body perceives",
             kind=m.kind("scene_cortex"),
             lines=[("a token per thing, voice and sound; one for its body, one for its last action", "ink2"),
                    m.status_line("scene_cortex")]),
        dict(name="social", x=Wc[0] + 192, w=Wc[1] - 192, title="Bonds", subtitle="with people",
             kind=m.kind("social"),
             lines=[("each person's bond, added to their token", "ink2"), m.status_line("social")]),
        dict(name="brainstem", x=S[0] + 36, w=166, title="Brainstem", kind=m.kind("brainstem"),
             lines=[(m.region_lines("brainstem")[0][0], "ink"), m.status_line("brainstem")]),
    ]
    y1 = 136
    h1 = svg.tallest(row1)
    y2 = y1 + h1 + 46
    h2 = svg.tallest(row2)
    y3 = y2 + h2 + 50
    h3 = svg.tallest(row3)
    svg.band(y1 - 26, h1 + 36, "Outside the brain")
    svg.band(y2 - 26, h2 + 36, "Frozen, on a GPU PC", w=H[0] + H[1] - 12 + 10)
    svg.band(y3 - 14, h3 + 46, "Senses and relay", corner="bottom")
    b1, _ = svg.row(y1, row1)
    b2, _ = svg.row(y2, row2)
    b3, _ = svg.row(y3, row3)
    eyes, ears, words, world, state = (b1[k] for k in ("camera", "microphone", "text", "world", "body_state"))
    dino, whisp, lexicon, relay = (b2[k] for k in ("dinov2", "whisper", "lexicon", "thalamus"))
    visual, auditory, reading, scene, bonds, stem = (b3[k] for k in ("visual_cortex", "auditory_cortex",
                                                                     "language_cortex", "scene_cortex",
                                                                     "social", "brainstem"))
    senses_bottom = y3 + h3

    # the thalamus's gain on the senses, and the context it is set by
    gy = senses_bottom + 62
    gain = svg.box("thalamus_gain", V[0], gy, 405, "Thalamus · gain on the senses", kind="grown",
                   lines=[(f"slots and frames × (1 + tanh g) + s: one per sense, {gain_part['describe']}, "
                           "zero at birth", "ink2")])
    context = svg.box("context", 440, gy, 190, "Last moment's context", kind=None, title_size=13,
                      lines=[(f"memory + narrative + affect gain: one {D} vector (picture 2)", "small")])
    svg.path([(context.x, gain.y + 34), (gain.right + 1, gain.y + 34)], "topdown",
             pairs=[pair("hippocampus", "thalamus"), pair("narrative", "thalamus"), pair("amygdala", "thalamus")])
    # the loop through the basal ganglia and acetylcholine's precision, at the relay
    loop = svg.box("thalamus_loop", context.right + 14, gy, 300, "The relay's gain, next moment", kind=None,
                   title_size=13,
                   lines=[("× (1 + tanh) of the basal ganglia's last choice (their loop through the thalamus), "
                           "× acetylcholine's precision: on the slots, the frames, the relayed state", "small",
                           [pair("basal_ganglia", "thalamus"), pair("basal_forebrain", "thalamus")])])
    svg.path([(loop.x, loop.y + 30), (context.right + 4, loop.y + 30), (context.right + 4, gain.y + 50),
              (gain.right + 1, gain.y + 50)],
             pairs=[pair("basal_ganglia", "thalamus"), pair("basal_forebrain", "thalamus")])

    # the token sequence, and a lane above it for each stream coming down to it: the
    # leftmost first, so no stream's path crosses another's
    lanes_top = max(gain.bottom, context.bottom) + 16
    order = [t["stream"] for t in data["workspace_sequence"]]
    lane = {name: lanes_top + 11 * i for i, name in enumerate(order)}
    bar_y = lanes_top + 11 * len(order) + 8
    spans = token_bar(svg, m, 40, bar_y, W - 80)
    tokens = m.tokens()
    n_tokens = sum(t[1] for t in tokens)

    def lay(x: float, y: float, lines: Sequence[str], anchor="start"):
        svg.label(x, y, lines, anchor=anchor)

    def vpath(points, pairs, style="data"):
        svg.path(points, style, pairs=pairs)

    def mid(key: str) -> float:
        return (spans[key][0] + spans[key][1]) / 2

    # outside -> frozen -> senses
    x = eyes.at("bottom", 0.22)[0]
    vpath([(x, eyes.bottom), (x, dino.y - 1)], [pair("camera", "dinov2")])
    lay(x + 6, eyes.bottom + 14, [dims(m.shape("camera", "dinov2")) + " frames"])
    if vision:
        vpath([(x, dino.bottom), (x, visual.y - 1)], [pair("dinov2", "visual_cortex")])
        lay(x + 6, dino.bottom + 14, [dims(m.shape("dinov2", "visual_cortex", "patches")) + " patches",
                                      "+ " + dims(m.shape("dinov2", "visual_cortex", "cls")) + " CLS"])
    x = ears.at("bottom", 0.22)[0]
    vpath([(x, ears.bottom), (x, whisp.y - 1)], [pair("microphone", "whisper")])
    lay(x + 6, ears.bottom + 14, [f"{m.shape('microphone', 'whisper')[0]:,} samples"])
    if hearing:
        vpath([(x, whisp.bottom), (x, auditory.y - 1)], [pair("whisper", "auditory_cortex")])
        lay(x + 6, whisp.bottom + 14, [dims(m.shape("whisper", "auditory_cortex", "frames")) + " positions"])
    x = whisp.right + 12
    vpath([(x, ears.bottom), (x, auditory.y - 1)], [pair("microphone", "auditory_cortex")])
    mel = m.outputs.get(("auditory_cortex", "BorrowedAuditoryCortex.forward"), {}).get("mel")
    lay(x + 5, whisp.y + 30, ["waveform", "→ log-mel", dims(mel) if mel else ""])

    x = words.at("bottom", 0.5)[0]
    vpath([(x, words.bottom), (x, reading.y - 1)], [pair("text", "language_cortex")])
    lay(x - 6, words.bottom + 14, [f"{m.shape('text', 'language_cortex')[0]} token ids"], anchor="end")
    xa, xb = lexicon.at("bottom", 0.3)[0], lexicon.at("bottom", 0.62)[0]
    vpath([(xa, reading.y), (xa, lexicon.bottom + 1)], [pair("language_cortex", "lexicon")])
    vpath([(xb, lexicon.bottom), (xb, reading.y - 1)], [pair("lexicon", "language_cortex")])
    lay(xb + 6, lexicon.bottom + 15, ["ids →", dims(m.shape("lexicon", "language_cortex"))])
    # the scene's words, through the same lexicon: along the gap above the senses
    gap = y3 - 22
    sx = scene.x + 16
    lx = lexicon.x + 14
    svg.path([(lx, lexicon.bottom), (lx, gap), (sx, gap), (sx, scene.y - 1)],
             pairs=[pair("lexicon", "scene_cortex"), pair("scene_cortex", "lexicon")], start_arrow=True)
    lex = m.shape("lexicon", "scene_cortex")
    svg.label(sx + 6, gap - 5, [f"{dims(lex)}: the scene's words"], size=11)

    x = scene.x + 96
    vpath([(x, world.bottom), (x, scene.y - 1)], [pair("world", "scene_cortex")])
    lay(x + 6, world.bottom + 14,
        [f"ids {dims(m.shape('world', 'scene_cortex', 'words'))} + names",
         f"features {dims(m.shape('world', 'scene_cortex', 'features'))}",
         f"body {dims(m.shape('world', 'scene_cortex', 'body'))}, "
         f"action {dims(m.shape('world', 'scene_cortex', 'efference'))}"])
    x = bonds.at("top", 0.62)[0]
    vpath([(x, world.bottom), (x, bonds.y - 1)], [pair("world", "social")])
    lay(x + 6, world.bottom + 14, [dims(m.shape("world", "social", "bonds")), "bonds"])
    y = world.y + 26
    svg.path([(world.right, y), (state.x - 1, y)],
             pairs=[pair("world", "thalamus"), pair("world", "brainstem"), pair("world", "insula")]
             + [pair("world", r) for r in ("vta", "locus_coeruleus", "basal_forebrain", "parietal",
                                          "anterior_cingulate") if m.has("world", r)])
    x = relay.at("bottom", 0.12)[0]
    vpath([(x, state.bottom), (x, relay.y - 1)], [pair("body_state", "thalamus")])
    channels = m.shape("body_state", "thalamus")[0]
    lay(x + 6, state.bottom + 14, [f"{channels} channels" + ("" if c["sensor_dim"] >= channels
                                                              else f" (reads {c['sensor_dim']})")])
    x = stem.at("top", 0.9)[0]
    vpath([(x, state.bottom), (x, stem.y - 1)], [pair("body_state", "brainstem")])
    telemetry = m.shape("body_state", "brainstem", "telemetry")[0]
    lay(x - 6, relay.bottom + 15, [f"telemetry {telemetry},", f"drives {c['drive_dim']}, age 1"], anchor="end")

    # senses -> the token sequence
    def into(a: Box, along: float, key: str, jog: float, label: Sequence[str], pairs: Sequence[str],
             via: Optional[Box] = None, side: int = 1, offset: float = 0.0, label_y: Optional[float] = None):
        x1 = a.at("bottom", along)[0]
        y1 = a.bottom
        if via is not None:
            vpath([(x1, y1), (x1, via.y - 1)], pairs)
            y1 = via.bottom
        jog = lane[key] + (5 if offset > 0 else 0)
        x2 = mid(key) + offset
        pts = [(x1, y1), (x1, jog), (x2, jog), (x2, bar_y - 1)] if abs(x1 - x2) > 1 else [(x1, y1), (x2, bar_y - 1)]
        vpath(pts, pairs)
        if label:
            lay(x1 + 6 * side, label_y if label_y is not None else a.bottom + 15, label,
                anchor="start" if side > 0 else "end")

    slots = m.shape("visual_cortex", "thalamus", "slots_last")
    into(visual, 0.5, "slots", bar_y - 18, [dims(slots) + " object slots"],
         [pair("visual_cortex", "thalamus"), pair("visual_cortex", "prefrontal_cortex"),
          pair("thalamus", "prefrontal_cortex")], via=gain)
    frames = m.shape("auditory_cortex", "thalamus", "frames")
    into(auditory, 0.5, "audio", bar_y - 18, [dims(frames) + " frames",
                                              f"(pooled to {c['workspace_audio_tokens']})"],
         [pair("auditory_cortex", "thalamus"), pair("auditory_cortex", "prefrontal_cortex"),
          pair("thalamus", "prefrontal_cortex")], via=gain)
    text_tokens = m.shape("language_cortex", "prefrontal_cortex", "text_tokens")
    into(reading, 0.9, "text", bar_y - 18, [dims(text_tokens) + " word tokens",
                                             f"× its language gate, pooled to {c['workspace_text_tokens']}"],
         [pair("language_cortex", "prefrontal_cortex"), pair("body_state", "prefrontal_cortex")], side=-1,
         label_y=senses_bottom + 50)                 # below the band, clear of its name
    scene_tokens = m.shape("scene_cortex", "prefrontal_cortex", "extra_tokens")
    into(scene, 0.95, "scene", bar_y - 30, [dims(scene_tokens) + " scene tokens:",
                                            f"{c['scene_objects']} things, its body,", "its last action"],
         [pair("scene_cortex", "prefrontal_cortex")], offset=-30, side=-1)
    bond = m.shape("world", "social", "bonds")
    into(bonds, 0.4, "scene", bar_y - 18, [f"+ {bond[0]} × {D}", "a bond", "per person"],
         [pair("social", "prefrontal_cortex")], offset=30)
    into(relay, 0.08, "sensor", bar_y - 42, [f"1 × {D}"], [pair("thalamus", "prefrontal_cortex")],
         label_y=stem.bottom + 30)
    into(stem, 0.45, "brainstem", bar_y - 18, [f"1 × {D}"], [pair("brainstem", "prefrontal_cortex")])

    # the workspace, below its sequence
    wy = bar_y + 70
    ws = m.regions["prefrontal_cortex"]
    stack = ws["stacks"][0]
    layers = donor.get("workspace_layers") or []
    pools = "; ".join(f"{p['path'].replace('_', ' ')}: {p['describe']}" for p in ws["parts"]
                      if p["type"] == "PerceiverPool")
    head = svg.box("prefrontal_cortex", 24, wy, 600, "Workspace · prefrontal cortex",
                   [(stack["line"], "ink"),
                    ((f"the donor's layers {', '.join(str(i) for i in layers)}. " if layers else "")
                     + ("Causal: each token sees those before it — percepts first, then the words, memory, "
                        "the self, and the CLS, which sees all." if stack.get("causal")
                        else "Every token sees every other."), "ink2"),
                    (pools + "; each token + its stream's embedding", "ink2"),
                    m.status_line("prefrontal_cortex")],
                   kind=m.kind("prefrontal_cortex"), share=m.share("prefrontal_cortex"))
    x = 60
    svg.path([(x, bar_y + 35), (x, head.y - 1)], pairs=[])
    lay(x + 6, bar_y + 52, [f"{n_tokens} × {D} a moment, in this order → the stack"])
    # from picture 2: memory and the self
    py = bar_y + 92
    memory_n = next(t[1] for t in tokens if t[0] == "memory")
    life = m.shape("life_memory", "hippocampus")[0]
    self_x = min(max(mid("self") - 75, head.right + 182), W - 24 - 150)
    mem_x = min(max(mid("memory") - 70, head.right + 182), self_x - 16 - 140)
    mem_box = svg.box("hippocampus_below", mem_x, py, 140, "Memory", kind="store", title_size=13,
                      lines=[(f"{c['workspace_memory_tokens']} recalled, {life} from its life memory, "
                              f"1 narrative (picture 2)", "small")])
    self_box = svg.box("insula_below", self_x, py, 150, "Insula + default mode", kind="grown", title_size=13,
                       lines=[("feeling tokens: certainty, novelty, progress, affect, condition; plus what "
                               "the self cortex made of itself (picture 2)", "small")])

    def up(x_to: float, pill: Box, pairs: Sequence[str]):
        x_from = min(max(x_to, pill.x + 20), pill.right - 20)
        jog = bar_y + 66
        pts = [(x_from, pill.y), (x_from, jog), (x_to, jog), (x_to, bar_y + 35)] if abs(x_from - x_to) > 1 \
            else [(x_to, pill.y), (x_to, bar_y + 35)]
        svg.path(pts, pairs=pairs)

    up(mid("memory"), mem_box, [pair("hippocampus", "prefrontal_cortex"), pair("narrative", "prefrontal_cortex")])
    up(mid("self"), self_box, [pair("insula", "prefrontal_cortex"), pair("default_mode", "prefrontal_cortex")])
    # noradrenaline and the cingulate's control: a gain on the sequence before the stack
    gx = head.x + 300
    svg.path([(gx, head.y - 1), (gx, bar_y + 40)], "topdown",
             pairs=[pair("locus_coeruleus", "prefrontal_cortex"), pair("anterior_cingulate", "prefrontal_cortex")],
             arrow=False)
    lay(gx + 6, bar_y + 66, ["× noradrenaline per stream, × (1 + g) + s from", "the cingulate's control (picture 2)"])
    lay(mid("memory") - 6, bar_y + 54, [f"{memory_n} × {D}"], anchor="end")
    lay(mid("self") + 6, bar_y + 54, [f"{c['workspace_self_tokens']} × {D}"])
    note = svg.box("first_moment", head.right + 14, py, 156, "A first moment", kind=None, title_size=13,
                   lines=[("no context yet: the gain is skipped and the senses' tokens enter as they are",
                           "small")])
    svg.h = int(max(head.bottom, note.bottom, self_box.bottom) + 24)
    return svg


def legend(svg: Svg, x: float, y: float):
    """The key shared by every picture: what each box colour and each line style means."""
    items = [("aqua", "grown (trained here)"), ("violet", "inherited (donor's layers, trained)"),
             ("orange", "frozen, borrowed, off the Spark"), (None, "outside the brain"),
             ("bar", "a region's share: inherited | grown")]
    for i, (hue, word) in enumerate(items):
        yy = y + i * 18
        if hue == "bar":
            svg.rect(x, yy - 6, 10, 4, r=1.5, fill=svg.hue("violet"), layer="back")
            svg.rect(x + 10, yy - 6, 4, 4, r=1.5, fill=svg.hue("aqua"), layer="back")
        elif hue:
            svg.rect(x, yy - 10, 14, 12, r=3, fill=svg.hue(hue), opacity=0.55, stroke=svg.hue(hue),
                     layer="back")
        else:
            svg.rect(x, yy - 10, 14, 12, r=3, fill=svg["panel"], stroke=svg["line"], layer="back")
        svg.text(x + 20, yy, word, size=12, fill=svg["ink2"], layer="back")
    lx = x + 238
    for i, (style, word) in enumerate([("data", "this moment"), ("next", "carried to the next moment"),
                                       ("topdown", "top-down context"),
                                       ("instrument", "instrument / training only")]):
        yy = y + i * 18 - 4
        svg.path([(lx, yy), (lx + 30, yy)], style)
        svg.text(lx + 38, yy + 4, word, size=12, fill=svg["ink2"], layer="back")


# ---------------------------------------------------------------------------- 2: the mind
def note(svg: Svg, x: float, y: float, lines: Sequence[str], pairs: Sequence[str], anchor="start",
         size: float = 11.5, style: str = "next"):
    """Words that stand for traced connections (``data-pairs``), in a line style's colour."""
    hue, _ = LINE_STYLE[style]
    colour = svg.hue(hue) if hue else svg["ink"]
    svg.layers["labels"].append(f'<g data-pairs="{" ".join(sorted(set(pairs)))}">')
    svg.label(x, y, lines, anchor=anchor, size=size, fill=colour)
    svg.layers["labels"].append("</g>")


def draw_mind(data: Dict[str, Any], theme: str) -> Svg:
    """Picture 2: from the workspace on: memory and the narrative, prediction, the self, drives,
    choosing, speaking and the motor cortex, what each moment carries to the next, the
    instruments off the Spark, and the grid of pathways the night may form."""
    m = Map(data)
    c = m.config
    D, M = c["model_dim"], c["memory_dim"]
    svg = Svg(W, 2400, theme, "The brain's map, 2 of 4: from the workspace to choosing and acting",
              "Read from the code by scripts/brain_map.py: memory, the narrative, prediction, the self, drives, "
              "choosing, speaking and the motor cortex, what each moment carries to the next, the instruments "
              "the policy picks up, and the pathways the night may form.")
    svg.card()
    svg.heading("The mind: from the workspace to choosing and acting",
                [f"{data['preset']} · each arrow is a traced connection, labelled with what it carries for "
                 f"one moment", "Blue: what a moment hands the next. Picture 2 of 4."])
    legend(svg, 806, 30)

    bar_y = 140
    svg.band(bar_y - 26, 64, "Workspace (picture 1)")
    spans = token_bar(svg, m, 40, bar_y, W - 80, h=28)
    tokens = m.tokens()
    n_tokens = sum(t[1] for t in tokens)
    bar_bottom = bar_y + 28
    cls_x = (spans["cls"][0] + spans["cls"][1]) / 2

    actions = data["actions"]
    loco = data.get("locomotion", [])
    motor_out = m.outputs.get(("motor_cortex", "MotorCortex.act"), {})
    logits = m.outputs.get(("language_production", "GraftedSpeech.forward"), {}).get("out")
    store_shape = m.shape("episodic_store", "hippocampus", "store")
    life = m.shape("life_memory", "hippocampus")
    efference = m.shape("action", "cerebellum", "action")
    state = m.shape("hippocampus", "basal_ganglia", "memory")
    latent = m.shape("hippocampus", "inquiry", "state")
    prediction = m.shape("cerebellum", "cerebellum", "predicted")
    narrative_parts = {p["path"]: p for p in m.regions["narrative"]["parts"]}
    cerebellum_parts = {p["path"]: p for p in m.regions["cerebellum"]["parts"]}
    insula_parts = {p["path"]: p for p in m.regions["insula"]["parts"]}
    slots = m.shape("visual_cortex", "association", "object_slots")
    words_in = m.shape("language_cortex", "association", "text_tokens")
    visual_key = m.shape("visual_cortex", "episodic_store", "visual")

    row1 = [
        dict(name="life_memory", x=24, w=140, title="Life memory", kind="store",
             lines=[(f"{life[0]} × {life[1]}: the person it is with, moments it recalls", "ink2")]),
        dict(name="hippocampus", x=192, w=300, title="Memory · hippocampus", kind=m.kind("hippocampus"),
             lines=[(f"memory cell: GRU {D} → {M}", "ink"),
                    (f"recall: a query {D} picks the top {c['workspace_memory_tokens']} of the store; they "
                     f"and its life memory become workspace tokens", "ink"),
                    m.status_line("hippocampus"),
                    (f"↺ its state {dims(state)} → itself, and the senses' context, next moment", "next"),
                    *([("beside it, the inner compass (entorhinal cortex, its places): from its own moves (the "
                        "efference copy) and what it sees, which way it faces and where it is; a token "
                        f"{dims(m.shape('entorhinal', 'prefrontal_cortex'))} into the workspace", "in",
                        [pair("action", "entorhinal"), pair("world", "entorhinal"),
                         pair("entorhinal", "prefrontal_cortex")]),
                       ("↺ the compass's heading and position → itself, next moment", "next",
                        [pair("entorhinal", "entorhinal")])]
                      if m.has("world", "entorhinal") else []),
                    *([("its heading and position, as it believes them, on the body sense the scene cortex "
                        "reads: its world's own reach it nowhere", "in", [pair("entorhinal", "scene_cortex")])]
                      if m.has("entorhinal", "scene_cortex") else [])]),
        dict(name="episodic_store", x=520, w=180, title="Episodic store", kind="store",
             lines=[(f"{store_shape[0]:,} × {store_shape[1]} episodes, a store, not parameters", "ink2"),
                    (f"in: an episode {D} at each boundary, and vision's key {dims(visual_key)}", "in",
                     [pair("visual_cortex", "episodic_store")]),
                    ("↺ written now, read next moment", "next")]),
        dict(name="event_segmenter", x=728, w=152, title="Event boundaries", kind="process",
             lines=[("surprise above its own 85th percentile closes an episode", "ink2")]),
        dict(name="narrative", x=928, w=308, title="Narrative · slow timescale", kind=m.kind("narrative"),
             lines=[(f"cell: {narrative_parts['cell']['describe']}, one step per event", "ink"),
                    (f"context: {narrative_parts['context']['describe']}, causal", "ink"),
                    m.status_line("narrative"),
                    (f"↺ its state {D} → a workspace token, and the senses' context, next moment", "next")]),
    ]
    row2 = [
        dict(name="cerebellum", x=24, w=300, title="Prediction · cerebellum", kind=m.kind("cerebellum"),
             lines=[(f"forward model: {cerebellum_parts['forward_model']['describe']}", "ink"),
                    (f"passive world model: {cerebellum_parts['passive_world_model']['describe']}: "
                     f"the next workspace", "ink"),
                    (f"efference model ({count(cerebellum_parts['efference']['parameters'])}): what its action "
                     f"will change, per thing", "ink"),
                    (f"slot dynamics ({count(cerebellum_parts['slot_dynamics']['parameters'])}): training only", "ink2"),
                    m.status_line("cerebellum"),
                    (f"↺ this prediction {dims(prediction)} → next moment's surprise", "next")]),
        dict(name="curiosity", x=352, w=140, title="Curiosity", kind="process",
             lines=[("learning progress: how fast surprise falls", "ink2")]),
        dict(name="insula", x=520, w=364, title="Insula · the felt state",
             kind=m.kind("insula"),
             lines=[(f"its monitor: {m.shape('body_state', 'insula')[0]} measured channels → "
                     f"5 feeling tokens ({count(insula_parts['encoder']['parameters'])}); the anterior insula's "
                     f"felt vector {D} ({count(insula_parts['anterior']['parameters'])})", "ink"),
                    *m.flow("insula", loop=False),
                    m.status_line("insula"),
                    ("↺ the felt state → its tokens, the relay and the nuclei, next moment", "next")]),
        dict(name="hypothalamus", x=928, w=150, title="Drives · hypothalamus", kind=m.kind("hypothalamus"),
             lines=[("curiosity, boredom, sleep pressure; with the felt needs, a pull on choosing and "
                     "acting", "ink2"),
                    *m.flow("hypothalamus", skip=("hippocampus", "brainstem"), loop=False),
                    m.status_line("hypothalamus"),
                    ("↺ the change → next moment's drives", "next")]),
        dict(name="association", x=1092, w=144, title="Association", kind=m.kind("association"),
             lines=[("which word is about which object", "ink2"),
                    (f"in: slots {dims(slots)} (vision), words {dims(words_in)} (reading)", "in",
                     [pair("visual_cortex", "association"), pair("language_cortex", "association")]),
                    ("scored; read by nothing this moment", "in"), m.status_line("association")]),
    ]
    row3 = [
        dict(name="basal_ganglia", x=24, w=300, title="Choosing · basal ganglia", kind=m.kind("basal_ganglia"),
             lines=[(f"action head: MLP {M} → {M // 2} → {len(actions)} · value head: {M} → {M // 4} → 1", "ink"),
                    (f"{len(actions)} actions: " + ", ".join(actions), "ink2"),
                    *([(f"in: the {dims(m.shape('prefrontal_cortex', 'basal_ganglia', 'options')[:1])} options the body "
                        f"could aim at, from the workspace, {dims(m.shape('prefrontal_cortex', 'basal_ganglia', 'options'))}; "
                        f"out: a value for each, to the motor cortex", "in",
                        [pair("prefrontal_cortex", "basal_ganglia"), pair("basal_ganglia", "motor_cortex")])]
                      if m.has("prefrontal_cortex", "basal_ganglia") and m.has("basal_ganglia", "motor_cortex")
                      else []),
                    *([(f"in: which words it heard, its attention over the lexicon's "
                        f"{dims(m.shape('lexicon', 'basal_ganglia', 'words'))} rows of the words said (where they "
                        f"end, from reading), each against its sentence, into its input and what each action "
                        f"is worth (zero at first)", "in",
                        [pair("text", "lexicon"), pair("lexicon", "basal_ganglia"),
                         pair("language_cortex", "basal_ganglia")])]
                      if m.has("lexicon", "basal_ganglia") else []),
                    m.status_line("basal_ganglia")]),
        dict(name="inquiry", x=352, w=140, title="Inquiry", kind=m.kind("inquiry"),
             lines=[("its most uncertain slot → a question prompt and its worth", "ink2"),
                    (f"in: that slot {D} (vision)", "in", [pair("visual_cortex", "inquiry")]),
                    m.status_line("inquiry")]),
        dict(name="language_production", x=520, w=364, title="Speaking · Broca's area",
             kind=m.kind("language_production"), share=m.share("language_production"),
             lines=m.region_lines("language_production") +
             [(f"prefix: the workspace's {n_tokens} tokens and its state, then the words · "
               + (f"logits {dims(logits)}" if logits else ""), "ink2"),
              (f"in: the words, {m.shape('text', 'language_production', 'tokens')[0]} ids, through the shared "
               f"lexicon {c['vocab_size']:,} × {D} (its head is tied to it)", "in",
               [pair("text", "language_production"), pair("lexicon", "language_production"),
                pair("language_production", "lexicon")]),
              m.status_line("language_production")]),
        dict(name="motor_cortex", x=928, w=308, title="Motor cortex", kind=m.kind("motor_cortex"),
             lines=[(f"aims: one of {dims(motor_out.get('distribution.target_logits', []))} (nothing, its body, "
                     f"{c['scene_objects']} things)", "ink"),
                    (f"moves: {dims(motor_out.get('distribution.mean', []))} ({', '.join(loco)}) · "
                     f"acts: {dims(motor_out.get('distribution.verb_logits', []))} verbs · speaks or not · "
                     f"a critic of its own", "ink"),
                    (f"in: which body it is in, {dims(m.shape('world', 'motor_cortex', 'scene_build'))} numbers", "in",
                     [pair("world", "motor_cortex")]),
                    *([(f"in: choosing's value for each of its {dims(m.shape('basal_ganglia', 'motor_cortex'))} "
                        f"aims (the striatum's)", "in", [pair("basal_ganglia", "motor_cortex")])]
                      if m.has("basal_ganglia", "motor_cortex") else []),
                    *([("in: the brainstem's instincts, a push on how it moves and what it aims at", "in",
                        [pair("brainstem", "motor_cortex")])]
                      if m.has("brainstem", "motor_cortex") else []),
                    *([("in: the inner compass's way back to a place it remembers", "in",
                        [pair("entorhinal", "motor_cortex")])]
                      if m.has("entorhinal", "motor_cortex") else []),
                    m.status_line("motor_cortex")]),
    ]
    inst = {o["name"]: o for o in data["off_spark"]}
    row4 = []
    xs = 24
    for key, how in (("advisers", "consult"), ("tools", "use_tool"), ("computer", "use_tool, at its desk"),
                     ("code_writer", "the night's improve"), ("teacher", "training only")):
        if key not in inst:
            continue
        item = inst[key]
        title = "Teacher · " + item["title"].split("/")[-1] if key == "teacher" else item["title"]
        row4.append(dict(name=key, x=xs, w=164, title=title, dashed=True,
                         kind="frozen" if item["kind"] == "frozen" else "instrument",
                         lines=[(how, "bold"), (item["where"], "small")]))
        xs += 174
    row4 += [dict(name="action", x=928, w=150, title="The action sent", kind="process",
                  lines=[(f"its efference copy, {dims(efference)} numbers", "ink2"),
                         ("↺ → its scene's last-action token, next moment", "next")]),
             dict(name="social", x=1092, w=144, title="Bonds", kind=m.kind("social"),
                  lines=[("what each person is to it: their bond, added to their token", "ink2"),
                         (f"in: the bonds {dims(m.shape('world', 'social', 'bonds'))}; how they feel is the "
                          f"temporoparietal junction's (below): what they said, "
                          f"{dims(m.shape('world', 'lexicon'))} ids through the lexicon, their cues", "in",
                          [pair("world", "lexicon"), pair("lexicon", "temporoparietal"), pair("world", "social"),
                           pair("world", "temporoparietal")])])]

    y1 = bar_bottom + 96
    h1 = svg.tallest(row1)
    y2 = y1 + h1 + 66
    h2 = svg.tallest(row2)
    y3 = y2 + h2 + 74
    h3 = svg.tallest(row3)
    y4 = y3 + h3 + 66
    h4 = svg.tallest(row4)
    svg.band(y1 - 26, h1 + 36, "Memory")
    svg.band(y2 - 26, h2 + 36, "Self and prediction")
    svg.band(y3 - 26, h3 + 36, "Choosing and output")
    svg.band(y4 - 26, h4 + 36, "Instruments, teacher · what it sends")
    b, _ = svg.row(y1, row1)
    for row in (row2, row3, row4):
        more, _ = svg.row({id(row2): y2, id(row3): y3, id(row4): y4}[id(row)], row)
        b.update(more)
    mem, store, lifebox, seg, narr = (b[k] for k in ("hippocampus", "episodic_store", "life_memory",
                                                     "event_segmenter", "narrative"))
    pred, cur, selfb, drives, assoc = (b[k] for k in ("cerebellum", "curiosity", "insula",
                                                      "hypothalamus", "association"))
    choose, inq, speak, motor = (b[k] for k in ("basal_ganglia", "inquiry", "language_production",
                                                "motor_cortex"))
    action, feel = b["action"], b["social"]
    lay = svg.label

    def loop(box: Box, pairs_: Sequence[str], dx: float = 18):
        x0, y0 = box.x + dx, box.y
        svg.path([(x0, y0), (x0, y0 - 9), (x0 + 16, y0 - 9), (x0 + 16, y0 - 1)], "next", pairs=pairs_)

    # 1. the readout, LayerNorm(CLS): to memory, prediction, the self, the motor cortex
    yr = bar_bottom + 26
    readout = m.shape("prefrontal_cortex", "hippocampus", "workspace_latent")
    svg.path([(cls_x, bar_bottom), (cls_x, yr), (178, yr)], arrow=False,
             pairs=[pair("prefrontal_cortex", "hippocampus")])
    svg.path([(300, yr), (300, mem.y - 1)], pairs=[pair("prefrontal_cortex", "hippocampus")])
    svg.path([(178, yr), (178, pred.y - 1)], pairs=[pair("prefrontal_cortex", "cerebellum")])
    if m.has("cerebellum", "thalamus"):
        # Its own voice (round eight): the sound it expects of what it says, from the cerebellum's
        # forward model, taken from what the auditory cortex hands the relay and the workspace.
        svg.path([(120, pred.y), (120, bar_bottom + 1)], "topdown",
                 pairs=[pair("cerebellum", "thalamus"), pair("cerebellum", "prefrontal_cortex")])
        lay(126, pred.y - 14, ["its own voice, expected:", "taken from what it hears"], size=11)
    svg.path([(912, yr), (912, motor.y + 26), (motor.x - 1, motor.y + 26)],
             pairs=[pair("prefrontal_cortex", "motor_cortex")])
    lay(320, yr - 6, [f"the readout, LayerNorm(CLS): {dims(readout)} → memory, prediction, motor; "
                      f"its tokens → the self's regions (below)"])
    lay(184, yr + 15, ["what surprise", "is measured against"], size=11)
    # 2. all its tokens -> speaking
    ctx = m.shape("prefrontal_cortex", "language_production", "context", moment=2)
    tx = 896
    svg.path([(tx, bar_bottom), (tx, speak.y + 30), (speak.right + 1, speak.y + 30)],
             pairs=[pair("prefrontal_cortex", "language_production")])
    lay(tx + 6, yr - 4, [f"all {dims(ctx)} → speaking"], size=11)   # between the scene's lane and the readout's
    # 3. the things and its body, as the workspace holds them -> motor; people -> feelings
    things = m.shape("prefrontal_cortex", "motor_cortex", "scene_things")
    persons = m.shape("prefrontal_cortex", "temporoparietal", "tokens")
    sx = spans["scene"][1] - 24
    rx = W - 28
    svg.path([(sx, bar_bottom), (sx, bar_bottom + 10), (rx, bar_bottom + 10), (rx, motor.y + 46),
              (motor.right + 1, motor.y + 46)],
             pairs=[pair("prefrontal_cortex", "motor_cortex"), pair("scene_cortex", "motor_cortex")])
    svg.path([(rx, motor.y + 46), (rx, feel.y + 24), (feel.right + 1, feel.y + 24)],
             pairs=[pair("prefrontal_cortex", "temporoparietal")])
    lay(rx - 6, yr + 20, [f"things {dims(things)}, its body {D} → motor",
                          f"all {dims(persons)} → self and other"], anchor="end", size=11)

    # 4. memory and its stores
    y = mem.y + 24
    svg.path([(lifebox.right, y), (mem.x - 1, y)], pairs=[pair("life_memory", "hippocampus")])
    svg.path([(store.x, mem.y + 34), (mem.right + 1, mem.y + 34)], pairs=[pair("episodic_store", "hippocampus")])
    svg.path([(mem.right, mem.y + 56), (store.x - 1, mem.y + 56)], pairs=[pair("hippocampus", "episodic_store")])
    svg.path([(seg.x, seg.y + 30), (store.right + 1, seg.y + 30)], pairs=[pair("event_segmenter", "episodic_store")])
    loop(mem, [pair("hippocampus", "hippocampus"), pair("hippocampus", "thalamus")], dx=24)
    loop(store, [pair("episodic_store", "episodic_store")], dx=150)
    loop(narr, [pair("narrative", "narrative"), pair("narrative", "prefrontal_cortex"),
                pair("narrative", "thalamus")], dx=250)
    event = m.shape("hippocampus", "narrative", "events")
    ey = y1 - 14
    svg.path([(mem.x + 276, mem.y), (mem.x + 276, ey), (narr.x + 30, ey), (narr.x + 30, narr.y - 1)],
             pairs=[pair("hippocampus", "narrative")])
    lay(730, ey - 5, [f"an event {dims(event[-1:])}: memory, summarised"], size=11)

    # 5. memory's state -> prediction, choosing, the self, drives; its readout -> inquiry, speaking, motor
    svg.path([(250, mem.bottom), (250, pred.y - 1)], pairs=[pair("hippocampus", "cerebellum")])
    lay(256, mem.bottom + 15, [f"memory {dims(state)}"], size=11)
    cb = 338
    svg.path([(cb, mem.bottom), (cb, choose.y + 30), (choose.right + 1, choose.y + 30)],
             pairs=[pair("hippocampus", "basal_ganglia")])
    lane12 = y2 - 16
    svg.path([(466, mem.bottom), (466, lane12), (960, lane12), (960, drives.y - 1)],
             pairs=[pair("hippocampus", "hypothalamus")])
    lay(966, lane12 - 5, [f"memory {dims(state)}"], size=11)
    cc = 506
    svg.path([(mem.right, mem.bottom - 12), (cc, mem.bottom - 12), (cc, inq.y + 30), (inq.right + 1, inq.y + 30)],
             pairs=[pair("hippocampus", "inquiry")])
    svg.path([(cc, speak.y + 50), (speak.x - 1, speak.y + 50)], pairs=[pair("hippocampus", "language_production")])
    lane23c = y3 - 14
    svg.path([(cc, lane23c), (940, lane23c), (940, motor.y - 1)], pairs=[pair("hippocampus", "motor_cortex")])
    lay(946, lane23c - 5, [f"memory's readout {dims(latent)}"], size=11)
    lay(cc + 6, lane23c - 5, [f"memory's readout {dims(latent)}: what it asks,",
                                                      "speaks and acts from"], size=11)

    # 6. surprise: prediction -> curiosity, the boundaries, the self; its choice -> the self
    sy = pred.y + 52
    svg.path([(pred.right, sy), (cur.x - 1, sy)], pairs=[pair("cerebellum", "curiosity")])
    lane12s = y2 - 34
    svg.path([(310, pred.y), (310, lane12s), (seg.cx, lane12s), (seg.cx, seg.bottom + 1)],
             pairs=[pair("cerebellum", "event_segmenter")])
    lay(seg.cx + 6, seg.bottom + 15, ["surprise (1 number)"], size=11)

    # 7. the motor cortex acts: the action, its efference copy to the cerebellum
    svg.path([(motor.x + 70, motor.bottom), (motor.x + 70, action.y - 1)], pairs=[pair("motor_cortex", "action")])
    lay(motor.x + 76, motor.bottom + 15, [f"raw {dims(motor_out.get('choice.raw', []))}, a verb, a target, speak?"],
        size=11)
    loop(action, [pair("action", "scene_cortex")], dx=110)
    lane34 = y3 + h3 + 25
    svg.path([(action.x + 20, action.y), (action.x + 20, lane34), (16, lane34), (16, pred.y + 30),
              (pred.x - 1, pred.y + 30)],
             pairs=[pair("action", "cerebellum"), pair("scene_cortex", "cerebellum"), pair("social", "cerebellum"),
                    pair("world", "cerebellum")]
             + ([pair("lexicon", "cerebellum")] if m.has("lexicon", "cerebellum") else []))
    lay(30, lane34 + 15, [f"efference copy {dims(efference)} → the cerebellum's efference model "
                          f"(with the scene's things and its body)"
                          + ("; what it said, through the lexicon, and when → its own voice expected"
                             if m.has("lexicon", "cerebellum") else "")], size=11)
    # 8. instruments it picks up, its teacher
    picks = [b[k] for k in ("advisers", "tools", "computer") if k in b]
    if picks:
        yi = y3 + h3 + 14
        stub = choose.x + 60
        svg.path([(stub, choose.bottom), (stub, yi)], "instrument", arrow=False)
        svg.path([(min([stub] + [t.cx for t in picks]), yi), (max([stub] + [t.cx for t in picks]), yi)],
                 "instrument", arrow=False)
        for t in picks:
            svg.path([(t.cx, yi), (t.cx, t.y - 1)], "instrument")
        lay(stub + 6, choose.bottom + 13, ["consult, use_tool: two of its eight actions"], size=11,
            fill=svg.hue("orange"))
    if "teacher" in b:
        t = b["teacher"]
        svg.path([(t.cx, t.y), (t.cx, speak.bottom + 1)], "training")
        lay(t.cx + 6, speak.bottom + 15, ["its top-k tokens (distillation)"], size=11, fill=svg.hue("orange"))

    # loops for what is carried, on the boxes that carry it
    loop(pred, [pair("cerebellum", "cerebellum")], dx=200)
    loop(selfb, [pair("insula", "insula"), pair("insula", "thalamus")], dx=300)
    loop(drives, [pair("hypothalamus", "brainstem")]
         + ([pair("hypothalamus", "hypothalamus")] if m.has("hypothalamus", "hypothalamus") else []), dx=110)

    # 9. the self's regions, its cortex and the neuromodulators (docs/brain-anatomy.md): each
    # with what comes in and where it goes, every traced connection named on its box
    y5 = y4 + h4 + 66
    regions5 = [
        dict(name="amygdala", x=24, w=290, title="Amygdala", kind=m.kind("amygdala"),
             lines=[("fast: how salient the percepts are, which carry it; slow: the appraisal into valence, "
                     "arousal, salience (what memory keeps) and the senses' gain", "ink2"),
                    *m.flow("amygdala"), m.status_line("amygdala")]),
        dict(name="anterior_cingulate", x=330, w=290, title="Anterior cingulate", kind=m.kind("anterior_cingulate"),
             lines=[("metacognition: is its answer right; the sense that something is off; conflict; "
                     "control to the striatum now and the workspace next", "ink2"),
                    *m.flow("anterior_cingulate"), m.status_line("anterior_cingulate")]),
        dict(name="parietal", x=636, w=290, title="Parietal · body and agency", kind=m.kind("parietal"),
             lines=[("what its choice changes (two predictions: with it and without); its body schema "
                     "and last choice as a token", "ink2"),
                    *m.flow("parietal"), m.status_line("parietal")]),
        dict(name="temporoparietal", x=942, w=294, title="Temporoparietal junction", kind=m.kind("temporoparietal"),
             lines=[("the other as seen from the self, and how they differ; how someone feels", "ink2"),
                    *m.flow("temporoparietal"), m.status_line("temporoparietal")]),
    ]
    h5 = svg.tallest(regions5)
    y6 = y5 + h5 + 66
    regions6 = [
        dict(name="self_cortex", x=24, w=600, title="Self cortex · the default-mode and salience networks' cortex",
             kind=m.kind("self_cortex"), share=m.share("self_cortex"),
             lines=m.region_lines("self_cortex") +
             [(f"one causal sequence: the workspace pooled to {c.get('self_cortex_pool', 16)}, memory, the "
               f"narrative, the five regions' tokens, then 5 queries", "ink2"),
              *m.flow("self_cortex"), m.status_line("self_cortex")]),
        dict(name="default_mode", x=640, w=596, title="Default mode · medial prefrontal and posterior cingulate",
             kind=m.kind("default_mode"),
             lines=[(f"the self-model: its own coming felt state ({m.shape('self_cortex', 'default_mode')[0]} "
                     f"queries → 24 channels); writes into the self tokens (next moment), the choice and "
                     f"speech, from zero; full strength at rest or thinking, half while engaged", "ink2"),
                    *m.flow("default_mode"), m.status_line("default_mode")]),
    ]
    h6 = svg.tallest(regions6)
    y7 = y6 + h6 + 66
    regions7 = [
        dict(name="vta", x=24, w=390, title="Dopamine · VTA and substantia nigra", kind=m.kind("vta"),
             lines=[("the reward prediction error: valence's anchor; × (1 + vigor · DA) on the striatum's input",
                     "ink2"), *m.flow("vta"), m.status_line("vta")]),
        dict(name="locus_coeruleus", x=430, w=390, title="Noradrenaline · locus coeruleus",
             kind=m.kind("locus_coeruleus"),
             lines=[("surprise against its baseline: arousal's anchor; gain per workspace stream; "
                     "exploration's temperature", "ink2"), *m.flow("locus_coeruleus"),
                    m.status_line("locus_coeruleus")]),
        dict(name="basal_forebrain", x=836, w=400, title="Acetylcholine · basal forebrain",
             kind=m.kind("basal_forebrain"),
             lines=[("expected uncertainty (1 − its felt confidence): the precision of what the thalamus "
                     "relays", "ink2"), *m.flow("basal_forebrain"), m.status_line("basal_forebrain")]),
    ]
    h7 = svg.tallest(regions7)
    svg.band(y5 - 26, h5 + 36, "The self's regions")
    svg.band(y6 - 26, h6 + 36, "The self's cortex")
    svg.band(y7 - 26, h7 + 36, "Neuromodulators: a broadcast, read from the felt state")
    svg.row(y5, regions5)
    svg.row(y6, regions6)
    svg.row(y7, regions7)

    svg.h = int(y7 + h7 + 50)
    connectome_panel(svg, m, svg.h - 6)
    return svg


def connectome_panel(svg: Svg, m: Map, y: float):
    """The night's pathways: which source can be wired to which target, and what one is."""
    data = m.data["connectome"]
    if not data.get("enabled"):
        return
    sources, targets = list(data["sources"]), list(data["targets"])
    anatomy = {tuple(p) for p in data["anatomy"]}
    candidates = set(data["candidates"])
    cell, x0 = 30, 150
    top = y + 34
    height = 34 + 70 + cell * len(sources) + 30
    fast = set((data.get("fast") or {}).get("pathways") or [])
    svg.band(y, height, "By day fast, kept at night: the pathways it may form (connectome)")
    svg.layers["boxes"].append('<g data-node="connectome">')
    svg.text(28, y + 22, "Sources (last moment) × targets (an input this moment): "
             f"{len(candidates)} pathways it may form, "
             + (f"at most {data['max_pathways']}" if data.get("max_pathways") else "no cap") + "; none at birth",
             size=13, weight=700, layer="back")
    # column heads
    for j, t in enumerate(targets):
        cx = x0 + j * cell + cell / 2
        svg.text(cx, top + 6, t.replace("basal_ganglia", "choosing").replace("hypothalamus", "drives")
                 .replace("hippocampus", "memory").replace("cerebellum", "prediction"), size=11,
                 anchor="start", layer="labels")
    # rotate heads: written as vertical text via transform
    heads = svg.layers["labels"][-len(targets):]
    svg.layers["labels"] = svg.layers["labels"][:-len(targets)]
    for j, h in enumerate(heads):
        cx = x0 + j * cell + cell / 2 + 4
        svg.layers["labels"].append(h.replace("<text ", f'<text transform="rotate(-50 {cx:.1f} {top + 60:.1f})" ')
                                    .replace(f'x="{x0 + j * cell + cell / 2:.1f}" y="{top + 6:.1f}"',
                                             f'x="{cx:.1f}" y="{top + 60:.1f}"'))
    gy = top + 70
    for i, s in enumerate(sources):
        sy = gy + i * cell
        dim = data["sources"][s]["dim"]
        svg.text(x0 - 8, sy + cell / 2 + 4, f"{s} {dim}", size=11.5, anchor="end")
        for j, t in enumerate(targets):
            cx = x0 + j * cell
            key = f"{s}->{t}"
            if key in candidates:
                svg.rect(cx + 3, sy + 3, cell - 6, cell - 6, r=4, fill=svg.hue("blue"), opacity=0.18,
                         stroke=svg.hue("blue"), sw=1)
                if key in fast:                         # a fast connection every day
                    svg.rect(cx + 9, sy + 9, cell - 18, cell - 18, r=3, fill=svg.hue("green"), opacity=0.7,
                             stroke=svg.hue("green"), sw=1)
            elif (s, t) in anatomy:
                region = data["sources"][s]["region"]
                same = region in data["targets"][t]["regions"]
                svg.rect(cx + 3, sy + 3, cell - 6, cell - 6, r=4, fill=svg["line"] if not same else svg["panel"],
                         opacity=0.55 if not same else None, stroke=svg["line"], sw=1)
    # the key and a pathway
    kx = x0 + len(targets) * cell + 40
    ky = gy + 6
    svg.rect(kx, ky - 11, 16, 16, r=4, fill=svg.hue("blue"), opacity=0.18, stroke=svg.hue("blue"))
    svg.text(kx + 24, ky + 2, "may form, where the day's evidence says it would help", size=12)
    svg.rect(kx, ky + 13, 16, 16, r=4, fill=svg["line"], opacity=0.55, stroke=svg["line"])
    svg.text(kx + 24, ky + 26, "wired already (the anatomy): never a candidate", size=12)
    svg.rect(kx, ky + 37, 16, 16, r=4, fill=svg["panel"], stroke=svg["line"])
    svg.text(kx + 24, ky + 50, "within one region: never a candidate", size=12)
    if fast:
        svg.rect(kx + 4, ky + 65, 8, 8, r=2, fill=svg.hue("green"), opacity=0.7, stroke=svg.hue("green"))
        svg.text(kx + 24, ky + 74, "a fast connection by day: kept at night where it helped", size=12)
        ky += 24
    pathway = data.get("pathway") or {}
    lines = [f"One pathway, e.g. {pathway.get('example', '').replace('->', ' → ')}:"]
    for mat in pathway.get("matrices", []):
        lines.append(f"  {mat['name']}  {dims(mat['shape'])}")
    lines += [f"  = {pathway.get('parameters', 0):,} parameters (the largest {data['largest_pathway']:,})",
              "LayerNorm(source) → down to rank " + str(data["rank"]) + " → up to the target's width;",
              "up starts at zero: born silent, it changes nothing until it learns a use.",
              "It carries the source's last moment into the target's input now.",
              "Formed at night (01:00-05:00) where the gradient evidence is several times",
              "above chance; pruned when it never comes to matter (brain/connectome_training.py).",
              "By day the same frame carries fast connections: low-rank traces written every",
              "moment, decaying in hours, kept at night where they helped (brain/plasticity.py)."]
    for i, line in enumerate(lines):
        svg.text(kx, ky + 86 + i * 18, line, size=12, weight=700 if i == 0 else 400,
                 fill=svg["ink"] if i < 1 + len(pathway.get("matrices", [])) + 1 else svg["ink2"])
    svg.layers["boxes"].append("</g>")
    svg.h = int(y + height + 14)


# ----------------------------------------------------------------------- 3: one block
def _matrices(block: Dict[str, Any]) -> Dict[str, List[int]]:
    return {mat["name"]: mat["shape"] for mat in block["matrices"]}


def _flow(svg: Svg, x: float, y: float, w: float, title: str, subtitle: str,
          steps: Sequence[Tuple[str, str, str]], first: str, total: int, kind: str) -> float:
    """One block as a column of steps ``(operation, matrix line, what flows out of it)``;
    the arrow into each step is labelled with what flows into it. Returns where it ended."""
    head = svg.box("flow-" + title, x, y, w, title, [(subtitle, "ink2"), (f"{total:,} parameters a block", "bold")],
                   kind=kind)
    cy = head.bottom
    flowing = first
    gap = 24
    for op, line, after in steps:
        body = svg.box("step-" + op, x + 18, cy + gap, w - 36, op, [(line, "ink")] if line else [],
                       kind=None, title_size=12.5)
        svg.path([(x + 40, cy), (x + 40, body.y - 1)])
        if flowing:
            svg.label(x + 48, cy + gap / 2 + 4, [fit(flowing, w - 60, 11.5)])
        cy = body.bottom
        flowing = after
    svg.path([(x + 40, cy), (x + 40, cy + gap - 1)])
    svg.label(x + 48, cy + gap / 2 + 4, [fit(flowing, w - 60, 11.5)])
    return cy + gap


def draw_block(data: Dict[str, Any], theme: str) -> Svg:
    """Picture 3: inside one workspace block, both kinds the donor has, every matrix with its
    shape in the order a token meets it; and the grown block of the senses' and narrative's stacks."""
    m = Map(data)
    c = m.config
    D = c["model_dim"]
    block = data["workspace_block"]
    T = sum(t[1] for t in m.tokens())
    svg = Svg(W, 1400, theme, "The brain's map, 3 of 4: inside one workspace block",
              "Every matrix of a workspace block, with its shape, in the order a token meets it; and the grown "
              "block the senses' and the narrative's stacks are made of.")
    svg.card()
    kinds = {k["kind"]: k for k in block["kinds"]}
    svg.heading("Inside one block",
                [f"{data['preset']} · the workspace is {block['count']} blocks: "
                 + " + ".join(f"{k['repeats']} {k['kind']}" for k in block["kinds"])
                 + f" · d {D} · a moment is {T} tokens",
                 "A matrix is [out × in], as nn.Linear stores it. Picture 3 of 4."])
    legend(svg, 806, 30)

    # the sequence of blocks
    donor = c.get("donor") or {}
    layers = donor.get("workspace_layers") or list(range(block["count"]))
    sequence = block.get("sequence") or []
    y = 128
    svg.band(y - 14, 104, "The workspace's blocks, in order")
    svg.text(28, y + 14, ("entry RMSNorm (grown, set to the scale of the donor's embeddings) → " if block.get("entry_norm")
                          else "") + f"{block['count']} blocks"
             + (" (causal)" if block.get("causal") else "") + " → LayerNorm of the CLS, the readout",
             size=12.5, fill=svg["ink2"])
    cell = (W - 56) / max(len(sequence), 1)
    for i, kind in enumerate(sequence):
        hue = "violet" if "attention" in kind and "linear" not in kind and "DeltaNet" not in kind else "blue"
        if kind == "full_attention":
            hue = "magenta"
        x = 28 + i * cell
        svg.rect(x, y + 26, cell - 4, 38, r=5, fill=svg.hue(hue), opacity=svg["tint"] * 2, stroke=svg.hue(hue))
        word = {"linear_attention": "DeltaNet", "full_attention": "attention", "cortical": "block"}.get(kind, kind)
        svg.text(x + (cell - 4) / 2, y + 42, word, size=11, anchor="middle")
        if donor:
            svg.text(x + (cell - 4) / 2, y + 57, f"donor {layers[i]}", size=11, anchor="middle", fill=svg["ink2"])

    # the two kinds of the workspace, and the grown block
    top = y + 112
    col = (W - 48 - 2 * 20) / 3
    attention = kinds.get("gated full attention")
    delta = kinds.get("Gated DeltaNet (linear attention)")
    cortical = kinds.get("grouped-query attention")
    shape = (donor.get("shape") or {})
    ends = []
    x = 24
    if attention:
        mat = _matrices(attention)
        h, kv, hd = attention["heads"], attention["kv_heads"], attention["head_dim"]
        rot, theta = shape.get("rotary_dim", hd), shape.get("rope_theta", 10_000.0)
        steps = [
            ("RMSNorm, weight 1 + w", f"attention_norm {dims(mat['attention_norm.weight'])}", f"{T} × {D}, normed"),
            ("queries, each with a gate", f"q_proj {dims(mat['attention.q_proj.weight'])}",
             f"queries {T} × {h} × {hd}, gates {T} × {h} × {hd}"),
            ("keys: fewer heads", f"k_proj {dims(mat['attention.k_proj.weight'])}", f"keys {T} × {kv} × {hd}"),
            ("values: fewer heads", f"v_proj {dims(mat['attention.v_proj.weight'])}", f"values {T} × {kv} × {hd}"),
            ("RMSNorm of each head's q and k", f"q_norm, k_norm {dims(mat['attention.q_norm.weight'])} each",
             "queries and keys, normed per head"),
            ("rotary positions", f"on the first {rot} of {hd} dims per head, θ {theta:,.0f}",
             f"q {T} × {h} × {hd}; k, v {T} × {kv} × {hd}"),
            ("attention, causal", f"softmax(q·kᵀ/√{hd})·v; each key/value head serves {h // kv} query heads",
             f"{T} × {h} × {hd}"),
            ("× sigmoid(gate), then out", f"o_proj {dims(mat['attention.o_proj.weight'])}",
             f"{T} × {D}, + the block's input"),
            ("RMSNorm, weight 1 + w", f"ffn_norm {dims(mat['ffn_norm.weight'])}", f"{T} × {D}, normed"),
            ("SwiGLU: silu(gate) ⊙ up", f"gate_proj, up_proj {dims(mat['ffn.gate_proj.weight'])} each",
             f"{T} × {attention['ffn']}"),
            ("down", f"down_proj {dims(mat['ffn.down_proj.weight'])}", f"{T} × {D}, + its input: the block's output"),
        ]
        ends.append(_flow(svg, x, top, col, f"Gated attention · {attention['repeats']} of {block['count']}",
                          f"grouped-query: {h} query heads, {kv} key/value heads of {hd}; each head's output gated",
                          steps, f"{T} × {D}", attention["parameters"], "inherited"))
        x += col + 20
    if delta:
        mat = _matrices(delta)
        kh, vh, kd, vd = delta["k_heads"], delta["v_heads"], delta["k_dim"], delta["v_dim"]
        steps = [
            ("RMSNorm, weight 1 + w", f"attention_norm {dims(mat['attention_norm.weight'])}", f"{T} × {D}, normed"),
            ("q, k and v in one", f"in_proj_qkv {dims(mat['attention.in_proj_qkv.weight'])}",
             f"{T} × {mat['attention.in_proj_qkv.weight'][0]}"),
            ("a short causal convolution, SiLU", f"conv1d {dims(mat['attention.conv1d.weight'])}: depthwise, "
             f"{delta['conv']} steps", f"q, k {T} × {kh} × {kd} (to length 1); v {T} × {vh} × {vd}"),
            ("the read-out's gate z", f"in_proj_z {dims(mat['attention.in_proj_z.weight'])}", f"z {T} × {vh} × {vd}"),
            ("write strength β = sigmoid(b)", f"in_proj_b {dims(mat['attention.in_proj_b.weight'])}",
             f"β {T} × {vh}"),
            ("decay g = −e^A · softplus(a + dt)", f"in_proj_a {dims(mat['attention.in_proj_a.weight'])}, "
             f"A_log {dims(mat['attention.A_log'])}, dt_bias {dims(mat['attention.dt_bias'])}", f"g {T} × {vh}"),
            ("the delta rule, token by token", f"a state S of {kd} × {vd} per head: S ← e^g·S + β·k(v − Sᵀk)ᵀ, "
             f"read Sᵀq", f"{T} × {vh} × {vd}"),
            ("RMSNorm, × silu(z)", f"norm {dims(mat['attention.norm.weight'])}", f"{T} × {vh * vd}"),
            ("out", f"o_proj {dims(mat['attention.o_proj.weight'])}", f"{T} × {D}, + the block's input"),
            ("RMSNorm, weight 1 + w", f"ffn_norm {dims(mat['ffn_norm.weight'])}", f"{T} × {D}, normed"),
            ("SwiGLU: silu(gate) ⊙ up", f"gate_proj, up_proj {dims(mat['ffn.gate_proj.weight'])} each",
             f"{T} × {delta['ffn']}"),
            ("down", f"down_proj {dims(mat['ffn.down_proj.weight'])}", f"{T} × {D}, + its input: the block's output"),
        ]
        ends.append(_flow(svg, x, top, col, f"Gated DeltaNet · {delta['repeats']} of {block['count']}",
                          "linear attention: a recurrent state, no positions; causal by construction",
                          steps, f"{T} × {D}", delta["parameters"], "inherited"))
        x += col + 20
    grown, users, lengths = None, [], []
    for region in data["regions"]:
        for stack in region["stacks"]:
            first = stack["distinct_blocks"][0]
            if first.get("kind") == "grouped-query attention":
                if grown is None or (not str(grown["positions"]).startswith("rotary")
                                     and str(first["positions"]).startswith("rotary")):
                    grown = first
                users.append(f"{region['title'].lower()} {stack['count']}")
    if "auditory_cortex" in m.regions:
        lengths.append(f"{m.shape('auditory_cortex', 'thalamus', 'frames')[0]} for hearing")
    if "visual_cortex" in m.regions:
        lengths.append(f"{c['video_frames'] + 1} for vision (its frames and a CLS)")
    lengths.append("the events so far for the narrative")
    target = cortical or grown
    if target:
        mat = _matrices(target)
        h, kv, hd, width = target["heads"], target["kv_heads"], target["head_dim"], target["width"]
        steps = [
            ("RMSNorm", f"attention_norm {dims(mat['attention_norm.weight'])}", f"T × {width}, normed"),
            ("queries", f"q_proj {dims(mat['attention.q_proj.weight'])}", f"queries T × {h} × {hd}"),
            ("keys: fewer heads", f"k_proj {dims(mat['attention.k_proj.weight'])}", f"keys T × {kv} × {hd}"),
            ("values: fewer heads", f"v_proj {dims(mat['attention.v_proj.weight'])}", f"values T × {kv} × {hd}"),
            ("positions", f"{target['positions']}; vision's adds learned ones before the stack instead",
             f"q T × {h} × {hd}; k, v T × {kv} × {hd}"),
            ("attention", f"softmax(q·kᵀ/√{hd})·v; each key/value head serves {h // kv} query heads "
             f"(the narrative's is causal)", f"T × {h} × {hd}"),
            ("out", f"o_proj {dims(mat['attention.o_proj.weight'])}", f"T × {width}, + the block's input"),
            ("RMSNorm", f"ffn_norm {dims(mat['ffn_norm.weight'])}", f"T × {width}, normed"),
            ("SwiGLU: silu(gate) ⊙ up", f"gate_proj, up_proj {dims(mat['ffn.gate_proj.weight'])} each",
             f"T × {target['ffn']}"),
            ("down", f"down_proj {dims(mat['ffn.down_proj.weight'])}", f"T × {width}, + its input: the block's output"),
        ]
        ends.append(_flow(svg, x, top, col, "The grown block",
                          f"grouped-query attention and SwiGLU (brain/nn.py, CorticalBlock): "
                          f"{', '.join(users)} blocks; T is {', '.join(lengths)}",
                          steps, f"T × {width}", target["parameters"], "grown"))
    svg.h = int(max(ends) + 30) if ends else 400
    return svg


# ------------------------------------------------------------------- 4: the parameters
BAND_ORDER = ("senses", "relay", "workspace", "self", "choosing", "output", "night", "other")
BAND_NAMES = {"senses": "Senses", "relay": "Relay", "workspace": "Workspace",
              "self": "Self, memory and prediction", "choosing": "Choosing", "output": "Output",
              "night": "At night", "other": "Other"}


def draw_parameters(data: Dict[str, Any], theme: str, compare: Optional[Dict[str, Any]] = None) -> Svg:
    """Picture 4: every region's parameters, inherited and grown, with bars, for this preset and
    ``compare`` beside it; the brain's totals and the frozen models off the Spark."""
    presets = [data] + ([compare] if compare else [])
    svg = Svg(W, 1200, theme, "The brain's map, 4 of 4: where the parameters are",
              "Every region's parameters, counted once each on the meta device: inherited from the donor, grown "
              "here, and the frozen models off the Spark.")
    svg.card()
    names = " and ".join(p["preset"] for p in presets)
    svg.heading("Where the parameters are",
                [f"{names} · each parameter counted once (the shared lexicon under speaking) · picture 4 of 4",
                 "Inherited: copied from the donor when a life begins, trained from then on. Grown: trained here "
                 "from random. Frozen: never trained, off the Spark."])
    legend(svg, 806, 30)
    x_name, x_area = 28, 220
    cols = []
    start = 470 if compare else 560
    width = (W - 24 - start) / len(presets)
    for i in range(len(presets)):
        cols.append(start + i * width)
    y = 136
    head_y = y
    for i, p in enumerate(presets):
        x = cols[i]
        svg.text(x, head_y, p["preset"], size=14, weight=700)
        svg.text(x, head_y + 18, "total", size=11.5, fill=svg["ink2"])
        svg.text(x + 74, head_y + 18, "inherited", size=11.5, fill=svg["ink2"])
        svg.text(x + 148, head_y + 18, "grown", size=11.5, fill=svg["ink2"])
    svg.text(x_name, head_y + 18, "region", size=11.5, fill=svg["ink2"])
    svg.text(x_area, head_y + 18, "brain area", size=11.5, fill=svg["ink2"])
    rows = sorted(data["regions"], key=lambda r: (BAND_ORDER.index(r["band"]) if r["band"] in BAND_ORDER else 99,
                                                 -r["parameters"]))
    biggest = max(r["parameters"] for p in presets for r in p["regions"]) or 1
    bar_w = width - 236
    y = head_y + 30
    band = None
    for region in rows:
        if region["band"] != band:
            band = region["band"]
            y += 6
            svg.text(x_name, y + 10, BAND_NAMES.get(band, band).upper(), size=11, weight=700, fill=svg["ink2"])
            y += 16
        svg.rect(16, y - 2, W - 32, 22, r=4, fill=svg["panel"], opacity=0.6, layer="back")
        svg.layers["boxes"].append(f"<g data-node={quoteattr(region['name'])}>")
        svg.text(x_name, y + 14, region["title"], size=12.5, weight=600)
        area = region["area"] + (" · at night" if region["band"] == "night" else "")
        svg.text(x_area, y + 14, fit(area, cols[0] - x_area - 12, 12), size=12, fill=svg["ink2"])
        for i, p in enumerate(presets):
            other = next((r for r in p["regions"] if r["name"] == region["name"]), None)
            x = cols[i]
            if other is None:
                svg.text(x, y + 14, "—", size=12)
                continue
            svg.text(x, y + 14, count(other["parameters"]), size=12.5, weight=600)
            svg.text(x + 74, y + 14, count(other["inherited"]) if other["inherited"] else "·", size=12)
            svg.text(x + 148, y + 14, count(other["grown"]) if other["grown"] else "·", size=12)
            bx = x + 214
            a = bar_w * other["inherited"] / biggest
            g = bar_w * other["grown"] / biggest
            if a > 0:
                svg.rect(bx, y + 5, max(a, 1), 10, r=2, fill=svg.hue("violet"))
            if g > 0:
                svg.rect(bx + a, y + 5, max(g, 1), 10, r=2, fill=svg.hue("aqua"))
        svg.layers["boxes"].append("</g>")
        y += 24
    # totals
    y += 8
    svg.rect(16, y - 2, W - 32, 1, r=0, fill=svg["stroke"], layer="back")
    y += 6
    svg.text(x_name, y + 14, "In the brain, on the Spark", size=13, weight=700)
    for i, p in enumerate(presets):
        t, x = p["totals"], cols[i]
        svg.text(x, y + 14, count(t["parameters"]), size=13, weight=700)
        svg.text(x + 74, y + 14, count(t["inherited"]), size=12.5, weight=600)
        svg.text(x + 148, y + 14, count(t["grown"]), size=12.5, weight=600)
        svg.text(x + 214, y + 14, f"all trainable; {t['inherited'] / t['parameters']:.0%} inherited", size=12,
                 fill=svg["ink2"])
    y += 34
    svg.text(x_name, y + 10, "FROZEN, OFF THE SPARK (NEVER TRAINED)", size=11, weight=700, fill=svg["ink2"])
    y += 18
    kinds = ["dinov2", "whisper", "speaker", "teacher"]
    for name in kinds:
        items = [next((o for o in p["off_spark"] if o["name"] == name), None) for p in presets]
        if not any(items):
            continue
        first = next(o for o in items if o)
        svg.rect(16, y - 2, W - 32, 22, r=4, fill=svg.hue("orange"), opacity=0.08, layer="back")
        svg.text(x_name, y + 14, {"dinov2": "Vision encoder", "whisper": "Hearing encoder",
                                  "speaker": "Speaker model", "teacher": "Teacher"}[name], size=12.5, weight=600)
        svg.text(x_area, y + 14, fit(first["role"], cols[0] - x_area - 12, 12), size=12, fill=svg["ink2"])
        for i, item in enumerate(items):
            if item:
                svg.text(cols[i], y + 14, count(item.get("parameters")), size=12.5, weight=600)
                svg.text(cols[i] + 74, y + 14, fit(f"{item['title'].split('/')[-1]} · {item['where']}",
                                                    width - 84, 11.5), size=11.5, fill=svg["ink2"])
        y += 24
    y += 8
    svg.text(x_name, y + 14, "Of everything it runs on (without its teacher)", size=12.5, weight=600)
    for i, p in enumerate(presets):
        t = p["totals"]
        whole = t["parameters"] + t["frozen_off_spark"]
        svg.text(cols[i], y + 14, f"{t['parameters'] / whole:.0%} trainable, of {count(whole)}", size=12.5)
    svg.h = int(y + 44)
    return svg


# ------------------------------------------------------------------------------ writing
PICTURES = ("perception", "mind", "block", "parameters")
#: The pictures drawn from the map's JSON alone (the parameters compare a second preset,
#: which ``scripts/brain_map.py`` maps): what this file's command line redraws.
FROM_JSON = ("perception", "mind", "block", "anatomy")
ROOT = Path(__file__).resolve().parents[1]


def render_all(data: Dict[str, Any], out: Path, compare: Optional[Dict[str, Any]] = None,
               names: Sequence[str] = PICTURES + ("anatomy",)) -> List[Path]:
    """Write the pictures ``names`` (all five by default) in both themes into ``out``; returns
    their paths. ``anatomy`` is ``scripts/brain_anatomy_draw.py``'s, as ``brain-anatomy-*.svg``."""
    out = Path(out)
    written = []
    draws = {"perception": draw_perception, "mind": draw_mind, "block": draw_block,
             "parameters": lambda d, t: draw_parameters(d, t, compare)}
    for theme in ("light", "dark"):
        for name in names:
            if name not in draws:
                continue
            path = out / f"brain-map-{name}-{theme}.svg"
            path.write_text(draws[name](data, theme).render(), encoding="utf-8")
            written.append(path)
    if "anatomy" in names:
        import brain_anatomy_draw

        written += brain_anatomy_draw.render(data, out)
    return written


_PNG_SCRIPT = r"""
const { chromium } = require('playwright');
(async () => {
  const jobs = JSON.parse(process.argv[2]);
  const browser = await chromium.launch();
  for (const job of jobs) {
    const page = await browser.newPage({ deviceScaleFactor: 2, viewport: { width: job.w, height: job.h } });
    await page.goto('file://' + job.svg);
    await page.screenshot({ path: job.png, clip: { x: 0, y: 0, width: job.w, height: job.h } });
    await page.close();
  }
  await browser.close();
})().catch(e => { console.error(e); process.exit(1); });
"""


def render_png(svgs: Sequence[Path]) -> List[Path]:
    """PNGs at 2x of each SVG: Playwright and the system Chromium, through node."""
    import re

    node = shutil.which("node")
    if node is None:
        raise SystemExit("--png needs node with the playwright package")
    jobs = []
    for svg in svgs:
        text = Path(svg).read_text(encoding="utf-8")
        size = re.search(r'width="(\d+)" height="(\d+)"', text)
        jobs.append({"svg": str(Path(svg).resolve()), "png": str(Path(svg).with_suffix(".png").resolve()),
                     "w": int(size.group(1)), "h": int(size.group(2))})
    with tempfile.TemporaryDirectory() as folder:
        script = Path(folder) / "shot.cjs"
        script.write_text(_PNG_SCRIPT, encoding="utf-8")
        subprocess.run([node, str(script), json.dumps(jobs)], check=True)
    return [Path(j["png"]) for j in jobs]


def main(argv: Optional[Sequence[str]] = None) -> int:
    """The command line: redraw the pictures from a map's JSON (the committed one by default),
    and with ``--png`` PNGs of them at 2x in another folder, to look at before committing."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("names", nargs="*", metavar="picture",
                        help=f"only these ({', '.join(FROM_JSON)}; default: all of them). The parameters "
                             "picture compares two presets, so scripts/brain_map.py draws it")
    parser.add_argument("--json", default=str(ROOT / "docs" / "img" / "brain-map.json"), help="the map")
    parser.add_argument("--out", default=str(ROOT / "docs" / "img"), help="folder for the pictures")
    parser.add_argument("--png", default="", help="a folder for PNGs of them at 2x")
    args = parser.parse_args(argv)
    unknown = sorted(set(args.names) - set(FROM_JSON))
    if unknown:
        parser.error(f"no picture {', '.join(unknown)} is drawn from the JSON alone; these are: {', '.join(FROM_JSON)}")
    data = json.loads(Path(args.json).read_text(encoding="utf-8"))
    written = render_all(data, Path(args.out), names=args.names or FROM_JSON)
    for path in written:
        print(f"  wrote {path}")
    if args.png:
        folder = Path(args.png)
        folder.mkdir(parents=True, exist_ok=True)
        for png in render_png([Path(shutil.copy(path, folder / path.name)) for path in written]):
            print(f"  wrote {png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
