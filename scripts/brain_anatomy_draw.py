"""Draw the brain's map as a human brain: plain SVG, light and dark, from the map's JSON.

    python scripts/brain_map_draw.py anatomy        # docs/img/brain-anatomy-light.svg and -dark.svg

Two views of one human brain, side by side, front to the left in both (and one above the
other in ``brain-anatomy-narrow-*.svg``, which a page shows on a phone's narrow screen):

* **the left hemisphere from the side**, with its lobes, its main sulci, the cerebellum and
  the brainstem, and the insula beneath the lateral sulcus as a dashed outline;
* **the brain cut down the middle**, with the corpus callosum, the cingulate gyrus, the
  fornix, the thalamus, the hypothalamus, the brainstem and the cerebellum. The deep
  structures that sit off the midline (the hippocampus, the amygdala, the basal ganglia)
  are projected onto the cut as dashed outlines.

Its eyes, ears and mouth, and the frozen senses it borrows (DINOv2 for sight, Whisper for
hearing), are drawn outside the brain where they belong: the eye with the optic path past
the thalamus to the occipital pole, the ear below the temporal lobe; what it is given of its
body comes up the spinal cord, and the action it sends goes down it.

**Where each thing is.** ``ANATOMY`` says, for each key of ``docs/img/brain-map.json`` (a
region, or a node outside the brain), which places of ``PLACES`` it is drawn at, its home
first, and its job in a few words. A place is a view and coordinates, with the anatomical
name it is labelled with. A region whose area is "no single area" (asking, the scene
cortex, its bonds), the connectome, and the stores and processes the code keeps beside the
brain go in the margin box, not at a place made up for them. A region the table does not
name yet is placed by the anatomy its area names (``AREA_WORDS``). One it still cannot
place is shown in the margin box as unplaced, and ``tests/test_brain_map.py`` fails.

**The lines.** Every traced connection in the JSON is drawn. The tensors between two nodes
are one line (``data-pairs`` names it), its width by how many numbers they carry each
moment. A line is drawn in the view where both its ends are, as a curve that bends around
the view's core (the insula, the thalamus), the way white-matter tracts are drawn. A
connection between the views is a short labelled stub at each end; one with an end in the
margin is a stub in that end's box. Its kind (onward from the senses, top-down, to action
and speech, memory and loops, a neuromodulator's broadcast, a pathway the night may grow)
is its colour, its dash and the legend's words, never its colour alone.

Nothing here is copied, traced or fetched: the outlines are this file's own coordinates,
written from general anatomy. The file has no scripts and no fonts or images from
elsewhere, and it uses the system font stack the other pictures use.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import brain_map_draw as bmd

Point = Tuple[float, float]
Rect = Tuple[float, float, float, float]

#: The picture's width (views side by side), and the narrow one's (one view above the other,
#: for a phone); each view's frame in its own coordinates (x from in front of the brain to
#: behind it, y from above it to below the spinal cord).
W = 1360
W_NARROW = 700
FRAME = (-48.0, -30.0, 624.0, 516.0)
#: How far down each view's frame reaches (the side view has no spinal cord to show).
FRAME_BOTTOM = {"lateral": 474.0, "medial": 516.0}

# ------------------------------------------------------------------------------ the outlines
#: The left hemisphere from the side: the cerebrum, its sulci, the cerebellum and brainstem.
LATERAL = {
    "cerebrum": ("M182,238 C142,250 94,248 62,232 C38,216 28,184 36,152 C46,104 82,62 140,38 "
                 "C200,14 290,8 360,16 C450,26 520,60 560,110 C590,150 604,190 596,216 "
                 "C588,244 558,266 510,282 C456,300 404,318 342,322 C282,326 222,314 190,296 "
                 "C164,282 150,262 158,250 C164,242 172,238 182,238 Z"),
    "sulci": (
        "M184,240 C240,224 320,208 392,192 C410,188 422,178 426,160",          # lateral sulcus
        "M200,234 C198,226 198,218 202,210", "M214,232 C220,224 226,218 234,214",  # its rami
        "M340,16 C332,46 322,62 318,86 C314,110 300,124 298,146 C296,168 288,182 286,206",  # central
        "M300,20 C294,50 284,76 280,100", "M276,118 C270,150 260,176 254,208",   # precentral
        "M382,24 C374,58 362,88 356,116 C350,144 340,168 334,194",              # postcentral
        "M282,72 C250,72 232,82 200,80 C170,78 140,88 112,102",                 # superior frontal
        "M268,142 C240,140 220,152 190,150 C160,150 134,160 108,172",           # inferior frontal
        "M200,270 C260,258 330,248 400,234 C430,228 448,216 458,198",           # superior temporal
        "M232,300 C280,292 320,292 372,284 C410,278 440,272 466,264",           # inferior temporal
        "M356,112 C400,114 450,124 498,150 C520,162 536,170 552,176",           # intraparietal
        "M524,234 C548,232 568,226 586,214",                                    # lateral occipital
        "M524,68 C528,78 530,88 528,98",                                        # parieto-occipital
        "M88,62 C96,74 98,86 94,98", "M60,120 C74,126 84,136 86,148",           # frontal pole
    ),
    "cerebellum": ("M398,316 C418,298 466,292 512,296 C556,300 584,318 582,346 C580,378 546,396 500,398 "
                   "C456,400 420,388 404,366 C394,352 392,330 398,316 Z"),
    "folia": ("M408,338 C456,320 530,316 578,334", "M404,356 C462,340 534,340 580,354",
              "M414,374 C470,362 530,364 570,378", "M432,390 C472,384 520,386 550,392"),
    "brainstem": ("M318,318 C310,336 296,350 296,370 C296,390 310,402 318,414 C326,428 330,446 332,462 "
                  "L368,462 C368,440 372,420 380,400 C390,376 396,344 394,316 Z"),
}
#: The brain cut down the middle: the cerebrum's inner face, the corpus callosum, the fornix,
#: the thalamus, the hypothalamus, the optic chiasm, the pituitary, the brainstem and the
#: spinal cord, the fourth ventricle, and the cerebellum's cut with its branching white matter.
MEDIAL = {
    "cerebrum": ("M206,262 C160,258 98,250 64,232 C38,216 28,184 36,152 C46,104 82,62 140,38 "
                 "C200,14 290,8 360,16 C450,26 520,60 560,110 C590,150 604,190 596,216 "
                 "C586,246 556,266 514,276 C472,288 422,300 382,306 "
                 "C342,312 292,316 252,312 C224,310 202,302 196,290 C192,280 198,268 206,262 Z"),
    "callosum": ("M188,198 C164,198 150,180 152,160 C154,132 182,116 222,112 C282,106 352,108 394,128 "
                 "C416,140 426,160 416,178 C406,194 386,196 374,186 C362,170 342,152 302,146 "
                 "C262,142 222,144 202,154 C186,162 180,174 190,184 C196,190 196,196 188,198 Z"),
    "sulci": (
        "M176,238 C142,226 122,196 126,162 C130,124 162,96 214,86 C272,76 332,76 374,84 "
        "C394,88 404,70 410,38",                                                # cingulate
        "M478,58 C470,100 454,150 434,198",                                     # parieto-occipital
        "M434,198 C470,208 522,214 580,206",                                    # calcarine
        "M300,14 C298,28 302,42 306,58",                                        # central (its end)
        "M444,264 C474,262 522,256 558,246",                                    # collateral
        "M96,72 C110,84 118,96 116,110", "M74,170 C92,176 108,186 116,198",     # frontal
    ),
    "fornix": "M374,190 C334,180 274,174 244,188 C228,196 222,214 228,238",
    "thalamus": ("M262,206 C262,190 284,180 310,180 C336,180 352,192 352,208 C352,224 334,234 308,234 "
                 "C282,234 262,224 262,206 Z"),
    "hypothalamus": ("M226,238 C230,228 248,224 262,230 C276,236 280,250 272,258 C262,266 240,266 230,258 "
                     "C222,252 222,244 226,238 Z"),
    "chiasm": "M206,266 C214,262 226,262 234,268",
    "pituitary": ("M242,266 C240,276 238,284 234,290 C226,292 222,300 228,306 C236,312 248,306 246,296 "
                  "C244,290 242,282 244,266"),
    "brainstem": ("M280,250 C292,242 334,238 362,246 C370,262 366,276 360,288 C370,300 372,326 364,344 "
                  "C356,360 352,378 350,398 C348,418 348,438 348,462 L310,462 C310,440 308,420 304,404 "
                  "C298,388 280,374 274,350 C268,328 266,308 274,292 C280,280 280,262 280,250 Z"),
    "cord": "M312,462 C314,476 316,490 318,508 M346,462 C346,476 344,490 342,508",
    "ventricle": "M366,302 L392,320 L364,340 Z",
    "cerebellum": ("M376,296 C398,276 444,270 486,280 C530,290 560,312 558,342 C556,374 524,394 480,396 "
                   "C438,398 400,386 382,364 C372,350 372,330 376,316 Z"),
    "arbor": ("M392,322 C420,318 446,314 472,312", "M472,312 C490,302 506,294 522,290",
              "M472,312 C496,314 520,320 542,330", "M472,312 C498,330 518,350 528,372",
              "M432,316 C446,304 460,294 478,286", "M432,318 C452,332 474,346 498,362",
              "M412,322 C420,340 434,360 454,378"),
}
#: The core each view's lines bend around (the insula; the thalamus), and the half-widths of
#: the ellipse their bend follows, in the view's own coordinates.
CORE = {"lateral": ((292.0, 188.0), (270.0, 150.0)), "medial": ((307.0, 206.0), (270.0, 160.0))}
#: Words on each view for its landmarks, which are not regions: its lobes, and the structures
#: of the cut. (text, x, y, anchor)
LANDMARKS = {
    "lateral": (("FRONTAL LOBE", 196, 44, "middle"), ("PARIETAL LOBE", 452, 66, "middle"),
                ("TEMPORAL LOBE", 352, 302, "middle"), ("OCCIPITAL", 556, 276, "middle"),
                ("cerebellum", 494, 422, "middle"), ("brainstem", 404, 450, "start")),
    "medial": (("corpus callosum", 300, 132, "middle"), ("cingulate gyrus", 250, 100, "middle"),
               ("fornix", 246, 172, "end"), ("spinal cord", 304, 510, "end")),
}


# -------------------------------------------------------------------------------- the places
@dataclass(frozen=True)
class Place:
    """Where something is drawn: a view (``lateral``, ``medial``), a point in it, the
    anatomical name it is labelled with, and its shape: an ellipse (``rx``, ``ry``, turned by
    ``rot`` degrees) or a band along ``strip``, ``width`` wide. ``deep``: off the midline or
    beneath the surface, so a dashed outline projected onto the view. ``label``: where its
    label goes, with its ``anchor`` (``start``, ``middle``, ``end``); None, or a spot taken,
    places it clear of the others. ``icon``: what is drawn outside the brain (``eye``,
    ``ear``, ``mouth``, ``box`` for a frozen model, ``chip`` for what it is given or sends),
    ``w`` × ``h`` for a box or chip. ``via``: the way a line leaves it into the brain."""

    view: str
    x: float
    y: float
    name: str
    rx: float = 16.0
    ry: float = 12.0
    rot: float = 0.0
    strip: Tuple[Point, ...] = ()
    width: float = 0.0
    deep: bool = False
    label: Optional[Point] = None
    anchor: str = "middle"
    icon: str = ""
    w: float = 0.0
    h: float = 0.0
    via: Tuple[Point, ...] = ()


#: Every place, by name. Regions sit where the area they stand for is in a human brain;
#: outside the brain, the eye, the ear and the mouth, the frozen senses beside them, and what
#: it is given of its body and its world, and what it sends.
PLACES: Dict[str, Place] = {
    # the left hemisphere, from the side
    "prefrontal": Place("lateral", 122, 120, "Prefrontal cortex", rx=74, ry=50, rot=-16, label=(124, 118)),
    "broca": Place("lateral", 206, 202, "Broca's area", rx=30, ry=16, rot=-14, label=(104, 196)),
    "precentral": Place("lateral", 300, 112, "Motor cortex", strip=((324, 22), (316, 66), (302, 116),
                                                                    (286, 166), (272, 204)), width=20,
                        label=(244, -14), anchor="end"),
    "wernicke": Place("lateral", 392, 212, "Wernicke's area", rx=30, ry=14, rot=-14, label=(440, 262)),
    "superior temporal": Place("lateral", 300, 231, "Auditory cortex", rx=40, ry=12, rot=-10, label=(222, 274)),
    "lateral occipital": Place("lateral", 548, 210, "Visual cortex", rx=36, ry=46, rot=10, label=(548, 150)),
    "insula": Place("lateral", 282, 210, "Insula", rx=76, ry=30, rot=-12, deep=True, label=(340, 160)),
    "angular": Place("lateral", 472, 164, "Angular gyrus", rx=30, ry=24, label=(436, 102)),
    "superior parietal": Place("lateral", 432, 74, "Parietal cortex", rx=40, ry=26, rot=12),
    "tpj": Place("lateral", 432, 196, "Temporoparietal junction", rx=22, ry=18),
    # the brain cut down the middle
    "medial prefrontal": Place("medial", 112, 124, "Medial prefrontal cortex", rx=60, ry=44, rot=-28,
                               label=(112, 124)),
    "paracentral": Place("medial", 350, 44, "Paracentral lobule", rx=30, ry=14, rot=8, label=(452, 20),
                         anchor="start"),
    "thalamus": Place("medial", 307, 207, "Thalamus", rx=40, ry=24, label=(308, 168)),
    "hypothalamus": Place("medial", 250, 245, "Hypothalamus", rx=22, ry=14, label=(200, 238), anchor="end"),
    "brainstem": Place("medial", 324, 352, "Brainstem", rx=24, ry=50, label=(262, 388), anchor="end"),
    "cerebellum": Place("medial", 470, 336, "Cerebellum", rx=72, ry=46, label=(470, 336)),
    "hippocampus": Place("medial", 330, 290, "Hippocampus", strip=((256, 294), (304, 300), (356, 286),
                                                                  (388, 252)), width=14, deep=True,
                         label=(428, 262), anchor="start"),
    "amygdala": Place("medial", 246, 288, "Amygdala", rx=14, ry=11, deep=True, label=(226, 340)),
    "basal ganglia": Place("medial", 224, 194, "Basal ganglia", rx=28, ry=19, deep=True, label=(150, 200),
                           anchor="end"),
    "precuneus": Place("medial", 444, 112, "Precuneus", rx=32, ry=28, label=(438, 79), anchor="start"),
    "calcarine": Place("medial", 510, 206, "Primary visual cortex", rx=56, ry=18, rot=4, label=(536, 166)),
    "anterior cingulate": Place("medial", 160, 130, "Anterior cingulate", rx=26, ry=16, rot=-55),
    "posterior cingulate": Place("medial", 392, 150, "Posterior cingulate", rx=22, ry=16, rot=30, label=(379, 127),
                                 anchor="start"),
    "basal forebrain": Place("medial", 212, 232, "Basal forebrain", rx=9, ry=7),
    "vta": Place("medial", 298, 264, "VTA and substantia nigra", rx=11, ry=7, label=(301, 282), anchor="middle"),
    "locus coeruleus": Place("medial", 356, 300, "Locus coeruleus", rx=6, ry=6, label=(346, 243), anchor="end"),
    "raphe": Place("medial", 324, 318, "Raphe nuclei", rx=6, ry=14),
    # outside the brain
    "eye": Place("medial", 6, 283, "Its eyes", icon="eye", label=(15, 234), anchor="middle"),
    "dinov2": Place("medial", 34, 264, "DINOv2", icon="box", w=156, h=38,
                    via=((206, 268), (262, 262), (340, 244))),
    "world": Place("medial", 376, 410, "Its world", icon="chip", w=176, h=38, via=((352, 470), (336, 420))),
    "state": Place("medial", 110, 452, "Its measured state", icon="chip", w=172, h=38,
                   via=((312, 488), (324, 424))),
    "body": Place("medial", 376, 458, "The action sent", icon="chip", w=176, h=38, via=((348, 494), (338, 440))),
    "ear": Place("lateral", 196, 384, "Its ears", icon="ear", label=(222, 388), anchor="start",
                 via=((240, 330),)),
    "whisper": Place("lateral", -44, 414, "Whisper's encoder", icon="box", w=196, h=40,
                     via=((176, 352), (230, 322))),
    "mouth": Place("lateral", 20, 290, "Its mouth", icon="mouth", label=(20, 318)),
    "words": Place("lateral", -44, 352, "Words", icon="chip", w=196, h=40),
}


@dataclass(frozen=True)
class Seat:
    """Where one key of the map is drawn: its places, home first (none: the margin box), and
    its job in a few words (empty: what the map says it does)."""

    places: Tuple[str, ...]
    job: str = ""


#: Each key of the map (a region, or a node outside the brain) and where it is drawn.
ANATOMY: Dict[str, Seat] = {
    "visual_cortex": Seat(("lateral occipital", "calcarine"), "seeing: object slots"),
    "auditory_cortex": Seat(("superior temporal",), "hearing"),
    "language_cortex": Seat(("wernicke",), "reading"),
    "language_production": Seat(("broca",), "speaking"),
    "prefrontal_cortex": Seat(("prefrontal",), "the workspace"),
    "motor_cortex": Seat(("precentral", "paracentral"), "acting: aim, move, a verb"),
    # The self's regions (docs/brain-anatomy.md), each where it is in us.
    "insula": Seat(("insula",), "the felt state"),
    "amygdala": Seat(("amygdala",), "what matters, good or bad"),
    "anterior_cingulate": Seat(("anterior cingulate",), "metacognition, control"),
    "parietal": Seat(("superior parietal",), "felt agency, its body"),
    "temporoparietal": Seat(("tpj",), "self and other"),
    "self_cortex": Seat(("posterior cingulate",), "the self's own cortex"),
    "default_mode": Seat(("medial prefrontal",), "the self-model"),
    "vta": Seat(("vta",), "dopamine"),
    "locus_coeruleus": Seat(("locus coeruleus",), "noradrenaline"),
    "basal_forebrain": Seat(("basal forebrain",), "acetylcholine"),
    "social": Seat((), "bonds: the value of a person"),
    "association": Seat(("angular",), "association: word to object"),
    "thalamus": Seat(("thalamus",), "relay and gain"),
    "brainstem": Seat(("brainstem",), "its state, one token"),
    "hypothalamus": Seat(("hypothalamus",), "drives"),
    "hippocampus": Seat(("hippocampus",), "memory"),
    "cerebellum": Seat(("cerebellum",), "prediction, surprise"),
    "basal_ganglia": Seat(("basal ganglia",), "choosing"),
    "narrative": Seat(("precuneus",), "the narrative"),
    "connectome": Seat(()),
    "camera": Seat(("eye",), "8 frames a moment"),
    "dinov2": Seat(("dinov2",), "frozen, on a GPU PC"),
    "microphone": Seat(("ear",), "2 s of sound"),
    "whisper": Seat(("whisper",), "frozen, on a GPU PC"),
    "text": Seat(("words",), "it reads, or hears said"),
    "world": Seat(("world",), "things, voices, its body"),
    "body_state": Seat(("state",), "telemetry, drives, age"),
    "action": Seat(("body",), "its body moves"),
    "lexicon": Seat(()),
    "life_memory": Seat(()),
    "episodic_store": Seat(()),
    "event_segmenter": Seat(()),
    "curiosity": Seat(()),
}
#: What leaves the brain by a way the trace does not follow as a connection: a place outside
#: it, the region it leaves from, and what it is, drawn when the map lists that region's output
#: (``outputs``). Speech leaves Broca's area as its logits over the vocabulary, for its mouth.
SINKS: Dict[str, Tuple[str, str, str]] = {"mouth": ("language_production", "GraftedSpeech.forward", "the words it says")}
#: For a region ``ANATOMY`` does not name yet: the place its area names, by the words in it.
AREA_WORDS: Tuple[Tuple[str, str], ...] = (
    (r"insula", "insula"), (r"amygdala", "amygdala"),
    (r"anterior cingulate|\bACC\b", "anterior cingulate"), (r"posterior cingulate|\bPCC\b", "posterior cingulate"),
    (r"medial prefrontal|\bmPFC\b", "medial prefrontal"), (r"temporo-?parietal|\bTPJ\b", "tpj"),
    (r"parietal", "superior parietal"), (r"ventral tegmental|\bVTA\b|substantia nigra|dopamine", "vta"),
    (r"locus coeruleus|noradrenaline|norepinephrine", "locus coeruleus"),
    (r"basal forebrain|acetylcholine|nucleus basalis", "basal forebrain"), (r"raphe|serotonin", "raphe"),
    (r"hippocamp", "hippocampus"), (r"hypothalamus", "hypothalamus"), (r"thalamus", "thalamus"),
    (r"brainstem|brain stem", "brainstem"), (r"cerebellum", "cerebellum"),
    (r"basal ganglia|striatum", "basal ganglia"), (r"precuneus", "precuneus"), (r"Broca", "broca"),
    (r"Wernicke", "wernicke"), (r"occipital|visual", "lateral occipital"),
    (r"auditory|superior temporal", "superior temporal"), (r"motor|precentral", "precentral"),
    (r"prefrontal|frontal", "prefrontal"), (r"angular|association cortex", "angular"),
)
#: A region whose area starts with this has no one home: it goes in the margin.
NO_SINGLE_AREA = "no single area"
#: The places a neuromodulator's nucleus is drawn at: a line from one is a broadcast.
NUCLEI = ("vta", "locus coeruleus", "basal forebrain", "raphe")


# ------------------------------------------------------------------------------ line kinds
@dataclass(frozen=True)
class Kind:
    """How a kind of connection is drawn: its hue (None: the line grey; ``ink``: the text
    ink), its dash, and its words in the legend."""

    hue: Optional[str]
    dash: Optional[str]
    words: str


#: The kinds of line, in the legend's order. Colour is never the only cue: each has its own
#: dash, and the legend's words. The three hues (blue, magenta, green: the palette's) pass the
#: palette validator for every pair on both backgrounds; the broadcast is the text ink.
KINDS: Dict[str, Kind] = {
    "onward": Kind(None, None, "onward: from the senses inward, and on from the workspace"),
    "topdown": Kind("magenta", "5 4", "feedback, top-down: the thalamus's gain, drives on the brainstem"),
    "output": Kind("green", "12 3 2 3", "to action and speech"),
    "memory": Kind("blue", "16 5", "memory, and loops carried to the next moment"),
    "broadcast": Kind("ink", "9 3 2 3 2 3", "a neuromodulator's broadcast, from a small nucleus"),
    "night": Kind(None, "0.1 5", "a pathway the night may grow: a candidate, none at birth"),
}
#: Bands of the map that are the senses and their relay: a line into one from higher up is top-down.
SENSE_BANDS = ("senses", "relay")
#: Nodes of memory: a line to or from one is memory.
MEMORY_NODES = ("hippocampus", "narrative", "episodic_store", "life_memory", "event_segmenter")
#: The type: a region's anatomical name, and its job.
FONT_NAME, FONT_JOB = 15.0, 13.0


# ------------------------------------------------------------------------------- the reading
@dataclass
class Link:
    """One line: the traced connections from ``a`` to ``b`` (and back, when both ways are one
    kind and drawn as one line), its kind, what they carry and how many numbers in all."""

    a: str
    b: str
    kind: str
    pairs: List[str]
    flow: float
    carries: List[str]
    both: bool = False


@dataclass
class Layout:
    """Where everything goes: each key's places and job, the margin's keys, the unplaced, the
    lines by view, the loops, the stubs between views, the margin's lines, the night's candidates."""

    places: Dict[str, List[Place]] = field(default_factory=dict)
    jobs: Dict[str, str] = field(default_factory=dict)
    margin: List[str] = field(default_factory=list)
    unplaced: List[str] = field(default_factory=list)
    lines: Dict[str, List[Link]] = field(default_factory=lambda: defaultdict(list))
    loops: List[Link] = field(default_factory=list)
    stubs: List[Link] = field(default_factory=list)
    beside: List[Link] = field(default_factory=list)
    night: Dict[str, List[Tuple[str, str, List[str]]]] = field(default_factory=lambda: defaultdict(list))
    night_elsewhere: List[str] = field(default_factory=list)
    sinks: List[Tuple[str, Place]] = field(default_factory=list)

    def links(self) -> List[Link]:
        """Every line, wherever it is drawn."""
        return [lk for v in self.lines.values() for lk in v] + self.loops + self.stubs + self.beside


def _numel(shape: Sequence[int]) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n


def _item(key: str, data: Dict[str, Any]) -> Dict[str, Any]:
    """The map's entry for ``key``: its region, else its node, else nothing."""
    region = next((r for r in data["regions"] if r["name"] == key), None)
    return region or data.get("nodes", {}).get(key) or {}


def seat(key: str, data: Dict[str, Any]) -> Tuple[List[Place], str, bool]:
    """Where ``key`` is drawn: its places (home first), its job, and whether it goes in the
    margin. A key the table does not name is placed by the anatomy its area names; with none
    found, and its area not "no single area", it has no places and is not in the margin."""
    item = _item(key, data)
    area, title, does = item.get("area", ""), item.get("title", key), item.get("does", "")
    known = ANATOMY.get(key)
    if known is not None:
        places = [PLACES[p] for p in known.places]
        return places, known.job or does, not places
    if area.lower().startswith(NO_SINGLE_AREA):
        return [], does, True
    found = []
    for words, place in AREA_WORDS:
        hit = re.search(words, area, flags=re.IGNORECASE)
        if hit and place not in [p for _, p in found]:
            found.append((hit.start(), place))
    places, views = [], set()
    for _, name in sorted(found):
        if PLACES[name].view not in views:
            places.append(PLACES[name])
            views.add(PLACES[name].view)
    job = title if title.lower() not in {p.name.lower() for p in places} else bmd.fit(does, 190, FONT_JOB)
    return places, job, False


def kind_of(a: str, b: str, edges: Sequence[Dict[str, Any]], data: Dict[str, Any],
            places: Dict[str, List[Place]]) -> str:
    """The kind of the line from ``a`` to ``b``: a broadcast from a nucleus; top-down into the
    senses or their relay from higher up; to action and speech; memory and loops (a store,
    the narrative, a connection carried to the next moment, the efference copy); else onward."""
    bands = {r["name"]: r.get("band") for r in data["regions"]}
    home = (places.get(a) or [None])[0]
    if home is not None and any(home is PLACES[n] for n in NUCLEI):
        return "broadcast"
    if bands.get(b) in SENSE_BANDS and a in bands and bands[a] not in SENSE_BANDS:
        return "topdown"
    if "output" in (bands.get(a), bands.get(b)) or "choosing" in (bands.get(a), bands.get(b)) or b == "action":
        return "output"
    if a == b or a in MEMORY_NODES or b in MEMORY_NODES or a == "action" or all(e["delayed"] for e in edges):
        return "memory"
    return "onward"


def view_of(a: str, b: str, places: Dict[str, List[Place]]) -> Optional[str]:
    """The view a line from ``a`` to ``b`` is drawn in: the one both are in; of two, the one
    more of them call home (a tie: the target's home); None if they share none."""
    pa, pb = places.get(a) or [], places.get(b) or []
    common = [v for v in ("lateral", "medial") if any(p.view == v for p in pa) and any(p.view == v for p in pb)]
    if len(common) < 2:
        return common[0] if common else None
    score = {v: (pa[0].view == v) + (pb[0].view == v) for v in common}
    best = [v for v in common if score[v] == max(score.values())]
    return best[0] if len(best) == 1 else pb[0].view


def layout(data: Dict[str, Any]) -> Layout:
    """Read the map: where each region and node is drawn, every traced connection as one line
    per pair of nodes in the view both its ends are in (or as stubs), and the night's candidates."""
    out = Layout()
    keys = [r["name"] for r in data["regions"]] + list(data.get("nodes", {}))
    keys += [k for e in data["connections"] for k in (e["from"], e["to"]) if k not in keys]
    for key in dict.fromkeys(keys):
        places, job, margin = seat(key, data)
        out.places[key], out.jobs[key] = places, job
        if margin:
            out.margin.append(key)
        elif not places:
            out.unplaced.append(key)
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for e in data["connections"]:
        grouped[(e["from"], e["to"])].append(e)
    links = {}
    for (a, b), edges in grouped.items():
        carries = [f"{e['arg']} {bmd.dims(e['shape'])}" + (" (from the last moment)" if e["delayed"] else "")
                   for e in edges]
        links[(a, b)] = Link(a, b, kind_of(a, b, edges, data, out.places), [f"{a}->{b}"],
                             float(sum(_numel(e["shape"]) for e in edges)), carries)
    for (a, b), link in sorted(links.items()):
        back = links.get((b, a))
        if a != b and back is not None and back.kind == link.kind:
            if a > b:
                continue  # drawn with its other direction
            link = Link(a, b, link.kind, link.pairs + back.pairs, max(link.flow, back.flow),
                        link.carries + [f"back: {c}" for c in back.carries], both=True)
        where = view_of(a, b, out.places)
        if a == b:
            (out.beside if a in out.margin or a in out.unplaced else out.loops).append(link)
        elif {a, b} & set(out.margin + out.unplaced):
            out.beside.append(link)
        elif where:
            out.lines[where].append(link)
        else:
            out.stubs.append(link)
    _night(data, out, set(links))
    return out


def _night(data: Dict[str, Any], out: Layout, traced: set) -> None:
    """The connectome's candidate pathways, region to region, in the view both ends are in;
    those with an end in the margin or between the views are counted (``night_elsewhere``)."""
    con = data.get("connectome") or {}
    if not con.get("enabled"):
        return
    pairs: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    for candidate in con.get("candidates", []):
        s, t = candidate.split("->")
        source = con["sources"].get(s, {}).get("region")
        for target in con["targets"].get(t, {}).get("regions", []):
            if source and target and source != target:
                pairs[(source, target)].append(candidate)
    for (a, b), names in sorted(pairs.items()):
        if (a, b) in traced:
            continue
        where = view_of(a, b, out.places)
        if where and not {a, b} & set(out.margin + out.unplaced):
            out.night[where].append((a, b, names))
        else:
            out.night_elsewhere += names


# ------------------------------------------------------------------------------- geometry
class View:
    """One view's frame on the canvas: its own coordinates, scaled by ``s`` and moved to ``ox``, ``oy``."""

    def __init__(self, name: str, ox: float, oy: float, scale: float):
        self.name, self.ox, self.oy, self.s = name, ox, oy, scale

    def at(self, x: float, y: float) -> Point:
        """A point of the view, on the canvas."""
        return self.ox + x * self.s, self.oy + y * self.s

    def back(self, x: float, y: float) -> Point:
        """A point of the canvas, in the view's coordinates."""
        return (x - self.ox) / self.s, (y - self.oy) / self.s


def _centre(place: Place) -> Point:
    if place.icon in ("box", "chip"):
        return place.x + place.w / 2, place.y + place.h / 2
    if place.strip:
        return place.strip[len(place.strip) // 2]
    return place.x, place.y


def _local(place: Place, pt: Point) -> Point:
    """``pt`` in a place's ellipse's own frame (unturned, about its centre)."""
    a = math.radians(place.rot)
    dx, dy = pt[0] - place.x, pt[1] - place.y
    return dx * math.cos(a) + dy * math.sin(a), -dx * math.sin(a) + dy * math.cos(a)


def inside(place: Place, pt: Point) -> bool:
    """Whether ``pt`` is within a place's shape."""
    if place.icon in ("box", "chip"):
        return place.x <= pt[0] <= place.x + place.w and place.y <= pt[1] <= place.y + place.h
    if place.strip:
        near = _strip_point(place, pt)
        return math.hypot(near[0] - pt[0], near[1] - pt[1]) < place.width / 2
    if place.icon:
        return math.hypot(pt[0] - place.x, pt[1] - place.y) < 16
    ux, uy = _local(place, pt)
    return (ux / place.rx) ** 2 + (uy / place.ry) ** 2 < 1


def _strip_point(place: Place, toward: Point) -> Point:
    """The point of a band's middle line nearest ``toward``."""
    best, dist = place.strip[0], 1e18
    for (x1, y1), (x2, y2) in zip(place.strip, place.strip[1:]):
        for j in range(11):
            x, y = x1 + (x2 - x1) * j / 10, y1 + (y2 - y1) * j / 10
            d = (x - toward[0]) ** 2 + (y - toward[1]) ** 2
            if d < dist:
                best, dist = (x, y), d
    return best


def anchor(place: Place, toward: Point) -> Tuple[Point, float]:
    """Where a line toward ``toward`` leaves a place, and how far short of that point it stops."""
    if place.strip:
        return _strip_point(place, toward), place.width / 2 + 2
    if place.icon in ("box", "chip"):
        cx, cy = _centre(place)
        dx, dy = toward[0] - cx, toward[1] - cy
        k = min(place.w / 2 / max(abs(dx), 1e-6), place.h / 2 / max(abs(dy), 1e-6))
        return (cx + dx * k, cy + dy * k), 3
    if place.icon:
        return (place.x, place.y), 22
    ux, uy = _local(place, toward)
    if abs(ux) + abs(uy) < 1e-6:
        return (place.x, place.y), 0
    k = 1.0 / math.sqrt((ux / place.rx) ** 2 + (uy / place.ry) ** 2)
    dx, dy = toward[0] - place.x, toward[1] - place.y
    return (place.x + dx * k, place.y + dy * k), 1.5


def tract(view: str, p: Point, q: Point, lane: int = 0) -> List[Point]:
    """A line's way from ``p`` to ``q``, bending around the view's core as tracts do in the white
    matter: its angle about the core goes the short way round (a half turn goes over the top
    between front and back, and in front between top and bottom), and it runs deeper the
    further round it goes; ``lane`` sets a second line between the same places deeper still."""
    (cx, cy), (sx, sy) = CORE[view]

    def polar(pt: Point) -> Tuple[float, float]:
        ux, uy = (pt[0] - cx) / sx, (pt[1] - cy) / sy
        return math.hypot(ux, uy), math.atan2(uy, ux)

    (rp, tp), (rq, tq) = polar(p), polar(q)
    if rp < 0.18:
        tp = tq
    if rq < 0.18:
        tq = tp
    turn = (tq - tp + math.pi) % (2 * math.pi) - math.pi
    if abs(turn) > 0.8 * math.pi:
        # a half turn: over the top between front and back, in front between top and bottom
        ways = (abs(turn), -abs(turn), 2 * math.pi - abs(turn), abs(turn) - 2 * math.pi)
        ways = [w for w in ways if abs(w) <= 1.2 * math.pi]

        def side(w: float) -> Tuple[float, float]:
            mid = tp + w / 2
            return (math.sin(mid), math.cos(mid)) if abs(math.sin(mid)) > 0.5 else (0.0, math.cos(mid))

        turn = min(ways, key=side)
    depth = min(0.62, 0.06 + 0.5 * (abs(turn) / math.pi) ** 2) + 0.08 * lane
    n = max(3, int(3 + 9 * abs(turn) / math.pi))
    points = [p]
    for i in range(1, n):
        t = i / n
        r = (rp + (rq - rp) * t) * (1 - depth * math.sin(math.pi * t))
        a = tp + turn * t
        points.append((cx + sx * r * math.cos(a), cy + sy * r * math.sin(a)))
    return points + [q]


def route(view: str, pa: Place, pb: Place, lane: int = 0) -> Tuple[List[Point], float, float]:
    """The way a line goes from place ``pa`` to place ``pb`` in a view: out along ``pa``'s way
    into the brain, round the core, in along ``pb``'s; and how far short of each end it stops."""
    va = [p for p in pa.via if not inside(pb, p)] if not pb.icon else []
    vb = [p for p in pb.via if not inside(pa, p)] if not pa.icon else []
    first = va[0] if va else (vb[-1] if vb else _centre(pb))
    last = vb[0] if vb else (va[-1] if va else _centre(pa))
    a_pt, a_gap = anchor(pa, first)
    b_pt, b_gap = anchor(pb, last)
    head, tail = [a_pt] + va, list(reversed(vb)) + [b_pt]
    middle = tract(view, head[-1], tail[0], lane)
    return head[:-1] + middle + tail[1:], a_gap, b_gap


def smooth(points: Sequence[Point]) -> str:
    """Points as one smooth path (Catmull-Rom, as cubic Béziers)."""
    if len(points) == 2:
        (x1, y1), (x2, y2) = points
        return f"M{x1:.1f},{y1:.1f} L{x2:.1f},{y2:.1f}"
    d = [f"M{points[0][0]:.1f},{points[0][1]:.1f}"]
    pts = [points[0], *points, points[-1]]
    for i in range(1, len(pts) - 2):
        p0, p1, p2, p3 = pts[i - 1], pts[i], pts[i + 1], pts[i + 2]
        c1 = (p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6)
        c2 = (p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6)
        d.append(f"C{c1[0]:.1f},{c1[1]:.1f} {c2[0]:.1f},{c2[1]:.1f} {p2[0]:.1f},{p2[1]:.1f}")
    return " ".join(d)


def _cut(points: List[Point], length: float) -> List[Point]:
    """``points`` with ``length`` px cut from the start (never past the last point)."""
    pts = list(points)
    while len(pts) > 2 and length > 0:
        (x1, y1), (x2, y2) = pts[0], pts[1]
        seg = math.hypot(x2 - x1, y2 - y1)
        if seg > length:
            k = length / seg
            return [(x1 + (x2 - x1) * k, y1 + (y2 - y1) * k)] + pts[1:]
        length -= seg
        pts = pts[1:]
    (x1, y1), (x2, y2) = pts[0], pts[-1]
    k = min(length / max(math.hypot(x2 - x1, y2 - y1), 1e-6), 0.4)
    return [(x1 + (x2 - x1) * k, y1 + (y2 - y1) * k)] + pts[1:]


def trim(points: Sequence[Point], start: float, end: float) -> List[Point]:
    """``points`` with ``start`` px cut from the beginning and ``end`` px from the end."""
    return list(reversed(_cut(list(reversed(_cut(list(points), start))), end)))


def width_of(flow: float) -> float:
    """A line's width from the numbers it carries each moment, on a log scale: 1 px for one
    number, 1.9 for a thousand, 2.8 for a million."""
    return max(1.0, min(3.4, 1.0 + 0.3 * math.log10(1.0 + flow)))


# ----------------------------------------------------------------------------- the canvas
class Canvas(bmd.Svg):
    """The picture: the brain map's SVG, keeping the box of every text drawn so labels can be
    placed clear of each other, and so the tests can hold them apart."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.texts: List[Tuple[Rect, str]] = []
        self.obstacles: List[Rect] = []
        self.solid: List[Rect] = []
        self.views: Dict[str, View] = {}
        self.bands: Dict[str, Rect] = {}
        self.moved: List[str] = []
        self.desc_caption = ""

    def text(self, x, y, s, size=12.5, weight=400, fill=None, anchor="start", layer="boxes",
             halo=False, italic=False):
        """One line of text (``brain_map_draw.Svg.text``), its box kept."""
        super().text(x, y, s, size=size, weight=weight, fill=fill, anchor=anchor, layer=layer,
                     halo=halo, italic=italic)
        self.texts.append((text_box(x, y, str(s), size, weight >= 600, anchor), str(s)))

    def free(self, box: Rect, pad: float = 3.0, soft: bool = True) -> bool:
        """Whether ``box`` is clear of every text drawn so far and of the things outside the
        brain (and, if ``soft``, of the regions' patches)."""
        others = [b for b, _ in self.texts] + self.solid + (self.obstacles if soft else [])
        return not any(overlap(box, b, pad) for b in others)

    def marker(self, colour: str) -> str:
        """An arrowhead in ``colour``, the same size whatever the line's width."""
        key = "a" + colour.strip("#")
        if key not in self.markers:
            self.markers[key] = (f'<marker id="{key}" viewBox="0 0 10 10" refX="8" refY="5" markerUnits="userSpaceOnUse" '
                                 f'markerWidth="9" markerHeight="9" orient="auto-start-reverse">'
                                 f'<path d="M0,0 L10,5 L0,10 z" fill="{colour}"/></marker>')
        return key

    def colour(self, hue: Optional[str]) -> str:
        """A kind's colour: a palette hue, the text ink, or the line grey."""
        return self["ink"] if hue == "ink" else self.hue(hue)

    def line(self, d: str, kind: str, sw: float, end: bool = True, start: bool = False,
             attrs: str = "", layer: str = "lines", title: str = ""):
        """A line of one kind along the path ``d``, with arrowheads at its end (and start), and a
        title a browser shows when the picture is opened on its own."""
        k = KINDS[kind]
        colour = self.colour(k.hue)
        a = (f'd="{d}" fill="none" stroke="{colour}" stroke-width="{sw:.2f}" stroke-linejoin="round" '
             f'stroke-linecap="{"round" if kind == "night" else "butt"}"')
        if k.dash:
            a += f' stroke-dasharray="{k.dash}"'
        if end:
            a += f' marker-end="url(#{self.marker(colour)})"'
        if start:
            a += f' marker-start="url(#{self.marker(colour)})"'
        head = f"<title>{bmd.escape(title)}</title>" if title else ""
        self.layers[layer].append(f"<g{attrs}>{head}<path {a}/></g>")


def overlap(a: Rect, b: Rect, pad: float = 0.0) -> bool:
    """Whether two boxes (left, top, right, bottom) come within ``pad`` of each other."""
    return a[0] < b[2] + pad and b[0] < a[2] + pad and a[1] < b[3] + pad and b[1] < a[3] + pad


def text_box(x: float, y: float, s: str, size: float, bold: bool, anchor: str) -> Rect:
    """The box a line of text takes: left, top, right, bottom."""
    w = bmd.tw(s, size, bold)
    x0 = x if anchor == "start" else x - w / 2 if anchor == "middle" else x - w
    return x0, y - 0.8 * size, x0 + w, y + 0.25 * size


# -------------------------------------------------------------------------------- drawing
def _outline(svg: Canvas, view: View) -> None:
    """A view's outline, in its own coordinates, under everything else, and its landmarks' words."""
    t, s = svg.t, view.s
    parts = LATERAL if view.name == "lateral" else MEDIAL
    line, ink2 = t["line"], t["ink2"]
    soft = ' stroke-linecap="round" stroke-linejoin="round"'

    def p(d, fill="none", stroke=line, width=1.4, extra=""):
        return f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{width / s:.2f}"{extra}/>'

    out = [f'<g transform="translate({view.ox:.1f},{view.oy:.1f}) scale({s:.4f})">']
    if view.name == "lateral":
        out += [p(parts["brainstem"], t["band"]), p(parts["cerebellum"], t["band"])]
        out += [p(d, width=1.0, extra=' stroke-opacity="0.6"' + soft) for d in parts["folia"]]
        out.append(p(parts["cerebrum"], t["panel"], width=1.7))
        out += [p(d, stroke=ink2, width=1.3, extra=' stroke-opacity="0.45"' + soft) for d in parts["sulci"]]
    else:
        out.append(p(parts["cerebellum"], t["band"]))
        out += [p(d, width=1.1, extra=' stroke-opacity="0.7"' + soft) for d in parts["arbor"]]
        out.append(p(parts["cerebrum"], t["panel"], width=1.7))
        out += [p(d, stroke=ink2, width=1.3, extra=' stroke-opacity="0.45"' + soft) for d in parts["sulci"]]
        out += [p(parts["brainstem"], t["band"]), p(parts["cord"], width=1.4), p(parts["ventricle"], t["card"], width=1.0),
                p(parts["callosum"], t["stroke"], width=1.2), p(parts["thalamus"], t["band"], width=1.2),
                p(parts["hypothalamus"], t["band"], width=1.2), p(parts["pituitary"], t["band"], width=1.2),
                p(parts["fornix"], width=5, extra=' stroke-opacity="0.35"' + soft),
                p(parts["chiasm"], width=4, extra=soft)]
    out.append("</g>")
    svg.layers["back"] += out
    for text, x, y, anchor_ in LANDMARKS[view.name]:
        gx, gy = view.at(x, y)
        upper = text.isupper()
        svg.text(gx, gy, text, size=11.5, weight=700 if upper else 400, fill=svg["ink2"], anchor=anchor_,
                 layer="back", italic=not upper)


def _patch(svg: Canvas, view: View, place: Place, hue: Optional[str], key: str) -> None:
    """A region's soft patch at its place: an ellipse or a band, its outline dashed if deep."""
    colour = svg.hue(hue) if hue else svg["line"]
    dash = ' stroke-dasharray="4 3"' if place.deep else ""
    opacity = svg["tint"] * (1.2 if place.deep else 1.9)
    g = [f'<g data-node="{key}" data-view="{view.name}">']
    if place.strip:
        d = smooth([view.at(*p) for p in place.strip])
        w = place.width * view.s
        g.append(f'<path d="{d}" fill="none" stroke="{colour}" stroke-opacity="{opacity:.2f}" stroke-width="{w:.1f}" '
                 f'stroke-linecap="round"/>')
        if place.deep:
            g.append(f'<path d="{d}" fill="none" stroke="{colour}" stroke-width="1.2"{dash}/>')
        xs = [view.at(*p)[0] for p in place.strip]
        ys = [view.at(*p)[1] for p in place.strip]
        svg.obstacles.append((min(xs) - w / 2, min(ys) - w / 2, max(xs) + w / 2, max(ys) + w / 2))
    else:
        cx, cy = view.at(place.x, place.y)
        rx, ry = place.rx * view.s, place.ry * view.s
        g.append(f'<ellipse cx="{cx:.1f}" cy="{cy:.1f}" rx="{rx:.1f}" ry="{ry:.1f}" '
                 f'transform="rotate({place.rot:g} {cx:.1f} {cy:.1f})" fill="{colour}" fill-opacity="{opacity:.2f}" '
                 f'stroke="{colour}" stroke-width="1.2"{dash}/>')
        r = max(rx, ry) if place.rot else 0
        svg.obstacles.append((cx - (r or rx), cy - (r or ry), cx + (r or rx), cy + (r or ry)))
    g.append("</g>")
    svg.layers["boxes"] += g


def _icon(svg: Canvas, view: View, place: Place, key: str, hue: Optional[str], job: str) -> None:
    """What is drawn outside the brain: an eye, an ear, a mouth, a frozen model's box, a chip."""
    x, y = view.at(place.x, place.y)
    ink = svg["ink"]
    g = [f'<g data-node="{key}" data-view="{view.name}">']
    if place.icon == "eye":
        g.append(f'<path d="M{x - 18:.1f},{y:.1f} C{x - 8:.1f},{y - 12:.1f} {x + 8:.1f},{y - 12:.1f} {x + 18:.1f},{y:.1f} '
                 f'C{x + 8:.1f},{y + 12:.1f} {x - 8:.1f},{y + 12:.1f} {x - 18:.1f},{y:.1f} Z" fill="{svg["panel"]}" '
                 f'stroke="{ink}" stroke-width="1.4"/><circle cx="{x + 3:.1f}" cy="{y:.1f}" r="6.5" '
                 f'fill="{svg.hue("blue")}" fill-opacity="0.55" stroke="{ink}" stroke-width="1"/>'
                 f'<circle cx="{x + 3:.1f}" cy="{y:.1f}" r="2.6" fill="{ink}"/>')
        svg.solid.append((x - 19, y - 12, x + 19, y + 12))
    elif place.icon == "ear":
        g.append(f'<path d="M{x - 6:.1f},{y + 18:.1f} C{x - 16:.1f},{y + 10:.1f} {x - 18:.1f},{y - 6:.1f} {x - 12:.1f},'
                 f'{y - 16:.1f} C{x - 4:.1f},{y - 28:.1f} {x + 16:.1f},{y - 26:.1f} {x + 18:.1f},{y - 8:.1f} '
                 f'C{x + 20:.1f},{y + 6:.1f} {x + 8:.1f},{y + 8:.1f} {x + 6:.1f},{y + 18:.1f} C{x + 4:.1f},{y + 26:.1f} '
                 f'{x - 2:.1f},{y + 26:.1f} {x - 6:.1f},{y + 18:.1f} Z" fill="{svg["panel"]}" stroke="{ink}" '
                 f'stroke-width="1.4"/><path d="M{x - 4:.1f},{y + 6:.1f} C{x - 8:.1f},{y - 4:.1f} {x - 2:.1f},'
                 f'{y - 14:.1f} {x + 6:.1f},{y - 12:.1f} C{x + 12:.1f},{y - 10:.1f} {x + 10:.1f},{y - 2:.1f} '
                 f'{x + 4:.1f},{y + 2:.1f}" fill="none" stroke="{ink}" stroke-width="1.1"/>')
        svg.solid.append((x - 18, y - 24, x + 20, y + 26))
    elif place.icon == "mouth":
        g.append(f'<path d="M{x - 18:.1f},{y:.1f} C{x - 8:.1f},{y - 9:.1f} {x - 3:.1f},{y - 5:.1f} {x:.1f},{y - 4:.1f} '
                 f'C{x + 3:.1f},{y - 5:.1f} {x + 8:.1f},{y - 9:.1f} {x + 18:.1f},{y:.1f} C{x + 8:.1f},{y + 10:.1f} '
                 f'{x - 8:.1f},{y + 10:.1f} {x - 18:.1f},{y:.1f} Z" fill="{svg.hue("red")}" fill-opacity="0.35" '
                 f'stroke="{ink}" stroke-width="1.3"/><path d="M{x - 18:.1f},{y:.1f} L{x + 18:.1f},{y:.1f}" '
                 f'stroke="{ink}" stroke-width="1"/>')
        svg.solid.append((x - 19, y - 9, x + 19, y + 9))
    else:
        w, h = place.w * view.s, place.h * view.s
        if hue:
            g.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="8" fill="{svg["panel"]}"/>'
                     f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="8" fill="{svg.hue(hue)}" '
                     f'fill-opacity="{svg["tint"]:g}" stroke="{svg.hue(hue)}" stroke-width="1.2"/>')
        else:
            g.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="8" fill="{svg["panel"]}" '
                     f'stroke="{svg["line"]}" stroke-width="1.2"/>')
        svg.solid.append((x, y, x + w, y + h))
    g.append("</g>")
    svg.layers["boxes"] += g
    if place.icon in ("box", "chip"):
        w = place.w * view.s
        svg.text(x + 9, y + 16, bmd.fit(place.name, w - 14, 13, True), size=13, weight=700)
        svg.text(x + 9, y + 31, bmd.fit(job, w - 14, 11.5), size=11.5, fill=svg["ink2"])


def _label(svg: Canvas, view: View, place: Place, job: str, key: str) -> None:
    """A place's label: its anatomical name and, smaller, its job; where the table says, or the
    first spot around it clear of the others; with a leader line when it stands apart."""
    rows = [(place.name, FONT_NAME, True), (job, FONT_JOB, False)]
    w = max(bmd.tw(t, s, b) for t, s, b in rows)
    h = FONT_NAME + 3 + FONT_JOB

    def box_at(x: float, y: float, anchor_: str) -> Rect:
        x0 = x if anchor_ == "start" else x - w / 2 if anchor_ == "middle" else x - w
        return x0, y - 0.8 * FONT_NAME, x0 + w, y - 0.8 * FONT_NAME + h + 3

    centre = view.at(*_centre(place))
    band = svg.bands[view.name]
    tries: List[Tuple[float, float, str, bool]] = []
    if place.label is not None:
        tries.append((*view.at(*place.label), place.anchor, False))
    r = max(place.rx, place.ry, place.width, 14) * view.s
    for dist in (r + 8, r + 30, r + 56, r + 84, r + 120, r + 160, r + 200):
        for ang in range(-90, 270, 20):
            a = math.radians(ang)
            x, y = centre[0] + dist * math.cos(a), centre[1] + dist * math.sin(a)
            anchor_ = "start" if math.cos(a) > 0.3 else "end" if math.cos(a) < -0.3 else "middle"
            tries.append((x, y + FONT_NAME / 2 - h / 2 + 4, anchor_, True))
    x, y, anchor_ = tries[0][:3]
    least = None  # with nowhere clear: the spot within the band that overlaps the fewest words
    for i, (tx, ty, ta, soft) in enumerate(tries):
        box = box_at(tx, ty, ta)
        within = band[0] + 4 <= box[0] and box[2] <= band[2] - 4 and band[1] + 22 <= box[1] and box[3] <= band[3] - 4
        if within and svg.free(box, soft=soft):
            x, y, anchor_ = tx, ty, ta
            if i and place.label is not None:
                svg.moved.append(f"{key} at {place.name}")  # the table's spot was taken
            break
        if within:
            clashes = sum(overlap(box, b, 3) for b in [t for t, _ in svg.texts] + svg.solid)
            if least is None or clashes < least[0]:
                least = (clashes, tx, ty, ta)
    else:
        if least is not None:
            _, x, y, anchor_ = least
        svg.moved.append(f"{key} at {place.name}: nowhere clear")
    box = box_at(x, y, anchor_)
    if not (box[0] - 6 <= centre[0] <= box[2] + 6 and box[1] - 6 <= centre[1] <= box[3] + 6):
        bx = min(max(centre[0], box[0] + 4), box[2] - 4)
        by = box[3] - 1 if centre[1] > box[3] else box[1] + 2 if centre[1] < box[1] else (box[1] + box[3]) / 2
        if box[1] <= centre[1] <= box[3]:
            bx = box[2] + 2 if centre[0] > box[2] else box[0] - 2
        edge = view.at(*anchor(place, view.back(bx, by))[0]) if not place.icon else centre
        svg.layers["labels"].append(
            f'<g data-leader="{key}"><path d="M{bx:.1f},{by:.1f} L{edge[0]:.1f},{edge[1]:.1f}" stroke="{svg["ink2"]}" '
            f'stroke-width="0.9" fill="none"/><circle cx="{edge[0]:.1f}" cy="{edge[1]:.1f}" r="2.2" '
            f'fill="{svg["ink2"]}"/></g>')
    svg.layers["labels"].append(f'<g data-label="{key}" data-view="{view.name}">')
    for i, (text, size, bold) in enumerate(rows):
        svg.text(x, y + i * (FONT_NAME + 3), text, size=size, weight=700 if bold else 400,
                 fill=svg["ink"] if bold else svg["ink2"], anchor=anchor_, layer="labels", halo=True)
    svg.layers["labels"].append("</g>")


#: Names that keep their capital in the middle of a sentence.
PROPER = ("Broca", "Wernicke", "DINOv2", "Whisper", "VTA")


def name_of(key: str, out: Layout, data: Dict[str, Any]) -> str:
    """What a key is called in the middle of a sentence: its home's anatomical name, else the
    map's title, in lower case unless it is a proper name ("its world", "Broca's area")."""
    places = out.places.get(key) or []
    name = places[0].name if places and not places[0].icon else _item(key, data).get("title", key)
    return name if name.startswith(PROPER) else name[:1].lower() + name[1:]


def hue_of(key: str, data: Dict[str, Any]) -> Optional[str]:
    """A region's colour by what its parameters are, as in the other pictures: grown aqua,
    inherited violet (a mixed region by where most of it came from), frozen orange; outside
    the brain, a frozen model orange and the rest none."""
    if not any(r["name"] == key for r in data["regions"]):
        return "orange" if (data.get("nodes", {}).get(key) or {}).get("kind") == "frozen" else None
    return bmd.KIND_HUE.get(bmd.Map(data).kind(key))


def _title(link: Link, out: Layout, data: Dict[str, Any]) -> str:
    """A line's title: its ends and what it carries."""
    arrow = " ↔ " if link.both else " → "
    carries = "; ".join(link.carries[:6]) + ("; …" if len(link.carries) > 6 else "")
    return f"{name_of(link.a, out, data)}{arrow}{name_of(link.b, out, data)}: {carries}"


def _attrs(link: Link, extra: str = "") -> str:
    return f' data-pairs="{" ".join(sorted(link.pairs))}" data-kind="{link.kind}"{extra}'


def _draw_link(svg: Canvas, view: View, link: Link, pa: Place, pb: Place, lane: int, title: str) -> None:
    """One line between two places in a view, as a tract."""
    pts, a_gap, b_gap = route(view.name, pa, pb, lane)
    pts = trim([view.at(*p) for p in pts], a_gap * view.s + (4 if link.both else 0), b_gap * view.s + 3)
    svg.line(smooth(pts), link.kind, width_of(link.flow), start=link.both, attrs=_attrs(link), title=title)


def _draw_night(svg: Canvas, view: View, pa: Place, pb: Place, names: Sequence[str]) -> None:
    """A candidate pathway of the night: faint and dotted, under the traced lines."""
    pts, _, _ = route(view.name, pa, pb, 1)
    d = smooth([view.at(*p) for p in pts])
    svg.layers["back"].append(
        f'<g data-night="{" ".join(sorted(names))}"><path d="{d}" fill="none" stroke="{svg["line"]}" '
        f'stroke-width="1.3" stroke-dasharray="{KINDS["night"].dash}" stroke-linecap="round" '
        f'stroke-opacity="0.6"/></g>')


def _draw_sinks(svg: Canvas, out: Layout, data: Dict[str, Any]) -> None:
    """The ways out of the brain the trace records as a region's output, not a connection: its
    mouth, from Broca's area, with what it carries (``data-output`` names the output)."""
    for name, (region, via, job) in SINKS.items():
        found = next((o for o in data.get("outputs", []) if o["region"] == region and o["via"] == via), None)
        place = PLACES[name]
        source = next((p for p in out.places.get(region, []) if p.view == place.view), None)
        if found is None or source is None:
            continue
        view = svg.views[place.view]
        _icon(svg, view, place, name, None, job)
        pts, a_gap, b_gap = route(view.name, source, place)
        pts = trim([view.at(*p) for p in pts], a_gap * view.s, b_gap * view.s)
        shapes = "; ".join(f"{k} {bmd.dims(v)}" for k, v in found["outputs"].items())
        svg.line(smooth(pts), "output", width_of(sum(_numel(v) for v in found["outputs"].values())),
                 attrs=f' data-output="{region}" data-kind="output"',
                 title=f"{name_of(region, out, data)} → {place.name.lower()}: {shapes}")
        out.jobs[name] = job
        out.sinks.append((name, place))


def _draw_loop(svg: Canvas, view: View, link: Link, place: Place, title: str) -> None:
    """A connection from a region to itself (carried to the next moment): a small loop on its top."""
    cx, cy = view.at(*_centre(place))
    r = 8
    if place.strip:
        x, y = cx + 10, cy - place.width * view.s / 2 - r
    else:
        x, y = cx + place.rx * view.s * 0.5, cy - place.ry * view.s * 0.85 - r + 3
    d = f"M{x - r * 0.85:.1f},{y + r * 0.55:.1f} A{r},{r} 0 1 1 {x + r * 0.85:.1f},{y + r * 0.55:.1f}"
    svg.line(d, link.kind, 1.5, attrs=_attrs(link, ' data-loop="1"'), title=title)


def _draw_stub(svg: Canvas, view: View, link: Link, place: Place, words: str, outgoing: bool, title: str) -> None:
    """One end of a connection between the views: a short line from its place, toward the other
    view where there is room, and the words saying where the other end is."""
    toward = 1 if view.name == "lateral" else -1
    centre = _centre(place)
    band = svg.bands[view.name]
    best = None
    for length in (34, 56, 80, 110, 145, 185, 230, 280):
        for turn in (30, -30, 60, -60, 90, -90, 0, 120, -120, 150, -150, 180, 45, -45, 75, -75, 105, -105,
                     135, -135, 165, -165):
            a = math.radians(turn)
            dx, dy = toward * math.cos(a), math.sin(a)
            edge = anchor(place, (centre[0] + dx * 200, centre[1] + dy * 200))[0]
            ex, ey = view.at(*edge)
            tx, ty = ex + dx * length, ey + dy * length
            anchor_ = "start" if dx > 0.2 else "end" if dx < -0.2 else "middle"
            box = text_box(tx + (4 if dx > 0.2 else -4 if dx < -0.2 else 0), ty + (14 if dy > 0.5 else -6 if dy < -0.5 else 4),
                           words, 11.5, False, anchor_)
            if band[0] + 4 < box[0] and box[2] < band[2] - 4 and band[1] + 22 < box[1] and box[3] < band[3] - 4 \
                    and svg.free(box, soft=False):
                best = (ex, ey, tx, ty, box, anchor_)
                break
        if best:
            break
    if best is None:  # nowhere clear: the first way, toward the other view
        edge = anchor(place, (centre[0] + toward * 200, centre[1] + 100))[0]
        ex, ey = view.at(*edge)
        tx, ty = ex + toward * 30, ey + 15
        anchor_ = "start" if toward > 0 else "end"
        box = text_box(tx + toward * 4, ty + 4, words, 11.5, False, anchor_)
        best = (ex, ey, tx, ty, box, anchor_)
    ex, ey, tx, ty, box, anchor_ = best
    d = f"M{ex:.1f},{ey:.1f} L{tx:.1f},{ty:.1f}" if outgoing else f"M{tx:.1f},{ty:.1f} L{ex:.1f},{ey:.1f}"
    svg.line(d, link.kind, width_of(link.flow), attrs=_attrs(link, f' data-stub="{view.name}"'), title=title)
    svg.layers["labels"].append(f'<g data-pairs="{" ".join(sorted(link.pairs))}">')
    x = box[0] if anchor_ == "start" else box[2] if anchor_ == "end" else (box[0] + box[2]) / 2
    svg.text(x, box[3] - 0.25 * 11.5, words, size=11.5, fill=svg["ink2"], anchor=anchor_, layer="labels",
             halo=True, italic=True)
    svg.solid.append(box)
    svg.layers["labels"].append("</g>")


#: A grouped stub to this many other regions or more gives their count, not their names (its
#: title, on hover, names them all).
STUB_NAMES = 2


def _stub_groups(out: Layout) -> Dict[str, List[Tuple[Link, str, bool]]]:
    """The stubs between the views, grouped by the region they leave from or arrive at: each
    region's end of every connection to the other view, ``(link, the other end, outgoing)``. One
    stub a region, however many regions of the other view it is joined to: with the self's
    regions on both sides (docs/brain-anatomy.md) a stub a connection left no room to read."""
    groups: Dict[str, List[Tuple[Link, str, bool]]] = defaultdict(list)
    for link in out.stubs:
        groups[link.a].append((link, link.b, True))
        groups[link.b].append((link, link.a, False))
    return groups


def _grouped(end: str, group: Sequence[Tuple[Link, str, bool]], out: Layout,
             data: Dict[str, Any]) -> Tuple[Link, str, bool]:
    """One stub for ``end``'s connections to the other view: a link carrying all their pairs (the
    kind and width of the widest), the words (the other end by name, or how many there are when
    ``STUB_NAMES`` or more, and which view), and whether it leaves (all outgoing) or arrives."""
    widest = max(group, key=lambda item: item[0].flow)[0]
    pairs = sorted({pair for link, _, _ in group for pair in link.pairs})
    others = list(dict.fromkeys(other for _, other, _ in group))
    outgoing = {o for _, _, o in group}
    direction = "to" if outgoing == {True} else "from" if outgoing == {False} else "with"
    view = out.places[others[0]][0].view
    if len(others) <= STUB_NAMES - 1:
        words = f"{direction} {name_of(others[0], out, data)}, {view} view"
    else:   # the names are in its title (hover), the count on the picture
        words = f"{direction} {len(others)} in the {view} view"
    link = Link(widest.a, widest.b, widest.kind, pairs, max(lk.flow for lk, _, _ in group),
                [c for lk, _, _ in group for c in lk.carries], both=len(outgoing) > 1)
    return link, words, outgoing != {False}


def _note(svg: Canvas, view: View, out: Layout) -> None:
    """Under a view: what its dashed outlines are."""
    deep = [p.name for ps in out.places.values() for p in ps if p.view == view.name and p.deep]
    if not deep:
        return
    names = ", ".join(dict.fromkeys(n.lower() for n in deep))
    words = (f"Dashed: beneath the surface ({names})" if view.name == "lateral"
             else f"Dashed: off the midline, projected ({names})")
    band = svg.bands[view.name]
    title = {"lateral": "The left side, from outside", "medial": "Cut down the middle"}[view.name].upper()
    if bmd.tw(words, 11.5) + bmd.tw(title, 11.5, True) + 40 < band[2] - band[0]:
        svg.text(band[0] + 12, band[1] + 17, words, size=11.5, fill=svg["ink2"], layer="labels", italic=True)
    else:
        svg.text(band[0] + 12, band[3] - 9, words, size=11.5, fill=svg["ink2"], layer="labels", italic=True)


# ----------------------------------------------------------------------------- the margin box
def _chip_rows(key: str, out: Layout, data: Dict[str, Any]) -> List[Tuple[str, str, List[str], List[Link]]]:
    """A margin key's connections, as rows: which way (``in``, ``out``, ``both``), the kind,
    and the names at their other ends (itself, for one carried to its own next moment)."""
    grouped: Dict[Tuple[str, str], List[Link]] = defaultdict(list)
    for lk in out.beside:
        if key not in (lk.a, lk.b):
            continue
        way = "both" if lk.both else "in" if lk.b == key else "out"
        grouped[(way, lk.kind)].append(lk)
    rows = []
    for way in ("in", "both", "out"):
        for kind in KINDS:
            lks = grouped.get((way, kind))
            if lks:
                names = {("itself" if lk.a == lk.b else name_of(lk.a if lk.b == key else lk.b, out, data))
                         for lk in lks}
                rows.append((way, kind, sorted(names, key=str.lower), lks))
    return rows


def _margin(svg: Canvas, out: Layout, data: Dict[str, Any], y: float) -> float:
    """The keys with no one place, in two groups (regions with no single area; what is kept
    beside the brain), each with what it is and its connections as stubs (in, out, both ways)."""
    regions = {r["name"] for r in data["regions"]}
    groups = [("No single place in the brain", [k for k in out.margin + out.unplaced if k in regions]),
              ("Kept beside the brain: stores and processes", [k for k in out.margin if k not in regions])]
    groups = [(title, keys) for title, keys in groups if keys]
    if not groups:
        return y
    cols = 5 if svg.w >= W else 2
    cw = (svg.w - 24 - 24 - (cols - 1) * 10) / cols
    inner = cw - 20
    chips = []
    for title, keys in groups:
        for key in keys:
            item = _item(key, data)
            words = out.jobs.get(key) or item.get("does", "")
            if key == "connectome":
                con = data.get("connectome") or {}
                drawn = sum(len(v) for v in out.night.values())
                elsewhere = len(out.night_elsewhere)
                words = (f"{item.get('area', '')}. The pathways the night may grow: {len(con.get('candidates', []))} "
                         f"candidates, at most {con.get('max_pathways')} formed, none at birth. They are the faint "
                         f"dotted lines, region to region ({drawn})"
                         + (f"; {elsewhere} more have an end in this box or in the other view" if elsewhere else "")
                         + ".")
            if key in out.unplaced:
                words = "UNPLACED: the anatomy table has no place for its area. " + words
            chips.append((title, key, item.get("title", key), bmd.wrap(words, inner, 11.5),
                          _chip_rows(key, out, data)))

    def height(chip) -> float:
        rows = chip[4]
        h = 26 + 15 * len(chip[3])
        for _, _, names, _ in rows:
            h += 15 * len(bmd.wrap("with " + ", ".join(names), inner - 36, 11.5)) + 2
        return h + 6

    rows_h = []
    for title, _ in groups:
        group = [c for c in chips if c[0] == title]
        for i in range(0, len(group), cols):
            rows_h.append((title, group[i:i + cols], max(height(c) for c in group[i:i + cols])))
    total = 14 + sum(22 + h + 8 for _, _, h in rows_h) + 4
    svg.band(y, total, "Not at one place")
    cy = y + 14
    last_title = None
    for title, row, rh in rows_h:
        if title != last_title:
            svg.text(24, cy + 12, title.upper(), size=11.5, weight=700, fill=svg["ink2"], layer="back")
            last_title = title
        cy += 22
        for c, (_, key, name, words, rows) in enumerate(row):
            cx = 24 + c * (cw + 10)
            hue = hue_of(key, data)
            svg.layers["boxes"].append(f'<g data-node="{key}" data-view="margin">')
            svg.rect(cx, cy, cw, rh, r=8, fill=svg["panel"], stroke=svg["stroke"])
            if hue:
                svg.rect(cx, cy, cw, rh, r=8, fill=svg.hue(hue), opacity=svg["tint"], stroke=svg.hue(hue), sw=1)
            svg.layers["boxes"].append("</g>")
            ty = cy + 18
            svg.text(cx + 10, ty, bmd.fit(name, inner, 13, True), size=13, weight=700)
            for piece in words:
                ty += 15
                svg.text(cx + 10, ty, piece, size=11.5, fill=svg["ink2"])
            for direction, kind, names, lks in rows:
                ty += 15
                sx = cx + 10
                link = Link(key, key, kind, sorted({p for lk in lks for p in lk.pairs}), 0, [])
                title_ = "; ".join(_title(lk, out, data) for lk in lks)
                # the arrow points the way the connection goes: from the names, to them, or both
                d = (f"M{sx + 26:.1f},{ty - 4:.1f} L{sx:.1f},{ty - 4:.1f}" if direction == "in"
                     else f"M{sx:.1f},{ty - 4:.1f} L{sx + 26:.1f},{ty - 4:.1f}")
                svg.line(d, kind, 1.8, end=True, start=direction == "both", attrs=_attrs(link, ' data-stub="margin"'),
                         layer="labels", title=title_)
                said = {"in": "from ", "out": "to ", "both": "with "}[direction] + ", ".join(names)
                for j, piece in enumerate(bmd.wrap(said, inner - 36, 11.5)):
                    if j:
                        ty += 15
                    svg.text(sx + 34, ty, piece, size=11.5)
                ty += 2
        cy += rh + 8
    return y + total


def _legend(svg: Canvas, out: Layout, y: float) -> float:
    """What the lines and patches mean, in a band of its own: each kind's line with its words
    and how many there are; the widths; the patches' colours; the dashed outlines. Side by
    side on the wide picture, one under the other on the narrow one. Returns its bottom."""
    counts: Dict[str, int] = defaultdict(int)
    for lk in out.links():
        counts[lk.kind] += 1
    counts["night"] = sum(len(v) for v in out.night.values())
    narrow = svg.w < W
    first = len(svg.layers["back"])
    x, yy = 28, y + (40 if narrow else 24)
    for name, kind in KINDS.items():
        if name == "night":
            svg.layers["back"].append(
                f'<path d="M{x:.1f},{yy - 4:.1f} L{x + 40:.1f},{yy - 4:.1f}" stroke="{svg["line"]}" stroke-width="1.6" '
                f'stroke-dasharray="{kind.dash}" stroke-linecap="round"/>')
        else:
            svg.line(f"M{x:.1f},{yy - 4:.1f} L{x + 40:.1f},{yy - 4:.1f}", name, 2.0, layer="back")
        n = counts.get(name, 0)
        words = kind.words + (f" ({n})" if n else " (none in this brain yet)")
        for i, piece in enumerate(bmd.wrap(words, (svg.w if narrow else W / 2) - x - 90, 12.5)):
            yy += 17 if i else 0
            svg.text(x + 50, yy, piece, size=12.5, fill=svg["ink2"], layer="back")
        yy += 19
    bottom = yy
    x2, yy = (x, yy + 8) if narrow else (svg.w / 2 + 30, y + 24)
    svg.text(x2, yy, "Width: the numbers a line carries each moment", size=12.5, fill=svg["ink2"], layer="back")
    yy += 20
    for i, (flow, words) in enumerate(((1, "one"), (1e3, "a thousand"), (1e6, "a million"))):
        lx = x2 + i * 130
        svg.line(f"M{lx:.1f},{yy - 4:.1f} L{lx + 34:.1f},{yy - 4:.1f}", "onward", width_of(flow), end=False,
                 layer="back")
        svg.text(lx + 42, yy, words, size=12.5, fill=svg["ink2"], layer="back")
    yy += 24
    patches = (("aqua", "grown (trained here)"), ("violet", "inherited (the donor's layers, trained)"),
               ("orange", "frozen, borrowed, off the Spark"), (None, "dashed: deep, drawn where it lies beneath the view"))
    for hue, words in patches:
        colour = svg.hue(hue) if hue else svg["ink2"]
        fill = f'fill="{colour}" fill-opacity="{svg["tint"] * 1.9:.2f}"' if hue else 'fill="none" stroke-dasharray="4 3"'
        svg.layers["back"].append(f'<ellipse cx="{x2 + 10:.1f}" cy="{yy - 4:.1f}" rx="10" ry="6.5" {fill} '
                                  f'stroke="{colour}" stroke-width="1.2"/>')
        svg.text(x2 + 28, yy, words, size=12.5, fill=svg["ink2"], layer="back")
        yy += 19
    height = max(bottom, yy) - y + 4
    svg.band(y, height, "How to read it")
    svg.layers["back"].insert(first, svg.layers["back"].pop())  # the band under what it holds
    return y + height


# -------------------------------------------------------------------------------- the picture
def draw_anatomy(data: Dict[str, Any], theme: str, narrow: bool = False) -> Canvas:
    """The picture: the two views with every region at its place, every traced connection as
    a line or a stub, the night's candidates, the legend, the margin box, a title and caption.
    ``narrow``: one view above the other, for a phone's width."""
    out = layout(data)
    regions = len(data["regions"])
    width = W_NARROW if narrow else W
    svg = Canvas(width, 1000, theme, "The brain's map as a human brain", describe(data, out))
    svg.card()
    pairs = len({(e["from"], e["to"]) for e in data["connections"]})
    svg.desc_caption = (f"{data['preset']}: its {regions} regions at the places in a human brain they stand for, "
                        f"and the {len(data['connections'])} connections a moment makes between them, as {pairs} "
                        "tracts. Read from the code (docs/img/brain-map.json); the outlines follow general anatomy. "
                        "Front is to the left in both views.")
    svg.heading("Its brain, drawn as a human brain", [svg.desc_caption], width=width - 60)
    gap = 10
    top = 98 + 19 * (len(bmd.wrap(svg.desc_caption, width - 60, 13.5)) - 2) if narrow else 98
    fx0, fy0, fx1, fy1 = FRAME
    band_w = width - 24 if narrow else (width - 24 - gap) / 2
    scale = (band_w - 12) / (fx1 - fx0)
    band_h = (fy1 - fy0) * scale + 30
    if narrow:
        lat_h = (FRAME_BOTTOM["lateral"] - fy0) * scale + 30 + 16
        med_h = (FRAME_BOTTOM["medial"] - fy0) * scale + 30 + 16
        svg.bands = {"lateral": (12, top, width - 12, top + lat_h),
                     "medial": (12, top + lat_h + gap, width - 12, top + lat_h + gap + med_h)}
    else:
        svg.bands = {"lateral": (12, top, 12 + band_w, top + band_h),
                     "medial": (12 + band_w + gap, top, width - 12, top + band_h)}
    views = {name: View(name, x0 + 6 - fx0 * scale, y0 + 26 - fy0 * scale, scale)
             for name, (x0, y0, _, _) in svg.bands.items()}
    svg.views = views
    titles = {"lateral": "The left side, from outside", "medial": "Cut down the middle"}
    for name, (x0, y0, x1, y1) in svg.bands.items():
        svg.band(y0, y1 - y0, titles[name], x=x0, w=x1 - x0)
    for view in views.values():
        _outline(svg, view)
    for key, places in out.places.items():
        for place in places:
            view = views[place.view]
            if place.icon:
                _icon(svg, view, place, key, hue_of(key, data), out.jobs[key])
            else:
                _patch(svg, view, place, hue_of(key, data), key)
    for name, cands in out.night.items():
        for a, b, names in cands:
            pa = next(p for p in out.places[a] if p.view == name)
            pb = next(p for p in out.places[b] if p.view == name)
            _draw_night(svg, views[name], pa, pb, names)
    for name, links in out.lines.items():
        lanes: Dict[Tuple[str, str], int] = defaultdict(int)
        for link in links:
            pa = next(p for p in out.places[link.a] if p.view == name)
            pb = next(p for p in out.places[link.b] if p.view == name)
            ends = tuple(sorted((pa.name, pb.name)))
            _draw_link(svg, views[name], link, pa, pb, lanes[ends], _title(link, out, data))
            lanes[ends] += 1
    for link in out.loops:
        place = out.places[link.a][0]
        _draw_loop(svg, views[place.view], link, place, _title(link, out, data))
    _draw_sinks(svg, out, data)
    # labels: the regions' first, at the places the table gives them; then what is outside
    labelled = [(key, place) for key, places in out.places.items() for place in places] + out.sinks
    for key, place in sorted(labelled, key=lambda kp: bool(kp[1].icon)):
        if place.icon not in ("box", "chip"):
            _label(svg, views[place.view], place, out.jobs[key], key)
    for end, group in _stub_groups(out).items():
        place = out.places[end][0]
        link, words, outgoing = _grouped(end, group, out, data)
        _draw_stub(svg, views[place.view], link, place, words, outgoing,
                   "; ".join(_title(lk, out, data) for lk, _, _ in group))
    for view in views.values():
        _note(svg, view, out)
    bottom = _legend(svg, out, max(b[3] for b in svg.bands.values()) + gap)
    end = _margin(svg, out, data, bottom + 10)
    svg.h = int(end + 14)
    return svg


def describe(data: Dict[str, Any], out: Layout) -> str:
    """The picture's description for screen readers: the regions by view, the margin, the lines."""
    by_view: Dict[str, List[str]] = defaultdict(list)
    for places in out.places.values():
        for p in places:
            if not p.icon and p.name not in by_view[p.view]:
                by_view[p.view].append(p.name)
    margin = [_item(k, data).get("title", k) for k in out.margin]
    return ("The brain's map drawn as a human brain, read from docs/img/brain-map.json. On the left side of "
            "the brain: " + ", ".join(by_view["lateral"]) + ". Cut down the middle: " + ", ".join(by_view["medial"])
            + ". Its eyes, ears and mouth, and the frozen DINOv2 and Whisper, are outside it. Not at one place: "
            + ", ".join(margin) + ". Every traced connection is a line between its regions, its kind by colour "
            "and dash.")


#: The picture's themes, as the other pictures have them.
THEMES = ("light", "dark")
#: The picture's files: docs/img/brain-anatomy-{theme}.svg.
NAME = "brain-anatomy"


#: The picture's two layouts: views side by side, and one above the other for a phone
#: (``docs/img/brain-anatomy-narrow-{theme}.svg``, which a page shows on a narrow screen).
LAYOUTS = {"": False, "-narrow": True}


def render(data: Dict[str, Any], out_dir: Path) -> List[Path]:
    """Write the picture in both themes and both layouts into ``out_dir``; returns the paths."""
    written = []
    for suffix, narrow in LAYOUTS.items():
        for theme in THEMES:
            path = Path(out_dir) / f"{NAME}{suffix}-{theme}.svg"
            path.write_text(draw_anatomy(data, theme, narrow).render(), encoding="utf-8")
            written.append(path)
    return written
