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
the view's core (the insula, the thalamus), the way white-matter tracts are drawn; a small
nucleus's broadcasts are one fan, a trunk that branches to each region it reaches. A
connection between the views is a short tick at each end, one a region a direction, and is
listed by name under "Between the two views"; one with an end in the margin is a row in that
end's box. Its kind (onward from the senses, top-down, to action and speech, memory and
loops, a neuromodulator's broadcast, a pathway the night may grow) is its colour, its dash
and the legend's words, never its colour alone.

**The labels.** Every line is drawn first, and kept (``courses``, and a grid of the cells they
cross), so the words go where no line runs: inside a region's patch when they fit, else at
the nearest clear spot, chosen for the shortest leader that crosses the fewest lines and no
other region's patch. The labels with the least room near them are set first; the small
nuclei share one block, a leader from each entry to its nucleus, as atlases label them.
``tests/test_brain_map.py`` holds that no label sits on a line.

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
W = 1440
W_NARROW = 860
#: Each view's scale: the cut, where most lines run and the smallest places are, gets what the
#: side view leaves of the width; on the narrow picture each gets its own width.
SCALES = {"lateral": 0.9, "narrow lateral": 1.0, "narrow medial": 1.2}
FRAME = (-48.0, -30.0, 624.0, 516.0)
#: How far down each view's frame reaches (the side view has no spinal cord to show), and how far
#: up (the cut keeps a strip above the brain for the labels of its crowded middle).
FRAME_BOTTOM = {"lateral": 490.0, "medial": 516.0}
FRAME_TOP = {"lateral": -60.0, "medial": -50.0}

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
    "broca": Place("lateral", 206, 202, "Broca's area", rx=30, ry=16, rot=-14, label=(152, 190), anchor="end"),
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
    # the entorhinal cortex: on the parahippocampal gyrus, in front of and beneath the hippocampus
    "entorhinal": Place("medial", 284, 314, "Entorhinal cortex", rx=18, ry=8, rot=-12, deep=True),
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
    "dinov2": Place("medial", 40, 264, "DINOv2", icon="box", w=126, h=38,
                    via=((206, 268), (262, 262), (340, 244))),
    "world": Place("medial", 376, 410, "Its world", icon="chip", w=176, h=38, via=((352, 470), (336, 420))),
    "state": Place("medial", 110, 452, "Its measured state", icon="chip", w=172, h=38,
                   via=((312, 488), (324, 424))),
    "body": Place("medial", 376, 458, "The action sent", icon="chip", w=176, h=38, via=((348, 494), (338, 440))),
    "ear": Place("lateral", 196, 384, "Its ears", icon="ear", label=(222, 388), anchor="start",
                 via=((240, 330),)),
    "whisper": Place("lateral", -44, 414, "Whisper's encoder", icon="box", w=196, h=40,
                     via=((176, 352), (230, 322))),
    "mouth": Place("lateral", 20, 290, "Its mouth", icon="mouth", label=(26, 320)),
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
    "amygdala": Seat(("amygdala",), "what matters"),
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
    "thalamus": Seat(("thalamus",), "relay, gain"),
    "brainstem": Seat(("brainstem",), "its state"),
    "hypothalamus": Seat(("hypothalamus",), "drives"),
    "hippocampus": Seat(("hippocampus",), "memory"),
    "entorhinal": Seat(("entorhinal",), "the inner compass"),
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
    (r"entorhinal|retrosplenial|head direction|grid cell", "entorhinal"),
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
        #: every line's course on the canvas, as points, and whose it is ("line", "night", a
        #: label's leader as "leader:<key>"), so labels are placed off them and tests can check
        self.courses: List[Tuple[List[Point], str]] = []
        #: every label's box and words, and the key it labels
        self.labels: List[Tuple[Rect, str, str]] = []
        self.grid: Optional["Grid"] = None
        #: each region's patch box, and its key; and its place and view, for exact tests
        self.patches: List[Tuple[Rect, str]] = []
        self.shapes: List[Tuple[Place, "View", str]] = []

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

    def cover(self) -> Dict[Tuple[int, int], set]:
        """Which regions' patches cover each cell of the grid (their shapes), worked out once."""
        if getattr(self, "_cover", None) is None:
            cells: Dict[Tuple[int, int], set] = defaultdict(set)
            c = Grid.CELL
            for (box, key), (place, view, _) in zip(self.patches, self.shapes):
                for gx in range(int(box[0] // c), int(box[2] // c) + 1):
                    for gy in range(int(box[1] // c), int(box[3] // c) + 1):
                        if inside(place, view.back((gx + 0.5) * c, (gy + 0.5) * c)):
                            cells[(gx, gy)].add(key)
            self._cover = cells
        return self._cover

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
             attrs: str = "", layer: str = "lines", title: str = "", course: Optional[Sequence[Point]] = None):
        """A line of one kind along the path ``d``, with arrowheads at its end (and start), and a
        title a browser shows when the picture is opened on its own. ``course``: the points it
        runs through on the canvas, kept so no label is put on it."""
        if course is not None:
            self.courses.append((list(course), "line"))
            if self.grid is not None:
                self.grid.mark(course, sw)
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


class Grid:
    """Where lines run on the canvas, cell by cell (a summed-area table over them), so a label
    can be tested against every line at once."""

    CELL = 3

    def __init__(self, width: float, height: float):
        self.nx, self.ny = int(width / self.CELL) + 3, int(height / self.CELL) + 3
        self.cells = bytearray(self.nx * self.ny)
        self.table: Optional[List[int]] = None

    def mark(self, points: Sequence[Point], width: float) -> None:
        """The cells a line through ``points``, ``width`` wide, runs over (with a pixel to spare)."""
        c, r = self.CELL, width / 2 + 1.5
        for (x1, y1), (x2, y2) in zip(points, points[1:]):
            n = max(1, int(math.hypot(x2 - x1, y2 - y1) / 1.5))
            for i in range(n + 1):
                x, y = x1 + (x2 - x1) * i / n, y1 + (y2 - y1) * i / n
                for gy in range(max(0, int((y - r) // c)), min(self.ny - 1, int((y + r) // c)) + 1):
                    row = gy * self.nx
                    for gx in range(max(0, int((x - r) // c)), min(self.nx - 1, int((x + r) // c)) + 1):
                        self.cells[row + gx] = 1
        self.table = None

    def along(self, p: Point, q: Point) -> int:
        """How many points along the segment from ``p`` to ``q`` (every 3 px) lie on a line."""
        n = max(1, int(math.hypot(q[0] - p[0], q[1] - p[1]) / 3))
        c = self.CELL
        hits = 0
        for i in range(n + 1):
            x, y = p[0] + (q[0] - p[0]) * i / n, p[1] + (q[1] - p[1]) * i / n
            gx, gy = int(x // c), int(y // c)
            if 0 <= gx < self.nx and 0 <= gy < self.ny and self.cells[gy * self.nx + gx]:
                hits += 1
        return hits

    def busy(self, box: Rect) -> bool:
        """Whether any line runs through ``box``."""
        nx, c = self.nx, self.CELL
        if self.table is None:
            table = [0] * ((nx + 1) * (self.ny + 1))
            for gy in range(self.ny):
                run, base, above = 0, (gy + 1) * (nx + 1), gy * (nx + 1)
                for gx in range(nx):
                    run += self.cells[gy * nx + gx]
                    table[base + gx + 1] = table[above + gx + 1] + run
            self.table = table
        x0, y0 = max(0, int(box[0] // c)), max(0, int(box[1] // c))
        x1, y1 = min(nx, int(box[2] // c) + 1), min(self.ny, int(box[3] // c) + 1)
        if x1 <= x0 or y1 <= y0:
            return False
        t, w = self.table, nx + 1
        return t[y1 * w + x1] - t[y0 * w + x1] - t[y1 * w + x0] + t[y0 * w + x0] > 0


def crosses(p: Point, q: Point, box: Rect) -> bool:
    """Whether the segment from ``p`` to ``q`` passes through ``box`` (Liang and Barsky's clip)."""
    dx, dy = q[0] - p[0], q[1] - p[1]
    t0, t1 = 0.0, 1.0
    for edge, room in ((-dx, p[0] - box[0]), (dx, box[2] - p[0]), (-dy, p[1] - box[1]), (dy, box[3] - p[1])):
        if edge == 0:
            if room < 0:
                return False
            continue
        t = room / edge
        if edge < 0:
            t0 = max(t0, t)
        else:
            t1 = min(t1, t)
        if t0 > t1:
            return False
    return True


def course_crosses(points: Sequence[Point], box: Rect) -> bool:
    """Whether a line through ``points`` passes through ``box``."""
    return any(crosses(a, b, box) for a, b in zip(points, points[1:]))


def curve(points: Sequence[Point], steps: int = 6) -> List[Point]:
    """The points ``smooth`` draws its curve through, sampled ``steps`` times a stretch."""
    if len(points) <= 2:
        return list(points)
    out = [points[0]]
    pts = [points[0], *points, points[-1]]
    for i in range(1, len(pts) - 2):
        p0, p1, p2, p3 = pts[i - 1], pts[i], pts[i + 1], pts[i + 2]
        c1 = (p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6)
        c2 = (p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6)
        for k in range(1, steps + 1):
            t = k / steps
            m = 1 - t
            out.append((m ** 3 * p1[0] + 3 * m * m * t * c1[0] + 3 * m * t * t * c2[0] + t ** 3 * p2[0],
                        m ** 3 * p1[1] + 3 * m * m * t * c1[1] + 3 * m * t * t * c2[1] + t ** 3 * p2[1]))
    return out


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


def _landmarks(svg: Canvas, view: View) -> None:
    """The words for a view's landmarks (its lobes; the structures of the cut), each at its
    spot or the nearest one clear of every line and word; with none near, a callout from the
    nearest clear spot further off, a leader to the structure (``callout``)."""
    band = svg.bands[view.name]
    leaders = [c for c, owner in svg.courses if owner.startswith("leader:")]
    for text, x, y, anchor_ in LANDMARKS[view.name]:
        upper = text.isupper()
        gx, gy = view.at(x, y)
        for dx, dy in sorted(((dx, dy) for dx in range(-120, 121, 6) for dy in range(-36, 37, 4)),
                             key=lambda d: abs(d[0]) + 3 * abs(d[1])):
            box = text_box(gx + dx, gy + dy, text, 11.5, upper, anchor_)
            if band[0] + 4 < box[0] and box[2] < band[2] - 4 and band[1] + 22 < box[1] and box[3] < band[3] - 4 \
                    and not svg.grid.busy(_grow(box, 1)) and svg.free(box, pad=2, soft=False) \
                    and not any(course_crosses(c, _grow(box, 1)) for c in leaders):
                svg.text(gx + dx, gy + dy, text, size=11.5, weight=700 if upper else 400, fill=svg["ink2"],
                         anchor=anchor_, layer="back", italic=not upper)
                svg.labels.append((box, text, "landmark"))
                break
        else:
            spot = Place(view.name, x, y, text, rx=4, ry=4)
            callout(svg, view, spot, [(text, 11.5, False)], f"landmark:{text}", reach=260, italic=not upper)


def _grow(box: Rect, by: float) -> Rect:
    return box[0] - by, box[1] - by, box[2] + by, box[3] + by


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
        svg.patches.append((svg.obstacles[-1], key))
        svg.shapes.append((place, view, key))
    else:
        cx, cy = view.at(place.x, place.y)
        rx, ry = place.rx * view.s, place.ry * view.s
        g.append(f'<ellipse cx="{cx:.1f}" cy="{cy:.1f}" rx="{rx:.1f}" ry="{ry:.1f}" '
                 f'transform="rotate({place.rot:g} {cx:.1f} {cy:.1f})" fill="{colour}" fill-opacity="{opacity:.2f}" '
                 f'stroke="{colour}" stroke-width="1.2"{dash}/>')
        r = max(rx, ry) if place.rot else 0
        svg.obstacles.append((cx - (r or rx), cy - (r or ry), cx + (r or rx), cy + (r or ry)))
        svg.patches.append((svg.obstacles[-1], key))
        svg.shapes.append((place, view, key))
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


#: How wide a label's name and its job may run before they wrap to a second line.
NAME_WIDTH, JOB_WIDTH = 132.0, 140.0


def _label(svg: Canvas, view: View, place: Place, job: str, key: str) -> None:
    """A place's label: its anatomical name and, smaller, its job, each on up to two lines
    (``callout``)."""
    rows = [(piece, FONT_NAME, True) for piece in bmd.wrap(place.name, NAME_WIDTH, FONT_NAME, True)]
    rows += [(piece, FONT_JOB, False) for piece in bmd.wrap(job, JOB_WIDTH, FONT_JOB)]
    callout(svg, view, place, rows, key)


Member = Tuple[Place, int, str]


def callout(svg: Canvas, view: View, place: Place, rows: Sequence[Tuple[str, float, bool]], key: str,
            near: Optional[Point] = None, reach: float = 560, italic: bool = False, optional: bool = False,
            members: Sequence[Member] = ()) -> bool:
    """Words for a place, as atlases set them: inside its patch when they fit there, else at the
    nearest spot (to ``near``, a point on the canvas, or the place) where they cross no line and
    no other words or patch, with a leader line to the place when they stand apart. Each row is
    ``(text, size, bold)``. ``members``: one block of words for several places (each its place,
    the row its words start at, and its key), a leader from that row to each. Of the clear spots,
    the one whose leaders are shortest, cross the fewest lines and pass over no other patch.
    Returns whether a clear spot was found within ``reach``; with none, an ``optional`` label is
    left out, and any other is set where it overlaps the fewest lines (``moved`` says so)."""
    gap = 3.0
    members = list(members) or [(place, 0, key)]
    keys = {k for _, _, k in members}
    w = max(bmd.tw(t, size, bold) for t, size, bold in rows)
    h = sum(size for _, size, _ in rows) + gap * (len(rows) - 1) + 3
    first = rows[0][1]
    tops = [sum(size + gap for _, size, _ in rows[:i]) for i in range(len(rows))]
    spots_of = [view.at(*_centre(p)) for p, _, _ in members]
    centre = near or (sum(x for x, _ in spots_of) / len(spots_of), sum(y for _, y in spots_of) / len(spots_of))
    band = svg.bands[view.name]
    own = [b for b, k in svg.patches if k == key]
    leaders = [c for c, owner in svg.courses if owner.startswith("leader:")]
    cover = svg.cover()

    def box_of(x: float, y: float, anchor_: str) -> Rect:
        x0 = x if anchor_ == "start" else x - w / 2 if anchor_ == "middle" else x - w
        return x0, y - 0.8 * first, x0 + w, y - 0.8 * first + h

    def leaders_of(box: Rect) -> List[Tuple[Point, Point]]:
        lines = []
        for (p, row, _), spot in zip(members, spots_of):
            target = near or spot
            if len(members) == 1:
                if box[0] - 4 <= target[0] <= box[2] + 4 and box[1] - 4 <= target[1] <= box[3] + 4:
                    continue
                bx, by = min(max(target[0], box[0]), box[2]), min(max(target[1], box[1]), box[3])
            else:  # from the side of its row nearer the place
                bx = box[2] + 2 if target[0] > (box[0] + box[2]) / 2 else box[0] - 2
                by = box[1] + tops[row] + rows[row][1] * 0.45
            edge = target if (near or p.icon) else view.at(*anchor(p, view.back(bx, by))[0])
            lines.append(((bx, by), edge))
        return lines

    def over(line: Tuple[Point, Point]) -> int:
        """How many other regions' patches a leader passes over (their shapes, not their boxes)."""
        (bx, by), (ex, ey) = line
        n, c, found = max(1, int(math.hypot(ex - bx, ey - by) / 3)), Grid.CELL, set()
        for i in range(n + 1):
            found |= cover.get((int((bx + (ex - bx) * i / n) // c), int((by + (ey - by) * i / n) // c)), set())
        return len(found - keys)

    tries: List[Tuple[float, float, str]] = []
    if own and not place.icon and not place.strip and near is None and len(members) == 1:
        # inside its own patch, where the words fit within it: its middle first
        room_x, room_y = place.rx * view.s - w / 2, place.ry * view.s * 0.95 - h / 2
        if room_x >= 0 and room_y >= -2:
            inside_spots = sorted(((dx, dy) for dx in range(-int(room_x), int(room_x) + 1, 4)
                                   for dy in range(-int(max(room_y, 0)), int(max(room_y, 0)) + 1, 3)),
                                  key=lambda d: math.hypot(*d))
            tries += [(centre[0] + dx, centre[1] + dy - h / 2 + 0.8 * first, "middle") for dx, dy in inside_spots]
    if place.label is not None and near is None:
        tries.append((*view.at(*place.label), place.anchor))
    spots = sorted((math.hypot(dx * 0.75, dy), dx, dy) for dx in range(-int(reach), int(reach) + 1, 6)
                   for dy in range(-int(reach), int(reach) + 1, 6) if math.hypot(dx * 0.75, dy) <= reach)
    for _, dx, dy in spots:
        anchor_ = "start" if dx > 10 else "end" if dx < -10 else "middle"
        tries.append((centre[0] + dx, centre[1] + dy - h / 2 + 0.8 * first, anchor_))

    def roomy(box: Rect) -> bool:
        return (band[0] + 4 <= box[0] and box[2] <= band[2] - 4 and band[1] + 22 <= box[1] and box[3] <= band[3] - 4
                and not svg.grid.busy(_grow(box, 2)))

    def on_patch(box: Rect) -> bool:
        """Whether ``box`` covers any of another region's patch (its shape, cell by cell)."""
        c = Grid.CELL
        return any(cover.get((gx, gy), set()) - keys for gx in range(int(box[0] // c), int(box[2] // c) + 1)
                   for gy in range(int(box[1] // c), int(box[3] // c) + 1))

    def clear(box: Rect) -> bool:
        if not roomy(box) or any(course_crosses(c, _grow(box, 2)) for c in leaders):
            return False
        if not svg.free(box, pad=3, soft=False) or on_patch(box):
            return False
        solid = [b for b in svg.solid if not any(b[0] <= x <= b[2] and b[1] <= y <= b[3] for x, y in spots_of)]
        return not any(crosses(a, e, _grow(b, 1)) for a, e in leaders_of(box) for b in [t for t, _ in svg.texts] + solid)

    def cost(t: Tuple[float, float, str], i: int) -> float:
        lines = leaders_of(box_of(*t))
        if not lines:
            return i * 1e-3
        return sum(math.hypot(e[0] - a[0], e[1] - a[1]) + 1.5 * svg.grid.along(a, e) + 140 * over((a, e))
                   for a, e in lines)

    clear_ones: List[Tuple[float, float, str]] = []
    for t in tries:  # the nearest clear spots; of them, the cheapest
        box = box_of(*t)
        if roomy(box) and clear(box):
            clear_ones.append(t)
            if len(clear_ones) >= 60 or not leaders_of(box):
                break
    chosen = min(clear_ones, key=lambda t: cost(t, clear_ones.index(t))) if clear_ones else None
    found = chosen is not None
    if chosen is None and optional:
        return False
    if chosen is None:  # nowhere clear of lines: clear of words and patches, over the fewest lines
        svg.moved.append(f"{key} at {place.name}: nowhere clear")

        def fair(box: Rect) -> bool:
            return (band[0] + 4 <= box[0] and box[2] <= band[2] - 4 and band[1] + 22 <= box[1]
                    and box[3] <= band[3] - 4 and svg.free(box, pad=3, soft=False) and not on_patch(box)
                    and not any(crosses(a, e, _grow(b, 1)) for a, e in leaders_of(box) for b, _ in svg.texts))

        def lines_under(t: Tuple[float, float, str]) -> int:
            return sum(course_crosses(c, box_of(*t)) for c, owner in svg.courses if owner != "night")

        within = [t for t in tries[:4000] if fair(box_of(*t))]
        chosen = min(within[:600], key=lines_under) if within else tries[0]
    x, y, anchor_ = chosen
    box = box_of(x, y, anchor_)
    for (bx, by), (ex, ey) in leaders_of(box):
        svg.courses.append(([(bx, by), (ex, ey)], f"leader:{key}"))
        svg.layers["labels"].append(
            f'<g data-leader="{key}"><path d="M{bx:.1f},{by:.1f} L{ex:.1f},{ey:.1f}" stroke="{svg["ink2"]}" '
            f'stroke-width="0.9" fill="none"/><circle cx="{ex:.1f}" cy="{ey:.1f}" r="2.2" '
            f'fill="{svg["ink2"]}"/></g>')
    ty = y
    member_at = {row: k for _, row, k in members}
    for i, (text, size, bold) in enumerate(rows):
        if i:
            ty += size + gap
        if i in member_at:
            if i:
                svg.layers["labels"].append("</g>")
            svg.layers["labels"].append(f'<g data-label="{member_at[i]}" data-view="{view.name}">')
        svg.text(x, ty, text, size=size, weight=700 if bold else 400, fill=svg["ink"] if bold else svg["ink2"],
                 anchor=anchor_, layer="labels", halo=True, italic=italic)
        owner = max((row, k) for _, row, k in members if row <= i)[1]
        svg.labels.append((text_box(x, ty, text, size, bold, anchor_), text, owner))
    svg.layers["labels"].append("</g>")
    return found


def _nuclei_label(svg: Canvas, view: View, out: Layout, group: Sequence[Tuple[str, Place]]) -> None:
    """The small nuclei of a view in one block of words, as atlases label them: each its name and
    what it sends, a leader from its entry to it."""
    rows: List[Tuple[str, float, bool]] = []
    members: List[Member] = []
    for key, place in group:
        members.append((place, len(rows), key))
        rows += [(piece, FONT_NAME, True) for piece in bmd.wrap(place.name, NAME_WIDTH + 40, FONT_NAME, True)]
        rows += [(piece, FONT_JOB, False) for piece in bmd.wrap(out.jobs[key], JOB_WIDTH, FONT_JOB)]
    callout(svg, view, group[0][1], rows, group[0][0], members=members)


def _room(svg: Canvas, view: View, place: Place, reach: int = 160) -> int:
    """How many spots within ``reach`` px of a place a label of a usual size would fit, clear of
    lines and of other regions' patches: the fewer, the sooner its label is placed."""
    cx, cy = view.at(*_centre(place))
    band, cover, c = svg.bands[view.name], svg.cover(), Grid.CELL
    w, h = 120.0, 34.0
    n = 0
    for dx in range(-reach, reach + 1, 12):
        for dy in range(-reach, reach + 1, 12):
            box = (cx + dx - w / 2, cy + dy - h / 2, cx + dx + w / 2, cy + dy + h / 2)
            if band[0] + 4 <= box[0] and box[2] <= band[2] - 4 and band[1] + 22 <= box[1] and box[3] <= band[3] - 4 \
                    and not svg.grid.busy(box) and not any(
                        cover.get((int(x // c), int(y // c)), set()) - {""} for x, y in
                        ((box[0], box[1]), (box[2], box[1]), (box[0], box[3]), (box[2], box[3]), (cx + dx, cy + dy))):
                n += 1
    return n


def _fan_labels(svg: Canvas, out: Layout, forks: Sequence[Tuple[str, Point]]) -> None:
    """Each fan's transmitter, small, by the point it branches at, where there is room for it."""
    for source, fork in forks:
        place = out.places[source][0]
        view = svg.views[place.view]
        word = out.jobs.get(source, "")
        if word:  # with no room by the fork, the nucleus's own label names it
            callout(svg, view, place, [(word, 11.5, False)], f"fan:{source}", near=fork, reach=70, italic=True,
                    optional=True)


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
    svg.line(smooth(pts), link.kind, width_of(link.flow), start=link.both, attrs=_attrs(link), title=title,
             course=curve(pts))


def _draw_night(svg: Canvas, view: View, pa: Place, pb: Place, names: Sequence[str]) -> None:
    """A candidate pathway of the night: faint and dotted, under the traced lines."""
    pts, _, _ = route(view.name, pa, pb, 1)
    pts = [view.at(*p) for p in pts]
    d = smooth(pts)
    svg.courses.append((curve(pts), "night"))  # faint, under everything: words may sit over it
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
                 title=f"{name_of(region, out, data)} → {place.name.lower()}: {shapes}", course=curve(pts))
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
    ring = [(x + r * math.cos(math.radians(a)), y + r * math.sin(math.radians(a))) for a in range(150, 400, 25)]
    svg.line(d, link.kind, 1.5, attrs=_attrs(link, ' data-loop="1"'), title=title, course=ring)


def _ticks(out: Layout) -> Dict[Tuple[str, str], List[Link]]:
    """The connections between the views, by the region at each end and the way they go there:
    ``(region, "out")`` for those it sends to the other view (and both ways), ``(region, "in")``
    for those it gets from there. One tick each: a region's stubs merged, one a direction."""
    ticks: Dict[Tuple[str, str], List[Link]] = defaultdict(list)
    for link in out.stubs:
        ticks[(link.a, "out")].append(link)
        ticks[(link.b, "out" if link.both else "in")].append(link)
    return ticks


#: How long a tick is, in pixels on the canvas, and how far apart two ticks' ends must be.
TICK, TICK_ROOM = 20.0, 12.0


def _draw_ticks(svg: Canvas, out: Layout, data: Dict[str, Any]) -> None:
    """Each region's connections to the other view as short arrows from its patch, one a
    direction (out of it, or into it), pointing away from the view's core so they keep out of
    its crowded middle; where they go is listed under "Between the two views". Set where they
    clear each other and what is outside the brain."""
    ends: List[Point] = []
    for (key, way), links in sorted(_ticks(out).items()):
        place = out.places[key][0]
        view = svg.views[place.view]
        centre = _centre(place)
        (cx, cy), _ = CORE[view.name]
        outward = math.atan2(centre[1] - cy, centre[0] - cx)
        widest = max(links, key=lambda lk: lk.flow)
        best = None
        for turn in (0, 25, -25, 50, -50, 75, -75, 100, -100, 130, -130, 160, -160, 180):
            a = outward + math.radians(turn)
            dx, dy = math.cos(a), math.sin(a)
            edge = view.at(*anchor(place, (centre[0] + dx * 300, centre[1] + dy * 300))[0])
            tip = (edge[0] + dx * TICK, edge[1] + dy * TICK)
            box = (min(edge[0], tip[0]) - 2, min(edge[1], tip[1]) - 2, max(edge[0], tip[0]) + 2, max(edge[1], tip[1]) + 2)
            if all(math.hypot(tip[0] - e[0], tip[1] - e[1]) > TICK_ROOM for e in ends) and \
                    not any(overlap(box, b) for b in svg.solid):
                best = (edge, tip)
                break
        if best is None:
            edge = view.at(*anchor(place, (centre[0] + math.cos(outward) * 300, centre[1] + math.sin(outward) * 300))[0])
            best = (edge, (edge[0] + math.cos(outward) * TICK, edge[1] + math.sin(outward) * TICK))
        edge, tip = best
        ends.append(tip)
        course = [edge, tip] if way == "out" else [tip, edge]
        pairs = sorted({p for lk in links for p in lk.pairs})
        others = sorted({name_of(lk.b if lk.a == key else lk.a, out, data) for lk in links}, key=str.lower)
        title = (f"{name_of(key, out, data)} {'to' if way == 'out' else 'from'} the other view: "
                 + "; ".join(_title(lk, out, data) for lk in links))
        svg.line(f"M{course[0][0]:.1f},{course[0][1]:.1f} L{course[1][0]:.1f},{course[1][1]:.1f}", widest.kind,
                 width_of(widest.flow), attrs=f' data-pairs="{" ".join(pairs)}" data-kind="{widest.kind}" '
                 f'data-stub="{view.name}" data-way="{way}" data-to="{", ".join(others)}"', title=title, course=course)


def _draw_fans(svg: Canvas, out: Layout, data: Dict[str, Any], lines: Dict[str, List[Link]]) -> List[Tuple[str, Point]]:
    """A neuromodulator's broadcasts in a view as one fan: a trunk from its nucleus that branches
    to every region it reaches (each branch one traced connection, ``data-pairs``). Returns each
    fan's nucleus and the point it branches at, for its label."""
    forks = []
    for name, links in lines.items():
        view = svg.views[name]
        by_source: Dict[str, List[Link]] = defaultdict(list)
        for link in links:
            if link.kind == "broadcast":
                by_source[link.a].append(link)
        for source, group in sorted(by_source.items()):
            pa = next(p for p in out.places[source] if p.view == name)
            targets = [next(p for p in out.places[lk.b] if p.view == name) for lk in group]
            cx = sum(_centre(t)[0] for t in targets) / len(targets)
            cy = sum(_centre(t)[1] for t in targets) / len(targets)
            start, gap = anchor(pa, (cx, cy))
            reach = math.hypot(cx - start[0], cy - start[1])
            k = min(0.4, 34.0 / max(reach, 1e-6))
            fork = (start[0] + (cx - start[0]) * k, start[1] + (cy - start[1]) * k)
            for link, pb in zip(group, targets):
                end, b_gap = anchor(pb, fork)
                pts = [start] + tract(name, fork, end)
                pts = trim([view.at(*p) for p in pts], gap * view.s + 1, b_gap * view.s + 3)
                svg.line(smooth(pts), "broadcast", width_of(link.flow), attrs=_attrs(link, ' data-fan="1"'),
                         title=_title(link, out, data), course=curve(pts))
            forks.append((source, view.at(*fork)))
    return forks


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
Row = Tuple[str, str, List[str], List[Link]]
Chip = Tuple[str, str, List[str], List[Row]]


def _rows(key: str, links: Sequence[Link], out: Layout, data: Dict[str, Any], there: str = "") -> List[Row]:
    """``key``'s connections among ``links`` as rows: which way (``in``, ``out``, ``both``), the
    kind, and the names at their other ends (itself, for one carried to its own next moment),
    each followed by ``there``."""
    grouped: Dict[Tuple[str, str], List[Link]] = defaultdict(list)
    for lk in links:
        if key in (lk.a, lk.b):
            grouped[("both" if lk.both else "in" if lk.b == key else "out", lk.kind)].append(lk)
    rows = []
    for way in ("in", "both", "out"):
        for kind in KINDS:
            lks = grouped.get((way, kind))
            if lks:
                names = {("itself" if lk.a == lk.b else name_of(lk.a if lk.b == key else lk.b, out, data))
                         for lk in lks}
                rows.append((way, kind, [n + there for n in sorted(names, key=str.lower)], lks))
    return rows


def _chip_band(svg: Canvas, y: float, title: str, sections: Sequence[Tuple[str, List[Chip]]], cols: int,
               out: Layout, data: Dict[str, Any], stub: str, x: float = 12, width: Optional[float] = None) -> float:
    """A band of boxes under the views: for each section (its heading, its boxes), each box a key
    with its name, its words, and its connections as rows, each row a short line of its kind (its
    arrow the way they go) and the names at the other ends (``data-stub`` says which band). The
    band is ``width`` wide from ``x`` (the picture's width by default); returns its bottom."""
    sections = [(heading, chips) for heading, chips in sections if chips]
    if not sections:
        return y
    width = svg.w - 2 * x if width is None else width
    cw = (width - 24 - (cols - 1) * 10) / cols
    inner = cw - 20

    def height(chip: Chip) -> float:
        h = 26 + 15 * len(bmd.wrap(chip[2], inner, 11.5)) if chip[2] else 26
        for _, _, names, _ in chip[3]:
            h += 15 * len(bmd.wrap("with " + ", ".join(names), inner - 36, 11.5)) + 2
        return h + 6

    rows_h = []
    for heading, chips in sections:
        for i in range(0, len(chips), cols):
            rows_h.append((heading, chips[i:i + cols], max(height(c) for c in chips[i:i + cols])))
    total = 14 + sum((22 if heading else 8) + h + 8 for heading, _, h in rows_h) + 4
    svg.band(y, total, title, x=x, w=width)
    cy, last = y + 14, None
    for heading, row, rh in rows_h:
        if heading and heading != last:
            svg.text(x + 12, cy + 12, heading.upper(), size=11.5, weight=700, fill=svg["ink2"], layer="back")
        cy += 22 if heading else 8
        last = heading
        for c, (key, name, words, rows) in enumerate(row):
            cx = x + 12 + c * (cw + 10)
            hue = hue_of(key, data)
            # the margin's boxes are where a key is drawn; the other bands' only list its connections
            tag = f'data-node="{key}" data-view="{stub}"' if stub == "margin" else f'data-listed="{key}" data-band="{stub}"'
            svg.layers["boxes"].append(f"<g {tag}>")
            svg.rect(cx, cy, cw, rh, r=8, fill=svg["panel"], stroke=svg["stroke"])
            if hue:
                svg.rect(cx, cy, cw, rh, r=8, fill=svg.hue(hue), opacity=svg["tint"], stroke=svg.hue(hue), sw=1)
            svg.layers["boxes"].append("</g>")
            ty = cy + 18
            svg.text(cx + 10, ty, bmd.fit(name, inner, 13, True), size=13, weight=700)
            for piece in (bmd.wrap(words, inner, 11.5) if words else []):
                ty += 15
                svg.text(cx + 10, ty, piece, size=11.5, fill=svg["ink2"])
            for way, kind, names, lks in rows:
                ty += 15
                sx = cx + 10
                link = Link(key, key, kind, sorted({p for lk in lks for p in lk.pairs}), 0, [])
                # the arrow points the way the connection goes: from the names, to them, or both
                d = (f"M{sx + 26:.1f},{ty - 4:.1f} L{sx:.1f},{ty - 4:.1f}" if way == "in"
                     else f"M{sx:.1f},{ty - 4:.1f} L{sx + 26:.1f},{ty - 4:.1f}")
                svg.line(d, kind, 1.8, end=True, start=way == "both", attrs=_attrs(link, f' data-stub="{stub}"'),
                         layer="labels", title="; ".join(_title(lk, out, data) for lk in lks))
                said = {"in": "from ", "out": "to ", "both": "with "}[way] + ", ".join(names)
                for j, piece in enumerate(bmd.wrap(said, inner - 36, 11.5)):
                    if j:
                        ty += 15
                    svg.text(sx + 34, ty, piece, size=11.5)
                ty += 2
        cy += rh + 8
    return y + total


def _margin(svg: Canvas, out: Layout, data: Dict[str, Any], y: float) -> float:
    """The keys with no one place, in two groups (regions with no single area; what is kept
    beside the brain), each with what it is and its connections (in, out, both ways)."""
    regions = {r["name"] for r in data["regions"]}
    sections = []
    for heading, keys in (("No single place in the brain", [k for k in out.margin + out.unplaced if k in regions]),
                          ("Kept beside the brain: stores and processes", [k for k in out.margin if k not in regions])):
        chips: List[Chip] = []
        for key in keys:
            item = _item(key, data)
            words = out.jobs.get(key) or item.get("does", "")
            if key == "connectome":
                con = data.get("connectome") or {}
                drawn = sum(len(v) for v in out.night.values())
                elsewhere = len(out.night_elsewhere)
                words = (f"{item.get('area', '')}. The pathways the night may grow: {len(con.get('candidates', []))} "
                         f"candidates, " + (f"at most {con.get('max_pathways')} formed" if con.get("max_pathways") else
                                              "as many formed as the evidence supports")
                         + ", none at birth. They are the faint "
                         f"dotted lines, region to region ({drawn})"
                         + (f"; {elsewhere} more have an end in this box or in the other view" if elsewhere else "")
                         + ".")
            if key in out.unplaced:
                words = "UNPLACED: the anatomy table has no place for its area. " + words
            chips.append((key, item.get("title", key), words, _rows(key, out.beside, out, data)))
        sections.append((heading, chips))
    return _chip_band(svg, y, "Not at one place", sections, 5 if svg.w >= W else 2, out, data, "margin")


def _between(svg: Canvas, out: Layout, data: Dict[str, Any], y: float, x: float = 12,
             width: Optional[float] = None, cols: Optional[int] = None) -> float:
    """The connections between the two views, which the views show as ticks: by the region at
    their end in the side view, what each sends to and gets from the cut."""
    ends: Dict[str, List[Link]] = defaultdict(list)
    for link in out.stubs:
        side = link.a if out.places[link.a][0].view == "lateral" else link.b
        ends[side].append(link)
    chips: List[Chip] = [(key, name_of(key, out, data)[:1].upper() + name_of(key, out, data)[1:], "",
                          _rows(key, links, out, data))
                         for key, links in sorted(ends.items(), key=lambda kv: -len(kv[1]))]
    cols = cols or (min(len(chips), 6) if svg.w >= W else 2)
    return _chip_band(svg, y, "Between the two views", [("From the side view to the cut and back: the ticks", chips)],
                      max(min(cols, len(chips)), 1), out, data, "between", x=x, width=width)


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
    if out.stubs:
        svg.layers["back"].append(f'<ellipse cx="{x + 8:.1f}" cy="{yy - 4:.1f}" rx="8" ry="6" fill="{svg.hue("aqua")}" '
                                  f'fill-opacity="{svg["tint"] * 1.9:.2f}" stroke="{svg.hue("aqua")}" stroke-width="1.2"/>')
        svg.line(f"M{x + 17:.1f},{yy - 4:.1f} L{x + 17 + TICK:.1f},{yy - 4:.1f}", "onward", 1.6, layer="back")
        words = (f"a tick: a region's connections to the other view, one for those it sends and one for those it "
                 f"gets, listed under Between the two views ({len(out.stubs)})")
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
    frame_w = fx1 - fx0
    tall = {v: FRAME_BOTTOM[v] - FRAME_TOP[v] for v in ("lateral", "medial")}
    if narrow:
        scales = {"lateral": SCALES["narrow lateral"], "medial": SCALES["narrow medial"]}
        lat_h = tall["lateral"] * scales["lateral"] + 30 + 16
        med_h = tall["medial"] * scales["medial"] + 30 + 16
        svg.bands = {"lateral": (12, top, width - 12, top + lat_h),
                     "medial": (12, top + lat_h + gap, width - 12, top + lat_h + gap + med_h)}
    else:
        lat_w = frame_w * SCALES["lateral"] + 12
        med_w = width - 24 - gap - lat_w
        scales = {"lateral": SCALES["lateral"], "medial": (med_w - 12) / frame_w}
        svg.bands = {"lateral": (12, top, 12 + lat_w, top + tall["lateral"] * scales["lateral"] + 30),
                     "medial": (12 + lat_w + gap, top, width - 12, top + tall["medial"] * scales["medial"] + 30)}
    views = {}
    for name, (x0, y0, x1, _) in svg.bands.items():
        s = scales[name]
        left = x0 + (x1 - x0 - frame_w * s) / 2  # the frame in the middle of its band
        views[name] = View(name, left - fx0 * s, y0 + 26 - FRAME_TOP[name] * s, s)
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
    svg.grid = Grid(width, 6000)
    for name, cands in out.night.items():
        for a, b, names in cands:
            pa = next(p for p in out.places[a] if p.view == name)
            pb = next(p for p in out.places[b] if p.view == name)
            _draw_night(svg, views[name], pa, pb, names)
    for name, links in out.lines.items():
        lanes: Dict[Tuple[str, str], int] = defaultdict(int)
        for link in links:
            if link.kind == "broadcast":
                continue  # drawn as its nucleus's fan
            pa = next(p for p in out.places[link.a] if p.view == name)
            pb = next(p for p in out.places[link.b] if p.view == name)
            ends = tuple(sorted((pa.name, pb.name)))
            _draw_link(svg, views[name], link, pa, pb, lanes[ends], _title(link, out, data))
            lanes[ends] += 1
    forks = _draw_fans(svg, out, data, out.lines)
    for link in out.loops:
        place = out.places[link.a][0]
        _draw_loop(svg, views[place.view], link, place, _title(link, out, data))
    _draw_sinks(svg, out, data)
    _draw_ticks(svg, out, data)
    # the words, once every line is drawn: what is outside the brain (its spots are in the margins),
    # then the regions' labels, those with the least room near them first; then the fans'
    # transmitters, then the landmarks where there is room left
    labelled = [(key, place) for key, places in out.places.items() for place in places] + out.sinks
    nuclei = {name: [(k, p) for k, p in labelled if p.view == name and any(p is PLACES[n] for n in NUCLEI)]
              for name in views}
    room = {id(place): _room(svg, views[place.view], place) for _, place in labelled}
    done = set()
    for key, place in sorted(labelled, key=lambda kp: (not kp[1].icon, room[id(kp[1])])):
        group = nuclei[place.view]
        if (key, place) in group and len(group) > 1:
            if place.view not in done:
                _nuclei_label(svg, views[place.view], out, group)
                done.add(place.view)
        elif place.icon not in ("box", "chip"):
            _label(svg, views[place.view], place, out.jobs[key], key)
    _fan_labels(svg, out, forks)
    for view in views.values():
        _landmarks(svg, view)
    for view in views.values():
        _note(svg, view, out)
    lx0, _, lx1, ly1 = svg.bands["lateral"]
    below = max(b[3] for b in svg.bands.values())
    if not narrow:
        probe = Canvas(width, 1000, theme, "", "")
        fits = _between(probe, out, data, ly1 + gap, x=lx0, width=lx1 - lx0, cols=2) <= below
    if not narrow and fits:
        _between(svg, out, data, ly1 + gap, x=lx0, width=lx1 - lx0, cols=2)
        bottom = below + gap
    else:
        bottom = _between(svg, out, data, below + gap) + gap
    bottom = _legend(svg, out, bottom)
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
