"""The brain across every card it has: its machine's own, then other machines'.

The core shards (``brain/regionparallel/pipeline.py``) cut the workspace's stack into stages,
one a process, so a brain can be larger than one machine. A machine's own cards are the same
kind of room, nearer: their stages cross the machine's PCIe or NVLink, never a network. Here
the brain spans every card it may use, and the budget counts them all, so growth has no
ceiling a machine's first card sets.

**Which cards are the brain's** (``brain_cards``). Every card of the machine that trains the
brain (Ampere or newer, bf16: ``brain/machines.py``'s ``core`` role) is a stage. Where a helper
holds a card (the teacher, the senses, the world, the household's models), the brain takes what
it leaves free first: a stage there is counted at the card's free memory, beside the helper. When
should the brain take a helper's card whole (``HELPER_MOVES``)?

* the **teacher** moves to the CPU (its 4-bit weights in RAM, slower distillation) or to another
  machine, once the brain's stage on its card would hold less than one workspace layer beside it:
  a card that trains nothing of the brain is worth more to the brain than a faster teacher;
* the **senses' encoders** and the **speech recogniser** move to the CPU the same way (their
  live deadline is counted where they run: ``fit.senses_by_latency``);
* the **world** never moves onto a card that only computes (it renders the house: its card drives
  its display), and it is never moved off its card for the brain: a world that cannot render
  stops the life;
* the **household's models** go to the phones.

The owner's ``./hbp place`` moves them (``docs/hardware.md``); nothing here moves a helper by
itself.

**The cut** (``balanced_bounds``): contiguous stages, each card's share of layers by its speed
(its training throughput: bf16 tensor rate on Ampere and newer, fp32 on older cards), never more
than its memory holds, so no stage waits on a much slower card holding as many layers; the
machine's own cards first, then each other machine's cards together, so a cut crosses PCIe before
it crosses a network (``order``). It is cut again after every growth step (``ops.recut``) and at
every night's start, so a card added or taken away is used or left by itself.

**What the spread gives** (``night_estimate``, ``day_plan``). Cutting the brain into stages makes
it **bigger, not one moment faster**: a moment passes through the stages in turn, so a moment by
day takes what the whole brain takes on one card at the slowest stage's pace, plus each crossing.
At night several rows are in flight at once (micro-batches through a pipeline: GPipe's schedule),
so every card can be busy and the night's windows can rise, by ``rows / (rows + stages - 1)`` of
the stages' combined speed (an estimate; nothing here has run on several GPUs).

**By day** the living brain runs whole on the first card in bf16 while it fits; then with 8-bit
weights (about 1 GB per billion parameters: ``DAY_8BIT_BYTES``); past that, the day's moment runs
through the same stages (the workspace's moment, ``workspace_tokens x width x 2`` bytes, crosses
each boundary there and back), one moment at a time, and is refused where it would miss its tick
(``TICK_SECONDS``) or add more than the live senses' deadline (``SENSES_DEADLINE_MS``): Wi-Fi, the
internet, or too many hops on a slow link.

**The whole brain.** What is here cuts the workspace's layers (the life's ``--brain-cards stages``,
and the workspace's own stages across machines). ``stages.py`` cuts every stack and places every
region on these same cards, links and rules (``LINKS``, ``order``, ``balanced_bounds``' generalised,
``rooms``), and ``./hbp fit`` counts it so (``span_lines`` reads both).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

GB = 1e9
#: The links a stage boundary may cross: bandwidth (Gb/s), each crossing's latency (ms), and words.
#: Published figures for the interconnects; estimates, not measured here.
LINKS: Dict[str, Tuple[float, float, str]] = {
    "nvlink": (3600.0, 0.005, "NVLink (900 GB/s)"),
    "pcie5": (400.0, 0.01, "PCIe 5.0 x16 (~50 GB/s)"),
    "pcie": (200.0, 0.01, "PCIe 4.0 x16 (~25 GB/s)"),
    "pcie3": (100.0, 0.01, "PCIe 3.0 x16 (~12.5 GB/s)"),
    "spark": (200.0, 0.005, "the Sparks' 200 Gb/s ports"),
    "100gbe": (100.0, 0.02, "100 Gb Ethernet"),
    "25gbe": (25.0, 0.03, "25 Gb Ethernet"),
    "10gbe": (10.0, 0.05, "10 Gb Ethernet"),
    "1gbe": (1.0, 0.2, "1 Gb Ethernet (a home network)"),
    "wifi": (0.3, 5.0, "Wi-Fi"),
    "internet": (0.1, 30.0, "the internet"),
}
#: Links the core never crosses: no moment would make its tick, and the core's tensors travel only
#: on a link the owner declared as the core's own (``corelink.py``).
REFUSED_LINKS = ("wifi", "internet")
#: The links between machines that are the core's own (a direct cable or a switch of their own);
#: a home network is not (``corelink.check_link`` refuses it unless declared).
DIRECT = ("spark", "100gbe", "25gbe", "10gbe")
#: A tick of the world (s), and the live senses' deadline (ms): what a moment across stages must
#: still make.
TICK_SECONDS = 0.2
SENSES_DEADLINE_MS = 100.0
#: Bytes a parameter of the living brain takes by day in 8-bit weights (with the per-block scales).
DAY_8BIT_BYTES = 1.05
#: Share of a card kept free (the CUDA context, the allocator's slack): ``machines.CARD_HEADROOM``.
CARD_HEADROOM = 0.10
#: Rows in flight a night step pipelines (the night's four rows: ``budget.NIGHT_BATCH``).
NIGHT_ROWS = 4
#: When the brain takes a helper's card whole, and where the helper goes (module docstring).
HELPER_MOVES = {
    "teacher": "to the CPU (4-bit, in RAM) or another machine, once the brain's stage beside it would hold "
               "less than one workspace layer",
    "senses": "to the CPU, as the life's standby encodes them, the same way",
    "asr": "to the CPU, the same way",
    "people": "to the phones",
    "world": "never: the world keeps its card (it renders the house), and never moves onto a card that only computes",
}


# ------------------------------------------------------------------ a stage
@dataclass
class Card:
    """One card the brain may hold a stage on: where it is (``machine``, ``index``), what it is
    (``name``, ``memory`` bytes, ``capability``), how fast it trains (``tflops``, in ``precision``),
    the link from the stage before it, and what helpers hold on it (``helpers``: bytes by role)."""

    machine: str
    index: int
    name: str
    memory: float
    capability: Optional[Tuple[int, int]] = None
    tflops: float = 0.0
    precision: str = "bf16"
    link: str = "pcie"
    helpers: Dict[str, float] = field(default_factory=dict)
    trains: bool = True
    why: str = ""

    @property
    def label(self) -> str:
        """``h100-box card 2``."""
        return f"{self.machine} card {self.index}"

    @property
    def free(self) -> float:
        """What it leaves the brain: its memory less its headroom and what helpers hold."""
        return max(self.memory * (1.0 - CARD_HEADROOM) - sum(self.helpers.values()), 0.0)


def card_rate(name: str, capability) -> Tuple[float, str]:
    """A card's training rate (TFLOPS) and the precision it trains in: dense bf16 on Ampere and
    newer (``speed.bf16_tflops``), fp32 on older cards (``speed.published_tflops``: no bf16)."""
    from .. import machines
    from . import speed

    if capability is not None and machines.has_bf16(capability):
        return float(speed.bf16_tflops(name) or speed.published_tflops(name, capability) * 2.0), "bf16"
    return float(speed.published_tflops(name, capability)), "fp32"


def card(machine: str, index: int, name: str, memory: float, capability=None, link: str = "pcie",
         helpers: Optional[Dict[str, float]] = None) -> Card:
    """A ``Card`` with its rate, its precision, and whether the code trains the brain on it
    (``brain/machines.py``: the core needs bf16, Ampere or newer; an older card is counted as it
    would be in fp32 with plain AdamW, and says it is not supported)."""
    from .. import machines

    tflops, precision = card_rate(name, capability)
    why = machines.refusal("core", capability) if capability is not None else ""
    return Card(machine, int(index), str(name), float(memory), capability, tflops, precision, link,
                dict(helpers or {}), trains=not why, why=why)


def order(cards: Sequence[Card], head: str) -> List[Card]:
    """The stages in cut order: the head machine's cards first (by index), then each other machine's
    together, so a cut crosses PCIe before it crosses a network."""
    machines_seen: List[str] = [head] + [c.machine for c in cards if c.machine != head]
    ordered = []
    for name in dict.fromkeys(machines_seen):
        ordered += sorted((c for c in cards if c.machine == name), key=lambda c: c.index)
    return ordered


# ------------------------------------------------------------------ the cut
def balanced_bounds(layers: int, capacities: Sequence[int], speeds: Sequence[float]) -> Optional[List[int]]:
    """Contiguous stages of ``layers`` that keep the slowest stage's time least: every stage one layer
    at least (a stage the pipeline has holds one), then each layer given in turn to the stage whose
    time with it would be least (layers over speed), never past a stage's ``capacities`` (whole layers
    its memory holds). Speeds of 0 (not known) count as the known ones' mean, or 1. ``[0, k1, ...,
    layers]``, or None when the stages cannot hold them all (or there are more stages than layers)."""
    count = len(capacities)
    if count == 0 or layers < count or sum(max(int(c), 0) for c in capacities) < layers \
            or any(int(c) < 1 for c in capacities):
        return None
    known = [s for s in speeds if s and s > 0]
    fill = sum(known) / len(known) if known else 1.0
    rates = [float(s) if s and s > 0 else fill for s in speeds]
    alloc = [1] * count
    for _ in range(layers - count):
        able = [i for i in range(count) if alloc[i] < int(capacities[i])]
        best = min(able, key=lambda i: ((alloc[i] + 1) / rates[i], i))
        alloc[best] += 1
    bounds = [0]
    for given in alloc:
        bounds.append(bounds[-1] + given)
    return bounds


def stage_times(bounds: Sequence[int], speeds: Sequence[float]) -> List[float]:
    """Each stage's share of work over its speed (layers / rate), for comparing balance."""
    known = [s for s in speeds if s and s > 0]
    fill = sum(known) / len(known) if known else 1.0
    return [(b - a) / (float(s) if s and s > 0 else fill) for (a, b), s in zip(zip(bounds, bounds[1:]), speeds)]


# ------------------------------------------------------------------ crossings
def link_seconds(kind: str, nbytes: float) -> float:
    """Seconds one crossing of ``nbytes`` takes on a link of ``kind``: its latency and the bytes at
    its bandwidth."""
    gbps, latency_ms, _ = LINKS.get(kind, LINKS["1gbe"])
    return latency_ms / 1000.0 + float(nbytes) * 8.0 / (gbps * 1e9)


def moment_bytes(cfg) -> float:
    """What crosses a stage boundary each way in a moment by day: the workspace's tokens at the
    brain's width, in bf16 (about 0.4 MB at the Spark presets' width 2560 and 76 tokens)."""
    tokens = int(getattr(cfg, "workspace_tokens", 0) or 0) or 76
    return float(tokens) * int(cfg.model_dim) * 2.0


def window_bytes(cfg, precision: str = "bf16") -> float:
    """What crosses a stage boundary per night window: the workspace's activations forward, their
    gradients back and the slow copy's activations forward (``lifecore.BOUNDARY_BYTES`` over its
    160 windows: ~1.2 MB each way at the Spark preset)."""
    tokens = int(getattr(cfg, "workspace_tokens", 0) or 0) or 76
    return 3.0 * tokens * int(cfg.model_dim) * (2.0 if precision == "bf16" else 4.0)


def crossings(links: Sequence[str]) -> List[str]:
    """The boundaries a moment crosses through these stages' links and back to the first: each
    stage's link from the one before it, and the last stage's way home (the costliest link of the
    chain: the result goes back across the network if the chain crossed one)."""
    inner = list(links[1:])
    if not inner:
        return []
    home = max(inner, key=lambda k: link_seconds(k, 4e5))
    return inner + [home]


# ------------------------------------------------------------------ the day
def day_plan(trainable: int, day_need_bf16: float, head_free: float, cfg, stages: Sequence[Card],
             moment_seconds: Optional[float], weights: float = 2.0) -> Dict[str, object]:
    """How the living brain lives by day on these cards: ``whole`` on the first card in bf16 when its
    day (``day_need_bf16``: ``fit.day_need``) fits there; ``whole-8bit`` when the weights at
    ``DAY_8BIT_BYTES`` a parameter do; else ``across`` the stages its weights need (bf16, each
    card's free memory), each moment crossing their boundaries — refused where a link is Wi-Fi or
    the internet, the crossings pass the live senses' deadline, or the moment its tick. ``weights``:
    bytes a weight by day (2 in bf16; 4 on a card without bf16, which is offered no 8-bit either)."""
    precision = "bf16" if weights <= 2.0 else "fp32"
    need_here = day_need_bf16 + 2 * trainable * (weights - 2.0)
    if need_here <= head_free:
        return {"how": "whole", "cards": 1, "added_ms": 0.0, "words": f"whole on its first card, in {precision}"}
    eight = day_need_bf16 - trainable * (2.0 - DAY_8BIT_BYTES) * 2
    if weights <= 2.0 and eight <= head_free:
        return {"how": "whole-8bit", "cards": 1, "added_ms": 0.0,
                "words": f"whole on its first card, its weights in 8-bit (~{DAY_8BIT_BYTES:.1f} GB a billion "
                         f"parameters)"}
    # Across the stages: the living brain and the daily battery's fork, each spread the same way.
    need = 2 * trainable * weights * 1.05 + _inference_bytes()
    held, used = 0.0, []  # the cards its weights need, the first first
    for stage in stages:
        if held >= need:
            break
        used.append(stage)
        held += stage.free
    if held < need:
        return {"how": "refused", "cards": len(used), "added_ms": None,
                "words": f"its weights ({need / GB:.0f} GB in {precision}) do not fit these cards by day"}
    links = crossings([s.link for s in used])
    added = sum(link_seconds(k, moment_bytes(cfg)) for k in links) * 1000.0
    out = {"how": "across", "cards": len(used), "added_ms": round(added, 2),
           "links": [LINKS.get(k, LINKS["1gbe"])[2] for k in links],
           "words": f"across {len(used)} cards, one moment at a time: +{added:.1f} ms a moment "
                    f"({len(links)} crossings)"}
    bad = [k for k in links if k in REFUSED_LINKS]
    if bad:
        out.update(how="refused", words=f"refused: a moment would cross {LINKS[bad[0]][2]}, which no tick waits for")
    elif added > SENSES_DEADLINE_MS:
        out.update(how="refused", words=f"refused: +{added:.0f} ms a moment passes the live senses' "
                                         f"{SENSES_DEADLINE_MS:.0f} ms deadline")
    elif moment_seconds is not None and moment_seconds + added / 1000.0 > TICK_SECONDS:
        out["words"] += (f"; with its {moment_seconds:.2f} s moment that is past the {TICK_SECONDS} s tick: "
                         f"the world waits for it (lockstep)")
    return out


# ------------------------------------------------------------------ the night
def night_estimate(window_seconds: Optional[float], bounds: Sequence[int], rest_share: float,
                   stages: Sequence[Card], cfg, rows: int = NIGHT_ROWS,
                   hours: float = 4.0) -> Optional[Dict[str, object]]:
    """A night across these stages: the rest of the brain (``rest_share`` of a window's work: what the
    stages do not cut) on the first card, in turn; the workspace's layers pipelined over the stages,
    each stage's share at its speed relative to the first, ``rows`` in flight (GPipe's schedule: the
    slowest stage's time for them all, times ``(rows + stages - 1) / rows``); and each boundary's
    crossings. Seconds a window, windows a night, and the speed-up over the first card alone (which
    would need to hold it all); None without a window's seconds to scale."""
    if window_seconds is None or not stages:
        return None
    layers = max(bounds[-1], 1)
    head = stages[0].tflops or 1.0
    serial = window_seconds * rest_share
    workspace = window_seconds * (1.0 - rest_share)
    work = [workspace * (b - a) / layers * head / (stages[i].tflops or head)
            for i, (a, b) in enumerate(zip(bounds, bounds[1:]))]
    used = len(work)
    bubble = (rows + used - 1) / float(max(rows, 1))
    pipelined = max(work) * bubble if used > 1 else workspace
    links = [s.link for s in stages[:used]]
    cross = sum(link_seconds(k, window_bytes(cfg)) for k in crossings(links))
    seconds = serial + pipelined + cross
    return {"window_s": round(seconds, 3), "windows": int(hours * 3600 / seconds) if seconds > 0 else 0,
            "speedup": round(window_seconds / seconds, 2) if seconds > 0 else 0.0,
            "stages": used, "bubble": round(bubble, 2), "crossing_s": round(cross, 4),
            "workspace_share": round(1.0 - rest_share, 3),
            "links": [LINKS.get(k, LINKS["1gbe"])[2] for k in links[1:]]}


# ------------------------------------------------------------------ budget rooms
def rooms(cards: Sequence[Card], optimizer: str, param_dtype: str = "bf16"):
    """The ``budget.StageRoom`` of each card after the first (the first is the head, measured as the
    life's own device), with its speed and its link, counted at the free memory its helpers leave;
    a card that does not train the brain is counted at fp32 with plain AdamW and says why."""
    from .budget import StageRoom

    out = []
    for c in cards[1:]:
        memory = {"total": c.memory, "free": c.memory - sum(c.helpers.values()), "gpu": True, "unified": False}
        room = StageRoom.of(c.label, memory, optimizer if c.trains else "AdamW (fp32 state)",
                            param_dtype if c.trains else "fp32")
        room.speed, room.link, room.machine = c.tflops, c.link, c.machine
        if not c.trains:
            room.why = c.why
        out.append(room)
    return out


def local_cards(head_index: int = 0, helpers: Optional[Dict[int, Dict[str, float]]] = None) -> List[Card]:
    """This machine's own cards, as torch finds them, the head (the life's card) first: each with its
    memory free now as the helpers left it (``helpers``: bytes by role on a card, when known). [] with
    no GPU or one card."""
    try:
        import torch

        count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    except Exception:  # noqa: BLE001 — no torch, no GPU: no cards
        return []
    if count < 2:
        return []
    found = []
    for index in range(count):
        props = torch.cuda.get_device_properties(index)
        capability = (int(props.major), int(props.minor))
        try:
            free = float(torch.cuda.mem_get_info(index)[0])
        except Exception:  # noqa: BLE001 — a driver that will not say
            free = float(props.total_memory)
        held = dict((helpers or {}).get(index, {}))
        if not held and free < props.total_memory * (1.0 - CARD_HEADROOM):
            held = {"what runs there now": float(props.total_memory) * (1.0 - CARD_HEADROOM) - free}
        found.append(card("this machine", index, props.name, float(props.total_memory), capability,
                          "nvlink" if _nvlinked() else "pcie", held))
    head = [c for c in found if c.index == head_index]
    return head + [c for c in found if c.index != head_index]


def _nvlinked() -> bool:
    """Whether this machine's cards are joined by NVLink (``nvidia-smi nvlink --status`` says links
    are up); False where that cannot be read."""
    import shutil
    import subprocess

    smi = shutil.which("nvidia-smi")
    if not smi:
        return False
    try:
        done = subprocess.run([smi, "nvlink", "--status"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return False
    return "GB/s" in done.stdout


def words(cards: Sequence[Card]) -> str:
    """The stages in a line: ``card 0 (H100, 80 GB, bf16 989 TFLOPS), card 1 ...``."""
    return "; ".join(f"{c.label} ({c.name}, {c.memory / 2**30:.0f} GB, {c.precision}"
                     + (f" {c.tflops:.0f} TFLOPS" if c.tflops else "") + ")" for c in cards)


# ------------------------------------------------------------------ what ./hbp fit says
def link_inside(capability) -> str:
    """The link between two cards of one machine: PCIe 4.0 for Ampere and newer, PCIe 3.0 for older."""
    return "pcie" if capability is not None and tuple(capability) >= (8, 0) else "pcie3"


def span(cfg, cards: Sequence[Card], budget, *, trainable: int, layers: int, hidden: int,
         preset: str = "", seconds: Optional[Tuple[float, float]] = None) -> Dict[str, object]:
    """One brain across ``cards`` (the head first, in cut order), counted by ``budget`` — the machines'
    ``CoreBudget`` with the head measured as the life's card and every other card a stage
    (``rooms``): the head holds the rest of the brain (everything the stages do not cut: the
    language, the regions), its activations and the life's copy; every card whole workspace layers.
    Whether it trains whole, how many cards it needs, the cut by speed, what it grows to on these
    cards (``owner.largest``), its day (``day_plan``) and its night (``night_estimate``, from
    ``speed.gpu_estimate`` on the head's kind of card; ``seconds``: a moment's and a night window's
    seconds on the first card counted elsewhere, its senses with them, used instead). Estimates."""
    from . import owner
    from . import speed as speeds

    head = cards[0]
    counts = budget.counts(layers, hidden)
    able, why = budget.fits(layers, hidden)
    needed, held = 0, 0
    for count in counts:
        if held >= layers:
            break
        needed += 1
        held += count
    bounds = budget.bounds(layers, hidden) if able else None
    used = budget.stages_used(layers, hidden) if able else []
    labels = [head.label] + [s.name for s in used]
    rest = max(int(trainable) - int(layers) * int(budget.per_layer), 0)
    grown = None
    if able:
        target = owner.largest(cfg, budget, memory_filling=False)
        grown = {"b": round(target.parameters / 1e9, 2), "layers": target.layers, "hidden": target.hidden}
    out: Dict[str, object] = {
        "preset": preset, "fits": bool(able), "cards": len(cards), "needed": needed if able else None,
        "capacities": counts, "rest_b": round(rest / 1e9, 2), "trainable_b": round(trainable / 1e9, 2),
        "grown": grown, "layers": layers, "stages": labels if bounds else [], "bounds": bounds,
        "precision": sorted({c.precision for c in cards}),
        "unsupported": sorted({c.why for c in cards if not c.trains and c.why}),
        "links": sorted({LINKS.get(c.link, LINKS["1gbe"])[2] for c in cards[1:]}),
        "refused_links": sorted({LINKS[c.link][2] for c in cards[1:] if c.link in REFUSED_LINKS}),
    }
    if counts[0] < 1:
        out["why"] = (f"the rest of the brain ({rest / 1e9:.1f}B parameters: its language and regions, which the "
                      f"stages do not cut) does not fit its first card ({head.name}, {head.memory / 2**30:.0f} GB) "
                      f"beside one workspace layer")
    elif not able:
        out["why"] = why
    known = speeds.gpu_estimate(preset, cfg, trainable, head.tflops, "card") if head.tflops else None
    if seconds is not None and all(seconds):
        known = speeds.Speed("card", float(seconds[0]), float(seconds[1]), "estimated", "as fit counts it")
    moment = known.moment if known is not None else None
    out["moment_s"] = round(moment, 3) if moment is not None else None
    out["day"] = day_plan(trainable, 2 * trainable * 2.0 + _inference_bytes(), head.memory * (1 - CARD_HEADROOM)
                          - sum(head.helpers.values()), cfg, cards, moment,
                          weights=2.0 if head.precision == "bf16" else 4.0)
    if bounds is not None and known is not None:
        by_label = {c.label: c for c in cards}
        stages = [by_label.get(label, head) for label in labels]
        out["night"] = night_estimate(known.night_window, bounds, rest / max(trainable, 1), stages, cfg)
        out["night_alone"] = int(4.0 * 3600 / known.night_window) if known.night_window else None
    return out


def _inference_bytes() -> float:
    """A moment's working memory by day (``hardware.INFERENCE_GB``)."""
    from .. import hardware

    return float(hardware.INFERENCE_GB) * GB


def whole_lines(entry: Dict[str, object]) -> List[str]:
    """The whole brain across the cards (``stages.span_whole``), in lines for ``./hbp fit``."""
    name = entry.get("preset") or "the brain"
    out = []
    if entry.get("fits"):
        out.append(f"  {name} ({entry['trainable_b']:.2f}B) trains whole across {entry['needed']} of the "
                   f"{entry['cards']} cards, every stack cut in layers and every region whole on a card "
                   f"({entry.get('map', '')})")
    else:
        out.append(f"  {name} ({entry['trainable_b']:.2f}B) does not train whole on these cards: {entry.get('why', '')}")
    grown = entry.get("grown")
    if grown:
        out.append(f"    grown on these machines: {grown['b']:.2f}B ({grown['layers']} workspace layers x "
                   f"{grown['hidden']:,} units; " + (grown.get("how") or "every part and layer cut across the cards")
                   + ")")
    bound = entry.get("bound") or {}
    if bound:
        out.append(f"    what still bounds it: the cards' sum ({bound.get('total_gb', 0):.0f} GB for the brain), and its "
                   f"largest part ({bound.get('part', '')}, {bound.get('part_gb', 0):.1f} GB with its training state) "
                   f"against the largest card of the life's machine ({bound.get('card_gb', 0):.1f} GB): a region is "
                   f"never split")
    day = entry.get("day") or {}
    moment = entry.get("moment_s")
    out.append(f"    by day: {day.get('words', '?')}" + (f"; a moment ~{moment:.2f} s on its first card's kind"
                                                       if moment is not None else ""))
    night = entry.get("night")
    if night:
        alone = entry.get("night_alone")
        links = sorted(set(night.get("links") or []))
        out.append(f"    a night: ~{night['windows']:,} windows (x{night['speedup']} of its first card's pace: "
                   f"{night['cut_share']:.0%} of the work in stacks pipelined over their cards, bubble up to "
                   f"x{night['bubble']}, the regions in turn; {night['crossing_s'] * 1000:.1f} ms of crossings a "
                   f"window" + (f" over {', '.join(links)}" if links else "") + ")"
                   + (f"; its first card alone ~{alone:,}, were it large enough" if alone else ""))
    for link in entry.get("refused_links") or []:
        out.append(f"    refused: the core never crosses {link}")
    return out


def span_lines(entry: Dict[str, object]) -> List[str]:
    """One brain across the cards, in lines for ``./hbp fit``: the whole brain cut (``whole_lines``), or
    the workspace's stages alone where the life's card cannot train it."""
    if entry.get("whole_brain"):
        return whole_lines(entry)
    name = entry.get("preset") or "the brain"
    out = []
    if entry.get("fits"):
        out.append(f"  {name} ({entry['trainable_b']:.2f}B) trains whole across {entry['needed']} of the "
                   f"{entry['cards']} cards (cut by speed over {len(entry['stages'])}: "
                   + ", ".join(f"{s} {b - a}" for s, (a, b) in zip(entry["stages"], zip(entry["bounds"],
                                                                                         entry["bounds"][1:])))
                   + " layers)")
    else:
        out.append(f"  {name} ({entry['trainable_b']:.2f}B) does not train whole on these cards: {entry.get('why', '')}")
    grown = entry.get("grown")
    if grown:
        out.append(f"    grown on these machines: {grown['b']:.2f}B ({grown['layers']} workspace layers x "
                   f"{grown['hidden']:,} units; the rest of the brain, {entry['rest_b']:.2f}B, stays on its first card)")
    day = entry.get("day") or {}
    moment = entry.get("moment_s")
    out.append(f"    by day: {day.get('words', '?')}" + (f"; a moment ~{moment:.2f} s on its first card's kind"
                                                       if moment is not None else ""))
    night = entry.get("night")
    if night:
        alone = entry.get("night_alone")
        links = sorted(set(night.get("links") or []))
        out.append(f"    a night: ~{night['windows']:,} windows (x{night['speedup']} of its first card's pace: the "
                   f"workspace's {night['workspace_share']:.0%} of the work pipelined over {night['stages']} stages, "
                   f"bubble x{night['bubble']}, the rest on its first card; {night['crossing_s'] * 1000:.1f} ms of "
                   f"crossings a window" + (f" over {', '.join(links)}" if links else "") + ")"
                   + (f"; its first card alone ~{alone:,}, were it large enough" if alone else ""))
    for why in entry.get("unsupported") or []:
        out.append(f"    not supported today: {why} (counted here in fp32 with plain AdamW, as it would be)")
    for link in entry.get("refused_links") or []:
        out.append(f"    refused: the core never crosses {link}")
    return out
