"""Where the brain needs to grow: each part's need, measured from its own signals at night.

Growth used to be the workspace's alone, chosen by what each way of growing had done for the
whole brain before. "Grow where it is needed" asks which part needs it. Each growable part —
the workspace, the self cortex, every anatomical region with layers of its own
(``regions.py``), the episodic stores, the pathways between regions — has a **need**, from
signals cheap enough to read every night:

* **stalled**: its own objective's error stays high while its learning progress has stopped.
  Each objective a training step reports is a region's own (``OBJECTIVES``: the world model's
  error is the cerebellum's, recall the hippocampus', what it says the speech cortex's, ...); a
  ``Ledger`` keeps, per objective, the error it began with and its last ``2 * WINDOW``; its
  learning progress is how much the newer half fell below the older (the derivative curiosity
  rewards: ``brain/curiosity.py``). How much of the first error remains, times how far that
  progress has fallen below ``PROGRESS``, is the need: a part that has mastered its job (little
  error left) or is still learning (progress) needs nothing; one stuck far from where it began
  does. A part with several objectives counts its most stuck. The ledger is fed by every step of
  the night (``watch``) and by the night's held-out moments (``measure``), and kept beside the
  checkpoint, so it spans nights.
* **saturated**: its activations use nearly all of its width. On the night's held-out moments
  (``measure``: one pass, no gradients) each part's output (a hidden layer's units, a stack's
  output) is collected and its effective rank taken (the exponential of the entropy of its
  singular values, Roy & Vetterli 2007), as a share of its width. Above ``SATURATED_FROM`` it
  counts; at ``SATURATED_AT`` it is full. It is measured only with at least twice as many rows
  as the width (fewer rows cap the rank, and would look saturated).
* **full**: an episodic store at ``ops.MEMORY_FULL`` of its capacity or more.
* **a pathway due**: the connectome's evidence that a region's error lines up with what
  another region carries (``brain/regions/connectome.py``: signal over chance): at its
  threshold, a pathway is due.

What each asks for follows from the signal: saturated, more units (``widen``); stalled, a layer
of its own (``deepen``); full, more memory; a pathway, that pathway. The whole brain's plateau
(the tuner's: practice has stopped paying) is the workspace's own stall, at ``NEED_FLOOR``, so
when nothing else is measured as needing more the workspace grows as it always did.

**The night grows the neediest that fits** (``brain/agency/night.py``'s tune phase,
``Tuner.choose_by_need``): the needs ranked, each above ``NEED_FLOOR`` tried in turn until one
fits the budget; that growth then goes through every rule growth always had (function-preserving,
kept only if held-out moments are better with it, the continuity battery, undone past the
budget). A part the night's moments never reach (the senses: its eyes and ears are closed)
cannot be judged at night and waits, as a pathway from a sense does (docs/night.md).

**When nothing fits** the night says so and what would let it grow (``Full``, beside the
checkpoint: ``<checkpoint>.full.json``), and so do ``./hbp fit`` and the console; a night that
finds room again clears it, so growth resumes by itself when hardware is added.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Iterable, List, Optional, Sequence

if TYPE_CHECKING:                       # torch only where it measures: ./hbp reads the record without it
    import torch
    import torch.nn as nn

#: Each objective a training step reports, and the region whose own job it is.
OBJECTIVES: Dict[str, str] = {
    "world": "cerebellum", "moments_world": "cerebellum", "slots": "cerebellum",
    "memory_recall": "hippocampus", "moments_recall": "hippocampus",
    "production": "language_production", "moments_production": "language_production",
    "grounding": "language_production", "language_model": "language_production",
    "features": "visual_cortex", "pixels": "visual_cortex",
    "audio_recon": "auditory_cortex", "ctc": "auditory_cortex",
    "drive_forecast": "hypothalamus", "policy": "basal_ganglia", "inquiry": "inquiry",
}
#: Relative progress (the older half's error less the newer's, as a share of it) below which a part
#: counts as stalled.
PROGRESS = 0.02
#: Errors in each half of the stretch a stream's progress is read over.
WINDOW = 8
#: The effective rank, as a share of the width, from which a part counts as saturated, and at
#: which it is full.
SATURATED_FROM = 0.5
SATURATED_AT = 0.9
#: A need below this does not ask for growth.
NEED_FLOOR = 0.5
#: Rows of a part's activations kept for its effective rank (a random subset past this).
MAX_ROWS = 1024
#: Sources a pathway may not come from at night: the senses, closed (docs/night.md).
CLOSED_AT_NIGHT = ("vision", "hearing", "scene", "body")
#: The parts that are not regions, and what each is called in words.
WORDS = {"workspace": "its workspace", "self_cortex": "its self cortex", "memory": "its memory",
         "pathways": "the pathways between its regions"}


# ------------------------------------------------------------------ the ledger
@dataclass
class Stream:
    """One objective's error over time: the first error, and the last ``2 * WINDOW`` (its learning
    progress is how much the newer half fell below the older, as curiosity reads a stream's)."""

    first: Optional[float] = None
    recent: List[float] = field(default_factory=list)
    visits: int = 0

    def observe(self, value: float) -> None:
        """Keep one error (a non-finite one is ignored)."""
        value = float(value)
        if not math.isfinite(value):
            return
        self.first = value if self.first is None else self.first
        self.recent = (self.recent + [value])[-2 * WINDOW:]
        self.visits += 1

    @property
    def error(self) -> Optional[float]:
        """Its error now: the mean of the newest ``WINDOW`` (None before any)."""
        newest = self.recent[-WINDOW:]
        return sum(newest) / len(newest) if newest else None

    @property
    def progress(self) -> float:
        """How fast its error is falling: the older half's mean less the newer's, as a share of the
        older's (0 for flat or rising, and before ``2 * WINDOW`` are kept)."""
        if len(self.recent) < 2 * WINDOW:
            return 0.0
        older = sum(self.recent[:WINDOW]) / WINDOW
        newer = sum(self.recent[WINDOW:]) / WINDOW
        return max(older - newer, 0.0) / older if older > 0 else 0.0

    @property
    def remaining(self) -> Optional[float]:
        """How much of its first error remains (0..1), None before it is known."""
        error = self.error
        if error is None or not self.first or self.first <= 0:
            return None
        return min(max(error / self.first, 0.0), 1.0)

    def stalled(self) -> Optional[float]:
        """The need it makes: error remaining times how far progress has fallen below ``PROGRESS``;
        None until ``2 * WINDOW`` errors are kept."""
        if len(self.recent) < 2 * WINDOW or self.remaining is None:
            return None
        return self.remaining * (1.0 - min(self.progress / PROGRESS, 1.0))


class Ledger:
    """Every part's error over time (``Stream``), fed by the steps a night takes and its held-out
    moments, and kept beside the checkpoint (``<checkpoint>.need.json``)."""

    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path) if path is not None else None
        self.streams: Dict[str, Stream] = {}
        if self.path is not None and self.path.exists():
            try:
                data = json.loads(self.path.read_text())
                self.streams = {k: Stream(**v) for k, v in dict(data.get("streams") or {}).items()}
            except (OSError, ValueError, TypeError):
                self.streams = {}

    @classmethod
    def beside(cls, checkpoint) -> "Ledger":
        """The ledger kept beside ``checkpoint``."""
        checkpoint = Path(checkpoint)
        return cls(checkpoint.with_name(checkpoint.name + ".need.json"))

    def observe(self, name: str, value) -> None:
        """One objective's error, kept under its own name (each on its own scale); only those
        ``OBJECTIVES`` gives a part."""
        if name not in OBJECTIVES:
            return
        try:
            number = float(value)
        except (TypeError, ValueError):
            return
        self.streams.setdefault(name, Stream()).observe(number)

    def observe_metrics(self, metrics: Dict[str, object]) -> None:
        """Every objective of one step's metrics."""
        for name, value in dict(metrics or {}).items():
            if name in OBJECTIVES and isinstance(value, (int, float)):
                self.observe(name, value)

    def stalled(self, part: str) -> Optional[float]:
        """``part``'s stall: the most stuck of its objectives (``Stream.stalled``), None when none of
        them is known yet."""
        found = [stream.stalled() for name, stream in self.streams.items() if OBJECTIVES.get(name) == part]
        found = [value for value in found if value is not None]
        return max(found) if found else None

    def save(self) -> None:
        """Write it beside the checkpoint (atomically; nothing when it has no path)."""
        if self.path is None:
            return
        temporary = self.path.with_suffix(".tmp")
        try:
            temporary.write_text(json.dumps({"streams": {k: asdict(v) for k, v in self.streams.items()},
                                             "at": time.time()}, indent=1))
            temporary.replace(self.path)
        except OSError:
            pass


def watch(trainer, ledger: Ledger) -> None:
    """Feed ``ledger`` every step ``trainer`` takes from now on (its metrics), once: the night's
    relived days, its text and its moments. Nothing the step computes changes."""
    if getattr(trainer, "_need_ledger", None) is ledger:
        return
    trainer._need_ledger = ledger
    if getattr(trainer, "_need_watched", False):
        return
    step = trainer.step

    def stepped(source, batch, _step=step, _trainer=trainer):
        metrics = _step(source, batch)
        held = getattr(_trainer, "_need_ledger", None)
        if held is not None:
            held.observe_metrics(metrics)
        return metrics

    trainer.step = stepped
    trainer._need_watched = True


def ledger_of(trainer, checkpoint=None) -> Ledger:
    """The ledger the trainer is fed into (``watch``), else the one beside ``checkpoint``, else a
    new one held on the trainer."""
    held = getattr(trainer, "_need_ledger", None)
    if held is not None:
        return held
    ledger = Ledger.beside(checkpoint) if checkpoint is not None else Ledger()
    trainer._need_ledger = ledger
    return ledger


# ------------------------------------------------------------------ saturation
def effective_rank(rows: torch.Tensor) -> float:
    """The effective rank of ``rows`` ``[N, width]``, centred: the exponential of the entropy of
    their normalised singular values (between 1 and ``min(N, width)``)."""
    import torch

    x = rows.detach().float()
    x = x - x.mean(dim=0, keepdim=True)
    values = torch.linalg.svdvals(x)
    total = float(values.sum())
    if total <= 0 or not math.isfinite(total):
        return 0.0
    p = values / total
    p = p[p > 0]
    return float(torch.exp(-(p * p.log()).sum()))


def saturation(rows: torch.Tensor) -> Optional[float]:
    """The effective rank of ``rows`` as a share of their width; None with fewer than twice as many
    rows as the width (the rank would be capped by the rows)."""
    if rows.dim() != 2 or rows.shape[0] < 2 * rows.shape[1] or rows.shape[1] < 2:
        return None
    return effective_rank(rows) / float(rows.shape[1])


@dataclass
class Measured:
    """What one pass over the night's held-out moments saw: each part's ``saturation`` (by part and
    by site path), the ``rows`` a site carried a step, the regions the pass ``reached``, and the
    moments' objective ``terms``."""

    saturation: Dict[str, float] = field(default_factory=dict)
    rows: Dict[str, float] = field(default_factory=dict)
    reached: List[str] = field(default_factory=list)
    terms: Dict[str, float] = field(default_factory=dict)


def _flat(value) -> Optional["torch.Tensor"]:
    import torch

    if isinstance(value, (tuple, list)):
        value = value[0] if value else None
    if isinstance(value, dict):
        value = value.get("latent", next((v for v in value.values() if torch.is_tensor(v)), None))
    if not torch.is_tensor(value) or value.dim() < 2 or not value.is_floating_point():
        return None
    return value.detach().reshape(-1, value.shape[-1])


def _watched(model: nn.Module) -> Dict[str, nn.Module]:
    """The modules whose output each part's saturation is read from: the workspace's and the self
    cortex's stacks, and every site's (a stack's output; a hidden layer's activation)."""
    from . import regions

    out: Dict[str, nn.Module] = {}
    for path in ("prefrontal_cortex.workspace", "self_cortex.stack"):
        try:
            out[path] = model.get_submodule(path)
        except AttributeError:
            pass
    for site in regions.sites(model):
        module = model.get_submodule(site.path)
        if site.kind == "mlp":
            i, _ = regions._pair(module)
            out[site.path] = module[i + 1]
        else:
            out[site.path] = module
    return out


def measure(trainer, windows: Sequence["torch.Tensor"], gate: float, batch_size: int = 4,
            max_rows: int = MAX_ROWS) -> Measured:
    """One pass over ``windows`` read as moments (``connectome_training.moments``, eval mode, no
    gradients, nothing of its life changed), with every part's output collected: its saturation,
    the rows each site carried a step, which regions the pass reached, and the moments' terms."""
    import torch

    with torch.no_grad():
        return _measure(trainer, windows, gate, batch_size, max_rows)


def _measure(trainer, windows, gate: float, batch_size: int, max_rows: int) -> Measured:
    """``measure``'s pass, under no gradients."""
    import torch

    from ..connectome_training import _quiet, moments

    model = trainer.model
    watched = _watched(model)
    held: Dict[str, List[torch.Tensor]] = {path: [] for path in watched}
    counts: Dict[str, int] = {path: 0 for path in watched}
    steps = {"n": 0}

    def hook_for(path):
        def hook(module, args, out):
            flat = _flat(out)
            if flat is None:
                return
            counts[path] += flat.shape[0]
            if sum(t.shape[0] for t in held[path]) < max_rows:
                held[path].append(flat.float().cpu())
        return hook

    handles = [module.register_forward_hook(hook_for(path)) for path, module in watched.items()]
    was_training = model.training
    model.eval()
    terms: Dict[str, float] = {}
    batches = 0
    try:
        with _quiet(model):
            for start in range(0, len(windows), max(int(batch_size), 1)):
                rows = torch.stack(list(windows[start:start + batch_size]))
                _, found, _ = moments(trainer, rows, gate)
                batches += 1
                steps["n"] += 1
                for name, value in found.items():
                    terms[name] = terms.get(name, 0.0) + float(value)
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)
    out = Measured(terms={k: v / max(batches, 1) for k, v in terms.items()})
    reached = set()
    for path, chunks in held.items():
        if not chunks:
            continue
        rows = torch.cat(chunks)[:max_rows]
        if float(rows.std()) > 0:
            reached.add(path.split(".", 1)[0])
        out.rows[path] = counts[path] / max(batches, 1)
        share = saturation(rows)
        if share is not None:
            out.saturation[path] = share
            region = path.split(".", 1)[0]
            out.saturation[region] = max(out.saturation.get(region, 0.0), share)
    out.reached = sorted(reached)
    return out


# ------------------------------------------------------------------ the needs
@dataclass
class Need:
    """One part's need: its ``part`` (a region's name, ``workspace``, ``self_cortex``, ``memory`` or
    ``pathways``), its ``score`` (0..1), what it ``asks`` for (``deepen``, ``widen``, ``memory``,
    ``pathway``), the ``signals`` it was read from, ``why`` in words, and ``waits``: why the night
    cannot grow it ("" when it can). ``target``: a pathway's name, for ``pathways``."""

    part: str
    score: float
    asks: str
    signals: Dict[str, float] = field(default_factory=dict)
    why: str = ""
    waits: str = ""
    target: str = ""

    def words(self) -> str:
        """``its cerebellum: 0.82, asks for a layer of its own (its error stays at 64% ...)``."""
        what = {"deepen": "a layer of its own", "widen": "more units", "memory": "more memory",
                "pathway": f"a pathway ({self.target})" if self.target else "a pathway"}.get(self.asks, self.asks)
        name = WORDS.get(self.part, f"its {self.part}")
        return f"{name}: {self.score:.2f}, asks for {what} ({self.why})" + (f"; waits: {self.waits}" if self.waits else "")

    def row(self) -> Dict[str, object]:
        """JSON-ready, for the night's report and the research record."""
        return {"part": self.part, "score": round(float(self.score), 4), "asks": self.asks,
                "signals": {k: round(float(v), 4) for k, v in self.signals.items()},
                "why": self.why, "waits": self.waits, "target": self.target}


def _saturated(share: Optional[float]) -> float:
    if share is None:
        return 0.0
    return min(max((share - SATURATED_FROM) / (SATURATED_AT - SATURATED_FROM), 0.0), 1.0)


def _part_need(part: str, stalled: Optional[float], share: Optional[float], waits: str = "") -> Optional[Need]:
    """A part's need from its stall and its saturation: the larger, asking for a layer or units."""
    stuck, full = (stalled or 0.0), _saturated(share)
    if stalled is None and share is None:
        return None
    signals = {}
    if stalled is not None:
        signals["stalled"] = stalled
    if share is not None:
        signals["saturation"] = share
    if full >= stuck:
        why = (f"its activations use {share:.0%} of its width" if share is not None
               else "nothing measured")
        return Need(part, full, "widen", signals, why, waits)
    why = f"its error stays high and has stopped falling (stall {stuck:.2f})"
    return Need(part, stuck, "deepen", signals, why, waits)


def needs(model: nn.Module, ledger: Ledger, measured: Optional[Measured] = None, stores: Iterable = (),
          plateaued: bool = False, exclude: Sequence[str] = ()) -> List[Need]:
    """Every growable part's need, the neediest first (``exclude``: regions not grown here, such as
    senses trained on another machine)."""
    from ..regions.connectome import TARGET_REGIONS
    from . import ops, regions

    measured = measured or Measured()
    out: List[Need] = []
    reached = set(measured.reached)
    # The workspace: its saturation, and the whole brain's plateau as its stall.
    workspace = _part_need("workspace", NEED_FLOOR if plateaued else None,
                           measured.saturation.get("prefrontal_cortex.workspace"))
    if workspace is not None:
        if plateaued and workspace.asks == "deepen":
            workspace.why = "practice has stopped paying for the whole brain"
        out.append(workspace)
    selfish = _part_need("self_cortex", None, measured.saturation.get("self_cortex.stack"))
    if selfish is not None:
        out.append(selfish)
    grown_here = {site.region for site in regions.sites(model, exclude=exclude)}
    for region in sorted(grown_here):
        share = max((v for k, v in measured.saturation.items() if k.startswith(region + ".")), default=None)
        waits = "" if region in reached else ("the night's moments do not reach it (its senses are closed at "
                                              "night): it is judged while it lives")
        need = _part_need(region, ledger.stalled(region), share, waits if measured.reached else "")
        if need is not None:
            out.append(need)
    held = [s for s in stores if s is not None and getattr(s, "capacity", 0)]
    if held:
        fullness = max(len(s) / float(s.capacity) for s in held)
        score = min(max((fullness - ops.MEMORY_FULL) / (1.0 - ops.MEMORY_FULL), 0.0), 1.0)
        out.append(Need("memory", score, "memory", {"fullness": fullness},
                        f"its stores are {fullness:.0%} full"))
    connectome = getattr(model, "connectome", None)
    if connectome is not None and hasattr(connectome, "scores"):
        scores = {name: score for name, score in connectome.scores().items()
                  if name.split("->")[0] not in CLOSED_AT_NIGHT}
        if scores:
            # A pathway into the region that needs most is preferred among those due.
            weight = {n.part: n.score for n in out}
            best = max(scores, key=lambda n: (scores[n] >= connectome.threshold,
                                              max((weight.get(r, 0.0) for r in TARGET_REGIONS.get(n.split("->")[1], ())),
                                                  default=0.0), scores[n]))
            ratio = scores[best] / connectome.threshold
            score = min(max(ratio - 0.5, 0.0), 1.0)
            out.append(Need("pathways", score, "pathway", {"evidence": scores[best],
                                                          "threshold": connectome.threshold},
                            f"{best}'s source lines up with its target's error at {scores[best]:.1f}x chance "
                            f"(a pathway forms at {connectome.threshold:g}x)", target=best))
    out.sort(key=lambda n: (-n.score, n.part))
    return out


def describe(found: Sequence[Need], limit: int = 4) -> str:
    """The neediest parts in one line, for the night's summary."""
    shown = [n for n in found if n.score > 0][:limit]
    if not shown:
        return "need: nothing measured needs to grow"
    return "need: " + "; ".join(f"{WORDS.get(n.part, 'its ' + n.part)} {n.score:.2f} ({n.asks})" for n in shown)


# ------------------------------------------------------------------ when everything is full
def full_path(checkpoint) -> Path:
    """Where the night says it is full: ``<checkpoint>.full.json``."""
    checkpoint = Path(checkpoint)
    return checkpoint.with_name(checkpoint.name + ".full.json")


def next_step(budget, cost: float) -> str:
    """What would let it grow by ``cost`` bytes more on these machines, in words: another card, more
    of the machine's memory, or another machine, at least the size it needs."""
    from .budget import GB

    more = max(cost - float(getattr(budget, "room", 0.0) or 0.0), cost, 0.0)
    gb = max(math.ceil(more / GB), 1)
    device = str(getattr(budget, "device", "this machine"))
    total = float(getattr(budget, "total", 0.0) or 0.0)
    machine = math.ceil((total + more) / GB) if total else gb
    return (f"about {gb} GB more for its training state: add a card of {gb} GB or more beside {device} (the "
            f"brain spans a machine's cards), or move it to a machine with {machine} GB or more, or add a "
            f"core shard over a direct cable")


def write_full(checkpoint, wanted: Sequence[Need], why: str, budget=None, cost: float = 0.0) -> Dict[str, object]:
    """Say the brain is full: what wanted to grow, why it did not fit, and what would let it grow
    (``next_step``), beside the checkpoint. Returns what was written."""
    entry = {"at": time.time(), "full": True, "why": why,
             "wanted": [n.row() for n in wanted][:4],
             "device": str(getattr(budget, "device", "")),
             "room_gb": round(float(getattr(budget, "room", 0.0) or 0.0) / 1e9, 3),
             "next": next_step(budget, cost) if budget is not None else "a measured budget first"}
    if checkpoint is not None:
        path = full_path(checkpoint)
        try:
            path.write_text(json.dumps(entry, indent=1))
        except OSError:
            pass
    return entry


def clear_full(checkpoint) -> bool:
    """A night that found room again: the record that it was full goes (growth has resumed by
    itself). Returns whether there was one."""
    if checkpoint is None:
        return False
    path = full_path(checkpoint)
    if path.exists():
        try:
            path.unlink()
            return True
        except OSError:
            return False
    return False


def read_full(checkpoint) -> Optional[Dict[str, object]]:
    """What the last night said when it was full, or None (not full, or never said)."""
    if checkpoint is None:
        return None
    try:
        return json.loads(full_path(checkpoint).read_text())
    except (OSError, ValueError):
        return None


def full_lines(entry: Optional[Dict[str, object]]) -> List[str]:
    """The record of being full, in lines for ``./hbp fit``, ``./hbp grow --status`` and the console."""
    if not entry:
        return []
    wanted = ", ".join(f"{WORDS.get(w.get('part', ''), 'its ' + str(w.get('part', '')))} ({w.get('asks')})"
                       for w in entry.get("wanted") or [])
    return [f"full: the last night could not grow {wanted or 'anything'} ({entry.get('why', '')})",
            f"next: {entry.get('next', '')}"]
