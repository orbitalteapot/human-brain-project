"""Every layer adjustable by day: a fast trace on every weight matrix of the living brain.

The owner's rule: *everything must be adjustable in real time*. Like a person, it learns new
things many times a day; links form, strengthen, weaken or fade while it lives, and sleep then
decides what becomes permanent. ``brain/plasticity.py`` writes fast traces on the connectome's
pathways *between* regions; this module puts one on **every weight matrix in every part** as
well: the layers inside each region and those that carry one region into the next, the
inherited language layers included (speech, reading, the workspace and the self cortex).

**The effective weight.** A traced layer computes ``y = (W + F) x + b``: ``W`` the night's slow
weight, never written by day, and ``F = U diag(S) V^T`` its day's trace, low rank (``rank``, 8
where the memory allows), a plain tensor on the layer's own device (never a parameter or a
buffer: the brain's state dict, its optimizer and every checkpoint are as they were). It is
added by a forward hook (``torch.nn.Module.register_forward_hook``), so every path that runs the
layer (a moment, speech, a thought, a game) computes with the day's weight.

**The rule** (``LayerTraces.write``), once a moment, from what the layer saw this moment (the
mean of its inputs ``x`` and of its slow outputs ``W x + b`` over every call since the last
moment; each layer's rate times its part's plasticity at the life's age, ``brain/sensitive_periods.py``):
the key ``k`` is the input less its running mean, the direction every moment shares
projected out, at unit length; the post-activity ``y`` is the slow output less its running
mean, at unit length. The trace learns the Hebbian association ``k -> s c sigma y`` (``sigma``
the slow weight's typical gain, ``||W||_F / sqrt(min(d_in, d_out))``; ``c`` the ``strength``; ``s``
the sign of the reward prediction error) by the delta rule ``F <- F + eta g (t - F k) k^T``: the
Hebbian term ``t k^T`` with an Oja-style subtractive normalisation (what the trace already reads
along ``k`` taken away: Oja 1982, whose decay is in the post-activity's square), so a repeated
moment converges instead of growing. Its singular values are **bounded** (``bound`` x ``sigma``):
nothing the day writes is larger than a fraction of what the night made. A moment's write is
rank one, kept rank ``r`` by the incremental truncated SVD of ``brain/plasticity.py`` (Brand 2006),
batched over every layer of one shape on one device (``_Group``): one small batched SVD a group
a moment. The trace **decays** with a half-life of hours of wall time (``half_life``,
``FastSettings``), every moment, written or not.

**Importance decides** (``importance``): the write's gain ``g`` comes from the brain's own
neuromodulators: the VTA's reward prediction error (``VentralTegmental.plasticity``: its sign and
size), the locus coeruleus's surprise (its phasic response against its baseline), the amygdala's
salience, and the basal forebrain's attention (``BasalForebrain.plasticity``: acetylcholine's
encoding mode, Hasselmo 2006). ``g = (1 - (1-reward)(1-surprise)(1-salience)) x (0.5 +
attention)``: any one of them can make a moment matter, attention scales it. A moment below the
``floor`` writes nothing at all (a dull moment costs the hook's capture and nothing else). **Good
and bad are kept apart**: a moment better than expected writes the association (``s = +1``,
potentiation), one worse than expected writes against it (``s = -1``, depression: the
three-factor rule's signed dopamine, Frémaux & Gerstner 2016), and each trace counts its good and
its bad writing apart (``good``, ``bad``).

**Within budget** (``plan_layers``): every trace's bytes (factors on its device, held-out moments
on the CPU) are counted before anything is made. Over the budget (``FastSettings.budget``; 0:
``default_budget``, a share of this machine's memory), its held-out moments are fewer, then its
rank lower (down to 2), then only a prioritised subset is traced (the parts' own layers first,
the language layers last, the smallest first), and the log says which and why. Never a crash.

**Fused modules and tables** (``Layer.kind``): a GRU cell's two weights (the hippocampus's memory
cell among them) and an attention's query, key and value projections compute in fused kernels with
no point where ``F x`` can be added. A GRU cell's output is computed again after the call by its own
equations with ``F x`` added at its gates (no weight is made). An attention's input projection is
replaced for the call by ``W + F``, made out of place from the slow parameter (never written) once
each time its traces or its weight change and kept for the calls until then (a reply's many tokens
share one; ``fused_ms`` a moment at most, past which the one made the moment before is read; a call
that needs a gradient makes it with one), and the parameter is back after the call. What they saw is
noted from the call's inputs (their slow output's mean is ``W`` times the input's mean, plus the bias). An embedding table's key is which rows
were read (the call's ids as a mean one-hot over the table) and its trace's rows for them are added to
what it reads; an embedding tied to a traced head reads the head's trace (one trace for one weight).

**What is left out, and why** (``eligible``): a connectome pathway's own layers (their fast
connections are the pathway traces of ``brain/plasticity.py``); an attention's output projection (its
input, the heads' mixed values, exists only inside the fused kernel); a convolution (a filter bank);
a layer that shares its weight with one already traced (one trace each weight); a part that runs on
another machine (``brain/regionparallel``: ``Elsewhere`` holds no weights here). A layer computed on
another device than its weight (the offload path's units) keeps its trace but reads and writes only
where its inputs are on that device. A part attached after the day's plan (a voice's bridge) is traced
at once (``adopt``).

**Speech is guarded** (``SpeechGuard``): the language layers' traces must not degrade what it
inherited. The speech's own next-token loss on a small held-out set of plain sentences is
measured at the start of the day (with no trace) and every ``guard_every`` moments; past
``guard_bound`` of it the language layers' writing slows (a quarter of the rate), past twice that it
stops for the day and their traces stop being read; each said in the log and the record.

**The night** (``judge``, ``consolidate``): each traced layer is judged on held-out moments of the
day (one in ``held_every``, never written): the error, weighted by each moment's importance,
between what the trace would have been taught there and what it reads (``with``), against
nothing (``without``) and against the trace read from an unrelated held-out moment (``chance``).
What helped is **made permanent**: ``W <- W + lambda F``, exact (in float32; the weight's own
rounding in bf16, its residual reported); what did not is **removed**. Then the night **turns
down** what grew: ``lambda = (1 - turn_down) x min(1, ceiling ||W|| / ||F||)``, so no layer grows
by more than ``ceiling`` in a night and every consolidation is a little weaker than the day made
it (the synaptic homeostasis hypothesis, Tononi & Cirelli 2003, 2014).
"""

from __future__ import annotations

import math
import time
import weakref
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

#: Top-level parts whose layers are the inherited language: speech and reading (and the lexicon).
LANGUAGE_PARTS = ("language_production", "language_cortex", "lexicon")
#: Plain sentences the speech guard measures speech on (not questions and answers: a measure of
#: how well it still predicts ordinary written language, nothing it is taught to say).
GUARD_LINES = (
    "the cup is on the table by the window.",
    "she opened the door and the room grew cold.",
    "after the rain the street was quiet again.",
    "he put the book back on the shelf.",
    "the light in the kitchen was still on.",
    "we walked home slowly through the park.",
)
#: Why a kind of module with a weight matrix has no trace (``eligible``).
KIND_REASONS = {
    nn.Conv1d: "a convolution's weight is a filter bank, not one matrix applied to activity",
    nn.Conv2d: "a convolution's weight is a filter bank, not one matrix applied to activity",
}
#: Why an attention's output projection has no trace: its input (the heads' mixed values) exists only
#: inside the fused attention, so what it saw cannot be noted.
OUT_PROJ = ("its input exists only inside the fused kernel (the heads' mixed values): what it saw "
            "cannot be noted")


# ---------------------------------------------------------------------- importance
def importance(outputs: Dict[str, object], model=None, deadzone: float = 0.1,
               baseline: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """How much a moment matters and which way, from the brain's neuromodulators (``outputs``: the
    moment's, after its self-loop). ``reward``: the VTA's reward prediction error's size
    (``VentralTegmental.plasticity``); ``surprise``: the locus coeruleus's phasic response above its
    baseline; ``salience``: the amygdala's, above neutral; ``attention``: the basal forebrain's
    (``BasalForebrain.plasticity``). ``gate = (1 - (1-reward)(1-surprise)(1-salience)) x (0.5 +
    attention)``; ``sign`` the reward error's (+1 under ``deadzone``: co-activity stored as it was).
    With none of them (a stand-in moment) the moment counts as any other: gate 1, sign +1.
    ``baseline`` (the living day's, ``FastConnections``): the reward error's running mean and spread,
    moved by this moment; given, the error counts against them (better or worse than it usually goes
    today, its z-score squashed: a lived day's error sits near one level, and only a change from it
    matters)."""
    if not isinstance(outputs, dict):
        outputs = {}
    observation = outputs.get("observation") if isinstance(outputs.get("observation"), dict) else {}
    targets = observation.get("affect_targets") if isinstance(observation.get("affect_targets"), dict) else {}
    found: Dict[str, float] = {}
    vta = getattr(model, "vta", None)
    error = targets.get("valence")
    if error is None:
        error = outputs.get("dopamine")
    if torch.is_tensor(error):
        signed = vta.plasticity(error) if vta is not None and hasattr(vta, "plasticity") else error.float().clamp(-1, 1)
        found["rpe"] = _mean(signed)
    arousal = targets.get("arousal")
    if arousal is None and torch.is_tensor(outputs.get("surprise")) and model is not None \
            and getattr(model, "locus_coeruleus", None) is not None and not model.training:
        arousal = model.locus_coeruleus.phasic(outputs["surprise"])
    if torch.is_tensor(arousal):
        found["surprise"] = min(max(2.0 * (_mean(arousal) - 0.5), 0.0), 1.0)
    salience = outputs.get("salience")
    if salience is None:
        salience = outputs.get("fast_salience")
    if torch.is_tensor(salience):
        found["salience"] = min(max(2.0 * (_mean(salience) - 0.5), 0.0), 1.0)
    acetylcholine = outputs.get("acetylcholine")
    forebrain = getattr(model, "basal_forebrain", None)
    if torch.is_tensor(acetylcholine):
        attention = (forebrain.plasticity(acetylcholine) if forebrain is not None and hasattr(forebrain, "plasticity")
                     else (1.0 + acetylcholine.float().clamp(-1, 1)) / 2.0)
        found["attention"] = min(max(_mean(attention), 0.0), 1.0)
    if not found:
        return {"gate": 1.0, "sign": 1.0, "signals": 0}
    rpe = found.get("rpe", 0.0)
    if baseline is not None and "rpe" in found:
        mean, var = float(baseline.get("mean", 0.0)), float(baseline.get("var", 0.25))
        rpe = math.tanh((found["rpe"] - mean) / (2.0 * max(math.sqrt(max(var, 0.0)), 0.05)))
        delta = found["rpe"] - mean
        baseline["mean"] = mean + 0.01 * delta
        baseline["var"] = 0.99 * var + 0.01 * delta * delta
        found["rpe"] = rpe
    reward = min(abs(rpe), 1.0)
    quiet = (1.0 - reward) * (1.0 - found.get("surprise", 0.0)) * (1.0 - found.get("salience", 0.0))
    gate = (1.0 - quiet) * (0.5 + found.get("attention", 0.5))
    sign = -1.0 if rpe < -abs(deadzone) else 1.0
    return {"gate": float(gate), "sign": sign, "reward": reward, "rpe": rpe, "signals": len(found),
            **{k: v for k, v in found.items() if k in ("surprise", "salience", "attention")}}


def _mean(value) -> float:
    """A tensor's (or a number's) mean as a finite float (0 where it is not finite)."""
    number = float(value.detach().float().mean()) if torch.is_tensor(value) else float(value)
    return number if math.isfinite(number) else 0.0


# ---------------------------------------------------------------------- which layers, and how many
@dataclass
class Layer:
    """One weight matrix a trace may sit on: its name, widths, whether it is a language layer, and
    (in a living brain) its module. ``kind``: ``linear`` (an ``nn.Linear``: its trace read by a forward
    hook), ``cell`` (one of a GRU cell's two weights) or ``attention`` (the query, key or value rows of
    an ``nn.MultiheadAttention``'s input projection): fused kernels, whose gates read the traces (a cell)
    or whose weight is ``W + F`` for the call (an attention: ``_override``); ``embedding`` (a table read
    by index: its key is which rows were read). ``attr``: the module's parameter; ``rows``: the rows of it that are this layer's; ``arg``: which
    of the call's inputs it reads."""

    name: str
    d_in: int
    d_out: int
    language: bool
    module: Optional[nn.Module] = None
    kind: str = "linear"
    attr: str = "weight"
    rows: Optional[Tuple[int, int]] = None
    arg: int = 0

    @property
    def weight(self) -> torch.Tensor:
        """Its slow weight (the parameter itself, never a call's ``W + F``; its rows where it has some)."""
        weight = self.module._parameters[self.attr]
        return weight if self.rows is None else weight[self.rows[0]:self.rows[1]]

    def bias(self) -> Optional[torch.Tensor]:
        """Its slow bias (its rows), or None: what its slow output adds after ``W x``."""
        name = {"weight": "bias", "weight_ih": "bias_ih", "weight_hh": "bias_hh",
                "in_proj_weight": "in_proj_bias"}.get(self.attr)
        bias = self.module._parameters.get(name) if name else None
        if bias is None:
            return None
        return bias if self.rows is None else bias[self.rows[0]:self.rows[1]]


def eligible(model: nn.Module) -> Tuple[List[Layer], Dict[str, str]]:
    """Every weight matrix of ``model`` a trace can sit on (``nn.Linear`` whose forward is called; a GRU
    cell's two weights; an attention's query, key and value projections; an embedding table not tied
    to a traced layer), and every other one left out with its reason (see the module's docstring)."""
    from .regionparallel.regionset import Elsewhere

    chosen: List[Layer] = []
    left: Dict[str, str] = {}
    seen: Dict[int, str] = {}
    parents = dict(model.named_modules())
    linears = {id(m.weight) for m in model.modules() if isinstance(m, nn.Linear) and getattr(m, "weight", None) is not None}
    for name, module in model.named_modules():
        if not name:
            continue
        top = name.split(".")[0]
        if isinstance(module, Elsewhere):
            left[name] = f"runs on another machine ({module.where}, brain/regionparallel): its traces would live there"
            continue
        language = top in LANGUAGE_PARTS
        if isinstance(module, nn.GRUCell):
            if not torch.is_floating_point(module.weight_ih):
                left[name] = "its weight is not a floating-point matrix (quantized or absent)"
                continue
            h = int(module.hidden_size)
            chosen.append(Layer(f"{name}.weight_ih", int(module.input_size), 3 * h, language, module, "cell", "weight_ih"))
            chosen.append(Layer(f"{name}.weight_hh", h, 3 * h, language, module, "cell", "weight_hh", arg=1))
            continue
        if isinstance(module, nn.MultiheadAttention):
            left[f"{name}.out_proj"] = OUT_PROJ
            if not module._qkv_same_embed_dim or module.in_proj_weight is None:
                left[name] = "its query, key and value have weights of their own widths: not traced"
                continue
            e = int(module.embed_dim)
            for i, part in enumerate(("q", "k", "v")):
                chosen.append(Layer(f"{name}.in_proj_weight.{part}", e, e, language, module, "attention",
                                    "in_proj_weight", (i * e, (i + 1) * e), arg=i))
            continue
        if isinstance(module, nn.Embedding):
            if id(module.weight) in linears:
                left[name] = "tied to a traced layer: it reads that layer's trace (one trace for one weight)"
            elif not torch.is_floating_point(module.weight):
                left[name] = "its weight is not a floating-point matrix (quantized or absent)"
            else:
                seen[id(module.weight)] = name
                chosen.append(Layer(name, int(module.num_embeddings), int(module.embedding_dim), language, module,
                                    "embedding"))
            continue
        if not isinstance(module, nn.Linear):
            for kind, why in KIND_REASONS.items():
                if isinstance(module, kind):
                    left[name] = why
            continue
        if top == "connectome":
            left[name] = "a connectome pathway: its fast connection is the pathway's own trace (brain/plasticity.py)"
            continue
        parent = parents.get(name.rpartition(".")[0])
        if isinstance(parent, nn.MultiheadAttention):
            continue                               # its output projection: said with the attention
        weight = getattr(module, "weight", None)
        if weight is None or not torch.is_floating_point(weight) or weight.dim() != 2:
            left[name] = "its weight is not a floating-point matrix (quantized or absent)"
            continue
        if id(weight) in seen:
            left[name] = f"shares its weight with {seen[id(weight)]} (one trace for one weight)"
            continue
        seen[id(weight)] = name
        chosen.append(Layer(name, int(weight.shape[1]), int(weight.shape[0]), language, module))
    return chosen, left


def trace_bytes(d_in: int, d_out: int, rank: int, held: int, kind: str = "linear") -> int:
    """What one layer's trace holds, at its padded widths (``bucket``): its factors, running means and the
    moment's sums in float32 (on its device), and its held-out moments in bf16 (on the CPU); for an
    attention's rows (``kind``), the day weight kept for its calls too (``_fused_weight``: at most float32)."""
    kept = 4 * int(d_in) * int(d_out) if kind == "attention" else 0
    d_in, d_out = bucket(d_in), bucket(d_out)
    rank = max(min(int(rank), d_in, d_out), 1)
    width = d_in + d_out
    return int(4 * (rank * (width + 1) + 3 * width + 8) + 2 * int(held) * (width + 1) + kept)


def default_budget() -> float:
    """The bytes every layer's traces may hold when the owner said nothing: 2% of the memory this
    machine reports (``brain/memory_budget.py``), at least 32 MiB, at most 4 GiB."""
    try:
        from .memory_budget import read

        total = float(read().total)
    except Exception:  # noqa: BLE001 — unreadable: a small machine's share
        total = 8 * 2.0 ** 30
    return min(max(0.02 * total, 32 * 2.0 ** 20), 4 * 2.0 ** 30)


@dataclass
class LayerPlan:
    """Which layers get a trace, at what rank and with how many held-out moments, the bytes that
    takes and the budget it was planned in; what was left out and why; its log lines."""

    layers: List[Layer]
    rank: int
    held: int
    bytes: int
    budget: float
    left_out: Dict[str, str] = field(default_factory=dict)
    lines: List[str] = field(default_factory=list)


def plan_layers(layers: Sequence[Layer], rank: int, held: int, least: int, budget: float,
                left_out: Optional[Dict[str, str]] = None, scope: str = "all") -> LayerPlan:
    """The layers' traces within ``budget`` bytes: all of them at ``rank`` with ``held`` held-out
    moments if they fit; else fewer held-out moments (down to ``least``), then a lower rank (halved,
    down to 2), then a prioritised subset at that (the parts' own layers before the language layers,
    the smallest first). ``scope``: ``all``, ``parts`` (no language layer) or ``none``."""
    left = dict(left_out or {})
    pool = list(layers)
    if scope == "none":
        left.update({layer.name: "the owner's scope: no layer traces (--fast-layers none)" for layer in pool})
        pool = []
    elif scope == "parts":
        left.update({layer.name: "the owner's scope: no language layer (--fast-layers parts)"
                     for layer in pool if layer.language})
        pool = [layer for layer in pool if not layer.language]
    budget = float(budget) if budget and budget > 0 else float("inf")
    rungs = []
    r = max(int(rank), 1)
    for h in sorted({int(held), min(int(least), int(held))}, reverse=True):
        rungs.append((r, h))
    while r > 2:
        r = max(r // 2, 2)
        rungs.append((r, min(int(least), int(held))))
    total = lambda rr, hh, chosen: sum(trace_bytes(x.d_in, x.d_out, rr, hh, x.kind) for x in chosen)  # noqa: E731
    lines: List[str] = []
    for r, h in rungs:
        if total(r, h, pool) <= budget:
            used = total(r, h, pool)
            why = "" if (r, h) == rungs[0] else (f" (the budget of {_mib(budget)} holds no more: rank {rank} with "
                                                 f"{held} held-out moments would take {_mib(total(*rungs[0], pool))})")
            lines.append(f"[fast] every layer gets a trace: {len(pool)} layers, rank {r}, {h} held-out moments, "
                         f"{_mib(used)}{why}")
            return LayerPlan(pool, r, h, used, budget, left, _left_lines(left, lines))
    r, h = rungs[-1]
    ranked = sorted(pool, key=lambda x: (x.language, trace_bytes(x.d_in, x.d_out, r, h, x.kind), x.name))
    chosen, used = [], 0
    for layer in ranked:
        cost = trace_bytes(layer.d_in, layer.d_out, r, h, layer.kind)
        if used + cost > budget:
            left[layer.name] = (f"over the budget of {_mib(budget)} (a prioritised subset: the parts' own layers "
                                f"first, the language layers last, the smallest first)")
            continue
        chosen.append(layer)
        used += cost
    chosen.sort(key=lambda x: [layer.name for layer in pool].index(x.name))
    lines.append(f"[fast] {len(chosen)} of {len(pool)} layers get a trace (rank {r}, {h} held-out moments, "
                 f"{_mib(used)}): the budget of {_mib(budget)} holds no more; the rest are left out")
    return LayerPlan(chosen, r, h, used, budget, left, _left_lines(left, lines))


def _left_lines(left: Dict[str, str], lines: List[str]) -> List[str]:
    """``lines`` and one more for each reason some layers were left out, with how many and where."""
    by_reason: Dict[str, List[str]] = {}
    for name, why in left.items():
        by_reason.setdefault(why, []).append(name)
    for why, names in sorted(by_reason.items(), key=lambda item: -len(item[1])):
        parts = sorted({n.split(".")[0] for n in names})
        lines.append(f"[fast] left out: {len(names)} ({', '.join(parts[:6])}{'...' if len(parts) > 6 else ''}): {why}")
    return lines


def _mib(value: float) -> str:
    """Bytes in MiB, for a line."""
    return "no limit" if not math.isfinite(value) else f"{value / 2 ** 20:.1f} MiB"


# ---------------------------------------------------------------------- the traces
def bucket(width: int) -> int:
    """The width a layer's trace is padded to in its group (zeros: exact for every operation on it):
    256 at least, then the next power of two up to 1024, then the next multiple of 1024. Layers of
    nearby widths share a group, so a moment's writes are a few batched operations, not one set per
    shape (a small brain's layers are one group)."""
    width = max(int(width), 1)
    if width <= 1024:
        return max(256, 1 << (width - 1).bit_length())
    return -(-width // 1024) * 1024


class _Group:
    """The traces of every traced layer of one size class (``bucket``) on one device, stacked and
    zero-padded (``U [L, out, r]``, ``S [L, r]``, ``V [L, in, r]``) so a moment's writes are batched;
    the moment's sums of what each layer saw (``sum_x``, ``sum_y``, ``calls``), running means, counts
    and held-out moments. Each layer reads and notes only its own widths (``d_in``, ``d_out``)."""

    def __init__(self, layers: List[Layer], rank: int, device: torch.device, held: int, seed: int):
        from .plasticity import _Reservoir

        self.layers = layers
        self.modules = [layer.module for layer in layers]
        self.device = device
        self.d_in, self.d_out = [layer.d_in for layer in layers], [layer.d_out for layer in layers]
        n, d_in, d_out = len(layers), bucket(max(self.d_in)), bucket(max(self.d_out))
        self.rank = max(min(int(rank), d_in, d_out), 1)
        zeros = lambda *shape: torch.zeros(*shape, device=device)  # noqa: E731
        self.U, self.S, self.V = zeros(n, d_out, self.rank), zeros(n, self.rank), zeros(n, d_in, self.rank)
        self.sum_x, self.sum_y = zeros(n, d_in), zeros(n, d_out)
        self.mean_x, self.mean_y, self.seen = zeros(n, d_in), zeros(n, d_out), zeros(n)
        self.writes, self.good, self.bad = zeros(n), zeros(n), zeros(n)
        # Each layer's own view of the moment's sums (views: zeroed in place, never replaced).
        self.noted = [(self.sum_x[i, :a], self.sum_y[i, :b]) for i, (a, b) in enumerate(zip(self.d_in, self.d_out))]
        self.counted = [0] * n                             # calls this moment, by layer (no tensor op a call)
        with torch.no_grad():
            self.sigma = torch.stack([_typical_gain(layer.weight) for layer in layers]).to(device)
        self.rate = torch.ones(n, device=device)          # the speech guard slows a language layer here
        self.period = torch.ones(n, device=device)        # each layer's plasticity at its age (sensitive periods)
        self.reading = [1.0] * n                           # 0: the guard stopped it (not read)
        self.language = torch.tensor([layer.language for layer in layers], device=device)
        self.live = False                                  # anything written since the day began
        self.held = _Reservoir(held, seed)
        self.since_refresh = 0
        self.version = 0                                   # what it reads changed (``_cast`` let go): a count
        self._cast: Dict[torch.dtype, List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {}

    @property
    def _cast(self) -> Dict[torch.dtype, List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
        """Its factors made in each dtype since what it reads last changed (``factors``)."""
        return self._casts

    @_cast.setter
    def _cast(self, value) -> None:
        """What it reads changed (written, decayed, emptied, slowed, taken back): the casts made before let
        go, and its ``version`` counted on (a fused module's day weight made from it is made anew)."""
        self._casts = value
        self.version += 1

    def factors(self, dtype: torch.dtype) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Each layer's ``(V diag(S), U^T)`` at its own widths in ``dtype`` (made once a write, not once a
        call)."""
        found = self._cast.get(dtype)
        if found is None:
            U, VS = self.U.to(dtype), (self.V * self.S.unsqueeze(-2)).to(dtype)
            found = [(VS[i, :a], U[i, :b].transpose(0, 1)) for i, (a, b) in enumerate(zip(self.d_in, self.d_out))]
            self._cast[dtype] = found
        return found

    def read(self, index: int, x: torch.Tensor) -> torch.Tensor:
        """``F x`` for one layer's input ``[..., d_in]``: ``[..., d_out]``."""
        VS, Ut = self.factors(x.dtype)[index]
        return (x @ VS) @ Ut

    def note(self, index: int, x: torch.Tensor, y: torch.Tensor) -> None:
        """What one layer saw in one call: its inputs' mean and its slow outputs' mean, added to the
        moment's sums (on its device, no synchronisation)."""
        sum_x, sum_y = self.noted[index]
        sum_x.add_(x.detach().reshape(-1, x.shape[-1]).mean(0, dtype=torch.float32))
        sum_y.add_(y.detach().reshape(-1, y.shape[-1]).mean(0, dtype=torch.float32))
        self.counted[index] += 1

    def calls_now(self) -> torch.Tensor:
        """The moment's calls by layer, ``[L]`` on its device (and the count begun anew)."""
        calls = torch.tensor(self.counted, dtype=torch.float32).to(self.device)
        self.counted = [0] * len(self.layers)
        return calls

    def change(self, index: int) -> torch.Tensor:
        """One layer's trace as a matrix at its own widths, ``[d_out, d_in]``, float32."""
        a, b = self.d_in[index], self.d_out[index]
        return (self.U[index, :b] * self.S[index]) @ self.V[index, :a].T

    def zero(self) -> None:
        """No trace (a new day): every factor and count to zero, the means kept."""
        for tensor in (self.U, self.S, self.V, self.writes, self.good, self.bad, self.sum_x, self.sum_y):
            tensor.zero_()
        self.counted = [0] * len(self.layers)
        self.rate.fill_(1.0)
        self.reading = [1.0] * len(self.layers)
        self.live = False
        self._cast = {}
        self.held.rows, self.held.seen = [], 0

    def bytes(self) -> int:
        """What it holds now: every tensor on its device, and its held-out moments."""
        device = sum(t.numel() for t in (self.U, self.S, self.V, self.sum_x, self.sum_y, self.mean_x,
                                          self.mean_y, self.seen, self.writes, self.good, self.bad, self.sigma,
                                          self.rate)) * 4
        held = sum(sum(p.numel() for p in row) for row in self.held.rows) * 2
        return int(device + held)


def _typical_gain(weight: torch.Tensor) -> torch.Tensor:
    """A weight's typical singular value, ``||W||_F / sqrt(min(d_out, d_in))`` (its RMS singular
    value), float32, at least a small positive number."""
    w = weight.detach()
    norm = torch.linalg.vector_norm(w, dtype=torch.float32)
    return (norm / math.sqrt(max(min(w.shape), 1))).clamp_min(1e-6)


#: The layer traces attached to each living brain (a brain has one set: a new one takes the old off).
_ATTACHED: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


class LayerTraces:
    """The fast traces on every traced layer of a living brain (``owner``: its ``FastConnections``,
    whose ``learning``, ``silent`` and clock it reads). ``write`` once a moment; ``judge`` and
    ``consolidate`` at night; ``begin_day`` anew."""

    def __init__(self, model: nn.Module, owner, budget: float, log: Callable[[str], None] = print, seed: int = 0):
        settings = owner.settings
        self.model, self.owner, self.settings, self.log = model, owner, settings, log
        layers, left = eligible(model)
        layers = [layer for layer in layers if layer.weight.device.type != "meta"]
        self.plan = plan_layers(layers, settings.layer_rank, settings.layer_held, settings.least,
                                budget or default_budget(), left, scope=settings.layers)
        for line in self.plan.lines:
            log(line)
        self.groups: List[_Group] = []
        self.where: Dict[str, Tuple[_Group, int]] = {}
        self.hooks = []
        self._by_module: Dict[int, List[object]] = {}    # each hooked module's hooks (``_keep``, ``adopt``)
        self._overridden: List[nn.Module] = []
        #: Each traced attention's day weight ``W + F`` as last made, by (module, parameter): made once each
        #: time its traces or weight change (``_fused_weight``); what this moment's making took; how often a
        #: weight made before was used past ``fused_ms``.
        self._fused: Dict[Tuple[int, str], Tuple[tuple, torch.Tensor, int]] = {}
        self._fused_spent, self._moment, self.stale, self._stale_said = 0.0, 0, 0, False
        self.seed = seed
        self._install(self.plan.layers)
        previous = _ATTACHED.get(model)
        if previous is not None:
            previous.remove()                     # one day's traces on a brain at once
        _ATTACHED[model] = self
        self.at = owner.clock()
        self.reverted = 0
        self._next, self.deferred = 0, 0                # the round of groups a moment's time allows
        self.guard: Optional[SpeechGuard] = None
        if any(layer.language for layer in self.plan.layers):
            self.guard = SpeechGuard(model, settings, log)

    def _install(self, layers: Sequence[Layer]) -> None:
        """Groups for ``layers`` (by device and padded widths) and their hooks: a forward hook on each
        ``nn.Linear`` and embedding; on a fused module (a GRU cell, an attention), one pair of hooks
        (``_override``: the cell's gates read the traces, the attention's weight is ``W + F`` for the call);
        an embedding tied to a traced layer reads that layer's trace (``_tie``)."""
        by_shape: Dict[Tuple[str, int, int], List[Layer]] = {}
        for layer in layers:
            size = (str(layer.weight.device), bucket(layer.d_in), bucket(layer.d_out))
            by_shape.setdefault(size, []).append(layer)
        fused: Dict[int, List[Tuple[_Group, int, Layer]]] = {}
        for (device, _, _), members in sorted(by_shape.items()):
            group = _Group(members, self.plan.rank, torch.device(device), self.plan.held,
                           self.seed + 977 * len(self.groups))
            self.groups.append(group)
            for i, layer in enumerate(members):
                self.where[layer.name] = (group, i)
                if layer.kind in ("cell", "attention"):
                    fused.setdefault(id(layer.module), []).append((group, i, layer))
                elif layer.kind == "embedding":
                    self._keep(layer.module, layer.module.register_forward_hook(self._embedding(group, i)))
                else:
                    self._keep(layer.module, layer.module.register_forward_hook(self._hook(group, i)))
        for members in fused.values():
            self._override(members)
        self._tie(layers)

    def _keep(self, module: nn.Module, handle) -> None:
        """A hook put on ``module``: kept to be taken off (``remove``, and ``adopt`` for a module let go)."""
        self.hooks.append(handle)
        self._by_module.setdefault(id(module), []).append(handle)

    def _let_go(self, modules: Sequence[nn.Module]) -> None:
        """Modules the brain no longer has (a bridge attached again in their place, ``adopt``): their hooks
        taken off, and each group whose every layer is one of theirs let go of (its bytes back in the
        budget), so a part attached again and again does not keep every one it had."""
        gone = {id(module) for module in modules}
        for key in gone:
            for handle in self._by_module.pop(key, []):
                handle.remove()
                if handle in self.hooks:
                    self.hooks.remove(handle)
            for fused in [k for k in self._fused if k[0] == key]:
                del self._fused[fused]
        self._overridden = [m for m in self._overridden if id(m) not in gone]
        for group in [g for g in self.groups if all(id(m) in gone for m in g.modules)]:
            self.groups.remove(group)
            for layer in group.layers:
                if layer in self.plan.layers:
                    self.plan.layers.remove(layer)
                self.plan.bytes -= trace_bytes(layer.d_in, layer.d_out, self.plan.rank, self.plan.held, layer.kind)
                if self.where.get(layer.name, (None,))[0] is group:
                    del self.where[layer.name]

    def _tie(self, layers: Sequence[Layer]) -> None:
        """Each embedding whose table is the weight of one of ``layers`` (a head tied to it) reads that
        layer's trace: the row of ``F`` each id names, so the one weight has one trace, read by both."""
        by_weight = {id(layer.weight): layer for layer in layers if layer.kind == "linear"}
        owner = self.owner
        for module in self.model.modules():
            layer = by_weight.get(id(getattr(module, "weight", None))) if isinstance(module, nn.Embedding) else None
            if layer is None:
                continue
            group, i = self.where[layer.name]

            def hook(called, args, output, module=module, group=group, i=i):
                if called is not module or not args or not torch.is_tensor(output) or output.device != group.device:
                    return None
                if group.live and group.reading[i] and not owner.silent:
                    VS, Ut = group.factors(output.dtype)[i]                 # F[id, :] = U[id] (V S)^T
                    return output + Ut.transpose(0, 1)[args[0]] @ VS.transpose(0, 1)
                return None
            self._keep(module, module.register_forward_hook(hook))

    def _override(self, members: Sequence[Tuple[_Group, int, Layer]]) -> None:
        """The hooks of one fused module (a GRU cell, an attention). What each layer saw is noted after
        the call: the mean of its input, and its slow output's mean from it (``W x + b`` is linear, so the
        mean's is exact). A **GRU cell** reads its traces at its gates: after the call its output is
        computed again with ``F x`` added to the input's gates and ``F h`` to the hidden state's (the cell's
        own equations, its weights as they are: no weight is made), ``_gru``. An **attention** computes its
        query, key and value inside one fused kernel: before the call its input projection is replaced, for
        that call only, by ``W + F``, made out of place from the slow parameter (never written) once each
        time its traces or its weight change and kept for the calls until then (``_fused_weight``; a call
        that needs a gradient makes it with one, so the gradient reaches the parameter); after the call the
        parameter is its weight again."""
        module = members[0][2].module
        owner = self.owner
        self._overridden.append(module)
        cell = isinstance(module, nn.GRUCell)

        def before(called, args, kwargs):
            if called is not module:
                return None
            _restore(module)                       # one a failed call left behind
            if owner.silent or cell:
                return None
            by_attr: Dict[str, List[Tuple[_Group, int, Layer]]] = {}
            for group, i, layer in members:
                if group.live and group.reading[i]:
                    by_attr.setdefault(layer.attr, []).append((group, i, layer))
            for attr, parts in by_attr.items():
                weight = module._parameters[attr]
                if weight.device != parts[0][0].device:
                    continue                       # computed on another device (the offload path)
                module.__dict__[attr] = self._fused_weight(module, attr, weight, parts)
            return None

        def after(called, args, kwargs, output):
            if called is not module:
                return None
            _restore(module)
            if owner.capturing:
                with torch.no_grad():
                    for group, i, layer in members:
                        x = _input_of(layer, args, kwargs)
                        if x is None or x.device != group.device or x.shape[-1] != group.d_in[i]:
                            continue
                        weight = layer.weight
                        mean = x.detach().reshape(-1, x.shape[-1]).float().mean(0, keepdim=True)
                        y = F.linear(mean.to(weight.dtype), weight.detach()).float()
                        bias = layer.bias()
                        if bias is not None:
                            y = y + bias.detach().float()
                        group.note(i, mean, y)
            if cell and not owner.silent and torch.is_tensor(output):
                return _gru(module, members, args, kwargs, output)
            return None
        self._keep(module, module.register_forward_pre_hook(before, with_kwargs=True))
        self._keep(module, module.register_forward_hook(after, with_kwargs=True))

    def _fused_weight(self, module: nn.Module, attr: str, weight: torch.Tensor,
                      parts: Sequence[Tuple[_Group, int, Layer]]) -> torch.Tensor:
        """An attention's input projection with its traces added, ``W + F`` (each traced row block its own
        ``U diag(S) V^T``). Without a gradient it is made once each time what it is made of changes (a
        trace's ``version``, the weight's own version, storage or shape) and kept for the calls until then;
        a moment's making takes at most ``fused_ms`` (``FastSettings``): past it, one made the moment before
        (on the weight as it is) is used as it was (``stale`` counts those, said once a day). A call that needs
        a gradient has it made with one, out of place (the gradient reaches the parameter)."""
        key = (tuple((id(group), group.version, i) for group, i, _ in parts),
               weight._version, weight.data_ptr(), tuple(weight.shape), weight.dtype)
        if torch.is_grad_enabled() and weight.requires_grad:
            delta = torch.zeros(weight.shape, dtype=torch.float32, device=weight.device)
            for group, i, layer in parts:
                rows = layer.rows or (0, weight.shape[0])
                delta[rows[0]:rows[1]] += group.change(i)
            return weight + delta.to(weight.dtype)
        found = self._fused.get((id(module), attr))
        if found is not None and found[0] == key:
            return found[1]
        budget = float(getattr(self.settings, "fused_ms", 0.0) or 0.0) / 1000.0
        same = found is not None and found[0][1:] == key[1:] and [(g, i) for g, _, i in found[0][0]] == [
            (g, i) for g, _, i in key[0]]             # the same weight, the same traces read (only newer now)
        if same and budget > 0 and self._fused_spent >= budget and self._moment - found[2] <= 1:
            self.stale += 1                        # the weight as it was: its traces as a moment or more before
            if not self._stale_said:
                self._stale_said = True
                self.log(f"[fast] an attention's day weight is made at most {budget * 1000:g} ms a moment: past "
                         f"that, one reads its traces as they were the moment before")
            return found[1]
        started = time.perf_counter()
        with torch.no_grad():
            made = weight.detach().clone()
            for group, i, layer in parts:
                rows = layer.rows or (0, weight.shape[0])
                A = (group.U[i, :group.d_out[i]] * group.S[i]).to(weight.dtype)
                B = group.V[i, :group.d_in[i]].to(weight.dtype)
                made[rows[0]:rows[1]].addmm_(A, B.transpose(0, 1))
        self._fused[(id(module), attr)] = (key, made, self._moment)
        self._fused_spent += time.perf_counter() - started
        return made

    def _embedding(self, group: _Group, index: int):
        """The forward hook of a traced embedding table: it notes which rows were read (the key: the
        call's ids as a mean one-hot over the table) and the rows' mean (its post-activity), and adds the
        trace's rows for those ids (``F`` one-hot: ``(V S)[id] U^T``)."""
        module = group.modules[index]
        owner = self.owner
        d_in, d_out = group.d_in[index], group.d_out[index]

        def hook(called, args, output):
            if called is not module or not args or not torch.is_tensor(output) or not torch.is_tensor(args[0]):
                return None
            ids = args[0]
            if ids.device != group.device or output.shape[-1] != d_out or ids.numel() == 0:
                return None
            if owner.capturing:
                with torch.no_grad():
                    flat = ids.reshape(-1).clamp(0, d_in - 1)
                    x = torch.zeros(1, d_in, device=ids.device)
                    x[0].index_add_(0, flat, torch.full(flat.shape, 1.0 / flat.numel(), device=ids.device))
                    group.note(index, x, output)
            if group.live and group.reading[index] and not owner.silent:
                VS, Ut = group.factors(output.dtype)[index]
                return output + VS[ids] @ Ut
            return None
        return hook

    def adopt(self, prefix: str) -> List[str]:
        """The layers of a part attached to the brain after the day's traces were planned (a voice's
        bridge, ``regions/voice_bridge.py``), traced at once, within what is left of the budget: their
        groups made and hooked as the rest were. A layer under ``prefix`` traced before on a module the
        brain no longer has is no longer read, and that module's hooks and groups are let go of
        (``_let_go``). Returns the names traced."""
        layers, _ = eligible(self.model)
        fresh, gone = [], []
        for layer in layers:
            if not layer.name.startswith(prefix) or layer.weight.device.type == "meta":
                continue
            old = self.where.get(layer.name)
            if old is not None and old[0].modules[old[1]] is layer.module:
                continue
            if old is not None:
                old[0].reading[old[1]] = 0.0
                old[0]._cast = {}
                gone.append(old[0].modules[old[1]])
            fresh.append(layer)
        self._let_go(gone)
        if self.settings.layers == "parts":
            fresh = [layer for layer in fresh if not layer.language]
        room = self.plan.budget - self.plan.bytes
        cost = sum(trace_bytes(x.d_in, x.d_out, self.plan.rank, self.plan.held, x.kind) for x in fresh)
        if not fresh or self.settings.layers == "none" or cost > room:
            if fresh:
                self.log(f"[fast] {prefix}: {len(fresh)} layer(s) not traced: the budget has {_mib(room)} left")
            return []
        self.plan.bytes += cost
        self.plan.layers.extend(fresh)
        self._install(fresh)
        for group in self.groups[-len({(str(x.weight.device), bucket(x.d_in), bucket(x.d_out)) for x in fresh}):]:
            self._periods(group)
        self.log(f"[fast] {prefix}: {len(fresh)} layer(s) traced from now on ({_mib(cost)})")
        return [layer.name for layer in fresh]

    def _periods(self, group: _Group) -> None:
        """Each of a group's layers' plasticity at the life's age (``brain/sensitive_periods.py``): its
        writing rate's factor (1 without an age)."""
        age = self.owner.years() if hasattr(self.owner, "years") else None
        periods = getattr(self.owner, "periods", None)
        values = [1.0 if age is None or periods is None else periods.rate(layer.name, age) for layer in group.layers]
        group.period = torch.tensor(values, dtype=torch.float32, device=group.device)

    # ------------------------------------------------------------------ the hook
    def _hook(self, group: _Group, index: int):
        """The forward hook of one traced layer: it notes what the layer saw (while the day learns)
        and adds what its trace reads (once anything was written, unless the guard stopped it)."""
        module = group.modules[index]
        owner = self.owner
        d_in, d_out = group.d_in[index], group.d_out[index]

        def hook(called, args, output):
            if called is not module or not args or not torch.is_tensor(output):
                return None                       # a copy of the brain, or an unusual call
            x = args[0]
            if not torch.is_tensor(x) or x.device != group.device or output.device != group.device:
                return None                       # computed on another device (the offload path)
            if x.shape[-1] != d_in or output.shape[-1] != d_out:
                return None                       # grown since it was planned: planned anew each morning
            if owner.capturing:
                with torch.no_grad():
                    group.note(index, x, output)
            if group.live and group.reading[index] and not owner.silent:
                return output + group.read(index, x)
            return None
        return hook

    def remove(self) -> None:
        """Take every hook off the brain (its layers compute with the night's weights alone), and any
        call's ``W + F`` a failed call left on a fused module."""
        for handle in self.hooks:
            handle.remove()
        self.hooks, self._by_module = [], {}
        for module in getattr(self, "_overridden", ()):
            _restore(module)
        self._overridden = []
        self._fused = {}

    @property
    def live(self) -> bool:
        """Whether any trace has been written since the day began."""
        return any(group.live for group in self.groups)

    # ------------------------------------------------------------------ a moment
    def decay_to(self, now: float) -> None:
        """Every trace decayed to ``now`` (its half-life of wall time), written or not."""
        elapsed = max(float(now) - float(self.at), 0.0)
        half_life = float(self.settings.half_life)
        if elapsed > 0.0 and half_life > 0.0:
            factor = 0.5 ** (elapsed / half_life)
            for group in self.groups:
                if group.live:
                    group.S.mul_(factor)
                    group._cast = {}
        self.at = float(now)

    @torch.no_grad()
    def write(self, gate: float, sign: float, held: bool) -> int:
        """One moment's writing into every layer that ran since the last: the Hebbian association of
        its key and its post-activity, signed by the reward error and gained by ``gate`` (nothing below
        the floor), by the delta rule, bounded; or, on a held-out moment, kept for the night instead.
        Within the tick: once ``layer_ms`` of the moment is spent, the groups left keep what they saw and
        are written first the next moment (``deferred`` counts them). Returns the layers written."""
        settings = self.settings
        self._fused_spent, self._moment = 0.0, self._moment + 1     # the next moment's making (``fused_ms``)
        done = 0
        bad: Dict[torch.device, torch.Tensor] = {}
        started, budget = time.perf_counter(), float(settings.layer_ms) / 1000.0
        order = self.groups[self._next:] + self.groups[:self._next]
        for turn, group in enumerate(order):
            if budget > 0 and turn and time.perf_counter() - started > budget:
                # The moment's time for writing is spent: the rest keep what they saw, and are written first
                # next moment (their sums then span those moments).
                self._next = (self._next + turn) % max(len(self.groups), 1)
                self.deferred += len(order) - turn
                break
            if not any(group.counted):
                continue
            calls = group.calls_now()
            fired = calls > 0
            calls = calls.clamp_min(1.0).unsqueeze(-1)
            x, y = group.sum_x / calls, group.sum_y / calls
            group.sum_x.zero_()
            group.sum_y.zero_()
            if gate < settings.floor:
                continue
            k, t, valid = self._association(group, fired, x, y, sign)
            if held:
                group.held.add((k, t, valid.float(), torch.full((1,), float(gate), device=k.device)))
                done += len(group.layers)
                continue
            rate = (min(settings.layer_eta * gate, 1.0) * group.rate * group.period * valid.float()).unsqueeze(-1)
            error = t - torch.einsum("lr,lor->lo", torch.einsum("li,lir->lr", k, group.V) * group.S, group.U)
            updated = _rank_one_batched(group.U, group.S, group.V, error * rate, k)
            if updated is None:
                bad[group.device] = bad.get(group.device, 0) + torch.ones((), device=group.device)
                continue
            U, S, V = updated
            S = torch.minimum(S, (settings.layer_bound * group.sigma).unsqueeze(-1))
            group.since_refresh += 1
            if group.since_refresh >= settings.refresh:
                U, S, V = _refactor_batched(U, S, V)
                group.since_refresh = 0
            finite = (torch.isfinite(U).flatten(1).all(1) & torch.isfinite(S).all(1) & torch.isfinite(V).flatten(1).all(1))
            taken = finite & valid
            group.U = torch.where(taken[:, None, None], U, group.U)
            group.S = torch.where(taken[:, None], S, group.S)
            group.V = torch.where(taken[:, None, None], V, group.V)
            group.writes.add_(taken.float())
            (group.good if sign > 0 else group.bad).add_(gate * taken.float())
            bad[group.device] = bad.get(group.device, 0) + (valid & ~finite).float().sum()
            group.live = True
            group._cast = {}
            done += len(group.layers)
        else:
            self._next = 0
        found = sum(int(count) for count in bad.values())        # one read a device a moment
        self.reverted += found
        return done

    def _association(self, group: _Group, fired: torch.Tensor, x: torch.Tensor, y: torch.Tensor, sign: float
                     ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The moment's key (its input less its running mean, the shared direction projected out, unit),
        its taught value (``sign x strength x sigma x`` the unit post-activity less its running mean) and
        which layers have both (they ran, and moved), each row a layer; the running means moved."""
        momentum = float(self.settings.layer_momentum)
        f = fired.float().unsqueeze(-1)
        group.seen.add_(fired.float())
        group.mean_x.copy_(f * (momentum * group.mean_x + (1 - momentum) * x) + (1 - f) * group.mean_x)
        group.mean_y.copy_(f * (momentum * group.mean_y + (1 - momentum) * y) + (1 - f) * group.mean_y)
        correction = (1.0 - momentum ** group.seen).clamp_min(1e-6).unsqueeze(-1)
        mean_x, mean_y = group.mean_x / correction, group.mean_y / correction
        shared = F.normalize(mean_x, dim=-1)
        dx = x - mean_x
        dx = dx - (dx * shared).sum(-1, keepdim=True) * shared
        dy = y - mean_y
        size_x, size_y = dx.norm(dim=-1), dy.norm(dim=-1)
        valid = fired & (size_x > 1e-6 * (1 + mean_x.norm(dim=-1))) & (size_y > 1e-6 * (1 + mean_y.norm(dim=-1)))
        valid = valid & torch.isfinite(size_x) & torch.isfinite(size_y)
        k = torch.nan_to_num(dx / size_x.clamp_min(1e-12).unsqueeze(-1)) * valid.unsqueeze(-1)
        unit_y = torch.nan_to_num(dy / size_y.clamp_min(1e-12).unsqueeze(-1)) * valid.unsqueeze(-1)
        t = float(sign) * float(self.settings.layer_strength) * group.sigma.unsqueeze(-1) * unit_y
        return k, t, valid

    # ------------------------------------------------------------------ the speech guard
    def slow_language(self, factor: float) -> None:
        """The language layers' writing rate times ``factor`` (0: stopped, and their traces no longer read)."""
        for group in self.groups:
            group.rate.mul_(torch.where(group.language, torch.tensor(float(factor), device=group.device),
                                        torch.tensor(1.0, device=group.device)))
            if factor <= 0.0:
                group.reading = [0.0 if layer.language else r for layer, r in zip(group.layers, group.reading)]
                group._cast = {}

    # ------------------------------------------------------------------ the night
    @torch.no_grad()
    def judge(self) -> Dict[str, Dict[str, object]]:
        """Each traced layer on its held-out moments (the module's docstring): ``with``, ``without`` and
        ``chance``, each importance-weighted; the moments; ``expected``, the share of the error a trace of
        its rank takes away on any moment (its rank over its input's width: it must do better by
        ``margin``); whether it is kept and why; its norm, writes and its good and bad writing."""
        verdicts: Dict[str, Dict[str, object]] = {}
        for group in self.groups:
            norms = group.S.norm(dim=-1).tolist()
            writes, good, bad = group.writes.tolist(), group.good.tolist(), group.bad.tolist()
            rows = group.held.stacked(group.device)
            numbers = None
            if rows is not None:
                k, t, valid, gate = rows                         # [n, L, in], [n, L, out], [n, L], [n, 1]
                weight = valid * gate                            # [n, L]
                read = torch.einsum("nlr,lor->nlo", torch.einsum("nli,lir->nlr", k, group.V) * group.S, group.U)
                other = read.roll(1, dims=0) if read.shape[0] > 1 else torch.zeros_like(read)
                total = weight.sum(0).clamp_min(1e-12)
                numbers = {"with": ((t - read).pow(2).sum(-1) * weight).sum(0) / total,
                           "without": (t.pow(2).sum(-1) * weight).sum(0) / total,
                           "chance": ((t - other).pow(2).sum(-1) * weight).sum(0) / total,
                           "moments": (weight > 0).float().sum(0)}
                numbers = {key: value.tolist() for key, value in numbers.items()}
            ranks = (group.S > 0).sum(-1).tolist()
            for i, layer in enumerate(group.layers):
                mine = None if numbers is None else {key: (int(v[i]) if key == "moments" else float(v[i]))
                                                     for key, v in numbers.items()}
                if mine is not None:
                    # A trace learns the layer's own mapping on the subspace it met: on any moment at all it
                    # gives about its rank's share of the input's width. Kept only beyond that.
                    mine["expected"] = float(ranks[i]) / max(group.d_in[i], 1)
                kept, why = self._verdict(writes[i], norms[i], mine)
                verdicts[layer.name] = {"kept": kept, "why": why, "norm": norms[i], "writes": int(writes[i]),
                                        "good": good[i], "bad": bad[i], "language": layer.language,
                                        "errors": mine or {}}
        return verdicts

    def _verdict(self, writes: float, norm: float, numbers: Optional[Dict[str, float]]) -> Tuple[bool, str]:
        """Whether one layer's trace is kept, and why."""
        if writes <= 0 or norm <= 0.0:
            return False, "nothing was written"
        if numbers is None or numbers["moments"] < self.settings.least:
            return False, f"too few held-out moments ({0 if numbers is None else numbers['moments']})"
        if not all(math.isfinite(numbers[k]) for k in ("with", "without", "chance")):
            return False, "its errors were not finite"
        if not numbers["with"] < (1.0 - self.settings.margin - numbers.get("expected", 0.0)) * numbers["without"]:
            return False, "it did not lower the held-out error (beyond what a trace of its rank gives any moment)"
        if not numbers["with"] < numbers["chance"]:
            return False, "it did no better than chance (read from an unrelated moment)"
        return True, "it lowered the held-out error, above chance"

    @torch.no_grad()
    def consolidate(self, names: Sequence[str]) -> Dict[str, Dict[str, object]]:
        """What helped, made permanent: ``W <- W + lambda F`` for each layer in ``names``, turned down
        (``lambda = (1 - turn_down) x min(1, ceiling ||W|| / ||F||)``). Returns, by layer, ``lambda``, the
        weight's growth, the rounding residual, what undoes it (``A``, ``B``: the factors added, ``A B^T``)
        and the weight's fingerprint before and after (a restart adds it again where no checkpoint has it)."""
        settings = self.settings
        done: Dict[str, Dict[str, object]] = {}
        for name in names:
            group, i = self.where[name]
            layer = group.layers[i]
            weight = layer.weight
            change = group.change(i)                                    # [out, in] float32
            size, base = float(change.norm()), float(torch.linalg.vector_norm(weight.detach(), dtype=torch.float32))
            if not math.isfinite(size) or size <= 0.0:
                continue
            scale = (1.0 - float(settings.turn_down)) * min(1.0, float(settings.ceiling) * base / size)
            A = (scale * group.U[i, :group.d_out[i]] * group.S[i]).detach()
            B = group.V[i, :group.d_in[i]].detach()
            if layer.kind == "embedding":                               # a table is [in, out]: F transposed
                A, B = B, A
            delta = (A @ B.T).to(weight.device)
            printed = fingerprint(weight)
            before = weight.detach().float().clone() if weight.dtype != torch.float32 else None
            weight.data.add_(delta.to(weight.dtype))
            residual = 0.0
            if before is not None:
                residual = float((weight.detach().float() - before - delta).norm() / delta.norm().clamp_min(1e-12))
            done[name] = {"lambda": _round(scale), "growth": _round(scale * size / max(base, 1e-12)),
                          "residual": _round(residual), "turned_down": _round(1.0 - scale),
                          "A": A.cpu().clone(), "B": B.cpu().clone(),
                          "fingerprint": fingerprint(weight), "before": printed}
        return done

    @torch.no_grad()
    def undo(self, done: Dict[str, Dict[str, object]]) -> None:
        """Consolidations taken back (the continuity battery or the speech check refused them): each
        layer's added factors subtracted (to within its weight's rounding)."""
        for name, how in done.items():
            if name not in self.where:
                continue
            group, i = self.where[name]
            weight = group.layers[i].weight
            delta = (how["A"].to(weight.device) @ how["B"].to(weight.device).T)
            weight.data.copy_((weight.detach().float() - delta).to(weight.dtype))

    def begin_day(self) -> None:
        """A new day: every trace empty, the speech's baseline measured anew (with no trace)."""
        for group in self.groups:
            group.zero()
            self._periods(group)
        self.reverted, self.stale, self._stale_said = 0, 0, False
        self.at = self.owner.clock()
        if self.guard is not None:
            self.guard.begin(self.owner)

    def summary(self) -> Dict[str, object]:
        """The layers now: how many traced, written, the largest norm, held-out moments, the bytes."""
        written = sum(int((g.writes > 0).sum()) for g in self.groups)
        largest = max((float(g.S.norm(dim=-1).max()) for g in self.groups if len(g.layers)), default=0.0)
        return {"traced": len(self.where), "written": written, "largest_norm": _round(largest),
                "rank": self.plan.rank, "held_out": max((len(g.held.rows) for g in self.groups), default=0),
                "bytes": self.bytes(), "left_out": len(self.plan.left_out)}

    def bytes(self) -> int:
        """What every layer's traces hold now, and the attentions' day weights kept (``_fused_weight``)."""
        kept = sum(made.numel() * made.element_size() for _, made, _ in self._fused.values())
        return sum(group.bytes() for group in self.groups) + kept

    # ------------------------------------------------------------------ beside the checkpoint
    def state(self) -> Dict[str, object]:
        """Every group's traces, means and counts (CPU), by its layers' names, for the sidecar."""
        out = {}
        for group in self.groups:
            key = "|".join(layer.name for layer in group.layers)
            out[key] = {name: getattr(group, name).detach().cpu() for name in
                        ("U", "S", "V", "mean_x", "mean_y", "seen", "writes", "good", "bad", "rate")}
            out[key]["live"] = group.live
            out[key]["reading"] = list(group.reading)
            out[key]["held"] = [tuple(p.cpu() for p in row) for row in group.held.rows]
            out[key]["held_seen"] = group.held.seen
        return out

    def restore(self, state: Dict[str, object]) -> int:
        """Traces kept beside the checkpoint back, for groups of the same layers and shapes; how many."""
        restored = 0
        for group in self.groups:
            kept = state.get("|".join(layer.name for layer in group.layers))
            if not isinstance(kept, dict):
                continue
            if any(tuple(kept[n].shape) != tuple(getattr(group, n).shape) for n in ("U", "S", "V")):
                continue
            for name in ("U", "S", "V", "mean_x", "mean_y", "seen", "writes", "good", "bad", "rate"):
                setattr(group, name, kept[name].to(group.device))
            group.live = bool(kept.get("live"))
            group.reading = list(kept.get("reading") or group.reading)
            group.held.rows = [tuple(row) for row in kept.get("held") or []][:group.held.capacity]
            group.held.seen = max(int(kept.get("held_seen") or 0), len(group.held.rows))
            group._cast = {}
            restored += len(group.layers)
        return restored


def _gru(module: nn.GRUCell, members: Sequence[Tuple[_Group, int, Layer]], args, kwargs,
         output: torch.Tensor) -> Optional[torch.Tensor]:
    """A GRU cell's output with its traces read at its gates: its own equations (PyTorch's ``GRUCell``)
    with ``F_ih x`` added to ``W_ih x + b_ih`` and ``F_hh h`` to ``W_hh h + b_hh``, its weights the
    parameters themselves (a gradient reaches them). None (the call's own output stands) when no trace
    is read, or an input is on another device or of another width."""
    reads = [(group, i, layer) for group, i, layer in members if group.live and group.reading[i]]
    if not reads:
        return None
    x = args[0] if args else kwargs.get("input")
    h = args[1] if len(args) > 1 else kwargs.get("hx")
    if not torch.is_tensor(x):
        return None
    if h is None:
        h = x.new_zeros(*x.shape[:-1], module.hidden_size)
    gi = F.linear(x, module.weight_ih, module.bias_ih)
    gh = F.linear(h, module.weight_hh, module.bias_hh)
    for group, i, layer in reads:
        source = x if layer.attr == "weight_ih" else h
        if source.device != group.device or source.shape[-1] != group.d_in[i]:
            return None
        if layer.attr == "weight_ih":
            gi = gi + group.read(i, x)
        else:
            gh = gh + group.read(i, h)
    i_r, i_z, i_n = gi.chunk(3, -1)
    h_r, h_z, h_n = gh.chunk(3, -1)
    reset = torch.sigmoid(i_r + h_r)
    update = torch.sigmoid(i_z + h_z)
    new = torch.tanh(i_n + reset * h_n)
    return ((1 - update) * new + update * h).to(output.dtype)


def _restore(module: nn.Module) -> None:
    """A fused module's parameters its own again: any call's ``W + F`` taken off it."""
    for attr in ("weight_ih", "weight_hh", "in_proj_weight"):
        module.__dict__.pop(attr, None)


def _input_of(layer: Layer, args, kwargs) -> Optional[torch.Tensor]:
    """What one layer of a fused module read in a call: a GRU cell's input or its hidden state (zeros
    where none was given), an attention's query, key or value."""
    names = ("input", "hx") if layer.kind == "cell" else ("query", "key", "value")
    name = names[layer.arg] if layer.arg < len(names) else ""
    x = args[layer.arg] if len(args) > layer.arg else kwargs.get(name)
    if x is None and layer.kind == "cell" and args and torch.is_tensor(args[0]):
        x = args[0].new_zeros(*args[0].shape[:-1], layer.d_in)
    return x if torch.is_tensor(x) else None


def adopt(model: nn.Module, prefix: str) -> List[str]:
    """Where the living brain ``model`` has its day's layer traces, the layers of the part under
    ``prefix`` attached since are traced at once (``LayerTraces.adopt``); else nothing (the next plan
    finds them). The names traced."""
    layers = _ATTACHED.get(model)
    return layers.adopt(prefix) if layers is not None and layers.hooks else []


#: Entries of a weight its fingerprint's sample reads (evenly strided).
PRINT_SAMPLE = 4096


def fingerprint(weight: torch.Tensor) -> Tuple[float, float, int]:
    """A weight's fingerprint (tells whether a consolidation is in it): the float64 sum of its entries,
    the sum of their squares (a change whose entries sum to nothing still moves it) and a hash of the
    exact bytes of ``PRINT_SAMPLE`` entries strided evenly through it."""
    import hashlib

    flat = weight.detach().reshape(-1)
    wide = flat.to(torch.float64)
    sample = flat[::max(flat.numel() // PRINT_SAMPLE, 1)][:PRINT_SAMPLE].cpu().contiguous()
    digest = hashlib.blake2b(sample.view(torch.uint8).numpy().tobytes(), digest_size=8).digest()
    return float(wide.sum()), float(wide.pow(2).sum()), int.from_bytes(digest, "little")


def same_print(now, kept) -> bool:
    """Whether a weight's fingerprint ``now`` is the one ``kept``: its sums alike (to 1e-9 of their size)
    and its sample's hash the same. A fingerprint an older sidecar kept (its sum alone, a number) is
    compared by the sum alone. False for none."""
    if kept is None:
        return False
    now = tuple(now) if isinstance(now, (tuple, list)) else (now,)
    kept = tuple(kept) if isinstance(kept, (tuple, list)) else (kept,)
    close = lambda a, b: abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(a)), abs(float(b)))  # noqa: E731
    if not now or len(kept) < 1 or not all(math.isfinite(float(x)) for x in now[:2] + kept[:2]):
        return False
    if not all(close(a, b) for a, b in zip(now[:2], kept[:2])):
        return False
    return len(now) < 3 or len(kept) < 3 or int(now[2]) == int(kept[2])


# ---------------------------------------------------------------------- the speech guard
class SpeechGuard:
    """Its inherited speech, measured: the speech's own next-token loss (``language_production.
    language_model``) on ``GUARD_LINES``. ``begin`` takes the day's baseline (no trace read);
    ``check`` compares and slows or stops the language layers' traces past ``guard_bound``."""

    def __init__(self, model: nn.Module, settings, log: Callable[[str], None] = print):
        self.model, self.settings, self.log = model, settings, log
        self.baseline: Optional[float] = None
        self.state = "writing"
        self.history: List[Dict[str, object]] = []
        self.tokens: Optional[torch.Tensor] = None
        self.pad = 0

    def _tokens(self) -> Optional[torch.Tensor]:
        """The guard's lines as one padded batch of the brain's tokens (made once)."""
        if self.tokens is None:
            try:
                from .data.tokenizer import tokenizer_for

                tokenizer = tokenizer_for(self.model.cfg)
                rows = [tokenizer.encode(line) for line in GUARD_LINES]
                self.pad = int(getattr(tokenizer, "pad_id", 0) or 0)
                width = max(int(r.shape[-1]) for r in rows)
                batch = torch.full((len(rows), width), self.pad, dtype=torch.long)
                for i, row in enumerate(rows):
                    batch[i, :row.shape[-1]] = row.reshape(-1)
                self.tokens = batch
            except Exception as error:  # noqa: BLE001 — without a tokenizer the guard cannot measure
                self.log(f"[fast] the speech guard cannot measure ({type(error).__name__}: {error})")
                self.tokens = torch.zeros(0, 0, dtype=torch.long)
        return self.tokens if self.tokens.numel() else None

    @torch.no_grad()
    def loss(self) -> Optional[float]:
        """The speech's mean next-token loss on the guard's lines now, or None where it cannot be had."""
        tokens = self._tokens()
        speech = getattr(self.model, "language_production", None)
        if tokens is None or speech is None or not hasattr(speech, "language_model"):
            return None
        device = next(speech.parameters()).device
        tokens = tokens.to(device)
        try:
            logits = speech.language_model(tokens).float()
        except Exception as error:  # noqa: BLE001 — a guard that cannot run says so, once
            if self.state != "unmeasured":
                self.log(f"[fast] the speech guard cannot measure ({type(error).__name__}: {error})")
            self.state = "unmeasured"
            return None
        target = tokens[:, 1:]
        value = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), target.reshape(-1),
                                ignore_index=self.pad, reduction="mean")
        value = float(value)
        return value if math.isfinite(value) else float("inf")

    def begin(self, owner) -> None:
        """The day's baseline: the speech's loss with no trace read."""
        self.state, self.history = "writing", []
        with owner.held():
            self.baseline = self.loss()

    def check(self, owner, layers: LayerTraces, moment: int) -> Optional[Dict[str, object]]:
        """The speech's loss with the day's traces, against the baseline: past ``guard_bound`` the
        language layers' writing slows to a quarter, past twice that it stops for the day (and their
        traces are no longer read). Returns the row when it acted, else None."""
        if self.baseline is None or self.state == "stopped":
            return None
        with owner.held():
            now = self.loss()
        if now is None:
            return None
        worse = (now - self.baseline) / max(abs(self.baseline), 1e-6)
        self.history = (self.history + [{"moment": moment, "loss": _round(now), "worse": _round(worse)}])[-64:]
        bound = float(self.settings.guard_bound)
        if worse > 2 * bound:
            layers.slow_language(0.0)
            self.state = "stopped"
            words = (f"its speech's held-out loss rose {worse:.1%} (past {2 * bound:.0%}): the language layers' "
                     f"traces stop for the day and are no longer read")
        elif worse > bound and self.state == "writing":
            layers.slow_language(0.25)
            self.state = "slowed"
            words = (f"its speech's held-out loss rose {worse:.1%} (past {bound:.0%}): the language layers' "
                     f"traces write at a quarter of the rate today")
        else:
            return None
        self.log(f"[fast] {words}")
        return {"event": "speech guard", "state": self.state, "baseline": _round(self.baseline), "loss": _round(now),
                "worse": _round(worse), "moment": moment, "why": words}


# ---------------------------------------------------------------------- the batched algebra
def _rank_one_batched(U: torch.Tensor, S: torch.Tensor, V: torch.Tensor, a: torch.Tensor, b: torch.Tensor
                      ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """``U diag(S) V^T + a b^T`` truncated to rank ``r`` for every row of a batch (``U [L, o, r]``,
    ``S [L, r]``, ``V [L, i, r]``, ``a [L, o]``, ``b [L, i]``): Brand's update, its small SVDs batched
    (on the CPU: one copy a group). A row whose core is not finite is left as it was (its result is not
    finite, and the caller keeps the old row). None if the SVD fails."""
    r = S.shape[-1]
    m = torch.einsum("lor,lo->lr", U, a)
    p = a - torch.einsum("lor,lr->lo", U, m)
    rho_a = p.norm(dim=-1)
    P = p / rho_a.clamp_min(1e-10).unsqueeze(-1) * (rho_a > 1e-10).unsqueeze(-1)
    n = torch.einsum("lir,li->lr", V, b)
    q = b - torch.einsum("lir,lr->li", V, n)
    rho_b = q.norm(dim=-1)
    Q = q / rho_b.clamp_min(1e-10).unsqueeze(-1) * (rho_b > 1e-10).unsqueeze(-1)
    K = torch.diag_embed(F.pad(S, (0, 1)))
    K = K + torch.cat([m, rho_a.unsqueeze(-1)], -1).unsqueeze(-1) * torch.cat([n, rho_b.unsqueeze(-1)], -1).unsqueeze(-2)
    finite = torch.isfinite(K).flatten(1).all(1)
    K = torch.where(finite[:, None, None], K, torch.diag_embed(F.pad(S, (0, 1))).nan_to_num())
    try:
        A, sigma, Bt = torch.linalg.svd(K.cpu())
    except RuntimeError:
        return None
    A, sigma, B = A.to(S.device), sigma.to(S.device), Bt.transpose(-1, -2).to(S.device)
    U2 = torch.cat([U, P.unsqueeze(-1)], -1) @ A[..., :r]
    V2 = torch.cat([V, Q.unsqueeze(-1)], -1) @ B[..., :r]
    S2 = sigma[..., :r]
    live = S2 > 1e-12 * S2.max(-1, keepdim=True).values.clamp_min(1e-30)
    nan = torch.full_like(S2, float("nan"))
    S2 = torch.where(finite.unsqueeze(-1), S2 * live, nan)
    return U2 * live.unsqueeze(-2), S2, V2 * live.unsqueeze(-2)


def _refactor_batched(U: torch.Tensor, S: torch.Tensor, V: torch.Tensor
                      ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The same traces re-factored exactly (batched thin QR of each side, a thin SVD of the small core):
    their columns orthonormal again after many updates' rounding. A trace narrower than its rank (a
    source of a few numbers) keeps its rank's columns, the ones past its width zero."""
    r = S.shape[-1]
    Qu, Ru = torch.linalg.qr(U * S.unsqueeze(-2))
    Qv, Rv = torch.linalg.qr(V)
    A, sigma, Bt = torch.linalg.svd((Ru @ Rv.transpose(-1, -2)).cpu(), full_matrices=False)
    A, sigma, B = A.to(S.device), sigma.to(S.device), Bt.transpose(-1, -2).to(S.device)
    live = sigma > 1e-12 * sigma.max(-1, keepdim=True).values.clamp_min(1e-30)
    U2, S2, V2 = (Qu @ A) * live.unsqueeze(-2), sigma * live, (Qv @ B) * live.unsqueeze(-2)
    if S2.shape[-1] < r:
        pad = r - S2.shape[-1]
        U2, S2, V2 = F.pad(U2, (0, pad)), F.pad(S2, (0, pad)), F.pad(V2, (0, pad))
    return U2, S2, V2


def _round(value, digits: int = 6):
    """``value`` to ``digits`` significant digits, for a row."""
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value == 0:
        return value
    return float(f"{value:.{digits}g}")


# ---------------------------------------------------------------------- what it costs, counted and measured
def shapes_of(cfg) -> Tuple[List[Layer], Dict[str, str]]:
    """The layers the brain ``cfg`` describes would trace, counted on the meta device (no weight is
    made): ``eligible``'s answer for it."""
    from . import hardware
    from .brain import Brain

    with hardware.sized(cfg) as (sized, _), torch.device("meta"), torch.random.fork_rng(devices=[]):
        brain = Brain(sized)
    layers, left = eligible(brain)
    return [Layer(x.name, x.d_in, x.d_out, x.language, kind=x.kind) for x in layers], left


def measure_layers(layers: Sequence[Layer], rank: int, moments: int = 16, tokens: int = 1, seed: int = 0,
                   device: str = "cpu") -> Dict[str, float]:
    """A moment's cost of every layer's traces of these shapes on ``device``, measured without the
    brain: the layers in their groups (``bucket``) as stand-in traces, ``moments`` writes at full
    importance, and one read of ``tokens`` rows per layer. Returns the seconds of a moment's write and of
    its reads (median), the groups, the reads' floating-point operations (``read_flops``) and their share
    of the layers' own (``read_share``), and a write's (``write_flops``)."""
    generator = torch.Generator().manual_seed(seed)
    by_shape: Dict[Tuple[int, int], int] = {}
    for layer in layers:
        size = (bucket(layer.d_in), bucket(layer.d_out))
        by_shape[size] = by_shape.get(size, 0) + 1
    stacks = []
    for (d_in, d_out), count in by_shape.items():
        r = max(min(rank, d_in, d_out), 1)
        stacks.append([torch.zeros(count, d_out, r, device=device), torch.zeros(count, r, device=device),
                       torch.zeros(count, d_in, r, device=device), d_in, d_out])
    writes, reads = [], []
    for _ in range(int(moments)):
        started = time.perf_counter()
        for stack in stacks:
            U, S, V, d_in, d_out = stack
            k = F.normalize(torch.randn(U.shape[0], d_in, generator=generator).to(device), dim=-1)
            t = torch.randn(U.shape[0], d_out, generator=generator).to(device)
            error = t - torch.einsum("lr,lor->lo", torch.einsum("li,lir->lr", k, V) * S, U)
            updated = _rank_one_batched(U, S, V, 0.5 * error, k)
            if updated is not None:
                stack[0], stack[1], stack[2] = updated
        writes.append(time.perf_counter() - started)
        started = time.perf_counter()
        for U, S, V, d_in, _ in stacks:
            x = torch.randn(int(tokens), d_in, generator=generator).to(device)
            for i in range(U.shape[0]):
                ((x @ V[i]) * S[i]) @ U[i].T
        reads.append(time.perf_counter() - started)
    writes, reads = sorted(writes[1:] or writes), sorted(reads[1:] or reads)
    own = sum(2.0 * x.d_in * x.d_out for x in layers)
    added = sum(2.0 * max(min(rank, x.d_in, x.d_out), 1) * (x.d_in + x.d_out) for x in layers)
    return {"write_s": writes[len(writes) // 2], "read_s": reads[len(reads) // 2], "groups": len(stacks),
            "read_share": added / own if own else 0.0, "read_flops": added * int(tokens), "write_flops": 12.0 * sum(
                max(min(rank, bucket(x.d_in), bucket(x.d_out)), 1) * (bucket(x.d_in) + bucket(x.d_out))
                for x in layers)}
