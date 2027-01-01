"""Fast connections by day, kept by sleep: synaptic plasticity between the brain's regions.

The owner's requirement: connections must form between its neurons at once, by day, not only
when it trains at night; what stays is decided when it sleeps. By day the night's weights (the
*slow* weights) are never written. Beside them, on the brain's main pathways, each moment
writes a **fast weight**: a trace of what happened together, added to the slow weights' effect
while it lasts, so a connection made at ten in the morning changes what it thinks, says and does
at five past ten. At night each trace is judged on moments of the day it never learned from:
what helped is **consolidated** into the slow weights (the connectome's pathways, so the night
then trains it with everything else), and what did not is **let go**.

**Where** (``PATHWAYS``). A trace is a fast, delayed connection from one region's activity a
moment ago to another region's input now: exactly the connectome's frame (``regions/connectome.py``:
its sources and targets, ``Wiring``), so a trace is a connectome pathway that forms in a moment
and decays in hours. The main pathways, those the brain has: what it holds in memory into the
self's tokens the self cortex reads (``memory->self``); how it feels, and the words it read, and
(with a body) where it is, and (with sight) what it sees, bound into what the hippocampus takes in
(``self->hippocampus``, ``reading->hippocampus``, ``scene->hippocampus``, ``vision->hippocampus``:
the hippocampus's binding); the workspace back to the thalamic relay it attends through
(``workspace->thalamus``); how it feels into what it says and how it acts (``self->production``,
``self->motor``); the words it heard into choosing (``reading->basal_ganglia``). All are pairs the
anatomy does not already wire (connectome candidates), so every trace can become a pathway.
**Tentative pathways** open by day on any other candidate pair whose co-activity crosses the
connectome's threshold (``Evidence``: the sketched co-variation of a source a moment ago with a
target's input now, several times above its lagged chance), gated smaller, and active at once;
the night judges them as it judges the others.

**The rule** is the delta rule on fast weights (Widrow-Hoff; "fast weights", Ba et al. 2016; the
fast-weight programmers of Schmidhuber 1992 and Schlag et al. 2021), modulated by how much the
moment mattered (a third factor, as dopamine and noradrenaline gate plasticity; Frémaux & Gerstner
2016). The key is the source's activity a moment ago as a pathway reads it (its layer norm,
``Pathway.norm`` at birth), scaled to unit length, with the direction every moment shares
projected out (so it tells moments apart); the value is the target's input now, less its running
mean. Each moment: ``F <- lambda F + eta m (v - F k) k^T / |k|^2``, then the read ``g F k`` is added
to the target's input the next time the source is active. ``lambda`` decays it with a half-life of
hours of wall time (``half_life``: short-term potentiation, minutes to hours, decays unless
consolidated); ``eta`` is how fast one moment writes (at 0.5 a single moment writes half the
association: an instant connection); ``m`` is the moment's salience as affect weighs it, in
[0.5, 2] (``salience_weight``), and each trace's **tag** is the salience-weighted writing it took
(synaptic tagging, Frey & Morris 1997: activity tags a synapse, and whether the tag is captured
is decided later). Differentiable plasticity (Miconi et al. 2018) learns per-connection plasticity
by gradient; this does not yet (its gate and rate are fixed): the night training a rate is future
work.

**Born over-connected, plastic by age** (with the life's age, ``age``). At birth every other
candidate pathway opens at once, weakly (``born_gate``), so early signals spread widely, as an infant
brain's exuberant connections do; the nights judge them by the same test, what helped becomes a
pathway, and of the rest as many as its age allows stay open (``born_share``: all at birth, none from
``born_until`` years), the others pruned (``_prune_born``); on a small machine a prioritised subset
opens, said in the log (``born_plan``). Their writes are batched by shape (``_write_many``) within
``born_ms`` of a moment. Every trace writes at its target's plasticity at the life's age (``plastic``:
``brain/sensitive_periods.py``), and its own spontaneous waves write at the waves' gate
(``spontaneous``, ``brain/spontaneous.py``).

**Small** (any PC). A trace is low rank (``rank``, 8): ``F = U diag(S) V^T``, kept by an
incremental truncated SVD (Brand 2006) after each rank-one write: two thin projections and a
(rank+1)-square SVD, O((d_s + d_t) rank^2). Its norm is **bounded**: no singular value above
``bound`` times the target input's typical variation, so the read ``g F k`` is at most ``g`` times
that. Its state is plain tensors beside the brain, never parameters or registered buffers: the
brain's state dict, its optimizer and every checkpoint are as they were. ``cost()`` gives its bytes
and the time a moment took; ``docs/brain-anatomy.md`` has the figures.

**Safe**: a write whose key, value or result is not finite is not taken (``reverted``); a read
that is not finite is not added; ``BROKEN`` of them in a day stop the day's writing (``broken``),
the traces still decaying and judged. The slow weights are never touched by day (a test holds every
parameter to the bit). A research session that asked not to be learned from freezes it
(``freeze``), as it freezes day learning.

**The night** (``night``). One moment in ``held_every``, at random, is held out (never written; a
reservoir keeps ``held`` of them from across the whole day). Each trace, decayed to the night's hour, is
scored on its held-out moments **with it and without it**: the error of the target's input against
what the trace reads from the source a moment before (``with``), against nothing added
(``without``: the input's own variation), and against the trace read from an unrelated held-out
moment (``chance``). It is **kept** when it lowered the error by at least ``margin`` of it and beat
chance, on at least ``least`` moments: an association that held across the day, not a coincidence.
A kept trace is **consolidated**: where the connectome has no pathway for the pair, a pathway forms
whose weights reproduce it exactly (``down = V^T P / sqrt(d_s)``, ``up = g U diag(S)``; its norm is
the trace's: the slow weights then do what the trace did, without it); where one formed earlier, its
output weights are fitted to add the trace's effect on the day's held-out moments (ridge least
squares: distilled on a replay of the day, its residual reported). A trace that did not help is
**let go** (downscaled to nothing: the synaptic homeostasis hypothesis, Tononi & Cirelli 2003, 2014,
has sleep renormalise what the day potentiated, keeping what is strong and useful). The decision,
with every number, goes into the night's summary and the research record (``live_in_world.py``),
and the continuity-of-self battery judges the consolidation as it judges a growth step (undone past
its thresholds). Then a new day begins with no traces.
"""

from __future__ import annotations

import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

#: The owner's choices (``--fast-connections``).
MODES = ("on", "off")
#: The owner's choice of which layers carry traces (``--fast-layers``).
SCOPES = ("all", "parts", "none")
#: The main pathways ``(source, target)``: what the brain's connectome has as candidates of them.
PATHWAYS: Tuple[Tuple[str, str], ...] = (
    ("memory", "self"),             # what it holds in mind, into the self's tokens (the self cortex)
    ("self", "hippocampus"),        # how it feels, bound into memory
    ("reading", "hippocampus"),     # the words, bound into memory: the hippocampus's binding
    ("scene", "hippocampus"),       # a body: where it is and what is around it, bound into memory
    ("vision", "hippocampus"),      # sight: what it sees, bound into memory
    ("workspace", "thalamus"),      # the workspace back to the relay it attends through
    ("self", "production"),         # how it feels, into what it says
    ("reading", "basal_ganglia"),   # the words it heard, into choosing
    ("self", "motor"),              # a body: how it feels, into how it acts
)
#: Sources the day's evidence for tentative pathways reads (the cerebellum's prediction would cost a
#: forward pass of its predictor every moment: left out).
EVIDENCE_SOURCES = ("vision", "hearing", "reading", "workspace", "memory", "narrative", "self",
                    "choice", "drives", "scene", "body")
#: Writes in a day that were not finite before the day's writing stops.
BROKEN = 3
#: What the sidecar beside the checkpoint is called: ``<checkpoint>.fast.pt``; its format.
SUFFIX, VERSION = ".fast.pt", 2


@dataclass
class FastSettings:
    """How its fast connections learn and are judged. ``rank``: each trace's rank; ``eta``: how much
    of an association one moment writes; ``half_life``: seconds for a trace to halve unused (wall
    time); ``gate``: how much of what a main trace reads is added (``tentative_gate`` for a tentative
    one); ``bound``: the largest singular value, in units of the target input's typical variation;
    ``held_every``: one moment in this many is held out (at random); ``held``: held-out moments kept;
    ``least``: held-out moments a trace needs to be judged; ``margin``: the share of the error it must
    take away to be kept; ``tentative``: tentative pathways that may open in a day; ``threshold``,
    ``min_evidence``, ``lag``: the evidence a tentative one needs (signal over its lagged chance, the
    connectome's threshold), the moments it must have seen, and the lag of its chance; ``sketch``: the
    width of the evidence's random sketches; ``ridge``: the distillation's regularisation; ``refresh``:
    writes between re-orthonormalisations.

    **Born over-connected** (with the life's age, ``FastConnections(age=...)``): ``born_gate``, the small
    gate every candidate pathway opens with at birth; ``born_until``, the age (years) by which none stay
    open on that account (``born_share``); ``born_held``, each one's held-out moments; ``born_share``, the
    share of the layers' budget their traces may hold (a prioritised subset past it, ``BORN_TARGETS``);
    ``born_ms``, the most of a moment their writing takes (0: no limit; the shapes past it written first
    the next moment).
    ``wave_gate``: how much a moment of its own spontaneous activity writes (``spontaneous``).

    Tentative pathways **close by day** when they stop mattering: their evidence fell below
    ``close_below`` of the threshold, or their trace faded below ``fade`` of its largest norm, after
    ``min_open`` moments open. Importance (``brain/plasticity_layers.importance``): a moment whose gate is
    below ``floor`` writes nothing; ``deadzone``: the reward error's size under which its sign is not
    read. Every layer (``brain/plasticity_layers.py``): ``layers``, the scope (``all``, ``parts``: no
    language layer, ``none``); ``layer_rank``, ``layer_held``: each layer trace's rank and held-out
    moments (lowered to fit ``budget`` bytes; 0: a share of this machine's memory); ``layer_eta``: its
    rate; ``layer_strength``: what an important moment teaches along its key, in units of the layer's
    typical gain; ``layer_bound``: its largest singular value, in those units; ``layer_momentum``: its
    running means'. The night: ``turn_down``, the share every consolidation is turned down by;
    ``ceiling``, the most a weight may grow in a night (of its norm). The speech guard: ``guard_bound``
    (the share its held-out loss may rise before the language layers slow; twice it, they stop) and
    ``guard_every`` (moments between its measurements). ``layer_ms``: the most of a moment the layers'
    writing takes (0: no limit); the groups past it are written first the next moment. ``fused_ms``: the
    most of a moment making the attentions' day weights (``W + F``) takes (0: no limit); past it, one made
    the moment before is read (``LayerTraces._fused_weight``)."""

    rank: int = 8
    eta: float = 0.5
    half_life: float = 3 * 3600.0
    gate: float = 0.25
    tentative_gate: float = 0.1
    bound: float = 1.0
    held_every: int = 8
    held: int = 128
    least: int = 16
    margin: float = 0.02
    tentative: int = 8
    threshold: float = 3.0
    min_evidence: int = 200
    lag: int = 64
    sketch: int = 32
    ridge: float = 1e-3
    refresh: int = 64
    close_below: float = 0.5
    fade: float = 0.05
    min_open: int = 64
    floor: float = 0.05
    deadzone: float = 0.1
    layers: str = "all"
    layer_rank: int = 8
    layer_held: int = 32
    layer_eta: float = 0.5
    layer_strength: float = 0.1
    layer_bound: float = 0.25
    layer_momentum: float = 0.99
    budget: float = 0.0
    turn_down: float = 0.1
    ceiling: float = 0.05
    guard_bound: float = 0.05
    guard_every: int = 300
    layer_ms: float = 25.0
    fused_ms: float = 10.0
    born_gate: float = 0.05
    born_until: float = 12.0
    born_held: int = 32
    born_share: float = 0.25
    born_ms: float = 10.0
    wave_gate: float = 0.5


#: The targets a pathway open at birth is given room for first when the budget holds only some (the
#: main pathways' targets, binding into memory first), then the rest; within one, the evidence's
#: source order, the narrowest first.
BORN_TARGETS = ("hippocampus", "self", "production", "thalamus", "basal_ganglia", "motor", "senses",
                "cerebellum", "hypothalamus")


def born_share(age: float, until: float) -> float:
    """The share of the candidate pathways open at ``age`` years in a brain born over-connected: all of
    them at birth, falling linearly to none at ``until`` years (the exuberant connections of infancy
    pruned through childhood: Huttenlocher 1979; Innocenti & Price 2005)."""
    if until <= 0:
        return 0.0
    return min(max(1.0 - float(age) / float(until), 0.0), 1.0)


def sidecar(checkpoint) -> Path:
    """Where a life's fast connections are kept beside its checkpoint (``<checkpoint>.fast.pt``)."""
    checkpoint = Path(checkpoint)
    return checkpoint.with_name(checkpoint.name + SUFFIX)


def key_of(activity: torch.Tensor) -> torch.Tensor:
    """A source's activity ``[..., d]`` as a pathway reads it at birth (its layer norm with unit gain
    and no shift, ``connectome.Pathway.norm``), scaled to unit length: ``LN(a) / sqrt(d)``."""
    width = activity.shape[-1]
    return F.layer_norm(activity.float(), (width,), eps=1e-5) / math.sqrt(width)


def _summary(x: torch.Tensor) -> torch.Tensor:
    """A target's input as one vector a row: a token set's mean (a pathway adds the same to each)."""
    return x.float().mean(dim=1) if x.dim() == 3 else x.float()


def _finite(*tensors: torch.Tensor) -> bool:
    return all(bool(torch.isfinite(t).all()) for t in tensors)


class _Reservoir:
    """Up to ``capacity`` rows drawn evenly from a whole day (reservoir sampling), kept in bf16 on the
    CPU: the held-out moments, never written into a trace."""

    def __init__(self, capacity: int, seed: int = 0):
        self.capacity, self.rows, self.seen = max(int(capacity), 0), [], 0
        self.rng = random.Random(seed)

    def add(self, row: Tuple[torch.Tensor, ...]) -> None:
        """Offer one row."""
        self.seen += 1
        row = tuple(t.detach().to("cpu", torch.bfloat16) for t in row)
        if len(self.rows) < self.capacity:
            self.rows.append(row)
            return
        index = self.rng.randrange(self.seen)
        if index < self.capacity:
            self.rows[index] = row

    def stacked(self, device) -> Optional[Tuple[torch.Tensor, ...]]:
        """The rows as float32 tensors on ``device``, one per part; None with none."""
        if not self.rows:
            return None
        return tuple(torch.stack(part).to(device, torch.float32) for part in zip(*self.rows))


@dataclass
class Trace:
    """One fast connection ``source -> target``: ``F = U diag(S) V^T`` (``rank`` columns, each either
    orthonormal or zero with its singular value zero), its gate, the held-out moments, and its counts:
    writes, the salience-weighted writing (``tag``), writes not taken (``reverted``), the time it was
    last decayed to (``at``) and, for a tentative one, when it opened and on what evidence; the importance
    of its writing under a better-than-expected moment (``good``) and a worse one (``bad``) apart; its
    largest norm (``peak``) and the moment it opened (``born``); how plastic its target is at the life's
    age (``plastic``, ``brain/sensitive_periods.py``: its rate's factor) and whether it is one of the
    pathways the brain was born with open (``exuberant``)."""

    name: str
    source: str
    target: str
    U: torch.Tensor
    S: torch.Tensor
    V: torch.Tensor
    gate: float
    tentative: bool = False
    held: Optional[_Reservoir] = None
    writes: int = 0
    tag: float = 0.0
    reverted: int = 0
    at: float = 0.0
    opened: float = 0.0
    evidence: float = 0.0
    since_refresh: int = 0
    good: float = 0.0
    bad: float = 0.0
    peak: float = 0.0
    born: int = 0
    plastic: float = 1.0
    exuberant: bool = False

    def norm(self) -> float:
        """Its Frobenius norm (its singular values')."""
        return float(self.S.norm())

    def read(self, key: torch.Tensor) -> torch.Tensor:
        """``F k`` for keys ``[B, d_s]``: ``[B, d_t]``."""
        return ((key @ self.V) * self.S) @ self.U.T

    def bytes(self) -> int:
        """What it holds: its factors in float32 and its held-out moments in bf16."""
        rows = len(self.held.rows) if self.held is not None else 0
        return 4 * (self.U.numel() + self.S.numel() + self.V.numel()) + 2 * rows * (self.U.shape[0] + self.V.shape[0])


class Evidence:
    """The day's co-activity evidence for tentative pathways, over every connectome candidate the brain
    has: the running co-variation of each source's key a moment ago with each target's input now, in
    small random sketches (the connectome's own method, its gradient replaced by the target's input:
    Hebbian evidence), and the same against the source ``lag`` moments earlier (chance: the same
    scales, no relation now). A candidate's score is the ratio, about 1 for unrelated pairs."""

    def __init__(self, sources: Dict[str, int], targets: Dict[str, int], candidates: Sequence[str],
                 sketch: int = 32, lag: int = 64, momentum: float = 0.995, seed: int = 7):
        from .regions.connectome import unkey

        generator = torch.Generator().manual_seed(seed)
        self.sources = {s: d for s, d in sources.items() if s in EVIDENCE_SOURCES}
        self.targets = dict(targets)
        self.candidates = [c for c in candidates if unkey(c)[0] in self.sources and unkey(c)[1] in self.targets]
        self.sketch, self.lag, self.momentum = int(sketch), int(lag), float(momentum)
        self.R = {f"s_{k}": (torch.randint(0, 2, (d, sketch), generator=generator).float() * 2 - 1) / math.sqrt(sketch)
                  for k, d in self.sources.items()}
        self.R.update({f"t_{k}": (torch.randint(0, 2, (d, sketch), generator=generator).float() * 2 - 1)
                       / math.sqrt(sketch) for k, d in self.targets.items()})
        n = len(self.candidates)
        self.cross = torch.zeros(n, sketch, sketch)
        self.null = torch.zeros(n, sketch, sketch)
        self.seen = torch.zeros(n)
        self.mean = {k: torch.zeros(sketch) for k in list(self.sources) + list(self.targets)}
        self.ring: Dict[str, List[torch.Tensor]] = {s: [] for s in self.sources}
        self._pairs = [(i, *unkey(c)) for i, c in enumerate(self.candidates)]   # (index, source, target)

    def to(self, device) -> "Evidence":
        """Its tensors on ``device``."""
        self.R = {k: v.to(device) for k, v in self.R.items()}
        self.cross, self.null, self.seen = self.cross.to(device), self.null.to(device), self.seen.to(device)
        self.mean = {k: v.to(device) for k, v in self.mean.items()}
        return self

    def _centred(self, name: str, value: torch.Tensor) -> torch.Tensor:
        m = self.momentum
        self.mean[name] = m * self.mean[name] + (1 - m) * value
        return value - self.mean[name]

    @torch.no_grad()
    def observe(self, keys: Dict[str, torch.Tensor], values: Dict[str, torch.Tensor]) -> None:
        """One moment: the sources' keys a moment ago and the targets' inputs now (one row each).
        Every candidate is updated at once (one batched outer product, as the connectome's)."""
        sketched_s = {s: self._centred(s, keys[s].reshape(-1) @ self.R[f"s_{s}"])
                      for s in self.sources if s in keys and keys[s].shape[-1] == self.sources[s]}
        sketched_t = {}
        for t in self.targets:
            if t in values and values[t].shape[-1] == self.targets[t]:
                v = self._centred(t, values[t].reshape(-1) @ self.R[f"t_{t}"])
                sketched_t[t] = v / v.norm().clamp_min(1e-6)
        if not sketched_s or not sketched_t:
            return
        s_names, t_names = list(sketched_s), list(sketched_t)
        s_at, t_at = {s: i for i, s in enumerate(s_names)}, {t: i for i, t in enumerate(t_names)}
        chosen = [(i, t_at[t], s_at[s]) for i, s, t in self._pairs if s in s_at and t in t_at]
        if chosen:
            index, t_pick, s_pick = (torch.tensor(c, device=self.cross.device) for c in zip(*chosen))
            g = torch.stack([sketched_t[t] for t in t_names])
            a = torch.stack([sketched_s[s] for s in s_names])
            m = self.momentum
            self.cross[index] = m * self.cross[index] + (1 - m) * torch.einsum("ci,cj->cij", g[t_pick], a[s_pick])
            lagged = [s for s in s_names if len(self.ring[s]) >= self.lag]
            if lagged:
                old = {s: self.ring[s][0] for s in lagged}
                late = [(i, t, s) for (i, t, s) in chosen if s_names[s] in old]
                if late:
                    index, t_pick, s_pick = (torch.tensor(c, device=self.cross.device) for c in zip(*late))
                    before = torch.stack([old[s_names[int(s)]] for s in s_pick.tolist()])
                    self.null[index] = m * self.null[index] + (1 - m) * torch.einsum("ci,cj->cij", g[t_pick], before)
                    self.seen[index] += 1
        for s, value in sketched_s.items():
            ring = self.ring[s]
            ring.append(value)
            if len(ring) > self.lag:
                ring.pop(0)

    def scores(self, least: int) -> Dict[str, float]:
        """Each candidate seen ``least`` times: its co-variation over its chance."""
        signal = self.cross.flatten(1).norm(dim=1).tolist()
        noise = self.null.flatten(1).norm(dim=1).tolist()
        seen = self.seen.tolist()
        return {c: signal[i] / noise[i] for i, c in enumerate(self.candidates)
                if seen[i] >= least and noise[i] > 0}


class FastConnections:
    """The fast connections of one living brain (``model``: a ``Brain`` with a connectome). The living
    session passes it to each moment (``InteractionSession.fast``); ``Wiring`` adds what it reads to the
    targets' inputs (``afferent``) and gives it the moment (``moment``). ``night()`` judges and
    consolidates; ``save``/``restore`` keep a day's traces beside the checkpoint across a restart.

    ``clock``: wall time (``time.time`` by default; the decay's). ``record``: called with each ``fast``
    row's fields; ``log``: its lines. ``age``: the life's developmental age in years, when it has one
    (``sensitive_periods.age_years``): given, every trace writes at its part's plasticity at that age
    (``brain/sensitive_periods.py``, ``cfg.sensitive_periods``), and a young brain is **born
    over-connected**: every candidate pathway open at once at a small gate (``born_gate``), the nights
    pruning those that never come to matter, more of them staying open in infancy (``born_share``)."""

    def __init__(self, model, settings: Optional[FastSettings] = None,
                 pathways: Iterable[Tuple[str, str]] = PATHWAYS,
                 clock: Callable[[], float] = time.time, log: Callable[[str], None] = print,
                 record: Optional[Callable[[Dict[str, object]], None]] = None, seed: int = 0,
                 age: Optional[Callable[[], float]] = None):
        from .regions.connectome import key
        from .sensitive_periods import Periods

        connectome = getattr(model, "connectome", None)
        if connectome is None:
            raise ValueError("fast connections form on the connectome's frame: this brain has none "
                             "(cfg.connectome off)")
        self.model, self.connectome = model, connectome
        self.settings = settings or FastSettings()
        self.clock, self.log, self.record = clock, log, record
        self.seed = seed
        self.main = [key(s, t) for s, t in pathways if key(s, t) in connectome._candidate_index]
        self.traces: Dict[str, Trace] = {}
        self.reasons: Dict[str, str] = {}
        self.broken = ""
        self.moments = 0
        self.reverted = 0
        self.times: List[float] = []
        self._paused = 0
        self.evidence: Optional[Evidence] = None
        self.means: Dict[str, torch.Tensor] = {}        # running mean of each key and target input
        self.seen: Dict[str, int] = {}
        self.scales: Dict[str, float] = {}               # running mean of |v|^2 for each target
        self.events: List[Dict[str, object]] = []        # tentative pathways opened today
        #: Pathways a night formed from a trace that no checkpoint has saved yet (a night that saved
        #: nothing): their weights, kept beside the checkpoint so a restart forms them again.
        self.unsaved: Dict[str, Dict[str, torch.Tensor]] = {}
        #: Layer consolidations no checkpoint has saved yet, by layer, one step a night in the order
        #: they were made: the factors added and the weight's fingerprint before and after, so a restart
        #: adds them again from where the weight is.
        self.unsaved_layers: Dict[str, List[Dict[str, object]]] = {}
        #: Distillations into a pathway a checkpoint holds that no checkpoint has saved yet, by pathway,
        #: one step a night: the change added to its output weights and their fingerprint before and after.
        self.unsaved_distilled: Dict[str, List[Dict[str, object]]] = {}
        self.silent = False                                # the night: traces not read (it decides)
        self._pending: Optional[Dict[str, object]] = None  # a moment's keys and values, written at its end
        self.importance: Dict[str, float] = {}             # the last moment's, as the neuromodulators gave it
        self.reward: Dict[str, float] = {}                 # the reward error's running mean and spread
        self.closed: List[Dict[str, object]] = []          # tentative pathways closed today
        self.age = age
        self.periods = Periods(getattr(model, "cfg", None)) if age is not None else None
        #: The pathways it was born with open and still has open (None: not decided yet; ``born_plan``).
        self.exuberant: Optional[List[str]] = None
        self._forced: Optional[float] = None               # a moment of its own activity (``spontaneous``)
        self._born_next, self.born_deferred = 0, 0          # the born pathways' round (``born_ms``)
        self.layers = None
        self.begin_day()
        # >>> every layer (brain/plasticity_layers.py): a trace on every weight matrix it can have
        if self.settings.layers != "none" and isinstance(model, torch.nn.Module):
            from .plasticity_layers import LayerTraces

            self.layers = LayerTraces(model, self, budget=float(self.settings.budget), log=log, seed=seed)
            self.layers.begin_day()
        # <<< every layer

    # ------------------------------------------------------------------ what it is
    @property
    def device(self) -> torch.device:
        """Where the brain's weights are: its traces live there too."""
        weight = next(iter(self.model.parameters()), None)
        return weight.device if weight is not None else torch.device("cpu")

    @property
    def active(self) -> bool:
        """Whether it reads or writes at all (it has traces or will write some)."""
        return bool(self.traces) or self.learning or (self.layers is not None and self.layers.live)

    @property
    def learning(self) -> bool:
        """Whether it writes now: not frozen, not paused, not broken."""
        return not self.reasons and not self._paused and not self.broken

    @property
    def capturing(self) -> bool:
        """Whether its layers' hooks note what they see (while it learns, outside the night)."""
        return not self.silent and not self.reasons and not self._paused and not self.broken

    @property
    def sources_read(self) -> set:
        """The sources a moment must hand on for the next: those of its traces and of the evidence."""
        from .regions.connectome import unkey

        wanted = {unkey(name)[0] for name in self.traces}
        if self.learning:
            wanted |= {unkey(name)[0] for name in self.main}
            if self.evidence is not None:
                wanted |= set(self.evidence.sources)
        return wanted & set(self.connectome.sources)

    @property
    def targets_read(self) -> set:
        """The targets whose inputs it reads or adds to now."""
        from .regions.connectome import unkey

        wanted = {unkey(name)[1] for name in self.traces}
        if self.learning:
            wanted |= {unkey(name)[1] for name in self.main}
            if self.evidence is not None:
                wanted |= set(self.evidence.targets)
        return wanted

    def freeze(self, reason: str, words: str = "") -> None:
        """No writing while ``reason`` holds (a research session, the night); its traces still act."""
        self.reasons.setdefault(reason, words or reason)

    def thaw(self, reason: str) -> None:
        """Let go of one reason it was frozen for."""
        self.reasons.pop(reason, None)

    class _Held:
        """``held()``'s context: no moment writes while any is open."""

        def __init__(self, owner):
            self.owner = owner

        def __enter__(self):
            self.owner._paused += 1

        def __exit__(self, *exc):
            self.owner._paused -= 1

    def held(self) -> "_Held":
        """While inside, moments write nothing (a measurement on the living session)."""
        return FastConnections._Held(self)

    def years(self) -> Optional[float]:
        """The life's developmental age in years now (None without one)."""
        if self.age is None:
            return None
        try:
            return max(float(self.age()), 0.0)
        except Exception:  # noqa: BLE001 — an age that cannot be read is no age
            return None

    def plastic(self, target: str) -> float:
        """How plastic a pathway into ``target`` is at the life's age (1 without an age)."""
        age = self.years()
        return 1.0 if age is None or self.periods is None else self.periods.target(target, age)

    def born_plan(self) -> Optional[List[str]]:
        """The candidate pathways a brain born over-connected opens at its age (``born_share`` of them:
        all at birth), within the budget (``born_share`` of the layers' budget): every candidate that is no
        main pathway and no formed one, the main pathways' targets first (``BORN_TARGETS``), the
        narrowest first; what is left closed is said in the log, with why. None without an age."""
        from .plasticity_layers import _mib, default_budget
        from .regions.connectome import unkey

        age = self.years()
        if age is None:
            return None
        settings = self.settings
        pool = [c for c in self.connectome.candidates if c not in self.main and c not in self.connectome.pathways]
        share = born_share(age, settings.born_until)
        wanted = int(round(share * len(pool)))
        if wanted <= 0:
            return []
        order = {t: i for i, t in enumerate(BORN_TARGETS)}
        sources = {s: i for i, s in enumerate(EVIDENCE_SOURCES)}

        def cost(name: str) -> int:
            source, target = unkey(name)
            width = self.connectome.sources[source] + self.connectome.targets[target]
            return 4 * settings.rank * (width + 1) + 2 * settings.born_held * width

        ranked = sorted(pool, key=lambda c: (order.get(unkey(c)[1], len(order)),
                                             sources.get(unkey(c)[0], len(sources)), cost(c), c))
        budget = float(settings.born_share) * (float(settings.budget) or default_budget())
        chosen, used = [], 0
        for name in ranked[:wanted]:
            if used + cost(name) > budget:
                break
            chosen.append(name)
            used += cost(name)
        line = (f"[fast] born over-connected: {len(chosen)} of {len(pool)} candidate pathways open weakly "
                f"(gate {settings.born_gate:g}, {_mib(used)}) at {age:.2f} years")
        if wanted < len(pool):
            line += f"; {len(pool) - wanted} closed by its age ({share:.0%} stay open at this age)"
        if len(chosen) < wanted:
            line += (f"; {wanted - len(chosen)} left closed: the budget of {_mib(budget)} holds no more "
                     f"(the main pathways' targets first, the narrowest first)")
        self.log(line)
        return chosen

    def _open_born(self) -> None:
        """Each pathway it was born with open and still has, opened for the day (empty, at the small
        gate); decided first where it was not yet (``born_plan``)."""
        if self.exuberant is None:
            self.exuberant = self.born_plan()
        for name in self.exuberant or ():
            if name in self.traces or name in self.connectome.pathways or name not in self.connectome._candidate_index:
                continue
            self.traces[name] = self._new(name, tentative=True, exuberant=True)

    class _Spontaneous:
        """``spontaneous()``'s context: the moments inside write at the waves' gate."""

        def __init__(self, owner, gate: float):
            self.owner, self.gate = owner, gate

        def __enter__(self):
            self.owner._forced = self.gate

        def __exit__(self, *exc):
            self.owner._forced = None

    def spontaneous(self, gate: Optional[float] = None) -> "_Spontaneous":
        """While inside, each moment is its own spontaneous activity (``brain/spontaneous.py``): written
        at ``gate`` (``wave_gate``), never held out, whatever its neuromodulators say (the waves before
        the senses mean anything shape wiring by co-activity alone)."""
        return FastConnections._Spontaneous(self, float(self.settings.wave_gate if gate is None else gate))

    def begin_day(self) -> None:
        """A new day: no traces, the main pathways' empty, every layer's empty, the day's evidence anew;
        the pathways it was born with open, open again (empty)."""
        self.traces = {}
        for name in self.main:
            self.traces[name] = self._new(name, tentative=False)
        self._open_born()
        self.broken, self.reverted, self.moments = "", 0, 0
        self.events, self.closed, self._pending, self.silent = [], [], None, False
        if self.layers is not None:
            self.layers.begin_day()
        self._held_rng = random.Random(self.seed + 101)
        self.evidence = Evidence(self.connectome.sources, self.connectome.targets,
                                 self.connectome.candidates, sketch=self.settings.sketch,
                                 lag=self.settings.lag, seed=self.seed + 7).to(self.device)
        self.began = self.clock()

    def _new(self, name: str, tentative: bool, evidence: float = 0.0, exuberant: bool = False) -> Trace:
        """An empty trace for the pathway ``name`` (nothing written: it reads nothing), on the brain's
        device, with the gate of a main, a tentative or a born-open one (``exuberant``), at its target's
        plasticity for the life's age."""
        from .regions.connectome import unkey

        source, target = unkey(name)
        d_s, d_t, r = self.connectome.sources[source], self.connectome.targets[target], int(self.settings.rank)
        device = self.device
        index = len(self.traces)
        gate = self.settings.born_gate if exuberant else self.settings.tentative_gate if tentative else self.settings.gate
        held = self.settings.born_held if exuberant else self.settings.held
        return Trace(name=name, source=source, target=target,
                     U=torch.zeros(d_t, r, device=device), S=torch.zeros(r, device=device),
                     V=torch.zeros(d_s, r, device=device), gate=gate,
                     tentative=tentative, held=_Reservoir(held, self.seed + 31 * index),
                     at=self.clock(), opened=self.clock(), evidence=evidence, born=self.moments,
                     plastic=self.plastic(target), exuberant=exuberant)

    # ------------------------------------------------------------------ keys and values
    def _running(self, name: str, value: torch.Tensor, momentum: float = 0.999) -> torch.Tensor:
        """The running mean of ``value`` (one row) by ``name``, corrected for starting at zero, with
        this row in it."""
        mean = self.means.get(name)
        if mean is None or mean.shape != value.shape:
            mean, self.seen[name] = torch.zeros_like(value), 0
        mean = momentum * mean + (1 - momentum) * value
        self.means[name], self.seen[name] = mean, self.seen.get(name, 0) + 1
        return mean / (1 - momentum ** self.seen[name])

    def _shared(self, source: str) -> Optional[torch.Tensor]:
        """The unit direction every moment's key from ``source`` shares (its running mean), or None."""
        mean = self.means.get(f"key:{source}")
        if mean is None:
            return None
        mean = mean / (1 - 0.999 ** max(self.seen.get(f"key:{source}", 1), 1))
        norm = mean.norm()
        return mean / norm if float(norm) > 1e-6 else None

    def project(self, source: str, unit: torch.Tensor) -> torch.Tensor:
        """``unit`` keys ``[B, d]`` with the direction every moment shares projected out."""
        shared = self._shared(source)
        if shared is None:
            return unit
        return unit - (unit @ shared).unsqueeze(-1) * shared

    # ------------------------------------------------------------------ a moment
    @torch.no_grad()
    def afferent(self, previous: Optional[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        """What its traces add to each target this moment, from the sources a moment ago:
        ``g F k`` summed by target (only finite reads)."""
        out: Dict[str, torch.Tensor] = {}
        if not previous or self.silent:
            return out
        keys: Dict[str, torch.Tensor] = {}                 # each source's key, made once a moment
        reads: Dict[str, List[Tuple[Trace, torch.Tensor]]] = {}
        for trace in self.traces.values():
            if trace.writes == 0 or float(trace.S.max()) <= 0.0:
                continue
            activity = previous.get(trace.source)
            if activity is None or activity.shape[-1] != trace.V.shape[0]:
                continue
            if trace.source not in keys:
                keys[trace.source] = self.project(trace.source, key_of(activity.to(trace.V.device)))
            reads.setdefault(trace.target, []).append((trace, trace.gate * trace.read(keys[trace.source])))
        for target, added in reads.items():
            total = torch.stack([value for _, value in added]).sum(0)
            if not _finite(total):            # found by target, then the traces that were not finite left out
                kept = []
                for trace, value in added:
                    if _finite(value):
                        kept.append(value)
                    else:
                        trace.reverted += 1
                if not kept:
                    continue
                total = torch.stack(kept).sum(0)
            out[target] = total
        return out

    @torch.no_grad()
    def moment(self, previous: Optional[Dict[str, torch.Tensor]], inputs: Dict[str, torch.Tensor],
               outputs: Dict[str, torch.Tensor]) -> None:
        """Note one moment (``Wiring.finish``): ``previous``, the sources a moment ago; ``inputs``, each
        target's input now as the anatomy gave it (before anything was added); ``outputs``, the moment's
        so far. Its keys and values are kept, and written when the moment ends (``conclude``, from
        ``Brain.moment`` once the self-loop has said how much it mattered); a moment noted before the
        last one was concluded concludes that one first, as any other moment."""
        if self._pending is not None:
            self.conclude({})
        if not self.learning or not previous:
            return
        started = time.perf_counter()
        keys: Dict[str, torch.Tensor] = {}
        for source in self.sources_read:
            activity = previous.get(source)
            if activity is None or activity.shape[-1] != self.connectome.sources[source]:
                continue
            unit = key_of(activity.detach().to(self.device))
            if not _finite(unit):
                continue
            for row in unit:
                self._running(f"key:{source}", row)
            keys[source] = unit
        values: Dict[str, torch.Tensor] = {}
        for target, x in inputs.items():
            if x is None or target not in self.connectome.targets:
                continue
            summary = _summary(x.detach().to(self.device))
            if summary.shape[-1] != self.connectome.targets[target] or not _finite(summary):
                continue
            centred = []
            for row in summary:
                mean = self._running(f"value:{target}", row)
                centred.append(row - mean)
                power = float((row - mean).pow(2).sum())
                self.scales[target] = 0.99 * self.scales.get(target, power) + 0.01 * power
            values[target] = torch.stack(centred)
        if self.evidence is not None and keys and values:
            self.evidence.observe({s: k[0] for s, k in keys.items()}, {t: v[0] for t, v in values.items()})
        self._pending = {"keys": keys, "values": values, "seconds": time.perf_counter() - started}

    @torch.no_grad()
    def conclude(self, outputs: Dict[str, object], model=None) -> Dict[str, float]:
        """The moment's end (``Brain.moment``, after its self-loop): how much it mattered and which way
        (``plasticity_layers.importance``: the VTA's reward error, the locus coeruleus's surprise, the
        amygdala's salience, the basal forebrain's attention); then the pathways' writes (gained by it)
        and every layer's (signed by the reward error), or, one moment in ``held_every`` at random, both
        held out for the night instead; tentative pathways opened and closed; the speech guard's
        measurement when due. A moment below ``floor`` writes nothing. Returns the importance."""
        from .plasticity_layers import importance

        pending, self._pending = self._pending, None
        if not self.learning:
            return {}
        started = time.perf_counter()
        if self._forced is not None:
            # Its own spontaneous activity (``spontaneous``): co-activity alone writes, never held out.
            found = {"gate": self._forced, "sign": 1.0, "spontaneous": True}
            held = False
        else:
            found = importance(outputs, model if model is not None else self.model, self.settings.deadzone,
                               baseline=self.reward)
            # Held out at random, one moment in ``held_every`` (never in step with a rhythm of the day).
            held = self.settings.held_every > 0 and self._held_rng.random() < 1.0 / self.settings.held_every
        self.importance = found
        gate, sign = float(found["gate"]), float(found["sign"])
        if pending is not None:
            self.moments += 1
            keys, values = pending["keys"], pending["values"]
            born: List[Trace] = []
            for trace in list(self.traces.values()):
                if trace.source not in keys or trace.target not in values:
                    continue
                unit, value = keys[trace.source], values[trace.target]
                if held:
                    for u, v in zip(unit, value):
                        trace.held.add((u, v))
                    continue
                if gate < self.settings.floor:
                    continue
                if trace.exuberant:
                    born.append(trace)
                    continue
                for k, v in zip(self.project(trace.source, unit), value):
                    self._write(trace, k, v, gate, sign)
            if born:
                self._write_many(born, keys, values, gate, sign)
        if self.layers is not None:
            self._layers_moment(gate, sign, held)
        if pending is not None and not held and self.evidence is not None:
            self._open_tentative()
            self._close_tentative()
        spent = time.perf_counter() - started + (pending or {}).get("seconds", 0.0)
        self.times = (self.times + [spent])[-256:]
        return found

    def _layers_moment(self, gate: float, sign: float, held: bool) -> None:
        """Every layer's part of a moment's end: decayed to now, written (or held out), the day's writing
        stopped after ``BROKEN`` writes that were not finite, and the speech guard when it is due."""
        layers = self.layers
        layers.decay_to(self.clock())
        layers.write(gate, sign, held)
        if layers.reverted and not self.broken:
            self.reverted += layers.reverted
            layers.reverted = 0
            if self.reverted >= BROKEN:
                self.broken = f"its layers' writes were not finite ({self.reverted} times today): no more writing today"
                self.log(f"[fast] {self.broken}")
                self._write_row({"event": "broken", "why": self.broken})
        guard, every = layers.guard, int(self.settings.guard_every)
        if guard is not None and every > 0 and self.moments and self.moments % every == 0 and layers.live:
            row = guard.check(self, layers, self.moments)
            if row is not None:
                self._write_row(row)

    def _decay_to(self, trace: Trace, now: float) -> None:
        """Its singular values decayed to ``now`` (half-life ``half_life`` of wall time)."""
        elapsed = max(float(now) - float(trace.at), 0.0)
        if elapsed > 0.0 and self.settings.half_life > 0:
            trace.S = trace.S * (0.5 ** (elapsed / self.settings.half_life))
        trace.at = float(now)

    def _write(self, trace: Trace, k: torch.Tensor, v: torch.Tensor, modulation: float, sign: float = 1.0) -> None:
        """One delta-rule write, rank one, truncated to the trace's rank and bounded; not taken if
        anything in it is not finite. ``modulation``: how much the moment mattered (its rate's gain);
        ``sign``: whether it went better or worse than expected (counted apart, ``good`` and ``bad``: a
        pathway's trace predicts what follows what, which does not change sign with the outcome)."""
        self._decay_to(trace, self.clock())
        power = float(k.pow(2).sum())
        if power <= 1e-8:
            return
        rate = min(self.settings.eta * modulation * trace.plastic, 1.0)
        error = v - trace.read(k.unsqueeze(0))[0]
        a, b = error * (rate / power), k                   # F += a b^T
        updated = _rank_one(trace.U, trace.S, trace.V, a, b)
        if updated is None:
            self._not_taken(trace, "its write was not finite")
            return
        U, S, V = updated
        cap = self.settings.bound * math.sqrt(max(self.scales.get(trace.target, 0.0), 1e-12))
        S = S.clamp(max=cap)
        trace.since_refresh += 1
        if trace.since_refresh >= self.settings.refresh:
            U, S, V = _refactor(U, S, V)
            trace.since_refresh = 0
        if not _finite(U, S, V):
            self._not_taken(trace, "its trace was not finite")
            return
        trace.U, trace.S, trace.V = U, S, V
        trace.writes += 1
        trace.tag += modulation * float(error.norm() * rate)
        if sign < 0:
            trace.bad += modulation
        else:
            trace.good += modulation
        trace.peak = max(trace.peak, float(S.norm()))

    def _write_many(self, traces: List[Trace], keys: Dict[str, torch.Tensor], values: Dict[str, torch.Tensor],
                    modulation: float, sign: float) -> None:
        """``_write`` for many traces at once (the pathways it was born with open): those of one shape
        stacked, their delta-rule writes one batched rank-one update (``plasticity_layers._rank_one_batched``)
        and one bound, each row taken only where all of it is finite."""
        from .plasticity_layers import _rank_one_batched, _refactor_batched

        now = self.clock()
        by_shape: Dict[Tuple[int, int], List[Trace]] = {}
        for trace in traces:
            by_shape.setdefault((trace.V.shape[0], trace.U.shape[0]), []).append(trace)
        projected = {s: self.project(s, keys[s]) for s in {t.source for t in traces}}
        rows = min(int(k.shape[0]) for k in keys.values())
        # Within the moment's time for it (``born_ms``): the groups of one shape in turn, those left
        # written first the next moment (a moment they miss is not written into them).
        shapes = sorted(by_shape)
        start = self._born_next % max(len(shapes), 1)
        started, budget = time.perf_counter(), float(self.settings.born_ms) / 1000.0
        for turn, shape in enumerate(shapes[start:] + shapes[:start]):
            if budget > 0 and turn and time.perf_counter() - started > budget:
                self._born_next = (start + turn) % len(shapes)
                self.born_deferred += len(shapes) - turn
                break
            group = by_shape[shape]
            for trace in group:
                self._decay_to(trace, now)
            for row in range(rows):
                k = torch.stack([projected[t.source][row] for t in group])               # [L, d_s]
                v = torch.stack([values[t.target][row] for t in group])                  # [L, d_t]
                U = torch.stack([t.U for t in group])
                S = torch.stack([t.S for t in group])
                V = torch.stack([t.V for t in group])
                power = k.pow(2).sum(-1)
                ok = power > 1e-8
                plastic = torch.tensor([t.plastic for t in group], device=k.device)
                rate = (self.settings.eta * modulation * plastic).clamp(max=1.0)
                error = v - torch.einsum("lr,lor->lo", torch.einsum("li,lir->lr", k, V) * S, U)
                a = error * (rate / power.clamp_min(1e-8) * ok).unsqueeze(-1)
                updated = _rank_one_batched(U, S, V, a, k) if _finite(a, k) else None
                if updated is None:
                    for trace, fine in zip(group, ok.tolist()):
                        if fine:
                            self._not_taken(trace, "its write was not finite")
                    continue
                U2, S2, V2 = updated
                cap = torch.tensor([self.settings.bound * math.sqrt(max(self.scales.get(t.target, 0.0), 1e-12))
                                    for t in group], device=k.device)
                S2 = torch.minimum(S2, cap.unsqueeze(-1))

                def whole(U_, S_, V_):
                    return (torch.isfinite(U_).flatten(1).all(1) & torch.isfinite(S_).all(1)
                            & torch.isfinite(V_).flatten(1).all(1))
                finite = whole(U2, S2, V2)
                if max(t.since_refresh for t in group) + 1 >= self.settings.refresh:
                    U2, S2, V2 = _refactor_batched(U2.nan_to_num(), S2.nan_to_num(), V2.nan_to_num())
                    finite = finite & whole(U2, S2, V2)
                    for trace in group:
                        trace.since_refresh = -1
                finite = finite.tolist()
                sizes = (error.norm(dim=-1) * rate).tolist()
                for i, trace in enumerate(group):
                    trace.since_refresh += 1
                    if not ok[i]:
                        continue
                    if not finite[i]:
                        self._not_taken(trace, "its trace was not finite")
                        continue
                    trace.U, trace.S, trace.V = U2[i], S2[i], V2[i]
                    trace.writes += 1
                    trace.tag += modulation * float(sizes[i])
                    if sign < 0:
                        trace.bad += modulation
                    else:
                        trace.good += modulation
                    trace.peak = max(trace.peak, float(S2[i].norm()))
        else:
            self._born_next = 0

    def _not_taken(self, trace: Trace, why: str) -> None:
        trace.reverted += 1
        self.reverted += 1
        if self.reverted >= BROKEN and not self.broken:
            self.broken = f"{why} ({self.reverted} times today): no more writing today"
            self.log(f"[fast] {self.broken}")
            self._write_row({"event": "broken", "why": self.broken})

    def _open_tentative(self) -> None:
        """Tentative pathways whose evidence crossed the threshold, up to the allowance open at once
        (``tentative``; below zero, no limit): one that closed by day leaves room for another."""
        opened = sum(1 for t in self.traces.values() if t.tentative and not t.exuberant)
        cap = int(self.settings.tentative)
        room = len(self.connectome.candidates) if cap < 0 else cap - opened
        if room <= 0 or self.moments % 16:
            return
        scores = self.evidence.scores(self.settings.min_evidence)
        ranked = sorted(((score, name) for name, score in scores.items()
                         if score >= self.settings.threshold and name not in self.traces), reverse=True)
        for score, name in ranked[:room]:
            self.traces[name] = self._new(name, tentative=True, evidence=score)
            row = {"event": "opened", "pathway": name, "evidence": round(score, 3), "moment": self.moments}
            self.events.append(row)
            self.log(f"[fast] a tentative pathway opened: {name} (evidence {score:.1f} x chance)")
            self._write_row(row)

    def _close_tentative(self) -> None:
        """Tentative pathways that stopped mattering, closed by day (after ``min_open`` moments open):
        their co-activity evidence fell below ``close_below`` of the threshold, or their trace faded
        below ``fade`` of the largest it had been. A closed one is gone (its trace let go, its row
        written) and its pair may open again on new evidence."""
        if self.moments % 16:
            return
        tentative = [t for t in self.traces.values() if t.tentative and not t.exuberant
                     and self.moments - t.born >= self.settings.min_open]
        if not tentative:
            return
        scores = self.evidence.scores(self.settings.min_evidence) if self.evidence is not None else {}
        now = self.clock()
        for trace in tentative:
            self._decay_to(trace, now)
            score = scores.get(trace.name)
            why = ""
            if score is not None and score < self.settings.close_below * self.settings.threshold:
                why = f"its evidence fell to {score:.1f} x chance"
            elif trace.peak > 0 and trace.norm() < self.settings.fade * trace.peak:
                why = f"it faded to {trace.norm() / trace.peak:.1%} of its largest"
            elif trace.writes == 0:
                why = "nothing was written into it"
            if not why:
                continue
            del self.traces[trace.name]
            row = {"event": "closed", "pathway": trace.name, "why": why, "moment": self.moments,
                   "writes": trace.writes, "open_moments": self.moments - trace.born}
            self.closed.append(row)
            self.log(f"[fast] a tentative pathway closed: {trace.name} ({why})")
            self._write_row(row)

    def _write_row(self, row: Dict[str, object]) -> None:
        """``row`` into the research record (never stopping the day if it cannot be written)."""
        if self.record is None:
            return
        try:
            self.record(row)
        except Exception as error:  # noqa: BLE001 — recording never stops the day
            self.log(f"[fast] its row was not written: {type(error).__name__}: {error}")

    # ------------------------------------------------------------------ what it costs
    def cost(self) -> Dict[str, object]:
        """What it holds (bytes, by trace and in all, the evidence's included) and what a moment's
        learning took here lately (seconds: median and longest)."""
        traces = {name: trace.bytes() for name, trace in self.traces.items()}
        evidence = 0
        if self.evidence is not None:
            evidence = 4 * (self.evidence.cross.numel() + self.evidence.null.numel()
                            + sum(r.numel() for r in self.evidence.R.values())
                            + self.evidence.lag * self.settings.sketch * len(self.evidence.sources))
        means = 4 * sum(m.numel() for m in self.means.values())
        times = sorted(self.times)
        layers = self.layers.bytes() if self.layers is not None else 0
        return {"bytes": sum(traces.values()) + evidence + means + layers, "traces": traces, "evidence": evidence,
                "layers": layers, "moment_s": {"median": times[len(times) // 2] if times else 0.0,
                                               "longest": times[-1] if times else 0.0}}

    def summary(self) -> Dict[str, object]:
        """Its traces now: each one's norm, writes, tag and held-out moments (and every layer's, in all,
        under ``layers``)."""
        out = {name: {"norm": round(t.norm(), 6), "writes": t.writes, "tag": round(t.tag, 4),
                      "held_out": len(t.held.rows) if t.held else 0, "tentative": t.tentative,
                      "gate": t.gate, "plastic": round(t.plastic, 4),
                      **({"born_open": True} if t.exuberant else {})} for name, t in self.traces.items()}
        if self.layers is not None:
            out["layers"] = self.layers.summary()
        return out

    # ------------------------------------------------------------------ the night
    @torch.no_grad()
    def errors(self, trace: Trace) -> Optional[Dict[str, float]]:
        """The trace on its held-out moments: the target input's error with what it reads added
        (``with``), with nothing (``without``), and with the trace read from another held-out moment
        (``chance``), each a mean squared norm; ``moments``. None with none held out."""
        rows = trace.held.stacked(trace.V.device) if trace.held is not None else None
        if rows is None:
            return None
        unit, value = rows
        read = trace.read(self.project(trace.source, unit))
        other = read.roll(1, dims=0) if read.shape[0] > 1 else torch.zeros_like(read)
        return {"with": float((value - read).pow(2).sum(-1).mean()),
                "without": float(value.pow(2).sum(-1).mean()),
                "chance": float((value - other).pow(2).sum(-1).mean()),
                "moments": int(unit.shape[0])}

    def judge(self, trace: Trace, numbers: Optional[Dict[str, float]]) -> Tuple[bool, str]:
        """Whether a trace is kept, and why (``night``)."""
        if trace.writes == 0 or trace.norm() <= 0.0:
            return False, "nothing was written"
        if numbers is None or numbers["moments"] < self.settings.least:
            return False, f"too few held-out moments ({0 if numbers is None else numbers['moments']})"
        if not all(math.isfinite(numbers[k]) for k in ("with", "without", "chance")):
            return False, "its errors were not finite"
        if not numbers["with"] < (1.0 - self.settings.margin) * numbers["without"]:
            return False, "it did not lower the held-out error"
        if not numbers["with"] < numbers["chance"]:
            return False, "it did no better than chance (read from an unrelated moment)"
        return True, "it lowered the held-out error, above chance"

    def night(self, step: int = 0, age: float = 0.0,
              keep: Optional[Callable[[Callable[[], Dict[str, object]], Callable[[Dict[str, object]], None]],
                                      Tuple[bool, str]]] = None) -> Dict[str, object]:
        """The night's decision. No trace is read from now on (``silent``: the night decides on the slow
        weights). Each pathway's trace and each layer's, decayed to now, is judged on the day's held-out
        moments (``judge``, ``LayerTraces.judge``). What helped is made permanent (``consolidate``: into the
        connectome; ``LayerTraces.consolidate``: into the layer's own weight), and the night turns down
        what grew (``turn_down``, ``ceiling``); a language layer's consolidation that raised the speech's
        held-out loss past ``guard_bound`` is taken back; what did not help is removed; then a new day
        begins. ``keep(step, undo)``: how the consolidation is taken (the continuity battery around it,
        ``live_in_world.py``; it may undo it, returning ``(kept, words)``); without one it is taken.
        Returns ``summary`` (words), ``kept`` (whether the brain changed) and ``report`` (every number)."""
        now = self.clock()
        self.silent = True
        verdicts, kept_names = {}, []
        for name, trace in self.traces.items():
            self._decay_to(trace, now)
            numbers = self.errors(trace)
            keep_it, why = self.judge(trace, numbers)
            verdicts[name] = {"kept": keep_it, "why": why, "tentative": trace.tentative,
                              "errors": {k: _round(v) if isinstance(v, float) else v
                                         for k, v in (numbers or {}).items()},
                              "norm": _round(trace.norm()), "writes": trace.writes, "tag": _round(trace.tag),
                              "good": _round(trace.good), "bad": _round(trace.bad),
                              "reverted": trace.reverted, "gate": trace.gate, "plastic": _round(trace.plastic),
                              **({"born_open": True} if trace.exuberant else {}),
                              **({"evidence": _round(trace.evidence)} if trace.tentative else {})}
            if keep_it:
                kept_names.append(name)
        layer_verdicts: Dict[str, Dict[str, object]] = {}
        if self.layers is not None:
            self.layers.decay_to(now)
            layer_verdicts = self.layers.judge()
        kept_layers = [name for name, verdict in layer_verdicts.items() if verdict["kept"]]
        consolidated: Dict[str, Dict[str, object]] = {}
        layers_done: Dict[str, Dict[str, object]] = {}
        speech: Dict[str, object] = {}

        def step_now() -> Dict[str, object]:
            for name in kept_names:
                consolidated[name] = self.consolidate(self.traces[name], step=step, age=age)
            if kept_layers:
                layers_done.update(self._consolidate_layers(kept_layers, layer_verdicts, speech))
            return {"pathways": consolidated, "layers": layers_done}

        def undo(done: Dict[str, object]) -> None:
            for name, how in done["pathways"].items():
                self.take_back(name, how, step=step, age=age)
            if self.layers is not None:
                self.layers.undo(done["layers"])

        judged = ""
        if kept_names or kept_layers:
            if keep is None:
                step_now()
            else:
                taken, judged = keep(step_now, undo)
                if not taken:
                    for verdict in [verdicts[n] for n in kept_names] + [layer_verdicts[n] for n in layers_done]:
                        verdict["kept"] = False
                        verdict["why"] = f"undone: {judged}"
                    consolidated, layers_done = {}, {}
        for name, how in consolidated.items():
            verdicts[name]["consolidated"] = how
        for name, how in layers_done.items():
            layer_verdicts[name]["consolidated"] = {k: v for k, v in how.items() if k not in ("A", "B")}
            # After an earlier night's that no checkpoint saved either (``morning``): both are kept.
            self.unsaved_layers[name] = _steps(self.unsaved_layers.get(name)) + [
                {k: how[k] for k in ("A", "B", "fingerprint", "before")}]
        for verdict in layer_verdicts.values():
            verdict["kept"] = bool(verdict["kept"]) and "consolidated" in verdict
        born = self._prune_born(verdicts)
        let_go = [n for n, v in verdicts.items() if not v["kept"]]
        kept = [n for n, v in verdicts.items() if v["kept"]]
        layers_kept = [n for n, v in layer_verdicts.items() if v["kept"]]
        words = []
        for name, verdict in verdicts.items():
            numbers = verdict["errors"]
            said = (f"{numbers['with']:.4g} with it, {numbers['without']:.4g} without, {numbers['chance']:.4g} "
                    f"by chance, on {numbers['moments']} held-out moments" if numbers else "no held-out moments")
            how = verdict.get("consolidated", {}).get("how", "")
            if verdict.get("born_open") and not verdict["kept"]:
                continue                                   # said together below
            words.append(f"{name}{' (tentative)' if verdict['tentative'] else ''} "
                         f"{'kept: ' + how if verdict['kept'] else 'let go'} ({verdict['why']}: {said})")
        summary = (f"the day's fast connections ({self.moments} moments): "
                   f"{len(kept)} kept, {len(let_go)} let go" + ("; " + "; ".join(words) if words else ""))
        if born:
            summary += (f"; born over-connected: {len(born['formed'])} became pathways, {born['stay']} stay open "
                        f"(at {born['age']:.2f} years up to {born['allowance']} may), {len(born['pruned'])} pruned")
        layers_report: Dict[str, object] = {}
        if self.layers is not None:
            written = [n for n, v in layer_verdicts.items() if v["writes"]]
            turned = [float(layer_verdicts[n]["consolidated"]["turned_down"]) for n in layers_kept]
            layers_report = {
                "traced": len(layer_verdicts), "written": len(written), "kept": layers_kept,
                "removed": [n for n in written if n not in layers_kept],
                "turned_down": _round(sum(turned) / len(turned)) if turned else 0.0,
                "speech": speech, "guard": (self.layers.guard.history if self.layers.guard is not None else []),
                "plan": {"rank": self.layers.plan.rank, "held": self.layers.plan.held,
                         "bytes": self.layers.plan.bytes, "left_out": len(self.layers.plan.left_out)},
                "by_layer": {n: {k: (_round(v) if isinstance(v, float) else
                                     ({kk: _round(vv) if isinstance(vv, float) else vv for kk, vv in v.items()}
                                      if isinstance(v, dict) else v)) for k, v in verdict.items()}
                             for n, verdict in layer_verdicts.items() if verdict["writes"]}}
            summary += (f"; every layer: {len(layer_verdicts)} traced, {len(written)} written, "
                        f"{len(layers_kept)} made permanent (turned down by {layers_report['turned_down']:.0%}), "
                        f"{len(written) - len(layers_kept)} removed")
        report = {"kept": kept, "let_go": let_go, "traces": verdicts, "moments": self.moments,
                  **({"born": born} if born else {}),
                  "reverted": self.reverted, "opened": list(self.events), "closed": list(self.closed),
                  "cost": self.cost(), "layers": layers_report,
                  **({"continuity": judged} if judged else {}),
                  **({"broken": self.broken} if self.broken else {}),
                  **({"frozen": sorted(self.reasons)} if self.reasons else {})}
        self.begin_day()
        return {"summary": summary, "kept": bool(kept) or bool(layers_kept), "report": report}

    def _prune_born(self, verdicts: Dict[str, Dict[str, object]]) -> Dict[str, object]:
        """The night's pruning of the pathways it was born with open, by the keep or let-go test: one
        whose trace was kept became a pathway (consolidated: no longer open on that account); of those
        let go, as many as its age allows stay open (``born_share`` of the candidates: more in infancy,
        fewer as it ages), those that came closest to helping (their held-out error with the trace over
        without it) first; the rest are pruned for good (one may still open by day on its evidence, as
        any tentative pathway). Each verdict says which. Returns what was done, or nothing when it was
        not born open."""
        if not self.exuberant:
            return {}
        formed = [n for n in self.exuberant if verdicts.get(n, {}).get("kept") or n in self.connectome.pathways]
        remaining = [n for n in self.exuberant if n not in formed]
        age = self.years()
        pool = len([c for c in self.connectome.candidates if c not in self.main])
        allowance = (int(round(born_share(age, self.settings.born_until) * pool)) if age is not None
                     else len(remaining))

        def closeness(name: str) -> float:
            numbers = verdicts.get(name, {}).get("errors") or {}
            if numbers.get("without"):
                return float(numbers["with"]) / float(numbers["without"])
            return float("inf")

        ranked = sorted(remaining, key=lambda n: (closeness(n), n))
        stay, pruned = set(ranked[:allowance]), ranked[allowance:]
        for name in remaining:
            verdict = verdicts.setdefault(name, {"kept": False, "why": "not opened today", "tentative": True,
                                                  "errors": {}})
            verdict["born_open"] = True
            verdict["stays_open" if name in stay else "pruned"] = True
        self.exuberant = [n for n in self.exuberant if n in stay]
        return {"formed": formed, "stay": len(stay), "pruned": pruned, "allowance": allowance,
                "age": 0.0 if age is None else round(age, 4)}

    def _consolidate_layers(self, names: Sequence[str], verdicts: Dict[str, Dict[str, object]],
                            speech: Dict[str, object]) -> Dict[str, Dict[str, object]]:
        """The kept layers' traces made permanent (``LayerTraces.consolidate``, turned down), the speech's
        held-out loss measured before and after where a language layer is among them (``speech``), and the
        language layers' taken back if it rose past ``guard_bound``. Returns what was done, by layer."""
        layers = self.layers
        guard = layers.guard
        language = [n for n in names if verdicts[n]["language"]]
        before = guard.loss() if guard is not None and language else None
        done = layers.consolidate(names)
        if before is None:
            return done
        after = guard.loss()
        worse = (after - before) / max(abs(before), 1e-6) if after is not None else 0.0
        speech.update({"before": _round(before), "after": _round(after), "worse": _round(worse)})
        if worse > float(self.settings.guard_bound):
            taken_back = {n: done.pop(n) for n in language if n in done}
            layers.undo(taken_back)
            for name in taken_back:
                verdicts[name]["why"] = f"undone: its speech's held-out loss rose {worse:.1%}"
            speech["undone"] = sorted(taken_back)
        return done

    def morning(self, saved: bool) -> None:
        """After the night: what it consolidated is in the checkpoint the night ``saved`` (else it stays
        kept beside it, ``unsaved``); a new day, writing again, every layer's traces planned anew on the
        brain the night left (a region may have grown: its layers' shapes are new)."""
        if saved:
            self.unsaved = {}
            self.unsaved_layers = {}
            self.unsaved_distilled = {}
        self.thaw("night")
        self.begin_day()
        if self.layers is not None:
            from .plasticity_layers import LayerTraces

            self.layers.remove()
            self.layers = LayerTraces(self.model, self, budget=float(self.settings.budget), log=self.log,
                                      seed=self.seed)
            self.layers.begin_day()

    @torch.no_grad()
    def consolidate(self, trace: Trace, step: int = 0, age: float = 0.0) -> Dict[str, object]:
        """A kept trace into the slow weights, turned down by ``turn_down`` (the night weakens what grew,
        so nothing saturates). Where the connectome has no pathway for its pair, one forms whose weights
        reproduce the trace exactly, turned down (``exact``); where one formed earlier, its output weights
        are fitted to add the trace's effect on the day's held-out moments, turned down (``distilled``,
        with the share of that effect it could not reproduce). Returns how, with what it changed (to
        undo)."""
        from .regions.connectome import brain_dtype

        connectome = self.connectome
        shared = self._shared(trace.source)
        d_s = trace.V.shape[0]
        projection = torch.eye(d_s, device=trace.V.device)
        if shared is not None:
            projection = projection - torch.outer(shared, shared)
        down = (trace.V.T @ projection) / math.sqrt(d_s)          # [r, d_s], on LN(a)
        kept = 1.0 - float(self.settings.turn_down)                # the night's turn-down
        up = kept * trace.gate * trace.U * trace.S                 # [d_t, r]
        if trace.name not in connectome.pathways:
            connectome.add(trace.name, int(step), float(age), score=float(trace.evidence),
                           dtype=brain_dtype(self.model))
            pathway = connectome.pathways[trace.name]
            r = min(up.shape[1], pathway.down.weight.shape[0])      # a pathway narrower than the trace's rank:
            order = torch.argsort(trace.S, descending=True)[:r]     # its largest components (the rest are zero)
            down, up = down[order], up[:, order]
            pathway.down.weight[:r].copy_(down.to(pathway.down.weight.dtype))
            pathway.up.weight.zero_()
            pathway.up.weight[:, :r].copy_(up.to(pathway.up.weight.dtype))
            self.unsaved[trace.name] = {k: v.detach().cpu().clone() for k, v in pathway.state_dict().items()}
            return {"how": f"a new pathway reproducing it exactly, turned down by {1 - kept:.0%}", "kind": "exact",
                    "pathway": trace.name, "turned_down": _round(1 - kept)}
        pathway = connectome.pathways[trace.name]
        rows = trace.held.stacked(trace.V.device) if trace.held is not None else None
        if rows is None:
            return {"how": "nothing to distil from", "kind": "none", "pathway": trace.name}
        normed = rows[0] * math.sqrt(d_s)                          # LN(a) itself, at unit gain
        read = normed * pathway.norm.weight.float() + pathway.norm.bias.float()   # its own norm's gain
        hidden = pathway.down(read.to(pathway.down.weight.dtype)).float()        # [n, R]
        wanted = (normed @ down.T) @ up.T                          # [n, d_t]: g F k
        gram = hidden.T @ hidden + self.settings.ridge * float(hidden.pow(2).sum(-1).mean()) * torch.eye(
            hidden.shape[1], device=hidden.device)
        change = torch.linalg.solve(gram, hidden.T @ wanted).T     # [d_t, R]
        before = pathway.up.weight.detach().clone()
        pathway.up.weight.add_(change.to(pathway.up.weight.dtype))
        if trace.name in self.unsaved:
            self._keep_unsaved(trace.name)
        else:                                  # a pathway a checkpoint holds: kept beside it until one saves this
            from .plasticity_layers import fingerprint

            self.unsaved_distilled.setdefault(trace.name, []).append(
                {"change": change.detach().float().cpu().clone(), "before": fingerprint(before),
                 "fingerprint": fingerprint(pathway.up.weight)})
        residual = float((hidden @ change.T - wanted).pow(2).sum() / wanted.pow(2).sum().clamp_min(1e-12))
        return {"how": f"distilled into its pathway ({residual:.1%} of its effect not reproduced), turned down by "
                       f"{1 - kept:.0%}", "kind": "distilled", "pathway": trace.name, "residual": _round(residual),
                "turned_down": _round(1 - kept), "before": before}

    @torch.no_grad()
    def take_back(self, name: str, how: Dict[str, object], step: int = 0, age: float = 0.0) -> None:
        """A consolidation undone (the continuity battery refused it): a pathway it formed removed, a
        pathway it distilled into given its weights back."""
        connectome = self.connectome
        if how.get("kind") == "exact" and name in connectome.pathways:
            connectome.remove(name, int(step), float(age), kind="undone")
            self.unsaved.pop(name, None)
        elif how.get("kind") == "distilled" and name in connectome.pathways and torch.is_tensor(how.get("before")):
            from .plasticity_layers import fingerprint, same_print

            steps = self.unsaved_distilled.get(name) or []
            if steps and same_print(fingerprint(connectome.pathways[name].up.weight), steps[-1].get("fingerprint")):
                steps.pop()                    # tonight's, taken back
            connectome.pathways[name].up.weight.copy_(how["before"])
            self._keep_unsaved(name)

    def _keep_unsaved(self, name: str) -> None:
        """A pathway an earlier night formed and no checkpoint holds yet (``unsaved``), changed tonight
        (distilled into, or that undone): its weights kept beside the checkpoint are its weights now."""
        if name in self.unsaved and name in self.connectome.pathways:
            self.unsaved[name] = {k: v.detach().cpu().clone()
                                  for k, v in self.connectome.pathways[name].state_dict().items()}

    # ------------------------------------------------------------------ beside the checkpoint
    def state(self) -> Dict[str, object]:
        """What is kept beside the checkpoint: every trace (factors, gate, counts, held-out moments),
        the running means, the day's counts; and the shape of the frame it was made on."""
        traces = {}
        for name, t in self.traces.items():
            traces[name] = {"U": t.U.cpu(), "S": t.S.cpu(), "V": t.V.cpu(), "gate": t.gate,
                            "tentative": t.tentative, "writes": t.writes, "tag": t.tag, "reverted": t.reverted,
                            "at": t.at, "opened": t.opened, "evidence": t.evidence, "exuberant": t.exuberant,
                            "held": [tuple(p.cpu() for p in row) for row in (t.held.rows if t.held else [])],
                            "held_seen": t.held.seen if t.held else 0}
        return {"format": "fast-connections", "version": VERSION, "traces": traces,
                "means": {k: v.cpu() for k, v in self.means.items()}, "seen": dict(self.seen),
                "scales": dict(self.scales), "moments": self.moments, "began": self.began,
                "unsaved": {k: dict(v) for k, v in self.unsaved.items()},
                "layers": self.layers.state() if self.layers is not None else {},
                "unsaved_layers": {k: [dict(step) for step in _steps(v)] for k, v in self.unsaved_layers.items()},
                "unsaved_distilled": {k: [dict(step) for step in v] for k, v in self.unsaved_distilled.items() if v},
                "exuberant": None if self.exuberant is None else list(self.exuberant),
                "frame": {"sources": dict(self.connectome.sources), "targets": dict(self.connectome.targets)}}

    def save(self, path) -> Optional[Path]:
        """``state()`` written atomically to ``path`` (``sidecar(checkpoint)``); nothing written (and an
        old file let go) when nothing was written today."""
        path = Path(path)
        layers = self.layers is not None and self.layers.live
        if not any(t.writes for t in self.traces.values()) and not self.unsaved and not layers \
                and not self.unsaved_layers and not any(self.unsaved_distilled.values()) and not self.exuberant:
            if path.exists():
                path.unlink()
            return None
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        torch.save(self.state(), temporary)
        with open(temporary, "rb") as handle:
            os.fsync(handle.fileno())
        temporary.replace(path)
        return path

    def restore(self, path) -> str:
        """A day's traces kept beside the checkpoint back (read as data only), where the frame is the
        same; what happened, in words."""
        from .checkpoint import load_payload

        path = Path(path)
        if not path.exists():
            return "nothing kept"
        try:
            state = load_payload(path)
        except Exception as error:  # noqa: BLE001 — a file that does not read is let go, and said
            return f"not read ({type(error).__name__}: {error}); the day starts anew"
        frame = state.get("frame") or {}
        if (state.get("format") != "fast-connections" or int(state.get("version") or 0) != VERSION
                or dict(frame.get("sources") or {}) != dict(self.connectome.sources)
                or dict(frame.get("targets") or {}) != dict(self.connectome.targets)):
            return "made for another brain or version; the day starts anew"
        device = self.device
        formed = self._form_unsaved(state.get("unsaved") or {})
        distilled = self._distil_unsaved(state.get("unsaved_distilled") or {})
        self.means = {k: v.to(device) for k, v in (state.get("means") or {}).items()}
        self.seen = {k: int(v) for k, v in (state.get("seen") or {}).items()}
        self.scales = {k: float(v) for k, v in (state.get("scales") or {}).items()}
        self.moments = int(state.get("moments") or 0)
        self.began = float(state.get("began") or self.began)
        if state.get("exuberant") is not None:          # the pathways it was born with open and still has
            self.exuberant = [n for n in state["exuberant"] if n in self.connectome._candidate_index]
            for name in [n for n, t in self.traces.items() if t.exuberant and n not in self.exuberant]:
                del self.traces[name]
            self._open_born()
        restored = 0
        for name, kept in (state.get("traces") or {}).items():
            if name not in self.connectome._candidate_index:
                continue
            trace = self.traces.get(name) or self._new(name, tentative=bool(kept.get("tentative")),
                                                       exuberant=bool(kept.get("exuberant")))
            if tuple(kept["U"].shape) != tuple(trace.U.shape) or tuple(kept["V"].shape) != tuple(trace.V.shape):
                continue
            trace.U, trace.S, trace.V = kept["U"].to(device), kept["S"].to(device), kept["V"].to(device)
            for field_name in ("gate", "writes", "tag", "reverted", "at", "opened", "evidence"):
                setattr(trace, field_name, kept.get(field_name, getattr(trace, field_name)))
            trace.held.rows = [tuple(p for p in row) for row in kept.get("held") or []][:trace.held.capacity]
            trace.held.seen = max(int(kept.get("held_seen") or 0), len(trace.held.rows))
            self.traces[name] = trace
            restored += 1
        layers = self.layers.restore(state.get("layers") or {}) if self.layers is not None else 0
        added = self._add_unsaved_layers(state.get("unsaved_layers") or {})
        return f"{restored} trace(s) of today taken back" + (
            f"; {', '.join(formed)} formed again (an earlier night kept them, and no checkpoint holds them)"
            if formed else "") + (f"; {', '.join(distilled)} distilled into again (an earlier night did, and no "
                                  f"checkpoint holds it)" if distilled else "") + (
            f"; {layers} layer trace(s) taken back" if layers else "") + (
            f"; {len(added)} layer consolidation(s) an earlier night made added again (no checkpoint holds them)"
            if added else "")

    @torch.no_grad()
    def _add_unsaved_layers(self, unsaved: Dict[str, object]) -> List[str]:
        """Layer consolidations earlier nights made and no checkpoint saved, added again: for each layer,
        its nights' steps (``unsaved_layers``) from the first whose weight before it is the layer's weight
        now (its fingerprint), each in turn while the weight is as that one found it; kept beside the
        checkpoint until a night saves. A weight that changed since (a night trained it) is left as it
        is. The names added."""
        from .plasticity_layers import fingerprint, same_print

        added = []
        where = self.layers.where if self.layers is not None else {}
        for name, how in unsaved.items():
            if name not in where:
                continue
            group, i = where[name]
            weight = group.layers[i].weight
            steps = [dict(step) for step in _steps(how)]
            now = fingerprint(weight)
            start = next((n for n, step in enumerate(steps) if same_print(now, step.get("before"))), None)
            if start is not None:
                for step in steps[start:]:
                    if not same_print(fingerprint(weight), step.get("before")):
                        break                         # the weight changed otherwise between those nights
                    delta = step["A"].to(weight.device) @ step["B"].to(weight.device).T
                    weight.data.add_(delta.to(weight.dtype))
                added.append(name)
                self.unsaved_layers[name] = steps
            elif any(same_print(now, step.get("fingerprint")) for step in steps):
                self.unsaved_layers[name] = steps
        return added

    @torch.no_grad()
    def _distil_unsaved(self, unsaved: Dict[str, List[Dict[str, object]]]) -> List[str]:
        """Distillations earlier nights made into pathways a checkpoint holds, and no checkpoint saved,
        made again: for each pathway, its nights' changes to its output weights from the first whose weight
        before it is the pathway's now (its fingerprint), each in turn while the weight is as that one
        found it; kept beside the checkpoint until a night saves. The pathways distilled into again."""
        from .plasticity_layers import fingerprint, same_print

        done = []
        for name, steps in unsaved.items():
            pathway = self.connectome.pathways[name] if name in self.connectome.pathways else None
            steps = [dict(step) for step in steps or []]
            if pathway is None or not steps:
                continue
            weight = pathway.up.weight
            now = fingerprint(weight)
            start = next((n for n, step in enumerate(steps) if same_print(now, step.get("before"))), None)
            if start is not None:
                for step in steps[start:]:
                    change = step.get("change")
                    if not torch.is_tensor(change) or tuple(change.shape) != tuple(weight.shape) \
                            or not same_print(fingerprint(weight), step.get("before")):
                        break                         # the weight changed otherwise between those nights
                    weight.add_(change.to(weight.device, weight.dtype))
                done.append(name)
                self.unsaved_distilled[name] = steps
            elif any(same_print(now, step.get("fingerprint")) for step in steps):
                self.unsaved_distilled[name] = steps
        return done

    @torch.no_grad()
    def _form_unsaved(self, unsaved: Dict[str, Dict[str, torch.Tensor]]) -> List[str]:
        """Pathways an earlier night formed and no checkpoint saved, formed again with their weights
        (where the brain has no such pathway now); the names formed."""
        from .regions.connectome import brain_dtype

        formed = []
        for name, weights in unsaved.items():
            if name not in self.connectome._candidate_index:
                continue
            self.unsaved[name] = dict(weights)
            if name in self.connectome.pathways:
                continue                          # the checkpoint holds it (a night saved it since)
            self.connectome.add(name, 0, 0.0, dtype=brain_dtype(self.model))
            pathway = self.connectome.pathways[name]
            mine = pathway.state_dict()
            if all(k in weights and tuple(weights[k].shape) == tuple(v.shape) for k, v in mine.items()):
                pathway.load_state_dict({k: weights[k].to(v.device, v.dtype) for k, v in mine.items()})
                formed.append(name)
            else:
                self.connectome.remove(name, 0, 0.0, kind="undone")
                self.unsaved.pop(name, None)
        return formed


def _steps(kept) -> List[Dict[str, object]]:
    """A layer's unsaved consolidations (``FastConnections.unsaved_layers``) as its list of steps, one a
    night: a list as it is, one night's alone (a sidecar from before the steps) as one, none as none."""
    if kept is None:
        return []
    return list(kept) if isinstance(kept, (list, tuple)) else [kept]


# ---------------------------------------------------------------------- the algebra
def _rank_one(U: torch.Tensor, S: torch.Tensor, V: torch.Tensor, a: torch.Tensor, b: torch.Tensor
              ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """``U diag(S) V^T + a b^T`` truncated to ``U``'s rank (Brand 2006): the best rank-r
    approximation of the sum, as factors whose columns are orthonormal or zero. None if anything in
    it is not finite."""
    if not _finite(a, b):
        return None
    r = S.shape[0]
    m = U.T @ a
    p = a - U @ m
    rho_a = p.norm()
    P = p / rho_a if float(rho_a) > 1e-10 else torch.zeros_like(p)
    n = V.T @ b
    q = b - V @ n
    rho_b = q.norm()
    Q = q / rho_b if float(rho_b) > 1e-10 else torch.zeros_like(q)
    K = torch.zeros(r + 1, r + 1, device=S.device, dtype=S.dtype)
    K[:r, :r] = torch.diag(S)
    K = K + torch.outer(torch.cat([m, rho_a.reshape(1)]), torch.cat([n, rho_b.reshape(1)]))
    if not _finite(K):
        return None
    try:
        A, sigma, Bt = torch.linalg.svd(K.cpu())
    except RuntimeError:
        return None
    A, sigma, B = A.to(S.device), sigma.to(S.device), Bt.T.to(S.device)
    U2 = torch.cat([U, P.unsqueeze(1)], dim=1) @ A[:, :r]
    V2 = torch.cat([V, Q.unsqueeze(1)], dim=1) @ B[:, :r]
    S2 = sigma[:r]
    live = S2 > 1e-12 * float(S2.max().clamp_min(1e-30))
    U2, V2, S2 = U2 * live, V2 * live, S2 * live
    return U2, S2, V2


def _refactor(U: torch.Tensor, S: torch.Tensor, V: torch.Tensor
              ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The same ``F`` re-factored exactly (thin QR of each side, an SVD of the small core): its
    columns orthonormal again after many updates' rounding."""
    Qu, Ru = torch.linalg.qr(U * S)
    Qv, Rv = torch.linalg.qr(V)
    A, sigma, Bt = torch.linalg.svd((Ru @ Rv.T).cpu())
    A, sigma, B = A.to(S.device), sigma.to(S.device), Bt.T.to(S.device)
    U2, V2 = Qu @ A, Qv @ B
    live = sigma > 1e-12 * float(sigma.max().clamp_min(1e-30))
    return U2 * live, sigma * live, V2 * live


def _round(value, digits: int = 6):
    """``value`` to ``digits`` significant digits, for a row."""
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value == 0:
        return value
    return float(f"{value:.{digits}g}")


def mode_of(args) -> str:
    """The owner's ``--fast-connections`` from parsed arguments (``on`` when it has none)."""
    mode = str(getattr(args, "fast_connections", "on") or "on")
    return mode if mode in MODES else "on"


#: The share of a life's memory (``brain/memory_budget.py``'s share, or this machine's) every layer's
#: traces may hold.
LAYER_SHARE = 0.02


def settings_of(args) -> FastSettings:
    """The owner's choices from parsed arguments: ``--fast-layers`` (scope), ``--fast-rank``,
    ``--fast-tentative``; the layers' budget from the life's memory share where ``memory_budget.for_life``
    sized it (``LAYER_SHARE`` of it), else this machine's (``plasticity_layers.default_budget``)."""
    from .memory_budget import sizes_of

    scope = str(getattr(args, "fast_layers", "all") or "all")
    sizes = sizes_of(args)
    budget = LAYER_SHARE * float(sizes.share) if sizes is not None and sizes.share > 0 else 0.0
    return FastSettings(layers=scope if scope in SCOPES else "all",
                        layer_rank=max(int(getattr(args, "fast_rank", 8) or 8), 1),
                        tentative=int(getattr(args, "fast_tentative", 8)), budget=budget)


# ---------------------------------------------------------------------- what it costs, measured
def planned_bytes(cfg, settings: Optional[FastSettings] = None, layers: bool = True) -> int:
    """What its fast connections hold at their fullest on the brain ``cfg`` describes, counted from its
    widths: every main pathway and every tentative one a day may open (each as wide as the widest),
    with its held-out moments full, the day's evidence over every candidate, and the running means;
    and (``layers``) every layer's trace as ``plasticity_layers.plan_layers`` plans it within the budget
    (``settings.budget``; 0: ``default_budget``, a share of this machine's memory), its layers counted
    on the meta device. None of it is in a checkpoint or an optimizer; by night it is let go once judged."""
    from .regions.connectome import anatomy, source_dims, target_dims

    settings = settings or FastSettings()
    sources, targets = source_dims(cfg), target_dims(cfg)
    pairs = [(s, t) for s in sources for t in targets if s != t and (s, t) not in anatomy()]
    main = [(s, t) for s, t in PATHWAYS if (s, t) in pairs]
    widest = max((sources[s] + targets[t] for s, t in pairs), default=0)
    each = lambda width: 4 * settings.rank * (width + 1) + 2 * settings.held * width  # noqa: E731
    tentative = len(pairs) if settings.tentative < 0 else int(settings.tentative)
    traces = sum(each(sources[s] + targets[t]) for s, t in main) + tentative * each(widest)
    evidence_sources = [s for s in sources if s in EVIDENCE_SOURCES]
    evidence = 4 * (2 * len(pairs) * settings.sketch ** 2 + len(pairs)
                    + settings.sketch * (sum(sources.values()) + sum(targets.values()))
                    + settings.lag * settings.sketch * len(evidence_sources))
    means = 4 * (sum(sources.values()) + sum(targets.values()))
    # Born over-connected: at birth every other candidate open (within its share of the layers' budget).
    born_each = lambda width: 4 * settings.rank * (width + 1) + 2 * settings.born_held * width  # noqa: E731
    born = sum(born_each(sources[s] + targets[t]) for s, t in pairs if (s, t) not in main)
    if settings.born_until > 0:
        from .plasticity_layers import default_budget

        traces += min(born, float(settings.born_share) * (float(settings.budget) or default_budget()))
    total = int(traces + evidence + means)
    if layers and settings.layers != "none":
        total += layer_plan(cfg, settings).bytes
    return total


def layer_plan(cfg, settings: Optional[FastSettings] = None):
    """``plasticity_layers.plan_layers`` for the brain ``cfg`` describes (its layers counted on the meta
    device), within ``settings.budget`` (0: ``default_budget``)."""
    from .plasticity_layers import default_budget, plan_layers, shapes_of

    settings = settings or FastSettings()
    layers, left = shapes_of(cfg)
    return plan_layers(layers, settings.layer_rank, settings.layer_held, settings.least,
                       float(settings.budget) or default_budget(), left, scope=settings.layers)


def measure(cfg, moments: int = 64, seed: int = 0, age: Optional[float] = None) -> Dict[str, object]:
    """Its cost on the brain ``cfg`` describes, measured here without building the brain: a
    connectome of that brain's frame (its sources' and targets' widths), its traces written by
    ``moments`` moments of random activity (an association in each, so every trace writes), timed
    as a living moment runs it (``afferent``, ``moment`` then ``conclude``), on this machine's CPU.
    ``age`` (years): measured at that age, so a newborn's (0) has every candidate pathway open.
    Returns the seconds a moment took (median and longest), the bytes it holds, the traces and the
    widths. Every layer's traces are measured apart (``plasticity_layers.measure_layers``)."""
    from types import SimpleNamespace

    from .regions.connectome import for_brain

    connectome = for_brain(cfg)
    if connectome is None:
        return {"enabled": False}
    stand_in = SimpleNamespace(connectome=connectome, parameters=lambda: iter([torch.zeros(1)]), cfg=cfg)
    fast = FastConnections(stand_in, log=lambda line: None, seed=seed,
                           age=None if age is None else (lambda: float(age)))
    generator = torch.Generator().manual_seed(seed)
    sources = {s: torch.randn(1, d, generator=generator) for s, d in connectome.sources.items()}
    mixes = {t: torch.randn(d, 32, generator=generator) / 6.0 for t, d in connectome.targets.items()}
    seconds: List[float] = []
    previous = None
    for _ in range(int(moments)):
        current = {s: v + 0.5 * torch.randn(v.shape, generator=generator) for s, v in sources.items()}
        inputs = {t: torch.randn(1, d, generator=generator) + (current["workspace"][:, :32] @ mixes[t].T)
                  for t, d in connectome.targets.items()}
        started = time.perf_counter()
        fast.afferent(previous)
        fast.moment(previous, inputs, {})
        fast.conclude({})
        seconds.append(time.perf_counter() - started)
        previous = current
    seconds = sorted(seconds[1:])
    return {"enabled": True, "moment_s": {"median": seconds[len(seconds) // 2], "longest": seconds[-1]},
            "bytes": fast.cost()["bytes"], "traces": sorted(fast.traces), "moments": int(moments),
            "model_dim": int(cfg.model_dim), "memory_dim": int(cfg.memory_dim),
            "threads": torch.get_num_threads()}


#: What a GPU is counted at for the layers' estimate (``main``): the cost of one small kernel's launch,
#: one synchronisation (a group's small SVDs go to the CPU), and the arithmetic a Spark-class card
#: sustains on these thin products (a tenth of its peak).
LAUNCH_S, SYNC_S, GPU_FLOPS = 10e-6, 50e-6, 10e12


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``python -m brain.plasticity cost --preset small-donor [--modalities text,scene] [--moments N]
    [--budget-mib M]``: what its fast connections cost a moment and in memory on a preset's brain:
    the pathways' measured here; every layer's (``--layers all|parts|none``) planned within the budget
    and measured here on stand-in traces of its layers' shapes (its reads for one token a layer), with
    an estimate for a GPU (``LAUNCH_S``, ``SYNC_S``, ``GPU_FLOPS``: kernels a moment, its synchronisations
    and their arithmetic)."""
    import argparse
    import dataclasses

    from .config import Config, apply_preset, parse_modalities
    from .plasticity_layers import measure_layers

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("what", choices=("cost",))
    parser.add_argument("--preset", action="append", default=None)
    parser.add_argument("--modalities", default="text,hearing,vision,scene")
    parser.add_argument("--moments", type=int, default=64)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--layers", choices=SCOPES, default="all")
    parser.add_argument("--budget-mib", type=float, default=0.0)
    parser.add_argument("--age", type=float, default=None,
                        help="measure at this age in years (0: a newborn, every candidate pathway open)")
    args = parser.parse_args(argv)
    torch.set_num_threads(max(int(args.threads), 1))
    settings = FastSettings(layers=args.layers, budget=float(args.budget_mib) * 2 ** 20)
    for preset in args.preset or ["cpu", "6gb", "small-donor"]:
        cfg = dataclasses.replace(apply_preset(Config(), preset), modalities=parse_modalities(args.modalities))
        found = measure(cfg, moments=args.moments, age=args.age)
        print(f"{preset:12s} model {found['model_dim']:5d} memory {found['memory_dim']:5d}  "
              f"{len(found['traces'])} pathway traces  {found['bytes'] / 2**20:5.2f} MiB now, "
              f"{planned_bytes(cfg, settings, layers=False) / 2**20:5.2f} MiB at most  a moment "
              f"{1000 * found['moment_s']['median']:6.2f} ms (longest {1000 * found['moment_s']['longest']:6.2f}) "
              f"on {found['threads']} thread(s)")
        if args.layers == "none":
            continue
        plan = layer_plan(cfg, settings)
        cost = measure_layers(plan.layers, plan.rank, moments=max(min(int(args.moments), 16), 3))
        kernels = 40 * cost["groups"] + 6 * len(plan.layers)       # a write's per group; reads' and notes' per layer
        gpu = kernels * LAUNCH_S + cost["groups"] * SYNC_S + (cost["write_flops"] + cost["read_flops"]) / GPU_FLOPS
        print(f"{'':12s} every layer: {len(plan.layers)} traced ({len(plan.left_out)} left out), rank {plan.rank}, "
              f"{plan.held} held-out moments, {plan.bytes / 2**20:7.1f} MiB (budget "
              f"{plan.budget / 2**20:.0f} MiB); a moment's write {1000 * cost['write_s']:7.2f} ms in "
              f"{cost['groups']} groups, its reads {1000 * cost['read_s']:7.2f} ms a token here; reads add "
              f"{100 * cost['read_share']:.2f}% to the layers' arithmetic; on a GPU about {1000 * gpu:.1f} ms a moment "
              f"(estimated: {kernels} kernels)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
