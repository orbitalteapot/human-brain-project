"""The connectome: the brain forms new connections between its regions, and prunes them.

The regions were wired by hand — senses to thalamus to workspace, memory to choosing —
and learning could only change the strength of connections that already existed. A
brain does more: it grows new pathways where they would help and removes the ones that
are never used, most in childhood, and the pruning sharpens in adolescence. This
module gives the brain that structural plasticity at the level of regions.

**A pathway** carries the source region's activity from the *previous* moment into the
target region's input — a long-range connection with a delay, so nothing it adds can
make a loop within a moment. It is a low-rank projection (source → rank → target) whose
output weights start at **zero**: at birth it changes nothing the brain computes, and it
only comes to matter as learning gives it a use.

**Where to grow** is measured, not guessed. For every candidate pair not yet connected,
the connectome keeps a running estimate of how well the source's activity lines up with
the target's error signal (the gradient of the losses with respect to the target's
input). That alignment is exactly the gradient a new linear connection from source to
target would receive at zero — how much it would reduce the loss per unit of weight —
the criterion sparse training uses to decide where a synapse should grow (RigL), here
lifted to whole regions. It is computed on small random sketches of both signals (a
few dozen numbers each), so tracking every candidate costs almost nothing.

Both signals are taken relative to their running means first: what a pathway can
use is how the source *varies with* the target's error, and two signals that are each
mostly a constant offset would otherwise look related through their means alone.
Whether that estimate is *evidence* is judged against its own noise floor: the same
running estimate is kept with the batch rows shifted by one, which pairs each error
with an unrelated moment's activity — the same scales, no relation. The score is the
ratio of the two (signal to noise, about 1 for an unrelated pair whatever the regions'
sizes), and a pathway forms only when it is several times above chance.

**Pruning.** A pathway whose output stays a negligible fraction of its target's input
once it is old enough to have learned is removed, its weights and optimizer state with
it. A pathway the anatomy already provides is never a candidate.

**Development.** How many pathways may form per check, and how strict pruning is, follow
the developmental clock: exuberant early, selective in adolescence, conservative in
adulthood. No count caps the total (``max_pathways`` 0, the default): every candidate the
evidence supports may form, and what they cost is the memory budget's to refuse
(``brain/growth/regions.py``'s ``pathway`` measures it where the night grows one).

**In the brain** (``for_brain``): the sources are per-moment summaries of what each
region did — vision's slots, hearing, reading, the workspace, memory's readout, the
narrative, the cerebellum's prediction, the self's tokens, the basal ganglia's choice
and value, the hypothalamus' drive change — and the targets are additive inputs: the
senses' top-down context, the thalamic relay, the hippocampus' input, the cerebellum's
input, the basal ganglia's, the hypothalamus', the self's tokens and the state language
production speaks from. ``Wiring`` is one moment's use of it inside ``Brain.encode``;
``Probe`` gathers the evidence during a training step. What a brain has formed is in
its state dict (each pathway's weights and the step it formed at), so every loader that
reads the weights recreates the pathways first (``recreate``).
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from typing import Dict, Iterable, Iterator, List, Optional, Set, Tuple

import torch
import torch.nn as nn

Pair = Tuple[str, str]


def key(source: str, target: str) -> str:
    """A pathway's name: ``source->target``."""
    return f"{source}->{target}"


def unkey(name: str) -> Pair:
    """The ``(source, target)`` a pathway's name stands for."""
    source, target = name.split("->")
    return source, target


class Pathway(nn.Module):
    """A delayed, low-rank connection; silent at birth."""

    def __init__(self, source_dim: int, target_dim: int, rank: int, born: int = 0):
        super().__init__()
        self.norm = nn.LayerNorm(source_dim)
        self.down = nn.Linear(source_dim, rank, bias=False)
        self.up = nn.Linear(rank, target_dim, bias=False)
        nn.init.normal_(self.down.weight, std=source_dim ** -0.5)
        nn.init.zeros_(self.up.weight)          # born silent: the brain computes what it did
        # The step it formed at, saved with its weights: an integer, so no cast of the
        # brain to a lower precision can round it.
        self.register_buffer("born", torch.tensor(int(born), dtype=torch.long))

    def forward(self, activity: torch.Tensor) -> torch.Tensor:
        """What the pathway adds to its target, ``(..., target_dim)``, from the source's previous-moment
        ``activity`` ``(..., source_dim)``: normed, down to its rank, back up. Zero until it has
        learned."""
        return self.up(self.down(self.norm(activity)))


@dataclass
class Schedule:
    """How much may grow and how strict pruning is, by developmental age (0..1)."""

    grow_early: int = 4          # pathways per check in childhood
    grow_late: int = 1           # in adulthood
    prune_floor_early: float = 0.002   # contribution below which a mature pathway goes
    prune_floor_late: float = 0.01
    adolescence: Tuple[float, float] = (0.35, 0.6)   # where pruning sharpens

    def growth(self, age: float) -> int:
        """How many pathways may form per check at developmental ``age`` (clamped to 0..1)."""
        age = min(max(age, 0.0), 1.0)
        return max(int(round(self.grow_early + (self.grow_late - self.grow_early) * age)), 0)

    def prune_floor(self, age: float) -> float:
        """The contribution below which a mature pathway is pruned at ``age``: the early floor before
        adolescence, the late one after it, and a linear ramp between."""
        start, end = self.adolescence
        t = min(max((age - start) / max(end - start, 1e-9), 0.0), 1.0)
        return self.prune_floor_early + (self.prune_floor_late - self.prune_floor_early) * t


@dataclass
class Event:
    """One change to its connections, for the history: a pathway formed, pruned or undone, at which
    step and age, with the score that decided it (evidence over chance when formed, its
    contribution otherwise)."""

    kind: str                    # "formed" | "pruned" | "undone"
    pathway: str
    step: int
    score: float
    age: float


# The running statistics: always float32, whatever precision the brain is cast to — a
# 0.99 running mean held in bf16 cannot move.
_STATISTICS = ("cross", "cross_null", "source_power", "target_power", "evidence",
               "source_mean", "target_mean", "source_seen", "target_seen")


class Connectome(nn.Module):
    """Every potential pathway's promise, and the pathways that formed."""

    def __init__(self, sources: Dict[str, int], targets: Dict[str, int],
                 anatomy: Iterable[Pair] = (), rank: int = 64, sketch: int = 32,
                 momentum: float = 0.99, threshold: float = 3.0, min_evidence: int = 50,
                 mature_after: int = 500, max_pathways: int = 0,
                 schedule: Optional[Schedule] = None, seed: int = 0,
                 min_measured: int = 10):
        super().__init__()
        self.sources = dict(sources)
        self.targets = dict(targets)
        self.anatomy: Set[Pair] = set(anatomy)
        self.rank, self.sketch = rank, sketch
        self.momentum, self.threshold = momentum, threshold
        self.min_evidence, self.mature_after = min_evidence, mature_after
        self.min_measured = min_measured
        self.max_pathways = max_pathways
        self.schedule = schedule or Schedule()
        self.pathways = nn.ModuleDict()
        self.candidates: List[str] = [key(s, t) for s in self.sources for t in self.targets
                                      if s != t and (s, t) not in self.anatomy]
        generator = torch.Generator().manual_seed(seed)
        # Fixed random sketches (Rademacher), the same at every construction from the
        # seed, so scores mean the same thing after a restart without being saved. Made
        # on the CPU with their own generator: building a connectome draws nothing from
        # the global random stream, so a brain with one is initialised exactly as a
        # brain without one.
        for name, dim in {**{f"s_{k}": v for k, v in self.sources.items()},
                          **{f"t_{k}": v for k, v in self.targets.items()}}.items():
            signs = torch.randint(0, 2, (dim, sketch), generator=generator, device="cpu").float() * 2 - 1
            self.register_buffer(f"sketch_{name}", signs / math.sqrt(sketch), persistent=False)
        # The running evidence: a record of its life, not something it computes with,
        # so it is saved in ``state()`` (the checkpoint's "connectome" record) rather
        # than with the weights — and an undone round, which restores the weights,
        # keeps what was observed.
        n = len(self.candidates)
        statistics = {
            "cross": torch.zeros(n, sketch, sketch),              # E[(R_t g)(R_s s)^T]
            "cross_null": torch.zeros(n, sketch, sketch),         # rows shifted
            "source_power": torch.zeros(len(self.sources)),
            "target_power": torch.zeros(len(self.targets)),
            "evidence": torch.zeros(n),
            "source_mean": torch.zeros(len(self.sources), sketch),
            "target_mean": torch.zeros(len(self.targets), sketch),
            "source_seen": torch.zeros(len(self.sources)),
            "target_seen": torch.zeros(len(self.targets)),
        }
        for name, value in statistics.items():
            self.register_buffer(name, value, persistent=False)
        self.contribution: Dict[str, float] = {}      # EMA of |out| / |target input|
        self.measured: Dict[str, int] = {}            # how often that was measured
        self._last: Dict[str, torch.Tensor] = {}      # each pathway's output size, last use
        self._silent: Set[str] = set()
        self.events: List[Event] = []
        self._source_index = {s: i for i, s in enumerate(self.sources)}
        self._target_index = {t: i for i, t in enumerate(self.targets)}
        self._candidate_index = {c: i for i, c in enumerate(self.candidates)}

    def _apply(self, fn, *args, **kwargs):
        super()._apply(fn, *args, **kwargs)
        for name in _STATISTICS + tuple(b for b in self._buffers if b.startswith("sketch_")):
            buffer = self._buffers.get(name)
            if buffer is not None and buffer.is_floating_point() and buffer.dtype != torch.float32:
                self._buffers[name] = buffer.float()
        return self

    # --------------------------------------------------------------- record
    @property
    def born(self) -> Dict[str, int]:
        """The step each formed pathway formed at."""
        return {name: int(pathway.born) for name, pathway in self.pathways.items()}

    def rank_for(self, source: str, target: str) -> int:
        """The rank of a pathway from ``source`` to ``target``: ``rank``, capped by both widths."""
        return max(1, min(self.rank, self.sources[source], self.targets[target]))

    def _new(self, name: str, step: int = 0, dtype: Optional[torch.dtype] = None) -> Pathway:
        source, target = unkey(name)
        pathway = Pathway(self.sources[source], self.targets[target],
                          self.rank_for(source, target), born=step)
        return pathway.to(device=self.evidence.device, dtype=dtype or torch.get_default_dtype())

    def sources_used(self) -> Set[str]:
        """The sources some formed pathway reads, silenced ones aside: the summaries the next moment
        needs from this one."""
        return {unkey(name)[0] for name in self.pathways if name not in self._silent}

    @contextlib.contextmanager
    def silenced(self, names: Iterable[str]) -> Iterator[None]:
        """These pathways carry nothing while inside — the lesion that measures what
        each one does."""
        before = set(self._silent)
        self._silent |= set(names)
        try:
            yield
        finally:
            self._silent = before

    # ------------------------------------------------------------------ use
    def afferent(self, previous: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """What the formed pathways add to each target, from last moment's activity."""
        out: Dict[str, torch.Tensor] = {}
        for name, pathway in self.pathways.items():
            if name in self._silent:
                continue
            source, target = unkey(name)
            activity = previous.get(source) if previous else None
            if activity is None or activity.shape[-1] != self.sources[source]:
                continue
            added = pathway(activity.to(pathway.down.weight.dtype))
            self._last[name] = added.detach().float().norm(dim=-1).mean()
            out[target] = added if target not in out else out[target] + added
        return out

    def note_contribution(self, inputs: Dict[str, torch.Tensor]) -> None:
        """How much each pathway moved its target last use, relative to the target's
        own input there — the number pruning reads."""
        with torch.no_grad():
            for name in self.pathways:
                source, target = unkey(name)
                if target not in inputs or name not in self._last:
                    continue
                scale = inputs[target].detach().float().norm(dim=-1).mean().clamp_min(1e-6)
                ratio = float(self._last[name] / scale)
                previous = self.contribution.get(name, ratio)
                self.contribution[name] = self.momentum * previous + (1 - self.momentum) * ratio
                self.measured[name] = self.measured.get(name, 0) + 1

    # ------------------------------------------------------------- evidence
    @torch.no_grad()
    def observe(self, activity: Dict[str, torch.Tensor], errors: Dict[str, torch.Tensor]) -> None:
        """One batch of evidence: last moment's source activity and the gradient the
        losses put on each target's input this moment (both ``[batch, dim]``).

        Every candidate is updated at once: the sketched errors of all targets against
        the sketched activity of all sources is one batched outer product."""
        device = self.cross.device
        sketched_s = {s: activity[s].detach().float().to(device) @ getattr(self, f"sketch_s_{s}")
                      for s in self.sources
                      if activity.get(s) is not None and activity[s].shape[-1] == self.sources[s]}
        sketched_t = {t: errors[t].detach().float().to(device) @ getattr(self, f"sketch_t_{t}")
                      for t in self.targets
                      if errors.get(t) is not None and errors[t].shape[-1] == self.targets[t]}
        m = self.momentum
        for s, value in sketched_s.items():
            i = self._source_index[s]
            self.source_power[i] = m * self.source_power[i] + (1 - m) * value.pow(2).sum(-1).mean()
            sketched_s[s] = value - self._running_mean(self.source_mean, self.source_seen, i, value)
        for t, value in sketched_t.items():
            i = self._target_index[t]
            self.target_power[i] = m * self.target_power[i] + (1 - m) * value.pow(2).sum(-1).mean()
            sketched_t[t] = value - self._running_mean(self.target_mean, self.target_seen, i, value)
        rows = {value.shape[0] for value in [*sketched_s.values(), *sketched_t.values()]}
        if len(rows) != 1 or rows.pop() < 2:
            return
        s_names, t_names = list(sketched_s), list(sketched_t)
        s_at = {s: i for i, s in enumerate(s_names)}
        t_at = {t: i for i, t in enumerate(t_names)}
        chosen, s_pick, t_pick = [], [], []
        for name, index in self._candidate_index.items():
            source, target = unkey(name)
            if source in s_at and target in t_at and name not in self.pathways:
                chosen.append(index)
                s_pick.append(s_at[source])
                t_pick.append(t_at[target])
        if not chosen:
            return
        g = torch.stack([sketched_t[t] for t in t_names])                 # [T, B, k]
        a = torch.stack([sketched_s[s] for s in s_names])                 # [S, B, k]
        batch = g.shape[1]
        outer = torch.einsum("tbi,sbj->tsij", g, a) / batch
        null = torch.einsum("tbi,sbj->tsij", g, a.roll(1, dims=1)) / batch
        index = torch.tensor(chosen, device=device)
        t_pick_ = torch.tensor(t_pick, device=device)
        s_pick_ = torch.tensor(s_pick, device=device)
        self.cross[index] = m * self.cross[index] + (1 - m) * outer[t_pick_, s_pick_]
        self.cross_null[index] = m * self.cross_null[index] + (1 - m) * null[t_pick_, s_pick_]
        self.evidence[index] += 1

    def _running_mean(self, means: torch.Tensor, seen: torch.Tensor, i: int,
                      value: torch.Tensor) -> torch.Tensor:
        """Fold this batch into a signal's running mean; the mean so far, corrected
        for starting at zero."""
        m = self.momentum
        means[i] = m * means[i] + (1 - m) * value.mean(dim=0)
        seen[i] += 1
        return means[i] / (1 - m ** float(seen[i]))

    def scores(self) -> Dict[str, float]:
        """Evidence for each candidate, as signal over noise: about 1 when the source's
        activity is unrelated to the target's error, large when a connection would help."""
        if not self.candidates:
            return {}
        signal = self.cross.flatten(1).norm(dim=1).tolist()
        noise = self.cross_null.flatten(1).norm(dim=1).tolist()
        seen = self.evidence.tolist()
        out = {}
        for name, index in self._candidate_index.items():
            if name in self.pathways or seen[index] < self.min_evidence or noise[index] <= 0:
                continue
            out[name] = signal[index] / noise[index]
        return out

    # --------------------------------------------------------------- change
    def grow(self, step: int, age: float, dtype: Optional[torch.dtype] = None,
             among: Optional[Iterable[str]] = None) -> List[str]:
        """Form the most promising pathways this check allows (only ``among`` these
        candidates, when given). Returns their names."""
        room = self.schedule.growth(age)
        if self.max_pathways > 0:                 # a cap only where one was asked for (none by default)
            room = min(room, self.max_pathways - len(self.pathways))
        if room <= 0:
            return []
        allowed = None if among is None else set(among)
        ranked = sorted(((score, name) for name, score in self.scores().items()
                         if score >= self.threshold and (allowed is None or name in allowed)),
                        reverse=True)
        return [self.add(name, step, age, score, dtype) for score, name in ranked[:room]]

    def add(self, name: str, step: int, age: float, score: float = 0.0,
            dtype: Optional[torch.dtype] = None) -> str:
        """Form one pathway (silent), whatever its evidence — ``grow`` chooses by it."""
        if name not in self._candidate_index:
            raise ValueError(f"{name} is not a candidate: the anatomy already connects "
                             f"those regions, or one of them is not a region here")
        self.pathways[name] = self._new(name, step, dtype)
        self.contribution[name] = 0.0
        self.measured[name] = 0
        self.events.append(Event("formed", name, step, score, age))
        return name

    def remove(self, name: str, step: int, age: float, kind: str = "pruned") -> None:
        """Take a pathway out; its evidence starts again from nothing, so it forms again
        only on new evidence."""
        del self.pathways[name]
        index = self._candidate_index[name]
        self.cross[index].zero_()
        self.cross_null[index].zero_()
        self.evidence[index] = 0
        self.events.append(Event(kind, name, step, self.contribution.pop(name, 0.0), age))
        self.measured.pop(name, None)
        self._last.pop(name, None)

    def prunable(self, step: int, age: float) -> List[str]:
        """Mature pathways, measured often enough to judge, that still contribute almost
        nothing."""
        floor = self.schedule.prune_floor(age)
        born = self.born
        return [name for name in self.pathways
                if step - born.get(name, step) >= self.mature_after
                and self.measured.get(name, 0) >= self.min_measured
                and self.contribution.get(name, 0.0) < floor]

    def prune(self, step: int, age: float) -> List[str]:
        """Remove mature pathways that still contribute almost nothing."""
        gone = self.prunable(step, age)
        for name in gone:
            self.remove(name, step, age, "pruned")
        return gone

    # ---------------------------------------------------------------- state
    def state(self) -> Dict[str, object]:
        """What is not in the state dict: which pathways exist (in order), their
        measured contribution, the history, and the running evidence."""
        return {"pathways": list(self.pathways), "born": self.born,
                "contribution": dict(self.contribution), "measured": dict(self.measured),
                "events": [e.__dict__ for e in self.events[-500:]],
                "statistics": {**{name: getattr(self, name).detach().cpu().clone()
                                  for name in _STATISTICS},
                               "names": {"candidates": list(self.candidates),
                                         "sources": list(self.sources),
                                         "targets": list(self.targets)}}}

    _ROWS = {"cross": "candidates", "cross_null": "candidates", "evidence": "candidates",
             "source_power": "sources", "source_mean": "sources", "source_seen": "sources",
             "target_power": "targets", "target_mean": "targets", "target_seen": "targets"}

    def load_statistics(self, statistics: Dict[str, torch.Tensor]) -> None:
        """The running evidence from ``state()``, row by row by name: a brain that gained
        or lost a sense keeps the evidence of every candidate it still has, and a new
        one starts from nothing."""
        statistics = statistics or {}
        names = statistics.get("names") or {}
        mine = {"candidates": self.candidates, "sources": list(self.sources),
                "targets": list(self.targets)}
        for name in _STATISTICS:
            value, buffer = statistics.get(name), getattr(self, name)
            if not torch.is_tensor(value):
                continue
            theirs = names.get(self._ROWS[name])
            if theirs is None:                    # no names saved: only an exact fit
                if value.shape == buffer.shape:
                    buffer.copy_(value.to(buffer.device, buffer.dtype))
                continue
            at = {row: i for i, row in enumerate(theirs)}
            for i, row in enumerate(mine[self._ROWS[name]]):
                if row in at and value.shape[1:] == buffer.shape[1:]:
                    buffer[i] = value[at[row]].to(buffer.device, buffer.dtype)

    def load_state(self, state: Dict[str, object], dtype: Optional[torch.dtype] = None) -> None:
        """Recreate the formed pathways (before their weights are loaded)."""
        born = dict(state.get("born") or {})
        for name in state.get("pathways", []):
            if name in self._candidate_index and name not in self.pathways:
                self.pathways[name] = self._new(name, int(born.get(name, 0)), dtype)
        for name, step in born.items():
            if name in self.pathways:
                self.pathways[name].born.fill_(int(step))
        self.contribution = {k: float(v) for k, v in dict(state.get("contribution") or {}).items()
                             if k in self.pathways}
        measured = dict(state.get("measured") or {})
        self.measured = {k: int(measured.get(k, self.min_measured if k in self.contribution else 0))
                         for k in self.pathways}
        self.events = [Event(**e) for e in state.get("events", [])]
        self.load_statistics(state.get("statistics") or {})

    def describe(self, limit: int = 12) -> str:
        """Its connections as text: each formed pathway with when it formed and what it contributes, the
        three most promising candidates, and the last ``limit`` events."""
        lines = [f"Connections it formed: {len(self.pathways)}"
                 + (f" of at most {self.max_pathways}" if self.max_pathways > 0 else
                    f" of {len(self.candidates)} it could (no cap: the evidence and the budget decide)")]
        for name in self.pathways:
            lines.append(f"  {name:32s} since step {self.born.get(name, 0):>7,}  "
                         f"contribution {self.contribution.get(name, 0.0):.4f}")
        ranked = sorted(self.scores().items(), key=lambda kv: -kv[1])[:3]
        if ranked:
            lines.append("  most promising not yet formed (evidence x chance): "
                         + ", ".join(f"{n} ({s:.1f})" for n, s in ranked))
        for event in self.events[-limit:]:
            lines.append(f"  [{event.kind}] {event.pathway} at step {event.step:,} "
                         f"(age {event.age:.2f}, {'evidence x chance' if event.kind == 'formed' else 'contribution'} "
                         f"{event.score:.3f})")
        return "\n".join(lines)


# =========================================================================== the brain
#: Each source: a summary of what a region did this moment, ``[B, dim]``.
SOURCE_REGIONS: Dict[str, str] = {
    "vision": "visual_cortex",          # its object slots, averaged
    "hearing": "auditory_cortex",       # what it heard, summarised
    "reading": "language_cortex",       # what it read (absent while reading is gated)
    "workspace": "prefrontal_cortex",   # the workspace's readout
    "memory": "hippocampus",            # memory's readout
    "narrative": "hippocampus",         # the slow timescale (held beside memory)
    "prediction": "cerebellum",         # what it expects next
    "self": "insula",                   # its own state, as the workspace perceives it
    "choice": "basal_ganglia",          # action logits and value
    "drives": "hypothalamus",           # the drive change and the progress it expects
    # >>> embodiment (a brain made with ``scene`` only)
    "scene": "scene_cortex",            # what it sees of the world, summarised
    "body": "motor_cortex",             # the efference copy of the action it last sent
    # <<< embodiment
}
#: Each target: an input a pathway adds to, and the region(s) it enters.
TARGET_REGIONS: Dict[str, Tuple[str, ...]] = {
    "senses": ("visual_cortex", "auditory_cortex"),   # the top-down context they perceive in
    "thalamus": ("thalamus",),                       # the relay into the workspace
    "hippocampus": ("hippocampus",),                 # what memory is updated from
    "cerebellum": ("cerebellum",),                   # what prediction runs on
    "basal_ganglia": ("basal_ganglia",),             # what choosing runs on
    "hypothalamus": ("hypothalamus",),               # what regulation runs on
    "self": ("insula",),                             # its state's tokens in the workspace
    "production": ("language_production",),          # the state it speaks from
    "motor": ("motor_cortex",),                       # embodiment: the state it acts from
}
#: The wiring ``Brain.encode`` and the self-loop already have: never a candidate. Pairs
#: within one region are excluded too.
ANATOMY: Tuple[Pair, ...] = (
    ("vision", "thalamus"), ("hearing", "thalamus"),        # the senses' gain (not reading:
                                                            # words take no gain, so a
                                                            # pathway there may form)
    ("self", "thalamus"),                                   # interoception is relayed
    ("memory", "senses"), ("narrative", "senses"), ("self", "senses"),   # top-down context
    ("workspace", "hippocampus"),
    ("workspace", "cerebellum"), ("memory", "cerebellum"),
    ("workspace", "basal_ganglia"), ("memory", "basal_ganglia"), ("self", "basal_ganglia"),
    ("memory", "hypothalamus"),
    ("workspace", "self"), ("drives", "self"), ("prediction", "self"), ("choice", "self"),
    ("workspace", "production"), ("memory", "production"), ("narrative", "production"),
)


# >>> embodiment: a body's wiring (``brain/embodiment/``): the scene and the efference
# copy enter the workspace, the workspace and memory drive the motor cortex, and the
# efference copy goes to the cerebellum.
EMBODIED_ANATOMY: Tuple[Pair, ...] = (
    ("scene", "thalamus"), ("body", "thalamus"), ("workspace", "motor"), ("memory", "motor"),
    ("scene", "motor"), ("body", "cerebellum"),
)
# <<< embodiment


def anatomy() -> Set[Pair]:
    """Existing wiring plus every pair inside one region."""
    pairs = set(ANATOMY) | set(EMBODIED_ANATOMY)                     # embodiment
    for source, region in SOURCE_REGIONS.items():
        for target, regions in TARGET_REGIONS.items():
            if region in regions:
                pairs.add((source, target))
    return pairs


def senses_of(cfg) -> Tuple[bool, bool]:
    """Whether the brain ``cfg`` describes sees and hears. A brain made without a sense
    (``cfg.modalities``) has no region for it, so it is neither a source nor fed."""
    modalities = getattr(cfg, "modalities", None)
    if modalities is None:
        return True, True
    return "vision" in modalities, "hearing" in modalities


def source_dims(cfg) -> Dict[str, int]:
    """The width of each region's per-moment summary a pathway can read from, for the brain ``cfg``
    describes: the senses it has, reading, the workspace, memory, narrative, prediction, the self,
    its choice (with the value) and its drives (with the change), and a body's scene when it has
    one."""
    width = cfg.model_dim
    sees, hears = senses_of(cfg)
    dims = {"vision": width, "hearing": width, "reading": width, "workspace": width,
            "memory": width, "narrative": width, "prediction": width, "self": width,
            "choice": cfg.action_dim + 1, "drives": cfg.drive_dim + 1}
    if not sees:
        del dims["vision"]
    if not hears:
        del dims["hearing"]
    if _embodied(cfg):                                                  # embodiment
        dims.update({"scene": width, "body": width})
    return dims


def _embodied(cfg) -> bool:                                             # embodiment
    return "scene" in (getattr(cfg, "modalities", None) or ())


def target_dims(cfg) -> Dict[str, int]:
    """The width of each input a pathway can add to, for the brain ``cfg`` describes: the senses'
    top-down context (when it has a sense), the thalamic relay, the hippocampus, cerebellum, basal
    ganglia, hypothalamus, the self, the state language production speaks from, and a body's motor
    cortex when it has one."""
    width, memory = cfg.model_dim, cfg.memory_dim
    sees, hears = senses_of(cfg)
    dims = {"senses": width, "thalamus": width, "hippocampus": width, "cerebellum": memory,
            "basal_ganglia": memory, "hypothalamus": memory, "self": width,
            "production": width}
    if not (sees or hears):          # the context senses perceive in: none to perceive
        del dims["senses"]
    if _embodied(cfg):                                                  # embodiment
        dims["motor"] = width
    return dims


def for_brain(cfg) -> Optional[Connectome]:
    """The brain's connectome, or None when ``cfg.connectome`` is off."""
    if not getattr(cfg, "connectome", True):
        return None
    return Connectome(source_dims(cfg), target_dims(cfg), anatomy(),
                      rank=int(getattr(cfg, "connectome_rank", 64)),
                      max_pathways=int(getattr(cfg, "connectome_max_pathways", 0) or 0))


def brain_dtype(model: nn.Module) -> torch.dtype:
    """The precision a new pathway is made in: the workspace's."""
    region = getattr(model, "prefrontal_cortex", None)
    reference = next(iter(region.parameters()), None) if region is not None else None
    return reference.dtype if reference is not None else torch.get_default_dtype()


def recreate(model: nn.Module, state_dict: Dict[str, torch.Tensor]) -> List[str]:
    """Form, in ``model``, the pathways ``state_dict`` holds weights for and the model
    does not have yet, in the order they are stored — so loading the weights finds
    them. Returns the names made. A model without a connectome makes none."""
    connectome = getattr(model, "connectome", None)
    if not isinstance(connectome, Connectome):
        return []
    prefix = "connectome.pathways."
    made: List[str] = []
    for name in state_dict:
        if not name.startswith(prefix):
            continue
        pathway = name[len(prefix):].split(".", 1)[0]
        if pathway in connectome.pathways or pathway not in connectome._candidate_index:
            continue
        connectome.pathways[pathway] = connectome._new(pathway, 0, brain_dtype(model))
        made.append(pathway)
    return made


# ------------------------------------------------------------- one moment, in encode
class Probe:
    """Evidence for one training step: each moment's target-input gradients, paired
    with the previous moment's source activity that arrived at that moment.

    Installed on the brain (``brain._connectome_probe``) for the length of a step. Each
    moment with a previous one opens a slot; a view of every target's input is tapped
    so the backward pass leaves the gradient there — the values the brain computes are
    untouched. ``measure`` also notes how much each formed pathway contributed."""

    def __init__(self, evidence: bool = True, measure: bool = True):
        self.evidence, self.measure = evidence, measure
        self.pairs: List[Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]] = []
        self.tapped: List[torch.Tensor] = []

    @property
    def gathering(self) -> bool:
        """Whether this step gathers evidence: it was asked to, and gradients are being computed."""
        return self.evidence and torch.is_grad_enabled()

    def moment(self, previous: Optional[Dict[str, torch.Tensor]]) -> Optional[Dict[str, torch.Tensor]]:
        """Open this moment's slot when it gathers evidence and there was a previous moment: the previous
        moment's sources (detached) are paired with the dict the target gradients will be written
        into, which is returned. None otherwise."""
        if not self.gathering or not previous:
            return None
        errors: Dict[str, torch.Tensor] = {}
        self.pairs.append(({k: v.detach() for k, v in previous.items()}, errors))
        return errors

    def tap(self, errors: Dict[str, torch.Tensor], name: str, x: torch.Tensor) -> torch.Tensor:
        """``x`` as a view whose gradient, in the backward pass, is added into ``errors[name]`` (summed
        over tokens for a token set, so it matches a per-moment source). The value is unchanged; an
        ``x`` without a gradient is returned as it is."""
        if not x.requires_grad:
            return x
        x = x.view_as(x)

        def hook(grad, errors=errors, name=name):
            g = grad.detach().float()
            if g.dim() == 3:                 # a token set: the gradient a broadcast input gets
                g = g.sum(dim=1)
            errors[name] = g + errors[name] if name in errors else g

        x.register_hook(hook)
        self.tapped.append(x)
        return x

    def observe(self, connectome: Connectome) -> int:
        """Hand what the backward pass left to the connectome. Returns the moments."""
        used = 0
        for activity, errors in self.pairs:
            if errors:
                connectome.observe(activity, errors)
                used += 1
        self.pairs.clear()
        self.tapped.clear()
        return used


class Wiring:
    """One moment of the connectome inside ``Brain.encode``: what the formed pathways
    carry in from the previous moment, the taps that gather evidence, and this moment's
    sources for the next."""

    def __init__(self, connectome: Connectome, previous, probe: Optional[Probe], training: bool,
                 fast=None):
        self.connectome = connectome
        self.added = connectome.afferent(previous) if previous and connectome.pathways else {}
        self.probe = probe
        self.gathering = probe is not None and probe.gathering
        self.errors = probe.moment(previous) if probe is not None else None
        self.measure = probe.measure if probe is not None else not training
        self.own: Dict[str, torch.Tensor] = {}
        # >>> fast connections (brain/plasticity.py): what the day's traces add, and the targets'
        # inputs as the anatomy gave them, for the traces to learn from at the moment's end
        self.fast, self.previous = fast, previous
        self.fast_added = fast.afferent(previous) if fast is not None else {}
        self.fast_reads = fast.targets_read if fast is not None else set()
        self.fast_inputs: Dict[str, torch.Tensor] = {}
        # <<< fast connections

    @staticmethod
    def begin(brain, previous, fast=None) -> Optional["Wiring"]:
        """None when nothing is formed, nothing is measured and no fast connections are given (the
        living session's, ``brain/plasticity.py``): the moment is then computed exactly as it always
        was."""
        connectome = getattr(brain, "connectome", None)
        if connectome is None:
            return None
        probe = getattr(brain, "_connectome_probe", None)
        fast = fast if fast is not None and getattr(fast, "active", False) else None   # fast connections
        if not connectome.pathways and (probe is None or not probe.gathering) and fast is None:
            return None
        return Wiring(connectome, previous, probe, brain.training, fast)

    def wants(self, target: str) -> bool:
        """Whether ``target``'s input must pass through ``into``: a pathway adds to it, its gradient
        is being gathered, or the day's fast connections read or add to it."""
        return target in self.added or self.errors is not None or target in self.fast_reads

    def into(self, target: str, x: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        """``x`` as ``target`` receives it: plus what the pathways into it carry (and what the day's
        fast connections into it carry)."""
        if x is None or target not in self.connectome.targets:
            return x
        if target in self.fast_reads:                                    # fast connections
            self.fast_inputs[target] = x
        added = self.added.get(target)
        if added is not None:
            self.own[target] = x
            x = x + (added.unsqueeze(1) if x.dim() == 3 else added).to(x.dtype)
        fast = self.fast_added.get(target)                               # fast connections
        if fast is not None:
            x = x + (fast.unsqueeze(1) if x.dim() == 3 else fast).to(device=x.device, dtype=x.dtype)
        if self.errors is not None:
            x = self.probe.tap(self.errors, target, x)
        return x

    def finish(self, brain, output: Dict[str, torch.Tensor], *, seen, heard, reading,
               narrative, self_tokens, new_memory, choice_input, unavailable=()) -> None:
        """The inputs read outside ``encode`` (prediction, speaking, choosing), and this
        moment's sources for the next."""
        cerebellum = self.into("cerebellum", new_memory) if self.wants("cerebellum") else new_memory
        if cerebellum is not new_memory:
            output["cerebellum_input"] = cerebellum
        latent = output["memory_latent"]
        production = self.into("production", latent) if self.wants("production") else latent
        if production is not latent:
            output["production_state"] = production
        if choice_input is not new_memory:
            output["choice_input"] = choice_input
        if "scene_things" in output and self.wants("motor"):           # embodiment
            output["motor_input"] = self.into("motor", latent)
        needed = self.connectome.sources_used()
        if self.gathering:
            needed = set(self.connectome.sources)
        if self.fast is not None:                                        # fast connections
            needed = set(needed) | self.fast.sources_read
        if needed:
            output["sources"] = moment_sources(
                brain, needed, seen=seen, heard=heard, reading=reading, narrative=narrative,
                self_tokens=self_tokens, output=output, cerebellum=cerebellum,
                unavailable=unavailable, graph=self.connectome.sources_used())
        if self.measure and self.own:
            self.connectome.note_contribution(self.own)
        if self.fast is not None:                                        # fast connections: it learns
            self.fast.moment(self.previous, self.fast_inputs, output)


def moment_sources(brain, needed: Set[str], *, seen, heard, reading, narrative, self_tokens,
                   output, cerebellum, unavailable=(), graph: Set[str] = frozenset()
                   ) -> Dict[str, torch.Tensor]:
    """This moment's summary of each region in ``needed``. A sense that did not work this
    moment is absent, not zero. Sources no formed pathway reads (only measured) are
    computed without a graph."""
    gone = set(unavailable or ())
    workspace = output["workspace"]
    out: Dict[str, torch.Tensor] = {}
    if "vision" in needed and "vision" not in gone and seen is not None:
        out["vision"] = seen["slots_mean"].mean(dim=1)
    if "hearing" in needed and "hearing" not in gone and heard is not None:
        out["hearing"] = heard["latent"]
    if "reading" in needed and reading is not None:
        out["reading"] = reading
    if "workspace" in needed:
        out["workspace"] = workspace
    if "memory" in needed:
        out["memory"] = output["memory_latent"]
    if "narrative" in needed and narrative is not None:
        out["narrative"] = narrative
    if "self" in needed and self_tokens is not None:
        out["self"] = self_tokens.mean(dim=1)
    if "choice" in needed:
        out["choice"] = torch.cat([output["action_logits"], output["value"].unsqueeze(-1)],
                                  dim=-1).to(workspace.dtype)
    if "drives" in needed:
        out["drives"] = torch.cat([output["drive_delta"],
                                   output["expected_progress"].unsqueeze(-1)], dim=-1).to(workspace.dtype)
    if "prediction" in needed:
        with torch.set_grad_enabled(torch.is_grad_enabled() and "prediction" in graph):
            out["prediction"] = brain.cerebellum.predict_next_passive(cerebellum)
    # >>> embodiment: a moment without a world has neither
    if "scene" in needed and "scene" in output:
        out["scene"] = output["scene"]
    if "body" in needed and "scene_efference" in output:
        out["body"] = output["scene_efference"]
    # <<< embodiment
    return {k: v if k in graph else v.detach() for k, v in out.items()}
