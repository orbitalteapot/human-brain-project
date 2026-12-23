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
adulthood — and the total stays within a parameter budget.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn

Pair = Tuple[str, str]


def key(source: str, target: str) -> str:
    return f"{source}->{target}"


def unkey(name: str) -> Pair:
    source, target = name.split("->")
    return source, target


class Pathway(nn.Module):
    """A delayed, low-rank connection; silent at birth."""

    def __init__(self, source_dim: int, target_dim: int, rank: int):
        super().__init__()
        self.norm = nn.LayerNorm(source_dim)
        self.down = nn.Linear(source_dim, rank, bias=False)
        self.up = nn.Linear(rank, target_dim, bias=False)
        nn.init.normal_(self.down.weight, std=source_dim ** -0.5)
        nn.init.zeros_(self.up.weight)          # born silent: the brain computes what it did

    def forward(self, activity: torch.Tensor) -> torch.Tensor:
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
        age = min(max(age, 0.0), 1.0)
        return max(int(round(self.grow_early + (self.grow_late - self.grow_early) * age)), 0)

    def prune_floor(self, age: float) -> float:
        start, end = self.adolescence
        t = min(max((age - start) / max(end - start, 1e-9), 0.0), 1.0)
        return self.prune_floor_early + (self.prune_floor_late - self.prune_floor_early) * t


@dataclass
class Event:
    kind: str                    # "formed" | "pruned"
    pathway: str
    step: int
    score: float
    age: float


class Connectome(nn.Module):
    """Every potential pathway's promise, and the pathways that formed."""

    def __init__(self, sources: Dict[str, int], targets: Dict[str, int],
                 anatomy: Iterable[Pair] = (), rank: int = 64, sketch: int = 32,
                 momentum: float = 0.99, threshold: float = 3.0, min_evidence: int = 50,
                 mature_after: int = 500, max_pathways: int = 32,
                 schedule: Optional[Schedule] = None, seed: int = 0):
        super().__init__()
        self.sources = dict(sources)
        self.targets = dict(targets)
        self.anatomy: Set[Pair] = set(anatomy)
        self.rank, self.sketch = rank, sketch
        self.momentum, self.threshold = momentum, threshold
        self.min_evidence, self.mature_after = min_evidence, mature_after
        self.max_pathways = max_pathways
        self.schedule = schedule or Schedule()
        self.pathways = nn.ModuleDict()
        self.candidates: List[str] = [key(s, t) for s in self.sources for t in self.targets
                                      if s != t and (s, t) not in self.anatomy]
        generator = torch.Generator().manual_seed(seed)
        # Fixed random sketches (Rademacher), saved with the brain so scores mean the
        # same thing after a restart.
        for name, dim in {**{f"s_{k}": v for k, v in self.sources.items()},
                          **{f"t_{k}": v for k, v in self.targets.items()}}.items():
            signs = torch.randint(0, 2, (dim, sketch), generator=generator).float() * 2 - 1
            self.register_buffer(f"sketch_{name}", signs / math.sqrt(sketch))
        n = len(self.candidates)
        self.register_buffer("cross", torch.zeros(n, sketch, sketch))   # E[(R_t g)(R_s s)^T]
        self.register_buffer("cross_null", torch.zeros(n, sketch, sketch))   # rows shifted
        self.register_buffer("source_power", torch.zeros(len(self.sources)))
        self.register_buffer("target_power", torch.zeros(len(self.targets)))
        self.register_buffer("evidence", torch.zeros(n))
        self.contribution: Dict[str, float] = {}      # EMA of |out| / |target input|
        self._last: Dict[str, torch.Tensor] = {}      # each pathway's output size, last use
        self.born: Dict[str, int] = {}
        self.events: List[Event] = []
        self._source_index = {s: i for i, s in enumerate(self.sources)}
        self._target_index = {t: i for i, t in enumerate(self.targets)}
        self._candidate_index = {c: i for i, c in enumerate(self.candidates)}

    # ------------------------------------------------------------------ use
    def afferent(self, previous: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """What the formed pathways add to each target, from last moment's activity."""
        out: Dict[str, torch.Tensor] = {}
        for name, pathway in self.pathways.items():
            source, target = unkey(name)
            activity = previous.get(source)
            if activity is None:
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

    # ------------------------------------------------------------- evidence
    @torch.no_grad()
    def observe(self, activity: Dict[str, torch.Tensor], errors: Dict[str, torch.Tensor]) -> None:
        """One batch of evidence: last moment's source activity and the gradient the
        losses put on each target's input this moment (both ``[batch, dim]``)."""
        sketched_s = {s: activity[s].detach().float() @ getattr(self, f"sketch_s_{s}").to(activity[s].device)
                      for s in self.sources if s in activity}
        sketched_t = {t: errors[t].detach().float() @ getattr(self, f"sketch_t_{t}").to(errors[t].device)
                      for t in self.targets if t in errors}
        m = self.momentum
        for s, value in sketched_s.items():
            i = self._source_index[s]
            self.source_power[i] = m * self.source_power[i] + (1 - m) * value.pow(2).sum(-1).mean().cpu()
        for t, value in sketched_t.items():
            i = self._target_index[t]
            self.target_power[i] = m * self.target_power[i] + (1 - m) * value.pow(2).sum(-1).mean().cpu()
        for name, index in self._candidate_index.items():
            source, target = unkey(name)
            if source not in sketched_s or target not in sketched_t or name in self.pathways:
                continue
            g, s = sketched_t[target], sketched_s[source]
            if g.shape[0] != s.shape[0] or g.shape[0] < 2:
                continue
            outer = (g.unsqueeze(-1) * s.unsqueeze(-2)).mean(0).cpu()
            null = (g.unsqueeze(-1) * s.roll(1, dims=0).unsqueeze(-2)).mean(0).cpu()
            self.cross[index] = m * self.cross[index] + (1 - m) * outer
            self.cross_null[index] = m * self.cross_null[index] + (1 - m) * null
            self.evidence[index] += 1

    def scores(self) -> Dict[str, float]:
        """Evidence for each candidate, as signal over noise: about 1 when the source's
        activity is unrelated to the target's error, large when a connection would help."""
        out = {}
        for name, index in self._candidate_index.items():
            if name in self.pathways or float(self.evidence[index]) < self.min_evidence:
                continue
            noise = float(self.cross_null[index].norm())
            if noise <= 0:
                continue
            out[name] = float(self.cross[index].norm()) / noise
        return out

    # --------------------------------------------------------------- change
    def grow(self, step: int, age: float) -> List[str]:
        """Form the most promising pathways this check allows. Returns their names."""
        room = min(self.schedule.growth(age), self.max_pathways - len(self.pathways))
        if room <= 0:
            return []
        ranked = sorted(((score, name) for name, score in self.scores().items()
                         if score >= self.threshold), reverse=True)
        formed = []
        for score, name in ranked[:room]:
            source, target = unkey(name)
            reference = next(iter(self.parameters()), None)
            pathway = Pathway(self.sources[source], self.targets[target], self.rank)
            if reference is not None:
                pathway = pathway.to(device=reference.device)
            self.pathways[name] = pathway
            self.born[name] = step
            self.contribution[name] = 0.0
            self.events.append(Event("formed", name, step, score, age))
            formed.append(name)
        return formed

    def prune(self, step: int, age: float) -> List[str]:
        """Remove mature pathways that still contribute almost nothing."""
        floor = self.schedule.prune_floor(age)
        gone = []
        for name in list(self.pathways):
            if step - self.born.get(name, step) < self.mature_after:
                continue
            if self.contribution.get(name, 0.0) < floor:
                del self.pathways[name]
                index = self._candidate_index[name]
                self.cross[index].zero_()
                self.cross_null[index].zero_()
                self.evidence[index] = 0
                self.events.append(Event("pruned", name, step, self.contribution.pop(name, 0.0), age))
                self.born.pop(name, None)
                gone.append(name)
        return gone

    # ---------------------------------------------------------------- state
    def state(self) -> Dict[str, object]:
        """What is not in the state dict: which pathways exist, their ages, the history."""
        return {"pathways": list(self.pathways), "born": dict(self.born),
                "contribution": dict(self.contribution),
                "events": [e.__dict__ for e in self.events[-500:]]}

    def load_state(self, state: Dict[str, object]) -> None:
        """Recreate the formed pathways (before their weights are loaded)."""
        for name in state.get("pathways", []):
            source, target = unkey(name)
            if source in self.sources and target in self.targets and name not in self.pathways:
                self.pathways[name] = Pathway(self.sources[source], self.targets[target], self.rank)
        self.born = {k: int(v) for k, v in dict(state.get("born") or {}).items() if k in self.pathways}
        self.contribution = {k: float(v) for k, v in dict(state.get("contribution") or {}).items()
                             if k in self.pathways}
        self.events = [Event(**e) for e in state.get("events", [])]

    def describe(self, limit: int = 12) -> str:
        lines = [f"Connections it formed: {len(self.pathways)} of at most {self.max_pathways}"]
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
