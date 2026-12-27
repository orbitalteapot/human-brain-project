"""The objective audit: what each training objective asks of each part of the brain.

A training step sums some thirty objectives, each with a weight (``LifespanTrainer``'s
``objective_terms``: reconstruction, the world model, memory, the policy, speech, the
body, the self's heads ...). Whether a part of the brain learns a job depends on which of
them reach it, how hard, and whether they pull together. This measures that, on the
brain as it is, from the gradients themselves:

* **norm** — each objective's gradient norm, over the whole brain and in each region (the
  regions of the brain's map, by its own rule: ``brain_map.owner_map``, the shared lexicon
  its own part, the narrative cortex beside the brain);
* **share** — how much of a region's update each objective makes: its gradient's
  projection on the summed gradient, over the summed gradient's squared norm. The shares
  of a region sum to one; a negative share is an objective pulling against the rest
  there;
* **conflicts** — the cosine between two objectives' gradients over the whole brain, step
  by step, per kind of step (a lived stretch, a film, a text, speech: two objectives meet
  only within one). A negative cosine is a conflict: improving one worsens the other to
  first order (Yu et al. 2020, "Gradient surgery for multi-task learning", NeurIPS);
* **ablation** — the fork-run ablation: the same short training from the same saved
  brain, once with every objective and once without each in turn
  (``LifespanTrainer.objective_scale``), each probe of the lesion study run after
  (``brain/eval/lesion_probes.py``): what the brain fails to learn without it.

The gradients are measured at the brain's own weights, on steps it lives (``Capture``):
the step's named objectives are taken apart where the trainer optimizes them
(``_optimize``), each differentiated alone (``torch.autograd.grad``), and the step is then
taken, or not (``learn``). The norms are exact. The dot products behind the shares and
cosines are exact for a region of up to ``SAMPLE`` parameters and, in a larger one,
estimated on a fixed random sample of ``SAMPLE`` of its parameters, scaled to the whole
(an unbiased estimate of a dot product): the life's brain has billions.

It writes a ``measure`` row nightly (the ``objectives`` battery, ``brain/research/
batteries.py``, in the daily battery after the night), and ``scripts/objective_audit.py``
prints the table on the lesion study's tiny brain, with the ablation. docs/training.md
reads it.
"""

from __future__ import annotations

import contextlib
import math
import time
from collections import OrderedDict
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

#: Parameters of a region sampled for the dot products (all of them, in a smaller region).
SAMPLE = 1 << 18
#: A cosine below this is reported as a conflict.
CONFLICT = -0.05


# ------------------------------------------------------------------ regions
def regions_of(model: nn.Module, narrative: Optional[nn.Module] = None
               ) -> "OrderedDict[str, List[Tuple[str, nn.Parameter]]]":
    """``region -> [(name, parameter)]`` for every trainable parameter of ``model`` (and the
    narrative cortex beside it), by the brain map's own rule (``brain_map.owner_map``): a
    module belongs to the first region that holds it, the shared lexicon to itself."""
    from .lesions import _brain_map

    _, owners = _brain_map().owner_map(model, narrative if narrative is not None else nn.Module())
    out: "OrderedDict[str, List[Tuple[str, nn.Parameter]]]" = OrderedDict()
    seen = set()
    roots = [("", model)] + ([("narrative.", narrative)] if narrative is not None else [])
    for prefix, root in roots:
        for module_name, module in root.named_modules():
            region = owners.get(id(module))
            if region is None:
                region = "narrative" if prefix else (module_name.split(".")[0] or "brain")
            for name, parameter in module.named_parameters(recurse=False):
                if not parameter.requires_grad or id(parameter) in seen:
                    continue
                seen.add(id(parameter))
                full = f"{prefix}{module_name}.{name}" if module_name else f"{prefix}{name}"
                out.setdefault(region, []).append((full, parameter))
    return out


class Sample:
    """The fixed positions of each region's parameters the dot products are taken on: every
    position of a region of up to ``size`` parameters; otherwise ``size`` of them drawn once
    (seeded), weighted by ``numel / size`` so a sampled dot product estimates the whole."""

    def __init__(self, regions: "OrderedDict[str, List[Tuple[str, nn.Parameter]]]", size: int = SAMPLE,
                 seed: int = 0):
        generator = torch.Generator().manual_seed(seed)
        self.positions: Dict[int, Optional[torch.Tensor]] = {}
        self.weight: Dict[str, float] = {}
        for region, parameters in regions.items():
            total = sum(p.numel() for _, p in parameters)
            if total <= size:
                for _, p in parameters:
                    self.positions[id(p)] = None
                self.weight[region] = 1.0
                continue
            chosen = torch.randperm(total, generator=generator)[:size].sort().values
            at = 0
            for _, p in parameters:
                inside = chosen[(chosen >= at) & (chosen < at + p.numel())] - at
                self.positions[id(p)] = inside
                at += p.numel()
            self.weight[region] = total / float(size)

    def take(self, parameter: nn.Parameter, gradient: torch.Tensor) -> torch.Tensor:
        """The sampled entries of ``gradient`` (of ``parameter``), flat, float32, on the CPU."""
        flat = gradient.detach().reshape(-1)
        where = self.positions.get(id(parameter))
        if where is not None:
            flat = flat[where.to(flat.device)]
        return flat.float().cpu()


# ------------------------------------------------------------------ one step's gradients
def step_gradients(terms: Dict[str, torch.Tensor],
                   regions: "OrderedDict[str, List[Tuple[str, nn.Parameter]]]",
                   sample: Sample) -> Dict[str, Any]:
    """Each named objective of one step differentiated alone: per objective and region its
    squared gradient norm (exact), and per region the Gram matrix of the objectives'
    gradients (on ``sample``, scaled to the whole region)."""
    parameters = [p for members in regions.values() for _, p in members]
    region_of = {id(p): r for r, members in regions.items() for _, p in members}
    names = [n for n, t in terms.items() if torch.is_tensor(t) and t.requires_grad]
    squared: Dict[str, Dict[str, float]] = {}
    vectors: Dict[str, Dict[str, torch.Tensor]] = {}
    for name in names:
        grads = torch.autograd.grad(terms[name], parameters, retain_graph=True, allow_unused=True)
        per_region: Dict[str, float] = {}
        for p, g in zip(parameters, grads):
            if g is not None:
                region = region_of[id(p)]
                per_region[region] = per_region.get(region, 0.0) + float(g.detach().float().pow(2).sum())
        # Each region it reaches as one vector of the sampled positions, in the region's own
        # order, zero where a parameter took no gradient from it.
        pieces: Dict[str, List[torch.Tensor]] = {}
        for p, g in zip(parameters, grads):
            region = region_of[id(p)]
            if region in per_region:
                pieces.setdefault(region, []).append(sample.take(p, g if g is not None else torch.zeros_like(p)))
        squared[name] = per_region
        vectors[name] = {r: torch.cat(v) for r, v in pieces.items()}
    gram: Dict[str, Dict[Tuple[str, str], float]] = {}
    for region in regions:
        here = [n for n in names if region in vectors[n]]
        weight = sample.weight.get(region, 1.0)
        matrix: Dict[Tuple[str, str], float] = {}
        for i, a in enumerate(here):
            for b in here[i:]:
                matrix[(a, b)] = float(vectors[a][region] @ vectors[b][region]) * weight
        gram[region] = matrix
    return {"names": names, "squared": squared, "gram": gram,
            "values": {n: float(terms[n].detach().float()) for n in terms if torch.is_tensor(terms[n])}}


class Capture:
    """Within it, every training step of ``trainer`` is taken apart where it optimizes: each named
    objective's gradient measured (``step_gradients``), by the kind of step it was (``source``,
    set by ``step``). ``learn``: the step is then taken as always; otherwise nothing is learned
    (the gradients are cleared, the optimizer, the schedule and the slow copy left as they were)."""

    def __init__(self, trainer, learn: bool = False, sample: int = SAMPLE, seed: int = 0):
        self.trainer = trainer
        self.learn = learn
        self.regions = regions_of(trainer.model, getattr(trainer, "narrative", None))
        self.sample = Sample(self.regions, sample, seed)
        self.steps: List[Dict[str, Any]] = []
        self.source = "step"

    def step(self, source: str, run: Callable[[], Any]) -> Any:
        """``run()`` (one training step of kind ``source``), measured."""
        self.source = source
        return run()

    @contextlib.contextmanager
    def watching(self) -> Iterator["Capture"]:
        """Within: the trainer's steps measured (and learned from only with ``learn``); its own
        ``_optimize`` put back on the way out."""
        trainer = self.trainer
        optimize = trainer._optimize

        def measured(loss: torch.Tensor) -> float:
            terms = getattr(trainer, "objective_terms", None)
            if terms:
                found = step_gradients(terms, self.regions, self.sample)
                found["source"] = self.source
                self.steps.append(found)
            if self.learn:
                return optimize(loss)
            trainer.optimizer.zero_grad(set_to_none=True)
            return 0.0

        trainer._optimize = measured
        try:
            yield self
        finally:
            trainer._optimize = optimize

    def report(self) -> Dict[str, Any]:
        """The audit of the steps measured (``summarize``)."""
        return summarize(self.steps, {r: sum(p.numel() for _, p in m) for r, m in self.regions.items()})


# ------------------------------------------------------------------ the arithmetic
def summarize(steps: Sequence[Dict[str, Any]], sizes: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
    """The audit of measured steps:

    * ``objectives``: per objective, the steps it was in, its mean weighted value, its
      gradient norm over the brain (root mean square over its steps), its share of the whole
      brain's update, and per region its norm and share;
    * ``regions``: per region, the norm of the summed gradient and each objective's share;
    * ``conflicts``: per kind of step, every pair of objectives whose gradients' cosine over
      the brain is below ``CONFLICT``, most opposed first; ``cosines`` all of them.
    """
    norms: Dict[str, Dict[str, float]] = {}
    counts: Dict[str, int] = {}
    values: Dict[str, List[float]] = {}
    regions: List[str] = []
    # Summed over the steps: each region's Gram matrix (for the shares), and per kind of step
    # the whole brain's (for the cosines).
    region_gram: Dict[str, Dict[Tuple[str, str], float]] = {}
    brain_gram: Dict[str, Dict[Tuple[str, str], float]] = {}
    for step in steps:
        for name in step["names"]:
            counts[name] = counts.get(name, 0) + 1
            for region, value in step["squared"][name].items():
                norms.setdefault(name, {})[region] = norms.get(name, {}).get(region, 0.0) + value
                if region not in regions:
                    regions.append(region)
        for name, value in step["values"].items():
            values.setdefault(name, []).append(value)
        whole = brain_gram.setdefault(step["source"], {})
        for region, matrix in step["gram"].items():
            into = region_gram.setdefault(region, {})
            for pair, value in matrix.items():
                into[pair] = into.get(pair, 0.0) + value
                whole[pair] = whole.get(pair, 0.0) + value

    def dot(matrix, a, b):
        return matrix.get((a, b), matrix.get((b, a), 0.0))

    def shares(matrix, names) -> Dict[str, float]:
        total = sum(dot(matrix, a, b) for a in names for b in names)
        if total <= 0.0:
            return {n: 0.0 for n in names}
        return {a: sum(dot(matrix, a, b) for b in names) / total for a in names}

    names = sorted(counts, key=lambda n: -sum(norms.get(n, {}).values()))
    per_region: Dict[str, Dict[str, Any]] = {}
    for region in regions:
        matrix = region_gram.get(region, {})
        here = [n for n in names if (n, n) in matrix]
        total = sum(dot(matrix, a, b) for a in here for b in here)
        per_region[region] = {"norm": math.sqrt(max(total, 0.0) / max(len(steps), 1)),
                              "share": shares(matrix, here),
                              "parameters": (sizes or {}).get(region)}
    # The whole brain's share: each objective's projection on the summed gradient, over all
    # regions (the sum over regions of the dot products).
    whole: Dict[Tuple[str, str], float] = {}
    for matrix in region_gram.values():
        for pair, value in matrix.items():
            whole[pair] = whole.get(pair, 0.0) + value
    brain_share = shares(whole, names)
    objectives: Dict[str, Dict[str, Any]] = {}
    for name in names:
        n = max(counts[name], 1)
        by_region = {r: {"norm": math.sqrt(v / n), "share": per_region[r]["share"].get(name, 0.0)}
                     for r, v in sorted(norms.get(name, {}).items(), key=lambda kv: -kv[1])}
        objectives[name] = {
            "steps": counts[name],
            "value": sum(values.get(name, [0.0])) / max(len(values.get(name, [])), 1),
            "norm": math.sqrt(sum(norms.get(name, {}).values()) / n),
            "share": brain_share.get(name, 0.0),
            "regions": by_region,
        }
    cosines: Dict[str, List[Dict[str, Any]]] = {}
    conflicts: Dict[str, List[Dict[str, Any]]] = {}
    for source, matrix in brain_gram.items():
        here = sorted({a for pair in matrix for a in pair})
        rows = []
        for i, a in enumerate(here):
            for b in here[i + 1:]:
                aa, bb = dot(matrix, a, a), dot(matrix, b, b)
                if aa <= 0.0 or bb <= 0.0:
                    continue
                rows.append({"a": a, "b": b, "cosine": dot(matrix, a, b) / math.sqrt(aa * bb)})
        rows.sort(key=lambda r: r["cosine"])
        cosines[source] = rows
        conflicts[source] = [r for r in rows if r["cosine"] < CONFLICT]
    return {"steps": len(steps), "sources": sorted({s["source"] for s in steps}),
            "objectives": objectives, "regions": per_region, "cosines": cosines, "conflicts": conflicts}


# ------------------------------------------------------------------ the fork-run ablation
def ablation(make: Callable[[], Tuple[Any, Callable[[], Dict[str, Any]]]], objectives: Sequence[str],
             rounds: int, measure: Callable[[Any], Dict[str, float]],
             log: Callable[[str], None] = print) -> Dict[str, Any]:
    """Each objective dropped in turn from the same short training: ``make()`` gives a trainer
    forked from the same saved brain and a function that trains it one round; ``measure(trainer)``
    scores it afterwards (the probes, by name). A baseline with every objective runs first. Per
    objective: what each measure scored without it, less the baseline (negative: it was needed
    for that), and the mean value of every objective over the last half of the rounds (the
    ablated one's too: whether it worsens once nothing trains it)."""
    def run(dropped: Optional[str]) -> Dict[str, Any]:
        trainer, train_round = make()
        if dropped is not None:
            trainer.objective_scale = {dropped: 0.0}
        seen: Dict[str, List[float]] = {}
        optimize = trainer._optimize

        def watched(loss):
            terms = getattr(trainer, "objective_terms", None) or {}
            for name, value in terms.items():
                if torch.is_tensor(value):
                    seen.setdefault(name, []).append(float(value.detach().float()))
            return optimize(loss)

        trainer._optimize = watched
        try:
            for _ in range(rounds):
                train_round()
        finally:
            trainer._optimize = optimize
        late = {n: sum(v[len(v) // 2:]) / max(len(v) - len(v) // 2, 1) for n, v in seen.items()}
        return {"measures": measure(trainer), "losses": late}

    started = time.time()
    baseline = run(None)
    log(f"  ablation baseline: {time.time() - started:.0f}s")
    out: Dict[str, Any] = {"rounds": rounds, "baseline": baseline, "dropped": {}}
    for name in objectives:
        began = time.time()
        got = run(name)
        out["dropped"][name] = {
            **got,
            "change": {k: (v - baseline["measures"][k]) if v is not None and baseline["measures"].get(k) is not None
                       else None for k, v in got["measures"].items()},
        }
        log(f"  without {name}: {time.time() - began:.0f}s")
    return out


# ------------------------------------------------------------------ the table
def lines(report: Dict[str, Any], regions: Optional[Sequence[str]] = None, top: int = 4) -> List[str]:
    """The audit as text: per objective its value, norm, share of the brain's update and the
    regions it reaches most (their share of that region's update); per region its update's
    norm and the objectives that make it; the conflicts."""
    out = [f"objective audit: {report['steps']} steps ({', '.join(report['sources'])})", "",
           f"{'objective':26s} {'steps':>5s} {'value':>9s} {'norm':>9s} {'share':>7s}  where (norm, share of the region)"]
    for name, o in report["objectives"].items():
        where = "; ".join(f"{r} {v['norm']:.2g} ({v['share']:+.2f})"
                          for r, v in list(o["regions"].items())[:top])
        out.append(f"{name:26s} {o['steps']:5d} {o['value']:9.4f} {o['norm']:9.3g} {o['share']:+7.3f}  {where}")
    out += ["", f"{'region':22s} {'params':>9s} {'norm':>9s}  objectives (share of its update)"]
    chosen = regions or list(report["regions"])
    for region in chosen:
        r = report["regions"].get(region)
        if r is None:
            continue
        ranked = sorted(r["share"].items(), key=lambda kv: -abs(kv[1]))[:top + 2]
        parts = ", ".join(f"{n} {s:+.2f}" for n, s in ranked)
        out.append(f"{region:22s} {r.get('parameters') or 0:9d} {r['norm']:9.3g}  {parts}")
    for source, rows in report["conflicts"].items():
        if rows:
            out += ["", f"conflicts in {source} steps (cosine < {CONFLICT}):"]
            out += [f"  {r['a']} / {r['b']}: {r['cosine']:+.2f}" for r in rows[:12]]
    return out


def summary(report: Dict[str, Any], top: int = 5) -> Dict[str, Any]:
    """The audit at a glance, for a ``measure`` row's summary: the objectives that make most of
    the brain's update, the strongest conflicts, and per region of the self the objective that
    makes most of its update."""
    objectives = report.get("objectives") or {}
    ranked = sorted(objectives.items(), key=lambda kv: -abs(kv[1]["share"]))[:top]
    conflicts = sorted((dict(r, source=s) for s, rows in (report.get("conflicts") or {}).items() for r in rows),
                       key=lambda r: r["cosine"])[:top]
    lead = {}
    for region, r in (report.get("regions") or {}).items():
        if r["share"]:
            name, share = max(r["share"].items(), key=lambda kv: kv[1])
            lead[region] = f"{name} {share:+.2f}"
    return {"steps": report.get("steps"),
            "largest": {n: round(o["share"], 3) for n, o in ranked},
            "conflicts": [f"{c['a']} / {c['b']} {c['cosine']:+.2f} ({c['source']})" for c in conflicts],
            "leads": lead}
