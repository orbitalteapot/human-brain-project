"""Which sense trains where — computed from the body, not configured.

``plan_placement(body, cfg)`` reads only what each part of the body measured about
itself (``brain/selfhood/body.py``): its GPUs' memory, whether its owner lends the GPU,
its measured throughput where it has one, whether it is usable now. A part's name is
never read — two parts with the same measurements get the same answer whatever they
are called. What each sense costs is measured too (``region_costs``): parameters
counted on the meta device, forward compute counted with PyTorch's FLOP counter at
two small widths with the run's real token counts and extrapolated to the run's width,
training state from the optimizer's bytes per parameter, activations from the
measured per-window figure the presets are built on.

The rule:

* **the core stays here** — workspace, memory, self, choosing, prediction, drives,
  thalamus, brainstem, association, curiosity, reading and speaking;
* **heaviest sense first** (by forward compute), to the **strongest part that can hold
  it** — strongest by measured throughput where every candidate measured one, else by
  GPU memory — one sense per part, never a part without a GPU lent to training, never
  a part that is not usable now;
* where this machine and the part both measured their throughput, the sense moves only
  if the step gets faster: the step becomes the slower of the two sides rather than
  their sum;
* otherwise it stays here, with the reason.

The owner can override any of it: ``--place vision=<device>``, ``--place
hearing=local``. A core region cannot be placed anywhere but here.
"""

from __future__ import annotations

import dataclasses
import functools
import json
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional

from ..regions import senses

LOCAL = "local"
GIB = float(1 << 30)
#: A part keeps this share of its GPU memory free, as the presets do.
HEADROOM = 0.2
#: Measured per-window activation memory of the whole brain at width 1152 in bf16 with
#: gradient checkpointing, scaling as width**0.6 (``brain/config.py``'s presets).
ACTIVATION_PER_WINDOW = 161e6
CORE = ("prefrontal_cortex", "hippocampus", "basal_ganglia",
        "cerebellum", "hypothalamus", "thalamus", "brainstem", "association",
        "inquiry", "language_cortex", "language_production",
        # The self's regions and its cortex stay with the core (docs/brain-anatomy.md).
        "insula", "amygdala", "anterior_cingulate", "parietal", "temporoparietal",
        "self_cortex", "default_mode", "vta", "locus_coeruleus", "basal_forebrain")
CORE_WORDS = ("workspace", "memory", "self", "choosing", "prediction", "drives",
              "thalamus", "brainstem", "association", "curiosity", "reading", "speaking")


def _count_text(count: int) -> str:
    return f"{count / 1e9:.2f}B" if count >= 1e8 else f"{count / 1e6:.1f}M"


@dataclass(frozen=True)
class RegionCost:
    """What one part of the brain (a sense, or the core) costs to train: its parameters,
    training-state bytes, activation bytes at the run's batch, forward FLOPs per window
    and sample, and its share of a media step's forward compute."""

    region: str
    parameters: int
    state_bytes: float
    activation_bytes: float
    flops: float                      # forward, per window per sample
    share: float                      # of a media step's forward compute

    windows_per_row: int = 1         # the sequence length

    @property
    def needs(self) -> float:
        """Bytes it needs on the part that trains it: its training state and
        its activations."""
        return self.state_bytes + self.activation_bytes

    @property
    def needs_recomputing(self) -> float:
        """With ``recompute``: the state and one window's activations (twice, for the
        window being recomputed and the one being run)."""
        return self.state_bytes + 2.0 * self.activation_bytes / max(self.windows_per_row, 1)


@dataclass(frozen=True)
class Placement:
    """Where one sense trains (a part's name, or ``LOCAL``), why, whether the
    owner forced it with ``--place``, and whether it recomputes its activations
    there to fit."""

    region: str
    part: str                         # a part's name, or LOCAL
    reason: str
    forced: bool = False
    recompute: bool = False


@dataclass
class Plan:
    """The whole placement: where each sense goes, what each part of the brain costs,
    the batch and windows it was planned for, this machine's memory, and notes for
    the owner."""

    placements: Dict[str, Placement]
    costs: Dict[str, RegionCost]
    batch: int
    windows: int
    local_memory: Optional[float] = None
    notes: List[str] = field(default_factory=list)

    def remote(self) -> Dict[str, str]:
        """The senses placed on other parts, by part name."""
        return {r: p.part for r, p in self.placements.items() if p.part != LOCAL}

    def recompute(self) -> Dict[str, bool]:
        """For each sense placed on another part, whether it recomputes its
        activations there."""
        return {r: p.recompute for r, p in self.placements.items() if p.part != LOCAL}

    def fallback_rows(self, region: str) -> int:
        """Media rows a step can take once ``region`` is back on this machine."""
        core, cost = self.costs["core"], self.costs[region]
        if self.local_memory:
            budget = self.local_memory * (1 - HEADROOM) - core.state_bytes - cost.state_bytes
            per_row = (core.activation_bytes + cost.activation_bytes) / max(self.batch, 1)
            rows = int(budget // per_row) if per_row > 0 else self.batch
        else:
            # Without a measured memory: keep the activations this machine held.
            rows = int(self.batch * core.share / max(core.share + cost.share, 1e-9))
        return max(1, min(self.batch, rows))

    def describe(self) -> List[str]:
        """The plan in lines for the owner: the core, then each sense, where and why."""
        lines = ["Placement (from what each part measured; the core stays here):"]
        core = self.costs.get("core")
        if core is not None:
            lines.append(f"  core            → this machine: {', '.join(CORE_WORDS)} · "
                         f"{_count_text(core.parameters)} parameters, "
                         f"{core.share:.0%} of forward compute")
        for region in senses.SENSES:
            placement = self.placements.get(region)
            if placement is None:
                continue
            where = "this machine" if placement.part == LOCAL else placement.part
            tag = " (owner's --place)" if placement.forced else ""
            lines.append(f"  {senses.SHORT[region]:<15} → {where}{tag}: {placement.reason}")
        lines.extend(f"  note: {note}" for note in self.notes)
        return lines


# ------------------------------------------------------------------ the costs
def _count(cfg) -> Dict[str, int]:
    """Parameters of each of the brain's top-level parts (and the narrative cortex),
    counted on the meta device. A parameter shared between parts (the tied embedding) is
    counted once, taken off ``language_production``."""
    import torch

    from ..brain import Brain
    from ..memory import NarrativeCortex

    with torch.device("meta"), torch.random.fork_rng(devices=[]):
        brain = Brain(cfg)
        narrative = NarrativeCortex(cfg)
    counts = {name: sum(p.numel() for p in module.parameters())
              for name, module in brain.named_children()}
    seen = set()
    shared = 0
    for module in brain.children():                  # tied embeddings count once
        for param in module.parameters():
            if id(param) in seen:
                shared += param.numel()
            seen.add(id(param))
    counts["language_production"] -= shared
    counts["narrative"] = sum(p.numel() for p in narrative.parameters())
    return counts


def _flops_at(cfg, width: int) -> Dict[str, float]:
    """Forward FLOPs per window per sample at ``width``, with ``cfg``'s token counts."""
    import torch
    from torch.utils.flop_counter import FlopCounterMode

    from ..brain import Brain

    heads = max(1, width // 64)
    small = dataclasses.replace(cfg, model_dim=width, memory_dim=width + width // 4,
                                transformer_heads=heads, kv_heads=None, dropout=0.0,
                                param_dtype="fp32", gradient_checkpointing=False,
                                identity_dim=min(cfg.identity_dim, width))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        brain = Brain(small)
        brain.train()
        video = torch.rand(1, small.video_frames, 3, small.image_size, small.image_size)
        audio = torch.randn(1, small.audio_samples) * 0.1
        text = torch.randint(1, 200, (1, small.text_tokens))
        counted = {}
        # Only the senses the brain is made with (``brain/modalities.py``).
        video = video if brain.visual_cortex is not None else None
        audio = audio if brain.auditory_cortex is not None else None
        if video is not None:
            with FlopCounterMode(display=False) as counter:
                brain.visual_cortex(video, decode=True)
            counted[senses.VISION] = counter.get_total_flops()
        if audio is not None:
            with FlopCounterMode(display=False) as counter:
                brain.auditory_cortex(audio)
            counted[senses.HEARING] = counter.get_total_flops()
        with FlopCounterMode(display=False) as counter:
            out = brain.encode(
                video=video, audio=audio, text=text,
                sensors=torch.zeros(1, small.sensor_dim),
                telemetry=torch.zeros(1, small.telemetry_dim),
                drives=torch.zeros(1, small.drive_dim), age_fraction=torch.zeros(1, 1),
                language_gate=torch.ones(1, 1), memory=brain.initial_memory(1, torch.device("cpu")))
            brain.language_production.describe_terms(
                out["memory_latent"], text, torch.ones(1, dtype=torch.bool),
                context=out["workspace_tokens"])
        total = counter.get_total_flops()
    counted["core"] = max(total - sum(counted.values()), 0.0)
    return counted


@functools.lru_cache(maxsize=8)
def _flops(cfg_json: str) -> Dict[str, float]:
    """Forward FLOPs per window per sample of each sense and of the core at the
    run's width, from two measurements (``_flops_at`` at widths 128 and 256)
    fitted as ``a d^2 + b d``. Cached by the config's JSON, since a measurement
    builds two brains."""
    from ..config import Config

    cfg = Config(**json.loads(cfg_json))
    low, high = _flops_at(cfg, 128), _flops_at(cfg, 256)
    width = float(cfg.model_dim)
    out = {}
    for key in low:
        # f(d) = a d^2 + b d through the two measurements: projections grow with the
        # square of the width, attention scores and norms with the width.
        a = (high[key] / 256.0 - low[key] / 128.0) / 128.0
        b = low[key] / 128.0 - a * 128.0
        out[key] = max(a * width * width + b * width, 0.0)
    return out


def region_costs(cfg, batch: int, eight_bit: Optional[bool] = None) -> Dict[str, RegionCost]:
    """What vision, hearing and the core each cost at this config and batch."""
    from ..hardware import optimizer_state_bytes

    counts = _count(cfg)
    flops = _flops(json.dumps(dataclasses.asdict(cfg), sort_keys=True))
    eight = cfg.use_8bit_optimizer if eight_bit is None else eight_bit
    windows = batch * cfg.sequence_length
    per_window = ACTIVATION_PER_WINDOW * (cfg.model_dim / 1152.0) ** 0.6 \
        * (2.0 if cfg.param_dtype == "fp32" else 1.0)
    total = sum(flops.values()) or 1.0
    out = {}
    for region in senses.SENSES:
        if region not in flops:          # made without it: nothing to place
            continue
        share = flops[region] / total
        out[region] = RegionCost(
            region=region, parameters=counts[region],
            state_bytes=counts[region] * optimizer_state_bytes(eight, cfg.param_dtype, 1.0),
            activation_bytes=per_window * windows * share,
            flops=flops[region], share=share, windows_per_row=cfg.sequence_length)
    core_params = sum(v for k, v in counts.items() if k not in senses.SENSES)
    out["core"] = RegionCost(
        region="core", parameters=core_params,
        state_bytes=core_params * optimizer_state_bytes(eight, cfg.param_dtype),
        activation_bytes=per_window * windows * flops["core"] / total,
        flops=flops["core"], share=flops["core"] / total, windows_per_row=cfg.sequence_length)
    return out


# ------------------------------------------------------------------ the plan
def _largest_gpu(part) -> float:
    if not part.gpu_allowed:
        return 0.0
    return float(max((memory or 0 for _, memory in part.gpus), default=0))


def _throughput(part) -> Optional[float]:
    value = getattr(part, "throughput", None)
    return float(value) if value else None


def parse_overrides(pairs: Optional[Iterable[str]]) -> Dict[str, str]:
    """``--place region=device`` / ``--place region=local`` into {region: target}."""
    out: Dict[str, str] = {}
    for pair in pairs or ():
        region, sep, target = str(pair).partition("=")
        region, target = region.strip(), target.strip()
        if not sep or not region or not target:
            raise ValueError(f"--place {pair!r}: expected region=device or region=local")
        key = region.lower()
        if key in CORE or key in CORE_WORDS or key == "core":
            raise ValueError(f"--place {pair!r}: {region} is part of the core, which "
                             f"always stays on the coordinator")
        out[senses.canonical(key)] = LOCAL if target.lower() in ("local", "here") else target
    return out


def plan_placement(body, cfg, overrides: Optional[Dict[str, str]] = None,
                   batch: int = 1, costs: Optional[Dict[str, RegionCost]] = None) -> Plan:
    """Assign each sense to a part of ``body`` (or keep it here), with the reasons."""
    overrides = dict(overrides or {})
    costs = costs or region_costs(cfg, batch)
    parts = list(body.parts())
    here = next((p for p in parts if p.local), None)
    others = [p for p in parts if not p.local]
    plan = Plan(placements={}, costs=costs, batch=batch,
                windows=batch * cfg.sequence_length,
                local_memory=(_largest_gpu(here) or None) if here is not None else None)
    taken: set = set()
    here_speed = _throughput(here) if here is not None else None
    # The work that stays here grows as senses stay; start with the core.
    staying = costs["core"].flops

    ordered = sorted((r for r in senses.SENSES if r in costs),
                     key=lambda r: costs[r].flops, reverse=True)
    for region in ordered:
        cost = costs[region]
        about = (f"{_count_text(cost.parameters)} parameters, {cost.share:.0%} of forward "
                 f"compute, needs ~{cost.needs / GIB:.1f} GiB "
                 f"({cost.state_bytes / GIB:.1f} state + {cost.activation_bytes / GIB:.1f} "
                 f"activations at {plan.windows} windows/step)")
        forced = overrides.get(region)
        if forced is not None:
            if forced == LOCAL:
                plan.placements[region] = Placement(region, LOCAL, about, forced=True)
                staying += cost.flops
                continue
            part = next((p for p in others if p.name == forced), None)
            if part is None:
                plan.notes.append(f"--place {senses.SHORT[region]}={forced}: no such part "
                                  f"is known yet; it is used when it connects")
            elif _largest_gpu(part) * (1 - HEADROOM) < cost.needs_recomputing:
                plan.notes.append(f"--place {senses.SHORT[region]}={forced}: its largest "
                                  f"lent GPU ({_largest_gpu(part) / GIB:.0f} GiB) looks too "
                                  f"small for ~{cost.needs / GIB:.1f} GiB")
            recompute = part is not None and \
                _largest_gpu(part) * (1 - HEADROOM) < cost.needs
            plan.placements[region] = Placement(region, forced, about, forced=True,
                                                recompute=recompute)
            taken.add(forced)
            continue

        def room(part) -> float:
            return _largest_gpu(part) * (1 - HEADROOM)

        free = [p for p in others if p.usable and p.name not in taken]
        whole = [p for p in free if room(p) >= cost.needs]
        replaying = [p for p in free if room(p) >= cost.needs_recomputing]
        candidates, recompute = (whole, False) if whole else (replaying, True)
        if not candidates:
            lent = [p for p in others if p.usable and _largest_gpu(p) > 0]
            why = ("no usable part has a GPU lent to training" if not lent else
                   f"no free part's GPU holds it, even keeping one window's activations "
                   f"at a time (~{cost.needs_recomputing / GIB:.1f} GiB; largest lent: "
                   f"{max(_largest_gpu(p) for p in lent) / GIB:.0f} GiB)")
            plan.placements[region] = Placement(region, LOCAL, f"{about}; {why}")
            staying += cost.flops
            continue
        measured = all(_throughput(p) for p in candidates)
        best = max(candidates, key=(lambda p: _throughput(p)) if measured
                   else (lambda p: _largest_gpu(p)))
        speed = _throughput(best)
        # Training is ~3 forward passes; recomputing each window adds a fourth.
        work = cost.flops * (4.0 / 3.0 if recompute else 1.0)
        gpu = f"its GPU has {_largest_gpu(best) / GIB:.0f} GiB"
        if recompute:
            gpu += (f" — enough with one window's activations at a time "
                    f"(~{cost.needs_recomputing / GIB:.1f} GiB; each window's forward is "
                    f"run again in its backward, +1/3 of this sense's compute)")
        if speed and here_speed:
            alone = (staying + cost.flops) / here_speed
            apart = max(staying / here_speed, work / speed)
            if apart >= alone:
                plan.placements[region] = Placement(
                    region, LOCAL, f"{about}; the strongest part that holds it measured "
                    f"{speed:.1f} TFLOPS against this machine's {here_speed:.1f}, so the "
                    f"step would not get faster there")
                staying += cost.flops
                continue
            why = (f"{gpu}; measured {speed:.1f} TFLOPS against this machine's "
                   f"{here_speed:.1f}: step ~{apart / alone:.0%} of its time here")
        elif speed:
            why = f"{gpu}; measured {speed:.1f} TFLOPS (this machine's throughput not measured)"
        else:
            why = f"{gpu}, the most of any free part (throughput not measured)"
        plan.placements[region] = Placement(region, best.name, f"{about}; {why}",
                                            recompute=recompute)
        taken.add(best.name)
    return plan


def body_with_throughput(local_caps: Optional[dict], device=None):
    """This machine's body schema with its throughput measured on ``device``."""
    import torch

    from ..selfhood.body import Body
    from .host import measure_throughput

    caps = dict(local_caps or {})
    if not caps:
        from ..selfhood.body import probe_here

        caps = probe_here()
    target = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    caps["throughput"] = {"tflops": measure_throughput(
        target, torch.bfloat16 if target.type == "cuda" else torch.float32),
        "device": str(target)}
    return Body(local=caps)
