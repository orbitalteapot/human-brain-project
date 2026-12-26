"""Region-parallel training, held equal to the single-machine step.

The claim (docs/region-parallel.md): with a sense trained apart from the core — in this
process behind an interface that exchanges only token tensors and their gradients,
exactly as the network does — a training step computes the same loss and the same
gradient on every parameter as the single-machine step, **except** through the one
documented path: the top-down context given to the split-off sense is detached, so no
gradient flows back through it into whatever produced it.

The tests make the exception explicit rather than loosening the comparison:

* the loss and every reported objective are identical;
* every parameter *not* upstream of that context has the single-machine gradient;
* every parameter upstream of it has exactly the gradient of the single-machine step
  with that context detached — and at least the context's own producers differ from
  the single-machine step, so the path is real and is what was cut;
* with both senses split off, the affect gain head — whose only outlet is that context
  — receives no gradient at all.
"""

from __future__ import annotations

import dataclasses

import pytest
import torch

from brain.brain import Brain
from brain.config import Config
from brain.curriculum import Curriculum
from brain.regionparallel import wire
from brain.regionparallel.regionset import LOCAL_HARNESS, RegionSet
from brain.training import LifespanTrainer

ROWS, WINDOWS = 4, 3


def tiny(deterministic: bool = False, **changes) -> Config:
    cfg = dataclasses.replace(
        Config(),
        model_dim=64, transformer_heads=4, memory_dim=96,
        transformer_layers=1, frame_encoder_layers=1, temporal_encoder_layers=1,
        auditory_layers=1, text_encoder_layers=1, language_production_layers=1,
        narrative_layers=1, video_frames=2, num_object_slots=3, image_size=32,
        workspace_audio_tokens=4, workspace_text_tokens=4, workspace_memory_tokens=2,
        text_tokens=32, param_dtype="fp32", sequence_length=WINDOWS,
        negative_queue_size=64, warmup_steps=2, lifetime_experience_hours=1.0,
        # Raw gradients are compared: a clip would scale them by a norm that itself
        # includes the documented difference. The clip is tested on its own below.
        grad_clip=1e9,
        # Plain AdamW on every side, wherever bitsandbytes is installed too (as on GitHub's
        # runners): the step is compared to within what Adam makes of float noise (below),
        # and an 8-bit moment can turn noise that small into a whole step (7.5e-5 against 0
        # in one weight, on one runner), as in tests/test_region_hosts.py.
        use_8bit_optimizer=False,
    )
    if deterministic:
        # Micro-batches draw their random masks per micro-batch, so with more than one
        # the draws differ from the single-machine step's. Without draws the
        # computations are comparable again.
        cfg = dataclasses.replace(cfg, dropout=0.0, visual_mask_ratio=0.0,
                                  audio_mask_ratio=0.0)
    return dataclasses.replace(cfg, **changes)


def brain(cfg: Config, deterministic: bool = False) -> Brain:
    torch.manual_seed(0)
    model = Brain(cfg)
    # Top-down modulation starts as the identity (its last layer is zero), which would
    # make the path under test carry no gradient at all and the comparison vacuous.
    generator = torch.Generator().manual_seed(7)
    for module in (model.visual_cortex.top_down, model.auditory_cortex.top_down):
        last = module.project[-1]
        last.weight.data = torch.randn(last.weight.shape, generator=generator) * 0.05
    if deterministic:
        model.visual_cortex.slot_attention.slot_log_sigma.data.fill_(-30.0)
    return model


def media_batch(cfg: Config) -> dict:
    g = torch.Generator().manual_seed(1)
    return {
        "video": torch.rand(ROWS, WINDOWS, cfg.video_frames, 3, cfg.image_size,
                            cfg.image_size, generator=g),
        "audio": torch.randn(ROWS, WINDOWS, cfg.audio_samples, generator=g) * 0.1,
        "text": torch.randint(1, 200, (ROWS, WINDOWS, cfg.text_tokens), generator=g),
        "sensors": torch.zeros(ROWS, WINDOWS, cfg.sensor_dim),
        "audio_present": torch.ones(ROWS, WINDOWS, dtype=torch.bool),
        "text_present": torch.ones(ROWS, WINDOWS, dtype=torch.bool),
    }


class Run:
    """One media step of one kind, with every gradient captured before the step."""

    def __init__(self, kind: str, split=(), micro_batches: int = 1,
                 deterministic: bool = False, recompute: bool = False, **changes):
        cfg = tiny(deterministic, **changes)
        self.cfg = cfg
        regions = None
        if kind == "split":
            regions = RegionSet(cfg, torch.device("cpu"), {r: LOCAL_HARNESS for r in split},
                                micro_batches=micro_batches, log=lambda _: None,
                                recompute={r: recompute for r in split})
        self.trainer = LifespanTrainer(brain(cfg, deterministic), cfg, torch.device("cpu"),
                                       total_steps=50, curriculum=Curriculum(cfg),
                                       regions=regions)
        self.trainer.curriculum.gates = lambda: {"grounding": 0.5}
        self.contexts = []
        if kind == "detached":
            for name in split:
                getattr(self.trainer.model, name).register_forward_pre_hook(
                    self._detach, with_kwargs=True)
        if kind == "single":
            for name in split:
                getattr(self.trainer.model, name).register_forward_pre_hook(
                    self._keep, with_kwargs=True)
        self.grads = {}
        self._capture(self.trainer.optimizer, self.trainer._group_names)
        if regions is not None:
            for handle in regions.handles.values():
                self._capture(handle.runner.optimizer, handle.runner.names)
        self.regions = regions
        torch.manual_seed(5)
        self.metrics = self.trainer.step("media", media_batch(cfg))

    @staticmethod
    def _detach(module, args, kwargs):
        if kwargs.get("modulation") is not None:
            kwargs["modulation"] = kwargs["modulation"].detach()
        return args, kwargs

    def _keep(self, module, args, kwargs):
        if kwargs.get("modulation") is not None:
            self.contexts.append(kwargs["modulation"])

    def _capture(self, optimizer, names):
        original = optimizer.step

        def step(*args, **kwargs):
            for group, group_names in zip(optimizer.param_groups, names):
                for param, name in zip(group["params"], group_names):
                    if param.grad is not None:
                        self.grads[name] = param.grad.detach().clone()
            return original(*args, **kwargs)

        optimizer.step = step

    def upstream_of_contexts(self) -> set:
        """Every parameter the captured contexts were computed from (a walk of the
        single-machine step's autograd graph)."""
        names = {id(p): n for n, p in self.trainer.model.named_parameters()}
        names.update({id(p): f"narrative.{n}" for n, p in self.trainer.narrative.named_parameters()})
        found, seen, stack = set(), set(), [c.grad_fn for c in self.contexts]
        while stack:
            node = stack.pop()
            if node is None or id(node) in seen:
                continue
            seen.add(id(node))
            variable = getattr(node, "variable", None)
            if variable is not None and id(variable) in names:
                found.add(names[id(variable)])
            stack.extend(next_node for next_node, _ in node.next_functions)
        return found


def same(a: torch.Tensor, b: torch.Tensor, scale: float) -> bool:
    """Equal up to floating-point summation order: the split accumulates a sense's
    gradient window by window, the single step in one backward."""
    return bool(((a - b).abs() <= 1e-4 * a.abs().max() + 1e-6 * scale).all())


REPORTED = ("loss", "pixels", "audio_recon", "world", "slots", "audio_visual",
            "grounding", "production", "memory_recall", "narrative", "identity")


@pytest.mark.parametrize("split", [("visual_cortex",), ("auditory_cortex",),
                                   ("visual_cortex", "auditory_cortex")])
def test_a_split_step_is_the_single_step_except_the_detached_context(split):
    single = Run("single", split)
    detached = Run("detached", split)
    apart = Run("split", split)

    # The forward pass is the same computation: detaching changes no value.
    for key in REPORTED:
        assert apart.metrics[key] == single.metrics[key], key

    upstream = single.upstream_of_contexts()
    assert upstream, "the context path must exist for the exception to mean anything"
    scale = max(g.abs().max().item() for g in single.grads.values())

    # Everywhere the context path does not reach: the single-machine gradient.
    outside = set(single.grads) - upstream
    assert outside
    for name in outside:
        assert name in apart.grads, name
        assert same(single.grads[name], apart.grads[name], scale), name

    # Upstream of it: exactly the single-machine step with that context detached.
    assert set(apart.grads) == set(detached.grads)
    for name in upstream & set(detached.grads):
        assert same(detached.grads[name], apart.grads[name], scale), name

    # And the exception is real: the core's top-down producers received gradient
    # through the split sense on one machine, and do not in the split step.
    producers = [n for n in upstream if n.startswith("hippocampus.memory_to_latent")]
    assert producers
    assert any(not same(single.grads[n], apart.grads[n], scale) for n in producers)


def test_with_both_senses_split_the_gain_head_receives_no_gradient_from_them():
    """The affect gain head's only outlet is the top-down context, so with every sense
    split off it learns nothing from media steps — the cost of the trade-off, held
    here so it cannot change unnoticed."""
    split = ("visual_cortex", "auditory_cortex")
    single = Run("single", split)
    apart = Run("split", split)
    gain = {n for n in single.grads if n.startswith("self_system.affect.gain_head")}
    assert gain and all(single.grads[n].abs().sum() > 0 for n in gain)
    assert not gain & set(apart.grads)


def test_recomputing_each_window_in_its_backward_changes_nothing():
    """A host that keeps no window's activations (it runs each window's forward again,
    from the same random state, when its gradient arrives) computes the same step —
    with every random mask and slot noise in play."""
    split = ("visual_cortex", "auditory_cortex")
    detached = Run("detached", split)
    apart = Run("split", split, recompute=True)
    assert apart.metrics["loss"] == detached.metrics["loss"]
    scale = max(g.abs().max().item() for g in detached.grads.values())
    assert set(apart.grads) == set(detached.grads)
    for name, grad in detached.grads.items():
        assert same(grad, apart.grads[name], scale), name


@pytest.mark.parametrize("micro_batches", [1, 2])
def test_introspection_perturbations_are_planted_the_same_when_split(micro_batches):
    """Every row perturbed on its way into the workspace (``introspection_rate`` 1): the
    split step plants the same thing in the same rows, labels them the same, and
    computes the single step's gradients."""
    split = ("visual_cortex", "auditory_cortex")
    detached = Run("detached", split, deterministic=True, introspection_rate=1.0)
    apart = Run("split", split, micro_batches=micro_batches, deterministic=True,
                introspection_rate=1.0)
    assert detached.metrics["introspection_planted"] == apart.metrics["introspection_planted"] > 0
    assert apart.metrics["loss"] == pytest.approx(detached.metrics["loss"], rel=1e-6)
    assert apart.metrics["grad_norm"] == pytest.approx(detached.metrics["grad_norm"], rel=1e-5)
    scale = max(g.abs().max().item() for g in detached.grads.values())
    for name, grad in detached.grads.items():
        assert same(grad, apart.grads[name], scale), name


@pytest.mark.parametrize("micro_batches", [2, 3])
def test_micro_batches_change_nothing(micro_batches):
    split = ("visual_cortex", "auditory_cortex")
    detached = Run("detached", split, deterministic=True)
    apart = Run("split", split, micro_batches=micro_batches, deterministic=True)
    assert apart.metrics["loss"] == pytest.approx(detached.metrics["loss"], rel=1e-6)
    scale = max(g.abs().max().item() for g in detached.grads.values())
    assert set(apart.grads) == set(detached.grads)
    for name, grad in detached.grads.items():
        assert same(grad, apart.grads[name], scale), name
    assert len(apart.regions.partition) == micro_batches


def adam_moments(run: "Run") -> dict:
    """Adam's moments after the step, by parameter name, from the trainer and each runner."""
    out = {}
    optimizers = [(run.trainer.optimizer, run.trainer._group_names)]
    if run.regions is not None:
        optimizers += [(h.runner.optimizer, h.runner.names) for h in run.regions.handles.values()]
    for optimizer, names in optimizers:
        for group, group_names in zip(optimizer.param_groups, names):
            for param, name in zip(group["params"], group_names):
                for key in ("exp_avg", "exp_avg_sq"):
                    if key in optimizer.state.get(param, {}):
                        out[f"{name}:{key}"] = optimizer.state[param][key]
    return out


def adam_allowance(one: "Run", other: "Run", name: str, like: torch.Tensor) -> torch.Tensor:
    """How far one AdamW step can move a weight apart for the float noise already in the two
    gradients, by the step's own formula. The first step moves each weight by
    lr * g / (|g| + eps) (and the same decay on both sides), whose slope eps / (|g| + eps)**2
    is 1/eps at g = 0: a gradient that is a sum of terms cancelling to about eps (1e-8; one
    weight here: -9.92e-9 against -9.81e-9, depending on the CPU's summation order) moves
    its weight 2e-7 apart, where every gradient above 100 eps allows under 3e-10. Bounded on
    the interval between the two gradients (through 0 if they differ in sign), and at most a
    whole step each side. Measured with ATen's default, AVX2 and AVX-512 kernels: 17 to 23 of
    the 2M weights allowed more than 1e-7; a gradient 5% off on the split side (a clip not
    global), its learning rate 2% off, or its step skipped, are each caught."""
    g1, g2 = one.grads.get(name), other.grads.get(name)
    if g1 is None or g2 is None:
        return torch.zeros_like(like)
    groups = [g for g in one.trainer.optimizer.param_groups]
    lr = max(g.get("initial_lr", g["lr"]) for g in groups)
    eps = min(g.get("eps", 1e-8) for g in groups)
    nearest = torch.where(torch.sign(g1) == torch.sign(g2), torch.minimum(g1.abs(), g2.abs()),
                          torch.zeros_like(g1))
    slope = eps / (nearest + eps) ** 2
    return torch.clamp(2 * lr * (g1 - g2).abs() * slope, max=2 * lr).reshape(like.shape)


def test_the_clip_and_the_optimizer_step_are_the_single_machines():
    """The clip is global — the norm over the core's and the senses' gradients together
    — and each side's AdamW, schedule and EMA pull then move every parameter exactly as
    the one optimizer on one machine would: Adam's moments (the clipped gradients) to within
    float summation order, and every weight to within what one Adam step makes of that
    (``adam_allowance``: under 3e-10 for a gradient above 100 times Adam's eps, more only for
    one that cancels to about eps)."""
    split = ("visual_cortex",)
    detached = Run("detached", split, grad_clip=0.05)
    apart = Run("split", split, grad_clip=0.05)
    assert apart.metrics["grad_norm"] == pytest.approx(detached.metrics["grad_norm"], rel=1e-5)
    assert apart.metrics["grad_norm"] > 0.05        # the clip really applied

    ours, theirs = adam_moments(apart), adam_moments(detached)
    assert set(ours) == set(theirs) and theirs
    for kind in ("exp_avg", "exp_avg_sq"):
        scale = max(v.abs().max().item() for k, v in theirs.items() if k.endswith(kind))
        for key, value in theirs.items():
            if key.endswith(kind):
                assert same(value, ours[key], scale), key

    runner = apart.regions.handles["visual_cortex"].runner
    after = dict(apart.trainer.model.named_parameters())
    after.update({f"visual_cortex.{n}": p for n, p in runner.module.named_parameters()})
    widest = 0
    for name, param in detached.trainer.model.named_parameters():
        allowance = adam_allowance(detached, apart, name, param)
        widest = max(widest, int((allowance > 1e-7).sum()))
        assert bool(((param - after[name]).abs() <= 1e-7 + 1e-5 * after[name].abs() + allowance).all()), name
    assert widest < 50                              # only a gradient that cancels to about eps
    ema = runner.ema.state_dict()
    for key, value in detached.trainer.target.state_dict().items():
        other = ema[key] if key.startswith("modules_.visual_cortex.") else \
            apart.trainer.target.state_dict()[key]
        allowance = adam_allowance(detached, apart, key.removeprefix("modules_."), value)
        assert bool(((value - other).abs() <= 1e-7 + 1e-5 * other.abs() + allowance).all()), key


def test_only_tensors_cross_and_their_bytes_are_counted():
    apart = Run("split", ("visual_cortex", "auditory_cortex"))
    metrics = apart.metrics
    # Context out, tokens in, gradients out: counted per step.
    assert metrics["split_vision_bytes_in"] > 0 and metrics["split_vision_bytes_out"] > 0
    assert metrics["split_hearing_bytes_in"] > metrics["split_vision_bytes_in"]
    tensors = {"a": torch.randn(2, 3).to(torch.bfloat16), "b": torch.tensor(True),
               "c": None, "d": torch.zeros(0, 4)}
    meta, body = wire.pack(tensors)
    back = wire.unpack(meta, body)
    assert back["c"] is None and back["d"].shape == (0, 4)
    assert torch.equal(back["a"], tensors["a"]) and back["a"].dtype == torch.bfloat16
    assert bool(back["b"]) is True
    with pytest.raises(wire.WireError):
        wire.pack({"x": "not a tensor"})
    with pytest.raises(wire.WireError):
        wire.unpack([{"name": "x", "dtype": "float32", "shape": [4], "offset": 0,
                      "size": 16}], b"\0" * 8)
