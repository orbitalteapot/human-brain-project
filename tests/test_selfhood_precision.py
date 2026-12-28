"""The scales that say what a surprise or a setback is *for this being* stay float32.

They are exponential moving averages at rate 0.01. Under the default bf16 weights a
plain buffer is cast with the model, and bf16's 8-bit mantissa rounds most of each
increment away: a reviewer measured surprise_mean stalling at 2.69 against a true 3.0,
and the ordinary level of surprise then reading as arousal 0.69 instead of 0.50.
"""

from __future__ import annotations

import dataclasses

import torch

from brain.brain import Brain
from brain.config import Config
from brain.selfhood.system import RUNNING_SCALES, SCALE_REGION, SelfSystem


def key(name: str) -> str:
    """A running scale's state-dict key: it lives in its nucleus (the VTA's, the locus coeruleus's)."""
    return f"{SCALE_REGION[name]}.{name}"


def probe(system: SelfSystem, updates: int = 3000):
    """The reviewer's probe: surprise ~3.0 +/- 0.3, a progress error of 0.002."""
    generator = torch.Generator().manual_seed(0)
    system.train()
    for _ in range(updates):
        surprise = 3.0 + 0.3 * torch.randn(4, generator=generator)
        system._affect_targets(surprise, 0.012, 0.010)
    system.eval()
    at_mean = system._affect_targets(torch.full((4,), 3.0), 0.0, 0.0)
    return float(system.surprise_mean), float(system.rpe_scale), float(at_mean["arousal"].mean())


def test_the_scales_survive_a_cast_to_bf16():
    system = SelfSystem(model_dim=32, memory_dim=48).to(torch.bfloat16)
    for name in RUNNING_SCALES:
        assert getattr(system, name).dtype == torch.float32, name
    # Everything else did move to bf16.
    assert next(system.parameters()).dtype == torch.bfloat16


def test_a_bf16_brain_keeps_them_float32():
    cfg = dataclasses.replace(Config(), model_dim=64, transformer_heads=4, memory_dim=96,
                              transformer_layers=1, text_tokens=32, param_dtype="bf16")
    brain = Brain(cfg).to(dtype=cfg.torch_dtype)
    for name in RUNNING_SCALES:
        assert getattr(brain.self_system, name).dtype == torch.float32


def test_bf16_converges_exactly_like_fp32():
    full = probe(SelfSystem(model_dim=32, memory_dim=48))
    half = probe(SelfSystem(model_dim=32, memory_dim=48).to(torch.bfloat16))
    assert abs(full[0] - 3.0) < 0.05 and abs(full[1] - 0.002) < 3e-4
    assert abs(full[2] - 0.5) < 0.05
    for a, b in zip(full, half):
        assert abs(a - b) < 1e-6, (full, half)


def test_saving_and_loading_keeps_them_float32():
    source = SelfSystem(model_dim=32, memory_dim=48)
    probe(source, updates=50)
    state = source.state_dict()
    for assign in (False, True):
        target = SelfSystem(model_dim=32, memory_dim=48).to(torch.bfloat16)
        target.load_state_dict(state, assign=assign)
        for name in RUNNING_SCALES:
            assert getattr(target, name).dtype == torch.float32, (name, assign)
            assert torch.equal(getattr(target, name), state[key(name)]), (name, assign)


def test_an_old_bf16_checkpoint_loads_into_float32():
    old = {k: (v.to(torch.bfloat16) if k in {key(n) for n in RUNNING_SCALES} else v)
           for k, v in SelfSystem(model_dim=32, memory_dim=48).state_dict().items()}
    target = SelfSystem(model_dim=32, memory_dim=48)
    target.load_state_dict(old)
    for name in RUNNING_SCALES:
        assert getattr(target, name).dtype == torch.float32


def test_the_cerebellum_s_place_stays_float32_in_a_bf16_brain():
    """The usual moment a new place's trace begins from is a running mean (docs/training.md, round
    six: the world model). In a bf16 brain (a brain on RAM and the CPU) its update failed outright
    (a float32 mean taken into a bf16 buffer), and its count would have stopped at 256, where
    256 + 1 rounds back to 256 in bf16. Built under a float64 default they were float64, and its
    update failed there too."""
    from brain.regions.cerebellum import Cerebellum

    cfg = dataclasses.replace(Config(), model_dim=64, transformer_heads=4, memory_dim=96,
                              transformer_layers=1, text_tokens=32, param_dtype="bf16")
    cerebellum = Brain(cfg).to(dtype=cfg.torch_dtype).cerebellum
    for name in Cerebellum.SCALES:
        assert getattr(cerebellum, name).dtype == torch.float32, name
    generator = torch.Generator().manual_seed(0)
    for _ in range(300):
        cerebellum.observe(torch.randn(4, cfg.model_dim, generator=generator).to(torch.bfloat16))
    assert float(cerebellum.usual_seen) == 300
    again = Cerebellum(cfg).to(torch.bfloat16)
    again.load_state_dict(cerebellum.state_dict())
    assert again.usual.dtype == torch.float32 and torch.equal(again.usual, cerebellum.usual)
    # Built under a float64 default (the split step's exact tests are), they are float32 all the
    # same, and a moment in float64 is taken in.
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        exact = Cerebellum(cfg)
        exact.observe(torch.randn(3, cfg.model_dim))
    finally:
        torch.set_default_dtype(previous)
    assert exact.usual.dtype == torch.float32 and float(exact.usual_seen) == 1
