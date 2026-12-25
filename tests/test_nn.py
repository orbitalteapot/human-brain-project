"""The modern cortical block, and the machine it is sized for.

The cortices were ported from ``nn.TransformerEncoderLayer`` to a current block. These
assert the properties that port had to preserve, and the two it had to add — rotary
positions where sequences are one-dimensional, and a refusal where a mask would
otherwise be silently dropped.
"""

from __future__ import annotations

import dataclasses

import pytest
import torch
import torch.nn as nn

from brain.config import Config
from brain.hardware import (
    EMA_FRACTION,
    Machine,
    eight_bit_available,
    loader_settings,
    optimizer_state_bytes,
    probe,
    suggest_preset,
)
from brain.nn import (
    CorticalBlock,
    CorticalEncoder,
    GroupedQueryAttention,
    RMSNorm,
    Rotary,
    SwiGLU,
    apply_rotary,
)
from brain.regions._encoder import build_encoder


@pytest.fixture
def encoder():
    torch.manual_seed(0)
    return CorticalEncoder(dim=64, heads=8, num_layers=2, kv_heads=2).eval()


# ------------------------------------------------------------------- the block
def test_padding_does_not_leak_into_the_real_prefix(encoder):
    real = torch.randn(1, 6, 64)
    padded = torch.cat([real, torch.randn(1, 4, 64) * 50], dim=1)
    mask = torch.zeros(1, 10, dtype=torch.bool)
    mask[0, 6:] = True                       # PyTorch convention: True marks padding
    with torch.no_grad():
        assert torch.allclose(
            encoder(real), encoder(padded, src_key_padding_mask=mask)[:, :6], atol=1e-4
        )


def test_an_all_padding_row_does_not_become_nan(encoder):
    """A silent audio window produces exactly this, and -inf everywhere softmaxes to NaN."""
    with torch.no_grad():
        out = encoder(torch.randn(2, 8, 64), src_key_padding_mask=torch.ones(2, 8, dtype=torch.bool))
    assert torch.isfinite(out).all()


def test_rotary_positions_are_relative():
    """The property absolute positions cannot have, and the reason the auditory cortex
    can hear an utterance longer than its training window."""
    torch.manual_seed(0)
    rotary = Rotary(head_dim=16)
    q, k = torch.randn(1, 2, 4, 16), torch.randn(1, 2, 4, 16)
    cos, sin = rotary(40, q.device, q.dtype)
    near = apply_rotary(q, k, cos[:4], sin[:4])
    far = apply_rotary(q, k, cos[30:34], sin[30:34])
    assert torch.allclose(
        near[0] @ near[1].transpose(-1, -2), far[0] @ far[1].transpose(-1, -2), atol=1e-4
    )


def test_a_sequence_longer_than_any_seen_still_runs(encoder):
    with torch.no_grad():
        out = encoder(torch.randn(1, 2048, 64))
    assert out.shape == (1, 2048, 64) and torch.isfinite(out).all()


def test_causal_masking_is_honoured(encoder):
    x = torch.randn(1, 8, 64)
    with torch.no_grad():
        base = encoder(x, is_causal=True)
        changed = x.clone()
        changed[0, -1] = torch.randn(64) * 5
        altered = encoder(changed, is_causal=True)
    assert torch.allclose(base[:, :-1], altered[:, :-1], atol=1e-5)
    with torch.no_grad():
        assert not torch.allclose(base, encoder(x), atol=1e-4)


def test_causal_and_padding_combine(encoder):
    mask = torch.zeros(1, 8, dtype=torch.bool)
    mask[0, 5:] = True
    with torch.no_grad():
        out = encoder(torch.randn(1, 8, 64), src_key_padding_mask=mask, is_causal=True)
    assert torch.isfinite(out).all()


def test_an_explicit_mask_is_refused_not_ignored(encoder):
    """The narrative cortex passes a causal mask. An encoder that accepted the argument
    and dropped it would let that module see the future, making its next-event
    objective trivially solvable and the failure invisible."""
    with pytest.raises(NotImplementedError, match="is_causal"):
        encoder(torch.randn(1, 4, 64), mask=torch.zeros(4, 4))


def test_grouped_query_attention_shrinks_the_key_value_half():
    gqa = GroupedQueryAttention(dim=256, heads=8, kv_heads=2)
    mha = GroupedQueryAttention(dim=256, heads=8, kv_heads=8)
    assert sum(p.numel() for p in gqa.parameters()) < sum(p.numel() for p in mha.parameters())


def test_grouped_query_attention_rejects_an_impossible_split():
    with pytest.raises(ValueError):
        GroupedQueryAttention(dim=256, heads=8, kv_heads=3)
    with pytest.raises(ValueError):
        GroupedQueryAttention(dim=100, heads=8)


def test_rmsnorm_is_scale_invariant():
    norm = RMSNorm(16)
    x = torch.randn(4, 16)
    assert torch.allclose(norm(x), norm(x * 9.0), atol=1e-4)


def test_every_parameter_in_the_block_takes_gradient():
    block = CorticalEncoder(dim=64, heads=8, num_layers=2, kv_heads=2)
    block(torch.randn(2, 8, 64)).square().mean().backward()
    dead = [n for n, p in block.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
    assert not dead, f"dead in the block: {dead}"


def test_the_modern_block_costs_no_more_than_the_one_it_replaces():
    legacy = nn.TransformerEncoderLayer(
        d_model=512, nhead=16, dim_feedforward=2048, activation="gelu",
        batch_first=True, norm_first=True,
    )
    modern = CorticalBlock(dim=512, heads=16, kv_heads=4)
    assert sum(p.numel() for p in modern.parameters()) <= sum(
        p.numel() for p in legacy.parameters()
    )


# ------------------------------------------------------------------ the builder
@pytest.mark.parametrize("modern", [True, False])
def test_both_block_generations_build_and_run(modern):
    cfg = dataclasses.replace(
        Config(), model_dim=64, transformer_heads=8, modern_blocks=modern
    )
    built = build_encoder(cfg, 2)
    assert built(torch.randn(2, 10, 64)).shape == (2, 10, 64)
    assert built.rotary is modern, "only the modern stack carries its own positions"


def test_rotary_is_a_separate_decision_from_the_block():
    """The visual cortex encodes patch position in two dimensions and must keep its
    additive grid; one-dimensional rotary cannot express it."""
    cfg = dataclasses.replace(Config(), model_dim=64, transformer_heads=8)
    assert build_encoder(cfg, 1, rotary=False).rotary is False
    assert build_encoder(cfg, 1, rotary=True).rotary is True


# --------------------------------------------------------------- the machine
def test_the_silent_optimizer_fallback_costs_what_it_claims():
    """The presets are sized for the 8-bit path. The fallback keeps AdamW's moments in
    the weights' dtype (bf16 here: measured in tests/test_sizing.py), a quarter more
    state, and says nothing, which is how a configuration that fits on paper overflows
    in practice."""
    eight = optimizer_state_bytes(True, "bf16")
    fallback = optimizer_state_bytes(False, "bf16")
    assert eight == pytest.approx(6.0 + 2 * 4 / 256 + 2.0 * EMA_FRACTION)
    assert fallback == pytest.approx(eight + 4.0 - (2.0 + 2 * 4 / 256))
    assert fallback > eight * 1.2
    assert optimizer_state_bytes(True, "fp32") > eight


def test_a_unified_machine_reserves_a_real_fraction():
    """One gigabyte of allocator slack is right for a card and wrong for a pool shared
    with the OS, the page cache and twenty cores of video decoding."""
    card = Machine(name="card", total_gb=32.0, unified=False)
    spark = Machine(name="unified", total_gb=128.0, unified=True)
    assert card.reserve_gb == pytest.approx(1.0)
    assert spark.reserve_gb >= 16.0
    assert spark.budget_gb < spark.total_gb - 16.0 + 1e-6


def test_loader_settings_drop_pinning_on_a_unified_pool():
    assert loader_settings(Machine(name="c", total_gb=32.0))["pin_memory"] is True
    assert loader_settings(Machine(name="u", total_gb=128.0, unified=True))["pin_memory"] is False
    assert loader_settings(Machine())["pin_memory"] is False       # cpu


def test_presets_are_suggested_by_usable_budget():
    assert suggest_preset(Machine()) == "cpu"
    assert suggest_preset(Machine(name="u", total_gb=128.0, unified=True)) == "spark"
    assert suggest_preset(Machine(name="c", total_gb=32.0)) == "32gb"
    assert suggest_preset(Machine(name="c", total_gb=16.0)) == "16gb"


def test_probing_this_machine_does_not_raise():
    machine = probe()
    assert machine.describe()
    assert isinstance(eight_bit_available(), tuple)
