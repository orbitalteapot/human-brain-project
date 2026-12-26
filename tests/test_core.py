"""The language core: the properties everything downstream assumes.

These are the invariants a transformer has to hold and which fail silently when
broken — a cache that disagrees with a full forward produces fluent nonsense only
during generation, and an attention mask that leaks the future produces a model that
scores beautifully in training and cannot generate at all.
"""

from __future__ import annotations

import pytest
import torch

from brain.core import ByteTokenizer, CoreConfig, LanguageCore, ScratchCore, encode_batch
from brain.core.model import CORE_PRESETS, RMSNorm, apply_rotary


@pytest.fixture
def cfg():
    return CoreConfig(
        vocab_size=128, dim=64, n_layers=3, n_heads=8, n_kv_heads=2, max_position=256
    )


@pytest.fixture
def core(cfg):
    torch.manual_seed(0)
    return LanguageCore(cfg).eval()


def test_shapes(core, cfg):
    ids = torch.randint(0, cfg.vocab_size, (2, 12))
    logits, cache = core(input_ids=ids, use_cache=True)
    assert logits.shape == (2, 12, cfg.vocab_size)
    assert len(cache) == cfg.n_layers
    keys, values = cache[0]
    # Grouped-query attention: the cache holds kv heads, not query heads. This is the
    # whole memory saving, so a regression here is expensive and invisible.
    assert keys.shape == (2, cfg.n_kv_heads, 12, cfg.head_dim)
    assert values.shape == keys.shape


def test_cache_matches_a_full_forward(core, cfg):
    """Incremental decoding must produce exactly what one full pass would."""
    ids = torch.randint(0, cfg.vocab_size, (2, 10))
    full, _ = core(input_ids=ids)

    _, cache = core(input_ids=ids[:, :-1], use_cache=True)
    stepped, _ = core(input_ids=ids[:, -1:], past_key_values=cache, use_cache=True)
    assert torch.allclose(full[:, -1], stepped[:, 0], atol=1e-4)


def test_attention_is_causal(core, cfg):
    """Changing a token must not affect the logits at any earlier position."""
    ids = torch.randint(0, cfg.vocab_size, (2, 10))
    baseline, _ = core(input_ids=ids)

    changed = ids.clone()
    changed[:, -1] = (changed[:, -1] + 1) % cfg.vocab_size
    altered, _ = core(input_ids=changed)
    assert torch.allclose(baseline[:, :-1], altered[:, :-1], atol=1e-5)


def test_embeds_path_equals_ids_path(core, cfg):
    """Vision tokens enter through inputs_embeds; it must be the same computation."""
    ids = torch.randint(0, cfg.vocab_size, (2, 8))
    by_id, _ = core(input_ids=ids)
    by_embed, _ = core(inputs_embeds=core.embed_tokens(ids))
    assert torch.allclose(by_id, by_embed, atol=1e-5)


def test_forward_rejects_both_or_neither(core):
    ids = torch.randint(0, 128, (1, 4))
    with pytest.raises(ValueError):
        core(input_ids=ids, inputs_embeds=core.embed_tokens(ids))
    with pytest.raises(ValueError):
        core()


def test_padding_is_not_attended(core, cfg):
    """A padded tail must not change the logits of the real prefix."""
    real = torch.randint(1, cfg.vocab_size, (1, 6))
    padded = torch.cat([real, torch.zeros(1, 4, dtype=torch.long)], dim=1)
    mask = torch.zeros(1, 10, dtype=torch.bool)
    mask[:, :6] = True

    unpadded, _ = core(input_ids=real, padding_mask=torch.ones(1, 6, dtype=torch.bool))
    with_padding, _ = core(input_ids=padded, padding_mask=mask)
    assert torch.allclose(unpadded, with_padding[:, :6], atol=1e-4)


def test_rope_is_relative_not_absolute(cfg):
    """The same pair of tokens at a different offset must attend the same way.

    This is the property that lets context be extended after training. An absolute
    scheme fails it, which is why the original sinusoidal encoder could never watch
    anything longer than it was trained on.
    """
    torch.manual_seed(0)
    q = torch.randn(1, 2, 4, cfg.head_dim)
    k = torch.randn(1, 2, 4, cfg.head_dim)
    from brain.core.model import RotaryEmbedding

    rotary = RotaryEmbedding(cfg)
    near_cos, near_sin = rotary(4, 0, q.device, q.dtype)
    far_cos, far_sin = rotary(4, 37, q.device, q.dtype)

    near_q, near_k = apply_rotary(q, k, near_cos, near_sin)
    far_q, far_k = apply_rotary(q, k, far_cos, far_sin)
    near_scores = (near_q @ near_k.transpose(-1, -2))
    far_scores = (far_q @ far_k.transpose(-1, -2))
    assert torch.allclose(near_scores, far_scores, atol=1e-4)


def test_rope_scaling_extends_the_window(cfg):
    extended = CoreConfig(**{**cfg.__dict__, "rope_scaling": 4.0})
    assert extended.effective_context == cfg.max_position * 4


def test_rmsnorm_is_scale_invariant():
    norm = RMSNorm(16)
    x = torch.randn(4, 16)
    assert torch.allclose(norm(x), norm(x * 7.0), atol=1e-4)


def test_generation_stops_at_eos(core, cfg):
    ids = torch.randint(1, cfg.vocab_size, (2, 4))
    out = core.generate(input_ids=ids, max_new_tokens=6, greedy=True, eos_id=0)
    assert out.shape[0] == 2 and out.shape[1] <= 6


def test_generation_leaves_training_mode_untouched(core, cfg):
    core.train()
    core.generate(input_ids=torch.randint(1, cfg.vocab_size, (1, 3)), max_new_tokens=2)
    assert core.training, "generate() must restore the mode it found"


def test_tied_embeddings_are_counted_once(cfg):
    tied = LanguageCore(CoreConfig(**{**cfg.__dict__, "tie_embeddings": True}))
    untied = LanguageCore(CoreConfig(**{**cfg.__dict__, "tie_embeddings": False}))
    assert untied.num_parameters() - tied.num_parameters() == cfg.vocab_size * cfg.dim


def test_config_rejects_impossible_shapes():
    with pytest.raises(ValueError):
        CoreConfig(dim=100, n_heads=8)
    with pytest.raises(ValueError):
        CoreConfig(dim=64, n_heads=8, n_kv_heads=3)
    with pytest.raises(ValueError):
        CoreConfig(rope_scaling=0.5)


@pytest.mark.parametrize("name", sorted(CORE_PRESETS))
def test_every_preset_runs(name):
    preset = CORE_PRESETS[name]
    small = CoreConfig(**{**preset.__dict__, "vocab_size": 64, "n_layers": 2})
    model = LanguageCore(small).eval()
    logits, _ = model(input_ids=torch.randint(0, 64, (1, 4)))
    assert torch.isfinite(logits).all()


# ------------------------------------------------------------------- tokenizer
def test_byte_tokenizer_round_trip():
    tokenizer = ByteTokenizer()
    for text in ("hello", "a film — with an em dash", "日本語", ""):
        assert tokenizer.decode(tokenizer.encode(text)) == text


def test_encode_batch_pads_and_masks():
    tokenizer = ByteTokenizer()
    ids, mask = encode_batch(tokenizer, ["ab", "abcdef"], max_length=16)
    assert ids.shape == mask.shape == (2, 7)          # 6 bytes + eos
    assert mask[0].sum() == 3 and mask[1].sum() == 7
    assert (ids[0, 3:] == tokenizer.pad_id).all()


def test_scratch_core_encodes_text_for_retrieval():
    tokenizer = ByteTokenizer()
    cfg = CoreConfig(vocab_size=tokenizer.vocab_size, dim=32, n_layers=2, n_heads=4, n_kv_heads=2)
    core = ScratchCore(cfg, tokenizer).eval()
    vectors = core.encode_text(["a scene in a kitchen", "a car chase"])
    assert vectors.shape == (2, 32)
    assert torch.allclose(vectors.norm(dim=-1), torch.ones(2), atol=1e-4)


def test_pooling_ignores_padding():
    """A short text's vector must not depend on the length of its batch neighbours."""
    tokenizer = ByteTokenizer()
    cfg = CoreConfig(vocab_size=tokenizer.vocab_size, dim=32, n_layers=2, n_heads=4, n_kv_heads=2)
    core = ScratchCore(cfg, tokenizer).eval()
    alone = core.encode_text(["short"])
    together = core.encode_text(["short", "a considerably longer piece of text here"])
    assert torch.allclose(alone[0], together[0], atol=1e-4)


def test_several_new_tokens_after_a_cache_match_a_full_forward(core, cfg):
    """A prefix cached, then the rest fed several tokens at once (no padding mask): each
    new token sees the whole cache and the new tokens up to itself, as in one full pass.
    ``is_causal`` alone aligns its mask top-left and would hide most of the cache."""
    ids = torch.randint(0, cfg.vocab_size, (2, 12))
    full, _ = core(input_ids=ids)

    _, cache = core(input_ids=ids[:, :5], use_cache=True)
    chunk, cache = core(input_ids=ids[:, 5:9], past_key_values=cache, use_cache=True)
    rest, _ = core(input_ids=ids[:, 9:], past_key_values=cache, use_cache=True)
    assert torch.allclose(full[:, 5:9], chunk, atol=1e-4)
    assert torch.allclose(full[:, 9:], rest, atol=1e-4)
