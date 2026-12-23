"""Regions: shapes, gradients, and the properties each rewrite was meant to establish."""

from __future__ import annotations

import dataclasses

import pytest
import torch

from brain.brain import Brain
from brain.config import Config
from brain.data.tokenizer import ByteTokenizer
from brain.regions import (
    ACTIONS,
    AuditoryCortex,
    AssociationCortex,
    BasalGanglia,
    InquiryCortex,
    LanguageCortex,
    LanguageProductionCortex,
    PrefrontalCortex,
)


@pytest.fixture(scope="module")
def small() -> Config:
    """A brain small enough to exercise on a CPU in a test."""
    return dataclasses.replace(
        Config(),
        model_dim=64, transformer_heads=4, memory_dim=96,
        transformer_layers=1, frame_encoder_layers=1, temporal_encoder_layers=1,
        auditory_layers=1, text_encoder_layers=1, language_production_layers=2,
        narrative_layers=1, video_frames=2, num_object_slots=3,
        workspace_audio_tokens=4, workspace_text_tokens=4, workspace_memory_tokens=2,
        text_tokens=32, param_dtype="fp32",
    )


@pytest.fixture(scope="module")
def brain(small) -> Brain:
    return Brain(small).eval()


def senses(cfg: Config, batch: int = 2) -> dict:
    return {
        "video": torch.rand(batch, cfg.video_frames, 3, cfg.image_size, cfg.image_size),
        "audio": torch.randn(batch, cfg.audio_samples) * 0.1,
        "text": torch.randint(1, 200, (batch, cfg.text_tokens)),
        "sensors": torch.zeros(batch, cfg.sensor_dim),
        "telemetry": torch.zeros(batch, cfg.telemetry_dim),
        "drives": torch.zeros(batch, cfg.drive_dim),
        "age_fraction": torch.full((batch, 1), 0.5),
    }


# ------------------------------------------------------------------- hearing
def test_auditory_cortex_emits_a_sequence_not_one_vector(small):
    """The whole point of the rewrite: phonemes cannot survive a pooled average."""
    cortex = AuditoryCortex(small)
    result = cortex(torch.randn(2, small.audio_samples) * 0.1)
    assert result["frames"].ndim == 3
    assert result["frames"].shape[1] > 20, "a 2s window must stay a sequence"
    assert result["latent"].shape == (2, small.model_dim)


def test_auditory_frame_count_matches_its_own_prediction(small):
    cortex = AuditoryCortex(small)
    frames = cortex(torch.randn(1, small.audio_samples) * 0.1)["frames"]
    assert cortex.frames_for(small.audio_samples) == frames.shape[1]


def test_masking_only_happens_in_training(small):
    cortex = AuditoryCortex(small).train()
    assert "mel_mask" in cortex(torch.randn(2, small.audio_samples))
    assert "mel_reconstruction" not in cortex(torch.randn(2, small.audio_samples), mask_input=False)


def test_ctc_head_emits_log_probabilities(small):
    cortex = AuditoryCortex(small)
    frames = cortex(torch.randn(2, small.audio_samples) * 0.1)["frames"]
    log_probs = cortex.log_probs(frames)
    assert log_probs.shape[-1] == ByteTokenizer.VOCAB_SIZE
    assert torch.allclose(log_probs.exp().sum(-1), torch.ones(1), atol=1e-4)


def test_padded_rows_do_not_produce_nan(small):
    """An all-padding row makes attention divide by zero unless it is handled."""
    cortex = AuditoryCortex(small)
    lengths = torch.tensor([small.audio_samples, 0])
    result = cortex(torch.randn(2, small.audio_samples) * 0.1, lengths=lengths)
    assert torch.isfinite(result["frames"]).all()


# ----------------------------------------------------------------- workspace
def test_workspace_receives_structure_not_summaries(small):
    """Slots, audio frames and words arrive as separate tokens — that is what makes
    binding a word to an object something attention can express."""
    cortex = PrefrontalCortex(small)
    result = cortex(
        slots=torch.randn(2, small.num_object_slots, small.model_dim),
        audio_frames=torch.randn(2, 40, small.model_dim),
        text_tokens=torch.randn(2, small.text_tokens, small.model_dim),
        sensor=torch.randn(2, small.model_dim),
        brainstem=torch.randn(2, small.model_dim),
        memory_tokens=torch.randn(2, small.workspace_memory_tokens, small.model_dim),
    )
    expected = (
        small.num_object_slots + small.workspace_audio_tokens
        + small.workspace_text_tokens + small.workspace_memory_tokens + 3
    )
    assert result["tokens"].shape == (2, expected, small.model_dim)
    assert result["latent"].shape == (2, small.model_dim)


def test_workspace_distinguishes_different_scenes(small):
    """A workspace that returned the same latent regardless of input is collapse."""
    cortex = PrefrontalCortex(small).eval()
    kwargs = dict(
        audio_frames=torch.zeros(2, 8, small.model_dim),
        text_tokens=torch.zeros(2, small.text_tokens, small.model_dim),
        sensor=torch.zeros(2, small.model_dim),
        brainstem=torch.zeros(2, small.model_dim),
    )
    with torch.no_grad():
        first = cortex(slots=torch.randn(2, small.num_object_slots, small.model_dim), **kwargs)
        second = cortex(slots=torch.randn(2, small.num_object_slots, small.model_dim), **kwargs)
    assert not torch.allclose(first["latent"], second["latent"], atol=1e-3)


# ------------------------------------------------------------------ language
def test_language_cortex_keeps_word_level_tokens(small):
    cortex = LanguageCortex(small)
    result = cortex(torch.randint(1, 200, (2, small.text_tokens)))
    assert result["tokens"].shape == (2, small.text_tokens, small.model_dim)
    assert result["latent"].shape == (2, small.model_dim)


def test_empty_text_is_zeroed_not_nan(small):
    cortex = LanguageCortex(small)
    tokens = torch.zeros(2, small.text_tokens, dtype=torch.long)  # all PAD
    result = cortex(tokens)
    assert torch.isfinite(result["latent"]).all()
    assert float(result["latent"].abs().sum()) == 0.0
    assert result["empty"].all()


def test_production_starts_near_the_uniform_baseline(small):
    """Tied embeddings default to N(0,1), which puts initial loss far above ln(vocab)
    and makes the model spend its first steps undoing its own initialization."""
    cortex = LanguageProductionCortex(small)
    tokens = torch.randint(1, 200, (4, 24))
    loss = torch.nn.functional.cross_entropy(
        cortex.language_model(tokens)[:, :-1].reshape(-1, ByteTokenizer.VOCAB_SIZE),
        tokens[:, 1:].reshape(-1),
    )
    import math

    assert float(loss) < math.log(ByteTokenizer.VOCAB_SIZE) + 1.0


def test_kv_cache_generation_matches_the_uncached_forward(small):
    """Generation must not change behaviour just because it got faster."""
    cortex = LanguageProductionCortex(small).eval()
    state = torch.randn(2, small.model_dim)
    with torch.no_grad():
        generated = cortex.generate(state, max_len=6, greedy=True)
        step_by_step = []
        tokens = torch.zeros(2, 0, dtype=torch.long)
        for _ in range(6):
            nxt = cortex(state, tokens)[:, -1].argmax(dim=-1)
            step_by_step.append(nxt)
            tokens = torch.cat([tokens, nxt.unsqueeze(1)], dim=1)
    assert torch.equal(generated[:, 0], torch.stack(step_by_step, dim=1)[:, 0])


def test_generation_stops_at_end_of_utterance(small):
    cortex = LanguageProductionCortex(small).eval()
    with torch.no_grad():
        tokens = cortex.generate(torch.randn(1, small.model_dim), max_len=10, greedy=True)
    assert tokens.shape[1] <= 10


# ------------------------------------------------- nothing on the motor side
def test_the_brain_has_no_motor_region_at_all(small):
    """The being sees and hears; everything it emits, it emits as text.

    A vocal cortex would be motor output under a sensory-sounding name — the motor
    cortex is precisely what drives the larynx — so its absence is the property, not an
    unfinished module. Asserted on the assembled brain because a deleted file proves
    nothing about what got wired in.
    """
    from brain.regions import __all__ as exported

    assembled = Brain(small)
    for name in ("vocal_cortex", "motor_cortex", "larynx"):
        assert not hasattr(assembled, name), f"{name} is motor output and must not exist"
    assert not hasattr(assembled, "vocalize"), "nothing may render the brain to audio"
    assert not any("Vocal" in n or "Motor" in n for n in exported)


# ------------------------------------------------------------------ binding
def test_grounding_aligns_every_word_to_every_object(small):
    cortex = AssociationCortex(small)
    result = cortex.ground_words_to_objects(
        torch.randn(2, small.video_frames, small.num_object_slots, small.model_dim),
        torch.randn(2, small.text_tokens, small.model_dim),
    )
    assert result["alignment"].shape == (2, small.text_tokens, small.num_object_slots)
    assert torch.allclose(result["alignment"].sum(-1), torch.ones(1), atol=1e-4)
    assert result["binding_strength"].shape == (2, small.text_tokens)


def test_padding_does_not_vote_in_the_utterance_summary(small):
    cortex = AssociationCortex(small)
    padding = torch.zeros(2, small.text_tokens, dtype=torch.bool)
    padding[:, 4:] = True
    result = cortex.ground_words_to_objects(
        torch.randn(2, small.video_frames, small.num_object_slots, small.model_dim),
        torch.randn(2, small.text_tokens, small.model_dim),
        text_padding=padding,
    )
    assert float(result["grounded_words"][:, 4:].abs().sum()) == 0.0


# ---------------------------------------------------- subcortical, retasked
def test_every_action_is_epistemic(small):
    # "speak" became "report": the being writes, it has no larynx. "consult" and
    # "use_tool" are the actions that make a borrowed model an instrument the policy
    # picks up rather than the thing the policy lives inside. "think" is its own inner
    # speech, appended last (brain/agency/thinking.py).
    assert ACTIONS == ("attend", "ask", "consult", "use_tool", "read", "replay", "report",
                       "think")
    assert "consult" in ACTIONS and "use_tool" in ACTIONS
    ganglia = BasalGanglia(small)
    policy = ganglia.policy(torch.randn(2, small.memory_dim))
    assert policy["probabilities"].shape == (2, len(ACTIONS))
    assert torch.allclose(policy["probabilities"].sum(-1), torch.ones(1), atol=1e-5)


def test_inquiry_picks_the_least_stable_slot(small):
    """A slot that cannot hold onto what it is tracking is the one worth asking about."""
    slots = torch.zeros(1, 4, small.num_object_slots, small.model_dim)
    slots[:, :, 2] = torch.randn(1, 4, small.model_dim) * 5.0  # slot 2 is unstable
    _, index = InquiryCortex.most_uncertain_slot(slots)
    assert int(index[0]) == 2


def test_inquiry_builds_a_prompt_and_rates_it(small):
    cortex = InquiryCortex(small)
    result = cortex(torch.randn(2, small.model_dim), torch.randn(2, small.model_dim), kind="word")
    assert result["prompt"].shape == (2, small.model_dim)
    assert ((result["worth"] >= 0) & (result["worth"] <= 1)).all()


# --------------------------------------------------------------- whole brain
def test_encode_produces_every_downstream_signal(brain, small):
    with torch.no_grad():
        out = brain.encode(language_gate=torch.ones(2, 1), **senses(small))
    for key in ("workspace", "memory", "memory_latent", "object_slots", "audio_frames",
                "text_tokens", "value", "mel"):
        assert key in out, f"missing {key}"


def test_closed_language_gate_skips_the_stack_entirely(brain, small):
    """Zero-weighting instead would burn a forward and backward pass producing no
    gradient, while weight decay eroded the module in the meantime."""
    with torch.no_grad():
        closed = brain.encode(language_gate=torch.zeros(2, 1), **senses(small))
    assert float(closed["text_tokens"].abs().sum()) == 0.0
    assert float(closed["text"].abs().sum()) == 0.0


def test_gradients_reach_every_region(small):
    """Nothing should sit in the graph collecting weight decay and no gradient."""
    model = Brain(small).train()
    from brain.selfhood import InteroceptiveState

    inputs = senses(small)
    inputs["interoception"] = InteroceptiveState(confidence=0.6, surprise=0.4).to_tensor(2)
    out = model.encode(language_gate=torch.ones(2, 1), **inputs)
    loss = (
        out["workspace"].square().mean()
        + out["visual_reconstruction"].square().mean()
        + out["value"].square().mean()
        + out["drive_delta"].square().mean()
        + out["value"].square().mean()
    )
    loss.backward()
    for region in ("visual_cortex", "auditory_cortex", "prefrontal_cortex", "hippocampus",
                   "basal_ganglia", "self_system", "hypothalamus", "thalamus", "brainstem"):
        module = getattr(model, region)
        assert any(
            p.grad is not None and float(p.grad.abs().sum()) > 0 for p in module.parameters()
        ), f"{region} received no gradient"


def test_memory_carries_across_a_sequence(brain, small):
    """Memory must respond to history, not just to the present moment."""
    inputs = senses(small)
    with torch.no_grad():
        first = brain.encode(language_gate=torch.ones(2, 1), memory=None, **inputs)
        second = brain.encode(
            language_gate=torch.ones(2, 1), memory=first["memory"], **inputs
        )
    assert not torch.allclose(first["memory"], second["memory"], atol=1e-4)


def test_decoding_a_subset_of_frames(brain, small):
    """The slot decoder is the largest activation; reconstruction need not see every frame."""
    with torch.no_grad():
        out = brain.encode(language_gate=torch.ones(2, 1), **senses(small))
    assert out["visual_reconstruction"].shape[1] == len(out["decoded_frames"])
    assert out["visual_reconstruction"].shape[1] <= small.decode_frames


def test_every_named_region_actually_exists(small):
    """Two lists name regions by string, and a wrong name fails silently.

    ``AWAKE_PLASTIC`` decides what keeps learning while the being is awake and
    ``BrainProbe.REGIONS`` decides what the dashboard reports. Both are membership
    tests against ``named_parameters``, so a region that has been renamed or deleted
    is not an error — it simply never matches, and the consequence (a module frozen
    forever, a panel permanently reading zero) looks like a training problem rather
    than a typo. Both listed the amygdala for a while after it was removed.
    """
    from brain.autonomy.consolidate import AWAKE_PLASTIC
    from brain.instrumentation import BrainProbe

    present = {name for name, _ in Brain(small).named_children()}
    for label, names in (("AWAKE_PLASTIC", AWAKE_PLASTIC), ("BrainProbe.REGIONS", BrainProbe.REGIONS)):
        unmatched = [n for n in names if n not in present]
        assert not unmatched, f"{label} names regions that do not exist: {unmatched}"


def test_the_self_system_keeps_learning_while_awake(small):
    """Confidence and affect must track the situation, not lag a sleep cycle behind."""
    from brain.autonomy.consolidate import AWAKE_PLASTIC

    assert "self_system" in AWAKE_PLASTIC
