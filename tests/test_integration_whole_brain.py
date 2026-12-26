"""The whole brain running as one thing.

Two properties are checked here that no single region can establish on its own: that
every region is co-active in one pass, and that information genuinely crosses between
them rather than each running in its own lane.
"""

from __future__ import annotations

import dataclasses
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from brain.brain import Brain
from brain.config import Config
from brain.regions.modulation import TopDownModulation


@pytest.fixture(scope="module")
def cfg() -> Config:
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
def brain(cfg) -> Brain:
    return Brain(cfg).eval()


def senses(cfg: Config, batch: int = 2) -> dict:
    return {
        "video": torch.rand(batch, cfg.video_frames, 3, cfg.image_size, cfg.image_size),
        "audio": torch.randn(batch, cfg.audio_samples) * 0.1,
        "text": torch.randint(1, 200, (batch, cfg.text_tokens)),
        "sensors": torch.zeros(batch, cfg.sensor_dim),
        "telemetry": torch.zeros(batch, cfg.telemetry_dim),
        "drives": torch.zeros(batch, cfg.drive_dim),
        "age_fraction": torch.full((batch, 1), 0.5),
        "language_gate": torch.ones(batch, 1),
    }


# ------------------------------------------------------- everything at once
def test_every_region_is_active_in_one_pass(brain, cfg):
    """``encode`` leaves several regions dormant, which is right for a trainer scoring a
    subset and wrong for a brain that is meant to be running as a whole."""
    inputs = senses(cfg)
    with torch.no_grad():
        outputs = brain.think(text_target=inputs["text"], **inputs)

    active = brain.active_regions(outputs)
    dormant = [name for name, running in active.items() if not running]
    assert not dormant, f"dormant regions: {dormant}"
    # Twenty-three. The vocal cortex is gone (no motor output); the self is ten regions of
    # its own (docs/brain-anatomy.md): the insula, amygdala, anterior cingulate, parietal
    # cortex, temporoparietal junction, its cortex and default mode, and three nuclei.
    assert len(active) == 23
    assert "vocal_cortex" not in active
    assert active["insula"], "the interoceptive pathway must run on every think()"


def test_think_reports_how_it_is(brain, cfg):
    """The self-loop must produce a state, not merely exist.

    Every field here is read from a measured quantity rather than generated, which is
    what makes it checkable against the being's own later self-report.
    """
    inputs = senses(cfg)
    with torch.no_grad():
        outputs = brain.think(text_target=inputs["text"], **inputs)

    for key in ("self_state", "interoception_next", "valence", "arousal", "salience", "control"):
        assert key in outputs, f"{key} missing from think()"

    state = outputs["self_state"]
    assert 0.0 <= state.confidence <= 1.0
    assert -1.0 <= state.valence <= 1.0
    assert state.describe(), "the state must be renderable in words"
    # An untrained being must not claim its attention changes everything.
    assert float(outputs["control"].abs().max()) == 0.0


def test_think_judges_the_answer_it_gives(brain, cfg):
    """Metacognition reads this moment's answer, and what reads confidence gets it.

    ``think`` once ran the self-loop before Broca had written, so it was handed logits
    that did not exist yet: no metacognition at all, and confidence sat at its 0.5
    default on every call (docs/brain-map.md)."""
    from brain.selfhood.interoception import CHANNEL_INDEX

    inputs = senses(cfg)
    with torch.no_grad():
        spoken = brain.think(text_target=inputs["text"], **inputs)
        appraisal = brain.self_system._last_appraisal.clone()
        expected = brain.self_system.metacognition(
            spoken["memory"], logits=spoken["language_logits"])["confidence"]
    assert "confidence" in spoken, "think ran no metacognition"
    assert torch.allclose(spoken["confidence"], expected, atol=1e-6)
    assert spoken["self_state"].confidence == pytest.approx(float(expected.mean()), abs=1e-6)
    assert spoken["self_state"].confidence != 0.5
    # What reads it: affect's appraisal (its certainty), and the channel the next moment
    # perceives (the self's tokens and the relay).
    assert torch.allclose(appraisal[:, 2], expected, atol=1e-6)
    channel = spoken["interoception_next"][:, CHANNEL_INDEX["confidence"]]
    assert torch.allclose(channel, expected.mean().expand_as(channel), atol=1e-6)

    with torch.no_grad():
        # Not speaking: its own attempt at the words it perceived, as training and a
        # conversation judge it — here the very words it would have said.
        quiet = brain.think(speak=False, **inputs)
        other = brain.think(speak=False, **senses(cfg))
        closed = brain.think(speak=False, **dict(inputs, language_gate=torch.zeros(2, 1)))
    assert "language_logits" not in quiet
    assert torch.allclose(quiet["confidence"], expected, atol=1e-5)
    assert not torch.allclose(other["confidence"], quiet["confidence"]), "confidence must move"
    # No words perceived or written: nothing to judge, the neutral value training has then.
    assert "confidence" not in closed and closed["self_state"].confidence == 0.5


def test_think_produces_every_modality_of_output(brain, cfg):
    inputs = senses(cfg)
    with torch.no_grad():
        outputs = brain.think(text_target=inputs["text"], **inputs)

    for key in ("workspace_tokens", "memory", "predicted_next", "surprise",
                "word_object_alignment", "policy", "question_prompt", "question_worth",
                "language_logits", "valence", "arousal", "control", "salience"):
        assert key in outputs, f"missing {key}"


def test_nothing_it_produces_is_audible(brain, cfg):
    """Text is the only channel out. Mel appears in the outputs as something *heard* —
    the ear's input and the auditory cortex's reconstruction of it — never as something
    the brain synthesized to say."""
    inputs = senses(cfg)
    with torch.no_grad():
        outputs = brain.think(text_target=inputs["text"], **inputs)
    assert "mel_prediction" not in outputs
    assert "mel" in outputs, "what it hears must still be there"


def test_encode_stays_cheap_for_the_trainers(brain, cfg):
    """The split is deliberate: training must be able to skip the output cortex."""
    with torch.no_grad():
        outputs = brain.encode(**senses(cfg))
    assert "language_logits" not in outputs


# --------------------------------------------------------------- top-down
def test_modulation_is_the_identity_at_initialization(cfg):
    """Adding a pathway must not disturb a sensory cortex that was training fine."""
    modulation = TopDownModulation(cfg.model_dim)
    features = torch.randn(2, 10, cfg.model_dim)
    unchanged = modulation(features, torch.randn(2, cfg.model_dim))
    assert torch.allclose(features, unchanged, atol=1e-6)


def test_modulation_can_learn_to_matter(cfg):
    """Zero-init must not mean permanently inert — gradient has to reach it."""
    modulation = TopDownModulation(cfg.model_dim)
    output = modulation(torch.randn(2, 10, cfg.model_dim), torch.randn(2, cfg.model_dim))
    output.square().mean().backward()
    assert any(
        p.grad is not None and float(p.grad.abs().sum()) > 0 for p in modulation.parameters()
    )


def test_context_changes_what_perception_produces(cfg):
    """Once trained, the same scene must be able to look different in different contexts
    — that is the whole content of the word 'attention'."""
    modulation = TopDownModulation(cfg.model_dim)
    with torch.no_grad():  # simulate having learned a non-trivial mapping
        modulation.project[-1].weight.normal_(std=0.5)

    features = torch.randn(2, 10, cfg.model_dim)
    searching = modulation(features, torch.randn(2, cfg.model_dim))
    idle = modulation(features, torch.randn(2, cfg.model_dim))
    assert not torch.allclose(searching, idle, atol=1e-3)


def test_memory_feeds_back_into_perception(brain, cfg):
    """The workspace must write to perception, not only read from it."""
    inputs = senses(cfg)
    with torch.no_grad():
        brain.visual_cortex.top_down.project[-1].weight.normal_(std=0.5)
        blank = brain.encode(memory=None, **inputs)
        carried = brain.encode(
            memory=torch.randn(2, cfg.memory_dim) * 3.0, **inputs
        )
        brain.visual_cortex.top_down.project[-1].weight.zero_()
    assert not torch.allclose(blank["video"], carried["video"], atol=1e-4)


# ------------------------------------------------------- cross-region flow
def test_writing_is_conditioned_on_the_whole_workspace(brain, cfg):
    """Conditioning on one summary vector is the same bottleneck that made word-object
    binding impossible on the input side."""
    state = torch.randn(2, cfg.model_dim)
    tokens = torch.randint(1, 200, (2, 16))
    with torch.no_grad():
        alone = brain.language_production(state, tokens)
        grounded = brain.language_production(
            state, tokens, context=torch.randn(2, 12, cfg.model_dim)
        )
    assert alone.shape == grounded.shape, "the loss contract must not change"
    assert not torch.allclose(alone, grounded, atol=1e-4), "context must reach the output"


def test_narrative_state_reaches_the_workspace(brain, cfg):
    """Where the being is in a longer arc must be available to what it perceives next."""
    inputs = senses(cfg)
    with torch.no_grad():
        without = brain.encode(**inputs)
        with_arc = brain.encode(narrative=torch.randn(2, cfg.model_dim), **inputs)
    assert with_arc["workspace_tokens"].shape[1] == without["workspace_tokens"].shape[1] + 1
    assert not torch.allclose(without["workspace"], with_arc["workspace"], atol=1e-4)


def test_surprise_drives_both_curiosity_and_segmentation(brain, cfg):
    """One signal, two consumers — they cannot disagree about what was surprising."""
    # Surprise is how wrong the previous moment's prediction was about this one (what
    # training scores), so the prediction is carried from one think to the next; this moment
    # is the one the world model is trained to predict: perception alone, as the target sees
    # it (``continuity.perceived_target``; here the brain's own modules), not the workspace
    # with memory and the self in it.
    from brain.interface.continuity import perceived_target

    inputs = senses(cfg)
    with torch.no_grad():
        before = brain.think(text_target=inputs["text"], **inputs)
        outputs = brain.think(text_target=inputs["text"],
                              previous_prediction=before["predicted_next"], **inputs)
        target = perceived_target(brain, cfg, **{k: inputs[k] for k in (
            "video", "audio", "text", "sensors", "telemetry", "drives", "age_fraction", "language_gate")})
    assert torch.equal(outputs["perceived"], target)
    expected = brain.cerebellum.surprise(before["predicted_next"], target)
    assert torch.allclose(outputs["surprise"], expected)
    assert not torch.allclose(outputs["surprise"],
                              brain.cerebellum.surprise(before["predicted_next"], outputs["workspace"]))


def test_gradients_cross_between_regions(cfg):
    """A loss on what it says must reach the eyes that saw the thing said about."""
    model = Brain(cfg).train()
    inputs = senses(cfg)
    outputs = model.think(text_target=inputs["text"], **inputs)
    outputs["language_logits"].square().mean().backward()

    for region in ("visual_cortex", "auditory_cortex", "prefrontal_cortex", "hippocampus"):
        module = getattr(model, region)
        assert any(
            p.grad is not None and float(p.grad.abs().sum()) > 0 for p in module.parameters()
        ), f"a language loss did not reach {region}"


def test_speaking_can_attend_the_workspace(brain, cfg):
    with torch.no_grad():
        tokens = brain.speak(
            torch.randn(1, cfg.model_dim), max_len=6,
            context=torch.randn(1, 10, cfg.model_dim),
        )
    assert tokens.shape[0] == 1 and tokens.shape[1] <= 6


# -------------------------------------------------------------- merging
def test_merge_assembles_one_brain_from_module_checkpoints(cfg, tmp_path):
    """Without this the modular stage is disconnected from the joint stage."""
    modules = {}
    for name in ("reading", "vision", "hearing"):
        model = Brain(cfg)
        path = tmp_path / f"{name}.pt"
        torch.save({"config": dataclasses.asdict(cfg), "model": model.state_dict()}, path)
        from brain.config import write_config_sidecar

        write_config_sidecar(cfg, path)
        modules[name] = (path, model)

    out = tmp_path / "brain.pt"
    result = subprocess.run(
        [sys.executable, str(Path(__file__).parent.parent / "scripts" / "merge_brains.py"),
         *sum(([f"--{n}", str(p)] for n, (p, _) in modules.items()), []),
         "--out", str(out)],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert out.exists()

    merged = torch.load(out, map_location="cpu", weights_only=False)["model"]
    # Each region must come from the module that owned it, not from whichever file
    # happened to be read last.
    assert torch.allclose(
        merged["visual_cortex.patch_embed.weight"],
        modules["vision"][1].state_dict()["visual_cortex.patch_embed.weight"],
    )
    assert torch.allclose(
        merged["language_production.embedding.weight"],
        modules["reading"][1].state_dict()["language_production.embedding.weight"],
    )
    assert torch.allclose(
        merged["auditory_cortex.ctc_head.weight"],
        modules["hearing"][1].state_dict()["auditory_cortex.ctc_head.weight"],
    )


def test_merge_refuses_mismatched_scales(cfg, tmp_path):
    """Tensors from different widths cannot line up; better a clear error than silence."""
    from brain.config import write_config_sidecar

    for name, dim in (("vision", cfg.model_dim), ("reading", cfg.model_dim * 2)):
        variant = dataclasses.replace(cfg, model_dim=dim)
        path = tmp_path / f"{name}.pt"
        torch.save({"model": Brain(variant).state_dict()}, path)
        write_config_sidecar(variant, path)

    result = subprocess.run(
        [sys.executable, str(Path(__file__).parent.parent / "scripts" / "merge_brains.py"),
         "--vision", str(tmp_path / "vision.pt"), "--reading", str(tmp_path / "reading.pt"),
         "--hearing", str(tmp_path / "absent.pt"),
         "--out", str(tmp_path / "brain.pt")],
        capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "model_dim" in result.stdout + result.stderr
