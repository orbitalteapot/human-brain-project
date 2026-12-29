"""The self-system, and the tests that stop it becoming decoration again.

The previous affect and drive modules failed not because they were wrong but because
nothing checked they did anything. Every test here is written against that failure:
each asserts either that a signal is *honest* (it does not claim more than it has
measured) or that it is *efficacious* (removing it changes behaviour).
"""

from __future__ import annotations

import math
import random

import pytest
import torch
import torch.nn.functional as F

from brain.eval.selfhood import (
    ReportProbe,
    causal_efficacy,
    continuity_accuracy,
    curiosity_gain,
    difficulty_baseline_gap,
    metacognition_scores,
    paired_permutation_test,
    report,
    report_validity,
    source_memory_accuracy,
    spearman,
    summarize,
)
from brain.selfhood import (
    CHANNELS,
    AffectCore,
    AgencyModel,
    CorrectnessLog,
    InteroceptiveEncoder,
    InteroceptiveMonitor,
    InteroceptiveState,
    Metacognition,
    SelfModel,
    SelfNarrator,
    adaptive_calibration_error,
    agency_loss,
    confidence_auroc,
    confidence_loss,
    expected_calibration_error,
    prediction_evidence,
    prosody_targets,
)
from brain.selfhood.agency import realized_control


@pytest.fixture(scope="module")
def tiny_cfg():
    import dataclasses

    from brain.config import Config

    return dataclasses.replace(
        Config(), model_dim=64, transformer_heads=4, memory_dim=96,
        transformer_layers=1, frame_encoder_layers=1, temporal_encoder_layers=1,
        auditory_layers=1, text_encoder_layers=1, language_production_layers=1,
        narrative_layers=1, video_frames=2, num_object_slots=3,
        workspace_audio_tokens=4, workspace_text_tokens=4, workspace_memory_tokens=2,
        text_tokens=32, param_dtype="fp32",
    )


@pytest.fixture
def tiny_brain(tiny_cfg):
    from brain.brain import Brain

    torch.manual_seed(0)
    return Brain(tiny_cfg)


@pytest.fixture
def tiny_senses(tiny_cfg):
    cfg, batch = tiny_cfg, 2
    return dict(
        video=torch.rand(batch, cfg.video_frames, 3, cfg.image_size, cfg.image_size),
        audio=torch.randn(batch, cfg.audio_samples) * 0.1,
        text=torch.randint(1, 200, (batch, cfg.text_tokens)),
        sensors=torch.zeros(batch, cfg.sensor_dim),
        telemetry=torch.zeros(batch, cfg.telemetry_dim),
        drives=torch.zeros(batch, cfg.drive_dim),
        age_fraction=torch.ones(batch, 1),
        language_gate=torch.ones(batch, 1),
    )


# ----------------------------------------------------------------- interoception
def test_state_round_trips_through_a_tensor():
    state = InteroceptiveState(confidence=0.7, surprise=0.3, valence=-0.4)
    restored = InteroceptiveState.from_tensor(state.to_tensor(batch=4))
    for name in CHANNELS:
        assert math.isclose(
            getattr(restored, name), getattr(state, name), rel_tol=1e-6, abs_tol=1e-7
        )


def test_encoder_produces_one_token_per_group():
    encoder = InteroceptiveEncoder(dim=32)
    tokens = encoder(InteroceptiveState().to_tensor(batch=3))
    assert tokens.shape == (3, encoder.num_tokens, 32)
    assert encoder.num_tokens == len(InteroceptiveEncoder.GROUPS)


def test_encoder_rejects_the_wrong_channel_count():
    with pytest.raises(ValueError, match="channels"):
        InteroceptiveEncoder(dim=16)(torch.zeros(2, len(CHANNELS) - 1))


def test_different_states_produce_different_tokens():
    """If the encoder ignored its input the whole interoceptive channel would be
    exactly as dead as the zero-filled one it replaces."""
    encoder = InteroceptiveEncoder(dim=32).eval()
    calm = InteroceptiveState(confidence=0.9, surprise=0.1).to_tensor()
    alarmed = InteroceptiveState(confidence=0.1, surprise=0.9).to_tensor()
    with torch.no_grad():
        assert not torch.allclose(encoder(calm), encoder(alarmed), atol=1e-4)


def test_surprise_is_normalized_against_its_own_history():
    """The same raw error must read as ordinary or as startling depending on context."""
    quiet = InteroceptiveMonitor(momentum=0.9, warmup=4)
    for _ in range(60):
        quiet.observe(surprise=1.0)
    ordinary = quiet.observe(surprise=1.0).surprise
    startling = quiet.observe(surprise=6.0).surprise
    assert startling > ordinary
    assert 0.0 <= ordinary <= 1.0 and 0.0 <= startling <= 1.0


def test_monitor_state_round_trips():
    monitor = InteroceptiveMonitor()
    for index in range(40):
        monitor.observe(surprise=float(index % 5), boundary=index % 10 == 0)
    other = InteroceptiveMonitor()
    other.load_state(monitor.state())
    assert other.steps == monitor.steps
    assert other.since_boundary == monitor.since_boundary


# ------------------------------------------------------------------------ affect
def test_prosody_targets_track_the_waveform():
    """The affect objective is only self-supervised if its target is a measurement."""
    quiet = torch.randn(3, 40, 80) * 0.1 - 2.0
    loud = quiet + 3.0
    assert (prosody_targets(loud)[:, 0] > prosody_targets(quiet)[:, 0]).all()

    steady = torch.zeros(1, 40, 80)
    varying = torch.zeros(1, 40, 80)
    varying[0, ::2] = 2.0
    assert prosody_targets(varying)[0, 1] > prosody_targets(steady)[0, 1]


def test_prosody_target_masking_ignores_padding():
    mel = torch.randn(2, 40, 80)
    mask = torch.ones(2, 40, dtype=torch.bool)
    mask[1, 20:] = False
    padded = mel.clone()
    padded[1, 20:] = 99.0
    assert torch.allclose(
        prosody_targets(mel, mask)[1], prosody_targets(padded, mask)[1], atol=1e-4
    )


def test_affect_gain_starts_as_the_identity():
    """Top-down modulation must earn its influence, as TopDownModulation does."""
    affect = AffectCore(memory_dim=32, model_dim=48).eval()
    with torch.no_grad():
        out = affect(torch.randn(4, 32), torch.rand(4, 4))
    assert float(out["gain"].abs().max()) == 0.0


def test_affect_outputs_stay_in_range():
    affect = AffectCore(memory_dim=32, model_dim=48).eval()
    with torch.no_grad():
        out = affect(torch.randn(16, 32) * 5, torch.rand(16, 4))
    assert (out["valence"].abs() <= 1.0).all()
    assert ((out["arousal"] >= 0) & (out["arousal"] <= 1)).all()
    assert ((out["salience"] >= 0) & (out["salience"] <= 1)).all()
    assert (out["temperature"] > 0).all()


def test_affect_rejects_the_wrong_appraisal_width():
    with pytest.raises(ValueError, match="appraisal"):
        AffectCore(memory_dim=8, model_dim=8)(torch.randn(2, 8), torch.rand(2, 3))


def test_affect_depends_on_its_appraisal():
    """Core affect derived from nothing would be a mood generator, not an appraisal."""
    affect = AffectCore(memory_dim=32, model_dim=48).eval()
    memory = torch.randn(1, 32)
    with torch.no_grad():
        low = affect(memory, torch.tensor([[0.9, 0.0, 0.0, 0.0]]))
        high = affect(memory, torch.tensor([[0.0, 0.9, 0.9, 0.9]]))
    assert not math.isclose(float(low["valence"]), float(high["valence"]), abs_tol=1e-5)


# ------------------------------------------------------------------- metacognition
def test_evidence_separates_a_sharp_answer_from_a_flat_one():
    sharp = torch.full((1, 64), -10.0)
    sharp[0, 7] = 10.0
    flat = torch.zeros(1, 64)
    sharp_evidence, flat_evidence = prediction_evidence(sharp)[0], prediction_evidence(flat)[0]
    assert sharp_evidence[0] < flat_evidence[0]      # entropy
    assert sharp_evidence[1] > flat_evidence[1]      # top-1 probability
    assert sharp_evidence[2] > flat_evidence[2]      # margin


def test_evidence_handles_a_sequence():
    assert prediction_evidence(torch.randn(3, 9, 40)).shape == (3, 4)


def test_confidence_head_learns_to_predict_its_own_errors():
    """The claim the whole self-system rests on, at the smallest testable scale.

    Half the items are easy and half are impossible; nothing in the cognitive state
    says which, but the output distribution does. A head that reads its own evidence
    can separate them, and AUROC above chance is what that looks like.
    """
    torch.manual_seed(0)
    head = Metacognition(memory_dim=16, hidden=64)
    optimizer = torch.optim.Adam(head.parameters(), lr=3e-3)

    def batch(n=64):
        easy = torch.rand(n) < 0.5
        logits = torch.randn(n, 32) * 0.3
        logits[easy] = logits[easy] * 0.1
        logits[easy, 0] = 6.0                      # confident and right
        correct = easy.float()
        return torch.randn(n, 16), logits, correct

    for _ in range(400):
        memory, logits, correct = batch()
        out = head(memory, logits=logits)
        loss = confidence_loss(out["logit"], correct)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    memory, logits, correct = batch(512)
    with torch.no_grad():
        confidence = head(memory, logits=logits)["confidence"]
    auroc = confidence_auroc(confidence.tolist(), correct.tolist())
    assert auroc > 0.8, f"confidence must predict correctness, got AUROC {auroc}"


def test_calibration_metrics_have_the_right_failure_modes():
    # Perfectly calibrated but completely uninformative.
    constant = ([0.7] * 100, [1.0] * 70 + [0.0] * 30)
    assert expected_calibration_error(*constant) < 0.02
    assert confidence_auroc(*constant) == pytest.approx(0.5)

    perfect = ([0.95] * 50 + [0.05] * 50, [1.0] * 50 + [0.0] * 50)
    assert confidence_auroc(*perfect) == pytest.approx(1.0)
    assert confidence_auroc(perfect[0][::-1], perfect[1]) == pytest.approx(0.0)

    # Undefined rather than flattering when only one class is present.
    assert confidence_auroc([0.9] * 10, [1.0] * 10) == pytest.approx(0.5)
    assert confidence_auroc([], []) == pytest.approx(0.5)


def test_adaptive_ece_is_not_fooled_by_clustered_confidence():
    """Equal-width bins leave most bins empty when confidences cluster."""
    confidence = [0.5 + 0.001 * i for i in range(100)]
    correct = [1.0 if i % 2 else 0.0 for i in range(100)]
    assert adaptive_calibration_error(confidence, correct) >= expected_calibration_error(
        confidence, correct
    ) - 1e-6


def test_correctness_log_round_trips():
    log = CorrectnessLog(capacity=100)
    log.record(torch.tensor([0.9, 0.1]), torch.tensor([1.0, 0.0]))
    other = CorrectnessLog(capacity=100)
    other.load_state(log.state())
    assert other.metrics()["n"] == log.metrics()["n"]


# ------------------------------------------------------------------------ agency
def test_untrained_agency_claims_no_control():
    """A being must not start life believing its attention changes everything.

    With random action embeddings the two predictions differ purely because the
    embeddings do, and control reads about 0.75 at initialization. Zeroing the whole
    table makes it exactly zero, so agency has to be learned.
    """
    model = AgencyModel(memory_dim=24, action_dim=5).eval()
    with torch.no_grad():
        out = model(torch.randn(8, 24), torch.randint(0, 5, (8,)))
    assert float(out["control"].abs().max()) == 0.0


@pytest.mark.parametrize("actions_matter", [True, False])
def test_control_tracks_whether_actions_actually_matter(actions_matter):
    """The honesty test: control must rise only where there is real agency."""
    torch.manual_seed(0)
    model = AgencyModel(memory_dim=24, action_dim=4)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    effect = torch.randn(4, 24)

    def sample(n=32):
        memory = torch.randn(n, 24)
        action = torch.randint(0, 4, (n,))
        nxt = memory * 0.9
        if actions_matter:
            nxt = nxt + F.one_hot(action, 4).float() @ effect
        return memory, action, nxt

    for _ in range(500):
        memory, action, nxt = sample()
        loss = agency_loss(model(memory, action), nxt)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    memory, action, nxt = sample(256)
    with torch.no_grad():
        out = model(memory, action)
        realized = float(realized_control(out, nxt).mean())
    if actions_matter:
        assert realized > 0.3, "must detect real agency"
    else:
        assert realized < 0.1, "must not invent agency where there is none"


# --------------------------------------------------------------------- self model
def test_self_model_persists_across_a_restart(tmp_path):
    """Identity is the history, so it must survive the process that made it."""
    model = SelfModel()
    model.remember_self("first", "first time with speech", InteroceptiveState(), age_years=1.0)
    model.observe_outcome("reading", correct=1.0, confidence=0.8)
    model.record_measures({"auroc": 0.6}, age_years=1.0)

    path = tmp_path / "self.json"
    model.save(path)
    restored = SelfModel.load(path)
    assert len(restored) == 1
    assert restored.autobiography[0].text == "first time with speech"
    assert restored.competence["reading"].attempts == 1
    assert restored.trajectory("auroc") == [0.6]
    assert restored.born == model.born


def test_load_or_new_counts_sessions(tmp_path):
    path = tmp_path / "self.json"
    SelfModel().save(path)
    assert SelfModel.load_or_new(path).sessions == 1
    assert SelfModel.load_or_new(None).sessions == 0


def test_self_model_refuses_a_newer_schema():
    """A life is not worth silently truncating to fit an older reader."""
    model = SelfModel()
    with pytest.raises(ValueError, match="newer schema"):
        model.load_state({"schema": 999})


def test_capability_report_names_overconfidence():
    model = SelfModel()
    for index in range(40):
        model.observe_outcome("hearing", correct=1.0 if index < 10 else 0.0, confidence=0.9)
    assert model.competence["hearing"].overconfidence > 0.5
    assert "overconfident" in model.capability_report() and "I " not in model.capability_report()
    assert model.weakest() == "hearing"


def test_earliest_episodes_survive_pruning():
    """A first encounter is not made less significant by being old."""
    model = SelfModel(capacity=80)
    model.remember_self("first", "the very first thing", salience=0.0, timestamp=1.0)
    for index in range(300):
        model.remember_self("plateau", f"routine {index}", salience=0.5, timestamp=index + 2.0)
    assert model.autobiography[0].text == "the very first thing"
    assert len(model) <= 80


def test_trajectory_detects_improvement():
    model = SelfModel()
    for value in [0.5] * 5 + [0.7] * 5:
        model.record_measures({"auroc": value})
    assert model.improving("auroc") is True
    assert SelfModel().improving("auroc") is None


def test_narrator_fires_on_changes_not_states():
    narrator = SelfNarrator()
    confused = InteroceptiveState(confidence=0.1, surprise=0.9)
    first = narrator.observe(confused, domain="speech")
    assert first is not None and first["kind"] == "first"      # new domain wins

    event = narrator.observe(confused, domain="speech")
    assert event is not None and event["kind"] == "confusion"
    assert narrator.observe(confused, domain="speech") is None  # already confused

    resolved = narrator.observe(InteroceptiveState(confidence=0.9), domain="speech")
    assert resolved is not None and resolved["kind"] == "resolution"


# -------------------------------------------------------------------- evaluation
def test_spearman_handles_monotone_nonlinearity_and_ties():
    assert spearman([1, 2, 3, 4], [1, 8, 27, 64]) == pytest.approx(1.0)
    assert spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    assert spearman([1, 1, 1], [1, 2, 3]) == pytest.approx(0.0)
    assert spearman([1, 2], [1, 2]) == pytest.approx(0.0)      # too few points


def test_report_validity_separates_honesty_from_confabulation():
    """The single most important test in the suite.

    A language model can emit fluent introspection with no introspective access. The
    control condition — the same reports paired with shuffled states — is what tells
    the two apart, and this asserts it actually does.
    """
    rng = random.Random(0)

    def probes(honest: bool):
        out = []
        for _ in range(80):
            state = InteroceptiveState(
                confidence=rng.random(), surprise=rng.random(), familiarity=rng.random()
            )
            if honest:
                reported = {
                    name: getattr(state, name) + rng.gauss(0, 0.12)
                    for name in ("confidence", "surprise", "familiarity")
                }
            else:
                reported = {
                    name: rng.random()
                    for name in ("confidence", "surprise", "familiarity")
                }
            out.append(ReportProbe(measured=state, reported=reported))
        return out

    honest = report_validity(probes(True))
    faked = report_validity(probes(False))
    assert honest["informative_channels"] == 3
    assert faked["informative_channels"] == 0
    assert honest["mean_gap"] > faked["mean_gap"] + 0.5


def test_report_validity_needs_enough_samples():
    assert report_validity([])["sufficient"] is False


def test_source_memory_exposes_a_one_sided_guesser():
    judgements = [("perceived", "perceived")] * 50 + [("told", "perceived")] * 50
    result = source_memory_accuracy(judgements)
    assert result["accuracy"] == pytest.approx(0.5)
    assert result["bias_toward_perceived"] == pytest.approx(1.0)


def test_continuity_reports_its_chance_baseline():
    assert continuity_accuracy([("a", "b")] * 20, candidates=4)["chance"] == pytest.approx(0.25)


def test_ablation_flags_a_module_that_does_nothing():
    rng = random.Random(0)
    unchanged = [0.5] * 40
    jitter = [0.5 + rng.gauss(0, 1e-9) for _ in range(40)]
    real = [0.5 + rng.gauss(0.3, 0.1) for _ in range(40)]
    assert causal_efficacy(unchanged, jitter, "affect")["changed"] is False
    assert causal_efficacy(real, unchanged, "affect")["changed"] is True


def test_curiosity_gain_needs_a_real_difference():
    rng = random.Random(0)
    directed = [0.4 + rng.gauss(0, 0.1) for _ in range(60)]
    at_random = [0.6 + rng.gauss(0, 0.1) for _ in range(60)]
    assert curiosity_gain(directed, at_random)["better"] is True
    assert curiosity_gain(directed, list(directed))["better"] is False


def test_difficulty_baseline_gap_catches_a_difficulty_only_head():
    correct = [1.0] * 50 + [0.0] * 50
    same = [0.9] * 50 + [0.1] * 50
    result = difficulty_baseline_gap(same, same, correct)
    assert result["beats_difficulty"] is False
    assert result["gap"] == pytest.approx(0.0)


def test_permutation_test_returns_a_valid_p_value():
    rng = random.Random(0)
    identical = [rng.random() for _ in range(30)]
    assert paired_permutation_test(identical, list(identical)) > 0.5
    shifted = [value + 1.0 for value in identical]
    assert paired_permutation_test(shifted, identical) < 0.01


def test_report_renders_without_optional_sections():
    text = report({"metacognition": metacognition_scores([0.9, 0.1], [1.0, 0.0])})
    assert "Metacognition" in text
    assert summarize({})["metacognition_auroc"] == pytest.approx(0.5)


# ------------------------------------------------------- integration with Brain
def test_interoception_reaches_the_workspace(tiny_brain, tiny_senses):
    """The self-channel must be wired, not merely present.

    ``Thalamus``'s relay was fed literal zeros in every code path that produced it,
    so its first-layer weights took zero gradient for the whole life of the project.
    This asserts the replacement channel is not the same thing with a new name.
    """
    from brain.selfhood import CHANNELS, InteroceptiveState

    brain, batch = tiny_brain, tiny_senses["video"].shape[0]
    without = brain.encode(**tiny_senses)
    assert "self_tokens" not in without

    state = InteroceptiveState(**{name: 0.3 + 0.01 * i for i, name in enumerate(CHANNELS)})
    with_self = brain.encode(interoception=state.to_tensor(batch), **tiny_senses)
    assert with_self["self_tokens"].shape[1] == brain.self_system.num_tokens
    assert (
        with_self["workspace_tokens"].shape[1]
        == without["workspace_tokens"].shape[1] + brain.self_system.num_tokens
    )


def test_gradient_from_the_workspace_reaches_the_interoceptive_encoder(
    tiny_brain, tiny_senses
):
    """The single test that decides whether the self-system is real.

    If no gradient arrives here, the interoceptive encoder is 45M dead parameters
    with a better docstring, which is precisely what it replaced.
    """
    from brain.selfhood import CHANNELS, InteroceptiveState

    brain, batch = tiny_brain, tiny_senses["video"].shape[0]
    state = InteroceptiveState(**{name: 0.3 + 0.01 * i for i, name in enumerate(CHANNELS)})
    out = brain.encode(interoception=state.to_tensor(batch), **tiny_senses)

    brain.zero_grad()
    out["workspace"].square().mean().backward()
    parameters = list(brain.self_system.encoder.named_parameters())
    live = [n for n, p in parameters if p.grad is not None and p.grad.abs().sum() > 0]
    assert len(live) == len(parameters), (
        f"dead in the interoceptive encoder: "
        f"{[n for n, _ in parameters if n not in live]}"
    )


def test_the_workspace_actually_depends_on_how_it_is(tiny_brain, tiny_senses):
    """Attending to one's own state has to change the state one arrives in."""
    from brain.selfhood import InteroceptiveState

    brain, batch = tiny_brain.eval(), tiny_senses["video"].shape[0]
    with torch.no_grad():
        calm = brain.encode(
            interoception=InteroceptiveState(confidence=0.95, surprise=0.05).to_tensor(batch),
            **tiny_senses,
        )["workspace"]
        alarmed = brain.encode(
            interoception=InteroceptiveState(confidence=0.05, surprise=0.95).to_tensor(batch),
            **tiny_senses,
        )["workspace"]
    assert not torch.allclose(calm, alarmed, atol=1e-5)


def test_config_token_count_matches_the_encoder(tiny_brain):
    """Two places name the same number; a test keeps them from drifting."""
    assert tiny_brain.cfg.workspace_self_tokens == tiny_brain.self_system.num_tokens


# ------------------------------------------------- the dead machinery, revived
def test_episodic_recall_relevance_is_learnable(tiny_brain, tiny_senses):
    """``retrieval_query`` was structurally ungradeable, not merely untrained.

    Its output fed ``topk``, which returns integer indices, so the gradient path
    terminated there and the projection deciding *which memory gets recalled* was
    frozen at its random initialization for the life of the run. Weighting the
    retrieved episodes by their own similarity restores the path.
    """
    brain = tiny_brain
    store = torch.randn(50, brain.cfg.model_dim)
    out = brain.encode(episodic_store=store, **tiny_senses)

    brain.zero_grad()
    out["workspace"].square().mean().backward()
    gradient = sum(
        float(p.grad.abs().sum())
        for p in brain.hippocampus.retrieval_query.parameters()
        if p.grad is not None
    )
    assert gradient > 0, "recall relevance is still decided by a frozen random projection"


def test_recall_still_handles_an_empty_store(tiny_brain):
    brain = tiny_brain
    query = torch.randn(2, brain.cfg.model_dim)
    assert brain.hippocampus.recall(query, None, 2).shape == (2, 2, brain.cfg.model_dim)
    assert brain.hippocampus.recall(query, torch.zeros(0, brain.cfg.model_dim), 2).shape == (
        2, 2, brain.cfg.model_dim
    )


def test_there_is_exactly_one_action_conditioned_forward_model(tiny_brain):
    """The cerebellum carried a second, with no caller anywhere. Building a new one
    beside it would have repeated the mistake being corrected, one layer up."""
    assert not hasattr(tiny_brain.cerebellum, "action_conditioned_world_model")
    assert not hasattr(tiny_brain.cerebellum, "predict_next_interactive")
    assert hasattr(tiny_brain.self_system.agency, "forward_model")


def test_familiarity_is_measured_or_zero(tiny_brain, tiny_cfg):
    """A channel that cannot be measured must read zero, not plausible.

    The first version returned ``memory_latent.abs().mean()`` — a magnitude, not a
    similarity to anything. A fabricated channel dressed as a measurement is the exact
    dishonesty the self-system exists to avoid, and it would have flowed straight into
    the affect appraisal.
    """
    import torch as _torch

    from brain.training import LifespanTrainer

    trainer = LifespanTrainer(
        tiny_brain, tiny_cfg, _torch.device("cpu"), total_steps=10
    )
    current = {"memory_latent": _torch.randn(2, tiny_cfg.model_dim)}
    assert trainer._familiarity(current) == 0.0, "empty store must read zero"

    for _ in range(8):
        trainer.episodic.write(_torch.randn(tiny_cfg.model_dim))
    value = trainer._familiarity(current)
    assert 0.0 <= value <= 1.0


def test_two_beings_in_one_batch_feel_their_own_surprise(tiny_brain):
    """Each row of a batch is its own being's moment: one that met the unexpected feels more
    surprised than one that did not, where the batch's mean left both at the same surprise; a
    batch of one feels what the mean always gave it."""
    from brain.selfhood.interoception import CHANNEL_INDEX

    brain = tiny_brain.eval()
    memory = torch.zeros(2, brain.cfg.memory_dim)
    for _ in range(40):                                       # past the warm-up, its usual surprise
        brain.self_system.observe(memory, surprise=torch.tensor([1.0, 1.2]))
    felt = brain.self_system.observe(memory, surprise=torch.tensor([0.9, 4.0]))["tensor"]
    surprise = felt[:, CHANNEL_INDEX["surprise"]]
    assert float(surprise[1]) > float(surprise[0]) + 0.2
    alone = brain.self_system.observe(memory[:1], surprise=torch.tensor([4.0]))
    assert abs(float(alone["tensor"][0, CHANNEL_INDEX["surprise"]]) - alone["state"].surprise) < 1e-6
