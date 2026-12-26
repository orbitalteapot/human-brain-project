"""Curriculum, curiosity, losses, and the evaluation harness.

These are the parts that decide *what* is learned and *whether anyone would notice* if
it were not, so most of what is checked here is the failure mode each was written to
prevent rather than the happy path.
"""

from __future__ import annotations

import dataclasses
import math

import pytest
import torch

from brain.config import Config
from brain.curiosity import Curiosity
from brain.curriculum import GATES, Curriculum
from brain.eval import (
    Benchmark,
    CollapseMonitor,
    RegressionAlarm,
    error_rate,
    prediction_vs_baseline,
    retrieval_at_k,
    slot_metrics,
    transcription_metrics,
)
from brain.losses import (
    NegativeQueue,
    contrastive_loss,
    ctc_loss,
    effective_rank,
    masked_mel_loss,
    variance_covariance,
)


# ---------------------------------------------------------------- curriculum
@pytest.fixture
def curriculum() -> Curriculum:
    return Curriculum(dataclasses.replace(Config(), lifetime_experience_hours=100.0, years=18.0))


def test_age_tracks_experience_not_steps(curriculum):
    """The old clock added a fixed 3600s per optimizer step, so the whole curriculum
    shifted when the batch size or the GPU changed."""
    assert curriculum.age_years == 0.0
    curriculum.observe(50 * 3600)  # half the configured lifetime
    assert curriculum.age_years == pytest.approx(9.0)


def test_batch_size_does_not_change_the_schedule(curriculum):
    small = Curriculum(curriculum.cfg)
    large = Curriculum(curriculum.cfg)
    for _ in range(40):
        small.observe(3600)
    for _ in range(10):
        large.observe(4 * 3600)  # four times the batch, a quarter of the steps
    assert small.age_years == pytest.approx(large.age_years)


def test_nothing_linguistic_before_the_first_year(curriculum):
    for gate in ("grounding", "hearing", "reading"):
        assert curriculum.gate(gate) == 0.0
    assert curriculum.gate("vision") == 1.0
    assert curriculum.stage.name == "perception"


def test_no_stage_ever_feeds_a_corpus_for_speaking(curriculum):
    """Every gate and every corpus is on the way *in*, or is text on the way out.

    A 'voice' gate would be a motor objective, and asking for one must raise rather
    than silently score zero — the being has no motor system to open a gate onto.
    """
    from brain.curriculum import STAGES

    assert "voice" not in GATES
    with pytest.raises(KeyError):
        curriculum.gate("voice")
    for stage in STAGES:
        assert "voice" not in stage.diet
        assert sum(stage.diet.values()) == pytest.approx(1.0)


def test_gates_ramp_rather_than_switch(curriculum):
    curriculum.observe(100 * 3600 * (2.0 / 18.0))  # age 2, mid-ramp for grounding
    assert 0.0 < curriculum.gate("grounding") < 1.0


def test_reading_arrives_last(curriculum):
    curriculum.observe(100 * 3600 * (9.0 / 18.0))
    assert curriculum.gate("reading") > 0.0
    assert curriculum.gate("hearing") == 1.0


def test_diet_shifts_from_looking_to_reading(curriculum):
    infant = curriculum.diet()
    curriculum.observe(100 * 3600 * (13.0 / 18.0))
    adolescent = curriculum.diet()
    assert "text" not in infant
    assert adolescent.get("text", 0) > 0


def test_closed_gates_are_skipped_not_downweighted(curriculum):
    """Running a gated module to produce a gradient of exactly zero costs a forward and
    backward pass while weight decay erodes it in the meantime."""
    assert not curriculum.is_open("reading")
    assert curriculum.is_open("vision")


def test_every_named_gate_resolves(curriculum):
    assert set(curriculum.gates()) == set(GATES)


def test_curriculum_state_round_trips(curriculum):
    curriculum.observe(12345.0)
    revived = Curriculum(curriculum.cfg)
    revived.load_state(curriculum.state())
    assert revived.age_years == curriculum.age_years


# ----------------------------------------------------------------- curiosity
def test_noise_earns_no_curiosity():
    """The noisy-TV problem: error that stays high forever is not something to learn."""
    curiosity = Curiosity(warmup_visits=3)
    for _ in range(60):
        curiosity.observe("static", 5.0)
    assert curiosity.progress("static") < 1e-3
    assert curiosity.is_noise("static")


def test_mastered_material_earns_no_curiosity():
    curiosity = Curiosity(warmup_visits=3)
    for _ in range(60):
        curiosity.observe("blank_wall", 0.001)
    assert curiosity.progress("blank_wall") < 1e-3


def test_falling_error_is_rewarded():
    """The only case worth attending to: understanding actually improving."""
    curiosity = Curiosity(warmup_visits=3)
    for step in range(40):
        curiosity.observe("learnable", 5.0 * math.exp(-step / 6))
    assert curiosity.progress("learnable") > 1e-3


def test_attention_goes_to_the_learnable_one():
    curiosity = Curiosity(warmup_visits=3)
    for step in range(40):
        curiosity.observe("static", 5.0)
        curiosity.observe("wall", 0.001)
        curiosity.observe("learnable", 5.0 * math.exp(-step / 6))
    assert curiosity.best(["static", "wall", "learnable"]) == "learnable"


def test_the_untried_is_preferred_over_the_known():
    curiosity = Curiosity(warmup_visits=2)
    for _ in range(20):
        curiosity.observe("known", 1.0)
    assert curiosity.best(["known", "never_opened"]) == "never_opened"


def test_curiosity_state_round_trips():
    curiosity = Curiosity()
    for value in range(20):
        curiosity.observe("stream", 1.0 / (value + 1))
    revived = Curiosity()
    revived.load_state(curiosity.state())
    assert revived.progress("stream") == pytest.approx(curiosity.progress("stream"))


# -------------------------------------------------------------------- losses
def test_the_queue_supplies_the_negatives_a_small_batch_cannot():
    """In-batch negatives number in the single digits here — far too few for InfoNCE."""
    queue = NegativeQueue(dim=16, size=128)
    assert queue.negatives() is None
    queue.enqueue(torch.randn(64, 16))
    assert queue.negatives().shape == (64, 16)

    a, b = torch.randn(4, 16), torch.randn(4, 16)
    assert float(contrastive_loss(a, b, 0.07, queue.negatives())) > float(
        contrastive_loss(a, b, 0.07)
    ), "more negatives is a harder problem"


def test_the_queue_wraps_without_growing():
    queue = NegativeQueue(dim=8, size=16)
    for _ in range(10):
        queue.enqueue(torch.randn(8, 8))
    assert queue.negatives().shape == (16, 8)


def test_variance_term_punishes_a_collapsed_representation():
    """The direct countermeasure to a workspace that has learned to be constant."""
    collapsed = torch.ones(32, 16) * 0.5
    spread = torch.randn(32, 16)
    assert float(variance_covariance(collapsed)[0]) > float(variance_covariance(spread)[0])


def test_effective_rank_detects_a_low_dimensional_representation():
    """Rank and spread catch different collapses, which is why the monitor tracks both.

    Spread catches variation shrinking to nothing. Rank catches variation that is still
    large but confined to a single direction — a representation that appears healthy by
    magnitude while carrying one number's worth of information.
    """
    direction = torch.randn(1, 32)
    rank_one = torch.randn(64, 1) * direction
    healthy = torch.randn(64, 32)
    assert float(effective_rank(rank_one)) < 2.0
    assert float(effective_rank(healthy)) > 10.0


def test_identical_rows_have_rank_one():
    assert float(effective_rank(torch.ones(32, 16))) == pytest.approx(1.0, abs=0.01)


def test_masked_mel_is_scored_only_where_it_was_hidden():
    """Including visible frames would let the model score well by copying its input."""
    target = torch.randn(2, 20, 8)
    prediction = target.clone()
    mask = torch.zeros(2, 20, dtype=torch.bool)
    mask[:, 5:10] = True
    prediction[:, 5:10] += 3.0

    assert float(masked_mel_loss(prediction, target, mask)) > 0.5
    assert float(masked_mel_loss(prediction, target, torch.zeros_like(mask))) == 0.0


def test_ctc_drops_impossible_alignments_instead_of_poisoning_the_batch():
    """CTC needs at least one frame per token; an infeasible pair yields inf otherwise."""
    log_probs = torch.randn(2, 10, 30).log_softmax(dim=-1)
    targets = torch.randint(1, 29, (2, 25))
    lengths = torch.tensor([10, 10])
    loss = ctc_loss(log_probs, targets, lengths, torch.tensor([25, 25]))
    assert float(loss) == 0.0

    mixed = ctc_loss(log_probs, targets, lengths, torch.tensor([4, 25]))
    assert torch.isfinite(mixed) and float(mixed) > 0.0


# ---------------------------------------------------------------------- eval
def test_collapse_monitor_flags_a_flattening_representation():
    monitor = CollapseMonitor(window=40, rank_every=1)
    for _ in range(30):
        monitor.observe(workspace=torch.randn(16, 32))
    assert not monitor.is_collapsing()

    for _ in range(30):
        monitor.observe(workspace=torch.ones(16, 32) * 1e-6)
    assert monitor.is_collapsing()


def test_retrieval_reports_chance_alongside_the_score():
    """A recall number means nothing without knowing what chance was."""
    embeddings = torch.randn(16, 32)
    perfect = retrieval_at_k(embeddings, embeddings.clone())
    assert perfect["recall"] == 1.0
    assert perfect["chance"] == pytest.approx(1 / 16)

    unrelated = retrieval_at_k(torch.randn(64, 32), torch.randn(64, 32))
    assert unrelated["recall"] < 0.2


def test_slot_metrics_detect_one_slot_taking_everything():
    hogged = torch.zeros(2, 3, 4, 49)
    hogged[:, :, 0] = 1.0
    even = torch.full((2, 3, 4, 49), 0.25)
    assert slot_metrics(hogged)["slot_usage_uniformity"] < 0.1
    assert slot_metrics(even)["slot_usage_uniformity"] > 0.99


def test_world_model_is_judged_against_copying_the_present():
    """A predictor that cannot beat 'assume nothing changes' has not learned dynamics."""
    previous = torch.randn(8, 16)
    actual = previous + torch.randn(8, 16) * 0.1
    assert prediction_vs_baseline(actual.clone(), actual, previous)["beats_baseline"]
    assert not prediction_vs_baseline(torch.randn(8, 16) * 5, actual, previous)["beats_baseline"]


def test_word_error_rate_matches_hand_calculation():
    assert error_rate("the fox jumps over", "the fox jumps over") == 0.0
    assert error_rate("the fox jumps over", "the cat jumps over") == pytest.approx(0.25)
    assert error_rate("the fox", "") == 1.0


def test_silence_scores_as_badly_as_it_should():
    """Emitting nothing must not look like a good word error rate."""
    log_probs = torch.full((2, 20, 257), -20.0)
    log_probs[:, :, 0] = 0.0  # all blank
    scores = transcription_metrics(log_probs.log_softmax(-1), ["hello world", "the fox"])
    assert scores["wer"] == 1.0
    assert scores["empty_fraction"] == 1.0


def test_regression_alarm_rolls_back_on_drift():
    """What makes running unattended reasonable rather than a gamble."""
    alarm = RegressionAlarm()
    assert not alarm.check(Benchmark(1, 1.0, {"wer": 0.30}))["should_rollback"]
    assert not alarm.check(Benchmark(2, 2.0, {"wer": 0.25}))["should_rollback"]

    verdict = alarm.check(Benchmark(3, 3.0, {"wer": 0.40}))
    assert verdict["should_rollback"]
    assert verdict["regressions"][0]["metric"] == "wer"


def test_alarm_compares_against_the_best_ever_not_the_last():
    """Slow drift across many cycles is exactly what this exists to catch."""
    alarm = RegressionAlarm()
    alarm.check(Benchmark(1, 1.0, {"bits_per_byte": 2.00}))

    # Each cycle is within tolerance of the one before it, so a comparison against the
    # previous cycle would never fire. Measured against the best ever, the accumulated
    # drift eventually crosses the 5% bound.
    verdicts = [
        alarm.check(Benchmark(step, float(step), {"bits_per_byte": value}))
        for step, value in enumerate([2.04, 2.08, 2.12, 2.16], start=2)
    ]
    assert not verdicts[0]["should_rollback"]
    assert verdicts[-1]["should_rollback"], "gradual erosion must still trigger"


def test_alarm_state_round_trips(tmp_path):
    alarm = RegressionAlarm()
    alarm.check(Benchmark(1, 1.0, {"wer": 0.3}))
    path = tmp_path / "benchmarks.json"
    alarm.save(path)
    assert RegressionAlarm.load(path).best["wer"] == 0.3


# -------------------------------------------------------------------- identity
def test_invariance_objective_learns_to_ignore_nuisance():
    """Recognition has to survive pose and lighting, and nothing else teaches that.

    Identity and nuisance are put in separate subspaces — a fair model of what the
    visual cortex presents once slots have separated an object from its background.
    """
    import torch.nn as nn
    import torch.nn.functional as F

    from brain.losses import identity_invariance_loss

    torch.manual_seed(0)
    slots, dim, batch = 6, 32, 8
    basis = torch.linalg.qr(torch.randn(dim, dim))[0]
    identity_dirs, nuisance_dirs = basis[:, :8], basis[:, 8:14]
    essence = torch.randn(slots, 8) @ identity_dirs.T

    def scene(count=batch):
        samples = []
        for _ in range(count):
            frames = [
                essence + (torch.randn(6) * 1.5) @ nuisance_dirs.T
                + torch.randn(slots, dim) * 0.15
                for _ in range(2)
            ]
            samples.append(torch.stack(frames))
        return torch.stack(samples)

    head = nn.Sequential(nn.Linear(dim, 96), nn.GELU(), nn.Linear(96, 32))
    optimizer = torch.optim.Adam(head.parameters(), lr=3e-3)
    def embed(x):
        return F.normalize(head(x), dim=-1)

    def separability():
        with torch.no_grad():
            sample = scene(1)
            a, b = embed(sample[0, 0]), embed(sample[0, 1])
            same = (a * b).sum(-1).mean()
            other = (a @ b.T).masked_fill(torch.eye(slots, dtype=torch.bool), 0)
            return float(same - other.sum() / (slots * slots - slots))

    before = separability()
    for _ in range(400):
        loss = identity_invariance_loss(embed(scene()))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    assert separability() > before + 0.3, "the same object must become more self-similar"
    assert float(loss) < math.log(batch * slots) * 0.8, "must beat chance clearly"


def test_negatives_come_from_the_whole_batch():
    """Contrasting only against the other slots in one sample gives a handful of
    negatives — the same too-few-negatives failure that makes InfoNCE look like it is
    training while it learns almost nothing."""
    from brain.losses import identity_invariance_loss

    torch.manual_seed(0)
    identity = torch.nn.functional.normalize(torch.randn(8, 2, 6, 32), dim=-1)
    loss = identity_invariance_loss(identity)
    # Chance for batch-wide negatives is ln(8*6); for per-sample it would be ln(6).
    assert float(loss) > math.log(6) * 1.5


def test_identity_loss_needs_two_moments():
    from brain.losses import identity_invariance_loss

    single = torch.randn(4, 1, 6, 32)
    assert float(identity_invariance_loss(single)) == 0.0
