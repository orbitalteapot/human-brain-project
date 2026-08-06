"""Memory: episodes, event boundaries, narrative state, and surviving a shutdown."""

from __future__ import annotations

import dataclasses

import pytest
import torch

from brain.config import Config
from brain.memory import EpisodicStore, EventSegmenter, MindState, NarrativeCortex, batch_boundaries


@pytest.fixture
def store() -> EpisodicStore:
    return EpisodicStore(dim=16, capacity=8)


# ------------------------------------------------------------------ episodic
def test_episodes_are_written_and_found_by_meaning(store):
    target = torch.ones(16)
    store.write(target, text="the fox jumped")
    for _ in range(4):
        store.write(torch.randn(16), text="something else")

    found = store.search(target, top_k=1)
    assert found and found[0].text == "the fox jumped"


def test_raw_text_is_kept_so_memory_can_be_read(store):
    """Storing only embeddings would leave it behaving as if it remembered, with no
    way to check whether it did."""
    store.write(torch.randn(16), text="you said the sky was grey")
    assert store.recent(1)[0].text == "you said the sky was grey"


def test_the_ring_overwrites_the_oldest(store):
    for index in range(12):  # capacity is 8
        store.write(torch.randn(16), text=f"episode {index}")
    assert len(store) == 8
    assert "episode 0" not in {e.text for e in store.recent(8)}


def test_pruning_keeps_the_salient(store):
    for index in range(8):
        store.write(torch.randn(16), text=f"e{index}", salience=float(index))
    dropped = store.prune(keep=3)
    assert dropped == 5
    assert len(store) == 3
    assert {e.text for e in store.recent(3)} == {"e5", "e6", "e7"}


def test_store_survives_a_round_trip(store, tmp_path):
    store.write(torch.ones(16), text="remembered", salience=0.7, age_years=1.5)
    path = tmp_path / "episodes.pt"
    store.save(path)

    revived = EpisodicStore.load(path)
    assert len(revived) == 1
    episode = revived.recent(1)[0]
    assert episode.text == "remembered" and episode.age_years == 1.5
    assert revived.search(torch.ones(16), 1)[0].text == "remembered"


def test_searching_an_empty_store_is_not_an_error(store):
    assert store.search(torch.randn(16)) == []
    assert store.active().shape[0] == 0


def test_wrong_sized_vector_is_rejected(store):
    with pytest.raises(ValueError, match="episode vector"):
        store.write(torch.randn(9))


# ---------------------------------------------------------------- boundaries
def test_boundaries_fire_on_surprise_not_on_a_timer():
    segmenter = EventSegmenter(percentile=0.8, warmup=20, min_windows=1)
    for _ in range(40):
        segmenter.observe(0.1)  # a predictable stretch
    quiet = segmenter.boundaries
    assert segmenter.observe(10.0), "a spike in surprise must close an episode"
    assert segmenter.boundaries == quiet + 1


def test_no_boundaries_before_the_threshold_is_known():
    """A fixed threshold would fire constantly early on and never once the model is good."""
    segmenter = EventSegmenter(percentile=0.8, warmup=32)
    assert not any(segmenter.observe(5.0) for _ in range(10))
    assert segmenter.threshold is None


def test_minimum_episode_length_is_respected():
    segmenter = EventSegmenter(percentile=0.5, warmup=5, min_windows=4)
    for _ in range(10):
        segmenter.observe(0.1)
    fired = [segmenter.observe(9.0) for _ in range(3)]
    assert fired.count(True) <= 1, "episodes must not be one window long"


def test_threshold_adapts_as_the_world_model_improves():
    """The bar for 'surprising' is a running percentile over the last ``window``
    observations, so it falls as prediction improves — but only once the older,
    worse errors have aged out of that window."""
    segmenter = EventSegmenter(percentile=0.8, warmup=10, window=50)
    for _ in range(50):
        segmenter.observe(5.0)
    high = segmenter.threshold

    for _ in range(25):  # half the window replaced: still dominated by the old errors
        segmenter.observe(0.05)
    assert segmenter.threshold == high

    for _ in range(25):  # window now fully replaced
        segmenter.observe(0.05)
    assert segmenter.threshold < high


def test_batch_segmentation_matches_the_percentile():
    surprise = torch.arange(20).float().reshape(2, 10)
    flags = batch_boundaries(surprise, percentile=0.9)
    assert flags.shape == surprise.shape
    assert flags[-1, -1], "the most surprising moment must be a boundary"


def test_segmenter_state_round_trips():
    segmenter = EventSegmenter(percentile=0.8, warmup=5)
    for value in range(20):
        segmenter.observe(value * 0.1)
    revived = EventSegmenter(percentile=0.8, warmup=5)
    revived.load_state(segmenter.state())
    assert revived.boundaries == segmenter.boundaries
    assert revived.threshold == segmenter.threshold


# ----------------------------------------------------------------- narrative
@pytest.fixture(scope="module")
def cfg() -> Config:
    return dataclasses.replace(
        Config(), model_dim=32, transformer_heads=4, narrative_layers=1, param_dtype="fp32"
    )


def test_narrative_runs_over_events_not_windows(cfg):
    cortex = NarrativeCortex(cfg)
    result = cortex(torch.randn(2, 5, cfg.model_dim))
    assert result["state"].shape == (2, cfg.model_dim)
    assert result["trace"].shape == (2, 5, cfg.model_dim)
    assert result["predicted_next"].shape == (2, 5, cfg.model_dim)


def test_next_event_prediction_is_causal(cfg):
    """Predicting event i+1 must not be allowed to look at it."""
    cortex = NarrativeCortex(cfg).eval()
    events = torch.randn(1, 4, cfg.model_dim)
    with torch.no_grad():
        original = cortex(events)["predicted_next"][:, 0]
        events[:, 3] += 100.0  # change only the future
        altered = cortex(events)["predicted_next"][:, 0]
    assert torch.allclose(original, altered, atol=1e-4)


def test_single_event_has_nothing_to_predict(cfg):
    cortex = NarrativeCortex(cfg)
    assert float(cortex.next_event_loss(torch.randn(2, 1, cfg.model_dim))) == 0.0


# --------------------------------------------------------------- persistence
def test_mind_state_survives_a_shutdown(tmp_path):
    """The failure this exists to fix: every restart used to be amnesia."""
    state = MindState(memory=torch.randn(1, 32), experience_seconds=7200.0, steps=42)
    state.remember_turn("you", "the sky is grey today", timestamp=1.0, age_years=2.0)
    state.remember_turn("being", "grey", timestamp=2.0, age_years=2.0)

    path = tmp_path / "mind.state"
    state.save(path)
    revived = MindState.load(path)

    assert revived.steps == 42
    assert revived.experience_seconds == 7200.0
    assert torch.allclose(revived.memory, state.memory)
    assert revived.transcript[0].text == "the sky is grey today"
    assert revived.recent_dialogue(1)[0].speaker == "being"


def test_age_comes_from_experience_not_step_count():
    state = MindState(experience_seconds=365.2425 * 24 * 3600, steps=1)
    assert state.age_years == pytest.approx(1.0)


def test_blank_turns_are_not_remembered():
    state = MindState()
    state.remember_turn("you", "   ", timestamp=0.0)
    assert state.transcript == []


def test_missing_state_file_is_a_fresh_mind(tmp_path):
    assert MindState.load_or_new(tmp_path / "absent.state").steps == 0


# ---------------------------------------------------------------- recognition
def test_a_face_seen_before_is_familiar(store):
    """What the camera shows now, matched against appearance alone."""
    face = torch.randn(16)
    store.write(torch.randn(16), text="hello, I am Kenneth", visual=face)
    for index in range(4):
        store.write(torch.randn(16), text=f"someone else {index}", visual=torch.randn(16))

    seen = store.recognize(face + torch.randn(16) * 0.05)
    assert seen["seen_before"]
    assert seen["familiarity"] > 0.9
    assert seen["episodes"][0].text == "hello, I am Kenneth"


def test_a_stranger_is_not_claimed_as_familiar(store):
    for index in range(5):
        store.write(torch.randn(16), text=f"known {index}", visual=torch.randn(16))
    stranger = store.recognize(torch.randn(16))
    assert not stranger["seen_before"]


def test_recognition_needs_a_visual_signature(store):
    """Episodes from reading have no appearance; they must not answer a face query."""
    store.write(torch.randn(16), text="a passage from a book")  # no visual=
    assert store.recognize(torch.randn(16))["seen_before"] is False
    assert store.recognize(torch.randn(16))["familiarity"] == 0.0


def test_appearance_is_keyed_separately_from_the_situation(store):
    """A familiar face in an unfamiliar room must still match on the face."""
    face = torch.randn(16)
    store.write(torch.ones(16), text="in the kitchen", visual=face)
    match = store.recognize(face)
    assert match["familiarity"] > 0.99, "the multimodal mixture must not dilute the face"


def test_recognition_survives_a_restart(store, tmp_path):
    """Recognizing you tomorrow is the whole point; it cannot live only in RAM."""
    face = torch.randn(16)
    store.write(torch.randn(16), text="I am Kenneth", visual=face)
    path = tmp_path / "episodes.pt"
    store.save(path)

    revived = EpisodicStore.load(path)
    seen = revived.recognize(face)
    assert seen["seen_before"] and seen["episodes"][0].text == "I am Kenneth"


def test_pruning_keeps_faces_with_their_episodes(store):
    """A visual bank that drifted out of step with its episodes would misidentify."""
    faces = [torch.randn(16) for _ in range(8)]
    for index, face in enumerate(faces):
        store.write(torch.randn(16), text=f"person {index}", salience=float(index), visual=face)

    store.prune(keep=3)
    match = store.recognize(faces[7])
    assert match["episodes"][0].text == "person 7", "face and episode must stay paired"


# ------------------------------------------------------------------ entities
@pytest.fixture
def entities():
    from brain.memory import EntityStore

    torch.manual_seed(0)  # deterministic: matching is threshold-sensitive by design
    return EntityStore(dim=32, exemplars=8, threshold=0.72)


def _view(base: torch.Tensor, drift: float = 0.05) -> torch.Tensor:
    """The same thing, looked at again — different pose, light, distance.

    The default drift models a *trained* identity space, where the invariance objective
    has already pulled views of one object together (similarity ~0.93). Larger drifts
    sit on the matching threshold and make these tests flaky rather than informative.
    """
    return torch.nn.functional.normalize(base + torch.randn_like(base) * drift, dim=-1)


def test_meeting_someone_twice_is_one_entity(entities):
    person = torch.nn.functional.normalize(torch.randn(32), dim=-1)
    first, _, is_new = entities.observe(_view(person))
    assert is_new
    _, score, is_new_again = entities.observe(_view(person))
    assert not is_new_again, "the second sighting must not create a stranger"
    assert score > entities.threshold
    assert len(entities) == 1


def test_different_people_stay_different(entities):
    for _ in range(5):
        entities.observe(torch.nn.functional.normalize(torch.randn(32), dim=-1))
    assert len(entities) == 5


def test_naming_turns_familiarity_into_identity(entities):
    person = torch.nn.functional.normalize(torch.randn(32), dim=-1)
    entities.name_current(_view(person), "Kenneth")

    match, score = entities.match(_view(person))
    assert match.name == "Kenneth" and score > entities.threshold
    assert entities.by_name("kenneth") is not None, "lookup should not be case-sensitive"


def test_recognition_improves_with_every_encounter(entities):
    """Each meeting adds a view, so the next one is easier — as it is for people."""
    person = torch.nn.functional.normalize(torch.randn(32), dim=-1)
    entity, _, _ = entities.observe(_view(person))
    entities.name(entity.identifier, "Kenneth")
    for _ in range(6):
        entities.observe(_view(person))

    assert entities.entities[0].encounters == 7
    assert int(entities.filled[0]) > 1, "several views must be kept, not one average"


def test_views_too_far_apart_fragment_into_separate_entities(entities):
    """Honest behaviour, and the reason the invariance objective exists.

    Matching is a similarity threshold. In an *untrained* identity space the same person
    under very different conditions falls below it and becomes two entities. What fixes
    that is not a looser threshold — which would merge different people — but training
    the embedding so a person's views land close together in the first place.
    """
    person = torch.nn.functional.normalize(torch.randn(32), dim=-1)
    entities.observe(_view(person))
    for _ in range(6):
        entities.observe(_view(person, drift=0.35))

    assert len(entities) > 1, "wildly varying views do fragment; this is expected"


def test_exemplars_stay_spread_rather_than_duplicated(entities):
    """Sixteen near-identical frames of one moment are worth less than varied views."""
    person = torch.nn.functional.normalize(torch.randn(32), dim=-1)
    entities.observe(person)
    for _ in range(40):
        entities.observe(_view(person, 0.15))

    kept = entities.bank[0][: int(entities.filled[0])]
    similarity = kept @ kept.T
    similarity.fill_diagonal_(0.0)
    assert float(similarity.max()) < 0.999, "duplicate exemplars waste the budget"


def test_entities_survive_a_restart(entities, tmp_path):
    """Recognizing you tomorrow cannot depend on the process staying up."""
    from brain.memory import EntityStore

    person = torch.nn.functional.normalize(torch.randn(32), dim=-1)
    entities.name_current(_view(person), "Kenneth")
    for _ in range(4):
        entities.observe(_view(person, 0.15))

    path = tmp_path / "entities.pt"
    entities.save(path)
    revived = EntityStore.load(path)

    assert len(revived) == len(entities)
    match, score = revived.match(_view(person))
    assert match.name == "Kenneth" and score > revived.threshold


def test_an_empty_store_recognizes_nobody(entities):
    match, score = entities.match(torch.randn(32))
    assert match is None and score == 0.0
