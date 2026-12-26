"""New connections form where they would help, change nothing at birth, and are pruned
when they never come to matter.

The evidence is synthetic and known: one target's error is a fixed linear function of
one source's previous activity, every other pairing is unrelated. The connectome must
find that pairing and only that one, form it silently, and — once it is old enough —
remove a pathway that learned nothing.
"""

from __future__ import annotations

import torch

from brain.regions.connectome import Connectome, Pathway, Schedule, key

SOURCES = {"vision": 16, "memory": 12, "drives": 6}
TARGETS = {"choosing": 8, "speech": 10}


def _connectome(**options):
    options.setdefault("min_evidence", 20)
    options.setdefault("mature_after", 10)
    return Connectome(SOURCES, TARGETS, anatomy=[("memory", "choosing")], rank=4, sketch=16,
                      momentum=0.95, **options)


def _evidence(connectome, steps=200, seed=0):
    generator = torch.Generator().manual_seed(seed)
    mixing = torch.randn(SOURCES["vision"], TARGETS["speech"], generator=generator)
    for _ in range(steps):
        activity = {s: torch.randn(32, d, generator=generator) for s, d in SOURCES.items()}
        errors = {"speech": activity["vision"] @ mixing + 0.3 * torch.randn(32, TARGETS["speech"], generator=generator),
                  "choosing": torch.randn(32, TARGETS["choosing"], generator=generator)}
        connectome.observe(activity, errors)


def test_the_anatomy_is_never_a_candidate():
    connectome = _connectome()
    assert key("memory", "choosing") not in connectome.candidates
    assert key("vision", "speech") in connectome.candidates


def test_it_finds_the_one_pairing_that_would_help():
    connectome = _connectome()
    _evidence(connectome)
    scores = connectome.scores()
    best = max(scores, key=scores.get)
    assert best == key("vision", "speech")
    assert scores[best] > 5.0                      # well above its noise floor
    others = [v for k, v in scores.items() if k != best]
    assert max(others) < 2.0                       # unrelated pairs sit near 1
    formed = connectome.grow(step=1, age=0.0)
    assert formed == [key("vision", "speech")]
    assert connectome.events[-1].kind == "formed"


def test_no_evidence_no_growth():
    connectome = _connectome()
    generator = torch.Generator().manual_seed(1)
    for _ in range(200):
        activity = {s: torch.randn(32, d, generator=generator) for s, d in SOURCES.items()}
        errors = {t: torch.randn(32, d, generator=generator) for t, d in TARGETS.items()}
        connectome.observe(activity, errors)
    assert connectome.grow(step=1, age=0.0) == []


def test_a_new_pathway_changes_nothing_at_birth_and_can_learn():
    pathway = Pathway(16, 10, rank=4)
    activity = torch.randn(5, 16)
    assert torch.equal(pathway(activity), torch.zeros(5, 10))
    pathway(activity).pow(2).sum().backward()      # zero output, zero loss gradient...
    loss = (pathway(activity) - torch.ones(5, 10)).pow(2).sum()
    loss.backward()
    assert pathway.up.weight.grad.abs().sum() > 0  # ...but a real error reaches it


def test_a_pathway_that_never_matters_is_pruned_when_mature():
    connectome = _connectome()
    _evidence(connectome)
    [name] = connectome.grow(step=0, age=0.0)
    inputs = {"speech": torch.randn(32, 10) * 5}
    for _step in range(20):
        connectome.afferent({"vision": torch.randn(32, 16)})
        connectome.note_contribution(inputs)
    assert connectome.prune(step=5, age=0.5) == []           # too young to judge
    assert connectome.prune(step=20, age=0.5) == [name]       # silent: removed
    assert name not in connectome.pathways
    assert connectome.events[-1].kind == "pruned"


def test_a_pathway_that_matters_survives_pruning():
    connectome = _connectome()
    _evidence(connectome)
    [name] = connectome.grow(step=0, age=0.0)
    with torch.no_grad():
        connectome.pathways[name].up.weight.normal_(0, 1.0)
    inputs = {"speech": torch.randn(32, 10)}
    for _ in range(20):
        connectome.afferent({"vision": torch.randn(32, 16)})
        connectome.note_contribution(inputs)
    assert connectome.prune(step=20, age=0.9) == []


def test_development_grows_early_and_prunes_harder_later():
    schedule = Schedule()
    assert schedule.growth(0.0) > schedule.growth(1.0) >= 1
    assert schedule.prune_floor(0.1) < schedule.prune_floor(0.9)


def test_the_formed_connections_survive_a_restart():
    connectome = _connectome()
    _evidence(connectome)
    [name] = connectome.grow(step=3, age=0.0)
    with torch.no_grad():
        connectome.pathways[name].up.weight.fill_(0.5)
    weights, state = connectome.state_dict(), connectome.state()
    again = _connectome()
    again.load_state(state)
    again.load_state_dict(weights)
    assert list(again.pathways) == [name] and again.born[name] == 3
    assert torch.equal(again.pathways[name].up.weight, connectome.pathways[name].up.weight)
    assert torch.equal(again.cross, connectome.cross)
