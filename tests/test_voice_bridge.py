"""The borrowed voice wired into the brain (``brain/regions/voice_bridge.py``), with a tiny local
stand-in voice (a ``ScratchCore`` made here: no download).

* a local voice gets a bridge from the brain's state to prefix vectors in its input, its gain at 0,
  the voice frozen; a text-only voice gets none (it keeps the content-only prompt);
* the bridge's objective lowers the voice's loss on the brain's own words given the state, and only
  the bridge learns;
* the bridge is the brain's: in its state dict, and back from a checkpoint into a fresh brain;
* the night keeps a day's change that helped on held-out moments and undoes one that did not;
* a Mind with a local voice renders through the bridge: no instruction prompt, nothing heard.
"""

from __future__ import annotations

import dataclasses

import torch

from brain.brain import Brain
from brain.config import Config
from brain.core.backend import ScratchCore
from brain.core.model import CoreConfig
from brain.core.tokenizer import ByteTokenizer
from brain.regions import voice_bridge as VB


def tiny():
    """A tiny text brain."""
    return dataclasses.replace(
        Config(), modalities="text", model_dim=64, transformer_heads=4, memory_dim=96,
        transformer_layers=1, frame_encoder_layers=1, temporal_encoder_layers=1, auditory_layers=1,
        text_encoder_layers=1, language_production_layers=1, narrative_layers=1, video_frames=2,
        num_object_slots=3, workspace_audio_tokens=4, workspace_text_tokens=4,
        workspace_memory_tokens=2, text_tokens=32, param_dtype="fp32", episodic_capacity=200)


SAYINGS = ("the cup is red", "a dog ran far")


def voice(knows=()):
    """A tiny local stand-in voice: our own transformer, bytes in and out, made here; ``knows``:
    sentences it is first taught to say (so it is a voice that can say them, as a real one can)."""
    torch.manual_seed(0)
    tokenizer = ByteTokenizer()
    cfg = CoreConfig(dim=32, n_layers=1, n_heads=4, n_kv_heads=2, max_position=256,
                     vocab_size=tokenizer.vocab_size)
    core = ScratchCore(cfg, tokenizer).float()
    if knows:
        optimizer = torch.optim.Adam(core.parameters(), lr=1e-2)
        for step in range(150):
            ids = VB._ids(core, knows[step % len(knows)])
            logits = core(input_ids=ids[:, :-1])
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return core.eval()


def test_a_local_voice_gets_a_bridge_starting_at_nothing_and_a_text_only_one_does_not():
    brain, local = Brain(tiny()), voice()
    bridge = VB.attach(brain, local)
    assert bridge is brain.voice_bridge and bridge.voice_dim == 32 and bridge.state_dim == 64
    assert float(bridge.gain.detach()) == 0.0
    assert torch.count_nonzero(bridge(torch.randn(2, 64))) == 0          # an untrained bridge adds nothing
    assert not any(p.requires_grad for p in local.parameters())          # the voice is frozen
    assert VB.attach(Brain(tiny()), object()) is None                    # text-only: the prompt stays
    assert any(k.startswith("voice_bridge.") for k in brain.state_dict())


def test_the_bridge_learns_to_carry_the_brains_words_and_only_the_bridge_learns():
    """The voice can say both sentences; which one the brain says is in its state alone. Before the
    bridge learns the voice cannot tell (the first word is a guess); after, the state tells it."""
    brain, local = Brain(tiny()), voice(knows=SAYINGS)
    bridge = VB.attach(brain, local)
    frozen = {k: v.clone() for k, v in local.state_dict().items()}
    torch.manual_seed(1)
    states = torch.randn(2, 64)
    drafts = list(SAYINGS)
    with torch.no_grad():
        before = [float(bridge.loss(local, states[i:i + 1], drafts[i])) for i in range(2)]
    for step in range(200):
        i = step % 2
        bridge.renders = 0                                               # none held out here
        bridge.learn(local, states[i:i + 1], drafts[i], lr=1e-2)
    with torch.no_grad():
        after = [float(bridge.loss(local, states[i:i + 1], drafts[i])) for i in range(2)]
    assert all(a < b - 0.1 for a, b in zip(after, before)), (before, after)
    assert float(bridge.gain.detach()) != 0.0
    assert all(torch.equal(frozen[k], v) for k, v in local.state_dict().items())
    said = bridge.render(local, states[:1], drafts[0], max_new_tokens=8)
    assert isinstance(said, str)


def test_the_bridge_comes_back_from_a_checkpoint(tmp_path):
    from brain.checkpoint import load_compatible

    brain = Brain(tiny())
    bridge = VB.attach(brain, voice())
    with torch.no_grad():
        bridge.gain.fill_(0.5)
        bridge.project.weight.normal_()
    fresh = Brain(tiny())
    assert getattr(fresh, "voice_bridge", None) is None
    load_compatible(fresh, brain.state_dict())
    assert fresh.voice_bridge is not None and float(fresh.voice_bridge.gain) == 0.5
    assert torch.equal(fresh.voice_bridge.project.weight, bridge.project.weight)


def test_the_night_keeps_a_day_that_helped_and_undoes_one_that_did_not():
    brain, local = Brain(tiny()), voice(knows=SAYINGS)
    bridge = VB.attach(brain, local)
    torch.manual_seed(2)
    states = torch.randn(2, 64)
    bridge.begin_day()
    for step in range(160):                                              # one in four held out
        i = step % 2
        bridge.learn(local, states[i:i + 1], SAYINGS[i], lr=1e-2)
    assert len(bridge.held) >= VB.HELD_LEAST
    kept = bridge.judge(local)
    assert kept["kept"] and kept["with"] < kept["without"]
    learned = {k: v.clone() for k, v in bridge.state_dict().items()}
    # A day that only hurts: the night's weights come back.
    for step in range(8):
        bridge.learn(local, states[step % 2:step % 2 + 1], SAYINGS[step % 2])
    with torch.no_grad():
        bridge.project.weight.add_(torch.randn_like(bridge.project.weight) * 50.0)
    undone = bridge.judge(local)
    assert not undone["kept"]
    assert all(torch.equal(learned[k], v) for k, v in bridge.state_dict().items())


def test_a_mind_with_a_local_voice_renders_through_the_bridge_with_no_prompt(tmp_path):
    from brain.agency.mind import Instruments, Mind
    from brain.interface import InteractionSession
    from brain.regions.basal_ganglia import ACTIONS

    cfg = tiny()
    torch.manual_seed(0)
    session = InteractionSession(Brain(cfg).eval(), cfg, torch.device("cpu"), ear_backend="learned")
    local = voice()
    seen = []
    real = local.generate_ids

    def spy(**kwargs):
        seen.append(kwargs)
        return real(**kwargs)

    local.generate_ids = spy
    mind = Mind(session, Instruments(voice=local), journal=tmp_path / "journal.txt")
    assert mind.voice_bridge is session.model.voice_bridge
    mind._own_voice = lambda: "cup table"
    original = mind.decide

    def report():
        choice = original()
        choice.update(action="report", index=ACTIONS.index("report"),
                      probability=choice["probabilities"]["report"])
        return choice

    mind.decide = report
    result = mind.turn("where is the cup?", "Ada")
    assert seen and "inputs_embeds" in seen[-1] and "input_ids" not in seen[-1]
    assert seen[-1]["inputs_embeds"].shape[1] == VB.TOKENS + len("cup table\n")
    assert result["draft"] == "cup table"
    assert any(row["purpose"] == "reply" for row in mind.instruments.log)
    assert mind.voice_bridge.renders == 1
    assert mind.night_of_the_voice()["kept"] is False                  # too few held out to tell


def _living_with_bridge(tmp_path):
    """A life (``test_day_learning._living``) whose mind speaks with a tiny local voice through a bridge
    that learned something by day (its weights no longer the newborn's)."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_day_learning import _living

    living = _living(tmp_path, "--day-learning", "off")
    local = voice()
    living.mind.instruments.voice = local
    living.mind.voice_bridge = bridge = VB.attach(living.model, local)
    with torch.no_grad():
        bridge.gain.fill_(0.5)
        bridge.project.weight.normal_()
    return living, local, bridge


def test_the_bridge_the_day_trained_is_in_the_checkpoint_the_night_saves(tmp_path):
    from brain.checkpoint import load_compatible

    living, _, bridge = _living_with_bridge(tmp_path)
    try:
        bridge.begin_day()                                   # nothing to judge: the day's weights stay
        living._phases()
        trainer = living.trainer
        state = trainer.model.state_dict()
        assert torch.equal(state["voice_bridge.project.weight"].to(bridge.project.weight), bridge.project.weight)
        saved = tmp_path / "saved.pt"
        trainer.save(saved)
        fresh = Brain(living.cfg)
        from brain.checkpoint import load_payload

        load_compatible(fresh, load_payload(saved)["model"])
        assert fresh.voice_bridge is not None and float(fresh.voice_bridge.gain) == 0.5    # a restart has it
    finally:
        living.trainer = None
        living.close()


def test_the_nights_judgement_of_the_bridge_is_what_the_night_keeps_beside_its_fast_consolidation(tmp_path):
    """The day's change to the bridge is undone at night (too few moments held out to tell); its layer's
    fast trace helped and is made permanent. What the night's brain takes (and its checkpoint keeps, and
    the living brain takes back in the morning) is the judged bridge with the consolidation in it."""
    from test_plasticity import _layer, _taught_layers

    living, _, bridge = _living_with_bridge(tmp_path)
    try:
        bridge.begin_day()
        night = {k: v.clone() for k, v in bridge.state_dict().items()}
        with torch.no_grad():
            bridge.project.weight.add_(torch.randn_like(bridge.project.weight))    # the day's change
        fast = living.fast
        _taught_layers(fast, "voice_bridge.project", "hippocampus.retrieval_query")          # it helps
        group, index, _ = _layer(fast, "voice_bridge.project")
        trace = group.change(index).clone()
        phases = living._phases()
        phases["voice"](0.01)
        how = living._fast_decision["report"]["layers"]["by_layer"]["voice_bridge.project"]["consolidated"]
        judged = night["project.weight"] + how["lambda"] * trace
        assert torch.allclose(bridge.project.weight, judged, atol=1e-5)          # undone, and consolidated
        kept = living.trainer.model.state_dict()["voice_bridge.project.weight"]
        assert torch.allclose(kept, judged, atol=1e-5)                             # what the night keeps
        assert float(living.trainer.model.state_dict()["voice_bridge.gain"]) == float(night["gain"])
    finally:
        living.trainer = None
        living.close()


def test_a_bridge_attached_again_lets_go_of_the_one_before(tmp_path):
    """Each time a voice of another width is attached, its new bridge is traced and the old bridge's
    traces, hooks and bytes are let go of: a life that changes its voice does not keep every old one."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_plasticity import _quiet_log

    from brain.plasticity import FastConnections, FastSettings

    brain = Brain(tiny())
    fast = FastConnections(brain, FastSettings(held_every=0, budget=64 * 2**20), log=_quiet_log)
    groups, planned = len(fast.layers.groups), fast.layers.plan.bytes
    first = VB.attach(brain, voice())
    assert "voice_bridge.project" in fast.layers.where
    once = (len(fast.layers.groups), fast.layers.plan.bytes)
    for width in (48, 64, 32):
        local = voice()
        local.hidden_size = width                           # a voice of another width: a new bridge
        VB.attach(brain, local)
    assert brain.voice_bridge is not first and brain.voice_bridge.voice_dim == 32
    assert (len(fast.layers.groups), fast.layers.plan.bytes) == once and once[0] > groups and once[1] > planned
    assert not first.project._forward_hooks and not first.project._forward_pre_hooks   # the old one let go
    assert fast.layers.where["voice_bridge.project"][0].modules[0] is brain.voice_bridge.project


def test_a_judgement_of_the_bridge_that_failed_is_said_to_have_left_it_as_it_was():
    """The night's judgement of the bridge raised: nothing was undone, and its phase says so."""
    import threading
    from types import SimpleNamespace

    import live_in_world

    def fails():
        raise RuntimeError("the voice is away")

    life = SimpleNamespace(mind=SimpleNamespace(voice_bridge=object(), night_of_the_voice=fails),
                           lock=threading.RLock())
    live_in_world.Living._voice_at_night(life)
    said = live_in_world.Living._voice_summary(life._voice_decision)
    assert said["kept"] is False and "not judged" in said["summary"] and "undone" not in said["summary"]
    assert "undone" in live_in_world.Living._voice_summary({"kept": False, "why": "too few"})["summary"]
