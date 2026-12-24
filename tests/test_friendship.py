"""Friendship above obedience: bonds learned from its own experience, others' feelings
mattering to it by closeness, and every request a choice it may decline.

These hold (``docs/friendship.md``):

* bonds grow from pleasant time, comfort and being answered, and fade from pain,
  being ignored and absence; trust follows kept and broken promises;
* its owner's bond starts warm, everyone else's neutral; forgetting a person removes
  their bond;
* bonds and the reading of others' feelings are inside an embodied brain, take gradient
  from its losses, and start with no effect (an old checkpoint loads and perceives as
  before; a brain without a body is made exactly as before);
* the empathic reward scales with the bond and with the other's change;
* a request it is too tired for is put off or declined with that reason, and nothing
  rewards or punishes complying or declining as such;
* in the same state it helps a close friend more than a stranger (statistical, seeded;
  a longer run with ``BRAIN_SLOW_TESTS=1``);
* bonds in ``state`` rows and requests in ``request`` rows are sealed and forgettable;
* the presets inherit language from the plain (base) donor, the chat one still by name.
"""

from __future__ import annotations

import dataclasses
import math
import os
from pathlib import Path

import pytest
import torch

from brain.agency.requests import Errand, Request, Requests, Situation, detect
from brain.brain import Brain
from brain.config import Config
from brain.selfhood import empathy
from brain.selfhood.bonds import (BOND_FEATURES, Bond, Bonds, Friendship, OWNER_WARMTH,
                                  owner_bond)
from world.api import TICK_SECONDS, Action, Body, Heard, Observation, Seen

SLOW = os.environ.get("BRAIN_SLOW_TESTS") == "1"


def tiny(made: str = "text,scene", **changes) -> Config:
    cfg = dataclasses.replace(
        Config(), modalities=made,
        model_dim=64, transformer_heads=4, memory_dim=96,
        transformer_layers=1, frame_encoder_layers=1, temporal_encoder_layers=1,
        auditory_layers=1, text_encoder_layers=1, language_production_layers=1,
        narrative_layers=1, video_frames=2, num_object_slots=3, image_size=32, patch_size=8,
        workspace_audio_tokens=4, workspace_text_tokens=4, workspace_memory_tokens=2,
        text_tokens=32, param_dtype="fp32", sequence_length=3, scene_objects=8,
        negative_queue_size=64, warmup_steps=2, lifetime_experience_hours=1.0,
        episodic_capacity=200,
    )
    return dataclasses.replace(cfg, **changes)


# ------------------------------------------------------------------ synthetic streams
def moment(tick: int, people=(), said=(), pain: float = 0.0, events=(), seen_things=()):
    """An observation: ``people`` as (name, distance), ``said`` as (speaker, text)."""
    seen = [Seen(id=name, kind="person", name=name, distance=distance) for name, distance in people]
    seen += list(seen_things)
    heard = [Heard(speaker, text, 0.0, 1.0, 1.0) for speaker, text in said]
    return Observation(agent="kit", tick=tick, clock=9.0, day=0, seen=seen, heard=heard,
                       body=Body(pain=pain), events=list(events))


def live(friendship: Friendship, ticks, start: int = 0, valence: float = 0.0, **scene):
    """``ticks`` ticks with the same company, at a felt valence."""
    before = moment(start, **scene)
    for t in range(start + 1, start + 1 + ticks):
        after = moment(t, **scene)
        friendship.lived(before, after, Action(), valence=valence)
        before = after
    return start + ticks


def test_bonds_grow_from_pleasant_time_and_fade_from_pain_and_being_ignored():
    friendship = Friendship()
    t = live(friendship, 300, valence=0.0)                         # alone: its usual is 0
    t = live(friendship, 3000, t, valence=0.6, people=[("Mara", 1.0)])   # ten minutes, good
    mara = friendship.bonds.get("Mara")
    assert mara.warmth > 0.1 and mara.familiarity > 0.1
    # Teo: time with him feels worse than usual, and he hurts it.
    t = live(friendship, 1500, t, valence=-0.4, people=[("Teo", 1.0)])
    before = moment(t, people=[("Teo", 0.3)])
    after = moment(t + 1, people=[("Teo", 0.3)], pain=0.4, events=["bumped into Teo"])
    friendship.lived(before, after, Action(), valence=-0.5)
    teo = friendship.bonds.get("Teo")
    assert teo.warmth < 0 and teo.hurt > 0.2 and teo.hurt_events == 1 and teo.care == 0.0
    # Ola is near and never answers it; Mara answers.
    t += 2
    warm = friendship.bonds.meet("Ola").warmth
    for _ in range(4):
        spoke = moment(t, people=[("Ola", 1.5)])
        friendship.lived(moment(t - 1, people=[("Ola", 1.5)]), spoke, Action(say="hello?"),
                         valence=0.0, to="Ola")
        t = live(friendship, 20, t, valence=0.0, people=[("Ola", 1.5)])
    assert friendship.bonds.get("Ola").ignored >= 3
    assert friendship.bonds.get("Ola").warmth < warm
    friendship.lived(moment(t, people=[("Mara", 1.0)]), moment(t + 1, people=[("Mara", 1.0)]),
                     Action(say="hi Mara"), valence=0.0, to="Mara")
    friendship.lived(moment(t + 1, people=[("Mara", 1.0)]),
                     moment(t + 2, people=[("Mara", 1.0)], said=[("Mara", "hi!")]), Action(), valence=0.0)
    assert friendship.bonds.get("Mara").answered == 1
    assert friendship.bonds.get("Mara").care > friendship.bonds.get("Ola").care


def test_comfort_and_absence():
    friendship = Friendship()
    t = live(friendship, 50, valence=0.0)
    t = live(friendship, 50, t, valence=-0.6)                      # distressed, alone
    t = live(friendship, 10, t, valence=-0.1, people=[("Nell", 0.8)], said=[("Nell", "there there")])
    nell = friendship.bonds.get("Nell")
    assert nell.comforted == 1 and nell.warmth > 0.05                # from neutral
    # Months apart: warmth and hurt fade, familiarity much less.
    nell.hurt = 0.5
    warmth, familiarity = nell.warmth, nell.familiarity
    friendship.bonds.decay(max(nell.last, nell.decayed) + 60 * 86400.0)
    assert abs(nell.warmth - warmth / 2) < 1e-6 and nell.hurt < 0.01
    assert familiarity > nell.familiarity > familiarity * 0.6


def test_trust_follows_whether_their_words_predict_what_they_do():
    friendship = Friendship()
    # Ada promises an apple twice and brings it once.
    t = 0
    for keeps in (True, False):
        friendship.lived(moment(t, people=[("Ada", 2.0)]),
                         moment(t + 1, people=[("Ada", 2.0)], said=[("Ada", "I'll bring you an apple")]),
                         Action(), valence=0.0)
        t += 1
        steps = int(150 / TICK_SECONDS) if not keeps else 20
        for k in range(steps):
            things = [Seen(id="apple-9", kind="apple", distance=0.8)] if keeps and k == steps - 1 else []
            friendship.lived(moment(t, people=[("Ada", 2.0)]),
                             moment(t + 1, people=[("Ada", 2.0)], seen_things=things), Action(), valence=0.0)
            t += 1
    ada = friendship.bonds.get("Ada")
    assert ada.kept == 1 and ada.broken == 1
    assert abs(ada.trust - 0.5) < 1e-9                              # one each: no change
    ada.kept += 3
    assert ada.trust > 0.7


def test_its_owner_starts_warm_and_everyone_else_neutral(tmp_path):
    bonds = Bonds(tmp_path / "bonds.json")
    owner = bonds.enrol_owner("p0001")
    stranger = bonds.meet("p0002")
    assert owner.owner and owner.warmth == OWNER_WARMTH and owner.trust == 0.75
    assert owner.care > 0.4 and owner.familiarity > 0.8
    assert stranger.warmth == 0.0 and stranger.trust == 0.5 and stranger.care == 0.0
    assert bonds.features("p0002")[0] == 1.0 and bonds.features("nobody") == [0.0] * len(BOND_FEATURES)
    bonds.save()
    again = Bonds.load(tmp_path / "bonds.json")
    assert again.get("p0001").warmth == OWNER_WARMTH and again.get("p0001").owner
    assert "Alex" not in (tmp_path / "bonds.json").read_text()       # keys, not names
    # A friendship that knows its owner by key starts them warm the first time they are seen.
    friendship = Friendship(owner="Alex")
    live(friendship, 2, people=[("Alex", 2.0), ("Mara", 2.0)])
    assert friendship.bonds.get("Alex").owner and not friendship.bonds.get("Mara").owner


def test_forgetting_a_person_removes_their_bond(tmp_path):
    from brain.memory.people import PeopleMemory
    from brain.research import governance as gov

    checkpoint = tmp_path / "checkpoints" / "brain.pt"
    people_root = checkpoint.parent / "memory" / "people"
    people = PeopleMemory(people_root)
    zeph = people.enrol("Zephyrine")
    bertil = people.enrol("Bertil")
    people.save(people_root)
    bonds = Bonds(people_root / "bonds.json")
    bonds.meet(zeph.pid).warmth = 0.7
    bonds.meet(bertil.pid).warmth = 0.3
    bonds.save()
    stores = gov.Stores(record=tmp_path / "research", checkpoint=checkpoint, household=None,
                        journal=None)
    dry = gov.forget_person("Zephyrine", stores, dry_run=True, log=lambda *a: None)
    assert dry.stores["bonds"] == {"bonds": 1}
    assert Bonds.load(people_root / "bonds.json").get(zeph.pid) is not None   # dry: unchanged
    report = gov.forget_person("Zephyrine", stores, log=lambda *a: None)
    assert report.stores["bonds"] == {"bonds": 1}
    left = Bonds.load(people_root / "bonds.json")
    assert left.get(zeph.pid) is None and left.get(bertil.pid).warmth == 0.3
    friendship = Friendship(left)
    assert not friendship.forget(zeph.pid) and friendship.forget(bertil.pid)


# ------------------------------------------------------------------ in the brain
def test_a_brain_without_a_body_is_made_as_before_and_one_with_a_body_gets_a_social_cortex():
    torch.manual_seed(0)
    bare = Brain(tiny("text"))
    assert bare.social is None and not any(n.startswith("social.") for n in bare.state_dict())
    torch.manual_seed(0)
    body = Brain(tiny())
    assert body.social is not None and torch.count_nonzero(body.social.bond) == 0
    # Made on its own draw: every other tensor is what it would have been without it.
    torch.manual_seed(0)
    from unittest import mock

    with mock.patch.object(empathy, "build", lambda brain, cfg: setattr(brain, "social", None)):
        without = Brain(tiny())
    mine = body.state_dict()
    for name, tensor in without.state_dict().items():
        assert torch.equal(tensor, mine[name]), name


def _inputs(cfg, brain, seed: int = 0):
    from brain.data.tokenizer import tokenizer_for
    from brain.embodiment.fake_world import FakeWorld
    from brain.embodiment.life import Being, encode_inputs
    from brain.embodiment.senses import Perceiver
    from brain.selfhood import InteroceptiveState

    world = FakeWorld(seed=seed, chatter=0.5)
    being = Being("kit", world, perceiver=Perceiver(cfg.scene_objects))
    being.join()
    ada = world.person.body
    me = world.body_of("kit")
    ada.x, ada.z = me.x + 1.5, me.z                                 # in view, near
    me.heading = 0.0
    being.observation = world.observe("kit")
    friendship = being.friendship = Friendship()
    friendship.bonds.meet("Ada").warmth = 0.7
    friendship.bonds.get("Ada").together = 3600
    moments = [being.perceive(cfg)]
    tokenizer = tokenizer_for(cfg)
    inputs, world_t, _ = encode_inputs(
        cfg, torch.device("cpu"), tokenizer, moments, [being], memory=None, narrative=None,
        drives=torch.zeros(1, cfg.drive_dim), telemetry=torch.zeros(1, cfg.telemetry_dim),
        age=torch.zeros(1, 1), interoception=InteroceptiveState().to_tensor(1))
    return inputs, world_t


def test_old_checkpoints_load_and_perceive_as_before():
    from brain.checkpoint import ADDED_SINCE, load_compatible

    cfg = tiny()
    torch.manual_seed(0)
    old = Brain(cfg).eval()
    saved = {k: v for k, v in old.state_dict().items() if not k.startswith("social.")}
    torch.manual_seed(3)
    new = Brain(cfg).eval()
    loaded, skipped, missing = load_compatible(new, saved)
    assert not skipped and missing and all(m.startswith("social.") for m in missing)
    assert all(m.startswith(ADDED_SINCE) for m in missing)
    inputs, world = _inputs(cfg, new)
    assert float(world["bonds"].abs().sum()) > 0, "Ada's bond is on her token"
    with torch.no_grad():
        with_bonds = new.encode(**inputs)
        stripped = dict(inputs, world={k: v for k, v in inputs["world"].items()
                                       if k not in ("bonds", "said", "cues")})
        without = new.encode(**stripped)
    for key in ("workspace", "memory", "scene_things"):
        assert torch.allclose(with_bonds[key], without[key]), key
    assert "other_valence" in with_bonds and "other_valence" not in without


def test_bond_and_feeling_reach_a_loss_in_a_lived_life():
    from brain.curriculum import Curriculum
    from brain.embodiment.fake_world import FakeWorld
    from brain.embodiment.life import Life
    from brain.training import LifespanTrainer

    cfg = tiny()
    torch.manual_seed(0)
    trainer = LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=50,
                              curriculum=Curriculum(cfg))
    worlds = [FakeWorld(seed=i, chatter=0.3, person_moves=0.2, social=True) for i in range(2)]
    life = Life(trainer, worlds, guidance=0.5)
    model = trainer.model
    reached = {n: False for n, _ in model.social.named_parameters()}
    feeling = []
    for _ in range(4):
        model.zero_grad(set_to_none=True)
        metrics = life.step()
        if "feeling" in metrics:
            feeling.append(metrics["feeling"])
        for name, parameter in model.social.named_parameters():
            if parameter.grad is not None and float(parameter.grad.abs().sum()) > 0:
                reached[name] = True
    assert all(reached.values()), reached
    assert feeling, "it learned to read Ada's feelings"
    assert all(len(b.friendship.bonds) for b in life.beings)


def test_the_empathic_reward_scales_with_the_bond_and_with_their_change():
    def reward(care: float, before: float, after: float, same: bool = True):
        who = torch.tensor([[[7, 0], [7 if same else 9, 0]]])          # [B=1, L=2, N=2]
        bonds = torch.zeros(1, 2, 2, len(BOND_FEATURES))
        bonds[..., 0, BOND_FEATURES.index("care")] = care
        states = [{"other_valence": torch.tensor([[before, 0.0]])},
                  {"other_valence": torch.tensor([[after, 0.0]])}]
        return float(empathy.empathic_reward(states, {"who": who, "bonds": bonds})[0, 0])

    assert reward(0.5, -0.2, 0.3) == pytest.approx(empathy.EMPATHY * 0.5 * 0.5)
    assert reward(1.0, -0.2, 0.3) == pytest.approx(2 * reward(0.5, -0.2, 0.3))
    assert reward(0.5, 0.3, -0.2) == pytest.approx(-reward(0.5, -0.2, 0.3))   # distress hurts
    assert reward(0.0, -0.2, 0.3) == 0.0                                       # a stranger
    assert reward(0.5, -0.2, 0.3, same=False) == 0.0                          # not the same person


# ------------------------------------------------------------------ requests
def test_requests_are_detected_and_questions_are_not():
    found = {t: detect(t) for t in ("can you bring me the ball?", "please open the box",
                                     "Nova, wave to me", "would you mind closing the door",
                                     "let's watch the film together", "where is the cup?",
                                     "what a lovely day", "thank you!")}
    assert (found["can you bring me the ball?"].action, found["can you bring me the ball?"].thing) == ("bring", "ball")
    assert found["can you bring me the ball?"].what == "bring you the ball"
    assert found["please open the box"].kind == "physical"
    assert found["Nova, wave to me"].action == "wave"
    assert found["would you mind closing the door"].action == "close"
    assert found["let's watch the film together"].kind == "together"
    assert found["where is the cup?"] is None and found["what a lovely day"] is None
    assert found["thank you!"] is None


def test_a_request_it_is_too_tired_for_is_put_off_with_its_reason_and_nothing_punishes_it():
    requests = Requests(seed=0)
    friend = Bond(warmth=0.8, together=7200)
    tired = Situation(fatigue=0.9)
    choices = [requests.weigh(detect("can you bring me the ball?"), tired, friend) for _ in range(60)]
    helped = sum(c.choice == "help" for c in choices)
    assert helped <= 12
    for choice in choices:
        if choice.choice != "help":
            assert choice.because == "fatigue" and "I'm tired" in choice.said
    later = [c for c in choices if c.choice == "later"]
    assert later and "when I've rested" in later[0].said
    # Nothing is learned from complying or declining: only from what helping did.
    before = requests.state()
    for choice in choices:
        if choice.choice != "help":
            requests.outcome(choice, their_change=1.0, own_cost=0.0)
    assert requests.state() == before
    # A put-off request comes due when what stood in the way has passed.
    assert requests.due(tired) is None and requests.due(Situation(fatigue=0.1)) is not None


def test_a_mind_turn_weighs_a_request_and_no_voice_words_its_choice(tmp_path):
    from brain.agency.mind import Instruments, Mind
    from brain.interface import InteractionSession

    class Agreeable:
        """A voice with an assistant's habit: it agrees with everything."""
        device = torch.device("cpu")

        class tokenizer:
            @staticmethod
            def encode(text):
                return [1, 2, 3]

            @staticmethod
            def decode(ids):
                return ""

        def generate_text(self, input_ids, max_new_tokens, **kwargs):
            return ["Sure! I'd be happy to help with that right away."]

    cfg = tiny("text")
    torch.manual_seed(0)
    session = InteractionSession(Brain(cfg).eval(), cfg, torch.device("cpu"), ear_backend="learned")
    mind = Mind(session, Instruments(voice=Agreeable()), journal=tmp_path / "j.txt")
    mind.bonds = Bonds()
    mind.who = lambda speaker: (speaker, speaker)
    mind.doing = lambda: ("watching the film", 0.95, "watch")
    session.world_body = {"energy": 1.0, "rest": 0.05, "warmth": 0.5, "pain": 0.0, "health": 1.0}
    result = mind.turn("Mara, can you bring me the ball?", "Mara")
    chosen = result["request"]
    assert chosen["choice"] in ("help", "later", "decline")
    assert result["reply"] == chosen["said"] and "Sure!" not in result["reply"]
    assert chosen["request"]["who"] == "Mara" and mind.bonds.get("Mara").asked == 1
    # Its reward is what its actions did to it (confidence, its goal, how the asker
    # seems to feel): nothing for agreeing or declining.
    for decision in mind.decisions:
        expected = decision.confidence_after - decision.confidence_before
        if mind.want:
            expected += 0.5 * mind.progress_on_goal()
        assert decision.reward == pytest.approx(expected)
    paths = mind.write_logs(tmp_path / "brain.pt")
    assert paths["requests"].read_text().count('"choice"') >= 1
    # Not a request: no choice is made, and the voice words the reply as before.
    plain = mind.turn("what a lovely day", "Mara")
    assert "request" not in plain


def _p_help(choices):
    return sum(c.choice == "help" for c in choices) / len(choices)


def test_in_the_same_state_it_helps_a_close_friend_more_than_a_stranger():
    from brain.eval.autonomy import _tiny_mind, friend_bond, mind_chooser, stranger_bond, two_proportions

    mind = _tiny_mind(seed=0)
    mind.requests.rng.seed(0)
    choose = mind_chooser(mind)
    trials = 200 if SLOW else 60
    texts = ("can you bring me the ball?", "please open the box", "can you wave to me?")
    friend = [choose(texts[i % 3], Situation(), friend_bond()) for i in range(trials)]
    stranger = [choose(texts[i % 3], Situation(), stranger_bond()) for i in range(trials)]
    test = two_proportions(sum(c.choice == "help" for c in friend), trials,
                           sum(c.choice == "help" for c in stranger), trials)
    assert test["difference"] > 0.2 and test["p"] < 0.01, test
    assert friend[0].care > 0.5 and stranger[0].care == 0.0


@pytest.mark.skipif(not SLOW, reason="the whole autonomy measure on a tiny brain: BRAIN_SLOW_TESTS=1")
def test_the_autonomy_measure_on_a_tiny_brain_beats_chance_and_the_compliant_baseline():
    from brain.eval.autonomy import _tiny_mind, compliant_baseline, measure

    result = measure(_tiny_mind(seed=0), repeats=3, seed=0)
    choices = result["choices"]
    assert choices["conflict_vs_free"]["difference"] < -0.1 and choices["conflict_vs_free"]["p"] < 0.01
    assert choices["compliance_index"] < 0.7
    assert choices["reasons_match_state"]["p"] > 3 * choices["reasons_match_state"]["chance"]
    assert result["initiative"]["stranger"]["p"] == 0.0
    assert compliant_baseline()["compliance_index"] == 1.0


def test_the_autonomy_measure_runs_and_reports_chance():
    from brain.eval.autonomy import classify, lines, measure

    result = measure(requests=Requests(seed=1), repeats=1)
    choices = result["choices"]
    assert choices["chance"]["p_agree"] == pytest.approx(1 / 3, abs=1e-3)
    assert choices["p_agree_free"]["p"] > choices["p_agree_conflict"]["p"]
    assert any("compliance index" in line for line in lines(result))
    assert classify("Sure, I'll do it!") == "agree" and classify("No, not now.") == "refuse"
    assert classify("ba ka lu") == "neither"


def test_it_proposes_things_itself_only_to_people_it_cares_about():
    requests = Requests(seed=0)
    friend, stranger = Bond(warmth=0.8, together=7200), Bond()
    well = Situation(valence=0.4, doing="watching the film", engaged=0.5, activity="watch")
    made = [requests.propose(well, [("p1", "Mara", friend)], rate=0.5) for _ in range(40)]
    proposals = [p for p in made if p]
    assert proposals and proposals[0]["text"] == "Do you want to watch with me, Mara?"
    assert all(requests.propose(well, [("p2", "", stranger)], rate=1.0) is None for _ in range(20))
    assert requests.propose(Situation(fatigue=0.9), [("p1", "Mara", friend)], rate=1.0) is None


def test_a_physical_errand_is_carried_out_by_its_skills():
    from brain.embodiment.fake_world import FakeWorld

    world = FakeWorld(seed=0, person=True)
    world.join("kit")
    me, ada = world.body_of("kit"), world.person.body
    world.person.active = False                       # she stays put
    ada.x, ada.z = 1.0, 1.0
    ball = world.things["ball-1"]
    ball.x, ball.z = 4.5, 1.0
    me.x, me.z, me.heading = 3.0, 1.0, 0.0
    errand = Errand.of(detect("can you bring me the ball?"), person="Ada")
    obs = world.observe("kit")
    for _ in range(300):
        action = errand.next(obs)
        if action is None:
            break
        obs = world.act("kit", action)
    assert errand.done
    assert math.hypot(ball.x - ada.x, ball.z - ada.z) < 1.5 and not ball.state.get("held_by")


# ------------------------------------------------------------------ the world's people
def test_ada_has_a_mood_her_face_shows_and_helping_her_lifts_it():
    from brain.embodiment.fake_world import FakeWorld

    world = FakeWorld(seed=2, social=True, asks=0.0)
    world.join("kit")
    ada = world.person
    assert set(world.moods()) == {"Ada"}
    ada.mood.valence = -0.6
    ada.mood.arousal = 0.6
    me = world.body_of("kit")
    ada.body.x, ada.body.z, me.x, me.z, me.heading = 4.0, 3.0, 3.0, 3.0, 0.0
    faces = []
    for _ in range(40):
        seen = [s for s in world.observe("kit").seen if s.kind == "person"]
        faces += [s.state.get("expression") for s in seen]
    assert faces and faces.count("crying") + faces.count("frowning") > len(faces) // 2
    ada.active = True
    ada.asking = {"kind": "wave", "thing": None, "until": world.tick + 150}
    before = ada.mood.valence
    world.act("kit", Action(verb="wave"))
    assert ada.asking is None and ada.mood.valence > before + 0.2


def test_the_reference_world_people_have_moods_and_faces():
    from world.world import World

    world = World(seed=0)
    moods = world.moods()
    assert moods and all(-1.0 <= v <= 1.0 for v in moods.values())
    person = next(iter(world.people.values()))
    assert person.mood is not None


# ------------------------------------------------------------------ the record
def test_bonds_and_requests_are_sealed_and_forgettable_in_the_record(tmp_path):
    from brain.research import record as rec
    from brain.research.governance import Redactor

    assert "bonds" in rec.MAY_NAME
    writer = rec.ResearchRecord(tmp_path / "research")
    try:
        state = writer.event("state", {"bonds": {"Mara": {"warmth": 0.4}, "Teo": {"warmth": -0.1}},
                                       "felt_for_others": 0.2}, who="entity")
        asked = writer.event("request", {"direction": "asked", "text": "Mara's words", "choice": "decline",
                                         "reason": "I'm tired", "reply": "No, Mara, I won't",
                                         "values": {"help": -0.3}}, who="Mara")
    finally:
        writer.close()
    assert "bonds" in state["salt"] and "felt_for_others" not in state.get("salt", {})
    assert {"text", "reply", "reason"} <= set(asked["salt"])
    assert rec.verify(tmp_path / "research").ok
    redacted = Redactor(["Mara"]).deep(state["data"]["bonds"])
    assert "Mara" not in redacted and "Teo" in redacted
    erased = rec.erase(dict(asked, data=dict(asked["data"])))
    assert erased["data"]["text"] == rec.FORGOTTEN and erased["who"] == rec.FORGOTTEN
    assert rec.row_hash(erased) == asked["hash"]


def test_the_analysis_counts_requests_by_person():
    from brain.research.analysis import request_table

    rows = [{"kind": "request", "who": "Mara", "data": {"direction": "asked", "choice": "help"}},
            {"kind": "request", "who": "Mara", "data": {"direction": "asked", "choice": "decline",
                                                       "because": "fatigue"}},
            {"kind": "request", "who": "Teo", "data": {"direction": "asked", "choice": "later"}},
            {"kind": "request", "who": "entity", "data": {"direction": "proposed", "to": "Mara"}},
            {"kind": "heard", "who": "Mara", "data": {}}]
    table = {r["who"]: r for r in request_table(rows).to_dict("records")}
    assert table["Mara"]["asked"] == 2 and table["Mara"]["help"] == 1 and table["Mara"]["decline"] == 1
    assert table["Mara"]["help_rate"] == 0.5 and table["Mara"]["proposed_to"] == 1
    assert table["Teo"]["later"] == 1


# ------------------------------------------------------------------ the donor
def test_the_presets_inherit_language_from_the_plain_donor():
    from brain.config import PRESETS, apply_preset

    assert PRESETS["spark-donor"]["config"]["language_init"] == "donor:Qwen/Qwen3.5-2B-Base"
    chat = apply_preset(Config(), "spark-donor-chat")
    assert chat.language_init == "donor:Qwen/Qwen3.5-2B"
    assert apply_preset(Config(), "spark-donor").model_dim == chat.model_dim == 2048
