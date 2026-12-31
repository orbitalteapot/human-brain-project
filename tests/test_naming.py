"""Its name: none written in; ``--name`` gives one; otherwise its owner names it in the world.

* the sentences that give a name, and those that do not (questions, refusals, others);
* the identity kept beside the checkpoint, and only the owner's naming counts;
* the reference world: a being with no name yet is greeted without one; once named,
  the people use the name and it joins again as it — in process and over the socket;
* a life (``live_in_world.Living``) in the reference world served over the socket: its
  owner names it, and the household keeps the name — file, world — through a restart,
  while nothing hands it to its brain (no autobiography line, no journal text, nothing
  in what its speech is given);
* it learns the name it answers to by being called it (``Addressee.own_name``).
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from brain.embodiment.identity import HANDLE, Identity, given_name
from world import Action, World


@pytest.mark.parametrize("text, name", [
    ("your name is Nova", "Nova"), ("Your name is nova.", "Nova"),
    ("From now on you are Kit", "Kit"), ("I'll call you Pip", "Pip"),
    ("I will call you Ada Lovelace!", "Ada Lovelace"), ("I name you Orla", "Orla"),
    ("you are called sam and you live here", "Sam"),
    ("what is your name?", None), ("your name is not Bob", None),
    ("hello, how are you?", None), ("my name is Owner", None), ("", None),
])
def test_the_sentences_that_give_a_name(text, name):
    assert given_name(text) == name


def test_the_identity_is_kept_and_only_the_owner_names_it(tmp_path):
    checkpoint = tmp_path / "brain.pt"
    identity = Identity.load(checkpoint)
    assert identity.name is None and identity.world_name == HANDLE and not identity.named
    assert "no name yet" in identity.describe()
    assert identity.hear("your name is Bob", "Marit", owner="Owner") is None   # not the owner
    assert identity.hear("your name is Nova", "Owner", owner="Owner") == "Nova"
    identity.give("Nova", "Owner")
    assert identity.hear("your name is Nova", "Owner", owner="Owner") is None  # already
    again = Identity.load(checkpoint)
    assert again.name == "Nova" and again.history[-1].given_by == "Owner"
    renamed = Identity.load(checkpoint, name="Kit")                           # --name
    assert renamed.name == "Kit" and renamed.history[-1].given_by == "--name"
    assert [n.name for n in Identity.load(checkpoint).history] == ["Nova", "Kit"]


def _greeting(world: World, name: str) -> str:
    """What Marit says on first seeing it today (she stands in the kitchen, facing it)."""
    world.place_agent("Marit", 9.6, 4.5, 3.1416)
    world.place_agent(name, 9.0, 4.4, 0.0)
    for _ in range(15):
        for heard in world.act(name, Action()).heard:
            if heard.speaker == "Marit" and "morning" in heard.text.lower():
                return heard.text
    return ""


def test_the_reference_world_greets_an_unnamed_being_without_a_name_then_with_it():
    world = World(seed=1, start="10:00")
    world.join("newborn", unnamed=True)
    greeting = _greeting(world, "newborn")
    assert greeting == "Good morning! I'm Marit."                   # no name to call it by
    assert world.agent("newborn").id not in world.agent("Marit").known
    world.rename("newborn", "Nova")
    assert world.agent("Nova").name == "Nova" and "newborn" not in world.names
    marit = world.agent("Marit")
    assert world.agent("Nova").id in marit.known
    assert world.ask("Marit", "Who is that?") is not None
    with pytest.raises(ValueError):
        world.rename("Nova", "Marit")                               # someone is called that
    world.leave("Nova")
    world.join("Nova")
    assert world.agent("Nova").kind == "being"
    named = World(seed=1, start="10:00")
    named.join("newborn", unnamed=True)
    named.rename("newborn", "Nova")
    assert _greeting(named, "Nova") == "Good morning, Nova! I'm Marit."   # the people use it


def test_a_being_is_named_over_the_socket():
    from test_world_server import BEING, serving
    from world.realistic_client import RealisticWorld

    world = World(seed=2, start="09:00")
    with serving(world, pace="lockstep") as port:
        remote = RealisticWorld(f"ws://127.0.0.1:{port}/ws", timeout=30, being_token=BEING)
        remote.join("newborn", unnamed=True)
        assert world.agent("newborn").id in world.unnamed
        remote.act("newborn", Action())
        remote.rename("newborn", "Nova")
        obs = remote.act("Nova", Action())
        assert obs.agent == "Nova" and "Nova" in world.names and not world.unnamed
        remote.leave("Nova")


def test_a_life_is_named_by_its_owner_and_keeps_the_name(tmp_path):
    import live_in_world
    from test_embodiment import tiny
    from test_world_server import ADMIN, serving
    from world.visitor import Visitor

    world = World(seed=3, start="09:00", people=False)
    args = SimpleNamespace(
        world="", checkpoint=tmp_path / "brain.pt", state=tmp_path / "world.state", name=None,
        owner="Owner", kind="being", window="01:00-05:00", corpora=tmp_path / "corpora",
        journal=tmp_path / "journal.txt", workspace=tmp_path / "workspace", voice="",
        consult=[], no_mind=False, fast=True, total_steps=100, seed=0, admin_token=ADMIN)
    cfg = tiny("text,scene")
    with serving(world, pace="lockstep") as port:
        args.world = f"ws://127.0.0.1:{port}/ws"
        living = live_in_world.Living(args, cfg, torch.device("cpu"))
        assert living.being.name == HANDLE and living.identity.name is None
        x, y, _ = living.being.observation.body.position
        with Visitor(args.world, name="Someone", token=ADMIN) as stranger:
            world.place_agent("Someone", x + 0.8, y, 3.14)
            stranger.say("your name is Bob")
            living.run(6)
        assert living.identity.name is None                            # not its owner
        with Visitor(args.world, name="Owner", token=ADMIN) as owner:
            world.place_agent("Owner", x + 0.8, y, 3.14)
            owner.say("your name is Nova")
            living.until(lambda life: life.identity.name == "Nova", 20)
            living.run(3)
            assert owner.wait_for(lambda h: h.get("speaker") == "Nova", timeout=15)
        assert living.being.name == "Nova" and "Nova" in world.names
        living.save()
        living.close()
        kept = json.loads(Path(f"{args.checkpoint}.identity.json").read_text())
        assert kept["name"] == "Nova"
        # Bookkeeping only: nothing tells its brain the name.
        self_file = json.loads(Path(f"{args.checkpoint}.self.json").read_text())
        assert not any(e["kind"] == "name" or "Nova" in e["text"] for e in self_file["autobiography"])
        assert "Nova" not in (args.journal.read_text() if args.journal.exists() else "")
        assert "Nova" not in str(living.session.__dict__.get("situation") or "")
        assert "called" not in living.session.__dict__
        # It wakes up the next day as itself: it joins the world as Nova.
        again = live_in_world.Living(args, cfg, torch.device("cpu"))
        assert again.identity.name == "Nova" and again.being.name == "Nova"
        again.run(2)
        assert again.session.embodied["name"] == "Nova"
        again.close()


def test_it_learns_the_name_it_answers_to_by_being_called_it():
    """No one hands it its name: lines it answers that call it by a word, written as a name, that is
    no one else's it knows, teach it that word; then a line calling it by name is for it, and one
    calling someone else is not."""
    from brain.embodiment.addressee import NAME_EVIDENCE, Addressee
    from world.api import Body, Heard, Observation, Seen

    def obs(tick, *said, seen=()):
        return Observation(agent="Nova", tick=tick, clock=9.0, day=1, body=Body(),
                           seen=list(seen), heard=[Heard(text=t, speaker=w, distance=1.0) for w, t in said])

    owner = Seen(id="o", kind="person", name="Owner", distance=1.0, state={"facing": 0.0})
    listening = Addressee()
    assert listening.own_name is None
    for i in range(NAME_EVIDENCE):
        assert listening.choose(obs(100 * i, ("Owner", "Nova, look at this!"), seen=[owner]),
                                owner="Owner") is not None
    assert listening.own_name == "nova" and "nova" not in listening.names
    kept = Addressee()
    kept.load_state(listening.state())
    assert kept.own_name == "nova"                                  # across a restart
    far = Seen(id="m", kind="person", name="Marit", distance=5.0, state={"facing": 3.1})
    tobias = Seen(id="t", kind="person", name="Tobias", distance=3.0)
    chosen = listening.choose(obs(1000, ("Marit", "Tobias, where is the cup?"), ("Marit", "Nova, where is the cup?"),
                                  seen=[far, tobias]))
    assert chosen is not None and chosen.text.startswith("Nova")
    assert listening.last[0].cues["names_other"] > 0 and listening.last[1].cues["names_it"] == 1.0
