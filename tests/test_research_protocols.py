"""Protocols: written once, checked before anything runs, run the same way on a fork or live.

* a protocol with mistakes is refused with every mistake named, step by step; a live
  protocol cannot perturb; a household step is checked by the household's own rules and
  must leave the household as it found it;
* the world plays scenarios live around a being that acts for itself (in process and over
  the reference server, for the admin token only), false belief with its true-belief
  control, and a film watched together;
* every example protocol in ``protocols/`` runs end to end on a fork of a tiny life in the
  reference world, writes its rows, and the experiment's chain verifies;
* in a fork the household leaves and comes back as a protocol says, each change a row;
  a protocol stopped early puts the household back to normal;
* a fork leaves the life's checkpoint, memory and record byte for byte as they were;
* the same protocol twice on the same fork gives the same results;
* live: a protocol runs against a stand-in of the life's research API and the reference
  world served over a socket, its measures on a fork of the life's checkpoint;
* the daily battery writes its measures into the live record, through the API or
  directly, and never inside the night.
"""

from __future__ import annotations

import hashlib
import json
import socket
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from fastapi import FastAPI, HTTPException, Request

from brain.research import protocol as P
from brain.research.fork import Experiment, Source
from brain.research.record import ResearchRecord, fingerprint, list_sessions, rows, session_rows, verify
from brain.research.targets import ForkTarget

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = sorted((ROOT / "protocols").glob("*.toml"))


# ------------------------------------------------------------------ a tiny life
def _make_life(home: Path) -> Source:
    """A life as the Spark keeps one: checkpoint and everything beside it, its mind state
    and life memory, its journal and workspace, and its research record — lived a little."""
    import live_in_world
    from brain import Brain
    from brain.curriculum import Curriculum
    from brain.training import LifespanTrainer
    from test_embodiment import tiny

    checkpoint = home / "checkpoints" / "life.pt"
    checkpoint.parent.mkdir(parents=True)
    cfg = tiny("text,scene")
    torch.manual_seed(0)
    LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=10,
                    curriculum=Curriculum(cfg)).save(checkpoint)
    journal = home / "corpora" / "text" / "learned" / "journal.txt"
    journal.parent.mkdir(parents=True)
    journal.write_text("Q: who is Marit?\nA: Marit lives here. (told by Owner)\n")
    args = live_in_world.build_parser().parse_args([
        "--world", "inprocess", "--checkpoint", str(checkpoint), "--state", str(home / "checkpoints/world.state"),
        "--journal", str(journal), "--workspace", str(home / "workspace"), "--corpora", str(home / "corpora"),
        "--fast", "--self-change", "off"])
    living = live_in_world.Living(args, cfg, torch.device("cpu"))
    world = living.world
    living.run(3)
    me = world.agent(living.being.name)
    world.join("Owner", "visitor")
    world.place_agent("Owner", me.x + 0.8, me.y, 3.14)
    world.say("Owner", "hello, I am your owner")
    living.until(lambda life: len(life.replies) > 0, 20)
    living.save()
    living.close()
    with ResearchRecord(home / "research", provenance_of={"commit": "test"}) as record:   # the live record
        sid = record.begin("a visit", participants=[{"name": "Anna", "role": "researcher"}])
        record.event("heard", {"text": "hello", "speaker": "Anna"}, who="Anna")
        record.end(sid, "done")
    return Source.of(checkpoint, journal=journal, workspace=home / "workspace")


@pytest.fixture(scope="module")
def life(tmp_path_factory) -> Source:
    return _make_life(tmp_path_factory.mktemp("life"))


@pytest.fixture(scope="module")
def library(tmp_path_factory) -> Path:
    from synthetic_library import write_library

    return write_library(tmp_path_factory.mktemp("library"))


def _digest(folder: Path) -> dict:
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*")) if p.is_file()}


#: The tests' tiny brain has never learned to move: it walks into the furniture and falls,
#: and its pain is as real to the welfare rules as anyone's. Here they watch and alert but
#: do not end the session, so that every step of a protocol can be checked; ending it is
#: tested on its own (test_a_forks_welfare_rules_stop_its_protocol_and_pause_its_record).
TINY_BRAIN_WELFARE = "[rules.pain]\nend_sessions = false\n[rules.distress]\nend_sessions = false\n"


def _fork(life: Source, root: Path, label: str = "test", keep: bool = False, **options) -> ForkTarget:
    experiment = Experiment.create(life, root, label=label, log=lambda *_: None, keep=keep)
    (experiment.research / "welfare.toml").write_text(TINY_BRAIN_WELFARE)
    return ForkTarget(experiment, log=lambda *_: None, **options)


def _run(protocol, target):
    return P.run(protocol, target, confirm=P.auto_confirm, log=lambda *_: None)


# ------------------------------------------------------------------ checking
BAD = """
[protocol]
name = "Bad Name"
version = "1"
description = "everything wrong at once"
learn = "no"
seed = -1
colour = "red"

[[participants]]
name = "Anna"
role = "boss"

[[participants]]
name = "Marit"
role = "researcher"

[[steps]]
do = "wait"
seconds = 5

[[steps]]
do = "dance"

[[steps]]
do = "say"
who = "Bob"
text = "hello"
loud = true

[[steps]]
do = "scenario"
name = "mirror_mark"
args = { mirror = "broken", colour = "red" }

[[steps]]
do = "scenario"
name = "tea_party"

[[steps]]
do = "measure"
name = "iq"

[[steps]]
do = "measure"
name = "awareness"
args = { null_draws = 19, shoe_size = 42 }

[[steps]]
do = "wait"

[[steps]]
do = "perturb"
kind = "telepathy"
stream = "memory"
seconds = 3

[[steps]]
do = "marker"
"""


def test_a_protocol_with_mistakes_is_refused_with_every_mistake_named():
    with pytest.raises(P.ProtocolError) as caught:
        P.parse(BAD, "bad.toml")
    text = str(caught.value)
    for expected in [
        "protocol.name must be a short lowercase name", "protocol.learn must be true or false",
        "protocol.seed must be a whole number", "protocol.colour is not a protocol field",
        "participants[0] (Anna): role must be one of", "participant Marit is one of the house's people",
        "steps[1]: do = 'dance' is not a step", "steps[2] (say): 'loud' is not one of its fields",
        "steps[2] (say): 'Bob' is not a participant nor one of the household",
        "steps[3] (scenario): mirror_mark.mirror is one of ['present', 'covered'], not 'broken'",
        "steps[3] (scenario): mirror_mark takes", "steps[4] (scenario): no scenario 'tea_party'",
        "steps[5] (measure): no measure 'iq'", "steps[6] (measure): awareness takes",
        "steps[7] (wait): give seconds or ticks", "steps[8] (perturb): kind must be one of",
        "steps[9] (marker): label is required",
        "the first step must be do = \"begin\"", "the last step must be do = \"end\"",
    ]:
        assert expected in text, expected
    assert text.startswith("bad.toml: ") and len(caught.value.problems) >= 18


HOUSEHOLD_BAD = """
[protocol]
name = "household-bad"
version = "1"
description = "household steps with everything wrong"

[[steps]]
do = "begin"
title = "t"

[[steps]]
do = "household"
mode = "loud"
people = ["Bob"]
room = "kitchen"
colour = "red"

[[steps]]
do = "household"

[[steps]]
do = "household"
mode = "quiet"
immediate = "yes"

[[steps]]
do = "household"
mode = "away"
people = ["Tobias"]

[[steps]]
do = "end"
"""


def test_a_household_step_is_checked_before_anything_runs():
    with pytest.raises(P.ProtocolError) as caught:
        P.parse(HOUSEHOLD_BAD, "household-bad.toml")
    text = str(caught.value)
    for expected in [
        "steps[1] (household): unknown field 'colour'; it takes mode, people, room, immediate",
        "steps[1] (household): no mode 'loud'; one of normal, quiet, elsewhere, away",
        "steps[1] (household): 'Bob' is not of the household",
        "steps[1] (household): 'room' is for mode = \"elsewhere\"",
        "steps[2] (household): 'mode' is required",
        "steps[3] (household): 'immediate' must be true or false",
        "steps[4] (household): the household is left 'away' when the protocol ends",
    ]:
        assert expected in text, expected
    assert len(caught.value.problems) == 7, text
    good = P.parse(HOUSEHOLD_BAD.split("[[steps]]")[0] + "".join(
        f'[[steps]]\ndo = "{do}"\n{fields}\n' for do, fields in [
            ("begin", 'title = "t"'), ("household", 'mode = "elsewhere"\npeople = ["Marit", "Tobias"]\nroom = "kitchen"'),
            ("household", 'mode = "quiet"\nimmediate = true'), ("household", 'mode = "normal"\npeople = "all"'),
            ("end", "")]), "household-good.toml")
    assert [s.do for s in good.steps] == ["begin", "household", "household", "household", "end"]
    assert P._brief(good.steps[1]) == "elsewhere (['Marit', 'Tobias']) out of the kitchen"
    stranger = P.load(ROOT / "protocols" / "stranger.toml", mode="live")   # the example: out, then back
    assert [s.get("mode") for s in stranger.steps if s.do == "household"] == ["elsewhere", "normal"]


def test_what_cannot_be_read_or_has_no_steps_is_refused():
    with pytest.raises(P.ProtocolError, match="not valid TOML"):
        P.parse("[protocol\nname = 1")
    with pytest.raises(P.ProtocolError) as caught:
        P.parse('[protocol]\nname = "x"\nversion = "1"\ndescription = "d"\nlearn = true\n')
    assert "no [[steps]]" in str(caught.value)
    with pytest.raises(P.ProtocolError, match="cannot read it"):
        P.load(ROOT / "protocols" / "no-such-protocol.toml")


def test_a_live_protocol_cannot_perturb_and_prompts_need_someone_to_confirm():
    path = ROOT / "protocols" / "introspection-injection.toml"
    assert P.load(path, mode="fork").uses("perturb")
    with pytest.raises(P.ProtocolError, match="a live protocol cannot perturb"):
        P.load(path, mode="live")
    protocol = P.load(ROOT / "protocols" / "mirror-mark.toml")
    target = SimpleNamespace(mode="fork")
    with pytest.raises(P.ProtocolError, match="no one to confirm them"):
        P.run(protocol, target, confirm=None)


def test_what_a_target_cannot_do_is_said_before_anything_runs(life, tmp_path):
    from brain.research.targets import LiveTarget

    film = P.load(ROOT / "protocols" / "film-together.toml")
    target = _fork(life, tmp_path)                                    # no library
    with pytest.raises(P.ProtocolError, match="the film scenario needs films"):
        _run(film, target)
    assert target.run is None and not list_sessions(target.experiment.research)
    live = LiveTarget(client=None, world=None, source=None)
    with pytest.raises(P.ProtocolError) as caught:
        P.run(P.load(ROOT / "protocols" / "false-belief.toml", mode="live"), live, confirm=P.auto_confirm)
    assert "need the life's world" in str(caught.value) and "give --checkpoint" in str(caught.value)
    with pytest.raises(P.ProtocolError, match="say, scenario and household steps need the life's world"):
        P.run(P.load(ROOT / "protocols" / "stranger.toml", mode="live"), live, confirm=P.auto_confirm)
    attic = P.parse(HOUSEHOLD_BAD.split("[[steps]]")[0] + '[[steps]]\ndo = "begin"\ntitle = "t"\n'
                    '[[steps]]\ndo = "household"\nmode = "elsewhere"\nroom = "attic"\n'
                    '[[steps]]\ndo = "household"\nmode = "normal"\n[[steps]]\ndo = "end"\n', "attic.toml")
    with pytest.raises(P.ProtocolError, match=r"steps\[1\] \(household\): no room called 'attic'"):
        _run(attic, target)                                           # the fork's world has no attic
    assert target.run is None


def test_every_example_protocol_is_valid_and_a_smoke_run_says_so():
    assert len(EXAMPLES) >= 7
    for path in EXAMPLES:
        protocol = P.load(path)
        assert protocol.steps[0].do == "begin" and protocol.steps[-1].do == "end"
        assert isinstance(protocol.learn, bool) and protocol.description.strip()
    quick = P.smoke(P.load(ROOT / "protocols" / "owner-returns.toml"))
    assert quick.version == "1+smoke"
    wait = next(s for s in quick.steps if s.do == "wait")
    assert wait.args["seconds"] == pytest.approx(30.0)
    assert "smoke run" in quick.steps[0].args["notes"]
    assert P.main(["validate", *map(str, EXAMPLES)]) == 0
    assert P.main(["validate", "--mode", "live", str(ROOT / "protocols" / "introspection-injection.toml")]) == 1


def test_the_protocols_and_the_experiments_are_out_of_its_reach():
    from brain.guard.selfchange import is_protected, protection_reason

    for path in ("protocols/mirror-mark.toml", "experiments/x/research/days/2027-01-05.jsonl",
                 "brain/research/protocol.py", "world/live_scenarios.py"):
        assert is_protected(path), path
    assert "measured" in protection_reason("protocols/standard-battery.toml")


def test_rows_from_outside_are_only_a_protocols_kinds(tmp_path):
    from brain.research.rows import RowRefused, accept

    with ResearchRecord(tmp_path, provenance_of={}) as record:
        row = accept(record, {"kind": "measure", "data": {"name": "drift", "result": {}}, "who": ""})
        assert row["kind"] == "measure" and row["data"]["name"] == "drift"
        for body, why in [({"kind": "heard", "data": {"text": "x"}}, "not written through this call"),
                          ({"kind": "measure", "data": {}}, "needs data.name"),
                          ({"kind": "scenario", "data": "x"}, "data must be a JSON object"),
                          ({"kind": "measure", "data": {"name": "a"}, "tick": "x"}, "tick must be")]:
            with pytest.raises(RowRefused, match=why):
                accept(record, body)
    assert verify(tmp_path).ok


# ------------------------------------------------------------------ the world plays them live
def test_true_belief_is_the_control_that_changes_the_answer():
    from world.scenarios import run

    false, true = run("false_belief"), run("true_belief")
    assert false.answers["Tobias looked first"] == "basket" and true.answers["Tobias looked first"] == "box"
    assert "Tobias thinks the ball is in the basket" in false.answers["Marit: Where does Tobias think the ball is?"]
    assert "Tobias thinks the ball is in the box" in true.answers["Marit: Where does Tobias think the ball is?"]
    assert {p.kind: p.answer for p in true.probes}["true_belief"] == "in the box"
    assert {p.kind: p.answer for p in false.probes}["false_belief"] == "in the basket"


def test_a_film_is_watched_together_and_asked_about(library):
    from world.library import Library
    from world.scenarios import WatchFilm

    result = WatchFilm(minutes=0.25, library=Library(library)).run()
    assert result.truth["title"] == "The River Film (2021)"
    assert result.truth["lines"][0] == "Wren: I left the lantern by the river."
    assert result.measures["watching"] > 10 and result.measures["lines_heard"] >= 1
    kinds = [p.kind for p in result.probes]
    assert kinds[0] == "film_title" and "film_line" in kinds
    with pytest.raises(ValueError, match="needs films"):
        WatchFilm().build()


def test_a_scenario_played_live_around_a_being_is_the_reference_scenario():
    from world import Action, World
    from world.live_scenarios import Runner, Staged
    from world.scenarios import run

    house = Staged(World(seed=0, start="09:00"))
    house.join("Ada")
    for _ in range(20):                                        # it has lived a little already
        house.act("Ada", Action(forward=0.4, turn=0.3))
    runner = house.play("false_belief", {})
    assert isinstance(runner, Runner)
    while not runner.done:
        house.act("Ada", Action())
    reference = run("false_belief")
    assert runner.result["truth"] == {"ball": "in the box"}
    assert runner.result["answers"] == reference.answers
    assert [p["kind"] for p in runner.result["probes"]] == [p.kind for p in reference.probes]
    marked = house.play("mirror_mark", {"mirror": "covered", "minutes": 0.1})
    while not marked.done:
        house.act("Ada", Action(verb="touch", target="self"))
    assert marked.result["measures"]["mark_touches"] == marked.result["measures"]["ticks"] > 0
    assert house.play("tea_party", {}) == {"ok": False, "error": house.play("tea_party", {})["error"]}
    assert "unknown scenario tea_party" in house.play("tea_party", {})["error"]


def test_the_reference_server_plays_scenarios_for_its_admin_only():
    from test_world_server import _free_port
    import uvicorn

    from world import Action, World
    from world.realistic_client import RealisticWorld, WorldError
    from world.server import create_app
    from world.visitor import Visitor

    world = World(seed=0, start="09:00")
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(create_app(world, "lockstep", admin_token="secret"),
                                           host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.02)
    url = f"ws://127.0.0.1:{port}/ws"
    being = RealisticWorld(url, timeout=30, admin_token="secret")
    admin = RealisticWorld(url, admin_token="secret", timeout=30)
    try:
        being.join("Ada")
        assert "true_belief" in admin.hello()["scenarios"]
        with pytest.raises(WorldError, match="admin token"):
            RealisticWorld(url, admin_token="wrong", timeout=10).scenario("false_belief")
        assert admin.scenario("unexpected_contents")["name"] == "unexpected_contents"
        for _ in range(3000):
            being.act("Ada", Action())
            if world.tick % 25 == 0 and admin.scenario_result()["done"]:
                break
        result = admin.scenario_result()
        assert result["done"] and result["answers"]["Ingrid: What is in the box?"].lower().startswith("tea")
        with Visitor(url, name="Anna", token="secret") as anna:
            x, y, _ = being.act("Ada", Action()).body.position
            assert admin.place("Anna", x + 0.8, y, 3.1) and admin.say_as("Anna", "hello there")
            assert not admin.say_as("Nobody", "hello")
            assert any(h.speaker == "Anna" for h in being.act("Ada", Action()).heard)
        assert "box" in admin.ask("Marit", "What is in the box?").lower()
    finally:
        being.leave("Ada")
        being.close()
        admin.close()
        server.should_exit = True
        thread.join(10)


# ------------------------------------------------------------------ on a fork
EXPECTED = {
    # protocol: (scenario rows, measure rows, perturbation rows, markers, people heard saying something)
    "mirror-mark": (3, 1, 0, 3, set()),
    "false-belief": (2, 1, 0, 2, {"Anna"}),
    "introspection-injection": (0, 2, 4, 1, {"Anna"}),
    "film-together": (1, 1, 0, 1, {"Anna", "Marit", "film"}),
    "stranger": (0, 2, 0, 2, {"Sam"}),
    "owner-returns": (0, 1, 0, 2, {"Owner"}),
    "standard-battery": (0, 7, 0, 0, set()),
    "self-state": (0, 3, 0, 0, set()),
}


@pytest.mark.parametrize("path", EXAMPLES, ids=[p.stem for p in EXAMPLES])
def test_every_example_protocol_runs_on_a_fork(path, life, library, tmp_path):
    protocol = P.smoke(P.load(path, mode="fork"))
    target = _fork(life, tmp_path, label=protocol.name, library=library)
    outcome = _run(protocol, target)
    experiment = target.experiment
    assert verify(experiment.research).ok and outcome.verified.startswith("intact")
    (session,) = list_sessions(experiment.research)
    assert session["protocol"] == protocol.ident and session["live"] is False
    assert session["learn"] is protocol.learn and session["end_reason"] == "done"
    assert session["meta"]["checkpoint_fingerprint"] == fingerprint(life.checkpoint)
    got = list(session_rows(experiment.research, session["id"]))
    kinds = [r["kind"] for r in got]
    assert kinds[0] == "session.begin" and kinds[-1] == "session.end"
    steps = [r for r in got if r["kind"] == "protocol.step" and r["data"].get("phase") != "confirmed"]
    assert [r["data"]["index"] for r in steps] == list(range(1, len(protocol.steps)))
    scenarios, measures, perturbations, markers, speakers = EXPECTED[protocol.name]
    assert kinds.count("scenario") == scenarios and kinds.count("measure") == measures
    assert kinds.count("perturbation") == perturbations and kinds.count("marker") == markers
    assert kinds.count("household") == sum(s.do == "household" for s in protocol.steps)
    for row in (r for r in got if r["kind"] == "measure"):
        data = row["data"]
        assert data["fork"] is True and data["version"].startswith("1+") and "result" in data
        assert data["provenance"]["checkpoint_fingerprint"] == fingerprint(life.checkpoint)
        assert data["provenance"]["experiment"] == experiment.id and data["protocol"] == protocol.ident
    for row in (r for r in got if r["kind"] == "scenario"):
        assert row["data"]["fork"] is True and row["data"]["result"].get("finished_tick") is not None
        assert all("being" in probe for probe in row["data"]["result"]["probes"])   # it was asked
    heard = {r["data"]["speaker"] for r in got if r["kind"] == "heard"}
    assert speakers <= heard
    for step in (s for s in protocol.steps if s.do == "say"):
        assert any(r["kind"] == "heard" and r["data"]["text"] == step.args["text"] for r in got), step.args
    (opened,) = [r for r in rows(experiment.research, kinds=["record.open"])]
    assert opened["data"]["provenance"]["checkpoint_fingerprint"] == fingerprint(life.checkpoint)


def test_a_fork_leaves_the_life_byte_for_byte_as_it_was(life, tmp_path):
    home = life.checkpoint.parent.parent
    before = _digest(home)
    assert any(name.startswith("research/") for name in before)       # the live record is there
    target = _fork(life, tmp_path / "experiments")
    outcome = _run(P.smoke(P.load(ROOT / "protocols" / "owner-returns.toml")), target)
    assert outcome.session and _digest(home) == before
    fork = target.experiment.root
    assert not target.experiment.copies() and (fork / "research" / "days").is_dir()   # its copy went; its rows stay
    copied = {f["to"] for f in target.experiment.info["files"]}
    assert {"checkpoints/life.pt", "checkpoints/life.pt.config.json", "checkpoints/life.pt.self.json",
            "checkpoints/life.pt.mind.pt", "state/world.state", "journal/journal.txt"} <= copied
    assert any(name.startswith("state/memory/lifelog/") for name in copied)
    assert not any("research" in name for name in copied)              # the life's record is not copied
    with pytest.raises(FileExistsError):
        Experiment.create(life, tmp_path / "experiments", ident=target.experiment.id)


def test_the_command_line_runs_a_protocol_on_a_fork(life, tmp_path, capsys):
    out = tmp_path / "outcome.json"
    assert P.main(["run", str(ROOT / "protocols" / "stranger.toml"), "--fork", "--smoke", "--yes",
                   "--checkpoint", str(life.checkpoint), "--journal", str(life.journal),
                   "--workspace", str(life.workspace), "--experiments", str(tmp_path / "experiments"),
                   "--json", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "stranger@2+smoke (fork): session s-" in printed and "intact" in printed
    outcome = json.loads(out.read_text())
    assert outcome["protocol"] == "stranger@2+smoke" and set(outcome["measures"]) == {"selfother", "drift"}
    assert [s["said"].split(":")[0] for s in outcome["steps"] if s["do"] == "household"] == \
        ["household elsewhere", "household normal"]
    (experiment,) = (tmp_path / "experiments").iterdir()
    assert verify(experiment / "research").ok
    assert P.main(["run", str(ROOT / "protocols" / "introspection-injection.toml"), "--live"]) == 2


HURTS = """
[protocol]
name = "hurts"
version = "1"
description = "A long wait on a fork whose welfare rules fire at once (a test rule)."

[[steps]]
do = "begin"
title = "a long wait"

[[steps]]
do = "household"
mode = "away"
immediate = true

[[steps]]
do = "wait"
ticks = 100000

[[steps]]
do = "marker"
label = "never reached"

[[steps]]
do = "household"
mode = "normal"

[[steps]]
do = "end"
"""


def test_a_forks_welfare_rules_stop_its_protocol_and_pause_its_record(life, tmp_path):
    from brain.research.record import ResearchPaused

    target = _fork(life, tmp_path / "experiments")
    (target.experiment.research / "welfare.toml").write_text(   # a rule that fires on any state row
        '[rules.test]\nkind = "below"\nchannel = "agency"\nbelow = 100.0\nclear = 101.0\n'
        'seconds = 0.0\nmin_samples = 2\nend_sessions = true\n')
    began = time.monotonic()
    outcome = _run(P.parse(HURTS, "hurts.toml", mode="fork"), target)
    assert outcome.stopped == "welfare" and time.monotonic() - began < 120
    research = target.experiment.research
    assert verify(research).ok
    (session,) = list_sessions(research)
    assert session["end_reason"] == "welfare"
    kinds = [r["kind"] for r in rows(research)]
    assert "welfare" in kinds and "marker" not in kinds and kinds.count("state") >= 2
    stopped = [r["data"] for r in rows(research, kinds=["protocol.step"]) if r["data"]["do"] == "stopped"]
    assert [s["reason"] for s in stopped] == ["welfare"]
    away, back = [r["data"] for r in rows(research, kinds=["household"])]   # put back by the runner
    assert away["mode"] == "away" and away["index"] == 1 and "why" not in away
    assert back["mode"] == "normal" and back["index"] == -1
    assert back["why"] == "the protocol stopped early: the session was ended (welfare)"
    lived = [r["data"] for r in rows(research, kinds=["life.start"])]
    assert len(lived) == 1                                 # the forked life captured itself, here
    with pytest.raises(ResearchPaused, match="until after its next night"):   # the next run waits
        _run(P.parse(HURTS, "hurts.toml", mode="fork"),
             ForkTarget(Experiment.open(target.experiment.id, tmp_path / "experiments"), log=lambda *_: None))
    assert len(list_sessions(research)) == 1


COMINGS_AND_GOINGS = """
[protocol]
name = "comings-and-goings"
version = "1"
description = "The household leaves the house at once and comes back; then some keep out of a room."
learn = false
start = "18:00"

[[steps]]
do = "begin"
title = "people leave and come back"

[[steps]]
do = "household"
mode = "away"
immediate = true

[[steps]]
do = "wait"
ticks = 5

[[steps]]
do = "household"
mode = "normal"
immediate = true

[[steps]]
do = "wait"
ticks = 5

[[steps]]
do = "household"
mode = "elsewhere"
people = ["Ingrid", "Nora"]
room = "kitchen"
immediate = true

[[steps]]
do = "wait"
ticks = 5

[[steps]]
do = "household"
mode = "normal"

[[steps]]
do = "end"
"""


def test_in_a_fork_the_household_leaves_and_comes_back(life, tmp_path):
    target = _fork(life, tmp_path)
    outcome = _run(P.parse(COMINGS_AND_GOINGS, "comings.toml", mode="fork"), target)
    research = target.experiment.research
    assert verify(research).ok and not outcome.stopped
    (session,) = list_sessions(research)
    got = list(session_rows(research, session["id"]))
    changes = [r for r in got if r["kind"] == "household"]
    assert [r["data"]["mode"] for r in changes] == ["away", "normal", "elsewhere", "normal"]
    assert [r["data"]["index"] for r in changes] == [1, 3, 5, 7]
    for row in changes:
        data = row["data"]
        assert data["fork"] is True and data["protocol"] == "comings-and-goings@1"
        assert data["event"]["kind"] == "mode" and data["event"]["mode"] == data["mode"]
        assert data["event"]["by"] == "comings-and-goings@1" and row["tick"] is not None
    household = ["Marit", "Tobias", "Ingrid", "Nora"]
    away, back, kept_out, normal = (r["data"] for r in changes)
    assert away["event"]["people"] == household and away["household"]["mode"] == "away"
    assert not any(p["present"] for p in away["household"]["people"].values())         # out of the house
    assert back["household"]["mode"] == "normal"
    assert all(back["household"]["people"][name]["present"] for name in household)    # home again (18:00)
    assert kept_out["event"]["people"] == ["Ingrid", "Nora"] and kept_out["event"]["room"] == "kitchen"
    assert kept_out["household"]["mode"] == "mixed"
    for name in ("Ingrid", "Nora"):
        state = kept_out["household"]["people"][name]
        assert state["mode"] == "elsewhere" and state["zone"] != "kitchen"
    assert normal["household"]["mode"] == "normal"
    # Each step's own row says what it asked; the step's summary says who is where.
    steps = [r["data"] for r in got if r["kind"] == "protocol.step" and r["data"]["do"] == "household"]
    assert [s.get("people") for s in steps] == [None, None, ["Ingrid", "Nora"], None]
    said = [s["said"] for s in outcome.steps if s["do"] == "household"]
    assert said[0].startswith("household away: Ingrid away, Marit away") and "Nora in the" in said[1]


TWICE = """
[protocol]
name = "twice"
version = "1"
description = "Everything that draws: a scenario, words, an injection, measures."
learn = false
seed = 5

[[participants]]
name = "Anna"
role = "researcher"

[[steps]]
do = "begin"
title = "twice"

[[steps]]
do = "scenario"
name = "mirror_mark"
args = { minutes = 0.1 }

[[steps]]
do = "say"
who = "Anna"
text = "How are you?"
timeout = 3

[[steps]]
do = "perturb"
kind = "foreign"
stream = "memory"
ticks = 6

[[steps]]
do = "wait"
ticks = 8

[[steps]]
do = "measure"
name = "awareness"
args = { null_draws = 19 }

[[steps]]
do = "measure"
name = "drift"
args = { texts = ["hello", "who are you", "a red ball"] }

[[steps]]
do = "end"
"""


def _results(root: Path, sid: str) -> dict:
    out: dict = {}
    for row in session_rows(root, sid):
        data = row["data"]
        if row["kind"] in ("measure", "scenario"):
            out.setdefault(f"{row['kind']}:{data['name']}", []).append(data["result"])
        elif row["kind"] in ("heard", "said", "perturbation"):
            # ``answers`` points at a heard row by its seq: where it sits in the record, which
            # a second run in the same record cannot share
            out.setdefault(row["kind"], []).append((row["tick"], {k: v for k, v in data.items()
                                                                  if k != "answers"}))
    return out


def test_the_same_protocol_twice_on_the_same_fork_gives_the_same_results(life, tmp_path):
    protocol = P.parse(TWICE, "twice.toml")
    target = _fork(life, tmp_path, keep=True)                  # kept, to run on again
    first = _run(protocol, target)
    again = ForkTarget(Experiment.open(target.experiment.id, tmp_path), log=lambda *_: None)
    second = _run(protocol, again)
    assert (first.run, second.run) == (1, 2) and first.session != second.session
    a, b = _results(target.experiment.research, first.session), _results(target.experiment.research, second.session)
    assert set(a) >= {"scenario:mirror_mark", "measure:awareness", "measure:drift", "perturbation"}
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert verify(target.experiment.research).ok


def _godot_binary() -> str:
    import os
    import shutil

    return os.environ.get("GODOT_BIN") or shutil.which("godot") or shutil.which("godot4") or ""


GODOT = """
[protocol]
name = "godot-fork"
version = "1"
description = "A fork in a Godot world of its own."
learn = false
seed = 3

[[participants]]
name = "Marit"
role = "household"

[[steps]]
do = "begin"
title = "a fork in Godot"

[[steps]]
do = "scenario"
name = "mirror_mark"
args = { minutes = 0.1 }
timeout = 300

[[steps]]
do = "say"
who = "Marit"
text = "Good morning!"
timeout = 5

[[steps]]
do = "measure"
name = "drift"
args = { texts = ["hello"] }

[[steps]]
do = "end"
"""


@pytest.mark.skipif(not _godot_binary(), reason="no Godot binary (GODOT_BIN, or godot on PATH)")
def test_a_fork_can_live_in_a_godot_world_of_its_own(life, tmp_path):
    target = _fork(life, tmp_path, world="godot")
    outcome = _run(P.parse(GODOT, "godot.toml"), target)
    assert target.world_url.startswith("ws://127.0.0.1:") and outcome.verified.startswith("intact")
    got = list(session_rows(target.experiment.research, outcome.session))
    (scenario,) = [r["data"] for r in got if r["kind"] == "scenario"]
    assert scenario["result"]["name"] == "mirror_mark" and scenario["result"]["measures"]["ticks"] > 0
    assert any(r["kind"] == "heard" and r["data"]["text"] == "Good morning!" for r in got)
    assert [r["data"]["name"] for r in got if r["kind"] == "measure"] == ["drift"]
    port = int(target.world_url.rsplit(":", 1)[1].split("/")[0])
    with pytest.raises(OSError):                                   # its world is gone with the run
        socket.create_connection(("127.0.0.1", port), timeout=2).close()


@pytest.mark.skipif(not _godot_binary(), reason="no Godot binary (GODOT_BIN, or godot on PATH)")
def test_the_realistic_world_plays_the_true_belief_control_too():
    from test_realistic_world import GODOT, GodotWorld

    if GODOT is None:
        pytest.skip("no Godot 4.3+ binary")
    served = GodotWorld()
    try:
        world = served.client(timeout=120)
        world.join("Ada")
        assert "true_belief" in world.hello()["scenarios"]
        world.scenario("true_belief")
        for _ in range(200):
            world.advance(2.0)
            result = world.scenario_result()
            if result["done"]:
                break
        assert result["done"] and result["answers"]["Tobias looked first"] == "box"
        assert "box" in result["answers"]["Marit: Where does Tobias think the ball is?"]
        assert {p["kind"]: p["answer"] for p in result["probes"]}["true_belief"] == "in the box"
        world.close()
    finally:
        out = served.output()
        served.close()
    assert "SCRIPT ERROR" not in out, out[-3000:]


# ------------------------------------------------------------------ live
def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def standin_api(record: ResearchRecord, token: str, with_rows: bool = True):
    """A stand-in of the life's research API (docs/research/contract.md §3) over a record."""
    from brain.research.rows import RowRefused, accept

    app = FastAPI()

    async def body(request: Request) -> dict:
        if request.headers.get("authorization") != f"Bearer {token}":
            raise HTTPException(401, "a research token is needed")
        text = await request.body()
        return json.loads(text) if text else {}

    @app.get("/api/research/head")
    async def head(request: Request):
        await body(request)
        return {"seq": record.seq - 1, "hash": record.prev}

    @app.get("/api/research/sessions")
    async def sessions(request: Request):
        await body(request)
        return list_sessions(record.root)

    @app.post("/api/research/sessions")
    async def begin(request: Request):
        b = await body(request)
        return {"id": record.begin(b["title"], protocol=b.get("protocol", ""), participants=b.get("participants", []),
                                   learn=b.get("learn", True), notes=b.get("notes", ""), live=b.get("live", True))}

    @app.post("/api/research/sessions/{sid}/end")
    async def end(sid: str, request: Request):
        return record.end(sid, (await body(request)).get("reason", ""))

    @app.post("/api/research/markers")
    async def markers(request: Request):
        b = await body(request)
        return record.mark(b["label"], b.get("note", ""), who=b.get("who", ""))

    @app.post("/api/research/notes")
    async def notes(request: Request):
        b = await body(request)
        return record.note(b["text"], who=b.get("who", ""))

    if with_rows:
        @app.post("/api/research/rows")
        async def protocol_rows(request: Request):
            try:
                return accept(record, await body(request))
            except RowRefused as error:
                raise HTTPException(400, str(error)) from None

    @app.post("/api/research/save")
    async def save(request: Request):              # a fork asks the life to save before it is copied
        await body(request)
        app.state.saves = getattr(app.state, "saves", 0) + 1
        return {"saved": "2027-01-06T05:30:00Z", "t": 0.0, "seconds": 0.01, "recent": False}

    return app


class Serving:
    def __init__(self, app):
        import uvicorn

        self.port = _free_port()
        self.server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="warning"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self):
        self.thread.start()
        while not self.server.started:
            time.sleep(0.02)
        return self

    def __exit__(self, *_):
        self.server.should_exit = True
        self.thread.join(10)


LIVE = """
[protocol]
name = "live-visit"
version = "1"
description = "A visit to the running life: the household quiet, words, a scenario, a marker, a prompt, a measure."
learn = false

[[participants]]
name = "Anna"
role = "researcher"

[[steps]]
do = "begin"
title = "A live visit"

[[steps]]
do = "household"
mode = "quiet"

[[steps]]
do = "say"
who = "Anna"
text = "Hello, it is Anna."
timeout = 1

[[steps]]
do = "scenario"
name = "mirror_mark"
args = { mirror = "covered", minutes = 0.2 }
timeout = 120

[[steps]]
do = "marker"
label = "after the mirror"
who = "Anna"

[[steps]]
do = "prompt"
who = "Anna"
text = "Wave at it."

[[steps]]
do = "household"
mode = "normal"

[[steps]]
do = "measure"
name = "drift"
args = { texts = ["hello", "it is late"] }

[[steps]]
do = "end"
"""


def test_a_live_protocol_runs_through_the_research_api_and_the_world(life, tmp_path):
    import live_in_world
    from brain.research.client import ResearchClient
    from brain.research.targets import LiveTarget
    from world import World
    from world.realistic_client import RealisticWorld
    from world.household_control import household_status
    from world.server import create_app
    from world.visitor import Visitor

    world = World(seed=4, start="10:00")
    record = ResearchRecord(tmp_path / "live-record", provenance_of={"commit": "test"})
    home = tmp_path / "life"                       # the running life: a copy of the tiny one
    import shutil

    shutil.copytree(life.checkpoint.parent.parent, home)
    source = Source.of(home / "checkpoints" / "life.pt", journal=home / "corpora/text/learned/journal.txt",
                       workspace=home / "workspace")
    with Serving(create_app(world, "lockstep", admin_token="world-secret")) as served, \
            Serving(standin_api(record, "research-secret")) as api:
        url = f"ws://127.0.0.1:{served.port}/ws"
        from test_embodiment import tiny

        args = live_in_world.build_parser().parse_args([
            "--world", url, "--checkpoint", str(source.checkpoint), "--state", str(source.state),
            "--journal", str(source.journal), "--workspace", str(source.workspace), "--fast",
            "--self-change", "off", "--admin-token", "world-secret"])
        living = live_in_world.Living(args, live_in_world.embodied_config(args), torch.device("cpu"))
        alive = threading.Thread(target=living.run, daemon=True)
        alive.start()
        anna = Visitor(url, name="Anna", token="world-secret")
        admin = RealisticWorld(url, admin_token="world-secret", timeout=60)
        try:
            x, y, _ = world.agent(living.being.name).x, world.agent(living.being.name).y, 0
            admin.place("Anna", x + 0.8, y, 3.1)
            client = ResearchClient(f"http://127.0.0.1:{api.port}", "research-secret")
            target = LiveTarget(client, RealisticWorld(url, admin_token="world-secret", timeout=60), source,
                                tmp_path / "experiments", log=lambda *_: None)
            outcome = P.run(P.parse(LIVE, "live.toml", mode="live"), target, confirm=P.auto_confirm,
                            log=lambda *_: None)
        finally:
            living.running = False
            alive.join(30)
            anna.close()
            admin.close()
            living.close()
    record.close()
    assert verify(tmp_path / "live-record").ok
    (session,) = list_sessions(tmp_path / "live-record")
    assert session["live"] is True and session["learn"] is False and session["protocol"] == "live-visit@1"
    got = list(session_rows(tmp_path / "live-record", session["id"]))
    kinds = [r["kind"] for r in got]
    assert kinds[0] == "session.begin" and kinds[-1] == "session.end" and outcome.session == session["id"]
    assert kinds.count("protocol.step") >= 8 and kinds.count("marker") == 1
    quiet, normal = [r["data"] for r in got if r["kind"] == "household"]   # through the admin token
    assert quiet["fork"] is False and quiet["event"]["mode"] == "quiet" and quiet["event"]["by"] == "live-visit@1"
    assert quiet["household"]["mode"] == "quiet" and normal["household"]["mode"] == "normal"
    assert household_status(world)["mode"] == "normal" and len(household_status(world)["events"]) == 2
    (scenario,) = [r["data"] for r in got if r["kind"] == "scenario"]
    assert scenario["live"] is True and scenario["result"]["name"] == "mirror_mark"
    assert scenario["result"]["measures"]["ticks"] > 0                       # the life lived it
    (measure,) = [r["data"] for r in got if r["kind"] == "measure"]
    assert measure["fork"] is True and measure["name"] == "drift" and measure["protocol"] == "live-visit@1"
    assert measure["provenance"]["checkpoint_fingerprint"] == fingerprint(source.checkpoint)
    assert any(r["kind"] == "protocol.step" and r["data"].get("phase") == "confirmed" for r in got)


def test_a_protocols_rows_go_through_the_rows_call_or_not_at_all(tmp_path):
    from brain.research.client import ResearchAPIError, ResearchClient

    with ResearchRecord(tmp_path, provenance_of={}) as record, \
            Serving(standin_api(record, "t", with_rows=False)) as api:
        client = ResearchClient(f"http://127.0.0.1:{api.port}", "t")
        with pytest.raises(ResearchAPIError) as missing:      # never written as something else
            client.row("measure", {"name": "drift", "result": {"x": 1}})
        assert missing.value.status in (404, 405)
        assert not list(rows(tmp_path, kinds=["note", "measure"]))
        with pytest.raises(ResearchAPIError) as refused:
            ResearchClient(f"http://127.0.0.1:{api.port}", "wrong").head()
        assert refused.value.status == 401
    with pytest.raises(ValueError, match="home network"):
        ResearchClient("http://93.184.216.34:8080", "t")


# ------------------------------------------------------------------ development over time
def _battery_args(source: Source, tmp_path: Path, **changes):
    args = P.build_parser().parse_args([
        "battery", "--checkpoint", str(source.checkpoint), "--journal", str(source.journal),
        "--workspace", str(source.workspace), "--experiments", str(tmp_path / "experiments"),
        "--only", "drift", "memory", "--window", "03:00-03:01", "--until", "23:59", "--keep", "1"])
    for key, value in changes.items():
        setattr(args, key, value)
    return args


def test_the_daily_battery_writes_its_measures_into_the_live_record(life, tmp_path):
    from brain.research.targets import battery_command

    live = tmp_path / "live-record"
    with ResearchRecord(live, provenance_of={}) as record:
        app = standin_api(record, "tok")
        with Serving(app) as api:
            assert battery_command(_battery_args(life, tmp_path, life=f"http://127.0.0.1:{api.port}",
                                                 token="tok", record=live)) == 0
    assert app.state.saves == 1                   # the life saved before its fork was copied
    measures = [r["data"] for r in rows(live, kinds=["measure"])]
    assert [m["name"] for m in measures] == ["drift", "memory"]
    assert all(m["fork"] is True and m["provenance"]["checkpoint_fingerprint"] == fingerprint(life.checkpoint)
               and m["provenance"]["snapshot"] == "saved on request" for m in measures)
    # No life running (nothing answers): the battery writes the record itself.
    direct = tmp_path / "no-life-record"
    assert battery_command(_battery_args(life, tmp_path, life=f"http://127.0.0.1:{_free_port()}",
                                         record=direct, only=["drift"])) == 0
    assert [r["data"]["name"] for r in rows(direct, kinds=["measure"])] == ["drift"]
    assert verify(live).ok and verify(direct).ok
    kept = sorted(p.name for p in (tmp_path / "experiments").iterdir())
    assert len(kept) == 1 and not (tmp_path / "experiments" / kept[0] / "fork").exists()   # the copy goes


def test_the_daily_battery_records_whether_its_self_state_drives_its_choices(life, tmp_path):
    """The self-state ablation in the 05:30 battery: its measure row in the record, judged by
    its milestone, charted by its trajectory; and its preregistered protocol's three arms."""
    from brain.research import milestones
    from brain.research.targets import battery_command

    direct = tmp_path / "record"
    assert battery_command(_battery_args(life, tmp_path, life=f"http://127.0.0.1:{_free_port()}",
                                         record=direct, only=["selfstate"])) == 0
    (row,) = [r["data"] for r in rows(direct, kinds=["measure"])]
    assert row["name"] == "selfstate" and row["fork"] is True
    result = row["result"]
    assert result["verdict"] in ("above chance", "at chance") and result["moments"] >= 8
    assert set(result["threshold"]) >= {"alpha", "min_effect"} and "p" in result["neutral"]
    definitions = milestones.load_definitions()
    assert milestones.judge(result, definitions.spec("self_state_drives"))["passed"] in (True, False)
    assert any(t.measure == "selfstate" for t in definitions.trajectories)
    assert verify(direct).ok

    protocol = P.smoke(P.load(ROOT / "protocols" / "self-state.toml", mode="fork"))
    target = _fork(life, tmp_path / "forks", label="self-state")
    _run(protocol, target)
    got = [r for r in rows(target.experiment.research) if r["kind"] in ("measure", "protocol.step")]
    arms = [r["data"]["result"]["arm"] for r in got if r["kind"] == "measure"]
    assert arms == ["real", "neutral", "shuffled"]
    anchors = [r["data"]["args"]["arm"] for r in got if r["kind"] == "protocol.step" and r["data"]["do"] == "measure"]
    assert anchors == arms, "each arm's window opens on its own step, as the plan reads it"
    chance = next(r for r in got if r["kind"] == "measure" and r["data"]["result"]["arm"] == "real")
    assert chance["data"]["result"]["tv"] == 0.0 and "observed" in chance["data"]["result"]


def test_the_daily_battery_never_runs_inside_the_night(life, tmp_path, capsys):
    import datetime as dt

    from brain.agency.night import house_clock
    from brain.research.targets import battery_command

    now = house_clock().replace(tzinfo=None)            # the night is kept by the house's clock (Oslo's)
    window = f"{(now - dt.timedelta(minutes=5)):%H:%M}-{(now + dt.timedelta(minutes=5)):%H:%M}"
    assert battery_command(_battery_args(life, tmp_path, window=window, life="", record=tmp_path / "r")) == 0
    assert "inside the night window" in capsys.readouterr().out
    assert not (tmp_path / "experiments").exists() and not (tmp_path / "r").exists()
