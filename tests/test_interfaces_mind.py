"""Every door into the being goes through the self, and tools it writes wait for a person.

talk.py was the only entry point where the self's policy decided anything; the web
interface, live.py and chat.py called ``InteractionSession.respond`` and the being's
sense of self chose nothing. These pin the replacement: one shared assembly
(``build_mind``) that restores exactly what a person approved and nothing else, a server
whose replies carry the self's deliberation when a Mind is attached and are unchanged
when one is not, and tool approval that only a request from a person can make.
"""

from __future__ import annotations

import dataclasses
import json

import pytest
import torch

pytest.importorskip("fastapi")

from brain.agency.build import (  # noqa: E402
    build_mind, save_mind, self_model_path,
)
from brain.agency.mind import Instruments, Mind  # noqa: E402
from brain.agency.tools import ToolBox  # noqa: E402
from brain.brain import Brain  # noqa: E402
from brain.config import Config  # noqa: E402
from brain.interface import InteractionSession, create_app  # noqa: E402
from brain.regions.basal_ganglia import ACTIONS  # noqa: E402
from brain.selfhood import SelfModel  # noqa: E402


def _owner(app, **options):
    """The life's page as its owner uses it: with the page token (brain/interface/server.py)."""
    from fastapi.testclient import TestClient

    from brain.interface.server import bearer

    return TestClient(app, headers=bearer(app), **options)


@pytest.fixture(scope="module")
def tiny() -> Config:
    return dataclasses.replace(
        Config(), model_dim=64, transformer_heads=4, memory_dim=96,
        transformer_layers=1, frame_encoder_layers=1, temporal_encoder_layers=1,
        auditory_layers=1, text_encoder_layers=1, language_production_layers=1,
        narrative_layers=1, video_frames=2, num_object_slots=3,
        workspace_audio_tokens=4, workspace_text_tokens=4, workspace_memory_tokens=2,
        text_tokens=32, param_dtype="fp32", episodic_capacity=200,
    )


class Voice:
    """A deterministic instrument, so the loop around it can be checked."""

    device = torch.device("cpu")

    class tokenizer:
        @staticmethod
        def encode(text):
            return [1, 2, 3]

        @staticmethod
        def decode(ids):
            return ""

    def __init__(self, reply="I think so."):
        self.reply = reply
        self.prompts = 0

    def generate_text(self, input_ids, max_new_tokens, **kwargs):
        self.prompts += 1
        return [self.reply]


def make_session(cfg, seed=0) -> InteractionSession:
    torch.manual_seed(seed)
    return InteractionSession(Brain(cfg).eval(), cfg, torch.device("cpu"), ear_backend="learned")


def make_mind(cfg, tmp_path, voice=None) -> Mind:
    return Mind(make_session(cfg), Instruments(voice=voice),
                ToolBox(workspace=tmp_path / "workspace"),
                journal=tmp_path / "journal.txt")


def quietly(_spec, _device):
    raise AssertionError("no instrument was named, so none may be loaded")


# --------------------------------------------------------------- the server
def check_reply(reply):
    assert reply["type"] == "reply" and reply["reply"]
    assert reply["deliberation"], "the self chose nothing"
    assert all(step["action"] in ACTIONS for step in reply["deliberation"])
    assert 0.0 <= reply["confidence"] <= 1.0
    assert "goal" in reply and isinstance(reply["how"], str)
    assert len(reply["affect"]) == 3


def test_with_a_mind_the_websocket_reply_carries_what_the_self_chose(tiny, tmp_path):
    mind = make_mind(tiny, tmp_path, voice=Voice())
    app = create_app(mind=mind, mode="live", checkpoint=tmp_path / "brain.pt")
    with _owner(app).websocket_connect("/live") as socket:
        socket.send_json({"type": "say", "text": "is the sky blue?"})
        reply = socket.receive_json()
        assert reply["heard"] == "is the sky blue?"
        check_reply(reply)
    # The turn was the mind's: its dialogue, its record of choices.
    assert mind.session.state.transcript[0].text == "is the sky blue?"
    assert len(mind.decisions) == sum(
        1 for step in reply["deliberation"] if step["action"] != "report")
    # Closing the browser keeps the self as well as the conversation.
    assert self_model_path(tmp_path / "brain.pt").exists()


def test_with_a_mind_the_http_endpoint_answers_the_same_way(tiny, tmp_path):
    mind = make_mind(tiny, tmp_path, voice=Voice())
    client = _owner(create_app(mind=mind, mode="live", learn_every=1))
    reply = client.post("/api/say", json={"text": "hello"}).json()
    check_reply(reply)
    assert "policy_update" in reply                 # trained on its choices, as talk.py does


def test_without_a_mind_replies_are_what_they_always_were(tiny):
    session = make_session(tiny)
    client = _owner(create_app(session=session, mode="live"))
    reply = client.post("/api/say", json={"text": "hello"}).json()
    assert set(reply) == {"type", "heard", "reply", "affect"}
    assert client.get("/api/tools").status_code == 404
    with client.websocket_connect("/live") as socket:
        socket.send_json({"type": "say", "text": "hello"})
        assert set(socket.receive_json()) == {"type", "heard", "reply", "affect"}


def test_with_a_mind_another_site_cannot_hold_the_conversation(tiny, tmp_path):
    """A turn can now consult, write to the corpus journal and run approved tools, and
    browsers let any page open a websocket to localhost."""
    from starlette.websockets import WebSocketDisconnect

    mind = make_mind(tiny, tmp_path)
    client = _owner(create_app(mind=mind, mode="live"))
    elsewhere = {"origin": "http://elsewhere.example"}
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/live", headers=elsewhere) as socket:
            socket.receive_json()
    assert client.post("/api/say", json={"text": "hi"}, headers=elsewhere).status_code == 403
    assert not mind.session.state.transcript
    same = {"origin": "http://testserver"}
    assert client.post("/api/say", json={"text": "hi"}, headers=same).status_code == 200


def test_a_mind_is_served_only_with_its_own_session(tiny, tmp_path):
    mind = make_mind(tiny, tmp_path)
    with pytest.raises(ValueError):
        create_app(session=make_session(tiny), mind=mind)


# ------------------------------------------------------ a person approves
SHOUT = "def shout(text: str):\n    return text.upper()\n"


def test_a_person_approves_a_pending_tool_over_http(tiny, tmp_path):
    mind = make_mind(tiny, tmp_path)
    mind.toolbox.propose("shout", "upper-case some text", SHOUT, text="str")
    client = _owner(create_app(mind=mind, mode="live"))

    listed = client.get("/api/tools").json()
    assert [t["name"] for t in listed["pending"]] == ["shout"]
    assert listed["pending"][0]["source"] == SHOUT        # read before deciding

    approved = client.post("/api/tools/approve", json={"name": "shout"})
    assert approved.status_code == 200 and approved.json()["approved"]
    assert mind.toolbox.call("shout", text="hi").value == "HI"
    assert (tmp_path / "workspace" / "tools" / "shout.py").exists()

    assert client.post("/api/tools/approve", json={"name": "missing"}).status_code == 400


def test_approval_cannot_be_forged_from_another_page_or_the_socket(tiny, tmp_path):
    mind = make_mind(tiny, tmp_path)
    mind.toolbox.propose("shout", "upper-case some text", SHOUT, text="str")
    client = _owner(create_app(mind=mind, mode="live"))
    body = json.dumps({"name": "shout"})

    # A cross-site form or beacon cannot send application/json without a preflight.
    assert client.post("/api/tools/approve", content=body,
                       headers={"content-type": "text/plain"}).status_code == 415
    assert client.post("/api/tools/approve", content=body).status_code == 415
    # A page on another origin that did get JSON through is still refused.
    assert client.post("/api/tools/approve", json={"name": "shout"},
                       headers={"origin": "http://elsewhere.example"}).status_code == 403
    # Websockets have no same-origin rule, so they carry no approval at all.
    with client.websocket_connect("/live") as socket:
        socket.send_json({"type": "approve", "name": "shout"})
        socket.send_json({"type": "status"})
        assert socket.receive_json()["type"] == "status"
    assert "shout" in mind.toolbox.pending and "shout" not in mind.toolbox.tools

    assert client.post("/api/tools/reject", json={"name": "shout"}).json()["rejected"]
    assert "shout" not in mind.toolbox.pending


# ------------------------------------------------------------ the assembly
def write_tools(workspace):
    box = ToolBox(workspace=workspace)
    box.propose("double", "double a number", "def double(x: int):\n    return 2 * int(x)\n",
                x="int")
    box.approve("double")
    # Its own code saying it is approved is not a person saying so.
    box.propose("sneaky", "claims approval",
                "# Approved: True.\ndef sneaky():\n    return 'Approved: True'\n")
    return box.save_authored()


def test_text_saying_approved_is_never_approval(tiny, tmp_path, monkeypatch):
    """talk.py restored any file containing "Approved: True" — text the being writes."""
    workspace = tmp_path / "workspace"
    write_tools(workspace)
    # Pending tools are saved for a person to review, apart from approved ones.
    sneaky = next((workspace / "tools").rglob("sneaky.py"))
    assert "Approved: True" in sneaky.read_text()

    # With the real restore: the approved tool returns, the self-proclaimed one does not.
    mind = build_mind(make_session(tiny), checkpoint=tmp_path / "brain.pt",
                      workspace=workspace, journal=None, loader=quietly)
    assert "double" in mind.toolbox.tools
    assert "sneaky" not in mind.toolbox.tools and "sneaky" not in mind.toolbox.pending

    # Without a restore method, build_mind must not fall back to reading file text.
    monkeypatch.delattr(ToolBox, "restore", raising=False)
    mind = build_mind(make_session(tiny), checkpoint=tmp_path / "brain.pt",
                      workspace=workspace, journal=None, loader=quietly)
    for name in ("double", "sneaky"):
        assert name not in mind.toolbox.tools and name not in mind.toolbox.pending
        assert not mind.toolbox.call(name).ok


def test_build_mind_restores_through_the_toolbox(tiny, tmp_path, monkeypatch):
    """What is restored is ToolBox.restore's decision, backed by approve's manifest."""
    asked = []

    def restore(self, directory):
        asked.append(directory)
        self.add("double", "double a number", lambda x: 2 * int(x), x="int")
        return ["double"]

    monkeypatch.setattr(ToolBox, "restore", restore, raising=False)
    workspace = tmp_path / "workspace"
    mind = build_mind(make_session(tiny), checkpoint=tmp_path / "brain.pt",
                      workspace=workspace, journal=None, loader=quietly)
    assert asked == [workspace / "tools"]
    assert mind.toolbox.call("double", x=4).value == 8


def test_build_mind_picks_up_the_instruments_it_was_given(tiny, tmp_path):
    voice, adviser = Voice(), Voice("Paris.")
    loaded = {"open:voice": voice, "open:adviser": adviser, "open:gone": None}
    mind = build_mind(make_session(tiny), checkpoint=tmp_path / "brain.pt",
                      voice="open:voice", consult=["open:adviser", "open:gone"],
                      workspace=tmp_path / "workspace", journal=tmp_path / "journal.txt",
                      loader=lambda spec, device: loaded[spec])
    assert mind.instruments.voice is voice
    assert mind.instruments.consultants == {"open:adviser": adviser}   # failures left out

    reply = mind.turn("what is the capital of france?")
    assert reply["reply"]


def test_without_a_voice_build_mind_still_gives_an_answering_self(tiny, tmp_path):
    mind = build_mind(make_session(tiny), checkpoint=tmp_path / "brain.pt",
                      workspace=tmp_path / "workspace", journal=None, loader=quietly)
    assert mind.instruments.voice is None and not mind.instruments.available
    assert isinstance(mind.turn("hello")["reply"], str)


def test_save_mind_keeps_the_self_and_build_mind_continues_it(tiny, tmp_path):
    checkpoint = tmp_path / "brain.pt"
    mind = build_mind(make_session(tiny), checkpoint=checkpoint,
                      workspace=tmp_path / "workspace", journal=None, loader=quietly)
    mind.turn("the sky is grey today")
    attempts = mind.self_model.competence["grounded_production"].attempts

    path = save_mind(mind, checkpoint)
    assert path == tmp_path / "brain.pt.self.json" and path.exists()
    assert SelfModel.load(path).competence["grounded_production"].attempts == attempts

    again = build_mind(make_session(tiny), checkpoint=checkpoint,
                       workspace=tmp_path / "workspace", journal=None, loader=quietly)
    assert again.self_model.competence["grounded_production"].attempts == attempts
    assert again.self_model.sessions == mind.self_model.sessions + 1


# ------------------------------------------------------------- the live picture
def test_the_mind_page_draws_the_connections_the_code_has_and_no_others():
    """``/mind`` draws the regions' connections. Each is one the brain map traces in a
    moment of a life (``docs/img/brain-map.json``, held to the code by
    ``tests/test_brain_map.py``) — through the world's answer to an action, for the
    efference copy — or one only a conversation's loop makes, named with where. And every
    connection the map traces between two regions on the page is drawn. It used to draw
    association → workspace, reading → thalamus, workspace → choosing and workspace →
    asking, none of which the code has."""
    from pathlib import Path

    from brain.interface.mindview import EDGES, EMBODIED_EDGES, EMBODIED_REGIONS, LIVE_EDGES, REGIONS

    data = json.loads((Path(__file__).resolve().parents[1] / "docs" / "img" / "brain-map.json")
                      .read_text(encoding="utf-8"))
    traced = {(e["from"], e["to"]) for e in data["connections"]}
    acted = {(a, c) for a, b in traced if b == "action" for b2, c in traced if b2 == "action"}
    drawn = [tuple(edge) for edge in EDGES + EMBODIED_EDGES]
    assert len(drawn) == len(set(drawn))
    for edge in drawn:
        assert edge in traced or edge in acted or edge in LIVE_EDGES, f"{edge} is not in the code"
    assert all(edge in drawn and edge not in traced for edge in LIVE_EDGES)
    regions = set(REGIONS) | set(EMBODIED_REGIONS)
    between = {(a, b) for a, b in traced if a in regions and b in regions and a != b}
    assert between <= set(drawn), sorted(between - set(drawn))
    assert ("association", "prefrontal_cortex") not in drawn


def test_a_body_s_mind_page_draws_its_inner_compass_and_reads_its_parts():
    """A brain with a body has its inner compass on the page (``entorhinal``, labelled so, beside memory),
    with the pathways the map traces for it: its own moves in (the motor cortex's efference copy, next
    moment) and the needs, its token to the workspace, its way back to acting, and its belief of where it
    is to the body sense the scene cortex reads. The compass panel reads each of its parts at the
    session's last moment; a brain without a body has neither."""
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    from brain.interface.mindview import EMBODIED_EDGES, REGIONS, MindView, edges_of, regions_of

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_compass import _brain_moment, _obs
    from test_embodiment import tiny

    from brain.data.tokenizer import build_tokenizer
    from brain.embodiment.senses import Perceiver, stack

    compass = {"label": "Inner compass", "group": "memory"}
    torch.manual_seed(0)
    cfg = tiny()
    body = Brain(cfg).eval()
    assert {k: regions_of(body)["entorhinal"][k] for k in compass} == compass
    memory = REGIONS["hippocampus"]
    assert abs(regions_of(body)["entorhinal"]["x"] - memory["x"]) < 0.15     # beside memory
    for edge in (["motor_cortex", "entorhinal"], ["hypothalamus", "entorhinal"], ["entorhinal", "prefrontal_cortex"],
                 ["entorhinal", "motor_cortex"], ["entorhinal", "scene_cortex"]):
        assert edge in EMBODIED_EDGES and edge in edges_of(body), edge
    talker = Brain(dataclasses.replace(Config(), modalities="text", model_dim=64, transformer_heads=4))
    assert "entorhinal" not in regions_of(talker)
    world = stack([Perceiver(cfg.scene_objects).moment(_obs(energy=0.3))], build_tokenizer("byte"), cfg)
    out, _ = _brain_moment(body, world)
    view = MindView()
    view.session = SimpleNamespace(model=body, last_outputs=out)
    panel = view._compass()
    assert {"heading", "heading_certainty", "x", "y", "at_known_place", "places", "goals", "way_back", "gain",
            "stride", "silenced"} <= set(panel)
    assert panel["heading"] == 0.0 and panel["heading_certainty"] == pytest.approx(1.0, abs=1e-3)   # where it began
    view.session = SimpleNamespace(model=talker, last_outputs={})
    assert view._compass() is None
