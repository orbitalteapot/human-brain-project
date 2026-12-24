"""The entry points keep what the self learns, and only a person grants a tool network.

build_mind must restore what earlier conversations taught the policy about its
instruments; save_mind must write it. The tool gate's commands are one function every
interface shares, and network access is granted only by a person typing ``network``
(or the server receiving a literal JSON true) — never from anything the being wrote.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_interfaces_mind import make_session, quietly, tiny  # noqa: E402,F401

from fastapi.testclient import TestClient  # noqa: E402

from brain.agency.build import build_mind, mind_path, save_mind, tool_command  # noqa: E402
from brain.agency.tools import ToolBox  # noqa: E402
from brain.interface.server import create_app  # noqa: E402
from brain.regions.basal_ganglia import ACTIONS  # noqa: E402

SOURCE = "def shout(text):\n    return str(text).upper()\n"


def _owner(app, **options):
    """The life's page as its owner uses it: with the page token (brain/interface/server.py)."""
    from fastapi.testclient import TestClient

    from brain.interface.server import bearer

    return TestClient(app, headers=bearer(app), **options)


def built(tiny, tmp_path, seed=0):
    return build_mind(make_session(tiny, seed=seed), checkpoint=tmp_path / "brain.pt",
                      workspace=tmp_path / "workspace", journal=None, loader=quietly)


def test_what_the_policy_learned_survives_into_the_next_conversation(tiny, tmp_path):
    mind = built(tiny, tmp_path)
    mind.session.perceive("hello")
    head = mind.brain.basal_ganglia.action_head[2]
    with torch.no_grad():
        head.bias[ACTIONS.index("consult")] = 4.0
    mind._log(mind.decide(), 0.4, 0.6, "", 0.2)
    save_mind(mind, tmp_path / "brain.pt")
    assert mind_path(tmp_path / "brain.pt").exists()

    later = built(tiny, tmp_path, seed=3)                 # different initial weights
    assert float(later.brain.basal_ganglia.action_head[2].bias[ACTIONS.index("consult")]) \
        == pytest.approx(4.0)
    assert len(later.decisions) == len(mind.decisions) >= 1


def test_approval_grants_network_only_when_a_person_says_so(tmp_path):
    box = ToolBox(workspace=tmp_path)
    box.propose("shout", "upper-case text", SOURCE, text="str")
    box.propose("fetch", "upper-case text", SOURCE.replace("shout", "fetch"), text="str")
    assert "Usage" in tool_command(box, "approve", "shout please")
    assert "without network" in tool_command(box, "approve", "shout")
    assert box.tools["shout"].needs_network is False
    assert "with network" in tool_command(box, "approve", "fetch network")
    assert box.tools["fetch"].needs_network is True
    assert "network granted to: fetch" in tool_command(box, "tools")


def test_show_prints_exactly_what_would_run(tmp_path):
    box = ToolBox(workspace=tmp_path)
    box.propose("shout", "upper-case text", SOURCE, text="str")
    shown = tool_command(box, "show", "shout")
    assert "pending" in shown and SOURCE in shown
    assert "shout" in tool_command(box, "pending")
    assert tool_command(box, "show", "calculate").startswith("No source")
    assert tool_command(box, "nonsense") is None


def test_the_server_grants_network_only_for_a_literal_true(tiny, tmp_path):
    mind = built(tiny, tmp_path)
    for name in ("a", "b", "c"):
        mind.toolbox.propose(name, "upper", SOURCE.replace("shout", name), text="str")
    client = _owner(create_app(mind=mind, mode="live"))
    assert client.post("/api/tools/approve", json={"name": "a"}).json()["network"] is False
    assert client.post("/api/tools/approve",
                       json={"name": "b", "network": "true"}).json()["network"] is False
    assert client.post("/api/tools/approve",
                       json={"name": "c", "network": True}).json()["network"] is True
    assert mind.toolbox.tools["c"].needs_network and not mind.toolbox.tools["b"].needs_network
    assert client.post("/api/tools/approve", json={"name": "a"},
                       headers={"origin": "http://elsewhere.example"}).status_code == 403


def test_talk_routes_every_tool_command_through_the_shared_gate():
    text = Path(__file__).resolve().parent.parent.joinpath("talk.py").read_text()
    assert "tool_command(toolbox, command, argument)" in text
    assert "toolbox.approve(" not in text                # no second, divergent gate
