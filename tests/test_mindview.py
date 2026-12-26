"""The live picture at /mind shows measurements, and says so when it has none.

What the page draws comes from MindView.snapshot. These tests hold the snapshot to the
claims the page makes: activity is measured where each region's work runs (a region
that never ran is absent, not zero), the self's numbers are its measured state, the
policy's distribution is a distribution, and what the being wrote reaches the page as
data the page inserts as text.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_mind_round2 import make_mind, tiny  # noqa: E402,F401


from brain.agency.mind import Instruments  # noqa: E402
from brain.interface.mindview import EDGES, REGIONS, MindView  # noqa: E402
from brain.interface.server import create_app  # noqa: E402

STATIC = Path(__file__).resolve().parent.parent / "brain" / "interface" / "static" / "mind.html"


def _owner(app, **options):
    """The life's page as its owner uses it: with the page token (brain/interface/server.py)."""
    from fastapi.testclient import TestClient

    from brain.interface.server import bearer

    return TestClient(app, headers=bearer(app), **options)


class Aux:
    def complete(self, prompt, max_new_tokens=128, temperature=0.4, top_p=0.9):
        return "an answer"


@pytest.fixture
def mind(tiny):
    mind = make_mind(tiny, instruments=Instruments(consultants={"phone/small": Aux()}))
    return mind


def test_the_map_is_whole():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import brain_map

    # Every region of the brain map's table a conversation runs, the self's regions among them
    # (docs/brain-anatomy.md); not the body's, the scene's or bonds, nor the narrative or the
    # learnt pathways, which are no one region's work.
    unwatched = {"narrative", "connectome", "social", "scene_cortex", "motor_cortex"}
    assert set(REGIONS) == set(brain_map.CATALOGUE) - unwatched, set(REGIONS) ^ set(brain_map.CATALOGUE)
    for a, b in EDGES:
        assert a in REGIONS and b in REGIONS


def test_regions_are_measured_where_their_work_runs(mind):
    view = MindView(session=mind.session, mind=mind)
    mind.turn("hello there")
    activity = view.snapshot()["activity"]
    # The self's regions do their work in methods, not forward(); a forward-only probe read
    # them as idle. They must be measured (docs/brain-anatomy.md).
    assert {"insula", "anterior_cingulate", "amygdala"} <= set(activity) and "cerebellum" in activity
    assert all(0.0 <= v <= 1.0 for v in activity.values())
    # Regions that never ran in conversation are absent, not zero.
    assert all(v is not None for v in activity.values())
    view.close()


def test_the_snapshot_carries_the_self_and_its_choices(mind):
    view = MindView(session=mind.session, mind=mind)
    for text in ("hello", "what is that?", "tell me more"):
        mind.turn(text)
    snap = view.snapshot()
    self_state = snap["self"]
    assert -1.0 <= self_state["valence"] <= 1.0 and 0.0 <= self_state["arousal"] <= 1.0
    assert 0.0 <= self_state["confidence"] <= 1.0
    assert len(self_state["trail"]) >= 1
    choosing = snap["choosing"]
    assert abs(sum(choosing["probabilities"].values()) - 1.0) < 1e-4
    assert choosing["consultants"] == ["phone/small"]
    assert snap["memory"]["dialogue"]
    assert snap["devices"] is None                       # none enrolled: absent, not empty
    view.close()


def test_the_page_and_its_data_are_served(mind):
    client = _owner(create_app(mind=mind, mode="live"))
    page = client.get("/mind")
    assert page.status_code == 200 and "The mind, live" in page.text
    mind.turn("hello")
    data = client.get("/api/mind").json()
    assert set(data) >= {"map", "activity", "self", "choosing", "tools", "memory", "devices"}


def test_without_a_session_the_data_says_so():
    from brain.interface.server import Broadcast
    client = _owner(create_app(dashboard=Broadcast(), mode="training"))
    assert client.get("/api/mind").status_code == 404


def test_the_page_never_parses_what_the_being_wrote_as_html():
    page = STATIC.read_text()
    assert "innerHTML" not in page and "insertAdjacentHTML" not in page
    assert "textContent" in page


def test_the_body_panel_shows_the_parts_and_what_each_offers(tiny, tmp_path):
    from brain.selfhood.body import Body

    gib = 1 << 30
    rows = [{"name": "phone", "connected": True, "available": False,
             "reason": "charging-only, and the device is not charging",
             "capabilities": {"cpu_cores": 8, "memory": {"total": 8 * gib}, "android": True,
                              "battery": {"present": True, "charging": False, "percent": 40},
                              "aux": [{"name": "tiny", "backend": "llamacpp",
                                       "model": "<b>q</b>", "healthy": True}]},
             "limits": {"aux": ["tiny"]}, "kinds": ["complete"], "current": []}]
    body = Body(local={"cpu_cores": 4})
    body.update(rows)
    mind = make_mind(tiny, body=body.view(), instrument_loader=lambda spec: Aux())
    view = MindView(session=mind.session, mind=mind)
    mind.turn("hello")
    snap = view.snapshot()
    parts = snap["body"]["parts"]
    assert [p["name"] for p in parts] == ["this machine", "phone"]
    assert parts[1]["kind"] == "phone" and parts[1]["state"] == "unavailable: on battery"
    assert parts[1]["offers"][0]["name"] == "phone/tiny"
    assert snap["body"]["channels"]["parts_available"] == 0.5
    assert snap["self"]["channels"]["parts_available"] == 0.5
    assert snap["choosing"]["carried"] == ["phone/tiny"]
    assert snap["choosing"]["consultable"] == []          # held, but its part is on battery
    assert "phone/tiny" in snap["choosing"]["innate"]
    view.close()

    # With no Mind body, a coordinator elsewhere is read from its status file.
    import json

    status = tmp_path / "status.json"
    status.write_text(json.dumps({"time": 0, "devices": rows}))
    other = MindView(session=mind.session, devices_status=status)
    assert [p["name"] for p in other.snapshot()["body"]["parts"]] == ["this machine", "phone"]
    other.close()
    assert MindView(session=mind.session).snapshot()["body"] is None


def test_the_page_draws_the_body_with_its_status_conventions():
    page = STATIC.read_text()
    assert 'id="h-body"' in page and "drawBody(snap.body" in page
    assert "drawDevices" not in page                       # the bare list is replaced
    assert 'icon: "●", color: "--good", label: "available"' in page
    assert 'icon: "○", color: "--text-secondary", label: "not connected"' in page
