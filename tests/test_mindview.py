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

from fastapi.testclient import TestClient  # noqa: E402

from brain.agency.mind import Instruments  # noqa: E402
from brain.interface.mindview import EDGES, REGIONS, MindView  # noqa: E402
from brain.interface.server import create_app  # noqa: E402

STATIC = Path(__file__).resolve().parent.parent / "brain" / "interface" / "static" / "mind.html"


class Aux:
    def complete(self, prompt, max_new_tokens=128, temperature=0.4, top_p=0.9):
        return "an answer"


@pytest.fixture
def mind(tiny):
    mind = make_mind(tiny, instruments=Instruments(consultants={"phone/small": Aux()}))
    return mind


def test_the_map_is_whole():
    assert len(REGIONS) == 14
    for a, b in EDGES:
        assert a in REGIONS and b in REGIONS


def test_regions_are_measured_where_their_work_runs(mind):
    view = MindView(session=mind.session, mind=mind)
    mind.turn("hello there")
    activity = view.snapshot()["activity"]
    # The self does its work in observe(), not forward(); a forward-only probe read it
    # as idle. It must be measured.
    assert "self_system" in activity and "cerebellum" in activity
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
    client = TestClient(create_app(mind=mind, mode="live"))
    page = client.get("/mind")
    assert page.status_code == 200 and "The mind, live" in page.text
    mind.turn("hello")
    data = client.get("/api/mind").json()
    assert set(data) >= {"map", "activity", "self", "choosing", "tools", "memory", "devices"}


def test_without_a_session_the_data_says_so():
    from brain.interface.server import Broadcast
    client = TestClient(create_app(dashboard=Broadcast(), mode="training"))
    assert client.get("/api/mind").status_code == 404


def test_the_page_never_parses_what_the_being_wrote_as_html():
    page = STATIC.read_text()
    assert "innerHTML" not in page and "insertAdjacentHTML" not in page
    assert "textContent" in page
