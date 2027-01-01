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
    # (docs/brain-anatomy.md); not the body's (the scene's, the motor cortex, the inner compass: on
    # the map of a brain with a body, ``EMBODIED_REGIONS``) or bonds, nor the narrative or the
    # learnt pathways, which are no one region's work.
    unwatched = {"narrative", "connectome", "social", "scene_cortex", "motor_cortex", "entorhinal"}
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


# ------------------------------------------------------------------ what a region's reading means
def test_a_region_reads_by_how_much_it_changed_against_its_usual_change():
    """Normalised to each region's own recent peak, nearly every region read close to 100%
    all the time. Read instead as its change since the last moment against its usual change
    (a running mean and variance, the z-score squashed to 0..1): a region that holds steady
    reads low, one that suddenly changes reads high, and regions differ."""
    import math

    import torch
    from torch import nn

    from brain.instrumentation import BrainProbe, squash
    from brain.interface.mindview import RegionProbe

    class Toy(nn.Module):
        def __init__(self):
            super().__init__()
            self.thalamus = nn.Linear(8, 8)        # steady: the same input every moment
            self.hippocampus = nn.Linear(8, 8)     # small changes, then a sudden large one
            self.cerebellum = nn.Linear(8, 8)      # busy: a new input every moment, as usual

    torch.manual_seed(0)
    toy = Toy()
    probe = RegionProbe(toy, regions={"thalamus": {}, "hippocampus": {}, "cerebellum": {}})
    brain_probe = BrainProbe(toy)
    still = torch.ones(1, 8)

    def moment(t, jolt=0.0):
        toy.thalamus(still)
        toy.hippocampus(still * (1 + 0.02 * math.sin(t)) + jolt)
        toy.cerebellum(torch.randn(1, 8))

    for t in range(60):
        moment(t)
        if t % 7 == 0:
            probe.snapshot()                       # the page asks now and then, not every moment
    read = probe.snapshot()
    assert read["thalamus"] == pytest.approx(squash(0.0)) and read["thalamus"] < 0.15     # steady: low
    assert read["hippocampus"] < 0.6 and read["cerebellum"] < 0.9
    moment(60, jolt=4.0)                           # something happens to one region
    read = probe.snapshot()
    assert read["hippocampus"] > 0.95 and read["thalamus"] < 0.15
    assert len({round(value, 3) for value in read.values()}) == 3                     # they differ
    seen = brain_probe.snapshot()                  # the dashboard's probe reads the same way
    assert seen["hippocampus"] > 0.95 and seen["thalamus"] < 0.15 and seen["visual_cortex"] == 0.0
    assert brain_probe.cause()["dominant"] == "thalamus"        # the only sense of the toy's that ran
    # A region that never ran is not on the map's reading at all (absent, not idle).
    assert set(probe.snapshot()) == {"thalamus", "hippocampus", "cerebellum"}
    probe.remove()
    brain_probe.remove()


def test_the_regions_are_read_from_the_map_so_a_new_one_appears_by_itself(mind):
    """The probe reads the regions the map has (``regions_of``): a region another change adds
    there is measured with no change to the probe."""
    from torch import nn

    from brain.interface import mindview

    brain = mind.session.model
    brain.insula = nn.Linear(4, 4)                  # a region the map is given later
    try:
        regions = {**mindview.regions_of(brain), "insula": {"label": "Insula", "x": 0.5, "y": 0.5, "group": "self"}}
        probe = mindview.RegionProbe(brain, regions=regions)
        import torch

        brain.insula(torch.ones(1, 4))
        brain.insula(torch.ones(1, 4) * 2)
        assert "insula" in probe.snapshot()
        probe.remove()
    finally:
        del brain.insula


def test_the_page_says_what_its_regions_reading_is():
    page = STATIC.read_text()
    assert "against its own recent peak" not in page and "recent peak" not in page
    assert "changed this moment, against how much it usually changes" in page
