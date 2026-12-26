"""A sleeper is drawn on the bed, inside the room, not through the wall behind its head.

The lying figure was laid along its heading with its middle a whole body's length past
where it lies: a person asleep in the bedroom's bed (its head end against the west wall)
was drawn through that wall, only their feet left on the pillow. Now its middle is over
where it lies: the bed's lying spot (the mattress's middle) or where it fell
(``world/realistic/scripts/humanoid.gd``, ``LYING_MIDDLE``). ``tests/godot_bed_checks.gd``
lays Marit in the bed and Nora on the sofa bed, drops Tobias where he stands, and says
where each figure's meshes are; skipped without a Godot 4.3+ binary (``GODOT_BIN``).
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path

import pytest

from test_realistic_world import GODOT, PROJECT, needs_godot

CHECKS = Path(__file__).with_name("godot_bed_checks.gd")


def _bounds() -> dict:
    done = subprocess.run([GODOT, "--headless", "--path", str(PROJECT), "--script", str(CHECKS), "--", "bounds"],
                          capture_output=True, text=True, timeout=300)
    said = done.stdout + done.stderr
    assert "SCRIPT ERROR" not in said, said[-4000:]
    line = next((x for x in done.stdout.splitlines() if x.startswith("CHECKS ")), None)
    assert line is not None, said[-4000:]
    return json.loads(line[len("CHECKS "):])


def _inside(figure: dict, rect, margin: float = 0.0) -> bool:
    """Whether a figure's plan box is within ``rect`` (x0, y0, x1, y1), give or take ``margin``."""
    x0, y0, x1, y1 = rect[:4]
    return (figure["min"][0] >= x0 - margin and figure["min"][1] >= y0 - margin
            and figure["max"][0] <= x1 + margin and figure["max"][1] <= y1 + margin)


@needs_godot
def test_a_sleeper_lies_on_the_bed_inside_the_rooms_walls():
    found = _bounds()
    marit, bed, spot = found["marit"], found["bed"][0], found["bed_spot"]
    assert marit["posture"] == "lying" and marit["asleep"]
    # Where the bed puts a sleeper: the middle of its mattress, head toward the headboard.
    assert abs(spot[0] - (bed[0] + bed[2]) / 2) < 1e-6 and abs(spot[1] - (bed[1] + bed[3]) / 2) < 1e-6
    assert marit["at"] == spot[:2]
    assert _inside(marit, found["bedroom"]), (marit, found["bedroom"])          # not through the wall
    assert _inside(marit, bed, margin=0.05), (marit, bed)                         # on the bed
    assert abs(marit["middle"][0] - spot[0]) < 0.15 and abs(marit["middle"][1] - spot[1]) < 0.15
    assert marit["min"][2] >= bed[4] - 0.05                                       # on the mattress, not in it
    assert marit["max"][0] - marit["min"][0] > 0.9 * marit["height"]              # lying, at full length
    nora, sofa = found["nora"], found["sofa"]
    assert _inside(nora, found["living"]) and _inside(nora, sofa[0], margin=0.05), (nora, sofa)
    assert abs(nora["middle"][0] - found["sofa_spot"][0]) < 0.15


@needs_godot
def test_a_fallen_body_lies_where_it_fell():
    tobias = _bounds()["tobias"]
    assert tobias["posture"] == "fallen"
    assert abs(tobias["middle"][0] - tobias["at"][0]) < 0.2 and abs(tobias["middle"][1] - tobias["at"][1]) < 0.2
    assert tobias["min"][2] > -0.05                                                # on the floor, not under it


def test_the_lying_figure_is_centred_where_it_lies_in_the_code():
    script = (PROJECT / "scripts" / "humanoid.gd").read_text()
    assert "-h * 0.5" not in script
    assert "LYING_MIDDLE * h" in script and "const LYING_MIDDLE := 0.47" in script


def test_godot_is_found_or_the_figure_tests_say_why_they_skip():
    assert GODOT is None or Path(GODOT).name


def _checks(*args, render: bool = False) -> dict:
    command = [GODOT, "--path", str(PROJECT), "--script", str(CHECKS), "--", *map(str, args)]
    if render:
        command = ["xvfb-run", "-a", "-s", "-screen 0 1280x720x24", GODOT, "--path", str(PROJECT),
                   "--rendering-driver", "opengl3", "--script", str(CHECKS), "--", *map(str, args)]
    else:
        command.insert(1, "--headless")
    done = subprocess.run(command, capture_output=True, text=True, timeout=600)
    said = done.stdout + done.stderr
    assert "SCRIPT ERROR" not in said, said[-4000:]
    line = next((x for x in done.stdout.splitlines() if x.startswith("CHECKS ")), None)
    assert line is not None, said[-4000:]
    return json.loads(line[len("CHECKS "):])


def _near(a, b, within: float) -> bool:
    return all(abs(x - y) <= within for x, y in zip(a[:2], b[:2]))


@needs_godot
def test_a_lying_bodys_eyes_and_face_are_at_its_head_on_the_pillow():
    """The world kept a lying body's eyes at the bed's middle, ~0.8 m from where its head is
    drawn: what it saw, and where its face was in another's view, came from there. Now its
    eyes (``eye_point``) are at the drawn head, for a person and a being alike, and a face turned
    up is seen by someone above it, at the head."""
    found = _checks("eyes")
    assert _near(found["marit_eyes"], found["marit_head"], 0.12), found
    assert _near(found["kit_eyes"], found["kit_head"], 0.12), found
    assert abs(found["marit_eyes"][0] - found["marit_at"][0]) > 0.6          # not the bed's middle
    face = found["face"]
    assert face and 0.35 < (face[0] + face[2]) / 2 < 0.65 and 0.35 < (face[1] + face[3]) / 2 < 0.65, face
    # Lying, it looks from its head back along its body, toward its feet.
    turned = (found["kit_eye_yaw"] - found["kit_heading"]) % (2 * 3.141592653589793)
    assert abs(turned - 3.141592653589793) < 1e-3


@needs_godot
@pytest.mark.skipif(shutil.which("xvfb-run") is None, reason="needs xvfb-run")
def test_a_lying_beings_own_camera_is_at_its_head(tmp_path):
    found = _checks("eye_camera", tmp_path / "view.png", render=True)
    assert _near(found["camera"], found["head"], 0.12), found
    assert abs(found["camera"][0] - found["at"][0]) > 0.5                     # not the sofa's middle
    looks, heading = found["looks"], found["heading"]
    assert looks[0] * math.cos(heading) + looks[1] * math.sin(heading) < -0.9    # toward its feet
    assert found["saved"] and (tmp_path / "view.png").stat().st_size > 1000
