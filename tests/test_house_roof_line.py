"""Where the roof meets the wall: no light line, no step (``docs/house-summer.png``).

The gable ends stood on their end walls' centre line, half a wall behind the outer face, exactly
where the rooms' ceilings end: the ceilings' light edge showed through the gable as a thin light
line over the wall, and the wall's top as a step. Each gable now stands on its end wall's outer
face, from one long wall's outer face to the other's, its base a little down over the wall's
top and under the roof's slopes (``builder.gd _roof``).
"""

from __future__ import annotations

import json
import math

import pytest

from test_realistic_fixes import ROOT, _pieces, godot_checks
from test_realistic_world import needs_godot


@needs_godot
def test_the_gables_stand_on_the_end_walls_outer_faces_over_the_walls_top():
    house = json.loads((ROOT / "world" / "realistic" / "data" / "house.json").read_text())
    roof = house["scenery"]["roof"]
    x0, y0, x1, y1 = roof["footprint"]
    out = godot_checks("roof")
    wall, half = float(out["wall_height"]), float(out["wall_thickness"]) / 2
    ridge = float(roof["ridge_height"])
    gables = sorted(_pieces(out, "roof_gable"), key=lambda p: p["box"][1])
    assert len(gables) == 2
    for gable, face in zip(gables, (y0 - half, y1 + half)):              # the ridge runs along y here
        gx0, gy0, gz0, gx1, gy1, gz1 = gable["box"]
        assert gy0 == pytest.approx(face, abs=1e-4) and gy1 == pytest.approx(face, abs=1e-4)
        assert gx0 == pytest.approx(x0 - half, abs=1e-4) and gx1 == pytest.approx(x1 + half, abs=1e-4)
        assert gz0 < wall - 0.01 and gz1 == pytest.approx(ridge, abs=1e-4)
    # Its sloping edges stay under the slopes' underside, where they reach the long walls' faces.
    angle = math.atan2(ridge - wall, (x1 - x0) / 2)
    underside = wall + 0.06 - 0.06 / math.cos(angle) - math.tan(angle) * half
    assert gables[0]["box"][2] < underside
