"""Fixes found while explaining scripts/ and world/realistic/: each test fails without its fix.

* a scanned wall turned round keeps its gaps whole (``import_home.Wall.order``): the door's
  scanned element and the rooms on its two sides, swapped, so ``_house`` can read them.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]


def test_a_wall_turned_round_keeps_its_doors_scanned_element_and_swaps_its_rooms():
    from world.realistic.import_home import Wall

    scanned = SimpleNamespace(open=True)
    wall = Wall((5.0, 0.0), (0.0, 0.0))                    # east to west: the wrong way round
    wall.gaps = [[1.0, 2.0, "door", "kitchen_door", scanned, ("kitchen", "hall")],
                 [3.5, 4.5, "window", "", scanned]]        # placed, not yet styled
    wall.order()
    assert (wall.a, wall.b) == ((0.0, 0.0), (5.0, 0.0))
    door, window = wall.gaps
    assert door == [3.0, 4.0, "door", "kitchen_door", scanned, ("hall", "kitchen")]
    assert window == [0.5, 1.5, "window", "", scanned]
    # The hall lies north of the wall: on its right going west, on its left going east.
    left, right = door[5]
    assert left == "hall" and right == "kitchen"


def test_a_wall_in_order_is_left_as_it_is():
    from world.realistic.import_home import Wall

    wall = Wall((0.0, 0.0), (0.0, 4.0))                    # south to north: in order
    gap = [1.0, 2.0, "arch", "hall_opening", None, ("hall", "")]
    wall.gaps = [list(gap)]
    wall.order()
    assert wall.gaps == [gap]

