"""A lying body's eyes are at its head, in the reference world as in the realistic one.

Lying or fallen, a body lies along its heading with its middle where it lies, head first; its
eyes were kept at its middle, ~0.8 m from its head. Now they are at its head (``eye_point``,
``LYING_HEAD`` of its height along its heading), it looks from there back along its body
(``eye_yaw``), what it sees and its own view are from there, and a face turned up is seen,
at the head, by someone above it.
"""

from __future__ import annotations

import math

from world import World
from world.world import LYING_HEAD, face_box


def test_a_lying_body_sees_from_its_head_back_along_its_body():
    world = World(seed=1, start="10:00", people=False, eyes=True, view_size=64)
    world.join("Kit")
    world.lay_in_bed("Kit", asleep=False)
    kit = world.agent("Kit")
    hx, hy, hz = kit.eye_point
    assert math.hypot(hx - kit.x, hy - kit.y) == LYING_HEAD * kit.height             # at its head
    assert (hx - kit.x) * math.cos(kit.heading) + (hy - kit.y) * math.sin(kit.heading) > 0
    assert abs(math.cos(kit.eye_yaw - kit.heading) + 1.0) < 1e-9                       # toward its feet
    bed = world.furniture["bed"]
    x0, y0, x1, y1 = bed.boxes[0][:4]
    assert x0 <= hx <= x1 and y0 <= hy <= y1                                          # on the bed
    standing = world.agent("Kit")
    world.place_agent("Kit", 2.0, 2.0, 0.0)
    assert standing.eye_point[:2] == (standing.x, standing.y) and standing.eye_yaw == standing.heading


def test_lying_it_sees_and_is_shown_who_stands_at_its_feet():
    world = World(seed=1, start="12:00", eyes=True, view_size=48)
    for person in world.people.values():
        person.do([])
    world.join("Kit")
    world.lay_in_bed("Kit", asleep=False)
    kit, marit = world.agent("Kit"), world.agent("Marit")
    feet = (kit.x - 1.6 * math.cos(kit.heading), kit.y - 1.6 * math.sin(kit.heading))
    world.place_agent("Marit", *feet, kit.heading)
    marit.present = True
    seen = [s for s in world.perceive(kit) if s.name == "Marit" or s.id == marit.id]
    assert seen and abs(seen[0].bearing) < 0.35                    # ahead of its eyes, at its feet
    with_her = world.observe("Kit").view
    marit.present = False
    without_her = world.observe("Kit").view
    assert with_her != without_her                                  # and its own view shows her


def test_a_face_turned_up_is_seen_at_the_head_from_above():
    world = World(seed=1, start="10:00")
    marit = world.agent("Marit")
    world.lay_in_bed("Marit", asleep=False)
    hx, hy, hz = marit.eye_point
    eye = (hx - 1.2, hy, 1.6)                       # standing beside the bed, looking at her head
    yaw = math.atan2(hy - eye[1], hx - eye[0])
    pitch = math.atan2(hz - eye[2], math.hypot(hx - eye[0], hy - eye[1]))
    box = face_box(marit, 0.0, eye, yaw, pitch, math.radians(90))
    assert box and abs((box[0] + box[2]) / 2 - 0.5) < 0.02 and abs((box[1] + box[3]) / 2 - 0.5) < 0.05
    assert face_box(marit, 0.0, (hx - 1.2, hy, hz), yaw, 0.0, math.radians(90)) == []   # from its own level
