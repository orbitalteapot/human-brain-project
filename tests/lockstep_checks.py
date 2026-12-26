"""What lockstep promises a being, checked the same way in both worlds: the reference
server (tests/test_world_server.py) and the Godot world (tests/test_realistic_world.py)."""

from __future__ import annotations

import threading
import time

from world.api import Action


def lockstep_patience_checks(silent, busy, patience: float) -> None:
    """Ada joins and never acts; Kit acts. Lockstep waits for her ``patience`` seconds, then
    goes on without her; once she acts again it waits for her again. Both worlds."""
    start = busy.join("Kit").tick
    silent.join("Ada")
    began = time.monotonic()
    obs = busy.act("Kit", Action())
    assert obs.tick == start + 1 and patience * 0.9 <= time.monotonic() - began < patience + 10
    began = time.monotonic()
    for _ in range(5):
        obs = busy.act("Kit", Action())                         # not waited for again
    assert obs.tick == start + 6 and time.monotonic() - began < 5 * patience
    done = {}
    ada = threading.Thread(target=lambda: done.__setitem__("Ada", silent.act("Ada", Action())))
    ada.start()
    time.sleep(0.3 * patience)                                  # she acts first, then Kit, within the patience
    kit = busy.act("Kit", Action())
    ada.join(30)
    assert done["Ada"].tick == kit.tick == start + 7             # one tick, both in it: she is counted again
