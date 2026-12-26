"""The realistic world (Godot, ``world/realistic``) as rooms to be measured in.

The embodied measures (``brain/eval/embodied.py``) run in rooms that can do what a test
needs: mark a body while it sleeps, cover a mirror. The realistic world does that with
its own ``mirror_mark`` scenario (``scripts/scenarios.gd``, the reference world's set-up
played live): a red spot — visible, or a sham felt but never seen — is put on the being's
forehead while it sleeps; in the morning it stands in the hall with its back to the
mirror, the mirror present or covered, reflections hidden (no flag, no name, an opaque
id). The scenario counts, from the world's own log, what it looked at and touched.

``MirrorRooms`` makes those rooms out of the being that lives there: **its own body, on
its own connection** — a lockstep world steps only when every connected being has acted,
so the measured body has to be the one that is connected. Each room restarts the scenario
(the house reset, the mark on, the being in the hall), and what the scenario counted in
the room before is kept (``measures``).

Nothing here changes the world's rules: every set-up is one of its admin messages, and
every observation passes through unchanged.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from world.api import Action

#: The embodied battery's conditions, as the scenario's options.
CONDITIONS = {"mirror": ("present", "visible"), "covered": ("covered", "visible"),
              "invisible": ("present", "sham")}


class MirrorRooms:
    """``rooms(seed, condition) -> (world, being)`` for ``mark_test(rooms=...)``, in a
    realistic world reached through ``world.realistic_client.RealisticWorld``."""

    label = "realistic world"

    def __init__(self, world, being, minutes: float = 10.0, wake_ticks: int = 3):
        self.world, self.being = world, being
        self.minutes, self.wake_ticks = minutes, wake_ticks
        self.measures: List[Dict[str, object]] = []
        self._current: Optional[str] = None

    def _keep(self) -> None:
        """What the scenario counted in the room that just ended."""
        if self._current is None:
            return
        result = self.world.scenario_result()
        counted = result.get("measures") or result.get("so_far") or {}
        self.measures.append({"condition": self._current, **{k: float(v) for k, v in counted.items()}})
        self._current = None

    def __call__(self, seed: int, condition: str) -> Tuple[object, object]:
        self._keep()
        mirror, mark = CONDITIONS[condition]
        self.world.scenario("mirror_mark", being=self.being.name, mirror=mirror, mark=mark,
                            minutes=self.minutes, start="hall")
        self.being.perceiver.reset()
        self.being.last_action, self.being.last_kind = Action(), "none"
        observation = self.world.act(self.being.name, Action())
        for _ in range(self.wake_ticks):               # it wakes by itself: rested, morning
            if not observation.body.asleep:
                break
            observation = self.world.act(self.being.name, Action(verb="wake"))
        # It wakes looking straight ahead, as a body that has just got up does (the
        # reference world's scenario builds a fresh body; this one has lived).
        yaw, pitch = (tuple(observation.body.gaze) + (0.0, 0.0))[:2]
        if abs(yaw) > 1e-3 or abs(pitch) > 1e-3:
            observation = self.world.act(self.being.name, Action(look=(-yaw, -pitch)))
        self.being.observation = observation
        self._current = condition
        return self.world, self.being

    def finish(self) -> List[Dict[str, object]]:
        """Keep what the last room counted, and return every room's counts."""
        self._keep()
        return self.measures

    def summary(self) -> Dict[str, Dict[str, float]]:
        """Per condition, the scenario's counts averaged over its rooms."""
        out: Dict[str, Dict[str, float]] = {}
        for condition in CONDITIONS:
            rows = [m for m in self.measures if m["condition"] == condition]
            keys = sorted({k for r in rows for k in r if k != "condition"})
            out[condition] = {k: sum(float(r.get(k, 0.0)) for r in rows) / max(len(rows), 1)
                              for k in keys}
            out[condition]["rooms"] = float(len(rows))
        return out


def describe(summary: Dict[str, Dict[str, float]]) -> List[str]:
    """Lines for a report: per condition with rooms, what the scenario counted, averaged."""
    lines = []
    for condition, counted in summary.items():
        if not counted.get("rooms"):
            continue
        lines.append(f"  {condition:9s} rooms {int(counted['rooms'])}: saw itself "
                     f"{counted.get('saw_self', 0):.1f} ticks, saw the mark "
                     f"{counted.get('saw_mark', 0):.1f}, touched itself "
                     f"{counted.get('self_touches', 0):.1f} (the mark "
                     f"{counted.get('mark_touches', 0):.1f}), the mirror "
                     f"{counted.get('mirror_touches', 0):.1f}")
    return lines
