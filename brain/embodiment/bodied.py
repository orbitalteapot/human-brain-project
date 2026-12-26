"""A world as a given body lives in it: ``BodiedWorld``.

A world moves the body it was built for. The reference world (``world.World``) and the
fake room move a human adult; a world built with ``--body NAME`` (``world/bodies.py``,
when it is installed) moves that body itself. ``BodiedWorld`` lets the brain live in a
body its world does not move natively, by standing between the two on the contract
(``world/api.py``) and changing nothing else:

* **speed** — a command is scaled by the ratio of this body's speeds to the native
  body's (forward, backwards, sideways, turning): ``forward = 1`` walks 0.6 m/s in an
  Optimus-like body where the world would walk 1.4;
* **gaze** — a look that would take the gaze past this body's limits stops at them;
* **reach** — a verb aimed at something within the native body's reach but beyond this
  body's is refused, with the world's own words ("it is too far to reach");
* **eye height** — set on the world's body where the world exposes it.

* **depth** — a body with a depth sense asks its world for depth beside the view, where
  the world can give it (``set_depth``, or a ``depth`` switch like the fake room's).

What it does **not** do, and leaves to the world's own body file: how long a skill takes
and how often it fails, the battery's drain, the sensors' noise. Those are the worlds'
(``world/skills.py``, ``world/sensing.py``, ``world/realistic/scripts/skills.gd`` read the
body file itself): a world that already moves this body (its ``body_spec`` names it:
``World(body=...)``, the realistic world joined with ``body``, a robot bridge with its
body file) is passed through unscaled, and ``Life(body=...)`` does not wrap it at all.
The scaling here is for a world that cannot move the body (the fake room, a reference
world built without it): the same figures (``bodies.load`` reads ``world.bodies``), but
only speeds, gaze, reach and eye height — skills there stay instant and certain.

It also keeps, for the embodied measures only, **who caused each change**
(``truth[agent][id] = self | other | both | none``) in a world that does not keep it
itself (the reference world): its own doing if its body moved, turned or looked, or the
thing is in its hand; someone else's if another body moved it or is that body walking;
reflections (the reference world's opaque mirror ids) as what they reflect. And it can
move a **companion** — a second body in the same world that wanders, picks things up
and puts them down — so changes it did not cause happen in front of it. Neither is ever
part of an observation.
"""

from __future__ import annotations

import math
import random
from typing import Dict, Optional, Tuple

from world.api import Action, Observation, WorldClient
from world.geometry import wrap as _wrap

from . import bodies

#: Verbs that need the target within reach.
REACHING = ("grab", "eat", "drink", "open", "close", "touch", "put")


def native_body(world) -> bodies.BodyDescriptor:
    """The body ``world`` moves by itself: the one its body file names (``body_spec``, or a
    client's ``body`` name), else a human's."""
    spec = getattr(world, "body_spec", None)
    if spec is None and isinstance(getattr(world, "body", None), str):
        spec = world.body
    if spec is None:
        return bodies.HUMAN
    try:
        return bodies.load(spec)
    except ValueError:
        return bodies.HUMAN


class BodiedWorld(WorldClient):
    """``world`` as ``body`` lives in it (see the module's docstring)."""

    def __init__(self, world: WorldClient, body=None, native=None,
                 companion: Optional[str] = None, seed: int = 0,
                 home: Optional[Tuple[float, float, float, float]] = None):
        self.world = world
        self.body = bodies.load(body)
        self.native = bodies.load(native) if native is not None else native_body(world)
        self.gains = self.body.gains(self.native)
        self.companion = companion
        #: Where the companion keeps to: ``(x0, y0, x1, y1)``.
        self.home = home
        self.rng = random.Random(seed)
        self._truth: Dict[str, Dict[str, str]] = {}
        self._gaze: Dict[str, Tuple[float, float]] = {}
        self._aliases: Optional[Dict[str, str]] = None

    # ------------------------------------------------------------- what it is
    @property
    def body_descriptor(self) -> bodies.BodyDescriptor:
        """The body it lives in here."""
        return self.body

    @property
    def truth(self) -> Dict[str, Dict[str, str]]:
        """Who caused each change, per being: the world's own record when it keeps one, else the
        one kept here."""
        own = getattr(self.world, "truth", None)
        return own if isinstance(own, dict) and own else self._truth

    def __getattr__(self, name):
        # Everything else (set_body, mark, set_mirror, things, agent, place_agent ...) is
        # the world's own.
        if name == "world":
            raise AttributeError(name)
        return getattr(self.world, name)

    # ------------------------------------------------------------ the contract
    def join(self, name: str, kind: str = "being") -> Observation:
        """Join as ``name``: a body with a depth sense asks the world for depth, its eyes go to
        this body's height, and the gaze is remembered for the gaze limits."""
        if kind == "being" and "depth" in self.body.senses and not callable(getattr(self.world, "set_depth", None)) \
                and isinstance(getattr(self.world, "depth", None), bool):
            self.world.depth = True                    # a depth sense (the fake room's switch)
        observation = self.world.join(name, kind)
        if kind == "being" and "depth" in self.body.senses and callable(getattr(self.world, "set_depth", None)):
            self.world.set_depth(name, True)           # a depth sense (the reference world)
        self._fit(name)
        observation = self.world.observe(name)
        self._gaze[name] = tuple(observation.body.gaze)[:2]
        return observation

    def leave(self, name: str) -> None:
        """Leave the world."""
        self.world.leave(name)

    def observe(self, name: str) -> Observation:
        """What ``name`` perceives now, without acting (its gaze remembered)."""
        observation = self.world.observe(name)
        self._gaze[name] = (tuple(observation.body.gaze) + (0.0, 0.0))[:2]
        return observation

    def act(self, name: str, action: Action) -> Observation:
        """One tick in this body: the action scaled and limited (``command``), the companion moved
        with it when there is one, who caused each change labelled when the world does not do so
        itself, and a refused verb reported as the world says it."""
        action, refused = self.command(name, action)
        labelling = not (isinstance(getattr(self.world, "truth", None), dict))
        before = self._state(name) if labelling else None
        if self.companion is not None and hasattr(self.world, "act_many"):
            observation = self.world.act_many({name: action,
                                               self.companion: self._wander()})[name]
        else:
            observation = self.world.act(name, action)
        if labelling and before is not None:
            self._label(name, before, self._state(name))
        if refused:
            observation.events = list(observation.events) + ["it is too far to reach"]
        self._gaze[name] = (tuple(observation.body.gaze) + (0.0, 0.0))[:2]
        return observation

    # -------------------------------------------------------------- the body
    def _fit(self, name: str) -> None:
        """Eye height where the world exposes its body (the reference world's agents)."""
        agent = self._agent(name)
        if agent is not None and hasattr(agent, "height"):
            # The reference world puts the eyes 0.1 m below the top of the head.
            agent.height = self.body.figure("eye_height") + 0.1

    def _agent(self, name: str):
        finder = getattr(self.world, "agent", None)
        if callable(finder):
            try:
                return finder(name)
            except KeyError:
                return None
        return None

    def command(self, name: str, action: Action) -> Tuple[Action, bool]:
        """What the world is asked to do for ``action`` in this body, and whether a verb
        was refused for reach."""
        g = self.gains
        forward = float(action.forward)
        forward *= g["forward"] if forward >= 0 else g["back"]
        look = (tuple(action.look) + (0.0, 0.0))[:2]
        yaw, pitch = self._gaze.get(name, (0.0, 0.0))
        limit_yaw, limit_pitch = (self.body.figure("gaze_yaw_limit"),
                                  self.body.figure("gaze_pitch_limit"))
        new_yaw = max(min(yaw + float(look[0]), limit_yaw), -limit_yaw)
        new_pitch = max(min(pitch + float(look[1]), limit_pitch), -limit_pitch)
        verb, target, refused = action.verb, action.target, False
        if verb in REACHING and target and self._beyond_reach(name, target):
            verb, target, refused = "none", None, True
        moved = Action(forward=forward, strafe=float(action.strafe) * g["strafe"],
                       turn=float(action.turn) * g["turn"],
                       look=(new_yaw - yaw, new_pitch - pitch), verb=verb, target=target,
                       say=action.say)
        return moved, refused

    def _beyond_reach(self, name: str, target: str) -> bool:
        """Whether ``target`` is beyond this body's reach though the world's own body could reach
        it. Measured the way the world measures it when it can say (the reference world), else
        floor distance to the thing; false when the body reaches as far as the world's, for itself
        and for what it holds."""
        reach = self.body.figure("reach")
        if reach >= self.native.figure("reach") or target in ("self", name):
            return False
        resolve, measure = getattr(self.world, "resolve", None), getattr(self.world, "reach", None)
        agent = self._agent(name)
        if callable(resolve) and callable(measure) and agent is not None:
            kind, obj = resolve(agent, target)
            if kind is None or kind == "self":
                return False
            if kind == "thing" and getattr(obj, "held_by", None) == agent.id:
                return False
            distance, _ = measure(agent, kind, obj)
            return distance > reach
        things = getattr(self.world, "things", None)
        bodies_of = getattr(self.world, "body_of", None)
        if isinstance(things, dict) and target in things and callable(bodies_of):
            me, thing = bodies_of(name), things[target]
            return math.hypot(thing.x - me.x, thing.z - me.z) > reach
        return False

    # ------------------------------------------------------------ a companion
    def _wander(self) -> Action:
        """The companion's next move: back and forth along ``home``'s long side (pausing
        now and then), picking things up and putting them down — a body moving things
        the being did not move."""
        agent = self._agent(self.companion)
        if agent is None:
            return Action()
        rng = self.rng
        if agent.holding and rng.random() < 0.08:
            return Action(verb="put" if rng.random() < 0.5 else "drop")
        if not agent.holding and rng.random() < 0.08:
            return Action(verb="grab")
        if rng.random() < 0.2:
            return Action()
        x0, y0, x1, y1 = self.home or (agent.x - 1.0, agent.y - 1.0, agent.x + 1.0, agent.y + 1.0)
        ends = ((x0, 0.5 * (y0 + y1)), (x1, 0.5 * (y0 + y1))) if x1 - x0 >= y1 - y0 else \
            ((0.5 * (x0 + x1), y0), (0.5 * (x0 + x1), y1))
        leg = getattr(self, "_leg", 0)
        tx, ty = ends[leg]
        if math.hypot(tx - agent.x, ty - agent.y) < 0.35:
            leg = 1 - leg
            self._leg = leg
            tx, ty = ends[leg]
        towards = _wrap(math.atan2(ty - agent.y, tx - agent.x) - agent.heading)
        return Action(forward=0.6 if abs(towards) < 0.6 else 0.0,
                      turn=max(min(towards / 0.4, 1.0), -1.0))

    # ------------------------------------------------------------ ground truth
    def _state(self, name: str):
        """Poses and things, for labelling — the reference world's own records."""
        agents = getattr(self.world, "agents", None)
        things = getattr(self.world, "things", None)
        position = getattr(self.world, "thing_position", None)
        me = self._agent(name)
        if not isinstance(agents, dict) or not isinstance(things, dict) or me is None \
                or not callable(position):
            return None
        poses = {a.id: (round(a.x, 4), round(a.y, 4), round(a.heading, 4),
                        round(getattr(a, "gaze_yaw", 0.0), 4), round(getattr(a, "gaze_pitch", 0.0), 4),
                        a.posture, a.holding, getattr(a, "gesture", ""))
                 for a in agents.values()}
        items = {t.id: (tuple(round(v, 4) for v in position(t)), t.held_by,
                        getattr(t, "open", None), getattr(t, "lit", None))
                 for t in things.values()}
        return me.id, poses, items

    def _alias_map(self) -> Dict[str, str]:
        """Mirror ids (the reference world's opaque aliases) to what they reflect."""
        if self._aliases is None:
            self._aliases = {}
            alias = getattr(self.world, "_alias", None)
            mirrors = getattr(self.world, "mirrors", None)
            if callable(alias) and isinstance(mirrors, dict) \
                    and not getattr(self.world, "reveal_reflections", True):
                ids = [ident for group in ("things", "agents", "furniture", "doors")
                       for ident in (getattr(self.world, group, None) or {})]
                for mirror in mirrors:
                    for ident in ids:
                        self._aliases[alias(mirror, ident)] = ident
        return self._aliases

    def _label(self, name: str, before, after) -> None:
        """Record who caused each change between ``before`` and ``after`` (``_state``): it caused
        a change when its own body moved, turned or looked, or when the thing was in its hand;
        someone else did when another body holds it or walked; both when both. Furniture, doors
        and mirrors move in view only when it does, and a mirror's id is labelled as what it
        reflects."""
        me, poses0, items0 = before
        _, poses1, items1 = after
        mine0, mine1 = poses0.get(me), poses1.get(me)
        # A pose's first six: where it stands, its heading, its gaze and its posture (not
        # what it holds or a gesture, which move nothing it sees).
        moved_self = mine0 is not None and mine1 is not None and mine0[:6] != mine1[:6]
        labels: Dict[str, str] = {me: "self" if moved_self else "none"}
        for ident, now in items1.items():
            was = items0.get(ident)
            changed = was is not None and was != now
            holders = {h for h in ((was or (None, None))[1], now[1]) if h}
            by_other = changed and any(h != me for h in holders)
            by_self = moved_self or me in holders or (changed and not by_other)
            labels[ident] = ("both" if by_self and by_other else "other" if by_other
                             else "self" if by_self else "none")
        for ident, now in poses1.items():
            if ident == me:
                continue
            was = poses0.get(ident)
            walked = was is not None and was[:6] != now[:6]
            labels[ident] = ("both" if walked and moved_self else "other" if walked
                             else "self" if moved_self else "none")
        for group in ("furniture", "doors", "mirrors"):       # the house: only it moves them in view
            for ident in getattr(self.world, group, None) or {}:
                labels.setdefault(ident, "self" if moved_self else "none")
        for alias, ident in self._alias_map().items():
            if ident in labels:
                labels[alias] = labels[ident]
        self._truth[name] = labels
