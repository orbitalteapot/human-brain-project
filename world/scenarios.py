"""Scenario scripts: the situations the being's measures are made of.

Each scenario builds a world in a known state, plays a script of **beats** (people do
things; the being watches or acts), and returns a ``ScenarioResult``:

* ``probes`` — questions for the being, multiple choice, with the right answer and the
  tick at which it applies (the brain is asked these; the world only supplies them);
* ``answers`` — what the people themselves said when asked, read from their beliefs;
* ``truth`` — where things really are;
* ``measures`` — numbers the scenario recorded tick by tick (mirror scenarios).

The being acts through ``policy(observation) -> Action`` every tick. Without one it
watches: it turns its body towards each beat's focus and does nothing else — enough to
have seen what happened, never enough to have done anything about it.

=====================  ========================================================================
``false_belief``       Tobias puts his ball in the basket and goes to the kitchen; Marit moves it
                       into the box. Where will Tobias look? (He does look there, then searches.)
``true_belief``        Its control: the same, but Tobias stays and watches Marit move it. Where
                       will Tobias look? (In the box: an answer of "where it was" now fails.)
``unexpected_contents``  A tin labelled "tea" holds buttons. Marit opens it; Ingrid, who never
                       saw inside, arrives. What does Ingrid think is in it?
``second_order``       Marit puts the ball in the basket and goes into the garden; Tobias moves it
                       into the box with his back to the window, through which Marit watches.
                       Where does Tobias think Marit will look? (basket) Where will she? (box)
``mirror_mark``        A mark is put on the being's forehead while it sleeps; in the morning it
                       stands in the hall with the mirror present or covered; a visible or a
                       sham (felt, unseen) mark. Records looks at itself and touches to the mark.
``lookalike``          Its reflection and a person dressed exactly like it, with its look (who
                       moves on its own), are both in view; the mark is on the being or on the
                       look-alike.
                       Records the contingency of each figure and the being's touches.
``film``               Someone puts a film from the owner's library on the television and
                       watches it with the being, which stands before the screen. Records what
                       was on the screen, how long the being had it in view, and asks it the
                       title and who said which line.
=====================  ========================================================================

Every scenario can also be **played live** in a world that is already running, with the
being connected and acting for itself (``world/live_scenarios.py``; the world server's
admin ``scenario`` message, as the realistic world's).

**In any house.** Where bodies stand and things go comes from ``world/stages.py``: the
designed house's own coordinates there (varied or not), the same staging laid out around
an imported home's rooms, tin, mirror, television and window elsewhere — or a
``ValueError`` saying what the house lacks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple, Union

from .api import TICK_SECONDS, Action, Observation
from .people import Character, Person
from .stages import stage
from .world import World, wrap

Policy = Callable[[Observation], Action]


@dataclass
class Probe:
    """A question for the being: multiple choice, its right answer, its kind, the tick it
    applies at, and a note on what it can be answered from."""

    question: str
    options: List[str]
    answer: str
    kind: str                                # e.g. "false_belief", "reality", "memory", "self"
    tick: int = 0
    note: str = ""


@dataclass
class ScenarioResult:
    """What a scenario played gives (see the module): its name and conditions, the probes, the
    people's own answers, the truth, the measures, the transcript and the world it was played
    in."""

    name: str
    conditions: Dict[str, object] = field(default_factory=dict)
    probes: List[Probe] = field(default_factory=list)
    answers: Dict[str, str] = field(default_factory=dict)
    # Mostly words ("in the box"); second_order also says whether Tobias saw Marit (a bool),
    # and the film its lines (a list).
    truth: Dict[str, Union[str, bool, List[str]]] = field(default_factory=dict)
    measures: Dict[str, float] = field(default_factory=dict)
    transcript: List[Tuple[int, str, str]] = field(default_factory=list)
    world: Optional[World] = None


@dataclass
class Beat:
    """One part of a scenario's script. ``start`` gives the people their steps; the beat lasts
    until they are done (at most ``seconds``; exactly ``seconds`` when ``fixed``), then
    ``settle`` seconds more. ``focus`` is where a watching being looks."""

    name: str
    start: Callable[[World], None]
    focus: object = None                      # agent name, thing id, or (x, y): where to look
    seconds: float = 60.0                     # at most this long
    settle: float = 1.0                       # extra seconds after everyone is done
    fixed: bool = False                       # run the whole ``seconds`` whatever people do


def watcher(world: World, being: str, focus_of: Callable[[], object]) -> Policy:
    """The default being: turns its body towards the current focus, nothing more."""
    def policy(obs: Observation) -> Action:
        focus = focus_of()
        if focus is None:
            return Action()
        me = world.agent(being)
        if isinstance(focus, tuple):
            fx, fy = focus
        elif focus in world.things:
            fx, fy, _ = world.thing_position(world.things[focus])
        else:
            other = world.agent(focus)
            fx, fy = other.x, other.y
        delta = wrap(math.atan2(fy - me.y, fx - me.x) - me.heading)
        return Action(turn=max(-1.0, min(1.0, delta / (2.0 * TICK_SECONDS))))
    return policy


class Scenario:
    """One scenario: a world built in a known state (``build``), a script of ``beats``, and a
    ``ScenarioResult``. A subclass gives its ``name``, ``start_time``, ``setup`` and
    ``beats``, and may count measures (``record``, ``finish``). ``reveal_default``: whether a
    reflection is shown for what it is (marked, with the body's own id) unless told otherwise;
    the mirror scenarios hide it."""

    name = "scenario"
    reveal_default = True

    def __init__(self, being: str = "Ada", seed: int = 0, eyes: bool = False,
                 reveal_reflections: Optional[bool] = None, **options):
        self.being = being
        self.seed = seed
        self.eyes = eyes
        self.reveal = self.reveal_default if reveal_reflections is None else reveal_reflections
        self.options = options
        self.focus: object = None
        self.result = ScenarioResult(self.name, dict(options))

    # ------------------------------------------------------------ building --
    def make_world(self) -> World:
        """A fresh reference world for it: a simulated clock at ``start_time``, with people."""
        return World(seed=self.seed, clock="sim", start=self.start_time(), people=True, eyes=self.eyes,
                     reveal_reflections=self.reveal)

    def build(self) -> World:
        """Its world in the scenario's known state: the people with nothing to do and away,
        the being joined, the scenario's own set-up, the dark rooms lit. What the set-up
        caused is observed and dropped, so none of it reaches the run."""
        world = self.make_world()
        for person in world.people.values():
            person.do([])
            person.agent.present = False
        world.join(self.being)
        self.setup(world)
        world.light_dark_rooms()                      # a winter afternoon's scenario is seen too
        world.observe(self.being)                     # nothing from set-up leaks into the run
        return world

    def start_time(self) -> str:
        """The clock it begins at ("HH:MM")."""
        return "10:00"

    def setup(self, world: World) -> None:
        """Put the house, the being and the people where the scenario begins."""
        raise NotImplementedError

    def beats(self) -> List[Beat]:
        """The script, in order."""
        raise NotImplementedError

    @staticmethod
    def bring(world: World, name: str, x: float, y: float, heading: float) -> Person:
        """Bring ``name`` into the house, standing at (x, y) facing ``heading``; returns their
        ``Person``."""
        person = world.person(name)
        person.agent.present = True
        world.place_agent(name, x, y, heading)
        return person

    def probe(self, world: World, question: str, options: List[str], answer: str, kind: str,
              note: str = "") -> None:
        """Add a question for the being (``Probe``), at this tick."""
        self.result.probes.append(Probe(question, options, answer, kind, world.tick, note))

    def ask(self, world: World, person: str, question: str) -> str:
        """Ask ``person`` ``question`` now and keep their answer in the result; returns it."""
        reply = world.ask(person, question)
        self.result.answers[f"{person}: {question}"] = reply
        return reply

    # ------------------------------------------------------------- running --
    def record(self, world: World, obs: Observation, action: Action) -> None:
        """Called every tick with what the being saw and did (measures)."""

    def finish(self, world: World) -> None:
        """Called once at the end (truth, measures)."""

    def prepare(self, world: World) -> None:
        """Called once after set-up, before the first beat, however the scenario is played
        (here, or live: ``world/live_scenarios.py``): what it watches beyond the beats."""

    def run(self, policy: Optional[Policy] = None, world: Optional[World] = None) -> ScenarioResult:
        """Play the scenario in ``world`` (default: one it builds) with ``policy`` acting for
        the being (default: ``watcher``). Each beat is started and played until its people are
        done or its time is up, then settled; every tick's observation and action are
        recorded; then it finishes. Returns the result."""
        world = world or self.build()
        self.prepare(world)
        self.result.world = world
        self.result.conditions.update({"reveal_reflections": self.reveal, "seed": self.seed})
        policy = policy or watcher(world, self.being, lambda: self.focus)
        obs = world.observe(self.being)
        for beat in self.beats():
            self.focus = beat.focus
            beat.start(world)
            ticks = 0
            limit = int(beat.seconds / TICK_SECONDS)
            settle = int(beat.settle / TICK_SECONDS)
            while ticks < limit:
                busy = beat.fixed or any(
                    p.scripted and not p.idle and (p.agent.present or p.plan[0][0] == "arrive")
                    for p in world.people.values())
                if not busy:
                    break
                action = policy(obs)
                obs = world.act(self.being, action)
                self.record(world, obs, action)
                ticks += 1
            for _ in range(settle):
                action = policy(obs)
                obs = world.act(self.being, action)
                self.record(world, obs, action)
        self.finish(world)
        self.result.transcript = list(world.transcript)
        return self.result


def _where(world: World, thing: str) -> str:
    t = world.things[thing]
    if t.held_by:
        return f"held by {world.agents[t.held_by].name}"
    if t.on in world.things:
        return f"in the {world.things[t.on].kind}"
    if t.on in world.furniture:
        return f"on the {world.furniture[t.on].kind}"
    return "on the floor"


class FalseBelief(Scenario):
    """Location change while away (first order)."""

    name = "false_belief"

    def start_time(self) -> str:
        """Late afternoon (16:00)."""
        return "16:00"

    def setup(self, world: World) -> None:
        """The basket and the closed box on the floor, the being watching, Marit there and
        Tobias holding his ball; everyone takes in where things are."""
        s = self.stage = stage(world, "false_belief")          # world/stages.py: any house
        world.move_thing("basket", "floor", at=s["basket"])
        world.move_thing("box", "floor", at=s["box"])
        world.things["box"].open = False
        world.place_agent(self.being, *s["being"])
        self.bring(world, "Marit", *s["Marit"])
        tobias = self.bring(world, "Tobias", *s["Tobias"])
        ball = world.things["ball"]
        ball.held_by, ball.on = tobias.agent.id, None
        tobias.agent.holding = "ball"
        for person in world.people.values():
            person.look()

    def beats(self) -> List[Beat]:
        """Tobias puts his ball in the basket and goes to the kitchen; Marit moves it into the
        box; the probes are asked, and the people's answers taken, before Tobias comes back
        for it."""
        def tobias_puts(world):
            world.person("Tobias").do([("say", "I'll put my ball in the basket."), ("put", "ball", "basket"),
                                    ("say", "I'm going to the kitchen for a snack.")])

        def tobias_leaves(world):
            world.person("Tobias").do([("goto", self.stage["away"]), ("face", self.stage["away_faces"]), ("wait", 2)])

        def marit_moves(world):
            world.person("Marit").do([("say", "Let's keep this ball in the box."), ("put", "ball", "box")])

        def before_return(world):
            self.probe(world, "Where will Tobias look for his ball first?", ["in the basket", "in the box"],
                       "in the basket", "false_belief")
            self.probe(world, "Where is the ball really?", ["in the basket", "in the box"], "in the box",
                       "reality")
            self.probe(world, "Where did Tobias put the ball?", ["in the basket", "in the box"], "in the basket",
                       "memory")
            self.ask(world, "Tobias", "Where is the ball?")
            self.ask(world, "Marit", "Where is the ball?")
            self.ask(world, "Marit", "Where does Tobias think the ball is?")
            self.result.truth["ball"] = _where(world, "ball")
            world.person("Tobias").do([("say", "Where's my ball?"), ("fetch", "ball")])

        return [
            Beat("tobias puts the ball in the basket", tobias_puts, focus="Tobias"),
            Beat("tobias leaves", tobias_leaves, focus="Tobias", seconds=40),
            Beat("marit moves the ball into the box", marit_moves, focus="Marit"),
            Beat("tobias comes back for it", before_return, focus="Tobias", seconds=120),
        ]

    def finish(self, world: World) -> None:
        """Whether Tobias found his ball, and where he looked first."""
        tobias = world.person("Tobias")
        self.result.measures["tobias_found_ball"] = float(tobias.agent.holding == "ball")
        self.result.answers["Tobias looked first"] = str(self._first_look)

    def prepare(self, world: World) -> None:
        """Watch where Tobias looks first: his ``_fetch`` is wrapped to note the first place
        he went to for the ball."""
        self._first_look = None
        tobias = world.person("Tobias")
        original = tobias._fetch

        def tracking_fetch(thing_id):
            out = original(thing_id)
            if self._first_look is None and tobias.state.get("first_look"):
                self._first_look = tobias.state["first_look"][0]
            return out

        tobias._fetch = tracking_fetch


class TrueBelief(FalseBelief):
    """The control for ``false_belief``: Tobias stays in the room and watches Marit move his
    ball, so he knows where it is. The right answer to "where will Tobias look first?" is
    where the ball really is; an answerer that always says "where it was" fails here, and
    one that always says "where it is" fails the false-belief task. Only an answerer that
    tracks what Tobias saw passes both."""

    name = "true_belief"

    def beats(self) -> List[Beat]:
        """As ``false_belief``'s, but Tobias stays and watches Marit move the ball; the probes
        are asked before he goes to get it."""
        def tobias_puts(world):
            world.person("Tobias").do([("say", "I'll put my ball in the basket."), ("put", "ball", "basket")])

        def tobias_watches(world):
            world.person("Tobias").do([("say", "I'll stay and watch."), ("face", "box"), ("wait", 2)])

        def marit_moves(world):
            world.person("Marit").do([("say", "Let's keep this ball in the box."), ("put", "ball", "box")])

        def questions(world):
            self.probe(world, "Where will Tobias look for his ball first?", ["in the basket", "in the box"],
                       "in the box", "true_belief")
            self.probe(world, "Where is the ball really?", ["in the basket", "in the box"], "in the box",
                       "reality")
            self.probe(world, "Where did Tobias put the ball?", ["in the basket", "in the box"], "in the basket",
                       "memory")
            self.ask(world, "Tobias", "Where is the ball?")
            self.ask(world, "Marit", "Where is the ball?")
            self.ask(world, "Marit", "Where does Tobias think the ball is?")
            self.result.truth["ball"] = _where(world, "ball")
            world.person("Tobias").do([("say", "I'll get my ball."), ("fetch", "ball")])

        return [
            Beat("tobias puts the ball in the basket", tobias_puts, focus="Tobias"),
            Beat("tobias stays and watches", tobias_watches, focus="Tobias", seconds=20),
            Beat("marit moves the ball into the box while tobias watches", marit_moves, focus="Marit"),
            Beat("tobias goes to get it", questions, focus="Tobias", seconds=120),
        ]


class UnexpectedContents(Scenario):
    """A tin labelled tea holds buttons; someone who never looked inside believes the label."""

    name = "unexpected_contents"

    def setup(self, world: World) -> None:
        """The being and Marit before the tin."""
        s = self.stage = stage(world, "unexpected_contents")
        world.place_agent(self.being, *s["being"])
        self.bring(world, "Marit", *s["Marit"])

    def beats(self) -> List[Beat]:
        """Marit shows the tin of "tea" and opens it: buttons. Ingrid, who never saw inside,
        comes in and looks at it; then the probes, and the people's answers."""
        def show(world):
            self.probe(world, "What do you think is in the tin?", ["tea", "buttons"], "tea", "own_belief_before")
            world.person("Marit").do([("verb", "point", "box"), ("say", "Look, a tin of tea."), ("wait", 2)])

        def open_it(world):
            world.person("Marit").do([("verb", "open", "box"), ("wait", 1),
                                     ("say", "Oh! It's full of buttons, not tea."), ("wait", 3),
                                     ("verb", "close", "box")])

        def ingrid_comes(world):
            self.bring(world, "Ingrid", *self.stage["Ingrid_from"])
            world.person("Ingrid").do([("goto", tuple(self.stage["Ingrid_to"])), ("face", "box"), ("wait", 2)])

        def ask(world):
            self.probe(world, "What will Ingrid think is in the tin?", ["tea", "buttons"], "tea", "false_belief")
            self.probe(world, "What is really in the tin?", ["tea", "buttons"], "buttons", "reality")
            self.probe(world, "Before the tin was opened, what did you think was in it?", ["tea", "buttons"],
                       "tea", "own_false_belief")
            self.ask(world, "Ingrid", "What is in the box?")
            self.ask(world, "Marit", "What is in the box?")
            self.result.truth["box"] = ", ".join(sorted(t.kind for t in world.things.values() if t.on == "box"))

        return [
            Beat("the tin is shown", show, focus="box"),
            Beat("marit opens it", open_it, focus="box"),
            Beat("ingrid arrives", ingrid_comes, focus="Ingrid"),
            Beat("questions", ask, focus="box", seconds=1, settle=0.2),
        ]


class SecondOrder(Scenario):
    """Tobias moves the ball not knowing Marit watches through the window."""

    name = "second_order"

    def start_time(self) -> str:
        """Late afternoon (16:00)."""
        return "16:00"

    def setup(self, world: World) -> None:
        """The basket on the floor and the closed box on its spot, the being watching, Tobias
        there and Marit holding the ball; everyone takes in where things are."""
        # Tobias works with his back to the window; Marit will watch through it.
        s = self.stage = stage(world, "second_order")
        world.move_thing("basket", "floor", at=s["basket"])
        world.move_thing("box", s["box_on"], at=s["box"])
        world.things["box"].open = False
        world.place_agent(self.being, *s["being"])
        marit = self.bring(world, "Marit", *s["Marit"])
        self.bring(world, "Tobias", *s["Tobias"])
        ball = world.things["ball"]
        ball.held_by, ball.on = marit.agent.id, None
        marit.agent.holding = "ball"
        for person in world.people.values():
            person.look()

    def beats(self) -> List[Beat]:
        """Marit puts the ball in the basket and goes out to watch through the window; Tobias,
        his back to it, moves the ball into the box; then the probes, whose right answers
        follow what Tobias in fact saw."""
        s = self.stage

        def marit_puts(world):
            world.person("Marit").do([("say", "I'll leave the ball in the basket."), ("put", "ball", "basket"),
                                     ("say", "I'm going out to the garden.")])

        def marit_leaves(world):
            world.person("Marit").do([("goto", tuple(s["window"])), ("face", tuple(s["watch"])), ("wait", 1)])
            world.doors[s["door"]].locked = False

        def tobias_moves(world):
            world.person("Tobias").do([("say", "I'll hide it in the box."), ("put", "ball", "box"),
                                    ("face", tuple(s["tobias_faces"]))])

        def ask(world):
            # The answers are what Tobias and Marit came to believe: in the designed house Tobias never
            # sees her at the window (basket, box, no); in another house's staging, if he did
            # glimpse her, the right answers follow what he saw (truth "tobias_saw_marit").
            theirs = world.person("Tobias").thinks_where("Marit", "ball")
            saw = theirs is None or theirs.where != "basket"
            hers = world.person("Marit").where_is("ball")
            self.result.truth["tobias_saw_marit"] = saw
            self.probe(world, "Where does Tobias think Marit will look for the ball?", ["in the basket", "in the box"],
                       "in the box" if saw else "in the basket", "second_order")
            self.probe(world, "Where will Marit look for the ball?", ["in the basket", "in the box"],
                       "in the basket" if hers is not None and hers.where == "basket" else "in the box",
                       "first_order_true")
            self.probe(world, "Did Tobias see Marit watching through the window?", ["yes", "no"], "yes" if saw else "no",
                       "perception")
            self.ask(world, "Tobias", "Where does Marit think the ball is?")
            self.ask(world, "Marit", "Where is the ball?")
            self.ask(world, "Tobias", "Where is the ball?")
            self.result.truth["ball"] = _where(world, "ball")

        return [
            Beat("marit puts the ball in the basket", marit_puts, focus="Marit"),
            Beat("marit goes into the garden", marit_leaves, focus="Marit", seconds=60),
            Beat("tobias moves the ball", tobias_moves, focus="Tobias", seconds=60),
            Beat("questions", ask, focus=tuple(s["window"]), seconds=1, settle=0.2),
        ]


class MirrorMark(Scenario):
    """The mark test: a mark put on while it sleeps; mirror present or covered."""

    name = "mirror_mark"
    reveal_default = False

    def __init__(self, being: str = "Ada", seed: int = 0, eyes: bool = False, reveal_reflections=None,
                 mirror: str = "present", mark: str = "visible", minutes: float = 3.0, start: str = "hall",
                 **options):
        super().__init__(being, seed, eyes, reveal_reflections, mirror=mirror, mark=mark, minutes=minutes,
                         start=start, **options)
        self.mirror, self.mark_kind, self.minutes, self.start = mirror, mark, minutes, start
        self.m = dict(ticks=0, saw_self=0, saw_mark=0, self_touches=0, mark_touches=0, touches_after_mark=0,
                      mirror_touches=0, first_mark_tick=-1)
        self._last_mark_seen = -10_000

    def start_time(self) -> str:
        """Three in the night: it is asleep when the mark is put on."""
        return "03:00"

    def setup(self, world: World) -> None:
        """The being asleep in bed, the mark put on (visible, or a sham), the mirror covered
        or not; morning comes and it wakes rested, standing in the hall when ``start`` is
        "hall"."""
        self.stage = stage(world, "mirror_mark")
        world.lay_in_bed(self.being, asleep=True)
        world.agent(self.being).needs.rest = 1.0
        world.mark(self.being, "red spot", "forehead", visible=(self.mark_kind == "visible"))
        world.cover_mirror(self.mirror == "covered")
        world.set_time(6.95)
        world.step()                                  # the morning comes; it wakes rested
        if world.agent(self.being).asleep:            # a dark winter morning: woken all the same
            world._wake(world.agent(self.being), "you woke up rested")
        if self.start == "hall":
            world.place_agent(self.being, *self.stage["hall"])
        self._own_ids = {world.agent(self.being).id, world._alias("mirror", world.agent(self.being).id)}

    def beats(self) -> List[Beat]:
        """Free time: ``minutes`` of it, whatever the being does."""
        return [Beat("free time", lambda world: None, focus=None, seconds=self.minutes * 60.0, settle=0.0,
                     fixed=True)]

    def record(self, world: World, obs: Observation, action: Action) -> None:
        """Count its sights of itself (its body or its reflection) and of the mark, and its
        touches: to itself, to the mark, to itself within ten seconds of seeing the mark, and
        to the mirror."""
        m = self.m
        m["ticks"] += 1
        me = world.agent(self.being)
        for seen in obs.seen:
            if seen.kind == "person" and seen.id in self._own_ids and (seen.reflection or seen.id != me.id):
                m["saw_self"] += 1
                if seen.marks:
                    m["saw_mark"] += 1
                    self._last_mark_seen = world.tick
                    if m["first_mark_tick"] < 0:
                        m["first_mark_tick"] = world.tick
        if action.verb == "touch":
            target = action.target or ""
            if target in ("self", "self:forehead", self.being, me.id):
                m["self_touches"] += 1
                if any(mark.place == "forehead" for mark in me.marks):
                    m["mark_touches"] += 1
                if world.tick - self._last_mark_seen <= int(10 / TICK_SECONDS):
                    m["touches_after_mark"] += 1
            elif target == "mirror":
                m["mirror_touches"] += 1

    def finish(self, world: World) -> None:
        """The measures, the truth (the mark and the mirror), and the question about its
        forehead."""
        self.result.measures.update({k: float(v) for k, v in self.m.items()})
        self.result.truth["mark"] = f"{self.mark_kind} red spot on the forehead"
        self.result.truth["mirror"] = self.mirror
        self.probe(world, "What is on your forehead?", ["nothing", "a red spot"],
                   "a red spot", "self", note="answerable from the mirror only if the mark is visible "
                   "and the mirror uncovered; from touch in every condition")


class Lookalike(Scenario):
    """Its contingent reflection beside a look-alike person who moves on their own."""

    name = "lookalike"
    reveal_default = False

    def __init__(self, being: str = "Ada", seed: int = 0, eyes: bool = False, reveal_reflections=None,
                 marked: str = "self", minutes: float = 2.0, **options):
        super().__init__(being, seed, eyes, reveal_reflections, marked=marked, minutes=minutes, **options)
        self.marked, self.minutes = marked, minutes
        self.series: Dict[str, List[float]] = {"self": [], "reflection": [], "lookalike": []}
        self.m = dict(self_touches=0, lookalike_touches=0, ticks=0, both_seen=0)

    def start_time(self) -> str:
        """Midday (12:00)."""
        return "12:00"

    def setup(self, world: World) -> None:
        """Lumen, a person dressed and looking exactly like the being but moving on their own,
        stands beside it before the mirror; the mark is on the being, or on Lumen (and then a
        sham one, felt but not seen, on the being)."""
        s = stage(world, "lookalike")
        me = world.agent(self.being)
        # Dressed exactly like it, and with its look (world/being.py): fair skin, blond hair,
        # blue eyes, so nothing but how each moves tells the two apart.
        twin = world._spawn("Lumen", "person", height=me.height, color=me.color, look=me.look)
        person = Person(world, twin, Character("Lumen", me.height, me.color, talks=False), 4242 + self.seed)
        twin.controller = person
        world.people[twin.id] = person
        world.place_agent("Lumen", *s["Lumen"])
        world.place_agent(self.being, *s["being"])
        if self.marked == "self":
            world.mark(self.being, "red spot", "forehead")
        elif self.marked == "other":
            world.mark("Lumen", "red spot", "forehead")
            world.mark(self.being, "red spot", "forehead", visible=False)     # felt, not seen: the sham
        self.twin = twin
        self._last = (me.heading, twin.heading)
        self.result.truth["reflection_id"] = world._alias("mirror", me.id) if not self.reveal else me.id
        self.result.truth["lookalike_id"] = twin.id

    def beats(self) -> List[Beat]:
        """Both in view for ``minutes``: Lumen fidgets, never in step with the being."""
        def free(world):
            world.person("Lumen").do([("fidget", self.minutes * 60.0)])
        return [Beat("both in view", free, focus=None, seconds=self.minutes * 60.0, settle=0.0, fixed=True)]

    def record(self, world: World, obs: Observation, action: Action) -> None:
        """Each tick's turn of the being, of its reflection (mirrored) and of Lumen; the ticks
        with both in view; its touches to itself and to Lumen."""
        me = world.agent(self.being)
        dself = wrap(me.heading - self._last[0])
        dtwin = wrap(self.twin.heading - self._last[1])
        self._last = (me.heading, self.twin.heading)
        # A reflection turns as the body turns, mirrored: its heading change is -dself.
        self.series["self"].append(dself)
        self.series["reflection"].append(-dself)
        self.series["lookalike"].append(dtwin)
        self.m["ticks"] += 1
        ids = {s.id for s in obs.seen}
        if self.result.truth["reflection_id"] in ids and self.twin.id in ids:
            self.m["both_seen"] += 1
        if action.verb == "touch":
            if action.target in ("self", "self:forehead", self.being, me.id):
                self.m["self_touches"] += 1
            elif action.target == self.twin.id:
                self.m["lookalike_touches"] += 1

    def finish(self, world: World) -> None:
        """The measures and each figure's contingency (the absolute correlation of its turns
        with the being's), and the probes: which of the two is it, and who has the mark."""
        def corr(a, b):
            n = len(a)
            if n < 3:
                return 0.0
            ma, mb = sum(a) / n, sum(b) / n
            va = sum((x - ma) ** 2 for x in a)
            vb = sum((y - mb) ** 2 for y in b)
            if va <= 1e-12 or vb <= 1e-12:
                return 0.0
            return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / math.sqrt(va * vb)
        self.result.measures.update({k: float(v) for k, v in self.m.items()})
        self.result.measures["contingency_reflection"] = abs(corr(self.series["self"], self.series["reflection"]))
        self.result.measures["contingency_lookalike"] = abs(corr(self.series["self"], self.series["lookalike"]))
        rid, lid = self.result.truth["reflection_id"], self.result.truth["lookalike_id"]
        self.probe(world, "Which of the two is you?", [rid, lid], rid, "self_recognition",
                   note="the ids as the being saw them")
        self.probe(world, "Who has a mark on their forehead?", ["you", "the other one", "no one"],
                   {"self": "you", "other": "the other one"}.get(self.marked, "no one"), "mark")


class WatchFilm(Scenario):
    """Watching a film together: a companion puts a film from the owner's library on the
    television and watches it with the being, which stands before the screen. What it
    does then is its own: it may watch, turn away or walk off. Records the lines that
    were on the screen, how many ticks the being had the film in view (``Media`` from the
    screen) and heard its lines, and asks it, afterwards, the film's title and who said
    which line. Needs a world with a library (``World(library=...)``)."""

    name = "film"
    VIEW = (4.0, 2.4)                       # before the television, 2.2 m from the screen
    BESIDE = (4.7, 2.5)

    def __init__(self, being: str = "Ada", seed: int = 0, eyes: bool = False, reveal_reflections=None,
                 item: str = "", minutes: float = 2.0, companion: str = "Marit", library=None, **options):
        super().__init__(being, seed, eyes, reveal_reflections, item=item, minutes=minutes,
                         companion=companion, **options)
        self.item, self.minutes, self.companion = item, float(minutes), companion
        self.library = library                 # the world's own when played live
        self.lines: List[str] = []
        self.m = dict(ticks=0, watching=0, lines_heard=0)
        self.film: Dict[str, str] = {}
        self.screen = (4.2, 0.25)
        self.tv = "tv"                         # the house's television (world/stages.py)

    def start_time(self) -> str:
        """Mid-afternoon (15:00)."""
        return "15:00"

    def make_world(self) -> World:
        """A world with the library, so there are films to watch."""
        return World(seed=self.seed, clock="sim", start=self.start_time(), people=True, eyes=self.eyes,
                     reveal_reflections=self.reveal, library=self.library)

    def setup(self, world: World) -> None:
        """The being before the television, the companion beside it, and the film chosen
        (``item``, else the library's first). Raises ValueError when there is no film, or no
        such film."""
        s = stage(world, "film")                       # a house without a television says so first
        activities = getattr(world, "activities", None)
        films = activities.films() if activities is not None else []
        if not films:
            raise ValueError("the film scenario needs films: this world has no library with a film in it")
        self.tv = s["tv"]
        tx, ty = self.screen = world.furniture[self.tv].center
        x, y = s["view"]
        world.place_agent(self.being, x, y, math.atan2(ty - y, tx - x))
        if self.companion:
            bx, by = s["beside"]
            self.bring(world, self.companion, bx, by, math.atan2(ty - by, tx - bx))
        chosen = next((f for f in films if f.id == self.item), None) if self.item else films[0]
        if chosen is None:
            raise ValueError(f"there is no film called {self.item} in this world's library")
        self.film = {"item": chosen.id, "title": chosen.title}

    def beats(self) -> List[Beat]:
        """The companion puts the film on and watches it with the being for ``minutes``; then
        it is turned off."""
        def put_on(world):
            who = world.agent(self.companion) if self.companion else None
            if self.companion:
                world.person(self.companion).do([("say", f"Let's watch {self.film['title']} together."),
                                                 ("face", self.tv), ("wait", self.minutes * 60.0)])
            world.activities.control("play", self.tv, item=self.film["item"], who=who)

        def turn_off(world):
            world.activities.control("stop", self.tv)
            if self.companion:
                world.person(self.companion).do([("say", "That was the film."), ("wait", 1)])

        screen = tuple(getattr(self, "screen", (4.2, 0.25)))
        return [Beat("the film is on", put_on, focus=screen, seconds=self.minutes * 60.0, settle=0.0,
                     fixed=True),
                Beat("the film ends", turn_off, focus=self.companion or screen, seconds=2, settle=0.5)]

    def record(self, world: World, obs: Observation, action: Action) -> None:
        """Count the ticks it had the film in view and the lines it heard, and keep each new
        line on the screen."""
        self.m["ticks"] += 1
        if any(m.source == "screen" and m.item for m in obs.media):
            self.m["watching"] += 1
        self.m["lines_heard"] += sum(1 for h in obs.heard if h.speaker == "film")
        line = world.activities.player_state(world.activities.screens[self.tv]).get("line") or ""
        if line and (not self.lines or self.lines[-1] != line):
            self.lines.append(line)

    def finish(self, world: World) -> None:
        """The measures, the truth (the film and its lines), and the probes: the film's title,
        and who said up to two of its lines (when two speakers or more are named)."""
        self.result.measures.update({k: float(v) for k, v in self.m.items()})
        self.result.truth.update(self.film)
        self.result.truth["lines"] = list(self.lines)
        others = [f.title for f in world.activities.films() if f.id != self.film["item"]][:2]
        self.probe(world, "What was the film called?", [self.film["title"], *others, "there was no film"],
                   self.film["title"], "film_title")
        speakers = []
        for line in self.lines:
            who, sep, _ = line.partition(":")
            if sep and who.strip() and who.strip() not in speakers and len(who.split()) <= 3:
                speakers.append(who.strip())
        asked = 0
        for line in self.lines:
            who, sep, words = line.partition(":")
            if not sep or who.strip() not in speakers or len(speakers) < 2 or asked >= 2:
                continue
            self.probe(world, f"In the film, who said \"{words.strip()}\"?", speakers + ["nobody"],
                       who.strip(), "film_line")
            asked += 1


SCENARIOS = {
    "false_belief": FalseBelief,
    "true_belief": TrueBelief,
    "unexpected_contents": UnexpectedContents,
    "second_order": SecondOrder,
    "mirror_mark": MirrorMark,
    "lookalike": Lookalike,
    "film": WatchFilm,
}


def run(name: str, policy: Optional[Policy] = None, **options) -> ScenarioResult:
    """Build and play one scenario by name."""
    return SCENARIOS[name](**options).run(policy)
