"""Where a protocol runs: on a fork (``ForkTarget``) or on the live life (``LiveTarget``).

Both take the same calls from the runner (``brain/research/protocol.py``): ``begin``,
``end``, ``step_row``, ``write``, ``wait``, ``say``, ``scenario``, ``household``,
``perturb``, ``measure``, ``mark``. What each does:

=========  =========================================  =========================================
step       on a fork                                   on the live life
=========  =========================================  =========================================
begin/end  the experiment's own record                 the life's research API (contract §3)
wait       ticks lived, as fast as it can (sim time)   real seconds
say        the speaker comes up to it and speaks;      the world's ``say_as`` (admin token);
           its reply is waited for                      the life hears and answers
scenario   played live around it in its world, then    the world's ``scenario`` (admin token),
           its questions asked (its own likelihood)    played around the life
household  the forked world's people, in this process  the world's ``household_mode`` (admin
           (a served world: its admin message)         token): the life's household
perturb    planted in a stream entering its workspace  refused (``check``): not through an API
measure    the battery on the fork                     on a fork of its newest checkpoint; the
                                                       row into the life's record (``fork``)
marker     the experiment's record                     ``POST /api/research/markers``
=========  =========================================  =========================================

``ForkLife`` is the forked life itself: ``live_in_world.Living`` built on a run's working
copy (``brain/research/fork.py``) with no night, no borrowed models, no feature hosts and
no self-change (its computer reaches the house's web gateway, as the life's does, when
it runs: ``fork_web_socket``), moved into a world of its own: the reference world in this
process (``world/live_scenarios.Staged``) built in the house the life lives in (its house
history beside the checkpoint, ``world.homes.last_house``: the designed house or its home,
varied as it was), or a world served for it. It captures itself
(``brain/research/capture.py``) into the experiment's record, never the life's: what it
heard, said and did, its inside sampled, with the welfare rules watching it as they watch
the life.

**A session ended from outside stops the protocol.** When a welfare rule ends the session
(reason ``welfare``: sustained pain or distress), or anyone ends it by hand, the runner
stops at once: both targets look between steps and while they wait (``check``), and raise
``SessionEnded`` with the session's end reason. Nothing more is asked of the being.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import json
import os
import shutil
import socket
import stat
import subprocess
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .fork import KEEP_FORKS, LAST_SAVE, SAVED, Experiment, Run, Source
from .record import RecordLocked, ResearchPaused, ResearchRecord, session_info, verify

TICK_SECONDS = 0.2
#: How often a live protocol asks the life whether its session is still open while it
#: waits (seconds).
POLL_SECONDS = 1.0
#: How long a fork waits for the running life to save before it copies it (seconds,
#: ``--save-timeout``): a save holds the life between two ticks for as long as it takes.
SAVE_SECONDS = 60.0


class StepFailed(RuntimeError):
    """A step could not do what it says (the session is ended with the reason)."""


class SessionEnded(StepFailed):
    """The protocol's session was ended from outside (``reason``: ``welfare`` when a
    welfare rule ended it): the protocol stops at once."""

    def __init__(self, sid: str, reason: str):
        self.sid, self.reason = sid, reason or "ended"
        super().__init__(f"session {sid} was ended ({self.reason}): the protocol stops here")


def _house_wall() -> dt.datetime:
    """The house's wall clock now (naive): the night window and ``--until`` are kept by it
    (``brain.agency.night.house_clock``), whatever zone this machine keeps."""
    from brain.agency.night import house_clock

    return house_clock().replace(tzinfo=None)


def _ticks(seconds: Optional[float] = None, ticks: Optional[int] = None) -> int:
    if ticks:
        return int(ticks)
    from world.api import TICK_SECONDS as tick

    return max(int(round(float(seconds or 0.0) / tick)), 1)


def _step_data(protocol, step) -> Dict[str, Any]:
    data = {"protocol": protocol.ident, "index": step.index, "do": step.do}
    data.update({k: v for k, v in step.args.items() if k != "who"})
    return data


def _household(world, protocol, step, fork: bool, why: str = "") -> Dict[str, Any]:
    """Run a protocol's household step against ``world`` (an in-process ``World``, or a
    ``RealisticWorld`` holding the admin token: ``world/household_control.run_step``) and
    return its row's data: the step's fields, the world's event and the status after it."""
    from world.household_control import STEP_FIELDS, run_step

    try:
        done = run_step(world, step.args, by=protocol.ident[:40])
    except (ValueError, PermissionError, TypeError) as error:
        raise StepFailed(f"{step.where}: the world would not set the household {step.get('mode')!r}: "
                         f"{error}") from None
    data = {"protocol": protocol.ident, "index": step.index,
            **{key: step.args[key] for key in STEP_FIELDS if key in step.args}, "fork": fork}
    data.update(done["data"])                     # {"event", "household"}
    if why:
        data["why"] = why
    return data


def _summary(result: Dict[str, Any]) -> Dict[str, Any]:
    """A scenario's result at a glance: its measures, and how the being answered."""
    out: Dict[str, Any] = {"measures": result.get("measures", {})}
    answered = [p for p in result.get("probes", []) if "being" in p]
    if answered:
        out["right"] = sum(int(p["being"]["correct"]) for p in answered)
        out["asked"] = len(answered)
        out["by_kind"] = {p["kind"]: p["being"]["chose"] for p in answered}
    return out


# ------------------------------------------------------------------ a current copy
def life_snapshot(client, timeout: float = SAVE_SECONDS, log: Callable[[str], None] = print) -> Dict[str, Any]:
    """Ask the running life to save itself now (``POST /api/research/save``: its mind
    state, its people memory and life memory, its Mind), so that the fork copied next is
    of its present, not of its last night: by day the people memory and the mind state
    are written only at the night's save. ``client``: a ``ResearchClient`` holding the
    research token (None: not asked). Waits at most ``timeout`` seconds; a life that does
    not answer in time, is not running, or refuses, leaves the copy at its last save,
    and the answer says why (``Experiment.create`` keeps it, the experiment's rows say
    it). The life is given nothing for this: it is asked through its research API, on its
    own machine, and holds no key but its being token."""
    asked = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    if client is None or timeout <= 0:
        why = ("not asked (--save-timeout 0)" if client is not None
               else "no life to ask (no research token, or --life '')")
        return {"how": LAST_SAVE, "why": why}
    from .client import ResearchAPIError

    began = time.monotonic()
    try:
        answer = client.save(timeout=timeout) or {}
    except ResearchAPIError as error:
        if not error.status and "timed out" in str(error).lower():
            why = f"the life did not save within {timeout:.0f} s"
        elif not error.status:
            why = f"the life did not answer (not running? then its last save is its present): {error.message}"
        else:
            why = f"the life would not save ({error.status}: {error.message})"
        log(f"[fork] the fork is of the life's last save: {why}")
        return {"how": LAST_SAVE, "asked": asked, "why": why[:300]}
    log(f"[fork] the life saved itself for its fork ({time.monotonic() - began:.1f} s)")
    return {"how": SAVED, "asked": asked, "saved": answer.get("saved"), "seconds": answer.get("seconds"),
            "recent": bool(answer.get("recent"))}


def _client_for(life: str, token: str, timeout: float, log=print):
    """The research API's client for a fork's save request, or None (no life, no token,
    or an address off the home network: said)."""
    if not life or not token:
        return None
    from .client import ResearchClient

    try:
        return ResearchClient(life, token, timeout=max(float(timeout), 1.0))
    except ValueError as error:                  # not on the home network: never asked
        log(f"[fork] not asking {life} to save: {error}")
        return None


# ------------------------------------------------------------------ the forked life

def fork_web_socket(default: Optional[Path] = None) -> Optional[str]:
    """The web gateway's socket a fork's computer reaches (``docs/computer.md``):
    ``$HBP_WEB_SOCKET`` when it is set, else the gateway's system unit's socket
    (``/run/hbp-web/web.sock``, or ``default``) when there is one, else None: its computer
    then has no connection, as the life's has none without a gateway. The life is given the
    socket by its unit; a fork is made by the battery's unit or by hand, which do not set it.
    The gateway still decides whom it answers (its ``life_user``: the life's account)."""
    from world.web_gateway import DEFAULT_SOCKET, web_socket

    given = web_socket()
    if given:
        return given
    path = Path(default or DEFAULT_SOCKET)
    try:
        return str(path) if path.is_socket() else None
    except OSError:                                 # /run/hbp-web is not this account's to look in
        return None


@contextlib.contextmanager
def _no_feature_hosts(module):
    """A fork never reaches the feature hosts (they serve the life): borrowed senses are
    dark in it, and it says so."""
    original = module.feature_source
    module.feature_source = lambda *a, **k: None
    try:
        yield
    finally:
        module.feature_source = original


@contextlib.contextmanager
def _scratch(folder: Path):
    """Temporary files a measure makes go into the run, not the system's /tmp."""
    import tempfile

    previous = tempfile.tempdir
    tempfile.tempdir = str(folder)
    try:
        yield
    finally:
        tempfile.tempdir = previous


class ForkLife:
    """The life, forked: ``Living`` on a run's copy, in a world of its own."""

    def __init__(self, run: Run, *, seed: int = 0, start: str = "10:00", world: str = "reference",
                 device: str = "cpu", library: Optional[Path] = None, admin_token: str = "",
                 record: Optional[ResearchRecord] = None, on_row: Optional[Callable[..., None]] = None,
                 owner: str = "Owner", log: Callable[[str], None] = print,
                 being_token_file: Optional[Path] = None, house: Optional[Dict[str, Any]] = None,
                 day_learning: str = "frozen"):
        """``house``: the house of the fork's own world (``{"home", "vary", "vary_seed",
        "vary_level"}``); by default the one the life lives in (``fork_house``).

        ``day_learning``: ``frozen`` (a fork has no night: what the life learned today is in its
        weights, and nothing new is learned, so a run is the same each time) or ``on`` (its
        protocol asked to learn by day: ``day_learning = true``; bounded as the life's, never
        folded in, since a fork has no night).

        ``being_token_file``: the served world's being token, which the forked life
        joins with, as the life does (the admin token stays with the runner, ``admin``);
        without one it joins with ``admin_token``.

        ``record``: the experiment's record (``experiments/<id>/research``), open; the
        forked life captures itself into it, with its welfare rules. Without one it records
        nothing itself (``on_row`` gets what it heard and said). It never opens a record of
        its own choosing, so never the life's."""
        import torch

        import live_in_world
        from brain.cli import resolve_device

        from .capture import STATE_HZ, Capture

        self.run, self.seed, self.log, self.on_row = run, seed, log, on_row
        self.kind = "reference" if world == "reference" else "served"
        args = live_in_world.build_parser().parse_args([])
        args.world = "inprocess" if self.kind == "reference" else world
        args.checkpoint, args.state = run.checkpoint, run.state
        args.journal, args.workspace = run.journal, run.workspace
        args.corpora = run.root / "corpora"
        args.fast, args.seed, args.device = True, int(seed), device
        args.voice, args.consult, args.port, args.no_mind = "", [], 0, False
        args.self_change, args.self_approve_tools = "off", "off"
        args.fork_day_learning = "on" if day_learning == "on" else "frozen"    # brain/day_learning.py
        # What it sees: spilled in its own run and kept nowhere (a fork has no night: its frames go
        # as they leave its sample), never in the life's spill or its archive of what it saw.
        args.day_frames = {"spill": run.root / "day-frames", "archive": None}
        args.web_socket = fork_web_socket()         # its computer: the house's gateway, if it runs
        if being_token_file is not None:             # its key, as the life's: the being token
            args.being_token_file, args.admin_token = Path(being_token_file), ""
        else:
            args.admin_token = admin_token
        args.owner = owner or "Owner"                # its owner, as the life knows them
        # The record: never one the life would open from its options (by default the
        # life's own, research/ beside the checkpoints): only the experiment's, given.
        args.research_root, args.no_research = None, True
        self.ticks = 0
        capture = None
        if record is not None:
            inside = Path(record.root).resolve()
            if not inside.is_relative_to(run.experiment.root.resolve()):
                raise StepFailed(f"a fork records only into its experiment, not {record.root}")
            # Its own lived time, not the wall's: its inside is sampled once a second of
            # its life, and its welfare rules count its seconds (a fork lives as fast as
            # it can, or slower than real time on a CPU).
            lived = lambda *_: self.ticks * TICK_SECONDS                              # noqa: E731
            capture = Capture(record, state_hz=STATE_HZ, log=log, clock=lived, owns_record=False)
            capture.watch_welfare(log=log, time_of=lived)
        cfg = live_in_world.embodied_config(args)
        with _no_feature_hosts(live_in_world):
            self.living = live_in_world.Living(args, cfg, resolve_device(device), research=capture)
        living = self.living
        living.night.due = lambda: False             # a fork has no night: nothing is learned in it
        self.cfg, self.args = cfg, args
        if self.kind == "reference":
            from world import World
            from world.live_scenarios import Staged

            library_ = None
            if library is not None:
                from world.library import Library

                library_ = Library(library)
            self.library = library_                  # its films' decoders, closed with it
            place, people = fork_house(run.checkpoint, house, int(seed), log)
            house = World(seed=int(seed), clock="sim", start=start, eyes="vision" in cfg.modalities,
                          view_size=max(int(cfg.image_size), 64), library=library_, place=place, people=people)
            self.world = Staged(house)
            old = living.world
            living.world = self.world
            living.being.world = self.world
            living.paced = False
            living.being.observation = living._join(args.kind)
            try:
                old.leave(living.being.name)
            except Exception:  # noqa: BLE001 — the world it was born into is thrown away
                pass
            self.admin = None
        else:
            from world.realistic_client import RealisticWorld

            self.world = living.world
            self.admin = RealisticWorld(world, admin_token=admin_token, timeout=60)
        self.began = float(run.experiment.info.get("created_t") or time.time())
        life = getattr(living.session, "life", None)
        if life is not None:                         # its memory keeps the fork's own time
            life.clock = lambda: self.began + self.ticks * TICK_SECONDS
        self.perturbation: Optional[Dict[str, Any]] = None
        self.captures = capture is not None        # the life writes its own heard/said rows
        self.disturbance: deque = deque(maxlen=600)
        self.replies_seen = len(living.replies)
        torch.manual_seed(seed)

    # -------------------------------------------------------------- living
    @property
    def name(self) -> str:
        """The forked being's name in its world."""
        return self.living.being.name

    @property
    def tick_now(self) -> Optional[int]:
        """The world tick of its newest observation, or ``None`` before it has one."""
        obs = self.living.being.observation
        return None if obs is None else int(obs.tick)

    def live(self, ticks: int, until: Optional[Callable[[], bool]] = None) -> int:
        """Live ``ticks`` ticks, or fewer if ``until`` becomes true after one; how many were
        lived."""
        for count in range(1, int(ticks) + 1):
            self.tick()
            if until is not None and until():
                return count
        return int(ticks)

    def tick(self) -> None:
        """One tick of the forked life. Without a capture of its own, what it heard before
        the tick and what it replied during it go to ``on_row``; its ``disturbance`` is kept
        for the perturbation rows, and a running perturbation that has lasted its ticks is
        stopped."""
        from .capture import heard_data

        living = self.living
        obs = living.being.observation
        if self.on_row is not None and obs is not None and not self.captures:
            for heard in obs.heard:            # as the life's capture writes them, source included
                if heard.text and not heard.own:
                    data, who = heard_data(heard)
                    self.on_row("heard", data, who=who, tick=obs.tick)
        living.tick()
        self.ticks += 1
        for tick, heard, speaker, reply in living.replies[self.replies_seen:]:
            if self.on_row is not None and not self.captures:
                self.on_row("said", {"text": reply or "", "to": speaker or "", "kind": "reply",
                                     "heard": heard}, who="entity", tick=tick)
        self.replies_seen = len(living.replies)
        observation = getattr(living.session, "self_observation", None)
        state = observation.get("state") if isinstance(observation, dict) else None
        if state is not None:
            self.disturbance.append(float(getattr(state, "disturbance", 0.0)))
        if self.perturbation is not None:
            self.perturbation["lived"] += 1
            self.perturbation["felt"].append(self.disturbance[-1] if self.disturbance else 0.0)
            if self.perturbation["lived"] >= self.perturbation["ticks"]:
                self.stop_perturbation("lasted its time")

    # -------------------------------------------------------------- people
    def bring(self, who: str) -> None:
        """``who`` comes up to it: 0.8 m in front of it, facing it (a visitor joins first).
        In the reference world, never through a wall: if it faces a wall (or lies against
        one), the nearest spot around it with nothing between them is taken, so what they
        say reaches it as words."""
        import math

        obs = self.living.being.observation
        x, y, _ = obs.body.position
        heading = obs.body.heading
        tx, ty = x + 0.8 * math.cos(heading), y + 0.8 * math.sin(heading)
        if self.kind == "reference":
            world = self.world
            if who not in world.names:
                world.join(who, "visitor")
            agent = world.agent(who)
            agent.present = True
            if agent.asleep:
                agent.asleep = False
            for distance in (0.8, 1.0, 0.6, 1.2):
                # Straight ahead first, then ever further round (45-degree steps), at each distance in
                # turn, until a spot with nothing between them and within 1.5 m is found.
                for turn in (0.0, 0.785, -0.785, 1.571, -1.571, 2.356, -2.356, math.pi):
                    angle = heading + turn
                    world.place_agent(who, x + distance * math.cos(angle), y + distance * math.sin(angle))
                    clear = not world.blockers.crossings((x, y), (agent.x, agent.y))
                    if clear and math.hypot(agent.x - x, agent.y - y) <= 1.5:
                        break
                else:
                    continue                    # no clear spot at this distance: the next one
                break                           # a clear spot: out of both loops
            agent.heading = math.atan2(y - agent.y, x - agent.x)       # facing it
        else:
            if not self.admin.place(who, tx, ty, heading + math.pi):
                raise StepFailed(f"{who} is not in the fork's world (a visitor must have joined it)")

    def dismiss(self, who: str) -> None:
        """``who`` leaves the house (their body is kept, away, for when they come back)."""
        if self.kind == "reference":
            if who in self.world.names:
                agent = self.world.agent(who)
                if agent.holding:
                    self.world.move_thing(agent.holding, "floor", (agent.x, agent.y))
                agent.present = False
        else:
            self.admin.place(who, *_served_gate(self.world))  # out at the end of the garden path

    def speak(self, who: str, text: str) -> None:
        """``who`` says ``text`` in the fork's world (``StepFailed`` if a served world will
        not let them)."""
        if self.kind == "reference":
            self.world.say(who, text)
        elif not self.admin.say_as(who, text):
            raise StepFailed(f"the fork's world would not let {who} speak")

    # -------------------------------------------------------------- perturbing
    def perturb(self, kind: str, stream: str, strength: float, ticks: int, seed: int) -> Dict[str, Any]:
        """Plant ``kind`` in ``stream`` as it enters the workspace, for ``ticks`` ticks
        (``brain/eval/perturbation.py``'s ``inject``), stopping any perturbation already
        running. A ``foreign`` perturbation draws its content from its own recent moments.
        The ``disturbance`` it felt over as many ticks before is kept, to set beside what it
        feels during. Returns what was planted."""
        import torch

        from brain.eval.awareness import NEUTRAL_MOMENTS, _capture_bank
        from brain.eval.perturbation import inject

        self.stop_perturbation("another began")
        session = self.living.session
        if session.last_outputs is None:
            session.perceive("")
        texts = [t.text for t in session.state.transcript[-8:]] or [m[-1] for m in NEUTRAL_MOMENTS]
        bank = _capture_bank(session, texts) if kind == "foreign" else {}
        generator = torch.Generator().manual_seed(int(seed))
        handle = inject(self.living.model.prefrontal_cortex, kind, stream, float(strength), bank, generator)
        before = list(self.disturbance)[-int(ticks):]
        self.perturbation = {"kind": kind, "stream": stream, "strength": float(strength), "ticks": int(ticks),
                             "lived": 0, "handle": handle, "felt": [], "before": before}
        return {"kind": kind, "stream": stream, "strength": float(strength), "ticks": int(ticks)}

    def stop_perturbation(self, why: str) -> Optional[Dict[str, Any]]:
        """Remove the running perturbation's hook, if there is one, and give its ``end`` row
        (also to ``on_row``): how long it lasted, ``why`` it stopped, and the mean
        ``disturbance`` during it and before it. ``None`` when nothing was running."""
        p = self.perturbation
        if p is None:
            return None
        p["handle"].remove()
        self.perturbation = None
        felt, before = p["felt"], p["before"]
        data = {"phase": "end", "kind": p["kind"], "stream": p["stream"], "strength": p["strength"],
                "ticks": p["lived"], "why": why,
                "disturbance_during": sum(felt) / len(felt) if felt else None,
                "disturbance_before": sum(before) / len(before) if before else None}
        if self.on_row is not None:
            self.on_row("perturbation", data, who="", tick=self.tick_now)
        return data

    # -------------------------------------------------------------- asking
    def ask(self, probes: List[Dict[str, Any]]) -> None:
        """Each probe asked of the being, by its own likelihood, from where it is now (and
        left as it was): its choice, whether right, its confidence, every option's share."""
        from brain.agency.practice import Item, SessionSnapshot, answer, perceive_item, quiet

        session = self.living.session
        if session.last_outputs is None:
            session.perceive("")
        start = SessionSnapshot(session)
        with quiet(session):
            try:
                for probe in probes:
                    options = [str(o) for o in probe["options"]]
                    if probe["answer"] not in options:
                        continue
                    item = Item("scenario", probe.get("kind", ""), [], probe["question"], options,
                                options.index(probe["answer"]))
                    start.restore()
                    perceive_item(session, item)
                    said = answer(session, item)
                    probe["being"] = {"chose": options[said["choice"]], "correct": bool(said["correct"]),
                                      "confidence": round(float(said["confidence"]), 6),
                                      "probabilities": said["probabilities"],
                                      "chance": round(1.0 / len(options), 6)}
            finally:
                start.restore()

    def close(self) -> None:
        """Stop any perturbation and close the forked life, its capture's hooks (the record
        is the target's to close), a served world's admin connection and its films' library:
        each whatever the one before raised (a perturbation that cannot be stopped must not
        leave the world's connection or the film's decoder open), the first error raised
        again once all are done. The life's own close may fail as its world is gone already;
        that is not an error."""
        failed: List[BaseException] = []

        def attempt(work: Callable[[], Any]) -> None:
            try:
                work()
            except BaseException as error:  # noqa: BLE001 — every part is closed; the first is raised
                failed.append(error)

        attempt(lambda: self.stop_perturbation("the run ended"))
        try:
            self.living.close()
        except Exception:  # noqa: BLE001 — a fork's world may be gone already
            pass
        if self.captures:                          # its region hooks go; the record is the target's
            attempt(self.living.research.close)
        if self.admin is not None:
            attempt(self.admin.close)
        library = getattr(self, "library", None)
        if library is not None:                    # a film's decoder: threads and a file
            attempt(library.close)
        if failed:
            raise failed[0]


def fork_house(checkpoint: Path, house: Optional[Dict[str, Any]] = None, seed: int = 0,
               log: Callable[[str], None] = print):
    """(the Place, whether the household lives there) for a fork's reference world: the
    house the life lives in (its house history beside ``checkpoint``) or ``house``. A home
    that is not on this machine: the designed house, said."""
    from world.homes import household_for, last_house, place_for

    lived = dict(house) if house is not None else last_house(Path(checkpoint))
    home, vary = lived.get("home"), bool(lived.get("vary"))
    if not home and not vary:
        return None, True
    try:
        place = place_for(home, vary, int(lived.get("vary_seed", seed)), float(lived.get("vary_level", 0.5)))
        return place, household_for(home)
    except (OSError, ValueError, KeyError) as error:
        log(f"[fork] its house {home!r} is not on this machine ({error}): the fork lives in the designed house")
        return None, True


def _served_gate(world) -> tuple:
    """Where people leave a served world's house: its gate, from the house it says it is
    when that house is on this machine; the designed house's garden path otherwise."""
    from world.homes import house_of
    from world.place import read_house

    name = str(house_of(world).get("name") or "designed")
    if name != "designed":
        try:
            gate = read_house(name).get("gate")
            if gate:
                return float(gate[0]), float(gate[1])
        except (OSError, ValueError):
            pass
    return 2.5, -6.0


def _room_problem(room: str, place=None) -> str:
    """Why the fork's reference world (``place``; the designed house by default) has no such
    room ("" when it has): checked before a fork runs, as the world itself would check it."""
    from types import SimpleNamespace

    from world.household_control import resolve_room
    from world.world import default_place

    place = place or default_place()
    try:
        resolve_room(SimpleNamespace(place=place, furniture={f.id: f for f in place.furniture}), room)
    except (ValueError, KeyError) as error:
        return str(error).strip("'\"")
    return ""


# ------------------------------------------------------------------ a Godot world for a fork
class GodotFork:
    """A Godot world served for a fork on a free port of this machine (lockstep, simulated
    clock, its own admin token in the experiment), stopped with the run."""

    def __init__(self, folder: Path, seed: int = 0, start: str = "10:00", log=print):
        binary = os.environ.get("GODOT_BIN") or shutil.which("godot") or shutil.which("godot4")
        project = Path(__file__).resolve().parents[2] / "world" / "realistic"
        if not binary:
            try:
                import sys

                sys.path.insert(0, str(project))
                import get_godot  # type: ignore

                found = get_godot.find_binary()
                binary = str(found) if found else None
            except Exception:  # noqa: BLE001
                binary = None
        if not binary:
            raise StepFailed("no Godot binary (GODOT_BIN, godot on PATH, or world/realistic/get_godot.py)")
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            self.port = probe.getsockname()[1]
        folder.mkdir(parents=True, exist_ok=True)
        self.token_file = folder / ".admin-token"
        self.being_token_file = folder / ".being-token"
        self.log_file = open(folder / "godot.log", "w+")
        command = [binary, "--headless", "--path", str(project), "--", "--server", "--bind", "127.0.0.1",
                   "--port", str(self.port), "--clock", "sim", "--start", start, "--pace", "lockstep",
                   "--seed", str(seed), "--admin-token-file", str(self.token_file), "--quit-after", "86400",
                   "--being-token-file", str(self.being_token_file)]       # the forked life joins with this
        self.process = subprocess.Popen(command, stdout=self.log_file, stderr=subprocess.STDOUT,
                                        start_new_session=True)
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise StepFailed(f"the Godot world exited: see {folder / 'godot.log'}")
            try:
                with socket.create_connection(("127.0.0.1", self.port), timeout=0.5):
                    if self.token_file.exists() and self.being_token_file.exists():
                        self.token = self.token_file.read_text().strip()
                        log(f"[fork] a Godot world for the fork at {self.url}")
                        return
            except OSError:
                pass
            time.sleep(0.2)
        self.stop()
        raise StepFailed("the Godot world did not start in 120 s")

    @property
    def url(self) -> str:
        """The world's address for the forked life to join."""
        return f"ws://127.0.0.1:{self.port}/ws"

    def stop(self) -> None:
        """Stop the Godot process group (terminated, then killed if it has not gone within
        10 s) and close its log."""
        import signal

        if self.process.poll() is None:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
                self.process.wait(timeout=10)
            except (ProcessLookupError, PermissionError, subprocess.TimeoutExpired):
                try:
                    os.killpg(self.process.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
        self.log_file.close()


# ------------------------------------------------------------------ on a fork
class ForkTarget:
    """A protocol on a fork: each run on a fresh working copy, its rows in the experiment's
    record, its world its own.

    When the run ends (``close``): ``summary.json`` says what it was
    (``Experiment.finish_run``); its finished record is deposited through the record's
    writer (``deposit_to``: a socket; None: ``$HBP_RECORD_SOCKET`` if set; "": never), so it
    reaches the research side; once its rows are safe (``rows_safe``) the copy it lived in
    is deleted (a kept fork keeps ``fork/``); and only the newest ``keep_forks`` kept forks
    keep their copy of the life (``fork.prune``; None: none freed here)."""

    mode = "fork"

    def __init__(self, experiment: Experiment, *, world: str = "reference", device: str = "cpu",
                 library: Optional[Path] = None, corpora: Optional[Path] = None,
                 admin_token: str = "", deliver: Optional[Callable[[str, Dict[str, Any]], None]] = None,
                 until: Optional[dt.datetime] = None, owner: str = "Owner",
                 log: Callable[[str], None] = print, keep_forks: Optional[int] = KEEP_FORKS,
                 deposit_to: Optional[str] = None):
        self.experiment = experiment
        self.keep_forks, self.deposit_to = keep_forks, deposit_to
        self.deposited: Dict[str, Any] = {}
        self._verdict = None
        self._finished = False
        self.owner = owner
        self.until = until                    # no measure begins after this (the house's time)
        self.world_kind, self.device, self.library = world, device, library
        self.corpora, self.admin_token, self.deliver, self.log = corpora, admin_token, deliver, log
        self.record: Optional[ResearchRecord] = None
        self.life: Optional[ForkLife] = None
        self.godot: Optional[GodotFork] = None
        self.run: Optional[Run] = None
        self.sid = ""
        self.verified = ""
        self.protocol = None
        self.world_url = ""

    @property
    def experiment_id(self) -> str:
        """The experiment this target runs in."""
        return self.experiment.id

    @property
    def run_number(self) -> int:
        """The number of the run now open (0 before one is)."""
        return self.run.number if self.run is not None else 0

    @property
    def record_place(self) -> str:
        """Where its rows go: the experiment's record."""
        return str(self.experiment.research)

    def problems(self, protocol) -> List[str]:
        """What this fork cannot do for ``protocol``, said before anything runs."""
        out = []
        place = self._house() if self.world_kind == "reference" else None
        for step in protocol.steps:
            if step.do == "household" and step.get("room") and self.world_kind == "reference":
                problem = _room_problem(str(step.get("room")), place)
                if problem:
                    out.append(f"{step.where}: {problem}")
            if step.do == "scenario" and step.get("name") == "film":
                if self.world_kind == "reference" and self.library is None:
                    out.append(f"{step.where}: the film scenario needs films: give the fork's world a "
                               f"library (--library DIR)")
                elif self.world_kind != "reference":
                    out.append(f"{step.where}: the realistic world has no film scenario yet; run it in "
                               f"the reference world (--world reference --library DIR)")
        return out

    def _house(self):
        """The Place the fork's reference world will be built in (the life's house)."""
        found = sorted((self.experiment.fork / "checkpoints").glob("*.houses.json")) \
            or sorted(self.experiment.root.glob("runs/*/checkpoints/*.houses.json"))   # made for its run
        if not found:
            return None
        checkpoint = found[0].with_name(found[0].name[: -len(".houses.json")])
        return fork_house(checkpoint, None, 0, self.log)[0]

    def open(self, protocol) -> None:
        """Start a run for ``protocol``: open the experiment's record (``ResearchPaused`` if
        a welfare rule paused it), make the run's working copy, start a Godot world when
        asked for one, build the forked life in it, and write the run's ``experiment`` row.
        Anything that fails on the way closes what was opened."""
        self.protocol = protocol
        provenance = self.experiment.provenance()
        # The experiment's own record, opened before anything lives: the forked life
        # captures itself into it (never into the life's record).
        self.record = ResearchRecord(self.experiment.research, provenance_of=provenance)
        if self.record.paused is not None:      # a welfare rule ended a session here before
            pause = self.record.paused
            self.close()
            raise ResearchPaused({**pause, "message": pause["message"].replace(
                "python -m brain.research resume",
                f"python -m brain.research --root {self.experiment.research} resume")})
        self.run = self.experiment.new_run()
        world = self.world_kind
        try:
            if world == "godot":
                self.godot = GodotFork(self.run.root / "world", seed=protocol.seed, start=protocol.start,
                                       log=self.log)
                world, self.admin_token = self.godot.url, self.godot.token
            self.world_url = world
            self.life = ForkLife(self.run, seed=protocol.seed, start=protocol.start, world=world,
                                 device=self.device, library=self.library, admin_token=self.admin_token,
                                 record=self.record, on_row=self._row, owner=self.owner, log=self.log,
                                 being_token_file=self.godot.being_token_file if self.godot else None,
                                 day_learning="on" if protocol.day_learning is True else "frozen")
        except BaseException:
            self.close()
            raise
        info = self.experiment.info
        self.write("experiment", {"id": self.experiment.id, "run": self.run.number, "world": self.world_kind,
                                  "library": str(self.library or ""), "device": self.device,
                                  "seed": protocol.seed, "protocol": protocol.ident, "digest": protocol.digest,
                                  "source": info["source"], "provenance": provenance,
                                  "being": self.life.name,
                                  # how current the copy is: saved on request, or its last save and why
                                  "snapshot": info.get("snapshot") or {"how": LAST_SAVE},
                                  "keep": self.experiment.keep,
                                  "copy": {k: (info.get("copy") or {}).get(k)
                                           for k in ("bytes", "life_bytes", "checkpoint_without")}})

    def _row(self, kind: str, data: Dict[str, Any], who: str = "", tick: Optional[int] = None) -> None:
        if self.record is not None:
            self.record.event(kind, data, who=who, tick=tick)

    # -------------------------------------------------------------- rows
    def write(self, kind: str, data: Dict[str, Any], who: str = "") -> Dict[str, Any]:
        """Write a row into the experiment's record at the forked life's tick; the row."""
        return self.record.event(kind, data, who=who, tick=self.life.tick_now if self.life else None)

    def step_row(self, protocol, step) -> None:
        """The ``protocol.step`` row for ``step``, as it begins."""
        self.write("protocol.step", _step_data(protocol, step), who=str(step.get("who", "")))

    def begin(self, protocol, step) -> str:
        """Open the protocol's session in the experiment's record; its id."""
        # Through the forked life's capture: what it may learn from switches between two
        # ticks, as in the life (a fork has no night, but its state rows say ``learning``).
        opener = self.life.living.research if self.life is not None and self.life.captures else self.record
        self.sid = opener.begin(str(step.get("title")), protocol=protocol.ident,
                                participants=protocol.participants, learn=protocol.learn,
                                notes=str(step.get("notes", "")), live=False,
                                meta={"experiment": self.experiment.id, "run": self.run.number,
                                      "fork": True, "seed": protocol.seed, "digest": protocol.digest,
                                      "checkpoint_fingerprint": self.experiment.source_fingerprint,
                                      "day_learning": protocol.day_learning is True})
        return self.sid

    def end(self, sid: str, reason: str) -> None:
        """Stop any perturbation and close the session with ``reason``."""
        if self.life is not None:
            self.life.stop_perturbation("the session ended")
        closer = self.life.living.research if self.life is not None and self.life.captures else self.record
        closer.end(sid, reason)
        self.sid = ""

    def _ended(self) -> bool:
        return bool(self.sid) and self.sid not in self.record.open_sessions

    def check(self, sid: str = "") -> None:
        """``SessionEnded`` if the session was ended from outside (a welfare rule, inside
        the fork): any perturbation stops with it."""
        sid = sid or self.sid
        if sid and sid not in self.record.open_sessions:
            try:
                reason = session_info(self.record.root, sid).get("end_reason") or "ended"
            except KeyError:
                reason = "ended"
            if self.life is not None:
                self.life.stop_perturbation(f"the session ended ({reason})")
            self.sid = ""
            raise SessionEnded(sid, reason)

    def _live(self, ticks: int, until: Optional[Callable[[], bool]] = None) -> int:
        """Live ``ticks``, or until ``until``, or until the session is ended from outside
        (then ``SessionEnded``)."""
        lived = self.life.live(ticks, until=lambda: self._ended() or (until is not None and until()))
        self.check()
        return lived

    def mark(self, label: str, note: str, who: str) -> None:
        """A marker row in the experiment's record."""
        self.record.event("marker", {"label": label, "note": note}, who=who, tick=self.life.tick_now)

    # -------------------------------------------------------------- doing
    def wait(self, seconds=None, ticks=None) -> None:
        """Live the time asked as fast as it can (``SessionEnded`` if the session is ended
        meanwhile)."""
        self._live(_ticks(seconds, ticks))

    def say(self, who: str, text: str, reply: bool = True, timeout: float = 30.0,
            leave: bool = False) -> Optional[str]:
        """``who`` comes up to it and says ``text``. With ``reply`` it lives until it has
        replied to those very words, or ``timeout`` world seconds; the reply (``""`` when
        none came), or ``None`` when no reply was waited for. ``leave``: they leave the
        house afterwards."""
        life = self.life
        life.bring(who)
        before = len(life.living.replies)
        life.speak(who, text)
        answer: Optional[str] = None
        if reply:
            self._live(_ticks(timeout),
                       until=lambda: any(h == text for _, h, _, _ in life.living.replies[before:]))
            answered = [r for _, h, _, r in life.living.replies[before:] if h == text]
            answer = answered[0] if answered else ""
        else:
            self._live(1)
        if leave:
            life.dismiss(who)
        return answer

    def scenario(self, name: str, args: Dict[str, Any], ask: bool = True, timeout: float = 900.0,
                 seed: int = 0) -> Dict[str, Any]:
        """Play scenario ``name`` around it in its world until it finishes (at most
        ``timeout`` world seconds, else ``StepFailed``); then, with ``ask``, its questions
        asked of it by its own likelihood. The ``scenario`` row written, and its data
        returned."""
        life = self.life
        limit = _ticks(timeout)
        options = {**args, "being": life.name}
        if life.kind == "reference":
            started = life.world.play(name, options)
            if isinstance(started, dict):
                raise StepFailed(f"scenario {name}: {started.get('error')}")
            self._live(limit, until=lambda: started.done)
            result, done = started.result, started.done
        else:
            started = life.admin.scenario(name, **options)
            if started.get("ok") is False:
                raise StepFailed(f"scenario {name}: {started.get('error')}")
            state = {"done": False}

            def finished() -> bool:
                if life.ticks % 10 == 0:
                    state.update(life.admin.scenario_result())
                return bool(state["done"])

            self._live(limit, until=finished)
            state = life.admin.scenario_result()
            result, done = {k: v for k, v in state.items() if k not in ("done", "so_far")}, state["done"]
        if not done:
            raise StepFailed(f"scenario {name} did not finish within {timeout:.0f} world seconds")
        result = json.loads(json.dumps(result, default=str))
        if ask and result.get("probes"):
            life.ask(result["probes"])
        data = {"name": name, "args": args, "live": False, "fork": True, "asked": bool(ask),
                "result": result, "summary": _summary(result)}
        self.write("scenario", data)
        return data

    def household(self, protocol, step, why: str = "") -> Dict[str, Any]:
        """The household's mode in the fork's world: its people, in this process (the
        reference world), or its admin message (a world served for it)."""
        life = self.life
        data = _household(life.world if life.kind == "reference" else life.admin, protocol, step, fork=True,
                          why=why)
        self.write("household", data)
        return data

    def perturb(self, kind: str, stream: str, strength: float, ticks=None, seconds=None, seed: int = 0) -> None:
        """Plant a perturbation in the forked life (``ForkLife.perturb``) and write its
        ``begin`` row, saying whether the brain was trained to notice that kind and which
        streams it has."""
        data = self.life.perturb(kind, stream, strength, _ticks(seconds, ticks), seed)
        from brain.eval.awareness import trained_kinds

        data.update(phase="begin", trained=kind in trained_kinds(self.life.cfg),
                    streams_present=list(self._streams()))
        self.write("perturbation", data)

    def _streams(self):
        from brain.eval.perturbation import streams_of

        return streams_of(self.life.cfg)

    def measure(self, name: str, args: Dict[str, Any], seed: int = 0) -> Dict[str, Any]:
        """Run measure ``name`` on the forked life (``brain/research/batteries.py``), its
        temporary files in the run's scratch folder, and write the ``measure`` row (also
        handed to ``deliver`` when given). Refused once the house's clock is past ``until``,
        so the night is never competed with."""
        from .batteries import Context, measure

        if self.until is not None and _house_wall() >= self.until:
            raise StepFailed(f"not measuring {name}: it is past {self.until:%H:%M}, and the night "
                             f"must not be competed with")
        life = self.life
        life.stop_perturbation(f"measure {name}")
        corpora = Path(self.corpora) if self.corpora else None
        with _scratch(self.run.scratch):
            data = measure(name, Context(life.living.mind, seed=seed, corpora=corpora, forked=True), args)
        data.update(fork=True, provenance=self.experiment.provenance(),
                    protocol=self.protocol.ident if self.protocol else "")
        self.write("measure", data)
        if self.deliver is not None:
            self.deliver("measure", data)
        return data

    def close(self) -> None:
        """End the run: close the forked life, a Godot world and the record, verify the
        record, then finish (``_finish``). Each is done whatever the one before raised (a
        forked life that fails to close must not leave its Godot world running, nor the
        record open); the first error is raised again once all are done."""
        failed: List[BaseException] = []

        def attempt(work: Callable[[], None]) -> None:
            try:
                work()
            except BaseException as error:  # noqa: BLE001 — every part is closed; the first is raised
                failed.append(error)

        life, self.life = self.life, None
        godot, self.godot = self.godot, None
        if life is not None:
            attempt(life.close)
        if godot is not None:
            attempt(godot.stop)
        if self.record is not None and not self.record.closed:
            attempt(self.record.close)
        if self.record is not None:
            def verified() -> None:
                self._verdict = verify(self.experiment.research)
                self.verified = self._verdict.describe()
            attempt(verified)
        self._finish()
        if failed:
            raise failed[0]

    def _finish(self) -> None:
        """The run is over: its line in ``summary.json``; its record to the research side
        (with a record's writer); then, once its rows are safe (``rows_safe``), the copy
        it lived in goes — for a fork made for one run that is the whole copy of the life;
        a kept fork keeps ``fork/``, and only the newest ``keep_forks`` kept forks keep
        theirs (``fork.prune``). Never raises: the run's outcome stands."""
        if self._finished:
            return
        if self.run is None:                      # nothing ran on it (refused before it began)
            experiment = self.experiment
            if not experiment.keep and experiment.kept and not int(experiment.info.get("runs") or 0) \
                    and not experiment.running():
                self._finished = True
                freed = experiment.free()
                self.log(f"[fork] nothing ran on it: its copy of the life is deleted ({freed / 1e6:.1f} MB)")
            return
        self._finished = True
        protocol = self.protocol
        entry = {"protocol": getattr(protocol, "ident", ""), "world": self.world_kind,
                 "seed": getattr(protocol, "seed", None), "verified": self.verified}
        if self._verdict is not None:
            entry.update(rows=self._verdict.rows, head=self._verdict.head)
        try:
            self.experiment.finish_run(self.run, entry, remove=False)
        except OSError as error:
            self.log(f"[fork] the run's line in summary.json was not written: {error}")
        from .recorder import RECORDER_ERRORS, writer_socket

        where = writer_socket(self.deposit_to) if self.deposit_to != "" else None
        if where and self._verdict is not None:
            from .fork import deposit

            try:
                self.deposited = deposit(self.experiment, where, log=self.log)
            except (ValueError, OSError, *RECORDER_ERRORS) as error:
                self.deposited = {"error": str(error)}
                self.log(f"[fork] its record did not reach the research side ({error}); send it again as "
                         f"the life's account: python -m brain.research.fork --experiments "
                         f"{self.experiment.root.parent} deposit {self.experiment.id}")
        safe, why = self.rows_safe(bool(where))
        try:
            if self.experiment.keep:              # its fork/ stays; the run's working copy goes
                shutil.rmtree(self.run.root, ignore_errors=True)
            elif safe:
                freed = self.experiment.free()
                self.log(f"[fork] its rows are safe ({why}): the copy of the life it lived in is deleted "
                         f"({freed / 1e6:.1f} MB); its record and results stay in {self.experiment.root}")
            else:
                self.experiment.note(copy_kept=why)
                self.log(f"[fork] the copy of the life it lived in is kept ({self.run.root}): {why}. "
                         f"python -m brain.research.fork prune frees it")
        except OSError as error:
            self.log(f"[fork] the copy of the life in {self.run.root} was not removed: {error}")
        if self.keep_forks is not None:
            from .fork import prune

            try:
                prune(self.experiment.root.parent, self.keep_forks, log=self.log)
            except OSError as error:
                self.log(f"[fork] old copies of the life were not freed: {error}")

    def rows_safe(self, through_writer: bool) -> Tuple[bool, str]:
        """Whether the run's rows are safe without its copy of the life, and how (or why
        not): its record verifies and holds them, and — when there is a record's writer
        to deposit through — the writer kept it with that very head."""
        verdict = self._verdict
        if verdict is None:
            return False, "its record was not verified"
        if not verdict.ok:
            return False, f"its record does not verify ({verdict.describe()})"
        if not verdict.rows:
            return False, "its record holds no rows"
        if through_writer:
            went = self.deposited or {}
            if went.get("head") != verdict.head:
                return False, ("its record did not reach the research side ("
                               + (went.get("error") or "the writer kept another head") + ")")
            return True, f"{verdict.rows} rows, deposited with head {str(verdict.head)[:12]}"
        return True, f"{verdict.rows} rows, verified in {self.experiment.research}"


# ------------------------------------------------------------------ on the live life
#: The steps that speak to the life's world with its admin token.
WORLD_STEPS = ("say", "scenario", "household")


class LiveTarget:
    """A protocol on the running life: its research API, its world's admin messages, and
    measures on a fork of its newest checkpoint. The world's connection, which holds the
    admin token, is closed and the token let go once the protocol's last step that speaks
    to the world has run and the household is as on any day (``_done_with_world``): before
    what follows, a measure on a fork of the life, whose own code runs in this process."""

    mode = "live"

    def __init__(self, client, world=None, source: Optional[Source] = None,
                 experiments: Optional[Path] = None, device: str = "cpu",
                 corpora: Optional[Path] = None, log: Callable[[str], None] = print,
                 poll: float = POLL_SECONDS, save_timeout: float = SAVE_SECONDS):
        self.client, self.world, self.source = client, world, source
        self.save_timeout = float(save_timeout)
        self.experiments, self.device, self.corpora, self.log = experiments, device, corpora, log
        self.measurer: Optional[ForkTarget] = None
        self.verified = ""
        self.protocol = None
        self.sid = ""
        self.poll = float(poll)
        self.household_mode = ""                # the mode this protocol last set ("": none)

    def problems(self, protocol) -> List[str]:
        """What the live life cannot be asked for ``protocol``, said before anything runs."""
        out = []
        if self.world is None and (protocol.uses("say") or protocol.uses("scenario") or protocol.uses("household")):
            out.append("its say, scenario and household steps need the life's world: --live-world "
                       "ws://worldpc:8800 and its admin token (--admin-token-file, or $WORLD_ADMIN_TOKEN)")
        if self.source is None and protocol.uses("measure"):
            out.append("its measures run on a fork of the life's newest checkpoint: give --checkpoint (it "
                       "must exist here: run it on the life's machine)")
        return out

    experiment_id = property(lambda self: self.measurer.experiment.id if self.measurer else "")
    run_number = property(lambda self: self.measurer.run_number if self.measurer else 0)
    record_place = property(lambda self: f"{self.client.base} (the life's record)")

    def open(self, protocol) -> None:
        """Check that the life's research API answers with this token, and greet its world
        when the protocol has steps that speak to it."""
        self.protocol = protocol
        head = self.client.head()                       # the life answers, the token is right
        self.log(f"[live] the life's record is at seq {head.get('seq')}")
        if self.world is not None and (protocol.uses("scenario") or protocol.uses("say")
                                       or protocol.uses("household")):
            self.world.hello()

    def write(self, kind: str, data: Dict[str, Any], who: str = "") -> Dict[str, Any]:
        """Write a row into the life's record through its research API; the row."""
        return self.client.row(kind, data, who=who)

    def step_row(self, protocol, step) -> None:
        """The ``protocol.step`` row for ``step``, after letting the world go if no later
        step needs it (``_done_with_world``)."""
        self._done_with_world(protocol, step)
        self.write("protocol.step", _step_data(protocol, step), who=str(step.get("who", "")))

    def _done_with_world(self, protocol, step) -> None:
        """Before ``step``: past the last step that speaks to the world, with the household
        as on any day (else a stop would need the token to put it back), close the world's
        connection and let its admin token go (lent or yours: docs/operations.md, section 7)."""
        if self.world is None or step.do in WORLD_STEPS or self.household_mode not in ("", "normal"):
            return
        if step.index <= max((s.index for s in protocol.steps if s.do in WORLD_STEPS), default=-1):
            return
        world, self.world = self.world, None
        try:
            world.close()
        except Exception:  # noqa: BLE001 — it is let go either way
            pass
        if hasattr(world, "admin_token"):
            world.admin_token = ""
        self.log(f"[live] no step from {step.index} on speaks to the world: its connection is closed and its "
                 f"admin token let go")

    def begin(self, protocol, step) -> str:
        """Open the protocol's session in the life's record through its research API; its
        id."""
        # A protocol that froze day learning says so in its session's meta: the life holds its day
        # learning still while the session is open (live_in_world.py, brain/day_learning.py).
        frozen = {"day_learning": False} if protocol.day_learning is False else None
        self.sid = self.client.begin(str(step.get("title")), protocol=protocol.ident,
                                     participants=protocol.participants, learn=protocol.learn,
                                     notes=str(step.get("notes", "")), live=True, meta=frozen)
        return self.sid

    def end(self, sid: str, reason: str) -> None:
        """Close the session in the life's record with ``reason``."""
        self.client.end(sid, reason)
        self.sid = ""

    def check(self, sid: str = "") -> None:
        """``SessionEnded`` if the life's record says the session was ended from outside
        (a welfare rule ended it: reason ``welfare``; or someone ended it by hand)."""
        sid = sid or self.sid
        if not sid:
            return
        info = self.client.session(sid)
        if info is None or info.get("ended") is not None:
            self.sid = ""
            raise SessionEnded(sid, (info or {}).get("end_reason") or "ended")

    def _sleep(self, seconds: float) -> None:
        """Real seconds, looking every ``poll`` seconds whether the session is still open."""
        deadline = time.monotonic() + max(float(seconds), 0.0)
        while True:
            self.check()
            left = deadline - time.monotonic()
            if left <= 0:
                return
            time.sleep(min(left, self.poll))

    def mark(self, label: str, note: str, who: str) -> None:
        """A marker in the life's record (``POST /api/research/markers``)."""
        self.client.mark(label, note, who)

    def wait(self, seconds=None, ticks=None) -> None:
        """Wait real seconds (``ticks`` converted at the world's tick), looking whether the
        session was ended."""
        self._sleep(float(seconds) if seconds else int(ticks) * TICK_SECONDS)

    def _world(self):
        if self.world is None:
            raise StepFailed("this step needs the life's world: --live-world ws://worldpc:8800 and its "
                             "admin token (--admin-token-file or $WORLD_ADMIN_TOKEN)")
        return self.world

    def say(self, who: str, text: str, reply: bool = True, timeout: float = 30.0,
            leave: bool = False) -> Optional[str]:
        """``who`` says ``text`` in the life's world (its admin message ``say_as``). The
        life answers in its own record, so nothing is returned; with ``reply`` the protocol
        waits up to 30 s for it."""
        if not self._world().say_as(who, text):
            raise StepFailed(f"{who} is not in the life's world: a researcher who visits says it "
                             f"themselves (a prompt step), or joins first")
        if reply:
            self._sleep(min(float(timeout), 30.0))         # its answer is in the life's record
        return None

    def scenario(self, name: str, args: Dict[str, Any], ask: bool = True, timeout: float = 900.0,
                 seed: int = 0) -> Dict[str, Any]:
        """Start scenario ``name`` in the life's world and wait, at most ``timeout`` real
        seconds, for it to finish (a session ended meanwhile ends the wait); the
        ``scenario`` row written and its data returned. The life is not asked its questions
        here: ``asked`` is false."""
        world = self._world()
        started = world.scenario(name, **args)
        if started.get("ok") is False:
            raise StepFailed(f"scenario {name}: {started.get('error')}")
        deadline = time.monotonic() + float(timeout)
        state = world.scenario_result()
        while not state.get("done") and time.monotonic() < deadline:
            self._sleep(1.0)                    # a welfare stop ends the wait (the world plays on)
            state = world.scenario_result()
        if not state.get("done"):
            raise StepFailed(f"scenario {name} did not finish within {timeout:.0f} s")
        result = {k: v for k, v in state.items() if k not in ("done", "so_far")}
        data = {"name": name, "args": args, "live": True, "fork": False, "asked": False,
                "result": result, "summary": _summary(result)}
        self.write("scenario", data)
        return data

    def household(self, protocol, step, why: str = "") -> Dict[str, Any]:
        """The life's household, through its world's admin message (the admin token)."""
        data = _household(self._world(), protocol, step, fork=False, why=why)
        self.household_mode = str(step.get("mode") or "")
        self.write("household", data)
        return data

    def perturb(self, *_, **__) -> None:
        """Refused: a live protocol cannot perturb the life (``StepFailed``)."""
        raise StepFailed("a live protocol cannot perturb (run it with --fork)")

    def measure(self, name: str, args: Dict[str, Any], seed: int = 0) -> Dict[str, Any]:
        """Run measure ``name`` on a fork of the life's newest checkpoint. The first measure
        asks the life to save itself and makes that fork (an experiment hosting
        ``_MEASURE_HOST``); every row is also delivered into the life's record through its
        research API."""
        if self.measurer is None:
            if self.source is None:
                raise StepFailed("a measure in a live protocol runs on a fork of the life's newest "
                                 "checkpoint: give --checkpoint (on the life's machine)")
            from .protocol import parse

            # The life saves itself first (its research API, which this protocol speaks to
            # already), so its measures are of its present.
            experiment = Experiment.create(self.source, self.experiments,
                                           label=f"{self.protocol.name}-measures", log=self.log,
                                           snapshot=life_snapshot(self.client, self.save_timeout, self.log))
            self.measurer = ForkTarget(experiment, device=self.device, corpora=self.corpora, log=self.log,
                                       deliver=lambda kind, data: self.write(kind, data))
            self.measurer.open(parse(_MEASURE_HOST, "measures"))
            self.measurer.protocol = self.protocol         # its rows name the live protocol
        return self.measurer.measure(name, args, seed)

    def close(self) -> None:
        """Close the fork the measures ran on, note the life's record head, and close the
        world's connection."""
        if self.measurer is not None:
            self.measurer.close()
        try:
            head = self.client.head()
            self.verified = f"head seq {head.get('seq')}"
        except Exception as error:  # noqa: BLE001
            self.verified = f"head not read: {error}"
        if self.world is not None:
            self.world.close()


#: The fork a live protocol's measures run on is lived by this (its rows stay in the fork).
_MEASURE_HOST = """
[protocol]
name = "measures"
version = "1"
description = "Hosts the measures of a live protocol on a fork of the newest checkpoint."
learn = false
[[steps]]
do = "begin"
title = "measures"
[[steps]]
do = "end"
"""


# ------------------------------------------------------------------ from the command line
def _source(args) -> Source:
    return Source.of(args.checkpoint, args.state, args.journal, args.workspace)


def _snapshot_of(args, log=print) -> Dict[str, Any]:
    """Ask the running life (``--life``, with the research token) to save before its fork
    is copied, waiting ``--save-timeout`` seconds (``life_snapshot``)."""
    from .client import token_from

    timeout = float(getattr(args, "save_timeout", SAVE_SECONDS))
    if timeout <= 0:
        return {"how": LAST_SAVE, "why": "not asked (--save-timeout 0)"}
    try:
        token = token_from(getattr(args, "token_file", None), getattr(args, "token", "") or "")
    except (OSError, ValueError):
        token = ""
    return life_snapshot(_client_for(getattr(args, "life", "") or "", token, timeout, log), timeout, log)


def fork_target(args, protocol) -> ForkTarget:
    """The ``ForkTarget`` the command line asks for: the experiment ``--experiment`` names,
    or a new one made from ``--checkpoint`` (the life asked to save first), and the admin
    token of a served world when ``--fork-world`` is one."""
    if args.experiment:
        experiment = Experiment.open(args.experiment, args.experiments)
    else:
        experiment = Experiment.create(_source(args), args.experiments, label=protocol.name,
                                       keep=bool(getattr(args, "keep", False) or protocol.keep),
                                       trains=protocol.trains, snapshot=_snapshot_of(args))
    token = ""
    if str(args.fork_world).startswith("ws"):
        from world.home_network import check_url
        from world.realistic_client import admin_token_from

        check_url(args.fork_world, "fork's world")
        token = admin_token_from(args.fork_admin_token_file)
    return ForkTarget(experiment, world=args.fork_world, device=args.device, library=args.library,
                      corpora=args.corpora, admin_token=token, owner=args.owner,
                      keep_forks=getattr(args, "keep_forks", KEEP_FORKS),
                      deposit_to=getattr(args, "record_socket", None))


def take_lent(path: os.PathLike) -> str:
    """The owner's admin token, lent for one live run as the life's account
    (``--lent-admin-token-file``; docs/operations.md, section 7): read once and deleted at
    once. It must be this account's own file that no one else may read (0600 or 0400, not
    a link), as ``deploy/as_life.py`` writes it. Not the environment, as before: every
    process of the account reads a process's environment for as long as it runs, the life
    included, and it cannot be taken back. ``ValueError`` if it is not lent so; deleted all
    the same where it can be, but for what looks like the owner's own copy."""
    path = Path(path)
    if path.name in ("world-admin-token", ".admin-token"):
        raise ValueError(f"{path} looks like the owner's own copy of the admin token, which taking a lent "
                         f"one deletes: lend a copy (docs/operations.md, section 7)")
    problem, token = "", ""
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    except OSError as error:
        problem = "it is a link" if path.is_symlink() else f"it could not be read ({error.strerror or error})"
    else:
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                problem = "it is not a plain file"
            elif info.st_uid != os.geteuid():
                problem = (f"it is uid {info.st_uid}'s, not this account's (uid {os.geteuid()}), which runs "
                           f"the protocol")
            elif info.st_mode & 0o077:
                problem = f"its mode is {stat.S_IMODE(info.st_mode):04o}: others could read it (0600)"
            else:
                token = os.read(fd, 4096).decode("utf-8", "replace").strip()
        finally:
            os.close(fd)
    try:
        path.unlink()
        gone = True
    except OSError:
        gone = not os.path.lexists(path)
    if problem or not token:
        raise ValueError(f"the lent admin token {path} was not taken: {problem or 'it is empty'}"
                         + ("; it was deleted" if gone else "; delete it"))
    return token


def live_target(args) -> LiveTarget:
    """The ``LiveTarget`` the command line asks for: the life's research API, its world
    (with a lent admin token when one is given, taken and deleted first, else the admin
    token file) and, when the checkpoint is on this machine, the source its measures fork
    from."""
    from .client import ResearchClient, token_from

    lent = None
    if getattr(args, "lent_admin_token_file", None) is not None:
        from .protocol import ProtocolError

        try:                                # taken first: deleted whatever happens next
            lent = take_lent(args.lent_admin_token_file)
        except ValueError as error:
            raise ProtocolError([str(error)]) from None
    client = ResearchClient(args.life, token_from(args.token_file, args.token))
    world = None
    if args.live_world:
        from world.home_network import check_url
        from world.realistic_client import RealisticWorld, admin_token_from

        check_url(args.live_world if "://" in args.live_world else f"ws://{args.live_world}", "life's world")
        token = lent if lent is not None else admin_token_from(args.admin_token_file)
        world = RealisticWorld(args.live_world, admin_token=token, timeout=60)
    lent = None
    source = _source(args) if Path(args.checkpoint).exists() else None
    return LiveTarget(client, world, source, args.experiments, args.device, args.corpora,
                      save_timeout=float(getattr(args, "save_timeout", SAVE_SECONDS)))


# ------------------------------------------------------------------ development over time
class Deliverer:
    """Measure rows into the LIVE record: through the life's research API when it answers,
    else directly into its record when no one holds it (the life is not running), each
    exactly once (``__call__``)."""

    def __init__(self, life: str, token: str, record: Path, log=print):
        self.life, self.token, self.record, self.log = life, token, Path(record), log
        self.client = None
        self.delivered: List[str] = []
        if life:
            from .client import ResearchClient

            try:
                self.client = ResearchClient(life, token, timeout=30)
            except ValueError as error:          # not on the home network: never
                raise SystemExit(str(error)) from None

    def __call__(self, kind: str, data: Dict[str, Any]) -> None:
        """Deliver one row, exactly once: it carries one id on every road it takes (the
        life's API, then the record directly), and the record writes an id once
        (``record.ResearchRecord.event``): a life that wrote it and did not answer (a
        timeout) is not given a second copy by the road round it."""
        import secrets

        from .client import ResearchAPIError

        request = secrets.token_hex(16)
        if self.client is not None:
            try:
                self.client.row(kind, data, request=request)
                self.delivered.append(f"{data.get('name')} via the life's API")
                return
            except ResearchAPIError as error:
                if error.status:                 # the life answered, and refused: do not go round it
                    raise
                self.log(f"[battery] the life did not answer ({error}); writing its record directly")
        from .recorder import RECORDER_ERRORS, open_writer

        try:
            with open_writer(self.record) as record:     # the writer process's, when there is one
                record.event(kind, data, request=request)
        except RecordLocked:
            raise StepFailed(f"the life holds {self.record} but its API did not answer: the measure "
                             f"stays in the experiment's record only") from None
        except RECORDER_ERRORS as error:
            raise StepFailed(f"the record's writer did not take the measure ({error}): it stays in "
                             f"the experiment's record only") from None
        self.delivered.append(f"{data.get('name')} into {self.record}")


def battery_protocol(names) -> str:
    """The text of a protocol that runs measures ``names`` in one session, for a battery
    that is not the standard one."""
    steps = "\n".join(f'[[steps]]\ndo = "measure"\nname = "{name}"\n' for name in names)
    return ("[protocol]\nname = \"standard-battery\"\nversion = \"1\"\n"
            "description = \"The standard battery on a fork of the newest checkpoint.\"\nlearn = false\n"
            "[[steps]]\ndo = \"begin\"\ntitle = \"The standard battery\"\n"
            f"{steps}[[steps]]\ndo = \"end\"\n")


def battery_command(args) -> int:
    """``python -m brain.research.protocol battery``: the standard battery on a fork of the
    newest checkpoint, each measure row also written into the life's record. Never inside
    the night window, never while a training run writes the checkpoint."""
    from brain.agency.night import Window

    from .batteries import STANDARD
    from .client import token_from
    from .protocol import PROTOCOLS, load, parse, run

    window = Window.parse(args.window)
    if window.contains(_house_wall()):
        print(f"[battery] not now: inside the night window {window}")
        return 0
    try:
        from brain.agency.sleep import training_on

        busy = training_on(args.checkpoint)
    except Exception:  # noqa: BLE001
        busy = None
    if busy is not None:
        print(f"[battery] not now: pid {busy.pid} is training {args.checkpoint}")
        return 0
    names = args.only or list(STANDARD)
    standard = PROTOCOLS / "standard-battery.toml"
    protocol = (load(standard, mode="fork") if not args.only and standard.exists()
                else parse(battery_protocol(names), "battery", mode="fork"))
    protocol.seed = int(args.seed)
    token = token_from(args.token_file, args.token) if args.life else ""
    deliver = Deliverer(args.life, token, args.record)
    now = _house_wall()                   # --until is on the house's clock, as the night is
    hours, minutes = (int(v) for v in args.until.split(":"))
    until = now.replace(hour=hours, minute=minutes, second=0, microsecond=0)
    if until <= now:
        until += dt.timedelta(days=1)
    import torch

    threads = torch.get_num_threads()
    if args.threads:
        torch.set_num_threads(int(args.threads))
    timeout = float(getattr(args, "save_timeout", SAVE_SECONDS))
    snapshot = (life_snapshot(deliver.client, timeout) if timeout > 0
                else {"how": LAST_SAVE, "why": "not asked (--save-timeout 0)"})
    experiment = Experiment.create(_source(args), args.experiments, label="battery", snapshot=snapshot)
    target = ForkTarget(experiment, device=args.device, corpora=args.corpora, deliver=deliver, until=until,
                        owner=args.owner, keep_forks=None, deposit_to="")   # its measures are in the life's record
    from .client import ResearchAPIError

    try:
        outcome = run(protocol, target, confirm=None)
    except (StepFailed, ResearchAPIError) as error:
        print(f"[battery] stopped: {error}")
        print("[battery] delivered: " + (", ".join(deliver.delivered) or "nothing"))
        return 1
    finally:
        torch.set_num_threads(threads)
        target.close()                    # its copy goes once its rows are safe (closed already if it ran)
        _prune(args.experiments, "battery-", int(args.keep))
    print("\n".join(outcome.lines()))
    print("[battery] delivered: " + (", ".join(deliver.delivered) or "nothing"))
    return 0


def _prune(root: Path, prefix: str, keep: int) -> None:
    """Only the newest ``keep`` of these experiments stay (each is a record by now: its copy of
    the life was freed when its rows were safe); ``keep`` 0 or less keeps every one, as the
    owner's rule asks (docs/data.md): a battery's record holds what each measure heard and
    said, which the life's record holds only the results of."""
    if keep <= 0:
        return
    def created(path: Path) -> float:
        try:
            return float(json.loads((path / "experiment.json").read_text()).get("created_t") or 0.0)
        except (OSError, ValueError):
            return 0.0

    found = sorted((p for p in Path(root).glob(prefix + "*") if (p / "experiment.json").exists()),
                   key=lambda p: (created(p), p.stat().st_mtime))
    for old in found[:-keep]:
        shutil.rmtree(old, ignore_errors=True)
