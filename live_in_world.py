"""Entry point: the being lives in a world — in real time, or accelerated as its life.

    # real time: it lives there; visit it in the world and talk to it; /mind shows it
    python live_in_world.py --world fake --checkpoint checkpoints/brain.pt --port 8080
    python live_in_world.py --world inprocess ...       # the reference world, this process
    python live_in_world.py --world ws://host:8800/ws   # a world served elsewhere
                                                        # (python -m world.server)
    python live_in_world.py --world robot:world/robot/sim.toml   # a robot body (docs/robot.md);
                                                        # its self-change waits for you

    # accelerated: headless worlds, its life lived as fast as it can be, and learned from
    python live_in_world.py --world fake --accelerated 20000 --beings 4 \\
        --checkpoint checkpoints/brain.pt --modalities text,scene

A brain lives in a world only with a body: the ``scene`` modality (``--modalities
text,scene``, ``text,hearing,scene`` or ``text,hearing,vision,scene`` — with vision it
also sees the world's rendered view). A checkpoint without it gains a body here
(its core kept, the scene and motor cortices new — said plainly).

**Real time.** Every tick (``world.api.TICK_SECONDS``) it perceives the world through
the whole brain — what it sees, hears and feels of its body — and its motor cortex acts.
When someone speaks to it, the self decides how to answer (the Mind: consult, ask,
think, report — as in ``talk.py``) and the answer is said aloud in the world. Between
01:00 and 05:00 in the house's local time (``--window``) it goes to bed, sleeps, and the night runs:
the day's diary written, the day relived, then consolidation, practice, new connections,
tuning and improving itself where it measures weakest (``brain/embodiment/night.py``,
``brain/agency/improve.py``; ``--self-change``, ``--self-approve-tools``, ``--voice`` and
``--code-writer`` are the owner's settings for that, as for ``night.py``); it wakes after and gets up. Typed lines: ``/embodied``
runs the embodied self-awareness measures; ``/how`` how it is; ``/improve-status`` what
its nights aimed at to improve it; anything else is said to it (in the fake world, by
its person).

**Its name.** None is written into it: ``--name`` gives one; without, it has no name
yet and lives under a handle no one calls it by, until its owner (``--owner``, the
visitor's name in the world) says "your name is ..." where it can hear — it keeps that
(``brain/embodiment/identity.py``). **Sight** from a rendered world goes, with borrowed
senses, to the feature hosts as raw frames (``--feature-hosts``; this machine encodes
only with ``--encode-on-coordinator``). ``--night-minutes`` compresses a night into that
many real minutes (an accelerated day's night; tests). ``run_life.py`` grows it up:
accelerated days in the fast reference world, then real time in the realistic one.

**Accelerated** (``--accelerated STEPS``): ``--beings`` headless worlds, one being each,
living ``sequence_length`` ticks then learning from them, step after step, with a
caregiver guiding it early in life (``--guidance``). Saved every ``--save-every`` steps.

**The research record** (real time; ``docs/research/capture.md``): everything it heard,
said and did, what happened to it, its inside sampled ``--research-state-hz`` times a
second, its nights, its changes to itself and its tools go into ``--research-root``
(``research/`` beside the checkpoints; ``--no-research`` for none), and the page on
``--port`` serves the research API (token in ``research/.token``, home network only).
While a research session that asked not to be learned from is open, what it lives is
recorded and remembered but kept out of its nights.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import copy
import dataclasses
import datetime as dt
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence



# ------------------------------------------------------------------ worlds
def world_factory(spec: str, cfg, seed: int = 0, realtime: bool = False, body: Optional[str] = None,
                  house=None) -> Callable[[int], object]:
    """``fake`` (``brain/embodiment/fake_world.py``), ``inprocess`` (the reference world,
    ``world.World``: its time of day the machine's clock when living in real time), or a
    world served elsewhere (``ws://host:8800/ws``, through ``world.client.RemoteWorld``).
    Returns a function of an index (each being of an accelerated life gets its own
    world). ``body``: the body it lives in (``--body``; ``world/bodies``)."""
    depth = "depth" in cfg.modalities              # API 3: a depth image beside the view
    renders = "vision" in cfg.modalities or depth
    sensors = getattr(cfg, "body_sensors", "") or None
    if spec == "fake":
        from brain.embodiment.fake_world import FakeWorld

        return lambda i: FakeWorld(seed=seed + i, render=renders, depth=depth)
    if spec.startswith("robot:"):
        # A robot body (world/robot/, docs/robot.md): the bridge, its hard safety layer
        # and a driver, from the driver configuration named after "robot:" — or, the robot
        # role's (./hbp), served beside the life on the socket named there (world/robot/serve.py).
        from world.robot.remote import RemoteRobot, is_served

        if is_served(spec[len("robot:"):]):
            return lambda i: RemoteRobot(spec[len("robot:"):], view_size=max(cfg.image_size, 64) if renders else 0,
                                         depth=depth, audio="hearing" in cfg.modalities, body=body)
        from world.robot import RobotWorld

        config = spec[len("robot:"):]
        return lambda i: RobotWorld.from_config(config, view_size=max(cfg.image_size, 64) if renders else 0,
                                                audio="hearing" in cfg.modalities, index=i, seed=seed,
                                                realtime=realtime, depth=depth, sensors=sensors,
                                                body=body)       # API 3: its depth and sensors
    if spec == "inprocess":
        try:
            from world import World          # the reference world
        except ImportError as error:
            raise SystemExit(f"--world inprocess needs world.World ({error}); "
                             f"use --world fake") from error
        from world.voices import from_env              # the household's voices ($HBP_VOICES_URL)

        voices = from_env()
        if house is not None and (house.home or house.vary):  # docs/houses.md: a home, or varied
            from world.homes import household_for, place_for

            return lambda i: _construct(World, seed=seed + i, clock="real" if realtime else "sim",
                                        eyes=renders, view_size=max(cfg.image_size, 64),
                                        place=place_for(house.home, house.vary, house.vary_seed + i,
                                                        house.vary_level),
                                        people=household_for(house.home), body=body,
                                        sensors=sensors, depth=depth, voices=voices)
        return lambda i: _construct(World, seed=seed + i, clock="real" if realtime else "sim",
                                    eyes=renders, view_size=max(cfg.image_size, 64), body=body,
                                    sensors=sensors, depth=depth, voices=voices)
    try:
        # A world served elsewhere — the realistic world (Godot) or the reference server,
        # which speak one protocol. Its client reconnects and takes the body back.
        from world.realistic_client import RealisticWorld
    except ImportError as error:
        raise SystemExit(f"--world {spec}: no world.realistic_client to reach it ({error}); "
                         f"use --world fake or --world inprocess") from error
    return lambda i: _construct(RealisticWorld, url=spec,
                                view_size=max(cfg.image_size, 64) if renders else 0,
                                audio="hearing" in cfg.modalities, timeout=120.0, body=body,
                                depth=depth, sensors=sensors)


def held_admin_token(args) -> str:
    """The world's admin token, only if the owner gave the life one (``--admin-token``,
    ``--admin-token-file``) — never from the environment or the world PC's own file. The
    life lives with its being token (``--being-token-file``): it makes no admin call of its
    own (docs/security-review.md, H1 and H5), so holding the owner's key is a warning."""
    from world.realistic_client import admin_token_from

    given = getattr(args, "admin_token", "") or ""
    path = getattr(args, "admin_token_file", None)
    if not given and not path:
        return ""
    try:
        token = admin_token_from(path, token=given)
    except OSError as error:                  # a copy taken back (deploy/accounts.sh): it lives on without
        print(f"[world] the admin token file {path} cannot be read ({type(error).__name__}); the life "
              f"joins with its being token alone, as it should (leave --admin-token-file out)", flush=True)
        return ""
    if token:
        print("[world] WARNING: this life holds the world's admin token. It needs only its being "
              "token (--being-token-file): leave --admin-token(-file) out (docs/setup.md).", flush=True)
    return token


def body_option(args) -> Dict[str, str]:
    """``{"body": NAME}`` when ``--body`` was given, else nothing (``world/bodies``)."""
    body = getattr(args, "body", None)
    return {"body": body} if body else {}


def asked_body(args) -> str:
    """The body it is to live in: ``--body``, else the reference body (``world/bodies``: human_adult)."""
    from brain.embodiment import bodies

    return getattr(args, "body", None) or bodies.DEFAULT


def in_its_body(args, record) -> None:
    """A life that has lived lives on only in the body its checkpoint records (``record``: its ``body``;
    none for one that never changed body, which lived in the human body: change_body.body_of). Without
    ``--body`` it lives in that one (``args.body`` is set to it: a fork, a test); another asked for is
    refused before anything of it runs: a change of body is recorded and checked first (``./hbp up``
    makes it, as ``python -m brain.embodiment.change_body`` does)."""
    from brain.embodiment import bodies
    from brain.embodiment.change_body import body_of

    recorded = body_of({"body": record}).name
    if not getattr(args, "body", None):
        args.body = recorded if recorded != bodies.DEFAULT else None
        return
    asked = asked_body(args)
    if recorded != asked:
        raise SystemExit(f"Its brain is in the {recorded} body (its checkpoint's record), and it was asked to live in "
                         f"the {asked} body: a change of body is recorded and checked first (./hbp up makes it; or "
                         f"python -m brain.embodiment.change_body --checkpoint {args.checkpoint} --to {asked}). "
                         "It was not started.")


def keep_body(trainer, args, lived: bool) -> None:
    """The body a trainer's checkpoint keeps: for a brain that has lived, the one it records, which must
    be the one it lives in (``in_its_body``); a newborn's is the one it is born in, kept when that is not
    the human body (a checkpoint without a record lived in that one)."""
    from brain.embodiment import bodies

    if lived:
        in_its_body(args, getattr(trainer, "body_record", None))
    elif asked_body(args) != bodies.DEFAULT and not getattr(trainer, "body_record", None):
        trainer.body_record = bodies.load(asked_body(args)).as_dict()


def _construct(kind, **options):
    """``kind(**options)`` with only the options its signature takes."""
    import inspect

    try:
        accepted = inspect.signature(kind).parameters
    except (TypeError, ValueError):
        return kind()
    if any(p.kind == p.VAR_KEYWORD for p in accepted.values()):
        return kind(**options)
    return kind(**{k: v for k, v in options.items() if k in accepted})


def embodied_config(args):
    """The brain's settings for a life in a world: the checkpoint's own, or for a new life the
    preset's with its teacher and that teacher's vocabulary; given a body (the scene modality), and told
    so, when it was made without one."""
    from brain import modalities
    from brain.cli import load_config

    # A new life takes its preset's teacher (``brain/teachers.py``; on the Spark, served by
    # the GPU PC) and that teacher's vocabulary, as the trainers do: without one a brain
    # that inherits language has no vocabulary to speak, and its nights nothing to
    # distil. A life that already has a brain keeps its own (its sidecar).
    vocabulary = Path(args.checkpoint).parent / "vocabulary.json"
    cfg = load_config(args.checkpoint, args.set, args.preset,
                      teacher=getattr(args, "teacher", None) or "auto",
                      vocabulary=vocabulary if vocabulary.exists() else None,
                      born_with=getattr(args, "born_with", None))
    if not modalities.embodied(cfg):
        made = ",".join(modalities.present(cfg)) + ",scene"
        print(f"This brain was made with {modalities.text(modalities.present(cfg))}; to live "
              f"in a world it needs a body. It is given one: --modalities {made} (the core "
              f"is kept; the scene and motor cortices start untrained).")
        cfg = dataclasses.replace(cfg, modalities=made)
    from brain import compute                            # the CPU and offload paths' dtype and optimizer

    path = compute.parse(getattr(args, "compute", "auto"))["path"]
    adapted = compute.adapt(cfg, path)
    if adapted is not cfg:
        print(f"Computing on {compute.PATH_WORDS[path]}: weights in {adapted.param_dtype}, plain AdamW.")
    return adapted


def feature_source(args, cfg, device):
    """Borrowed senses (``senses=pretrained``): where the frozen encoders run — the feature
    hosts, as raw frames and sound (a world's view is a camera); this machine only with
    ``--encode-on-coordinator``. None for grown senses, or for a brain made without sight
    and hearing."""
    from brain import modalities

    if getattr(cfg, "senses", "grown") != "pretrained" or not modalities.senses(cfg):
        return None
    if getattr(args, "_features", None) is not None:
        # One feature port for the whole run: run_life.py's infancy opened it, and its real
        # time asks again; a second would find the port taken and leave it without senses.
        return args._features
    from brain.regionparallel.launch import start_features

    source, server = start_features(args, cfg, device, None, raw_only=True)
    if server is not None:
        args._feature_server = server            # kept open while it lives
    args._features = source
    return source


# ------------------------------------------------------------------ improving itself
def helper_settings(args):
    """The owner's settings for the helpers it writes — never its own (as in ``talk.py``
    and ``night.py``): whether it may approve them itself (only where containment holds),
    and the owner's paths a contained helper never sees."""
    repo = Path(__file__).resolve().parent
    approval = (getattr(args, "self_approve_tools", "on") or "on") == "on"
    hidden = [p for p in (Path(args.checkpoint).resolve().parent, Path(args.corpora).resolve(), repo)
              if p.exists()]
    return approval, hidden


class OneAtATime:
    """A borrowed model shared by the Mind and its night: each call to it (``generate_text``,
    ``complete``) waits for the other's to end. While its body sleeps, the night's diary
    and improve phases write with the live Mind's voice, and the page can still reach the
    Mind, so both could otherwise run the one model at once. Its own lock, not the life's:
    the body's ticks never wait for the voice."""

    def __init__(self, model, lock: Optional[threading.Lock] = None):
        self._model, self._lock = model, lock or threading.Lock()

    def __deepcopy__(self, memo):
        return self                    # one model, shared: a copy would be a second one

    def __getattr__(self, name):
        if name in ("_model", "_lock"):            # not set yet (a copy being made)
            raise AttributeError(name)
        value = getattr(self._model, name)
        if not callable(value) or name.startswith("_"):
            return value

        def in_turn(*args, **kwargs):
            with self._lock:
                return value(*args, **kwargs)
        return in_turn


def improve_night(args, trainer, journal, corpus, tuner, voice=None, episodic=None,
                  log: Callable[[str], None] = print, research=None, state=None, **common):
    """The night's ``improve`` phase (``brain/agency/improve.py``), wired as ``night.py``
    wires it: its weakest measured domain, a means chosen, kept only if the target rose
    more than a control; changes to its code only through the owner's gate
    (``--self-change``), written by the owner's code writer where ``--code-writer`` names its
    relay (``world/code_relay.py``), else by its voice. ``voice``: a model already loaded (the
    live Mind's), else ``--voice`` is loaded for it. ``research``: the record, which gets a ``selfchange``
    row for each of the gate's decisions; ``state``: the mind state its questions are
    drawn from (default ``--state``; the life passes one without what was lived in
    research sessions that asked not to be learned from)."""
    from brain.agency.improve import improve_phase
    from brain.guard.gatekeeper import connect

    if voice is None and getattr(args, "voice", ""):
        from brain.agency.build import load_instrument

        voice = load_instrument(args.voice, str(trainer.device))
    repo = Path(__file__).resolve().parent
    # Its code changes go to the gate's own process, as another account, which alone may write
    # its code (brain/guard/gatekeeper.py); without one, self-change is off and says why.
    gate = connect(repo, mode=self_change_mode(args), log=log)
    if research is not None:                                            # research
        research.watch_gate(gate)
    approval, hidden = helper_settings(args)
    return improve_phase(
        trainer, journal, corpus, episodic, trainer.self_model, checkpoint=args.checkpoint,
        state=state or args.state, workspace=getattr(args, "workspace", Path("workspace")),
        tuner=tuner, voice=voice, gate=gate, self_approval=approval, hidden=hidden, log=log,
        code_writer=code_writer_of(args), **common)


def code_writer_of(args):
    """Who writes its code changes at night: the owner's code writer (``--code-writer``: the code relay's
    socket, ``world/code_relay.py``) where it can; its home advisor (``--home-writer advisor:URL``,
    ``world/home_writer.py``: small changes, through the same requests, checks and gate) where the owner's is
    not there; or None: then its voice writes them, if it has one."""
    where = getattr(args, "code_writer", None)
    home = str(getattr(args, "home_writer", None) or "")
    first = second = None
    if where:
        from world.code_relay import CodeWriterClient

        first = CodeWriterClient(where)
    kind, _, url = home.partition(":")
    if kind == "advisor" and url:
        from world.home_writer import HomeWriter

        try:
            second = HomeWriter(url, repo=Path(__file__).resolve().parent)
        except ValueError as error:                  # off the home network: refused, said
            print(f"[improve] --home-writer {home}: {error}")
    elif home:
        print(f"[improve] --home-writer {home}: expected advisor:http://HOST:PORT")
    if first is not None and second is not None:
        from world.home_writer import EitherWriter

        return EitherWriter(first, second)
    return first or second


# >>> research ------------------------------------------------------------------------
def open_research(args, log: Callable[[str], None] = print):
    """The research record this life writes (``docs/research/capture.md``), or None
    (``--no-research``, or options made by hand without ``research_root``), with the
    welfare rules watching it (``brain/research/welfare.py``: ``<root>/welfare.toml`` or
    the defaults). A life that cannot open its record, or whose welfare rules cannot be
    read, does not start: one process writes the record, and its welfare is watched."""
    from brain.research.capture import TOKEN_FILE, open_capture, research_root
    from brain.research.record import RecordLocked
    from brain.research.recorder import RECORDER_ERRORS

    root = research_root(args)
    if root is None:
        return None
    hz = float(getattr(args, "research_state_hz", 1.0) or 0.0)
    socket = getattr(args, "research_socket", None)          # the record's writer process
    try:
        capture = open_capture(root, state_hz=hz, log=log, welfare=True, socket=socket,
                               night=getattr(args, "window", None))
    except RecordLocked as error:
        raise SystemExit(f"Not living: {error}. One process writes the research record; stop "
                         f"the other, or pass --research-root (or --no-research).") from error
    except RECORDER_ERRORS as error:
        raise SystemExit(f"Not living: {error}. The record's writer (brain/research/recorder.py, "
                         f"hbp-record.service) must be running and let this account write.") from error
    except ValueError as error:                 # research/welfare.toml: said where, never guessed
        raise SystemExit(f"Not living: the welfare rules cannot be read: {error}") from error
    if capture.remote:
        log(f"[research] recording through the record's writer at {socket} (the record: "
            f"{capture.record.record_root}; its inside {hz:g} times a second; welfare watched "
            f"there); the research API's token is {root / TOKEN_FILE}")
    else:
        log(f"[research] recording into {root} (its inside {hz:g} times a second); the research "
            f"API's token is {root / TOKEN_FILE}")
    return capture
# <<< research


def self_change_mode(args) -> str:
    """The owner's ``--self-change``; unset, ``auto`` — but ``propose`` while it lives in
    a robot body (``--world robot:...``): there a change to its code waits for the
    owner, whatever containment allows (docs/robot.md)."""
    chosen = getattr(args, "self_change", None)
    embodied = str(getattr(args, "world", "")).startswith("robot:")
    if chosen:
        if embodied and chosen == "auto":
            print("[self-change] WARNING: auto in a robot body, as asked; the default there is propose")
        return chosen
    return "propose" if embodied else "auto"


def say_self_change(args, log: Callable[[str], None] = print) -> str:
    """At the start: what becomes of a change to its code (the gate's own process decides it:
    where its tests run, or that self-change is off here and why, ``gatekeeper.connect``), and of
    a helper it approves itself (its own containment, ``containment.available()``). Returns the
    mode its changes are decided in."""
    from brain.guard import containment
    from brain.guard.gatekeeper import connect

    mode = self_change_mode(args)
    approval = (getattr(args, "self_approve_tools", "on") or "on") == "on"
    gate = connect(Path(__file__).resolve().parent, mode=mode, log=log)
    status = gate.status() if not gate.unavailable() else {"effective": "off", "where": ""}
    acting, where = str(status.get("effective") or "off"), str(status.get("where") or "")
    if acting == "auto":
        log("[self-change] a change to its code that passes the whole suite, run contained "
            + ("in the gate container" if where == containment.GATE else "by the gate's own process")
            + ", is kept by the gate (auto)")
    elif acting == "propose":
        log("[self-change] a change to its code waits for the owner (propose"
            + (f": {status.get('why')}" if status.get("why") else ", as the owner set it") + ")")
    if approval:
        held, why = containment.available()
        log(f"[self-change] its helpers: containment {'holds' if held else 'does NOT hold'} here ({why}): "
            + ("a helper it approves itself runs contained" if held else "a helper it writes waits for the owner"))
    return acting


# ------------------------------------------------------------------ accelerated
def accelerated(args, cfg, device) -> int:
    """--accelerated STEPS: --beings headless worlds, one being each, lived and learned from step
    after step with a caregiver's fading guidance, logged every --log-every steps and saved every
    --save-every and at the end. Returns 1 when a save is refused, else 0."""
    from brain import Brain
    from brain.curriculum import Curriculum
    from brain.embodiment.life import Life, fading
    from brain.training import LifespanTrainer
    from brain.schedule import planned

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    # Its warm-up early in these steps, not a long training run's 2,000 (brain/schedule.py).
    cfg = planned(cfg, args.accelerated, getattr(args, "set", None), what=f"these {args.accelerated}")
    trainer = LifespanTrainer(Brain(cfg), cfg, device, total_steps=args.total_steps,
                              curriculum=Curriculum(cfg), features=feature_source(args, cfg, device))
    lived = args.checkpoint.exists()
    if lived:
        trainer.load(args.checkpoint)
    else:
        trainer.begin_life()
    keep_body(trainer, args, lived)          # born in its body, or living on in the one it records
    make = world_factory(args.world, cfg, args.seed, **body_option(args), **house_choice(args))
    guidance = fading(args.guidance, args.guidance_years) if args.guidance > 0 else 0.0
    from brain.embodiment.identity import Identity

    called = Identity.load(args.checkpoint, getattr(args, "name", None)).world_name
    life = Life(trainer, [make(i) for i in range(args.beings)],
                names=[f"{called}-{i}" for i in range(args.beings)], guidance=guidance,
                body=getattr(args, "body", None))          # --body: a world that cannot move it is wrapped
    began = time.monotonic()
    for step in range(1, args.accelerated + 1):
        metrics = life.step()
        if step % args.log_every == 0 or step == 1:
            print(f"step {trainer.steps} · age {metrics['age_years']:.3f} y · loss "
                  f"{metrics['loss']:.3f} · reward {metrics.get('world_reward', 0):+.3f} · "
                  f"agency {metrics.get('agency', 0):.3f} · imitation "
                  f"{metrics.get('imitation', float('nan')):.3f} · guidance "
                  f"{metrics.get('guidance', 0):.2f} · {(time.monotonic() - began) / step:.2f}s/step",
                  flush=True)
        if step % args.save_every == 0 or step == args.accelerated:
            saved = trainer.save(args.checkpoint)
            if not saved.get("saved"):
                print(f"NOT saved: {saved.get('reason')}")
                return 1
    return 0


# ------------------------------------------------------------------ real time
class Living:
    """The real-time loop: one being, one world, a session and (usually) a Mind.

    ``research``: a ``brain.research.capture.Capture`` already open (``run_life.py``'s,
    kept open across its stages); otherwise the life opens its own from ``args``."""

    #: The Mind's policy inputs queued by turns, at most. Turns in the world train the
    #: policy every ``learn_every`` turns, as the page's do (``_learn_from_turns``); while a
    #: research session asks not to be learned from, nothing trains it and the queue is
    #: dropped when the session ends, so this bounds it in the meantime (``docs/soak.md``).
    #: The newest are kept.
    PENDING_TURNS = 4096
    #: What it answered (``replies``: tick, heard, speaker, reply), the newest kept in
    #: memory (``len`` counts them all): every one is also in its transcript and lifelog,
    #: and in the research record when it keeps one.
    REPLIES = 1024

    def __init__(self, args, cfg, device, research=None):
        from brain.checkpoint import load_compatible
        from brain.embodiment.life import LIFE_ARCHIVE, Being, Recorder, day_frames_folder
        from brain.embodiment.senses import Perceiver
        from brain.interface import InteractionSession
        from brain.memory import EpisodicStore, MindState

        self.args, self.cfg, self.device = args, cfg, device
        # >>> research: the record of its life, opened first — a research life that cannot
        # record does not start (docs/research/capture.md)
        self.research = research if research is not None else open_research(args)
        self._owns_research = research is None and self.research is not None
        # Welfare (brain/research/welfare.py): its rules over the state rows this life
        # writes; one monitor per record (run_life.py's is attached when it opens it).
        self.welfare = self.research.watch_welfare() if self.research is not None else None
        self._learning, self._world_turn, self._stopped = True, False, False
        self._unlearned_ticks, self._night_reported = 0, True
        self._tools_before: dict = {}
        self._stale_at = 0.0                      # when to look for sessions nobody ended
        # <<< research
        # The living brain whole on its card, or, where its day does not fit there, across this
        # machine's cards by the day's map (brain/regionparallel/devicemap.py), loaded mapped.
        from brain.regionparallel.devicemap import day_map_for, living

        model, self.day_placement = living(cfg, device, day_map_for(args, cfg, device))
        if args.checkpoint.exists():
            from brain.checkpoint import load_payload    # any optimizer backend's brain
            payload = (load_payload(args.checkpoint, map_location="cpu", mmap=True) if self.day_placement
                       else load_payload(args.checkpoint, map_location=device))
            in_its_body(args, payload.get("body") if isinstance(payload, dict) else None)
            loaded, _, missing = load_compatible(model, payload.get("model", payload))
            print(f"Loaded {loaded} tensors from {args.checkpoint} ({len(missing)} new).")
        model.eval()
        self.model = model
        # The offload path (brain/offload.py): its heaviest layers computed on a card.
        from brain import compute

        self.compute = compute.parse(getattr(args, "compute", "auto"))
        self.offload = compute.offload_for(self.compute)                 # by day its first card
        if self.offload is not None:
            self.offload.attach(model)
            print(f"[compute] {self.offload.describe()}")
        # >>> life: its name (none written in: --name, or given by its owner in the world),
        # and its senses' frozen encoders on the feature hosts (borrowed senses)
        from brain.embodiment.identity import Identity

        self.identity = Identity.load(args.checkpoint, getattr(args, "name", None))
        self.owner = getattr(args, "owner", "Owner") or "Owner"
        self.features = getattr(args, "features", None) or feature_source(args, cfg, device)
        if self.features is not None:
            model.feature_source = self.features
        # <<< life
        state = MindState.load_or_new(args.state, device)
        episodes = args.state.with_suffix(".episodes")
        episodic = (EpisodicStore.load(episodes, capacity=cfg.episodic_capacity)
                    if episodes.exists() else None)
        self.session = InteractionSession(model, cfg, device, state=state, episodic=episodic,
                                          ear_backend="learned", state_path=args.state)
        from brain import memory_budget                 # small PCs: its ring as its memory allows

        self.sizes = memory_budget.sizes_of(args)
        ring = getattr(self.session, "episodic", None)
        if self.sizes is not None and ring is not None and ring.capacity > self.sizes.ring:
            ring.shrink_capacity(self.sizes.ring)        # the oldest to its archive, still recalled
        # >>> clips: whose voice clips and face crops may be kept as they are: the owner's own, and
        # others' by their consent as the research record's writer reads it (brain/memory/clips.py)
        if self.session.life is not None and self.research is not None:
            research = self.research
            self.session.life.keeps = lambda person, kind: bool(person.owner) or research.consents().keeps(
                person.name, kind)
        # <<< clips
        # Its body: this machine and the owner's enrolled devices, kept current by this
        # process's device coordinator (brain/remote.py), as talk.py's: an aux brain on one of
        # them is a consultant its Mind is offered. Its body in the world joins it below.
        from brain.modalities import absent
        from brain.remote import embody

        self.nerves = embody()
        self.body = self.nerves.body
        self.body.made_without(absent(cfg))
        self.session.senses_reporter = self.body.sense
        self.mind = None
        if not args.no_mind:
            from brain.agency.build import build_mind

            self.mind = build_mind(self.session, checkpoint=args.checkpoint, voice=args.voice,
                                   consult=args.consult, workspace=args.workspace,
                                   journal=args.journal, body=self.body)
            # improve: the helpers its nights write are used by day under the owner's
            # settings, as in talk.py (contained, the owner's paths hidden)
            self.mind.toolbox.self_approval, self.mind.toolbox.hidden = helper_settings(args)
            say_self_change(args)              # the gate's probe of its sandbox, and its answer
            if self.mind.instruments.voice is not None:          # by day and by night
                self.mind.instruments.voice = OneAtATime(self.mind.instruments.voice)
        self.day = self._day_learning()                                 # day learning
        self.fast = self._fast_connections()                            # fast connections
        # >>> think: a turn or a thought in progress across ticks (brain/agency/thinking.py
        # ``Unfinished``), a line said while it was answering, its mind wandering, what each cost
        from brain.agency.thinking import Wander

        self._turn, self._waiting, self._rest_s = None, None, 0.0
        self.wander = Wander() if getattr(args, "mind_wandering", "on") == "on" else None
        self.thinking: list = []
        # <<< think
        self.lock = threading.RLock()
        if self.mind is not None:                 # the page's /api/say waits its turn
            turn = self.mind.turn

            def locked(*a, **k):
                with self.lock:
                    self._settle_turn()             # think: a turn in the world ends first
                    self._learning_now()                                    # research
                    result = turn(*a, **k)
                    if self.research is not None and not self._world_turn:   # research
                        self._page_turn(a, k, result)
                    return result
            self.mind.turn = locked
        self._journal = self.mind.journal if self.mind is not None else None    # research
        # >>> computer (docs/computer.md): its computer on the study desk, the one door to
        # the internet, read-only, through the house's web gateway (never this process's own)
        self.computer = None
        if self.mind is not None:
            from brain.agency.computer import open_computer

            self.computer = open_computer(self.mind, research=self.research,
                                          socket=getattr(args, "web_socket", None))
        # <<< computer
        # >>> advisor (docs/advisor.md): an advisor that answers later records each consultation
        # (an ``advice`` row); its answers are taken in on this thread, every tick (_advised_now)
        for model in (self.mind.instruments.consultants.values() if self.mind is not None else ()):
            if callable(getattr(model, "submit", None)) and hasattr(model, "research"):
                model.research = self.research
        # <<< advisor
        if self.research is not None:                                        # research
            self.research.lock = self.lock
            self.research.save_life = self.save     # a fork asks it to save first (POST /api/research/save)
            self.research.on_learning.append(self._learning_changed)
            self.research.watch_model(model)
            if self.mind is not None:
                self.research.watch_toolbox(self.mind.toolbox)
        self.world = world_factory(args.world, cfg, args.seed, realtime=not args.fast,
                                   **body_option(args), **house_choice(args))(0)
        if hasattr(self.world, "attach_record"):        # robot: its safety rows, in the record
            self.world.attach_record(getattr(self, "research", None))
        if hasattr(self.world, "admin_token"):                         # life: its key is the being token
            self.world.admin_token = held_admin_token(args)
        if getattr(args, "being_token_file", None) is not None:          # its key to the world
            if hasattr(self.world, "being_token_file"):
                self.world.being_token_file = args.being_token_file
            elif hasattr(self.world, "token_file"):
                self.world.token_file = args.being_token_file
        # A world served elsewhere paces the ticks itself (act waits for its step).
        self.paced = args.world not in ("fake", "inprocess")
        # The body it lives in (--body; docs/body-change.md): a world that cannot move that
        # body itself (the fake room) is lived in through BodiedWorld; its self is told which.
        from brain.embodiment import bodies as body_kinds

        if getattr(args, "body", None):
            from brain.embodiment.bodied import BodiedWorld, native_body

            wanted = body_kinds.load(args.body)
            if body_kinds.of(self.world).name != wanted.name and native_body(self.world).name != wanted.name:
                self.world = BodiedWorld(self.world, wanted)
        self.form = body_kinds.of(self.world).title
        # Session replay (docs/research/replay.md): the world's snapshots while a research
        # session is open, sealed into the record when it ends.
        self.snapshots = self._replay() if self.research is not None else None
        # >>> life: it joins as its name, or by a handle no one calls it by while it has none
        called = self.identity.world_name
        self.being = Being(called, self.world, perceiver=Perceiver(cfg.scene_objects))
        # What it watched and read, kept with its life memory: back before its first look
        # (an empty mind where nothing was kept yet), saved whenever the life saves.
        from brain.embodiment.activities import ActivityMind, folder_beside

        self.being.activity = ActivityMind().load(folder_beside(args.state))
        self.being.observation = self._join(args.kind)
        # Its body there, never its name: the world's name for it is the household's bookkeeping.
        self.body.inhabit(args.world, "someone", form=self.form)
        self.house, self.house_move = note_move(args, self.world)   # the designed house, or its home
        print(self.identity.describe())
        # The day's frames for its night go to disk as each stretch closes (12 GB a day at
        # 448 px, which the Spark's night needs for its trainer): brain/embodiment/life.py.
        # A fork names its own (research/targets.py: in its run, and no archive): never the life's.
        own = getattr(args, "day_frames", None)
        spill, kept = (own["spill"], own["archive"]) if own else (day_frames_folder(), LIFE_ARCHIVE)
        self.recorder = Recorder(cfg, self.session.tokenizer.pad_id, called,
                                 spill=spill if "vision" in cfg.modalities else None, archive=kept,
                                 limit=self.sizes.day_ticks if self.sizes is not None else None)
        self.night = self._night()
        self.events: list = []
        self.running = True
        self.guidance = float(getattr(args, "live_guidance", 0.0) or 0.0)
        from brain.embodiment.reflex import Withdrawal

        from brain.agency.talk import Pace

        self.pace = Pace()
        self.reflex = Withdrawal()        # draws back from what it bumps into (brain/embodiment/reflex.py)
        import random as _random

        self.rng = _random.Random(getattr(args, "seed", 0))
        self.timing = {"ticks": 0, "seconds": 0.0, "world_seconds": 0.0, "brain_seconds": 0.0}
        from brain.agency.logs import Recent

        self.replies = Recent(self.REPLIES)       # (tick, heard, speaker, reply); len counts all
        self._world_turns = 0                     # turns in the world, for learn_every
        self.policy_updates = 0                   # steps those turns trained the policy
        self.nights: list = []                    # NightReport of each night lived
        from brain.embodiment.addressee import Addressee
        self.addressee = Addressee()              # whom a line is said to (it answers its own)
        # What it held only in memory, kept with its life memory: the names its addressee
        # knows, and the words its computer met (what it wonders about) with its look-ups.
        self.addressee.load_state(_read_kept(kept_file(args, "addressee.json")))
        if self.computer is not None:
            self.computer.load_state(_read_kept(kept_file(args, "computer.json")))
        # <<< life
        self._befriend()                          # friendship: its bonds and requests
        if self.research is not None:                                        # research
            self.research.life_start(
                checkpoint=args.checkpoint, name=self.identity.name or called, world=args.world,
                preset=getattr(args, "preset", None), modalities=cfg.modalities,
                stage="realtime", house=self.house)
            if self.house_move is not None:                                  # docs/houses.md: moving in
                self.research.write("world", self.house_move)
            with self.lock:                       # a session left open asked not to learn,
                self._close_stale(at_start=True)  # unless a night or too long has passed
                self._learning_changed(self.research.learning())
        self._interrupted_night()                 # a night its last run stopped in the middle of
        with self.lock:
            self._spontaneous()                   # an infant's own waves before its day begins

    def _replay(self):                                                # research: replay
        """Wire the world's snapshots to the record (``replay.wire``): the reference world
        in process gets a writer in the record's ``replay/`` folder, recording while a
        session is open; a world over a socket (the realistic world, or the reference
        server, started with ``--snapshots DIR``) is asked over its admin socket when a
        session begins and ends. A world that keeps none (the fake room, a robot) gets
        nothing. Returns the writer (closed when the life ends) or None."""
        from brain.embodiment.bodied import BodiedWorld
        from brain.research import replay

        world = self.world.world if isinstance(self.world, BodiedWorld) else self.world
        try:
            return replay.wire(self.research.record, world)
        except Exception as error:  # noqa: BLE001 — replay is extra; the record goes on
            self.research.note(f"replay: the world's snapshots are not recorded "
                               f"({type(error).__name__}: {error})")
            return None

    # >>> friendship ------------------------------------------------ docs/friendship.md
    def _befriend(self) -> None:
        """Its bonds (beside its people memory, shared with the Mind), learned as it lives
        (``brain/selfhood/bonds.py``); whom a person the world shows is to it (the people
        memory's id); its own felt valence; and the Mind told who is speaking, so how they seem
        to feel matters to it by closeness. Nothing reads a request out of what it hears for it:
        a line that looks like one is only labelled in the research record (``_label_request``)."""
        from brain.agency.mind import _bonds_of
        from brain.selfhood.bonds import Bonds, Friendship

        session = self.session
        bonds = _bonds_of(session) or Bonds()
        session.bonds = bonds
        life = getattr(session, "life", None)

        def resolve(name: str, track: str):
            people = getattr(life, "people", None)
            if people is not None:
                person = (people.by_name(name) if name else None) or (
                    people.by_track(f"{life.run}:{track}") if track else None)
                if person is not None:
                    return person.pid, person.name or name or track
            return (name or track), (name or track)

        def is_owner(key: str) -> bool:
            owner = getattr(getattr(life, "people", None), "owner", None)
            return (owner is not None and key == owner.pid) or key == self.owner

        def felt():
            observation = session.self_observation
            state = observation.get("state") if isinstance(observation, dict) else None
            if state is None:
                return None
            from brain.selfhood.bonds import body_valence

            body = getattr(self.being.observation, "body", None)
            own = float(getattr(state, "valence", 0.0))
            return own if body is None else 0.5 * own + 0.5 * body_valence(body)

        friendship = Friendship(bonds, owner=is_owner, resolve=resolve)
        friendship.valence = felt
        friendship.clock = time.time              # real time: bonds age across restarts
        self.being.friendship = friendship
        self.friendship = friendship
        if self.mind is not None:
            self.mind.bonds = bonds
            self.mind.who = lambda speaker: resolve(speaker, "") if speaker else ("", "")

    def _write_request(self, data, who: str, tick) -> None:
        """A ``request`` row of the research record (``who``: the person it concerns)."""
        if self.research is not None:
            self.research.write("request", data, who=who, tick=tick)

    @staticmethod
    def _label_request(text: str, reply: str) -> Optional[dict]:
        """A line said to it that looks like a request, labelled for the research record only
        (``requests.detect``: its kind, verb and thing), with what it said back in its own words:
        data for the owner's analysis. Nothing in its brain reads this label or weighs it."""
        from brain.agency.requests import detect

        found = detect(text)
        if found is None:
            return None
        return {"direction": "asked", "text": found.text, "kind": found.kind, "action": found.action,
                "thing": found.thing, "reply": reply or "", "silent": not reply, "label_only": True}
    # <<< friendship

    # >>> life ------------------------------------------------------- joining, naming
    def _join(self, kind: str = "being"):
        """Join the world as its name — or, with none yet, by its handle, marked unnamed
        so that no one there calls it by it (worlds that know the extension)."""
        import inspect

        join = self.world.join
        try:
            takes = "unnamed" in inspect.signature(join).parameters
        except (TypeError, ValueError):
            takes = False
        if takes and not self.identity.named:
            return join(self.being.name, kind, unnamed=True)
        return join(self.being.name, kind)

    def named(self, name: str, given_by: str) -> None:
        """Its owner gave it a name: the household keeps it (``<checkpoint>.identity.json``) and
        the world is told, so the people there call it so. Bookkeeping only: nothing tells its
        brain the name (no autobiography line, no journal text, nothing in what its speech is
        given); it learns what it is called by being called it (``embodiment/addressee.py``)."""
        previous = self.identity.name
        self.identity.give(name, given_by)
        rename = getattr(self.world, "rename", None)
        if callable(rename):
            try:
                rename(self.being.name, name)
            except Exception as error:  # noqa: BLE001 — it keeps its name whatever the world says
                print(f"[name] the world did not take the name: {error}")
            else:
                self.being.name = name
        else:
            self.being.name = name
        self.recorder.name = name
        print(f"[name] {given_by} named it {name}." + (f" (It was {previous}.)" if previous else ""))
    # <<< life

    # --------------------------------------------------------------- the night
    def _night(self):
        """The night it keeps (``brain/embodiment/night.py``): the owner's window, its phases (built
        when it falls asleep: ``_phases``), what it does on waking, the ledger of its nights beside the
        checkpoint, and the research record's word on whether tonight's was slept. While it grows up by
        night, the accelerated day's relive and grow come first and the usual phases share the rest, each
        at half its time."""
        from brain.agency.night import Window
        from brain.embodiment.night import Night

        from brain.embodiment.night import EMBODIED_PHASES
        from brain.agency.night import DEFAULT_PHASES

        order = EMBODIED_PHASES
        schedule = getattr(self.args, "grow_schedule", None)            # life: growing up
        if schedule is not None and schedule.growing and schedule.grow_when == "night":
            order = (("relive", 0.15), ("grow", 0.35)) + tuple(
                (name, share * 0.5) for name, share in DEFAULT_PHASES)
        # One night a night (docs/night.md): its ledger beside the checkpoint says whether
        # tonight's ran before this start; the research record confirms it.
        from brain.agency.night import NightLedger

        return Night(Window.parse(self.args.window), self._phases, after=self._morning, order=order,
                     compress_to=float(getattr(self.args, "night_minutes", 0) or 0),  # life
                     ledger=NightLedger.beside(self.args.checkpoint), confirm=self._record_says_slept,
                     trained=self._trained)

    def _morning(self, report) -> None:
        """The night's end (``_woke``), then the night's trainer let go of: the continuity battery's
        hold on it (``_continuity``) dropped, and what it held given back to the system once the
        night's thread has ended (``_release_when_free``, at a tick). Kept, it held the night's
        weights, gradients and optimizer moments all day beside the living brain."""
        try:
            self._woke(report)
        finally:
            self._continuity = None
            self._release_after = True

    def _release_when_free(self) -> None:
        """Once the night's thread has ended, what the night let go of given back to the system
        (``brain.memory_budget.release``): the C heap keeps it otherwise."""
        if not getattr(self, "_release_after", False):
            return
        thread = getattr(self.night, "thread", None)
        if thread is not None and thread.is_alive():
            return
        self._release_after = False
        from brain import memory_budget

        memory_budget.release("after its night")

    def _trained(self) -> str:
        """What of the brain tonight trains when not all of it (``partial.NightPlan.line``),
        for the night's report: decided as its phases were made (``_phases``)."""
        plan = getattr(self, "plan", None)
        return plan.line() if plan is not None else ""

    def _record_says_slept(self, now) -> bool:
        """Whether the research record has a real night's report from the night ``now`` is
        in (its writer's own rows: ``lived_night``; an accelerated day's does not count)."""
        lived = getattr(self.research, "lived_night", None) if self.research is not None else None
        if not lived:
            return False
        from brain.agency.night import Window

        return lived == Window.parse(self.args.window).opened_on(now)

    def _interrupted_night(self) -> None:
        """A night its last run began and never ended (it stopped in the middle: ``./hbp
        update``, ``backup``, ``restore``, a crash): said once, as this life starts — in the log
        and, with a research record, as that night's ``report`` (unless the record has one) —
        and settled in the ledger, so that a start inside the same window rests rather than
        sleeping it again (docs/night.md, "One night a night")."""
        from brain.agency.night import NightLedger

        ledger = getattr(self.night, "ledger", None)
        entry = ledger.unfinished() if ledger is not None else None
        if entry is None:
            return
        words = NightLedger.describe(entry)
        print(f"[night] {words}. One night a night: it is not slept again; the next night takes up "
              f"what it did not keep")
        ledger.settle(entry, now=self.night.clock())
        if self.research is None:
            return
        try:
            began = dt.datetime.fromisoformat(str(entry.get("began")))
        except ValueError:
            began = None
        if began is not None and self._record_says_slept(began):
            return                                   # its report arrived before it stopped
        phases = [str(p) for p in entry.get("phases") or []]
        where = str(entry.get("phase") or (phases[-1] if phases else "the night"))
        self._night_reported = True
        self.research.night("report", summary=f"{words}: the life stopped in the middle of it, and it "
                                              f"was not slept again (one night a night)",
                            kept=False, saved=False, interrupted=True,
                            began=str(entry.get("began") or "")[11:16] or None,
                            began_at=str(entry.get("began") or "") or None, abandoned=where,
                            cut_short=[where], phases=[{"phase": name, "summary": "begun; nothing of it saved"}
                                                       for name in phases])

    def _phases(self) -> Dict[str, object]:
        """The night's phases on a trainer holding this brain's current weights."""
        from brain.agency.night import connect_phase, consolidate_phase, tonight, tune_phase
        from brain.agency.practice import practice_phase
        from brain.agency.sleep import text_root
        from brain.agency.tuning import Tuner
        from brain.curriculum import Curriculum
        from brain.embodiment.night import relive_phase
        from brain.training import LifespanTrainer

        self._settle_turn(close=True)    # think: it fell asleep thinking
        self._day_at_night()             # day learning: kept or dropped before the night trains
        self._voice_at_night()           # the voice bridge's day: kept or undone before its fast trace is
        self._fast_at_night()            # fast connections: kept (into the weights) or let go
        self.save()
        args, cfg = self.args, self.cfg
        learnable = self._night_begins()                                # research
        self._day_row()                                                 # day learning: its row
        self._fast_row()                                                # fast connections: its row
        # >>> core across machines, and a brain larger than its machines: how tonight trains is
        # decided at its start (brain/regionparallel/lifecore.py, brain/growth/partial.py) —
        # whole, across the core shards, only some workspace layers, or nothing
        from brain.regionparallel.lifecore import make_trainer, night_for, night_plan, waiting

        rows = max(int(getattr(args, "night_rows", 4) or 4), 1)     # tuned by ./hbp fit --measure
        self.core = night_for(args, cfg, self.device, life_copy=True, batch=rows, checkpoint=args.checkpoint)
        self._living_split(self.core)
        self.plan = night_plan(self.core, args, cfg, self.device, life_copy=True, batch=rows,
                               checkpoint=args.checkpoint)
        if getattr(self.plan, "rows", 0):
            rows = int(self.plan.rows)          # fewer rows a step fit tonight (brain/growth/frozen.py)
        self._night_rows = rows
        # >>> the advisor yields for the night where its memory would keep the night from training
        # what it could (brain/night_teacher.py): the evening's consults are over; it is back by morning
        self._advisor_yielded = False
        if getattr(self.plan, "advisor_yields", False):
            from brain.night_teacher import advisor_yields

            self._advisor_yielded = advisor_yields(self.plan.reason)
        # <<< the advisor yields
        if self.core is not None and self.research is not None:
            self.research.night("core", **self.core.record())
        trainer = None
        if not self.plan.trains:
            phases = dict(waiting(self.plan.reason))    # nothing trains tonight; each says why
        else:
            trainer = make_trainer(self.core, cfg, lambda model: LifespanTrainer(
                model, cfg, self.device, total_steps=args.total_steps, curriculum=Curriculum(cfg),
                features=self.features), plan=self.plan, checkpoint=args.checkpoint)  # life
            lived = args.checkpoint.exists()
            if lived:
                trainer.load(args.checkpoint)
            keep_body(trainer, args, lived)     # a newborn's first night keeps the body it was born in
            with self.lock:
                # (By day it learns its policy, never its workspace: the shards' layers are
                # the checkpoint's.) The bridge to a local voice is made in the night's brain too
                # (brain/regions/voice_bridge.py): only the living one has it before a checkpoint does.
                from brain.regions.voice_bridge import recreate as recreate_voice_bridge

                living = self.model.state_dict()
                recreate_voice_bridge(trainer.model, living)
                trainer.model.load_state_dict(living, strict=False)
                self._fast_into(trainer)        # fast connections: what the night kept, trained tonight
            from brain.sensitive_periods import Periods, install_night      # each part at its plasticity

            install_night(trainer, Periods(cfg), self._years())
            phases = {"relive": relive_phase(trainer, self.recorder, rows=rows)}
        # <<< core
        self.trainer = trainer
        if trainer is not None and getattr(self, "sizes", None) is not None:
            trainer.feature_depth = min(int(trainer.feature_depth), self.sizes.feature_depth)  # small PCs
        if trainer is not None:
            self._offload_to(trainer.model)               # the night's layers on the card first
            from brain.night_teacher import attach        # the advisor's model on what is free, governed

            self._night_teacher = attach(trainer, advisor=not getattr(self.plan, "advisor_yields", False))
        # >>> continuity of self (brain/eval/continuity_of_self.py): the battery as the night
        # begins (here, in the night's thread, before its first phase) and as it ends (_woke), and
        # around every growth step (tune): what an ordinary night changes is what a growth step
        # is judged against
        self._continuity, self._night_watch = None, None
        if trainer is not None:
            from brain.eval.continuity_of_self import Being, NightLog, NightWatch, recorder

            store = getattr(self.session, "episodic", None)
            memory = getattr(self.session, "life", None)

            def being(trainer=trainer):
                # The people it knows as they are now, copied while the day's tick cannot change
                # them (a few views a person); the episodes are only searched.
                with self.lock:
                    people = copy.deepcopy(getattr(memory, "people", None))
                return Being.of_trainer(trainer, episodic=store, people=people,
                                        checkpoint=self.args.checkpoint)
            self._continuity = being
            self._night_watch = NightWatch(NightLog.beside(self.args.checkpoint),
                                           record=recorder(self.research))
            self._night_watch.evening(being())
        # <<< continuity of self
        # >>> life memory: the day's diary entry, first thing at night (brain/memory/diary.py)
        life = getattr(self.session, "life", None)
        if life is not None:
            from brain.memory.diary import diary_phase, own_speech

            life.diary_prefix = args.checkpoint
            voice = (self.mind.instruments if self.mind is not None
                     and self.mind.instruments.voice is not None else None)
            phases["diary"] = diary_phase(
                life, args.checkpoint, lock=self.lock, speak=own_speech(self.session, self.lock),
                voice=(lambda prompt: voice.word(prompt, purpose="reply")) if voice else None)
        # <<< life memory
        # The bridge to a local borrowed voice: the day's change kept where it lowered the held-out
        # loss, undone where not (brain/regions/voice_bridge.py), as the night began (_voice_at_night)
        judged = getattr(self, "_voice_decision", None)
        if judged is not None:
            def voice(minutes: float, judged=judged) -> Dict[str, object]:
                return self._voice_summary(judged)
            phases["voice"] = voice
        corpus = text_root(args.corpora) if args.corpora.exists() and trainer is not None else None
        if corpus is not None:
            from brain.agency.build import load_tuner

            journal = args.journal
            sizes = getattr(self, "sizes", None)                    # small PCs: brain/memory_budget.py
            common = dict(batch_size=sizes.text_batch if sizes is not None else 4, max_forgetting=0.02)
            began = tonight(journal)
            # >>> life: what it learned about training itself carries from night to night
            self.tuner = Tuner()
            load_tuner(self.tuner, args.checkpoint)
            # <<< life
            # The room its core has to grow, measured tonight on this machine
            # (brain/growth/budget.py) — with the life's own copy of the weights resident
            # beside the copy the night trains.
            from brain.growth import measure

            trainer.growth_measure = dict(batch=rows, life_copy=True,
                                          cap_gb=getattr(args, "memory_budget_gb", None))

            def budget():
                return measure(trainer, **trainer.growth_measure)

            self.tuner.set_budget(budget())
            phases["consolidate"] = consolidate_phase(trainer, journal, corpus, None,
                                                      trainer.self_model, **common)
            phases["practice"] = practice_phase(trainer, journal, corpus, None, trainer.self_model,
                                                state=learnable, logs=args.checkpoint, **common)
            research = self.research
            phases["tune"] = tune_phase(
                trainer, journal, corpus, self.tuner, None, trainer.self_model, since=began,
                measure=budget, checkpoint=args.checkpoint,
                record=(lambda row: research.night("growth", **row)) if research is not None else None,
                continuity=self._continuity, measured=self._night_watch.record if self._night_watch else None,
                **common)
            connect = connect_phase(trainer, journal, corpus, since=began, **common)
            if connect is not None:
                phases["connect"] = connect
            # >>> improve: brain/agency/improve.py, as night.py wires it
            phases["improve"] = improve_night(
                args, trainer, journal, corpus, self.tuner,
                voice=self.mind.instruments.voice if self.mind is not None else None,
                research=self.research, state=learnable, **common)
            # <<< improve
        # >>> life: growing up at night — accelerated days in the reference house
        schedule = getattr(args, "grow_schedule", None)
        if schedule is not None and schedule.growing and schedule.grow_when == "night" and trainer is not None:
            from brain.embodiment.growing import grow_phase, reference_worlds

            if self.plan.whole:
                from brain.embodiment.growing import day_learner

                phases["grow"] = grow_phase(
                    trainer, schedule, lambda: reference_worlds(cfg, getattr(args, "beings", 4), args.seed,
                                                                **body_option(args)),
                    schedule.fading(getattr(args, "guidance", 0.8)),
                    day=day_learner(trainer, args, research=self.research), research=self.research,
                    journal=self._journal_now(args.journal))   # its days' words, for this night's phases
            else:
                # Its accelerated days train the whole brain, as run_life.py lives them: on a
                # night that trains only some workspace layers they wait, and say so.
                phases.update(waiting(f"tonight {self.plan.trains_words()}, and the accelerated days "
                                      f"train the whole brain", ["grow"]))
        # <<< life
        # >>> night teacher: once the day is relived its senses rest, where the plan hosts a teacher by
        # night on the card they hold (brain/night_teacher.py); they come back before it wakes (_woke)
        features = getattr(self, "features", None)
        if trainer is not None and features is not None:
            from brain.night_teacher import rest_senses

            def resting(run):
                def phase(minutes):
                    rest_senses(features)                # once: the hosts let their encoders go
                    return run(minutes)
                return phase
            phases = {name: (run if name == "relive" else resting(run)) for name, run in phases.items()}
        # <<< night teacher
        if self.research is not None:                                   # research
            phases = {name: self._recorded_phase(name, run) for name, run in phases.items()}
        return phases

    def _wake_senses(self) -> None:
        """Its senses back before it wakes (``brain/night_teacher.py``): the teacher host by night lets
        its model go first, then the feature hosts serve its encoders again; and the advisor, where it
        yielded its memory for the night, is called back. Nothing of either if it did not happen."""
        features = getattr(self, "features", None)
        from brain.night_teacher import advisor_back, wake_senses

        if features is not None:
            wake_senses(features, getattr(self, "_night_teacher", None))
        advisor_back()

    # >>> research ------------------------------------------------------- the night
    def _night_begins(self):
        """The night is starting: a ``night`` row saying what it will not learn from, and
        the mind state its practice and improve phases draw questions from — ``--state``,
        or a copy without the turns of research sessions that asked not to be learned
        from (``<state>.learnable``)."""
        args, research = self.args, self.research
        if research is None:
            return args.state
        from brain.research.capture import held_journal, spans_contain, tool_inventory

        self._tools_before = tool_inventory(getattr(args, "workspace", Path("workspace")))
        learnable, turns = args.state, 0
        copy = Path(args.state).with_name(Path(args.state).name + ".learnable")
        spans = research.unlearned_spans()
        if spans and Path(args.state).exists():
            from brain.memory import MindState

            state = MindState.load(args.state)
            kept = [t for t in state.transcript if not spans_contain(spans, t.timestamp)]
            turns = len(state.transcript) - len(kept)
            if turns:
                state.transcript = kept
                learnable = copy
                state.save(learnable)
        if learnable != copy and copy.exists():
            # An earlier night's copy: nothing reads it now, and it should not keep turns
            # (of someone forgotten since, say) after the night it was made for.
            copy.unlink()
        held = held_journal(args.journal)
        research.night("begin", held_back={
            "ticks": self._unlearned_ticks, "turns": turns,
            "journal": str(held) if held.exists() else None,
            "journal_bytes": held.stat().st_size if held.exists() else 0})
        self._unlearned_ticks = 0
        return learnable

    def _recorded_phase(self, name: str, run):
        """A night phase that writes a ``night`` row when it ends: its summary, whether
        what it did was kept, its minutes and its report's numbers, and ``cut_short`` (what
        its time cut short) when it says so. One the night left behind still running gets
        its row when it ends, ``late`` (the night's ``report`` row said it was left)."""
        def recorded(minutes: float):
            began = time.monotonic()
            try:
                result = run(minutes)
            except Exception as error:  # noqa: BLE001 — written, then the night reports it
                self.research.night(name, summary=f"failed: {type(error).__name__}: {error}",
                                    kept=False, minutes=round((time.monotonic() - began) / 60, 3))
                raise
            out = dict(result or {})
            extra = {"report": out["report"]} if isinstance(out.get("report"), dict) else {}
            if out.get("cut_short"):
                extra["cut_short"] = str(out["cut_short"])
            if self.night.late or (self.night.report is not None and self.night.report.abandoned == name):
                extra["late"] = True
            self.research.night(name, summary=str(out.get("summary", "")), kept=bool(out.get("kept")),
                                minutes=round((time.monotonic() - began) / 60, 3),
                                budget=round(float(minutes), 3), **extra)
            return result
        return recorded

    def _night_report(self, report, saved=None) -> None:
        """The night's ``report`` row, after the save: its phases, whether anything kept
        changed the brain, and the provenance of the checkpoint it left; and a ``tool``
        row for each helper the night wrote or approved."""
        research = self.research
        if research is None:
            return
        from brain.research.capture import tool_inventory
        from brain.research.record import provenance

        self._night_reported = True
        research.tools_changed(self._tools_before,
                               tool_inventory(getattr(self.args, "workspace", Path("workspace"))))
        plan = getattr(self, "plan", None)                              # a brain larger than its machines
        research.night("report", summary=report.describe(), kept=bool(report.changed),
                       saved=saved, window=report.window, began=report.began, ended=report.ended,
                       phases=[{k: p.get(k) for k in ("phase", "minutes", "summary", "kept", "cut_short")
                                if k != "cut_short" or p.get(k)} for p in report.phases],
                       cut_short=report.cut_short, abandoned=report.abandoned or None,
                       lost=getattr(report, "lost", "") or None,                # core across machines
                       trained=getattr(report, "trained", "") or None,
                       plan=plan.as_dict() if plan is not None and not plan.whole else None,
                       # its teacher by night: how often it was asked, and what it cost (brain/night_teacher.py)
                       teacher=tonight.report() if (tonight := getattr(self, "_night_teacher", None)) else None,
                       # the advisor yielded its memory to tonight's training (brain/night_teacher.py)
                       advisor_yielded=True if getattr(self, "_advisor_yielded", False) else None,
                       provenance=provenance(checkpoint=self.args.checkpoint))

    def _night_moved(self, before: str, now: str) -> None:
        """Bedtime, asleep, waking, awake: a ``night`` row at each change; a night that
        ended without its report (it failed) gets one saying so."""
        if now == "bedtime":                 # before the night's thread exists
            self._night_reported = False
        self.research.night(now, **{"from": before})
        if before == "sleeping" and not self._night_reported:
            self._night_reported = True
            if self.night.late:                  # it woke on time, without its night
                self.research.night("report", summary="the night was still running when its window "
                                    "closed: it woke without it, and nothing of it is taken",
                                    kept=False, cut_short=["the night"], abandoned="the night")
            else:
                self.research.night("report", summary="the night wrote no report (see the log)",
                                    kept=False)
        if now in ("bedtime", "awake"):
            # The night ends every open research session before it learns (at bedtime),
            # and one begun while it slept as it wakes: no session, and no ``learn: false``,
            # is carried past the night it was in (reason ``night``; docs/research/capture.md).
            from brain.research.capture import NIGHT

            for info in self.research.end_open(NIGHT):
                print(f"[research] the night ended session {info.get('id')} ({info.get('title') or 'untitled'})")

    def _close_stale(self, at_start: bool = False) -> None:
        """Sessions nobody ended (``Capture.close_stale``), looked for once a minute: one
        open longer than ``--research-max-session-hours`` ends (reason ``timeout``). At the
        start, also one a night came for while no life was running, which its night could
        not end (reason ``night``)."""
        now = time.monotonic()
        if not at_start and now < self._stale_at:
            return
        self._stale_at = now + 60.0
        from brain.agency.night import Window
        from brain.research.capture import MAX_SESSION_HOURS

        hours = getattr(self.args, "research_max_session_hours", None)
        hours = MAX_SESSION_HOURS if hours is None else float(hours)
        window = Window.parse(self.args.window) if at_start else None
        for info in self.research.close_stale(longest=hours * 3600.0 if hours > 0 else None, window=window):
            print(f"[research] session {info.get('id')} ({info.get('title') or 'untitled'}) was ended: "
                  f"{info.get('end_reason')}, nobody had ended it")
    # <<< research

    def _living_split(self, core) -> None:
        """Tonight the whole brain across this machine's cards or the core shards by one map
        (brain/regionparallel/devicemap.py, remote.py): the living copy split the same way, its share on
        each card (on a shard, hollow here), so the living copy and the rest need not fit one card."""
        devmap = getattr(core, "devmap", None)
        if devmap is None:
            return
        from brain.regionparallel.devicemap import place

        with self.lock:
            self._day_map = getattr(self.day_placement, "map", None) if getattr(self, "day_placement", None) else None
            if getattr(self, "day_placement", None) is not None:
                self.day_placement.recut(devmap)
            else:
                self.day_placement = place(self.model, devmap)
            if getattr(core, "pipe", None) is not None:
                from brain.regionparallel.remote import LIVING, attach

                attach(core.pipe, self.day_placement, space=LIVING)

    def _living_home(self, core, report=None) -> None:
        """Morning: the living copy's share on the core shards brought back here (from the shard, or, when
        the night was abandoned or a shard lost, from the checkpoint it started from), and the living brain
        placed as by day again (whole on its card, or across this machine's cards by the day's map)."""
        devmap = getattr(core, "devmap", None)
        placement = getattr(self, "day_placement", None)
        if devmap is None or placement is None:
            return
        from brain.growth.stages import DeviceMap
        from brain.regionparallel.remote import LIVING

        with self.lock:
            parts = getattr(getattr(core, "pipe", None), "parts", None)
            if parts is not None and any(space == LIVING for space, _ in parts.parts):
                try:
                    if report is not None and report.abandoned:
                        raise RuntimeError("the night was abandoned: its link is not asked")
                    parts.bring_home(LIVING, self.device)
                except Exception as error:  # noqa: BLE001 — a lost shard: its share from the checkpoint
                    print(f"[night] the living brain's share on the core shards comes back from the checkpoint "
                          f"({type(error).__name__}: {error})")
                    parts.restore_home(LIVING, self.device, self.args.checkpoint)
            day = getattr(self, "_day_map", None)
            placement.recut(day or DeviceMap(home=devmap.home, devices={devmap.home: str(self.device)}))
            if day is None:
                placement.remove()
                self.day_placement = None

    def _woke(self, report) -> None:
        """Morning: what the night kept is saved, and the living brain takes it."""
        from brain.agency.night import remember_night
        from brain.checkpoint import load_compatible

        self._wake_senses()                                             # night teacher: its senses back
        trainer = getattr(self, "trainer", None)
        core = getattr(self, "core", None)                              # core across machines
        self._living_home(core, report)                                 # the living copy, whole again
        if trainer is None:
            if core is not None:
                core.close()
            self._day_morning(saved=False)                              # day learning
            self._night_report(report)                                  # research
            return
        self.nights.append(report)                                      # life
        if report.abandoned:
            # The night ended on time without it (brain/agency/night.py), or lost a core
            # shard in it: the night's brain may still be changing, or is half-changed across
            # machines, so nothing of it is taken; the living brain stays as it was, and so do
            # the tuner's records.
            if core is not None and getattr(report, "lost", ""):
                core.close()                    # (a phase left behind still holds it otherwise)
            print(f"[night] {report.abandoned} was left behind still running when the night had "
                  f"to end: nothing of tonight is taken; the living brain stays as it was"
                  if not getattr(report, "lost", "") else
                  f"[night] the night was abandoned in {report.abandoned} (its report says why): nothing "
                  f"of tonight is taken; the living brain stays as it was")
            if self.mind is not None:
                remember_night(self.mind.self_model, report)
            self.trainer = None
            self._offload_after(report)
            self._day_morning(saved=False)                              # day learning
            self._night_report(report, saved=False)                     # research
            return
        remember_night(trainer.self_model, report)
        if self.mind is not None:                # the self it talks as knows it slept
            remember_night(self.mind.self_model, report)
        watch = getattr(self, "_night_watch", None)                     # continuity of self
        if watch is not None and report.changed:
            grew = [g.detail for g in getattr(trainer, "growths", []) if not g.undone]
            watch.morning(self._continuity(), ordinary=not grew, what="; ".join(grew))
        if getattr(self, "tuner", None) is not None:                    # life
            from brain.agency.build import save_tuner

            save_tuner(self.tuner, self.args.checkpoint)
            if self.mind is not None:
                self.mind.tuner.load_state(self.tuner.state())
        saved = None
        if report.changed:
            saved = trainer.save(self.args.checkpoint)
            print(f"[night] saved: {saved.get('saved')}")
            with self.lock:
                if core is not None and core.across and saved.get("saved"):
                    # >>> core across machines: the night's brain was cut across them and saved
                    # whole; the living brain takes its shape and weights from that checkpoint
                    grew = core.living_takes(self.model, self.args.checkpoint, trainer.cfg,
                                             stores=[getattr(self.session, "episodic", None)])
                    if grew:
                        print(f"[night] the living brain grew: {', '.join(grew)}")
                        # What a moment carries to the next was made at the old shape: a new stretch.
                        state = getattr(self.session, "state", None)
                        if state is not None and hasattr(state, "sources"):
                            state.sources = None
                    # <<< core
                elif core is None or not core.across:
                    # >>> growth: a core that grew tonight gives the living brain its shape first
                    # (brain/growth/ops.py), so every grown weight loads into it
                    from brain.growth.ops import follow

                    grew = follow(self.model, trainer.model, trainer.cfg,
                                  stores=[getattr(self.session, "episodic", None)])
                    if grew:
                        print(f"[night] the living brain grew: {', '.join(grew)}")
                        # What a moment carries to the next was made at the old shape: a new stretch.
                        state = getattr(self.session, "state", None)
                        if state is not None and hasattr(state, "sources"):
                            state.sources = None
                    # <<< growth
                    load_compatible(self.model, trainer.model.state_dict())
                self.model.eval()
        if core is not None:
            core.close()
        self.trainer = None
        self._offload_to(self.model)
        self._day_morning(saved=bool(saved and saved.get("saved")))     # day learning
        self._night_report(report, saved=None if saved is None else bool(saved.get("saved")))  # research

    # ------------------------------------------------------------- fast connections
    def _fast_connections(self):
        """Its fast connections (``brain/plasticity.py``, ``--fast-connections``): traces between its
        regions written by each moment it lives, added to the night's weights (never changing them),
        given to the session's moments; what it made today before it stopped taken back from beside
        the checkpoint. None when the owner turned them off (a day's kept beside the checkpoint let go)
        or the brain has no connectome."""
        from brain.plasticity import FastConnections, mode_of, settings_of, sidecar

        kept = sidecar(self.args.checkpoint)
        if mode_of(self.args) == "off" or getattr(self.model, "connectome", None) is None:
            if kept.exists():
                kept.unlink()
            return None
        research = self.research
        record = (lambda row: research.write("fast", row, who="entity")) if research is not None else None
        fast = FastConnections(self.model, settings_of(self.args), record=record,
                               seed=int(getattr(self.args, "seed", 0) or 0), age=self._years)
        said = fast.restore(kept)
        if said != "nothing kept":
            print(f"[fast] the connections it made the day it stopped: {said}")
        if getattr(self.args, "fork_day_learning", None) == "frozen":         # a fork: nothing learned
            fast.freeze("fork", "a fork: nothing in it is learned from")
        self.session.fast = fast
        return fast

    def _release_fast(self) -> None:
        """A closed life lets go of its fast connections: every layer's hook taken off the brain
        (``LayerTraces.remove``), and the traces, the speech guard and the connections no longer
        holding the brain (a process that lives several lives kept each one's brain otherwise)."""
        fast = getattr(self, "fast", None)
        if fast is None:
            return
        layers = getattr(fast, "layers", None)
        if layers is not None:
            try:
                layers.remove()
            except Exception as error:  # noqa: BLE001 — closing never stops the stop
                print(f"[fast] its layers' hooks did not come off cleanly: {type(error).__name__}: {error}")
            for name in ("guard", "model", "owner", "groups"):
                if name in vars(layers):
                    setattr(layers, name, None)
            fast.layers = None
        for name in ("model",):
            if name in vars(fast):
                setattr(fast, name, None)
        self.fast = None
        session = getattr(self, "session", None)
        if session is not None and getattr(session, "fast", None) is fast:
            session.fast = None

    def _fast_at_night(self) -> None:
        """The start of the night (after the day learning's check, before the night's trainer takes the
        living brain's weights): each fast trace judged on the day's held-out moments, with it and
        without; what helped consolidated into the connectome's pathways (so the night trains it with
        the rest), under the continuity-of-self battery as a growth step is; the rest let go
        (``FastConnections.night``). Its row is written once the night's ``begin`` row is
        (``_fast_row``)."""
        fast = getattr(self, "fast", None)
        self._fast_decision = None
        if fast is None:
            return
        with self.lock:
            fast.freeze("night", "the night decides")
            self._fast_decision = fast.night(step=self._trained_step(), age=self._age(),
                                             keep=self._kept_under_continuity)
        print(f"[night] fast: {self._fast_decision['summary']}")

    def _fast_into(self, trainer) -> None:
        """(Under the life's lock, as the night's trainer takes the living brain's weights.) The
        pathways the living brain has and the trainer's does not (what the night's check consolidated,
        or an earlier night's no checkpoint saved yet) form in the trainer and join its optimizer
        (``connectome_training.form``), with the living brain's weights, so the night trains them and
        its checkpoint keeps them."""
        from brain.connectome_training import connectome_of, form

        living, training = getattr(self.model, "connectome", None), connectome_of(trainer)
        if living is None or training is None:
            return
        missing = [name for name in living.pathways if name not in training.pathways
                   and name in training._candidate_index]
        if not missing:
            return
        form(trainer, missing)
        for name in missing:
            training.pathways[name].load_state_dict(living.pathways[name].state_dict())
        print(f"[night] fast: {', '.join(missing)} join the night's training")

    def _kept_under_continuity(self, step, undo):
        """A consolidation taken under the continuity-of-self battery (``guarded``): undone past its
        thresholds. Before the battery has thresholds (its first ordinary nights) it is taken and said
        to be unjudged. Returns ``(kept, words)``."""
        from brain.eval.continuity_of_self import Being, NightLog, guarded, recorder

        log = NightLog.beside(self.args.checkpoint)
        if log.thresholds() is None:
            step()
            return True, f"not judged: {log.waiting()}"
        session = self.session
        life = getattr(session, "life", None)

        def being():
            return Being(model=self.model, cfg=self.cfg, device=self.device,
                         self_model=self.mind.self_model if self.mind is not None else None,
                         episodic=getattr(session, "episodic", None),
                         people=copy.deepcopy(getattr(life, "people", None)),
                         name=self.identity.name or "", life=getattr(session.continuity, "life", None),
                         experience_seconds=float(getattr(session.state, "experience_seconds", 0.0) or 0.0))
        taken = []

        def taking():
            taken.append(True)
            return step()
        try:
            done = guarded(taking, being, log, kind="consolidation", what="the day's fast connections consolidated",
                           undo=undo, record=recorder(self.research))
        except Exception as error:  # noqa: BLE001 — a battery that fails takes nothing back, and says so
            if not taken:
                step()
            return True, f"not judged: the battery failed ({type(error).__name__}: {error})"
        return (not done.undone), done.verdict.words()

    def _trained_step(self) -> int:
        """The step its checkpoint was trained to (a new pathway's birth), else its connectome's latest."""
        try:
            from brain.checkpoint import load_payload

            payload = load_payload(self.args.checkpoint, map_location="cpu", mmap=True)
            return int(payload.get("steps") or payload.get("step") or 0)
        except Exception:  # noqa: BLE001 — none saved yet
            connectome = getattr(self.model, "connectome", None)
            return max([0] + [int(e.step) for e in getattr(connectome, "events", [])])

    def _age(self) -> float:
        """Its developmental age (0..1), as its clock gives it."""
        target = float(getattr(self.cfg, "target_experience_seconds", 0.0) or 0.0)
        seconds = float(getattr(self.session.state, "experience_seconds", 0.0) or 0.0)
        return min(max(seconds / target, 0.0), 1.0) if target > 0 else 0.0

    def _years(self) -> float:
        """Its developmental age in years, as its curriculum gives it (``sensitive_periods.age_years``):
        what its sensitive periods, its born connections and its spontaneous waves go by."""
        from brain.sensitive_periods import age_years

        return age_years(self.cfg, float(getattr(self.session.state, "experience_seconds", 0.0) or 0.0))

    def _spontaneous(self, night: bool = False) -> None:
        """(Under the life's lock.) A phase of its own spontaneous waves (``brain/spontaneous.py``,
        ``--spontaneous-waves``): in infancy at a life's start and each morning, and, where the owner
        asked, in the night's quiet moments before it wakes; its row in the record."""
        from brain import spontaneous

        mode = str(getattr(self.args, "spontaneous_waves", "infancy") or "infancy")
        fast = getattr(self, "fast", None)
        if fast is None or not (spontaneous.due(mode, self._years()) or (night and spontaneous.due(mode, 0.0, True))):
            return
        done = spontaneous.live(self.session, moments=int(getattr(self.args, "spontaneous_moments", 64) or 0),
                                seed=int(getattr(self.args, "seed", 0) or 0) + len(self.nights))
        if done.get("moments"):
            fast._write_row({"event": "spontaneous waves", "moments": done["moments"],
                             "pathways": len(done["pathways"]), "layers": done["layers"],
                             "age": round(self._years(), 4), "night": bool(night)})

    def _fast_row(self) -> None:
        """The night's ``fast`` row: the decision with its numbers."""
        decision = getattr(self, "_fast_decision", None)
        if decision is not None and self.research is not None:
            self.research.night("fast", summary=decision["summary"], kept=decision["kept"],
                                report=_jsonable(decision["report"]))

    # ------------------------------------------------------------- day learning
    def _day_learning(self):
        """Its day learning (``brain/day_learning.py``, ``--day-learning``): a ``DayLearner`` on the
        living brain, the session's (which keeps each moment's errors), paced here (its steps take
        the time a tick has to spare: ``_day_work``), its ``day`` rows in the research record, and
        what it learned today before it stopped taken back from beside the checkpoint. None when
        the owner turned it off (a day's changes kept beside the checkpoint are let go then)."""
        from brain.day_learning import DayLearner, mode_of, sidecar

        mode = mode_of(self.args)
        kept = sidecar(self.args.checkpoint)
        if mode == "off":
            if kept.exists():
                kept.unlink()
                print("[day] day learning is off: the day's changes kept beside the checkpoint are let go")
            return None
        research = self.research
        record = (lambda row: research.write("day", row, who="entity")) if research is not None else None
        day = DayLearner(self.model, mode=mode, record=record)
        day.paced = True
        from brain.sensitive_periods import Periods                     # its sensitive periods

        day.at_age(Periods(self.cfg), self._years())
        said = day.restore(kept)
        if said != "nothing kept":
            print(f"[day] what it learned the day it stopped: {said}")
        if getattr(self.args, "fork_day_learning", None) == "frozen":         # a fork (research/targets.py)
            day.freeze("fork", "a fork: nothing in it is learned from")
        self.session.day = day
        return day

    def _day_work(self, began: float) -> None:
        """(Under the life's lock, at the end of a tick.) The day's learning, in the time this tick
        has to spare: with the world in lockstep or paced to the clock, a stage of a due step runs
        only where it fits what ``brain/growth/speed.py``'s ``tick_allowance`` gives a tick (a
        tick of the world, or the life's usual tick and one stage where that is longer); one that
        does not fit waits for a tick with more room. With ``--fast`` nothing waits on a clock:
        what is due runs."""
        day = getattr(self, "day", None)
        if day is None:
            return
        spent = time.perf_counter() - began
        if day.due:
            if getattr(self.args, "fast", False):
                day.work(None)
            else:
                import statistics

                from brain.growth.speed import tick_allowance

                usual = statistics.median(day.ticks) if day.ticks else spent
                day.work(tick_allowance(usual, day.estimate(day.next_stage())) - spent)
        day.ticks.append(spent)

    def _day_controls(self) -> None:
        """(Under the life's lock.) A research session whose protocol froze day learning
        (``day_learning = false``: its session's ``meta``) holds it still while it is open."""
        day = getattr(self, "day", None)
        record = getattr(self.research, "record", None)
        if day is None or record is None:
            return
        asked = sorted(sid for sid, info in (getattr(record, "open_sessions", {}) or {}).items()
                       if (info.get("meta") or {}).get("day_learning") is False)
        if asked:
            day.freeze("protocol", f"a protocol froze it for its session ({', '.join(asked)})")
        else:
            day.thaw("protocol")

    def _day_at_night(self) -> None:
        """The start of the night: whether the day's learning helped, measured on the day's
        held-out moments, each group's delta kept (folded into the weights the night trains) or
        dropped (``DayLearner.night``), under the life's lock, before the night's trainer takes the
        living brain's weights. Its row is written once the night's ``begin`` row is
        (``_day_row``)."""
        day = getattr(self, "day", None)
        self._day_decision = None
        if day is None:
            return
        with self.lock:
            self._day_decision = day.night()
            day.rest()                          # its tensors let go: the night's trainer has the memory
        print(f"[night] day: {self._day_decision['summary']}")

    def _voice_at_night(self) -> None:
        """The start of the night, under the life's lock: the bridge to its local voice judged
        (``Mind.night_of_the_voice``: the day's change kept where it lowered the held-out loss, undone
        where not) before its layer's fast trace is consolidated into it and before the night's trainer
        takes the living brain's weights, so what the night keeps, and the morning takes back, is the
        judged bridge with what the fast trace made permanent. Its phase (``voice``) says the decision."""
        self._voice_decision = None
        mind = getattr(self, "mind", None)
        if mind is None or getattr(mind, "voice_bridge", None) is None:
            return
        with self.lock:
            try:
                self._voice_decision = mind.night_of_the_voice()
            except Exception as error:  # noqa: BLE001 — a judgement that fails leaves the bridge as it is
                self._voice_decision = {"kept": False, "judged": False,
                                        "why": f"failed: {type(error).__name__}: {error}"}

    @staticmethod
    def _voice_summary(judged: Dict[str, object]) -> Dict[str, object]:
        """The ``voice`` phase's words for the bridge's judgement (``_voice_at_night``): its day kept,
        undone, or not judged at all (the judgement failed: the bridge left as it was)."""
        if judged.get("judged") is False:
            return {"summary": f"the voice bridge's day was not judged, and it is as it was ({judged.get('why')})",
                    "kept": False}
        return {"summary": f"the voice bridge's day {'kept' if judged.get('kept') else 'undone'} ({judged})",
                "kept": bool(judged.get("kept"))}

    def _day_row(self) -> None:
        """The night's ``day`` row: the decision with its numbers, as a phase's row is written."""
        decision = getattr(self, "_day_decision", None)
        if decision is not None and self.research is not None:
            self.research.night("day", summary=decision["summary"], kept=decision["kept"],
                                report=decision["report"])

    def _day_morning(self, saved: bool) -> None:
        """Morning: a new day on the weights the living brain has now. A night that saved its
        checkpoint saved what was folded into it; one that did not leaves it beside the
        checkpoint (``DayLearner.folded``) for a restart to take back. Its fast connections begin
        a new day too (on the connectome the night left)."""
        fast = getattr(self, "fast", None)                              # fast connections
        if fast is not None:
            with self.lock:
                fast.morning(saved)
                self._spontaneous(night=True)        # its own waves in the quiet before it wakes
        day = getattr(self, "day", None)
        if day is None:
            return
        with self.lock:
            day.morning(saved)
            from brain.sensitive_periods import Periods                 # its sensitive periods

            day.at_age(Periods(self.cfg), self._years())

    # ------------------------------------------------------------- each tick
    def tick(self) -> None:
        """One tick of its life. It perceives what the world sent; the night may take the tick over
        (going to bed, asleep, waking). Otherwise the line most likely said to it is answered by the self
        (or the session); its motor cortex chooses an action (a caregiver's hand may guide it early in
        life); the action, with its reply, is sent; what it felt is
        kept for its nights unless a session asked not to be learned from; and the research record gets
        the tick."""
        from brain.embodiment.life import decide, sent_and_felt
        from brain.embodiment.senses import INTEROCEPTION, NEEDS, stack
        from world.api import MEDIA_SPEAKERS

        self._replace_when_free()               # after a night that left a phase behind
        self._release_when_free()               # after a night: its trainer's memory given back
        being, session, cfg = self.being, self.session, self.cfg
        obs = being.observation
        began = time.perf_counter()                                     # life: latency
        world_before = self.timing["world_seconds"]
        # >>> research: what a participant did not agree may be recorded reaches nothing of
        # it (their words are not heard, their voice's sound and face are not kept); the
        # record says only that they spoke (brain/research/capture.py, withhold)
        if self.research is not None:
            from brain.research.capture import withhold

            self._withheld_lines = withhold(obs, self.research.consents())
        # <<< research
        if getattr(session, "life", None) is not None:      # life memory: what it lived, kept
            with self.lock:
                session.life.observe(obs)
        research, night_was = self.research, self.night.state          # research
        override = self.night.tick(obs)
        if self.night.state != night_was and self.night.state in ("waking", "awake"):
            self._wake_senses()             # night teacher: a night that ended without its morning too
        if research is not None and self.night.state != night_was:      # research
            self._night_moved(night_was, self.night.state)
        if research is not None:                                        # research: sessions
            self._close_stale()                                         # nobody ended
        if override is not None:
            if research is not None:                                    # research
                self._record_resting(obs, override)
            self._send(override, "none")
            self._status(obs, override, asleep=self.night.state != "awake")
            self._timed(began, world_before)
            return
        with self.lock:
            # >>> research: what it heard and what happened, before it answers; its inside
            # sampled on this tick (the region hooks measure only on such a tick)
            self._learning_now()
            self._advised_now(obs.tick)                                 # advisor: what it answered since
            sample = research is not None and research.state_due()
            heard_rows = self._record_heard(obs) if research is not None else {}
            # <<< research
            moment = being.perceive(cfg)
            if self.computer is not None:                               # computer: at its desk?
                self.computer.observe(obs)
            world = {k: v.to(self.device) for k, v in stack([moment], session.tokenizer, cfg).items()}
            from brain.selfhood import empathy                              # friendship
            world.update({k: v.to(self.device) for k, v in
                          empathy.stack([moment], [being], session.tokenizer, cfg).items()})
            session.world = world
            session.world_body = dict(zip(INTEROCEPTION, moment.interoception))
            self.body.feel({"posture": obs.body.posture, "holding": obs.body.holding,
                            "asleep": obs.body.asleep, **session.world_body})
            if "vision" in cfg.modalities and being.views:
                frame = (being.views[-1].permute(1, 2, 0).clamp(0, 1) * 255).byte().cpu().numpy()
                session.see(frame)
                # What the view holds, as the world (or the robot's face detector) says: people, things.
                session.percepts = (list(obs.seen), dict(getattr(obs, "camera", None) or {}))
            self._hear_sound()                                          # life: voices, as sound
            # Words someone in the house said; a film's lines are heard (perceived below)
            # but not answered: nobody on a screen is talking to it.
            spoken = [h for h in obs.heard
                      if h.text and not h.own and h.speaker not in MEDIA_SPEAKERS]
            reply, result, words = None, None, ""
            # The line most likely said to it (brain/embodiment/addressee.py): naming it,
            # facing it, near, a reply to it, its owner's or a session participant's; lines
            # between other people are heard (perceived below), not answered.
            # It answers to the name it has learned it is called (``Addressee.own_name``), never the
            # name the household keeps for it.
            said = self.addressee.choose(obs, spoken, owner=self.owner,
                                         participants=self._session_participants())
            if said is not None:
                # A line the speech host was unsure of (brain/embodiment/senses.py ``unsure``)
                # is answered as heard: unclear, so it can ask again; and it never names it.
                from brain.embodiment.senses import unsure

                clear = not unsure(said)
                words = said.text if clear else f"(unclear) {said.text}"
                # >>> life: only its owner names it, in words heard clearly: the household's record of
                # what people call it, and the world told (bookkeeping; its brain is not told)
                given = self.identity.hear(said.text, said.speaker, self.owner) if clear else None
                if given:
                    self.named(given, said.speaker)
                # <<< life
            if self.mind is not None:
                # think: its turn, or its own thought, in the time this tick has to spare: on a slow
                # machine across several ticks, the house never waiting for it (``_mind_turn``)
                said, result = self._mind_turn(obs, moment, said, words, heard_rows, began)
            elif said is not None:
                result = session.respond(words, said.speaker or "someone")
            else:
                session.perceive(moment.heard_text)
                if self.computer is not None:           # computer: alone at it, it may look something up
                    self.computer.idle(self.mind)
            if result is not None:
                reply = result["reply"]
                self.replies.append((obs.tick, said.text, said.speaker, reply))
            outputs = session.last_outputs
            converses = getattr(self.model.language_production, "converses", False)
            may = self.pace.may(obs)
            busy = self._turn is not None               # think: no remark of its own while it thinks
            actions, chosen = decide(self.model, outputs, [moment], session.tokenizer,
                                     greedy=False, say_max=24, speak=(may or not converses) and not busy)
            action = actions[0]
            if busy and self._turn.kind == "turn":      # think: answering someone, it stops to think
                action = dataclasses.replace(action, forward=0.0, strafe=0.0, turn=0.0, verb="none",
                                             target=None, say=None)
            if converses:                               # its own remarks: not all the time, nor the same
                action.say = self.pace.remark(action.say, obs.tick) if not reply else None
            # >>> life: early in life a caregiver's hand may guide (``--live-guidance``)
            led, guided = None, False
            if self.guidance > 0.0:
                from brain.embodiment import caregiver

                self.hand = getattr(self, "hand", None) or caregiver.Hand()
                led = self.hand(obs, rng=self.rng)
                guided = led is not None and self.rng.random() < self.guidance
            sent = led if guided else action
            if reply:
                sent.say = " ".join("".join(c if c.isprintable() else " " for c in reply)
                                    .split())[:200] or None
                if sent.say:
                    self.pace.said(sent.say, obs.tick)
            if sent.say and self.wander is not None:    # think: its mind is on what it said
                self.wander.heard(obs.tick)
            # <<< life
            # >>> friendship: whom it is speaking to
            self.friendship.addressing = (self.friendship.key_of(said.speaker, "")[0]
                                          if said is not None and said.speaker else None)
            # <<< friendship
            from brain.embodiment.life import learn_compass, tune_instincts, withdrawal_strength

            years = self._years()                       # instincts: the reflex at its strength at this age
            sent, reflex = self.reflex(obs, sent, withdrawal_strength(self.model, years),
                                       carried=self.being.perceiver.carried)
            if reflex:                                  # not its own choice; the step back is shown to it
                led, guided = (sent if reflex == "back" else led), True
            if self.computer is not None:               # computer: what its look-up brought, on its screen
                sent.page = self.computer.take_page()
            feel = sent_and_felt(self.model, outputs, [moment], [sent])
            record = self._live_tick(moment, sent, {k: v[0] for k, v in chosen.items()},
                                     led=led, guided=guided)
            feel([being], [record])
            # Instincts: their gains tuned by the moment while the day learns (judged at its night).
            tune_instincts(self.model, cfg, self.day, outputs, [sent], [record.reward], [bool(reflex)], years)
            learn_compass(self.model, self.day, outputs)     # the inner compass learns from the moment
            tokens = session.tokenizer.encode(moment.heard_text)
            if self._learning:              # research: learn:false sessions are not relived
                from brain.embodiment.activities import private_view

                self.recorder.add(record, {k: v[0] for k, v in world.items()}, tokens,
                                  frame=being.views[-1] if "vision" in cfg.modalities
                                  and being.views else None,
                                  private=private_view(obs))     # a shared screen or a call: never archived
            else:
                self._unlearned_ticks += 1
            needs = dict(zip(NEEDS, world["needs"][0].tolist()))
            self._status(being.observation, sent, value=float(chosen["value"][0]),
                         needs=needs)
            if research is not None:                                    # research
                self._record_tick(obs, said, result, heard_rows, sent, action, guided,
                                  {k: v[0] for k, v in chosen.items()}, needs, sample)
            self._rest_of_tick()                                        # think: what follows a turn
            self._day_work(began)                                       # day learning
        self._timed(began, world_before)

    # >>> think ------------------------------------------------- thinking across ticks
    def _mind_turn(self, obs, moment, said, words: str, heard_rows: dict, began: float):
        """(Under the life's lock.) The Mind's part of this tick (brain/agency/thinking.py). A line said
        to it begins a turn (``Mind.turn_steps``), its mind wandering let go to listen; a line said while
        it is still answering waits for that turn to end. With nothing asked of it its mind may wander
        (``Wander``, ``Mind.wander_steps``: its policy's choice). A turn or thought in progress takes the
        steps that fit what this tick has to spare (``_turn_seconds``; at least one, so it moves on) and
        goes on next tick: on a slow machine it thinks and answers across several ticks, the house never
        waiting for it. Answering someone, its own turn's moments are its perception; its mind wandering,
        it perceives the world each tick and goes on doing what it does. Returns the line a turn that
        ended this tick answered (else ``said``), and that turn's result (else None)."""
        from brain.agency.thinking import Unfinished

        turn = self._turn
        if said is not None:
            if self.wander is not None:
                self.wander.heard(obs.tick)
            if turn is not None and turn.kind == "wander":
                turn.close()                                # it stops wandering to listen
                turn = self._turn = None
            if turn is None:
                turn = self._turn = Unfinished(self.mind.turn_steps(words, said.speaker or "someone"),
                                               "turn", said, heard_rows.get(id(said)))
            else:
                self._waiting = (said, words, heard_rows.get(id(said)))
        elif turn is None and self._waiting is not None:
            line, waited, answers = self._waiting
            self._waiting = None
            turn = self._turn = Unfinished(self.mind.turn_steps(waited, line.speaker or "someone"),
                                           "turn", line, answers)
        if turn is None or turn.kind == "wander":
            self.session.perceive(moment.heard_text)
            if self.computer is not None:           # computer: alone at it, it may look something up
                self.computer.idle(self.mind)
            if turn is None and self._may_wander(obs):
                self.wander.opened(obs.tick)
                turn = self._turn = Unfinished(self.mind.wander_steps(self._wandering_topic(obs)), "wander")
        if turn is None:
            return said, None
        done = turn.advance(self._turn_seconds(began))
        self._turn_end = time.perf_counter()
        if not done:
            return said, None
        self._turn = None
        self.thinking = (self.thinking + [turn.measured()])[-64:]
        if turn.kind == "wander":
            thought = turn.value
            if thought is not None:
                self.wander.thought(obs.tick)
                if self.research is not None:
                    self.research.said(thought.text, kind="thought", tick=obs.tick)
            return said, None
        self._learn_from_turns()
        self._bound_pending()
        if turn.answers is not None:
            heard_rows[id(turn.said)] = turn.answers
        return turn.said, turn.value

    def _rest_of_tick(self) -> None:
        """What the tick took after its turn's steps (its motor cortex, the record): kept as a running
        estimate, so a turn's steps leave the rest of the tick its time (``_turn_seconds``)."""
        end = getattr(self, "_turn_end", None)
        if end is not None:
            self._rest_s = 0.8 * self._rest_s + 0.2 * (time.perf_counter() - end)
            self._turn_end = None

    def _may_wander(self, obs) -> bool:
        """Whether its mind may wander now: it can think, it is awake, no one is waiting for an answer,
        and ``Wander`` gives an opening."""
        from brain.agency.thinking import can_think

        return (self.wander is not None and self._waiting is None and not obs.body.asleep
                and can_think(self.mind) and self.wander.due(obs.tick))

    def _wandering_topic(self, obs) -> str:
        """What its mind wanders over: the last line said to it, within a few minutes; else nothing in
        particular (the moment)."""
        from brain.agency.talk import RECENT
        from world.api import TICK_SECONDS

        if self.replies:
            tick, heard, _speaker, _reply = self.replies[-1]
            if 0 <= obs.tick - tick <= RECENT / TICK_SECONDS:
                return str(heard)
        return ""

    def _turn_seconds(self, began: float) -> Optional[float]:
        """What this tick has to spare for a turn in progress: a tick of the world less what the tick
        took so far and what the rest of it usually takes (None with ``--fast``: all of it now)."""
        if getattr(self.args, "fast", False):
            return None
        from world.api import TICK_SECONDS

        return max(TICK_SECONDS - (time.perf_counter() - began) - self._rest_s, 0.0)

    def _settle_turn(self, close: bool = False) -> None:
        """(Under the life's lock.) A turn in progress ended at once (the page's turn comes next: its
        answer is said on the next tick), a wandering thought let go; at night (``close``) both let go:
        it fell asleep thinking."""
        with self.lock:
            turn = self._turn
            if turn is None:
                return
            if close or turn.kind == "wander":
                turn.close()
                self._turn = None
                if close:
                    self._waiting = None
                return
            turn.finish()

    def thinking_cost(self) -> Dict[str, object]:
        """What its turns and thoughts across ticks cost lately: how many, the ticks each took, and the
        longest any tick spent on one (the house waited no longer than that)."""
        done = list(self.thinking)
        return {"count": len(done), "ticks": [d["ticks"] for d in done],
                "longest_tick_s": max((d["longest_tick_s"] for d in done), default=0.0),
                "in_progress": None if self._turn is None else self._turn.measured()}
    # <<< think

    # >>> research ---------------------------------------------- what the tick writes
    def _record_heard(self, obs, **extra) -> dict:
        """A ``heard`` row for each line heard this tick (its own voice heard back is in
        its ``said`` rows), and a ``world`` row for what happened; the rows by line."""
        rows = {}
        withheld, self._withheld_lines = list(getattr(self, "_withheld_lines", ())), []
        for heard in obs.heard:
            if heard.text and not heard.own:
                row = self.research.heard(heard, tick=obs.tick, **extra)
                if row is not None:
                    rows[id(heard)] = row["seq"]
        for heard in withheld:                  # they spoke; their words are not recorded
            self.research.heard(heard, tick=obs.tick, **extra)
        self.research.world(obs, tick=obs.tick)
        return rows

    def _record_tick(self, obs, said, result, heard_rows, sent, own, guided, chosen, needs,
                     sample) -> None:
        """What it said (the Mind's thoughts and reply, with the line it answers; or its
        own speech, with how sure it was), each marked whether it was a question (asking by
        confidence, ``brain/research/asking.py``), what it did, and — on a sampled tick —
        its inside."""
        from brain.research.asking import is_question
        from brain.research.capture import inner_state, mind_policy
        from world.api import VERBS

        research, tick = self.research, obs.tick
        if result is not None and said is not None:
            # What was said aloud is the reply made speakable and cut to 200 characters:
            # its length, when that differs (the words are the reply's, sealed in it).
            extra = ({"aloud_chars": len(sent.say)}
                     if sent.say and sent.say != result.get("reply") else {})
            if self.mind is not None:
                extra["policy"] = mind_policy(self.mind)
            # asking by confidence (brain/research/asking.py): whether it asked
            extra["question"] = is_question(result.get("reply"))
            research.turn(result, to=said.speaker or "someone", tick=tick,
                          answers=heard_rows.get(id(said)), **extra)
            labelled = self._label_request(said.text, result.get("reply") or "")   # friendship: a label
            if labelled is not None:
                labelled["answers"] = heard_rows.get(id(said))
                research.write("request", labelled, who=said.speaker or "", tick=tick)
        elif sent.say:
            # asking by confidence (brain/research/asking.py): a question or not, and how
            # sure it was when it said it (its metacognition's, as the state rows hold it)
            research.said(sent.say, kind="speech", tick=tick, question=is_question(sent.say),
                          confidence=inner_state(self.session).get("confidence"))
        research.action(sent, guided=guided, tick=tick, own=own)
        if not sample:
            return
        policy = {}
        if "verb_probs" in chosen:
            policy = {verb: round(float(p), 4) for verb, p in zip(VERBS, chosen["verb_probs"].tolist())}
            policy["speak"] = round(float(chosen["speak_p"]), 4)
        body = obs.body
        research.state({
            "needs": {k: round(float(v), 4) for k, v in needs.items()},
            "body": {k: round(float(v), 4) for k, v in (self.session.world_body or {}).items()},
            **inner_state(self.session), "policy": policy,
            "value": round(float(chosen["value"]), 4), "agency": round(float(self.being.last_agency), 4),
            "asleep": bool(body.asleep), "night": self.night.state,
            "place": getattr(getattr(self.session, "life", None), "place", "") or None,
            "posture": body.posture, "holding": body.holding,
            "learning": self._learning, **self._friendship_state()}, tick=tick)

    def _friendship_state(self) -> dict:
        """Its bonds (by name: sealed, ``record.MAY_NAME``) and how the people it cares
        about seem to feel, for a ``state`` row (``docs/friendship.md``)."""
        friendship = getattr(self, "friendship", None)
        if friendship is None:
            return {}
        from brain.selfhood.empathy import felt_for_others

        return {"bonds": friendship.snapshot(),
                "felt_for_others": round(felt_for_others(self.session.last_outputs,
                                                         self.session.world), 4)}

    def _record_resting(self, obs, sent) -> None:
        """A tick the night's routine took (to bed, asleep, waking): what reached it while
        the brain did not perceive, what its body did when it did anything, and — on a
        sampled tick — its body's state."""
        from brain.embodiment.senses import INTEROCEPTION, interoception, needs

        research, night = self.research, self.night.state
        sample = research.state_due(arm=False)       # the brain does not run on such a tick
        self._record_heard(obs, night=night)
        if sent.verb != "none" or any(abs(v) > 1e-6 for v in (sent.forward, sent.strafe, sent.turn)):
            research.action(sent, guided=True, tick=obs.tick, by="night")
        if sample:
            body = obs.body
            research.state({
                "needs": {k: round(v, 4) for k, v in needs(body).items()},
                "body": dict(zip(INTEROCEPTION, (round(v, 4) for v in interoception(body)))),
                "asleep": bool(body.asleep), "night": night,
                "place": getattr(getattr(self.session, "life", None), "place", "") or None,
                "posture": body.posture, "holding": body.holding,
                "learning": self._learning}, tick=obs.tick)

    def _page_turn(self, args, kwargs, result) -> None:
        """A turn taken outside the world (the page's ``/api/say`` or its microphone): the
        words that reached it and its answer, marked ``via: page``, and how the words came
        as the page says (``source``: ``typed``, or ``speech`` with the ear's ``confidence``)."""
        heard = args[0] if args else kwargs.get("heard", "")
        speaker = args[1] if len(args) > 1 else kwargs.get("speaker", "you")
        from brain.research.capture import mind_policy, reached

        row = self.research.words(str(heard), speaker=str(speaker or ""), via="page", **reached())
        self.research.turn(result, to=str(speaker or ""), via="page", policy=mind_policy(self.mind),
                           answers=row["seq"] if row is not None else None)

    def _advised_now(self, tick: Optional[int]) -> None:
        """What its advisor answered since it asked, taken in on the life's thread (docs/advisor.md):
        perceived as the advisor's words before this moment's perception. The world never waited
        for it: it answers in wall time, whatever the pace."""
        if self.mind is None or not hasattr(self.mind, "take_advice"):
            return
        for model in self.mind.instruments.consultants.values():
            if callable(getattr(model, "submit", None)):
                model.tick = tick
        for came in self.mind.take_advice():
            print(f"[advisor] {came['who']} " + (f"answered in {float(came['seconds'] or 0):.0f} s" if came["answered"]
                                                 else "did not answer") + f" (confidence {came['gain']:+.3f})")

    def _learning_now(self) -> None:
        """(Under the life's lock.) What may be learned from follows the record: a session
        can end without the life's lock — a welfare rule ends sessions from inside the
        record, and a record listener must never take this lock (the tick holds it while
        it writes) — so each tick and each turn look."""
        if self.research is not None:
            learning = self.research.learning()
            if learning != self._learning:
                self._learning_changed(learning)
            self._day_controls()                                        # day learning

    def _learning_changed(self, learning: bool) -> None:
        """A research session began or ended (under the life's lock): while any open one
        asked not to be learned from, nothing lived goes to the night's relived stretches,
        journal lines go aside (``journal.txt.unlearned``), and the policy's queued
        rewards are dropped at each change, so no turn inside it trains it."""
        if learning == self._learning:
            return
        self._learning = learning
        day = getattr(self, "day", None)                                # day learning: held still
        if day is not None:
            if learning:
                day.thaw("research")
            else:
                day.freeze("research", "a research session asked not to be learned from")
        fast = getattr(self, "fast", None)                              # fast connections: as still
        if fast is not None:
            if learning:
                fast.thaw("research")
            else:
                fast.freeze("research", "a research session asked not to be learned from")
        if self.mind is not None:
            self.mind.journal = self._journal_now(self._journal)
            for queued in getattr(self.mind, "PENDING", ()):
                pending = getattr(self.mind, queued, None)
                if hasattr(pending, "clear"):
                    pending.clear()
        self.recorder.gap()

    def _learn_from_turns(self) -> None:
        """(Under the life's lock, after a turn in the world.) The policy trained on what
        its last choices did, every ``learn_every`` turns, as a turn on the page does
        (``brain/interface/server.py``) and ``talk.py``'s: the same ``Mind.improve``, the
        same minimum batch, and only while learning is on (``_learning``, which follows
        the research record: no session open that asked not to be learned from). Before,
        turns in the world only queued their inputs, and what it learned about when to
        think, ask or consult came from the page alone (``docs/soak.md``, finding I). One
        step of the policy on the few states queued since: 2.7 ms on the tiny brain on one
        core (4.4 at most), every fourth turn, against a tick's ~30."""
        self._world_turns += 1
        every = max(int(getattr(self.args, "learn_every", 4) or 4), 1)
        if self._world_turns % every or not self._learning:
            return
        update = self.mind.improve()
        if update is not None:
            self.policy_updates += 1

    def _bound_pending(self) -> None:
        """The policy inputs the Mind queued, at most ``PENDING_TURNS`` of the newest (its queues,
        ``Mind.PENDING``, grow together, one entry a turn, so they stay aligned)."""
        for queued in getattr(self.mind, "PENDING", ()):
            pending = getattr(self.mind, queued, None)
            if isinstance(pending, list) and len(pending) > self.PENDING_TURNS:
                del pending[:-self.PENDING_TURNS]

    def _journal_now(self, journal):
        """The journal what it is told goes to now: aside while learning is off."""
        if journal is None or self._learning:
            return journal
        from brain.research.capture import held_journal

        return held_journal(journal)
    # <<< research

    def _session_participants(self) -> set:
        """The people in its open research sessions, if it keeps a research record (a
        hook for whom it answers; ``brain.embodiment.addressee.session_participants``)."""
        from brain.embodiment.addressee import session_participants

        return session_participants(getattr(self, "research", None))

    # >>> life -------------------------------------------------- acting, timing, sound
    def _send(self, action, kind: str):
        began = time.perf_counter()
        try:
            return self.being.send(action, kind)
        finally:
            self.timing["world_seconds"] += time.perf_counter() - began

    def _live_tick(self, moment, sent, chosen, led=None, guided: bool = False):
        from brain.embodiment.life import live_tick

        began = time.perf_counter()
        try:
            return live_tick(self.being, moment, sent, chosen, led=led, guided=guided)
        finally:
            self.timing["world_seconds"] += time.perf_counter() - began

    #: How long the morning waits for a phase left behind to let go of the night's brain before it
    #: places the living brain on the offload's cards all the same (and again once it has).
    LEFT_BEHIND_WAIT = 30.0

    def _offload_after(self, report) -> None:
        """The living brain placed on the offload's cards after a night that left a phase behind
        (``NightReport.behind``): the phase still computes with the night's brain and holds its
        memory on the cards, so the room measured now would be too small and the day would stream
        what it could keep. It waits ``LEFT_BEHIND_WAIT`` seconds for the phase to end; if it has
        not, it places the living brain now (the day goes on) and again once the phase has ended
        (``_replace_when_free``, at a tick)."""
        behind = [t for t in getattr(report, "behind", None) or [] if t.is_alive()]
        until = time.monotonic() + float(self.LEFT_BEHIND_WAIT)
        for thread in behind:
            thread.join(max(until - time.monotonic(), 0.0))
        self._replace_after = [t for t in behind if t.is_alive()]
        self._offload_to(self.model)
        if self._replace_after and getattr(self, "offload", None) is not None:
            print(f"[compute] {', '.join(t.name for t in self._replace_after)} still runs: the living brain "
                  f"is placed again once it has ended")

    def _replace_when_free(self) -> None:
        """Once every phase the night left behind has ended, the living brain placed again on the
        offload's cards, in the room they have now (``_offload_after``)."""
        waiting = getattr(self, "_replace_after", None)
        if waiting and not any(t.is_alive() for t in waiting):
            self._replace_after = []
            self._offload_to(self.model)

    def _offload_to(self, model) -> None:
        """On the offload path, ``model``'s layers resident on its cards first, the other's
        streamed: by night the night's trainer on every card the life was given (the world draws
        nothing while it sleeps: --rest-render), by day the living brain on the first; else
        nothing."""
        offload = getattr(self, "offload", None)
        if offload is None:
            return
        from brain import compute

        night = model is not self.model
        # By night its steps' rows (tuned by ./hbp fit --measure): the card that trains the language
        # head keeps room for that (brain/offload.py, head_training_bytes); by day nothing trains.
        rows = max(int(getattr(self, "_night_rows", 0) or getattr(self.args, "night_rows", 4) or 4), 1) \
            if night else None
        offload.retarget(compute.cards_of(self.compute, every_card=night), [], rows=rows)
        trainer = getattr(self, "trainer", None)
        if night and trainer is not None and trainer.model is model:
            offload.attach_trainer(trainer)      # what it grows tonight goes to the card at once
        else:
            offload.attach(model)
        if night:
            offload.attach(self.model)
        print(f"[compute] {'by night' if night else 'by day'}: {offload.describe()}")

    def _timed(self, began: float, world_before: float) -> None:
        spent = time.perf_counter() - began
        world = self.timing["world_seconds"] - world_before
        self.timing["ticks"] += 1
        self.timing["seconds"] += spent
        self.timing["brain_seconds"] += max(spent - world, 0.0)

    def latency(self) -> Dict[str, float]:
        """Per tick, measured: the whole tick, the world's part (``act`` until the next
        observation, which a lockstep world returns after its step) and the brain's."""
        t = self.timing
        n = max(t["ticks"], 1)
        return {"ticks": t["ticks"], "ticks_per_second": t["ticks"] / max(t["seconds"], 1e-9),
                "tick_ms": 1000 * t["seconds"] / n, "world_ms": 1000 * t["world_seconds"] / n,
                "brain_ms": 1000 * t["brain_seconds"] / n}

    def tick_shares(self) -> Dict[str, object]:
        """``latency`` for the owner's page and the console (``/api/life/latency``): its figures rounded, the
        brain's and the world's share of a tick (0..1), and the tick's budget in real time (``TICK_SECONDS``)."""
        from world.api import TICK_SECONDS

        out: Dict[str, object] = {k: round(v, 3) if isinstance(v, float) else v for k, v in self.latency().items()}
        whole = float(out["brain_ms"]) + float(out["world_ms"])
        out.update(brain_share=round(float(out["brain_ms"]) / whole, 3) if whole > 0 else None,
                   world_share=round(float(out["world_ms"]) / whole, 3) if whole > 0 else None,
                   budget_ms=round(1000 * TICK_SECONDS, 1), lockstep=bool(getattr(self.args, "lockstep", False)),
                   t=round(time.time(), 3))
        return out

    def _hear_sound(self) -> None:
        """Voices as sound (a world that sends them, to a brain that hears): the owner's, and
        the household's (``world/voices.py``). PCM16 the world delivered with this
        observation goes to its ear, as loud as it was where it stands."""
        if "hearing" not in self.cfg.modalities:
            return
        chunks = getattr(self.world, "audio", {}).pop(self.being.name, None)
        if not chunks:
            return
        import numpy as np

        for meta, pcm in chunks:
            samples = np.frombuffer(pcm[: len(pcm) // 2 * 2], dtype="<i2").astype(np.float32) / 32768.0
            rate = int(meta.get("rate", self.cfg.sample_rate) or self.cfg.sample_rate)
            if rate != self.cfg.sample_rate and samples.size:
                index = np.linspace(0, samples.size - 1, int(samples.size * self.cfg.sample_rate / rate))
                samples = np.interp(index, np.arange(samples.size), samples).astype(np.float32)
            self.session.listen(samples * float(meta.get("loudness", 1.0) or 1.0),
                                self.cfg.sample_rate)
    # <<< life

    def _status(self, obs, action, asleep: bool = False, value: float = float("nan"),
                needs: Optional[dict] = None) -> None:
        """What its page shows of it now (``session.embodied``): its name, its world, whether it is
        asleep, the house's clock, its last action, its needs, its felt agency, the value its motor cortex
        put on that choice, and the world's last twelve events."""
        # Felt agency: how much of what followed its last action its cerebellum credits to
        # that action (``brain/embodiment/forward.py``) — what it perceives next moment.
        agency = self.being.last_agency
        self.events = (self.events + list(obs.events))[-12:]
        hours = obs.clock % 24.0
        self.session.embodied = {
            "name": self.identity.name or "(no name yet)", "world": self.args.world,
            "asleep": bool(obs.body.asleep),
            "night": self.night.state, "clock": f"{int(hours):02d}:{int(hours % 1 * 60):02d}",
            "action": {"forward": action.forward, "strafe": action.strafe, "turn": action.turn,
                       "look": list(action.look), "verb": action.verb, "target": action.target,
                       "say": action.say},
            "needs": needs or {}, "agency": agency, "value": value, "events": self.events,
        }

    # ---------------------------------------------------------------- running
    def run(self, ticks: Optional[int] = None) -> None:
        """Lives tick after tick until stopped (/quit) or ``ticks`` are lived, each tick paced to the
        world's ``TICK_SECONDS`` unless --fast or the world is served elsewhere (it paces the ticks then);
        a world in lockstep (``--lockstep``) is paced here too: at most one tick a ``TICK_SECONDS``;
        paused while its disk is too full to keep what it lives (``brain.diskspace.Guard``)."""
        from brain.diskspace import Guard
        from world.api import TICK_SECONDS

        # Its disk (docs/data.md, "When the disk fills"): nothing it keeps is let go to make room,
        # so with too little space left, or a write refused for want of it, it pauses, says so,
        # and lives on once there is room again.
        disk = getattr(self, "disk", None) or Guard([Path(self.args.checkpoint).resolve().parent, Path.home()])
        self.disk = disk
        count = 0
        while self.running and (ticks is None or count < ticks):
            if disk.paused():
                time.sleep(1.0)
                continue
            began = time.monotonic()
            try:
                self.tick()
            except OSError as error:
                if not disk.failed(error):
                    raise
                continue
            count += 1
            # A world that waits for it (lockstep) is paced here: never a tick faster than the clock.
            if not self.args.fast and (not self.paced or getattr(self.args, "lockstep", False)):
                time.sleep(max(TICK_SECONDS - (time.monotonic() - began), 0.0))

    def until(self, predicate, ticks: int) -> int:                     # life: tests, scripts
        """Live until ``predicate(self)`` holds or ``ticks`` have passed; the ticks lived."""
        for count in range(1, ticks + 1):
            self.tick()
            if predicate(self):
                return count
        return ticks

    def embodied(self, say: Callable[[str], None] = print) -> List[str]:
        """The embodied self-awareness measures in held-out rooms (mirror mark, contingency, agency,
        ownership), each line said as it comes, recorded as a ``measure``; its lines."""
        from brain.eval.embodied import embodied_command

        say("Measuring in held-out rooms (mirror mark, contingency, agency, ownership)...")
        with self.lock:
            lines = []
            for text in embodied_command(self.model, self.cfg, age_years=self.session.state.age_years):
                say(text)
                lines.append(text)
            self.model.eval()
        if self.research is not None:                                   # research
            self.research.measure("embodied", lines=lines)
        return lines

    def how(self) -> str:
        """How it is, in its own words where it has a Mind, else its body's."""
        with self.lock:
            return self.mind.how_are_you() if self.mind is not None else self.body.describe()

    def command(self, line: str) -> None:
        """One typed line: /quit, /embodied (measured in held-out rooms, and recorded), /how,
        /name, /latency, /improve-status; anything else is said to it by the fake world's person, where
        there is one. The page's API answers the same (``life_routes``), with its page token."""
        line = line.strip()
        if not line:
            return
        if line in ("/quit", "/exit"):
            self.running = False
        elif line == "/embodied":
            self.embodied()
        elif line == "/how":
            print(self.how())
        elif line == "/name":                                           # life
            print(self.identity.describe())
        elif line == "/latency":                                        # life
            print(", ".join(f"{k} {v:.1f}" for k, v in self.latency().items()))
        elif line == "/improve-status":                                 # improve
            from brain.agency.improve import status_command

            print("\n".join(status_command(self.args.checkpoint, self.mind)))
        else:
            from brain.embodiment.fake_world import FakeWorld

            if isinstance(self.world, FakeWorld) and self.world.person is not None:
                self.world.person.say(line)      # the fake room's person says it for you
            else:
                print("(speak to it in the world: open the world's page, join as a "
                      "visitor and talk where it can hear you)")

    def save(self) -> None:
        """Saves what it lives with: its session (its mind state and episodes), what it
        watched and read, the names it knows and the words its computer met, its name, its
        friendships, and the self beside the checkpoint. Each is saved whether or not one
        before it failed; every failure is said, and raised at the end (``SaveFailed``)."""
        from brain.memory.state import save_each

        steps = [("its session", self.session.save)]
        activity = getattr(self.being, "activity", None)                # films, books, choices
        if activity is not None:
            from brain.embodiment.activities import folder_beside

            steps.append(("what it watched and read", lambda: activity.save(folder_beside(self.args.state))))
        steps.append(("the names it knows", lambda: _write_kept(kept_file(self.args, "addressee.json"),
                                                                self.addressee.state())))
        if self.computer is not None:
            steps.append(("what its computer met", lambda: _write_kept(kept_file(self.args, "computer.json"),
                                                                       self.computer.state())))
        steps.append(("its name", self.identity.save))                 # life
        bonds = getattr(getattr(self, "friendship", None), "bonds", None)   # friendship
        if bonds is not None and bonds.path is not None:
            steps.append(("its friendships", bonds.save))
        if self.mind is not None:
            from brain.agency.build import save_mind

            steps.append(("its self", lambda: save_mind(self.mind, self.args.checkpoint)))
        day = getattr(self, "day", None)                                # day learning
        if day is not None:
            from brain.day_learning import sidecar

            steps.append(("what it learned today", lambda: day.save(sidecar(self.args.checkpoint))))
        fast = getattr(self, "fast", None)                              # fast connections
        if fast is not None:
            from brain.plasticity import sidecar as fast_sidecar

            steps.append(("the connections it made today", lambda: fast.save(fast_sidecar(self.args.checkpoint))))
        with self.lock:
            save_each(steps)

    def close(self, reason: str = "closed") -> None:                     # life
        """Leave the world (the body goes) and stop the feature port it opened; its life
        memory is closed (saved, the lifelog's writer lock let go); the research record
        gets ``life.stop`` and, if this life opened it, is closed."""
        try:
            self.world.leave(self.being.name)
        finally:
            recorder = getattr(self, "recorder", None)
            if recorder is not None and hasattr(recorder, "close"):
                recorder.close()                     # the day's frames on disk
            nerves = getattr(self, "nerves", None)
            if nerves is not None:
                nerves.stop()
            server = getattr(self.args, "_feature_server", None)
            if server is not None:
                server.stop()
                self.args._feature_server = self.args._features = None
            snapshots, self.snapshots = getattr(self, "snapshots", None), None
            if snapshots is not None and hasattr(snapshots, "close"):  # research: replay
                try:
                    # A session still open: its last segment is sealed now, and given its
                    # row (segments a session's end already gave a row are not again).
                    sealed = [{k: v for k, v in info.items() if k != "_returned"}
                              for info in snapshots.close() if not info.get("_returned")]
                    if sealed and self.research is not None and not self._stopped:
                        from brain.research import replay

                        replay.seal(self.research.record, sealed)
                except Exception as error:  # noqa: BLE001 — the record goes on
                    print(f"[replay] the last snapshots were not sealed: {type(error).__name__}: {error}")
            # The life memory is kept open per folder for the whole process
            # (``recollection._OPEN``) and holds the brain through its voice listener: a
            # process that lives several lives (forks: the battery, protocols, studies)
            # kept every one of them, brain, stores and files, until it closed it here.
            life = getattr(getattr(self, "session", None), "life", None)
            if life is not None:
                try:
                    life.close()
                except Exception as error:  # noqa: BLE001 — closing never stops the stop
                    print(f"[life] its memory did not close cleanly: {type(error).__name__}: {error}")
            self._release_fast()                             # the day's fast traces let go of the brain
            computer = getattr(self, "computer", None)      # computer: a look-up under way keeps its row
            if computer is not None:
                computer.close()
            mind = getattr(self, "mind", None)               # advisor: a question under way keeps its row
            for model in (mind.instruments.consultants.values() if mind is not None else ()):
                if callable(getattr(model, "submit", None)) and callable(getattr(model, "close", None)):
                    model.close()
            if self.research is not None and not self._stopped:        # research
                self._stopped = True
                self.research.life_stop(reason=reason, ticks=self.timing["ticks"],
                                        latency={k: round(v, 3) for k, v in self.latency().items()},
                                        nights=len(self.nights))
                if self._owns_research:
                    self.research.close()


def life_routes(app, living) -> None:
    """The typed lines a terminal gives (``Living.command``), on the life's page for the owner and the console:
    in containers the life has no terminal. Behind the page's own checks (the owner's page token, the home
    network, its own origin: brain/interface/server.py):

    * ``GET /api/life/latency``: a tick's time, the brain's and the world's part and their shares (``/latency``);
    * ``GET /api/life/how``: how it is (``/how``); ``GET /api/life/name``: its name and who gave it (``/name``);
    * ``GET /api/life/now``: all of these at once (``./hbp status --json`` reads it);
    * ``POST /api/life/embodied``: the embodied measures begun, on a thread of their own (``/embodied``: in
      held-out rooms, recorded); ``GET /api/life/embodied``: whether they run, and their lines so far."""
    if not callable(getattr(app, "get", None)):
        return                                       # a stand-in page that serves no routes
    measured: Dict[str, object] = {"running": False, "lines": [], "began": None, "ended": None}

    @app.get("/api/life/latency")
    def latency_now():
        """A tick's time and its shares."""
        return living.tick_shares()

    @app.get("/api/life/how")
    def how_now():
        """How it is."""
        return {"text": living.how()}

    @app.get("/api/life/name")
    def name_now():
        """Its name."""
        return {"text": living.identity.describe()}

    @app.get("/api/life/embodied")
    def embodied_now():
        """The embodied measures: running or not, and their lines."""
        return dict(measured, lines=list(measured["lines"]))

    @app.get("/api/life/now")
    def all_now():
        """Its tick, how it is, its name and the embodied measures at once (``./hbp status --json``)."""
        return {"latency": living.tick_shares(), "how": living.how(), "name": living.identity.describe(),
                "embodied": dict(measured, lines=list(measured["lines"]))}

    @app.post("/api/life/embodied")
    def embodied_begin():
        """The embodied measures begun (once at a time)."""
        if measured["running"]:
            return dict(measured, lines=list(measured["lines"]), begun=False)
        measured.update(running=True, lines=[], began=time.time(), ended=None)

        def run() -> None:
            try:
                living.embodied(say=measured["lines"].append)
            except Exception as error:  # noqa: BLE001 — the page hears of it, whatever it was
                measured["lines"].append(f"[embodied] it could not be measured: {type(error).__name__}: {error}")
            finally:
                measured.update(running=False, ended=time.time())

        threading.Thread(target=run, name="embodied", daemon=True).start()
        return dict(measured, lines=[], begun=True)


def save_and_close(living) -> None:
    """However a life ends: what it lives with is saved (``Living.save``), and then it leaves
    the world and its memory and record are closed (``Living.close``) even when the save
    failed (a full disk, a store that would not write). Closing saves its people memory and
    flushes its lifelog to the disk, writes the record's ``life.stop`` and lets the writer's
    locks go; a failed save used to skip all of it, so a stop that could not write the
    biggest file (its episodes) lost the people it had met since the night too. The save's
    error is raised after."""
    try:
        living.save()
    finally:
        living.close()


def _jsonable(value):
    """``value`` with every tensor left out (a ``fast`` row's report: what a distillation changed)."""
    import torch

    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items() if not torch.is_tensor(v)}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value if not torch.is_tensor(v)]
    return value


def kept_file(args, name: str) -> Path:
    """A file of what the life keeps with its life memory: ``<state dir>/memory/<name>``
    (``brain.memory.recollection.beside``), which a fork copies and forgetting sweeps."""
    return Path(args.state).parent / "memory" / name


def _read_kept(path: Path) -> dict:
    """What ``_write_kept`` wrote at ``path``; empty when nothing was kept yet, or the file
    cannot be read (said, and left on disk)."""
    import json

    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        print(f"[life] {path} could not be read ({error}): it starts without it")
        return {}
    return data if isinstance(data, dict) else {}


def _write_kept(path: Path, data: dict) -> None:
    """``data`` as JSON at ``path``, through a temporary file renamed over it."""
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def house_options(args):
    """--home / --vary as one value (world_factory's ``house``)."""
    seed = getattr(args, "vary_seed", None)
    return argparse.Namespace(home=getattr(args, "home", None), vary=bool(getattr(args, "vary", False)),
                              vary_seed=int(getattr(args, "seed", 0) if seed is None else seed),
                              vary_level=float(getattr(args, "vary_level", 0.5)))


def house_choice(args) -> dict:
    """world_factory's ``house`` keyword, only when --home or --vary asks for one."""
    options = house_options(args)
    return {"house": options} if options.home or options.vary else {}


def note_move(args, world):
    """The house it lives in, in its house history beside the checkpoint; a move (the
    designed house -> its home) is said, and goes in the research record (a ``world`` row,
    kind ``house.move``; the house itself in ``life.start``). A world served elsewhere is
    asked (hello) — its house is the world PC's --home, which --home here only checks.
    Returns (the house, the move or None)."""
    from world.homes import house_of, note_house

    house = house_of(world)
    wanted = getattr(args, "home", None)
    if not house:
        return {}, None
    name = str(house.get("name") or "designed")
    if wanted and wanted != name and Path(str(wanted)).name != name:
        print(f"[house] --home {wanted}, but the world is {name!r}: start the world with --home {wanted}")
    move = note_house(args.checkpoint, house, str(args.world))
    if move is not None:
        print(f"[house] it {move['text']} (its memories of the old house are kept; "
              f"{args.checkpoint.name}.houses.json)")
    return house, move


def build_parser() -> argparse.ArgumentParser:
    """Every option ``live_in_world.py`` takes (``run_life.py`` takes them too)."""
    from brain import modalities

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--world", default="fake",
                        help="fake | inprocess | the address a world is served at | "
                             "robot:<driver config> (docs/robot.md)")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/brain.pt"))
    parser.add_argument("--state", type=Path, default=Path("checkpoints/world.state"))
    parser.add_argument("--name", default=None,
                        help="give it a name (default: it has none until its owner gives it "
                             "one in the world: \"your name is ...\"); kept beside the "
                             "checkpoint")
    parser.add_argument("--owner", default="Owner",
                        help="the owner's name in the world (the visitor who may name it)")
    parser.add_argument("--kind", default="being")
    parser.add_argument("--body", default=None,
                        help="the body it lives in: world/bodies/NAME.json (default human_adult, the "
                             "reference body; optimus_like: a humanoid robot's, whose skills take "
                             "time and can fail; docs/body.md)")
    from brain.regionparallel.lifecore import add_arguments as core_arguments  # core across machines

    core_arguments(parser)
    parser.add_argument("--window", default="01:00-05:00", help="its night, the house's local time (world/locale.json)")
    parser.add_argument("--night-minutes", type=float, default=0.0,
                        help="compress a night into this many real minutes (0: the window)")
    parser.add_argument("--live-guidance", type=float, default=0.0,
                        help="in real time, how often a caregiver's hand guides it (0..1)")
    parser.add_argument("--admin-token", default="",
                        help="the world's admin token: not needed, and better not given (the life "
                             "joins with its being token and makes no admin call; a warning says "
                             "so). Never taken from $WORLD_ADMIN_TOKEN or the world PC's own file")
    parser.add_argument("--admin-token-file", type=Path, default=None,
                        help="an owner-only file holding the world's admin token (as --admin-token)")
    parser.add_argument("--being-token-file", type=Path, default=None,
                        help="an owner-only copy of the world's being token, what it joins the world "
                             "with (world/realistic/.being-token or world/.being-token on the world PC; "
                             "default $WORLD_BEING_TOKEN, else the admin token, else this PC's own "
                             "worlds' being tokens)")
    parser.add_argument("--corpora", type=Path, default=Path("corpora"))
    parser.add_argument("--journal", type=Path, default=Path("corpora/text/learned/journal.txt"))
    parser.add_argument("--workspace", type=Path, default=Path("workspace"))
    parser.add_argument("--voice", default="",
                        help="a borrowed model it speaks with, and writes helpers and code "
                             "changes with at night")
    # >>> improve: the owner's settings for how it may improve itself (as night.py)
    parser.add_argument("--self-change", choices=["auto", "propose", "off"], default=None,
                        help="how changes to its own code are kept (default: auto; propose "
                             "with --world robot:...)")
    parser.add_argument("--self-approve-tools", choices=["on", "off"], default="on")
    parser.add_argument("--code-writer", default=None, metavar="SOCKET",
                        help="who writes its code changes at night: the code relay's socket (world/code_relay.py; "
                             "the Claude model the owner chose, on the gateway PC; ./hbp sets it). Without it its "
                             "voice writes them, if it has one")
    parser.add_argument("--home-writer", default=None, metavar="advisor:URL",
                        help="where the owner's code writer is not there: its home advisor writes small code changes "
                             "through the same gate (world/home_writer.py; ./hbp sets it where the advisor runs "
                             "beside it)")
    # <<< improve
    parser.add_argument("--consult", action="append", default=[])
    parser.add_argument("--web-socket", default=None,
                        help="its computer's way to the internet: the house's read-only web gateway's "
                             "socket (world/web_gateway.py; default $HBP_WEB_SOCKET; without one its "
                             "computer has no connection; docs/computer.md)")
    parser.add_argument("--no-mind", action="store_true", help="answer without the self's deliberation")
    parser.add_argument("--learn-every", type=int, default=4,
                        help="train the policy after this many turns, in the world and on the page")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0, help="serve /mind here (0: no page)")
    parser.add_argument("--ticks", type=int, default=None, help="stop after this many ticks")
    parser.add_argument("--fast", action="store_true", help="do not wait for real time")
    parser.add_argument("--accelerated", type=int, default=0, metavar="STEPS",
                        help="live and learn headless for STEPS steps instead")
    parser.add_argument("--beings", type=int, default=4,
                        help="copies of the reference house its accelerated infancy lives in at once (./hbp fit "
                             "--measure chooses it where it learns the most a second)")
    parser.add_argument("--night-rows", type=int, default=4,
                        help="rows of its day its night relives a step (./hbp fit --measure chooses it where it "
                             "learns the most a second, within memory)")
    parser.add_argument("--guidance", type=float, default=0.8,
                        help="how often a caregiver guides it at birth (fades with age)")
    parser.add_argument("--guidance-years", type=float, default=3.0)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--total-steps", type=int, default=200_000)
    parser.add_argument("--memory-budget-gb", type=float, default=None,
                        help="the most training memory growing its core may reach (measured on "
                             "this machine every night, brain/growth/budget.py; this can only "
                             "lower it)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--home", default=None,
                        help="live in an imported home (world/realistic/homes/NAME, made by python -m "
                             "world.realistic.import_home) instead of the designed house; a world served "
                             "elsewhere is started with --home there (docs/houses.md)")
    parser.add_argument("--vary", action="store_true",
                        help="the in-process house varied (light, materials, furniture, clutter, doors)")
    parser.add_argument("--vary-seed", type=int, default=None, help="its seed (default --seed)")
    parser.add_argument("--vary-level", type=float, default=0.5, help="0 (as drawn) .. 1 (the full ranges)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--compute", default="auto",
                        help="where the brain computes (brain/compute.py): auto (--device decides), cpu (RAM "
                             "and the CPU, fp32 or the CPU's bf16, plain AdamW), offload or offload:cuda:N (the "
                             "CPU and RAM, its heaviest layers computed on an old card: brain/offload.py)")
    parser.add_argument("--lockstep", action="store_true",
                        help="its world runs in lockstep (it waits for each act): the life paces itself to at most "
                             "one tick a TICK_SECONDS, so the world never runs ahead of the house's clock")
    parser.add_argument("--day-learning", choices=("on", "frozen", "off"), default="on",
                        help="whether two small parts of its brain learn by day from each moment's errors "
                             "(brain/day_learning.py: the cerebellum's predictor and the striatum's critic, "
                             "bounded and checked at the start of each night): on; frozen (what it learned "
                             "today is kept for the night's check, nothing new is learned); off (nothing learns "
                             "by day, and a day's changes kept beside the checkpoint are let go)")
    parser.add_argument("--fast-connections", choices=("on", "off"), default="on",
                        help="whether connections form between its regions by day, from what happens together "
                             "(brain/plasticity.py: fast traces added to the night's weights, never changing "
                             "them; what helped is kept by the night, the rest let go): on; off (by day the "
                             "brain computes exactly with the night's weights)")
    parser.add_argument("--fast-layers", choices=("all", "parts", "none"), default="all",
                        help="which of its layers adjust by day as well (brain/plasticity_layers.py: a low-rank "
                             "trace on every weight matrix, written by what mattered, kept by the night where it "
                             "helped): all (every part, the inherited language layers included, under the speech "
                             "guard); parts (every part but the language layers); none (only the pathways between "
                             "regions)")
    parser.add_argument("--spontaneous-waves", choices=("infancy", "infancy+night", "off"), default="infancy",
                        help="its own spontaneous waves (brain/spontaneous.py: retinal and cochlear, never words) "
                             "before its senses mean anything: a short phase each morning in infancy (default), "
                             "also in the night's quiet moments before waking at every age, or none")
    parser.add_argument("--spontaneous-moments", type=int, default=64,
                        help="the moments a phase of spontaneous waves lasts (64: some 13 seconds)")
    parser.add_argument("--fast-rank", type=int, default=8,
                        help="each layer trace's rank (lowered, and said, where the machine's memory holds less)")
    parser.add_argument("--fast-tentative", type=int, default=8,
                        help="tentative pathways that may be open at once by day (each closes when it stops "
                             "mattering, leaving room for another; below zero: no limit)")
    parser.add_argument("--mind-wandering", choices=("on", "off"), default="on",
                        help="whether, with nothing asked of it, its policy may choose to think (the default "
                             "mode's thought, brain/agency/thinking.py ``Wander``: never said aloud, at most "
                             "20 an hour, the rate learned): on; off")
    parser.add_argument("--preset", default=None)
    parser.add_argument("--teacher", default="auto",
                        help="a new life's teacher: auto (its preset's, brain/teachers.py), none, "
                             "or a model; a living brain keeps its own")
    parser.add_argument("--set", action="append", metavar="field=value")
    parser.add_argument("--born-with", action="append", metavar="field=value",
                        help="a setting a new life is born with (--set, after it, wins); a life that "
                             "has a brain keeps its own, and --set changes it")
    modalities.add_argument(parser)
    from brain.regionparallel.launch import add_feature_arguments

    add_feature_arguments(parser)                                       # life: borrowed senses
    from brain.research.capture import add_arguments as research_arguments

    research_arguments(parser)                                          # research
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """The being in its world (``argv``, default the command line): accelerated with --accelerated,
    else in real time, its page on --port and typed lines read at a terminal, until stopped. However
    it ends, it saves and leaves the world. Returns 0, or what the accelerated life returned."""
    from brain.cli import resolve_device
    from brain.runlock import choose_device

    args = build_parser().parse_args(argv)
    cfg = embodied_config(args)
    choice, _ = choose_device(args.device, args.checkpoint.parent)
    device = resolve_device(choice)
    from brain import memory_budget                  # its sizes from this machine's memory, said

    memory_budget.for_life(args, cfg, device)
    if args.accelerated:
        return accelerated(args, cfg, device)

    living = Living(args, cfg, device)
    if args.port:
        from brain.interface import create_app, serve
        from brain.interface.server import PAGE_TOKEN_NAME, page_token
        from brain.research.record import DEFAULT_ROOT

        # The owner's page token, as run_life.py's: research/.page-token beside the record
        # (without it the page would ask for a token nobody was given).
        root = getattr(living.research, "root", None) or DEFAULT_ROOT
        app = create_app(session=living.session, mode="live", mind=living.mind,
                         checkpoint=args.checkpoint, research=living.research,  # research
                         learn_every=args.learn_every, page_token=page_token(root))
        life_routes(app, living)                     # its typed lines, on its page (the page token)
        print(f"The owner's page token: {Path(root) / PAGE_TOKEN_NAME} (readable only by you)")
        threading.Thread(target=serve, args=(app, args.host, args.port), daemon=True).start()

    def typed() -> None:
        for line in sys.stdin:
            living.command(line)
            if not living.running:
                break

    if sys.stdin is not None and sys.stdin.isatty():
        threading.Thread(target=typed, daemon=True).start()
    try:
        living.run(args.ticks)
    except KeyboardInterrupt:
        pass
    finally:
        save_and_close(living)
    return 0


if __name__ == "__main__":
    sys.exit(main())
