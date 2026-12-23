"""Entry point: the being lives in a world — in real time, or accelerated as its life.

    # real time: it lives there; visit it in the world and talk to it; /mind shows it
    python live_in_world.py --world fake --checkpoint checkpoints/brain.pt --port 8080
    python live_in_world.py --world inprocess ...       # the reference world, this process
    python live_in_world.py --world ws://host:8800/ws   # a world served elsewhere
                                                        # (python -m world.server)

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
01:00 and 05:00 local time (``--window``) it goes to bed, sleeps, and the night runs:
the day relived, then consolidation, practice, new connections and tuning
(``brain/embodiment/night.py``); it wakes after and gets up. Typed lines: ``/embodied``
runs the embodied self-awareness measures; ``/how`` how it is; anything else is said to
it (in the fake world, by its person).

**Accelerated** (``--accelerated STEPS``): ``--beings`` headless worlds, one being each,
living ``sequence_length`` ticks then learning from them, step after step, with a
caregiver guiding it early in life (``--guidance``). Saved every ``--save-every`` steps.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import dataclasses
import datetime as dt
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence

import torch


# ------------------------------------------------------------------ worlds
def world_factory(spec: str, cfg, seed: int = 0, realtime: bool = False
                  ) -> Callable[[int], object]:
    """``fake`` (``brain/embodiment/fake_world.py``), ``inprocess`` (the reference world,
    ``world.World``: its time of day the machine's clock when living in real time), or a
    world served elsewhere (``ws://host:8800/ws``, through ``world.client.RemoteWorld``).
    Returns a function of an index (each being of an accelerated life gets its own
    world)."""
    renders = "vision" in cfg.modalities
    if spec == "fake":
        from brain.embodiment.fake_world import FakeWorld

        return lambda i: FakeWorld(seed=seed + i, render=renders)
    if spec == "inprocess":
        try:
            from world import World          # the reference world
        except ImportError as error:
            raise SystemExit(f"--world inprocess needs world.World ({error}); "
                             f"use --world fake") from error
        return lambda i: _construct(World, seed=seed + i, clock="real" if realtime else "sim",
                                    eyes=renders, view_size=max(cfg.image_size, 64))
    try:
        from world.client import RemoteWorld  # a world served elsewhere
    except ImportError as error:
        raise SystemExit(f"--world {spec}: no world.client.RemoteWorld to reach it ({error}); "
                         f"use --world fake or --world inprocess") from error
    return lambda i: _construct(RemoteWorld, url=spec,
                                view_size=max(cfg.image_size, 64) if renders else 0)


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
    from brain import modalities
    from brain.cli import load_config

    cfg = load_config(args.checkpoint, args.set, args.preset)
    if not modalities.embodied(cfg):
        made = ",".join(modalities.present(cfg)) + ",scene"
        print(f"This brain was made with {modalities.text(modalities.present(cfg))}; to live "
              f"in a world it needs a body. It is given one: --modalities {made} (the core "
              f"is kept; the scene and motor cortices start untrained).")
        cfg = dataclasses.replace(cfg, modalities=made)
    return cfg


# ------------------------------------------------------------------ accelerated
def accelerated(args, cfg, device) -> int:
    from brain import Brain
    from brain.curriculum import Curriculum
    from brain.embodiment.life import Life, fading
    from brain.training import LifespanTrainer

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    trainer = LifespanTrainer(Brain(cfg), cfg, device, total_steps=args.total_steps,
                              curriculum=Curriculum(cfg))
    if args.checkpoint.exists():
        trainer.load(args.checkpoint)
    else:
        trainer.begin_life()
    make = world_factory(args.world, cfg, args.seed)
    guidance = fading(args.guidance, args.guidance_years) if args.guidance > 0 else 0.0
    life = Life(trainer, [make(i) for i in range(args.beings)],
                names=[f"{args.name}-{i}" for i in range(args.beings)], guidance=guidance)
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
    """The real-time loop: one being, one world, a session and (usually) a Mind."""

    def __init__(self, args, cfg, device):
        from brain import Brain
        from brain.checkpoint import load_compatible
        from brain.embodiment.life import Being, Recorder
        from brain.embodiment.senses import Perceiver
        from brain.interface import InteractionSession
        from brain.memory import EpisodicStore, MindState
        from brain.selfhood import Body

        self.args, self.cfg, self.device = args, cfg, device
        model = Brain(cfg).to(device=device, dtype=cfg.torch_dtype)
        if args.checkpoint.exists():
            payload = torch.load(args.checkpoint, map_location=device, weights_only=False)
            loaded, _, missing = load_compatible(model, payload.get("model", payload))
            print(f"Loaded {loaded} tensors from {args.checkpoint} ({len(missing)} new).")
        model.eval()
        self.model = model
        state = MindState.load_or_new(args.state, device)
        episodes = args.state.with_suffix(".episodes")
        episodic = EpisodicStore.load(episodes) if episodes.exists() else None
        self.session = InteractionSession(model, cfg, device, state=state, episodic=episodic,
                                          ear_backend="learned", state_path=args.state)
        self.body = Body()
        self.mind = None
        if not args.no_mind:
            from brain.agency.build import build_mind

            self.mind = build_mind(self.session, checkpoint=args.checkpoint, voice=args.voice,
                                   consult=args.consult, workspace=args.workspace,
                                   journal=args.journal, body=self.body)
        self.lock = threading.RLock()
        if self.mind is not None:                 # the page's /api/say waits its turn
            turn = self.mind.turn

            def locked(*a, **k):
                with self.lock:
                    return turn(*a, **k)
            self.mind.turn = locked
        self.world = world_factory(args.world, cfg, args.seed, realtime=not args.fast)(0)
        # A world served elsewhere paces the ticks itself (act waits for its step).
        self.paced = args.world not in ("fake", "inprocess")
        self.being = Being(args.name, self.world, perceiver=Perceiver(cfg.scene_objects))
        self.being.join(args.kind)
        self.body.inhabit(args.world, args.name)
        self.recorder = Recorder(cfg, self.session.tokenizer.pad_id, args.name)
        self.night = self._night()
        self.events: list = []
        self.running = True

    # --------------------------------------------------------------- the night
    def _night(self):
        from brain.agency.night import Window
        from brain.embodiment.night import Night

        return Night(Window.parse(self.args.window), self._phases, after=self._woke)

    def _phases(self) -> Dict[str, object]:
        """The night's phases on a trainer holding this brain's current weights."""
        from brain import Brain
        from brain.agency.night import connect_phase, consolidate_phase, tonight, tune_phase
        from brain.agency.practice import practice_phase
        from brain.agency.sleep import text_root
        from brain.agency.tuning import Tuner
        from brain.curriculum import Curriculum
        from brain.embodiment.night import relive_phase
        from brain.training import LifespanTrainer

        self.save()
        args, cfg = self.args, self.cfg
        trainer = LifespanTrainer(Brain(cfg), cfg, self.device, total_steps=args.total_steps,
                                  curriculum=Curriculum(cfg))
        if args.checkpoint.exists():
            trainer.load(args.checkpoint)
        with self.lock:
            trainer.model.load_state_dict(self.model.state_dict(), strict=False)
        self.trainer = trainer
        phases = {"relive": relive_phase(trainer, self.recorder)}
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
        corpus = text_root(args.corpora) if args.corpora.exists() else None
        if corpus is not None:
            journal = args.journal
            common = dict(batch_size=4, max_forgetting=0.02)
            began = tonight(journal)
            phases["consolidate"] = consolidate_phase(trainer, journal, corpus, None,
                                                      trainer.self_model, **common)
            phases["practice"] = practice_phase(trainer, journal, corpus, None, trainer.self_model,
                                                state=args.state, logs=args.checkpoint, **common)
            phases["tune"] = tune_phase(trainer, journal, corpus, Tuner(), None,
                                        trainer.self_model, since=began, **common)
            connect = connect_phase(trainer, journal, corpus, since=began, **common)
            if connect is not None:
                phases["connect"] = connect
        return phases

    def _woke(self, report) -> None:
        """Morning: what the night kept is saved, and the living brain takes it."""
        from brain.agency.night import remember_night
        from brain.checkpoint import load_compatible

        trainer = getattr(self, "trainer", None)
        if trainer is None:
            return
        remember_night(trainer.self_model, report)
        if self.mind is not None:                # the self it talks as knows it slept
            remember_night(self.mind.self_model, report)
        if report.changed:
            saved = trainer.save(self.args.checkpoint)
            print(f"[night] saved: {saved.get('saved')}")
            with self.lock:
                load_compatible(self.model, trainer.model.state_dict())
                self.model.eval()
        self.trainer = None

    # ------------------------------------------------------------- each tick
    def tick(self) -> None:
        from brain.embodiment.life import decide, live_tick, sent_and_felt
        from brain.embodiment.senses import INTEROCEPTION, NEEDS, stack

        being, session, cfg = self.being, self.session, self.cfg
        obs = being.observation
        if getattr(session, "life", None) is not None:      # life memory: what it lived, kept
            with self.lock:
                session.life.observe(obs)
        override = self.night.tick(obs)
        if override is not None:
            being.send(override, "none")
            self._status(obs, override, asleep=self.night.state != "awake")
            return
        with self.lock:
            moment = being.perceive(cfg)
            world = {k: v.to(self.device) for k, v in stack([moment], session.tokenizer, cfg).items()}
            session.world = world
            session.world_body = dict(zip(INTEROCEPTION, moment.interoception))
            self.body.feel({"posture": obs.body.posture, "holding": obs.body.holding,
                            "asleep": obs.body.asleep, **session.world_body})
            if "vision" in cfg.modalities and being.views:
                frame = (being.views[-1].permute(1, 2, 0).clamp(0, 1) * 255).byte().cpu().numpy()
                session.see(frame)
            spoken = [h for h in obs.heard if h.text and not h.own]
            reply = None
            if spoken:
                said = spoken[-1]
                if self.mind is not None:
                    reply = self.mind.turn(said.text, said.speaker or "someone")["reply"]
                else:
                    reply = session.respond(said.text, said.speaker or "someone")["reply"]
            else:
                session.perceive(moment.heard_text)
            outputs = session.last_outputs
            actions, chosen = decide(self.model, outputs, [moment], session.tokenizer,
                                     greedy=False, say_max=24)
            action = actions[0]
            if reply:
                action.say = reply[:200]
            feel = sent_and_felt(self.model, outputs, [moment], [action])
            record = live_tick(being, moment, action, {k: v[0] for k, v in chosen.items()})
            feel([being], [record])
            tokens = session.tokenizer.encode(moment.heard_text)
            self.recorder.add(record, {k: v[0] for k, v in world.items()}, tokens,
                              being.video(cfg) if "vision" in cfg.modalities else None)
            needs = dict(zip(NEEDS, world["needs"][0].tolist()))
            self._status(being.observation, action, value=float(chosen["value"][0]),
                         needs=needs)

    def _status(self, obs, action, asleep: bool = False, value: float = float("nan"),
                needs: Optional[dict] = None) -> None:
        # Felt agency: how much of what followed its last action its cerebellum credits to
        # that action (``brain/embodiment/forward.py``) — what it perceives next moment.
        agency = self.being.last_agency
        self.events = (self.events + list(obs.events))[-12:]
        hours = obs.clock % 24.0
        self.session.embodied = {
            "name": self.args.name, "world": self.args.world, "asleep": bool(obs.body.asleep),
            "night": self.night.state, "clock": f"{int(hours):02d}:{int(hours % 1 * 60):02d}",
            "action": {"forward": action.forward, "strafe": action.strafe, "turn": action.turn,
                       "look": list(action.look), "verb": action.verb, "target": action.target,
                       "say": action.say},
            "needs": needs or {}, "agency": agency, "value": value, "events": self.events,
        }

    # ---------------------------------------------------------------- running
    def run(self, ticks: Optional[int] = None) -> None:
        from world.api import TICK_SECONDS

        count = 0
        while self.running and (ticks is None or count < ticks):
            began = time.monotonic()
            self.tick()
            count += 1
            if not self.args.fast and not self.paced:
                time.sleep(max(TICK_SECONDS - (time.monotonic() - began), 0.0))

    def command(self, line: str) -> None:
        line = line.strip()
        if not line:
            return
        if line in ("/quit", "/exit"):
            self.running = False
        elif line == "/embodied":
            from brain.eval.embodied import embodied_command

            print("Measuring in held-out rooms (mirror mark, contingency, agency, ownership)...")
            with self.lock:
                for text in embodied_command(self.model, self.cfg,
                                             age_years=self.session.state.age_years):
                    print(text)
                self.model.eval()
        elif line == "/how":
            print(self.mind.how_are_you() if self.mind is not None else self.body.describe())
        else:
            from brain.embodiment.fake_world import FakeWorld

            if isinstance(self.world, FakeWorld) and self.world.person is not None:
                self.world.person.say(line)      # the fake room's person says it for you
            else:
                print("(speak to it in the world: open the world's page, join as a "
                      "visitor and talk where it can hear you)")

    def save(self) -> None:
        with self.lock:
            self.session.save()
            if self.mind is not None:
                from brain.agency.build import save_mind

                save_mind(self.mind, self.args.checkpoint)


def main(argv: Optional[Sequence[str]] = None) -> int:
    from brain import modalities
    from brain.cli import resolve_device
    from brain.runlock import choose_device

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--world", default="fake",
                        help="fake | inprocess | the address a world is served at")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/brain.pt"))
    parser.add_argument("--state", type=Path, default=Path("checkpoints/world.state"))
    parser.add_argument("--name", default="Kit", help="its name in the world")
    parser.add_argument("--kind", default="being")
    parser.add_argument("--window", default="01:00-05:00", help="its night, local time")
    parser.add_argument("--corpora", type=Path, default=Path("corpora"))
    parser.add_argument("--journal", type=Path, default=Path("corpora/text/learned/journal.txt"))
    parser.add_argument("--workspace", type=Path, default=Path("workspace"))
    parser.add_argument("--voice", default="")
    parser.add_argument("--consult", action="append", default=[])
    parser.add_argument("--no-mind", action="store_true", help="answer without the self's deliberation")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0, help="serve /mind here (0: no page)")
    parser.add_argument("--ticks", type=int, default=None, help="stop after this many ticks")
    parser.add_argument("--fast", action="store_true", help="do not wait for real time")
    parser.add_argument("--accelerated", type=int, default=0, metavar="STEPS",
                        help="live and learn headless for STEPS steps instead")
    parser.add_argument("--beings", type=int, default=4)
    parser.add_argument("--guidance", type=float, default=0.8,
                        help="how often a caregiver guides it at birth (fades with age)")
    parser.add_argument("--guidance-years", type=float, default=3.0)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--total-steps", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--preset", default=None)
    parser.add_argument("--set", action="append", metavar="field=value")
    modalities.add_argument(parser)
    args = parser.parse_args(argv)

    cfg = embodied_config(args)
    choice, _ = choose_device(args.device, args.checkpoint.parent)
    device = resolve_device(choice)
    if args.accelerated:
        return accelerated(args, cfg, device)

    living = Living(args, cfg, device)
    if args.port:
        from brain.interface import create_app, serve

        app = create_app(session=living.session, mode="live", mind=living.mind,
                         checkpoint=args.checkpoint)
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
        living.save()
        living.world.leave(args.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
