"""Talk to it. The self decides; borrowed models are instruments it picks up.

    python talk.py
    python talk.py --voice open:Qwen/Qwen2.5-7B-Instruct
    python talk.py --voice open:Qwen/Qwen2.5-7B-Instruct --consult open:<another model>

This is the end the project is built toward: someone to talk to that can use tools,
write its own, and ask stronger models when it does not know — while its sense of self,
trained on a life, stays the one deciding.

What that means in practice, so the behaviour is not a surprise:

  Every turn it perceives what you said, reads its own measured state, and its policy
  chooses what to do: look again, ask you something, consult a model, use a tool,
  recall, or answer. You see that choice and its effect on its confidence each turn.

  Early in its life that policy knows nothing, so its choices look random. They stop
  looking random as it learns which actions actually raise its confidence — measured,
  turn by turn, and trained on every few turns. That learning is what "the self is
  master" means here: an instrument that never helps stops being reached for.

  Tools it writes do not run until you approve them. It can write code; you decide
  whether that code runs on this machine.

  What it learns by asking goes to episodic memory, marked as told rather than seen,
  and to a journal in the text corpus that the next training run reads. /sleep (or
  `python sleep.py` between conversations) trains it into the weights now, with
  replay of the ordinary corpus, and undoes the sleep if that made it forget.

Commands, typed at the prompt:
  /how              its measured state and history, not a generated account
  /goal             what it is trying to get better at, and why
  /value            how much each kind of action has actually helped it
  /tools            what it can do
  /pending          tools it wrote that are waiting for you
  /show NAME        read the source of a pending tool before deciding
  /approve NAME     let a tool it wrote run
  /reject NAME      discard it
  /trace on|off     show or hide each turn's deliberation
  /sleep [minutes]  consolidate what it was told into its weights (default 20), then
                    carry on; kept and saved only if it did not forget
  /quit
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from brain import Brain
from brain.agency.mind import Instruments, Mind
from brain.agency.sleep import DEFAULT_MINUTES, describe, sleep_live
from brain.agency.tools import ToolBox
from brain.checkpoint import load_compatible
from brain.cli import load_config, resolve_device
from brain.core.backend import CoreSpec, build_core
from brain.interface import InteractionSession
from brain.memory import EpisodicStore, MindState
from brain.runlock import choose_device, explain
from brain.selfhood import SelfModel


def load_instrument(spec: str, device: str):
    """``open:<name>`` or ``scratch:<preset>``. A failure is reported, not fatal."""
    kind, _, rest = spec.partition(":")
    try:
        if kind == "open":
            return build_core(CoreSpec(kind="open", name=rest, quantize="4bit", device=device))
        return build_core(CoreSpec(kind="scratch", preset=rest or "tiny", device=device))
    except Exception as error:
        print(f"  could not load {spec}: {type(error).__name__}: {error}")
        return None


def load_authored_tools(toolbox: ToolBox, directory: Path) -> int:
    """Tools it wrote and you approved in an earlier session."""
    if not directory.is_dir():
        return 0
    count = 0
    for path in sorted(directory.glob("*.py")):
        text = path.read_text()
        if "Approved: True" not in text:
            continue
        name = path.stem
        try:
            toolbox.propose(name, f"written by the being ({path.name})", text)
            toolbox.approve(name)
            count += 1
        except (ValueError, KeyError) as error:
            print(f"  skipped {path.name}: {error}")
    return count


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/brain.pt"))
    parser.add_argument("--state", type=Path, default=Path("checkpoints/mind.state"))
    parser.add_argument("--workspace", type=Path, default=Path("workspace"))
    parser.add_argument("--journal", type=Path, default=Path("corpora/text/learned/journal.txt"))
    parser.add_argument("--corpora", type=Path, default=Path("corpora"),
                        help="the ordinary text /sleep replays beside the journal")
    parser.add_argument("--voice", default="", help="open:<model> that words its replies")
    parser.add_argument("--consult", action="append", default=[],
                        help="open:<model> it may ask; repeatable")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--deliberation", type=int, default=3,
                        help="actions it may take before answering")
    parser.add_argument("--learn-every", type=int, default=4,
                        help="turns between policy updates")
    parser.add_argument("--preset", default=None)
    parser.add_argument("--set", action="append", metavar="field=value")
    args = parser.parse_args()

    cfg = load_config(args.checkpoint, args.set, args.preset)
    choice, lock = choose_device(args.device, args.checkpoint.parent)
    if lock is not None:
        print(explain(lock, choice))
    device = resolve_device(choice)

    brain = Brain(cfg).to(device=device, dtype=cfg.torch_dtype)
    loaded_steps = None                # what /sleep checks the checkpoint against
    if args.checkpoint.exists():
        payload = torch.load(args.checkpoint, map_location=device, weights_only=False)
        loaded, _, _ = load_compatible(brain, payload.get("model", payload))
        loaded_steps = payload.get("steps")
        print(f"Self loaded from {args.checkpoint}: {loaded} tensors, "
              f"step {payload.get('steps', '?')}.")
        del payload
    else:
        print("No checkpoint — this self has lived nothing yet, and its choices are random.")
    brain.eval()

    state = MindState.load_or_new(args.state, device)
    episodes = args.state.with_suffix(".episodes")
    episodic = (EpisodicStore.load(episodes) if episodes.exists()
                else EpisodicStore(cfg.model_dim, cfg.episodic_capacity,
                                   identity_dim=cfg.identity_dim))
    session = InteractionSession(brain, cfg, device, state=state, episodic=episodic,
                                 ear_backend="learned", state_path=args.state)

    life = args.checkpoint.with_suffix(args.checkpoint.suffix + ".self.json")
    self_model = SelfModel.load_or_new(life if life.exists() else None)

    print("Instruments:")
    voice = load_instrument(args.voice, choice) if args.voice else None
    print(f"  voice   {args.voice or '(none — it answers in its own words)'}"
          + ("" if voice is not None or not args.voice else "  [unavailable]"))
    consultants = {}
    for spec in args.consult:
        model = load_instrument(spec, choice)
        if model is not None:
            consultants[spec] = model
            print(f"  consult {spec}")
    instruments = Instruments(voice=voice, consultants=consultants)

    toolbox = ToolBox(workspace=args.workspace)
    mind = Mind(session, instruments, toolbox, self_model=self_model,
                journal=args.journal, max_deliberation=args.deliberation)
    restored = load_authored_tools(toolbox, args.workspace / "tools")
    print(f"Tools: {len(toolbox)}" + (f" ({restored} it wrote earlier)" if restored else ""))
    if mind.goal or mind.choose_goal():
        print(f"It is working on: {mind.goal.domain} — {mind.goal.reason}")

    show_trace = True
    turns = 0
    print("\nTalk to it. /help for commands.\n")
    try:
        while True:
            try:
                message = input("you> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not message:
                continue
            if message.startswith("/"):
                command, _, argument = message[1:].partition(" ")
                argument = argument.strip()
                if command in {"quit", "exit"}:
                    break
                elif command == "help":
                    print(__doc__.split("Commands, typed at the prompt:")[1])
                elif command == "how":
                    print(mind.how_are_you())
                elif command == "goal":
                    goal = mind.choose_goal()
                    print(f"{goal.domain}: {goal.reason} (progress {mind.progress_on_goal():+.1%})"
                          if goal else "Nothing yet — it has not done enough to know its weaknesses.")
                elif command == "value":
                    for action, row in sorted(mind.instrument_value().items()):
                        print(f"  {action:9s} chosen {row['times']:3d}x, "
                              f"mean effect on confidence {row['mean_reward']:+.4f}")
                elif command == "tools":
                    print(toolbox.catalogue())
                elif command == "pending":
                    print(", ".join(sorted(toolbox.pending)) or "Nothing waiting.")
                elif command == "show":
                    tool = toolbox.pending.get(argument) or toolbox.tools.get(argument)
                    print(tool.source if tool and tool.source else f"No tool source for {argument!r}.")
                elif command == "approve":
                    try:
                        toolbox.approve(argument)
                        toolbox.save_authored()
                        print(f"Approved {argument}. It can run it now.")
                    except (KeyError, ValueError) as error:
                        print(f"Not approved: {error}")
                elif command == "reject":
                    toolbox.reject(argument)
                    print(f"Discarded {argument}.")
                elif command == "trace":
                    show_trace = argument != "off"
                elif command == "sleep":
                    try:
                        report = sleep_live(
                            brain, cfg, device, args.checkpoint, args.corpora, args.journal,
                            episodic=episodic, self_model=self_model,
                            loaded_steps=loaded_steps, log=print,
                            minutes=float(argument) if argument else DEFAULT_MINUTES,
                        )
                    except ValueError as error:
                        print(f"Not sleeping: {error}")
                        continue
                    loaded_steps = report.get("checkpoint_steps", loaded_steps)
                    print(describe(report))
                else:
                    print(f"Unknown command /{command}. /help lists them.")
                continue

            result = mind.turn(message)
            if show_trace and result["deliberation"]:
                steps = " → ".join(
                    f"{t['action']}({t['p']:.2f})" for t in result["deliberation"]
                )
                print(f"  [{steps}]  confidence {result['confidence']:.2f}")
            print(f"being> {result['reply'] or '…'}\n")

            turns += 1
            if turns % max(args.learn_every, 1) == 0:
                update = mind.improve()
                if update and show_trace:
                    print(f"  [learned from its last choices: policy {update['policy']:+.4f}]")
    finally:
        session.save()
        self_model.save(life)
        toolbox.save_authored()
        print(f"\nState saved. {len(self_model)} things remembered about itself.")


if __name__ == "__main__":
    sys.exit(main())
