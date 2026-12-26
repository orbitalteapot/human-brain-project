"""Talk to it. The self decides; borrowed models are instruments it picks up.

    python talk.py
    python talk.py --voice open:Qwen/Qwen2.5-7B-Instruct
    python talk.py --voice open:Qwen/Qwen2.5-7B-Instruct --consult open:<another model>
    python talk.py --aux        # also ask the small models on the owner's phones and PCs

Its body. When the owner has enrolled devices (docs/distributed.md), they are parts of
it: this machine and each connected device, with what each can do, measured. A device
that connects mid-conversation joins at once — its aux brain or hosted model becomes a
consultant with no restart and no flag — and one that leaves is let go. /body shows it.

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
  /body             the parts it is made of, what each offers it, and their state
  /goal             what it is trying to get better at, and why
  /value            how much each kind of action has actually helped it
  /advisors         which consultants it has asked, per domain, and what each answer did
  /aware            the self-awareness tests, each against a control (takes a minute)
  /embodied         a body's self-awareness: mirror mark, contingency, agency, ownership
                    (a brain made with the scene modality; held-out test rooms)
  /practice [N]     N checkable questions (default 20), answered by its own likelihood;
                    per-family accuracy and whether its confidence knows when it is right
  /selfother        who said it, how it knows, what others believe — on structures it never
                    practised, each against controls (the evidence), beside what it practised
  /tune [MINUTES]   it chooses how to train its core (or to grow it), measured and undone if it harms
  /tuning           what each way of training has done for it
  /connections      the connections it formed between its regions, and what is promising
  /improve [WHY]    it changes its own code, for WHY or for its goal; tested contained, then kept
  /changes          its changes to its own code; /changes show|approve|undo ID
  /improve-status   what it aimed at to improve itself, which means it chose, what happened,
                    and what it has learned about which means work for which weakness
  /tools            what it can do
  /pending          tools it wrote that are waiting for you
  /show NAME        read the source of a pending tool before deciding
  /approve NAME     let a tool it wrote run
  /reject NAME      discard it
  /trace on|off     show or hide each turn's deliberation
  /memory [full]    what it remembers (lifelog, people), then the memory battery on a
                    simulated life: forgetting curve, who said what, where things are,
                    recognising people — each against controls
  /people           who it knows: its person first, meetings, last seen, what they told it
  /diary [write]    its diary (written each night from its lifelog, every claim checked);
                    write: today's entry now
  /sleep [minutes]  consolidate what it was told into its weights (default 20), then
                    carry on; kept and saved only if it did not forget
  /quit

The research record (docs/research/capture.md): what is said here, its thoughts and
replies, its inside after each turn, and the measures above (/aware, /embodied,
/practice, /selfother, /memory) go into research/ beside the checkpoints
(--research-root; --no-research). While a life is writing that record, this conversation
is not recorded there (one process writes it) and says so. When it holds the record, the
welfare rules watch its inside as they watch the life's (brain/research/welfare.py:
<root>/welfare.toml or the defaults): sustained pain or distress ends the open sessions.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


from brain import Brain
from brain.agency.build import build_mind, save_mind, tool_command
from brain.agency.sleep import DEFAULT_MINUTES, describe, sleep_live
from brain.checkpoint import load_compatible
from brain.cli import load_config, resolve_device
from brain.interface import InteractionSession
from brain.interface.continuity import Life
from brain.memory import EpisodicStore, MindState
from brain.runlock import choose_device, explain


def open_research(args):
    """The research record this conversation writes, or None: ``--no-research``, or a
    life is writing it (one process writes the record; the conversation goes on). Held
    here, it has the welfare rules watching it, as the life's has (``live_in_world.
    open_research``); a conversation whose welfare rules cannot be read does not start."""
    from brain.research.capture import open_capture, research_root
    from brain.research.record import RecordLocked
    from brain.research.recorder import RECORDER_ERRORS

    root = research_root(args)
    if root is None:
        return None
    socket = getattr(args, "research_socket", None)          # the record's writer process
    try:
        capture = open_capture(root, state_hz=args.research_state_hz, token=False, welfare=True,
                               socket=socket)
    except RecordLocked:
        print(f"[research] {root} is being written by another process (the life?); this "
              f"conversation is not recorded there. --research-root records it elsewhere.")
        return None
    except RECORDER_ERRORS as error:
        print(f"[research] {error}; this conversation is not recorded.")
        return None
    except ValueError as error:                 # research/welfare.toml: said where, never guessed
        raise SystemExit(f"Not talking: the welfare rules cannot be read: {error}") from error
    print(f"[research] recording this conversation into "
          f"{capture.record.record_root if capture.remote else root}")
    return capture


def main(argv=None, read=input) -> None:
    """The conversation at the terminal (``argv``, default the command line). The research record
    opened (unless --no-research, or the life writes it), then the brain, its senses, its memory, the
    self and its body; then lines read with ``read`` (``input``; tests pass their own) until /quit or
    the end of input. A slash command is answered at once; anything else is a turn the self takes,
    recorded where research records it, and every --learn-every turns its policy learns, unless a
    session asked not to be learned from. Its state and the self are saved, and the record closed, on
    the way out."""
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
                        help="open:<model>, remote:<device|auto>:<model> or "
                             "remote:<device>:aux:<NAME> it may ask; repeatable")
    parser.add_argument("--aux", action="store_true",
                        help="also offer every aux brain (a small model on an enrolled "
                             "phone or PC, docs/distributed.md) whose device is "
                             "connected, as a consultant named <device>/<NAME>")
    parser.add_argument("--aux-wait", type=float, default=10.0, metavar="SECONDS",
                        help="how long --aux waits for enrolled devices to connect")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--self-change", choices=["auto", "propose", "off"], default="auto",
                        help="may it change its own code? auto: changes that pass the whole "
                             "test suite, run contained, are kept (only where containment "
                             "holds; elsewhere they wait for you). The gate's own process "
                             "decides ($HBP_SELFCHANGE_SOCKET); without one, self-change is off. "
                             "This can only lower the gate's own mode. Default auto")
    parser.add_argument("--self-approve-tools", choices=["on", "off"], default="on",
                        help="may it approve helpers it wrote? They then always run contained, "
                             "without network; only where containment holds. Default on")
    parser.add_argument("--memory-budget-gb", type=float, default=None,
                        help="the most training memory growing its core may reach (measured "
                             "on this machine; this can only lower it)")
    from brain.regionparallel.launch import add_feature_arguments

    add_feature_arguments(parser)    # its senses, served by the feature hosts
    parser.add_argument("--deliberation", type=int, default=3,
                        help="actions it may take before answering")
    parser.add_argument("--learn-every", type=int, default=4,
                        help="turns between policy updates")
    parser.add_argument("--preset", default=None)
    parser.add_argument("--set", action="append", metavar="field=value")
    parser.add_argument("--who", default="you",
                        help="who is talking, as the research record knows them (default: you)")
    from brain.research.capture import add_arguments as research_arguments

    research_arguments(parser)                      # research
    args = parser.parse_args(argv)
    research = open_research(args)                  # research

    cfg = load_config(args.checkpoint, args.set, args.preset)
    choice, lock = choose_device(args.device, args.checkpoint.parent)
    if lock is not None:
        print(explain(lock, choice))
    device = resolve_device(choice)

    brain = Brain(cfg).to(device=device, dtype=cfg.torch_dtype)
    loaded_steps = None                # what /sleep checks the checkpoint against
    trained_life = None                # what conversation carries from training (continuity)
    if args.checkpoint.exists():
        from brain.checkpoint import load_payload    # any optimizer backend's brain
        payload = load_payload(args.checkpoint, map_location=device)
        loaded, _, _ = load_compatible(brain, payload.get("model", payload))
        trained_life = Life.from_checkpoint(payload, cfg, device, model=brain)  # continuity
        loaded_steps = payload.get("steps")
        print(f"Self loaded from {args.checkpoint}: {loaded} tensors, "
              f"step {payload.get('steps', '?')}.")
        del payload
    else:
        print("No checkpoint — this self has lived nothing yet, and its choices are random.")
    brain.eval()

    # Borrowed senses: camera and microphone go to a feature host's frozen encoder.
    # With none serving, that sense is unavailable and its body says so; this machine
    # runs an encoder only with --encode-on-coordinator.
    feature_server = None
    from brain import modalities

    if getattr(cfg, "senses", "grown") == "pretrained" and modalities.senses(cfg):
        from brain.regionparallel.launch import start_features

        brain.feature_source, feature_server = start_features(args, cfg, device, None, raw_only=True)

    state = MindState.load_or_new(args.state, device)
    episodes = args.state.with_suffix(".episodes")
    episodic = (EpisodicStore.load(episodes, capacity=cfg.episodic_capacity) if episodes.exists()
                else EpisodicStore(cfg.model_dim, cfg.episodic_capacity,
                                   identity_dim=cfg.identity_dim))
    session = InteractionSession(brain, cfg, device, state=state, episodic=episodic,
                                 ear_backend="learned", state_path=args.state, life=trained_life)
    if session.life is not None:                    # life memory: its diary is kept beside it
        session.life.diary_prefix = args.checkpoint

    from brain.remote import embody, with_aux

    consult = list(args.consult)
    if args.aux:
        consult = with_aux(consult, True, args.aux_wait)
    # Its body: this machine, and the owner's enrolled devices as they connect.
    nerves = embody()
    # A sense this brain was made without is absent from its body, not dark.
    from brain.modalities import absent

    nerves.body.made_without(absent(cfg))
    mind = build_mind(session, checkpoint=args.checkpoint, voice=args.voice,
                      consult=consult, workspace=args.workspace,
                      journal=args.journal, deliberation=args.deliberation, device=choice,
                      body=nerves.body)
    toolbox, self_model = mind.toolbox, mind.self_model
    felt = mind.body.recent_events(1)[-1].seq if mind.body.recent_events(1) else 0
    journal = mind.journal                          # research: aside while learning is off

    # What it may change about itself — the owner's settings, never its own. Its code changes
    # go to the gate's own process (brain/guard/gatekeeper.py), as another account, which alone
    # may write its code; without one, self-change is off and says why.
    from brain.guard import containment
    from brain.guard.gatekeeper import connect

    repo = Path(__file__).resolve().parent
    toolbox.self_approval = args.self_approve_tools == "on"
    toolbox.hidden = [p for p in (args.checkpoint.resolve().parent, args.corpora.resolve(), repo)
                      if p.exists()]
    mind.selfchange = connect(repo, mode=args.self_change, log=print)
    # The room its core has to grow, measured on this machine now (brain/growth/budget.py);
    # --memory-budget-gb can only lower it. A conversation's /tune grows only inside it.
    try:
        from brain.growth import measure_config

        mind.tuner.set_budget(measure_config(cfg, device, cap_gb=args.memory_budget_gb))
        print(mind.tuner.room())
    except Exception as error:  # noqa: BLE001 — without a budget it does not grow; it still talks
        print(f"Room to grow not measured ({type(error).__name__}: {error}); it will not grow here.")
    held, why = containment.available()
    if toolbox.self_approval:                       # its helpers run in its own containment
        print(f"Containment {'holds' if held else 'does NOT hold'}: {why}"
              + ("" if held else " — the helpers it writes will wait for you."))
    if research is not None:                        # research
        research.watch_model(brain)
        research.watch_toolbox(toolbox)
        research.watch_gate(mind.selfchange)
        research.life_start(checkpoint=args.checkpoint, world="terminal", via="talk.py",
                            preset=args.preset, modalities=cfg.modalities)

    def learning() -> bool:
        return research is None or research.learning()

    def stale() -> None:                            # research: a session nobody ended, open
        if research is not None:                    # longer than --research-max-session-hours
            hours = float(getattr(args, "research_max_session_hours", 0) or 0)
            for info in research.close_stale(longest=hours * 3600.0 if hours > 0 else None):
                print(f"[research] session {info.get('id')} was ended: open too long (timeout)")

    stale()

    def measured(name: str, lines, result=None, **extra) -> None:
        if research is not None:
            research.measure(name, result, lines=list(lines), **extra)

    show_trace = True
    turns = 0
    print("\nTalk to it. /help for commands.\n")
    try:
        while True:
            try:
                message = read("you> ").strip()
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
                elif command == "body":
                    print(mind.body.describe())
                    for event in mind.body.recent_events(5):
                        print(f"  [{event.kind}] {event.text}")
                elif command == "goal":
                    goal = mind.choose_goal()
                    print(f"{goal.domain}: {goal.reason} (progress {mind.progress_on_goal():+.1%})"
                          if goal else "Nothing yet — it has not done enough to know its weaknesses.")
                elif command == "value":
                    for action, row in sorted(mind.instrument_value().items()):
                        print(f"  {action:9s} chosen {row['times']:3d}x, "
                              f"mean effect on confidence {row['mean_reward']:+.4f}")
                elif command == "advisors":
                    print(mind.advisors.describe())
                elif command == "tune":
                    from brain.agency.tuning import describe_round, tune

                    observation = session.self_observation
                    temperature = (float(observation["temperature"].float().mean())
                                   if observation is not None else 1.0)
                    plan, why = mind.tuner.choose(brain, cfg, temperature=temperature)
                    print(f"It chose to tune with '{plan}' ({why}).")
                    try:
                        report = sleep_live(
                            brain, cfg, device, args.checkpoint, args.corpora, args.journal,
                            episodic=episodic, self_model=self_model, loaded_steps=loaded_steps,
                            log=print, minutes=float(argument) if argument else DEFAULT_MINUTES,
                            # This turn's plan, bound now (the round runs before the loop moves on).
                            run=lambda trainer, *rest, plan=plan, **options: tune(trainer, plan, *rest,
                                                                                  **options),
                        )
                    except ValueError as error:
                        print(f"Not tuning: {error}")
                        continue
                    loaded_steps = report.get("checkpoint_steps", loaded_steps)
                    if report.get("slept"):
                        mind.tuner.credit(plan, report)
                    print(describe_round(report, why))
                elif command == "tuning":
                    print(mind.tuner.describe())
                elif command == "connections":
                    from brain.connectome_training import describe_connections

                    print(describe_connections(brain, args.checkpoint))
                elif command == "improve":
                    print(mind.write_change(argument))
                elif command == "improve-status":                  # improve
                    from brain.agency.improve import status_command

                    print("\n".join(status_command(args.checkpoint, mind)))
                elif command == "changes":
                    action, _, ident = argument.partition(" ")
                    gate = mind.selfchange
                    try:                    # each asked of the gate's own process, which may say no
                        if gate is None:
                            print("Self-change is not set up.")
                        elif action == "show" and ident:
                            change = gate.show(ident) if hasattr(gate, "show") else gate.changes[ident]
                            print(f"{change.id} [{change.status}] {change.reason}\n\n{change.diff}\n{change.detail}")
                        elif action == "approve" and ident:
                            print(gate.approve(ident).detail)
                        elif action == "undo" and ident:
                            print(gate.undo(ident).detail)
                        else:
                            print(gate.describe())
                    except (KeyError, ValueError, RuntimeError) as error:
                        print(f"Not done: {error}")
                elif command == "aware":
                    from brain.eval.awareness import awareness_lines, run_battery

                    print("Planting perturbations in moments of this conversation and measuring...")
                    results = run_battery(mind)
                    lines = awareness_lines(results)
                    for line in lines:
                        print(line)
                    measured("aware", lines, result=results)          # research
                elif command == "embodied":                        # embodiment
                    from brain.eval.embodied import embodied_command

                    lines = list(embodied_command(mind.session.model, mind.session.cfg,
                                                  age_years=mind.session.state.age_years))
                    for line in lines:
                        print(line)
                    measured("embodied", lines)                     # research
                elif command == "practice":
                    from brain.agency.practice import practice_command

                    # research: practised inside a session that asked not to be learned
                    # from, it is measured and recorded, not logged for the night
                    lines = list(practice_command(mind, int(argument) if argument.isdigit() else 20,
                                                  corpus=args.corpora,
                                                  logs=args.checkpoint if learning() else None))
                    for line in lines:
                        print(line)
                    measured("practice", lines, items=int(argument) if argument.isdigit() else 20)
                elif command == "selfother":
                    from brain.eval.selfother import selfother_command

                    print("Asking it questions it never practised, from where it is now...")
                    lines = list(selfother_command(mind, corpus=args.corpora,
                                                   logs=args.checkpoint if learning() else None))
                    for line in lines:
                        print(line)
                    measured("selfother", lines)                    # research
                elif command in {"tools", "pending", "show", "approve", "reject"}:
                    print(tool_command(toolbox, command, argument))
                elif command == "trace":
                    show_trace = argument != "off"
                elif command in {"memory", "people", "diary"}:              # life memory
                    from brain.eval.memory import diary_command, memory_command, people_command

                    life = session.life
                    voice = (None if mind.instruments.voice is None else
                             lambda prompt: mind.instruments.word(prompt, purpose="reply"))
                    lines = (memory_command(life, argument) if command == "memory" else
                             people_command(life) if command == "people" else
                             diary_command(life, args.checkpoint, argument, voice))
                    print("\n".join(lines))
                    if command == "memory":                         # research
                        measured("memory", lines, argument=argument)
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

            # >>> research: what was said, as heard; inside a session that asked not to be
            # learned from, what it is told goes aside (journal.txt.unlearned)
            heard_row, sample = None, False
            if research is not None:
                from brain.research.capture import held_journal

                stale()
                mind.journal = journal if learning() or journal is None else held_journal(journal)
                heard_row = research.words(message, speaker=args.who, via="terminal", source="typed")
                sample = research.state_due()
            # <<< research
            try:
                result = mind.turn(message, args.who)
            except Exception as error:              # report it; keep the conversation
                print(f"  [that turn failed: {type(error).__name__}: {error}]\n")
                continue
            if research is not None:                                       # research
                from brain.research.capture import inner_state, mind_policy

                policy = mind_policy(mind)
                research.turn(result, to=args.who, via="terminal", policy=policy,
                              answers=heard_row["seq"] if heard_row is not None else None)
                if sample:
                    research.state({**inner_state(session), "policy": policy,
                                    "learning": learning()})
            if show_trace and result["deliberation"]:
                steps = " → ".join(
                    f"{t['action']}({t['p']:.2f})" for t in result["deliberation"]
                )
                print(f"  [{steps}]  confidence {result['confidence']:.2f}")
                for step in result["deliberation"]:          # its inner speech, if it thought
                    if step.get("thought") is not None:
                        print(f"  [thought] {step['thought'] or '(nothing came)'}")
            for event in mind.body.events_since(felt):      # what changed in its body
                felt = event.seq
                if show_trace:
                    print(f"  [body] {event.text}")
            print(f"being> {result['reply'] or '…'}\n")

            turns += 1
            if turns % max(args.learn_every, 1) == 0 and learning():       # research
                update = mind.improve()
                if update and show_trace:
                    print(f"  [learned from its last choices: policy {update['policy']:+.4f}]")
    finally:
        if research is not None:                    # research
            research.life_stop(reason="the conversation ended", turns=turns)
            research.close()
        nerves.stop()
        if getattr(getattr(brain, "feature_source", None), "pool", None) is not None:
            brain.feature_source.pool.stop()
        if feature_server is not None:
            feature_server.stop()
        try:
            session.save()
        finally:
            save_mind(mind, args.checkpoint)          # saved even when the session's save failed
        print(f"\nState saved. {len(self_model)} things remembered about itself.")


if __name__ == "__main__":
    sys.exit(main())
