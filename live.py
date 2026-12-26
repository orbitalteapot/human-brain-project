"""Entry point: talk to it.

Serves the interface at http://127.0.0.1:8080 — camera, microphone, and a conversation.
Typing and talking both reach the brain, share one hippocampal trace, and that trace is
checkpointed separately from the weights, so closing this and reopening it tomorrow
resumes the conversation rather than starting a new one.

    python live.py
    python live.py --autonomous --library ~/documents   # left alone, it reads and asks
    python live.py --ear learned                      # its own ear only
    python live.py --voice open:Qwen/Qwen2.5-7B-Instruct --consult open:<another model>
    python live.py --aux        # also ask the small models on the owner's phones and PCs

Replaces embody.py. There is no body to drive and no voice to drive it with; what is
left is a mind that watches, listens, and writes back.

Every turn goes through the self, as in talk.py: its policy chooses whether to look
again, ask you something, consult a model, use a tool, recall or answer, and learns
from what each choice did to its confidence. ``--voice`` lends it a model to word its
replies; without one it answers in its own words. Tools it writes wait for you at
``/api/tools`` and run only once you approve them there.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import signal
from pathlib import Path


from brain import Brain
from brain.agency.build import build_mind, save_mind
from brain.checkpoint import load_compatible
from brain.cli import load_config, resolve_device
from brain.interface import InteractionSession, create_app, serve
from brain.interface.continuity import Life
from brain.memory import EpisodicStore, MindState
from brain.runlock import choose_device, explain


def main() -> None:
    """Serves the live interface until stopped: the brain and its checkpoint (an untrained one
    babbles), its senses from a feature host where it was made with borrowed ones, its mind state and
    episodes, the session and the self over them, its body (this machine and the enrolled devices) and,
    with --autonomous, the loop that acts when nobody speaks. SIGINT and SIGTERM save its state and the
    self before it exits, and so does the end of serving."""
    parser = argparse.ArgumentParser(description="Live interface: see, hear, read, write.")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/brain.pt"))
    parser.add_argument(
        "--state", type=Path, default=Path("checkpoints/mind.state"),
        help="conversation and memory, saved separately from the weights",
    )
    parser.add_argument("--ear", default="whisper", choices=["whisper", "learned"])
    parser.add_argument("--library", type=Path, default=None,
                        help="read-only folder it may read from when left alone")
    parser.add_argument("--autonomous", action="store_true",
                        help="when nobody has spoken for --quiet seconds, it attends, reads from "
                             "--library, asks and replays by itself (brain/autonomy); it learns from "
                             "that at night (night.py --wait), as from everything else")
    parser.add_argument("--quiet", type=float, default=20.0, metavar="SECONDS",
                        help="with --autonomous: how long nobody speaks before it acts by itself")
    parser.add_argument("--workspace", type=Path, default=Path("workspace"),
                        help="where tools it writes are kept")
    parser.add_argument("--journal", type=Path, default=Path("corpora/text/learned/journal.txt"),
                        help="what it learns by asking, for the next training run to read")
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
    parser.add_argument("--deliberation", type=int, default=3,
                        help="actions it may take before answering")
    parser.add_argument("--learn-every", type=int, default=4,
                        help="turns between policy updates")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--preset", default=None)
    parser.add_argument("--set", action="append", metavar="field=value")
    from brain.regionparallel.launch import add_feature_arguments

    add_feature_arguments(parser)
    args = parser.parse_args()

    cfg = load_config(args.checkpoint, args.set, getattr(args, 'preset', None))
    choice, lock = choose_device(args.device, args.checkpoint.parent)
    if lock is not None:
        print(explain(lock, choice))
    device = resolve_device(choice)

    model = Brain(cfg).to(device=device, dtype=cfg.torch_dtype)
    life = None                        # what conversation carries from training (continuity)
    if args.checkpoint.exists():
        from brain.checkpoint import load_payload    # any optimizer backend's brain
        payload = load_payload(args.checkpoint, map_location=device)
        if "model" in payload:
            # Grown senses under a borrowed brain (or the reverse): the core is kept and
            # the senses' replacement is said plainly.
            from brain.checkpoint import replace_senses

            payload = replace_senses(payload, cfg.senses)
        loaded, _, missing = load_compatible(model, payload.get("model", payload))
        life = Life.from_checkpoint(payload, cfg, device, model=model)  # continuity
        print(f"Loaded {loaded} tensors from {args.checkpoint} ({len(missing)} newly initialized).")
    else:
        print(
            f"No checkpoint at {args.checkpoint} — the being is untrained and will babble.\n"
            "Train the modules first: train_reading.py, train_vision.py, then train.py."
        )
    model.eval()

    # Borrowed senses: the camera's frames and the microphone's sound go to a feature
    # host's encoder. With none serving one, that sense is unavailable and the being is
    # told so — this machine runs a frozen encoder only with --encode-on-coordinator.
    feature_server = None
    from brain import modalities

    if cfg.senses == "pretrained" and modalities.senses(cfg):   # made with none: no host
        from brain.regionparallel.launch import start_features

        model.feature_source, feature_server = start_features(
            args, cfg, device, None, raw_only=True)

    # Weights are semantic memory; this is everything else, and it is what makes a
    # restart a continuation rather than amnesia.
    state = MindState.load_or_new(args.state, device)
    episodes_path = args.state.with_suffix(".episodes")
    episodic = (
        EpisodicStore.load(episodes_path)
        if episodes_path.exists()
        else EpisodicStore(cfg.model_dim, cfg.episodic_capacity)
    )
    if state.transcript:
        last = state.transcript[-1]
        print(f"Resuming — {len(state.transcript)} turns remembered, last: {last.speaker}: {last.text[:60]!r}")
    if len(episodic):
        print(f"Recalled {len(episodic)} episodes.")

    session = InteractionSession(
        model, cfg, device, state=state, episodic=episodic,
        ear_backend=args.ear, state_path=args.state, life=life,
    )
    from brain.remote import embody, with_aux

    consult = list(args.consult)
    if args.aux:
        consult = with_aux(consult, True, args.aux_wait)
    # Its body: this machine, and the owner's enrolled devices as they connect. The
    # Body panel at /mind draws it.
    nerves = embody()
    # A sense this brain was made without is absent from its body, not dark.
    from brain.modalities import absent

    nerves.body.made_without(absent(cfg))
    mind = build_mind(session, checkpoint=args.checkpoint, voice=args.voice,
                      consult=consult, workspace=args.workspace,
                      journal=args.journal, deliberation=args.deliberation, device=choice,
                      body=nerves.body)
    # The owner's body schema hears when a borrowed sense goes dark; the self reads it.
    session.senses_reporter = nerves.body.sense

    if args.autonomous:
        from brain.autonomy import AutonomyLoop
        from brain.library import Library

        library = Library(args.library) if args.library else None
        # One stream: its moments go through the conversation's own session (its trace,
        # assembled as training assembles a moment), curiosity and segmenter.
        session.autonomy = AutonomyLoop(
            model, cfg, device, state=state, library=library, segmenter=session.segmenter,
            curiosity=session.curiosity,
        )
        print(
            f"Autonomous: after {args.quiet:g} s with nobody speaking it attends, reads, asks and "
            f"replays by itself (/api/state shows what and why)."
            + (f" Library: {library.root} ({len(library)} documents)." if library else "")
        )

    def save() -> None:
        save_all(session, mind, args)

    def shutdown(*_):
        print("\nSaving state…")
        save()
        raise SystemExit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    from brain.interface.server import PAGE_TOKEN_NAME, page_token
    from brain.research.record import DEFAULT_ROOT

    app = create_app(session=session, mode="live", mind=mind,
                     checkpoint=args.checkpoint, learn_every=args.learn_every, page_token=page_token())
    if session.autonomy is not None:              # its unprompted moments, between the turns
        from brain.autonomy import drive

        drive(app, session.autonomy, session, quiet=args.quiet)
    print(f"The owner's page token: {DEFAULT_ROOT / PAGE_TOKEN_NAME} (readable only by you)")
    try:
        serve(app, args.host, args.port)
    finally:
        nerves.stop()
        save()
        if getattr(model.feature_source, "pool", None) is not None:
            model.feature_source.pool.stop()
        if feature_server is not None:
            feature_server.stop()


def save_all(session, mind, args) -> None:
    """Everything this conversation keeps: what interests it (the autonomy loop's state, when
    it runs on its own), the session (its mind state, episodes, whom it saw, its life memory)
    and the Mind beside the checkpoint, each saved whether or not one before it failed; every
    failure is said and raised at the end (``memory.state.save_each``)."""
    from brain.memory.state import save_each

    steps = []
    if session.autonomy is not None:              # what interests it, kept across a restart
        steps.append(("what interests it", lambda: session.autonomy.checkpoint_state(args.state)))
    steps += [("its session", session.save), ("its self", lambda: save_mind(mind, args.checkpoint))]
    save_each(steps)


if __name__ == "__main__":
    main()
