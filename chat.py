"""Interactive text chat with the being — the headless path.

Same brain and same memory as live.py, without camera, microphone, or browser. Type a
message; the language cortex reads it, the hippocampal trace updates, and Broca's area
answers. The conversation persists to the same mind-state file, so this and the web
interface are two doors into one mind rather than two separate sessions.

    python chat.py
    python chat.py --voice open:Qwen/Qwen2.5-7B-Instruct --trace
    python chat.py --aux        # also ask the small models on the owner's phones and PCs

Each turn goes through the self, as in talk.py: its policy decides whether to look
again, ask, consult a model, use a tool, recall or answer, and is trained on what those
choices did to its confidence. With ``--voice`` a borrowed model words the reply from
its measured state; without one it answers in its own words, which are only coherent
once reading has been trained (train_reading.py). Before that it babbles, honestly and
visibly. Tools it writes wait for approval in talk.py.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
from pathlib import Path


from brain import Brain
from brain.agency.build import build_mind, save_mind
from brain.checkpoint import load_compatible
from brain.cli import load_config, resolve_device
from brain.runlock import choose_device, explain
from brain.interface import InteractionSession
from brain.interface.continuity import Life
from brain.memory import EpisodicStore, MindState


def main() -> None:
    """The chat at the terminal: the brain and its checkpoint (an untrained one babbles), its mind
    state and episodes, the session and the self over them (its voice, its consultants, its body: this
    machine and the enrolled devices), then turns typed until quit. 'recall' shows what it remembers,
    'body' what it is made of. Its state and the self are saved on the way out, whatever ended it."""
    parser = argparse.ArgumentParser(description="Chat with the being via text.")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/brain.pt"))
    parser.add_argument("--state", type=Path, default=Path("checkpoints/mind.state"))
    parser.add_argument("--device", default="auto", help="auto/cuda/cpu")
    # Session settings. Replies now come from the self, and its own voice (used when
    # there is no --voice) currently samples up to 120 bytes whatever these say.
    parser.add_argument("--max-len", type=int, default=80,
                        help="session reply length in bytes; the self's own voice uses 120")
    parser.add_argument("--sample", action="store_true",
                        help="session sampling; the self's own voice always samples")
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
    parser.add_argument("--trace", action="store_true",
                        help="show what it chose each turn and its confidence")
    parser.add_argument("--preset", default=None)
    parser.add_argument("--set", action="append", metavar="field=value")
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
        loaded, _, _ = load_compatible(model, payload.get("model", payload))
        life = Life.from_checkpoint(payload, cfg, device, model=model)  # continuity
        print(f"Loaded {loaded} tensors from {args.checkpoint} (step {payload.get('steps', '?')}).")
    else:
        print("No checkpoint found — the being is untrained and will babble.")
    model.eval()

    state = MindState.load_or_new(args.state, device)
    episodes_path = args.state.with_suffix(".episodes")
    episodic = (
        EpisodicStore.load(episodes_path)
        if episodes_path.exists()
        else EpisodicStore(cfg.model_dim, cfg.episodic_capacity)
    )

    session = InteractionSession(
        model, cfg, device, state=state, episodic=episodic,
        ear_backend="learned", state_path=args.state, life=life,
    )
    session.configure(sample_replies=args.sample, reply_max_bytes=args.max_len)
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

    if state.transcript:
        print(f"Resuming — {len(state.transcript)} turns remembered.")
        for turn in state.recent_dialogue(4):
            print(f"  {turn.speaker}> {turn.text[:70]}")

    print("\nTalk to it. 'recall' to see what it remembers, 'body' what it is made of, "
          "'quit' to leave.\n")
    turns = 0
    try:
        while True:
            try:
                message = input("you> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not message or message.lower() in {"quit", "exit"}:
                break
            if message.lower() == "body":
                print(mind.body.describe())
                continue
            if message.lower() == "recall":
                for episode in session.recall(message) or []:
                    print(f"  · {episode['text'][:70]!r} (age {episode['age_years']:.2f}y)")
                continue

            try:
                result = mind.turn(message)
            except Exception as error:              # report it; keep the conversation
                print(f"  [that turn failed: {type(error).__name__}: {error}]\n")
                continue
            if args.trace and result["deliberation"]:
                steps = " → ".join(
                    f"{t['action']}({t['p']:.2f})" for t in result["deliberation"]
                )
                print(f"  [{steps}]  confidence {result['confidence']:.2f}")
            print(f"being> {result['reply'] or '…'}\n")

            turns += 1
            if turns % max(args.learn_every, 1) == 0:
                update = mind.improve()
                if update and args.trace:
                    print(f"  [learned from its last choices: policy {update['policy']:+.4f}]")
    finally:
        nerves.stop()
        try:
            session.save()
        finally:
            save_mind(mind, args.checkpoint)          # saved even when the session's save failed
        print("\nbye — state saved.")


if __name__ == "__main__":
    main()
