"""Interactive text chat with the being — the headless path.

Same brain and same memory as live.py, without camera, microphone, or browser. Type a
message; the language cortex reads it, the hippocampal trace updates, and Broca's area
answers. The conversation persists to the same mind-state file, so this and the web
interface are two doors into one mind rather than two separate sessions.

    python chat.py
    python chat.py --sample --max-len 120

Replies are only coherent once reading has been trained (train_reading.py). Before
that it babbles, honestly and visibly.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
from pathlib import Path

import torch

from brain import Brain
from brain.checkpoint import load_compatible
from brain.cli import load_config, resolve_device
from brain.runlock import choose_device, explain
from brain.interface import InteractionSession
from brain.memory import EpisodicStore, MindState


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with the being via text.")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/brain.pt"))
    parser.add_argument("--state", type=Path, default=Path("checkpoints/mind.state"))
    parser.add_argument("--device", default="auto", help="auto/cuda/cpu")
    parser.add_argument("--max-len", type=int, default=80, help="max reply length in bytes")
    parser.add_argument("--sample", action="store_true", help="sample replies instead of greedy")
    parser.add_argument("--preset", default=None)
    parser.add_argument("--set", action="append", metavar="field=value")
    args = parser.parse_args()

    cfg = load_config(args.checkpoint, args.set, getattr(args, 'preset', None))
    choice, lock = choose_device(args.device, args.checkpoint.parent)
    if lock is not None:
        print(explain(lock))
    device = resolve_device(choice)

    model = Brain(cfg).to(device=device, dtype=cfg.torch_dtype)
    if args.checkpoint.exists():
        payload = torch.load(args.checkpoint, map_location=device, weights_only=False)
        loaded, _, _ = load_compatible(model, payload.get("model", payload))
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
        voice_backend="learned", ear_backend="learned", state_path=args.state,
    )
    session.configure(speak_replies=False, sample_replies=args.sample, reply_max_bytes=args.max_len)

    if state.transcript:
        print(f"Resuming — {len(state.transcript)} turns remembered.")
        for turn in state.recent_dialogue(4):
            print(f"  {turn.speaker}> {turn.text[:70]}")

    print("\nTalk to it. 'recall' to see what it remembers, 'quit' to leave.\n")
    try:
        while True:
            try:
                message = input("you> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not message or message.lower() in {"quit", "exit"}:
                break
            if message.lower() == "recall":
                for episode in session.recall(message) or []:
                    print(f"  · {episode['text'][:70]!r} (age {episode['age_years']:.2f}y)")
                continue

            result = session.respond(message)
            print(f"being> {result['reply'] or '…'}\n")
    finally:
        session.save()
        print("\nbye — state saved.")


if __name__ == "__main__":
    main()
