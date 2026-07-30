"""Interactive text chat with the being.

Type a message; the brain hears it through the language cortex, updates its hippocampal
memory, and Broca's area generates a reply. There is no body or vision here — just words.

    python chat.py                       # talk to checkpoints/brain.pt
    python chat.py --sample --max-len 120

Note: replies are only coherent after the brain has been trained on transcripts
(see transcribe.py + train.py). An untrained or lightly-trained being will babble.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
from pathlib import Path

import torch

from brain import Brain, Config
from brain.checkpoint import load_compatible
from brain.config import apply_overrides, read_config_sidecar
from brain.data import ByteTokenizer


def resolve_device(choice: str) -> torch.device:
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(choice)


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with the being via text.")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/brain.pt"))
    parser.add_argument("--device", default="auto", help="auto/cuda/cpu")
    parser.add_argument("--max-len", type=int, default=80, help="max reply length in bytes")
    parser.add_argument("--sample", action="store_true", help="sample replies instead of greedy")
    parser.add_argument("--set", action="append", metavar="field=value", help="override any Config field")
    args = parser.parse_args()

    stored = read_config_sidecar(args.checkpoint) if args.checkpoint.exists() else None
    cfg = apply_overrides(stored or Config(), args.set)
    device = resolve_device(args.device)

    model = Brain(cfg).to(device)
    model.eval()
    if args.checkpoint.exists():
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
        loaded, _skipped, _missing = load_compatible(model, checkpoint["model"])
        print(f"Loaded {loaded} tensors from {args.checkpoint} (step {checkpoint.get('steps', '?')}).")
    else:
        print("No checkpoint found — the being is untrained and will babble.")

    tokenizer = ByteTokenizer(cfg.text_tokens)
    memory = None

    def blank_senses():
        return {
            "video": torch.zeros(1, cfg.video_frames, 3, cfg.image_size, cfg.image_size, device=device),
            "audio": torch.zeros(1, cfg.audio_samples, device=device),
            "sensors": torch.zeros(1, cfg.sensor_dim, device=device),
            "telemetry": torch.zeros(1, cfg.telemetry_dim, device=device),
            "drives": torch.zeros(1, cfg.drive_dim, device=device),
            "age": torch.ones(1, 1, device=device),      # adult: language fully enabled
            "gate": torch.ones(1, 1, device=device),     # attend to language
        }

    print("Talk to the being. Type a message and press Enter. 'quit' or Ctrl-C to exit.\n")
    while True:
        try:
            message = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not message or message.lower() in {"quit", "exit"}:
            break

        tokens = tokenizer.encode(message).unsqueeze(0).to(device)
        senses = blank_senses()
        with torch.no_grad():
            out = model.encode(
                senses["video"], senses["audio"], tokens, senses["sensors"],
                senses["telemetry"], senses["drives"], senses["age"], senses["gate"],
                memory, decode_visual=False,
            )
            memory = out["memory"]  # carry the conversation forward
            reply_tokens = model.speak(
                out["memory_latent"], max_len=args.max_len, greedy=not args.sample
            )
        reply = ByteTokenizer.decode(reply_tokens[0].tolist()).strip()
        print(f"being> {reply if reply else '…'}\n")

    print("\nbye")


if __name__ == "__main__":
    main()
