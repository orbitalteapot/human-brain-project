"""Assemble one brain from the separately-grown organs.

The module trainers each produce a checkpoint containing a *whole* brain, but only some
regions in it were actually trained — the rest stayed at initialization. This walks the
four in a fixed order and takes, from each, only the regions it was responsible for.

Without this step the modular stage is disconnected from the joint stage: `train.py`
would load one checkpoint and silently discard the other three.

    python scripts/merge_brains.py --out checkpoints/brain.pt
    python scripts/merge_brains.py --reading checkpoints/reading.pt --vision checkpoints/vision.pt
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain import Brain, Config  # noqa: E402
from brain.config import read_config_sidecar, write_config_sidecar  # noqa: E402

# Which regions each module trainer is the authority on. Order matters where they
# overlap: hearing owns the auditory cortex outright, and voice — which also touches it
# while learning to imitate — must not overwrite that.
OWNERSHIP = [
    ("vision", ("visual_cortex", "prefrontal_cortex", "hippocampus", "cerebellum",
                "association", "thalamus", "brainstem")),
    ("reading", ("language_cortex", "language_production")),
    ("hearing", ("auditory_cortex",)),
    ("voice", ("vocal_cortex",)),
]


def load_state(path: Path) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    return payload.get("model", payload)


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge module checkpoints into one brain.")
    for name, _ in OWNERSHIP:
        parser.add_argument(f"--{name}", type=Path, default=Path(f"checkpoints/{name}.pt"))
    parser.add_argument("--out", type=Path, default=Path("checkpoints/brain.pt"))
    parser.add_argument("--set", action="append", metavar="field=value")
    args = parser.parse_args()

    sources = [(name, getattr(args, name)) for name, _ in OWNERSHIP]
    present = [(name, path) for name, path in sources if path.exists()]
    if not present:
        raise SystemExit(
            "No module checkpoints found. Train at least one first:\n"
            "  python train_reading.py corpora/text\n"
            "  python train_vision.py corpora/video"
        )

    # Every module must have been trained at the same scale, or the tensors will not
    # line up. Take the architecture from the first one and check the rest agree.
    cfg = read_config_sidecar(present[0][1]) or Config()
    for name, path in present[1:]:
        other = read_config_sidecar(path)
        if other is not None and other.model_dim != cfg.model_dim:
            raise SystemExit(
                f"{name} was trained at model_dim={other.model_dim} but "
                f"{present[0][0]} at {cfg.model_dim}. Retrain them at one scale."
            )

    brain = Brain(cfg)
    target = brain.state_dict()
    owners = dict(OWNERSHIP)
    taken: dict[str, int] = {}
    merged = 0

    print(f"Merging into a {sum(p.numel() for p in brain.parameters())/1e6:.0f}M brain "
          f"(model_dim={cfg.model_dim})\n")

    for name, path in present:
        state = load_state(path)
        regions = owners[name]
        count = 0
        for key, tensor in state.items():
            region = key.split(".", 1)[0]
            if region not in regions:
                continue
            if key in target and target[key].shape == tensor.shape:
                target[key] = tensor
                count += 1
        taken[name] = count
        merged += count
        print(f"  {name:<8} {path}")
        print(f"           {count} tensors from {', '.join(regions)}")

    missing = [name for name, _ in sources if not Path(getattr(args, name)).exists()]
    if missing:
        print(f"\n  Not found (left at initialization): {', '.join(missing)}")
        if "hearing" in missing or "voice" in missing:
            print("  Whisper and Piper cover those until their trainers finish.")

    brain.load_state_dict(target)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"config": dataclasses.asdict(cfg), "model": brain.state_dict(), "steps": 0,
               "merged_from": {name: str(path) for name, path in present}}
    temporary = args.out.with_suffix(args.out.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(args.out)
    write_config_sidecar(cfg, args.out)

    total = len(target)
    print(f"\nWrote {args.out} — {merged}/{total} tensors from trained modules "
          f"({100*merged/total:.0f}%).")
    print(f"\nNext:  python train.py corpora --checkpoint {args.out} --viz")


if __name__ == "__main__":
    main()
