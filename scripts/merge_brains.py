"""Assemble one brain from the separately-grown organs.

The module trainers each produce a checkpoint containing a *whole* brain, but only some
regions in it were actually trained — the rest stayed at initialization. This walks the
three in a fixed order and takes, from each, only the regions it was responsible for.

Without this step the modular stage is disconnected from the joint stage: `train.py`
would load one checkpoint and silently discard the other two.

    python scripts/merge_brains.py --out checkpoints/brain.pt
    python scripts/merge_brains.py --reading checkpoints/reading.pt --vision checkpoints/vision.pt

Folding one organ into a brain that has lived since (run_pipeline.py's remerge: its own ear,
trained after the lifecycle) starts from that brain instead of a new one, and takes only the
modules named:

    python scripts/merge_brains.py --base checkpoints/brain.pt --hearing checkpoints/hearing.pt

Everything the base holds is kept (its other regions, its steps, its self, its optimizer and
schedule); the named regions are replaced in its weights and in its slow EMA target alike.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path
from typing import List, Optional

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain import Brain, Config  # noqa: E402
from brain.checkpoint import load_payload  # noqa: E402
from brain.config import read_config_sidecar, write_config_sidecar  # noqa: E402

# Which regions each module trainer is the authority on. Hearing owns the auditory
# cortex outright; nothing else may write to it.
OWNERSHIP = [
    ("vision", ("visual_cortex", "prefrontal_cortex", "hippocampus", "cerebellum",
                "association", "thalamus", "brainstem")),
    ("reading", ("language_cortex", "language_production")),
    ("hearing", ("auditory_cortex",)),
]


def load_state(path: Path) -> dict:
    """The model's weights in a checkpoint (its ``model`` entry, or the whole file when it is bare
    weights)."""
    payload = load_payload(path, map_location="cpu")
    return payload.get("model", payload)


def take_regions(target: dict, state: dict, regions) -> List[str]:
    """Copies into ``target`` (a model's weights, by name) every tensor of ``state`` that belongs
    to one of ``regions`` and has the same shape there, in ``target``'s dtype; returns the names
    taken."""
    taken = []
    for key, tensor in state.items():
        if key.split(".", 1)[0] in regions and key in target and target[key].shape == tensor.shape:
            target[key] = tensor.to(dtype=target[key].dtype)
            taken.append(key)
    return taken


def check_widths(cfg: Optional[Config], first: str, present) -> None:
    """Every module checkpoint was trained at ``cfg``'s width (``first`` names where that came
    from): tensors of another width would not line up, so it stops and says which."""
    for name, path in present:
        other = read_config_sidecar(path)
        if cfg is not None and other is not None and other.model_dim != cfg.model_dim:
            raise SystemExit(
                f"{name} was trained at model_dim={other.model_dim} but "
                f"{first} at {cfg.model_dim}. Retrain them at one scale."
            )


def save_atomically(payload, out: Path) -> None:
    """``payload`` to ``out`` whole: written beside it, then moved into place."""
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_suffix(out.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(out)


def merge_into(base: Path, present, out: Path) -> None:
    """``--base``: the regions of the module checkpoints in ``present`` folded into the whole
    brain at ``base``, written to ``out``. The rest of the base is kept as it is: its other
    regions, its steps, its self, its optimizer and schedule. Its slow EMA target (``target``)
    takes the same regions, so the world model's target is the new organ, not the one it
    replaced."""
    if not base.exists():
        raise SystemExit(f"No brain to merge into at {base}")
    payload = load_payload(base, map_location="cpu")
    bare = "model" not in payload
    model = payload if bare else payload["model"]
    cfg = read_config_sidecar(base)
    check_widths(cfg, f"the base ({base})", present)
    ema = None if bare else payload.get("target")
    owners = dict(OWNERSHIP)
    print(f"Merging into {base} (step {0 if bare else payload.get('steps', 0)})\n")
    for name, path in present:
        taken = take_regions(model, load_state(path), owners[name])
        for key in taken:                            # the EMA copy's names: modules_.REGION....
            mirrored = f"modules_.{key}"
            if ema is not None and mirrored in ema and ema[mirrored].shape == model[key].shape:
                ema[mirrored] = model[key].to(dtype=ema[mirrored].dtype).clone()
        print(f"  {name:<8} {path}")
        print(f"           {len(taken)} tensors from {', '.join(owners[name])}")
    if not bare:
        payload["merged_from"] = {"base": str(base), **{name: str(path) for name, path in present}}
    save_atomically(payload, out)
    if cfg is not None and out.resolve() != base.resolve():
        write_config_sidecar(cfg, out)
    print(f"\nWrote {out}: {base} with {', '.join(name for name, _ in present)} folded in.")


def main() -> None:
    """The command line (the module docstring). Without ``--base``: check the module checkpoints
    were trained at one width, take from each only the regions in ``OWNERSHIP`` (tensors of the
    same shape) into a new brain, and write it and its config sidecar (the file replaced all at
    once). With ``--base``: ``merge_into`` that brain, from the modules named alone."""
    parser = argparse.ArgumentParser(description="Merge module checkpoints into one brain.")
    for name, _ in OWNERSHIP:
        parser.add_argument(f"--{name}", type=Path, default=None,
                            help=f"its module checkpoint (default checkpoints/{name}.pt; with --base, only "
                                 f"when named)")
    parser.add_argument("--base", type=Path, default=None,
                        help="a whole brain to fold the named modules into (the lifecycle's), kept as it "
                             "is but for their regions; without it a new brain is assembled")
    parser.add_argument("--out", type=Path, default=Path("checkpoints/brain.pt"))
    args = parser.parse_args()

    if args.base is None:
        for name, _ in OWNERSHIP:                    # a new brain: every module, where it is
            if getattr(args, name) is None:
                setattr(args, name, Path(f"checkpoints/{name}.pt"))
    sources = [(name, getattr(args, name)) for name, _ in OWNERSHIP if getattr(args, name) is not None]
    present = [(name, path) for name, path in sources if path.exists()]
    if not present:
        raise SystemExit(
            f"No module checkpoint to fold into {args.base}: name one (--hearing checkpoints/hearing.pt)."
            if args.base is not None else
            "No module checkpoints found. Train at least one first:\n"
            "  python train_reading.py corpora/text\n"
            "  python train_vision.py corpora/video"
        )
    if args.base is not None:
        merge_into(args.base, present, args.out)
        return

    # Every module must have been trained at the same scale, or the tensors will not
    # line up. Take the architecture from the first one and check the rest agree.
    cfg = read_config_sidecar(present[0][1]) or Config()
    check_widths(cfg, present[0][0], present[1:])

    brain = Brain(cfg)
    target = brain.state_dict()
    owners = dict(OWNERSHIP)
    merged = 0

    print(f"Merging into a {sum(p.numel() for p in brain.parameters())/1e6:.0f}M brain "
          f"(model_dim={cfg.model_dim})\n")

    for name, path in present:
        count = len(take_regions(target, load_state(path), owners[name]))
        merged += count
        print(f"  {name:<8} {path}")
        print(f"           {count} tensors from {', '.join(owners[name])}")

    missing = [name for name, path in sources if not path.exists()]
    if missing:
        print(f"\n  Not found (left at initialization): {', '.join(missing)}")
        if "hearing" in missing:
            print("  Whisper covers hearing until its own ear finishes training.")

    brain.load_state_dict(target)
    payload = {"config": dataclasses.asdict(cfg), "model": brain.state_dict(), "steps": 0,
               "merged_from": {name: str(path) for name, path in present}}
    save_atomically(payload, args.out)
    write_config_sidecar(cfg, args.out)

    total = len(target)
    print(f"\nWrote {args.out} — {merged}/{total} tensors from trained modules "
          f"({100*merged/total:.0f}%).")
    print(f"\nNext:  python train.py corpora --checkpoint {args.out} --viz")


if __name__ == "__main__":
    main()
