"""Find the largest brain that actually fits, by measuring rather than guessing.

Replaces a hand-maintained table in the README that was written for a different card.

Worth knowing before reading the output: filling VRAM with *parameters* is the wrong
optimization here. Training state costs roughly 11 bytes per parameter (fp32 weights,
fp32 gradients, 8-bit Adam moments, a bf16 EMA target) or about 6 with bf16 weights.
Everything left over buys ``batch x sequence_length`` — how much *continuous* experience
each gradient step sees. Language lives across seconds and sentences, so under truncated
BPTT a smaller model at S=16 learns more of it than a larger one at S=2.

    python scripts/vram_probe.py
    python scripts/vram_probe.py --target-params 1.2e9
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
from brain.training import LifespanTrainer  # noqa: E402


def parameter_count(cfg: Config) -> int:
    return sum(p.numel() for p in Brain(cfg).parameters())


def try_configuration(cfg: Config, batch: int, sequence: int, device: torch.device) -> dict:
    """Run one real training step and report peak memory, or why it failed."""
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    try:
        trainer = LifespanTrainer(Brain(cfg), cfg, device, total_steps=10)
        batch_data = {
            "video": torch.rand(batch, sequence, cfg.video_frames, 3, cfg.image_size, cfg.image_size),
            "audio": torch.randn(batch, sequence, cfg.audio_samples) * 0.1,
            "text": torch.randint(1, 200, (batch, sequence, cfg.text_tokens)),
            "sensors": torch.zeros(batch, sequence, cfg.sensor_dim),
            "audio_present": torch.ones(batch, sequence, dtype=torch.bool),
            "text_present": torch.ones(batch, sequence, dtype=torch.bool),
            "experience_seconds": torch.tensor(float(batch * sequence * cfg.window_seconds)),
        }
        trainer.media_step(batch_data)
        peak = torch.cuda.max_memory_allocated(device) / 2**30
        del trainer, batch_data
        torch.cuda.empty_cache()
        return {"fits": True, "peak_gb": peak}
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return {"fits": False, "reason": "out of memory"}
    except Exception as error:
        torch.cuda.empty_cache()
        return {"fits": False, "reason": str(error)[:120]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure the largest configuration that fits.")
    parser.add_argument("--target-params", type=float, default=1.2e9)
    parser.add_argument("--sequence", type=int, default=8)
    parser.add_argument("--max-batch", type=int, default=16)
    parser.add_argument("--out", type=Path, default=Path("checkpoints/brain.pt.config.json"))
    parser.add_argument("--write", action="store_true", help="save the winning config sidecar")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA unavailable. If a GPU is installed, the loaded kernel module probably "
            "does not match the installed driver — a reboot usually fixes it."
        )

    device = torch.device("cuda")
    properties = torch.cuda.get_device_properties(device)
    total = properties.total_memory / 2**30
    print(f"{properties.name} · {total:.1f} GiB · sm_{properties.major}{properties.minor}\n")

    # Width first: pick the model_dim closest to the parameter target, keeping the
    # divisibility the architecture requires (heads, and 4 for 2-D positions).
    best_dim, best_gap = 1536, float("inf")
    for dim in range(768, 2305, 64):
        if dim % 16 or dim % 4:
            continue
        count = parameter_count(dataclasses.replace(Config(), model_dim=dim))
        gap = abs(count - args.target_params)
        if gap < best_gap:
            best_dim, best_gap = dim, gap
    cfg = dataclasses.replace(Config(), model_dim=best_dim)
    print(f"model_dim={best_dim} → {parameter_count(cfg)/1e9:.2f}B parameters\n")

    print(f"{'batch':>6} {'seq':>5} {'windows':>8} {'peak GiB':>10}  result")
    print("-" * 48)
    winner = None
    for batch in range(1, args.max_batch + 1):
        result = try_configuration(cfg, batch, args.sequence, device)
        windows = batch * args.sequence
        if result["fits"]:
            print(f"{batch:>6} {args.sequence:>5} {windows:>8} {result['peak_gb']:>10.2f}  ok")
            winner = (batch, args.sequence, result["peak_gb"])
        else:
            print(f"{batch:>6} {args.sequence:>5} {windows:>8} {'—':>10}  {result['reason']}")
            break

    if winner is None:
        raise SystemExit("\nNothing fits. Reduce --target-params or model_dim.")

    batch, sequence, peak = winner
    seconds = batch * sequence * cfg.window_seconds
    print(
        f"\nLargest fit: batch {batch} x sequence {sequence} = {seconds:.0f}s of "
        f"continuous experience per step, peak {peak:.2f} GiB of {total:.1f}."
    )
    print(
        "\nIf you want more: prefer raising sequence_length over model_dim. Sequence "
        "length is what hearing, reading, and dialogue actually depend on."
    )

    if args.write:
        cfg = dataclasses.replace(cfg, sequence_length=sequence)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(dataclasses.asdict(cfg), indent=2))
        print(f"\nWrote {args.out} (use --batch-size {batch}).")


if __name__ == "__main__":
    main()
