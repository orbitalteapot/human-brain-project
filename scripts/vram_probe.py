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
from brain.hardware import probe as probe_machine  # noqa: E402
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


def search(
    device, total: float, utilization: float, sequence_options, dim_options,
    max_batch: int, verbose: bool = True,
) -> dict:
    """Find the configuration that uses the most of the card without exceeding it.

    Searched jointly over width, sequence length and batch, because they trade against
    each other and picking any one first leaves the card under-used. The scoring rule
    is deliberate: among configurations that fit, prefer the one seeing the most
    *continuous experience* per step (``batch x sequence``), breaking ties toward
    width. Under truncated BPTT that is what hearing, reading and dialogue depend on,
    and it is the one axis a bigger model cannot substitute for.

    ``utilization`` is the fraction of the card to aim at. The remainder is not waste:
    the CUDA context, the allocator's fragmentation, and the decoder workers all live
    there, and a run that OOMs on hour nine of a fortnight has cost more than the
    memory it was trying to use.
    """
    budget = total * utilization
    header = f"{'dim':>6} {'batch':>6} {'seq':>5} {'windows':>8} {'peak GiB':>10}  result"
    if verbose:
        print(header)
        print("-" * len(header))

    best = None
    for dim in dim_options:
        cfg = dataclasses.replace(Config(), model_dim=dim)
        params = parameter_count(cfg)
        for sequence in sequence_options:
            # Batch is monotone in memory, so stop this row at the first failure
            # rather than probing every larger batch.
            for batch in range(1, max_batch + 1):
                result = try_configuration(cfg, batch, sequence, device)
                if not result["fits"] or result["peak_gb"] > budget:
                    if verbose and batch == 1:
                        reason = result.get("reason", f"over budget ({budget:.1f} GiB)")
                        print(f"{dim:>6} {batch:>6} {sequence:>5} {batch*sequence:>8} "
                              f"{'—':>10}  {reason}")
                    break
                windows = batch * sequence
                score = (windows, dim)
                if verbose:
                    print(f"{dim:>6} {batch:>6} {sequence:>5} {windows:>8} "
                          f"{result['peak_gb']:>10.2f}  ok")
                if best is None or score > best["score"]:
                    best = {
                        "score": score, "model_dim": dim, "batch": batch,
                        "sequence": sequence, "peak_gb": result["peak_gb"],
                        "params": params,
                    }
    return best


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure the largest configuration that fits, and fill the card."
    )
    parser.add_argument("--target-params", type=float, default=0.0,
                        help="pin the width to a parameter count instead of searching")
    parser.add_argument("--sequence", type=int, default=0,
                        help="pin the sequence length instead of searching")
    parser.add_argument("--max-batch", type=int, default=16)
    parser.add_argument("--utilization", type=float, default=0.90,
                        help="fraction of the card to aim at (default 0.90)")
    parser.add_argument("--out", type=Path, default=Path("checkpoints/brain.pt.config.json"))
    parser.add_argument("--write", action="store_true", help="save the winning config sidecar")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA unavailable. If a GPU is installed, the loaded kernel module probably "
            "does not match the installed driver — a reboot usually fixes it."
        )
    if not 0.5 <= args.utilization <= 0.98:
        raise SystemExit("--utilization must be between 0.5 and 0.98")

    device = torch.device("cuda")
    machine = probe_machine()
    total = machine.total_gb
    print(machine.describe())

    # On a unified pool the headline total is shared with the operating system, the
    # page cache and every data-loader worker's decoded video. Targeting 90% of it the
    # way one would on a discrete card does not leave slack — it takes memory the
    # machine is already using, and the run dies to the OOM reaper rather than to a
    # clean CUDA error. The default ceiling therefore drops on such machines.
    ceiling = args.utilization
    if machine.unified and ceiling > 0.75:
        ceiling = 0.75
        print(
            f"unified memory: capping the target at {ceiling:.0%} rather than "
            f"{args.utilization:.0%} — this pool is shared with the OS and the loaders"
        )
    args.utilization = ceiling
    print(f"aiming to use {ceiling:.0%} — {total*ceiling:.1f} GiB\n")

    if args.target_params:
        best_dim, best_gap = 1536, float("inf")
        for dim in range(768, 2561, 64):
            if dim % 16:
                continue
            gap = abs(parameter_count(dataclasses.replace(Config(), model_dim=dim))
                      - args.target_params)
            if gap < best_gap:
                best_dim, best_gap = dim, gap
        dim_options = [best_dim]
    else:
        upper = 3200 if machine.unified or total > 40 else 2305
        dim_options = [d for d in range(1024, upper, 128) if d % 16 == 0]

    sequence_options = [args.sequence] if args.sequence else [4, 8, 12, 16]

    best = search(device, total, args.utilization, sequence_options, dim_options,
                  args.max_batch, verbose=not args.quiet)
    if best is None:
        raise SystemExit("\nNothing fits. Lower --utilization, or the floor of the width search.")

    seconds = best["batch"] * best["sequence"] * Config().window_seconds
    print(
        f"\nBest fit: model_dim {best['model_dim']} ({best['params']/1e9:.2f}B) · "
        f"batch {best['batch']} x sequence {best['sequence']} = {seconds:.0f}s of "
        f"continuous experience per step"
    )
    print(f"Peak {best['peak_gb']:.2f} GiB of {total:.1f} — {best['peak_gb']/total:.0%} of the card.")

    if args.write:
        cfg = dataclasses.replace(
            Config(), model_dim=best["model_dim"], sequence_length=best["sequence"]
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(dataclasses.asdict(cfg), indent=2))
        print(f"\nWrote {args.out} — train with --batch-size {best['batch']}.")


if __name__ == "__main__":
    main()
