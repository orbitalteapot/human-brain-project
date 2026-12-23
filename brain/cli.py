"""Shared plumbing for the entry points.

Every trainer resolves a device the same way, rebuilds architecture from a checkpoint
sidecar the same way, and optionally serves the same dashboard. Keeping that in one
place is why ``train.py`` and the four module trainers are each short enough to read.
"""

from __future__ import annotations

import argparse
import threading
from dataclasses import replace
from pathlib import Path
from typing import Optional, Tuple

import torch

from .config import PRESETS, Config, apply_overrides, apply_preset, read_config_sidecar


def resolve_device(choice: str = "auto") -> torch.device:
    if choice == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        print(
            "CUDA unavailable — running on CPU. If a GPU is installed, check that the "
            "loaded kernel module matches the installed driver (a reboot usually fixes it)."
        )
        return torch.device("cpu")
    return torch.device(choice)


def load_config(checkpoint: Optional[Path], overrides, preset: Optional[str] = None) -> Config:
    """Rebuild the architecture a checkpoint was trained with, then apply preset and --set.

    A stored sidecar always wins over a preset: resizing a model mid-run would make every
    saved tensor the wrong shape. Explicit --set wins over both.
    """
    stored = read_config_sidecar(checkpoint) if checkpoint and checkpoint.exists() else None
    if stored is not None:
        print(f"Resuming architecture from {checkpoint}.config.json")
        if preset:
            print(f"  (ignoring --preset {preset}: the checkpoint's shape is fixed)")
        from .regions.basal_ganglia import ACTIONS

        if stored.action_dim != len(ACTIONS):
            # The one shape change that is carried forward rather than refused — see
            # brain/checkpoint.py:migrate_action_space.
            stored = replace(stored, action_dim=len(ACTIONS))
        return apply_overrides(stored, overrides)

    cfg = Config()
    if preset:
        cfg = apply_preset(cfg, preset)
        print(f"Preset {preset}: {PRESETS[preset]['note']}")
    return apply_overrides(cfg, overrides)


def common_arguments(parser: argparse.ArgumentParser, checkpoint: str) -> argparse.ArgumentParser:
    parser.add_argument("--checkpoint", type=Path, default=Path(checkpoint))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=0, help="0 runs until stopped")
    parser.add_argument("--save-every", type=int, default=1_000)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--device", default="auto", help="auto/cuda/cpu")
    parser.add_argument("--viz", action="store_true", help="serve the training dashboard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument(
        "--preset", choices=sorted(PRESETS),
        help="size the brain for a given card (16gb/24gb/32gb/cpu)",
    )
    parser.add_argument(
        "--set", action="append", metavar="field=value", help="override any Config field"
    )
    return parser


def start_dashboard(host: str, port: int) -> Tuple[object, object]:
    """Serve the training dashboard on a background thread. Returns (broadcast, publisher)."""
    from .interface.server import Broadcast, create_app

    broadcast = Broadcast()
    app = create_app(session=None, dashboard=broadcast, mode="training")

    def run() -> None:
        import uvicorn

        uvicorn.run(app, host=host, port=port, log_level="error")

    threading.Thread(target=run, daemon=True).start()
    print(f"Dashboard: http://{host}:{port}")
    return broadcast, app


def vram_gigabytes(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    return torch.cuda.max_memory_allocated(device) / 2**30


def format_metrics(metrics: dict, keys: Tuple[str, ...]) -> str:
    parts = []
    for key in keys:
        value = metrics.get(key)
        if isinstance(value, float):
            parts.append(f"{key}={value:.4f}")
        elif value is not None:
            parts.append(f"{key}={value}")
    return " ".join(parts)
