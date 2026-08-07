"""Checkpoint loading and saving that survives a long unattended run.

Two separate problems.

**Architecture drift.** As the brain grows, old checkpoints stop matching the current
module exactly. ``load_compatible`` copies every parameter whose name and shape still
match and reports the rest, so growing the brain never hard-crashes and never silently
loads mismatched weights. This is also what makes module-wise pretraining possible.

**Losing everything at hour 400.** A single checkpoint file overwritten in place is one
bad step away from destroying a fortnight of work: if a NaN appears and the next save
succeeds, the last good state is gone. So saves are validated before they are written,
several generations are kept, milestones are copied somewhere they will never be
rotated away, and loading falls back through the generations until one loads.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn


def load_compatible(model: nn.Module, state_dict: Dict[str, torch.Tensor]) -> Tuple[int, List[str], List[str]]:
    """Load matching parameters only.

    Returns (loaded_count, skipped_from_checkpoint, missing_in_checkpoint).
    """
    target = model.state_dict()
    matched: Dict[str, torch.Tensor] = {}
    skipped: List[str] = []
    for name, tensor in state_dict.items():
        if name in target and target[name].shape == tensor.shape:
            matched[name] = tensor
        else:
            skipped.append(name)
    missing = [name for name in target if name not in matched]
    model.load_state_dict(matched, strict=False)
    return len(matched), skipped, missing


def find_corruption(state_dict: Dict[str, torch.Tensor], limit: int = 5) -> List[str]:
    """Names of tensors containing NaN or infinity.

    Checked *before* writing, because the alternative is discovering it after the good
    checkpoint has already been replaced.
    """
    bad: List[str] = []
    for name, tensor in state_dict.items():
        if torch.is_tensor(tensor) and tensor.is_floating_point():
            if tensor.numel() == 0:
                continue
            # min/max are reductions to a scalar, where isfinite(t).all() first
            # allocates a full-size bool tensor — and this runs at peak memory, right
            # after a training step, so on a tight card the check itself is what OOMs.
            # NaN propagates through both reductions and ±Inf is caught by one of them.
            hi, lo = tensor.max(), tensor.min()
            if not (torch.isfinite(hi) and torch.isfinite(lo)):
                bad.append(name)
                if len(bad) >= limit:
                    break
    return bad


def rotate(path: Path, keep: int) -> None:
    """Shift ``brain.pt`` -> ``brain.pt.1`` -> ``brain.pt.2`` …, dropping the oldest."""
    if keep < 1 or not path.exists():
        return
    for generation in range(keep - 1, 0, -1):
        older, newer = path.with_suffix(path.suffix + f".{generation + 1}"), path.with_suffix(
            path.suffix + f".{generation}"
        )
        if newer.exists():
            newer.replace(older)
    path.replace(path.with_suffix(path.suffix + ".1"))


def generations(path: Path) -> List[Path]:
    """Every generation of a checkpoint, newest first."""
    found = [path] if path.exists() else []
    index = 1
    while True:
        candidate = path.with_suffix(path.suffix + f".{index}")
        if not candidate.exists():
            break
        found.append(candidate)
        index += 1
    return found


def free_gigabytes(path: Path) -> float:
    target = path.parent if path.parent.exists() else Path.cwd()
    return shutil.disk_usage(target).free / 2**30


def safe_save(
    payload: dict,
    path: Union[str, Path],
    keep: int = 3,
    milestone: Optional[Union[str, Path]] = None,
    model_key: str = "model",
) -> dict:
    """Validate, rotate, then write atomically.

    Refuses to overwrite a good checkpoint with a corrupt one — the single most
    valuable thing this function does over a run measured in weeks.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    corrupt = find_corruption(payload.get(model_key, {}))
    if corrupt:
        return {
            "saved": False,
            "reason": "non-finite weights",
            "tensors": corrupt,
            "path": str(path),
        }

    # A partial write from a full disk is a corrupt checkpoint; refuse early instead.
    needed = sum(
        t.numel() * t.element_size()
        for t in payload.get(model_key, {}).values()
        if torch.is_tensor(t)
    ) / 2**30
    available = free_gigabytes(path)
    if available < needed * 1.5 + 1.0:
        return {
            "saved": False,
            "reason": f"only {available:.1f} GiB free, need ~{needed * 1.5 + 1:.1f}",
            "path": str(path),
        }

    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    rotate(path, keep)
    temporary.replace(path)

    result = {"saved": True, "path": str(path), "generations": len(generations(path))}
    if milestone is not None:
        # Milestones live outside the rotation, so finishing a stage is permanent
        # however many times the rotating checkpoints turn over afterwards.
        milestone = Path(milestone)
        milestone.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, milestone)
        result["milestone"] = str(milestone)
    return result


def load_newest_valid(path: Union[str, Path], map_location="cpu") -> Tuple[Optional[dict], Path]:
    """Load the newest generation that actually loads, falling back through them.

    A truncated or corrupt newest file costs one generation rather than the run.
    """
    path = Path(path)
    for candidate in generations(path):
        try:
            payload = torch.load(candidate, map_location=map_location, weights_only=False)
            if find_corruption(payload.get("model", {})):
                print(f"  {candidate.name}: non-finite weights, trying the previous generation")
                continue
            return payload, candidate
        except Exception as error:
            print(f"  {candidate.name}: unreadable ({type(error).__name__}), trying the previous")
    return None, path
