"""After the core grew: is it still itself? Checked, not assumed.

Growth (``brain/growth/ops.py``) claims to keep what the brain computes at the moment
it grows and everything it was. These checks hold it to that, on the checkpoint before
and after, the way ``body_change.py`` holds a change of body to it:

* **carried** — every tensor it had is still there (model and slow copy): unchanged, or,
  where it grew wider, with every value it had in place and only new rows or columns
  added; the only new tensors are the grown layers' (and a finer scene grid's gate);
* **autobiography** — every episode it held, in order, and the growth told as growth;
* **identity** — its name, as ``body_change.identity`` reads it;
* **self-predictions** — on moments without a world, its self-system's confidence,
  affect and control, its world model's prediction, its memory and its workspace,
  equal to before within float rounding (``body_change.self_predictions``);
* **memory** — every episode it remembered still found first by what it was.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch

from .body_change import Check, Report, identity, self_predictions

#: Growth sums over more terms (zeros among them), so a result may round differently.
TOLERANCE = 1e-5
#: Where a growth's new tensors may be: a workspace layer (deeper), a finer scene grid's
#: gate (``brain/growth/ops.py``: ``sharpen``).
GROWN = (".workspace.layers.", "visual_cortex.detail")


def _prefix(old: torch.Tensor, new: torch.Tensor) -> bool:
    """``new`` holds ``old`` in its leading slice, grown along some dimensions."""
    if old.dim() != new.dim() or any(o > n for o, n in zip(old.shape, new.shape)):
        return False
    view = new[tuple(slice(0, o) for o in old.shape)]
    return old.dtype == view.dtype and torch.equal(old, view)


def carried(before: dict, after: dict) -> Check:
    """Every tensor it had is still there in the model and slow copy: equal, or widened with
    every old value in its leading slice; any new tensor belongs to a grown part
    (``GROWN``)."""
    kept = widened = 0
    changed, missing, added = [], [], []
    for part in ("model", "target"):
        old, new = before.get(part) or {}, after.get(part) or {}
        for name, tensor in old.items():
            if not torch.is_tensor(tensor):
                continue
            if name not in new:
                missing.append(name)
            elif tensor.shape == new[name].shape:
                if torch.equal(tensor, new[name]):
                    kept += 1
                else:
                    changed.append(name)
            elif _prefix(tensor, new[name]):
                widened += 1
            else:
                changed.append(name)
        added += [n for n in new if n not in old]
    stray = [n for n in added if not any(part in n for part in GROWN)]
    ok = not changed and not missing and not stray
    detail = (f"{kept} tensors identical, {widened} widened with every value in place, "
              f"{len(added)} new (the grown layers')")
    if changed:
        detail += f"; CHANGED: {changed[:4]}"
    if missing:
        detail += f"; MISSING: {missing[:4]}"
    if stray:
        detail += f"; new outside the workspace: {stray[:4]}"
    return Check("carried", ok, detail)


def autobiography(before: dict, after: dict) -> Check:
    """Every episode its autobiography held is still there, in order, and at least one new
    ``growth`` episode tells of the growth."""
    old = list((before.get("self_model") or {}).get("autobiography") or [])
    new = list((after.get("self_model") or {}).get("autobiography") or [])
    kept = new[:len(old)] == old
    told = [e for e in new[len(old):] if e.get("kind") == "growth"]
    ok = kept and bool(told)
    detail = (f"{len(old)} episodes kept in order; told as growth: \"{told[-1]['text'][:90]}\""
              if ok else f"kept in order: {kept}; new: {[e.get('kind') for e in new[len(old):]]}")
    return Check("autobiography", ok, detail)


@torch.no_grad()
def memory(before_store, after_store) -> Check:
    """Every episode the store held is still there, and found first by its own vector: the
    nearest episode the store's search gives is itself, or one exactly as near (an episode
    stored twice, or two with the same vector: a tie, which the search breaks either way)."""
    if before_store is None or after_store is None:
        return Check("memory", True, "no episodic store given: nothing to compare")
    old = {(e.timestamp, e.text) for e in before_store.episodes if e is not None}
    new = {(e.timestamp, e.text) for e in after_store.episodes if e is not None}
    found = 0
    for episode in after_store.episodes:
        if episode is None:
            continue
        own = after_store.vectors[episode.index].float()
        hit = after_store.search(own, top_k=1)
        if not hit:
            continue
        if hit[0].index == episode.index:
            found += 1
            continue
        nearest = after_store.vectors[hit[0].index].float()
        as_near = torch.nn.functional.cosine_similarity(nearest.reshape(1, -1), own.reshape(1, -1)).item()
        found += int(as_near >= 1.0 - 1e-6)                     # a tie with itself
    ok = old <= new and found == len(new)
    return Check("memory", ok, f"{len(old)} episodes before, {len(new)} after, each found first "
                               f"by itself: {found}/{len(new)}; capacity {before_store.capacity:,} -> "
                               f"{after_store.capacity:,}")


def continuity(before: dict, after: dict, before_brain=None, after_brain=None, cfg_before=None,
               cfg_after=None, checkpoint: Optional[Path] = None, store_before=None,
               store_after=None, tolerance: float = TOLERANCE) -> Report:
    """Every check after growth, on the checkpoint payloads ``before`` and ``after``:
    tensors carried, autobiography, name, episodic memory when both stores are given, and
    self-predictions within ``tolerance`` when both brains are given."""
    report = Report()
    report.checks.append(carried(before, after))
    report.checks.append(autobiography(before, after))
    report.checks.append(identity(checkpoint))
    report.checks.append(memory(store_before, store_after))
    if before_brain is not None and after_brain is not None:
        report.checks.append(self_predictions(before_brain, after_brain, cfg_before, cfg_after,
                                              tolerance=tolerance))
    return report


def lines(report: Report):
    """The report as lines for a person, one per check."""
    out = ["Continuity after growth:"]
    for check in report.checks:
        out.append(f"  {'ok ' if check.passed else 'NO '} {check.name}: {check.detail}")
    return out
