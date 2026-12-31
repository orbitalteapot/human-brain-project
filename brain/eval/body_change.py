"""After a change of body: is it still itself? Checked, not assumed.

``change_body`` (``brain/embodiment/change_body.py``) claims that moving to another body
keeps who the being is. These checks hold it to that, on the checkpoint before and after
(and after the adaptation phase, which trains only the body's own parameters):

* **carried** — every tensor that is not the body's (model and EMA copy) is byte for
  byte what it was; the only ones missing are a lost sense's, listed;
* **identity** — it still has its name (``<checkpoint>.identity.json``: the name, who
  gave it), and its autobiography still holds every episode it held, in order — its
  naming among them — with one new ``body`` episode at the end that says it moved;
* **memory** — its life memory (``people/``, ``lifelog/`` beside its mind state) is
  untouched, file for file; it still recognises its owner and every person it knows by
  name, and by how they looked to it;
* **self-predictions where the body did not matter** — on moments without a world
  (reading, thinking, recalling episodes from a store), its self-system's confidence,
  affect and control, its world model's prediction and its memory are exactly what they
  were: its self-model is as calibrated as it was wherever the body plays no part;
* **dropped and recovered** — where the body did matter (agency, body ownership, the
  forward model's error on its own body, ``adaptation.measure``): the value before the
  change, right after, and after adapting, each against chance.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch


@dataclass
class Check:
    """One check's outcome: its name, whether it passed, and what it found."""

    name: str
    passed: bool
    detail: str


@dataclass
class Report:
    """Every check after a change of body, with what dropped at the change and what adapting
    brought back (informational: they do not decide ``passed``)."""

    checks: List[Check] = field(default_factory=list)
    dropped: List[str] = field(default_factory=list)
    recovered: List[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        """Whether every check passed."""
        return all(c.passed for c in self.checks)

    def check(self, name: str) -> Optional[Check]:
        """The check called ``name``, or ``None`` when it was not run."""
        return next((c for c in self.checks if c.name == name), None)


def _body_specific(name: str) -> bool:
    from ..embodiment.adaptation import body_specific

    return body_specific(name[len("modules_."):] if name.startswith("modules_.") else name)


# ------------------------------------------------------------------ weights
def carried(before: dict, after: dict) -> Check:
    """Every non-body tensor of the model and the EMA copy, byte for byte. With a sense
    lost, its tensors are gone (``change_modalities`` says which): listed, not failed."""
    lost = list(((after.get("body_history") or [{}])[-1].get("senses") or {}).get("lost") or [])
    changed, missing, compared = [], [], 0
    for part in ("model", "target"):
        old, new = before.get(part) or {}, after.get(part) or {}
        for name, tensor in old.items():
            if _body_specific(name) or not torch.is_tensor(tensor):
                continue
            if name not in new:
                missing.append(name)
                continue
            compared += 1
            other = new[name]
            if tensor.shape != other.shape or tensor.dtype != other.dtype \
                    or not torch.equal(tensor, other):
                changed.append(name)
    ok = not changed and (not missing or bool(lost))
    detail = f"{compared} non-body tensors identical (model and EMA copy)" if not changed else \
        f"CHANGED: {changed[:5]}{'...' if len(changed) > 5 else ''}"
    if missing:
        detail += (f"; {len(missing)} dropped with the senses it lost ({', '.join(lost)})" if lost
                   else f"; MISSING: {missing[:5]}")
    return Check("carried", ok, detail)


# ------------------------------------------------------------------ identity
def autobiography(before: dict, after: dict) -> Check:
    """Every episode its autobiography held is still there, in order, and exactly one new
    ``body`` episode at the end records the change (as data: ``change_body.change_line``)."""
    old = list((before.get("self_model") or {}).get("autobiography") or [])
    new = list((after.get("self_model") or {}).get("autobiography") or [])
    kept = new[:len(old)] == old
    added = new[len(old):]
    told = (len(added) == 1 and added[0].get("kind") == "body"
            and added[0].get("text", "").startswith("body change: "))
    named = [e for e in old if e.get("kind") == "name"]
    detail = (f"{len(old)} episodes kept in order ({len(named)} of its naming); one new: "
              f"\"{added[0]['text'][:90]}...\"" if kept and told else
              f"kept in order: {kept}; new episodes: {[e.get('kind') for e in added]}")
    return Check("autobiography", kept and told, detail)


def identity(source: Optional[Path], target: Optional[Path] = None) -> Check:
    """Its name beside the checkpoint, before and after (``Identity``)."""
    from ..embodiment.identity import Identity

    if source is None:
        return Check("identity", True, "no checkpoint path: nothing to compare")
    before = Identity.load(source) if Identity.path_for(source).exists() else None
    after_path = target or source
    after = Identity.load(after_path) if Identity.path_for(after_path).exists() else None
    if before is None:
        return Check("identity", after is None or not after.name,
                     "it has no name yet (none was given before the change)")
    same = after is not None and after.name == before.name and \
        [n.name for n in after.history] == [n.name for n in before.history]
    return Check("identity", same, f"its name is {after.name if after else None} "
                                   f"(was {before.name}; given by "
                                   f"{before.history[-1].given_by if before.history else '?'})")


# ------------------------------------------------------------------ memory
def fingerprint(directory: Optional[Path]) -> Optional[str]:
    """One digest of every file under ``directory`` (names and bytes)."""
    if directory is None or not Path(directory).exists():
        return None
    digest = hashlib.sha256()
    for path in sorted(p for p in Path(directory).rglob("*") if p.is_file()):
        digest.update(str(path.relative_to(directory)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def memory_check(directory: Optional[Path], before: Optional[str] = None) -> Check:
    """Its people and lifelog: untouched, and it still knows who everyone is."""
    if directory is None or not Path(directory).exists():
        return Check("memory", True, "no life memory given: nothing to compare")
    directory = Path(directory)
    now = fingerprint(directory)
    untouched = before is None or before == now
    from ..memory.people import PeopleMemory

    people = PeopleMemory.load(directory / "people") if (directory / "people").exists() \
        else PeopleMemory()
    by_name, by_look = [], []
    for person in people:
        if person.name:
            found = people.identify(name=person.name).person
            by_name.append(found is not None and found.pid == person.pid)
        bank = people.banks.get(person.pid, {})
        if "world" in bank and len(bank["world"]):
            found = people.identify(cues={"world": bank["world"][0]}).person
            by_look.append(found is not None and found.pid == person.pid)
    owner = people.owner
    found_owner = people.identify(name=owner.name).person if owner is not None else None
    owner_known = owner is None or (found_owner is not None and found_owner.pid == owner.pid)
    ok = untouched and all(by_name) and all(by_look) and owner_known
    return Check("memory", ok,
                 f"files {'untouched' if untouched else 'CHANGED'}; {len(people)} people, "
                 f"{sum(by_name)}/{len(by_name)} recognised by name, "
                 f"{sum(by_look)}/{len(by_look)} by how they looked"
                 + (f"; its owner {owner.name} known" if owner is not None else ""))


# --------------------------------------------------------- self-predictions
@torch.no_grad()
def self_predictions(before_brain, after_brain, cfg_before, cfg_after, probes: int = 4,
                     seed: int = 0, tolerance: float = 0.0) -> Check:
    """On moments without a world, what its self predicts of itself is unchanged
    (exactly, or within ``tolerance``: growth that sums over more terms, of which the new
    ones are zeros, may round differently, ``brain/eval/growth.py``)."""
    from .. import modalities
    from ..config import MODALITIES

    # Moments without a world read the streams (text, hearing, sight); a body's own senses
    # (the scene, depth) are not read here, so a body gaining depth is still compared.
    def streams(cfg):
        return tuple(m for m in modalities.present(cfg) if m in MODALITIES)

    if streams(cfg_before) != streams(cfg_after):
        return Check("self-predictions", True,
                     "its senses changed with the body: compared nowhere (each brain reads "
                     "different streams)")
    keys = ("confidence", "valence", "arousal", "control", "predicted_next", "memory",
            "workspace")
    generator = torch.Generator().manual_seed(seed)
    worst = 0.0
    modes = (before_brain.training, after_brain.training)
    before_brain.eval()
    after_brain.eval()
    cfg = cfg_before
    for _ in range(probes):
        batch = 2
        inputs = dict(
            text=torch.randint(1, 250, (batch, cfg.text_tokens), generator=generator),
            sensors=torch.zeros(batch, cfg.sensor_dim),
            telemetry=torch.rand(batch, cfg.telemetry_dim, generator=generator),
            drives=torch.rand(batch, cfg.drive_dim, generator=generator),
            age_fraction=torch.full((batch, 1), 0.3), language_gate=torch.ones(batch, 1),
            video=(torch.rand(batch, cfg.video_frames, 3, cfg.image_size, cfg.image_size,
                              generator=generator) if modalities.sees(cfg) else None),
            audio=(torch.randn(batch, cfg.audio_samples, generator=generator) * 0.1
                   if modalities.hears(cfg) else None),
            decode_visual=False, mask_audio=False,
            # recall from a store of episodes: what it remembers is found the same way
            episodic_store=torch.randn(32, cfg.model_dim, generator=generator))
        a = before_brain.think(**inputs)
        b = after_brain.think(**inputs)
        for key in keys:
            if key in a and key in b:
                worst = max(worst, float((a[key].float() - b[key].float()).abs().max()))
    before_brain.train(modes[0])
    after_brain.train(modes[1])
    ok = worst <= tolerance
    return Check("self-predictions", ok,
                 f"confidence, affect, control, prediction, memory (recall included) and "
                 f"workspace on {probes} moments without a world: largest difference "
                 f"{worst:.2e}")


# ------------------------------------------------------------- the body's part
def drop_and_recovery(rows: Sequence[Dict[str, float]]):
    """What fell with the change and what came back, from ``adaptation.curve`` rows
    (step -1 before, 0 right after, then adaptation steps)."""
    before = next((r for r in rows if r.get("step") == -1.0), None)
    after = next((r for r in rows if r.get("step") == 0.0), None)
    last = rows[-1] if rows and rows[-1].get("step", 0) > 0 else None
    dropped, recovered = [], []
    if before is None or after is None:
        return dropped, recovered
    for key, label, higher in (("agency_auroc", "agency (AUROC, chance 0.5)", True),
                               ("ownership_ratio", "body ownership (error ratio, chance 1.0)", True),
                               ("own_error", "forward model's error on its own body", False)):
        b, a = before[key], after[key]
        worse = a < b if higher else a > b
        if worse:
            dropped.append(f"{label}: {b:.3f} -> {a:.3f}")
            if last is not None:
                end = last[key]
                back = end >= b if higher else end <= b
                recovered.append(f"{label}: {a:.3f} -> {end:.3f} after {int(last['step'])} steps "
                                 f"({'back to or past' if back else 'short of'} {b:.3f})")
    return dropped, recovered


def continuity(before: dict, after: dict, before_brain=None, after_brain=None,
               cfg_before=None, cfg_after=None, checkpoint: Optional[Path] = None,
               target: Optional[Path] = None, memory: Optional[Path] = None,
               memory_before: Optional[str] = None, curve: Sequence[Dict[str, float]] = ()
               ) -> Report:
    """Every check, on the checkpoint payloads ``before`` and ``after``: tensors carried,
    autobiography, name, life memory (against its fingerprint ``memory_before``),
    self-predictions when both brains are given, and the drop and recovery read from the
    adaptation ``curve``."""
    report = Report()
    report.checks.append(carried(before, after))
    report.checks.append(autobiography(before, after))
    report.checks.append(identity(checkpoint, target))
    report.checks.append(memory_check(memory, memory_before))
    if before_brain is not None and after_brain is not None:
        report.checks.append(self_predictions(before_brain, after_brain, cfg_before, cfg_after))
    report.dropped, report.recovered = drop_and_recovery(list(curve))
    return report


def lines(report: Report) -> List[str]:
    """The report as lines for a person: each check, then what dropped and what came back."""
    out = ["Continuity after the change of body:"]
    for check in report.checks:
        out.append(f"  {'ok ' if check.passed else 'NO '} {check.name}: {check.detail}")
    if report.dropped:
        out.append("  dropped with the change: " + "; ".join(report.dropped))
    if report.recovered:
        out.append("  recovered by adapting: " + "; ".join(report.recovered))
    return out
