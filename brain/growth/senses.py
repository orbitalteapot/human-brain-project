"""Upgraded senses without forgetting faces and voices (``./hbp grow --senses``).

Its senses are borrowed, frozen encoders (DINOv2 for sight, Whisper's encoder for hearing,
WavLM for voice prints: ``brain/regions/frozen.py``). A bigger machine can serve bigger ones
(``spark-max`` sees through DINOv2-L), but an encoder is a feature space, and two things of the
being live in its sight's space:

* **what its visual pathway expects**: every weight above the encoder was trained on its
  features. A **bridge** (``fit_bridge``) maps the new encoder's features to what the old one
  gave for the same frames — fitted on paired features of the being's own archived frames
  (``docs/data.md``: H.264, kept for good) — so at the switch it sees nearly as before; how near
  is measured on frames held out of the fit, and the continuity battery judges the switch like
  any step (``brain/eval/continuity_of_self.py``): past what an ordinary night changes, undone.
  A linear map cannot make two encoders one, so the switch is near, not exact; where it is not
  near enough the old encoder keeps serving until it is (both run on the feature host, and the
  bridge is refitted on more frames).
* **the people it knows by face**: a face view is kept in its encoder's space
  (``face:<fingerprint>``; two encoders' views are never compared). Each kept view was seen at a
  time and place in its eye's frame (``memory/faces.Sightings``), so it is **made again**
  (``reembed_faces``): the frame found in the archive, cropped where the face was, checked by
  the old encoder (the crop must give back the very view kept, or the frame is not the one), and
  seen through the new encoder. The old space's views stay beside the new ones until every
  view is made again, so nobody is forgotten meanwhile; the face threshold is calibrated again
  on the new views (genuine against impostor, each left out in turn).

**Voices are made again from clips kept by consent.** The sound it hears is not kept, but the
owner decided that short clips of enrolled people's voices are, for the owner and for anyone who
ticked them under version 2 of the consent text (``memory/clips.py``): a new speaker model's
prints are made from them (``reembed_voices``). Anyone without clips is recognised by their old
print while the old speaker model serves, and enrolled again by speaking. A robot camera's
sharper face crops, kept the same way, give its face views back where the archive cannot.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

#: A frame is the one a view was seen in when the old encoder gives back the view kept at least
#: this near (cosine): the same crop of the same frame gives it back to rounding, its H.264 copy
#: nearly (41-44 dB, docs/data.md).
SAME_VIEW = 0.95
#: Ticks either side of a sighting's time looked at for its frame.
NEAR = 1
#: Frames of the archive a bridge is fitted on at most, and the share held out to measure it.
BRIDGE_FRAMES = 2000
HELD_OUT = 0.2
#: The ridge on a bridge's least squares (relative to the features' scale).
RIDGE = 1e-3


# ------------------------------------------------------------------ the archive's frames
def stretches(root: Path) -> List[Dict[str, object]]:
    """Every archived stretch (``brain/embodiment/day_frames.py``'s index lines): its segment
    file, its first frame there, its frames, and the times it spans (``t0``, ``t1``)."""
    from ..embodiment.day_frames import days

    out = []
    for day in days(Path(root)):
        for entry in day.entries():
            for stretch in entry.get("stretches", []):
                out.append({"segment": day.folder / str(entry["segment"]), "first": int(stretch.get("first", 0)),
                            "frames": int(stretch.get("frames", 0)), "t0": float(stretch.get("t0", 0.0)),
                            "t1": float(stretch.get("t1", 0.0))})
    return out


def frames_near(held: Sequence[Dict[str, object]], t: float, near: int = NEAR) -> List[Tuple[Path, int]]:
    """``(segment, position)`` of the archived frames within ``near`` ticks of time ``t``."""
    from ..embodiment.day_frames import FPS

    tick = 1.0 / FPS
    out = []
    for stretch in held:
        if not stretch["t0"] - tick <= t <= stretch["t1"] + tick:
            continue
        index = int(round((t - stretch["t0"]) / tick)) - 1
        for j in range(index - near, index + near + 1):
            if 0 <= j < stretch["frames"]:
                out.append((stretch["segment"], stretch["first"] + j))
    return out


def decoded(wanted: Sequence[Tuple[Path, int]]) -> Dict[Tuple[Path, int], np.ndarray]:
    """The frames ``wanted`` (``[H, W, 3]`` uint8), each segment decoded once, in order."""
    from ..embodiment.day_frames import decode

    by_segment: Dict[Path, set] = {}
    for segment, position in wanted:
        by_segment.setdefault(segment, set()).add(position)
    out = {}
    for segment, positions in by_segment.items():
        last = max(positions)
        for position, frame in enumerate(decode(segment)):
            if position in positions:
                out[(segment, position)] = frame
            if position >= last:
                break
    return out


# ------------------------------------------------------------------ faces made again
@dataclasses.dataclass
class Remade:
    """What making the face views again did: views made in the new space, views whose frame
    was not found or did not give back the view (kept in the old space only), per person."""

    made: int = 0
    not_found: int = 0
    not_same: int = 0
    sharper: int = 0                       # seen in a sharper camera frame than the archive holds
    people: Dict[str, int] = dataclasses.field(default_factory=dict)
    space: str = ""

    def words(self) -> str:
        """In a sentence for the owner."""
        missed = self.not_found + self.not_same + self.sharper
        return (f"{self.made} face views made again in {self.space} for {len(self.people)} people"
                + (f"; {missed} not ({self.not_found} frames not in the archive, {self.not_same} that did "
                   f"not give the view back, {self.sharper} from a sharper camera): those people keep "
                   f"their old views until they are seen again" if missed else ""))


def reembed_faces(people, root: Path, old: Callable[[np.ndarray], Tuple[str, np.ndarray]],
                  new: Callable[[np.ndarray], Tuple[str, np.ndarray]], space: Optional[str] = None,
                  folder: Optional[Path] = None, same: float = SAME_VIEW) -> Remade:
    """Every face view ``people`` keeps in the old encoder's space (``space``: the one ``old`` gives,
    by default) made again through ``new`` from the frame it was seen in (``root``: the day archive;
    ``folder``: the people memory's, where its sightings are). ``old``/``new``: a crop to
    ``(cue, unit view)`` (``faces.embed_with`` of a built encoder). The old views stay; the face
    threshold is calibrated again on the new ones."""
    from ..memory.faces import Sightings, crop, digest

    from ..memory.clips import Clips

    folder = Path(folder or people.root)
    seen = {row["view"]: row for row in Sightings(folder).rows()}
    clips = Clips(folder)
    crops = {(pid, view): image for pid in clips.people() for image, view in clips.faces(pid)}
    held = stretches(root)
    report = Remade()
    plan: List[Tuple[str, str, np.ndarray, Dict[str, object], List[Tuple[Path, int]]]] = []
    for pid, bank in people.banks.items():
        for cue, rows in list(bank.items()):
            if not cue.startswith("face:") or (space is not None and cue != space):
                continue
            for row in rows:
                sighting = seen.get(digest(row))
                if sighting is not None and sighting.get("full"):
                    # Seen through a robot's sharper camera: its crop, if it was kept by consent.
                    crop_kept = crops.get((pid, digest(row)))
                    if crop_kept is None:
                        report.sharper += 1
                        continue
                    plan.append((pid, cue, row, sighting, [("crop", crop_kept)]))
                    continue
                if sighting is None:
                    report.not_found += 1
                    continue
                near = frames_near(held, float(sighting["t"]))
                if not near:
                    report.not_found += 1
                    continue
                plan.append((pid, cue, row, sighting, near))
    frames = decoded([f for *_, near in plan for f in near if f[0] != "crop"])
    made: Dict[str, Dict[str, List[np.ndarray]]] = {}
    new_cue = ""
    for pid, _cue, row, sighting, near in plan:
        best, best_image = -1.0, None
        for key in near:
            if key[0] == "crop":                       # a kept crop: the image itself
                image = key[1]
            else:
                frame = frames.get(key)
                image = crop(frame, sighting["box"]) if frame is not None else None
            if image is None:
                continue
            _, view = old(image)
            score = float(np.dot(view, np.asarray(row, np.float32)))
            if score > best:
                best, best_image = score, image
        if best_image is None or best < same:
            report.not_same += 1
            continue
        new_cue, view = new(best_image)
        made.setdefault(pid, {}).setdefault(new_cue, []).append(view.astype(np.float32))
        report.made += 1
        report.people[pid] = report.people.get(pid, 0) + 1
    report.space = new_cue
    for pid, cues in made.items():
        person = people.people.get(pid)
        for cue, views in cues.items():
            bank = people.banks.setdefault(pid, {})
            stacked = np.stack(views)
            bank[cue] = stacked if cue not in bank else np.concatenate([bank[cue], stacked])
            if person is not None and any(c.startswith("face:") for c in person.faces_met) \
                    and cue not in person.faces_met:
                person.faces_met = person.faces_met + [cue]
    if new_cue:
        recalibrate(people, new_cue)
    return report


def reembed_voices(people, folder: Path, new: Callable[[np.ndarray, int], Optional[Tuple[str, np.ndarray]]]
                   ) -> Dict[str, int]:
    """Every person's voice print made again in a new speaker model's space from the clips of their
    voice kept by their consent (``memory/clips.py``): ``new`` a waveform and its rate to ``(cue,
    embedding)`` (``voiceprint.embed_with`` of a built speaker encoder). Each clip is a meeting's
    view, by when it was kept. Returns clips used per person; people without clips are enrolled
    again by speaking."""
    from ..memory.clips import Clips

    clips = Clips(folder)
    used: Dict[str, int] = {}
    for pid in clips.people():
        if pid not in people.people:
            continue
        paths = sorted((clips.root / pid / "voice").glob("*.npz"))
        for path, (waveform, rate) in zip(paths, clips.voices(pid)):
            found = new(waveform, rate)
            if found is None:
                continue
            cue, embedding = found
            people.prints.add(cue, pid, embedding, float(path.stem))
            used[pid] = used.get(pid, 0) + 1
    return used


def recalibrate(people, cue: str) -> int:
    """The face threshold calibrated again on ``cue``'s views: each view left out in turn, its
    best similarity to its own person's other views (genuine) and to everyone else's (impostor).
    Returns how many genuine scores it kept."""
    from ..memory.people import similarities

    calibration = people.calibration_for(cue)
    genuine, impostor = [], []
    for pid, bank in people.banks.items():
        rows = bank.get(cue)
        if rows is None or len(rows) < 2:
            continue
        for index in range(len(rows)):
            rest = np.delete(rows, index, axis=0)
            genuine.append(float(similarities(cue, rows[index], rest).max()))
            for other, theirs in people.banks.items():
                if other != pid and cue in theirs and len(theirs[cue]):
                    impostor.append(float(similarities(cue, rows[index], theirs[cue]).max()))
    if genuine and impostor:
        calibration.genuine.clear()
        calibration.impostor.clear()
        calibration.record(genuine, impostor)
    return len(genuine)


# ------------------------------------------------------------------ the bridge
class FeatureBridge(nn.Module):
    """New encoder features to the old encoder's space: ``old ≈ new @ weight.T + bias``, frozen,
    applied where its features enter the brain, so everything above the encoder sees what it was
    trained on. ``error`` is its measured error on frames held out of its fit (relative: the
    residual's norm over the old features' spread)."""

    def __init__(self, new_width: int, old_width: int):
        super().__init__()
        self.linear = nn.Linear(new_width, old_width)
        self.linear.requires_grad_(False)
        self.register_buffer("error", torch.zeros(()))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """``[..., new_width]`` -> ``[..., old_width]`` in the input's dtype."""
        return self.linear(features.float()).to(features.dtype)

    def bridge(self, features: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """A sense's feature dict (``patches``, ``cls``) in the old space."""
        return {k: (self(v) if torch.is_tensor(v) and k in ("patches", "cls") else v)
                for k, v in features.items()}


def fit_bridge(new: torch.Tensor, old: torch.Tensor, held_out: float = HELD_OUT, ridge: float = RIDGE,
               seed: int = 0) -> FeatureBridge:
    """A bridge fitted by ridge least squares on paired features of the same frames (``new``
    ``[n, d_new]``, ``old`` ``[n, d_old]``: patch and class tokens alike), ``held_out`` of the
    pairs kept out of the fit to measure it (``FeatureBridge.error``)."""
    new, old = new.double().reshape(-1, new.shape[-1]), old.double().reshape(-1, old.shape[-1])
    order = torch.randperm(new.shape[0], generator=torch.Generator().manual_seed(seed))
    cut = max(1, int(round(new.shape[0] * (1.0 - held_out))))
    fit, test = order[:cut], order[cut:] if cut < new.shape[0] else order[:cut]
    x = torch.cat([new[fit], torch.ones(len(fit), 1, dtype=new.dtype)], dim=1)
    scale = float(x.pow(2).mean())
    gram = x.T @ x + ridge * scale * len(fit) * torch.eye(x.shape[1], dtype=x.dtype)
    solution = torch.linalg.solve(gram, x.T @ old[fit])               # [d_new + 1, d_old]
    bridge = FeatureBridge(new.shape[1], old.shape[1])
    with torch.no_grad():
        bridge.linear.weight.copy_(solution[:-1].T.float())
        bridge.linear.bias.copy_(solution[-1].float())
        predicted = new[test].float() @ bridge.linear.weight.T + bridge.linear.bias
        spread = (old[test].float() - old[fit].float().mean(0)).norm()
        bridge.error.fill_(float((predicted - old[test].float()).norm() / max(float(spread), 1e-12)))
    return bridge


def paired_features(frames: Iterator[np.ndarray], old_encoder, new_encoder, limit: int = BRIDGE_FRAMES
                    ) -> Tuple[torch.Tensor, torch.Tensor]:
    """The old and the new encoder's features (``patches`` and ``cls``, each a row) of the same
    frames (``[H, W, 3]`` uint8), at most ``limit`` of them."""
    olds, news = [], []
    for count, frame in enumerate(frames):
        if count >= limit:
            break
        pixels = torch.from_numpy(np.ascontiguousarray(frame)).permute(2, 0, 1).float().div(255.0)[None, None]
        a, b = old_encoder(pixels), new_encoder(pixels)
        olds.append(torch.cat([a["patches"].reshape(-1, a["patches"].shape[-1]),
                               a["cls"].reshape(-1, a["cls"].shape[-1])]).float())
        news.append(torch.cat([b["patches"].reshape(-1, b["patches"].shape[-1]),
                               b["cls"].reshape(-1, b["cls"].shape[-1])]).float())
    if not olds:
        raise ValueError("no frames to pair the encoders on")
    return torch.cat(news), torch.cat(olds)


def archived_frames(root: Path, every: int = 25) -> Iterator[np.ndarray]:
    """Frames of the day archive, one every ``every`` (5 s at five a second), oldest day first."""
    from ..embodiment.day_frames import decode, days

    for day in days(Path(root)):
        for entry in day.entries():
            for position, frame in enumerate(decode(day.folder / str(entry["segment"]))):
                if position % every == 0:
                    yield frame


# ------------------------------------------------------------------ the plan
def plan(cfg, to: str) -> Dict[str, object]:
    """What ``./hbp grow --senses TO`` would change (``TO``: a preset, or a vision encoder's name),
    what is kept and how, and what cannot be: in words, item by item."""
    from ..config import PRESETS, Config, apply_preset

    target = dataclasses.asdict(apply_preset(Config(), to)) if to in PRESETS else {"vision_encoder": to}
    lines: List[str] = []
    changes = {}
    for field, sense in (("vision_encoder", "sight"), ("hearing_encoder", "hearing"),
                         ("speaker_encoder", "voice prints")):
        now, then = str(getattr(cfg, field, "") or ""), str(target.get(field, getattr(cfg, field, "")) or "")
        if now == then:
            lines.append(f"{sense}: {now or 'none'} stays")
            continue
        changes[field] = then
        if field == "vision_encoder":
            lines.append(f"sight: {now} -> {then}: a bridge fitted on its archived frames carries its visual "
                         f"pathway across (its error measured on held-out frames); every face view it keeps "
                         f"is made again from the frame it was seen in, the old views kept until then")
        elif field == "hearing_encoder":
            lines.append(f"hearing: {now} -> {then}: a bridge as for sight, fitted on sound it hears from now "
                         f"on (no sound is kept to fit it on), the old encoder serving until then")
        else:
            lines.append(f"voice prints: {now} -> {then}: made again from the short clips of their voices kept "
                         f"by their consent (memory/clips.py); anyone without clips keeps their old print while "
                         f"the old model serves and is enrolled again by speaking")
    return {"to": to, "changes": changes, "lines": lines}


# ------------------------------------------------------------------ the switch
@dataclasses.dataclass
class Switched:
    """A switch of its eyes' encoder that can be taken back: the bridge it sees through, the
    faces made again, and how to undo both."""

    detail: str
    bridge: FeatureBridge
    faces: Remade
    undo: Callable[[], None]
    undone: bool = False

    def take_back(self) -> None:
        """Its old eyes again: the config, no bridge, the new space's face views gone. Once."""
        if not self.undone:
            self.undo()
            self.undone = True


def switch_sight(trainer, to: str, root: Path, people, old_encoder, new_encoder,
                 frames: Optional[Iterator[np.ndarray]] = None, folder: Optional[Path] = None) -> Switched:
    """The brain sees through ``to`` from now on: a bridge fitted on paired features of its archived
    frames (``root``) carries the new features to its visual pathway's space, and every face view it
    keeps is made again through the new encoder; the old views stay. ``old_encoder``/``new_encoder``:
    built ``VisionEncoder``s (``frozen.VisionEncoder.build``). Take it under the continuity battery
    (``continuity_of_self.guarded``), which undoes it if it did not stay itself."""
    from ..memory.faces import embed_with

    cfg = trainer.cfg
    before = (cfg.vision_encoder, getattr(cfg, "vision_bridge", ""))
    news, olds = paired_features(frames if frames is not None else archived_frames(root),
                                 old_encoder, new_encoder)
    bridge = fit_bridge(news, olds)
    remade = reembed_faces(people, root, lambda image: embed_with(old_encoder, image),
                           lambda image: embed_with(new_encoder, image), folder=folder)
    models = [trainer.model]
    device = next(trainer.model.parameters()).device
    for model in models:
        model.vision_bridge = copy_of(bridge).to(device)
    cfg.vision_encoder = to
    cfg.vision_bridge = f"{bridge.linear.in_features}>{bridge.linear.out_features}"
    added = {pid: [c for c in bank if c == remade.space] for pid, bank in people.banks.items()}

    def undo() -> None:
        cfg.vision_encoder, cfg.vision_bridge = before
        for model in models:
            model.vision_bridge = None
        for pid, cues in added.items():
            for cue in cues:
                people.banks.get(pid, {}).pop(cue, None)
            person = people.people.get(pid)
            if person is not None:
                person.faces_met = [c for c in person.faces_met if c != remade.space]
    detail = (f"its eyes now {to}, through a bridge whose error on held-out frames is "
              f"{float(bridge.error):.3f}; {remade.words()}")
    return Switched(detail, bridge, remade, undo)


@dataclasses.dataclass
class Revoiced:
    """Voice prints made again in a new speaker model's space, which can be taken back."""

    detail: str
    used: Dict[str, int]
    undo: Callable[[], None]
    undone: bool = False

    def take_back(self) -> None:
        """Its old speaker model again, the new space's prints gone. Once."""
        if not self.undone:
            self.undo()
            self.undone = True


def switch_voices(cfg, to: str, people, folder: Path, new_encoder) -> Revoiced:
    """Its voice prints from now on in ``to``'s space (``new_encoder``: a built ``SpeakerEncoder``),
    made again from the clips of voices kept by consent (``reembed_voices``); the old prints stay,
    for anyone without clips, until they speak to it again. No weight of the brain changes."""
    from ..memory.voiceprint import cue_for, embed_with

    before = getattr(cfg, "speaker_encoder", "")
    cue = cue_for(new_encoder.digest())
    had = cue in people.prints.prints
    used = reembed_voices(people, folder, lambda waveform, rate: embed_with(new_encoder, waveform, rate))
    cfg.speaker_encoder = to
    others = sorted(p.pid for p in people if p.pid not in used and any(
        p.pid in table for c, table in people.prints.prints.items() if c != cue))

    def undo() -> None:
        cfg.speaker_encoder = before
        if not had:
            people.prints.prints.pop(cue, None)
            people.prints.calibration.pop(cue, None)
    detail = (f"its voice prints now {to}: made again for {len(used)} people from {sum(used.values())} clips"
              + (f"; {len(others)} without clips keep their old prints until they speak to it" if others else ""))
    return Revoiced(detail, used, undo)


def copy_of(bridge: FeatureBridge) -> FeatureBridge:
    """A bridge of the same weights (one a brain)."""
    made = FeatureBridge(bridge.linear.in_features, bridge.linear.out_features)
    made.load_state_dict(bridge.state_dict())
    return made
