"""Short clips of people's voices and small crops of their faces, kept by their consent.

A voice print and a face view are numbers in one encoder's space. When an encoder is upgraded
(``./hbp grow --senses``, ``brain/growth/senses.py``), faces can be made again from the day's
archived frames, but the sound it heard is not kept, and a robot camera's sharper frames are
not archived. So, for the people who agreed (the owner, whose decision it was; researchers and
guests who ticked them under version 2 of ``docs/research/consent.md``:
``participants.keeps``), a few seconds of their voice and small crops of their face are kept as
they are, beside the people memory:

    <people>/clips/<pid>/voice/<when>.npz     16 kHz, 16-bit, at most VOICE_SECONDS, VOICE_KEPT of them
    <people>/clips/<pid>/face/<when>.npz      at most FACE_SIDE pixels a side, uint8, FACE_KEPT of them

the newest kept. Nothing is kept for someone without consent, or for someone not yet known by
name. **Withdrawal** deletes a person's clips with their other biometrics (``forget``,
``brain/research/governance.py``); a **trip** holds them back like the rest of a person's
biometrics when the person did not consent to trips (``brain/trip.py``); the nightly **backup**
copies the people memory, clips with it.
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

FOLDER = "clips"
#: A clip of a voice: at most this long, at this rate.
VOICE_SECONDS = 4.0
VOICE_RATE = 16_000
#: Clips and crops kept per person (the newest).
VOICE_KEPT = 8
FACE_KEPT = 16
#: A face crop's largest side, in pixels: the encoders' own input (DINOv2 at 224 px), so the sharpness
#: it is kept for is not lost; a smaller crop is kept as it is.
FACE_SIDE = 224


def _resample(waveform: np.ndarray, rate: int, to: int = VOICE_RATE) -> np.ndarray:
    """``waveform`` at ``to`` samples a second (linear interpolation: enough for a speaker model)."""
    waveform = np.asarray(waveform, np.float32).reshape(-1)
    if int(rate) == to or not len(waveform):
        return waveform
    count = max(1, int(round(len(waveform) * to / float(rate))))
    return np.interp(np.linspace(0, len(waveform) - 1, count), np.arange(len(waveform)), waveform).astype(np.float32)


def _square(image: np.ndarray, side: int = FACE_SIDE) -> np.ndarray:
    """A face crop (``[h, w, 3]`` uint8) at most ``side`` a side (larger ones shrunk, nearest pixel)."""
    image = np.asarray(image, np.uint8)
    if max(image.shape[:2]) <= side:
        return image
    rows = np.clip((np.arange(side) * image.shape[0] / side).astype(int), 0, image.shape[0] - 1)
    cols = np.clip((np.arange(side) * image.shape[1] / side).astype(int), 0, image.shape[1] - 1)
    return image[rows][:, cols]


class Clips:
    """The clips and crops kept beside a people memory (``<people>/clips``)."""

    def __init__(self, people_folder):
        self.root = Path(people_folder) / FOLDER

    def _folder(self, pid: str, kind: str) -> Path:
        return self.root / str(pid) / kind

    def _keep(self, folder: Path, data: dict, kept: int, when: Optional[float]) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        stamp = time.time() if when is None else float(when)
        path = folder / f"{stamp:017.3f}.npz"
        temporary = path.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, **data)
        temporary.replace(path)
        for old in sorted(folder.glob("*.npz"))[:-kept]:
            old.unlink(missing_ok=True)
        return path

    def add_voice(self, pid: str, waveform, rate: int, when: Optional[float] = None) -> Optional[Path]:
        """Keep a few seconds of ``pid``'s voice (the newest ``VOICE_KEPT``). The caller has checked
        consent (``participants.keeps``). None for a clip with no sound."""
        sound = _resample(waveform, rate)[: int(VOICE_SECONDS * VOICE_RATE)]
        if not len(sound) or float(np.abs(sound).max()) < 1e-4:
            return None
        pcm = (np.clip(sound, -1.0, 1.0) * 32767.0).astype(np.int16)
        return self._keep(self._folder(pid, "voice"), {"pcm": pcm, "rate": np.int32(VOICE_RATE)}, VOICE_KEPT, when)

    def add_face(self, pid: str, crop: np.ndarray, when: Optional[float] = None, view: str = "") -> Path:
        """Keep a small crop of ``pid``'s face (the newest ``FACE_KEPT``), with the digest of the view
        it gave (``faces.digest``) so the view can be made again from it."""
        return self._keep(self._folder(pid, "face"), {"image": _square(crop), "view": np.array(view)},
                          FACE_KEPT, when)

    def voices(self, pid: str) -> List[Tuple[np.ndarray, int]]:
        """``pid``'s kept clips, oldest first, as float samples and their rate."""
        out = []
        for path in sorted(self._folder(pid, "voice").glob("*.npz")):
            with np.load(path) as data:
                out.append((data["pcm"].astype(np.float32) / 32767.0, int(data["rate"])))
        return out

    def faces(self, pid: str) -> List[Tuple[np.ndarray, str]]:
        """``pid``'s kept face crops, oldest first, with the digest of the view each gave."""
        out = []
        for path in sorted(self._folder(pid, "face").glob("*.npz")):
            with np.load(path) as data:
                out.append((data["image"], str(data["view"])))
        return out

    def people(self) -> List[str]:
        """Everyone with something kept."""
        return sorted(p.name for p in self.root.iterdir() if p.is_dir()) if self.root.is_dir() else []

    def forget(self, pid: str) -> int:
        """Delete everything kept of ``pid`` (a withdrawal); returns how many files went."""
        folder = self.root / str(pid)
        if not folder.exists():
            return 0
        count = sum(1 for p in folder.rglob("*") if p.is_file())
        shutil.rmtree(folder)
        return count
