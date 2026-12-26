"""Faces from its own eyes: who someone is by the look of their face.

The people memory takes a ``face:<width>`` cue (``brain/memory/people.py``): a face in a
stable feature space. This is where the life gets one. When it sees a person whose face
is turned towards it, the world says where that face is in its view (``Seen.face``: the
reference world and the realistic world from where each body's head is; a robot from its
detector's face box, checked against the camera's depth, ``world/robot/perception.py``).
The life crops the eye's own frame there — the view at its full resolution (448 px a side
at the presets that borrow vision), or a robot camera's frame where it is sharper than the
view (``Observation.full_view``, set by the robot's bridge in this process), never the
encoder's resized input — resizes the crop to the encoder's input size (``frozen.fit``:
what the encoder would do itself) and asks the **borrowed vision encoder** for the crop's
features — DINOv2, frozen, on the feature hosts (the GPU PC), the same function that sees
everything else it sees, reached the way its senses and its voice prints are
(``Brain.feature_source``: ``HostFeatures``, or this machine only with
``--encode-on-coordinator``). The crop's class token, unit length, is the face cue; the
encoder's weights' fingerprint names its space (``face:<fingerprint>``, as a voice print's
is ``speaker:<fingerprint>``), so views from two encoders (DINOv2-B and spark-max's
DINOv2-L, or a stand-in) are never compared.

**Why the borrowed vision encoder, not a face model** (the owner's rule: no new model and
no files from random sites; a dedicated face model only if this clearly fails, and then
only from its makers' official repository under a licence that allows this use): the
household is a handful of people, and DINOv2 is already on the GPU PC. Whether it tells
the world's faces apart is measured, not assumed: ``scripts/measure_faces.py`` renders
each person's face from several distances, angles and lights and reports identification
and false-match rates through this very path (``docs/people.md``, "Faces").

What a face cue is worth is the people memory's to judge, as for every cue: its threshold
is calibrated on the people it has actually met (genuine against impostor similarities),
so faces that look alike to the encoder soon count for little, and a wrong face never
outweighs a name.

**When there is no face cue** (said once, like the voice prints' fallback): no view, no
face in it (a person seen from behind, in a mirror, lying down), a face too small to make
out (``MIN_PIXELS``), or no machine serving the vision encoder now. A person's face is
looked at once every ``EVERY`` seconds at most, so the feature host is asked a few times a
minute, not five times a second.
"""

from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

PREFIX = "face:"
VISION = "vision"
#: A face narrower than this many pixels of the eye's frame is not made out. A floor on
#: what the frame holds of the face, in pixels on purpose — not a distance: sharper eyes
#: make out a face farther away (at 224 px a face is 8 pixels at ~3 m, at 448 px at ~6 m:
#: ``docs/people.md``, "Faces"). Not lowered with the sharper sight: nothing here measured
#: DINOv2 on faces under 8 pixels (``scripts/measure_faces.py`` runs where it is cached).
MIN_PIXELS = 8
#: Seconds between two looks at the same person's face.
EVERY = 2.0
#: The box is grown by this share of its side on each side (hair, chin, the face's edge).
MARGIN = 0.15
RETRY_AFTER = 300.0                  # seconds before an encoder that failed is asked again


#: Beside ``people.json``: where each face view it keeps was seen — when, and where in its
#: eye's frame — so that, when its eyes' encoder is upgraded, the view can be made again from
#: the archived frame (``brain/growth/senses.py``). One line a look; only the looks whose views
#: it keeps stay (``Sightings.compact``, at each save of the people memory).
SIGHTINGS = "faces.jsonl"


def digest(vector) -> str:
    """A view's identity: the hash of its float32 bytes (the very view a bank keeps)."""
    import hashlib

    return hashlib.sha1(np.asarray(vector, dtype=np.float32).reshape(-1).tobytes()).hexdigest()[:20]


class Sightings:
    """Where its kept face views were seen (``SIGHTINGS`` in the people memory's folder): a line
    a look — ``t`` (its clock), ``box`` (0..1 of its eye's frame), ``size`` (the frame's side),
    ``cue`` (the encoder's space) and ``view`` (``digest`` of the view). A view cropped from a
    sharper camera frame than its eye's (``full``) is noted as such: the archive does not hold it."""

    def __init__(self, folder):
        from pathlib import Path

        self.path = Path(folder) / SIGHTINGS

    def add(self, t: float, box: Sequence[float], size: int, cue: str, vector, full: bool = False) -> None:
        """One look's line (a failure to write is said by the caller's log, never raised)."""
        import json

        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = {"t": round(float(t), 3), "box": [round(float(v), 5) for v in box], "size": int(size or 0),
                "cue": str(cue), "view": digest(vector)}
        if full:
            line["full"] = True
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(line) + "\n")

    def rows(self) -> List[Dict[str, object]]:
        """Every line, oldest first (one that does not read is skipped)."""
        import json

        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
        return out

    def of(self, vector) -> Optional[Dict[str, object]]:
        """Where the view ``vector`` was seen (its newest line), or None."""
        wanted = digest(vector)
        found = None
        for row in self.rows():
            if row.get("view") == wanted:
                found = row
        return found

    def compact(self, kept: Sequence[str]) -> int:
        """Only the lines of views it still keeps (``kept``: their digests); returns how many went."""
        import json
        import os

        if not self.path.exists():
            return 0
        rows = self.rows()
        keep = set(kept)
        left = [r for r in rows if r.get("view") in keep]
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text("".join(json.dumps(r) + "\n" for r in left), encoding="utf-8")
        os.replace(temporary, self.path)
        return len(rows) - len(left)


def cue_for(fingerprint) -> str:
    """The face cue of an encoder: its weights' fingerprint (its feature width when a
    source cannot say which encoder it is)."""
    return f"{PREFIX}{fingerprint}"


def is_face(cue: str) -> bool:
    """Whether ``cue`` is a face cue (``face:<fingerprint>``)."""
    return str(cue).startswith(PREFIX)


def unit(vector) -> np.ndarray:
    """``vector`` flattened to float32 and scaled to unit length."""
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    return vector / max(float(np.linalg.norm(vector)), 1e-9)


def as_image(view, size: int = 0) -> Optional[np.ndarray]:
    """A view as ``[H, W, 3]`` uint8: the observation's bytes (``size`` a side), or an
    array already."""
    if view is None:
        return None
    if isinstance(view, (bytes, bytearray, memoryview)):
        data = np.frombuffer(bytes(view), dtype=np.uint8)
        if not size or data.size != size * size * 3:
            return None
        return data.reshape(size, size, 3)
    image = np.asarray(view)
    if image.ndim != 3 or image.shape[2] != 3:
        return None
    if image.dtype != np.uint8:
        image = (np.clip(image.astype(np.float32), 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    return image


def crop(view, box: Sequence[float], size: int = 0, margin: float = MARGIN,
         min_pixels: int = MIN_PIXELS) -> Optional[np.ndarray]:
    """The face's square crop of ``view`` (``[h, w, 3]`` uint8), ``box`` being
    ``[left, top, right, bottom]`` in 0..1 of the view, grown by ``margin``; None when it
    is too small to make out (``min_pixels`` across) or not in the view at all. Parts of
    the square outside the view are left black."""
    image = as_image(view, size)
    if image is None or len(box) != 4:
        return None
    height, width = image.shape[:2]
    left, top, right, bottom = (float(v) for v in box)
    if right <= left or bottom <= top:
        return None
    if (right - left) * width < min_pixels or (bottom - top) * height < min_pixels:
        return None
    cx, cy = 0.5 * (left + right) * width, 0.5 * (top + bottom) * height
    half = 0.5 * max((right - left) * width, (bottom - top) * height) * (1.0 + 2.0 * margin)
    x0, y0 = int(round(cx - half)), int(round(cy - half))
    side = max(int(round(2.0 * half)), 1)
    if x0 >= width or y0 >= height or x0 + side <= 0 or y0 + side <= 0:
        return None
    out = np.zeros((side, side, 3), dtype=np.uint8)
    sx0, sy0 = max(x0, 0), max(y0, 0)
    sx1, sy1 = min(x0 + side, width), min(y0 + side, height)
    out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = image[sy0:sy1, sx0:sx1]
    return out


def as_input(image: np.ndarray, size: int = 0):
    """A face crop (``[h, w, 3]`` uint8) as the encoder's input ``[1, 1, 3, size, size]``
    in [0, 1]: resized to the encoder's input size as the encoder itself resizes
    (``frozen.fit``), so what goes to a host is what it reads (``size`` 0: as it is)."""
    import torch

    pixels = torch.from_numpy(np.ascontiguousarray(image)).float().div(255.0)
    pixels = pixels.permute(2, 0, 1).unsqueeze(0)
    if size:
        from ..regions.frozen import fit

        pixels = fit(pixels, int(size)).clamp(0.0, 1.0)
    return pixels.reshape(1, 1, 3, *pixels.shape[-2:])


def input_size(source) -> int:
    """The vision encoder's input size a feature source serves (its spec's), or 0."""
    specs = getattr(source, "specs", None) or {}
    try:
        return int((specs.get(VISION) or {}).get("image_size") or 0)
    except (TypeError, ValueError, AttributeError):
        return 0


def embed_with(encoder, image: np.ndarray) -> Tuple[str, np.ndarray]:
    """``(cue, unit embedding)`` of a face crop by a built ``VisionEncoder`` on this
    machine — what ``scripts/measure_faces.py`` and the tests use; the life asks its hosts."""
    out = encoder(as_input(image, getattr(encoder, "image_size", 0)))
    cls = out["cls"].reshape(-1).float().numpy()
    return cue_for(encoder.digest()), unit(cls)


class FaceListener:
    """How a face in view becomes a face cue: its crop, through the vision encoder the
    brain's feature source serves (read at each look: hosts come and go). With none
    served it says so once, and once more when it is back."""

    def __init__(self, log: Callable[[str], None] = print, every: float = EVERY,
                 min_pixels: int = MIN_PIXELS, clock: Callable[[], float] = time.monotonic):
        self.log = log
        self.every = float(every)
        self.min_pixels = int(min_pixels)
        self.clock = clock
        self._holder = None
        self.mode: Optional[str] = None                 # "model" | "none" | None
        self.reason = ""
        self.cue = ""
        self._retry_at = float("-inf")
        self._looked: Dict[str, float] = {}
        self.looks = 0                                   # crops sent to the encoder

    def attach(self, holder) -> None:
        """Where the feature source is: a ``Brain`` (its ``feature_source``) or a source."""
        self._holder = holder

    def source(self):
        """The feature source to ask now: the holder itself when it is one, else the ``Brain``'s
        ``feature_source`` (None when nothing is attached)."""
        holder = self._holder
        if holder is None:
            return None
        if hasattr(holder, "encode") and hasattr(holder, "digests"):
            return holder
        return getattr(holder, "feature_source", None)

    def _unavailable(self, reason: str) -> None:
        self.reason = reason
        if self.mode != "none":
            self.mode = "none"
            self.log(f"[memory] Faces: {reason}; people are known by name, look and voice until "
                     f"a machine serves the vision encoder.")

    def _served(self, cue: str) -> None:
        if self.mode == "none":
            self.log(f"[memory] Faces: the vision encoder is served again; faces are known by "
                     f"their look ({cue}).")
        self.mode, self.reason, self.cue = "model", "", cue

    def due(self, key: str, now: Optional[float] = None) -> bool:
        """Whether ``key`` (a person's track) may be looked at now (``every``)."""
        now = self.clock() if now is None else float(now)
        return now - self._looked.get(key, float("-inf")) >= self.every

    def embed(self, image: np.ndarray) -> Optional[Tuple[str, np.ndarray]]:
        """``(cue, unit embedding)`` for a face crop (``[h, w, 3]`` uint8), or None (no
        encoder served now — said once)."""
        source = self.source()
        if source is None:
            self._unavailable("no machine serves frozen encoders to this life")
            return None
        available = getattr(source, "available", None)
        if available is not None and not available(VISION):
            self._unavailable("no machine serves the vision encoder now")
            return None
        if self.clock() < self._retry_at:
            return None
        try:
            out = source.encode(VISION, as_input(image, input_size(source)), wait=False)
        except Exception as error:     # a host that left mid-request, an encoder that failed
            self._retry_at = self.clock() + RETRY_AFTER
            self._unavailable(f"the vision encoder could not be used ({type(error).__name__}: "
                              f"{str(error)[:160]})")
            return None
        if not out or "cls" not in out:
            self._unavailable("no machine serves the vision encoder now")
            return None
        cls = out["cls"]
        cls = cls.float().cpu().numpy() if hasattr(cls, "cpu") else np.asarray(cls, np.float32)
        cls = cls.reshape(-1)
        self.looks += 1
        digest = (source.digests() or {}).get(VISION) if hasattr(source, "digests") else None
        cue = cue_for(digest or cls.size)
        self._served(cue)
        return cue, unit(cls)

    def cues(self, view, box: Sequence[float], size: int = 0, key: str = "",
             now: Optional[float] = None, full=None) -> Dict[str, np.ndarray]:
        """The face cue of the face at ``box`` in ``view``: ``{"face:<fingerprint>": embedding}``,
        or nothing (no face to see, too small, looked at less than ``every`` seconds ago
        when ``key`` names whose face it is, or no encoder). ``full``: the eye's frame at a
        higher resolution than ``view`` with the same framing (a robot camera's square,
        ``[s, s, 3]`` uint8), cropped instead when it is there."""
        if not box:
            return {}
        if key and not self.due(key, now):
            return {}
        sharper = as_image(full) if full is not None else None
        if sharper is not None and sharper.shape[0] > (int(size) or 0):
            image = crop(sharper, box, min_pixels=self.min_pixels)
        else:
            image = crop(view, box, size, min_pixels=self.min_pixels)
        if image is None:
            return {}
        if key:
            self._looked[key] = self.clock() if now is None else float(now)
            if len(self._looked) > 512:
                self._looked = dict(list(self._looked.items())[-256:])
        found = self.embed(image)
        return {found[0]: found[1]} if found is not None else {}
