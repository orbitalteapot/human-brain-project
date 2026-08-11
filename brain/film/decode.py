"""Reading a film off disk: frames at a chosen rate, plus whatever was said.

The training loader in ``brain/data/media.py`` yields fixed-length perceptual
windows, which is right for a trainer stepping through experience and wrong for
watching a film once. Here the film is traversed a single time, frames are sampled
at a low constant rate, and the audio is left alone — dialogue comes from a
transcript, not from the waveform, because a subtitle track or a Whisper sidecar is
both cheaper and far more accurate than anything this system would learn to hear.

Sampling rate is the one knob with real consequences. At 1 fps a two-hour film is
7,200 frames, roughly four minutes of encoding on a consumer GPU, and nothing
dramatically meaningful is missed: scenes last seconds, not frames. Going to 4 fps
quadruples the cost to resolve motion that the scene summaries do not describe
anyway.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from ..data.media import (
    SUPPORTED,
    _center_crop,
    _scaled_size,
    find_media,
    hardware_decoder,
    load_transcript,
)


@dataclass
class FilmFrames:
    """Sampled frames of one film, with their positions in seconds."""

    path: Path
    frames: torch.Tensor              # [T, 3, size, size] float32 in [0, 1]
    timestamps: List[float]
    duration: float
    dialogue: List[Tuple[float, float, str]]

    def __len__(self) -> int:
        return self.frames.shape[0]


def decode_film(
    path: Union[str, Path],
    fps: float = 1.0,
    size: int = 224,
    gpu_decode: bool = False,
    max_frames: Optional[int] = None,
    dialogue: Optional[Sequence[Tuple[float, float, str]]] = None,
) -> FilmFrames:
    """Decode one film to evenly sampled RGB frames.

    Frames are center-cropped after scaling the short side, never squashed: a
    letterboxed 2.39:1 film squashed to a square teaches the encoder that people are
    wider than they are, and every downstream description inherits the distortion.
    """
    import av  # lazy — the language side of this project needs no video stack

    path = Path(path)
    accelerator = hardware_decoder(True) if gpu_decode else None
    spoken = list(dialogue) if dialogue is not None else load_transcript(path)

    try:
        container = (
            av.open(str(path), hwaccel=accelerator)
            if accelerator is not None
            else av.open(str(path))
        )
    except Exception as error:
        raise OSError(f"could not open {path}: {error}") from error

    frames: List[np.ndarray] = []
    timestamps: List[float] = []
    duration = 0.0
    try:
        if not container.streams.video:
            raise OSError(f"{path} has no video stream")
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        duration = float(container.duration / av.time_base) if container.duration else 0.0
        target = _scaled_size(stream.width or size, stream.height or size, size)

        interval = 1.0 / max(fps, 1e-6)
        next_at = 0.0
        for frame in container.decode(video=0):
            moment = float(frame.time if frame.time is not None else len(frames) * interval)
            if moment + 1e-6 < next_at:
                continue
            image = frame.to_ndarray(format="rgb24", width=target[0], height=target[1])
            frames.append(_center_crop(image, size))
            timestamps.append(moment)
            next_at = moment + interval
            if max_frames is not None and len(frames) >= max_frames:
                break
    finally:
        container.close()

    if not frames:
        raise OSError(f"{path} decoded to zero frames")

    stacked = np.ascontiguousarray(np.stack(frames).transpose(0, 3, 1, 2)).astype(np.float32)
    return FilmFrames(
        path=path,
        frames=torch.from_numpy(stacked / 255.0),
        timestamps=timestamps,
        duration=duration or (timestamps[-1] if timestamps else 0.0),
        dialogue=spoken,
    )


def encode_frames(
    encoder,
    frames: torch.Tensor,
    batch_size: int = 32,
    device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Run the vision encoder over every frame. Returns ``[T, N, D]`` on the CPU.

    Batched and moved back to host memory as it goes: at 1 fps a feature film is
    thousands of frames, and holding every patch embedding on the GPU would exhaust
    the card long before the language core is even loaded.
    """
    outputs: List[torch.Tensor] = []
    for start in range(0, frames.shape[0], batch_size):
        chunk = frames[start : start + batch_size]
        if device is not None:
            chunk = chunk.to(device)
        if dtype is not None:
            chunk = chunk.to(dtype)
        with torch.no_grad():
            features = encoder.encode(chunk)
        outputs.append(features.float().cpu())
    return torch.cat(outputs)


def find_films(root: Union[str, Path]) -> List[Path]:
    """Every film under ``root``, in stable order."""
    return find_media(root)
