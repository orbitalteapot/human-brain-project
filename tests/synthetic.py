"""The synthetic corpora the tests are built on, as plain functions.

``conftest.py`` turns them into session fixtures; ``scripts/measure_introspection.py``
trains brains on the same film and books outside pytest. One copy, so what the tests
train on and what a measurement reports on cannot drift apart.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import av
import numpy as np


def write_film(path: Path, seconds: int = 7) -> Path:
    """7 s of 16:9 video: a bar sliding left to right over a static stripe, plus a
    tone, with a transcript beside it (``<stem>.transcript.jsonl``). ``seconds`` makes it
    longer (the bar crosses once, more slowly; the transcript is the same)."""
    path = Path(path)
    width, height, fps, rate = 320, 180, 24, 44_100

    container = av.open(str(path), mode="w")
    video = container.add_stream("libx264", rate=fps)
    video.width, video.height, video.pix_fmt = width, height, "yuv420p"
    audio = container.add_stream("aac", rate=rate)
    audio.layout = "stereo"

    for index in range(fps * seconds):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        left = int((index / (fps * seconds)) * (width - 40))
        frame[:, left : left + 40] = (255, 80, 40)
        frame[height // 2 - 10 : height // 2 + 10, :] = (20, 120, 255)
        container.mux(video.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")))

    moment = np.arange(rate * seconds) / rate
    tone = (0.4 * np.sin(2 * math.pi * 220 * moment)).astype(np.float32)
    chunk = av.AudioFrame.from_ndarray(np.stack([tone, tone]), format="fltp", layout="stereo")
    chunk.rate = rate
    for packet in audio.encode(chunk):
        container.mux(packet)
    container.mux(video.encode())
    container.mux(audio.encode())
    container.close()

    segments = [
        (0.5, 1.8, "a red bar moves across"),
        (2.2, 3.9, "the blue stripe stays still"),
        (5.0, 6.5, "it reaches the edge"),
    ]
    with path.with_suffix(".transcript.jsonl").open("w") as handle:
        for offset in range(0, seconds, 7):          # said again every 7 s of a longer film
            for start, end, text in segments:
                if offset + end <= seconds:
                    handle.write(json.dumps({"start": offset + start, "end": offset + end,
                                             "text": text}) + "\n")
    return path


def write_books(root: Path) -> Path:
    """Two short text files of repeated prose."""
    root = Path(root)
    (root / "book_a.txt").write_text("the quick brown fox jumps over the lazy dog. " * 400)
    (root / "book_b.txt").write_text("all happy families are alike. " * 400)
    return root
