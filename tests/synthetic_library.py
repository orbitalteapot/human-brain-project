"""A tiny owner's library for the activity tests: a film with subtitles, a book, a tone.

Generated, like every corpus the tests use (``synthetic.py``): real containers, so the
library is tested against PyAV rather than mocks, and small enough to build in a moment.

The film is ``SECONDS`` long at 10 fps, 160x90, in three shots of solid colour (red,
green, blue) with a white bar sliding across, and a 330 Hz tone; its subtitles say who
speaks in each shot, so a question about the film has an answer in its dialogue.
"""

from __future__ import annotations

import math
from pathlib import Path

import av
import numpy as np

SECONDS = 9
SHOTS = [(220, 40, 40), (40, 200, 60), (40, 60, 220)]
LINES = [
    (0.5, 2.5, "Wren: I left the lantern by the river."),
    (3.5, 5.5, "Osric: Then the river has it now."),
    (6.5, 8.5, "Wren: Tomorrow we follow the water south."),
]
BOOK = (
    "The Orchard Keeper\n\n"
    + "\n\n".join(
        f"Chapter {n}. The keeper walked the rows at dawn and counted {n * 3} pear trees. "
        "Each tree had a name, and each name was older than the keeper. " * 6
        for n in range(1, 6)
    )
)


def write_film(path: Path, fps: int = 10, width: int = 160, height: int = 90) -> Path:
    path = Path(path)
    container = av.open(str(path), mode="w")
    video = container.add_stream("mpeg4", rate=fps)
    video.width, video.height, video.pix_fmt = width, height, "yuv420p"
    audio = container.add_stream("aac", rate=22050)
    audio.layout = "mono"
    frames = fps * SECONDS
    per_shot = frames // len(SHOTS)
    for index in range(frames):
        image = np.zeros((height, width, 3), dtype=np.uint8)
        image[:] = SHOTS[min(index // per_shot, len(SHOTS) - 1)]
        left = int((index % per_shot) / per_shot * (width - 20))
        image[20:70, left:left + 20] = 255
        for packet in video.encode(av.VideoFrame.from_ndarray(image, format="rgb24")):
            container.mux(packet)
    for packet in video.encode():
        container.mux(packet)
    moment = np.arange(22050 * SECONDS) / 22050.0
    tone = (0.3 * np.sin(2 * math.pi * 330.0 * moment)).astype(np.float32)
    chunk = av.AudioFrame.from_ndarray(tone.reshape(1, -1), format="fltp", layout="mono")
    chunk.rate = 22050
    for packet in audio.encode(chunk):
        container.mux(packet)
    for packet in audio.encode():
        container.mux(packet)
    container.close()
    with path.with_suffix(".srt").open("w") as handle:
        for number, (start, end, text) in enumerate(LINES, 1):
            handle.write(f"{number}\n{_clock(start)} --> {_clock(end)}\n<i>{text}</i>\n\n")
    return path


def _clock(seconds: float) -> str:
    whole = int(seconds)
    millis = int(round((seconds - whole) * 1000))
    return f"{whole // 3600:02d}:{whole // 60 % 60:02d}:{whole % 60:02d},{millis:03d}"


def write_tone(path: Path, seconds: float = 4.0, rate: int = 22050) -> Path:
    container = av.open(str(path), mode="w")
    stream = container.add_stream("pcm_s16le", rate=rate)
    stream.layout = "mono"
    container.metadata["title"] = "Low Hum"
    container.metadata["artist"] = "The Test Band"
    moment = np.arange(int(rate * seconds)) / rate
    wave = (0.3 * np.sin(2 * math.pi * 220.0 * moment)).astype(np.float32)
    frame = av.AudioFrame.from_ndarray(wave.reshape(1, -1), format="fltp", layout="mono")
    frame.rate = rate
    for packet in stream.encode(frame):
        container.mux(packet)
    container.mux(stream.encode())
    container.close()
    return path


def write_library(root: Path) -> Path:
    """``root/films/The River Film.mp4`` (+ ``.srt``), ``root/books/The Orchard Keeper.txt``,
    ``root/music/hum.wav``."""
    root = Path(root)
    for folder in ("films", "books", "music"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    write_film(root / "films" / "The.River.Film.2021.mp4")
    (root / "books" / "The Orchard Keeper.txt").write_text(BOOK)
    write_tone(root / "music" / "hum.wav")
    (root / "films" / "notes.nfo").write_text("not a film")
    return root
