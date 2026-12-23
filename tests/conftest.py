"""Synthetic corpora, built once per session.

Real media is too large to check in, so every fixture here is generated: a short video
with a moving bar and a tone, a transcript beside it, a couple of text files, and an
LJSpeech-shaped speech folder. Small enough to build in about a second, structured
exactly like the real corpora so the loaders are tested against real container formats
rather than mocks.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

# One intra-op thread per test process. These models are tiny, so extra threads add
# scheduling overhead rather than speed — and when several suites run at once (parallel
# agents, CI shards) per-process thread pools oversubscribe the cores. Measured here:
# tests/test_agency.py took 5 s single-threaded and stalled past 10 minutes with the
# default pool while other suites were running.
torch.set_num_threads(1)

from brain.config import Config

pytest.importorskip("av", reason="PyAV is needed to build media fixtures")
import av  # noqa: E402


@pytest.fixture(scope="session")
def cfg() -> Config:
    return Config()


@pytest.fixture(scope="session")
def video_file(tmp_path_factory, cfg) -> Path:
    """7 s of 16:9 video: a bar sliding left to right over a static stripe, plus a tone."""
    root = tmp_path_factory.mktemp("media")
    path = root / "sample.mp4"
    width, height, fps, seconds, rate = 320, 180, 24, 7, 44_100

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
    with (root / "sample.transcript.jsonl").open("w") as handle:
        for start, end, text in segments:
            handle.write(json.dumps({"start": start, "end": end, "text": text}) + "\n")
    return path


@pytest.fixture(scope="session")
def text_dir(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("text")
    (root / "book_a.txt").write_text("the quick brown fox jumps over the lazy dog. " * 400)
    (root / "book_b.txt").write_text("all happy families are alike. " * 400)
    return root


@pytest.fixture(scope="session")
def speech_dir(tmp_path_factory) -> Path:
    """LJSpeech layout: metadata.csv beside wavs/, with utterances of differing length."""
    root = tmp_path_factory.mktemp("speech")
    (root / "wavs").mkdir()
    rate = 22_050
    rows = []
    for index, transcript in enumerate(
        ["hello world", "the fox jumps", "she sells sea shells", "a b c"]
    ):
        samples = int(rate * (1.0 + 0.5 * index))
        moment = np.arange(samples) / rate
        wave = (0.3 * np.sin(2 * math.pi * (150 + 30 * index) * moment)).astype(np.float32)

        container = av.open(str(root / "wavs" / f"utt{index}.wav"), mode="w")
        stream = container.add_stream("pcm_s16le", rate=rate)
        stream.layout = "mono"
        frame = av.AudioFrame.from_ndarray(wave.reshape(1, -1), format="fltp", layout="mono")
        frame.rate = rate
        for packet in stream.encode(frame):
            container.mux(packet)
        container.mux(stream.encode())
        container.close()
        rows.append(f"utt{index}|{transcript}|{transcript}")

    (root / "metadata.csv").write_text("\n".join(rows))
    return root
