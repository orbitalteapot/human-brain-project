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
import os
import sys
from pathlib import Path

# No test may reach the network: a model or tokenizer named by the hub must come from
# the local cache or not at all, so a test never downloads, never calls out, and never
# depends on a host being reachable — here or on the owner's machines.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from synthetic import write_books, write_film  # noqa: E402


@pytest.fixture(scope="session")
def cfg() -> Config:
    return Config()


@pytest.fixture(scope="session")
def video_file(tmp_path_factory, cfg) -> Path:
    """7 s of 16:9 video: a bar sliding left to right over a static stripe, plus a tone."""
    return write_film(tmp_path_factory.mktemp("media") / "sample.mp4")


@pytest.fixture(scope="session")
def text_dir(tmp_path_factory) -> Path:
    return write_books(tmp_path_factory.mktemp("text"))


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
