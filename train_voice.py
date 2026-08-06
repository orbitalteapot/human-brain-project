"""Entry point: its voice, from one clean speaker.

Background track — Piper or system TTS covers speech output meanwhile.

Needs a *single* speaker (LJSpeech is the reference corpus). A voice averaged over many
speakers comes out as mud once Griffin-Lim reconstructs phase from it. Gate: mel
distortion falling, and a generated sample a person can understand.

    python train_voice.py corpora/voice --viz
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from brain.cli import common_arguments
from brain.data import SpeechCorpusDataset
from brain.eval import mel_cepstral_distortion
from brain.modular import run_module


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the vocal cortex on one speaker.")
    parser.add_argument("corpus", type=Path, help="LJSpeech folder or JSONL manifest")
    common_arguments(parser, "checkpoints/voice.pt")
    args = parser.parse_args()

    run_module(
        name="voice",
        source="voice",
        args=args,
        loader_factory=lambda cfg: DataLoader(
            SpeechCorpusDataset(args.corpus, cfg, max_seconds=12.0),
            batch_size=args.batch_size, num_workers=args.workers,
            collate_fn=SpeechCorpusDataset.collate, pin_memory=True, drop_last=True,
        ),
        logged=("loss", "mel", "babble", "grad_norm"),
        trainable_prefixes=("vocal_cortex", "auditory_cortex"),
        force_gates={"voice": 1.0},
    )


if __name__ == "__main__":
    main()
