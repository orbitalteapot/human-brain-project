"""Entry point: reading and writing, from a text corpus.

Critical path — no borrowed model substitutes for this one. Gate: bits/byte falling
well below the 8.0 of a uniform byte distribution, and generated samples that look
like sentences.

    python train_reading.py corpora/text --viz
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
from pathlib import Path

from torch.utils.data import DataLoader

from brain.hardware import loader_settings
from brain.cli import common_arguments
from brain.data import TextCorpusDataset
from brain.modular import run_module

# Pinned host memory exists so a copy to the device can overlap compute. On a unified
# pool — a Grace Blackwell desktop — there is no copy to overlap, and pinning is a
# wasted memcpy into the very pool the model is competing for.
_PIN = loader_settings()["pin_memory"]


def main() -> None:
    """Trains the language cortex and language production on ``corpus`` (``brain.modular.run_module``)."""
    parser = argparse.ArgumentParser(description="Train the language cortex on text.")
    parser.add_argument("corpus", type=Path, help="folder of .txt files")
    common_arguments(parser, "checkpoints/reading.pt")
    args = parser.parse_args()

    run_module(
        name="reading",
        source="text",
        args=args,
        loader_factory=lambda cfg: DataLoader(
            TextCorpusDataset(args.corpus, cfg, sequence_length=cfg.sequence_length),
            batch_size=args.batch_size, num_workers=args.workers,
            pin_memory=_PIN, drop_last=True,
        ),
        logged=("loss", "bits_per_byte", "grad_norm", "lr"),
        trainable_prefixes=("language_cortex", "language_production"),
    )


if __name__ == "__main__":
    main()
