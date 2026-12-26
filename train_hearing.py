"""Entry point: hearing, from transcribed speech.

Background track — Whisper covers speech input from day one, so this never blocks
anything. Promote the learned ear when its word error rate drops below ~30%.

Needs clean, accurately labelled speech: LibriSpeech converges, movie audio under a
score does not.

    python train_hearing.py corpora/speech --viz
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from brain.hardware import loader_settings
from brain.cli import common_arguments
from brain.data import ByteTokenizer, SpeechCorpusDataset
from brain.eval import transcription_metrics
from brain.modular import run_module

# Pinned host memory exists so a copy to the device can overlap compute. On a unified
# pool — a Grace Blackwell desktop — there is no copy to overlap, and pinning is a
# wasted memcpy into the very pool the model is competing for.
_PIN = loader_settings()["pin_memory"]


def main() -> None:
    """Trains the auditory cortex and its CTC head on ``corpus`` (``brain.modular.run_module``)."""
    parser = argparse.ArgumentParser(description="Train the auditory cortex and CTC head.")
    parser.add_argument("corpus", type=Path, help="LibriSpeech folder or JSONL manifest")
    common_arguments(parser, "checkpoints/hearing.pt")
    args = parser.parse_args()

    # Nothing fills this yet: until a held-out batch is put here, ``evaluate`` returns no
    # scores and no word error rate is reported.
    holdout = {"batch": None}

    def loader_factory(cfg):
        dataset = SpeechCorpusDataset(args.corpus, cfg)
        return DataLoader(
            dataset, batch_size=args.batch_size, num_workers=args.workers,
            collate_fn=SpeechCorpusDataset.collate, pin_memory=_PIN, drop_last=True,
        )

    @torch.no_grad()
    def evaluate(trainer):
        batch = holdout["batch"]
        if batch is None:
            return {}
        audio = batch["audio"].to(trainer.device, trainer.cfg.torch_dtype)
        log_probs = trainer.model.hear(audio, batch["audio_length"].to(trainer.device))
        references = [
            ByteTokenizer.decode(row[:length].tolist())
            for row, length in zip(batch.get("ctc_text", batch["text"]),
                                   batch.get("ctc_length", batch["text_length"]))
        ]
        return transcription_metrics(log_probs, references)

    run_module(
        name="hearing",
        source="speech",
        args=args,
        loader_factory=loader_factory,
        logged=("loss", "ctc", "audio_recon", "grad_norm"),
        trainable_prefixes=("auditory_cortex",),
        evaluate=evaluate,
    )


if __name__ == "__main__":
    main()
