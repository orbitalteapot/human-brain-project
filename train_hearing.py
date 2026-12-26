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
import copy
from pathlib import Path
from typing import Dict, Optional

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

#: Utterances kept out of training to measure its ear on, as one batch: a single forward
#: pass at ``run_module``'s held-out interval (every 20th log line), so training does not
#: slow. A corpus of a few utterances spares at most half of them.
HELD_OUT = 8


def hold_out(dataset: SpeechCorpusDataset, count: int = HELD_OUT) -> Optional[Dict[str, object]]:
    """Takes the last ``count`` utterances out of ``dataset``'s stream (at most half of them)
    and returns them as one batch it is never trained on, decoded now; None when the corpus
    cannot spare any, or none of them is a usable sample (too short, too long, unspoken)."""
    utterances = list(dataset.utterances)
    spare = min(count, len(utterances) // 2)
    if spare < 1:
        return None
    held = copy.copy(dataset)
    held.utterances, held.repeat = utterances[-spare:], False
    dataset.utterances = utterances[:-spare]
    samples = list(held)
    return SpeechCorpusDataset.collate(samples) if samples else None


@torch.no_grad()
def transcription_scores(trainer, batch: Optional[Dict[str, object]]) -> Dict[str, float]:
    """The ear's word and character error rates on the held-out ``batch``, greedy-decoded
    from its CTC head (``brain.eval.transcription_metrics``); nothing without a batch."""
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


def main() -> None:
    """Trains the auditory cortex and its CTC head on ``corpus`` (``brain.modular.run_module``),
    a few utterances held out (``hold_out``) whose word error rate it prints as it goes."""
    parser = argparse.ArgumentParser(description="Train the auditory cortex and CTC head.")
    parser.add_argument("corpus", type=Path, help="LibriSpeech folder or JSONL manifest")
    common_arguments(parser, "checkpoints/hearing.pt")
    args = parser.parse_args()

    # Filled when run_module builds the loader (the corpus is read with the brain's settings).
    holdout: Dict[str, Optional[Dict[str, object]]] = {"batch": None}

    def loader_factory(cfg):
        dataset = SpeechCorpusDataset(args.corpus, cfg)
        holdout["batch"] = hold_out(dataset)
        if holdout["batch"] is None:
            print("[hearing] the corpus spares no utterance to hold out: its word error rate is not measured")
        else:
            print(f"[hearing] {len(holdout['batch']['path'])} utterances held out: its word error rate is "
                  f"measured on them")
        return DataLoader(
            dataset, batch_size=args.batch_size, num_workers=args.workers,
            collate_fn=SpeechCorpusDataset.collate, pin_memory=_PIN, drop_last=True,
        )

    run_module(
        name="hearing",
        source="speech",
        args=args,
        loader_factory=loader_factory,
        logged=("loss", "ctc", "audio_recon", "grad_norm"),
        trainable_prefixes=("auditory_cortex",),
        evaluate=lambda trainer: transcription_scores(trainer, holdout["batch"]),
    )


if __name__ == "__main__":
    main()
