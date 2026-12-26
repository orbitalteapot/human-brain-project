"""Entry point: seeing and object separation, from video.

Critical path. Gate: slot usage spread across slots rather than collapsed onto one, and
audio-visual retrieval above chance.

    python train_vision.py corpora/video --viz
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

from brain.data import MediaWindowDataset
from brain.hardware import loader_settings
from brain.cli import common_arguments
from brain.eval import retrieval_at_k, slot_metrics
from brain.modular import run_module

# Pinned host memory exists so a copy to the device can overlap compute. On a unified
# pool — a Grace Blackwell desktop — there is no copy to overlap, and pinning is a
# wasted memcpy into the very pool the model is competing for.
_PIN = loader_settings()["pin_memory"]


def hold_out(dataset: MediaWindowDataset) -> Optional[Dict[str, object]]:
    """Takes the corpus's last film out of ``dataset``'s stream and returns its first stretch
    of windows (one sample: ``sequence_length`` consecutive windows), decoded now, to score
    the eyes on; it is never trained on. None for a corpus of one film (it trains on that
    film and nothing is scored) or a film too short to give a stretch."""
    paths = list(dataset.paths)
    if len(paths) < 2:
        return None
    held = copy.copy(dataset)
    held.paths, held.repeat = paths[-1:], False
    dataset.paths = paths[:-1]
    stream = iter(held)
    try:
        return next(stream, None)
    finally:
        stream.close()                         # the film's decoder, closed after one stretch


@torch.no_grad()
def vision_scores(trainer, sample: Optional[Dict[str, object]]) -> Dict[str, float]:
    """The eyes on the held-out stretch, its windows taken as one batch: whether its object
    slots share the scene and hold still (``slot_metrics`` on the decoder's masks), and
    whether each window's sight finds its own sound among the others' (``retrieval_at_k``,
    with chance beside it). Nothing without a sample, and for borrowed senses: their
    encoders run on the feature hosts, not here."""
    model = trainer.model
    if sample is None or model.borrowed or model.visual_cortex is None:
        return {}
    video = sample["video"].to(trainer.device, trainer.cfg.torch_dtype)
    visual = model.visual_cortex(video, decode=True)
    scores = slot_metrics(visual["decoder_masks"])
    if model.auditory_cortex is not None and model.association is not None:
        heard = model.auditory_cortex(sample["audio"].to(trainer.device), mask_input=False)
        scores.update(retrieval_at_k(model.association.video_projector(visual["latent"]),
                                     model.association.audio_projector(heard["latent"])))
    return scores


def main() -> None:
    """Trains the visual cortex and the regions that learn with it on ``corpus``, a folder of video
    (``brain.modular.run_module``), its last film held out (``hold_out``) to score the eyes on
    as it goes."""
    parser = argparse.ArgumentParser(description="Train the visual cortex on video.")
    parser.add_argument("corpus", type=Path, help="folder of video files")
    common_arguments(parser, "checkpoints/vision.pt")
    args = parser.parse_args()

    # Filled when run_module builds the loader (the films are read with the brain's settings).
    holdout: Dict[str, Optional[Dict[str, object]]] = {"sample": None}

    def loader_factory(cfg):
        dataset = MediaWindowDataset(args.corpus, cfg, sequence_length=cfg.sequence_length)
        if getattr(cfg, "senses", "grown") == "pretrained":
            print("[vision] borrowed senses: the eyes are the feature hosts' encoders, not scored here")
        else:
            holdout["sample"] = hold_out(dataset)
            print(f"[vision] {dataset.root}: one film held out to score the eyes on" if holdout["sample"]
                  is not None else "[vision] no film to spare (one film, or too short): the eyes are not scored")
        return DataLoader(
            dataset, batch_size=args.batch_size, num_workers=args.workers,
            pin_memory=_PIN, drop_last=True, persistent_workers=args.workers > 0,
        )

    run_module(
        name="vision",
        source="media",
        args=args,
        loader_factory=loader_factory,
        logged=("loss", "pixels", "features", "world", "slots", "audio_visual", "workspace_std",
                "workspace_rank"),
        trainable_prefixes=(
            "visual_cortex", "auditory_cortex", "prefrontal_cortex",
            "hippocampus", "cerebellum", "association", "thalamus", "brainstem",
        ),
        evaluate=lambda trainer: vision_scores(trainer, holdout["sample"]),
    )


if __name__ == "__main__":
    main()
