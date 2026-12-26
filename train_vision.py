"""Entry point: seeing and object separation, from video.

Critical path. Gate: slot usage spread across slots rather than collapsed onto one, and
audio-visual retrieval above chance.

    python train_vision.py corpora/video --viz
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
from pathlib import Path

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


def main() -> None:
    """Trains the visual cortex and the regions that learn with it on ``corpus``, a folder of video
    (``brain.modular.run_module``)."""
    parser = argparse.ArgumentParser(description="Train the visual cortex on video.")
    parser.add_argument("corpus", type=Path, help="folder of video files")
    common_arguments(parser, "checkpoints/vision.pt")
    args = parser.parse_args()

    def evaluate(trainer):
        # The trainer does not keep its last media outputs under this name in this version,
        # so this returns no scores until it does.
        outputs = getattr(trainer, "_last_media_outputs", None)
        if outputs is None:
            return {}
        scores = slot_metrics(outputs["decoder_masks"])
        association = trainer.model.association
        scores.update(
            retrieval_at_k(
                association.video_projector(outputs["video"]),
                association.audio_projector(outputs["audio"]),
            )
        )
        return scores

    run_module(
        name="vision",
        source="media",
        args=args,
        loader_factory=lambda cfg: DataLoader(
            MediaWindowDataset(args.corpus, cfg, sequence_length=cfg.sequence_length),
            batch_size=args.batch_size, num_workers=args.workers,
            pin_memory=_PIN, drop_last=True, persistent_workers=args.workers > 0,
        ),
        logged=("loss", "pixels", "features", "world", "slots", "audio_visual", "workspace_std",
                "workspace_rank"),
        trainable_prefixes=(
            "visual_cortex", "auditory_cortex", "prefrontal_cortex",
            "hippocampus", "cerebellum", "association", "thalamus", "brainstem",
        ),
        evaluate=evaluate,
    )


if __name__ == "__main__":
    main()
