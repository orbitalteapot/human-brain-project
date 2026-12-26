"""What each sense hands the rest of the brain, and what it learns on its own.

The senses meet the core through small token sets, never by sharing layers. This module
names those sets exactly, so that one definition serves the brain on one machine and a
sense trained on another machine (``brain/regionparallel``): whatever crosses between a
sense and the core is built here, and nothing else does.

**Vision** hands the core

* ``latent``        ``[B, D]``      the window's scene summary (audio-visual alignment;
                                    without hearing, the frames' scenes averaged)
* ``slots_last``    ``[B, K, D]``   the object slots of the window's last frame (the
                                    workspace, slot dynamics)
* ``slots_mean``    ``[B, K, D]``   each slot averaged over the window's frames (word-
                                    to-object grounding, the question it would ask)

which carry gradient back, and two readings that do not: ``slot_instability``
``[B, K]`` (how much each slot moved across the window — what is worth asking about)
and ``identity_summary`` ``[B, identity_dim]`` (what episodic memory keys a scene on).

**Hearing** hands the core ``latent`` ``[B, D]`` and ``frames`` ``[B, F, D]`` with
gradient, and ``padding_mask`` and ``prosody`` ``[B, 4]`` (the measured energy and
spectral-centroid contour the affect system is grounded in) without.

**Local objectives** are the ones a sense can score without the core: vision's pixel
reconstruction, decoder-mask entropy and slot usage, and identity invariance; hearing's
masked-mel reconstruction (and, on the speech corpus, CTC — ``speech_objectives``).

**Borrowed senses** (``cfg.senses == "pretrained"``, ``borrowed.py``) hand the core the
same token sets. Their local objectives differ only where the frozen encoder changed
what there is to learn: vision rebuilds the frozen patch *features* from its slots
instead of pixels (``features``, beside the same mask entropy, slot usage and identity),
and hearing rebuilds the frozen features of masked positions (``audio_recon``, the light
acoustic objective) and spells characters by CTC over upsampled positions.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn.functional as F

from ..losses import (
    ctc_loss,
    identity_invariance_loss,
    masked_mel_loss,
    object_mask_regularization,
)

VISION = "visual_cortex"
HEARING = "auditory_cortex"
#: The regions that can be trained on another machine.
SENSES = (VISION, HEARING)
ALIASES = {"vision": VISION, "visual": VISION, "visual_cortex": VISION,
           "hearing": HEARING, "auditory": HEARING, "auditory_cortex": HEARING}
SHORT = {VISION: "vision", HEARING: "hearing"}

#: Token sets that carry gradient back from the core to the sense.
GRADIENT_KEYS = {
    VISION: ("latent", "slots_last", "slots_mean"),
    HEARING: ("latent", "frames"),
}

#: The local objectives a sense scores itself during a media window, with the Config
#: field that weights each in the step's loss.
LOCAL_WEIGHTS = {
    VISION: {"pixels": "pixel_reconstruction_weight",
             "mask_entropy": "mask_entropy_weight",
             "slot_usage": "slot_usage_weight",
             "identity": "identity_weight"},
    HEARING: {"audio_recon": "audio_reconstruction_weight"},
}


#: The same, for borrowed senses.
BORROWED_WEIGHTS = {
    VISION: {"features": "feature_reconstruction_weight",
             "mask_entropy": "mask_entropy_weight",
             "slot_usage": "slot_usage_weight",
             "identity": "identity_weight"},
    HEARING: {"audio_recon": "audio_reconstruction_weight"},
}


def weights(cfg) -> Dict[str, Dict[str, str]]:
    """The local objectives' weights for the configured senses."""
    return BORROWED_WEIGHTS if getattr(cfg, "senses", "grown") == "pretrained" else LOCAL_WEIGHTS


def canonical(name: str) -> str:
    """``vision`` / ``hearing`` (or the module names) to the module name."""
    key = str(name).strip().lower()
    if key not in ALIASES:
        raise ValueError(f"{name!r} is not a sense that can be placed; the senses are "
                         f"vision ({VISION}) and hearing ({HEARING})")
    return ALIASES[key]


# ----------------------------------------------------------------------- vision
def vision_tokens(visual: Dict[str, torch.Tensor], born: int = 0) -> Dict[str, torch.Tensor]:
    """The token set vision hands the core, from ``VisualCortex.forward``'s output. ``born``: the
    width the brain was born at, which its slots' instability is a mean over (a brain grown wider
    reads it as it did: brain/growth/width.py)."""
    slots = visual["slots"]
    with torch.no_grad():
        instability = slots.detach().float().var(dim=1).sum(dim=-1) / float(born or slots.shape[-1])
        identity = visual["identity"][:, -1].detach().mean(dim=1)
    return {
        "latent": visual["latent"],
        "slots_last": slots[:, -1],
        "slots_mean": slots.mean(dim=1),
        "slot_instability": instability,
        "identity_summary": identity,
    }


def vision_target_tokens(visual: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """What the EMA copy of vision contributes to the world model's target."""
    return {"slots_last": visual["slots"][:, -1]}


def vision_objectives(reconstruction: torch.Tensor, decoded_frames: torch.Tensor,
                      decoder_masks: torch.Tensor, identity: torch.Tensor,
                      video: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Vision's own objectives for one window. ``video`` is ``[B, T, 3, H, W]``."""
    entropy, usage = object_mask_regularization(decoder_masks)
    return {
        "pixels": F.smooth_l1_loss(reconstruction, video[:, decoded_frames]),
        "mask_entropy": entropy,
        "slot_usage": usage,
        # The same object at two moments of the window is a free positive pair —
        # different pose, different light, same thing.
        "identity": identity_invariance_loss(identity),
    }


# ---------------------------------------------------------------------- hearing
def hearing_tokens(acoustic: Dict[str, torch.Tensor]) -> Dict[str, Optional[torch.Tensor]]:
    """The token set hearing hands the core, from ``AuditoryCortex.forward``."""
    from ..selfhood.affect import prosody_targets

    with torch.no_grad():
        # A borrowed ear given features without the waveform has no mel to measure.
        prosody = (None if acoustic.get("mel") is None
                   else prosody_targets(acoustic["mel"], acoustic.get("mel_mask")))
    return {
        "latent": acoustic["latent"],
        "frames": acoustic["frames"],
        "padding_mask": acoustic.get("padding_mask"),
        "prosody": prosody,
    }


def hearing_target_tokens(acoustic: Dict[str, torch.Tensor]) -> Dict[str, Optional[torch.Tensor]]:
    """What the EMA copy of hearing contributes to the world model's target: its frames and their padding."""
    return {"frames": acoustic["frames"], "padding_mask": acoustic.get("padding_mask")}


def hearing_objectives(mel_reconstruction: torch.Tensor, mel: torch.Tensor,
                       mel_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Hearing's own objective during a media window: rebuild the masked mel frames."""
    return {"audio_recon": masked_mel_loss(mel_reconstruction, mel, mel_mask)}


def borrowed_vision_objectives(reconstruction: torch.Tensor, target: torch.Tensor,
                               decoder_masks: torch.Tensor, identity: torch.Tensor,
                               ) -> Dict[str, torch.Tensor]:
    """Borrowed vision's objectives for one window: rebuild the frozen features (not
    pixels) from the slots — DINOSAUR — with the same mask and identity terms."""
    entropy, usage = object_mask_regularization(decoder_masks)
    return {
        "features": F.mse_loss(reconstruction.float(), target.float()),
        "mask_entropy": entropy,
        "slot_usage": usage,
        "identity": identity_invariance_loss(identity),
    }


def borrowed_hearing_objectives(acoustic: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Borrowed hearing's objective during a media window: rebuild the frozen features
    of the masked positions."""
    from .borrowed import masked_feature_loss

    return {"audio_recon": masked_feature_loss(
        acoustic["feature_reconstruction"], acoustic["feature_target"],
        acoustic["feature_mask"], acoustic.get("padding_mask"))}


def borrowed_speech_objectives(cortex, encoded: Dict[str, torch.Tensor], text: torch.Tensor,
                               audio_lengths: torch.Tensor, text_lengths: torch.Tensor,
                               ) -> Dict[str, torch.Tensor]:
    """A speech step's terms for borrowed hearing: CTC over the upsampled positions and
    the masked-feature objective."""
    log_probs = cortex.log_probs(encoded["frames"])
    input_lengths = torch.tensor(
        [cortex.ctc_frames_for(int(n)) for n in audio_lengths], device=log_probs.device,
    ).clamp(max=log_probs.shape[1])
    return {"ctc": ctc_loss(log_probs, text, input_lengths, text_lengths),
            **borrowed_hearing_objectives(encoded)}


def objectives(region: str, output: Dict[str, torch.Tensor],
               video: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
    """A sense's local objectives for one window, from its module's own output."""
    if region == VISION:
        return vision_objectives(output["reconstruction"], output["decoded_frames"],
                                 output["decoder_masks"], output["identity"], video)
    return hearing_objectives(output["mel_reconstruction"], output["mel"],
                              output["mel_mask"])


def speech_objectives(cortex, encoded: Dict[str, torch.Tensor], text: torch.Tensor,
                      audio_lengths: torch.Tensor, text_lengths: torch.Tensor,
                      ) -> Dict[str, torch.Tensor]:
    """CTC over transcribed speech, and masked-mel reconstruction: a speech step's loss
    terms, scored entirely inside hearing."""
    frames = encoded["frames"]
    input_lengths = torch.tensor(
        [cortex.frames_for(int(n)) for n in audio_lengths], device=frames.device,
    ).clamp(max=frames.shape[1])
    return {
        "ctc": ctc_loss(cortex.log_probs(frames), text, input_lengths, text_lengths),
        "audio_recon": masked_mel_loss(
            encoded["mel_reconstruction"], encoded["mel"], encoded["mel_mask"]),
    }


# --------------------------------------------------------------------- generic
def tokens(region: str, output: Dict[str, torch.Tensor]) -> Dict[str, Optional[torch.Tensor]]:
    """The token set the sense ``region`` hands the core, from its module's ``output``."""
    return vision_tokens(output) if region == VISION else hearing_tokens(output)


def target_tokens(region: str, output: Dict[str, torch.Tensor]) -> Dict[str, Optional[torch.Tensor]]:
    """What the EMA copy of the sense ``region`` contributes to the world model's target."""
    return vision_target_tokens(output) if region == VISION else hearing_target_tokens(output)


def local_objective(region: str, values: Dict[str, torch.Tensor], cfg, count: float
                    ) -> torch.Tensor:
    """The share of a media step's loss a sense owns for one window: its local
    objectives weighted exactly as ``LifespanTrainer.media_step`` weights them."""
    total = None
    for name, field in LOCAL_WEIGHTS[region].items():
        term = getattr(cfg, field) * values[name] / count
        total = term if total is None else total + term
    return total
