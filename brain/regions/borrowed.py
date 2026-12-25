"""Borrowed senses: trainable cortex above frozen pretrained encoders.

With ``cfg.senses == "pretrained"`` seeing and hearing are instruments the being did not
grow. DINOv2 turns each frame into patch features and Whisper's encoder turns each
window of sound into acoustic positions (``frozen.py``); both are frozen and run on the
feature hosts, never here. What is trained here is what makes those features *this
being's* perception:

**Vision** (``BorrowedVisualCortex``) — DINOSAUR-style object discovery. Slot attention
groups the frame's patch features into objects, the slots of each frame start from the
previous frame's (so an object keeps its slot across the window), and the slots are
trained by rebuilding the frozen features from them — each slot decodes every patch
position and an ownership mask, the masks compete across slots, and the mixture must
reproduce DINOv2's feature at that patch. Pixels are never rebuilt: the features
already carry what the pixels meant. Temporal integration over the frames' scenes (with
DINOv2's CLS token for each frame) gives the window's latent — in a brain that also
hears, where audio-visual alignment trains it; without hearing the latent is the frames'
scenes averaged — and the identity head reads each slot as before.

**Hearing** (``BorrowedAuditoryCortex``) — a projector and a small transformer over
Whisper's positions, giving the audio tokens. A character CTC head spells what was said
(``ctc_upsample`` characters per position, since 12.5 positions a second is too few for
CTC to align speech), and a light acoustic objective — rebuilding the frozen features of
masked positions from their context — keeps every trainable part on a gradient path.
The log-mel is still measured from the waveform when there is one: prosody, which the
affect system is grounded in, is a measurement and not a learned feature.

Both hand the core exactly the token sets a grown sense does (``senses.py``), so the
workspace, memory, the self and the awareness battery's streams cannot tell the
difference. What they do not take is the top-down context: a frozen encoder cannot be
modulated, and that attention moves to the thalamic relay (``thalamus.py``).

Every submodule has a name the grown senses do not use, so a grown checkpoint's sense
tensors can never be loaded into a borrowed sense by name: the borrowed senses start
untrained above their encoders, and say so (``brain/checkpoint.py``).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..audio import AudioFrontEnd
from ..config import Config
from ..data.tokenizer import ByteTokenizer
from . import frozen
from ._encoder import build_encoder
from .visual_cortex import SlotAttention, integrates, sincos_2d_position

VISION, HEARING = frozen.VISION, frozen.HEARING


def _cast(features: Dict[str, torch.Tensor], like: torch.Tensor) -> Dict[str, torch.Tensor]:
    return {k: v.to(device=like.device, dtype=like.dtype) for k, v in features.items()}


class BorrowedVisualCortex(nn.Module):
    """Objects, their identity and the window's scene, from frozen patch features."""

    borrowed = True

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        dim = cfg.model_dim
        self.spec = frozen.specs_for(cfg)[VISION]
        width = frozen.feature_width(self.spec)
        side = frozen.grid_side(self.spec)
        self.feature_dim, self.side, self.patch_count = width, side, side * side

        self.patch_in = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, dim))
        # Temporal integration with the CLS: only where audio-visual alignment trains it
        # (``visual_cortex.integrates``: a brain that also hears).
        self.integrates = integrates(cfg)
        if self.integrates:
            self.cls_in = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, dim))
        position = sincos_2d_position(side, side, dim)
        self.register_buffer("grid_position", position.unsqueeze(0), persistent=False)
        self.grouping = SlotAttention(dim=dim, num_slots=cfg.num_object_slots,
                                      iterations=cfg.slot_iterations, hidden_dim=2 * dim)
        # Each slot rebuilds every patch's frozen feature, plus a logit for owning it.
        self.feature_decoder = nn.Sequential(
            nn.Linear(2 * dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, width + 1))
        self.recognition = nn.Sequential(
            nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, cfg.identity_dim))
        if self.integrates:
            self.scene_cls = nn.Parameter(torch.zeros(1, 1, dim))
            self.scene_position = nn.Parameter(torch.randn(1, cfg.video_frames + 1, dim) * 0.02)
            self.integrate = build_encoder(cfg, cfg.temporal_encoder_layers, rotary=False)

    def _decode(self, slots: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """``slots [B, T, K, D]`` → rebuilt features ``[B, T, P, W]`` and the slots'
        ownership masks ``[B, T, K, P]``."""
        batch, frames, count, dim = slots.shape
        position = self.grid_position.to(slots.dtype)[:, None, None]
        position = position.expand(batch, frames, count, self.patch_count, dim)
        grid = slots.unsqueeze(3).expand(-1, -1, -1, self.patch_count, -1)
        decoded = self.feature_decoder(torch.cat([grid, position], dim=-1))
        masks = decoded[..., self.feature_dim:].softmax(dim=2)
        rebuilt = (decoded[..., : self.feature_dim] * masks).sum(dim=2)
        return rebuilt, masks.squeeze(-1)

    def forward(self, video: Optional[torch.Tensor] = None, decode: bool = True,
                modulation: Optional[torch.Tensor] = None,
                features: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, torch.Tensor]:
        """``features``: ``patches [B, T, P, W]`` and ``cls [B, T, W]`` from the frozen
        encoder. ``video`` is not read: the frames went to the encoder's host."""
        if modulation is not None:
            raise ValueError("a borrowed sense is not modulated; the top-down context "
                             "is the thalamus's (Thalamus.attend)")
        if features is None:
            raise ValueError("borrowed vision needs the frozen encoder's features")
        weight = self.patch_in[1].weight
        features = _cast(features, weight)
        patches, cls = features["patches"], features["cls"]
        batch, frames, count, _ = patches.shape
        if count != self.patch_count:
            raise ValueError(f"expected {self.patch_count} patch features a frame, got {count}")

        tokens = self.patch_in(patches) + self.grid_position.to(weight.dtype).unsqueeze(1)
        frame_slots: List[torch.Tensor] = []
        frame_attention: List[torch.Tensor] = []
        previous: Optional[torch.Tensor] = None
        for index in range(frames):
            current, attention = self.grouping(tokens[:, index], initial_slots=previous)
            frame_slots.append(current)
            frame_attention.append(attention)
            previous = current
        slots = torch.stack(frame_slots, dim=1)

        if self.integrates:
            scenes = slots.mean(dim=2) + self.cls_in(cls)
            sequence = torch.cat([self.scene_cls.expand(batch, -1, -1).to(scenes.dtype), scenes], 1)
            sequence = sequence + self.scene_position[:, : frames + 1].to(scenes.dtype)
            latent = self.integrate(sequence)[:, 0]
        else:
            latent = slots.mean(dim=2).mean(dim=1)
        result: Dict[str, torch.Tensor] = {
            "latent": latent,
            "slots": slots,
            "patch_attention": torch.stack(frame_attention, dim=1),
            "identity": F.normalize(self.recognition(slots), dim=-1),
        }
        if decode:
            chosen = torch.linspace(0, frames - 1, min(self.cfg.decode_frames, frames),
                                    device=slots.device).round().long().unique()
            rebuilt, masks = self._decode(slots[:, chosen])
            result["reconstruction"] = rebuilt
            result["decoder_masks"] = masks
            result["decoded_frames"] = chosen
            result["feature_target"] = patches[:, chosen]
        return result


class BorrowedAuditoryCortex(nn.Module):
    """Audio tokens, spelling and an acoustic objective over frozen Whisper positions."""

    borrowed = True

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        dim = cfg.model_dim
        self.spec = frozen.specs_for(cfg)[HEARING]
        width = frozen.feature_width(self.spec)
        self.feature_dim = width
        self.positions = frozen.frames_per_window(self.spec)
        self.samples_per_position = frozen.samples_per_frame(self.spec, cfg.sample_rate)
        self.upsample = int(cfg.ctc_upsample)

        # Measurement only (no weights): the log-mel prosody is read from.
        self.front_end = AudioFrontEnd(cfg)
        self.feature_in = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, dim))
        self.feature_mask = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.normal_(self.feature_mask, std=0.02)
        self.stack = build_encoder(cfg, cfg.borrowed_hearing_layers, rotary=True)
        self.out_norm = nn.LayerNorm(dim)
        self.predict_features = nn.Linear(dim, width)
        # Characters, as the grown ear spells: CTC over the byte alphabet.
        self.spelling = nn.Linear(dim, ByteTokenizer.VOCAB_SIZE * self.upsample)
        self.summary_query = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.summary = nn.MultiheadAttention(dim, cfg.transformer_heads,
                                             dropout=cfg.dropout, batch_first=True)

    def frames_for(self, samples: int) -> int:
        """Hearing positions a waveform of ``samples`` yields (before CTC upsampling)."""
        return max(1, -(-int(samples) // int(round(self.samples_per_position))))

    def ctc_frames_for(self, samples: int) -> int:
        return self.frames_for(samples) * self.upsample

    def _mask(self, tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.training or self.cfg.audio_mask_ratio <= 0.0:
            return tokens, torch.zeros(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
        mask = torch.rand(tokens.shape[:2], device=tokens.device) < self.cfg.audio_mask_ratio
        return torch.where(mask.unsqueeze(-1), self.feature_mask.to(tokens.dtype), tokens), mask

    def forward(self, waveform: Optional[torch.Tensor] = None,
                lengths: Optional[torch.Tensor] = None, mask_input: bool = True,
                modulation: Optional[torch.Tensor] = None,
                features: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, torch.Tensor]:
        """``features["frames"]`` ``[B, F, W]`` from the frozen encoder; ``waveform`` (if
        given) is only measured, for prosody and the dashboard."""
        if modulation is not None:
            raise ValueError("a borrowed sense is not modulated; the top-down context "
                             "is the thalamus's (Thalamus.attend)")
        if features is None:
            raise ValueError("borrowed hearing needs the frozen encoder's features")
        weight = self.feature_in[1].weight
        target = _cast(features, weight)["frames"]
        tokens = self.feature_in(target)
        if mask_input:
            tokens, mask = self._mask(tokens)
        else:
            mask = None

        padding_mask = None
        if lengths is not None:
            valid = torch.tensor([self.frames_for(int(n)) for n in lengths.reshape(-1)],
                                 device=tokens.device)
            padding_mask = torch.arange(tokens.shape[1], device=tokens.device)[None] \
                >= valid[:, None]
            padding_mask[:, 0] = False

        encoded = self.out_norm(self.stack(tokens, src_key_padding_mask=padding_mask))
        query = self.summary_query.expand(encoded.shape[0], -1, -1).to(encoded.dtype)
        pooled, _ = self.summary(query, encoded, encoded, key_padding_mask=padding_mask,
                                 need_weights=False)
        result: Dict[str, Optional[torch.Tensor]] = {
            "frames": encoded,
            "latent": pooled.squeeze(1),
            "padding_mask": padding_mask,
            "mel": None if waveform is None else self.front_end(waveform),
        }
        if mask is not None:
            result["feature_reconstruction"] = self.predict_features(encoded)
            result["feature_target"] = target
            result["feature_mask"] = mask
        return result

    def log_probs(self, frames: torch.Tensor) -> torch.Tensor:
        """Character log-probabilities, ``ctc_upsample`` per hearing position, for CTC:
        ``[B, F x ctc_upsample, 257]``."""
        logits = self.spelling(frames).float()
        batch, positions, _ = logits.shape
        logits = logits.reshape(batch, positions * self.upsample, ByteTokenizer.VOCAB_SIZE)
        return logits.log_softmax(dim=-1)


def masked_feature_loss(rebuilt: torch.Tensor, target: torch.Tensor,
                        mask: torch.Tensor, padding: Optional[torch.Tensor] = None
                        ) -> torch.Tensor:
    """The light acoustic objective: rebuild the frozen features of the masked positions
    from their context. With nothing masked (a short window, a low ratio) every real
    position is rebuilt instead, so the head is never without a gradient."""
    error = (rebuilt.float() - target.float()).pow(2).mean(dim=-1)        # [B, F]
    real = torch.ones_like(mask) if padding is None else ~padding
    chosen = mask & real
    if not bool(chosen.any()):
        chosen = real
    return error[chosen].mean()


def blank_tokens(cfg: Config, batch: int, device, dtype, modality: str) -> dict:
    """What an unavailable sense hands the core: nothing, of the right shape. Used only
    out of training (a conversation whose sight or hearing has no host) — training never
    runs on a blank sense."""
    dim = cfg.model_dim
    if modality == VISION:
        slots = torch.zeros(batch, cfg.num_object_slots, dim, device=device, dtype=dtype)
        return {"latent": torch.zeros(batch, dim, device=device, dtype=dtype),
                "slots_last": slots, "slots_mean": slots,
                "slot_instability": torch.zeros(batch, cfg.num_object_slots, device=device),
                "identity_summary": torch.zeros(batch, cfg.identity_dim, device=device)}
    return {"latent": torch.zeros(batch, dim, device=device, dtype=dtype),
            "frames": torch.zeros(batch, 1, dim, device=device, dtype=dtype),
            "padding_mask": None, "prosody": None}
