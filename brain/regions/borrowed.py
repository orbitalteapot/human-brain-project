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

**A finer scene grid, grown into** (``grow_grid``; ``brain/growth/ops.py``: ``sharpen``).
DINOv2's patches reach the slots pooled to the scene grid (8x8 at the presets). A brain
may grow a grid twice as fine (16x16: at 448 px DINOv2's 32x32 patches pooled 2x2), and
at the moment it grows it computes exactly what it did: each fine token begins as its
parent — the 2x2 children's features pooled back to the coarse grid, through the same
projection and the parent's position — and a learned gate (``detail``, one value a
channel, zero at birth) opens each child to its own feature and position. Four identical
tokens weigh what one did here without a bias: slot attention's softmax runs across the
slots for each token, and each slot's update is a weighted mean over the tokens, whose
numerator and denominator four copies scale alike. The slots, the scene, the identity and
everything the core takes are the brain's own at that moment (to float rounding);
features at the grid it grew from (a host not yet serving the finer one, or the growth
taken back) are seen exactly as before.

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
from ..config import Config, born_width
from ..data.tokenizer import ByteTokenizer
from . import frozen
from ._encoder import build_encoder
from .visual_cortex import SlotAttention, integrates, sincos_2d_position

VISION, HEARING = frozen.VISION, frozen.HEARING


def _cast(features: Dict[str, torch.Tensor], like: torch.Tensor) -> Dict[str, torch.Tensor]:
    return {k: v.to(device=like.device, dtype=like.dtype) for k, v in features.items()}



def grid_position(side: int, cfg) -> torch.Tensor:
    """The scene grid's 2-D positions at the width the brain was born at, the channels it grew
    since at zero (brain/growth/width.py): a brain grown wider sees its positions as it did."""
    born = born_width(cfg)
    position = sincos_2d_position(side, side, born)
    if born < cfg.model_dim:
        position = torch.nn.functional.pad(position, (0, cfg.model_dim - born))
    return position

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

        self.coarse_side = 0                 # grown: the grid it grew from (``grow_grid``)
        self.patch_in = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, dim))
        # Temporal integration with the CLS: only where audio-visual alignment trains it
        # (``visual_cortex.integrates``: a brain that also hears).
        self.integrates = integrates(cfg)
        if self.integrates:
            self.cls_in = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, dim))
        position = grid_position(side, cfg)
        self.register_buffer("grid_position", position.unsqueeze(0), persistent=False)
        self.grouping = SlotAttention(dim=dim, born=born_width(cfg), num_slots=cfg.num_object_slots,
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
        grown_from = int(getattr(cfg, "vision_grid_from", 0) or 0)
        if grown_from:
            self.grow_grid(grown_from)

    # ------------------------------------------------------------ a finer grid
    def grow_grid(self, coarse: int) -> nn.Parameter:
        """Become a cortex whose grid grew from ``coarse`` a side to twice that (the
        spec's grid, ``self.side``): the gate ``detail`` at zero, so it computes what it did.
        Returns the gate (a new parameter)."""
        if self.side != 2 * int(coarse):
            raise ValueError(f"a {self.side}x{self.side} grid did not grow from {coarse}x{coarse}")
        dim = self.cfg.model_dim
        weight = self.patch_in[1].weight
        self.coarse_side = int(coarse)
        self.detail = nn.Parameter(torch.zeros(dim, device=weight.device, dtype=weight.dtype))
        coarse_position = grid_position(coarse, self.cfg).to(weight.device)
        self.register_buffer("coarse_position", coarse_position.unsqueeze(0), persistent=False)
        return self.detail

    def set_grid(self, side: int, coarse: int = 0) -> None:
        """The grid it reads (its spec's), and the one it grew from (0: none): what growing
        and taking a growth back change, the gate apart."""
        device = self.patch_in[1].weight.device
        self.side, self.patch_count = int(side), int(side) ** 2
        position = grid_position(self.side, self.cfg).to(device)
        self.register_buffer("grid_position", position.unsqueeze(0), persistent=False)
        if not coarse:
            self.coarse_side = 0
            if "detail" in self._parameters:
                del self._parameters["detail"]
            self._buffers.pop("coarse_position", None)

    def _up(self, tokens: torch.Tensor) -> torch.Tensor:
        """``[..., c*c, D]`` on the coarse grid → ``[..., 4*c*c, D]``, each parent's token
        given to its 2x2 children."""
        c = self.coarse_side
        grid = tokens.reshape(*tokens.shape[:-2], c, 1, c, 1, tokens.shape[-1])
        grid = grid.expand(*tokens.shape[:-2], c, 2, c, 2, tokens.shape[-1])
        return grid.reshape(*tokens.shape[:-2], 4 * c * c, tokens.shape[-1])

    @staticmethod
    def _pool(patches: torch.Tensor) -> torch.Tensor:
        """Features ``[B, T, 4*s*s, W]`` pooled 2x2 to ``[B, T, s*s, W]`` in fp16, exactly as
        a host's pool gives them (``frozen.VisionEncoder``: its pools are steps of 2, each
        rounded to fp16): given the hosts' finer features as they came, the coarser grid's
        own."""
        batch, frames, count, width = patches.shape
        side = int(round(count ** 0.5))
        grid = patches.float().reshape(batch * frames, side, side, width).permute(0, 3, 1, 2)
        pooled = F.avg_pool2d(grid, 2).permute(0, 2, 3, 1)
        return pooled.reshape(batch, frames, -1, width).to(torch.float16)

    def _tokens(self, patches: torch.Tensor, dtype: torch.dtype,
                coarse: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """The scene tokens ``[B, T, P, D]`` the slots group, and the positions the decoder
        rebuilds them at ``[1, P, D]``; ``coarse``: the finer features pooled to the grid it
        grew from (``_pool``, cast as the features are)."""
        count = patches.shape[2]
        if self.coarse_side and count == self.coarse_side ** 2:
            # Features at the grid it grew from: seen exactly as before it grew.
            position = self.coarse_position.to(dtype)
            return self.patch_in(patches) + position.unsqueeze(1), position
        if count != self.patch_count:
            raise ValueError(f"expected {self.patch_count} patch features a frame, got {count}")
        fine = self.patch_in(patches) + self.grid_position.to(dtype).unsqueeze(1)
        if not self.coarse_side:
            return fine, self.grid_position.to(dtype)
        if coarse is None:
            coarse = self._pool(patches).to(dtype)
        parent = self._up(self.patch_in(coarse) + self.coarse_position.to(dtype).unsqueeze(1))
        gate = self.detail.to(dtype)
        up = self._up(self.coarse_position.to(dtype))
        position = up + gate * (self.grid_position.to(dtype) - up)
        return parent + gate * (fine - parent), position

    def _decode(self, slots: torch.Tensor, position: Optional[torch.Tensor] = None
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        """``slots [B, T, K, D]`` → rebuilt features ``[B, T, P, W]`` and the slots'
        ownership masks ``[B, T, K, P]``, at ``position`` ``[1, P, D]`` (the grid's)."""
        batch, frames, count, dim = slots.shape
        position = self.grid_position if position is None else position
        patches = position.shape[1]
        position = position.to(slots.dtype)[:, None, None]
        position = position.expand(batch, frames, count, patches, dim)
        grid = slots.unsqueeze(3).expand(-1, -1, -1, patches, -1)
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
        given = features["patches"]
        if not self.coarse_side and given.shape[2] == 4 * self.patch_count:
            # Not grown, given features twice as fine as its grid (the hosts serving the grid
            # a night grew while this living copy waits for the morning): pooled to its own,
            # exactly what the hosts gave it before.
            given = self._pool(given)
        coarse = None
        if self.coarse_side and given.shape[2] == self.patch_count:
            coarse = self._pool(given).to(weight.dtype)   # pooled as it came, then cast
        features = _cast({"patches": given, "cls": features["cls"]}, weight)
        patches, cls = features["patches"], features["cls"]
        batch, frames, count, _ = patches.shape
        tokens, position = self._tokens(patches, weight.dtype, coarse)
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
            rebuilt, masks = self._decode(slots[:, chosen], position)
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
        # Who is speaking (round eight): the frozen speaker model's embedding of the window
        # (``frozen.voice_specs``: WavLM Base+'s x-vector, served by the feature hosts as the other
        # frozen encoders are), into every token of what it hears. Its voice prints were kept by the
        # people memory alone (``brain/memory/voiceprint.py``); now whose voice it is is perceived.
        # Through a narrow pair (``VOICE_RANK``: the 16gb card's training fits with a megabyte to
        # spare, and a full map of the embedding would not), drawn on a generator of its own, its
        # second layer zero at first: a brain from before hears what it did.
        voices = frozen.voice_specs(cfg)
        if voices:
            with torch.random.fork_rng(devices=[]):
                self.voice = nn.Sequential(
                    nn.Linear(frozen.feature_width(next(iter(voices.values()))), self.VOICE_RANK),
                    nn.Linear(self.VOICE_RANK, dim))
                nn.init.zeros_(self.voice[1].weight)
                nn.init.zeros_(self.voice[1].bias)

    #: How many dimensions of who is speaking reach the hearing tokens (``voice``).
    VOICE_RANK = 16

    def frames_for(self, samples: int) -> int:
        """Hearing positions a waveform of ``samples`` yields (before CTC upsampling)."""
        return max(1, -(-int(samples) // int(round(self.samples_per_position))))

    def ctc_frames_for(self, samples: int) -> int:
        """CTC positions a waveform of ``samples`` yields: each hearing position spells ``upsample`` of
        them."""
        return self.frames_for(samples) * self.upsample

    def _mask(self, tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.training or self.cfg.audio_mask_ratio <= 0.0:
            return tokens, torch.zeros(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
        mask = torch.rand(tokens.shape[:2], device=tokens.device) < self.cfg.audio_mask_ratio
        return torch.where(mask.unsqueeze(-1), self.feature_mask.to(tokens.dtype), tokens), mask

    def forward(self, waveform: Optional[torch.Tensor] = None,
                lengths: Optional[torch.Tensor] = None, mask_input: bool = True,
                modulation: Optional[torch.Tensor] = None,
                features: Optional[Dict[str, torch.Tensor]] = None,
                speaker: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """``features["frames"]`` ``[B, F, W]`` from the frozen encoder; ``waveform`` (if
        given) is only measured, for prosody and the dashboard. ``speaker`` ``[B, W']``: the
        frozen speaker model's embedding of the same window (who is speaking), added to every
        token through ``voice`` (its output zero at first); None: as before."""
        if modulation is not None:
            raise ValueError("a borrowed sense is not modulated; the top-down context "
                             "is the thalamus's (Thalamus.attend)")
        if features is None:
            raise ValueError("borrowed hearing needs the frozen encoder's features")
        weight = self.feature_in[1].weight
        target = _cast(features, weight)["frames"]
        tokens = self.feature_in(target)
        if speaker is not None and getattr(self, "voice", None) is not None:
            first = self.voice[0].weight
            heard = speaker.reshape(tokens.shape[0], -1).to(first.device, first.dtype)
            tokens = tokens + self.voice(heard).to(tokens.dtype).unsqueeze(1)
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
