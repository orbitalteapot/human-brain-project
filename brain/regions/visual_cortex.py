"""Occipital lobe / ventral visual stream.

Learns visual features and object candidates directly from RGB pixels, from random
initialization. Slot attention performs the unsupervised object binding that the
ventral stream is thought to support.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from ..config import Config, born_width
from ._encoder import build_encoder
from .modulation import TopDownModulation


def sincos_2d_position(height: int, width: int, dim: int) -> torch.Tensor:
    """Deterministic 2-D position features; no visual knowledge is imported."""
    if dim % 4 != 0:
        raise ValueError("model_dim must be divisible by 4 for 2-D sine/cosine positions")
    y, x = torch.meshgrid(
        torch.arange(height, dtype=torch.float32),
        torch.arange(width, dtype=torch.float32),
        indexing="ij",
    )
    quarter = dim // 4
    frequencies = torch.exp(
        torch.arange(quarter, dtype=torch.float32)
        * (-math.log(10_000.0) / max(quarter - 1, 1))
    )
    x_phase = x.reshape(-1, 1) * frequencies.reshape(1, -1)
    y_phase = y.reshape(-1, 1) * frequencies.reshape(1, -1)
    return torch.cat(
        [x_phase.sin(), x_phase.cos(), y_phase.sin(), y_phase.cos()], dim=-1
    )


def integrates(cfg) -> bool:
    """Whether vision learns to integrate a window's frames into its scene summary: only
    in a brain that also hears, where audio-visual alignment trains it. Without hearing
    the summary is the frames' scenes averaged — still what memory recalls of what it
    saw — and no parameter sits there that nothing trains."""
    from .. import modalities

    return modalities.hears(cfg)


class SlotAttention(nn.Module):
    """Unsupervised competitive grouping of patch tokens into persistent object candidates."""

    def __init__(self, dim: int, num_slots: int, iterations: int, hidden_dim: int, born: int = 0):
        super().__init__()
        self.dim = dim
        self.num_slots = num_slots
        self.iterations = iterations
        self.scale = (born or dim) ** -0.5          # at the width it was born at (growth/width.py)
        self.epsilon = 1e-8

        self.slot_mu = nn.Parameter(torch.zeros(1, 1, dim))
        self.slot_log_sigma = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.xavier_uniform_(self.slot_mu)
        nn.init.constant_(self.slot_log_sigma, -1.0)

        self.input_norm = nn.LayerNorm(dim)
        self.slot_norm = nn.LayerNorm(dim)
        self.mlp_norm = nn.LayerNorm(dim)
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)
        self.gru = nn.GRUCell(dim, dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, dim)
        )

    def _initial_slots(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        mu = self.slot_mu.expand(batch_size, self.num_slots, -1).to(dtype=dtype)
        sigma = self.slot_log_sigma.exp().expand_as(mu).to(device=device, dtype=dtype)
        noise = torch.randn_like(mu) if self.training else torch.zeros_like(mu)
        return mu + sigma * noise

    def forward(
        self, inputs: torch.Tensor, initial_slots: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Group ``inputs`` ``(batch, patches, dim)`` into ``num_slots`` slots by iterated competitive
        attention: each patch's attention is a softmax across the slots, each slot takes the weighted
        mean of the patches it won and is updated by a GRU and an MLP. ``initial_slots`` carries the
        previous frame's slots (else they are drawn around a learned mean). Returns the slots
        ``(batch, num_slots, dim)`` and the last iteration's attention ``(batch, num_slots, patches)``."""
        batch_size, _, _ = inputs.shape
        slots = (
            self._initial_slots(batch_size, inputs.device, inputs.dtype)
            if initial_slots is None
            else initial_slots
        )
        inputs = self.input_norm(inputs)
        keys = self.to_k(inputs)
        values = self.to_v(inputs)
        attention = torch.empty(0, device=inputs.device)

        for _ in range(self.iterations):
            previous = slots
            queries = self.to_q(self.slot_norm(slots))
            logits = torch.einsum("bkd,bnd->bkn", queries, keys) * self.scale
            # Competition is across slots for each visual patch.
            attention = logits.softmax(dim=1) + self.epsilon
            normalized = attention / attention.sum(dim=-1, keepdim=True)
            updates = torch.einsum("bkn,bnd->bkd", normalized, values)

            slots = self.gru(
                updates.reshape(-1, self.dim), previous.reshape(-1, self.dim)
            ).reshape(batch_size, self.num_slots, self.dim)
            slots = slots + self.mlp(self.mlp_norm(slots))

        return slots, attention


class VisualCortex(nn.Module):
    """Learns visual features and object candidates from RGB pixels from random initialization."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        dim = cfg.model_dim
        self.patch_embed = nn.Conv2d(
            3, dim, kernel_size=cfg.patch_size, stride=cfg.patch_size, bias=True
        )
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.normal_(self.mask_token, std=0.02)

        # At the width it was born at, the channels it grew since at zero (growth/width.py).
        patch_position = sincos_2d_position(
            cfg.patches_per_side, cfg.patches_per_side, born_width(cfg)
        )
        if patch_position.shape[-1] < dim:
            patch_position = torch.nn.functional.pad(patch_position, (0, dim - patch_position.shape[-1]))
        self.register_buffer("patch_position", patch_position.unsqueeze(0), persistent=False)

        # rotary=False on purpose: a patch's position is two-dimensional and is
        # already carried by the additive sine/cosine grid above. One-dimensional
        # rotary cannot express it, and swapping one for the other would quietly
        # throw away a dimension of the image.
        self.frame_encoder = build_encoder(cfg, cfg.frame_encoder_layers, rotary=False)
        # Perception is modulated by what the rest of the brain currently holds, so
        # looking-for and idle-looking are not the same computation.
        self.top_down = TopDownModulation(dim)
        self.slot_attention = SlotAttention(
            dim=dim,
            born=born_width(cfg),
            num_slots=cfg.num_object_slots,
            iterations=cfg.slot_iterations,
            hidden_dim=2 * dim,
        )

        self.decoder = nn.Sequential(
            nn.Linear(2 * dim, 2 * dim),
            nn.GELU(),
            nn.Linear(2 * dim, cfg.patch_pixels + 1),
        )

        # Identity: what a thing *is*, separately from where it is or how it is lit.
        # Recognition keyed on the whole-scene latent fails the moment the room changes;
        # keyed on a slot's identity embedding it does not, because the slot has already
        # separated the person from the background.
        self.identity_head = nn.Sequential(
            nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, cfg.identity_dim)
        )

        # The window's scene summary (``latent``) is what audio-visual alignment pairs
        # with what was heard (``senses.py``), and that is the only objective that
        # trains it: a brain made without hearing integrates the frames with nothing
        # learned (``integrates``), as it builds nothing else that only served an
        # absent sense (``brain/modalities.py``).
        self.integrates = integrates(cfg)
        if self.integrates:
            self.temporal_cls = nn.Parameter(torch.zeros(1, 1, dim))
            self.temporal_position = nn.Parameter(
                torch.randn(1, cfg.video_frames + 1, dim) * 0.02
            )
            # Also rotary=False: the learned temporal embedding below spans at most
            # video_frames + 1 positions, which is short, bounded, and already learned.
            self.temporal_encoder = build_encoder(cfg, cfg.temporal_encoder_layers, rotary=False)

    def _mask_patches(self, tokens: torch.Tensor) -> torch.Tensor:
        if not self.training or self.cfg.visual_mask_ratio <= 0.0:
            return tokens
        mask = torch.rand(tokens.shape[:2], device=tokens.device) < self.cfg.visual_mask_ratio
        return torch.where(mask.unsqueeze(-1), self.mask_token.to(tokens.dtype), tokens)

    def _decode_slots(
        self, slots: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Decode slots to raw RGB patches with soft ownership masks.

        This is the largest activation in the model: it materializes
        ``batch x frames x slots x patches`` rows through a wide MLP. The caller
        decodes a subset of frames, which is what makes long sequences affordable —
        reconstruction does not need every frame to supply its gradient.
        """
        batch, frames, slot_count, dim = slots.shape
        patch_count = self.cfg.patch_count
        position = self.patch_position.to(dtype=slots.dtype)
        position = position[:, None, None, :, :].expand(
            batch, frames, slot_count, patch_count, dim
        )
        slot_grid = slots.unsqueeze(3).expand(-1, -1, -1, patch_count, -1)
        decoded = self.decoder(torch.cat([slot_grid, position], dim=-1))
        patch_rgb = decoded[..., : self.cfg.patch_pixels]
        mask_logits = decoded[..., self.cfg.patch_pixels :]
        masks = mask_logits.softmax(dim=2)
        reconstructed_patches = (patch_rgb * masks).sum(dim=2)
        reconstruction = self._unpatchify(reconstructed_patches)
        return reconstruction, masks.squeeze(-1)

    def _unpatchify(self, patches: torch.Tensor) -> torch.Tensor:
        batch, frames, patch_count, patch_pixels = patches.shape
        side = self.cfg.patches_per_side
        patch = self.cfg.patch_size
        expected = side * side
        if patch_count != expected or patch_pixels != self.cfg.patch_pixels:
            raise ValueError("Unexpected patch tensor shape")
        pixels = patches.reshape(batch, frames, side, side, 3, patch, patch)
        pixels = pixels.permute(0, 1, 4, 2, 5, 3, 6).contiguous()
        return pixels.reshape(batch, frames, 3, self.cfg.image_size, self.cfg.image_size)

    def forward(
        self,
        video: torch.Tensor,
        decode: bool = True,
        modulation: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """See a window ``video`` ``(batch, frames, 3, H, W)``. Patches are embedded, partly masked while
        training, scaled by the top-down ``modulation`` and encoded per frame; slot attention groups
        each frame into object slots, starting from the previous frame's so identities persist. Returns
        the window's ``latent`` ``(batch, dim)``, the ``slots`` ``(batch, frames, K, dim)``, the patch
        attention, one ``identity`` vector per slot per frame, and with ``decode`` the reconstruction of
        a few evenly spaced frames from the slots and each slot's decoder mask."""
        batch, frames, channels, height, width = video.shape
        if channels != 3 or height != self.cfg.image_size or width != self.cfg.image_size:
            raise ValueError(
                f"Expected video [B,T,3,{self.cfg.image_size},{self.cfg.image_size}], "
                f"received {tuple(video.shape)}"
            )

        patches = self.patch_embed(video.reshape(batch * frames, channels, height, width))
        tokens = patches.flatten(2).transpose(1, 2)
        tokens = self._mask_patches(tokens + self.patch_position.to(tokens.dtype))
        if modulation is not None:
            # Repeated per frame: every frame in the window is seen in the same context.
            tokens = self.top_down(tokens, modulation.repeat_interleave(frames, dim=0))
        tokens = self.frame_encoder(tokens).reshape(
            batch, frames, self.cfg.patch_count, self.cfg.model_dim
        )

        frame_slots: List[torch.Tensor] = []
        frame_attention: List[torch.Tensor] = []
        previous_slots: Optional[torch.Tensor] = None
        for frame_index in range(frames):
            current_slots, attention = self.slot_attention(
                tokens[:, frame_index], initial_slots=previous_slots
            )
            frame_slots.append(current_slots)
            frame_attention.append(attention)
            # Reusing prior slots as initialization creates temporal object identity pressure.
            previous_slots = current_slots

        slots = torch.stack(frame_slots, dim=1)
        attention = torch.stack(frame_attention, dim=1)

        scene_tokens = slots.mean(dim=2)
        if self.integrates:
            cls = self.temporal_cls.expand(batch, -1, -1)
            temporal = torch.cat([cls, scene_tokens], dim=1)
            temporal = temporal + self.temporal_position[:, : frames + 1]
            latent = self.temporal_encoder(temporal)[:, 0]
        else:
            latent = scene_tokens.mean(dim=1)

        result: Dict[str, torch.Tensor] = {
            "latent": latent,
            "slots": slots,
            "patch_attention": attention,
            # [B, T, K, identity_dim] — one identity vector per object per frame.
            "identity": torch.nn.functional.normalize(self.identity_head(slots), dim=-1),
        }
        if decode:
            # Evenly spaced frames rather than the first N, so the decoder sees the
            # whole window's motion rather than only its opening instant.
            chosen = torch.linspace(
                0, frames - 1, min(self.cfg.decode_frames, frames), device=video.device
            ).round().long().unique()
            reconstruction, masks = self._decode_slots(slots[:, chosen])
            result["reconstruction"] = reconstruction
            result["decoder_masks"] = masks
            result["decoded_frames"] = chosen
        return result
