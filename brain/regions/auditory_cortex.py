"""Auditory cortex (superior temporal lobe).

Hearing needs time. The previous version pooled two seconds of audio into a single
vector, which discards the temporal structure phonemes are made of — no amount of
downstream capacity can recover a word from an average. This one keeps the sequence:
log-mel frames at 80/second are subsampled and encoded, and what comes out is a
sequence the rest of the brain can attend over.

Three heads read that sequence:

* a **masked-mel** reconstruction head, which is how acoustic structure is learned in
  the first place (self-supervised, no transcript required);
* a **CTC** head over the byte vocabulary, which is how speech becomes words;
* prosody is measured directly from the mel by ``brain/selfhood/affect.py``, which is what the affect system
  appraises and what a transcript throws away.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from ..audio import AudioFrontEnd
from ..config import Config, born_width
from ..data.tokenizer import ByteTokenizer
from ._encoder import build_encoder, sinusoidal_position
from .modulation import TopDownModulation


class AuditoryCortex(nn.Module):
    """Waveform -> mel frames -> encoded acoustic sequence, plus hearing heads."""

    # Two stride-2 convolutions: 80 frames/s becomes 20 tokens/s, which is comfortably
    # above the ~10 phonemes/s of speech while cutting the sequence length fourfold.
    SUBSAMPLE = 4

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        dim = cfg.model_dim

        self.front_end = AudioFrontEnd(cfg)
        self.subsample = nn.Sequential(
            nn.Conv1d(cfg.mel_bins, dim // 2, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv1d(dim // 2, dim, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
        )
        self.mask_token = nn.Parameter(torch.zeros(1, 1, cfg.mel_bins))
        nn.init.normal_(self.mask_token, std=0.02)

        # Rotary, not absolute: an utterance longer than the training window still
        # gets sensible positions, and utterance length varies freely.
        self.encoder = build_encoder(cfg, cfg.auditory_layers, rotary=True)
        self.norm = nn.LayerNorm(dim)

        # Reconstruct the masked mel frames from context. Predicting every frame the
        # subsampling collapsed keeps the head aligned with the input resolution.
        self.reconstruct = nn.Linear(dim, cfg.mel_bins * self.SUBSAMPLE)
        # Characters, always — independent of the language path's vocabulary. CTC
        # over characters is the reliable form; over a teacher's 150k subwords it
        # spreads gradient across rows that almost never fire, which at full brain size
        # is 0.43B parameters doing next to nothing. Hearing turns sound into spelling;
        # reading the spelling as words is the language cortex's job.
        self.ctc_head = nn.Linear(dim, ByteTokenizer.VOCAB_SIZE)

        self.top_down = TopDownModulation(dim)
        self.pooled_query = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.pool_attention = nn.MultiheadAttention(
            dim, cfg.transformer_heads, dropout=cfg.dropout, batch_first=True
        )

    def frames_for(self, samples: int) -> int:
        """Encoded tokens produced for a waveform of ``samples`` length."""
        mel_frames = samples // self.cfg.mel_hop + 1
        return -(-mel_frames // self.SUBSAMPLE)

    def _mask(self, mel: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Replace a random span of frames with a learned token; return (input, mask)."""
        if not self.training or self.cfg.audio_mask_ratio <= 0.0:
            return mel, torch.zeros(mel.shape[:2], dtype=torch.bool, device=mel.device)
        mask = torch.rand(mel.shape[:2], device=mel.device) < self.cfg.audio_mask_ratio
        masked = torch.where(mask.unsqueeze(-1), self.mask_token.to(mel.dtype), mel)
        return masked, mask

    def forward(
        self,
        waveform: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
        mask_input: bool = True,
        modulation: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Hear ``waveform`` ``(batch, samples)``. The log-mel is (optionally) masked, subsampled and
        encoded into ``frames`` ``(batch, positions, dim)``, which the top-down ``modulation`` scales;
        attention pooling gives one ``latent`` ``(batch, dim)``. ``lengths`` (samples per row) marks the
        padded positions in ``padding_mask``. With ``mask_input`` it also rebuilds the hidden mel
        (``mel_reconstruction``, with ``mel_mask``), which is how it learns to hear."""
        mel = self.front_end(waveform).to(self.subsample[0].weight.dtype)
        observed, mel_mask = (self._mask(mel) if mask_input else (mel, None))

        tokens = self.subsample(observed.transpose(1, 2)).transpose(1, 2)
        if not self.encoder.rotary:
            tokens = tokens + sinusoidal_position(
            tokens.shape[1], tokens.shape[-1], tokens.device, tokens.dtype, born=born_width(self.cfg)
        )
        tokens = self.top_down(tokens, modulation)

        padding_mask = None
        if lengths is not None:
            # Samples to mel frames (``center=True`` gives n // hop + 1), then to encoder
            # positions, rounding up: a position that saw any real frame is real.
            valid = torch.arange(tokens.shape[1], device=tokens.device)
            padding_mask = valid.unsqueeze(0) >= (
                (lengths // self.cfg.mel_hop + 1 + self.SUBSAMPLE - 1) // self.SUBSAMPLE
            ).unsqueeze(1)
            # An all-padded row would make attention produce NaN; keep one live column.
            padding_mask[:, 0] = False

        encoded = self.norm(self.encoder(tokens, src_key_padding_mask=padding_mask))

        query = self.pooled_query.expand(encoded.shape[0], -1, -1).to(encoded.dtype)
        pooled, _ = self.pool_attention(
            query, encoded, encoded, key_padding_mask=padding_mask, need_weights=False
        )

        result: Dict[str, torch.Tensor] = {
            "frames": encoded,
            "latent": pooled.squeeze(1),
            "mel": mel,
            "padding_mask": padding_mask,
        }
        if mel_mask is not None:
            batch, tokens_out, _ = encoded.shape
            rebuilt = self.reconstruct(encoded).reshape(
                batch, tokens_out * self.SUBSAMPLE, self.cfg.mel_bins
            )
            result["mel_reconstruction"] = rebuilt[:, : mel.shape[1]]
            result["mel_mask"] = mel_mask
        return result

    def log_probs(self, frames: torch.Tensor) -> torch.Tensor:
        """Byte log-probabilities per encoded frame, for CTC."""
        return self.ctc_head(frames).float().log_softmax(dim=-1)

