"""Auditory cortex (superior temporal lobe).

Randomly initialized acoustic encoder retained for prosody and non-speech sounds.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..config import Config


class AuditoryCortex(nn.Module):
    """Randomly initialized acoustic encoder retained for prosody and non-speech sounds."""

    def __init__(self, cfg: Config):
        super().__init__()
        dim = cfg.model_dim
        self.register_buffer("window", torch.hann_window(400), persistent=False)
        self.network = nn.Sequential(
            nn.Conv2d(1, 64, 5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(128, dim, 3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        spectrum = torch.stft(
            waveform,
            n_fft=512,
            hop_length=160,
            win_length=400,
            window=self.window,
            return_complex=True,
        )
        log_magnitude = torch.log1p(spectrum.abs()).unsqueeze(1)
        return self.network(log_magnitude).flatten(1)
