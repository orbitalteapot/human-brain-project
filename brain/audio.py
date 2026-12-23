"""The cochlea: waveform -> log-mel, and a way to render that log-mel back to sound.

This is the one place the audio representation is defined, so everything that hears —
the auditory cortex in training, the ear in the live interface — works on the same
spectrogram.

Nothing here is learned. A mel filterbank is fixed frequency transduction — the
biological cochlea does the same job with a basilar membrane — and Griffin-Lim is
a deterministic phase-reconstruction algorithm, not a trained vocoder. The learned
part starts downstream, in the auditory cortex.

Griffin-Lim exists here for *listening back*, not for speaking. The being has no voice;
what it renders to audio is what its ear took in and what its auditory cortex rebuilt
from a masked version of it, so a human can hear how well it is hearing.
"""

from __future__ import annotations

import io
import math
import wave
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

# Log-mel is normalized to roughly zero mean / unit variance before it reaches the
# brain. These constants are calibrated for speech; recompute them over a corpus if
# the input distribution changes substantially.
MEL_MEAN = -5.0
MEL_STD = 2.0

# Floor before the log, so silence maps to a finite value instead of -inf.
MEL_FLOOR = 1e-5


def _hz_to_mel(hz: torch.Tensor | float) -> torch.Tensor | float:
    return 2595.0 * math.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: torch.Tensor) -> torch.Tensor:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def mel_filterbank(
    sample_rate: int, n_fft: int, n_mels: int, fmin: float, fmax: float
) -> torch.Tensor:
    """Triangular mel filters, ``[n_mels, n_fft // 2 + 1]``. HTK mel scale."""
    n_freqs = n_fft // 2 + 1
    freqs = torch.linspace(0.0, sample_rate / 2.0, n_freqs)

    # n_mels + 2 equally-spaced points in mel space give each filter its left edge,
    # peak, and right edge.
    edges = _mel_to_hz(
        torch.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2)
    )

    lower = edges[:-2].unsqueeze(1)
    center = edges[1:-1].unsqueeze(1)
    upper = edges[2:].unsqueeze(1)
    freqs = freqs.unsqueeze(0)

    rising = (freqs - lower) / (center - lower).clamp_min(1e-8)
    falling = (upper - freqs) / (upper - center).clamp_min(1e-8)
    return torch.minimum(rising, falling).clamp_min(0.0)


class AudioFrontEnd(nn.Module):
    """Waveform -> normalized log-mel frames ``[B, frames, mel_bins]``."""

    def __init__(self, cfg):
        super().__init__()
        self.sample_rate = cfg.sample_rate
        self.n_fft = cfg.mel_n_fft
        self.hop = cfg.mel_hop
        self.win_length = cfg.mel_win_length
        self.mel_bins = cfg.mel_bins

        self.register_buffer("window", torch.hann_window(self.win_length), persistent=False)
        self.register_buffer(
            "mel_basis",
            mel_filterbank(
                cfg.sample_rate, cfg.mel_n_fft, cfg.mel_bins, cfg.mel_fmin, cfg.mel_fmax
            ),
            persistent=False,
        )

    def spectrogram(self, waveform: torch.Tensor) -> torch.Tensor:
        """Linear magnitude spectrogram ``[B, n_freqs, frames]``, always fp32.

        ``torch.stft`` has no autocast kernel, and the window is a registered buffer —
        which means the trainer's blanket ``model.to(dtype=bfloat16)`` casts it along
        with every weight. Forcing ``.float()`` on both the waveform and the window is
        what keeps the stated intent true after that cast; relying on the buffer's
        declared dtype is what broke it.
        """
        with torch.autocast(device_type=waveform.device.type, enabled=False):
            spectrum = torch.stft(
                waveform.float(),
                n_fft=self.n_fft,
                hop_length=self.hop,
                win_length=self.win_length,
                window=self.window.float(),
                center=True,
                return_complex=True,
            )
        return spectrum.abs()

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """Log-mel ``[B, frames, mel_bins]``, in the dtype the caller handed in.

        The filterbank projection and the log stay in fp32 on purpose. A mel bin of
        near-silence is a very small number, and taking its logarithm in bf16 — eight
        bits of mantissa — quantizes the quiet half of the spectrum into steps the
        auditory cortex then has to learn around. The cast happens after.
        """
        magnitude = self.spectrogram(waveform)
        mel = torch.einsum("mf,bft->bmt", self.mel_basis.float(), magnitude)
        log_mel = mel.clamp_min(MEL_FLOOR).log()
        normalized = ((log_mel - MEL_MEAN) / MEL_STD).transpose(1, 2)
        return normalized.to(waveform.dtype)


def to_wav_bytes(waveform: np.ndarray, sample_rate: int) -> bytes:
    """PCM-16 WAV, which is what the browser plays back."""
    clipped = np.clip(waveform, -1.0, 1.0)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes((clipped * 32767.0).astype(np.int16).tobytes())
    return buffer.getvalue()


class GriffinLim(nn.Module):
    """Normalized log-mel -> waveform, by iterative phase reconstruction.

    The auditory cortex represents spectrogram magnitude; phase is not represented
    anywhere in the brain, exactly as the auditory system does not represent absolute
    phase. Griffin-Lim recovers a plausible phase from magnitude alone so that what was
    heard — and what the cortex reconstructed of it — can be played back and judged by
    ear. It sounds characteristically robotic; that is inherent to the method.
    """

    def __init__(self, cfg, n_iter: int = 60, momentum: float = 0.99):
        super().__init__()
        self.n_fft = cfg.mel_n_fft
        self.hop = cfg.mel_hop
        self.win_length = cfg.mel_win_length
        self.n_iter = n_iter
        self.momentum = momentum

        self.register_buffer("window", torch.hann_window(self.win_length), persistent=False)
        basis = mel_filterbank(
            cfg.sample_rate, cfg.mel_n_fft, cfg.mel_bins, cfg.mel_fmin, cfg.mel_fmax
        )
        # Pseudo-inverse maps mel energies back to linear frequency bins. Lossy —
        # the filterbank is not invertible — but enough for intelligible speech.
        self.register_buffer("mel_basis_inverse", torch.linalg.pinv(basis), persistent=False)

    def samples_for(self, frames: int) -> int:
        """Waveform length that re-analyzes to exactly ``frames`` frames.

        With ``center=True`` the analysis produces ``1 + samples // hop`` frames, so the
        inverse is ``(frames - 1) * hop``. Getting this wrong by one costs an
        iteration-time shape mismatch rather than a warning.
        """
        return max(frames - 1, 0) * self.hop

    @torch.no_grad()
    def forward(self, log_mel: torch.Tensor, length: Optional[int] = None) -> torch.Tensor:
        """``log_mel`` is ``[B, frames, mel_bins]`` normalized; returns ``[B, samples]``."""
        mel = ((log_mel.float() * MEL_STD) + MEL_MEAN).exp().transpose(1, 2)
        magnitude = torch.einsum(
            "fm,bmt->bft", self.mel_basis_inverse.float(), mel.float()
        ).clamp_min(0.0)
        if length is None:
            length = self.samples_for(magnitude.shape[-1])

        angle = torch.zeros_like(magnitude)
        previous = torch.zeros_like(magnitude, dtype=torch.complex64)
        waveform = None
        for _ in range(self.n_iter):
            spectrum = torch.polar(magnitude, angle)
            # Fast Griffin-Lim: step past the plain projection along the direction
            # the last iteration moved in. Converges in far fewer iterations.
            if self.momentum > 0.0:
                spectrum = spectrum + self.momentum * (spectrum - previous)
            previous = torch.polar(magnitude, angle)

            waveform = torch.istft(
                spectrum,
                n_fft=self.n_fft,
                hop_length=self.hop,
                win_length=self.win_length,
                window=self.window.float(),
                center=True,
                length=length,
            )
            rebuilt = torch.stft(
                waveform,
                n_fft=self.n_fft,
                hop_length=self.hop,
                win_length=self.win_length,
                window=self.window.float(),
                center=True,
                return_complex=True,
            )
            angle = rebuilt.angle()
            # A caller-supplied length need not correspond to a whole number of frames,
            # so re-analysis can come back a frame short or long. Align to the
            # magnitude rather than letting the next iteration fail on the shape.
            frames = magnitude.shape[-1]
            if angle.shape[-1] != frames:
                angle = (
                    angle[..., :frames]
                    if angle.shape[-1] > frames
                    else torch.nn.functional.pad(angle, (0, frames - angle.shape[-1]))
                )

        if waveform is None:  # n_iter == 0
            waveform = torch.istft(
                torch.polar(magnitude, angle),
                n_fft=self.n_fft,
                hop_length=self.hop,
                win_length=self.win_length,
                window=self.window.float(),
                center=True,
                length=length,
            )
        return waveform
