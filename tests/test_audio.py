"""The cochlea: log-mel analysis and Griffin-Lim resynthesis."""

from __future__ import annotations

import math

import pytest
import torch

from brain.audio import MEL_MEAN, MEL_STD, AudioFrontEnd, GriffinLim, mel_filterbank
from brain.config import Config


@pytest.fixture(scope="module")
def speech_like(cfg):
    """A voiced-sounding signal: 200 Hz fundamental, harmonics, amplitude modulation."""
    moment = torch.arange(cfg.audio_samples).float() / cfg.sample_rate
    wave = sum(torch.sin(2 * math.pi * 200 * k * moment) / k for k in range(1, 6))
    wave = wave * (0.5 + 0.5 * torch.sin(2 * math.pi * 3 * moment))
    return (wave / wave.abs().max()).unsqueeze(0)


def test_filterbank_shape_and_coverage(cfg):
    bank = mel_filterbank(cfg.sample_rate, cfg.mel_n_fft, cfg.mel_bins, cfg.mel_fmin, cfg.mel_fmax)
    assert bank.shape == (cfg.mel_bins, cfg.mel_n_fft // 2 + 1)
    assert (bank >= 0).all(), "triangular filters must be non-negative"
    assert (bank.sum(dim=1) > 0).all(), "every mel band must receive some energy"


def test_filters_ascend_in_frequency(cfg):
    """Mel bands must be ordered low to high, or the spectrogram's axis is meaningless."""
    bank = mel_filterbank(cfg.sample_rate, cfg.mel_n_fft, cfg.mel_bins, cfg.mel_fmin, cfg.mel_fmax)
    peaks = bank.argmax(dim=1)
    assert (peaks[1:] >= peaks[:-1]).all()


def test_frame_count_matches_config(cfg, speech_like):
    """``Config.mel_frames`` is what every downstream module sizes itself from."""
    mel = AudioFrontEnd(cfg)(speech_like)
    assert mel.shape == (1, cfg.mel_frames, cfg.mel_bins)


def test_output_is_roughly_normalized(cfg, speech_like):
    mel = AudioFrontEnd(cfg)(speech_like)
    assert abs(float(mel.mean())) < 3.0
    assert 0.1 < float(mel.std()) < 10.0


def test_silence_maps_to_the_floor_not_negative_infinity(cfg):
    mel = AudioFrontEnd(cfg)(torch.zeros(1, cfg.audio_samples))
    assert torch.isfinite(mel).all()
    expected = (math.log(1e-5) - MEL_MEAN) / MEL_STD
    assert float(mel.min()) == pytest.approx(expected, abs=0.5)


def test_pitch_shows_up_in_different_bands(cfg):
    """A low tone and a high tone must excite different parts of the spectrogram."""
    front_end = AudioFrontEnd(cfg)
    moment = torch.arange(cfg.audio_samples).float() / cfg.sample_rate
    low = front_end(torch.sin(2 * math.pi * 150 * moment).unsqueeze(0)).mean(dim=1)
    high = front_end(torch.sin(2 * math.pi * 3000 * moment).unsqueeze(0)).mean(dim=1)
    assert int(low.argmax()) < int(high.argmax())


def test_griffin_lim_round_trip_preserves_spectrum(cfg, speech_like):
    """Phase is discarded by design, so the honest metric is spectral, not waveform."""
    front_end, vocoder = AudioFrontEnd(cfg), GriffinLim(cfg, n_iter=32)
    mel = front_end(speech_like)
    waveform = vocoder(mel, length=cfg.audio_samples)

    assert waveform.shape == speech_like.shape
    assert torch.isfinite(waveform).all()

    error = (mel - front_end(waveform)).pow(2).mean().sqrt()
    # Against the spread of the target itself: resynthesis must be far closer than
    # a constant would be, without pretending Griffin-Lim is lossless.
    assert float(error) < 0.5 * float(mel.std())


def test_vocoder_moves_with_the_module(cfg):
    """Buffers must be registered, or .to(device) silently leaves them on the CPU."""
    vocoder = GriffinLim(cfg, n_iter=2)
    assert {name for name, _ in vocoder.named_buffers()} == {"window", "mel_basis_inverse"}
    assert {name for name, _ in AudioFrontEnd(cfg).named_buffers()} == {"window", "mel_basis"}


def test_batches_are_independent(cfg, speech_like):
    """Row 1 must not leak into row 0 — batched inference in the live loop depends on it."""
    front_end = AudioFrontEnd(cfg)
    alone = front_end(speech_like)
    together = front_end(torch.cat([speech_like, torch.zeros_like(speech_like)]))
    assert torch.allclose(alone[0], together[0], atol=1e-5)


def test_hop_gives_the_intended_frame_rate():
    """80 frames/second is what lets phonemes survive; guard the arithmetic."""
    cfg = Config()
    assert cfg.sample_rate / cfg.mel_hop == 80.0
