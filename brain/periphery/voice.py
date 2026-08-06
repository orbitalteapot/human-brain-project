"""Text to speech: the brain's own voice, or a borrowed one.

The learned voice predicts log-mel and resynthesizes through Griffin-Lim, so what you
hear is genuinely what the vocal cortex produced. It is robotic — that is inherent to
phase reconstruction, not a sign of undertraining — and before the voice has trained it
is babble, which is honest rather than broken.

Piper covers the gap. Its mel frames are also a training target for the vocal cortex,
so as with the ear the borrowed one teaches the real one.
"""

from __future__ import annotations

import io
import wave
from typing import Dict, Optional, Protocol, Union

import numpy as np
import torch

from ..audio import GriffinLim
from ..config import Config


class VoiceBackend(Protocol):
    """Anything that can turn text into audio."""

    name: str
    sample_rate: int

    def say(self, text: str, state: Optional[torch.Tensor] = None) -> np.ndarray:
        """Return a mono float32 waveform."""
        ...


class LearnedVoice:
    """The brain's own vocal cortex, resynthesized with Griffin-Lim."""

    name = "learned"

    def __init__(
        self,
        model,
        cfg: Config,
        device: Union[str, torch.device] = "cpu",
        griffin_lim_iters: int = 48,
    ):
        self.model = model
        self.cfg = cfg
        self.device = torch.device(device)
        self.sample_rate = cfg.sample_rate
        self.vocoder = GriffinLim(cfg, n_iter=griffin_lim_iters).to(self.device)

    @torch.no_grad()
    def say(self, text: str, state: Optional[torch.Tensor] = None) -> np.ndarray:
        from ..data.tokenizer import ByteTokenizer

        if state is None:
            state = torch.zeros(1, self.cfg.model_dim, device=self.device, dtype=self.cfg.torch_dtype)
        state = state.reshape(1, -1).to(self.device, self.cfg.torch_dtype)

        tokens = None
        if text.strip():
            tokens = (
                ByteTokenizer(self.cfg.text_tokens).encode(text).unsqueeze(0).to(self.device)
            )

        # Roughly 80 mel frames per second, with a floor so very short utterances still
        # get enough frames for Griffin-Lim to have something to work with.
        frames = max(int(len(text) * 4) + 40, self.cfg.mel_frames // 2)
        mel = self.model.vocalize(state, tokens, frames=frames)
        waveform = self.vocoder(mel.float(), length=self.vocoder.samples_for(frames))
        return waveform.squeeze(0).cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def babble(self, state: Optional[torch.Tensor] = None, frames: int = 160) -> np.ndarray:
        """Speak without text — what the voice sounds like before it has words."""
        if state is None:
            state = torch.randn(1, self.cfg.model_dim, device=self.device) * 0.5
        state = state.reshape(1, -1).to(self.device, self.cfg.torch_dtype)
        mel = self.model.vocalize(state, None, frames=frames)
        waveform = self.vocoder(mel.float(), length=self.vocoder.samples_for(frames))
        return waveform.squeeze(0).cpu().numpy().astype(np.float32)


class PiperVoice:
    """Piper TTS, used as a fallback and as a mel target for the learned voice."""

    name = "piper"

    def __init__(self, model_path: str, config_path: Optional[str] = None):
        from piper import PiperVoice as _Piper  # lazy: an optional dependency

        self.voice = _Piper.load(model_path, config_path=config_path)
        self.sample_rate = int(self.voice.config.sample_rate)

    def say(self, text: str, state: Optional[torch.Tensor] = None) -> np.ndarray:
        if not text.strip():
            return np.zeros(0, dtype=np.float32)
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as handle:
            self.voice.synthesize(text, handle)
        buffer.seek(0)
        with wave.open(buffer, "rb") as handle:
            raw = handle.readframes(handle.getnframes())
        return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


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


def build_voice(
    backend: str, model=None, cfg: Optional[Config] = None, device="cpu", **kwargs
) -> VoiceBackend:
    """Construct a voice, falling back to the learned one if the borrowed one is absent."""
    if backend == "learned":
        if model is None or cfg is None:
            raise ValueError("the learned voice needs a model and a config")
        return LearnedVoice(model, cfg, device)
    if backend == "piper":
        try:
            return PiperVoice(**kwargs)
        except Exception as error:
            if model is not None and cfg is not None:
                print(f"Piper unavailable ({error}); using the brain's own voice.")
                return LearnedVoice(model, cfg, device)
            raise
    raise ValueError(f"unknown voice backend {backend!r}")
