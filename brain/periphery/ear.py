"""Speech to text: the brain's own ear, or a borrowed one.

Both backends satisfy the same protocol, so the interface can switch between them at
runtime and A/B one against the other — which doubles as a progress readout for how the
learned ear is coming along.

Whichever is selected, ``LearnedEar`` is still computed and its transcript still
returned alongside, because the point of the borrowed ear is to bootstrap the real one,
not to replace it. Whisper's output is free, well-aligned supervision for the CTC head.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Protocol, Union

import numpy as np
import torch

from ..config import Config
from ..data.tokenizer import ByteTokenizer
from ..losses import ctc_greedy_decode


class EarBackend(Protocol):
    """Anything that can turn a waveform into text."""

    name: str

    def listen(self, waveform: np.ndarray, sample_rate: int) -> Dict[str, object]:
        """Return ``{"text": str, "confidence": float in 0..1 or None when not known,
        "backend": the ear's ``name``}``."""
        ...


class LearnedEar:
    """The brain's own auditory cortex and CTC head."""

    name = "learned"

    def __init__(self, model, cfg: Config, device: Union[str, torch.device] = "cpu"):
        self.model = model
        self.cfg = cfg
        self.device = torch.device(device)

    @torch.no_grad()
    def listen(self, waveform: np.ndarray, sample_rate: int) -> Dict[str, object]:
        """Transcribe ``waveform`` (resampled to the brain's rate) with the auditory cortex's CTC head,
        greedily. The confidence is the mean probability of the symbol chosen at each frame, which stays
        low until the ear has learned."""
        if sample_rate != self.cfg.sample_rate:
            waveform = _resample(waveform, sample_rate, self.cfg.sample_rate)
        if waveform.size == 0:
            return {"text": "", "confidence": 0.0, "backend": self.name}

        audio = torch.from_numpy(np.ascontiguousarray(waveform)).float().unsqueeze(0)
        audio = audio.to(self.device, self.cfg.torch_dtype)
        log_probs = self.model.hear(audio)

        tokens = ctc_greedy_decode(log_probs)[0]
        # Mean probability of the chosen symbol per frame. Low until the ear is trained,
        # which is exactly what makes it usable as a promotion signal.
        confidence = float(log_probs.max(dim=-1).values.exp().mean())
        return {
            "text": ByteTokenizer.decode(tokens),
            "confidence": confidence,
            "backend": self.name,
        }


class WhisperEar:
    """faster-whisper, used for its transcript only — never for its features.

    Distilling Whisper's encoder into the auditory cortex would import its
    representations wholesale, which is a stronger form of borrowing than using its
    output as labels and saves far less than the label path already does.
    """

    name = "whisper"

    def __init__(self, model_size: str = "small", device: str = "auto", language: Optional[str] = None):
        from faster_whisper import WhisperModel  # lazy: an optional dependency

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        compute_type = "float16" if device == "cuda" else "int8"
        try:
            self.model = WhisperModel(model_size, device=device, compute_type=compute_type)
        except Exception:  # CUDA libraries often mismatch; CPU always works
            self.model = WhisperModel(model_size, device="cpu", compute_type="int8")
        self.language = language

    def listen(self, waveform: np.ndarray, sample_rate: int) -> Dict[str, object]:
        """Transcribe ``waveform`` (resampled to 16 kHz) with Whisper, greedily; the confidence is how
        sure Whisper was of its words (``_recognised``), or None when it did not say."""
        if sample_rate != 16_000:
            waveform = _resample(waveform, sample_rate, 16_000)
        if waveform.size == 0:
            return {"text": "", "confidence": 0.0, "backend": self.name}

        segments, info = self.model.transcribe(
            waveform.astype(np.float32), language=self.language, beam_size=1
        )
        segments = list(segments)
        parts: List[str] = [segment.text.strip() for segment in segments]
        return {
            "text": " ".join(p for p in parts if p),
            "confidence": _recognised(segments),
            "backend": self.name,
        }


def _recognised(segments) -> Optional[float]:
    """How sure Whisper was of its words, as the ASR host says it (``world/asr_host.py``):
    each segment ``exp(avg_logprob) x (1 - no_speech_prob)``, averaged over the segments by
    their characters. None when it did not say. Not how sure it was of the language, which
    says little about the words. The research record keeps it with the line."""
    from world.asr_host import Segment, line_confidence

    return line_confidence([Segment(str(getattr(s, "text", "")), avg_logprob=getattr(s, "avg_logprob", None),
                                    no_speech_prob=getattr(s, "no_speech_prob", None)) for s in segments])


def _resample(waveform: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    """Linear resampling. Adequate here: everything downstream re-analyzes to mel."""
    if source_rate == target_rate or waveform.size == 0:
        return waveform.astype(np.float32)
    count = int(round(waveform.size * target_rate / source_rate))
    positions = np.linspace(0, waveform.size - 1, count, dtype=np.float32)
    return np.interp(positions, np.arange(waveform.size), waveform).astype(np.float32)


def build_ear(
    backend: str, model=None, cfg: Optional[Config] = None, device="cpu", **kwargs
) -> EarBackend:
    """Construct an ear, falling back to the learned one if the borrowed one is absent."""
    if backend == "learned":
        if model is None or cfg is None:
            raise ValueError("the learned ear needs a model and a config")
        return LearnedEar(model, cfg, device)
    if backend == "whisper":
        try:
            return WhisperEar(**kwargs)
        except Exception as error:
            if model is not None and cfg is not None:
                print(f"Whisper unavailable ({error}); using the brain's own ear.")
                return LearnedEar(model, cfg, device)
            raise
    raise ValueError(f"unknown ear backend {backend!r}")
