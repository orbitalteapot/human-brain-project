"""Frozen pretrained sense encoders, as feature servers run them.

The owner's decision: the senses become frozen pretrained encoders — vision DINOv2
ViT-B/14 (``facebook/dinov2-base``), hearing the encoder of Whisper large-v3-turbo —
and everything trainable stays on the coordinator. A frozen encoder is a pure function
of a window: it needs no gradient, no optimizer and no state but its weights, so it can
run on any machine that holds it, on any windows, in any order, ahead of time.

The interface is one call on a batch of raw windows:

``VisionEncoder``   ``video [N, T, 3, H, W]`` in [0, 1] → ``patches [N, T, P, D]`` (the
                    patch tokens, average-pooled ``pool``×``pool`` — 16×16 at 224 px
                    pooled 2×2 is 64 per frame) and ``cls [N, T, D]``, in fp16
``HearingEncoder``  ``audio [N, S]`` at 16 kHz → ``frames [N, F, D]``: Whisper's
                    log-mel, its encoder, frames average-pooled ``pool``× (2 s → 100
                    encoder frames → 25 at 4×), in fp16

``encode(window_ids) -> features`` is what a host serves (``host.py``) and what the
coordinator asks of its hosts (``features.FeaturePool.encode``).

Each encoder is built from a *spec* — a small JSON dict the coordinator sends — so every
host builds the same function: ``{"kind": "dinov2", "name": "facebook/dinov2-base"}``
loads pretrained weights from the host's own Hugging Face cache; ``{"kind": "dinov2",
"stand_in": {...}, "seed": 0}`` builds a small randomly initialised model from a config
(what the tests use: nothing is downloaded). ``digest()`` fingerprints the weights, and
the coordinator refuses a host whose fingerprint differs from the others' — features
from two different functions would be one sense seeing two worlds.

Whisper's encoder is built for 30 s of audio (1,500 positions). A window is 2 s, so its
positional table is cut to the window's length — the encoder then runs on 100 positions
rather than padding every window to 1,500, which would cost fifteen times the compute.
"""

from __future__ import annotations

import hashlib
import json
from typing import Dict, Optional

import torch
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
VISION, HEARING = "vision", "hearing"


def _digest(module: torch.nn.Module) -> str:
    hasher = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        hasher.update(name.encode())
        flat = value.detach().float().reshape(-1).cpu()
        hasher.update(flat[:: max(1, flat.numel() // 4096)].numpy().tobytes())
        hasher.update(str(float(flat.sum())).encode())
    return hasher.hexdigest()[:16]


class _Frozen:
    name = ""
    modality = ""

    def __init__(self, model: torch.nn.Module, spec: dict, device="cpu",
                 dtype: torch.dtype = torch.float32):
        self.spec = dict(spec)
        self.device = torch.device(device)
        self.dtype = dtype
        self.model = model.to(self.device, dtype).eval()
        for param in self.model.parameters():
            param.requires_grad_(False)

    @property
    def parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    def digest(self) -> str:
        return _digest(self.model)

    def __call__(self, windows: torch.Tensor) -> Dict[str, torch.Tensor]:
        raise NotImplementedError


class VisionEncoder(_Frozen):
    """DINOv2 over each frame of a window."""

    name, modality = VISION, "video"

    def __init__(self, model, spec: dict, device="cpu", dtype=torch.float32):
        super().__init__(model, spec, device, dtype)
        self.image_size = int(spec.get("image_size", 224))
        self.pool = int(spec.get("pool", 2))
        self.patch = int(self.model.config.patch_size)
        self.registers = int(getattr(self.model.config, "num_register_tokens", 0) or 0)

    @torch.inference_mode()
    def __call__(self, video: torch.Tensor) -> Dict[str, torch.Tensor]:
        batch, frames = video.shape[:2]
        pixels = video.reshape(batch * frames, *video.shape[2:]).to(self.device, torch.float32)
        if pixels.shape[-1] != self.image_size or pixels.shape[-2] != self.image_size:
            pixels = F.interpolate(pixels, size=(self.image_size, self.image_size),
                                   mode="bilinear", align_corners=False, antialias=True)
        mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1)
        hidden = self.model(pixel_values=((pixels - mean) / std).to(self.dtype)).last_hidden_state
        side = self.image_size // self.patch
        cls = hidden[:, 0]
        patches = hidden[:, 1 + self.registers:].reshape(batch * frames, side, side, -1)
        if self.pool > 1:
            patches = F.avg_pool2d(patches.permute(0, 3, 1, 2).float(), self.pool)
            patches = patches.permute(0, 2, 3, 1)
        patches = patches.reshape(batch, frames, -1, patches.shape[-1])
        return {"patches": patches.to(torch.float16).cpu(),
                "cls": cls.reshape(batch, frames, -1).to(torch.float16).cpu()}

    @classmethod
    def build(cls, spec: dict, device="cpu") -> "VisionEncoder":
        from transformers import Dinov2Config, Dinov2Model

        dtype = torch.float16 if torch.device(device).type == "cuda" else torch.float32
        if spec.get("name"):
            model = Dinov2Model.from_pretrained(spec["name"])
        else:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(spec.get("seed", 0)))
                model = Dinov2Model(Dinov2Config(**spec["stand_in"]))
        return cls(model, spec, device, dtype)


class HearingEncoder(_Frozen):
    """Whisper's encoder over a window's audio, its positions cut to the window."""

    name, modality = HEARING, "audio"

    def __init__(self, model, spec: dict, device="cpu", dtype=torch.float32):
        super().__init__(model, spec, device, dtype)
        from transformers import WhisperFeatureExtractor

        self.pool = int(spec.get("pool", 4))
        bins = int(self.model.config.num_mel_bins)
        extractor = WhisperFeatureExtractor(feature_size=bins)
        self.n_fft, self.hop = extractor.n_fft, extractor.hop_length
        self.filters = torch.tensor(extractor.mel_filters, dtype=torch.float32).T  # [mels, freqs]
        self.window = torch.hann_window(self.n_fft)

    def log_mel(self, audio: torch.Tensor) -> torch.Tensor:
        """Whisper's own log-mel (``whisper.audio.log_mel_spectrogram``), on a batch."""
        spectrum = torch.stft(audio.float().cpu(), self.n_fft, self.hop, window=self.window,
                              return_complex=True)
        power = spectrum[..., :-1].abs() ** 2
        mel = self.filters @ power
        log = mel.clamp(min=1e-10).log10()
        log = torch.maximum(log, log.amax(dim=(-2, -1), keepdim=True) - 8.0)
        return (log + 4.0) / 4.0

    @torch.inference_mode()
    def __call__(self, audio: torch.Tensor) -> Dict[str, torch.Tensor]:
        mel = self.log_mel(audio.reshape(-1, audio.shape[-1]))
        wanted = 2 * int(self.model.config.max_source_positions)
        if mel.shape[-1] < wanted:
            mel = F.pad(mel, (0, wanted - mel.shape[-1]))
        frames = self.model(mel[..., :wanted].to(self.device, self.dtype)).last_hidden_state
        if self.pool > 1:
            frames = F.avg_pool1d(frames.transpose(1, 2).float(), self.pool,
                                  ceil_mode=True).transpose(1, 2)
        return {"frames": frames.reshape(*audio.shape[:-1], *frames.shape[1:])
                .to(torch.float16).cpu()}

    @classmethod
    def build(cls, spec: dict, device="cpu", window_seconds: float = 2.0) -> "HearingEncoder":
        from transformers import WhisperConfig
        from transformers.models.whisper.modeling_whisper import WhisperEncoder

        dtype = torch.float16 if torch.device(device).type == "cuda" else torch.float32
        # Encoder positions for one window: 100 mel frames a second, halved by its conv.
        positions = int(round(float(spec.get("window_seconds", window_seconds)) * 50))
        if spec.get("name"):
            from transformers import WhisperModel

            model = WhisperModel.from_pretrained(spec["name"]).encoder
            table = model.embed_positions.weight.data[:positions].clone()
            model.config.max_source_positions = positions
            model.embed_positions = torch.nn.Embedding(positions, table.shape[1])
            model.embed_positions.weight.data.copy_(table)
            model.embed_positions.requires_grad_(False)
        else:
            settings = dict(spec["stand_in"], max_source_positions=positions)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(spec.get("seed", 0)))
                model = WhisperEncoder(WhisperConfig(**settings))
        return cls(model, spec, device, dtype)


KINDS = {"dinov2": VisionEncoder, "whisper": HearingEncoder}


def build_encoder(spec: dict, device="cpu") -> _Frozen:
    kind = spec.get("kind")
    if kind not in KINDS:
        raise ValueError(f"unknown encoder kind {kind!r}; expected one of {sorted(KINDS)}")
    return KINDS[kind].build(spec, device=device)


def key(spec: dict) -> str:
    return json.dumps(spec, sort_keys=True)


# --------------------------------------------------------------------- the specs
def pretrained_specs(image_size: int = 224, window_seconds: float = 2.0) -> Dict[str, dict]:
    """The owner's choice: DINOv2 ViT-B/14 and Whisper large-v3-turbo's encoder."""
    return {
        VISION: {"kind": "dinov2", "name": "facebook/dinov2-base",
                 "image_size": image_size, "pool": 2},
        HEARING: {"kind": "whisper", "name": "openai/whisper-large-v3-turbo",
                  "window_seconds": window_seconds, "pool": 4},
    }


def stand_in_specs(image_size: int = 28, window_seconds: float = 2.0, width: int = 32,
                   seed: int = 0) -> Dict[str, dict]:
    """Small, randomly initialised, built from configs alone — for tests and dry runs."""
    return {
        VISION: {"kind": "dinov2", "image_size": image_size, "pool": 2, "seed": seed,
                 "stand_in": {"hidden_size": width, "num_hidden_layers": 2,
                              "num_attention_heads": 2, "intermediate_size": 2 * width,
                              "patch_size": 7, "image_size": image_size}},
        HEARING: {"kind": "whisper", "window_seconds": window_seconds, "pool": 4,
                  "seed": seed,
                  "stand_in": {"num_mel_bins": 80, "d_model": width, "encoder_layers": 2,
                               "encoder_attention_heads": 2, "encoder_ffn_dim": 2 * width,
                               "decoder_layers": 1, "decoder_attention_heads": 2,
                               "decoder_ffn_dim": 2 * width}},
    }


#: What each pretrained encoder is, for placement before any host has loaded one:
#: parameters, and the feature width.
PRETRAINED = {
    "facebook/dinov2-base": {"parameters": 86_600_000, "width": 768},
    "openai/whisper-large-v3-turbo": {"parameters": 635_000_000, "width": 1280},
}


def feature_bytes(spec: dict, cfg) -> int:
    """Bytes of one window's features on the wire (fp16)."""
    if spec["kind"] == "dinov2":
        width = (spec.get("stand_in") or {}).get("hidden_size") or \
            PRETRAINED.get(spec.get("name"), {}).get("width", 768)
        patch = (spec.get("stand_in") or {}).get("patch_size", 14)
        side = int(spec.get("image_size", 224)) // patch // int(spec.get("pool", 2))
        return 2 * cfg.video_frames * (side * side + 1) * width
    width = (spec.get("stand_in") or {}).get("d_model") or \
        PRETRAINED.get(spec.get("name"), {}).get("width", 1280)
    frames = -(-int(round(float(spec.get("window_seconds", 2.0)) * 50)) // int(spec.get("pool", 4)))
    return 2 * frames * width


def spec_parameters(spec: dict) -> Optional[int]:
    if spec.get("name") in PRETRAINED:
        return PRETRAINED[spec["name"]]["parameters"]
    return None
