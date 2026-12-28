"""Frozen pretrained sense encoders, as feature servers run them.

The owner's decision: the senses become frozen pretrained encoders — vision DINOv2
ViT-B/14 (``facebook/dinov2-base``), hearing the encoder of Whisper large-v3-turbo —
and everything trainable stays on the coordinator. A frozen encoder is a pure function
of a window: it needs no gradient, no optimizer and no state but its weights, so it can
run on any machine that holds it, on any windows, in any order, ahead of time.

**Where they run.** On the feature hosts, never on the coordinator: the Spark holds only
what is trained. The coordinator keeps each encoder's *spec* and its weights'
*fingerprint* (``digest``) to check the hosts against, and builds an encoder itself only
when its owner says so (``--encode-on-coordinator``, a single-machine setup). Every
construction is counted (``constructed()``), which is how a test holds that promise.

This module lives beside the senses rather than in ``brain.regionparallel`` (which
re-exports it): the brain's borrowed senses need the specs and geometry below, and the
agency must not import the region-parallel package even indirectly.

The interface is one call on a batch of raw windows:

``VisionEncoder``   ``video [N, T, 3, H, W]`` in [0, 1] → ``patches [N, T, P, D]`` (the
                    patch tokens, average-pooled ``pool``×``pool`` to the scene grid —
                    32×32 at 448 px pooled 4×4, or 16×16 at 224 px pooled 2×2, is 64 per
                    frame) and ``cls [N, T, D]``, in fp16
``HearingEncoder``  ``audio [N, S]`` at 16 kHz → ``frames [N, F, D]``: Whisper's
                    log-mel, its encoder, frames average-pooled ``pool``× (2 s → 100
                    encoder frames → 25 at 4×), in fp16

``SpeakerEncoder``  ``audio [N, S]`` at 16 kHz → ``embedding [N, 512]``: a borrowed
                    speaker-verification model (WavLM Base+ x-vector,
                    ``microsoft/wavlm-base-plus-sv``) for the people memory's voice
                    prints (``brain/memory/voiceprint.py``) — not a sense: raw input only
                    (an utterance), asked for by conversations, never by training

``encode(window_ids) -> features`` is what a host serves (``host.py``) and what the
coordinator asks of its hosts (``features.FeaturePool.encode``).

Each encoder is built from a *spec* — a small JSON dict the coordinator sends — so every
host builds the same function: ``{"kind": "dinov2", "name": "facebook/dinov2-base"}``
loads pretrained weights from the host's own Hugging Face cache, and only from there (with
the hub offline for the load: ``brain.hub``; the owner fetches them once with
``scripts/fetch_models.py``); ``{"kind": "dinov2", "stand_in": {...}, "seed": 0}`` builds
a small randomly initialised model from a config (what the tests use: nothing is
downloaded). ``digest()`` fingerprints the weights in fp32, before they are cast for the
device — and for vision the size it reads a frame at and its pool, which make another
function of the same weights — and the coordinator refuses a host whose fingerprint
differs from the others' — features from two different functions would be one sense
seeing two worlds (a 224 px host beside a 448 px one), while a GPU host in fp16 and a CPU
host in fp32 serve the same function and may work side by side. A GPU whose fp16 is slow (a
GeForce GTX 10xx, Pascal 6.1: ``brain.machines.inference_precision``) runs them in fp32, as the
CPU does (``brain.machines.host_dtype``).

**DINOv2 at 448 px.** Its checkpoints carry a 37×37 position table (518 px, the size its
training ended at); ``transformers``' ``Dinov2Embeddings`` interpolates the table
(bicubic, in fp32) to whatever grid a frame gives, with no flag to pass (5.27.1, as
installed here: ``interpolate_pos_encoding`` is called on every forward and returns the
table unchanged only when the grids agree). So 224 px reads it at 16×16 and 448 px at
32×32, both interpolated from 37×37. ``VisionEncoder`` checks the tokens it gets back are
the frame's grid, so a library that did not interpolate fails loudly rather than seeing
a cut-off table.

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


#: Frozen encoders built in this process, by kind — the coordinator must stay at zero
#: unless its owner asked it to encode (``--encode-on-coordinator``).
_CONSTRUCTED: Dict[str, int] = {}


def constructed() -> int:
    """How many frozen encoders this process has built."""
    return sum(_CONSTRUCTED.values())


def geometry_digest(weights: str, image_size: int, pool: int) -> str:
    """A vision encoder's fingerprint: its weights', with the size it reads a frame at and
    the pool it hands the scene grid through."""
    text = f"{weights}|image {int(image_size)}|pool {int(pool)}"
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _digest(module: torch.nn.Module) -> str:
    hasher = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        hasher.update(name.encode())
        flat = value.detach().float().reshape(-1).cpu()
        hasher.update(flat[:: max(1, flat.numel() // 4096)].numpy().tobytes())
        hasher.update(str(float(flat.sum())).encode())
    return hasher.hexdigest()[:16]


class _Frozen:
    """A frozen pretrained encoder as a host serves it: built from a spec, fingerprinted, never
    trained and never copied. Subclasses say what their ``features`` are; calling the encoder
    returns them on the CPU."""

    name = ""
    modality = ""
    raw_only = False             # serves raw input only, never a corpus window (speaker)

    def __init__(self, model: torch.nn.Module, spec: dict, device="cpu",
                 dtype: torch.dtype = torch.float32):
        _CONSTRUCTED[self.name] = _CONSTRUCTED.get(self.name, 0) + 1
        self.spec = dict(spec)
        self.device = torch.device(device)
        self.dtype = dtype
        # Fingerprinted in fp32, before the cast: a GPU host's fp16 copy and a CPU host's
        # fp32 copy are one function, so the coordinator accepts both side by side (and
        # the people memory keys every voice print by the speaker model's fingerprint).
        self._fingerprint = _digest(model.float())
        self.model = model.to(self.device, dtype).eval()
        for param in self.model.parameters():
            param.requires_grad_(False)

    def __deepcopy__(self, memo):
        # Shared, never copied: an EMA copy of a sense, or a snapshot of a session,
        # uses the same frozen function.
        return self

    @property
    def parameters(self) -> int:
        """How many parameters the encoder has."""
        return sum(p.numel() for p in self.model.parameters())

    def digest(self) -> str:
        """The fingerprint of its weights (and, for vision, its geometry): what the coordinator checks a
        host's encoder against."""
        return self._fingerprint

    def features(self, windows: torch.Tensor) -> Dict[str, torch.Tensor]:
        """The features in fp16, left on the encoder's device."""
        raise NotImplementedError

    def __call__(self, windows: torch.Tensor) -> Dict[str, torch.Tensor]:
        """What a host sends: the features in fp16, on the CPU — bit for bit what
        ``features`` gives (the cast to fp16 happens on the device, before the copy)."""
        return {name: value.cpu() for name, value in self.features(windows).items()}

    def raw(self, windows: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Raw input a coordinator sent (a live camera, an utterance): ``__call__``."""
        return self(windows)


def fit(pixels: torch.Tensor, size: int) -> torch.Tensor:
    """Frames ``[N, 3, H, W]`` in [0, 1] at ``size`` x ``size``: how the vision encoder
    resizes what it is given (bilinear, antialiased), so a caller that resizes first — a
    face's crop (``brain/memory/faces.py``) — gives the encoder exactly what it would have
    made itself."""
    if pixels.shape[-1] == size and pixels.shape[-2] == size:
        return pixels
    return F.interpolate(pixels.float(), size=(size, size), mode="bilinear",
                         align_corners=False, antialias=True)


#: Frames through DINOv2 at once at 224 px; fewer at a larger size (a quarter at 448), so a
#: shard's frames (``sequence_length`` x ``video_frames``, 128 at the presets) hold the
#: same working memory on the host at any size. Each frame is its own forward: the
#: features do not depend on the chunk.
FRAMES_PER_PASS = 64


class VisionEncoder(_Frozen):
    """DINOv2 over each frame of a window."""

    name, modality = VISION, "video"

    def __init__(self, model, spec: dict, device="cpu", dtype=torch.float32):
        super().__init__(model, spec, device, dtype)
        self.image_size = int(spec.get("image_size", 224))
        self.pool = int(spec.get("pool", 2))
        self.patch = int(self.model.config.patch_size)
        self.registers = int(getattr(self.model.config, "num_register_tokens", 0) or 0)
        self.chunk = max(1, int(FRAMES_PER_PASS * (224.0 / self.image_size) ** 2))
        # The size and the pool make another function of the same weights: in the
        # fingerprint, so a 224 px host and a 448 px host are never one sense.
        self._fingerprint = geometry_digest(self._fingerprint, self.image_size, self.pool)

    def raw(self, windows: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Frames a coordinator sent: as floats in [0, 1], or as 8-bit pixels (``uint8``, sent only
        where exact), which are the same frames once divided by 255 in float32."""
        if windows.dtype == torch.uint8:
            windows = windows.to(torch.float32) / 255.0
        return self(windows)

    @property
    def side(self) -> int:
        """Patches a side of the scene grid it hands a sense."""
        return self.image_size // self.patch // self.pool

    @property
    def table_side(self) -> int:
        """Patches a side of the position table the model was made with."""
        positions = int(self.model.embeddings.position_embeddings.shape[1]) - 1
        return int(round(positions ** 0.5))

    def describe(self) -> str:
        """Its geometry in one line: frame size, patch grid, position table and pooling."""
        grid = self.image_size // self.patch
        return (f"{self.image_size} px, {grid}x{grid} patches (position table {self.table_side}x"
                f"{self.table_side}{', interpolated' if self.table_side != grid else ''}) pooled "
                f"{self.pool}x{self.pool} to {self.side}x{self.side}")

    @torch.inference_mode()
    def features(self, video: torch.Tensor) -> Dict[str, torch.Tensor]:
        """``video`` ``(N, T, 3, H, W)`` in [0, 1] to ``patches`` ``(N, T, P, D)`` (pooled to the scene
        grid) and ``cls`` ``(N, T, D)``, in fp16 on the encoder's device. Frames go through in chunks
        of ``chunk``; each frame's features do not depend on the chunk."""
        batch, frames = video.shape[:2]
        flat = video.reshape(batch * frames, *video.shape[2:])
        parts = [self._frames(flat[i:i + self.chunk]) for i in range(0, flat.shape[0], self.chunk)]
        patches = torch.cat([p[0] for p in parts]) if len(parts) > 1 else parts[0][0]
        cls = torch.cat([p[1] for p in parts]) if len(parts) > 1 else parts[0][1]
        return {"patches": patches.reshape(batch, frames, -1, patches.shape[-1]),
                "cls": cls.reshape(batch, frames, -1)}

    def _frames(self, pixels: torch.Tensor):
        """One pass: frames ``[n, 3, H, W]`` → ``(patches [n, P, D], cls [n, D])`` in fp16."""
        pixels = fit(pixels.to(self.device, torch.float32), self.image_size)
        mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1)
        hidden = self.model(pixel_values=((pixels - mean) / std).to(self.dtype)).last_hidden_state
        side = self.image_size // self.patch
        if hidden.shape[1] != 1 + self.registers + side * side:
            raise RuntimeError(
                f"DINOv2 gave {hidden.shape[1] - 1 - self.registers} patch tokens for a "
                f"{self.image_size} px frame, not {side * side}: this transformers does not "
                f"interpolate its {self.table_side}x{self.table_side} position table")
        cls = hidden[:, 0]
        patches = hidden[:, 1 + self.registers:].reshape(pixels.shape[0], side, side, -1)
        pool = self.pool
        while pool > 1:
            # In steps of 2, each rounded to fp16 as it would be sent: a 4x4 pool is then
            # exactly the 2x2 pool of the 2x2 pool's features, so a brain whose scene grid
            # grew finer (``borrowed.py``: ``grow_grid``) pools the hosts' finer features to
            # the very features its coarser grid had.
            step = 2 if pool % 2 == 0 else pool
            patches = F.avg_pool2d(patches.permute(0, 3, 1, 2).float(), step)
            patches = patches.permute(0, 2, 3, 1).to(torch.float16)
            pool //= step
        return (patches.reshape(pixels.shape[0], -1, patches.shape[-1]).to(torch.float16),
                cls.to(torch.float16))

    @classmethod
    def build(cls, spec: dict, device="cpu") -> "VisionEncoder":
        """The DINOv2 a spec names, from the local model cache only, or a randomly initialized stand-in
        built from the spec's config with its own seed (the global random stream is left as it was).
        fp16 on a GPU, fp32 on the CPU and on a GPU whose fp16 is slow (``host_dtype``)."""
        from transformers import Dinov2Config, Dinov2Model

        from brain.machines import host_dtype

        dtype = host_dtype(device)
        if spec.get("name"):
            from brain.hub import cached

            model = cached(Dinov2Model.from_pretrained, spec["name"])    # the cache only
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
    def features(self, audio: torch.Tensor) -> Dict[str, torch.Tensor]:
        """``audio`` ``(N, S)`` at 16 kHz to ``frames`` ``(N, F, D)`` in fp16: Whisper's log-mel, padded or
        cut to the encoder's positions, through the encoder, average-pooled ``pool`` times."""
        mel = self.log_mel(audio.reshape(-1, audio.shape[-1]))
        # Whisper's second convolution halves the mel frames, so its positions take twice
        # as many frames: the window is padded or cut to exactly that.
        wanted = 2 * int(self.model.config.max_source_positions)
        if mel.shape[-1] < wanted:
            mel = F.pad(mel, (0, wanted - mel.shape[-1]))
        frames = self.model(mel[..., :wanted].to(self.device, self.dtype)).last_hidden_state
        if self.pool > 1:
            frames = F.avg_pool1d(frames.transpose(1, 2).float(), self.pool,
                                  ceil_mode=True).transpose(1, 2)
        return {"frames": frames.reshape(*audio.shape[:-1], *frames.shape[1:])
                .to(torch.float16)}

    @property
    def window_samples(self) -> int:
        """Samples in one window at 16 kHz."""
        return int(round(float(self.spec.get("window_seconds", 2.0)) * 16_000))

    def long(self, audio: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Audio of any length, ``[N, S]``: cut into windows, each encoded exactly as a
        media window is, and the frames laid end to end — ``[N, windows x F, D]``. An
        utterance is heard by the same function as a moment of the life."""
        audio = audio.reshape(-1, audio.shape[-1])
        size = self.window_samples
        count = max(1, -(-audio.shape[-1] // size))
        padded = F.pad(audio.float(), (0, count * size - audio.shape[-1]))
        frames = self(padded.reshape(-1, size))["frames"]
        return {"frames": frames.reshape(audio.shape[0], count * frames.shape[1], -1)}

    def raw(self, audio: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Raw audio of any length, heard window by window as ``long`` does."""
        return self.long(audio)

    @classmethod
    def build(cls, spec: dict, device="cpu", window_seconds: float = 2.0) -> "HearingEncoder":
        """Whisper's encoder as a spec names it (from the local model cache only), or a randomly
        initialized stand-in, with its position table cut to one window's positions (50 a second) so
        a window is not padded to Whisper's thirty seconds. fp16 on a GPU, fp32 on the CPU and on a GPU
        whose fp16 is slow (``host_dtype``)."""
        from transformers import WhisperConfig
        from transformers.models.whisper.modeling_whisper import WhisperEncoder

        from brain.machines import host_dtype

        dtype = host_dtype(device)
        # Encoder positions for one window: 100 mel frames a second, halved by its conv.
        positions = int(round(float(spec.get("window_seconds", window_seconds)) * 50))
        if spec.get("name"):
            from transformers import WhisperModel

            from brain.hub import cached

            model = cached(WhisperModel.from_pretrained, spec["name"]).encoder   # the cache only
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


# >>> speaker: a borrowed speaker-verification model, for the people memory's voice prints
SPEAKER = "speaker"
#: The owner's speaker model: WavLM Base+ with an x-vector head, fine-tuned for speaker
#: verification on VoxCeleb1 (``WavLMForXVector``; loads through ``transformers``, no
#: other dependency). ~101M parameters (94.4M WavLM Base+, ~6.7M x-vector head), 512-d
#: embeddings, 16 kHz raw audio in. Why this one, its published accuracy and its licence:
#: ``brain/memory/voiceprint.py``.
SPEAKER_MODEL = "microsoft/wavlm-base-plus-sv"


class SpeakerNotFetched(RuntimeError):
    """The speaker model is not in this machine's Hugging Face cache."""


def _Offline():
    """The hub libraries in offline mode for a load (``brain.hub.offline``)."""
    from brain.hub import offline

    return offline()


class SpeakerEncoder(_Frozen):
    """Who is speaking: an utterance's raw 16 kHz audio in, one unit-length speaker
    embedding out (the x-vector head's ``embeddings``). Raw input only — a microphone's
    utterance, a world voice — never a corpus window. Float32 out: a print is compared
    by cosine against thresholds a few hundredths apart, and it is 2 KB."""

    name, modality = SPEAKER, "audio"
    raw_only = True

    def __init__(self, model, spec: dict, device="cpu", dtype=torch.float32,
                 normalize: bool = False):
        super().__init__(model, spec, device, dtype)     # fingerprinted in fp32 there
        self.normalize = bool(normalize)
        self.max_samples = int(float(spec.get("max_seconds", 20.0)) * 16_000)

    @torch.inference_mode()
    def features(self, audio: torch.Tensor) -> Dict[str, torch.Tensor]:
        """One unit-length speaker embedding ``(N, D)`` in fp32 for each utterance in ``audio`` ``(N, S)``
        at 16 kHz, cut to ``max_seconds`` (and, where the model's own feature extractor does so,
        normalized to zero mean and unit variance first)."""
        audio = audio.reshape(-1, audio.shape[-1]).float()[:, : self.max_samples]
        if self.normalize:   # the checkpoint's own feature extractor: zero mean, unit variance
            audio = (audio - audio.mean(-1, keepdim=True)) / (audio.std(-1, keepdim=True) + 1e-7)
        out = self.model(input_values=audio.to(self.device, self.dtype)).embeddings
        return {"embedding": F.normalize(out.float(), dim=-1)}

    @classmethod
    def build(cls, spec: dict, device="cpu") -> "SpeakerEncoder":
        """The speaker model a spec names, from this machine's cache only (``SpeakerNotFetched`` when it
        was never fetched), taking its normalization from the cached feature extractor where there is
        one; or a randomly initialized stand-in. fp16 on a GPU, fp32 on the CPU and on a GPU whose fp16
        is slow (``host_dtype``)."""
        from transformers import WavLMConfig, WavLMForXVector

        from brain.machines import host_dtype

        dtype = host_dtype(device)
        normalize = bool(spec.get("normalize", False))
        if spec.get("name"):
            # From this machine's cache only: fetched once by its owner
            # (``scripts/measure_voices.py --fetch``), never downloaded while it lives.
            with _Offline():
                try:
                    model = WavLMForXVector.from_pretrained(spec["name"], local_files_only=True)
                except (OSError, ValueError) as error:
                    raise SpeakerNotFetched(
                        f"{spec['name']} is not in this machine's Hugging Face cache; fetch "
                        f"it once with `python scripts/measure_voices.py --fetch`") from error
                try:
                    from transformers import AutoFeatureExtractor

                    extractor = AutoFeatureExtractor.from_pretrained(spec["name"],
                                                                     local_files_only=True)
                    normalize = bool(getattr(extractor, "do_normalize", normalize))
                except Exception:   # no preprocessor config cached: the spec's word stands
                    pass
        else:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(spec.get("seed", 0)))
                model = WavLMForXVector(WavLMConfig(**spec["stand_in"]))
        return cls(model, spec, device, dtype, normalize=normalize)


def speaker_stand_in_spec(width: int = 16, seed: int = 0) -> dict:
    """A tiny randomly initialised WavLM x-vector model built from a config (tests, dry
    runs): the real model's code path and shapes, nothing downloaded — and, being
    random, it recognises no one."""
    return {"kind": "wavlm-sv", "seed": seed, "stand_in": {
        "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 2,
        "intermediate_size": 64, "conv_dim": [32] * 7, "num_conv_pos_embeddings": 16,
        "num_conv_pos_embedding_groups": 2, "num_buckets": 32, "max_bucket_distance": 64,
        "tdnn_dim": [32, 32, 32, 32, 64], "xvector_output_dim": int(width),
        "num_labels": 2}}


def speaker_spec(value: Optional[str]) -> Optional[dict]:
    """``cfg.speaker_encoder`` as a spec: a model name (``SPEAKER_MODEL`` by default),
    ``stand-in[:width[:seed]]``, a JSON spec, or ``""``/``off`` for none (voices are then
    known by their signature alone)."""
    value = str(value if value is not None else SPEAKER_MODEL).strip()
    if not value or value.lower() in ("off", "none", "signature"):
        return None
    if value.startswith("{"):
        spec = json.loads(value)
    elif value.startswith("stand-in"):
        parts = value.split(":")
        spec = speaker_stand_in_spec(width=int(parts[1]) if len(parts) > 1 and parts[1] else 16,
                                     seed=int(parts[2]) if len(parts) > 2 and parts[2] else 0)
    else:
        spec = {"kind": "wavlm-sv", "name": value}
    if spec.get("kind") != "wavlm-sv":
        raise ValueError(f"speaker_encoder must be a wavlm-sv model, got {spec.get('kind')!r}")
    return spec


def voice_specs(cfg) -> Dict[str, dict]:
    """The speaker model a conversation asks the feature hosts for: one, when the brain
    has a microphone (it is made with hearing) and ``cfg.speaker_encoder`` names one."""
    from ..modalities import hears

    spec = speaker_spec(getattr(cfg, "speaker_encoder", SPEAKER_MODEL))
    return {SPEAKER: spec} if spec is not None and hears(cfg) else {}


def raw_only(spec: dict) -> bool:
    """Whether an encoder serves raw input only (never a media batch's windows)."""
    return bool(getattr(KINDS.get(spec.get("kind")), "raw_only", False))
# <<< speaker


KINDS = {"dinov2": VisionEncoder, "whisper": HearingEncoder,
         "wavlm-sv": SpeakerEncoder}                                         # speaker


def build_encoder(spec: dict, device="cpu") -> _Frozen:
    """The frozen encoder ``spec`` describes, on ``device``. Raises ``ValueError`` for an unknown kind."""
    kind = spec.get("kind")
    if kind not in KINDS:
        raise ValueError(f"unknown encoder kind {kind!r}; expected one of {sorted(KINDS)}")
    return KINDS[kind].build(spec, device=device)


def key(spec: dict) -> str:
    """A spec as a canonical string, so two specs can be compared and used as a key."""
    return json.dumps(spec, sort_keys=True)


def to_device(encoder: _Frozen, device) -> _Frozen:
    """Move a built encoder (fp16 on a GPU, fp32 on the CPU and on a GPU whose fp16 is slow)."""
    from brain.machines import host_dtype

    device = torch.device(device)
    if encoder.device != device:
        encoder.dtype = host_dtype(device)
        encoder.model = encoder.model.to(device, encoder.dtype)
        encoder.device = device
    return encoder


# --------------------------------------------------------------------- the specs
#: DINOv2's patch, in pixels (ViT-S/B/L/g /14).
DINOV2_PATCH = 14
#: The scene grid the brain sees, patches a side (``Config.vision_grid``).
SCENE_GRID = 8


def vision_pool_for(image_size: int, patch: int = DINOV2_PATCH, grid: int = SCENE_GRID) -> int:
    """The pool that brings a frame's patch grid to ``grid`` a side: ``image_size / patch /
    grid`` (2 at 224 px, 4 at 448 px for DINOv2's 14-pixel patches and an 8x8 grid), at
    least 1 — a frame with fewer patches than the grid is handed whole."""
    return max(1, (int(image_size) // int(patch)) // max(int(grid), 1))


def pretrained_specs(image_size: int = 448, window_seconds: float = 2.0,
                     grid: int = SCENE_GRID) -> Dict[str, dict]:
    """The owner's choice: DINOv2 ViT-B/14 and Whisper large-v3-turbo's encoder."""
    return {
        VISION: {"kind": "dinov2", "name": "facebook/dinov2-base",
                 "image_size": image_size, "pool": vision_pool_for(image_size, DINOV2_PATCH, grid)},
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
    # The larger DINOv2 ViTs (``spark-max``'s vision: brain/machines.py), the same 14-pixel
    # patches: their published sizes and widths, to verify on first download.
    "facebook/dinov2-large": {"parameters": 304_400_000, "width": 1024},
    "facebook/dinov2-giant": {"parameters": 1_136_000_000, "width": 1536},
    "openai/whisper-large-v3-turbo": {"parameters": 635_000_000, "width": 1280},
    SPEAKER_MODEL: {"parameters": 101_100_000, "width": 512},                 # speaker
}


def feature_bytes(spec: dict, cfg) -> int:
    """Bytes of one window's features on the wire (fp16)."""
    if spec["kind"] == "wavlm-sv":                     # speaker: one fp32 embedding
        return 4 * feature_width(spec)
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
    """The parameter count of the pretrained model ``spec`` names; None for a stand-in or an unknown one."""
    if spec.get("name") in PRETRAINED:
        return PRETRAINED[spec["name"]]["parameters"]
    return None


# ------------------------------------------------------ geometry, from a spec alone
def feature_width(spec: dict) -> int:
    """The width of the features an encoder hands a sense."""
    stand_in = spec.get("stand_in") or {}
    if spec["kind"] == "wavlm-sv":                     # speaker: the x-vector's width
        return int(stand_in.get("xvector_output_dim")
                   or PRETRAINED.get(spec.get("name"), {}).get("width", 512))
    if spec["kind"] == "dinov2":
        return int(stand_in.get("hidden_size")
                   or PRETRAINED.get(spec.get("name"), {}).get("width", 768))
    return int(stand_in.get("d_model")
               or PRETRAINED.get(spec.get("name"), {}).get("width", 1280))


def grid_side(spec: dict) -> int:
    """Patches per side of a frame's pooled grid: the scene grid (8 for DINOv2/14 at 448 px
    pooled 4x4, and at 224 px pooled 2x2)."""
    patch = int((spec.get("stand_in") or {}).get("patch_size", 14))
    return int(spec.get("image_size", 224)) // patch // int(spec.get("pool", 2))


def frames_per_window(spec: dict) -> int:
    """Hearing's positions per window: 50 a second, pooled (2 s at 4x is 25)."""
    positions = int(round(float(spec.get("window_seconds", 2.0)) * 50))
    return -(-positions // int(spec.get("pool", 4)))


def samples_per_frame(spec: dict, sample_rate: int = 16_000) -> float:
    """Audio samples each of hearing's positions covers."""
    return float(spec.get("window_seconds", 2.0)) * sample_rate / frames_per_window(spec)


def specs_for(cfg) -> Dict[str, dict]:
    """The encoders a configuration's borrowed senses read, as specs — one per sense it
    is made with (``cfg.modalities``).

    ``cfg.vision_encoder`` / ``cfg.hearing_encoder`` are a model name (the owner's
    DINOv2-B and Whisper large-v3-turbo by default), ``stand-in[:width[:seed]]`` (a small
    randomly initialised model built from a config — tests and dry runs; nothing is
    downloaded), or a spec as JSON. The vision encoder reads frames at
    ``cfg.image_size``; hearing reads the configured window."""
    image, seconds = int(cfg.image_size), float(cfg.window_seconds)
    from ..modalities import senses

    made_with = senses(cfg)    # a sense it was made without has no encoder, no host
    out = {}
    for modality, field, kind, pool in ((VISION, "vision_encoder", "dinov2", 0),
                                        (HEARING, "hearing_encoder", "whisper", cfg.hearing_pool)):
        if modality not in made_with:
            continue
        value = str(getattr(cfg, field) or "").strip()
        if value.startswith("{"):
            spec = json.loads(value)
        elif value.startswith("stand-in"):
            parts = value.split(":")
            width = int(parts[1]) if len(parts) > 1 and parts[1] else 32
            seed = int(parts[2]) if len(parts) > 2 and parts[2] else 0
            spec = stand_in_specs(image_size=image, window_seconds=seconds, width=width,
                                  seed=seed)[modality]
            if pool:
                spec["pool"] = int(pool)
        else:
            spec = pretrained_specs(image, seconds)[modality]
            spec["name"] = value or spec["name"]
            if pool:
                spec["pool"] = int(pool)
        if spec.get("kind") != kind:
            raise ValueError(f"{field} must be a {kind} encoder, got {spec.get('kind')!r}")
        if modality == VISION and not value.startswith("{"):
            # The pool follows the image size, to the scene grid the brain is made with
            # (``cfg.vision_grid``); a config that fixed the pool keeps it.
            patch = int((spec.get("stand_in") or {}).get("patch_size", DINOV2_PATCH))
            fixed = int(getattr(cfg, "vision_pool", 0) or 0)
            spec["pool"] = fixed or vision_pool_for(image, patch, int(getattr(cfg, "vision_grid",
                                                                              SCENE_GRID)))
        out[modality] = spec
    return out
