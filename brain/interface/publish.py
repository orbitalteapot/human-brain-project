"""Turning training state into something watchable.

Packs metrics, reconstructions, slot masks, and audio into a dashboard frame. The audio
is always *incoming* audio — what the ear took in and what the auditory cortex rebuilt
from a masked copy of it. The being produces no sound of its own.

Everything here is best-effort and cheap: the dashboard exists so a long run can be
watched, and it must never become a reason the run is slower or a source of crashes.
"""

from __future__ import annotations

import base64
from typing import Any, Dict, List, Optional

import numpy as np
import torch

# Distinct hues for slot ownership overlays, cycled if there are more slots than colours.
_SLOT_COLOURS = np.array(
    [
        [88, 166, 255], [63, 185, 80], [210, 153, 34], [248, 81, 73],
        [188, 140, 255], [57, 197, 207], [219, 109, 40], [255, 255, 255],
        [255, 123, 172], [140, 233, 154], [255, 212, 121], [161, 161, 170],
    ],
    dtype=np.float32,
)


def _to_rgb_bytes(frame: torch.Tensor) -> List[int]:
    """``[3, H, W]`` in [0,1] to a flat RGB byte list the browser can paint."""
    array = frame.detach().float().clamp(0, 1).cpu().numpy()
    return (array.transpose(1, 2, 0) * 255).astype(np.uint8).reshape(-1).tolist()


def slot_overlay(masks: torch.Tensor, image_size: int, patches_per_side: int) -> List[int]:
    """Colour every pixel by whichever slot owns its patch.

    This is the panel where object separation becomes visible: at first one colour
    floods the frame, and objects emerging as distinct regions is what progress in the
    visual cortex actually looks like.
    """
    owner = masks.detach().float().argmax(dim=0).cpu().numpy()  # [patches]
    colours = _SLOT_COLOURS[owner % len(_SLOT_COLOURS)]
    grid = colours.reshape(patches_per_side, patches_per_side, 3)
    scale = image_size // patches_per_side
    upscaled = np.repeat(np.repeat(grid, scale, axis=0), scale, axis=1)
    return upscaled.astype(np.uint8).reshape(-1).tolist()


def encode_audio(waveform: torch.Tensor, sample_rate: int) -> Optional[str]:
    """Base64 WAV, or None if there is nothing to hear."""
    from ..audio import to_wav_bytes

    if waveform is None or waveform.numel() == 0:
        return None
    array = waveform.detach().float().reshape(-1).cpu().numpy()
    peak = float(np.abs(array).max())
    if peak > 0:
        array = array / peak  # normalize, or early quiet output is inaudible
    return base64.b64encode(to_wav_bytes(array, sample_rate)).decode("ascii")


class TrainingPublisher:
    """Builds dashboard frames, throttled so it never paces the training loop."""

    def __init__(self, broadcast, cfg, every: int = 1, media_every: int = 20):
        self.broadcast = broadcast
        self.cfg = cfg
        # Every call publishes by default. The trainers only call this at --log-every,
        # so throttling again here multiplied the two intervals together and left the
        # dashboard looking frozen — a frame every fifty steps at ordinary settings.
        self.every = max(every, 1)
        # Reconstructions and audio cost real work, so they refresh far less often
        # than the numbers do. Counted in publishes, not steps.
        self.media_every = max(media_every, 1)
        self.calls = 0

    def should_publish(self) -> bool:
        """Whether this call is one of the ``every``-th that publishes."""
        return self.calls % self.every == 0

    @torch.no_grad()
    def publish(
        self,
        metrics: Dict[str, Any],
        curriculum=None,
        outputs: Optional[Dict[str, torch.Tensor]] = None,
        video: Optional[torch.Tensor] = None,
        vocoder=None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Send one dashboard frame: the metrics, the curriculum's summary and anything in ``extra``;
        every ``media_every`` publishes also the vision panel and the audio. A failure building a media
        panel leaves it out rather than stopping the run."""
        self.calls += 1
        if not self.should_publish():
            return

        frame: Dict[str, Any] = {"metrics": metrics}
        if curriculum is not None:
            frame["curriculum"] = curriculum.summary()
        if extra:
            frame.update(extra)

        heavy = self.calls % self.media_every == 0
        if heavy and outputs is not None:
            try:
                frame["vision"] = self._vision(outputs, video)
            except Exception:
                pass  # never let the dashboard break a run
            try:
                frame["audio"] = self._audio(outputs, vocoder)
            except Exception:
                pass

        self.broadcast.publish(frame)

    def _vision(self, outputs, video) -> Dict[str, Any]:
        """The vision panel: the first input frame, the visual cortex's reconstruction of it (grown
        senses only: borrowed ones rebuild features, not pixels) and the slots' ownership of the patch
        grid, as flat RGB byte lists."""
        vision: Dict[str, Any] = {}
        if video is not None:
            vision["input"] = _to_rgb_bytes(video[0, 0])
        borrowed = getattr(self.cfg, "senses", "grown") == "pretrained"
        side = self.cfg.patches_per_side
        if borrowed:
            # Borrowed vision rebuilds frozen features, not pixels: there is no picture
            # of its reconstruction, but its slots' ownership of the patch grid is one.
            from ..regions.frozen import grid_side, specs_for

            side = grid_side(specs_for(self.cfg)["vision"])
        elif "visual_reconstruction" in outputs:
            vision["reconstruction"] = _to_rgb_bytes(outputs["visual_reconstruction"][0, 0])
        if "decoder_masks" in outputs:
            vision["slots"] = slot_overlay(outputs["decoder_masks"][0, 0], self.cfg.image_size, side)
        return vision

    def _audio(self, outputs, vocoder) -> Dict[str, Any]:
        """Both panels are the ear: what came in, and what the cortex rebuilt of it.

        Nothing here is the being talking — there is no voice to record. Griffin-Lim is
        used only to make a spectrogram audible, so hearing can be judged by ear.
        """
        if vocoder is None or "mel" not in outputs:
            return {}
        audio: Dict[str, Any] = {}
        mel = outputs["mel"][:1].float()
        length = vocoder.samples_for(mel.shape[1])

        audio["heard"] = encode_audio(vocoder(mel, length=length), self.cfg.sample_rate)
        if "mel_reconstruction" in outputs:
            rebuilt = outputs["mel_reconstruction"][:1].float()
            audio["reconstruction"] = encode_audio(
                vocoder(rebuilt, length=vocoder.samples_for(rebuilt.shape[1])), self.cfg.sample_rate
            )
        return audio
