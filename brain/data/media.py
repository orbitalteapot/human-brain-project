"""Decoding lived experience out of media files.

A video is turned into a stream of synchronized perceptual moments: a short burst of
RGB frames, the audio that played underneath them, and whatever was being said at the
time. Windows are yielded in order, in overlapping-free succession, because the brain
learns by predicting the next moment from the current one — shuffling would destroy
the only temporal signal there is.

PyAV is imported lazily: the 3D-free interface and the text/speech corpora do not need
it, and ``import brain`` should not require a video stack.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterator, List, Sequence, Tuple, Union

import numpy as np
import torch
from torch.utils.data import IterableDataset

from ..config import Config
from ._shard import shard
from .tokenizer import tokenizer_for

SUPPORTED = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v"}

# Preferred first; transcribe.py writes the former.
TRANSCRIPT_SUFFIXES = (".transcript.jsonl", ".jsonl")

#: The longest gap in a file's timestamps lived as black and silence; a longer jump is a
#: broken timestamp, and filling it would be hours of nothing.
MAX_GAP_SECONDS = 600.0
#: Windows a window stays open behind the newest frame decoded: a container interleaves
#: its streams loosely, and a frame demuxed after the next window began is still placed
#: in its own (up to this many windows late; later still, in the earliest one open).
LATE_WINDOWS = 1


def find_media(root: Union[str, Path]) -> List[Path]:
    """Every supported media file under ``root``, recursively, in stable order.

    Prefers the cached index written by ``scripts/index_corpus.py``. This function runs
    once per DataLoader worker, so on a life-sized corpus — hundreds of thousands of
    files, very likely on external storage — walking the tree here means twenty
    simultaneous recursive scans every time a trainer starts. The cache turns that into
    one file read.

    No cache means walking, because a worker must never *build* the index: twenty
    workers racing to build the same one would each do the whole job.
    """
    from .corpus_index import cached_paths, walk

    root = Path(root)
    if root.is_file():
        return [root] if root.suffix.lower() in SUPPORTED else []
    cached = cached_paths(root)
    if cached is not None:
        return cached
    return walk(root)


def load_transcript(path: Path) -> List[Tuple[float, float, str]]:
    """Read a ``*.transcript.jsonl`` sidecar as ``(start, end, text)`` segments.

    Malformed lines are skipped rather than fatal — a partially written sidecar from
    an interrupted transcription run should cost that segment, not the whole file.
    """
    for suffix in TRANSCRIPT_SUFFIXES:
        sidecar = path.with_suffix("").with_name(path.stem + suffix)
        if sidecar.exists():
            break
    else:
        return []

    segments: List[Tuple[float, float, str]] = []
    for line in sidecar.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
            text = str(record["text"]).strip()
            if text:
                segments.append((float(record["start"]), float(record["end"]), text))
        except (ValueError, KeyError, TypeError):
            continue
    return segments


def _text_for_window(
    segments: Sequence[Tuple[float, float, str]], start: float, end: float
) -> str:
    """Join every transcript segment overlapping ``[start, end)``."""
    spoken = [text for seg_start, seg_end, text in segments if seg_start < end and seg_end > start]
    return " ".join(spoken)


def _scaled_size(width: int, height: int, target: int) -> Tuple[int, int]:
    """Scale so the short side is ``target``, preserving aspect ratio for a later crop."""
    if width <= 0 or height <= 0:
        return target, target
    if width < height:
        return target, max(target, round(height * target / width))
    return max(target, round(width * target / height)), target


def _center_crop(frame: np.ndarray, size: int) -> np.ndarray:
    """Center-crop ``[H, W, 3]`` to ``size x size``. Squashing instead would teach the
    visual cortex that object shape depends on the source's aspect ratio."""
    height, width = frame.shape[:2]
    top = max((height - size) // 2, 0)
    left = max((width - size) // 2, 0)
    return frame[top : top + size, left : left + size]


def _resample_frames(frames: List[np.ndarray], count: int, size: int) -> np.ndarray:
    """Pick ``count`` frames evenly across the window, ``[count, 3, size, size]`` in [0, 1]."""
    if not frames:
        return np.zeros((count, 3, size, size), dtype=np.float32)
    indices = np.linspace(0, len(frames) - 1, count).round().astype(int)
    picked = np.stack([frames[i] for i in indices])  # [count, H, W, 3] uint8
    return np.ascontiguousarray(picked.transpose(0, 3, 1, 2)).astype(np.float32) / 255.0


def _fit_audio(chunks: List[np.ndarray], samples: int) -> Tuple[np.ndarray, bool]:
    """Concatenate and pad/trim to exactly ``samples``. Returns (audio, was_present)."""
    if not chunks:
        return np.zeros(samples, dtype=np.float32), False
    audio = np.concatenate(chunks).astype(np.float32).reshape(-1)
    if audio.size >= samples:
        return audio[:samples], True
    padded = np.zeros(samples, dtype=np.float32)
    padded[: audio.size] = audio
    return padded, True


_HWACCEL: Dict[str, object] = {}


def hardware_decoder(enabled: bool):
    """A CUDA (NVDEC) decode context, or None to decode on the CPU.

    Built once per process and cached: constructing one per file would create and tear
    down a CUDA context for every video.

    Worth knowing before enabling it. NVDEC is a *separate* engine from the SMs, so it
    does not steal compute from training — but each decoding process holds its own CUDA
    context, roughly 200-300 MB of VRAM. With sixteen DataLoader workers that is several
    gigabytes taken from the training budget. Each worker also decodes far faster, so
    the right pairing is GPU decode with *few* workers, not many.
    """
    if not enabled:
        return None
    if "context" in _HWACCEL:
        return _HWACCEL["context"]

    context = None
    try:
        import av
        from av.codec.hwaccel import HWAccel

        if "cuda" in av.codec.hwaccel.hwdevices_available():
            # Software fallback stays on, so a codec NVDEC cannot handle (or a driver
            # that is not working) costs speed rather than the run.
            context = HWAccel(device_type="cuda", allow_software_fallback=True)
    except Exception:
        context = None
    _HWACCEL["context"] = context
    return context


def decode_media_windows(
    path: Union[str, Path], cfg: Config, frames: bool = True, video: bool = True
) -> Iterator[Dict[str, object]]:
    """Yield consecutive perceptual windows from one media file, in order.

    Each window is ``window_seconds`` of wall-clock media: ``video_frames`` RGB frames
    sampled evenly across it, the matching mono waveform at ``sample_rate``, and any
    transcript text spoken during it.

    If hardware decoding is enabled but produces nothing — a broken driver rather than an
    unsupported codec, which ``allow_software_fallback`` does not cover — the file is
    decoded again on the CPU and hardware decoding is switched off for the rest of the
    run. Slow training is recoverable; silently training on an empty corpus is not.

    ``video=False`` (a brain made without sight): the video stream is never decoded —
    not a frame — and the windows are cut on the sound's own timestamps.
    """
    if not video:
        yield from _decode(path, cfg, None, False, video=False)
        return
    if getattr(cfg, "gpu_decode", False) and hardware_decoder(True) is not None:
        produced = False
        for window in _decode(path, cfg, hardware_decoder(True), frames):
            produced = True
            yield window
        if produced:
            return
        _HWACCEL["context"] = None
        print(
            f"GPU decode produced nothing for {Path(path).name} — the NVDEC path is not "
            f"working (driver?). Falling back to CPU decoding for the rest of this run."
        )
    yield from _decode(path, cfg, None, frames)


def _decode(path: Union[str, Path], cfg: Config, accelerator,
            keep_frames: bool = True, video: bool = True) -> Iterator[Dict[str, object]]:
    """``keep_frames=False``: every frame is still decoded — window boundaries are the
    same whatever is kept — but none is converted, cropped or kept. The coordinator of a
    run with borrowed senses on feature hosts needs no pixels: the hosts read them."""
    import av  # lazy: only video training needs a decoder

    path = Path(path)
    segments = load_transcript(path)
    size = cfg.image_size
    span = cfg.window_seconds

    try:
        container = (
            av.open(str(path), hwaccel=accelerator)
            if accelerator is not None
            else av.open(str(path))
        )
    except Exception:  # unreadable/corrupt file — skip it rather than kill the run
        return

    try:
        audio_stream = container.streams.audio[0] if container.streams.audio else None
        if not video:
            # Without sight only the sound is read: no video packet is decoded, and a
            # file with no sound has nothing for this brain.
            if audio_stream is None:
                return
            video_stream = None
        elif not container.streams.video:
            return
        else:
            video_stream = container.streams.video[0]
            video_stream.thread_type = "AUTO"

        duration = float(container.duration / av.time_base) if container.duration else 0.0
        scaled = (_scaled_size(video_stream.width or size, video_stream.height or size, size)
                  if video_stream is not None else (size, size))

        resampler = None
        if audio_stream is not None:
            resampler = av.audio.resampler.AudioResampler(
                format="flt", layout="mono", rate=cfg.sample_rate
            )

        streams = ([video_stream] if video_stream is not None else []) \
            + ([audio_stream] if audio_stream is not None else [])
        # Frames and sound by the window their own timestamps put them in, each window
        # emitted once the decoder is ``LATE_WINDOWS`` past it.
        buckets: Dict[int, Tuple[List[np.ndarray], List[np.ndarray]]] = {}
        state = {"next": 0, "newest": -1}

        def flush(index: int, frames, chunks) -> Dict[str, object]:
            start = index * span
            audio, present = _fit_audio(chunks, cfg.audio_samples)
            text = _text_for_window(segments, start, start + span)
            return {
                "video": (_resample_frames(frames, cfg.video_frames, size) if keep_frames
                          else np.zeros((0,), dtype=np.float32)),
                "audio": audio,
                "text": text,
                "audio_present": present,
                "text_present": bool(text),
                "start": start,
                "duration": span,
                "progress": min(start / duration, 1.0) if duration > 0 else 0.0,
            }

        def emit(limit: int) -> Iterator[Dict[str, object]]:
            """Every window before ``limit`` not yet emitted, in order. A window nothing fell in
            is a gap — silence and black, true of the source, so emitted too — unless the gap
            runs past ``MAX_GAP_SECONDS`` (a broken timestamp, not a pause: skipped)."""
            while state["next"] < limit:
                index = state["next"]
                if index in buckets:
                    yield flush(index, *buckets.pop(index))
                    state["next"] = index + 1
                    continue
                upcoming = min((k for k in buckets if k > index), default=limit)
                if (upcoming - index) * span > MAX_GAP_SECONDS:
                    state["next"] = upcoming
                    continue
                yield flush(index, [], [])
                state["next"] = index + 1

        for frame in container.decode(*streams):
            timestamp = float(frame.pts * frame.time_base) if frame.pts is not None else None
            if timestamp is None:
                continue
            # Its own window, by its own time; one already emitted (a frame later than
            # LATE_WINDOWS) goes to the earliest window still open.
            index = max(int(timestamp // span), state["next"])
            frames, chunks = buckets.setdefault(index, ([], []))
            if isinstance(frame, av.VideoFrame) and not keep_frames:
                frames.append(None)
            elif isinstance(frame, av.VideoFrame):
                rgb = frame.reformat(
                    width=scaled[0], height=scaled[1], format="rgb24"
                ).to_ndarray()
                frames.append(_center_crop(rgb, size))
            elif resampler is not None:
                for resampled in resampler.resample(frame):
                    chunks.append(resampled.to_ndarray().reshape(-1))
            state["newest"] = max(state["newest"], index)
            yield from emit(state["newest"] - LATE_WINDOWS)

        if buckets:
            yield from emit(max(buckets) + 1)
    finally:
        container.close()


class MediaWindowDataset(IterableDataset):
    """Streams sequences of consecutive windows from a folder tree of media.

    Yields ``sequence_length`` *consecutive* windows as one sample, so the trainer can
    carry hippocampal memory across them with truncated BPTT. A sample is a continuous
    stretch of experience, never a shuffled bag of moments.

    Files are sharded across DataLoader workers and across ``RANK``/``WORLD_SIZE``, so
    the loader streams arbitrarily large corpora without holding them in memory.
    """

    SUPPORTED = SUPPORTED

    def __init__(
        self,
        root: Union[str, Path],
        cfg: Config,
        sequence_length: int = 8,
        repeat: bool = True,
        frames: bool = True,
        video: bool = True,
    ):
        """``frames=False``: windows without pixels (``video`` is empty) — for a
        coordinator whose borrowed senses' features come from feature hosts.
        ``video=False``: a brain made without sight — the video stream is not decoded at
        all (windows carry the sound and what was said; ``video`` is empty)."""
        super().__init__()
        self.frames = frames and video
        self.video = video
        if sequence_length < 1:
            raise ValueError("sequence_length must be positive")
        self.root = Path(root)
        self.cfg = cfg
        self.sequence_length = sequence_length
        self.repeat = repeat
        self.paths = find_media(self.root)
        if not self.paths:
            raise FileNotFoundError(
                f"No media files under {self.root} (looked for {sorted(SUPPORTED)})"
            )
        self._tokenizer = tokenizer_for(cfg)

    def _collate(
        self, windows: List[Dict[str, object]], path: Path, stream: str, chunk: int
    ) -> Dict[str, object]:
        """Stack one sample's consecutive windows into tensors: ``video`` ``(S, ...)`` and ``audio``
        ``(S, samples)`` as decoded, ``text`` ``(S, text_tokens)``, a blank ``sensors`` row each, which
        windows had sound and words, the experience they add up to, how far through the file they end,
        and which stream and chunk of a viewing they are."""
        return {
            "video": torch.from_numpy(np.stack([w["video"] for w in windows])),
            "audio": torch.from_numpy(np.stack([w["audio"] for w in windows])),
            "text": torch.stack([self._tokenizer.encode(str(w["text"])) for w in windows]),
            "sensors": torch.zeros(len(windows), self.cfg.sensor_dim),
            "audio_present": torch.tensor([bool(w["audio_present"]) for w in windows]),
            "text_present": torch.tensor([bool(w["text_present"]) for w in windows]),
            "experience_seconds": torch.tensor(
                float(sum(float(w["duration"]) for w in windows))
            ),
            "progress": torch.tensor(float(windows[-1]["progress"])),
            "path": str(path),
            # Identity and position of this chunk within one continuous viewing. The
            # trainer uses them to carry the hippocampal trace from one chunk of a film
            # to the next, so context is the whole film rather than sixteen seconds.
            "stream": stream,
            "chunk": torch.tensor(chunk, dtype=torch.long),
        }

    def __iter__(self) -> Iterator[Dict[str, object]]:
        mine = shard(self.paths)
        viewing = 0
        while True:
            for path in mine:
                # A new id per pass: watching a film a second time is a fresh viewing,
                # not a continuation of the first.
                stream = f"{path}#{viewing}"
                pending: List[Dict[str, object]] = []
                chunk = 0
                for window in decode_media_windows(path, self.cfg, frames=self.frames,
                                                   video=self.video):
                    pending.append(window)
                    if len(pending) == self.sequence_length:
                        yield self._collate(pending, path, stream, chunk)
                        pending = []
                        chunk += 1
                # A trailing partial sequence is dropped: padding it would teach the
                # world model that experience stops at arbitrary points.
            viewing += 1
            if not self.repeat:
                return
