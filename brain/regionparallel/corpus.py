"""Which windows a step trained on, and reading them from a region host's own corpus.

Frames never cross the network. The coordinator's loader decides what a step trains on
and sends each region host only *which* windows those were: for media, the file's path
relative to the corpus root, its size (so a different file under the same name is
caught rather than trained on), and the chunk — the dataset's ``chunk``-th run of
``sequence_length`` consecutive windows; for speech, the utterance's path relative to
the speech root. The host reads them from its own copy (the same files, on its disk or
shared storage) with the same decoder the loader uses, so window ``i`` of a file is the
same moment on both machines.
"""

from __future__ import annotations

import collections
import os
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple, Union

import numpy as np
import torch

from ..config import Config
from .runner import RegionError


def _relative(path: Union[str, Path], root: Path) -> str:
    path, root = Path(path), Path(root)
    if root.is_file():
        if path.resolve() != root.resolve():
            raise RegionError(f"{path} is not the corpus file {root}")
        return path.name
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        raise RegionError(f"{path} is not under the corpus root {root}") from None


def _resolve(root: Path, relative: str) -> Path:
    """``relative`` under ``root`` — refusing anything that would leave it."""
    root = Path(root)
    if root.is_file():
        candidate = root if Path(relative).name == root.name else root.parent / relative
    else:
        candidate = root / relative
    resolved = candidate.resolve()
    base = (root.parent if root.is_file() else root).resolve()
    if base not in resolved.parents and resolved != base:
        raise RegionError(f"{relative!r} leaves the corpus root")
    return resolved


def media_samples(batch: Dict[str, object], root: Union[str, Path]) -> List[dict]:
    """The window ids of a media batch: one entry per row."""
    paths, chunks = batch.get("path"), batch.get("chunk")
    if paths is None or chunks is None:
        raise RegionError("this media batch does not say which windows it holds "
                          "(no path/chunk): a region host could not read them")
    rows = int(torch.as_tensor(chunks).reshape(-1).shape[0])
    paths = list(paths) if isinstance(paths, (list, tuple)) else [str(paths)] * rows
    out = []
    for row in range(rows):
        source = Path(paths[row])
        out.append({"path": _relative(source, Path(root)),
                    "bytes": os.path.getsize(source),
                    "chunk": int(torch.as_tensor(chunks).reshape(-1)[row])})
    return out


def speech_samples(batch: Dict[str, object], root: Union[str, Path]) -> List[dict]:
    """The utterance ids of a speech batch: each one's path relative to the speech root
    and its size, one entry per row."""
    paths = batch.get("path")
    if not isinstance(paths, (list, tuple)):
        raise RegionError("this speech batch does not name its utterances")
    return [{"path": _relative(Path(p), Path(root)), "bytes": os.path.getsize(p)}
            for p in paths]


class MediaReader:
    """Consecutive windows of the host's own copy of a media file, decoded as the
    coordinator's loader decodes them. A decoder is kept open per file and advanced,
    because a film's chunks arrive in order; asking for an earlier window starts it
    again."""

    def __init__(self, root: Union[str, Path], cfg: Config, open_files: int = 32):
        self.root = Path(root)
        if not self.root.exists():
            raise RegionError(f"media corpus {self.root} does not exist on this device")
        self.cfg = cfg
        self.open_files = open_files
        self._decoders: "collections.OrderedDict[str, Tuple[Iterator, int]]" = \
            collections.OrderedDict()

    def _windows(self, path: Path, start: int, count: int) -> List[dict]:
        """``count`` consecutive windows of ``path`` from window ``start``. The file's
        open decoder is advanced when it has not passed ``start`` yet, else the file is
        decoded again from its beginning; at most ``open_files`` decoders stay open (the
        least recently used is dropped). ``RegionError`` when the file ends first."""
        from ..data.media import decode_media_windows

        key = str(path)
        iterator, position = self._decoders.pop(key, (None, 0))
        if iterator is None or position > start:
            from ..modalities import sees

            # Decoded as the coordinator decodes them: without sight, sound only.
            iterator, position = decode_media_windows(path, self.cfg, video=sees(self.cfg)), 0
        out = []
        while len(out) < count:
            window = next(iterator, None)
            if window is None:
                raise RegionError(f"{path.name} has no window {position} on this device")
            if position >= start:
                out.append(window)
            position += 1
        self._decoders[key] = (iterator, position)
        while len(self._decoders) > self.open_files:
            self._decoders.popitem(last=False)
        return out

    def read(self, relative: str, size: int, start: int, count: int,
             modality: str) -> torch.Tensor:
        """``count`` consecutive windows of one file from ``start``: ``[count, ...]``."""
        path = _resolve(self.root, str(relative))
        if not path.exists():
            raise RegionError(f"{relative} is not in this device's corpus copy")
        actual = os.path.getsize(path)
        if int(size) != actual:
            raise RegionError(f"{relative} here is {actual:,} bytes, the coordinator's is "
                              f"{int(size):,}: not the same file")
        windows = self._windows(path, int(start), int(count))
        return torch.from_numpy(np.stack([w[modality] for w in windows]))

    def load(self, samples: List[dict], length: int, modality: str) -> torch.Tensor:
        """``[B, length, ...]``: ``video`` frames or ``audio`` samples per window."""
        rows = []
        for sample in samples:
            path = _resolve(self.root, str(sample["path"]))
            if not path.exists():
                raise RegionError(f"{sample['path']} is not in this device's corpus copy")
            size = os.path.getsize(path)
            if int(sample.get("bytes", size)) != size:
                raise RegionError(f"{sample['path']} here is {size:,} bytes, the "
                                  f"coordinator's is {int(sample['bytes']):,}: not the same file")
            windows = self._windows(path, int(sample["chunk"]) * length, length)
            rows.append(np.stack([w[modality] for w in windows]))
        return torch.from_numpy(np.stack(rows))


class SpeechReader:
    """Utterances of the host's own copy of the speech corpus, by relative path."""

    def __init__(self, root: Union[str, Path], cfg: Config):
        from ..data.speech import SpeechCorpusDataset

        self.root = Path(root)
        if not self.root.exists():
            raise RegionError(f"speech corpus {self.root} does not exist on this device")
        self.dataset = SpeechCorpusDataset(self.root, cfg, repeat=False)
        self.index = {}
        for utterance in self.dataset.utterances:
            try:
                self.index[_relative(utterance.audio, self.root)] = utterance
            except RegionError:
                continue

    def load(self, samples: List[dict]) -> Dict[str, object]:
        """The utterances ``speech_samples`` named, read from this device's copy and
        collated as the coordinator's loader collates them. ``RegionError`` for an
        utterance missing here, of another size than the coordinator's, or not
        trainable here."""
        from ..data.speech import SpeechCorpusDataset

        loaded = []
        for sample in samples:
            utterance = self.index.get(str(sample["path"]))
            if utterance is None:
                raise RegionError(f"{sample['path']} is not in this device's speech corpus")
            size = os.path.getsize(utterance.audio)
            if int(sample.get("bytes", size)) != size:
                raise RegionError(f"{sample['path']} differs from the coordinator's copy")
            item = self.dataset._sample(utterance)
            if item is None:
                raise RegionError(f"{sample['path']} is not a trainable utterance here")
            loaded.append(item)
        return SpeechCorpusDataset.collate(loaded)


def rows_of(batch: Dict[str, object], start: int, end: int, rows: Optional[int] = None) -> Dict[str, object]:
    """Rows ``start:end`` of a batch: every per-row tensor and list, sliced, in nested dicts too
    (the borrowed senses' features, by sense and by name). ``rows``: how many it has (by default
    its ``text``'s)."""
    rows = int(batch["text"].shape[0]) if rows is None else int(rows)
    out: Dict[str, object] = {}
    for key, value in batch.items():
        if torch.is_tensor(value) and value.dim() > 0 and value.shape[0] == rows:
            out[key] = value[start:end]
        elif isinstance(value, (list, tuple)) and len(value) == rows:
            out[key] = type(value)(value[start:end])
        elif isinstance(value, dict):
            out[key] = rows_of(value, start, end, rows)
        else:
            out[key] = value
    return out


def batch_source(region: str):
    """For the in-process harness: the region's modality straight from the batch."""
    from ..regions import senses

    key = "video" if region == senses.VISION else "audio"
    return lambda batch: batch[key]


def describe_corpus(media: Optional[Path], speech: Optional[Path]) -> dict:
    """Which corpus copies this host has (``media``, ``speech``), for its hello."""
    return {"media": bool(media and Path(media).exists()),
            "speech": bool(speech and Path(speech).exists())}
