"""Transcribed speech: the corpus the ear is trained on.

Pairs of (waveform, what was said). This is what CTC needs to learn hearing from
scratch, and it is read in one direction only — the being hears, it does not speak.
Clean, accurately labelled speech is the only kind CTC converges on; movie audio buried
under a score will not do it.

Reads a JSONL manifest, or scans a LibriSpeech or LJSpeech directory directly. The
LJSpeech layout is still understood because it is perfectly good labelled speech to
listen to, not because anything here would imitate the speaker.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, Iterator, List, NamedTuple, Optional, Union

import numpy as np
import torch
from torch.utils.data import IterableDataset

from ..config import Config
from ._shard import shard
from .tokenizer import ByteTokenizer, tokenizer_for

# Character targets for CTC. 256 bytes is the length CTC was always trained on, and
# an utterance under max_seconds fits it.
SPELLING_BYTES = 256

AUDIO_SUFFIXES = {".flac", ".wav", ".mp3", ".ogg", ".opus", ".m4a"}


class Utterance(NamedTuple):
    """One recorded utterance: its audio file and the transcript of what is said in it."""

    audio: Path
    text: str


def decode_audio_file(path: Union[str, Path], sample_rate: int) -> np.ndarray:
    """Decode any supported audio file to mono float32 at ``sample_rate``."""
    import av  # lazy: keeps `import brain` free of a codec dependency

    try:
        container = av.open(str(path))
    except Exception:
        return np.zeros(0, dtype=np.float32)
    try:
        if not container.streams.audio:
            return np.zeros(0, dtype=np.float32)
        resampler = av.audio.resampler.AudioResampler(
            format="flt", layout="mono", rate=sample_rate
        )
        chunks: List[np.ndarray] = []
        for frame in container.decode(audio=0):
            for resampled in resampler.resample(frame):
                chunks.append(resampled.to_ndarray().reshape(-1))
        return (
            np.concatenate(chunks).astype(np.float32)
            if chunks
            else np.zeros(0, dtype=np.float32)
        )
    finally:
        container.close()


def scan_manifest(path: Path) -> List[Utterance]:
    """JSONL of ``{"audio": ..., "text": ...}``; paths may be relative to the manifest."""
    root = path.parent
    utterances: List[Utterance] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
            audio = Path(record["audio"])
            text = str(record["text"]).strip()
        except (ValueError, KeyError, TypeError):
            continue
        if text:
            utterances.append(Utterance(audio if audio.is_absolute() else root / audio, text))
    return utterances


def scan_librispeech(root: Path) -> List[Utterance]:
    """LibriSpeech layout: ``*.trans.txt`` lines of ``UTTERANCE_ID transcript``."""
    utterances: List[Utterance] = []
    for listing in sorted(root.rglob("*.trans.txt")):
        for line in listing.read_text(encoding="utf-8", errors="replace").splitlines():
            identifier, _, text = line.strip().partition(" ")
            if not identifier or not text:
                continue
            for suffix in (".flac", ".wav"):
                audio = listing.parent / f"{identifier}{suffix}"
                if audio.exists():
                    # LibriSpeech transcripts are uppercase; lowercase them so the
                    # byte vocabulary is not spent twice on the same alphabet.
                    utterances.append(Utterance(audio, text.lower()))
                    break
    return utterances


def scan_ljspeech(root: Path) -> List[Utterance]:
    """LJSpeech layout: ``metadata.csv`` of ``id|raw|normalized`` beside ``wavs/``."""
    metadata = root / "metadata.csv"
    if not metadata.exists():
        return []
    utterances: List[Utterance] = []
    with metadata.open(encoding="utf-8", errors="replace") as handle:
        for row in csv.reader(handle, delimiter="|"):
            if len(row) < 2:
                continue
            audio = root / "wavs" / f"{row[0]}.wav"
            text = (row[2] if len(row) > 2 and row[2] else row[1]).strip()
            if text and audio.exists():
                utterances.append(Utterance(audio, text.lower()))
    return utterances


def scan_speech(source: Union[str, Path]) -> List[Utterance]:
    """Detect and read whichever corpus layout ``source`` is."""
    source = Path(source)
    if source.is_file():
        return scan_manifest(source)
    for scan in (scan_librispeech, scan_ljspeech):
        found = scan(source)
        if found:
            return found
    # Fall back to audio files with a sibling .txt of the same stem.
    utterances = []
    for audio in sorted(source.rglob("*")):
        if audio.suffix.lower() not in AUDIO_SUFFIXES:
            continue
        sidecar = audio.with_suffix(".txt")
        if sidecar.exists():
            text = sidecar.read_text(encoding="utf-8", errors="replace").strip()
            if text:
                utterances.append(Utterance(audio, text.lower()))
    return utterances


class SpeechCorpusDataset(IterableDataset):
    """Streams padded (waveform, transcript) pairs with true lengths for CTC."""

    def __init__(
        self,
        source: Union[str, Path],
        cfg: Config,
        max_seconds: float = 16.0,
        min_seconds: float = 0.4,
        repeat: bool = True,
    ):
        super().__init__()
        self.cfg = cfg
        self.max_samples = int(cfg.sample_rate * max_seconds)
        self.min_samples = int(cfg.sample_rate * min_seconds)
        self.repeat = repeat
        self.utterances = scan_speech(source)
        if not self.utterances:
            raise FileNotFoundError(f"No transcribed speech found under {source}")
        self._tokenizer = tokenizer_for(cfg)
        self._spelling = ByteTokenizer(SPELLING_BYTES)

    def __len__(self) -> int:
        return len(self.utterances)

    def _sample(self, utterance: Utterance) -> Optional[Dict[str, object]]:
        """One training sample from an utterance: its waveform, its transcript in the language path's
        tokens and spelled as bytes for CTC, and their lengths. None when the audio is shorter than
        ``min_seconds`` or longer than ``max_seconds``, the transcript encodes to nothing, or its
        spelling is longer than ``SPELLING_BYTES``."""
        audio = decode_audio_file(utterance.audio, self.cfg.sample_rate)
        # Over-long utterances are skipped rather than cropped: cropping the audio
        # while keeping the full transcript would hand CTC an impossible alignment.
        if audio.size < self.min_samples or audio.size > self.max_samples:
            return None

        tokens = self._tokenizer.encode(utterance.text)
        length = int((tokens != self._tokenizer.pad_id).sum())
        if length == 0:
            return None
        # CTC learns characters whatever the language path's vocabulary is; see
        # AuditoryCortex.ctc_head. Identical to ``tokens`` under the byte tokenizer.
        # Skipped, like an over-long audio, when its spelling would be cut: CTC would be
        # handed all of the sound and only part of what is said in it.
        if len(utterance.text.encode("utf-8")) > SPELLING_BYTES:
            return None
        spelled = self._spelling.encode(utterance.text)
        spelled_length = int((spelled != ByteTokenizer.PAD).sum())

        # Variable length on purpose — see ``collate``, which pads to the batch's
        # longest rather than to the global ceiling.
        return {
            "source": "speech",
            "audio": torch.from_numpy(audio),
            "audio_length": torch.tensor(audio.size, dtype=torch.long),
            "audio_present": torch.tensor(True),
            "text": tokens,
            "text_length": torch.tensor(length, dtype=torch.long),
            "text_present": torch.tensor(True),
            "ctc_text": spelled,
            "ctc_length": torch.tensor(spelled_length, dtype=torch.long),
            "path": str(utterance.audio),
        }

    @staticmethod
    def collate(samples: List[Dict[str, object]]) -> Dict[str, object]:
        """Pad a batch to its own longest utterance, not to ``max_seconds``.

        Utterance lengths vary by an order of magnitude, so padding everything to the
        global ceiling would waste most of the batch on silence. Pass this as the
        DataLoader's ``collate_fn``.
        """
        longest = max(int(s["audio_length"]) for s in samples)
        audio = torch.zeros(len(samples), longest)
        for row, sample in enumerate(samples):
            clip = sample["audio"]
            audio[row, : clip.numel()] = clip
        return {
            "source": "speech",
            "audio": audio,
            "audio_length": torch.stack([s["audio_length"] for s in samples]),
            "audio_present": torch.stack([s["audio_present"] for s in samples]),
            "text": torch.stack([s["text"] for s in samples]),
            "text_length": torch.stack([s["text_length"] for s in samples]),
            "text_present": torch.stack([s["text_present"] for s in samples]),
            "ctc_text": torch.stack([s["ctc_text"] for s in samples]),
            "ctc_length": torch.stack([s["ctc_length"] for s in samples]),
            "path": [str(s["path"]) for s in samples],
        }

    def __iter__(self) -> Iterator[Dict[str, object]]:
        mine = shard(self.utterances)
        while True:
            for utterance in mine:
                sample = self._sample(utterance)
                if sample is not None:
                    yield sample
            if not self.repeat:
                return
