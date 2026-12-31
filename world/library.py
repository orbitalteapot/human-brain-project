"""The owner's library: films, books and music from a folder on the home network.

    python -m world.library list  --root /mnt/nas/library       # what it found
    python -m world.library pending --root /mnt/nas/library     # films still without dialogue
    python -m world.library serve --root /mnt/nas/library --port 8810   # for the realistic world

The library is a folder (on the world PC, or a NAS mounted there) of the owner's own
films, books and music, in any layout: each file is classified by its suffix.

* **Films** (``.mp4 .mkv .mov .avi .webm .m4v``). Dialogue comes from a subtitle file
  beside the film (``Film.srt``, ``Film.en.srt``, ``Film.vtt``), else a
  ``Film.transcript.jsonl`` sidecar (what ``transcribe.py`` writes on the Whisper host:
  ``python transcribe.py /mnt/nas/library``), else a text subtitle stream inside the file.
  A film with none of these plays with its sound but without words until it is
  transcribed (``pending`` lists them).
* **Books** (``.txt .md .epub``, and ``.pdf`` when ``pypdf`` is installed): their text,
  cut into pages of about ``page_chars`` characters at paragraph and sentence breaks.
* **Music** (``.mp3 .flac .ogg .opus .wav .m4a .aac``): tracks, titled from their tags.

A film fetched from an official source under a free licence (``scripts/fetch_videos.py``:
public domain, CC0, CC BY) has its record beside it, ``Film.mp4.licence.json``; the catalogue
says its licence and where it came from (``licence``: title, author, licence, its address, the
item's page). Such films are catalogued, framed and chosen like the owner's own.

Frames are decoded with PyAV and framed exactly as ``brain/film/decode.decode_film``
frames a film for the brain: the short side scaled to the eye's size and the centre
cropped, never squashed (``fit="crop"``); ``fit="full"`` keeps the whole picture for a
screen people look at; ``fit="letterbox"`` keeps the whole picture too, the long side at the
eye's size, centred on a black square: what a being watching the screen is given (``EYES_FIT``),
so the sides of a widescreen film (44% of a 16:9 picture's width, 58% of a 2.39:1) are not
cut away from its eyes. A film plays forward from wherever it is: the reader keeps its
place and seeks only when asked for a moment behind it or far ahead.

Nothing leaves the home network. The library reads local files; its HTTP service
(``serve``, and the same routes mounted on ``world.server`` under ``/library``) refuses
any client whose address is not private, loopback or link-local, and makes no outbound
request of its own.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import html
import json
import os
import re
import threading
import zipfile
from collections import OrderedDict
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:                                  # the HTTP service needs FastAPI; reading the library does not
    from fastapi import Request
except ImportError:                   # pragma: no cover - environment
    Request = None

FILM_SUFFIXES = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v"}
BOOK_SUFFIXES = {".txt", ".md", ".epub", ".pdf"}
MUSIC_SUFFIXES = {".mp3", ".flac", ".ogg", ".oga", ".opus", ".wav", ".m4a", ".aac"}
SUBTITLE_SUFFIXES = (".srt", ".vtt")
TRANSCRIPT_SUFFIX = ".transcript.jsonl"          # transcribe.py's sidecar (brain/data/media.py reads it too)
PAGE_CHARS = 1600
WORDS_PER_MINUTE = 220                           # a page's reading time, for the world's page turns

Line = Tuple[float, float, str]


# ------------------------------------------------------------------------ items --
@dataclass
class Item:
    """One film, book or track. ``duration`` is seconds (film, track) or pages (book;
    0 until the book is first opened)."""

    id: str
    kind: str                       # film | book | music
    title: str
    path: Path
    duration: float = 0.0
    dialogue: str = ""              # film: srt | vtt | transcript | embedded | "" (none yet)
    added: float = 0.0              # the file's modification time
    licence: Optional[Dict[str, str]] = None    # a fetched film's record (scripts/fetch_videos.py)

    def to_dict(self, root: Optional[Path] = None) -> Dict[str, object]:
        """The item as the catalogue lists it, its file relative to ``root`` (its name alone
        when no root is given or it is not under it)."""
        try:
            rel = str(self.path.relative_to(root)) if root else self.path.name
        except ValueError:
            rel = self.path.name
        out = {"id": self.id, "kind": self.kind, "title": self.title, "duration": round(self.duration, 3),
               "dialogue": self.dialogue, "file": rel, "added": self.added}
        if self.licence:
            out["licence"] = dict(self.licence)
        return out


def _kind_of(path: Path) -> Optional[str]:
    suffix = path.suffix.lower()
    if path.name.lower().endswith(TRANSCRIPT_SUFFIX):
        return None
    if suffix in FILM_SUFFIXES:
        return "film"
    if suffix in BOOK_SUFFIXES:
        return "book"
    if suffix in MUSIC_SUFFIXES:
        return "music"
    return None


_NOISE = re.compile(r"\b(1080p|720p|2160p|480p|4k|bluray|blu-ray|brrip|bdrip|webrip|web-dl|hdtv|x264|x265|h264|"
                    r"h265|hevc|aac|dts|remux|proper|repack|extended|unrated)\b.*$", re.I)


def title_of(path: Path) -> str:
    """A readable title from a file name: dots and underscores to spaces, release noise
    dropped, a year kept in brackets."""
    stem = path.stem
    words = re.sub(r"[._]+", " ", stem).strip()
    words = _NOISE.sub("", words).strip(" -[](")
    year = re.search(r"\b(19|20)\d{2}\b", words)
    if year and year.start() > 0:
        words = words[:year.start()].strip(" -[(") + f" ({year.group(0)})"
    return words or stem


def _item_id(kind: str, rel: str) -> str:
    return f"{kind}-{hashlib.sha1(rel.encode('utf-8')).hexdigest()[:8]}"


# ---------------------------------------------------------------- subtitles --
_TIME = re.compile(r"(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{1,3})")
_TAGS = re.compile(r"<[^>]+>|\{\\[^}]*\}")


def _seconds(match: re.Match) -> float:
    hours = int(match.group(1) or 0)
    millis = match.group(4).ljust(3, "0")
    return hours * 3600 + int(match.group(2)) * 60 + int(match.group(3)) + int(millis) / 1000.0


def parse_subtitles(text: str) -> List[Line]:
    """SubRip (.srt) or WebVTT (.vtt) text to ``(start, end, text)`` lines, in order."""
    lines: List[Line] = []
    blocks = re.split(r"\r?\n\s*\r?\n", text.replace("\ufeff", ""))
    for block in blocks:
        rows = [r.strip() for r in block.strip().splitlines() if r.strip()]
        for index, row in enumerate(rows):
            if "-->" not in row:
                continue
            left, right = row.split("-->", 1)
            a, b = _TIME.search(left), _TIME.search(right)
            if not a or not b:
                break
            words = " ".join(_TAGS.sub("", r) for r in rows[index + 1:])
            words = html.unescape(" ".join(words.split()))
            if words:
                lines.append((_seconds(a), _seconds(b), words))
            break
    lines.sort(key=lambda line: line[0])
    return lines


def load_transcript(path: Path) -> List[Line]:
    """A ``*.transcript.jsonl`` sidecar (``brain/data/media.load_transcript``'s format)."""
    lines: List[Line] = []
    for row in path.read_text(encoding="utf-8", errors="replace").splitlines():
        row = row.strip()
        if not row:
            continue
        try:
            record = json.loads(row)
            text = str(record["text"]).strip()
            if text:
                lines.append((float(record["start"]), float(record["end"]), text))
        except (ValueError, KeyError, TypeError):
            continue
    lines.sort(key=lambda line: line[0])
    return lines


def _sidecars(path: Path) -> List[Path]:
    """Subtitle files that belong to a film: ``Film.srt``, ``Film.en.srt``, ``Film.vtt`` (never
    a link: its words are served, and a link may lead anywhere)."""
    found = []
    for suffix in SUBTITLE_SUFFIXES:
        exact = path.with_suffix(suffix)
        if exact.exists() and not exact.is_symlink():
            found.append(exact)
    for candidate in sorted(path.parent.glob(f"{glob_escape(path.stem)}.*")):
        if candidate.suffix.lower() in SUBTITLE_SUFFIXES and candidate not in found and not candidate.is_symlink():
            found.append(candidate)
    return found


def _transcript(path: Path) -> Optional[Path]:
    """A film's transcription sidecar (``Film.transcript.jsonl``), if there is one that is not a
    link."""
    side = path.with_name(path.stem + TRANSCRIPT_SUFFIX)
    return side if side.exists() and not side.is_symlink() else None


#: A fetched film's licence record beside it (``scripts/fetch_videos.py``), and what of it is listed.
LICENCE_SUFFIX = ".licence.json"
LICENCE_FIELDS = ("title", "author", "source", "licence", "licence_url", "page")


def licence_record(path: Path) -> Optional[Dict[str, str]]:
    """The licence record beside a fetched film (``Film.mp4.licence.json``: never a link, at most
    64 KB), as the catalogue lists it; None when there is none or it cannot be read."""
    side = path.with_name(path.name + LICENCE_SUFFIX)
    try:
        if side.is_symlink() or not side.is_file() or side.stat().st_size > 64 * 1024:
            return None
        data = json.loads(side.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not data.get("licence"):
        return None
    return {key: str(data.get(key) or "")[:500] for key in LICENCE_FIELDS}


def glob_escape(text: str) -> str:
    """``text`` with glob's special characters (``[``, ``]``, ``*``, ``?``) made literal, so a
    film's own name can stand in a glob pattern."""
    return re.sub(r"([\[\]*?])", r"[\1]", text)


def _embedded_subtitles(path: Path) -> List[Line]:
    """Text subtitles muxed into the film (SubRip, ASS, mov_text), if PyAV can read them."""
    import av

    lines: List[Line] = []
    try:
        with av.open(str(path)) as container:
            streams = [s for s in container.streams if s.type == "subtitle"]
            if not streams:
                return []
            stream = streams[0]
            for packet in container.demux(stream):
                if packet.pts is None:
                    continue
                start = float(packet.pts * stream.time_base)
                end = start + float((packet.duration or 0) * stream.time_base) if packet.duration else start + 2.0
                for subtitle in packet.decode():
                    for rect in getattr(subtitle, "rects", []) or [subtitle]:
                        raw = getattr(rect, "text", b"") or getattr(rect, "ass", b"") or getattr(rect, "dialogue", b"")
                        if isinstance(raw, bytes):
                            raw = raw.decode("utf-8", "replace")
                        raw = str(raw)
                        if "," in raw and raw.count(",") >= 8:          # an ASS event: text after the 8th comma
                            raw = raw.split(",", 8)[-1]
                        words = " ".join(_TAGS.sub("", raw.replace("\\N", " ")).split())
                        if words:
                            lines.append((start, end, words))
    except Exception:
        return []
    lines.sort(key=lambda line: line[0])
    return lines


# --------------------------------------------------------------------- books --
class _Text(HTMLParser):
    """HTML (an EPUB chapter) to plain text with paragraph breaks."""

    BLOCKS = {"p", "div", "br", "h1", "h2", "h3", "h4", "h5", "h6", "li", "tr", "blockquote", "section"}

    def __init__(self):
        super().__init__()
        self.parts: List[str] = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        """Script, style and the head are skipped; a block element begins a new paragraph."""
        if tag in ("script", "style", "head"):
            self.skip += 1
        elif tag in self.BLOCKS:
            self.parts.append("\n\n")

    def handle_endtag(self, tag):
        """The end of a skipped element, or of a block (a paragraph break)."""
        if tag in ("script", "style", "head"):
            self.skip = max(0, self.skip - 1)
        elif tag in self.BLOCKS:
            self.parts.append("\n\n")

    def handle_data(self, data):
        """Text, kept unless it is inside a skipped element."""
        if not self.skip:
            self.parts.append(data)

    def text(self) -> str:
        """The text read so far."""
        return "".join(self.parts)


def _epub(path: Path) -> Tuple[str, str]:
    """(title, text) of an EPUB: its spine's documents in reading order."""
    with zipfile.ZipFile(path) as book:
        container = book.read("META-INF/container.xml").decode("utf-8", "replace")
        opf_path = re.search(r'full-path="([^"]+)"', container).group(1)
        opf = book.read(opf_path).decode("utf-8", "replace")
        base = os.path.dirname(opf_path)
        title_match = re.search(r"<dc:title[^>]*>(.*?)</dc:title>", opf, re.S)
        title = html.unescape(title_match.group(1).strip()) if title_match else ""
        manifest = {m.group(1): m.group(2) for m in re.finditer(
            r'<item\b[^>]*\bid="([^"]+)"[^>]*\bhref="([^"]+)"', opf)}
        manifest.update({m.group(2): m.group(1) for m in re.finditer(
            r'<item\b[^>]*\bhref="([^"]+)"[^>]*\bid="([^"]+)"', opf)})
        chapters = []
        for ref in re.findall(r'<itemref\b[^>]*\bidref="([^"]+)"', opf):
            href = manifest.get(ref)
            if not href:
                continue
            name = os.path.normpath(os.path.join(base, href)).replace("\\", "/")
            try:
                raw = book.read(name).decode("utf-8", "replace")
            except KeyError:
                continue
            parser = _Text()
            parser.feed(raw)
            chapters.append(parser.text())
    return title, "\n\n".join(chapters)


def _pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError:
        raise OSError("reading PDF books needs pypdf: pip install pypdf") from None
    reader = PdfReader(str(path))
    return "\n\n".join((page.extract_text() or "") for page in reader.pages)


def paginate(text: str, page_chars: int = PAGE_CHARS) -> List[str]:
    """Cut text into pages of about ``page_chars`` at paragraph breaks, then sentences,
    then words: a page never ends in the middle of a word."""
    paragraphs = [" ".join(p.split()) for p in re.split(r"\n\s*\n", text.replace("\r", ""))]
    paragraphs = [p for p in paragraphs if p]
    pages: List[str] = []
    current: List[str] = []
    size = 0

    def flush():
        nonlocal current, size
        if current:
            pages.append("\n\n".join(current))
        current, size = [], 0

    for paragraph in paragraphs:
        pieces = [paragraph]
        if len(paragraph) > page_chars:
            pieces, piece = [], ""
            for sentence in re.split(r"(?<=[.!?])\s+", paragraph):
                while len(sentence) > page_chars:                    # one enormous sentence
                    cut = sentence.rfind(" ", 0, page_chars)
                    cut = cut if cut > 0 else page_chars
                    if piece:
                        pieces.append(piece)
                        piece = ""
                    pieces.append(sentence[:cut])
                    sentence = sentence[cut:].strip()
                if len(piece) + len(sentence) + 1 > page_chars and piece:
                    pieces.append(piece)
                    piece = sentence
                else:
                    piece = f"{piece} {sentence}".strip()
            if piece:
                pieces.append(piece)
        for piece in pieces:
            if size + len(piece) > page_chars and current:
                flush()
            current.append(piece)
            size += len(piece) + 2
    flush()
    return pages or [""]


def page_seconds(text: str, words_per_minute: float = WORDS_PER_MINUTE, least: float = 8.0) -> float:
    """How long a page takes to read at a steady pace."""
    return max(least, len(text.split()) / max(words_per_minute, 1.0) * 60.0)


# --------------------------------------------------------------------- films --
#: How a film is framed for a watching being's eyes: the whole picture, letterboxed in the square
#: its eyes take (``letterbox``), never cut down to the middle of a widescreen film.
EYES_FIT = "letterbox"
FITS = ("crop", "full", "letterbox")


def frame_shape(width: int, height: int, size: int, fit: str) -> Tuple[int, int]:
    """(scaled width, scaled height) before cropping or padding — ``brain/data/media._scaled_size``
    for ``crop`` (short side to ``size``), the whole picture ``size`` wide for ``full``, and its long
    side at ``size`` for ``letterbox`` (each side even, as the decoder scales to)."""
    width, height = max(int(width or size), 1), max(int(height or size), 1)
    if fit == "full":
        return size, max(2, int(round(size * height / width / 2.0)) * 2)
    if fit == "letterbox":
        if width >= height:
            return size, min(size, max(2, int(round(size * height / width / 2.0)) * 2))
        return min(size, max(2, int(round(size * width / height / 2.0)) * 2)), size
    if width < height:
        return size, max(size, round(height * size / width))
    return max(size, round(width * size / height)), size


def letterbox(image: np.ndarray, size: int) -> np.ndarray:
    """``image`` (its long side ``size`` already) centred on a black ``size x size`` square: the whole
    picture, bars above and below a wide one (beside a tall one)."""
    height, width = image.shape[:2]
    out = np.zeros((size, size, 3), dtype=np.uint8)
    top, left = (size - height) // 2, (size - width) // 2
    out[top:top + height, left:left + width] = image[:size, :size]
    return out


def centre_crop(image: np.ndarray, size: int) -> np.ndarray:
    """``brain/data/media._center_crop``: the middle ``size x size``."""
    height, width = image.shape[:2]
    top = max((height - size) // 2, 0)
    left = max((width - size) // 2, 0)
    return image[top:top + size, left:left + size]


class FilmReader:
    """One film played forward: the frame on screen at any moment, decoded on demand.

    Keeps its place between calls, so playing at five frames a second decodes each
    source frame once; asking for a moment behind it, or more than ``jump`` seconds
    ahead, seeks to the keyframe before it and decodes forward from there."""

    def __init__(self, path: Path, size: int = 224, fit: str = "crop", jump: float = 4.0):
        import av

        self.path, self.size, self.fit, self.jump = Path(path), int(size), fit, jump
        self.container = av.open(str(self.path))
        if not self.container.streams.video:
            self.container.close()
            raise OSError(f"{path} has no video stream")
        self.stream = self.container.streams.video[0]
        codec = getattr(self.stream, "codec_context", self.stream)
        codec.thread_type = "AUTO"
        self.duration = float(self.container.duration / av.time_base) if self.container.duration else 0.0
        self.shape = frame_shape(codec.width, codec.height, self.size, fit)
        self._frames = None
        self._current = None           # (time, av frame) shown now
        self._ahead = None             # (time, av frame) the next one
        self._image: Optional[Tuple[float, np.ndarray]] = None
        self.lock = threading.Lock()

    def close(self) -> None:
        """Close the film's file (an error closing it is ignored)."""
        try:
            self.container.close()
        except Exception:
            pass

    def _time(self, frame) -> float:
        if frame.time is not None:
            return float(frame.time)
        return float((frame.pts or 0) * self.stream.time_base)

    def _seek(self, moment: float) -> None:
        offset = int(max(moment, 0.0) / float(self.stream.time_base))
        self.container.seek(offset, stream=self.stream, backward=True, any_frame=False)
        self._frames = self.container.decode(self.stream)
        self._current = self._ahead = None

    def _next(self):
        try:
            frame = next(self._frames)
        except (StopIteration, Exception):
            return None
        return (self._time(frame), frame)

    def frame_at(self, moment: float) -> np.ndarray:
        """``[H, W, 3]`` uint8: the frame on screen ``moment`` seconds into the film."""
        with self.lock:
            moment = max(float(moment), 0.0)
            if (self._frames is None or self._current is None or moment < self._current[0] - 1e-6
                    or moment > self._current[0] + self.jump):
                self._seek(moment)
                self._ahead = self._next()
                self._current = None
            while self._ahead is not None and (self._current is None or self._ahead[0] <= moment + 1e-6):
                self._current = self._ahead
                self._ahead = self._next()
            if self._current is None:
                return np.zeros((self.size, self.size, 3) if self.fit in ("crop", "letterbox") else
                                (self.shape[1], self.shape[0], 3), dtype=np.uint8)
            if self._image is not None and self._image[0] == self._current[0]:
                return self._image[1]
            width, height = self.shape
            image = self._current[1].to_ndarray(format="rgb24", width=width, height=height)
            if self.fit == "crop":
                image = centre_crop(image, self.size)
            elif self.fit == "letterbox":
                image = letterbox(image, self.size)
            image = np.ascontiguousarray(image)
            self._image = (self._current[0], image)
            return image


def read_audio(path: Path, start: float, seconds: float, rate: int = 16000, channels: int = 1) -> np.ndarray:
    """PCM16 ``[samples * channels]`` from ``start`` for ``seconds`` (zeros past the end)."""
    import av

    want = max(int(round(seconds * rate)), 0)
    out = np.zeros(want * channels, dtype=np.int16)
    if want == 0:
        return out
    layout = "mono" if channels == 1 else "stereo"
    with av.open(str(path)) as container:
        if not container.streams.audio:
            return out
        stream = container.streams.audio[0]
        container.seek(int(max(start - 0.5, 0.0) / float(stream.time_base)), stream=stream, backward=True)
        resampler = av.AudioResampler(format="s16", layout=layout, rate=rate)
        filled = 0
        for frame in container.decode(stream):
            moment = float(frame.time) if frame.time is not None else 0.0
            for chunk in resampler.resample(frame):
                samples = chunk.to_ndarray().reshape(-1)
                count = samples.size // channels
                first = int(round((moment - start) * rate))       # where this chunk lands in the output
                skip = max(0, -first)
                at = max(0, first)
                if skip >= count or at >= want:
                    moment += count / rate
                    continue
                take = min(count - skip, want - at)
                out[at * channels:(at + take) * channels] = samples[skip * channels:(skip + take) * channels]
                filled = max(filled, at + take)
                moment += count / rate
            if moment >= start + seconds:
                break
    return out


# ------------------------------------------------------------------ the library --
class Library:
    """Everything in the owner's library folder, and what can be read off each item."""

    def __init__(self, root, page_chars: int = PAGE_CHARS, scan: bool = True, readers: int = 6):
        self.root = Path(root).expanduser()
        self.page_chars = page_chars
        self.items: Dict[str, Item] = {}
        self._dialogue: Dict[str, List[Line]] = {}
        self._starts: Dict[str, List[float]] = {}
        self._pages: Dict[str, List[str]] = {}
        self._readers: "OrderedDict[Tuple[str, int, str], FilmReader]" = OrderedDict()
        self._max_readers = readers
        self._lock = threading.Lock()
        if scan:
            self.scan()

    # ----------------------------------------------------------------- scanning --
    def scan(self) -> "Library":
        """Walk the folder (hidden files and folders skipped, links not followed)."""
        if not self.root.is_dir():
            raise FileNotFoundError(f"the library folder {self.root} does not exist")
        found: Dict[str, Item] = {}
        for folder, dirs, files in os.walk(self.root):
            dirs[:] = sorted(d for d in dirs if not d.startswith("."))
            for name in sorted(files):
                if name.startswith("."):
                    continue
                path = Path(folder) / name
                kind = _kind_of(path)
                if kind is None or path.is_symlink():
                    continue                                   # a link may lead anywhere: not followed
                rel = path.relative_to(self.root).as_posix()
                item = Item(_item_id(kind, rel), kind, title_of(path), path, added=path.stat().st_mtime)
                try:
                    self._describe(item)
                except Exception:
                    continue                                   # unreadable: not in the catalogue
                found[item.id] = item
        order = sorted(found.values(), key=lambda i: (("film", "book", "music").index(i.kind), i.title.lower(), i.id))
        self.items = {item.id: item for item in order}
        return self

    def _describe(self, item: Item) -> None:
        """Fill in what a file says of itself: a film's or a track's length and title (a
        track's artist before its title), and where a film's dialogue comes from; an EPUB's
        title. Raises for a file PyAV cannot read, and OSError for a film with no picture:
        ``scan`` leaves such a file out."""
        if item.kind in ("film", "music"):
            import av

            with av.open(str(item.path)) as container:
                if container.duration:
                    item.duration = float(container.duration / av.time_base)
                tags = {k.lower(): v for k, v in (container.metadata or {}).items()}
                if item.kind == "film" and not container.streams.video:
                    raise OSError("no picture")
            if item.kind == "music" and tags.get("title"):
                artist = tags.get("artist", "")
                item.title = f"{artist} - {tags['title']}" if artist else tags["title"]
            elif item.kind == "film" and tags.get("title"):
                item.title = tags["title"]
            if item.kind == "film":
                item.dialogue = self._dialogue_source(item.path)
                item.licence = licence_record(item.path)
        elif item.kind == "book" and item.path.suffix.lower() == ".epub":
            title, _ = _epub(item.path)
            if title:
                item.title = title

    @staticmethod
    def _dialogue_source(path: Path) -> str:
        """Where a film's dialogue will come from: "srt" or "vtt" (a subtitle file beside it),
        "transcript" (a transcription sidecar), "embedded" (a text subtitle stream inside it),
        or "" (none yet)."""
        for side in _sidecars(path):
            return side.suffix.lower().lstrip(".")
        if _transcript(path) is not None:
            return "transcript"
        try:
            import av

            with av.open(str(path)) as container:
                if any(s.type == "subtitle" for s in container.streams):
                    return "embedded"
        except Exception:
            pass
        return ""

    # ---------------------------------------------------------------- catalogue --
    def get(self, item_id: str) -> Item:
        """The item ``item_id``; KeyError for one the library does not hold, and for one whose
        file has become a link, or lies outside the folder, since it was scanned (nothing is
        read through a link: ``scan``)."""
        if item_id not in self.items:
            raise KeyError(f"nothing in the library is called {item_id!r}")
        item = self.items[item_id]
        if not self._inside(item.path):
            raise KeyError(f"{item_id} is no longer a file of the library's own")
        return item

    def _inside(self, path: Path) -> bool:
        """Whether ``path`` is a file of the library's own: not a link, and inside its folder
        when every link on the way is resolved."""
        try:
            return not path.is_symlink() and path.resolve().is_relative_to(self.root.resolve())
        except OSError:
            return False

    def catalogue(self, kind: Optional[str] = None) -> List[Dict[str, object]]:
        """Every item (of ``kind``, when given) as the catalogue lists it (``Item.to_dict``)."""
        return [i.to_dict(self.root) for i in self.items.values() if kind is None or i.kind == kind]

    def of_kind(self, kind: str) -> List[Item]:
        """Every item of ``kind`` ("film", "book" or "music")."""
        return [i for i in self.items.values() if i.kind == kind]

    def pending(self) -> List[Item]:
        """Films with no dialogue yet: run ``transcribe.py`` on the Whisper host for these."""
        return [i for i in self.of_kind("film") if not i.dialogue]

    # ----------------------------------------------------------------- dialogue --
    def dialogue(self, item_id: str) -> List[Line]:
        """Every line said in a film, ``(start, end, text)`` in order (cached)."""
        if item_id in self._dialogue:
            return self._dialogue[item_id]
        item = self.get(item_id)
        lines: List[Line] = []
        for side in _sidecars(item.path):
            lines = parse_subtitles(side.read_text(encoding="utf-8", errors="replace"))
            if lines:
                break
        if not lines:
            transcript = _transcript(item.path)
            if transcript is not None:
                lines = load_transcript(transcript)
        if not lines and item.dialogue == "embedded":
            lines = _embedded_subtitles(item.path)
        self._dialogue[item_id] = lines
        self._starts[item_id] = [line[0] for line in lines]
        return lines

    def line_at(self, item_id: str, moment: float) -> str:
        """The subtitle on screen at ``moment`` ("" between lines)."""
        lines = self.dialogue(item_id)
        index = bisect.bisect_right(self._starts[item_id], moment) - 1
        if 0 <= index < len(lines) and lines[index][0] <= moment < lines[index][1]:
            return lines[index][2]
        return ""

    def lines_between(self, item_id: str, after: float, upto: float) -> List[Line]:
        """Lines that begin in ``(after, upto]``: what is said as a film plays on."""
        lines = self.dialogue(item_id)
        starts = self._starts[item_id]
        lo = bisect.bisect_right(starts, after)
        hi = bisect.bisect_right(starts, upto)
        return lines[lo:hi]

    # ------------------------------------------------------------------- frames --
    def reader(self, item_id: str, size: int = 224, fit: str = "crop") -> FilmReader:
        """A ``FilmReader`` of ``item_id`` at ``size`` and ``fit``, kept open for the next
        frames; only the ``readers`` used last are kept, the one used longest ago closed
        first."""
        key = (item_id, int(size), fit)
        with self._lock:
            reader = self._readers.get(key)
            if reader is None:
                reader = FilmReader(self.get(item_id).path, size, fit)
                self._readers[key] = reader
                while len(self._readers) > self._max_readers:
                    _, old = self._readers.popitem(last=False)
                    old.close()
            else:
                self._readers.move_to_end(key)
            return reader

    def frame(self, item_id: str, moment: float, size: int = 224, fit: str = "crop") -> np.ndarray:
        """The film's frame at ``moment``: ``[size, size, 3]`` (crop, letterbox) or ``[h, size, 3]`` (full)."""
        return self.reader(item_id, size, fit).frame_at(moment)

    def audio(self, item_id: str, start: float, seconds: float, rate: int = 16000, channels: int = 1) -> np.ndarray:
        """``seconds`` of a film's or a track's sound from ``start``, as PCM16 samples at
        ``rate`` (``read_audio``)."""
        return read_audio(self.get(item_id).path, start, seconds, rate, channels)

    # -------------------------------------------------------------------- books --
    def text(self, item_id: str) -> str:
        """A book's whole text: an EPUB's chapters, a PDF's pages, else the file read as
        UTF-8."""
        item = self.get(item_id)
        suffix = item.path.suffix.lower()
        if suffix == ".epub":
            return _epub(item.path)[1]
        if suffix == ".pdf":
            return _pdf(item.path)
        return item.path.read_text(encoding="utf-8", errors="replace")

    def pages(self, item_id: str) -> List[str]:
        """A book's pages (``paginate``), cut once and kept; the book's ``duration`` becomes
        its number of pages. A book that cannot be read is one page that says so. Raises
        KeyError for an item that is not a book."""
        if item_id not in self._pages:
            item = self.get(item_id)
            if item.kind != "book":
                raise KeyError(f"{item_id} is not a book")
            try:
                self._pages[item_id] = paginate(self.text(item_id), self.page_chars)
            except Exception as error:                       # unreadable: one page that says so
                self._pages[item_id] = [f"(this book could not be read: {error})"]
            item.duration = float(len(self._pages[item_id]))
        return self._pages[item_id]

    def page(self, item_id: str, number: int) -> str:
        """Page ``number`` (from 1) of a book; "" past the end."""
        pages = self.pages(item_id)
        return pages[number - 1] if 1 <= number <= len(pages) else ""

    def close(self) -> None:
        """Close every film reader it holds."""
        with self._lock:
            for reader in self._readers.values():
                reader.close()
            self._readers.clear()


# ---------------------------------------------------------------- the service --
#: The sound served: rates and channels (a rate of millions would ask for gigabytes).
AUDIO_RATES = (8000, 48000)


def private_address(host: Optional[str]) -> bool:
    """Whether a client address is on the home network (``world/home_network.py``: the
    same ranges everywhere). Starlette's in-process test client calls itself
    ``testclient``."""
    from .home_network import private_address as home

    if host in ("testclient",):
        return True
    return home(host)


def router(library: Library):
    """The library's HTTP routes (FastAPI): the catalogue, film frames, dialogue and
    sound, book pages, and the files themselves (with ranges, for a browser's player).
    Every route refuses a client that is not on the home network, a ``Host`` that is an
    internet name (DNS rebinding) and another site's page (``Origin``), as the world does."""
    from fastapi import APIRouter, Depends, HTTPException
    from fastapi.responses import FileResponse, JSONResponse, Response

    from .home_network import same_origin, trusted_host

    def home_network(request: Request) -> None:
        host = request.client.host if request.client else None
        if not private_address(host):
            raise HTTPException(403, "the library is for the home network only")
        if not trusted_host(request.headers.get("host")):        # DNS rebinding: an internet name
            raise HTTPException(403, "the library answers home-network names only (an address, a "
                                     "local name, or a name in HBP_HOME_NAMES)")
        if not same_origin(request.headers.get("origin"), request.headers.get("host")):
            # Another site's page in a browser on the home network: as the world refuses it.
            raise HTTPException(403, "the library takes requests from its own pages only")

    api = APIRouter(dependencies=[Depends(home_network)])

    def item(item_id: str, kind: Optional[str] = None) -> Item:
        try:
            found = library.get(item_id)
        except KeyError:
            raise HTTPException(404, f"nothing in the library is called {item_id}") from None
        if kind and found.kind != kind:
            raise HTTPException(404, f"{item_id} is not a {kind}")
        return found

    @api.get("/catalogue")
    def catalogue(kind: Optional[str] = None):
        return JSONResponse({"items": library.catalogue(kind)})

    @api.get("/item/{item_id}")
    def describe(item_id: str):
        return JSONResponse(item(item_id).to_dict(library.root))

    @api.get("/film/{item_id}/dialogue")
    def dialogue(item_id: str):
        item(item_id, "film")
        return JSONResponse({"lines": [list(line) for line in library.dialogue(item_id)]})

    @api.get("/film/{item_id}/frame")
    def frame(item_id: str, t: float = 0.0, size: int = 224, fit: str = "crop", format: str = "rgb"):
        item(item_id, "film")
        size = max(16, min(int(size), 1920))
        image = library.frame(item_id, t, size, fit if fit in FITS else "crop")
        headers = {"X-Width": str(image.shape[1]), "X-Height": str(image.shape[0]), "X-Time": str(t)}
        if format in ("jpg", "jpeg"):
            from PIL import Image
            import io

            buffer = io.BytesIO()
            Image.fromarray(image).save(buffer, format="JPEG", quality=85)
            return Response(buffer.getvalue(), media_type="image/jpeg", headers=headers)
        return Response(image.tobytes(), media_type="application/octet-stream", headers=headers)

    @api.get("/{kind}/{item_id}/audio")
    def audio(kind: str, item_id: str, t: float = 0.0, seconds: float = 1.0, rate: int = 22050, channels: int = 1):
        if kind not in ("film", "music"):
            raise HTTPException(404, "only films and music have sound")
        item(item_id, kind)
        rate = int(max(AUDIO_RATES[0], min(int(rate), AUDIO_RATES[1])))
        seconds = 0.0 if seconds != seconds else max(0.0, min(seconds, 30.0))
        pcm = library.audio(item_id, t, seconds, rate, 2 if channels == 2 else 1)
        return Response(pcm.tobytes(), media_type="application/octet-stream",
                        headers={"X-Rate": str(rate), "X-Channels": str(2 if channels == 2 else 1)})

    @api.get("/book/{item_id}/pages")
    def pages(item_id: str):
        item(item_id, "book")
        return JSONResponse({"pages": library.pages(item_id)})

    @api.get("/book/{item_id}/page/{number}")
    def page(item_id: str, number: int):
        item(item_id, "book")
        return JSONResponse({"page": number, "pages": len(library.pages(item_id)),
                             "text": library.page(item_id, number)})

    @api.get("/file/{item_id}")
    def file(item_id: str):
        return FileResponse(item(item_id).path)

    return api


def create_app(library: Library):
    """The library on its own (``python -m world.library serve``), for the realistic world."""
    from fastapi import FastAPI

    app = FastAPI(title="The owner's library")
    app.include_router(router(library))
    app.state.library = library
    return app


def main(argv: Optional[Sequence[str]] = None) -> int:
    """The command line: ``list`` prints what it found, ``pending`` the films still without
    dialogue, and ``serve`` serves the library to the home network until stopped."""
    parser = argparse.ArgumentParser(description="The owner's library of films, books and music.")
    parser.add_argument("command", choices=("list", "pending", "serve"))
    parser.add_argument("--root", required=True, help="the library folder (local or a NAS mount)")
    parser.add_argument("--host", default="0.0.0.0", help="serve: where to listen (the home network)")
    parser.add_argument("--port", type=int, default=8810)
    args = parser.parse_args(argv)
    library = Library(args.root)
    if args.command == "list":
        for entry in library.catalogue():
            extra = f"  dialogue: {entry['dialogue'] or 'none yet'}" if entry["kind"] == "film" else ""
            print(f"{entry['kind']:6} {entry['id']:16} {entry['title']}{extra}")
        return 0
    if args.command == "pending":
        for item in library.pending():
            print(item.path)
        return 0
    import uvicorn

    print(f"The library ({len(library.items)} items) is at http://{args.host}:{args.port}/catalogue "
          "(home network only)")
    from .home_network import uvicorn_proxy_options

    uvicorn.run(create_app(library), host=args.host, port=args.port, log_level="warning",
                **uvicorn_proxy_options())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
