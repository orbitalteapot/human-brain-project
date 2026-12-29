"""What it saw, kept for good: the day's frames, compressed into video (docs/data.md).

The life keeps each tick's newest frame (``life.Recorder``), and on a disk spill every
closed stretch's frames go to a file of their own in its spill folder
(``~/.cache/hbp/day-frames/<name>-XXXX/``): ``<index>.npy`` (uint8, ``[frames, 3, H, W]``:
the frames that lead into it, then one a tick) and ``<index>.json`` beside it, which says what
the file is (its place in the day, how many lead frames, its ticks, when it ended, the house's
day it belongs to, whether the night's sample kept it) and whether the night still wants it.
The night relives a sample of the day (``hardware.DAY_TICKS_KEPT`` ticks); the stretches let go
from the sample during the day, and the sample once the night has relived it, are no longer
wanted by the night (``release``). They are not deleted: they are archived here first.

    ~/day-frames/2027-01-05/index.jsonl     one line a segment: what is in it (the commit)
    ~/day-frames/2027-01-05/000001.mp4      a segment: H.264, one frame a tick (5 a second)

**What is kept.** Every frame of every stretch the life closed, once (the lead frames of a
stretch are the end of the stretch before it, kept there; the index says how many led into
each), in the order they were lived within a segment, with the index saying which stretch each
run of frames is, when it was lived, and whether the night's sample held it. H.264 (libx264
through PyAV, which the images already carry), CRF 20, preset medium, 4:2:0, a key frame every
ten seconds, in MP4: any player and any browser plays it, and a research replay can seek in it.
Measured on 1,500 frames at 448 px (docs/data.md, "What it saw"): 0.6 KiB a frame from the
reference world (flat walls) and 3.2 KiB a frame from the Godot world's own renders through a
moving camera, at 41-44 dB PSNR against the frames (visually the same); ~180-300 frames a second
on two cores. A day's night sample (20,000 ticks, ~12 GB raw at 448 px) is ~63 MB; every frame
of a 20-hour waking day (360,000 ticks) ~1.1 GB. ``HBP_DAY_FRAMES_KEEP=sample`` keeps only the
night's sample (the stretches let go from it during the day are then deleted unarchived, as
before); ``HBP_DAY_ARCHIVE_DIR=`` (empty) keeps none (the night's frames deleted after it).

**Nothing is deleted before it is kept.** A segment is written to a hidden partial file,
decoded whole and checked (every frame there, each the right size, close to what was written:
``verify``), flushed to disk and renamed; then its line is appended to ``index.jsonl`` and
flushed. Only then are the raw files of its stretches deleted. A crash at any point leaves the
raw files; the next run archives them again: a segment the index does not name is a leftover
copy (its frames are still raw) and is removed, and a stretch the index already names is not
archived twice, only its raw file goes. A spill folder whose life has ended is archived by the
next life (``sweep``), never deleted unarchived: a file that cannot be read or encoded stays,
and says so.

**A shared screen is never kept** (``world/screen_share.py``): the frames of the ticks its eyes
had someone's shared screen before them are named in their stretch's description
(``unarchived``, offsets into its file), and are archived black, so the segment keeps its
length and its index its ticks. The night may relive them from the spill, as it relives the day;
they never reach the archive.

**Forgetting** (``forget``): a person who withdraws is cut from the frames lived while they
were there, as from every other store (``brain/research/governance.py``): the stretches lived
within those times are taken out of their segments (the rest encoded again and checked before
the old segment goes) and out of the index. That is the only way frames leave the archive.

    python -m brain.embodiment.day_frames archive --spill ~/.cache/hbp/day-frames/kit-ab12
    python -m brain.embodiment.day_frames check [DAY ...]
    python -m brain.embodiment.day_frames list
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import fcntl
import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np

#: Where the archive lives: ``$HBP_DAY_ARCHIVE_DIR`` (empty: no archive), else ``~/day-frames``.
ARCHIVE_ENV = "HBP_DAY_ARCHIVE_DIR"
#: ``all`` (default): every closed stretch is archived; ``sample``: only the night's sample.
KEEP_ENV = "HBP_DAY_FRAMES_KEEP"
#: The encoding (module docstring): chosen on the measured samples in docs/data.md.
CODEC, CRF, PRESET, PIX_FMT, KEY_EVERY = "libx264", 20, "medium", "yuv420p", 50
#: Frames a second: one a tick (``world.api.TICK_SECONDS``, 0.2 s).
FPS = 5
#: Encoder threads (the life's own work comes first: the archiver also runs at nice 10).
THREADS = 2
#: The fewest frames let go during the day that make a segment (the night archives the rest,
#: whatever their number), and the most in one segment (~30 minutes of life).
BATCH_FRAMES, SEGMENT_FRAMES = 3_000, 9_000
#: A decoded frame further than this from what was written (PSNR, dB) is a broken segment.
MIN_PSNR = 30.0
#: The index of a day's folder, and a stretch's description beside its frames.
INDEX, SIDECAR = "index.jsonl", ".json"


def archive_root() -> Optional[Path]:
    """Where the frames are kept: ``$HBP_DAY_ARCHIVE_DIR`` (empty: nowhere, the night's frames
    are deleted after it as they once were), else ``~/day-frames`` (the life's home, on the
    life's volume, which ``./hbp backup`` covers)."""
    chosen = os.environ.get(ARCHIVE_ENV)
    if chosen is not None:
        return Path(chosen).expanduser() if chosen.strip() else None
    return Path.home() / "day-frames"


def keeps_all() -> bool:
    """Whether the stretches let go from the night's sample during the day are archived too
    (``$HBP_DAY_FRAMES_KEEP``, ``all`` unless it says ``sample``)."""
    return os.environ.get(KEEP_ENV, "all").strip().lower() != "sample"


def house_day(t: Optional[float] = None) -> str:
    """The house's date (this process's local time: Europe/Oslo in the containers) at ``t``."""
    return time.strftime("%Y-%m-%d", time.localtime(time.time() if t is None else t))


# ------------------------------------------------------------------ the spill's stretches
def _write_json(path: Path, value: Dict[str, object]) -> None:
    """``value`` to ``path`` through a temporary file and a rename (the old one or the new one)."""
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(value))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def write_stretch(folder: Path, name: str, index: int, frames: np.ndarray, lead: int, day: str,
                  sampled: bool = True, open_stretch: bool = False, t1: Optional[float] = None,
                  unarchived: Sequence[int] = ()) -> Path:
    """A closed stretch's frames (``[n, 3, H, W]`` uint8, its ``lead`` frames first) to
    ``<folder>/<name>.npy``, its description to ``<name>.json``. The description is written
    first, and the frames through a temporary file and a rename: a frames file that is there is
    whole, and is described. ``index``: its place in the day; ``sampled``: the night's sample
    keeps it (the night wants it until it is ``release``d); ``open_stretch``: the unfinished
    stretch a life left as it ended; ``unarchived``: offsets of frames never to be archived (a
    shared screen before its eyes: archived black). Returns the frames' file."""
    folder = Path(folder)
    _write_json(folder / f"{name}{SIDECAR}", {
        "index": int(index), "lead": int(lead), "ticks": int(len(frames) - lead), "day": day,
        "t1": float(time.time() if t1 is None else t1), "sampled": bool(sampled), "open": bool(open_stretch),
        "night": bool(sampled and not open_stretch),
        **({"unarchived": sorted({int(i) for i in unarchived})} if len(unarchived) else {})})
    path = folder / f"{name}.npy"
    temporary = folder / f".{name}.npy.tmp"
    with open(temporary, "wb") as handle:
        np.save(handle, np.ascontiguousarray(frames))
    os.replace(temporary, path)
    return path


def release(folder: Path, name: str, dropped: bool = False) -> None:
    """The night no longer wants the stretch ``name`` of ``folder``: it may be archived, and its
    raw file deleted once it is. ``dropped``: let go from the night's sample (the night never
    relives it), not let go after the night."""
    path = Path(folder) / f"{name}{SIDECAR}"
    try:
        info = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if info.get("night") or (dropped and info.get("sampled")):
        info["night"] = False
        info["sampled"] = bool(info.get("sampled")) and not dropped
        _write_json(path, info)


def _describe(npy: Path) -> Optional[Dict[str, object]]:
    """A stretch's description from its sidecar; for frames written before sidecars (or whose
    sidecar was never written: a crash between the two), one read from the file itself: no lead
    frames known, its day from when it was written, not in the night's sample. None when the
    frames cannot be read (a file cut short): such a file is left, never deleted."""
    side = npy.with_suffix(SIDECAR)
    try:
        info = json.loads(side.read_text(encoding="utf-8"))
        if isinstance(info, dict) and "index" in info:
            return info
    except (OSError, ValueError):
        pass
    try:
        frames = np.load(npy, mmap_mode="r")
        count = int(frames.shape[0])
    except (OSError, ValueError):
        return None
    t1 = npy.stat().st_mtime
    try:
        index = int(npy.stem.rsplit("-", 1)[-1])
    except ValueError:
        index = -1
    return {"index": index, "lead": 0, "ticks": count, "day": house_day(t1), "t1": t1, "sampled": False,
            "open": False, "night": False, "legacy": True}


def stretches(folder: Path, everything: bool = False) -> List[Tuple[Path, Dict[str, object]]]:
    """The stretches of a spill folder that may be archived now, as ``(frames file, description)``,
    in the order they were lived: those the night no longer wants, or every one with
    ``everything`` (a folder whose life has ended)."""
    out = []
    for npy in Path(folder).glob("*.npy"):
        info = _describe(npy)
        if info is None or (info.get("night") and not everything):
            continue
        out.append((npy, info))
    return sorted(out, key=lambda s: (float(s[1].get("t1") or 0.0), int(s[1].get("index", 0))))


def _delete_raw(npy: Path) -> None:
    """A stretch's raw frames and their description (the frames first: a description left alone
    describes nothing and is ignored)."""
    npy.unlink(missing_ok=True)
    npy.with_suffix(SIDECAR).unlink(missing_ok=True)


# ------------------------------------------------------------------ encoding, checking
def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    """Peak signal-to-noise ratio of two uint8 images, in dB (99 when identical)."""
    error = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return 99.0 if error == 0.0 else 10.0 * float(np.log10(255.0 ** 2 / error))


def _pixel_format(height: int, width: int) -> str:
    """4:2:0 (``PIX_FMT``) where the frame's sides are even, else 4:4:4 (4:2:0 needs them even)."""
    return PIX_FMT if height % 2 == 0 and width % 2 == 0 else "yuv444p"


def encode(path: Path, frames: Iterable[np.ndarray], height: int, width: int) -> int:
    """Encode ``frames`` (each ``[H, W, 3]`` uint8) into an MP4 at ``path`` (``CODEC`` at ``CRF``).
    Returns how many were written."""
    import av

    count = 0
    with av.open(str(path), "w", format="mp4") as container:
        stream = container.add_stream(CODEC, rate=FPS)
        context = stream.codec_context
        context.width, context.height, context.pix_fmt = int(width), int(height), _pixel_format(height, width)
        context.options = {"crf": str(CRF), "preset": PRESET, "g": str(KEY_EVERY), "threads": str(THREADS)}
        for frame in frames:
            picture = av.VideoFrame.from_ndarray(np.ascontiguousarray(frame), format="rgb24")
            for packet in stream.encode(picture):
                container.mux(packet)
            count += 1
        for packet in stream.encode():
            container.mux(packet)
    return count


def decode(path: Path) -> Iterator[np.ndarray]:
    """Every frame of a segment, as ``[H, W, 3]`` uint8, in order."""
    import av

    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            yield frame.to_ndarray(format="rgb24")


def verify(path: Path, frames: int, height: int, width: int,
           against: Optional[Dict[int, np.ndarray]] = None) -> str:
    """Decode the segment at ``path`` whole: "" when it holds exactly ``frames`` frames, each
    ``height`` x ``width``, and those in ``against`` (``{position: [H, W, 3]}``) within ``MIN_PSNR``
    of what was written; else what is wrong."""
    count = 0
    try:
        for count, image in enumerate(decode(path), 1):
            if image.shape != (height, width, 3):
                return f"frame {count - 1} is {image.shape[1]}x{image.shape[0]}, not {width}x{height}"
            wanted = (against or {}).get(count - 1)
            if wanted is not None and _psnr(image, wanted) < MIN_PSNR:
                return f"frame {count - 1} decodes to something else ({_psnr(image, wanted):.1f} dB)"
    except Exception as error:  # noqa: BLE001 — any decoder error is a segment that does not decode
        return f"it does not decode ({error})"
    if count != frames:
        return f"it holds {count} frames, not {frames}"
    return ""


def sha256(path: Path) -> str:
    """The SHA-256 of a file's bytes."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _fsync_folder(folder: Path) -> None:
    """Make the renames in ``folder`` durable."""
    try:
        handle = os.open(folder, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(handle)
    except OSError:
        pass
    finally:
        os.close(handle)


# ------------------------------------------------------------------ a day's folder
#: The file in a day's folder that whoever archives or forgets in it holds (``locked``).
LOCK = ".lock"


@contextlib.contextmanager
def locked(folder: Path) -> Iterator[None]:
    """The day's folder ``folder`` held by this caller alone while the ``with`` lasts (an
    exclusive ``flock`` on its ``LOCK``, which another process or thread waits for). Two
    archivers can write one day at once (the life's and a fork's: the daily battery lives a
    fork beside the life): one tidying it while the other has renamed a segment into place and
    not yet committed it would remove that segment, or write its own under the same name; the
    other would then commit it and delete its raw frames."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    handle = os.open(folder / LOCK, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield
    finally:
        os.close(handle)


class Day:
    """One day of the archive: ``<root>/<YYYY-MM-DD>/``, its segments and its index (one line a
    segment, appended only once the segment is written and checked: the commit)."""

    def __init__(self, root: Path, day: str):
        self.folder = Path(root) / day
        self.day = day

    def entries(self) -> List[Dict[str, object]]:
        """The index's lines, in the order written (a torn last line, from a crash mid-append,
        is not one)."""
        try:
            text = (self.folder / INDEX).read_text(encoding="utf-8")
        except OSError:
            return []
        out = []
        for line in text.splitlines():
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if isinstance(entry, dict) and entry.get("segment"):
                out.append(entry)
        return out

    def sources(self) -> Set[str]:
        """Every stretch the index holds, by its source (``<spill folder>/<index>``)."""
        return {str(s.get("source")) for e in self.entries() for s in e.get("stretches", [])}

    def tidy(self) -> List[str]:
        """Remove what an interrupted run left: partial files (a segment being written, or a
        forgetting's scratch copy), and segments the index does not name (their frames are still
        raw in the spill: a crash came before the commit). Returns their names."""
        if not self.folder.is_dir():
            return []
        named = {str(e["segment"]) for e in self.entries()}
        removed = []
        for path in self.folder.iterdir():
            if (path.name.startswith(".") and path.name.endswith((".partial", ".forget.npy"))) or (
                    path.suffix == ".mp4" and path.name not in named):
                path.unlink(missing_ok=True)
                removed.append(path.name)
        return removed

    def _next_name(self) -> str:
        numbers = [int(p.stem) for p in self.folder.glob("*.mp4") if p.stem.isdigit()]
        numbers += [int(str(e["segment"]).split(".")[0]) for e in self.entries()
                    if str(e["segment"]).split(".")[0].isdigit()]
        return f"{max(numbers, default=0) + 1:06d}.mp4"

    def append(self, entry: Dict[str, object]) -> None:
        """Commit one segment: its line appended to the index and flushed to disk."""
        with open(self.folder / INDEX, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def rewrite(self, entries: Sequence[Dict[str, object]]) -> None:
        """The index written again whole (a forgetting), through a temporary file and a rename."""
        temporary = self.folder / (INDEX + ".tmp")
        with open(temporary, "w", encoding="utf-8") as handle:
            handle.write("".join(json.dumps(e) + "\n" for e in entries))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, self.folder / INDEX)
        _fsync_folder(self.folder)

    def write_segment(self, parts: Sequence[Tuple[Dict[str, object], np.ndarray]], log: Callable[[str], None],
                      commit: bool = True) -> Optional[Dict[str, object]]:
        """Encode ``parts`` (each a stretch's description, as its index line will hold it, and its
        frames ``[n, 3, H, W]``, all of one size, lead frames already left out) into one new
        segment, check it, and (with ``commit``) commit it: its line appended to the index. Returns
        its index line, or None when it could not be written or did not check (nothing is
        committed then, and nothing should be deleted)."""
        if not parts:
            return None
        self.folder.mkdir(parents=True, exist_ok=True)
        height, width = int(parts[0][1].shape[2]), int(parts[0][1].shape[3])
        name = self._next_name()
        partial = self.folder / f".{name}.partial"
        total = sum(len(f) for _, f in parts)
        samples: Dict[int, np.ndarray] = {}
        stretches_out, position = [], 0
        for info, frames in parts:
            stretches_out.append({**info, "first": position, "frames": int(len(frames))})
            samples[position] = np.array(frames[0].transpose(1, 2, 0))
            samples[position + len(frames) - 1] = np.array(frames[-1].transpose(1, 2, 0))
            position += len(frames)

        def pictures() -> Iterator[np.ndarray]:
            for _, frames in parts:
                for frame in frames:
                    yield frame.transpose(1, 2, 0)

        try:
            written = encode(partial, pictures(), height, width)
            problem = "" if written == total else f"{written} of {total} frames written"
            problem = problem or verify(partial, total, height, width, against=samples)
            if problem:
                log(f"[frames] {self.day}: a segment did not check ({problem}); its frames stay raw")
                partial.unlink(missing_ok=True)
                return None
            with open(partial, "rb") as handle:
                os.fsync(handle.fileno())
            digest, size = sha256(partial), partial.stat().st_size
            os.replace(partial, self.folder / name)
            _fsync_folder(self.folder)
        except OSError as error:
            partial.unlink(missing_ok=True)
            log(f"[frames] {self.day}: a segment could not be written ({error}); its frames stay raw")
            return None
        entry = {"segment": name, "frames": total, "bytes": size, "sha256": digest, "codec": "h264",
                 "crf": CRF, "pix_fmt": _pixel_format(height, width), "fps": FPS, "size": [height, width],
                 "written": time.time(), "stretches": stretches_out}
        if commit:
            self.append(entry)
        return entry

    def check(self) -> List[str]:
        """Every segment of the index read again: its bytes' SHA-256 as committed, and decoded
        whole to its frame count. The problems, one line each (none: all is well)."""
        problems = []
        for entry in self.entries():
            path = self.folder / str(entry["segment"])
            if not path.is_file():
                problems.append(f"{self.day}/{entry['segment']} is missing")
                continue
            if sha256(path) != entry.get("sha256"):
                problems.append(f"{self.day}/{entry['segment']} is not what was written (its SHA-256 differs)")
                continue
            height, width = (int(x) for x in entry.get("size", (0, 0)))
            problem = verify(path, int(entry["frames"]), height, width)
            if problem:
                problems.append(f"{self.day}/{entry['segment']}: {problem}")
        return problems


# ------------------------------------------------------------------ archiving a spill folder
def archive(folder: Path, root: Path, everything: bool = False, at_least: int = 1,
            log: Callable[[str], None] = print, keep_unsampled: Optional[bool] = None) -> Dict[str, int]:
    """Archive the stretches of the spill folder ``folder`` that the night no longer wants (every
    one with ``everything``) into ``root``, once there are frames enough for ``at_least``; then
    delete the raw files of those archived, and only those. With ``keep_unsampled`` False
    (``HBP_DAY_FRAMES_KEEP=sample``), a stretch let go from the night's sample is deleted
    unarchived. Counts: ``archived`` stretches, ``frames``, ``segments``, ``deleted`` raw files
    (unarchived ones included), ``left`` (could not be archived: kept raw)."""
    folder, root = Path(folder), Path(root)
    keep_unsampled = keeps_all() if keep_unsampled is None else keep_unsampled
    counts = {"archived": 0, "frames": 0, "segments": 0, "deleted": 0, "left": 0}
    found = stretches(folder, everything)
    if not keep_unsampled:
        for npy, _ in [s for s in found if not s[1].get("sampled")]:
            _delete_raw(npy)
            counts["deleted"] += 1
        found = [s for s in found if s[1].get("sampled")]
    waiting = sum(int(info.get("ticks", 0)) for _, info in found)
    if not found or waiting < max(int(at_least), 1):
        return counts
    by_day: Dict[str, List[Tuple[Path, Dict[str, object]]]] = {}
    for npy, info in found:
        by_day.setdefault(str(info.get("day") or house_day(float(info.get("t1") or 0.0))), []).append((npy, info))
    for day_name, items in sorted(by_day.items()):
        day = Day(root, day_name)
        with locked(day.folder):                      # one archiver at a time in a day (``locked``)
            _archive_day(day, folder, items, counts, log)
    return counts


def _archive_day(day: Day, folder: Path, items: List[Tuple[Path, Dict[str, object]]], counts: Dict[str, int],
                 log: Callable[[str], None]) -> None:
    """``archive``'s work in one day, the day held (``locked``): what an interrupted run left
    tidied, then ``items`` (stretches of ``folder``) written as segments and committed, those the
    index already holds only deleted."""
    day.tidy()
    known = day.sources()
    batch: List[Tuple[Path, Dict[str, object], np.ndarray]] = []
    for npy, info in items:
        source = f"{folder.name}/{npy.stem}"
        if source in known:                           # archived by a run that stopped before deleting
            _delete_raw(npy)
            counts["deleted"] += 1
            continue
        try:
            # Mapped, not read: a segment's stretches are encoded a frame at a time, and a
            # whole segment's frames (5 GB at 448 px) never sit in the life's memory.
            frames = np.load(npy, mmap_mode="r")
        except (OSError, ValueError) as error:
            log(f"[frames] {npy} cannot be read ({error}): kept as it is")
            counts["left"] += 1
            continue
        lead = min(int(info.get("lead", 0)), len(frames))
        frames = frames[lead:]
        hidden = [int(i) - lead for i in info.get("unarchived") or () if lead <= int(i) < lead + len(frames)]
        if hidden:                                    # a shared screen: never archived (black)
            frames = np.array(frames)
            frames[hidden] = 0
        batch.append((npy, info, frames))
        if sum(len(f) for _, _, f in batch) >= SEGMENT_FRAMES:
            _commit(day, folder, batch, counts, log)
            batch = []
    _commit(day, folder, batch, counts, log)


def _commit(day: Day, folder: Path, batch: List[Tuple[Path, Dict[str, object], np.ndarray]],
            counts: Dict[str, int], log: Callable[[str], None]) -> None:
    """``batch`` written as segments (one per frame size) and committed, then (and only then)
    each segment's raw files deleted."""
    tick = 1.0 / FPS
    by_size: Dict[Tuple[int, ...], List[Tuple[Path, Dict[str, object], np.ndarray]]] = {}
    for item in batch:
        if len(item[2]):
            by_size.setdefault(tuple(item[2].shape[1:]), []).append(item)
    for group in by_size.values():
        parts = []
        for npy, info, frames in group:
            t1 = float(info.get("t1") or 0.0)
            parts.append(({"source": f"{folder.name}/{npy.stem}", "index": int(info.get("index", -1)),
                           "lead": int(info.get("lead", 0)), "t0": t1 - len(frames) * tick, "t1": t1,
                           "sampled": bool(info.get("sampled")), "open": bool(info.get("open")),
                           **({"legacy": True} if info.get("legacy") else {})}, frames))
        entry = day.write_segment(parts, log)
        if entry is None:
            counts["left"] += len(group)
            continue
        counts["segments"] += 1
        for npy, _, frames in group:
            counts["archived"] += 1
            counts["frames"] += len(frames)
            del frames                                   # its mapping, before the file goes
            _delete_raw(npy)
            counts["deleted"] += 1


# ------------------------------------------------------------------ a life's spill folders
def sweep(spill: Path, root: Optional[Path], running: Callable[[Path], bool], log: Callable[[str], None] = print,
          keep_unsampled: Optional[bool] = None) -> List[str]:
    """The spill folders under ``spill`` whose life has ended (``running(folder)`` False): every
    stretch archived into ``root`` (with no archive, ``root`` None, deleted as before), and the
    folder removed once no frames are left in it. A folder whose frames could not all be archived
    stays, and is said. Returns the names of the folders removed."""
    import shutil

    removed: List[str] = []
    spill = Path(spill)
    if not spill.is_dir():
        return removed
    for folder in sorted(spill.iterdir()):
        if not folder.is_dir() or running(folder):
            continue
        if root is not None:
            counts = archive(folder, root, everything=True, log=log, keep_unsampled=keep_unsampled)
            if counts["archived"]:
                log(f"[frames] a life that ended left {counts['archived']} stretches ({counts['frames']} frames): "
                    f"archived in {root}")
            if any(folder.glob("*.npy")):
                log(f"[frames] {folder} still holds frames it could not archive: kept")
                continue
        shutil.rmtree(folder, ignore_errors=True)
        removed.append(folder.name)
    return removed


# ------------------------------------------------------------------ forgetting
def forget(root: Path, spans: Sequence[Tuple[float, float]], dry_run: bool = False,
           log: Callable[[str], None] = print) -> Dict[str, int]:
    """Take out of the archive every stretch lived within one of ``spans`` (``(start, end)``,
    Unix seconds): a person who withdrew was there then. Each segment that holds one is encoded
    again without it, checked, and committed in its place (the index rewritten), and only then is
    the old segment deleted; a segment left empty goes. Counts of ``stretches`` and ``frames``
    taken out and ``segments`` changed (counted only, with ``dry_run``)."""
    counts = {"stretches": 0, "frames": 0, "segments": 0}
    root = Path(root)
    if not root.is_dir() or not spans:
        return counts

    def within(stretch: Dict[str, object]) -> bool:
        t0, t1 = float(stretch.get("t0", 0.0)), float(stretch.get("t1", 0.0))
        return any(t0 <= b and a <= t1 for a, b in spans)

    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        with contextlib.nullcontext() if dry_run else locked(folder):    # no archiver writes it meanwhile
            _forget_day(Day(root, folder.name), within, counts, dry_run, log)
    return counts


def _forget_day(day: Day, within: Callable[[Dict[str, object]], bool], counts: Dict[str, int], dry_run: bool,
                log: Callable[[str], None]) -> None:
    """``forget``'s work in one day, the day held (``locked``): each segment holding a stretch
    ``within`` says goes is written again without it, checked and committed, then the old one
    deleted; counts added to ``counts``."""
    folder = day.folder
    for entry in day.entries():
        gone = [s for s in entry.get("stretches", []) if within(s)]
        if not gone:
            continue
        counts["stretches"] += len(gone)
        counts["frames"] += sum(int(s["frames"]) for s in gone)
        counts["segments"] += 1
        if dry_run:
            continue
        old = folder / str(entry["segment"])
        height, width = (int(x) for x in entry.get("size", (0, 0)))
        # Decoded to a scratch file beside it, not into memory (a segment is up to 5 GB raw).
        scratch = folder / f".{old.stem}.forget.npy"
        frames = np.lib.format.open_memmap(scratch, mode="w+", dtype=np.uint8,
                                           shape=(int(entry["frames"]), height, width, 3))
        try:
            for n, image in enumerate(decode(old)):
                if n < len(frames):
                    frames[n] = image
            parts = []
            for stretch in entry["stretches"]:
                if not within(stretch):
                    first, n = int(stretch["first"]), int(stretch["frames"])
                    part = frames[first:first + n].transpose(0, 3, 1, 2)
                    parts.append(({k: v for k, v in stretch.items() if k not in ("first", "frames")}, part))
            new = day.write_segment(parts, log, commit=False) if parts else None
        finally:
            del frames
            scratch.unlink(missing_ok=True)
        if parts and new is None:
            raise OSError(f"{folder.name}/{entry['segment']} could not be written again without them")
        # The old segment's line becomes the new one's (or goes) in one rename of the index;
        # only then is the old segment deleted.
        day.rewrite([new if e["segment"] == entry["segment"] else e for e in day.entries()
                     if e["segment"] != entry["segment"] or new is not None])
        old.unlink(missing_ok=True)


# ------------------------------------------------------------------ in the life
class Archiver:
    """Archives a life's spill in the background, one run at a time, at a low priority: the
    folders of lives that ended (``sweep``, once, as it starts), then whatever its own folder
    holds that the night no longer wants, whenever it is ``poke``d (a run waits for
    ``BATCH_FRAMES`` frames unless ``flush``). PyAV encodes without holding Python's lock, so the
    life's own loop goes on meanwhile."""

    def __init__(self, spill_root: Path, own: Path, root: Optional[Path], running: Callable[[Path], bool],
                 log: Callable[[str], None] = print):
        self.spill_root, self.own, self.root, self.running, self.log = Path(spill_root), Path(own), root, running, log
        self._wanted = threading.Event()
        self._flush = False
        self._stopping = False
        self._idle = threading.Event()
        self._lock = threading.Lock()
        self.counts = {"archived": 0, "frames": 0, "segments": 0, "deleted": 0, "left": 0}
        self.removed: List[str] = []
        self._sweep = True
        self._wanted.set()
        self._thread = threading.Thread(target=self._run, name="day-frames", daemon=True)
        self._thread.start()

    def poke(self, flush: bool = False) -> None:
        """Archive what the night no longer wants: now with ``flush``, else once enough has gathered."""
        with self._lock:
            self._flush = self._flush or flush
            self._idle.clear()
            self._wanted.set()

    def wait(self, timeout: Optional[float] = None) -> bool:
        """Until nothing is asked of it (True), or ``timeout`` seconds pass (False)."""
        return self._idle.wait(timeout)

    def stop(self, timeout: Optional[float] = 60.0) -> bool:
        """Archive what is left now, waiting ``timeout`` seconds at most; whatever is not done by
        then stays raw for the next life's sweep. True when it all finished."""
        self.poke(flush=True)
        finished = self.wait(timeout)
        self._stopping = True
        self._wanted.set()
        return finished

    def _run(self) -> None:
        """The archiver's thread: at nice 10, waits to be asked, then sweeps (once) and archives
        its own folder, until ``stop``; a failure is said and the frames stay raw."""
        try:
            os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 10)
        except (AttributeError, OSError):
            pass
        while True:
            self._wanted.wait()
            with self._lock:
                self._wanted.clear()
                flush, self._flush = self._flush, False
            if self._stopping:
                self._idle.set()
                return
            try:
                if self._sweep:
                    self._sweep = False
                    self.removed += sweep(self.spill_root, self.root,
                                          lambda f: f.resolve() == self.own.resolve() or self.running(f), self.log)
                if self.root is not None and self.own.is_dir():
                    done = archive(self.own, self.root, at_least=1 if flush else BATCH_FRAMES, log=self.log)
                    for key, value in done.items():
                        self.counts[key] += value
                elif self.own.is_dir():
                    for npy, _ in stretches(self.own):            # no archive: as before, they go
                        _delete_raw(npy)
            except Exception as error:  # noqa: BLE001 — never the life's end: the frames stay raw, and it says so
                self.log(f"[frames] archiving stopped ({type(error).__name__}: {error}); the frames stay raw")
            with self._lock:
                if not self._wanted.is_set():
                    self._idle.set()


# ------------------------------------------------------------------ the command line
def days(root: Path) -> List[Day]:
    """The archive's days, oldest first."""
    root = Path(root)
    return [Day(root, p.name) for p in sorted(root.iterdir()) if p.is_dir()] if root.is_dir() else []


def _parse_day(text: str) -> str:
    """A day as ``YYYY-MM-DD`` (checked)."""
    return dt.date.fromisoformat(text).isoformat()


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``archive`` a spill folder now, ``check`` days of the archive, or ``list`` them."""
    parser = argparse.ArgumentParser(prog="python -m brain.embodiment.day_frames", description=__doc__.split("\n")[0])
    parser.add_argument("--to", default=None, help="the archive (default $HBP_DAY_ARCHIVE_DIR, else ~/day-frames)")
    sub = parser.add_subparsers(dest="command", required=True)
    put = sub.add_parser("archive", help="archive a spill folder whose life has ended (every stretch in it)")
    put.add_argument("--spill", required=True)
    look = sub.add_parser("check", help="read every segment again: its SHA-256, decoded whole")
    look.add_argument("days", nargs="*", type=_parse_day)
    sub.add_parser("list", help="each day: segments, frames, size")
    args = parser.parse_args(argv)
    root = Path(args.to).expanduser() if args.to else archive_root()
    if root is None:
        raise SystemExit("No archive: $HBP_DAY_ARCHIVE_DIR is empty.")
    if args.command == "archive":
        counts = archive(Path(args.spill), root, everything=True)
        print(json.dumps(counts))
        return 0 if not counts["left"] else 1
    chosen = days(root) if args.command == "list" or not args.days else [Day(root, d) for d in args.days]
    bad = 0
    for day in chosen:
        entries = day.entries()
        if args.command == "list":
            print(f"{day.day}: {len(entries)} segments, {sum(int(e['frames']) for e in entries):,} frames, "
                  f"{sum(int(e['bytes']) for e in entries) / 1e6:.1f} MB")
            continue
        problems = day.check()
        bad += len(problems)
        print("\n".join(problems) if problems else f"{day.day}: {len(entries)} segments, all whole")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
