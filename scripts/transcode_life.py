"""Shrink the archive to what the brain actually looks at.

    python scripts/transcode_life.py corpora/video --out corpora/video-small
    python scripts/transcode_life.py corpora/video --out corpora/video-small --workers 16
    python scripts/transcode_life.py corpora/video --out corpora/video-small --dry-run

    # also on the owner's enrolled devices (docs/distributed.md):
    python scripts/transcode_life.py /mnt/life/video --out corpora/video --distributed \\
        --shared-root /mnt/life        # each worker started with --shared <its mount>
    python scripts/transcode_life.py corpora/video --out corpora/video-small --distributed

The brain sees 112x112 pixels. A 1080p archive carries 165 times that many, and every
one of them is decoded, scaled and thrown away on every pass. For a few home videos
that is a rounding error. For a recording of a life it is the single thing standing
between you and training:

    175,000 hours at 1080p   350 TB   51 days of decode per pass on 20 cores
    the same at 128p          ~14 TB   under two days

Decode cost tracks pixel count, so the saving is not incremental. Transcoding is a
one-time cost that pays for itself inside the first pass, and it turns an archive that
does not fit on any reasonable disk into one that does.

**128p, not 112p.** The loader scales the short side to 112 and centre-crops, so the
source needs a short side of at least 112; 128 leaves margin for the crop to be a crop
rather than the whole frame. Going lower does not help — the model would be
interpolating up from less than it asks for.

What is deliberately kept: the aspect ratio, so people are not stretched; the audio, at
the 16 kHz mono the cochlea wants; and the transcript sidecars, copied across
unchanged. What is lost is detail the model never had access to in the first place.

**Safe to stop and re-run.** A file is written under a temporary name and moved into
place only after it decodes to the asked-for short side and sample rate, so whatever is
in ``--out`` is finished; a re-run skips it. A file that fails is listed at the end (and
the exit status is 1); a re-run tries it again.

**On the owner's other machines** (``--distributed``). This machine's ``--workers`` go
on as usual, and the same per-file transcode is also offered, as ``transcode`` tasks,
to every device enrolled with ``python -m brain.distributed pair`` whose worker is
connected — this process runs the coordinator, on ``BRAIN_COORDINATOR_PORT`` (default
47475). A device that fails or disappears mid-file has the file retried on another;
one that fails every attempt is reported, never dropped. Two ways to get the footage
there, chosen by a flag:

``--shared-root PATH``  the archive is on storage every worker mounts (each started
                        with ``--shared`` at its own mount point); PATH is that folder
                        here, and workers read the files from it themselves. The fast
                        path: moving the 1080p archive takes 32 days over 1 GbE and 3.2
                        at 10 GbE, so put it on shared storage with a fast link.
(default)               the bytes are shipped through the coordinator. Every source
                        byte crosses the network, which then bounds the whole run, and
                        it says so with the numbers before starting.

**448p for borrowed senses** (``--resolution 448``). The presets from 16 GB up read the
life through DINOv2 at 448x448 (``senses=pretrained``, ``image_size`` 448: 32x32 patches
pooled 4x4 to the brain's 8x8 scene grid); a 224p archive would be interpolated up from
a quarter of the pixels the eyes now take, and 112 from a sixteenth. ``--resolution 448``
keeps a 512-pixel short side for the same crop margin as 128 gives 112; ``--resolution
224`` (256p) is for a brain set to read 224 px (``--set image_size=224``). The archive
grows less than the pixel count does — H.264 at a fixed quality spends roughly
pixels^0.75 — so ``archive_estimate``: ~80 MB per hour at 128p (14 TB for 175,000
hours), ~200 MB per hour at 256p (~35 TB), ~540 MB per hour at 512p (~94 TB), audio
included. The feature hosts each read their own copy, so it is that size on every host
that serves vision.

**The sound only** (``--modalities text,hearing``). A brain made without sight never
decodes a frame, so no video is transcoded at all: each file becomes its 16 kHz mono
sound in an MP4 with no video stream (15-30 MB an hour at 32-64 kbit/s AAC — 2.5-5 TB
for the 175,000-hour life, against ~14 TB at 128p), with the transcript beside it, which
is everything a hearing-only brain's loader reads. With ``--modalities text`` there is
nothing to transcode: that brain lives by reading, and refuses here.

This is lossy and it does not touch the originals. Keep them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from brain.data.corpus_index import walk  # noqa: E402

TRANSCRIPT_SUFFIXES = (".transcript.jsonl", ".jsonl")

# docs/distributed.md: the 1080p archive, and what moving it once takes per link.
ARCHIVE_BYTES = 350e12

#: The short side kept for each resolution the senses read: the loader centre-crops
#: to the resolution, and the margin is what makes the crop a crop.
RESOLUTIONS = {112: 128, 224: 256, 448: 512}
#: The life as the docs measure it, and what an hour of it is at 128p (14 TB in all).
LIFE_HOURS = 175_000
AUDIO_BYTES_PER_HOUR = 32_000 / 8 * 3600          # 16 kHz mono AAC at ~32 kbit/s
VIDEO_BYTES_PER_HOUR_128 = 14e12 / LIFE_HOURS - AUDIO_BYTES_PER_HOUR


def archive_estimate(height: int, hours: float = LIFE_HOURS) -> float:
    """Bytes of an archive transcoded to a ``height`` short side: video scaling as
    pixels**0.75 at a fixed CRF from the measured 128p figure, plus the audio."""
    video = VIDEO_BYTES_PER_HOUR_128 * ((height / 128) ** 2) ** 0.75
    return hours * (video + AUDIO_BYTES_PER_HOUR)


#: Links the archive might be shipped over, and their bytes a second (``shipping_warning``).
LINKS = (("1 GbE", 125e6), ("10 GbE", 1.25e9), ("Wi-Fi", 40e6))
#: Shipped bytes held for devices at once (each in flight until its result is back).
MAX_INFLIGHT_BYTES = 2 << 30


def ffmpeg_available() -> bool:
    """Whether ``ffmpeg`` is on the PATH."""
    return shutil.which("ffmpeg") is not None


def target_for(source: Path, root: Path, out: Path) -> Path:
    """Where a source file's transcoded copy goes: the same place under ``out``, as ``.mp4``."""
    return (out / source.relative_to(root)).with_suffix(".mp4")


def partial_for(destination: Path) -> Path:
    """The temporary name a transcode is written under until it is checked and moved into place."""
    return destination.with_suffix(".part.mp4")


def copy_sidecar(source: Path, destination: Path) -> None:
    """The transcript belongs beside the footage it describes."""
    for suffix in TRANSCRIPT_SUFFIXES:
        sidecar = source.with_suffix("").with_name(source.stem + suffix)
        if sidecar.exists():
            shutil.copy2(sidecar, destination.with_suffix("").with_name(destination.stem + suffix))
            break


# ------------------------------------------------------------------- checking
def probe(path: Path) -> Dict[str, Optional[int]]:
    """Width and height of the first decoded video frame, and the sample rate and
    channels of the first decoded audio frame (None where there is no such stream).
    Decoding, not just reading headers: a file that cannot be played is not done."""
    try:
        import av
    except ImportError:
        return _probe_ffmpeg(path)
    info: Dict[str, Optional[int]] = {"width": None, "height": None, "rate": None,
                                      "channels": None}
    with av.open(str(path)) as container:
        if container.streams.video:
            for frame in container.decode(video=0):
                info["width"], info["height"] = frame.width, frame.height
                break
    with av.open(str(path)) as container:
        if container.streams.audio:
            stream = container.streams.audio[0]
            for frame in container.decode(audio=0):
                info["rate"] = frame.sample_rate
                info["channels"] = stream.codec_context.channels
                break
    return info


def _probe_ffmpeg(path: Path) -> Dict[str, Optional[int]]:
    """``probe`` without PyAV: ffprobe for the streams, ffmpeg to decode a second."""
    shown = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_type,width,height,sample_rate,channels", "-of", "json", str(path)],
        capture_output=True, text=True, timeout=120)
    if shown.returncode != 0:
        raise ValueError((shown.stderr or "ffprobe failed").strip()[:200])
    decoded = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-t", "1", "-i", str(path), "-f", "null", "-"],
        capture_output=True, text=True, timeout=300)
    if decoded.returncode != 0 or decoded.stderr.strip():
        raise ValueError((decoded.stderr or "ffmpeg could not decode it").strip()[:200])
    info: Dict[str, Optional[int]] = {"width": None, "height": None, "rate": None,
                                      "channels": None}
    for stream in json.loads(shown.stdout).get("streams", []):
        if stream.get("codec_type") == "video" and info["width"] is None:
            info["width"], info["height"] = int(stream["width"]), int(stream["height"])
        elif stream.get("codec_type") == "audio" and info["rate"] is None:
            info["rate"], info["channels"] = int(stream["sample_rate"]), int(stream["channels"])
    return info


def has_audio(source: Path) -> Optional[bool]:
    """Whether the source has a sound stream; None when it cannot be probed here."""
    try:
        return probe(source)["rate"] is not None
    except Exception:
        return None          # unreadable here: no grounds to call the output short


def check_output(path: Path, height: int, rate: int, source: Path,
                 video: bool = True) -> Optional[str]:
    """What is wrong with a transcoded file, or None: it must decode, its short side
    must be ``height``, and its audio (if the source has any) ``rate`` Hz mono.
    ``video=False`` (the sound only): no video stream, and the sound must be there."""
    try:
        info = probe(path)
    except Exception as error:
        return f"the output does not decode: {str(error)[:200]}"
    if not video:
        if info["width"] is not None:
            return "the output kept a video stream"
        if info["rate"] is None:
            return "the output has no sound"
        if info["rate"] != rate or info["channels"] != 1:
            return (f"the output's audio is {info['rate']} Hz x {info['channels']}, "
                    f"not {rate} Hz mono")
        return None
    if info["width"] is None:
        return "the output has no video"
    short = min(info["width"], info["height"])
    if short != height:
        return f"the output's short side is {short}, not {height}"
    if info["rate"] is None:
        if has_audio(source):
            return "the output lost the audio"
    elif info["rate"] != rate or info["channels"] != 1:
        return (f"the output's audio is {info['rate']} Hz x {info['channels']}, "
                f"not {rate} Hz mono")
    return None


# ---------------------------------------------------------------- transcoding
def transcode(source: Path, destination: Path, height: int, crf: int, rate: int,
              video: bool = True) -> dict:
    """One file, on this machine. Returns what happened, rather than raising, so one
    bad file in two hundred thousand does not end the run. ``video=False``: the sound
    only (``-vn``) — no frame is decoded or encoded."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        return {"path": str(source), "skipped": True, "bytes": destination.stat().st_size}
    if not video and has_audio(source) is False:
        return {"path": str(source), "error": "no sound to keep (made without sight, "
                                              "only the sound is read)"}

    partial = partial_for(destination)
    picture = ([
        # Scale the SHORT side, whichever it is, and keep the aspect. -2 keeps the
        # other side even, which H.264 requires.
        "-vf", f"scale='if(gt(iw,ih),-2,{height})':'if(gt(iw,ih),{height},-2)'",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
        "-pix_fmt", "yuv420p",
    ] if video else ["-vn"])
    command = [
        "ffmpeg", "-nostdin", "-loglevel", "error", "-y",
        "-i", str(source),
        *picture,
        "-c:a", "aac", "-b:a", "64k", "-ac", "1", "-ar", str(rate),
        "-movflags", "+faststart",
        str(partial),
    ]
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=7200)
    except subprocess.TimeoutExpired:
        partial.unlink(missing_ok=True)
        return {"path": str(source), "error": "timed out after 2 h"}
    if done.returncode != 0 or not partial.exists():
        partial.unlink(missing_ok=True)
        return {"path": str(source), "error": (done.stderr or "ffmpeg failed").strip()[:200]}
    problem = check_output(partial, height, rate, source, video=video)
    if problem:
        partial.unlink(missing_ok=True)
        return {"path": str(source), "error": problem}

    partial.replace(destination)
    copy_sidecar(source, destination)
    return {"path": str(source), "bytes": destination.stat().st_size}


def land(result, source: Path, destination: Path, height: int, rate: int) -> dict:
    """A device's transcode of ``source``, written to ``destination`` the same way a
    local one is: under a temporary name, checked, then moved into place."""
    body = result.body
    if hashlib.sha256(body).hexdigest() != result.sha256:
        return {"path": str(source), "error": f"{result.device}: the result does not "
                                              f"match its sha256"}
    meta = result.meta or {}
    if meta.get("height") != height or meta.get("rate") != rate:
        return {"path": str(source), "error": f"{result.device}: transcoded to "
                f"{meta.get('height')}p / {meta.get('rate')} Hz, not {height}p / {rate} Hz"}
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = partial_for(destination)
    with open(partial, "wb") as handle:
        handle.write(body)
        handle.flush()
        os.fsync(handle.fileno())
    problem = check_output(partial, height, rate, source)
    if problem:
        partial.unlink(missing_ok=True)
        return {"path": str(source), "error": f"{result.device}: {problem}"}
    partial.replace(destination)
    copy_sidecar(source, destination)
    return {"path": str(source), "bytes": len(body)}


def _amount(size: float) -> str:
    for unit, scale in (("TB", 1e12), ("GB", 1e9), ("MB", 1e6)):
        if size >= scale:
            return f"{size / scale:,.2f} {unit}"
    return f"{size:,.0f} bytes"


def _duration(seconds: float) -> str:
    if seconds >= 2 * 86400:
        return f"{seconds / 86400:,.1f} days"
    if seconds >= 3600:
        return f"{seconds / 3600:,.1f} h"
    if seconds >= 60:
        return f"{seconds / 60:,.0f} min"
    return f"{seconds:,.1f} s"


def shipping_warning(source_bytes: int) -> str:
    """What moving the footage costs, from the design doc's numbers and this corpus."""
    lines = ["!! Shipping bytes: every source byte crosses the network to the device that "
             "transcodes it,",
             "   so the network, not the cores, bounds this run. Moving the 1080p archive "
             f"({ARCHIVE_BYTES / 1e12:.0f} TB) once takes",
             "   " + ", ".join(f"{ARCHIVE_BYTES / speed / 86400:.1f} days over {name}"
                               for name, speed in LINKS) + "."]
    if source_bytes:
        lines.append(f"   This corpus, {_amount(source_bytes)}: " + ", ".join(
            f"{_duration(source_bytes / speed)} over {name}" for name, speed in LINKS) + ".")
    lines.append("   With the archive on shared storage every worker mounts, use "
                 "--shared-root instead.")
    return "\n".join(lines)


# ------------------------------------------------------------------- progress
class Progress:
    """Files done and left, and throughput per device (``local`` is this machine)."""

    def __init__(self, total: int, every: float = 15.0):
        self.total = total
        self.every = every
        self.started = time.time()
        self.last = self.started
        self.done = self.failed = 0
        self.written = 0
        self.devices: Dict[str, Dict[str, float]] = {}
        self.errors: List[dict] = []

    def add(self, result: dict, device: str, source_bytes: int) -> None:
        """Count one finished file, done by ``device`` from ``source_bytes`` read; a failure is kept for
        the report."""
        self.done += 1
        if result.get("error"):
            self.failed += 1
            self.errors.append(result)
            return
        self.written += result.get("bytes", 0)
        row = self.devices.setdefault(device, {"files": 0, "in": 0, "out": 0})
        row["files"] += 1
        row["in"] += source_bytes
        row["out"] += result.get("bytes", 0)

    def due(self) -> bool:
        """Whether a progress line is due (every ``every`` seconds, and at the last file)."""
        now = time.time()
        if now - self.last >= self.every or self.done == self.total:
            self.last = now
            return True
        return False

    def line(self) -> str:
        """One progress line: done and left, failures, files a minute, hours left, and each device's
        pace."""
        elapsed = max(time.time() - self.started, 1e-6)
        rate = self.done / elapsed
        left = self.total - self.done
        eta = left / rate / 3600 if rate else float("inf")
        per = " · ".join(
            f"{name} {row['files']:,} ({row['files'] / elapsed * 60:.1f}/min, "
            f"{row['in'] / elapsed / 1e6:.1f} MB/s)"
            for name, row in sorted(self.devices.items()))
        return (f"  {self.done:,}/{self.total:,} done · {left:,} left"
                + (f" · {self.failed:,} failed" if self.failed else "")
                + f" · {rate * 60:.1f} files/min, {eta:,.1f} h left"
                + (f" · {per}" if per else ""))

    def table(self) -> str:
        """Each device's files, bytes in and out, and pace, as a table."""
        elapsed = max(time.time() - self.started, 1e-6)
        rows = [f"  {'device':<16} {'files':>7} {'in GB':>9} {'out GB':>8} "
                f"{'files/min':>9} {'MB/s in':>8}"]
        for name, row in sorted(self.devices.items()):
            rows.append(f"  {name:<16} {row['files']:>7,} {row['in'] / 1e9:>9.2f} "
                        f"{row['out'] / 1e9:>8.3f} {row['files'] / elapsed * 60:>9.1f} "
                        f"{row['in'] / elapsed / 1e6:>8.1f}")
        return "\n".join(rows)


def report_failures(errors: Sequence[dict]) -> None:
    """Print the files that failed (the first ten, and how many more); nothing when none did."""
    if not errors:
        return
    print(f"  {len(errors):,} failed (a re-run tries them again):")
    for bad in errors[:10]:
        print(f"    {bad['path']}: {bad['error']}")
    if len(errors) > 10:
        print(f"    ... and {len(errors) - 10:,} more")


# --------------------------------------------------------------------- running
def run_local(files: List[Path], args) -> List[dict]:
    """This machine alone, ``--workers`` files at a time."""
    started = time.time()
    done_count = written = 0
    errors = []
    skipped = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(transcode, f, target_for(f, args.corpus, args.out),
                        args.height, args.crf, args.rate, getattr(args, "video", True)): f
            for f in files
        }
        for future in as_completed(futures):
            result = future.result()
            done_count += 1
            if result.get("error"):
                errors.append(result)
            else:
                skipped += bool(result.get("skipped"))
                written += result.get("bytes", 0)
            if done_count % 25 == 0 or done_count == len(files):
                elapsed = max(time.time() - started, 1e-6)
                rate = done_count / elapsed
                left = (len(files) - done_count) / rate if rate else 0
                sys.stdout.write(
                    f"\r  {done_count:,}/{len(files):,}  {written/1e9:,.1f} GB written"
                    f"  ({rate*60:.0f} files/min, {left/3600:,.1f} h left)   "
                )
                sys.stdout.flush()
    sys.stdout.write("\n")
    return [{"written": written, "skipped": skipped}] + errors


def relative_to_share(source: Path, shared_root: Path) -> str:
    """``source`` as a path inside the shared folder, the way a worker names it."""
    try:
        return source.absolute().relative_to(shared_root.absolute()).as_posix()
    except ValueError:
        return source.resolve().relative_to(shared_root.resolve()).as_posix()


def run_distributed(files: List[Path], args, coordinator) -> List[dict]:
    """This machine's ``--workers`` and the enrolled devices together."""
    from brain.distributed.fanout import Fanout, wait_for_devices

    todo, skipped, kept = [], 0, 0
    for f in files:
        destination = target_for(f, args.corpus, args.out)
        if destination.exists() and destination.stat().st_size > 0:
            skipped += 1
            kept += destination.stat().st_size
        else:
            todo.append(f)
    print(f"  {skipped:,} already done and left alone · {len(todo):,} to transcode")
    if not todo:
        return [{"written": kept, "skipped": skipped}]

    shared = args.shared_root
    settings = {"height": args.height, "crf": args.crf, "rate": args.rate}
    probe_params = {**settings, "path": "probe"} if shared else dict(settings)
    wait_for_devices(coordinator, "transcode", args.wait_for_devices, probe_params)
    ship_limit = coordinator.max_body
    if not shared:
        large = [f for f in todo if f.stat().st_size > ship_limit]
        if large:
            print(f"  {len(large):,} file(s) over the {ship_limit / 2**20:,.0f} MiB a task "
                  f"may carry are done on this machine"
                  + ("" if args.workers else " — and there are no --workers here, so "
                     "they will fail; use --shared-root or --workers"))

    def remote(source: Path):
        if shared:
            return {**settings, "path": relative_to_share(source, shared)}, b"", None
        if source.stat().st_size > ship_limit:
            return None
        return dict(settings), source.read_bytes(), None

    def local(source: Path) -> dict:
        return transcode(source, target_for(source, args.corpus, args.out),
                         args.height, args.crf, args.rate)

    fan = Fanout(coordinator, "transcode", local=local if args.workers else None,
                 local_workers=args.workers, remote=remote, probe=(probe_params, None),
                 size=None if shared else (lambda f: f.stat().st_size),
                 max_inflight_bytes=None if shared else MAX_INFLIGHT_BYTES,
                 lookahead=len(todo) + 1, on_wait=lambda text: print(f"  ({text})"))
    progress = Progress(len(todo), every=args.report_every)
    for outcome in fan.run(todo):
        source = outcome.item
        try:
            size = source.stat().st_size
        except OSError:
            size = 0
        if outcome.error is not None:
            detail = "; ".join(f"{device}: {error}" for device, error in
                               outcome.remote_errors[-3:]) or str(outcome.error)
            result = {"path": str(source), "error": detail[:500]}
        elif outcome.remote:
            result = land(outcome.value, source, target_for(source, args.corpus, args.out),
                          args.height, args.rate)
        else:
            result = outcome.value
        progress.add(result, outcome.device, size)
        if progress.due():
            print(progress.line(), flush=True)
    print("\n" + progress.table())
    return [{"written": progress.written + kept, "skipped": skipped}] + progress.errors


def build_parser() -> argparse.ArgumentParser:
    """The command line's options."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--height", type=int, default=None,
                        help="short side in pixels (default: from --resolution)")
    parser.add_argument("--resolution", type=int, default=112, choices=sorted(RESOLUTIONS),
                        help="what the senses read: 112 (grown vision), 448 (DINOv2, the "
                             "borrowed senses' presets) or 224 (DINOv2 set to 224 px); sets "
                             "the short side to 128, 512 or 256")
    parser.add_argument("--crf", type=int, default=28, help="H.264 quality, lower is better")
    parser.add_argument("--rate", type=int, default=16_000, help="audio sample rate")
    parser.add_argument("--workers", type=int, default=8,
                        help="files transcoded at once on this machine (0 with "
                             "--distributed: only on the devices)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--modalities", default="text,hearing,vision",
                        metavar="text[,hearing[,vision]]",
                        help="what the brain is made to take in: without vision only the "
                             "sound is kept (no video is transcoded); with text alone "
                             "there is nothing to transcode")
    parser.add_argument("--distributed", action="store_true",
                        help="also transcode on the owner's enrolled devices")
    parser.add_argument("--shared-root", type=Path, default=None,
                        help="with --distributed: the folder every worker mounts as its "
                             "--shared, as this machine sees it; workers read the files "
                             "there instead of being sent them")
    parser.add_argument("--devices", type=Path, default=None,
                        help="device registry (default ~/.brain/devices.json)")
    parser.add_argument("--port", type=int, default=None,
                        help="coordinator port (default $BRAIN_COORDINATOR_PORT or 47475)")
    parser.add_argument("--wait-for-devices", type=float, default=15.0, metavar="SECONDS",
                        help="how long to wait for enrolled workers to connect before "
                             "starting (more may join later)")
    parser.add_argument("--report-every", type=float, default=15.0, metavar="SECONDS",
                        help="progress line interval with --distributed")
    return parser


def main(argv: Optional[Sequence[str]] = None, *, coordinator=None) -> int:
    """The command line (the module docstring): check the options and ffmpeg, then transcode every file
    here (``run_local``) or here and on the enrolled devices (``run_distributed``), and report. Returns
    1 when any file failed. ``coordinator``: a running one to use (the tests'); else ``--distributed``
    starts the owner's."""
    args = build_parser().parse_args(argv)
    from brain.config import parse_modalities

    try:
        made = parse_modalities(args.modalities)
    except ValueError as error:
        raise SystemExit(f"--modalities: {error}") from None
    if "vision" not in made and "hearing" not in made:
        raise SystemExit("Made with text alone, the brain reads no footage: there is "
                         "nothing to transcode.")
    args.video = "vision" in made
    if not args.video and args.distributed:
        raise SystemExit("--modalities without vision keeps only the sound: no video is "
                         "encoded, and the work is reading the archive, not computing on "
                         "it. Run it on the machine that holds the archive, without "
                         "--distributed.")

    if args.height is None:
        args.height = RESOLUTIONS[args.resolution]
    if args.height < args.resolution:
        raise SystemExit(
            f"--height {args.height} is below the {args.resolution} the loader crops to.")
    if not ffmpeg_available():
        raise SystemExit("ffmpeg is not on PATH; install it (apt install ffmpeg).")
    if args.height < 112:
        raise SystemExit(
            f"--height {args.height} is below the 112 the loader crops to. The model "
            f"would be interpolating up from less than it asks for."
        )
    if args.out.resolve() == args.corpus.resolve():
        raise SystemExit("--out must differ from the source; this does not edit in place.")
    if args.shared_root is not None and not args.distributed:
        raise SystemExit("--shared-root is for --distributed.")
    if args.workers < 0 or (args.workers == 0 and not args.distributed):
        raise SystemExit("--workers must be at least 1 (0 only with --distributed).")
    if args.shared_root is not None:
        if not args.shared_root.is_dir():
            raise SystemExit(f"--shared-root {args.shared_root} is not a folder.")
        if not args.corpus.resolve().is_relative_to(args.shared_root.resolve()):
            raise SystemExit(f"{args.corpus} is not inside --shared-root "
                             f"{args.shared_root}; workers could not find the files.")

    files = walk(args.corpus)
    if not files:
        raise SystemExit(f"No media under {args.corpus}")

    source_bytes = sum(f.stat().st_size for f in files if f.exists())
    if not args.video:
        print(f"{len(files):,} files · {source_bytes/1e12:.2f} TB · -> {args.out}, the sound "
              f"only (made without sight: no video is transcoded)")
        print(f"  an hour of the life's sound is ~{AUDIO_BYTES_PER_HOUR / 1e6:.0f} MB; the "
              f"{LIFE_HOURS:,}-hour life would be ~{AUDIO_BYTES_PER_HOUR * LIFE_HOURS / 1e12:.1f} TB")
    else:
        print(f"{len(files):,} files · {source_bytes/1e12:.2f} TB · -> {args.out} at {args.height}p")
        print(f"  at {args.height}p an hour of the life is ~{archive_estimate(args.height, 1) / 1e6:.0f} MB; "
              f"the {LIFE_HOURS:,}-hour life would be ~{archive_estimate(args.height) / 1e12:.0f} TB "
              f"(~{archive_estimate(128) / 1e12:.0f} TB at 128p)")
    if args.distributed:
        if args.shared_root is not None:
            print(f"  distributed: workers read from the shared folder {args.shared_root} "
                  f"(their --shared), and this machine runs {args.workers} at once")
        else:
            print(shipping_warning(source_bytes))
    if args.dry_run:
        for f in files[:5]:
            line = f"  {f}  ->  {target_for(f, args.corpus, args.out)}"
            if args.shared_root is not None:
                line += f"   (task path {relative_to_share(f, args.shared_root)})"
            print(line)
        print(f"  ... {len(files)-5:,} more" if len(files) > 5 else "")
        return 0

    started = time.time()
    if args.distributed:
        own = coordinator is None
        if own:
            from brain.distributed.fanout import owner_coordinator

            coordinator = owner_coordinator(args.devices, args.port)
        try:
            summary, *errors = run_distributed(files, args, coordinator)
        finally:
            if own:
                coordinator.stop()
    else:
        summary, *errors = run_local(files, args)

    written, skipped = summary["written"], summary["skipped"]
    print(f"\n{written/1e12:.3f} TB written from {source_bytes/1e12:.2f} TB"
          + (f" — {source_bytes/max(written,1):.0f}x smaller" if written else "")
          + f" in {(time.time() - started) / 3600:,.2f} h")
    if skipped:
        print(f"  {skipped:,} already present and left alone (safe to re-run)")
    report_failures(errors)
    print(f"\nNext:  python scripts/index_corpus.py {args.out} --write-config checkpoints/brain.pt")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
