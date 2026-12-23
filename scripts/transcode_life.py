"""Shrink the archive to what the brain actually looks at.

    python scripts/transcode_life.py corpora/video --out corpora/video-small
    python scripts/transcode_life.py corpora/video --out corpora/video-small --workers 16
    python scripts/transcode_life.py corpora/video --out corpora/video-small --dry-run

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

This is lossy and it does not touch the originals. Keep them.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from brain.data.corpus_index import walk  # noqa: E402

TRANSCRIPT_SUFFIXES = (".transcript.jsonl", ".jsonl")


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def target_for(source: Path, root: Path, out: Path) -> Path:
    return (out / source.relative_to(root)).with_suffix(".mp4")


def transcode(source: Path, destination: Path, height: int, crf: int, rate: int) -> dict:
    """One file. Returns what happened, rather than raising, so one bad file in two
    hundred thousand does not end the run."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        return {"path": str(source), "skipped": True, "bytes": destination.stat().st_size}

    partial = destination.with_suffix(".part.mp4")
    command = [
        "ffmpeg", "-nostdin", "-loglevel", "error", "-y",
        "-i", str(source),
        # Scale the SHORT side, whichever it is, and keep the aspect. -2 keeps the
        # other side even, which H.264 requires.
        "-vf", f"scale='if(gt(iw,ih),-2,{height})':'if(gt(iw,ih),{height},-2)'",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
        "-pix_fmt", "yuv420p",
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

    partial.replace(destination)
    # The transcript belongs beside the footage it describes.
    for suffix in TRANSCRIPT_SUFFIXES:
        sidecar = source.with_suffix("").with_name(source.stem + suffix)
        if sidecar.exists():
            shutil.copy2(sidecar, destination.with_suffix("").with_name(destination.stem + suffix))
            break
    return {"path": str(source), "bytes": destination.stat().st_size}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--height", type=int, default=128,
                        help="short side in pixels (the loader crops to 112)")
    parser.add_argument("--crf", type=int, default=28, help="H.264 quality, lower is better")
    parser.add_argument("--rate", type=int, default=16_000, help="audio sample rate")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not ffmpeg_available():
        raise SystemExit("ffmpeg is not on PATH; install it (apt install ffmpeg).")
    if args.height < 112:
        raise SystemExit(
            f"--height {args.height} is below the 112 the loader crops to. The model "
            f"would be interpolating up from less than it asks for."
        )
    if args.out.resolve() == args.corpus.resolve():
        raise SystemExit("--out must differ from the source; this does not edit in place.")

    files = walk(args.corpus)
    if not files:
        raise SystemExit(f"No media under {args.corpus}")

    source_bytes = sum(f.stat().st_size for f in files if f.exists())
    print(f"{len(files):,} files · {source_bytes/1e12:.2f} TB · -> {args.out} at {args.height}p")
    if args.dry_run:
        for f in files[:5]:
            print(f"  {f}  ->  {target_for(f, args.corpus, args.out)}")
        print(f"  ... {len(files)-5:,} more" if len(files) > 5 else "")
        return

    started = time.time()
    done_count = written = failed = skipped = 0
    errors = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(transcode, f, target_for(f, args.corpus, args.out),
                        args.height, args.crf, args.rate): f
            for f in files
        }
        for future in as_completed(futures):
            result = future.result()
            done_count += 1
            if result.get("error"):
                failed += 1
                errors.append(result)
            elif result.get("skipped"):
                skipped += 1
                written += result.get("bytes", 0)
            else:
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

    print(f"\n{written/1e12:.3f} TB written from {source_bytes/1e12:.2f} TB"
          + (f" — {source_bytes/max(written,1):.0f}x smaller" if written else ""))
    if skipped:
        print(f"  {skipped:,} already present and left alone (safe to re-run)")
    if failed:
        print(f"  {failed:,} failed:")
        for bad in errors[:5]:
            print(f"    {bad['path']}: {bad['error']}")
        if failed > 5:
            print(f"    ... and {failed-5:,} more")
    print(f"\nNext:  python scripts/index_corpus.py {args.out} --write-config checkpoints/brain.pt")


if __name__ == "__main__":
    sys.exit(main())
