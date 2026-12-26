"""Measure the life you are about to train on, and calibrate the curriculum to it.

    python scripts/index_corpus.py corpora/video
    python scripts/index_corpus.py corpora/video --write-config checkpoints/brain.pt
    python scripts/index_corpus.py corpora/video --rebuild

Two jobs, and the second is the one that matters.

It caches the file list, so the trainers stop walking the corpus tree once per
DataLoader worker. On a few home videos that saves nothing; on a recording of a life it
is the difference between a trainer starting and a trainer appearing to hang.

And it measures the total duration, which is the number the developmental clock divides
by. ``lifetime_experience_hours`` turns hours consumed into a simulated age. Set it
lower than the corpus and the being races to adulthood in its first week, runs the whole
curriculum against the opening hours of infancy, and spends the rest of the run at full
gates with none of the arc behind it. Set it higher and it never leaves the crib.
Nobody can set it correctly by hand, because nobody knows the duration of their own
archive. So it is measured, and ``--write-config`` writes the measured figure where the
trainers read it.

Reading a few hundred thousand container headers off external storage takes hours. The
index is saved as it goes and resumes, so an interrupted run costs minutes, not the
afternoon.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from brain.config import Config, read_config_sidecar, write_config_sidecar  # noqa: E402
from brain.data.corpus_index import CorpusIndex, build, index_path, walk  # noqa: E402

WAKING_HOURS_PER_DAY = 16.0


def report(index: CorpusIndex, window_seconds: float, windows_per_step: int) -> None:
    """Print what the index measured: files, hours and terabytes, the years of waking life they are, and
    how many windows, optimizer steps and days of decoding one pass over them takes."""
    hours = index.hours
    print(f"\n{len(index.entries):,} files · {hours:,.0f} hours · {index.terabytes:.2f} TB")
    if index.incomplete:
        print(
            f"  {index.incomplete:,} files had no readable duration and count as zero "
            f"hours. They will still be trained on; only the clock misses them."
        )
    if hours <= 0:
        print("  No duration could be read at all — is PyAV installed?")
        return

    years = hours / (365.25 * WAKING_HOURS_PER_DAY)
    print(f"  {years:.2f} years of waking life at {WAKING_HOURS_PER_DAY:.0f} h/day")

    windows = hours * 3600.0 / window_seconds
    steps = windows / max(windows_per_step, 1)
    print(f"\n  {windows/1e6:,.1f}M windows of {window_seconds:g} s")
    print(f"  {steps/1e6:,.2f}M optimizer steps for one pass at {windows_per_step} windows/step")
    for rate in (0.5, 1.0, 2.0):
        print(f"    at {rate:3.1f} steps/s: {steps/rate/86400:,.0f} days per pass")

    # The repo's own measured figure for 1080p CPU decode.
    print(f"\n  decode, 3.6 windows/s per CPU worker at 1080p:")
    for workers in (8, 20):
        print(f"    {workers:2d} workers: {windows/(workers*3.6)/86400:,.0f} days per pass")
    print(
        "    Decode is the bottleneck, not the GPU. Transcode the archive once to just\n"
        "    above the model's input size — it crops to 112x112 — and this collapses."
    )


def main() -> None:
    """The command line (the module docstring): build (or resume) the index, report it, and with
    ``--write-config`` write the measured lifespan into the checkpoint's config sidecar (refused when it
    is under an hour)."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("corpus", type=Path, help="folder of footage (corpora/video)")
    parser.add_argument("--rebuild", action="store_true", help="ignore any cached index")
    parser.add_argument(
        "--write-config", type=Path, default=None,
        help="checkpoint whose config sidecar should carry the measured lifespan",
    )
    parser.add_argument("--years", type=float, default=30.0,
                        help="span the curriculum maps the corpus onto")
    parser.add_argument("--window-seconds", type=float, default=None)
    parser.add_argument("--windows-per-step", type=int, default=160,
                        help="batch x sequence_length of the run you plan (spark: 160)")
    args = parser.parse_args()

    if not args.corpus.exists():
        raise SystemExit(f"No such folder: {args.corpus}")

    existing = None
    path = index_path(args.corpus)
    if path.exists() and not args.rebuild:
        try:
            existing = CorpusIndex.load(path)
            print(f"Resuming from {path} ({len(existing.entries):,} files already read)")
        except (ValueError, OSError):
            existing = None

    total = len(walk(args.corpus))
    print(f"Indexing {args.corpus} — {total:,} media files")
    started = time.time()

    def progress(state: dict) -> None:
        done, seen = state["done"], state["total"]
        elapsed = max(time.time() - started, 1e-6)
        rate = done / elapsed
        left = (seen - done) / rate if rate > 0 else 0
        sys.stdout.write(
            f"\r  {done:,}/{seen:,}  {state['hours']:,.0f} h so far"
            f"  ({rate:.0f} files/s, {left/60:,.0f} min left)   "
        )
        sys.stdout.flush()

    index = build(args.corpus, progress=progress if total > 200 else None, existing=existing)
    if total > 200:
        sys.stdout.write("\n")

    cfg = Config()
    if args.window_seconds is None:
        args.window_seconds = cfg.window_seconds
    report(index, args.window_seconds, args.windows_per_step)

    print(f"\nIndex cached at {path}")
    print(f"Set lifetime_experience_hours = {index.hours:,.0f} and years = {args.years:g}")

    if args.write_config is not None and index.hours < 1.0:
        # A zero or near-zero lifespan is the one value that must never reach the
        # config: the clock divides by it, so the being would be thirty years old on
        # its first step, run the entire curriculum in a few minutes, and spend the
        # rest of the run at full gates having experienced nothing.
        raise SystemExit(
            f"\nRefusing to write a lifespan of {index.hours:.3f} hours. Either the "
            f"corpus is nearly empty or no durations could be read (is PyAV "
            f"installed?). The clock divides by this number, so writing it would make "
            f"the being an adult on its first step."
        )

    if args.write_config is not None:
        target = args.write_config
        base = read_config_sidecar(target) or cfg
        updated = dataclasses.replace(
            base, lifetime_experience_hours=index.hours, years=args.years
        )
        write_config_sidecar(updated, target)
        print(f"Written into {target}.config.json — the trainers read it from there.")
    else:
        print(
            "Pass --write-config checkpoints/brain.pt to put that in the config sidecar,\n"
            "or give the trainer --set lifetime_experience_hours="
            f"{index.hours:.0f} --set years={args.years:g}"
        )


if __name__ == "__main__":
    sys.exit(main())
