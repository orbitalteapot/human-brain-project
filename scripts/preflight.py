"""Check the machine is ready before committing to a run measured in weeks.

Every failure here is one that would otherwise surface hours in, or — worse — not
surface at all: a driver mismatch that silently sends everything to the CPU, an NVDEC
path that decodes nothing, a disk that fills on day nine, a video folder nobody filled.

The corpus section answers one question in particular: is there anything left for *you*
to do? Every corpus but video downloads itself, so the answer should be "only video".

    python scripts/preflight.py
    python scripts/preflight.py --corpora corpora --days 14
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

try:  # the fetcher is a script next door, and it owns the definition of "present"
    from fetch_corpora import SOURCES, status_of
except Exception as _error:  # noqa: BLE001 — preflight must still report everything else
    SOURCES, status_of, _FETCHER_ERROR = {}, None, _error
else:
    _FETCHER_ERROR = None

OK, WARN, FAIL = "OK  ", "WARN", "FAIL"

# Kept in step with brain/data/media.py, without importing torch to find it out.
VIDEO_SUFFIXES = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v"}


class Report:
    def __init__(self) -> None:
        self.rows = []
        self.failures = 0
        self.warnings = 0

    def add(self, status: str, item: str, detail: str = "", fix: str = "") -> None:
        self.rows.append((status, item, detail, fix))
        self.failures += status == FAIL
        self.warnings += status == WARN

    def show(self) -> None:
        print(f"\n{'':<5} {'check':<22} detail")
        print("-" * 74)
        for status, item, detail, _ in self.rows:
            print(f"[{status}] {item:<22} {detail}")
        fixes = [(i, f) for s, i, _, f in self.rows if f and s != OK]
        if fixes:
            print("\nWhat to do:")
            for item, fix in fixes:
                print(f"  {item}: {fix}")


def check_gpu(report: Report, device: str) -> float:
    import torch

    if device == "cpu":
        report.add(WARN, "GPU", "--device cpu: fine for a smoke test, not for training")
        return 0.0

    if not torch.cuda.is_available():
        report.add(
            FAIL, "CUDA", "unavailable — training would be ~100x slower on the CPU",
            "If a GPU is installed, the loaded kernel module probably does not match the "
            "installed driver. Compare `cat /proc/driver/nvidia/version` with "
            "`modinfo nvidia | grep ^version`; a reboot usually fixes it.",
        )
        return 0.0

    from brain.hardware import eight_bit_available, probe as probe_machine

    machine = probe_machine()
    memory = machine.total_gb
    report.add(OK, "GPU", machine.describe())

    if machine.unified:
        report.add(
            OK, "unified memory",
            f"shared pool: {machine.reserve_gb:.0f} GiB reserved for the OS and loaders",
            "Bandwidth, not capacity, is the limit on these machines. Prefer a larger "
            "brain taking fewer, bigger steps, and keep gradient checkpointing on.",
        )
    if machine.bandwidth_gb_s and machine.bandwidth_gb_s < 400:
        report.add(
            WARN, "bandwidth", f"{machine.bandwidth_gb_s:.0f} GB/s is modest for training",
            "Every optimizer step streams the whole training state twice. Expect "
            "fewer steps per second than a discrete card of the same era, and spend "
            "the memory on model size and sequence length rather than on more steps.",
        )

    ok_8bit, backend = eight_bit_available()
    if ok_8bit:
        report.add(OK, "8-bit optimizer", f"{backend} — state at 7.4 bytes/param")
    else:
        report.add(
            WARN, "8-bit optimizer", "no backend loads; fp32 moments will be used",
            "That is 13.4 bytes/param instead of 7.4, and the presets are sized for "
            "the smaller figure. On aarch64 try `pip install torchao`; otherwise drop "
            "to the next preset down.",
        )

    if torch.cuda.is_bf16_supported():
        report.add(OK, "bf16", "supported — weights at 6 bytes/param instead of 10")
    else:
        report.add(
            WARN, "bf16", "unsupported; fp16 with a loss scaler will be used instead",
            "Nothing to do, but expect slightly higher memory use.",
        )
    return memory


def check_preset(report: Report, memory: float, preset: str | None) -> None:
    from brain.config import PRESETS

    if memory <= 0:
        return
    suggested = (
        "32gb" if memory >= 30 else "24gb" if memory >= 22 else
        "16gb" if memory >= 14 else "12gb" if memory >= 11 else
        "8gb" if memory >= 7.5 else "6gb" if memory >= 5.5 else None
    )
    if suggested is None:
        report.add(FAIL, "VRAM", f"{memory:.0f} GiB is below the 6 GiB floor",
                   "Train on a larger card, or use --preset cpu to check the plumbing only. "
                   "Inference needs far less than training — the brain runs in ~3 GB.")
        return

    if preset and preset != suggested:
        report.add(WARN, "preset", f"--preset {preset} on a {memory:.0f} GiB card",
                   f"{suggested} matches this card; {preset} may under-use or overflow it.")
    else:
        note = PRESETS[suggested]["note"]
        report.add(OK, "preset", f"{suggested} — {note}")
        if not preset:
            report.add(WARN, "preset", "not specified; defaults will be used",
                       f"Add --preset {suggested} to size the brain for this card.")


def check_disk(report: Report, corpora: Path, checkpoints: Path, smoke_test: bool = False) -> None:
    """Is there room for the corpora and the checkpoints?

    A ``--device cpu`` run is a plumbing check that fetches nothing and trains
    nothing, so holding it to the full-run budget turns a deliberate smoke test into
    a blocking failure on any machine without a spare 160 GiB. It still needs enough
    room to write a checkpoint, so the requirement is lowered rather than skipped.
    """
    budget = (("corpora disk", corpora, 2), ("checkpoint disk", checkpoints, 2)) if smoke_test \
        else (("corpora disk", corpora, 100), ("checkpoint disk", checkpoints, 60))
    for label, path, needed in budget:
        target = path if path.exists() else path.parent if path.parent.exists() else Path.cwd()
        free = shutil.disk_usage(target).free / 2**30
        if free < needed:
            report.add(FAIL, label, f"{free:.0f} GiB free, need ~{needed}",
                       f"Free space on {target}, or point --{label.split()[0]} elsewhere.")
        else:
            report.add(OK, label, f"{free:.0f} GiB free")


def check_decoding(report: Report, gpu_decode: bool) -> None:
    try:
        import av
    except ImportError:
        report.add(FAIL, "PyAV", "not installed — video cannot be decoded",
                   "pip install av")
        return
    report.add(OK, "PyAV", f"{av.__version__}")

    if not gpu_decode:
        report.add(OK, "video decode", "CPU (use --gpu-decode with few workers to offload)")
        return

    try:
        available = "cuda" in av.codec.hwaccel.hwdevices_available()
    except Exception:
        available = False
    if available:
        report.add(WARN, "NVDEC", "codecs present; verified only at first decode",
                   "If it decodes nothing the run falls back to CPU and says so — "
                   "watch the first minute of the vision stage.")
    else:
        report.add(WARN, "NVDEC", "unavailable; CPU decoding will be used",
                   "Harmless. Raise --workers to keep the GPU fed.")


def check_corpora(report: Report, corpora: Path, modern_text: bool = False) -> None:
    """Present or not, and — the part worth knowing before a fortnight — automatic or not.

    Only one line here should ever ask anything of the owner. Everything the fetcher
    knows about arrives on its own, resumes when interrupted, and is verified before it
    counts as present; video is supplied by hand and is deliberately not fetchable.
    """
    if _FETCHER_ERROR is not None:
        report.add(WARN, "corpora", f"could not read the fetcher: {_FETCHER_ERROR}",
                   "Check scripts/fetch_corpora.py imports cleanly.")

    pending = 0.0
    for name in SOURCES:
        status = status_of(name, corpora)
        label = f"corpus: {name}"
        if status.optional and not modern_text and not status.present:
            report.add(OK, label, "not requested — add --modern-text for modern prose")
            continue

        if status.ready:
            report.add(OK, label, f"{status.summary} — {status.folder}")
        elif status.present:
            pending += status.size_gb
            report.add(WARN, label, status.summary,
                       "An earlier fetch was interrupted. The pipeline resumes it; "
                       f"or run scripts/fetch_corpora.py --{name.replace('_', '-')}")
        else:
            pending += status.size_gb
            report.add(OK, label, status.summary)

    if pending:
        report.add(OK, "auto-fetch", f"~{pending:.0f} GiB downloads by itself before training")

    video = corpora / "video"
    # The same set the loader and the pipeline use — a preflight that cannot see .mov
    # footage reports an empty folder to someone who has already filled it.
    files = sorted(p for p in video.rglob("*")
                   if p.suffix.lower() in VIDEO_SUFFIXES) if video.is_dir() else []
    if files:
        transcripts = sum(1 for f in files if f.with_suffix(".transcript.jsonl").exists())
        report.add(OK, "corpus: video", f"{len(files)} files, {transcripts} transcribed "
                                        "(yours — never fetched)")
        if transcripts < len(files):
            report.add(WARN, "transcripts", f"{len(files) - transcripts} without one",
                       f"python transcribe.py {video} — needed for word-to-object grounding.")
    else:
        report.add(
            WARN, "corpus: video", "empty — this is the one corpus you supply",
            f"Put 50-200 hours of footage in {video}, then run: python transcribe.py {video}. "
            "The pipeline stops at the corpora stage without it (--allow-no-video to "
            "run reading only).",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Check the machine before a long run.")
    parser.add_argument("--corpora", type=Path, default=Path("corpora"))
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    parser.add_argument("--preset", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--gpu-decode", action="store_true")
    parser.add_argument("--modern-text", action="store_true",
                        help="report on the optional modern text corpus too")
    parser.add_argument("--days", type=float, default=14.0)
    args = parser.parse_args()

    print("=" * 74)
    print("  Preflight")
    print("=" * 74)

    report = Report()
    memory = check_gpu(report, args.device)
    check_preset(report, memory, args.preset)
    check_disk(report, args.corpora, args.checkpoints, smoke_test=args.device == "cpu")
    check_decoding(report, args.gpu_decode)
    check_corpora(report, args.corpora, modern_text=args.modern_text)
    report.show()
    print("\nEvery corpus above is fetched automatically except video, which is yours.")

    print()
    if report.failures:
        print(f"{report.failures} blocking problem(s). Fix them before starting.")
        raise SystemExit(1)
    if report.warnings:
        print(f"Ready, with {report.warnings} warning(s) above.")
    else:
        print("Ready.")
    print(f"\n  python run_pipeline.py --days {args.days:g}"
          + (f" --preset {args.preset}" if args.preset else "")
          + (" --gpu-decode" if args.gpu_decode else ""))


if __name__ == "__main__":
    main()
