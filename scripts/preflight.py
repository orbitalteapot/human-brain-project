"""Check the machine is ready before committing to a run measured in weeks.

Every failure here is one that would otherwise surface hours in, or — worse — not
surface at all: a driver mismatch that silently sends everything to the CPU, an NVDEC
path that decodes nothing, a disk that fills on day nine, a video folder nobody filled.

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

OK, WARN, FAIL = "OK  ", "WARN", "FAIL"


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

    properties = torch.cuda.get_device_properties(0)
    memory = properties.total_memory / 2**30
    report.add(OK, "GPU", f"{properties.name}, {memory:.1f} GiB, sm_{properties.major}{properties.minor}")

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
    suggested = "32gb" if memory >= 30 else "24gb" if memory >= 22 else "16gb" if memory >= 14 else None
    if suggested is None:
        report.add(FAIL, "VRAM", f"{memory:.0f} GiB is below the 16 GiB floor",
                   "Train on a larger card, or use --preset cpu to check the plumbing only.")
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


def check_corpora(report: Report, corpora: Path) -> None:
    if not corpora.exists():
        report.add(WARN, "corpora", f"{corpora} missing — the pipeline will fetch it",
                   "Roughly 80 GiB and a few hours on the first run.")
        return

    for name, needed in (("text", True), ("speech", False), ("voice", False)):
        folder = corpora / name
        present = folder.is_dir() and any(folder.iterdir())
        if present:
            report.add(OK, f"corpus: {name}", str(folder))
        elif needed:
            report.add(WARN, f"corpus: {name}", "missing — reading is on the critical path",
                       "The pipeline fetches it; or run scripts/fetch_corpora.py --text")
        else:
            report.add(OK, f"corpus: {name}", "absent (only needed for its own ear/voice)")

    video = corpora / "video"
    files = list(video.rglob("*.mp4")) + list(video.rglob("*.mkv")) if video.is_dir() else []
    if files:
        transcripts = sum(1 for f in files if f.with_suffix(".transcript.jsonl").exists())
        report.add(OK, "corpus: video", f"{len(files)} files, {transcripts} transcribed")
        if transcripts < len(files):
            report.add(WARN, "transcripts", f"{len(files) - transcripts} without one",
                       f"python transcribe.py {video} — needed for word-to-object grounding.")
    else:
        report.add(
            WARN, "corpus: video", "empty — this is the one corpus you supply",
            f"Put 50-200 hours of footage in {video}, then run transcribe.py over it. "
            "Without it, vision and grounding are skipped.",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Check the machine before a long run.")
    parser.add_argument("--corpora", type=Path, default=Path("corpora"))
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    parser.add_argument("--preset", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--gpu-decode", action="store_true")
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
    check_corpora(report, args.corpora)
    report.show()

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
