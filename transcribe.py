"""Generate ASR transcript sidecars for the video-training pipeline.

Writes ``<name>.transcript.jsonl`` next to each video — one JSON object per segment,
``{"start": seconds, "end": seconds, "text": "..."}`` — exactly the format the loader
in ``brain/data/media.py`` expects. Language-production training only activates on
windows that have transcript text, so run this before expecting the being to talk.

    python transcribe.py video/                 # transcribe every video in the folder
    python transcribe.py video/clip.mp4 --model small --language en

Backends (auto-detected): faster-whisper (preferred) or openai-whisper.
Install one:  pip install faster-whisper   ·   pip install openai-whisper
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Iterator, List, Tuple


def _bootstrap_cuda12_libpath() -> None:
    """Put pip-installed CUDA-12 cuBLAS/cuDNN on the loader path for GPU transcription.

    faster-whisper's CTranslate2 backend links CUDA 12 (libcublas.so.12, cuDNN 9). A
    CUDA-13 torch does not ship those sonames, so we locate the ``nvidia-*-cu12`` wheels
    and re-exec once with ``LD_LIBRARY_PATH`` set. No-op if the wheels aren't installed
    (transcription then falls back to CPU).
    """
    try:
        import importlib.util

        lib_dirs = []
        for pkg in ("nvidia.cublas", "nvidia.cudnn"):
            spec = importlib.util.find_spec(pkg)
            if spec and spec.submodule_search_locations:
                lib = os.path.join(next(iter(spec.submodule_search_locations)), "lib")
                if os.path.isdir(lib):
                    lib_dirs.append(lib)
    except Exception:
        return
    if not lib_dirs:
        return
    existing = os.environ.get("LD_LIBRARY_PATH", "").split(":")
    if all(directory in existing for directory in lib_dirs):
        return
    os.environ["LD_LIBRARY_PATH"] = ":".join(lib_dirs + [p for p in existing if p])
    os.execv(sys.executable, [sys.executable, *sys.argv])


_bootstrap_cuda12_libpath()

# Matches MediaWindowDataset.SUPPORTED in brain/data/media.py.
SUPPORTED = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v"}


def find_media(root: Path) -> List[Path]:
    """The videos to transcribe: ``root`` itself when it is one, else every video under it
    (``SUPPORTED``), sorted."""
    if root.is_file():
        return [root] if root.suffix.lower() in SUPPORTED else []
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in SUPPORTED)


def _pick_backend(requested: str) -> str:
    """The Whisper backend: the one asked for, else faster-whisper where it is installed,
    else openai-whisper; it stops, saying how to install one, when neither is."""
    def available(name: str) -> bool:
        import importlib.util

        return importlib.util.find_spec(name) is not None

    if requested == "faster":
        return "faster"
    if requested == "openai":
        return "openai"
    if available("faster_whisper"):
        return "faster"
    if available("whisper"):
        return "openai"
    raise SystemExit(
        "No Whisper backend found. Install one:\n"
        "  pip install faster-whisper      (recommended)\n"
        "  pip install openai-whisper"
    )


def _segments_faster(model, path: Path, language) -> Iterator[Tuple[float, float, str]]:
    segments, _info = model.transcribe(str(path), language=language, vad_filter=True)
    for segment in segments:
        yield float(segment.start), float(segment.end), segment.text.strip()


def _segments_openai(model, path: Path, language) -> Iterator[Tuple[float, float, str]]:
    result = model.transcribe(str(path), language=language)
    for segment in result["segments"]:
        yield float(segment["start"]), float(segment["end"]), segment["text"].strip()


def transcribe_file(model, backend: str, path: Path, language) -> int:
    """Transcribes one video into its sidecar (``<name>.transcript.jsonl``, written over any
    there), a line for each segment with words in it; returns how many. A silent video keeps its empty
    sidecar, so it is not transcribed again. The sidecar is written beside its place and put
    there only once the whole video is transcribed: a run stopped mid-video (Ctrl-C, a crash)
    leaves no sidecar, so the next run does that video again, rather than a part of its words
    that every later run skips as done."""
    sidecar = path.with_suffix(".transcript.jsonl")
    partial = sidecar.with_name(sidecar.name + ".partial")
    emitter = _segments_faster if backend == "faster" else _segments_openai
    written = 0
    try:
        with partial.open("w", encoding="utf-8") as handle:
            for start, end, text in emitter(model, path, language):
                if not text:
                    continue
                handle.write(
                    json.dumps(
                        {"start": round(start, 3), "end": round(end, 3), "text": text},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                written += 1
    except BaseException:
        partial.unlink(missing_ok=True)       # stopped mid-video: nothing kept of it
        raise
    os.replace(partial, sidecar)
    if written == 0:
        # Keep an empty sidecar so we don't retranscribe a genuinely silent file.
        print(f"  (no speech detected in {path.name})")
    return written


def load_model(backend: str, model_size: str, device: str, compute_type: str):
    """The Whisper model of ``model_size`` for ``backend`` (``compute_type`` is faster-whisper's;
    openai-whisper chooses its own device when ``device`` is auto)."""
    if backend == "faster":
        from faster_whisper import WhisperModel

        return WhisperModel(model_size, device=device, compute_type=compute_type)
    import whisper

    return whisper.load_model(model_size, device=None if device == "auto" else device)


def main() -> None:
    """Transcribes every video under the folder (or the one file) that has no sidecar yet (every
    one with --overwrite). Where the GPU fails mid-way (often a CUDA library mismatch), it moves to the
    CPU and does that file again there."""
    parser = argparse.ArgumentParser(description="Generate Whisper transcript sidecars.")
    parser.add_argument("media_root", type=Path, help="Video file or folder")
    parser.add_argument("--model", default="small", help="Whisper model size (tiny/base/small/medium/large-v3)")
    parser.add_argument("--backend", choices=["auto", "faster", "openai"], default="auto")
    parser.add_argument("--language", default=None, help="Force a language (e.g. en); default auto-detect")
    parser.add_argument("--device", default="auto", help="auto/cuda/cpu")
    parser.add_argument("--compute-type", default=None, help="faster-whisper compute type (float16/int8/...)")
    parser.add_argument("--overwrite", action="store_true", help="Retranscribe files that already have a sidecar")
    args = parser.parse_args()

    files = find_media(args.media_root)
    if not files:
        raise SystemExit(f"No supported video files under {args.media_root}")

    backend = _pick_backend(args.backend)

    if args.device == "auto":
        try:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"
    else:
        device = args.device
    compute_type = args.compute_type or ("float16" if device == "cuda" else "int8")

    print(f"Backend: {backend} · model: {args.model} · device: {device}")
    model = load_model(backend, args.model, device, compute_type)

    total = 0
    for path in files:
        sidecar = path.with_suffix(".transcript.jsonl")
        if sidecar.exists() and not args.overwrite:
            print(f"skip (exists): {path.name}")
            continue
        print(f"transcribing: {path.name}")
        try:
            total += transcribe_file(model, backend, path, args.language)
        except RuntimeError as exc:
            # Common on CUDA-version mismatches (e.g. CTranslate2 wants libcublas.12).
            if device == "cuda":
                print(f"  GPU failed ({str(exc)[:70]}…); falling back to CPU.")
                device, compute_type = "cpu", "int8"
                model = load_model(backend, args.model, device, compute_type)
                total += transcribe_file(model, backend, path, args.language)
            else:
                raise
    print(f"Done. Wrote {total} transcript segments across {len(files)} file(s).")


if __name__ == "__main__":
    main()
