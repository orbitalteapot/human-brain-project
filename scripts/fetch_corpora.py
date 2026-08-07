"""Assemble the childhood: fetch and lay out every corpus.

Each capability needs a different diet, and using the wrong one is the most expensive
mistake available here — a thousand hours of film will not teach speech, because the
speech in it is multi-speaker, buried under a score, and labelled by an ASR model that
was itself guessing.

    speech  LibriSpeech 960h        clean, accurately labelled — CTC converges on this
    voice   LJSpeech 24h            one speaker; an averaged voice resynthesizes as mud
    text    Project Gutenberg       volume of clean prose
    video   yours                   what film is genuinely good for: grounding words in things

    python scripts/fetch_corpora.py --all --root corpora
    python scripts/fetch_corpora.py --voice --text --root corpora
"""

from __future__ import annotations

import argparse
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

SOURCES = {
    "speech": {
        "url": "https://www.openslr.org/resources/12/train-clean-100.tar.gz",
        "folder": "speech",
        "note": "LibriSpeech train-clean-100 (100h). Add train-clean-360 and train-other-500 for the full 960h.",
        "size_gb": 6.3,
    },
    "voice": {
        "url": "https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2",
        "folder": "voice",
        "note": "LJSpeech 1.1 — 24h, one speaker, which is what a learnable voice needs.",
        "size_gb": 2.6,
    },
    "text": {
        "url": "https://www.gutenberg.org/cache/epub/feeds/txt-files.tar.zip",
        "folder": "text",
        "note": "Project Gutenberg plain-text mirror.",
        "size_gb": 12.0,
    },
}


def download(url: str, destination: Path) -> Path:
    """Fetch with a progress line, skipping anything already present."""
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / Path(url).name
    if archive.exists():
        print(f"  already downloaded: {archive.name}")
        return archive

    print(f"  downloading {url}")
    partial = archive.with_suffix(archive.suffix + ".part")

    # \r redraws in place on a terminal, but appends forever in a redirected log — the
    # first run of this left a 25 MB single-line file. Off the terminal, report decades.
    live = sys.stdout.isatty()
    milestone = [0]

    def progress(count: int, block: int, total: int) -> None:
        if total <= 0:
            return
        done = min(count * block / total, 1.0)
        if live:
            sys.stdout.write(f"\r  {done*100:5.1f}%  {count*block/2**30:.2f} GiB")
            sys.stdout.flush()
        elif done * 10 >= milestone[0] + 1:
            milestone[0] = int(done * 10)
            print(f"  {done*100:5.1f}%  {count*block/2**30:.2f} GiB", flush=True)

    urllib.request.urlretrieve(url, partial, reporthook=progress)
    if live:
        sys.stdout.write("\n")
    partial.replace(archive)
    return archive


def extract(archive: Path, destination: Path) -> None:
    print(f"  extracting {archive.name}")
    if archive.suffixes[-2:] in ([".tar", ".gz"], [".tar", ".bz2"]) or archive.suffix in {".tgz", ".tbz2", ".tar"}:
        with tarfile.open(archive) as handle:
            handle.extractall(destination, filter="data")
    elif archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as handle:
            handle.extractall(destination)
        # Gutenberg ships a .tar inside the .zip. Stopping after one unwrap leaves a
        # single 29 GB file where the reader is globbing for .txt, and a corpus of zero
        # files reads exactly like a corpus that loaded fine.
        for nested in sorted(destination.glob("*.tar")):
            extract(nested, destination)
            nested.unlink()
    else:
        print(f"  don't know how to extract {archive.name}; leaving it in place")


def fetch(name: str, root: Path, keep_archive: bool) -> None:
    source = SOURCES[name]
    destination = root / source["folder"]
    print(f"\n{name} — {source['note']}")
    print(f"  ~{source['size_gb']} GiB → {destination}")

    # A folder that merely exists proves nothing: an extraction killed halfway leaves
    # most of the files behind, and silently training on 92% of a corpus is worse than
    # failing loudly. Only the marker, written after extract() returns, means complete.
    marker = destination / ".complete"
    if marker.exists():
        print("  already present; skipping")
        return
    if destination.exists() and any(destination.iterdir()):
        print("  incomplete from an earlier run; re-extracting over it")

    archive = download(source["url"], root / "_archives")
    extract(archive, destination)
    marker.touch()
    if not keep_archive:
        archive.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch the training corpora.")
    parser.add_argument("--root", type=Path, default=Path("corpora"))
    parser.add_argument("--all", action="store_true")
    for name in SOURCES:
        parser.add_argument(f"--{name}", action="store_true", help=SOURCES[name]["note"])
    parser.add_argument("--keep-archives", action="store_true")
    args = parser.parse_args()

    wanted = [n for n in SOURCES if args.all or getattr(args, n)]
    if not wanted:
        parser.error("choose at least one corpus, or --all")

    total = sum(SOURCES[n]["size_gb"] for n in wanted)
    print(f"Fetching {', '.join(wanted)} into {args.root} (~{total:.1f} GiB)")

    args.root.mkdir(parents=True, exist_ok=True)
    for name in wanted:
        try:
            fetch(name, args.root, args.keep_archives)
        except Exception as error:
            # One corpus failing should not cost the others; the URLs do move.
            print(f"  failed: {error}\n  fetch it manually from {SOURCES[name]['url']}")

    (args.root / "video").mkdir(exist_ok=True)
    print(
        f"\nDone. Put your own video in {args.root / 'video'} and run transcribe.py "
        "over it — film is the grounding corpus, not the speech corpus."
    )
    print(f"\nThen:  python train.py {args.root} --viz")


if __name__ == "__main__":
    main()
