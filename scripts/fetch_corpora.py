"""Assemble the childhood: fetch and lay out every corpus, automatically.

Each capability needs a different diet, and using the wrong one is the most expensive
mistake available here — a thousand hours of film will not teach speech, because the
speech in it is multi-speaker, buried under a score, and labelled by an ASR model that
was itself guessing.

    speech  LibriSpeech 960h        clean, accurately labelled — CTC converges on this
    text    Project Gutenberg       volume of clean prose
    small   a few Gutenberg books   a few MB, for a small machine or a first day (--small-text)
    text+   FineWeb-Edu (optional)  modern, factual prose; Gutenberg stops at 1928
    video   yours                   what film is genuinely good for: grounding words in things

There is no single-speaker corpus here, because there is nothing to synthesize: the
being has no voice, and speech is fetched to be *heard* rather than imitated.

Everything except video is fetched by this script and by the pipeline that calls it.
Video is the one corpus you supply; nothing here will ever try to download it.

    python scripts/fetch_corpora.py --all --root corpora
    python scripts/fetch_corpora.py --small-text --root corpora      # a few MB: ./hbp fetch --books small
    python scripts/fetch_corpora.py --speech --text --root corpora
    python scripts/fetch_corpora.py --modern-text --modern-text-shards 4

Three things make it safe to start on a slow link and walk away:

**It resumes.** A download interrupted at 11 of 12 GiB continues from byte 11 GiB when
the server supports HTTP Range, and restarts cleanly when it does not.

**It retries.** Transient failures — timeouts, resets, 5xx, a truncated body — are
retried with exponential backoff. A 404 is not retried, because retrying cannot help.

**It verifies.** A corpus is complete only when it extracted to something of the right
order of magnitude. The ``.complete`` marker is written after that check and never
before, so a half-extracted tree is re-fetched rather than silently trained on.
"""

from __future__ import annotations

import argparse
import http.client
import importlib.util
import json
import os
import socket
import sys
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence
from urllib.parse import urlsplit

# An honest, identifiable agent. The default ``Python-urllib/3.x`` is refused outright
# by several corpus hosts (Project Gutenberg among them) because it is what abusive
# scrapers send; claiming to be a browser would be a lie and just as likely to be
# blocked. This says what it is and what it is for.
USER_AGENT = "human-brain-project/1.0 (corpus fetcher; one-off bulk download)"

MARKER = ".complete"
TIMEOUT = 60.0
CHUNK = 1 << 20
ATTEMPTS = 5
BASE_DELAY = 3.0

# Worth retrying: the server is busy, restarting, or briefly unreachable. Everything
# else (401, 403, 404, 410) means the URL is wrong or forbidden, and hammering it is
# both useless and rude.
RETRY_CODES = {408, 409, 423, 425, 429, 500, 502, 503, 504, 507, 509}

# ------------------------------------------------------------------------ sources
# Mirrors are tried in order when the primary fails. Project Gutenberg asks bulk
# downloaders to prefer a mirror, and OpenSLR publishes regional ones; the mirror
# paths mimic the primary layout but are unverified from here, so they are fallbacks
# rather than defaults — a wrong mirror costs one failed request, not the corpus.
GUTENBERG_TXT = "https://www.gutenberg.org/cache/epub/feeds/txt-files.tar.zip"
GUTENBERG_MIRRORS = (
    "https://gutenberg.pglaf.org/cache/epub/feeds/txt-files.tar.zip",
    "https://aleph.gutenberg.org/cache/epub/feeds/txt-files.tar.zip",
)
#: A few of its public-domain books, each one file from Project Gutenberg's own site (its number there and
#: the book): the small corpus (``--small-text``, ``./hbp fetch --books small``), a few MB in all, so that a
#: small machine's nights have ordinary text to read without the whole collection's ~15 GB.
GUTENBERG_BOOK = "https://www.gutenberg.org/cache/epub/{number}/pg{number}.txt"
SMALL_BOOKS = ((11, "Alice's Adventures in Wonderland"), (16, "Peter Pan"), (55, "The Wonderful Wizard of Oz"),
               (74, "The Adventures of Tom Sawyer"), (113, "The Secret Garden"), (236, "The Jungle Book"),
               (271, "Black Beauty"), (1342, "Pride and Prejudice"), (2591, "Grimms' Fairy Tales"))
LIBRISPEECH_100 = "https://www.openslr.org/resources/12/train-clean-100.tar.gz"
LIBRISPEECH_MIRRORS = (
    "https://us.openslr.org/resources/12/train-clean-100.tar.gz",
    "https://openslr.elda.org/resources/12/train-clean-100.tar.gz",
)

# FineWeb-Edu's sample-10BT: 13 parquet shards, ~28.5 GiB, ~10B GPT-2 tokens of
# educational web prose. Shipped as parquet, so unpacking it needs pyarrow; it is
# optional for exactly that reason, and its failure never stops a run.
FINEWEB_EDU_SHARD = (
    "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/main/"
    "sample/10BT/{shard:03d}_00000.parquet"
)
FINEWEB_EDU_SHARDS = 13
FINEWEB_EDU_SHARD_GB = 2.2
DEFAULT_MODERN_SHARDS = 2

SOURCES: Dict[str, dict] = {
    "text": {
        "url": GUTENBERG_TXT,
        "mirrors": GUTENBERG_MIRRORS,
        "folder": "text",
        "note": "Project Gutenberg, every plain-text book (~75k files). Public domain, so "
                "nothing later than about 1928: no code, no science, no modern fact.",
        "size_gb": 15.0,
        "suffixes": {".txt"},
        # Floors, not expectations: the real corpus is ~70k files and ~20 GiB. Anything
        # an order of magnitude below that is a broken extraction wearing a folder.
        "min_files": 1_000,
        "min_gb": 1.0,
        "optional": False,
    },
    "small_text": {
        "url": GUTENBERG_BOOK.format(number=SMALL_BOOKS[0][0]),
        "mirrors": (),
        # Inside the text corpus's folder, as FineWeb-Edu is: the nights read every .txt under corpora/text.
        "folder": "text/small",
        "note": f"{len(SMALL_BOOKS)} public-domain books from Project Gutenberg, one file each (~4 MB): enough "
                f"for a small machine's nights to have ordinary text to read.",
        "size_gb": 0.004,
        "suffixes": {".txt"},
        "min_files": len(SMALL_BOOKS),
        "min_gb": 1.0 / 1024,               # 1 MiB: the books are each a few hundred KB
        "optional": False,
        "in_all": False,                    # --all fetches the whole collection, which holds these
    },
    "speech": {
        "url": LIBRISPEECH_100,
        "mirrors": LIBRISPEECH_MIRRORS,
        "folder": "speech",
        "note": "LibriSpeech train-clean-100 (100h). Add train-clean-360 and train-other-500 for the full 960h.",
        "size_gb": 6.3,
        "suffixes": {".flac"},
        # Real: 28,539 flac files, ~6 GiB.
        "min_files": 1_000,
        "min_gb": 1.0,
        "optional": False,
    },
    "modern_text": {
        "url": FINEWEB_EDU_SHARD.format(shard=0),
        "mirrors": (),
        "folder": "text/fineweb-edu",
        "note": f"OPTIONAL: FineWeb-Edu sample-10BT, modern factual prose. "
                f"{FINEWEB_EDU_SHARDS} shards of ~{FINEWEB_EDU_SHARD_GB} GiB "
                f"(~28.5 GiB, ~10B tokens) — default {DEFAULT_MODERN_SHARDS}. Needs pyarrow.",
        "size_gb": FINEWEB_EDU_SHARD_GB * DEFAULT_MODERN_SHARDS,
        "suffixes": {".txt"},
        "min_files": 1,
        "min_gb": 0.1,  # per shard; scaled in floors()
        "optional": True,
        "per_shard": True,
        "needs": "pyarrow",
    },
}

# Video is deliberately absent and must stay absent. It is the one corpus the owner
# supplies, and a fetcher that guessed at it would train the being on strangers.
assert "video" not in SOURCES


# ------------------------------------------------------------------------- errors
class FetchError(RuntimeError):
    """Something went wrong that the caller should report rather than swallow."""


class TransientError(FetchError):
    """Worth another go: a timeout, a reset, a 503, a body that stopped early."""


class PermanentError(FetchError):
    """Retrying cannot help: the URL is wrong, gone, or forbidden."""


class MissingDependency(FetchError):
    """The bytes arrived but nothing here can unpack them."""


def classify(error: BaseException) -> FetchError:
    """Decide whether an exception is worth retrying. HTTPError first: it is a URLError,
    which is an OSError, so checking in the other order calls everything transient."""
    if isinstance(error, FetchError):
        return error
    if isinstance(error, urllib.error.HTTPError):
        kind = TransientError if error.code in RETRY_CODES else PermanentError
        return kind(f"HTTP {error.code} {error.reason}")
    if isinstance(error, (urllib.error.URLError, http.client.HTTPException,
                          socket.timeout, TimeoutError, ConnectionError, EOFError)):
        return TransientError(f"{type(error).__name__}: {error}")
    if isinstance(error, OSError):
        return TransientError(f"{type(error).__name__}: {error}")
    return PermanentError(f"{type(error).__name__}: {error}")


# --------------------------------------------------------------------- transport
def http_open(url: str, offset: int = 0, timeout: float = TIMEOUT):
    """Open ``url``, asking the server to continue from ``offset``.

    The single seam through which every byte arrives. Pass a stand-in for this and the
    whole fetcher runs against local files — which is how it is tested, since a test
    that needs 12 GiB off the internet is a test nobody runs.
    """
    headers = {"User-Agent": USER_AGENT, "Accept-Encoding": "identity"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    request = urllib.request.Request(url, headers=headers)
    return urllib.request.urlopen(request, timeout=timeout)


def filename_for(url: str) -> str:
    """The archive name, ignoring any query string — ``?download=true`` is not a suffix."""
    name = Path(urlsplit(url).path).name
    return name or "download"


def _header(response, key: str) -> Optional[str]:
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    getter = getattr(headers, "get", None)
    return getter(key) if getter else None


def _expected_total(response, resume_from: int) -> int:
    """Total size of the whole file, in bytes, or 0 when the server will not say."""
    content_range = _header(response, "Content-Range")
    if content_range and "/" in content_range:
        tail = content_range.rsplit("/", 1)[-1].strip()
        if tail.isdigit():
            return int(tail)
    length = _header(response, "Content-Length")
    try:
        return int(length) + resume_from
    except (TypeError, ValueError):
        return 0


class Progress:
    """A progress line that behaves on a terminal and in a redirected log.

    ``\\r`` redraws in place on a terminal but appends forever in a log file — the first
    run of this left a 25 MB single-line file. Off the terminal, report decades instead.
    """

    def __init__(self, label: str, callback: Optional[Callable[[int, int], None]] = None,
                 live: Optional[bool] = None):
        self.label = label
        self.callback = callback
        self.live = sys.stdout.isatty() if live is None else live
        self.milestone = 0
        self.drawn = False

    def __call__(self, done: int, total: int) -> None:
        if self.callback:
            self.callback(done, total)
        if total <= 0:
            return
        share = min(done / total, 1.0)
        if self.live:
            sys.stdout.write(f"\r  {share*100:5.1f}%  {done/2**30:.2f} GiB")
            sys.stdout.flush()
            self.drawn = True
        elif share * 10 >= self.milestone + 1:
            self.milestone = int(share * 10)
            print(f"  {share*100:5.1f}%  {done/2**30:.2f} GiB", flush=True)

    def finish(self) -> None:
        """End the line the progress was drawn on (on a terminal)."""
        if self.live and self.drawn:
            sys.stdout.write("\n")
            sys.stdout.flush()


def _stream(url: str, partial: Path, *, opener=None, chunk: int = CHUNK,
            progress: Optional[Callable[[int, int], None]] = None) -> None:
    """One attempt at pulling ``url`` into ``partial``, continuing where it left off."""
    # Resolved here rather than in the signature so that replacing ``http_open`` — in a
    # test, or to route through a proxy — actually takes effect.
    opener = opener or http_open
    resume_from = partial.stat().st_size if partial.exists() else 0
    try:
        response = opener(url, resume_from)
    except urllib.error.HTTPError as error:
        if error.code == 416 and resume_from:
            # The partial is at or past the end: the file changed under us, or the last
            # attempt renamed badly. Throw it away rather than reasoning about it.
            partial.unlink(missing_ok=True)
            raise TransientError("server rejected the resume offset; starting again") from error
        raise classify(error) from error
    except Exception as error:  # noqa: BLE001 — classified, then re-raised
        raise classify(error) from error

    with closing(response):
        status = int(getattr(response, "status", None) or getattr(response, "code", None) or 200)
        mode = "wb"
        if resume_from:
            if status == 206:
                mode = "ab"
            else:
                # No Range support. Appending now would splice the whole file onto its
                # own first megabytes and produce an archive that only fails at extract
                # time, hours later. Start clean instead.
                print("  server ignored the resume request — starting again from zero")
                resume_from = 0
        total = _expected_total(response, resume_from)
        written = resume_from
        with partial.open(mode) as handle:
            while True:
                try:
                    block = response.read(chunk)
                except Exception as error:  # noqa: BLE001
                    raise classify(error) from error
                if not block:
                    break
                handle.write(block)
                written += len(block)
                if progress:
                    progress(written, total)

    if total and written != total:
        raise TransientError(f"body stopped at {written:,} of {total:,} bytes")


def download(url: str, destination: Path, *, opener=None, attempts: int = ATTEMPTS,
             base_delay: float = BASE_DELAY, sleep: Callable[[float], None] = time.sleep,
             chunk: int = CHUNK,
             progress: Optional[Callable[[int, int], None]] = None) -> Path:
    """Fetch one URL into ``destination``, resuming and retrying as needed.

    The half-finished file is kept between attempts on purpose: that is what makes the
    difference between losing a minute and re-downloading 12 GiB.
    """
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / filename_for(url)
    if archive.exists():
        print(f"  already downloaded: {archive.name}")
        return archive

    partial = archive.with_name(archive.name + ".part")
    reporter = Progress(archive.name, callback=progress)
    attempts = max(1, attempts)
    last: Optional[BaseException] = None

    for attempt in range(1, attempts + 1):
        carried = partial.stat().st_size if partial.exists() else 0
        if carried:
            print(f"  resuming {url} at {carried/2**30:.2f} GiB")
        else:
            print(f"  downloading {url}")
        try:
            _stream(url, partial, opener=opener, chunk=chunk, progress=reporter)
            reporter.finish()
            partial.replace(archive)
            return archive
        except PermanentError:
            reporter.finish()
            raise
        except FetchError as error:
            reporter.finish()
            last = error
            if attempt >= attempts:
                break
            delay = base_delay * 2 ** (attempt - 1)
            print(f"  {error} — retrying in {delay:.0f}s ({attempt}/{attempts - 1})")
            sleep(delay)

    raise TransientError(f"gave up on {url} after {attempts} attempt(s): {last}")


def download_any(urls: Sequence[str], destination: Path, **kwargs) -> Path:
    """Try each URL in turn — primary first, then mirrors — and return what landed."""
    last: Optional[BaseException] = None
    for index, url in enumerate(urls):
        if index:
            # Half a file from one host must never be finished off by another: mirrors
            # lag, Gutenberg rebuilds weekly, and splicing two builds together yields an
            # archive that looks fine until it fails at extraction, hours later.
            (destination / (filename_for(url) + ".part")).unlink(missing_ok=True)
        try:
            return download(url, destination, **kwargs)
        except FetchError as error:
            last = error
            remaining = len(urls) - index - 1
            print(f"  {error}")
            if remaining:
                print(f"  trying a mirror ({remaining} left)")
    raise FetchError(f"every source failed for {filename_for(urls[0])}: {last}")


# ----------------------------------------------------------------------- unpacking
def extract(archive: Path, destination: Path) -> None:
    """Unpack a tar (plain, gzip or bzip2) or zip archive into ``destination``, and any tar the zip
    held; an archive of another kind is left in place, with a word."""
    print(f"  extracting {archive.name}")
    destination.mkdir(parents=True, exist_ok=True)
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


def parquet_to_text(archive: Path, destination: Path, *, column: str = "text",
                    shard_bytes: int = 64 << 20) -> int:
    """Turn a parquet shard into the plain .txt the reading corpus is made of.

    HuggingFace ships parquet; ``brain/data/text.py`` streams .txt, .text and .md. One
    row becomes one document, blank-line separated, in ~64 MiB files so a worker can
    hold a whole one and the shuffle still has something to shuffle.
    """
    try:
        import pyarrow.parquet as parquet
    except ImportError as error:
        raise MissingDependency(
            f"pyarrow is needed to unpack {archive.name} into plain text — "
            "`pip install pyarrow`, then re-run with --modern-text"
        ) from error

    print(f"  converting {archive.name} to plain text")
    destination.mkdir(parents=True, exist_ok=True)
    written, index, size = 0, 0, 0
    handle = None
    try:
        source = parquet.ParquetFile(archive)
        for batch in source.iter_batches(batch_size=1000, columns=[column]):
            for value in batch.column(0).to_pylist():
                if not value:
                    continue
                document = value.strip() + "\n\n"
                if handle is None or size >= shard_bytes:
                    if handle is not None:
                        handle.close()
                    path = destination / f"{archive.stem}-{index:04d}.txt"
                    handle = path.open("w", encoding="utf-8")
                    index += 1
                    written += 1
                    size = 0
                handle.write(document)
                size += len(document)
    finally:
        if handle is not None:
            handle.close()
    print(f"  wrote {written} text file(s)")
    return written


def unpack(archive: Path, destination: Path) -> None:
    """Extract an archive, convert a data file, or copy a plain-text book, into the corpus folder."""
    if archive.suffix == ".parquet":
        parquet_to_text(archive, destination)
    elif archive.suffix == ".txt":
        destination.mkdir(parents=True, exist_ok=True)
        (destination / archive.name).write_bytes(archive.read_bytes())
    else:
        extract(archive, destination)


def check_requirements(name: str) -> None:
    """Refuse before the download, not after it.

    Discovering that a 4 GiB parquet corpus cannot be unpacked once it has finished
    downloading is 4 GiB of somebody's connection spent on nothing.
    """
    needs = SOURCES[name].get("needs")
    if needs and importlib.util.find_spec(needs) is None:
        raise MissingDependency(
            f"{name} is shipped as parquet and needs {needs} to become plain text — "
            f"`pip install {needs}`, then ask for it again"
        )


# --------------------------------------------------------------------- verifying
@dataclass
class Verification:
    """What ``verify`` found: whether the corpus clears its floors, its files and bytes, and a line
    saying so."""
    ok: bool
    files: int
    bytes: int
    detail: str = ""


def verify(destination: Path, *, min_files: int = 1, min_bytes: int = 0,
           suffixes: Optional[set] = None, skip_dirs: Sequence[str] = ()) -> Verification:
    """Did the corpus actually land? A folder that exists proves nothing.

    An extraction killed halfway leaves most of the files behind, and training on 8% of
    a corpus looks exactly like training on all of it until the loss curve disappoints
    two weeks later.
    """
    files, total = 0, 0
    skip = set(skip_dirs)
    if destination.is_dir():
        for parent, directories, names in os.walk(destination):
            here = Path(parent)
            # A sub-folder carrying its own marker belongs to another corpus —
            # FineWeb-Edu lands inside text/ — and must not be counted toward this
            # one's floor, or fetching the optional extra would make Gutenberg look
            # present and skip it.
            if here != destination and MARKER in names:
                directories[:] = []
                continue
            directories[:] = [
                d for d in directories
                if not d.startswith(".") and not (here == destination and d in skip)
            ]
            for name in names:
                if name.startswith("."):
                    continue
                path = here / name
                if suffixes and path.suffix.lower() not in suffixes:
                    continue
                try:
                    if not path.is_file():
                        continue
                    total += path.stat().st_size
                except OSError:
                    continue
                files += 1
    ok = files >= min_files and total >= min_bytes
    detail = (f"{files:,} files, {total/2**30:.2f} GiB "
              f"(floor: {min_files:,} files, {min_bytes/2**30:.2f} GiB)")
    return Verification(ok=ok, files=files, bytes=total, detail=detail)


def nested_folders(name: str) -> List[str]:
    """Corpora that live inside this one, by first path component.

    FineWeb-Edu is deliberately unpacked into ``text/fineweb-edu`` so the reading
    trainer picks it up alongside Gutenberg without being told. That means Gutenberg's
    own verification has to ignore it.
    """
    mine = Path(SOURCES[name]["folder"])
    inside = []
    for other, source in SOURCES.items():
        folder = Path(source["folder"])
        if other != name and folder != mine and mine in folder.parents:
            inside.append(folder.relative_to(mine).parts[0])
    return inside


def verify_corpus(name: str, root: Path, shards: int = DEFAULT_MODERN_SHARDS) -> Verification:
    """Verify one named corpus against its own floors."""
    destination = Path(root) / SOURCES[name]["folder"]
    min_files, min_bytes = floors(name, shards)
    return verify(destination, min_files=min_files, min_bytes=min_bytes,
                  suffixes=SOURCES[name].get("suffixes"), skip_dirs=nested_folders(name))


def floors(name: str, shards: int = DEFAULT_MODERN_SHARDS) -> tuple:
    """(min_files, min_bytes) below which the corpus counts as not having arrived."""
    source = SOURCES[name]
    scale = max(1, shards) if source.get("per_shard") else 1
    return int(source["min_files"]) * scale, int(source["min_gb"] * 2**30 * scale)


def urls_for(name: str, shards: int = DEFAULT_MODERN_SHARDS) -> List[List[str]]:
    """The parts of a corpus, each as interchangeable URLs (primary, then mirrors).

    Gutenberg and LibriSpeech are one part with mirrors; FineWeb-Edu is many parts with
    none. Treating both as a list of lists keeps ``fetch`` free of special cases.
    """
    source = SOURCES[name]
    if name == "modern_text":
        count = max(1, min(int(shards), FINEWEB_EDU_SHARDS))
        return [[FINEWEB_EDU_SHARD.format(shard=index)] for index in range(count)]
    if name == "small_text":
        return [[GUTENBERG_BOOK.format(number=number)] for number, _ in SMALL_BOOKS]
    return [[source["url"], *source.get("mirrors", ())]]


def size_gb(name: str, shards: int = DEFAULT_MODERN_SHARDS) -> float:
    """About how many GiB fetching the corpus downloads (FineWeb-Edu: for the shards asked for)."""
    source = SOURCES[name]
    if source.get("per_shard"):
        return FINEWEB_EDU_SHARD_GB * max(1, min(int(shards), FINEWEB_EDU_SHARDS))
    return float(source["size_gb"])


def write_marker(destination: Path, name: str, result: Verification) -> Path:
    """Record completion, and what completion meant, beside the corpus."""
    marker = destination / MARKER
    marker.write_text(json.dumps({
        "corpus": name,
        "when": datetime.now().isoformat(timespec="seconds"),
        "files": result.files,
        "bytes": result.bytes,
    }, indent=2))
    return marker


def read_marker(destination: Path) -> dict:
    """What the ``.complete`` marker beside a corpus records; empty when there is none or it cannot be
    read."""
    marker = destination / MARKER
    if not marker.exists():
        return {}
    try:
        payload = json.loads(marker.read_text() or "{}")
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def is_ready(name: str, root: Path, shards: int = DEFAULT_MODERN_SHARDS) -> bool:
    """Is this corpus usable as it stands?

    The marker is the fast answer. Without one — a corpus assembled by hand, or a marker
    lost with an old checkout — a folder that already clears the floor is accepted
    rather than re-downloaded, because a 12 GiB re-fetch of something already present is
    exactly the manual-feeling waste this script exists to remove.
    """
    destination = Path(root) / SOURCES[name]["folder"]
    if (destination / MARKER).exists():
        return True
    return verify_corpus(name, root, shards).ok


@dataclass
class CorpusStatus:
    """What preflight needs to say about one corpus, without downloading anything."""
    name: str
    folder: Path
    complete: bool      # the marker is there: fetched and verified
    present: bool       # something is there, complete or not
    ready: bool         # usable as it stands
    files: int
    optional: bool
    size_gb: float
    note: str

    @property
    def automatic(self) -> bool:
        """True for everything here. Video is not in SOURCES, which is the point."""
        return True

    @property
    def summary(self) -> str:
        """One phrase for preflight: present, incomplete, or missing (all fetched automatically)."""
        if self.ready:
            return f"present — {self.files:,} files"
        if self.present:
            return f"incomplete ({self.files:,} files) — re-fetched automatically"
        return f"missing — fetched automatically (~{self.size_gb:.0f} GiB)"


def status_of(name: str, root: Path, shards: int = DEFAULT_MODERN_SHARDS) -> CorpusStatus:
    """Describe one corpus. One directory walk at worst, so preflight stays quick."""
    source = SOURCES[name]
    folder = Path(root) / source["folder"]
    complete = (folder / MARKER).exists()
    ignore = {MARKER, *nested_folders(name)}  # a corpus nested inside this one is not this one
    present = folder.is_dir() and any(p.name not in ignore for p in folder.iterdir())

    if complete:
        files, ready = int(read_marker(folder).get("files", 0)), True
    else:
        result = verify_corpus(name, root, shards)
        files, ready = result.files, present and result.ok

    return CorpusStatus(
        name=name, folder=folder, complete=complete, present=present, ready=ready,
        files=files, optional=bool(source.get("optional", False)),
        size_gb=size_gb(name, shards), note=source["note"],
    )


# ------------------------------------------------------------------------ its nights' books
#: The text a night reads (``brain/data/text.py``'s ``SUPPORTED``).
BOOK_SUFFIXES = (".txt", ".text", ".md")
#: Where the journal lives under the text corpus (``corpora/text/learned/journal.txt``): what
#: it was told, which the nights consolidate, never the ordinary text they replay.
JOURNAL_FOLDER = "learned"
#: What a night without books means: said by ``--books`` (and ``./hbp fetch``, ``./hbp check``).
NO_BOOKS_MEANS = (
    "Without books its nights cannot consolidate: consolidation, practice and tuning replay what it "
    "already knew and measure on ordinary text whether it forgot, and stop when there is none, so "
    "what it is told by day never reaches its weights (and an owner's growth step waits).")


def books(root: Path) -> Dict[str, object]:
    """The ordinary text its nights read under ``root`` (``corpora``: its ``text`` folder, as
    ``brain/agency/sleep.py``'s ``text_root`` takes it): files and bytes, the journal's
    folder aside."""
    root = Path(root)
    text = root / "text" if (root / "text").is_dir() else root
    files = size = 0
    if text.is_dir():
        for path in text.rglob("*"):
            if path.suffix.lower() not in BOOK_SUFFIXES or path.relative_to(text).parts[0] == JOURNAL_FOLDER:
                continue
            try:
                if path.is_file():
                    files, size = files + 1, size + path.stat().st_size
            except OSError:
                continue
    return {"root": str(text), "files": files, "bytes": size}


def books_line(found: Dict[str, object]) -> str:
    """``books``' answer in words, with the fix where there are none."""
    if found["files"]:
        return (f"{found['files']:,} files of ordinary text ({int(found['bytes']) / 1e9:.2f} GB) in "
                f"{found['root']}: its nights replay them and measure on them whether it forgot")
    return (f"NO BOOKS: its nights have no ordinary text to read in {found['root']} (its journal aside). "
            f"{NO_BOOKS_MEANS} Fix: python scripts/fetch_corpora.py --small-text --root "
            f"{Path(str(found['root'])).parent if Path(str(found['root'])).name == 'text' else found['root']} "
            f"(a few public-domain books, ~4 MB; --text: all of Project Gutenberg, ~15 GiB), or put plain-text "
            f"books (UTF-8 .txt) under {found['root']}.")


# ------------------------------------------------------------------------ fetching
def fetch(name: str, root: Path, keep_archive: bool = False, *,
          shards: int = DEFAULT_MODERN_SHARDS, opener=None,
          sleep: Callable[[float], None] = time.sleep,
          attempts: int = ATTEMPTS) -> Verification:
    """Download, unpack and verify one corpus. Raises on anything short of complete."""
    source = SOURCES[name]
    destination = root / source["folder"]
    print(f"\n{name} — {source['note']}")
    print(f"  ~{size_gb(name, shards):.1f} GiB → {destination}")

    # A folder that merely exists proves nothing. Only the marker, written after
    # verification passes, means complete.
    marker = destination / MARKER
    if marker.exists():
        print("  already present; skipping")
        payload = read_marker(destination)
        return Verification(True, int(payload.get("files", 0)), int(payload.get("bytes", 0)),
                            "already complete")
    if destination.exists() and any(destination.iterdir()):
        print("  incomplete from an earlier run; re-fetching over it")

    check_requirements(name)

    # Unpacked as each part lands rather than at the end: a shard that cannot be
    # unpacked stops the run after one download instead of after thirteen.
    archives = []
    for part in urls_for(name, shards):
        archive = download_any(part, root / "_archives", opener=opener,
                               sleep=sleep, attempts=attempts)
        archives.append(archive)
        unpack(archive, destination)

    result = verify_corpus(name, root, shards)
    print(f"  verify: {result.detail}")
    if not result.ok:
        # Deliberately no marker, and deliberately no cleanup of the archives: the
        # download was the expensive part and the next run should reuse it.
        raise FetchError(
            f"{name} extracted to almost nothing — {result.detail}. "
            f"Left in {destination} and archives kept for the next attempt."
        )

    write_marker(destination, name, result)
    if not keep_archive:
        for archive in archives:
            archive.unlink(missing_ok=True)
    return result


def run_fetch(names: Sequence[str], root: Path, *, keep_archives: bool = False,
              shards: int = DEFAULT_MODERN_SHARDS, opener=None,
              sleep: Callable[[float], None] = time.sleep,
              attempts: int = ATTEMPTS) -> int:
    """Fetch each named corpus. Returns the process exit code.

    A required corpus that fails is an error: training reading on an empty folder wastes
    the fortnight the corpus was for. An optional one that fails is a note, because the
    run is still worth doing without it.
    """
    root.mkdir(parents=True, exist_ok=True)
    failures: List[str] = []
    for name in names:
        try:
            fetch(name, root, keep_archives, shards=shards, opener=opener,
                  sleep=sleep, attempts=attempts)
        except Exception as error:  # noqa: BLE001 — one corpus failing must not cost the others
            optional = SOURCES[name].get("optional", False)
            print(f"  failed: {error}")
            print(f"  source: {SOURCES[name]['url']}")
            if optional:
                print("  optional — continuing without it")
            else:
                failures.append(name)

    # Never fetched, always the owner's: make the folder so the instruction has a place
    # to point at, and say what goes in it.
    video = root / "video"
    video.mkdir(parents=True, exist_ok=True)
    print(
        f"\nVideo is the one corpus you supply. Put your footage in {video} and run:"
        f"\n  python transcribe.py {video}"
        "\nFilm is the grounding corpus, not the speech corpus."
    )

    if failures:
        print(f"\nFailed: {', '.join(failures)}. Nothing was marked complete.")
        return 1
    print(f"\nThen:  python train.py {root} --viz")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """The command line's options: a flag for each corpus in ``SOURCES``, and ``--video`` only so that
    asking for it is answered with why it is never fetched."""
    parser = argparse.ArgumentParser(
        description="Fetch the training corpora. Everything except video is automatic.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Video is never fetched: put your own footage in <root>/video and run "
               "transcribe.py over it.",
    )
    parser.add_argument("--root", type=Path, default=Path("corpora"))
    parser.add_argument("--all", action="store_true",
                        help="every required corpus (text and speech; not the optional ones)")
    for name, source in SOURCES.items():
        flag = "--" + name.replace("_", "-")
        parser.add_argument(flag, action="store_true", help=source["note"])
    parser.add_argument("--modern-text-shards", type=int, default=DEFAULT_MODERN_SHARDS,
                        metavar="N",
                        help=f"how many FineWeb-Edu shards to fetch, 1-{FINEWEB_EDU_SHARDS} "
                             f"(~{FINEWEB_EDU_SHARD_GB} GiB each; default {DEFAULT_MODERN_SHARDS})")
    parser.add_argument("--keep-archives", action="store_true",
                        help="keep the downloaded archives after extraction")
    parser.add_argument("--attempts", type=int, default=ATTEMPTS,
                        help="tries per URL before moving to a mirror")
    parser.add_argument("--books", action="store_true",
                        help="fetch nothing: say whether its nights have ordinary text to read under "
                             "--root (exit 3 when there is none, and what that means)")
    parser.add_argument("--json", action="store_true", help="with --books: the answer as JSON")
    # Not a real option: it exists so that asking for it gets an explanation rather
    # than argparse's "unrecognized arguments".
    parser.add_argument("--video", action="store_true", help=argparse.SUPPRESS)
    return parser


def chosen(args: argparse.Namespace) -> List[str]:
    """Which corpora the flags ask for.

    ``--all`` means every corpus the being needs, and deliberately not the optional
    extras: 28 GiB should never arrive because somebody typed --all.
    """
    return [name for name in SOURCES
            if getattr(args, name) or (args.all and not SOURCES[name].get("optional", False)
                                       and SOURCES[name].get("in_all", True))]


def main(argv: Optional[Sequence[str]] = None) -> int:
    """The command line (the module docstring): fetch the corpora asked for (``run_fetch``), or with
    ``--books`` only say whether there is ordinary text to read. Returns 1 when a fetch failed, 3 when
    ``--books`` finds no text."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.video:
        parser.error(
            "video is the one corpus you supply yourself. Put your footage in "
            f"{args.root / 'video'} and run: python transcribe.py {args.root / 'video'}"
        )
    if args.books:
        found = books(args.root)
        print(json.dumps(found) if args.json else books_line(found))
        return 0 if found["files"] else 3

    wanted = chosen(args)
    if not wanted:
        parser.error("choose at least one corpus, or --all")

    shards = max(1, min(args.modern_text_shards, FINEWEB_EDU_SHARDS))
    total = sum(size_gb(name, shards) for name in wanted)
    print(f"Fetching {', '.join(wanted)} into {args.root} (~{total:.1f} GiB)")
    print("Interrupt at any time: the next run resumes rather than starting over.")

    return run_fetch(wanted, args.root, keep_archives=args.keep_archives,
                     shards=shards, attempts=args.attempts)


if __name__ == "__main__":
    raise SystemExit(main())
