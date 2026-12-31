"""Openly licensed films for the house's television, from official sources only.

    python scripts/fetch_videos.py --dest /mnt/nas/library/free-videos            # ~2.5 GB
    python scripts/fetch_videos.py --dest ... --small                             # ~400 MB, small PCs
    python scripts/fetch_videos.py --dest ... --dry-run                           # what it would take
    ./hbp fetch --videos [--small]                                                # the same, on the world PC

A small curated set (``CATALOGUE``) of public-domain and openly licensed (CC0, CC BY) films,
cartoons and space footage, each asked of its source's **official API** and taken from its
official file host alone:

* **Internet Archive** (public-domain films and cartoons): ``https://archive.org/metadata/<id>``;
  files from ``archive.org`` and its ``*.archive.org`` data nodes. The licence is the item's own
  ``licenseurl``: a Public Domain Mark, CC0 or CC BY.
* **Wikimedia Commons**: ``https://commons.wikimedia.org/w/api.php`` (``prop=imageinfo`` with
  ``extmetadata``); files from ``upload.wikimedia.org``. The licence is the file page's
  (``License``): ``pd``, ``cc0`` or ``cc-by-N``; a file marked non-free or with restrictions is
  skipped. Subtitles from its timed text, where the file has English ones.
* **NASA Image and Video Library**: ``https://images-api.nasa.gov`` (``search``, ``asset``); files
  from ``images-assets.nasa.gov``. NASA's own footage is not under copyright (NASA's media usage
  guidelines); an item whose description names a copyright or another's courtesy is skipped.

**The licence filter** (``licence_of``): anything whose licence is not clearly one of those is
skipped and said, never downloaded: share-alike, non-commercial, no-derivatives, unknown. Each
file kept has its record beside it, ``<file>.licence.json``: the title, the author or source,
the licence and its address, the item's page, the file's address, the API asked, when, its size
and SHA-256. Subtitles the source gives are kept beside the film (``<file>.srt``/``.vtt``), as the
library reads them; a film without words waits for ``transcribe.py`` like any other (the library's
``pending``).

**Untrusted data.** Everything goes under ``--dest`` (its own directory: ``<dest>/<source>/``), at
most ``--max-gb`` in all and ``MAX_FILE`` a file (cut off past it), over HTTPS, from the hosts above
only (a redirect anywhere else is refused). Nothing is run or opened here: the library decodes the
films with PyAV as it decodes the owner's own, and leaves out what it cannot read. Standard library
only (Python 3.9+), so ``./hbp`` can run it on the host.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

#: What it asks for: the source, the item's id there, and whether ``--small`` takes it too.
CATALOGUE: List[Dict[str, object]] = [
    {"source": "archive", "id": "Popeye_forPresident", "small": True},
    {"source": "archive", "id": "superman_1941", "small": False},
    {"source": "archive", "id": "his_girl_friday", "small": False},
    {"source": "archive", "id": "night_of_the_living_dead", "small": False},
    {"source": "archive", "id": "DuckandC1951", "small": True},
    {"source": "commons", "id": "File:Big Buck Bunny 4K.webm", "small": False},
    {"source": "commons", "id": "File:Elephants Dream (2006).webm", "small": False},
    {"source": "commons", "id": "File:Sintel movie 4K.webm", "small": False},
    {"source": "nasa", "id": "Apollo 11 Overview", "small": True},
    {"source": "nasa", "id": "KSC-20190718-MH-NAS01-0001-Apollo_11_Then_and_Now-B_ROLL-2963233", "small": False},
]
#: The most a single file may be (bytes): past it, cut off and deleted. ``--small`` takes less.
MAX_FILE = 900 * 1024 ** 2
SMALL_FILE = 160 * 1024 ** 2
#: The hosts asked, and the hosts files come from (a redirect elsewhere is refused).
HOSTS = ("archive.org", "commons.wikimedia.org", "upload.wikimedia.org", "images-api.nasa.gov",
         "images-assets.nasa.gov")
AGENT = "hbp-fetch-videos/1 (a household's own library; openly licensed films only)"
VIDEO = (".mp4", ".webm", ".ogv", ".m4v", ".mkv", ".mov")
SUBTITLES = (".srt", ".vtt")
#: Internet Archive formats, smallest first, of those the library plays.
ARCHIVE_FORMATS = ("512Kb MPEG4", "MPEG4", "h.264", "h.264 IA", "Ogg Video", "WebM")


# ------------------------------------------------------------------ licences
def _cc(url_or_name: str) -> Optional[str]:
    """A licence's address or short name as ``PDM``, ``CC0`` or ``CC BY x.y``; None for any
    other (share-alike, non-commercial, no-derivatives, unknown)."""
    text = str(url_or_name or "").strip().lower()
    if not text:
        return None
    if "publicdomain/mark" in text or text in ("pd", "public domain", "pdm", "public domain mark"):
        return "Public Domain Mark" if "mark" in text or text == "pdm" else "Public domain"
    if "publicdomain/zero" in text or text in ("cc0", "cc-zero", "cc0 1.0", "cc-0"):
        return "CC0"
    match = re.search(r"creativecommons\.org/licenses/by/(\d(?:\.\d)?)", text) or \
        re.fullmatch(r"cc[- ]by[- ](\d(?:\.\d)?)(?:[- ][a-z]{2})?", text)
    if match:
        return f"CC BY {match.group(1)}"
    return None


def licence_of(source: str, answer: Dict[str, object]) -> Tuple[Optional[str], str, str]:
    """``(licence, its address, why not)`` of an item as its API answered: a licence only when
    it is clearly public domain, CC0 or CC BY; else None and why."""
    if source == "archive":
        url = str((answer.get("metadata") or {}).get("licenseurl") or "")
        licence = _cc(url)
        return (licence, url, "") if licence else (None, url, f"its licence is not clearly free ({url or 'none given'})")
    if source == "commons":
        meta = answer.get("extmetadata") or {}
        value = lambda key: str((meta.get(key) or {}).get("value") or "")      # noqa: E731
        if value("NonFree").strip().lower() in ("true", "1", "yes"):
            return None, "", "it is marked non-free"
        if value("Restrictions").strip():
            return None, "", f"it has restrictions ({value('Restrictions')})"
        licence = _cc(value("License")) or _cc(value("LicenseUrl"))
        if licence is None:
            return None, value("LicenseUrl"), f"its licence is not clearly free ({value('LicenseShortName') or 'none'})"
        return licence, value("LicenseUrl") or "https://creativecommons.org/publicdomain/mark/1.0/", ""
    if source == "nasa":
        words = json.dumps(answer).lower()
        if any(mark in words for mark in ("copyright", "\u00a9", "courtesy of", "all rights reserved")):
            return None, "", "its description names a copyright or another's courtesy"
        return ("Public domain (NASA)", "https://www.nasa.gov/nasa-brand-center/images-and-media/", "")
    return None, "", f"{source} is not a source this fetch knows"


# ------------------------------------------------------------------ the network
def allowed(url: str) -> bool:
    """Whether ``url`` is HTTPS on one of the official hosts (an Internet Archive data node is a
    subdomain of archive.org)."""
    parts = urllib.parse.urlsplit(url)
    host = (parts.hostname or "").lower()
    return parts.scheme == "https" and (host in HOSTS or host.endswith(".archive.org"))


def _open(url: str, timeout: float = 60.0):
    """The answer to a GET of ``url`` (official hosts only, its final address too)."""
    if not allowed(url):
        raise ValueError(f"not an official source: {url}")
    answer = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": AGENT}), timeout=timeout)
    if not allowed(answer.geturl()):
        answer.close()
        raise ValueError(f"redirected away from the official source: {answer.geturl()}")
    return answer


class Fetcher:
    """Asks the sources' APIs and downloads, through ``open_url`` (``_open``; a stub in tests)."""

    def __init__(self, dest: Path, small: bool = False, max_bytes: int = 3 * 1024 ** 3,
                 open_url: Callable[[str], object] = _open, log: Callable[[str], None] = print,
                 dry_run: bool = False):
        self.dest, self.small, self.max_bytes = Path(dest), small, int(max_bytes)
        self.open_url, self.log, self.dry_run = open_url, log, dry_run
        self.per_file = SMALL_FILE if small else MAX_FILE
        self.taken = 0
        self.kept: List[Path] = []
        self.skipped: List[Tuple[str, str]] = []

    def json(self, url: str) -> Dict[str, object]:
        """An API's JSON answer (at most 8 MB)."""
        with self.open_url(url) as answer:
            data = answer.read(8 << 20)
        found = json.loads(data.decode("utf-8"))
        if not isinstance(found, dict):
            raise ValueError(f"{url} did not answer an object")
        return found

    def download(self, url: str, path: Path, limit: int) -> Tuple[int, str]:
        """``url`` to ``path`` through a hidden partial file, at most ``limit`` bytes (past it, cut
        off and deleted: ValueError). ``(bytes, sha256)``."""
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(f".{path.name}.partial")
        digest, size = hashlib.sha256(), 0
        try:
            with self.open_url(url) as answer, open(partial, "wb") as out:
                while True:
                    chunk = answer.read(1 << 20)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > limit:
                        raise ValueError(f"{url} is larger than {limit // 1024 ** 2} MB")
                    digest.update(chunk)
                    out.write(chunk)
            os.replace(partial, path)
        finally:
            partial.unlink(missing_ok=True)
        return size, digest.hexdigest()

    # -------------------------------------------------------------- each source
    def _archive(self, ident: str) -> Optional[Dict[str, object]]:
        """An Internet Archive item from its metadata API: its licence, its smallest film the
        library plays that fits, and a subtitle file it has; ``{"skip": why}`` otherwise."""
        api = f"https://archive.org/metadata/{urllib.parse.quote(ident)}"
        answer = self.json(api)
        licence, licence_url, why = licence_of("archive", answer)
        if licence is None:
            return {"skip": why}
        meta = answer.get("metadata") or {}
        files = [f for f in answer.get("files") or [] if isinstance(f, dict)]
        videos = [f for f in files if str(f.get("format")) in ARCHIVE_FORMATS
                  and str(f.get("name", "")).lower().endswith(VIDEO) and int(f.get("size") or 0) > 0]
        videos.sort(key=lambda f: (ARCHIVE_FORMATS.index(str(f["format"])), int(f["size"])))
        fitting = [f for f in videos if int(f["size"]) <= self.per_file]
        if not fitting:
            return {"skip": "no file of it is small enough" if videos else "it has no video the library plays"}
        chosen = fitting[0]
        base = f"https://archive.org/download/{urllib.parse.quote(ident)}/"
        subs = [base + urllib.parse.quote(str(f["name"])) for f in files
                if str(f.get("name", "")).lower().endswith(SUBTITLES)][:1]
        return {"title": str(meta.get("title") or ident), "author": str(meta.get("creator") or ""),
                "page": f"https://archive.org/details/{ident}", "file": base + urllib.parse.quote(str(chosen["name"])),
                "size": int(chosen["size"]), "licence": licence, "licence_url": licence_url, "api": api,
                "subtitles": subs}

    def _commons(self, title: str) -> Optional[Dict[str, object]]:
        """A Wikimedia Commons file from its API (``imageinfo`` and ``extmetadata``): its licence,
        its address and size, and its English timed text; ``{"skip": why}`` otherwise."""
        api = ("https://commons.wikimedia.org/w/api.php?action=query&format=json&prop=imageinfo"
               "&iiprop=url|size|mime|extmetadata&titles=" + urllib.parse.quote(title))
        pages = list(((self.json(api).get("query") or {}).get("pages") or {}).values())
        info = (pages[0].get("imageinfo") or [None])[0] if pages and isinstance(pages[0], dict) else None
        if not info:
            return {"skip": "Commons has no such file"}
        licence, licence_url, why = licence_of("commons", info)
        if licence is None:
            return {"skip": why}
        if int(info.get("size") or 0) > self.per_file:
            return {"skip": "it is too large"}
        meta = info.get("extmetadata") or {}
        author = re.sub(r"<[^>]+>", "", str((meta.get("Artist") or {}).get("value") or "")).strip()
        subs = ["https://commons.wikimedia.org/w/api.php?action=timedtext&lang=en&trackformat=srt&title="
                + urllib.parse.quote(title)]
        return {"title": re.sub(r"\.[a-z0-9]+$", "", title.split(":", 1)[-1]), "author": author,
                "page": str(info.get("descriptionurl") or ""), "file": str(info.get("url") or ""),
                "size": int(info.get("size") or 0), "licence": licence, "licence_url": licence_url, "api": api,
                "subtitles": subs}

    def _nasa(self, nasa_id: str) -> Optional[Dict[str, object]]:
        """A NASA library video from its ``search`` and ``asset`` APIs: refused when it names a
        copyright or another's courtesy; its smallest MP4 and captions; ``{"skip": why}`` otherwise."""
        api = "https://images-api.nasa.gov/search?media_type=video&nasa_id=" + urllib.parse.quote(nasa_id)
        items = ((self.json(api).get("collection") or {}).get("items") or [])
        data = (items[0].get("data") or [{}])[0] if items else None
        if not data:
            return {"skip": "NASA's library has no such video"}
        licence, licence_url, why = licence_of("nasa", data)
        if licence is None:
            return {"skip": why}
        asset = "https://images-api.nasa.gov/asset/" + urllib.parse.quote(nasa_id)
        hrefs = [str(i.get("href") or "") for i in ((self.json(asset).get("collection") or {}).get("items") or [])]
        hrefs = [h.replace("http://", "https://", 1) for h in hrefs]
        videos = [h for h in hrefs if h.lower().endswith(".mp4")]
        pick = next((h for h in videos if "~mobile" in h), None) or next((h for h in videos if "~medium" in h), None) \
            or next((h for h in videos if "~small" in h), None) or (videos[0] if videos else None)
        if pick is None:
            return {"skip": "it has no MP4"}
        subs = [h for h in hrefs if h.lower().endswith(SUBTITLES)][:1]
        return {"title": str(data.get("title") or nasa_id), "author": str(data.get("center") or "NASA"),
                "page": f"https://images.nasa.gov/details/{urllib.parse.quote(nasa_id)}", "file": pick, "size": 0,
                "licence": licence, "licence_url": licence_url, "api": api, "subtitles": subs}

    # -------------------------------------------------------------- one item, all
    def fetch(self, entry: Dict[str, object]) -> Optional[Path]:
        """One catalogue entry: asked of its API, its licence checked, its file and subtitles
        downloaded with their record beside. The film's path, or None (skipped: said)."""
        source, ident = str(entry["source"]), str(entry["id"])
        try:
            found = {"archive": self._archive, "commons": self._commons, "nasa": self._nasa}[source](ident)
        except Exception as error:                     # noqa: BLE001 — one item's trouble is said, the rest go on
            found = {"skip": f"its source did not answer ({type(error).__name__}: {error})"}
        if "skip" in found:
            self.skipped.append((ident, str(found["skip"])))
            self.log(f"skipped {source} {ident}: {found['skip']}")
            return None
        if not allowed(str(found["file"])):
            self.skipped.append((ident, "its file is not on the official host"))
            return None
        name = re.sub(r"[^A-Za-z0-9._-]+", "_", ident.split(":", 1)[-1]).strip("._")[:80] or "film"
        suffix = Path(urllib.parse.urlsplit(str(found["file"])).path).suffix.lower()
        if suffix not in VIDEO:
            self.skipped.append((ident, f"its file is not a film the library plays ({suffix})"))
            return None
        path = self.dest / source / (Path(name).stem + suffix)
        left = self.max_bytes - self.taken
        if path.exists() and path.with_name(path.name + ".licence.json").exists():
            self.log(f"have {path.name} already")
            self.kept.append(path)
            return path
        if found["size"] and int(found["size"]) > left:
            self.skipped.append((ident, "the set is full (--max-gb)"))
            self.log(f"skipped {source} {ident}: the set is full")
            return None
        self.log(f"{'would take' if self.dry_run else 'taking'} {found['title']} ({found['licence']}) from {source}")
        if self.dry_run:
            return None
        try:
            size, sha = self.download(str(found["file"]), path, min(self.per_file, left))
        except Exception as error:                     # noqa: BLE001
            self.skipped.append((ident, f"not downloaded ({error})"))
            self.log(f"skipped {source} {ident}: not downloaded ({error})")
            return None
        self.taken += size
        for url in found.get("subtitles") or []:
            self._subtitles(str(url), path)
        record = {"title": found["title"], "author": found["author"], "source": source, "id": ident,
                  "licence": found["licence"], "licence_url": found["licence_url"], "page": found["page"],
                  "file_url": found["file"], "api": found["api"], "fetched": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                                                           time.gmtime()),
                  "bytes": size, "sha256": sha}
        path.with_name(path.name + ".licence.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
        self.kept.append(path)
        return path

    def _subtitles(self, url: str, film: Path) -> None:
        """Subtitles from the source, beside the film as the library reads them, when they are text
        with timings (``-->``); else nothing."""
        suffix = ".vtt" if url.lower().endswith(".vtt") else ".srt"
        try:
            with self.open_url(url) as answer:
                text = answer.read(4 << 20).decode("utf-8", "replace")
        except Exception:                              # noqa: BLE001 — subtitles are a kindness
            return
        if "-->" in text:
            film.with_suffix(suffix).write_text(text, encoding="utf-8")

    def run(self, entries: Iterable[Dict[str, object]]) -> int:
        """Every entry (``--small``: those marked small). 0 when something is here at the end."""
        for entry in entries:
            if self.small and not entry.get("small"):
                continue
            self.fetch(entry)
        self.log(f"{len(self.kept)} films kept in {self.dest} ({self.taken / 1024 ** 2:.0f} MB taken now); "
                 f"{len(self.skipped)} skipped")
        return 0 if self.kept or self.dry_run else 1


def main(argv: Optional[List[str]] = None) -> int:
    """The command line (see the module)."""
    parser = argparse.ArgumentParser(description="Openly licensed films for the house's television.")
    parser.add_argument("--dest", default=str(Path(__file__).resolve().parents[1] / "corpora" / "videos"),
                        help="their own folder (a library folder's free-videos/, say); default corpora/videos")
    parser.add_argument("--small", action="store_true", help="a few hundred MB, for small PCs")
    parser.add_argument("--max-gb", type=float, default=3.0, help="the most the set may take (default 3)")
    parser.add_argument("--dry-run", action="store_true", help="say what it would take; download nothing")
    args = parser.parse_args(argv)
    fetcher = Fetcher(Path(args.dest).expanduser(), small=args.small,
                      max_bytes=int(min(args.max_gb, 0.5 if args.small else args.max_gb) * 1024 ** 3),
                      dry_run=args.dry_run)
    return fetcher.run(CATALOGUE)


if __name__ == "__main__":
    sys.exit(main())
