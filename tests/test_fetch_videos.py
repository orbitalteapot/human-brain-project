"""Openly licensed films from official sources (``scripts/fetch_videos.py``), offline: the
sources' APIs are stubbed. Only clearly free licences are kept, each with its record; the library
catalogues what was fetched, and the being chooses it as it chooses the owner's films.
"""

from __future__ import annotations

import importlib.util
import io
import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _module():
    spec = importlib.util.spec_from_file_location("fetch_videos", ROOT / "scripts" / "fetch_videos.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Answer(io.BytesIO):
    def __init__(self, data: bytes, url: str):
        super().__init__(data)
        self.url = url

    def geturl(self):
        return self.url


def _film_bytes(tmp_path) -> bytes:
    from synthetic_library import write_film

    (tmp_path / "made").mkdir(parents=True, exist_ok=True)
    return write_film(tmp_path / "made" / "film.mp4").read_bytes()


def _sources(film: bytes):
    """What the official APIs answer (stubbed): two free items, and four that are not."""
    size = len(film)
    archive = lambda ident, url: {                                                    # noqa: E731
        "metadata": {"title": ident.replace("_", " "), "creator": "A Studio", "licenseurl": url},
        "files": [{"name": f"{ident}.mp4", "format": "MPEG4", "size": str(size)},
                  {"name": f"{ident}_512kb.mp4", "format": "512Kb MPEG4", "size": str(size)},
                  {"name": f"{ident}.en.srt", "format": "SubRip"}]}
    commons = lambda licence, short, extra=None: {"query": {"pages": {"1": {"imageinfo": [{  # noqa: E731
        "url": "https://upload.wikimedia.org/wikipedia/commons/a/ab/Clip.webm", "size": len(film),
        "descriptionurl": "https://commons.wikimedia.org/wiki/File:Clip.webm",
        "extmetadata": {"License": {"value": licence}, "LicenseShortName": {"value": short},
                        "Artist": {"value": "<a href='x'>Someone</a>"}, **(extra or {})}}]}}}}
    answers = {
        "https://archive.org/metadata/Free_Cartoon": archive("Free_Cartoon",
                                                             "http://creativecommons.org/publicdomain/mark/1.0/"),
        "https://archive.org/metadata/Shared_Alike": archive("Shared_Alike",
                                                             "https://creativecommons.org/licenses/by-sa/4.0/"),
        "https://archive.org/metadata/No_Licence": archive("No_Licence", ""),
        "https://archive.org/download/Free_Cartoon/Free_Cartoon_512kb.mp4": film,
        "https://archive.org/download/Free_Cartoon/Free_Cartoon.en.srt":
            b"1\n00:00:01,000 --> 00:00:02,500\nHello from the archive.\n",
        "https://upload.wikimedia.org/wikipedia/commons/a/ab/Clip.webm": film,
    }
    commons_api = ("https://commons.wikimedia.org/w/api.php?action=query&format=json&prop=imageinfo"
                   "&iiprop=url|size|mime|extmetadata&titles=")
    answers[commons_api + "File%3AFree%20Clip.webm"] = commons("cc-by-3.0", "CC BY 3.0")
    answers[commons_api + "File%3ANon%20Commercial.webm"] = commons("cc-by-nc-2.0", "CC BY-NC 2.0")
    answers[commons_api + "File%3ARestricted.webm"] = commons("cc0", "CC0", {"Restrictions": {"value": "trademarked"}})
    nasa = {"collection": {"items": [{"data": [{"title": "A Launch", "center": "KSC",
                                                "description": "Copyright 2019 A Broadcaster"}]}]}}
    answers["https://images-api.nasa.gov/search?media_type=video&nasa_id=Not%20Nasa%27s"] = nasa
    return {url: (value if isinstance(value, bytes) else json.dumps(value).encode()) for url, value in answers.items()}


ENTRIES = [{"source": "archive", "id": "Free_Cartoon", "small": True},
           {"source": "archive", "id": "Shared_Alike"},
           {"source": "archive", "id": "No_Licence"},
           {"source": "commons", "id": "File:Free Clip.webm"},
           {"source": "commons", "id": "File:Non Commercial.webm"},
           {"source": "commons", "id": "File:Restricted.webm"},
           {"source": "nasa", "id": "Not Nasa's"}]


def _fetch(tmp_path, **options):
    fetch = _module()
    answers = _sources(_film_bytes(tmp_path))
    asked = []

    def open_url(url):
        asked.append(url)
        assert fetch.allowed(url), url                                       # official hosts only, over HTTPS
        if url not in answers:
            raise OSError(f"404 {url}")
        return _Answer(answers[url], url)

    fetcher = fetch.Fetcher(tmp_path / "videos", open_url=open_url, log=lambda text: None, **options)
    fetcher.run(ENTRIES)
    return fetch, fetcher, asked


def test_the_licence_filter_keeps_only_public_domain_cc0_and_cc_by():
    fetch = _module()
    for kept, name in (("Public Domain Mark", "https://creativecommons.org/publicdomain/mark/1.0/"),
                       ("CC0", "http://creativecommons.org/publicdomain/zero/1.0/"), ("CC0", "cc0"),
                       ("CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/"), ("CC BY 3.0", "cc-by-3.0"),
                       ("Public domain", "pd")):
        assert fetch._cc(name) == kept, name
    for refused in ("https://creativecommons.org/licenses/by-sa/4.0/", "cc-by-sa-3.0", "cc-by-nc-2.0",
                    "https://creativecommons.org/licenses/by-nd/2.0/", "", "GFDL", "fair use", "all rights reserved"):
        assert fetch._cc(refused) is None, refused
    assert fetch.allowed("https://ia801.us.archive.org/1/items/x/x.mp4")
    assert not fetch.allowed("http://archive.org/metadata/x") and not fetch.allowed("https://www.youtube.com/watch?v=x")
    assert not fetch.allowed("https://evil.example/archive.org/x.mp4")


def test_the_fetch_keeps_only_free_licences_and_records_them(tmp_path):
    fetch, fetcher, asked = _fetch(tmp_path)
    kept = sorted(p.relative_to(tmp_path / "videos").as_posix() for p in fetcher.kept)
    assert kept == ["archive/Free_Cartoon.mp4", "commons/Free_Clip.webm"]
    reasons = dict(fetcher.skipped)
    assert "not clearly free" in reasons["Shared_Alike"] and "not clearly free" in reasons["No_Licence"]
    assert "not clearly free" in reasons["File:Non Commercial.webm"] and "restrictions" in reasons["File:Restricted.webm"]
    assert "copyright" in reasons["Not Nasa's"]
    assert not any("Shared_Alike" in url and "download" in url for url in asked)   # never downloaded
    record = json.loads((tmp_path / "videos" / "archive" / "Free_Cartoon.mp4.licence.json").read_text())
    assert record["licence"] == "Public Domain Mark" and record["page"] == "https://archive.org/details/Free_Cartoon"
    assert record["file_url"].endswith("Free_Cartoon_512kb.mp4") and len(record["sha256"]) == 64
    assert record["api"] == "https://archive.org/metadata/Free_Cartoon"
    clip = json.loads((tmp_path / "videos" / "commons" / "Free_Clip.webm.licence.json").read_text())
    assert clip["licence"] == "CC BY 3.0" and clip["author"] == "Someone"
    assert "Hello from the archive." in (tmp_path / "videos" / "archive" / "Free_Cartoon.srt").read_text()
    assert not list((tmp_path / "videos").rglob(".*partial"))


def test_the_set_is_bounded_and_small_takes_only_the_small(tmp_path):
    _, small, _ = _fetch(tmp_path / "a", small=True)
    assert [p.name for p in small.kept] == ["Free_Cartoon.mp4"]
    _, full, _ = _fetch(tmp_path / "b", max_bytes=10)                          # no room at all
    assert full.kept == [] and all("full" in why or "larger" in why or "clearly" in why or "restrictions" in why
                                   or "copyright" in why for _, why in full.skipped)
    assert not list((tmp_path / "b" / "videos").rglob("*.mp4"))


def test_the_library_catalogues_fetched_films_and_the_being_chooses_them(tmp_path):
    pytest.importorskip("av")
    from brain.embodiment.activities import ActivityChooser
    from world import Action, World
    from world.library import Library

    _, fetcher, _ = _fetch(tmp_path)
    library = Library(tmp_path / "videos")
    films = library.catalogue("film")
    assert len(films) == 2
    cartoon = next(f for f in films if f["file"] == "archive/Free_Cartoon.mp4")
    assert cartoon["licence"]["licence"] == "Public Domain Mark" and cartoon["dialogue"] == "srt"
    assert cartoon["licence"]["page"] == "https://archive.org/details/Free_Cartoon"
    assert library.dialogue(cartoon["id"])[0][2] == "Hello from the archive."
    world = World(people=False, start="10:00", library=library)
    world.join("Ada")
    world.place_agent("Ada", 2.85, 2.2, math.pi / 2)
    world.act("Ada", Action(verb="sit", target="sofa"))
    chooser = ActivityChooser(seed=1)
    obs = world.observe("Ada")
    action = chooser.fill(Action(verb="watch", target="tv"), obs)               # led by curiosity, from the menu
    assert action.target in {f"tv:{f['id']}" for f in films}
    obs = world.act("Ada", action)
    screen = next(m for m in obs.media if m.source == "screen")
    assert screen.item == action.target.split(":", 1)[1] and screen.frame is not None
