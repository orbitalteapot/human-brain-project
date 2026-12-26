"""The README and the pages its long sections moved to: every picture and every relative
link points at something that is in the repository, and every ``#anchor`` at a heading.

The README is the front page (pictures, the illustrations in light and dark, the reports'
pictures from made-up data); its long technical sections live in ``docs/training.md``,
``docs/films.md``, ``docs/hardware.md``, ``docs/architecture.md`` and ``docs/history.md``.
Links are Markdown (``[text](path)``, ``![alt](path)``) and the HTML GitHub allows
(``<img src>``, ``<source srcset>``, ``<a href>``). The illustrations are plain SVG that
GitHub will show: no scripts, nothing fetched from elsewhere, and a light and a dark one.
"""

from __future__ import annotations

import html
import re
from pathlib import Path
from urllib.parse import unquote

import pytest

REPO = Path(__file__).resolve().parents[1]
#: Every page a reader reaches from the README: the README itself and every page in docs/.
PAGES = ["README.md"] + sorted(str(p.relative_to(REPO)) for p in (REPO / "docs").glob("*.md"))


def _without_code(text: str) -> str:
    """The page without its fenced and inline code, where a path is an example, not a link."""
    text = re.sub(r"^```.*?^```", "", text, flags=re.S | re.M)
    return re.sub(r"`[^`\n]*`", "", text)


def _targets(text: str):
    """Every link and picture target in a page: Markdown and HTML."""
    body = _without_code(text)
    for match in re.finditer(r"!?\[(?:[^\[\]]|\[[^\]]*\])*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)", body):
        yield match.group(1)
    for match in re.finditer(r"""<(?:img|source|a)\b[^>]*?\b(?:src|srcset|href)\s*=\s*["']([^"']+)["']""", body, flags=re.I):
        yield html.unescape(match.group(1)).split()[0]


def _slug(heading: str) -> str:
    """GitHub's anchor for a heading."""
    heading = re.sub(r"<[^>]+>", "", heading)
    heading = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading)
    heading = heading.replace("`", "").strip().lower()
    heading = re.sub(r"[^\w\- ]", "", heading)
    return heading.replace(" ", "-")


def _anchors(path: Path) -> set:
    text = re.sub(r"^```.*?^```", "", path.read_text(encoding="utf-8"), flags=re.S | re.M)
    seen, out = {}, set()
    for heading in re.findall(r"^#{1,6} (.+?)\s*#*\s*$", text, flags=re.M):
        slug = _slug(heading)
        n = seen.get(slug, 0)
        out.add(slug if n == 0 else f"{slug}-{n}")
        seen[slug] = n + 1
    out |= set(re.findall(r"""\bid=["']([^"']+)["']""", text))
    return out


@pytest.mark.parametrize("page", PAGES)
def test_every_picture_and_relative_link_exists(page):
    path = REPO / page
    text = path.read_text(encoding="utf-8")
    missing = []
    for target in _targets(text):
        if re.match(r"^[a-z][a-z0-9+.-]*:", target, flags=re.I):          # https:, mailto:, ...
            continue
        file_part, _, anchor = target.partition("#")
        file = (path.parent / unquote(file_part)).resolve() if file_part else path
        if not file.exists():
            missing.append(target)
            continue
        if anchor and file.suffix == ".md" and anchor not in _anchors(file):
            missing.append(target)
    assert not missing, f"{page}: {missing}"


def test_the_readme_shows_its_illustrations_light_and_dark():
    text = (REPO / "README.md").read_text(encoding="utf-8")
    pictures = re.findall(r"<picture>(.*?)</picture>", text, flags=re.S)
    assert len(pictures) >= 6
    for picture in pictures:
        dark = re.search(r'media="\(prefers-color-scheme: dark\)" srcset="([^"]+)"', picture)
        light = re.search(r'<img [^>]*src="([^"]+)"', picture)
        assert dark and light and "alt=" in picture, picture
        assert dark.group(1) != light.group(1)
    for name in ("day", "how-it-works", "growing-up", "where-it-runs", "safety"):
        assert f"docs/img/{name}-light.svg" in text and f"docs/img/{name}-dark.svg" in text, name


@pytest.mark.parametrize("svg", sorted((REPO / "docs" / "img").glob("*.svg")), ids=lambda p: p.name)
def test_the_illustrations_are_plain_svg_github_will_show(svg):
    text = svg.read_text(encoding="utf-8")
    assert text.startswith("<svg ") and "<title" in text and "<desc" in text
    assert "<script" not in text.lower() and "onload" not in text.lower() and "foreignObject" not in text
    assert not re.search(r"""(?:href|src)\s*=\s*["'](?!#)""", text), "nothing fetched from elsewhere"
    assert "@import" not in text and "@font-face" not in text and "url(http" not in text


def test_the_pictures_are_lean():
    for picture in list((REPO / "docs" / "img").glob("*.png")) + [REPO / "docs" / "life-owner-view.png",
                                                                 REPO / "docs" / "life-eye-mirror.png"]:
        assert picture.stat().st_size < 400_000, picture.name


def test_nothing_points_into_the_readme_sections_that_moved():
    """The long sections moved to docs/; no page points at their old place in the README."""
    moved = ("#hardware", "#training-on-a-life", "#watching-a-film", "#architecture", "#what-it-measures",
             "#the-anti-confabulation-test", "#the-original-developmental-brain", "#language-from-day-one",
             "#choosing-a-core", "#senses-only-and-a-self-that-is-measured", "#watching-it-live")
    for path in list(REPO.glob("*.md")) + list((REPO / "docs").rglob("*.md")) + list(REPO.glob("*.py")):
        text = path.read_text(encoding="utf-8")
        for anchor in moved:
            assert f"README.md{anchor}" not in text and f"README{anchor}" not in text, (path.name, anchor)
