"""Security: the life's own page never turns remembered words into markup.

What the being remembers is what people said to it, and visitors type what they say. The
life's page showed remembered words with ``innerHTML``: a visitor's
``<img src=x onerror=...>`` became a script in the owner's page the moment the owner
looked at its memories — the page that approves the tools the being wrote. Here: no
``innerHTML`` assignment in the life's page interpolates text that comes from a person,
and the page's script is still valid JavaScript.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = [ROOT / "brain" / "interface" / "static" / "index.html", ROOT / "brain" / "interface" / "static" / "mind.html"]
#: Fields that hold what a person said or is called.
PERSONAL = ("text", "speaker", "name", "who", "said", "heard", "reply", "note", "label", "title")


def _scripts(html: str):
    return re.findall(r"<script[^>]*>(.*?)</script>", html, flags=re.S | re.I)


def _assignments(script: str):
    """Each ``x.innerHTML = ...`` statement (to the ``;`` that ends it at a line end)."""
    return re.findall(r"innerHTML\s*=(.*?);\s*$", script, flags=re.S | re.M)


@pytest.mark.parametrize("page", [p for p in PAGES if p.exists()], ids=lambda p: p.name)
def test_no_person_text_goes_through_innerHTML(page):
    for script in _scripts(page.read_text(encoding="utf-8")):
        for statement in _assignments(script):
            for field in PERSONAL:
                assert not re.search(r"\$\{[^}]*\b\w+\." + field + r"\b", statement), (page.name, statement[:200])


@pytest.mark.skipif(shutil.which("node") is None, reason="no node to check the script's syntax")
def test_the_life_page_script_is_valid(tmp_path):
    page = PAGES[0].read_text(encoding="utf-8")
    script = tmp_path / "page.js"
    script.write_text("\n".join(s for s in _scripts(page) if s.strip()))
    done = subprocess.run(["node", "--check", str(script)], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
