"""The README's diagrams are the code's, not drawings of it.

``docs/img/make_illustrations.py`` draws every diagram from what it shows (the night's phases
and their shares from ``brain/agency/night.py`` and ``brain/embodiment/night.py``, the
brain's tokens and layers from ``docs/img/brain-map.json``, which ``tests/test_brain_map.py``
holds to the code). Each committed picture must be exactly what the generator draws now, so
a change to the code a picture shows fails here until the picture is redrawn:

    python docs/img/make_illustrations.py

The brain drawn as a human brain (``docs/img/brain-anatomy-*.svg``) is held the same way: it
is drawn from ``docs/img/brain-map.json`` by ``scripts/brain_anatomy_draw.py``, and redrawn by
``python scripts/brain_map_draw.py anatomy``.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "docs" / "img"


def _generator():
    """``docs/img/make_illustrations.py`` as a module (its ``main`` is not run)."""
    spec = importlib.util.spec_from_file_location("make_illustrations", HERE / "make_illustrations.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["make_illustrations"] = module
    spec.loader.exec_module(module)
    return module


GENERATOR = _generator()
import brain_anatomy_draw  # noqa: E402  (scripts/ is on the path: the generator put it there)


@pytest.mark.parametrize("theme", GENERATOR.THEMES)
@pytest.mark.parametrize("name", sorted(GENERATOR.PICTURES))
def test_each_committed_picture_is_what_the_code_draws_now(name, theme):
    committed = (HERE / f"{name}-{theme}.svg").read_text(encoding="utf-8")
    assert GENERATOR.PICTURES[name](theme) == committed, (
        f"docs/img/{name}-{theme}.svg is stale: python docs/img/make_illustrations.py {name}")


@pytest.mark.parametrize("layout", sorted(brain_anatomy_draw.LAYOUTS))
@pytest.mark.parametrize("theme", brain_anatomy_draw.THEMES)
def test_the_brain_drawn_as_a_human_brain_is_what_the_code_draws_now(theme, layout):
    data = json.loads((HERE / "brain-map.json").read_text(encoding="utf-8"))
    name = f"{brain_anatomy_draw.NAME}{layout}-{theme}.svg"
    committed = (HERE / name).read_text(encoding="utf-8")
    drawn = brain_anatomy_draw.draw_anatomy(data, theme, brain_anatomy_draw.LAYOUTS[layout]).render()
    assert drawn == committed, f"docs/img/{name} is stale: python scripts/brain_map_draw.py anatomy"
