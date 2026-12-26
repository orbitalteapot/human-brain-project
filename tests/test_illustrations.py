"""The README's diagrams are the code's, not drawings of it.

``docs/img/make_illustrations.py`` draws every diagram from what it shows (the night's phases
and their shares from ``brain/agency/night.py`` and ``brain/embodiment/night.py``, the
brain's tokens and layers from ``docs/img/brain-map.json``, which ``tests/test_brain_map.py``
holds to the code). Each committed picture must be exactly what the generator draws now, so
a change to the code a picture shows fails here until the picture is redrawn:

    python docs/img/make_illustrations.py
"""

from __future__ import annotations

import importlib.util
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


@pytest.mark.parametrize("theme", GENERATOR.THEMES)
@pytest.mark.parametrize("name", sorted(GENERATOR.PICTURES))
def test_each_committed_picture_is_what_the_code_draws_now(name, theme):
    committed = (HERE / f"{name}-{theme}.svg").read_text(encoding="utf-8")
    assert GENERATOR.PICTURES[name](theme) == committed, (
        f"docs/img/{name}-{theme}.svg is stale: python docs/img/make_illustrations.py {name}")
