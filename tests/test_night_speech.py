"""What a night's text steps change in the inherited speech (``scripts/measure_night_speech.py``,
docs/night.md: how much a night's reading changes its speech).

A tiny made-up donor is grafted into a small brain and the night's own text step is taken: the
donor's decoder and its word table move, and the prefix projections, which the text step never
reads through, do not move at all.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

pytest.importorskip("transformers")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import measure_night_speech as night  # noqa: E402


def test_the_nights_text_steps_move_the_inherited_speech_and_not_its_prefix():
    result = night.measure(steps=3, batch=2)
    groups = result["groups"]
    assert set(groups) == {"inherited decoder", "word table and head", "prefix projections"}
    assert groups["inherited decoder"]["relative_change"] > 1e-4
    assert groups["word table and head"]["relative_change"] > 1e-4
    assert groups["prefix projections"]["relative_change"] == 0.0
    assert groups["prefix projections"]["parameters"] > 0
    loss = result["language_loss"]
    assert math.isfinite(loss["first"]) and math.isfinite(loss["last"])


def test_speechs_parameters_are_grouped_by_what_they_are():
    assert night.group_of("state_proj.weight") == "prefix projections"
    assert night.group_of("prefix_norm.weight") == "prefix projections"
    assert night.group_of("embedding.weight") == "word table and head"
    assert night.group_of("blocks.3.mlp.up.weight") == "inherited decoder"
    assert night.group_of("norm.weight") == "inherited decoder"
    assert night.group_of("something_new.weight") == "other"
