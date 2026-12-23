"""A new run starts with a teacher from day one, in one vocabulary for life.

Pins the choices the owner asked for — language from another model from the first
step, at full brain size — and the guard that keeps a resumed run from silently
throwing away its lexicon.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from brain.cli import load_config
from brain.config import Config, write_config_sidecar
from brain.hardware import teacher_tokenizer_problem
from brain.teachers import RECOMMENDED, choose_teacher

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import run_pipeline as runner  # noqa: E402


def test_every_gpu_preset_has_a_teacher_from_one_vocabulary_family():
    families = {c.name.split(":")[-1].split("/")[0] for c in RECOMMENDED.values() if c is not None}
    assert families == {"Qwen"}
    # Only what is trained runs on the Spark: its teacher is served by another machine.
    assert choose_teacher("spark").name == "remote:auto:Qwen/Qwen3.5-9B"
    assert choose_teacher("spark").tokenizer() == "hf:Qwen/Qwen3.5-9B"
    assert choose_teacher("32gb").quantize == "4bit"
    assert choose_teacher("cpu") is None
    assert choose_teacher("spark", "none") is None
    assert choose_teacher("spark", "org/model").name == "org/model"


def test_a_new_run_gets_the_teacher_and_its_vocabulary(tmp_path):
    cfg = load_config(tmp_path / "brain.pt", None, "spark", teacher="auto",
                      vocabulary=tmp_path / "missing.json")
    # The Spark's teacher runs on another machine; the brain still speaks its vocabulary.
    assert cfg.teacher == "remote:auto:Qwen/Qwen3.5-9B" and cfg.teacher_quantize == "4bit"
    assert cfg.tokenizer == "hf:Qwen/Qwen3.5-9B"

    cut = tmp_path / "vocabulary.json"
    cut.write_text(json.dumps({"teacher": "hf:Qwen/Qwen3.5-9B"}))
    cfg = load_config(tmp_path / "brain.pt", None, "spark", teacher="auto", vocabulary=cut)
    assert cfg.tokenizer == f"sub:{cut}"


def test_explicit_settings_win_and_no_preset_means_no_download(tmp_path):
    cfg = load_config(tmp_path / "b.pt", ["tokenizer=byte"], "spark", teacher="auto")
    assert cfg.tokenizer == "byte" and cfg.teacher == "remote:auto:Qwen/Qwen3.5-9B"
    cfg = load_config(tmp_path / "b.pt", ["teacher="], "spark", teacher="auto")
    assert cfg.teacher == ""
    cfg = load_config(tmp_path / "b.pt", None, None, teacher="auto")
    assert cfg.teacher == "" and cfg.tokenizer == "byte"
    # The conversation entry points pass no teacher and get none chosen for them.
    assert load_config(tmp_path / "b.pt", None, "spark").teacher == ""


def test_a_resumed_brain_cannot_change_its_vocabulary(tmp_path):
    checkpoint = tmp_path / "brain.pt"
    checkpoint.write_bytes(b"x")
    stored = Config(tokenizer="hf:Qwen/Qwen3.5-9B", teacher="Qwen/Qwen3.5-9B")
    write_config_sidecar(stored, checkpoint)
    assert load_config(checkpoint, ["tokenizer=hf:Qwen/Qwen3.5-9B"]).tokenizer == stored.tokenizer
    with pytest.raises(SystemExit, match="fixed for its"):
        load_config(checkpoint, ["tokenizer=byte"])


def test_a_cut_vocabulary_passes_preflight_only_if_cut_from_the_teacher(tmp_path):
    cut = tmp_path / "vocabulary.json"
    cut.write_text(json.dumps({"teacher": "hf:Qwen/Qwen3.5-9B"}))
    assert teacher_tokenizer_problem("Qwen/Qwen3.5-9B", f"sub:{cut}") is None
    assert teacher_tokenizer_problem("Qwen/Qwen3.5-2B", f"sub:{cut}") is not None
    assert teacher_tokenizer_problem("Qwen/Qwen3.5-9B", f"sub:{tmp_path / 'gone.json'}") is not None
    assert teacher_tokenizer_problem("Qwen/Qwen3.5-9B", "hf:Qwen/Qwen3.5-9B") is None


def pipeline(tmp_path, *extra):
    args = runner.build_parser().parse_args(
        ["--corpora", str(tmp_path / "corpora"), "--checkpoints", str(tmp_path / "ck"), *extra])
    return runner.Pipeline(args)


def test_the_pipeline_pins_the_teacher_for_every_stage(tmp_path):
    p = pipeline(tmp_path, "--preset", "spark", "--set", "years=30")
    assert p.vocabulary == tmp_path / "ck" / "vocabulary.json"       # default, not None
    sets = p.teacher_overrides()
    assert "teacher=remote:auto:Qwen/Qwen3.5-9B" in sets and "tokenizer=hf:Qwen/Qwen3.5-9B" in sets
    probe = [str(x) for x in p.probe_command()]
    assert "--preset" in probe and "spark" in probe and "years=30" in probe
    assert "teacher=remote:auto:Qwen/Qwen3.5-9B" in probe
    common = p._common(1.0)
    assert "teacher=remote:auto:Qwen/Qwen3.5-9B" in common and "years=30" in common

    p.vocabulary.parent.mkdir(parents=True)
    p.vocabulary.write_text("{}")
    assert f"tokenizer=sub:{p.vocabulary}" in p.teacher_overrides()


def test_the_vocabulary_is_cut_before_anything_trains(tmp_path):
    order = [name for name, _, _ in runner.STAGES]
    assert order.index("vocabulary") < order.index("probe") < order.index("reading")
    p = pipeline(tmp_path, "--preset", "spark")
    (tmp_path / "corpora" / "text").mkdir(parents=True)
    command = [str(x) for x in p.vocabulary_command()]
    assert "scripts/build_vocabulary.py" in command and "hf:Qwen/Qwen3.5-9B" in command


def test_no_teacher_and_full_vocabulary_are_explicit_choices(tmp_path):
    assert pipeline(tmp_path, "--preset", "spark", "--teacher", "none").teacher_overrides() \
        == ["--set", "teacher="]
    full = pipeline(tmp_path, "--preset", "spark", "--vocabulary", "none")
    assert full.vocabulary is None and full.vocabulary_command() is None
    assert "tokenizer=hf:Qwen/Qwen3.5-9B" in full.teacher_overrides()
