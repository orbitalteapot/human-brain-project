"""The memory probe and the preflight, tested where they can be: on the CPU.

The probe's answer is only as good as what it measures, and every way it has been wrong
was a way of measuring the wrong run — a default config instead of the configured one,
a byte vocabulary instead of a teacher's, a newborn instead of an adult, no teacher at
all. None of that needs a GPU to check. What is checked here is that the run measured is
the run configured; the peak numbers themselves only exist on a card.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader

from brain.config import PRESETS, Config, read_config_sidecar
from brain.core.backend import CoreSpec, build_core
from brain.core.tokenizer import BPETokenizer
from brain.curriculum import GATES, Curriculum
from brain.data import TextCorpusDataset
from brain.data.tokenizer import tokenizer_for
from brain.hardware import (
    teacher_budget_note, teacher_parameters_from_name, teacher_tokenizer_problem,
)
from brain.teacher import LanguageTeacher, TeacherSpec

ROOT = Path(__file__).resolve().parent.parent
TEACHER = "Qwen/Qwen2.5-7B-Instruct"


def _module(name: str, relative: str):
    """Load a script that is not importable as a package."""
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def probe():
    return _module("vram_probe_under_test", "scripts/vram_probe.py")


@pytest.fixture(scope="module")
def preflight():
    return _module("preflight_under_test", "scripts/preflight.py")


# ---------------------------------------------------------------- tokens
@pytest.mark.parametrize("vocab, pad", [
    (2, 0), (100, 0), (257, 0), (152_065, 151_643), (152_065, 152_064), (500, None),
])
def test_synthetic_tokens_stay_inside_the_vocabulary_and_skip_the_pad(probe, vocab, pad):
    generator = torch.Generator().manual_seed(0)
    ids = probe.synthetic_tokens((64, 512), vocab, pad, generator)
    assert ids.dtype == torch.long and ids.shape == (64, 512)
    assert int(ids.min()) >= 0 and int(ids.max()) < vocab
    if pad is not None:
        assert not (ids == pad).any()


def test_a_small_vocabulary_is_not_indexed_past_its_end(probe):
    """The old draw was randint(1, 200): out of range for any vocabulary under 200."""
    ids = probe.synthetic_tokens((8, 4096), 120, 0)
    assert int(ids.max()) < 120


def test_a_large_vocabulary_is_drawn_from_whole(probe):
    """A 152k vocabulary used to be exercised in its first 200 rows."""
    ids = probe.synthetic_tokens((16, 4096), 152_065, 151_643)
    assert int(ids.max()) > 100_000


# --------------------------------------------------------------- batches
def test_media_batch_has_the_shapes_media_step_reads(probe):
    cfg = Config()
    batch = probe.media_batch(cfg, 3, 5, vocab_size=1_000, pad_id=7)
    assert batch["video"].shape == (3, 5, cfg.video_frames, 3, cfg.image_size, cfg.image_size)
    assert batch["audio"].shape == (3, 5, cfg.audio_samples)
    assert batch["text"].shape == (3, 5, cfg.text_tokens)
    assert batch["sensors"].shape == (3, 5, cfg.sensor_dim)
    assert batch["audio_present"].dtype == torch.bool and batch["audio_present"].all()
    assert batch["text_present"].shape == (3, 5) and batch["text_present"].all()
    assert int(batch["text"].max()) < 1_000 and not (batch["text"] == 7).any()
    assert float(batch["experience_seconds"]) == 3 * 5 * cfg.window_seconds


def test_text_batch_is_shaped_like_the_text_loaders(probe, text_dir):
    cfg = dataclasses.replace(Config(), text_tokens=64)
    real = next(iter(DataLoader(TextCorpusDataset(text_dir, cfg, sequence_length=3),
                                batch_size=2)))
    fake = probe.text_batch(cfg, 2, 3, vocab_size=257, pad_id=0)
    assert fake["text"].shape == real["text"].shape == (2, 3, 64)
    assert fake["text"].dtype == real["text"].dtype
    assert fake["text_present"].shape == real["text_present"].shape


def test_text_batch_respects_a_teachers_vocabulary(probe):
    cfg = dataclasses.replace(Config(), text_tokens=256)
    batch = probe.text_batch(cfg, 10, 16, vocab_size=152_065, pad_id=151_643)
    assert batch["text"].shape == (10, 16, 256)       # 4,096 tokens a row, as at full size
    assert int(batch["text"].max()) < 152_065
    assert not (batch["text"] == 151_643).any()


# ---------------------------------------------------------- which config
def test_the_probed_config_is_the_preset_with_the_overrides(probe):
    cfg = probe.probe_config("spark", [f"tokenizer=hf:{TEACHER}", f"teacher={TEACHER}",
                                       "text_tokens=512", "teacher_quantize=none"])
    for field, value in PRESETS["spark"]["config"].items():
        assert getattr(cfg, field) == value
    assert cfg.tokenizer == f"hf:{TEACHER}" and cfg.teacher == TEACHER
    assert cfg.text_tokens == 512 and cfg.teacher_quantize == "none"


def test_set_wins_over_the_preset(probe):
    assert probe.probe_config("spark", ["model_dim=1024"]).model_dim == 1024


def test_the_default_probe_is_still_the_default_config(probe):
    assert probe.probe_config(None, None) == Config()


def test_width_and_sequence_are_searched_unless_set_names_them(probe):
    cfg = probe.probe_config("spark", [f"teacher={TEACHER}"])
    dims, sequences = probe.search_space(cfg, [f"teacher={TEACHER}"], roomy=True)
    assert len(dims) > 1 and 2816 in dims and sequences == [4, 8, 12, 16]
    assert all(d % cfg.transformer_heads == 0 for d in dims)
    narrow, _ = probe.search_space(cfg, None, roomy=False)
    assert max(narrow) < max(dims)

    pinned = ["model_dim=2304", "sequence_length=12"]
    cfg = probe.probe_config("spark", pinned)
    assert probe.search_space(cfg, pinned, roomy=True) == ([2304], [12])
    assert probe.search_space(Config(), None, sequence=6)[1] == [6]


def test_contradictory_pins_are_refused(probe):
    with pytest.raises(SystemExit):
        probe.search_space(Config(), ["model_dim=2048"], target_params=1e9)
    cfg = probe.probe_config(None, ["sequence_length=12"])
    with pytest.raises(SystemExit):
        probe.search_space(cfg, ["sequence_length=12"], sequence=8)


def test_a_point_of_the_search_changes_only_the_searched_fields(probe):
    cfg = probe.probe_config("spark", [f"tokenizer=hf:{TEACHER}", f"teacher={TEACHER}"])
    point = probe.at_size(cfg, 2048, 12)
    assert (point.model_dim, point.sequence_length) == (2048, 12)
    assert dataclasses.replace(point, model_dim=cfg.model_dim,
                               sequence_length=cfg.sequence_length) == cfg


def test_the_sidecar_keeps_what_was_measured(probe, tmp_path):
    cfg = probe.probe_config("spark", [f"tokenizer=hf:{TEACHER}", f"teacher={TEACHER}",
                                       "teacher_quantize=8bit"])
    best = {"model_dim": 2304, "sequence": 12, "batch": 6}
    checkpoint = tmp_path / "brain.pt"
    Path(str(checkpoint) + ".config.json").write_text(
        __import__("json").dumps(probe.sidecar(cfg, best))
    )
    stored = read_config_sidecar(checkpoint)
    assert stored == probe.at_size(cfg, 2304, 12)
    assert stored.tokenizer == f"hf:{TEACHER}" and stored.teacher == TEACHER
    assert stored.teacher_quantize == "8bit"
    assert stored.memory_dim == PRESETS["spark"]["config"]["memory_dim"]


def test_parameters_are_counted_exactly_without_being_allocated(probe, subword):
    """Counted on the meta device, so nothing is initialised; the count must still be
    the real brain's, vocabulary-sized heads included."""
    from brain import Brain

    real = Brain(subword)
    assert probe.parameter_count(subword) == sum(p.numel() for p in real.parameters())
    assert real.language_production.head.out_features == tokenizer_for(subword).vocab_size


# --------------------------------------------------------------- maturity
def test_the_probe_measures_an_adult_with_every_gate_open(probe):
    cfg = Config()
    assert Curriculum(cfg).gate("grounding") == 0.0      # what the old probe measured
    curriculum = probe.mature_curriculum(cfg)
    assert all(curriculum.gate(name) == 1.0 for name in GATES)
    assert curriculum.gate("teacher") > 0.0


# ------------------------------------------------- the teacher, on the CPU
@pytest.fixture(scope="module")
def vocabulary(text_dir, tmp_path_factory) -> str:
    path = tmp_path_factory.mktemp("probe-bpe") / "tokenizer.json"
    BPETokenizer.train(sorted(text_dir.glob("*.txt")), vocab_size=400, save_to=path)
    return f"bpe:{path}"


@pytest.fixture(scope="module")
def subword(vocabulary) -> Config:
    return dataclasses.replace(
        Config(), tokenizer=vocabulary, teacher="scratch-teacher",
        model_dim=64, transformer_heads=4, memory_dim=96,
        transformer_layers=1, frame_encoder_layers=1, temporal_encoder_layers=1,
        auditory_layers=1, text_encoder_layers=1, language_production_layers=1,
        narrative_layers=1, video_frames=2, num_object_slots=3,
        workspace_audio_tokens=4, workspace_text_tokens=4, workspace_memory_tokens=2,
        text_tokens=32, param_dtype="fp32", sequence_length=2,
        negative_queue_size=64, warmup_steps=2, lifetime_experience_hours=1.0,
        episodic_capacity=256,
    )


def scratch_teacher(vocabulary: str) -> LanguageTeacher:
    """A teacher that loads offline: a small scratch core sharing the brain's BPE."""
    path = vocabulary.split(":", 1)[1]
    core = build_core(CoreSpec(kind="scratch", preset="tiny", tokenizer_path=path, device="cpu"))
    for parameter in core.parameters():
        parameter.requires_grad_(False)
    teacher = LanguageTeacher(TeacherSpec(name="scratch-teacher", temperature=2.0))
    teacher.core, teacher.tokenizer = core.eval(), core.tokenizer
    return teacher


def test_each_candidate_shares_the_one_resident_teacher(probe, subword, vocabulary, monkeypatch):
    loads = []
    original = LanguageTeacher.load.__func__

    def recording(cls, spec):
        loads.append(spec.name)
        return original(cls, spec)

    monkeypatch.setattr(LanguageTeacher, "load", classmethod(recording))
    resident = scratch_teacher(vocabulary)
    trainer = probe.build_trainer(subword, torch.device("cpu"), resident)
    assert trainer.teacher is resident
    assert loads and not any(loads), "the trainer loaded a teacher of its own"
    assert trainer.cfg.teacher == "scratch-teacher"
    assert len(trainer.episodic) == subword.episodic_capacity
    assert all(trainer.curriculum.gate(name) == 1.0 for name in GATES)


def test_both_steps_run_and_the_text_step_distils(probe, subword, vocabulary):
    torch.manual_seed(0)
    vocab, pad = probe.vocabulary(subword)
    assert vocab == tokenizer_for(subword).vocab_size and vocab < 1_000
    trainer = probe.build_trainer(subword, torch.device("cpu"), scratch_teacher(vocabulary))
    batches = {
        "media": probe.media_batch(subword, 2, subword.sequence_length, vocab, pad),
        "text": probe.text_batch(subword, 2, subword.sequence_length, vocab, pad),
    }
    results = probe.exercise(trainer, batches)
    assert set(results) == set(probe.STEPS) == {"media", "text"}
    assert results["text"]["metrics"]["distillation"] > 0.0
    assert all(results[name]["peak_gb"] is None for name in probe.STEPS)   # no meter on CPU
    assert trainer.steps == 3, "a warm-up step, then one of each"


# ----------------------------------------------------------- hardware notes
@pytest.mark.parametrize("name, params", [
    ("Qwen/Qwen2.5-7B-Instruct", 7e9), ("Qwen2.5-0.5B", 5e8), ("Qwen/Qwen3-30B-A3B", 3e10),
    ("meta-llama/Llama-3.1-8B", 8e9), ("google/gemma-2-9b-it", 9e9),
    ("HuggingFaceTB/SmolLM2-135M", 1.35e8), ("gpt2", None), ("/models/teacher/", None),
])
def test_a_teachers_size_is_read_from_its_name_or_not_at_all(name, params):
    assert teacher_parameters_from_name(name) == params


def test_the_budget_note_says_it_is_an_estimate():
    note = teacher_budget_note(TEACHER, "none")
    assert "bf16" in note and "estimated" in note
    assert "bytes/param" in teacher_budget_note("gpt2", "4bit")


def test_only_the_teachers_own_tokenizer_passes():
    assert teacher_tokenizer_problem("", "byte") is None
    assert teacher_tokenizer_problem(TEACHER, f"hf:{TEACHER}") is None
    for other in ("byte", "bpe:/tmp/tok.json", "hf:Qwen/Qwen2.5-0.5B"):
        assert teacher_tokenizer_problem(TEACHER, other)


# --------------------------------------------------------------- preflight
def _report(preflight, overrides, architecture="x86_64", missing=(), cached=True):
    report = preflight.Report()
    cfg = preflight.configured(None, overrides)
    preflight.check_teacher(
        report, cfg, architecture=architecture,
        version_of=lambda name: None if name in missing else "1.0",
        cached=lambda name: cached,
    )
    return report


def _rows(report, status):
    return [row for row in report.rows if row[0] == status]


def test_preflight_blocks_a_teacher_without_its_tokenizer(preflight):
    report = _report(preflight, [f"teacher={TEACHER}"])
    failures = _rows(report, preflight.FAIL)
    assert report.failures == 1 and failures[0][1] == "teacher tokenizer"
    assert f"--set tokenizer=hf:{TEACHER}" in failures[0][3]


def test_preflight_passes_a_teacher_that_will_teach(preflight):
    report = _report(preflight, [f"teacher={TEACHER}", f"tokenizer=hf:{TEACHER}"])
    assert report.failures == 0 and report.warnings == 0


def test_preflight_is_quiet_without_a_teacher(preflight):
    report = _report(preflight, None, missing=("transformers", "bitsandbytes", "accelerate"))
    assert report.failures == 0 and report.warnings == 0


def test_preflight_blocks_a_teacher_that_cannot_load(preflight):
    matched = [f"teacher={TEACHER}", f"tokenizer=hf:{TEACHER}"]
    for module in ("transformers", "accelerate"):
        report = _report(preflight, matched, missing=(module,))
        assert [row[1] for row in _rows(report, preflight.FAIL)] == [module]


def test_preflight_blocks_quantization_without_bitsandbytes_and_names_bf16(preflight):
    matched = [f"teacher={TEACHER}", f"tokenizer=hf:{TEACHER}"]
    report = _report(preflight, matched, architecture="aarch64", missing=("bitsandbytes",))
    (failure,) = _rows(report, preflight.FAIL)
    assert failure[1] == "bitsandbytes"
    assert "teacher_quantize=none" in failure[3] and "2 bytes/param" in failure[3]
    assert "aarch64" in failure[3]

    unquantized = _report(preflight, matched + ["teacher_quantize=none"],
                          missing=("bitsandbytes",))
    assert unquantized.failures == 0


def test_preflight_warns_that_4bit_on_aarch64_is_proven_only_by_a_load(preflight):
    matched = [f"teacher={TEACHER}", f"tokenizer=hf:{TEACHER}"]
    report = _report(preflight, matched, architecture="aarch64")
    (warning,) = _rows(report, preflight.WARN)
    assert warning[1] == "bitsandbytes" and report.failures == 0
    assert "2 bytes/param" in warning[3] and "vram_probe" in warning[3]
    assert _report(preflight, matched, architecture="x86_64").warnings == 0


def test_preflight_warns_about_an_uncached_teacher_and_a_typo_in_quantize(preflight):
    matched = [f"teacher={TEACHER}", f"tokenizer=hf:{TEACHER}"]
    assert [r[1] for r in _rows(_report(preflight, matched, cached=False), preflight.WARN)] \
        == ["teacher weights"]
    typo = _report(preflight, matched + ["teacher_quantize=4-bit"])
    assert [r[1] for r in _rows(typo, preflight.WARN)] == ["teacher quantize"]


def test_preflight_reads_the_teacher_from_set_on_the_command_line(tmp_path):
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "preflight.py"), "--device", "cpu",
         "--corpora", str(tmp_path), "--checkpoints", str(tmp_path),
         "--set", f"teacher={TEACHER}"],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert result.returncode == 1
    assert "teacher tokenizer" in result.stdout
    assert f"--set tokenizer=hf:{TEACHER}" in result.stdout
