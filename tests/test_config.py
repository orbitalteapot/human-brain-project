"""Config: the architecture description that checkpoints are rebuilt from."""

from __future__ import annotations

import dataclasses

import pytest

from brain.config import Config, apply_overrides, read_config_sidecar, write_config_sidecar


def test_sidecar_round_trip_preserves_the_architecture(tmp_path):
    """Resuming a run rebuilds the model from this file; drift here corrupts a run."""
    cfg = dataclasses.replace(Config(), model_dim=768, transformer_layers=4, mel_bins=64)
    checkpoint = tmp_path / "brain.pt"
    write_config_sidecar(cfg, checkpoint)
    assert read_config_sidecar(checkpoint) == cfg


def test_missing_sidecar_reads_as_none(tmp_path):
    assert read_config_sidecar(tmp_path / "absent.pt") is None


def test_unknown_sidecar_fields_are_ignored(tmp_path):
    """An older checkpoint must still load after fields are added or removed."""
    checkpoint = tmp_path / "brain.pt"
    write_config_sidecar(Config(), checkpoint)
    path = checkpoint.with_suffix(checkpoint.suffix + ".config.json")
    path.write_text(path.read_text().replace("{", '{"retired_field": 1,', 1))
    assert read_config_sidecar(checkpoint) is not None


def test_overrides_are_typed_by_field():
    cfg = apply_overrides(
        Config(), ["model_dim=768", "gradient_checkpointing=false", "learning_rate=3e-4"]
    )
    assert cfg.model_dim == 768 and isinstance(cfg.model_dim, int)
    assert cfg.gradient_checkpointing is False
    assert cfg.learning_rate == pytest.approx(3e-4)


def test_unknown_override_is_rejected():
    with pytest.raises(SystemExit, match="Unknown or malformed"):
        apply_overrides(Config(), ["not_a_field=1"])


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"image_size": 113}, "divisible by patch_size"),
        ({"model_dim": 1000, "transformer_heads": 16}, "divisible by transformer_heads"),
        ({"mel_win_length": 1024, "mel_n_fft": 512}, "cannot exceed mel_n_fft"),
        ({"mel_fmax": 20_000.0}, "Nyquist"),
    ],
)
def test_invalid_geometry_is_caught_at_construction(changes, message):
    """Better a clear error here than a shape mismatch 40 minutes into training."""
    with pytest.raises(ValueError, match=message):
        dataclasses.replace(Config(), **changes)


def test_model_dim_must_suit_two_dimensional_positions():
    """sincos_2d_position splits the dimension four ways; the check belongs up front."""
    with pytest.raises(ValueError, match="divisible by 4"):
        dataclasses.replace(Config(), model_dim=1026, transformer_heads=6)


def test_derived_audio_geometry():
    cfg = Config()
    assert cfg.audio_samples == int(cfg.sample_rate * cfg.window_seconds)
    assert cfg.mel_frames == cfg.audio_samples // cfg.mel_hop + 1
    assert cfg.patch_count == cfg.patches_per_side**2
    assert cfg.patch_pixels == 3 * cfg.patch_size**2


def test_defaults_are_self_consistent():
    Config()  # __post_init__ raises if the shipped defaults ever stop agreeing
