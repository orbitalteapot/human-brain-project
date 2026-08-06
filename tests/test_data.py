"""The corpora: media windows, reading material, transcribed speech, and the mix."""

from __future__ import annotations

import numpy as np
import pytest
from torch.utils.data import DataLoader

from brain.data import (
    ByteTokenizer,
    MediaWindowDataset,
    MixedCorpusSampler,
    SpeechCorpusDataset,
    TextCorpusDataset,
    decode_media_windows,
    decode_text_window,
    load_transcript,
    scan_speech,
)


# --------------------------------------------------------------------------- media
def test_transcript_sidecar_is_found_and_parsed(video_file):
    segments = load_transcript(video_file)
    assert len(segments) == 3
    assert segments[0][2] == "a red bar moves across"


def test_windows_are_consecutive_and_correctly_shaped(cfg, video_file):
    windows = list(decode_media_windows(video_file, cfg))
    assert len(windows) >= 3

    starts = [w["start"] for w in windows]
    assert starts == sorted(starts), "windows must arrive in order — prediction depends on it"
    assert all(
        b - a == pytest.approx(cfg.window_seconds) for a, b in zip(starts, starts[1:])
    )

    first = windows[0]
    assert first["video"].shape == (cfg.video_frames, 3, cfg.image_size, cfg.image_size)
    assert first["audio"].shape == (cfg.audio_samples,)
    assert 0.0 <= first["video"].min() and first["video"].max() <= 1.0


def test_transcript_lands_in_the_window_it_was_spoken_in(cfg, video_file):
    windows = list(decode_media_windows(video_file, cfg))
    assert "red bar" in windows[0]["text"]
    assert "blue stripe" in windows[1]["text"]


def test_audio_and_text_presence_flags(cfg, video_file):
    windows = list(decode_media_windows(video_file, cfg))
    assert all(w["audio_present"] for w in windows)
    assert windows[0]["text_present"]


def test_video_frames_change_over_time(cfg, video_file):
    """The bar moves; if frames were identical the slot dynamics loss would be vacuous."""
    window = next(iter(decode_media_windows(video_file, cfg)))
    assert float(np.abs(window["video"][0] - window["video"][-1]).max()) > 0.01


def test_frames_are_square_without_squashing(cfg, video_file):
    """A 16:9 source is center-cropped, not distorted — object shape must not depend
    on the aspect ratio of whatever recorded it."""
    window = next(iter(decode_media_windows(video_file, cfg)))
    frame = window["video"][0]
    assert frame.shape[1] == frame.shape[2] == cfg.image_size
    # The static horizontal stripe survives a center crop; a squash would move it.
    rows = frame[2].mean(axis=1)
    assert int(rows.argmax()) == pytest.approx(cfg.image_size // 2, abs=8)


def test_dataset_yields_sequences_for_truncated_bptt(cfg, video_file):
    dataset = MediaWindowDataset(video_file, cfg, sequence_length=3, repeat=False)
    sample = next(iter(dataset))
    assert sample["video"].shape == (3, cfg.video_frames, 3, cfg.image_size, cfg.image_size)
    assert sample["audio"].shape == (3, cfg.audio_samples)
    assert sample["text"].shape == (3, cfg.text_tokens)
    assert sample["sensors"].shape == (3, cfg.sensor_dim)
    assert sample["audio_present"].shape == (3,)


def test_sequence_text_survives_the_round_trip(cfg, video_file):
    sample = next(iter(MediaWindowDataset(video_file, cfg, sequence_length=2, repeat=False)))
    assert "red bar" in ByteTokenizer.decode(sample["text"][0].tolist())


def test_partial_trailing_sequence_is_dropped(cfg, video_file):
    """Padding it would teach the world model that experience stops at random points."""
    total = len(list(decode_media_windows(video_file, cfg)))
    dataset = MediaWindowDataset(video_file, cfg, sequence_length=3, repeat=False)
    assert len(list(dataset)) == total // 3


def test_unreadable_media_is_skipped_not_fatal(cfg, tmp_path):
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"this is not a video")
    assert list(decode_media_windows(broken, cfg)) == []


def test_empty_corpus_fails_loudly(cfg, tmp_path):
    with pytest.raises(FileNotFoundError):
        MediaWindowDataset(tmp_path, cfg)


# ---------------------------------------------------------------------------- text
def test_text_windows_are_shaped_for_the_sequence_trainer(cfg, text_dir):
    sample = next(iter(TextCorpusDataset(text_dir, cfg, sequence_length=4)))
    assert sample["text"].shape == (4, cfg.text_tokens)
    assert sample["source"] == "text"


def test_prose_is_contiguous_across_row_boundaries(cfg, text_dir):
    """Rows are consecutive, so flattening gives unbroken prose and memory can carry."""
    sample = next(iter(TextCorpusDataset(text_dir, cfg, sequence_length=4)))
    flat = decode_text_window(sample["text"])
    assert len(flat) == 4 * cfg.text_tokens
    assert "the quick brown fox" in flat
    # The seam between row 0 and row 1 must not be a break in the sentence.
    seam = flat[cfg.text_tokens - 10 : cfg.text_tokens + 10]
    assert "\x00" not in seam and len(seam) == 20


def test_text_never_contains_padding(cfg, text_dir):
    """Partial windows are dropped rather than padded, so PAD never appears mid-prose."""
    sample = next(iter(TextCorpusDataset(text_dir, cfg, sequence_length=2)))
    assert (sample["text"] != ByteTokenizer.PAD).all()


# -------------------------------------------------------------------------- speech
def test_ljspeech_layout_is_detected(speech_dir):
    utterances = scan_speech(speech_dir)
    assert len(utterances) == 4
    assert {u.text for u in utterances} == {
        "hello world",
        "the fox jumps",
        "she sells sea shells",
        "a b c",
    }


def test_transcripts_are_lowercased(speech_dir):
    """LibriSpeech ships uppercase; spending the byte vocabulary twice would be waste."""
    assert all(u.text == u.text.lower() for u in scan_speech(speech_dir))


def test_speech_samples_carry_true_lengths_for_ctc(cfg, speech_dir):
    sample = next(iter(SpeechCorpusDataset(speech_dir, cfg, repeat=False)))
    assert sample["audio"].ndim == 1
    assert int(sample["audio_length"]) == sample["audio"].numel()
    assert 0 < int(sample["text_length"]) <= cfg.text_tokens


def test_audio_is_resampled_to_the_brain_rate(cfg, speech_dir):
    """Fixtures are 22.05 kHz; the brain hears 16 kHz. One second must stay one second."""
    sample = next(iter(SpeechCorpusDataset(speech_dir, cfg, repeat=False)))
    assert int(sample["audio_length"]) == pytest.approx(cfg.sample_rate, rel=0.05)


def test_collate_pads_to_the_batch_not_the_ceiling(cfg, speech_dir):
    loader = DataLoader(
        SpeechCorpusDataset(speech_dir, cfg, repeat=False),
        batch_size=4,
        collate_fn=SpeechCorpusDataset.collate,
    )
    batch = next(iter(loader))
    longest = int(batch["audio_length"].max())
    assert batch["audio"].shape == (4, longest)
    # Far below the 16 s ceiling these utterances would otherwise pad to.
    assert longest < cfg.sample_rate * 16


def test_collate_zero_pads_the_short_rows(cfg, speech_dir):
    loader = DataLoader(
        SpeechCorpusDataset(speech_dir, cfg, repeat=False),
        batch_size=4,
        collate_fn=SpeechCorpusDataset.collate,
    )
    batch = next(iter(loader))
    shortest = int(batch["audio_length"].min())
    row = int(batch["audio_length"].argmin())
    assert float(batch["audio"][row, shortest:].abs().sum()) == 0.0


def test_overlong_utterances_are_skipped(cfg, speech_dir):
    """Cropping audio while keeping the transcript hands CTC an impossible alignment."""
    dataset = SpeechCorpusDataset(speech_dir, cfg, max_seconds=1.2, repeat=False)
    assert len(list(dataset)) < len(dataset.utterances)


# --------------------------------------------------------------------------- mixed
def _loaders(cfg, video_file, text_dir, speech_dir):
    return {
        "media": DataLoader(MediaWindowDataset(video_file, cfg, sequence_length=2), batch_size=2),
        "text": DataLoader(TextCorpusDataset(text_dir, cfg, sequence_length=2), batch_size=2),
        "speech": DataLoader(
            SpeechCorpusDataset(speech_dir, cfg), batch_size=2,
            collate_fn=SpeechCorpusDataset.collate,
        ),
    }


def test_zero_weighted_corpus_is_never_drawn(cfg, video_file, text_dir, speech_dir):
    """During the perception stage the being must not be reading at all."""
    sampler = MixedCorpusSampler(
        _loaders(cfg, video_file, text_dir, speech_dir),
        {"media": 1.0, "speech": 1.0, "text": 0.0},
    )
    seen = set()
    iterator = iter(sampler)
    for _ in range(30):
        seen.add(next(iterator)[0])
    assert "text" not in seen
    assert seen == {"media", "speech"}


def test_weights_are_honoured_in_proportion(cfg, video_file, text_dir, speech_dir):
    sampler = MixedCorpusSampler(
        _loaders(cfg, video_file, text_dir, speech_dir),
        {"media": 0.0, "speech": 0.0, "text": 1.0},
        seed=0,
    )
    iterator = iter(sampler)
    assert {next(iterator)[0] for _ in range(10)} == {"text"}


def test_callable_weights_let_the_curriculum_shift_the_diet(
    cfg, video_file, text_dir, speech_dir
):
    age = {"value": 0.0}
    sampler = MixedCorpusSampler(
        _loaders(cfg, video_file, text_dir, speech_dir),
        lambda: {"media": 1.0 - age["value"], "text": age["value"], "speech": 0.0},
        seed=0,
    )
    iterator = iter(sampler)

    age["value"] = 0.0
    infant = [next(iterator)[0] for _ in range(15)]
    age["value"] = 1.0
    adolescent = [next(iterator)[0] for _ in range(15)]

    assert set(infant) == {"media"}
    assert set(adolescent) == {"text"}


def test_batches_are_tagged_with_their_source(cfg, video_file, text_dir, speech_dir):
    sampler = MixedCorpusSampler(
        _loaders(cfg, video_file, text_dir, speech_dir), {"text": 1.0}
    )
    source, batch = next(iter(sampler))
    assert source == "text"
    assert batch["source"] == "text"
    assert batch["text"].shape == (2, 2, cfg.text_tokens)


def test_all_zero_weights_is_an_error_not_a_hang(cfg, video_file, text_dir, speech_dir):
    sampler = MixedCorpusSampler(
        _loaders(cfg, video_file, text_dir, speech_dir), {"media": 0.0}
    )
    with pytest.raises(ValueError, match="positive weight"):
        next(iter(sampler))
