"""The real voices, end to end: Piper's lines are speech the being's hearing takes in.

Opt in (``HBP_REAL_MODEL_TESTS=1``), with the real models on this machine: the voices that
``./hbp fetch`` made (``python -m world.voices fetch``; ``HBP_VOICES_ROOT``, default
``/srv/hbp/models/voices``) and Whisper large-v3-turbo in the Hugging Face cache (``HF_HOME``;
``scripts/fetch_models.py openai/whisper-large-v3-turbo``). Nothing is downloaded here.

For every voice of the house (the household's, anyone else's and the being's own): a line
it says is real speech (not silent, as long as words take, at the rate the worlds expect);
the encoder the being's hearing borrows (``brain/regions/frozen.py``, the preset's Whisper)
gives it features unlike silence's, and no two voices the same features for one line (they are
mostly the words: docs/voices.md); and the speech recogniser the world uses (``world/asr_host.py``) writes it
back, nearly every word right, heard at 16 kHz as the being's ear has it.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(os.environ.get("HBP_REAL_MODEL_TESTS") != "1",
                                reason="the real voices and Whisper: HBP_REAL_MODEL_TESTS=1 (see the module)")

ROOT = Path(os.environ.get("HBP_VOICES_ROOT", "/srv/hbp/models/voices"))
LINE = "Good morning! Did you sleep well?"


def _voices():
    from world.voices import Spec, being_voice, cast

    return {**cast(), "(anyone else)": Spec(), "(the being)": being_voice()}


def _synth():
    from world.voices import PiperSynthesiser, status

    found = status(ROOT)
    if not found["ok"]:
        pytest.skip(f"the voices are not fetched in {ROOT}: {found['problems'][:2]}")
    return PiperSynthesiser(ROOT, threads=2)


def _at_16k(pcm: bytes, rate: int) -> np.ndarray:
    from brain.embodiment.hearing import pcm_samples, resample

    return resample(pcm_samples(pcm), rate, 16000)


def _words(text: str):
    return re.sub(r"[^a-z' ]", " ", text.lower()).split()


def test_each_voice_of_the_house_says_real_speech_at_the_rate_the_worlds_take():
    synth = _synth()
    for who, spec in _voices().items():
        pcm, rate = synth.synthesise(LINE, spec)
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        seconds = samples.size / rate
        assert rate == round(22050 * spec.pitch), (who, rate)
        assert 0.15 * 6 <= seconds <= 0.8 * 6, (who, seconds)                    # six words
        assert float(np.sqrt(np.mean(samples ** 2))) > 0.03, who                   # not silence
        assert float(np.mean(np.abs(samples) > 0.99)) < 0.01, who                  # not clipped flat


def test_the_beings_borrowed_hearing_hears_each_voice_and_no_two_alike():
    """Whisper's features of a line differ from silence's, and two voices saying one line give
    different features. Measured here, they are mostly the words: a voice could not be told
    from another by them much above chance (docs/voices.md, "What the being's hearing makes of
    them"), so no more than this is held."""
    from brain.config import Config, apply_preset
    from brain.regions.frozen import build_encoder, specs_for

    synth = _synth()
    ear = build_encoder(specs_for(apply_preset(Config(), "small-donor"))["hearing"])

    def window(pcm, rate):
        x = _at_16k(pcm, rate)[:32000]
        return torch.from_numpy(np.pad(x, (0, 32000 - x.size)).astype(np.float32))

    voices = _voices()
    windows = [window(*synth.synthesise(LINE, spec)) for spec in voices.values()]
    frames = ear(torch.stack([*windows, torch.zeros(32000)]))["frames"].float()
    assert frames.shape[1:] == (25, 1280)
    silence, said = frames[-1], frames[:-1]
    for i in range(len(voices)):
        assert float((said[i] - silence).abs().mean()) > 0.1                       # heard, not silence
    pooled = torch.nn.functional.normalize(said.mean(1), dim=-1)
    alike = pooled @ pooled.T
    assert float(alike[~torch.eye(len(voices), dtype=torch.bool)].max()) < 0.99        # no two the same


def test_the_speech_recogniser_writes_each_voice_back():
    """Each line written back with at most one word in four wrong, and nearly every word right
    over all of them (a voice's take differs each time it is made; one take once had "put"
    heard as "print")."""
    from world.asr_host import Transcriber, WhisperRecognizer
    from world.voices import wav_bytes

    synth = _synth()
    host = Transcriber(WhisperRecognizer.load("openai/whisper-large-v3-turbo", "cpu").segments,
                       log=lambda line: None)
    lines = {"Marit": "The tomatoes are coming along.", "Tobias": "Do you want to play ball?",
             "Ingrid": "Everything has its place.", "Nora": "Shall we put a film on later?",
             "(anyone else)": "I came by to drop off a parcel.", "(the being)": "I can hear you now."}
    voices = _voices()
    wrong = said = 0
    for who, text in lines.items():
        pcm, rate = synth.synthesise(text, voices[who])
        at16 = (np.clip(_at_16k(pcm, rate), -1, 1) * 32767).astype("<i2").tobytes()
        boundary = "----hbp"
        body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"l.wav\"\r\n"
                f"Content-Type: audio/wav\r\n\r\n").encode() + wav_bytes((at16, 16000)) + \
            f"\r\n--{boundary}--\r\n".encode()
        reply = host.handle("127.0.0.1", "POST", "/v1/audio/transcriptions",
                            f"multipart/form-data; boundary={boundary}", body)
        heard = json.loads(reply.body)["text"]
        errors = _distance(_words(text), _words(heard))
        assert errors <= len(_words(text)) / 4, (who, text, heard)
        wrong, said = wrong + errors, said + len(_words(text))
    assert wrong / said <= 0.1, wrong / said


def _distance(said, heard) -> int:
    """Words to change, add or drop to turn ``heard`` into ``said`` (the word error count)."""
    row = list(range(len(heard) + 1))
    for i, word in enumerate(said, 1):
        prev, row[0] = row[0], i
        for j, other in enumerate(heard, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (word != other))
    return row[-1]


def test_own_voice_recognition_runs_on_the_real_voices():
    """The measure with the real voices (the being's own and Marit's): it runs, by ear alone,
    and says what carries it, beside the double, where only its efference copy could."""
    from brain.brain import Brain
    from brain.eval.own_voice import live, lines, recognition
    from test_embodiment import tiny

    synth = _synth()
    cfg = tiny("text,hearing,scene")
    torch.manual_seed(0)
    model = Brain(cfg)
    for double in (False, True):
        result = recognition(model, cfg, live(cfg, synthesiser=synth, double=double))
        assert result.get("pathways"), result
        assert result["double"] == double and result["carried_by"]
        print("\n".join(lines(result)))
