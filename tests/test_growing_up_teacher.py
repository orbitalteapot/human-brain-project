"""Smarter, not only bigger: the teacher grows with the hardware (docs/growing-up.md).

* the family's chat models, as their repositories publish them, and the largest that fits the
  memory a machine gives the teacher;
* on a trip, the rented machine's teacher is named in the environment and never written into
  the brain's config;
* a teacher served by llama.cpp (``brain/llama_teacher.py``): its targets made from the
  server's hidden states and the GGUF's head, its vocabulary checked token by token, a server
  away costing a step its distillation only.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest
import torch

from brain import teachers
from brain.llama_teacher import GGUFVocabulary, LlamaTeacherCore, OutputHead, vocabulary_matches


# ------------------------------------------------------------------ the family
def test_the_largest_teacher_that_fits_grows_with_the_memory_given():
    sizes = [teachers.resident_gb(m) for m in teachers.FAMILY if not m.experts]
    assert sizes == sorted(sizes)
    assert teachers.largest_teacher(4.0) is None
    assert teachers.largest_teacher(12.0).name == "Qwen/Qwen3.5-9B"
    assert teachers.largest_teacher(32.0).name == "Qwen/Qwen3.5-27B"
    assert teachers.largest_teacher(32.0, beside_gb=14.0).name == "Qwen/Qwen3.5-9B"
    assert teachers.largest_teacher(80.0, quantize="none").name == "Qwen/Qwen3.5-27B"
    assert all(not m.experts for m in [teachers.largest_teacher(g) for g in (12, 24, 48, 96, 200)] if m)
    choice = teachers.for_hardware(32.0)
    assert choice.name == "remote:auto:Qwen/Qwen3.5-27B" and choice.tokenizer() == "hf:Qwen/Qwen3.5-27B"
    assert teachers.member("remote:pc:Qwen/Qwen3.5-9B").name == "Qwen/Qwen3.5-9B"


def test_a_trips_teacher_is_in_its_environment_never_in_its_config(monkeypatch):
    from brain.trip import trip_teacher
    from brain.training import TEACHER_HERE, TEACHER_HERE_GB

    env, said = trip_teacher("auto", gpu_gb=80.0)
    assert env == {TEACHER_HERE: "Qwen/Qwen3.5-27B", TEACHER_HERE_GB: "24.0"} and "27B" in said
    assert trip_teacher("home")[0] == {} and trip_teacher("auto", gpu_gb=0.0)[0] == {}
    seen = {}

    def load(cls, spec):
        seen["spec"] = spec
        return cls(spec)
    from brain import teacher as module

    monkeypatch.setattr(module.LanguageTeacher, "load", classmethod(load))
    monkeypatch.setenv(TEACHER_HERE, "Qwen/Qwen3.5-27B")
    monkeypatch.setenv(TEACHER_HERE_GB, "24.0")
    import dataclasses

    from brain.brain import Brain
    from brain.config import Config
    from brain.curriculum import Curriculum
    from brain.training import LifespanTrainer

    cfg = dataclasses.replace(Config(), model_dim=64, transformer_heads=4, memory_dim=96, transformer_layers=1,
                              frame_encoder_layers=1, temporal_encoder_layers=1, auditory_layers=1,
                              text_encoder_layers=1, language_production_layers=1, narrative_layers=1,
                              video_frames=2, num_object_slots=3, workspace_audio_tokens=4,
                              workspace_text_tokens=4, workspace_memory_tokens=2, text_tokens=32,
                              param_dtype="fp32", teacher="remote:auto:Qwen/Qwen3.5-9B")
    trainer = LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=5, curriculum=Curriculum(cfg))
    assert seen["spec"].name == "Qwen/Qwen3.5-27B" and seen["spec"].max_resident_gb == 24.0
    assert trainer.cfg.teacher == "remote:auto:Qwen/Qwen3.5-9B"


# ------------------------------------------------------------------ llama.cpp
class Brainish:
    """A brain's tokenizer as the check reads it: its vocabulary, one token of its own added."""

    def __init__(self, tokens, extra=None):
        self.vocab = {t: i for i, t in enumerate(tokens)}
        if extra:
            self.vocab[extra] = len(tokens) + 1
        self.vocab_size = max(self.vocab.values()) + 1

    def get_vocab(self):
        return dict(self.vocab)


def test_the_vocabulary_is_checked_token_by_token_and_the_brains_own_are_left_alone():
    gguf = ["a", "b", "c", "<think>", "[PAD4]", "[PAD5]"]
    same, why = vocabulary_matches(gguf, Brainish(gguf[:4], extra="<|vision|>"))
    assert same, why
    wrong, why = vocabulary_matches(gguf, Brainish(["a", "c", "b", "<think>"]))
    assert not wrong and "2 of" in why
    vocabulary = GGUFVocabulary(gguf)
    assert vocabulary.vocab_size == 6 and vocabulary.get_vocab()["c"] == 2


def head(vocabulary=12, hidden=8, seed=0):
    made = OutputHead.__new__(OutputHead)
    made.weight = torch.randn(vocabulary, hidden, generator=torch.Generator().manual_seed(seed)).half()
    made.tokens = [f"t{i}" for i in range(vocabulary)]
    made.tied, made.kind = False, "F16"
    return made


def serve(hidden=8, down=False):
    """An embedding server: each id's hidden state is a fixed function of the id."""
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802 - the http.server name
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if down:
                self.send_response(503)
                self.end_headers()
                return
            rows = [[float(np.sin(i * (j + 1))) for j in range(hidden)] for i in body["content"]]
            data = json.dumps([{"index": 0, "embedding": rows}]).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass
    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@pytest.mark.parametrize("down", [False, True])
def test_a_llama_teacher_makes_the_servers_distribution_from_its_hidden_states(down):
    server = serve(down=down)
    try:
        core = LlamaTeacherCore.__new__(LlamaTeacherCore)
        core.url, core.path, core.name = f"http://127.0.0.1:{server.server_port}", "x.gguf", "llama:test"
        core.head, core.mismatch, core._away_since = head(), "", None
        core.tokenizer = Brainish(core.head.tokens)
        core.positions, core.seconds = 0, 0.0
        import concurrent.futures

        core._pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        core._lock = threading.Lock()
        tokens = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
        out = core.wait(core.request(tokens, k=4, temperature=2.0))
        if down:
            assert out is None and core._away_since is not None
            return
        assert out["indices"].shape == (2, 4, 4) and out["probabilities"].shape == (2, 4, 4)
        assert torch.allclose(out["probabilities"].sum(-1), torch.ones(2, 4), atol=1e-5)
        hidden = torch.tensor([[float(np.sin(5 * (j + 1))) for j in range(8)]])
        logits = hidden @ core.head.weight.float().T
        assert int(out["indices"][1, 0, 0]) == int(logits.argmax())
        assert core.agrees(Brainish(core.head.tokens)) and not core.agrees(Brainish(core.head.tokens[::-1]))
    finally:
        server.shutdown()
