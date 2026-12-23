"""The teacher loads on the machine it is meant for, or says exactly why not.

The owner's machine is aarch64, where bitsandbytes — the library behind 4-bit weights —
has historically had no wheel. If a failed 4-bit load meant no teacher, the brain would
spend months learning language from the corpus alone. These tests pin down the
fallback chain that prevents that, and the two things it must never do: fall back in
silence, or fall back into memory the brain needs.

Nothing here touches the network or a GPU. ``AutoModelForCausalLM.from_pretrained``,
the tokenizer, the config lookup and the bitsandbytes import are all stood in for by
``Hub``, which builds a tiny model whose "quantized" weights are stored the way
bitsandbytes stores them — packed bytes, with scales hung off the weight — so the
memory measurement is exercised on the layout it will meet for real.
"""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import transformers

from brain.core.backend import (
    GB, CoreSpec, CoreTooLarge, OpenCore, build_core, estimate_footprint, resident_bytes,
)
from brain.core.tokenizer import HFTokenizer
from brain.teacher import LanguageTeacher, TeacherSpec

VOCAB, HIDDEN, BODY = 50, 16, 256
NAME = "fake/teacher"


class FakeTokenizer:
    vocab_size = VOCAB
    eos_id = 1
    pad_id = 0
    added_tokens = 0

    def encode(self, text, add_eos=False):
        return [2, 3, 4]

    def decode(self, ids):
        return "a reply"


class FakeCausalLM(nn.Module):
    """Just enough of a transformers causal LM: an embedding, a body, a head, a buffer.

    The body is the only layer bitsandbytes would quantize — it leaves the output head
    alone — which is what makes the estimate and the measurement disagree in the
    right places.
    """

    def __init__(self, dtype: torch.dtype = torch.float32, broken: bool = False):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=HIDDEN, max_position_embeddings=64)
        self.embed_tokens = nn.Embedding(VOCAB, HIDDEN)
        self.body = nn.Linear(HIDDEN, BODY, bias=False)
        self.lm_head = nn.Linear(HIDDEN, VOCAB, bias=False)
        self.register_buffer("inv_freq", torch.ones(HIDDEN // 2))
        self.to(dtype)
        self.broken = broken

    def get_input_embeddings(self):
        return self.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids=None, inputs_embeds=None, attention_mask=None, **_):
        hidden = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        logits = self.lm_head(hidden).float()
        if self.broken:      # loads fine, computes garbage — a kernel for the wrong GPU
            logits = logits * float("nan")
        return SimpleNamespace(logits=logits)


CODE = torch.linspace(-1, 1, 16)        # the NF4 code book, shared by every weight


def quantized(model: FakeCausalLM, quantization: str) -> FakeCausalLM:
    """Store the body the way bitsandbytes would, scales beside the weight."""
    count = model.body.weight.numel()
    if quantization == "4bit":
        weight = nn.Parameter(torch.zeros(count // 2, 1, dtype=torch.uint8), requires_grad=False)
        weight.quant_state = SimpleNamespace(
            absmax=torch.ones(count // 64, dtype=torch.uint8), code=CODE, blocksize=64,
            state2=SimpleNamespace(absmax=torch.ones(count // (64 * 256) + 1), code=CODE),
        )
    else:
        weight = nn.Parameter(torch.zeros(BODY, HIDDEN, dtype=torch.int8), requires_grad=False)
        weight.SCB = torch.ones(BODY)
    model.body.weight = weight
    return model


class Hub:
    """Stands in for the Hugging Face hub, the tokenizer, and bitsandbytes."""

    def __init__(self, monkeypatch):
        self.monkeypatch = monkeypatch
        self.calls = []          # the format of every from_pretrained call, in order
        self.fail = {}           # format -> exception from_pretrained raises
        self.broken = set()      # formats that load but produce NaN
        monkeypatch.setattr(HFTokenizer, "load", staticmethod(lambda name: FakeTokenizer()))
        auto = transformers.AutoModelForCausalLM
        monkeypatch.setattr(auto, "from_pretrained", staticmethod(self.from_pretrained))
        monkeypatch.setattr(auto, "from_config", staticmethod(lambda config, **_: FakeCausalLM()))
        monkeypatch.setattr(transformers.AutoConfig, "from_pretrained",
                            staticmethod(lambda name, **_: SimpleNamespace(name=name)))
        self.bitsandbytes(importable=True)

    def bitsandbytes(self, importable: bool) -> None:
        module = types.ModuleType("bitsandbytes") if importable else None
        self.monkeypatch.setitem(sys.modules, "bitsandbytes", module)   # None: import fails

    def no_config(self) -> None:
        def missing(name, **_):
            raise OSError(f"{name} has no config.json")
        self.monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", staticmethod(missing))

    def from_pretrained(self, name, **kwargs):
        config = kwargs.get("quantization_config")
        quantization = (
            "4bit" if config is not None and config.load_in_4bit
            else "8bit" if config is not None and config.load_in_8bit
            else "none"
        )
        self.calls.append(quantization)
        if quantization in self.fail:
            raise self.fail[quantization]
        model = FakeCausalLM(kwargs["dtype"], broken=quantization in self.broken)
        return model if quantization == "none" else quantized(model, quantization)


@pytest.fixture
def hub(monkeypatch) -> Hub:
    return Hub(monkeypatch)


def fallback_lines(out: str):
    return [line for line in out.splitlines() if "Falling back" in line]


# --------------------------------------------------------------- what loads
def test_four_bit_that_works_is_what_is_used(hub, capsys):
    teacher = LanguageTeacher.load(TeacherSpec(name=NAME))
    out = capsys.readouterr().out
    assert teacher.ready and teacher.quantization == "4bit"
    assert hub.calls == ["4bit"]
    assert not fallback_lines(out) and teacher.core.downgrades == []
    # Said once, and in what it is rather than what was asked.
    assert out.count(f"Teacher {NAME}:") == 1 and "4-bit NF4" in out
    assert "asked for" not in out


def test_without_bitsandbytes_it_falls_back_and_says_why(hub, capsys):
    hub.bitsandbytes(importable=False)
    teacher = LanguageTeacher.load(TeacherSpec(name=NAME))
    out = capsys.readouterr().out
    assert teacher.ready and teacher.quantization == "none"
    # 8-bit needs the same library: skipped in the same breath, not tried and failed.
    assert hub.calls == ["none"]
    [line] = fallback_lines(out)
    assert "bitsandbytes will not import" in line and "8-bit" in line and "it too" in line
    assert "GB" in line                                  # what the fallback costs
    assert "asked for 4bit" in out and out.count(f"Teacher {NAME}:") == 1
    # And it teaches: the fallback is a real teacher, not a placeholder.
    assert teacher.logits(torch.tensor([[2, 3]])).shape == (1, 2, VOCAB)
    assert teacher.targets(torch.tensor([[2, 3, 4]]), k=5)["indices"].shape == (1, 3, 5)


def test_a_library_that_imports_but_fails_costs_one_step_not_two(hub, capsys):
    hub.fail["4bit"] = RuntimeError("no kernel image is available for execution on the device")
    teacher = LanguageTeacher.load(TeacherSpec(name=NAME))
    out = capsys.readouterr().out
    assert teacher.quantization == "8bit" and hub.calls == ["4bit", "8bit"]
    [line] = fallback_lines(out)
    assert "no kernel image" in line and "8-bit LLM.int8" in line


def test_a_model_that_loads_but_cannot_compute_is_caught_at_load(hub, capsys):
    hub.broken.add("4bit")
    teacher = LanguageTeacher.load(TeacherSpec(name=NAME))
    assert teacher.quantization == "8bit" and hub.calls == ["4bit", "8bit"]
    assert "non-finite" in capsys.readouterr().out


def test_one_line_for_every_step_down(hub, capsys):
    hub.fail["4bit"] = RuntimeError("no kernel image")
    hub.fail["8bit"] = RuntimeError("int8 matmul unsupported")
    teacher = LanguageTeacher.load(TeacherSpec(name=NAME))
    lines = fallback_lines(capsys.readouterr().out)
    assert teacher.quantization == "none" and hub.calls == ["4bit", "8bit", "none"]
    assert len(lines) == 2
    assert "no kernel image" in lines[0] and "int8 matmul unsupported" in lines[1]
    assert len(teacher.core.downgrades) == 2


def test_when_nothing_loads_every_reason_is_given(hub, capsys):
    hub.fail.update({"4bit": RuntimeError("no kernel image"),
                     "8bit": RuntimeError("int8 matmul unsupported"),
                     "none": OSError("weights are missing")})
    teacher = LanguageTeacher.load(TeacherSpec(name=NAME))
    out = capsys.readouterr().out
    assert not teacher.ready
    assert all(reason in out for reason in
               ("no kernel image", "int8 matmul unsupported", "weights are missing"))


def test_running_out_of_memory_never_falls_back_to_something_bigger(hub, capsys):
    hub.fail["4bit"] = torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")
    teacher = LanguageTeacher.load(TeacherSpec(name=NAME))
    out = capsys.readouterr().out
    assert not teacher.ready and hub.calls == ["4bit"]
    assert "larger" in out and not fallback_lines(out)


def test_asking_for_no_quantization_needs_no_quantization_library(hub, capsys):
    hub.bitsandbytes(importable=False)
    core = build_core(CoreSpec(kind="open", name=NAME, quantize="none"))
    assert core.quantization == "none" and hub.calls == ["none"]
    assert not fallback_lines(capsys.readouterr().out)


def test_an_unknown_format_is_refused_rather_than_loaded_unquantized():
    with pytest.raises(ValueError, match="quantization"):
        CoreSpec(kind="open", name=NAME, quantize="nf4")


# ------------------------------------------------------------------- the cap
# The fake is tiny, so the caps are a few kilobytes: between its 4-bit size (~8 KB)
# and its unquantized size (~23 KB) is the whole interesting range.
BETWEEN = 12_000 / GB


def test_a_fallback_over_the_cap_is_refused_before_it_is_loaded(hub, capsys):
    hub.bitsandbytes(importable=False)
    teacher = LanguageTeacher.load(TeacherSpec(name=NAME, max_resident_gb=BETWEEN))
    out = capsys.readouterr().out
    assert not teacher.ready
    assert hub.calls == []                       # not a byte allocated to find out
    assert "refused" in out and "cap" in out and "bitsandbytes will not import" in out
    assert not fallback_lines(out)               # never announced a fallback it then refused


def test_the_format_asked_for_is_held_to_the_cap_too(hub, capsys):
    teacher = LanguageTeacher.load(TeacherSpec(name=NAME, max_resident_gb=1_000 / GB))
    out = capsys.readouterr().out
    assert not teacher.ready and hub.calls == []
    assert "4-bit NF4" in out and "fallback after" not in out


def test_a_fallback_under_the_cap_goes_through(hub):
    hub.bitsandbytes(importable=False)
    teacher = LanguageTeacher.load(TeacherSpec(name=NAME, max_resident_gb=1.0))
    assert teacher.ready and teacher.quantization == "none"


def test_without_an_estimate_the_cap_holds_against_the_measurement(hub, capsys):
    hub.bitsandbytes(importable=False)
    hub.no_config()
    with pytest.raises(CoreTooLarge, match="measured"):
        build_core(CoreSpec(kind="open", name=NAME, quantize="4bit", max_resident_gb=BETWEEN))
    assert hub.calls == ["none"]                 # it had to load to know
    assert "cannot be estimated" in capsys.readouterr().out


# ---------------------------------------------------------- resident memory
def test_resident_bytes_are_measured_from_the_loaded_tensors(hub):
    teacher = LanguageTeacher.load(TeacherSpec(name=NAME))
    core, model = teacher.core, teacher.core.model
    body = model.body.weight
    state = body.quant_state
    assert body.numel() == HIDDEN * BODY // 2    # packed: two weights a byte
    expected = (
        model.embed_tokens.weight.nbytes + model.lm_head.weight.nbytes + body.nbytes
        + state.absmax.nbytes + state.state2.absmax.nbytes
        + CODE.nbytes                            # one code book, however many hold it
        + model.inv_freq.nbytes
    )
    assert core.resident_bytes == expected
    assert teacher.resident_gb == pytest.approx(expected / GB)
    assert f"{expected / GB:.1f} GB resident" in teacher.describe()


def test_eight_bit_scales_are_counted_beside_the_weight(hub):
    core = build_core(CoreSpec(kind="open", name=NAME, quantize="8bit"))
    model = core.model
    expected = (
        model.embed_tokens.weight.nbytes + model.lm_head.weight.nbytes
        + model.body.weight.nbytes + model.body.weight.SCB.nbytes + model.inv_freq.nbytes
    )
    assert core.quantization == "8bit" and core.resident_bytes == expected


def test_shared_memory_counts_once_and_offloaded_memory_not_at_all():
    model = FakeCausalLM()
    model.lm_head.weight = model.embed_tokens.weight                  # tied
    model.register_buffer("on_disk", torch.empty(10_000, device="meta"))
    expected = (model.embed_tokens.weight.nbytes + model.body.weight.nbytes
                + model.inv_freq.nbytes)
    assert resident_bytes(model) == expected


def test_the_estimate_matches_what_loading_then_measures(hub):
    core = build_core(CoreSpec(kind="open", name=NAME, quantize="none"))
    footprint = estimate_footprint(NAME)
    assert footprint.quantizable == HIDDEN * BODY            # the head is left alone
    assert footprint.parameters == 2 * VOCAB * HIDDEN + HIDDEN * BODY
    buffers = core.model.inv_freq.nbytes                      # the estimate counts weights
    assert footprint.bytes("none", core.dtype.itemsize) + buffers == core.resident_bytes
    assert footprint.bytes("4bit", 4) < footprint.bytes("8bit", 4) < footprint.bytes("none", 4)


def test_offloading_is_part_of_the_description():
    model = FakeCausalLM()
    model.hf_device_map = {"embed_tokens": 0, "body": "cpu", "lm_head": 0}
    core = OpenCore(model, FakeTokenizer(), quantization="none", requested="4bit")
    text = core.describe()
    assert "asked for 4bit" in text and "offloaded to cpu" in text


# ------------------------------------------------- the same token space, really
class Vocabulary:
    """A transformers-style tokenizer: only ``get_vocab`` matters here."""

    def __init__(self, tokens):
        self._vocab = {token: index for index, token in enumerate(tokens)}
        self.vocab_size = len(tokens)

    def get_vocab(self):
        return dict(self._vocab)


def wrapped(tokens):
    """The way the data pipeline holds an hf: tokenizer: adapter -> HFTokenizer -> backend."""
    return SimpleNamespace(vocab_size=len(tokens),
                           _inner=SimpleNamespace(vocab_size=len(tokens), _backend=Vocabulary(tokens)))


def teacher_speaking(tokens) -> LanguageTeacher:
    teacher = LanguageTeacher(TeacherSpec(name=NAME))
    teacher.core, teacher.tokenizer = FakeCausalLM(), SimpleNamespace(
        vocab_size=len(tokens), _backend=Vocabulary(tokens))
    return teacher


def test_a_vocabulary_of_the_same_size_but_other_tokens_is_refused(capsys):
    teacher = teacher_speaking(["<s>", "the", "cat", "sat"])
    same = wrapped(["<s>", "the", "cat", "sat"])
    permuted = wrapped(["<s>", "cat", "the", "sat"])       # same size, same tokens, other ids
    other = wrapped(["<s>", "le", "chat", "assis"])
    assert teacher.agrees_with(same)
    assert not teacher.agrees_with(permuted)
    assert not teacher.agrees_with(other)
    # The size-only form still answers, and is exactly as weak as documented.
    assert teacher.agrees_with(4) and not teacher.agrees_with(5)


def test_a_vocabulary_that_cannot_be_read_is_not_trusted(capsys):
    teacher = teacher_speaking(["<s>", "the", "cat", "sat"])
    opaque = SimpleNamespace(vocab_size=4)
    assert not teacher.agrees_with(opaque)
    assert "cannot be shown to be the same" in capsys.readouterr().out
    assert not teacher.agrees_with(opaque)                  # remembered, not re-printed
    assert capsys.readouterr().out == ""


# ------------------------------------------------------------ memory per step
def test_the_reading_chunk_shrinks_with_the_vocabulary():
    from brain.teacher import READING_CHUNK_BUDGET, reading_chunk

    full = reading_chunk(10, 152_064)
    assert 16 <= full <= 64
    assert full * 10 * 152_064 * 4 * 5 <= READING_CHUNK_BUDGET
    assert reading_chunk(10, 248_320) <= full
    assert reading_chunk(2, 257) == 512                     # bytes: no reason to chunk finely


def test_an_adaptive_chunk_computes_the_same_losses():
    from brain.teacher import reading_losses

    torch.manual_seed(0)
    hidden = torch.randn(2, 40, 8)
    head = nn.Linear(8, 30)
    tokens = torch.randint(0, 30, (2, 40))
    p = torch.rand(2, 39, 5).softmax(-1)
    teacher = {"indices": torch.randint(0, 30, (2, 39, 5)), "probabilities": p, "temperature": 2.0}
    adaptive = reading_losses(hidden, head, tokens, teacher=teacher)
    fixed = reading_losses(hidden, head, tokens, teacher=teacher, chunk=7)
    for key in ("language_model", "distillation"):
        assert torch.allclose(adaptive[key], fixed[key], atol=1e-5)


def test_targets_are_unchanged_by_taking_top_k_before_softening(hub):
    teacher = LanguageTeacher.load(TeacherSpec(name=NAME, quantize="none", temperature=2.0))
    tokens = torch.randint(0, VOCAB, (2, 6))
    got = teacher.targets(tokens, k=5)
    logits = teacher.logits(tokens).float() / 2.0
    top = logits.topk(5, dim=-1)
    assert torch.equal(got["indices"], top.indices)
    assert torch.allclose(got["probabilities"], top.values.softmax(-1), atol=1e-6)
