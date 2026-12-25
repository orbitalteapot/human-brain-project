"""A brain's optimizer moments survive a move to a machine with another optimizer backend.

Which backend a machine gets depends on what is installed there: bitsandbytes' 8-bit AdamW
where it has a wheel (x86_64), torch's AdamW where it has none (the Spark, arm64). Each keeps
a parameter's Adam moments in its own form, and a state loaded in the other's used to fail
the first step (KeyError: 'exp_avg', or 'state1'). Loading now rewrites them in the
optimizer's own form (``brain.optim.adopt_moments``, through ``drop_mismatched_moments``).

The reading side is checked everywhere with bitsandbytes' form made by hand; the writing side
and the trainer's own save and load where bitsandbytes is installed (CI installs it).
"""

from __future__ import annotations

import dataclasses
import importlib.util

import pytest
import torch

from brain.checkpoint import drop_mismatched_moments
from brain.optim import BNB_WRAPPED, adam_moments, adopt_moments, build_optimizer

HAS_BNB = importlib.util.find_spec("bitsandbytes") is not None
needs_bnb = pytest.mark.skipif(not HAS_BNB, reason="bitsandbytes is not installed here (CI installs it)")


def _bnb_like(values: torch.Tensor, qmap: torch.Tensor, blocksize: int = 256):
    """``values`` as bitsandbytes keeps them: codes into ``qmap``, each block scaled."""
    flat = values.reshape(-1)
    blocks = -(-flat.numel() // blocksize)
    padded = torch.zeros(blocks * blocksize)
    padded[:flat.numel()] = flat
    absmax = padded.reshape(blocks, blocksize).abs().amax(dim=1)
    normal = (padded.reshape(blocks, blocksize) / absmax[:, None]).reshape(-1)[:flat.numel()]
    codes = (normal[:, None] - qmap[None, :]).abs().argmin(dim=1).to(torch.uint8)
    return codes.reshape(values.shape), absmax, (qmap[codes.long()] * absmax.repeat_interleave(blocksize)[:flat.numel()]
                                                 ).reshape(values.shape)


SIGNED, UNSIGNED = torch.linspace(-1, 1, 256), torch.linspace(0, 1, 256)


def test_moments_are_read_from_every_backends_form():
    torch.manual_seed(0)
    first, second = torch.randn(40, 13), torch.rand(40, 13)
    plain = {"step": torch.tensor(3.0), "exp_avg": first, "exp_avg_sq": second}
    m, v, step = adam_moments(plain)
    assert torch.equal(m, first) and torch.equal(v, second) and step == 3.0

    codes1, absmax1, meant1 = _bnb_like(first, SIGNED)
    codes2, absmax2, meant2 = _bnb_like(second, UNSIGNED)
    quantized = {"state1": codes1, "qmap1": SIGNED, "absmax1": absmax1,
                 "state2": codes2, "qmap2": UNSIGNED, "absmax2": absmax2}
    for entry in ({"step": 3, **quantized},                                 # as bitsandbytes holds it
                  {"step": 3, BNB_WRAPPED: quantized},                      # as its state_dict writes it
                  {"step": torch.tensor(3.0),                               # as torch's load_state_dict
                   BNB_WRAPPED: {k: v.float() for k, v in quantized.items()}}):   # casts it
        m, v, step = adam_moments(entry)
        assert torch.allclose(m, meant1) and torch.allclose(v, meant2) and step == 3.0
    m, v, _ = adam_moments({"step": 1, "state1": first, "state2": second})  # a small one, in fp32
    assert torch.equal(m, first) and torch.equal(v, second)
    assert adam_moments({"momentum_buffer": first}) is None and adam_moments({}) is None


def test_a_torch_optimizer_takes_moments_bitsandbytes_wrote():
    torch.manual_seed(0)
    weight, bias = torch.nn.Parameter(torch.randn(40, 13)), torch.nn.Parameter(torch.randn(13))
    optimizer = torch.optim.AdamW([weight, bias], lr=1e-3)
    first, second = torch.randn(40, 13), torch.rand(40, 13)
    codes1, absmax1, meant1 = _bnb_like(first, SIGNED)
    codes2, absmax2, meant2 = _bnb_like(second, UNSIGNED)
    written = {"state": {0: {"step": 7, BNB_WRAPPED: {"state1": codes1, "qmap1": SIGNED, "absmax1": absmax1,
                                                       "state2": codes2, "qmap2": UNSIGNED, "absmax2": absmax2}},
                         1: {"step": 7, BNB_WRAPPED: {"state1": torch.ones(13), "state2": torch.ones(13)}}},
               "param_groups": optimizer.state_dict()["param_groups"]}
    optimizer.load_state_dict(written)
    assert drop_mismatched_moments(optimizer) == 0
    state = optimizer.state[weight]
    assert set(state) == {"step", "exp_avg", "exp_avg_sq"} and float(state["step"]) == 7.0
    assert torch.allclose(state["exp_avg"], meant1) and torch.allclose(state["exp_avg_sq"], meant2)
    assert torch.equal(optimizer.state[bias]["exp_avg"], torch.ones(13))
    (weight.sum() + bias.sum()).backward()
    optimizer.step()                                                       # KeyError: 'exp_avg' before
    assert float(optimizer.state[weight]["step"]) == 8.0

    # Its own form is left exactly as it is, and what no backend can read starts fresh.
    kept = {k: v.clone() for k, v in optimizer.state[weight].items()}
    optimizer.state[bias] = {"step": 1, "state1": torch.zeros(3, dtype=torch.uint8)}    # no map: unreadable
    assert adopt_moments(optimizer) == (0, 1)
    assert bias not in optimizer.state
    assert all(torch.equal(kept[k], optimizer.state[weight][k]) for k in kept)


def _step(params, optimizer):
    optimizer.zero_grad()
    sum(p.square().sum() for p in params).backward()
    optimizer.step()


@needs_bnb
@pytest.mark.parametrize("source,target", [(False, True), (True, False)])
def test_moments_move_between_bitsandbytes_and_torch(source, target):
    """8-bit to fp32 is exact (the codes are read as they are); fp32 to 8-bit is as close as
    8-bit codes come; both take their next step."""
    def made(eight):
        torch.manual_seed(0)
        params = [torch.nn.Parameter(torch.randn(64, 129)), torch.nn.Parameter(torch.randn(10))]
        optimizer, name = build_optimizer(params, 1e-3, 0.0, prefer_8bit=eight)
        assert ("bitsandbytes" in name) == eight
        return params, optimizer

    params, optimizer = made(source)
    for _ in range(2):
        _step(params, optimizer)
    before = [adam_moments(optimizer.state[p]) for p in params]
    moved, other = made(target)
    other.load_state_dict(optimizer.state_dict())
    assert drop_mismatched_moments(other) == 0
    for p, (m, v, step) in zip(moved, before):
        m2, v2, step2 = adam_moments(other.state[p])
        assert step2 == step == 2.0
        tolerance = 0.02 * float(m.abs().max()) if target else 0.0
        assert float((m - m2).abs().max()) <= tolerance and float((v - v2).abs().max()) <= 0.02 * float(v.max())
    _step(moved, other)
    assert all(adam_moments(other.state[p])[2] == 3.0 for p in moved)


@needs_bnb
def test_a_brain_saved_with_8bit_moments_trains_on_where_there_are_none(tmp_path, video_file):
    """The machine it moves to has no bitsandbytes (the Spark): its moments come along."""
    from torch.utils.data import DataLoader

    from brain.brain import Brain
    from brain.config import Config
    from brain.curriculum import Curriculum
    from brain.data import MediaWindowDataset
    from brain.training import LifespanTrainer

    def trainer(eight):
        cfg = dataclasses.replace(
            Config(), model_dim=64, transformer_heads=4, memory_dim=96, transformer_layers=1,
            frame_encoder_layers=1, temporal_encoder_layers=1, auditory_layers=1, text_encoder_layers=1,
            language_production_layers=1, narrative_layers=1, video_frames=2, num_object_slots=3,
            workspace_audio_tokens=4, workspace_text_tokens=4, workspace_memory_tokens=2, text_tokens=32,
            param_dtype="fp32", sequence_length=3, warmup_steps=2, lifetime_experience_hours=1.0,
            use_8bit_optimizer=eight)
        torch.manual_seed(0)
        return LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=20, curriculum=Curriculum(cfg))

    saved = trainer(True)
    batches = iter(DataLoader(MediaWindowDataset(video_file, saved.cfg, sequence_length=3), batch_size=2))
    batch = next(batches)
    saved.step("media", batch)
    assert any("state1" in s for s in saved.optimizer.state.values())
    path = tmp_path / "brain.pt"
    assert saved.save(path)["saved"]

    moved = trainer(False)
    moved.load(path)
    names = {id(p): n for n, p in moved.model.named_parameters()}
    theirs = {names[id(p)]: s for p, s in moved.optimizer.state.items() if id(p) in names}
    mine = {n: saved.optimizer.state[p] for n, p in saved.model.named_parameters() if p in saved.optimizer.state}
    assert theirs and set(theirs) == set(mine)
    for name, state in theirs.items():
        assert "exp_avg" in state, name
        assert torch.equal(adam_moments(state)[0], adam_moments(mine[name])[0].to(state["exp_avg"].dtype)), name
    assert torch.isfinite(torch.tensor(moved.step("media", next(batches))["loss"]))
