"""A review of what keeps the life's data and guards its gate: each test here showed a way the
life's data could be lost, or a check could be fooled, before the fix it names was made."""

from __future__ import annotations

import types
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ loading the brain
def test_a_checkpoint_that_runs_out_of_memory_as_it_loads_is_not_passed_over_for_an_older_one(
        tmp_path, monkeypatch):
    """The newest generation that does not fit in memory as it loads (a card full at night) is
    not "unreadable": falling back to an older one would bring back a younger life, whose next
    save rotates the newest away."""
    from brain import checkpoint

    path = tmp_path / "life.pt"
    torch.save({"model": {"w": torch.ones(2)}, "steps": 1}, path.with_suffix(".pt.1"))
    torch.save({"model": {"w": torch.ones(2)}, "steps": 2}, path)
    real = checkpoint.load_payload

    def tight(candidate, **options):
        if Path(candidate) == path:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 20.00 GiB")
        return real(candidate, **options)

    monkeypatch.setattr(checkpoint, "load_payload", tight)
    with pytest.raises(MemoryError):
        checkpoint.load_newest_valid(path)


def test_a_life_whose_saves_do_not_load_is_never_started_fresh_over_them(tmp_path, capsys):
    """Where saves of the life are there and none loads, the trainer refuses; it never starts a
    new life whose saves would rotate the old one's into the history and its policy away."""
    from brain.training import LifespanTrainer

    path = tmp_path / "life.pt"
    path.write_bytes(b"cut short")
    path.with_suffix(".pt.1").write_bytes(b"cut short too")
    began = []
    trainer = types.SimpleNamespace(core_pipeline=None, frozen=None, device="cpu",
                                    begin_life=lambda: began.append(True))
    with pytest.raises(RuntimeError, match="none of them loads"):
        LifespanTrainer.load(trainer, path)
    assert not began and path.read_bytes() == b"cut short"
    LifespanTrainer.load(trainer, tmp_path / "nothing-yet.pt")       # no save at all: a new life
    assert began == [True]
