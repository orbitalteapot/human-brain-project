"""A review of the offload path, partial nights, growth's budget and fit: what each pins.

Each test here failed on the code it was written against and passes on the fix beside it. The
CPU stands in for the card, as in tests/test_cpu_life.py (``Offload("cpu")``), with the tiny
Qwen3.5-shaped donor brain those tests use.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_cpu_life import brain_pair  # noqa: E402

from brain import offload  # noqa: E402
from brain.growth import ops  # noqa: E402


def _speech_layer(model):
    """The first hybrid layer of the brain's speech (on the path of ``language_logits``)."""
    return next(m for n, m in model.named_modules() if n.startswith("language_production") and hasattr(m, "ffn"))


# ------------------------------------------------------------------ the offload path
def test_a_copy_of_an_offloaded_layer_computes_itself_not_the_layer_it_was_copied_from():
    # Growth deepens the workspace with a copy of its last layer (ops.identity_block: a deepcopy)
    # born as the identity. On the offload path that layer's forward is the offload's wrapper; a
    # copy must not compute, nor send its gradients to, the layer it was copied from.
    plain, moved, cfg = brain_pair()
    offload.Offload("cpu", stream_dtype=None).attach(moved)
    template = moved.prefrontal_cortex.workspace.layers[-1]
    block = ops.identity_block(template)
    x = torch.randn(1, 5, 64, requires_grad=True)
    out, _ = block(x)
    assert torch.equal(out, x)                                     # the identity, as it was born
    out.square().sum().backward()
    assert all(p.grad is None for p in template.parameters())
    assert any(p.grad is not None for p in block.parameters())
    ours = ops.identity_block(plain.prefrontal_cortex.workspace.layers[-1])
    assert torch.equal(block(x)[0], ours(x)[0])
