"""Recall must not keep the whole episodic store alive for backpropagation.

Scoring the query against every episode with gradient made autograd hold a copy of the
store per window: about 5.6 GB per window at a million episodes of width 2816 in bf16,
~90 GB per 16-window step. The search now runs without gradient and only the selected
rows are scored again with it. These tests hold it to being the same function with the
same gradient, at a memory cost that does not grow with the store.
"""

from __future__ import annotations

import dataclasses

import torch
import torch.nn.functional as F

from brain.brain import Brain
from brain.config import Config
from brain.memory.episodic import EpisodicStore, familiarity


def tiny():
    return dataclasses.replace(Config(), model_dim=64, transformer_heads=4, memory_dim=96,
                               transformer_layers=1, text_tokens=32, param_dtype="fp32")


def old_recall(hippocampus, query_latent, store, top_k):
    """The previous formulation, verbatim in substance: score everything with gradient."""
    query = F.normalize(hippocampus.retrieval_query(query_latent), dim=-1)
    keys = F.normalize(store.to(query_latent.device, query_latent.dtype), dim=-1)
    similarity = query @ keys.T
    take = min(top_k, store.shape[0])
    scores, indices = similarity.topk(take, dim=-1)
    retrieved = store[indices]
    weights = (scores / max(hippocampus.retrieval_temperature, 1e-4)).softmax(dim=-1)
    retrieved = retrieved * weights.unsqueeze(-1).to(retrieved.dtype) * take
    return hippocampus.retrieval_norm(hippocampus.retrieval_project(retrieved))


def test_same_values_and_same_gradient_as_before():
    """Exact in float64. In float32 the gradient differs by ~0.3% of its largest entry —
    it is a difference of large opposing terms, so rounding in the two matmul orders is
    amplified — and the values agree to 1e-6; float64 shows the functions are the same."""
    for dtype, value_tol, grad_tol in ((torch.float64, 1e-12, 1e-10), (torch.float32, 1e-5, None)):
        torch.manual_seed(0)
        hippocampus = Brain(tiny()).hippocampus.to(dtype)
        store = torch.randn(500, 64, dtype=dtype)
        query = torch.randn(3, 64, dtype=dtype, requires_grad=True)
        hippocampus.search_chunk_elements = 64 * 37      # force many uneven chunks

        new = hippocampus.recall(query, store, top_k=5)
        old = old_recall(hippocampus, query, store, top_k=5)
        assert float((new - old).abs().max()) < value_tol, dtype

        if grad_tol is None:
            continue
        params = [query, hippocampus.retrieval_query.weight]
        grads_new = torch.autograd.grad(new.square().sum(), params)
        grads_old = torch.autograd.grad(old.square().sum(), params)
        for a, b in zip(grads_new, grads_old):
            assert float((a - b).abs().max()) < grad_tol * float(b.abs().max())
            assert float(a.abs().sum()) > 0                # the query still learns


def saved_bytes(fn) -> int:
    total = 0

    def pack(tensor):
        nonlocal total
        total += tensor.numel() * tensor.element_size()
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = fn()
    out.sum().backward()
    return total


def test_memory_kept_for_backward_does_not_grow_with_the_store():
    torch.manual_seed(0)
    hippocampus = Brain(tiny()).hippocampus
    query = torch.randn(2, 64, requires_grad=True)
    small = saved_bytes(lambda: hippocampus.recall(query, torch.randn(100, 64), top_k=4))
    large = saved_bytes(lambda: hippocampus.recall(query, torch.randn(50_000, 64), top_k=4))
    # 500x more episodes; what backward keeps must stay essentially the same.
    assert large < small * 1.1 + 4096, (small, large)
    # And the old formulation really did grow with the store — the test can tell.
    old_large = saved_bytes(lambda: old_recall(hippocampus, query, torch.randn(50_000, 64), 4))
    assert old_large > 50 * large, (large, old_large)


def test_small_store_and_empty_store_still_work():
    hippocampus = Brain(tiny()).hippocampus
    query = torch.randn(2, 64)
    assert hippocampus.recall(query, torch.randn(2, 64), top_k=5).shape == (2, 5, 64)
    assert hippocampus.recall(query, None, top_k=5).abs().sum() == 0


def test_familiarity_is_unchanged_and_chunked():
    torch.manual_seed(0)
    brain = Brain(tiny())
    store = EpisodicStore(64, 1000)
    for _ in range(300):
        store.write(torch.randn(64), text="x", salience=0.5, age_years=1.0)
    latent = torch.randn(2, 64)

    query = brain.hippocampus.retrieval_query(latent)
    keys = store.active().to(query.device, query.dtype)
    expected = float((F.normalize(query.float(), dim=-1) @ F.normalize(keys.float(), dim=-1).T)
                     .max(dim=-1).values.mean().clamp(0.0, 1.0))
    for chunk in (1 << 24, 64 * 7):
        assert abs(familiarity(brain, latent, store, chunk_elements=chunk) - expected) < 1e-6
    assert familiarity(brain, latent, EpisodicStore(64, 10)) == 0.0
