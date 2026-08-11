"""Building a prompt that mixes text and pictures.

The language core reads a sequence of embedding vectors. Text becomes vectors by
table lookup; a scene becomes vectors by passing through the vision encoder and the
projector. Once both are vectors, they concatenate — there is no deeper trick to
multimodal prompting than this, and the sequence the core attends over is genuinely
one sequence rather than two streams stitched at the end.

``build_inputs`` takes an alternating list of strings and already-projected vision
tensors and returns the embeddings and padding mask the core wants. Keeping it in
one place matters because the ordering is load-bearing: instructions before pictures
before the question, so the core knows what it is looking *for* while it looks.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple, Union

import torch

Segment = Union[str, torch.Tensor]


def build_inputs(
    core,
    segments: Sequence[Segment],
    max_text_tokens: int = 8192,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Embeddings ``[1, T, D]`` and mask ``[1, T]`` for one mixed prompt.

    Strings are tokenized and embedded; tensors are taken as already living in the
    core's embedding space and are passed through untouched. A tensor of the wrong
    width is a bug worth failing on rather than broadcasting into nonsense.
    """
    device, dtype = core.device, core.dtype
    pieces: List[torch.Tensor] = []

    for segment in segments:
        if isinstance(segment, str):
            if not segment:
                continue
            ids = core.tokenizer.encode(segment)[:max_text_tokens]
            if not ids:
                continue
            tensor = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
            pieces.append(core.embed(tensor).to(dtype))
        else:
            vision = segment
            if vision.dim() == 2:
                vision = vision.unsqueeze(0)
            if vision.shape[-1] != core.hidden_size:
                raise ValueError(
                    f"vision tokens are width {vision.shape[-1]}, core expects "
                    f"{core.hidden_size} — the projector is misconfigured"
                )
            pieces.append(vision.to(device=device, dtype=dtype))

    if not pieces:
        raise ValueError("prompt is empty")

    embeds = torch.cat(pieces, dim=1)
    mask = torch.ones(embeds.shape[:2], dtype=torch.bool, device=device)
    return embeds, mask


def token_budget(core, reserve: int = 512) -> int:
    """How many prompt tokens the core can take, leaving room to answer in.

    Read from the core's own configuration rather than assumed, because the whole
    point of RoPE scaling is that this number changes.
    """
    config = getattr(getattr(core, "model", None), "config", None)
    limit = getattr(config, "max_position_embeddings", None)
    if limit is None:
        core_cfg = getattr(core, "cfg", None)
        limit = getattr(core_cfg, "effective_context", 4096) if core_cfg else 4096
    return max(int(limit) - reserve, 256)


def fit_scenes(
    core,
    scenes: Sequence,
    header: str = "",
    footer: str = "",
    with_dialogue: bool = True,
    reserve: int = 512,
) -> str:
    """Render as many scenes as the context allows, dropping from the middle.

    Dropping the middle rather than the tail is deliberate: the opening establishes
    who everyone is and the ending carries the outcome, so those are the two stretches
    a question is least often answerable without. The gap is marked, so the model can
    say it does not know instead of inventing a bridge across it.
    """
    budget = token_budget(core, reserve) - len(core.tokenizer.encode(header + footer))
    rendered = [s.as_context(with_dialogue) for s in scenes]
    costs = [len(core.tokenizer.encode(text)) + 1 for text in rendered]

    if sum(costs) <= budget:
        return "\n".join(rendered)

    kept_front: List[str] = []
    kept_back: List[str] = []
    used = len(core.tokenizer.encode("\n[...]\n"))
    front, back = 0, len(rendered) - 1
    while front <= back:
        if used + costs[front] > budget:
            break
        kept_front.append(rendered[front])
        used += costs[front]
        front += 1
        if front > back:
            break
        if used + costs[back] > budget:
            break
        kept_back.append(rendered[back])
        used += costs[back]
        back -= 1

    return "\n".join(kept_front + ["[...]"] + list(reversed(kept_back)))
