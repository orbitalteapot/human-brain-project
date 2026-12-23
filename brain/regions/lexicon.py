"""Reading begins from the teacher's lexicon.

The being adopts its teacher's vocabulary for life (``brain/teacher.py``), and its one
shared lexicon — the reading embedding, the writing embedding and the tied output head
(``brain/brain.py``) — has a row for every token of it. Learning those rows from
scratch spends the first stretch of a life rediscovering what the teacher already
knows: which tokens are near which. So with borrowed senses the rows are *initialised*
from the teacher's input embeddings, where the vocabularies agree:

* ``hf:<teacher>``  — the brain's ids are the teacher's: row ``i`` from the teacher's
  row ``i`` (tokens the brain added, like ``<|vision|>``, keep their random rows);
* ``sub:<cut>``     — a cut of the teacher's vocabulary: row ``i`` from the teacher's
  row ``kept[i]`` (row selection);
* ``bpe:<path>``    with a ``scratch:`` teacher on the same tokenizer: row for row;
* ``byte``          — there is nothing to borrow: bytes are not the teacher's tokens.

The teacher's width is not the brain's, so its table is mapped onto the brain's width
by its own principal axes (the directions its rows vary most along; padded with zeros
when the teacher is narrower) and rescaled to the scale a fresh row starts at. Inner
products between tokens — what the table means — are kept as far as the width allows.

**The rows stay trainable.** They are the being's own from the first step and are
trained on the coordinator like every other weight; nothing of the teacher is kept
there (the owner's decision: no frozen external table on the Spark). The table is read
once from wherever it already is — the loaded teacher, or the one tensor in the local
Hugging Face cache, never a download — and dropped. If it cannot be had, that is said
and the lexicon starts from random rows, as a grown brain's does.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Tuple

import torch

#: The scale a fresh lexicon row is drawn at (``LanguageProductionCortex``).
ROW_STD = 0.02
#: Names an input embedding matrix goes by in the open models' checkpoints.
EMBEDDING_KEYS = ("model.embed_tokens.weight", "model.language_model.embed_tokens.weight",
                  "language_model.model.embed_tokens.weight", "transformer.wte.weight",
                  "embed_tokens.weight", "model.embed_tokens")


def _model_name(teacher: str) -> str:
    if teacher.startswith("remote:") and teacher.count(":") >= 2:
        return teacher.split(":", 2)[2]
    return teacher


def _from_core(core) -> Optional[torch.Tensor]:
    """The input embedding of a loaded, local teacher core."""
    model = getattr(core, "model", None)
    if model is None:
        return None
    embed = getattr(model, "embed_tokens", None)
    if embed is None and hasattr(model, "get_input_embeddings"):
        embed = model.get_input_embeddings()
    weight = getattr(embed, "weight", None)
    return None if weight is None else weight.detach()


def _safetensors_files(name: str):
    """``(index or None, folder or None, single file or None)`` without downloading."""
    folder = Path(name)
    if folder.is_dir():
        index = folder / "model.safetensors.index.json"
        single = folder / "model.safetensors"
        return (index if index.exists() else None, folder,
                single if single.exists() else None)
    try:
        from huggingface_hub import try_to_load_from_cache
    except Exception:
        return None, None, None
    index = try_to_load_from_cache(repo_id=name, filename="model.safetensors.index.json")
    single = try_to_load_from_cache(repo_id=name, filename="model.safetensors")
    index = Path(index) if isinstance(index, str) else None
    single = Path(single) if isinstance(single, str) else None
    base = (index or single).parent if (index or single) else None
    return index, base, single


def _from_cache(name: str) -> Tuple[Optional[torch.Tensor], str]:
    """The one tensor, read from the local copy of the teacher's weights."""
    index, base, single = _safetensors_files(name)
    if index is None and single is None:
        return None, f"{name} is not in the local Hugging Face cache"
    try:
        from safetensors import safe_open
    except Exception as error:
        return None, f"safetensors does not import ({error})"
    candidates = []
    if index is not None:
        weight_map = json.loads(index.read_text()).get("weight_map", {})
        for key in EMBEDDING_KEYS:
            if key in weight_map:
                candidates.append((key, base / weight_map[key]))
        if not candidates:
            for key, file in weight_map.items():
                if key.endswith("embed_tokens.weight"):
                    candidates.append((key, base / file))
    if single is not None:
        candidates.extend((key, single) for key in EMBEDDING_KEYS)
    for key, file in candidates:
        try:
            if not Path(file).exists():
                continue
            with safe_open(str(file), framework="pt") as handle:
                if key in handle.keys():
                    return handle.get_tensor(key), f"{name} ({key})"
        except Exception as error:     # a partial download, an unusual layout
            return None, f"could not read {file.name}: {error}"
    return None, f"no input embedding found in {name}'s weights"


def teacher_embeddings(cfg, teacher=None) -> Tuple[Optional[torch.Tensor], str]:
    """``(table [teacher vocabulary, teacher width], where it came from)`` or
    ``(None, why not)``."""
    name = (getattr(cfg, "teacher", "") or "").strip()
    core = getattr(teacher, "core", None) if teacher is not None else None
    if core is not None and not getattr(core, "remote", False):
        table = _from_core(core)
        if table is not None:
            return table, f"the loaded teacher {name or 'core'}"
    if not name:
        return None, "there is no teacher"
    if name.startswith("scratch:"):
        from ..teacher import build_named_core

        try:
            core = build_named_core(name, device="cpu")
        except Exception as error:
            return None, f"{name} did not build ({error})"
        return _from_core(core), name
    return _from_cache(_model_name(name))


def _rows(cfg, vocab: int, table_rows: int) -> Tuple[Optional[torch.Tensor], str]:
    """For each brain id, the teacher row it starts from (-1: none), or why not."""
    spec = (getattr(cfg, "tokenizer", "byte") or "byte").strip()
    kind, _, rest = spec.partition(":")
    teacher = _model_name((getattr(cfg, "teacher", "") or "").strip())
    if kind == "byte":
        return None, "the brain reads bytes, which are not the teacher's tokens"
    if kind == "sub":
        from ..data.tokenizer import tokenizer_for

        subvocab = getattr(tokenizer_for(cfg), "subvocab", None)
        if subvocab is None:
            return None, "the cut vocabulary did not load"
        kept = torch.as_tensor(subvocab.kept, dtype=torch.long)
        rows = torch.full((vocab,), -1, dtype=torch.long)
        rows[: len(kept)] = kept
        return rows.masked_fill(rows >= table_rows, -1), "row selection through the cut"
    if kind == "hf":
        if teacher and rest != teacher:
            return None, f"the brain's vocabulary {spec} is not the teacher's ({teacher})"
    elif kind == "bpe":
        from ..teacher import parse_scratch

        if not teacher.startswith("scratch:"):
            return None, f"{spec} is the brain's own vocabulary, not a teacher's"
        _, _, path = parse_scratch(teacher)
        if Path(path).resolve() != Path(rest).resolve():
            return None, f"the teacher {teacher} does not read {spec}"
    rows = torch.arange(vocab)
    return rows.masked_fill(rows >= table_rows, -1), "the same ids"


def to_width(table: torch.Tensor, width: int) -> torch.Tensor:
    """The table at ``width`` columns along its principal axes, rescaled to the scale a
    fresh row starts at."""
    table = table.float()
    centred = table - table.mean(dim=0, keepdim=True)
    if table.shape[1] > width:
        covariance = centred.T @ centred / max(table.shape[0] - 1, 1)
        _, vectors = torch.linalg.eigh(covariance)          # ascending
        mapped = centred @ vectors[:, -width:].flip(-1)
    else:
        mapped = torch.nn.functional.pad(centred, (0, width - table.shape[1]))
    scale = mapped.std().clamp_min(1e-12)
    return mapped * (ROW_STD / scale)


@torch.no_grad()
def borrow_lexicon(model, cfg, teacher=None, log=print) -> Optional[int]:
    """Initialise ``model``'s shared lexicon from the teacher's input embeddings.

    Returns how many rows were initialised, None if none could be (said, with why).
    """
    embedding = model.language_production.embedding
    vocab = embedding.weight.shape[0]
    if getattr(cfg, "tokenizer", "byte") == "byte":
        log("Lexicon: the brain reads bytes, not the teacher's tokens; it starts from "
            "random rows, trained here.")
        return None
    table, origin = teacher_embeddings(cfg, teacher)
    if table is None:
        log(f"Lexicon: the teacher's input embeddings are not available ({origin}); the "
            f"lexicon starts from random rows, trained here as in a grown brain.")
        return None
    rows, how = _rows(cfg, vocab, table.shape[0])
    if rows is None:
        log(f"Lexicon: not borrowed — {how}; it starts from random rows, trained here.")
        return None
    chosen = rows >= 0
    if not bool(chosen.any()):
        log("Lexicon: no row of the teacher's table matches the brain's vocabulary.")
        return None
    width = embedding.weight.shape[1]
    mapped = to_width(table.to(embedding.weight.device)[rows[chosen].to(table.device)], width)
    weight = embedding.weight
    weight[chosen.to(weight.device)] = mapped.to(weight.dtype)
    pad = getattr(embedding, "padding_idx", None)
    if pad is not None:
        weight[pad].zero_()
    count = int(chosen.sum())
    log(f"Lexicon: {count:,} of {vocab:,} rows initialised from {origin}'s input "
        f"embeddings ({how}; {table.shape[1]} → {width} by principal axes). They are "
        f"trainable — the being's own from here on.")
    return count
