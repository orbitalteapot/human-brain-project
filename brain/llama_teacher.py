"""A teacher served by llama.cpp: the advisor's model, teaching at night by its hidden states.

The home advisor (docs/advisor.md: Qwen3.5-35B-A3B in llama.cpp's Q4_K_M, on the owner's
PC's CPU) is the largest model of the family the house runs. Distillation needs, for every
position of a text the night reads, the teacher's top-k next-token distribution
(``brain/teacher.py``: ``reading_losses``' sparse KL). What llama.cpp's server can give,
read in its source at the release the advisor pins (``tools/server``):

* ``/completion`` with ``n_probs`` returns the top-N for each *generated* token only, and the
  OpenAI ``/v1/completions`` refuses ``echo`` ("Only no echo is supported"): there are no
  per-position probabilities of a prompt. Teacher-forcing through it is one request per
  position, each a single decoding step at writing speed (~14 a second on the PC) and a sort
  of 248,320 probabilities: a night's text would take days.
* ``/embedding`` of a server started with ``--embeddings --pooling none`` returns, for every
  token of the input, its ``t_embd``: in ``src/models/qwen35moe.cpp`` (and ``qwen35.cpp``) the
  hidden state after the final RMS norm, the very tensor the LM head multiplies
  (``result_norm``). The input is read at prompt speed, all of a row in one micro-batch.

So the logits are ``W_out @ h`` for each position, ``W_out`` the GGUF's own ``output.weight``
(``token_embd.weight`` where the head is tied), read once here (``gguf`` dequantizes it) and
multiplied on this side; the top ``k`` and their softened probabilities are what
``teacher.top_k_targets`` computes from logits. ``scripts/measure_advisor_teacher.py``
measures, against a running server, that this gives the server's own next-token distribution
(its ``n_probs`` at the end of a prompt) and how many positions a second it gives.

The teacher (``Config.teacher``): ``llama:<url>#<gguf>``, the embedding server's address and
the GGUF it serves (read-only here). Its vocabulary is checked by token string against the
brain's before anything is asked (``mismatch``): the family's chat models share one, so the
advisor's agrees with a brain of the family's chat vocabulary.

Like a remote teacher it is asked ahead (``request`` returns a future, ``wait`` collects it)
and a server that is away costs those steps their distillation, never the night.
"""

from __future__ import annotations

import base64
import concurrent.futures
import json
import threading
import time
import urllib.request
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

PREFIX = "llama:"
#: Positions multiplied by the head at once (a chunk's logits: chunk x vocabulary floats).
HEAD_CHUNK = 64
#: Seconds a request may take before its steps go without distillation.
TIMEOUT = 600.0


def split(name: str) -> Tuple[str, str]:
    """``llama:<url>#<gguf>`` -> ``(url, gguf)``."""
    if not name.startswith(PREFIX) or "#" not in name:
        raise ValueError(f"{name!r}: expected llama:<server url>#<gguf path>")
    url, _, gguf = name[len(PREFIX):].partition("#")
    if not url.startswith(("http://", "https://")) or not gguf:
        raise ValueError(f"{name!r}: expected llama:<server url>#<gguf path>")
    return url.rstrip("/"), gguf


def _gguf():
    """The ``gguf`` package (llama.cpp's own reader): installed, or the copy in a llama.cpp
    checkout named by ``HBP_GGUF_PY``."""
    import os
    import sys

    try:
        import gguf  # noqa: F401
    except ImportError:
        extra = os.environ.get("HBP_GGUF_PY", "")
        if extra and extra not in sys.path:
            sys.path.insert(0, extra)
        import gguf  # noqa: F401
    return sys.modules["gguf"]


class OutputHead:
    """The GGUF's LM head, dequantized once to fp16 (``[vocab, hidden]``), and its tokens."""

    def __init__(self, path: str):
        gguf = _gguf()
        reader = gguf.GGUFReader(path)
        tensors = {t.name: t for t in reader.tensors}
        tensor = tensors.get("output.weight") or tensors.get("token_embd.weight")
        if tensor is None:
            raise ValueError(f"{path} has neither output.weight nor token_embd.weight")
        self.tied = "output.weight" not in tensors
        self.kind = tensor.tensor_type.name
        rows = gguf.quants.dequantize(tensor.data, tensor.tensor_type)
        rows = rows.reshape(-1, rows.shape[-1])                  # [vocabulary, hidden]
        self.weight = torch.from_numpy(np.ascontiguousarray(rows, dtype=np.float16))
        self.tokens: List[str] = []
        field = reader.fields.get("tokenizer.ggml.tokens")
        if field is not None:
            self.tokens = [bytes(field.parts[i]).decode("utf-8", errors="replace") for i in field.data]

    @property
    def shape(self) -> Tuple[int, int]:
        """``(vocabulary, hidden)``."""
        return tuple(self.weight.shape)

    def top_k(self, hidden: np.ndarray, k: int, temperature: float, width: int) -> Dict[str, torch.Tensor]:
        """The top ``k`` of ``W_out @ h`` for each row of ``hidden`` (``[L, hidden]``) over the
        first ``width`` ids (the brain's vocabulary; ids past the head get none), and their
        probabilities softened by ``temperature``: ``indices`` ``[L, k]`` and ``probabilities``."""
        weight = self.weight[:width]
        h = torch.from_numpy(np.asarray(hidden, np.float32))
        indices, probabilities = [], []
        for start in range(0, h.shape[0], HEAD_CHUNK):
            logits = h[start:start + HEAD_CHUNK] @ weight.float().T if weight.dtype != torch.float32 \
                else h[start:start + HEAD_CHUNK] @ weight.T
            top = logits.topk(min(k, logits.shape[-1]), dim=-1)
            indices.append(top.indices)
            probabilities.append((top.values / temperature).softmax(dim=-1))
        return {"indices": torch.cat(indices), "probabilities": torch.cat(probabilities)}


def hidden_states(url: str, ids: Sequence[int], timeout: float = TIMEOUT) -> np.ndarray:
    """The server's ``t_embd`` for every token of ``ids`` (``/embedding``, pooling none):
    ``[len(ids), hidden]`` float32."""
    body = json.dumps({"content": [int(i) for i in ids], "encoding_format": "base64"}).encode()
    request = urllib.request.Request(url + "/embedding", data=body,
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = json.loads(response.read())
    item = data[0] if isinstance(data, list) else data
    rows = item.get("embedding") if isinstance(item, dict) else item
    if isinstance(rows, str):
        flat = np.frombuffer(base64.b64decode(rows), dtype=np.float32)
        return flat.reshape(len(ids), -1)
    if rows and isinstance(rows[0], str):
        return np.stack([np.frombuffer(base64.b64decode(r), dtype=np.float32) for r in rows])
    return np.asarray(rows, dtype=np.float32).reshape(len(ids), -1)


def vocabulary_matches(tokens: Sequence[str], tokenizer) -> Tuple[bool, str]:
    """Whether the GGUF's ``tokens`` read the brain's ids as the brain does (token string for
    token string, over every id the brain's tokenizer has), and why not."""
    inner = tokenizer
    for _ in range(4):
        if hasattr(inner, "get_vocab"):
            break
        inner = getattr(inner, "_inner", None) or getattr(inner, "_backend", None)
    if inner is None or not hasattr(inner, "get_vocab"):
        return False, "the brain's vocabulary cannot be read"
    vocabulary = inner.get_vocab()
    # A token the brain added of its own (its ``<|vision|>``) sits where the GGUF keeps only a
    # placeholder for an id its family never uses ("[PAD<id>]"): the teacher never predicts it.
    own = [i for s, i in vocabulary.items() if i < len(tokens) and tokens[i] != s
           and tokens[i].startswith("[PAD")]
    wrong = [(s, i) for s, i in vocabulary.items()
             if (i >= len(tokens) or tokens[i] != s) and i not in own]
    if wrong:
        return False, f"{len(wrong)} of the brain's {len(vocabulary)} tokens read otherwise (e.g. {wrong[:2]})"
    return True, (f"all {len(vocabulary) - len(own)} of the family's tokens read alike"
                  + (f"; {len(own)} the brain's own" if own else ""))


class GGUFVocabulary:
    """The teacher's side of the vocabulary check: a GGUF's token strings by id (``vocab_size``,
    ``get_vocab``), as ``LanguageTeacher`` reads a tokenizer."""

    pad_id = 0

    def __init__(self, tokens: Sequence[str]):
        self.tokens = list(tokens)
        self.vocab_size = len(self.tokens)

    def get_vocab(self) -> Dict[str, int]:
        """Token string -> id (the first id of a string that appears twice)."""
        out: Dict[str, int] = {}
        for index, token in enumerate(self.tokens):
            out.setdefault(token, index)
        return out


class LlamaTeacherCore:
    """``LanguageTeacher``'s core for ``llama:<url>#<gguf>``: targets asked of the embedding
    server and made here, on a thread of its own, one request at a time."""

    remote = True
    quantization = "gguf"

    def __init__(self, name: str, tokenizer=None):
        self.url, self.path = split(name)
        self.name = name
        self.head = OutputHead(self.path)
        self.tokenizer = tokenizer
        self.mismatch = ""
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="llama-teacher")
        self._lock = threading.Lock()
        self._away_since: Optional[float] = None
        self.positions = 0
        self.seconds = 0.0

    def agrees(self, student) -> bool:
        """Whether the brain's tokenizer ``student`` reads every id as the GGUF does (checked once
        a tokenizer; the brain's is then the width targets are cut to). Said once when not."""
        known = getattr(self, "_verdict", None)
        if known is not None and known[0] is student:
            return known[1]
        same, why = vocabulary_matches(self.head.tokens, student)
        self._verdict = (student, same)
        if same:
            self.tokenizer = student
        else:
            self.mismatch = why
            print(f"!! {self.name}: its vocabulary is not the brain's ({why}); distillation stays off.")
        return same

    def describe(self) -> str:
        """What it is, in a line."""
        rate = f", {self.positions / self.seconds:.0f} positions a second so far" if self.seconds else ""
        return (f"llama.cpp at {self.url}, its head {self.head.kind} {self.head.shape[0]:,} x "
                f"{self.head.shape[1]:,} read from {self.path}{rate}")

    def _targets(self, tokens: torch.Tensor, k: int, temperature: float) -> Dict[str, torch.Tensor]:
        """Each row's hidden states asked of the server, its top ``k`` made here (``OutputHead.top_k``),
        cut to the brain's vocabulary; the positions and seconds counted for ``describe``."""
        width = int(getattr(self.tokenizer, "vocab_size", self.head.shape[0]) or self.head.shape[0])
        started = time.monotonic()
        indices, probabilities = [], []
        for row in tokens.detach().cpu().long():
            hidden = hidden_states(self.url, row.tolist())
            out = self.head.top_k(hidden, k, temperature, min(width, self.head.shape[0]))
            indices.append(out["indices"])
            probabilities.append(out["probabilities"])
        with self._lock:
            self.positions += int(tokens.numel())
            self.seconds += time.monotonic() - started
        return {"indices": torch.stack(indices), "probabilities": torch.stack(probabilities),
                "temperature": temperature}

    def request(self, tokens: torch.Tensor, k: int, temperature: float, subvocab=None):
        """Ask for ``tokens``' targets now; the future resolves to them, or to None (a server
        away, a sub-vocabulary it does not translate)."""
        governor = getattr(self, "governor", None)            # the night teacher's (night_teacher.py)
        if subvocab is not None or self.mismatch or (governor is not None and not governor.allow()):
            future: concurrent.futures.Future = concurrent.futures.Future()
            future.set_result(None)
            return future

        def work():
            try:
                out = self._targets(tokens, k, temperature)
            except Exception as error:  # noqa: BLE001 — a server away costs steps, not the night
                if self._away_since is None:
                    self._away_since = time.time()
                    print(f"Teacher {self.name} did not answer ({type(error).__name__}: {error}); "
                          f"training continues on the corpus alone until it does.")
                return None
            if self._away_since is not None:
                self._away_since = None
                print(f"Teacher {self.name} answers again: distillation resumes.")
            return out
        future = self._pool.submit(work)
        if governor is not None:
            future.add_done_callback(lambda _: governor.done())
        return future

    def observe_step(self, kind: str, seconds: float, taught: bool) -> None:
        """A ``kind`` step of the night's own training took ``seconds`` (its wait for targets
        included), ``taught`` or not: for the night teacher's governor (``brain/night_teacher.py``),
        which asks for targets only while their cost to training is within its limit."""
        governor = getattr(self, "governor", None)
        if governor is not None:
            governor.observe(kind, seconds, taught)

    def wait(self, future):
        """The targets a ``request`` future holds (None when it could not be had in time)."""
        try:
            return future.result(timeout=TIMEOUT)
        except Exception:  # noqa: BLE001
            return None

    def cancel(self, future) -> None:
        """Withdraw a request not yet begun."""
        if future is not None:
            future.cancel()
