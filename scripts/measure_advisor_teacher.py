"""Can the advisor's llama.cpp server teach at night? Measured against a running server.

Distillation needs the teacher's top-k next-token distribution at every position of a text
(``brain/teacher.py``). llama.cpp's server gives probabilities only for tokens it writes, so the
route here (``brain/llama_teacher.py``) asks a second server on the same GGUF, started with
``--embeddings --pooling none``, for every position's final hidden state and multiplies by the
GGUF's own output matrix on this side. This script checks that route and measures it:

1. **the same distribution**: for prompts of the text, the route's distribution at the last
   position against the ordinary server's own (``/completion`` with ``n_probs``, one token
   written): the same top tokens, and how far their probabilities are apart;
2. **its speed**: positions a second from the server (hidden states) and from the head (the
   output matrix and the top-k on this machine's CPU), and the bytes a position costs on the
   wire.

    llama-server -m MODEL.gguf --port 8090 -t 6 -c 4096                          # as the advisor runs
    llama-server -m MODEL.gguf --port 8091 -t 6 -c 4096 -b 1024 -ub 1024 --embeddings --pooling none
    python scripts/measure_advisor_teacher.py --gguf MODEL.gguf --server http://127.0.0.1:8091 \\
        --completion http://127.0.0.1:8090 --text corpora/text/some-book.txt --json advisor-teacher.json

``HBP_GGUF_PY`` may name llama.cpp's ``gguf-py`` folder where the ``gguf`` package is not installed.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from brain.llama_teacher import OutputHead, hidden_states  # noqa: E402

SAMPLE = ("The house stood at the edge of the wood, and in winter the snow came up to the window "
          "sills. Every morning the child went out to look at the tracks the foxes had left in the "
          "night, and every evening the family sat by the stove and read aloud from old books about "
          "ships, mountains and the people who had crossed them long ago. ") * 40


def post(url: str, path: str, body: Dict[str, Any], timeout: float = 600.0) -> Any:
    """``body`` posted to ``url + path`` as JSON; the reply read as JSON."""
    request = urllib.request.Request(url + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def tokenize(url: str, text: str) -> List[int]:
    """``text`` as the server's model reads it (``/tokenize``)."""
    return [int(t) for t in post(url, "/tokenize", {"content": text, "add_special": False})["tokens"]]


def served_next(url: str, ids: List[int], k: int) -> Dict[int, float]:
    """The ordinary server's own distribution after ``ids``: its top ``k`` (``n_probs``, before
    sampling, at temperature 1), as id -> probability."""
    reply = post(url, "/completion", {"prompt": ids, "n_predict": 1, "n_probs": k, "temperature": 0.0,
                                      "post_sampling_probs": False, "cache_prompt": False})
    first = (reply.get("completion_probabilities") or [{}])[0]
    rows = first.get("top_logprobs") or first.get("probs") or []
    out = {}
    for row in rows:
        token = int(row.get("id", row.get("tok", -1)))
        if "logprob" in row:
            out[token] = float(np.exp(row["logprob"]))
        else:
            out[token] = float(row.get("prob", 0.0))
    return out


def route_next(head: OutputHead, url: str, ids: List[int]) -> np.ndarray:
    """The route's whole distribution after ``ids`` (temperature 1): softmax of the output matrix
    times the last position's hidden state."""
    hidden = hidden_states(url, ids)[-1]
    logits = head.weight.float() @ torch.from_numpy(hidden.astype(np.float32))
    return logits.softmax(-1).numpy()


def agreement(head: OutputHead, server: str, completion: str, ids: List[int], prompts: int, k: int
              ) -> Dict[str, Any]:
    """The route against the server's own next-token distribution on ``prompts`` prefixes of ``ids``."""
    rows = []
    for index in range(prompts):
        cut = 16 + (len(ids) - 17) * index // max(prompts - 1, 1)
        prefix = ids[:cut]
        theirs = served_next(completion, prefix, k)
        mine = route_next(head, server, prefix)
        order = [int(i) for i in np.argsort(-mine)[:k]]
        top = sorted(theirs, key=lambda t: -theirs[t])
        rows.append({"length": cut,
                     "same_first": bool(top and order and top[0] == order[0]),
                     "same_top10": len(set(top[:10]) & set(order[:10])) / max(len(top[:10]), 1),
                     "largest_difference": max(abs(theirs[t] - float(mine[t])) for t in theirs) if theirs else None,
                     "their_mass_in_top_k": sum(theirs.values())})
    return {"prompts": rows,
            "same_first": float(np.mean([r["same_first"] for r in rows])),
            "same_top10": float(np.mean([r["same_top10"] for r in rows])),
            "largest_difference": max(r["largest_difference"] or 0.0 for r in rows)}


def speed(head: OutputHead, server: str, ids: List[int], rows: int, length: int, k: int) -> Dict[str, Any]:
    """Positions a second: the server's hidden states for ``rows`` rows of ``length`` tokens, and
    this machine's head (``k`` targets a position) for the same."""
    served = headed = 0.0
    sizes = []
    for row in range(rows):
        part = ids[row * length:(row + 1) * length]
        started = time.monotonic()
        hidden = hidden_states(server, part)
        served += time.monotonic() - started
        sizes.append(hidden.nbytes * 4 / 3 / len(part))        # base64 on the wire
        started = time.monotonic()
        head.top_k(hidden, k, 2.0, head.shape[0])
        headed += time.monotonic() - started
    count = rows * length
    return {"positions": count, "server_positions_per_second": count / served,
            "head_positions_per_second": count / headed,
            "together_positions_per_second": count / (served + headed),
            "bytes_per_position": float(np.mean(sizes)), "torch_threads": torch.get_num_threads()}


def main(argv: Optional[List[str]] = None) -> int:
    """The command line (the module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--gguf", required=True)
    parser.add_argument("--server", required=True, help="the --embeddings --pooling none server")
    parser.add_argument("--completion", default="", help="the ordinary server, for the agreement check")
    parser.add_argument("--text", type=Path, default=None)
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--length", type=int, default=512)
    parser.add_argument("--prompts", type=int, default=6)
    parser.add_argument("--k", type=int, default=64)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)
    started = time.monotonic()
    head = OutputHead(args.gguf)
    result: Dict[str, Any] = {"gguf": args.gguf, "head": {"kind": head.kind, "shape": list(head.shape),
                                                          "tied": head.tied,
                                                          "read_seconds": round(time.monotonic() - started, 2)}}
    text = args.text.read_text(encoding="utf-8", errors="replace") if args.text else SAMPLE
    ids = tokenize(args.server, text)
    need = args.rows * args.length
    while len(ids) < need:
        ids = ids + ids
    if args.completion:
        result["agreement"] = agreement(head, args.server, args.completion, ids[:args.length], args.prompts,
                                        min(args.k, 20))
    result["speed"] = speed(head, args.server, ids, args.rows, args.length, args.k)
    print(json.dumps(result, indent=1))
    if args.json is not None:
        args.json.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
