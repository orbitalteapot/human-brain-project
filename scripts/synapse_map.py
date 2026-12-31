"""The brain's neurons and synapses, counted part by part, and the synapses between parts.

    python scripts/synapse_map.py                                     # spark-max -> docs/img/synapse-map.json
    python scripts/synapse_map.py --preset tiny --out /tmp/syn.json   # the tests' brain

Nothing is estimated by hand. The preset's brain is built at full size on the **meta device**
(shapes only, no memory) and one lived moment, twice, is traced with ``scripts/brain_map.py``'s
own tracer (``brain_map.trace``); this script adds to that tracer a record of which weight read
which activity. Then:

* **a neuron** is one output unit of a weight layer (a matrix of two or more dimensions): an
  ``nn.Linear``'s output feature, an embedding's meaning dimension, a recurrent cell's hidden unit
  (counted once, on its input weight). A table read two ways (the shared word table: a word read
  in, a word chosen out by the tied head) has the neurons of both: its words and its meanings;
* **a synapse** is one weight of such a matrix;
* **1-D values are neuron settings** (biases, norm gains, gates): counted apart, never synapses.

**Where a synapse is.** Each weight matrix belongs to the part (a region of
``brain_map.CATALOGUE``, or the shared lexicon) that holds it. Its synapses are *inside* the part
when the activity it reads was made by the part's own layers, and *between* parts when it reads
another part's (or an input's, from outside the brain). The rules:

* **A part's residual stream is its own neurons** once its own layers have added to it: a
  residual sum inside a part, one of whose terms its own layers made, is read as the part's
  ``stream``;
* **a layer reading several parts splits evenly** by part, then by the layers of each part it
  reads (an even share of its weights each);
* **a weight read in several ways splits evenly by way first** (each way of reading it: its
  orientation, as an embedding or a matrix product). So **the shared word table counts half for
  words read in** (from the words it reads or hears) **and half for words chosen out** (the tied
  head, reading speech's stream);
* **weights used only in training** (not on a lived moment's path: a probe, a head only an
  objective reads) count *inside* their part, and are reported as ``training_only``;
* a learned token or state used as values, not as a matrix product, counts inside its part.

Shares are whole synapses: each matrix's weights are given out by the largest remainder, so
every total adds up exactly (``inside + between == synapses``).

**What can still connect.** From the brain map's connectome (``brain_map.connectome_map``): the
**night's candidate pathways** (each a low-rank connection the night may form between two parts
the anatomy does not already link: its synapses are its two matrices, ``rank x (source +
target)``), and the **day's pathways** (fast traces written every moment by day: each can reshape
every synapse between the two parts' summaries, ``source x target``, through ``rank`` patterns).
And **every layer's day trace** (``brain/plasticity_layers.py``: ``eligible``, listed on the meta
brain): per part, the layers that carry one and the synapses they can reshape.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
import time
from collections import Counter, OrderedDict, defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import torch                                                       # noqa: E402

import brain_map as bm                                             # noqa: E402

#: Where the map is written by default.
DEFAULT_OUT = ROOT / "docs" / "img" / "synapse-map.json"
#: Operations that apply a weight matrix to activity (its synapses read what they are given).
MATMUL = frozenset({
    "linear", "bilinear", "matmul", "__matmul__", "__rmatmul__", "mm", "bmm", "addmm", "baddbmm",
    "addmv", "mv", "einsum", "conv1d", "conv2d", "conv3d", "embedding", "multi_head_attention_forward",
    "gru_cell", "lstm_cell", "rnn_tanh_cell", "rnn_relu_cell", "tensordot"})
#: Products where the weight may stand second (``x @ W``): its output units are its last dimension.
PRODUCTS = frozenset({"matmul", "__matmul__", "mm", "bmm", "addmm", "baddbmm", "tensordot"})
#: Recurrent cells: an input weight and a hidden weight, the hidden units counted once.
CELLS = frozenset({"gru_cell", "lstm_cell", "rnn_tanh_cell", "rnn_relu_cell"})
#: Sums that make a residual stream.
SUMS = frozenset({"add", "add_", "__add__", "__radd__", "__iadd__", "sub", "sub_", "__sub__", "__rsub__",
                  "__isub__", "lerp", "addcmul"})
#: Pairs kept per link in the map (the largest first); every link keeps its full count.
PAIRS_PER_LINK = 40

Key = Tuple[str, str]                    # (node or part, layer): "@node" for a node's output


def _index(items: Sequence[torch.Tensor], tensor: torch.Tensor) -> int:
    """The position of ``tensor`` in ``items`` by identity (never by value: ``==`` on tensors
    compares their elements)."""
    return next(i for i, item in enumerate(items) if item is tensor)


class SynapseTrace:
    """Which weight matrix read which activity in a traced moment.

    ``weights``: ``id(parameter) -> (parameter, part, name)`` for every parameter of the brain
    (the lexicon's under ``lexicon``); ``uses``: for each weight used, how (``matrix`` or
    ``token``), and per way it was read (its ``(neurons, inputs)`` orientation) the activity it
    read, as a count per source ``(part, layer)`` or ``("@node", "")``; ``streams``: each part's
    residual stream width. A tensor's source is kept here (``tags``) as the layer that made it,
    finer than the brain map's region-level tags, which are read where these have none."""

    def __init__(self):
        self.weights: Dict[int, Tuple[torch.Tensor, str, str]] = {}
        self.alias: Dict[int, Tuple[torch.Tensor, int]] = {}
        self.tags: Dict[int, Tuple[torch.Tensor, frozenset]] = {}
        self.uses: Dict[int, Dict[str, Any]] = {}
        self.parts: Set[str] = set()
        self.tokens: Set[Key] = set()
        self.streams: Dict[str, int] = {}
        self.errors: Counter = Counter()
        self.brain = None

    # what a tensor is
    def weight_id(self, tensor: torch.Tensor) -> Optional[int]:
        """The parameter ``tensor`` is, or is a view or copy of (``None``: activity)."""
        entry = self.weights.get(id(tensor))
        if entry is not None and entry[0] is tensor:
            return id(tensor)
        entry = self.alias.get(id(tensor))
        if entry is not None and entry[0] is tensor:
            return entry[1]
        return None

    def key(self, weight: int) -> Key:
        """A weight's ``(part, name)``."""
        return self.weights[weight][1], self.weights[weight][2]

    def sources(self, value, tracer: "bm.Tracer") -> Set[Key]:
        """Where the activity in ``value`` came from: the layers that made it, or (where no layer
        of a part did) the node the brain map's tracer says it came from."""
        found: Set[Key] = set()
        for _, tensor in bm._walk(value):
            if self.weight_id(tensor) is not None:
                continue
            entry = self.tags.get(id(tensor))
            if entry is not None and entry[0] is tensor:
                found |= entry[1]
                continue
            found |= {("@" + node, "") for node, _moment in tracer.tags(tensor)}
        return found

    def mark(self, outputs: Sequence[torch.Tensor], keys: Set[Key]) -> None:
        """Mark ``outputs`` as made from ``keys`` (nothing to mark: left as they are)."""
        if keys:
            for tensor in outputs:
                self.tags[id(tensor)] = (tensor, frozenset(keys))

    def record(self, weight: int, sources: Set[Key], how: str, neurons: Optional[int] = None,
               inputs: Optional[int] = None) -> None:
        """Weight ``weight`` was used ``how`` (``matrix`` or ``token``); as a matrix, reading
        ``sources`` with ``neurons`` outputs from ``inputs`` inputs."""
        use = self.uses.setdefault(weight, {"how": set(), "ways": OrderedDict()})
        use["how"].add(how)
        if how == "matrix":
            way = use["ways"].setdefault((int(neurons), int(inputs)), Counter())
            for source in sources:
                way[source] += 1

    # the trace
    def note(self, func, args, kwargs, out, tracer: "bm.Tracer") -> None:
        """One operation of the traced pass: which weight it applied to which activity, and what
        its outputs are made from."""
        name = getattr(func, "__name__", "")
        tensors = [t for _, t in bm._walk((args, kwargs))]
        weights = [(t, self.weight_id(t)) for t in tensors if self.weight_id(t) is not None]
        activity = [t for t in tensors if self.weight_id(t) is None]
        outputs = [t for _, t in bm._walk(out)] if out is not None else []
        if weights and not activity:                       # a view or copy of one weight
            if len({w for _, w in weights}) == 1:
                for tensor in outputs:
                    self.alias[id(tensor)] = (tensor, weights[0][1])
            return
        matrices = [(t, w) for t, w in weights if self.weights[w][0].dim() >= 2]
        if name in MATMUL and matrices:
            self._applied(name, args, tensors, matrices, activity, outputs, tracer)
            return
        sources = self.sources(activity, tracer)
        for _, weight in matrices:                         # a learned token or state, used as values
            self.record(weight, set(), "token")
            sources.add(self.key(weight))
            self.tokens.add(self.key(weight))
        if name in SUMS and tracer.stack:                  # a residual sum: the part's own stream
            here = tracer.stack[-1][0]
            if any(s[0] == here and s not in self.tokens for s in sources):
                sources = {(here, "stream")}
                for tensor in outputs:
                    width = int(tensor.shape[-1]) if tensor.dim() else 0
                    self.streams[here] = max(self.streams.get(here, 0), width)
        if name == "copy_" and args:
            sources = self.sources(args[1:], tracer)
        if out is None and name == "__setitem__" and args and isinstance(args[0], torch.Tensor):
            self.tags[id(args[0])] = (args[0], frozenset(self.sources(args, tracer)))
        self.mark(outputs, sources)

    def _applied(self, name: str, args, tensors, matrices, activity, outputs, tracer: "bm.Tracer") -> None:
        """A weight matrix applied to activity (``note``): each matrix's orientation and the
        activity it read; its outputs made by its last matrix."""
        if name in CELLS:
            (w_in, i_in), (w_hidden, i_hidden) = matrices[0], matrices[1]
            self.record(i_in, self.sources(args[0], tracer), "matrix", w_in.shape[0], w_in.shape[1])
            # the hidden units are the input weight's: counted once
            self.record(i_hidden, self.sources(args[1], tracer), "matrix", 0, w_hidden.shape[1])
            self.mark(outputs, {self.key(i_in)})
            return
        sources = self.sources(activity, tracer)
        if name == "embedding" and self.weights[matrices[0][1]][1] == "lexicon":
            sources = {("@text", "")}                     # the word table: words read in
        if name == "multi_head_attention_forward" and len(matrices) >= 2:
            (first, i_first), last = matrices[0], matrices[-1]
            self.record(i_first, sources, "matrix", first.shape[0], first.shape[1])
            for tensor, weight in matrices[1:]:
                self.record(weight, {self.key(i_first)}, "matrix", tensor.shape[0], tensor.shape[1])
            self.mark(outputs, {self.key(last[1])})
            return
        for tensor, weight in matrices:
            if name == "embedding":
                neurons, inputs = tensor.shape[1], tensor.shape[0]
            elif name in PRODUCTS and activity and _index(tensors, tensor) > _index(tensors, activity[0]):
                neurons, inputs = tensor.shape[-1], tensor.shape[-2]
            else:
                neurons, inputs = tensor.shape[0], math.prod(tensor.shape[1:])
            self.record(weight, sources, "matrix", neurons, inputs)
        self.mark(outputs, {self.key(matrices[-1][1])})


@contextlib.contextmanager
def tracing(state: SynapseTrace) -> Iterator[SynapseTrace]:
    """``brain_map``'s tracer, extended while inside: every operation is also noted in ``state``
    (``SynapseTrace.note``), every parameter is given its part, and what a node outside the parts
    (a sense's encoder, an input) hands on is marked as coming from it. Put back as it was after."""
    saved = (bm._Propagate, bm.owner_map, bm.Tracer.leave, bm.Tracer.source)
    propagate, owner_map, leave, source = saved

    class Noting(propagate):
        """``brain_map._Propagate``, noting each operation in ``state`` too."""

        def __torch_function__(self, func, types, args=(), kwargs=None):
            """The operation, its provenance carried (``brain_map``) and noted here."""
            kwargs = kwargs or {}
            out = super().__torch_function__(func, types, args, kwargs)
            if func in bm.Tracer.SHAPE_ONLY or self.tracer._busy:
                return out
            try:
                state.note(func, args, kwargs, out, self.tracer)
            except Exception as error:  # noqa: BLE001 — counted in the map's errors, never fatal
                state.errors[f"{getattr(func, '__name__', func)}: {type(error).__name__}"] += 1
            return out

    def owners(brain, narrative):
        """``brain_map.owner_map``, and every parameter's part (the lexicon's table its own)."""
        regions, held = owner_map(brain, narrative)
        state.brain = brain
        lexicon = getattr(brain.language_production, "embedding", None)
        if lexicon is not None:
            state.parts.add("lexicon")
            for name, parameter in lexicon.named_parameters():
                state.weights[id(parameter)] = (parameter, "lexicon", "table." + name)
        for part, region in regions.items():
            state.parts.add(part)
            for name, parameter in region.named_parameters():
                state.weights.setdefault(id(parameter), (parameter, part, name))
        return regions, held

    def left(self, region, how, result):
        """``Tracer.leave``; a node that is not a part (a sense's encoder) marks what it returns."""
        leave(self, region, how, result)
        if region not in state.parts:
            state.mark([t for _, t in bm._walk(result)], {("@" + region, "")})

    def given(self, node, value):
        """``Tracer.source``; an input marks its tensors as its own."""
        value = source(self, node, value)
        state.mark([t for _, t in bm._walk(value)], {("@" + node, "")})
        return value

    bm._Propagate, bm.owner_map, bm.Tracer.leave, bm.Tracer.source = Noting, owners, left, given
    try:
        yield state
    finally:
        bm._Propagate, bm.owner_map, bm.Tracer.leave, bm.Tracer.source = saved


# ------------------------------------------------------------------------------ the layers
def layers_of(state: SynapseTrace) -> List[Dict[str, Any]]:
    """Every parameter as a layer of its part: a ``setting`` (1-D), or a matrix with its neurons,
    its synapses and, per way it was read, the activity it read (``training_only``: a matrix no
    lived moment used; ``token``: one used as values)."""
    out = []
    for weight, (parameter, part, name) in state.weights.items():
        n = int(parameter.numel())
        if parameter.dim() < 2:
            out.append({"part": part, "name": name, "kind": "setting", "numel": n})
            continue
        use = state.uses.get(weight)
        ways = list(use["ways"].items()) if use and use["ways"] else []
        if ways:
            kind = "matrix"
        elif use and "token" in use["how"]:
            kind = "token"
        else:
            kind = "training_only"
        shape = [int(s) for s in parameter.shape]
        neurons = sum(o for (o, _), _ in ways) if ways else shape[0]
        inputs = ways[0][0][1] if ways else n // max(1, shape[0])
        out.append({"part": part, "name": name, "kind": kind, "numel": n, "shape": shape, "neurons": int(neurons),
                    "inputs": int(inputs),
                    "ways": [{"neurons": o, "inputs": i, "reads": sorted([s[0], s[1], c] for s, c in read.items())}
                             for (o, i), read in ways]})
    return out


def _from(source: Sequence[str], parts: Set[str]) -> Key:
    """A source as ``(part or input, layer)``: a node's output is its part's ``(its output)`` when
    the node is a part, else an input from outside the brain (``in:<node>``)."""
    node, layer = source[0], source[1]
    if node.startswith("@"):
        name = node[1:]
        return (name, "(its output)") if name in parts else ("in:" + name, "")
    return node, layer


def shares(layer: Dict[str, Any], parts: Set[str]) -> List[Tuple[Key, Fraction]]:
    """Where a matrix's synapses are, as ``((part or input, layer read), fraction)``: evenly by way
    it was read, then by part, then by layer of that part (the module's rules). A matrix that read
    nothing traced (``training_only``, ``token``) is all inside its own part."""
    reading = [w for w in layer.get("ways", ()) if w["reads"]]
    if layer["kind"] != "matrix" or not reading:
        return [((layer["part"], ""), Fraction(1))]
    out: Dict[Key, Fraction] = defaultdict(Fraction)
    for way in reading:
        by_part: Dict[str, Set[str]] = defaultdict(set)
        for source in way["reads"]:
            part, read = _from(source, parts)
            by_part[part].add(read)
        for part, reads in by_part.items():
            for read in reads:
                out[(part, read)] += Fraction(1, len(reading) * len(by_part) * len(reads))
    return sorted(out.items())


def apportion(total: int, fractions: Sequence[Tuple[Key, Fraction]]) -> List[Tuple[Key, int]]:
    """``total`` whole synapses given out in these fractions by the largest remainder (ties by
    key): every share an integer, their sum exactly ``total``."""
    floors = [(key, int(math.floor(total * f)), total * f - math.floor(total * f)) for key, f in fractions]
    left = total - sum(whole for _, whole, _ in floors)
    order = sorted(range(len(floors)), key=lambda i: (-floors[i][2], floors[i][0]))
    extra = set(order[:left])
    return [(key, whole + (1 if i in extra else 0)) for i, (key, whole, _) in enumerate(floors)]


# ------------------------------------------------------------------------------ the counts
def _about(part: str) -> Dict[str, str]:
    """A part's title, area, band and what it does (``brain_map.CATALOGUE``; the lexicon's from
    ``brain_map.NODES``)."""
    if part == "lexicon":
        return {"title": "Lexicon", "area": "shared by reading and speaking", "band": "language",
                "does": bm.NODES["lexicon"]["does"]}
    entry = bm.CATALOGUE.get(part, {})
    return {k: entry.get(k, part if k == "title" else "") for k in ("title", "area", "band", "does")}


def count(layers: List[Dict[str, Any]], parts: Set[str], streams: Dict[str, int]) -> Dict[str, Any]:
    """Neurons and synapses per part, the links between parts (and from inputs) with their
    layer-to-layer pairs, and the totals."""
    table: Dict[str, Dict[str, int]] = {
        p: {"neurons": 0, "synapses": 0, "inside": 0, "from_parts": 0, "from_inputs": 0, "out": 0,
            "settings": 0, "training_only": 0, "matrices": 0} for p in sorted(parts)}
    links: Dict[Tuple[str, str], Counter] = defaultdict(Counter)
    neurons_of: Dict[Key, int] = {(p, "stream"): w for p, w in streams.items()}
    for layer in layers:
        if layer["kind"] != "setting":
            neurons_of[(layer["part"], layer["name"])] = layer["neurons"]
    for layer in layers:
        row = table[layer["part"]]
        if layer["kind"] == "setting":
            row["settings"] += layer["numel"]
            continue
        row["neurons"] += layer["neurons"]
        row["synapses"] += layer["numel"]
        row["matrices"] += 1
        if layer["kind"] == "training_only":
            row["training_only"] += layer["numel"]
        for (source, read), n in apportion(layer["numel"], shares(layer, parts)):
            if source == layer["part"]:
                row["inside"] += n
            elif source.startswith("in:"):
                row["from_inputs"] += n
                links[(source, layer["part"])][(read, layer["name"])] += n
            else:
                row["from_parts"] += n
                table[source]["out"] += n
                links[(source, layer["part"])][(read, layer["name"])] += n
    out_parts = []
    for part, row in table.items():
        out_parts.append({"id": part, **_about(part), **row})
    out_parts.sort(key=lambda p: (-p["neurons"], p["id"]))
    out_links = []
    for (a, b), pairs in links.items():
        ranked = sorted(pairs.items(), key=lambda item: (-item[1], item[0]))
        out_links.append({
            "from": a, "to": b, "synapses": sum(pairs.values()), "pair_count": len(pairs),
            "pairs": [{"from": f, "from_neurons": neurons_of.get((a, f)), "to": t,
                       "to_neurons": neurons_of.get((b, t)), "synapses": n} for (f, t), n in ranked[:PAIRS_PER_LINK]]})
    out_links.sort(key=lambda link: (-link["synapses"], link["from"], link["to"]))
    inputs = sorted({link["from"] for link in out_links if link["from"].startswith("in:")})
    between_parts = sum(p["from_parts"] for p in out_parts)
    from_inputs = sum(p["from_inputs"] for p in out_parts)
    totals = {
        "neurons": sum(p["neurons"] for p in out_parts), "synapses": sum(p["synapses"] for p in out_parts),
        "inside": sum(p["inside"] for p in out_parts), "between": between_parts + from_inputs,
        "between_parts": between_parts, "from_inputs": from_inputs,
        "settings": sum(p["settings"] for p in out_parts),
        "training_only": sum(p["training_only"] for p in out_parts),
        "links": sum(1 for link in out_links if not link["from"].startswith("in:")),
        "input_links": sum(1 for link in out_links if link["from"].startswith("in:")),
    }
    totals["parameters"] = totals["synapses"] + totals["settings"]
    return {"totals": totals, "parts": out_parts,
            "inputs": [{"id": i, "title": bm.NODES.get(i[3:], {}).get("title") or i[3:].replace("_", " ").capitalize()}
                       for i in inputs],
            "links": out_links}


# ------------------------------------------------------------------------------ what can connect
def _part_of_source(name: str, parts: Set[str]) -> Optional[str]:
    """The part a connectome source is read from: the part of that name, else its region."""
    from brain.regions import connectome as wiring

    return name if name in parts else wiring.SOURCE_REGIONS.get(name)


def connections(brain, cfg, parts: Set[str], weights: Dict[int, Tuple[torch.Tensor, str, str]]) -> Dict[str, Any]:
    """What can still connect: the night's candidate pathways and the day's pathways (from the
    brain map's connectome), and every layer's day trace (``plasticity_layers.eligible``), per part."""
    from brain.plasticity import FastSettings
    from brain.plasticity_layers import eligible
    from brain.regions import connectome as wiring

    settings = FastSettings()
    graph = bm.connectome_map(brain, cfg)
    out: Dict[str, Any] = {"night": {"enabled": bool(graph.get("enabled"))}, "day": {}, "layers": {}}
    if graph.get("enabled"):
        connectome = brain.connectome
        candidates = []
        for name in graph["candidates"]:
            source, target = wiring.unkey(name)
            s, t = connectome.sources[source], connectome.targets[target]
            rank = connectome.rank_for(source, target)
            candidates.append({"name": name, "from": _part_of_source(source, parts),
                               "to": [p for p in wiring.TARGET_REGIONS.get(target, ()) if p in parts],
                               "source_width": s, "target_width": t, "rank": rank,
                               "synapses": rank * s + t * rank, "settings": 2 * s})
        out["night"] = {"enabled": True, "rank": graph["rank"], "max_pathways": graph["max_pathways"],
                        "formed_at_birth": graph["formed_at_birth"], "candidates": candidates,
                        "how": "a candidate forms at night as LayerNorm(source) -> down [rank x source] -> "
                               "up [target x rank]: rank x (source + target) synapses, 2 x source settings"}
        day = []
        for name in graph["fast"]["pathways"]:
            source, target = wiring.unkey(name)
            s, t = connectome.sources[source], connectome.targets[target]
            day.append({"name": name, "from": _part_of_source(source, parts),
                        "to": [p for p in wiring.TARGET_REGIONS.get(target, ()) if p in parts],
                        "reach": s * t, "rank": settings.rank, "holds": settings.rank * (s + t + 1)})
        out["day"] = {"rank": settings.rank, "pathways": day,
                      "how": "a fast trace written every moment by day: it can reshape every synapse between "
                             "the two parts' summaries (source x target) through rank patterns, and holds "
                             "rank x (source + target + 1) numbers"}
    traced, left = eligible(brain)
    per_part: Dict[str, Dict[str, int]] = defaultdict(lambda: {"layers": 0, "language": 0, "reach": 0, "holds": 0})
    rank = settings.layer_rank
    for layer in traced:
        parameter = layer.module._parameters[layer.attr]
        part = weights.get(id(parameter), (None, layer.name.split(".")[0]))[1]
        row = per_part[part]
        row["layers"] += 1
        row["language"] += int(layer.language)
        row["reach"] += layer.d_in * layer.d_out
        row["holds"] += min(rank, layer.d_in, layer.d_out) * (layer.d_in + layer.d_out + 1)
    reasons = Counter(left.values())
    out["layers"] = {"rank": rank, "per_part": dict(sorted(per_part.items())),
                     "traced": len(traced), "reach": sum(r["reach"] for r in per_part.values()),
                     "left_out": [{"why": why, "count": n} for why, n in sorted(reasons.items(), key=lambda x: (-x[1], x[0]))],
                     "how": "every weight matrix of every part carries a low-rank day trace (W + F), made "
                            "permanent at night where it helped (brain/plasticity_layers.py)"}
    return out


# ------------------------------------------------------------------------------ the map
def synapse_map(preset: str) -> Dict[str, Any]:
    """The whole count for ``preset`` at full size on the meta device (see the module's docstring)."""
    state = SynapseTrace()
    with bm.preset_config(preset) as (cfg, notes), tracing(state):
        bm.trace(cfg, "meta", real_encoders=False)
        layers = layers_of(state)
        counted = count(layers, state.parts, state.streams)
        wiring = connections(state.brain, cfg, state.parts, state.weights)
    return {
        "about": "Neurons and synapses of each part of the brain, and the synapses between parts, counted by "
                 "scripts/synapse_map.py from one lived moment traced on the meta device at full size.",
        "preset": preset, "notes": list(notes),
        "rules": {"neuron": "one output unit of a weight matrix (two or more dimensions)",
                  "synapse": "one weight of such a matrix", "setting": "a 1-D value (bias, gain): not a synapse",
                  "stream": "a part's residual sum, once its own layers have added to it, is its own neurons",
                  "split": "a matrix reading several parts: evenly by way it is read, then part, then layer",
                  "lexicon": "the shared word table: half for words read in, half for words chosen out",
                  "training_only": "a matrix no lived moment uses: inside its part"},
        **counted, "streams": dict(sorted(state.streams.items())), "connect": wiring,
        "errors": dict(sorted(state.errors.items())),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    """The command line: count the preset, write the JSON, and print the totals and the largest
    parts and links."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--preset", default="spark-max", choices=bm.PRESETS)
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="the JSON file to write")
    args = parser.parse_args(argv)
    torch.set_num_threads(max(1, min(torch.get_num_threads(), 4)))
    started = time.time()
    result = synapse_map(args.preset)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    totals = result["totals"]
    big = lambda n: f"{n / 1e6:,.1f}M" if n >= 1e5 else f"{n:,}"  # noqa: E731
    print(f"{args.preset}: {totals['neurons']:,} neurons, {big(totals['synapses'])} synapses "
          f"({big(totals['inside'])} inside parts, {big(totals['between_parts'])} between parts, "
          f"{big(totals['from_inputs'])} from inputs), {big(totals['settings'])} settings; "
          f"{totals['links']} links between parts ({time.time() - started:.0f} s)")
    for part in result["parts"][:8]:
        print(f"  {part['id']:20s} {part['neurons']:>10,} neurons  {big(part['inside']):>9} inside  "
              f"{big(part['from_parts']):>8} from parts  {big(part['out']):>8} out")
    for link in [x for x in result["links"] if not x["from"].startswith("in:")][:8]:
        print(f"  {link['from']:20s} -> {link['to']:20s} {big(link['synapses']):>9}")
    print(f"  wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
