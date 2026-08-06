"""Mixing the corpora — the engine the developmental curriculum drives.

Each capability learns from a different diet, and the proportions change with age: an
infant brain gets video and speech and no reading at all; a twelve-year-old's is mostly
text. This sampler draws one whole batch at a time from a single corpus, choosing which
corpus by the curriculum's current weights.

Whole batches rather than mixed ones, because the corpora have genuinely different
shapes — a speech utterance is not a video sequence — and a batch that mixed them could
not be collated or fed to one set of losses. The trainer dispatches on the source tag.
"""

from __future__ import annotations

import random
from typing import Callable, Dict, Iterator, Mapping, Tuple, Union

Weights = Mapping[str, float]
WeightSource = Union[Weights, Callable[[], Weights]]


class MixedCorpusSampler:
    """Draws batches from several loaders at curriculum-weighted ratios.

    ``weights`` may be a callable, re-read before every batch, so the curriculum can
    shift the diet continuously as simulated age advances without rebuilding anything.
    A source weighted zero is never touched — during the perception stage the text
    loader should not even be spun up.
    """

    def __init__(self, loaders: Mapping[str, object], weights: WeightSource, seed: int = 0):
        if not loaders:
            raise ValueError("MixedCorpusSampler needs at least one loader")
        self.loaders = dict(loaders)
        self._weights = weights
        self._rng = random.Random(seed)
        self._iterators: Dict[str, Iterator] = {}

    def current_weights(self) -> Dict[str, float]:
        """Active, normalized weights over sources that exist and are non-zero."""
        raw = self._weights() if callable(self._weights) else self._weights
        active = {
            name: float(weight)
            for name, weight in raw.items()
            if name in self.loaders and float(weight) > 0.0
        }
        total = sum(active.values())
        if total <= 0.0:
            raise ValueError(
                f"No corpus has positive weight (given {dict(raw)}, "
                f"available {sorted(self.loaders)})"
            )
        return {name: weight / total for name, weight in active.items()}

    def _next_from(self, name: str):
        """Next batch from one loader, restarting it if it runs dry."""
        for attempt in range(2):
            iterator = self._iterators.get(name)
            if iterator is None:
                iterator = self._iterators[name] = iter(self.loaders[name])
            try:
                return next(iterator)
            except StopIteration:
                self._iterators[name] = None if attempt else iter(self.loaders[name])
        raise StopIteration(f"Corpus {name!r} yielded nothing on restart")

    def __iter__(self) -> Iterator[Tuple[str, dict]]:
        while True:
            weights = self.current_weights()
            names = list(weights)
            name = self._rng.choices(names, weights=[weights[n] for n in names], k=1)[0]
            batch = self._next_from(name)
            if isinstance(batch, dict):
                # Authoritative, and overwrites whatever the default collate made of a
                # per-sample tag (it turns a string field into a list of strings).
                batch["source"] = name
            yield name, batch
