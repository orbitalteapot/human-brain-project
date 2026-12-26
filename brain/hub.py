"""The one door to the Hugging Face hub: a living system reads its weights from the cache.

The being is kept isolated: nothing of it reaches the internet but its own computer's
look-ups, and those only through the house's read-only web gateway
(``world/web_gateway.py``, ``docs/computer.md``), never from this process. Every
pretrained thing it borrows (the frozen senses, the speaker model, the teacher, the
donor, their tokenizers and configs) is read from this machine's Hugging Face cache,
with the hub libraries switched to offline mode for the load. Without that switch,
``transformers`` asks the hub for a newer revision on every load, even when the files
are already cached.

Weights reach a machine once, when its owner runs ``python scripts/fetch_models.py``.
That script and ``fetch`` here are the only code that downloads anything. A load whose
files are not cached fails with ``NotFetched``, which names the command to run.
``NotFetched`` is an ``OSError`` and a ``ValueError``, the two errors a missing model
raised before, so callers that caught those keep working.
"""

from __future__ import annotations

import contextlib
import os
from typing import Callable, Iterator, Optional, Sequence, TypeVar

T = TypeVar("T")

#: What a model folder needs: weights, configs, tokenizer files, the card.
PATTERNS = ("*.json", "*.safetensors", "tokenizer*", "*.txt", "*.model", "*.md")


class NotFetched(OSError, ValueError):
    """A model, tokenizer or config is not in this machine's Hugging Face cache."""


def fetch_command(name: str) -> str:
    """How the owner fetches ``name``. In the containers (``HBP_CONTAINER``) the models volume
    is read-only to everything that loads from it: ``./hbp fetch`` on the host fills it."""
    if os.environ.get("HBP_CONTAINER"):
        # Callers put the command in backticks: this closes the first and opens the last.
        return f"./hbp fetch` on the host, outside the containers; it runs `scripts/fetch_models.py {name}"
    return f"python scripts/fetch_models.py {name}"


@contextlib.contextmanager
def offline() -> Iterator[None]:
    """The hub libraries in offline mode for a while. ``local_files_only`` alone still
    lets ``huggingface_hub`` reach the hub while it builds its request headers, so the
    module-level flag is what keeps a load on this machine."""
    from huggingface_hub import constants

    before = constants.HF_HUB_OFFLINE
    constants.HF_HUB_OFFLINE = True
    try:
        yield
    finally:
        constants.HF_HUB_OFFLINE = before


def cached(load: Callable[..., T], name: str, *args, **kwargs) -> T:
    """``load(name, *args, local_files_only=True, **kwargs)`` with the hub offline. A
    local folder is loaded as it is."""
    with offline():
        try:
            return load(name, *args, local_files_only=True, **kwargs)
        except NotFetched:
            raise
        except (OSError, ValueError) as error:
            # The reason as the library gave it (a file missing, a file unreadable), then
            # what to do if the model was never fetched.
            raise NotFetched(f"{name} could not be read from this machine's Hugging Face "
                             f"cache ({type(error).__name__}: {error}); if it was never "
                             f"fetched, fetch it once with `{fetch_command(name)}`") from error


def fetch(name: str, patterns: Optional[Sequence[str]] = None, revision: Optional[str] = None) -> str:
    """Download ``name`` into this machine's cache and return its folder. This is the only
    function here that uses the network. Weights come as safetensors, or as ``.bin`` when
    the repository has no safetensors. ``revision``: a commit of the repository to take
    (the advisor's is pinned: ``brain/machines.py`` ``ADVISOR_MODELS``), else its newest."""
    from huggingface_hub import snapshot_download

    allowed = list(patterns or PATTERNS)
    folder = snapshot_download(name, allow_patterns=allowed, revision=revision)
    from pathlib import Path

    if not any(Path(folder).rglob("*.safetensors")) and "*.bin" not in allowed:
        folder = snapshot_download(name, allow_patterns=allowed + ["*.bin"], revision=revision)
    return folder
