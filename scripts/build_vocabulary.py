"""Cut a teacher's vocabulary down to the tokens this corpus actually uses.

    python scripts/build_vocabulary.py --teacher hf:Qwen/Qwen3.5-9B \\
        corpora/gutenberg corpora/video --out checkpoints/vocabulary.json
    python scripts/build_vocabulary.py --teacher bpe:checkpoints/tokenizer.json \\
        corpora/text --max-bytes 2e9 --min-count 5

and then train with ``tokenizer = "sub:checkpoints/vocabulary.json"``.

The brain speaks its teacher's vocabulary for life, and at 248,320 tokens and a width of
2,816 that vocabulary is a 699M-parameter lexicon, most of whose rows are scripts and
code a corpus of English books and one person's spoken life never contains. Those rows
take no gradient as input or target; they are paid for and learn nothing. This counts
which teacher tokens the corpus really uses, keeps every one seen at least
``--min-count`` times, and always keeps the 256 byte tokens and every special token, so
that any cut token can still be re-spelled and no text becomes unrepresentable (see
``brain/data/subvocab.py``).

What it reads, recursively under each root:

    .txt .text .md      prose, as the reading corpus is read
    .srt .vtt           subtitle sidecars beside the videos: cue text only
    .jsonl              the repository's own *.transcript.jsonl sidecars: "text" fields

Counting streams a block at a time into one fixed array per root, so memory is bounded
by the vocabulary, not the corpus. ``--max-bytes`` reads a sample instead of
everything, drawn from every root in turn so a small root (a life's transcripts) is not
crowded out by a large one (a library). The thresholds table it prints is the trade-off
to choose ``--min-count`` from: kept rows against how many extra positions the cut costs.

**On the owner's other machines** (``--distributed``): the corpus is still read here,
in the same order and with the same sample, but the blocks are packed into shards
(``--shard-bytes``) and each shard is counted wherever there is room — by this machine
(``--local-workers``) or as a ``vocab_count`` task, shipped with the teacher's
``tokenizer.json``, on an enrolled device (``docs/distributed.md``). A shard keeps its
blocks apart, so each is cut and encoded exactly as here, and the counts are summed
here: the result is byte-identical to counting alone. Before anything is sent, the
shipped tokenizer is checked to give this tokenizer's ids on a sample; if it does not,
everything is counted here. A shard a device fails, or answers wrongly, is counted here.

    python scripts/build_vocabulary.py --teacher hf:Qwen/Qwen3.5-9B corpora/text \\
        corpora/video --distributed
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from brain.data.subvocab import (  # noqa: E402
    Respeller, SubVocabTokenizer, SubVocabulary, _Vocabulary, always_kept, fingerprint,
    load_teacher_tokenizer, select_kept,
)
# One cut for this script and the devices that count shards of it (the ``vocab_count``
# task): cuts after a line break followed by visible text, so a run of blank lines —
# which byte-level pre-tokenizers keep together as one token — is never split, and a
# count made here and one made elsewhere are of the same pieces.
from brain.distributed.tasks import split_pieces  # noqa: E402

PROSE = {".txt", ".text", ".md"}
SUBTITLES = {".srt", ".vtt"}
TRANSCRIPTS = {".jsonl"}
READABLE = PROSE | SUBTITLES | TRANSCRIPTS

_BLOCK_CHARS = 1 << 20      # read this much at a time, as the text loader does
THRESHOLDS = (1, 2, 3, 5, 10, 20, 50, 100, 1000)


# ------------------------------------------------------------------- reading
def find_sources(root: Path) -> List[Path]:
    """The readable files under ``root`` (by their ending, ``READABLE``), sorted; a readable file given
    as the root is its own list."""
    root = Path(root)
    if root.is_file():
        return [root] if root.suffix.lower() in READABLE else []
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in READABLE)


def _prose(path: Path) -> Iterator[str]:
    """Blocks cut after a line break, so no word is split across two encodes."""
    pending = ""
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        while True:
            block = handle.read(_BLOCK_CHARS)
            if not block:
                break
            text = pending + block
            cut = text.rfind("\n")
            if cut == -1:
                pending = text
                continue
            text, pending = text[: cut + 1], text[cut + 1:]
            yield text
    if pending:
        yield pending


_TIMING = re.compile(r"-->")
_TAG = re.compile(r"<[^>]*>|\{\\[^}]*\}")


def _cue_text(block: List[str]) -> List[str]:
    """The spoken lines of one blank-line-separated subtitle block.

    SRT is ``index / timing / text``; WebVTT is ``[identifier] / timing / text``, plus
    header, NOTE, STYLE and REGION blocks that carry no speech. Everything after the
    timing line is text; a block with no timing line is speech only if it is not one of
    those headers or a bare number.
    """
    for position, line in enumerate(block):
        if _TIMING.search(line):
            spoken = block[position + 1:]
            break
    else:
        if block[0].startswith(("WEBVTT", "NOTE", "STYLE", "REGION")):
            return []
        spoken = [line for line in block if not line.isdigit()]
    return [text for text in (_TAG.sub("", line).strip() for line in spoken) if text]


def _subtitles(path: Path) -> Iterator[str]:
    """Cue text from SRT or WebVTT, without numbers, timings, headers or styling.

    Markup is stripped because it is not language anyone spoke: an ``<i>`` in a subtitle
    file would otherwise count as English the brain needs a row for.
    """
    lines: List[str] = []
    block: List[str] = []
    size = 0
    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        for raw in itertools.chain(handle, [""]):
            line = raw.strip()
            if line:
                block.append(line)
                continue
            if block:
                for text in _cue_text(block):
                    lines.append(text)
                    size += len(text) + 1
                block = []
            if size >= _BLOCK_CHARS:
                yield "\n".join(lines) + "\n"
                lines, size = [], 0
    if lines:
        yield "\n".join(lines) + "\n"


def _transcript(path: Path) -> Iterator[str]:
    """The "text" of each line of a ``*.transcript.jsonl`` sidecar; others skipped."""
    lines: List[str] = []
    size = 0
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            try:
                record = json.loads(raw)
            except ValueError:
                continue
            text = str(record.get("text", "")).strip() if isinstance(record, dict) else ""
            if text:
                lines.append(text)
                size += len(text) + 1
            if size >= _BLOCK_CHARS:
                yield "\n".join(lines) + "\n"
                lines, size = [], 0
    if lines:
        yield "\n".join(lines) + "\n"


def read_text(path: Path) -> Iterator[str]:
    """A file's text in blocks to count, read as its kind is (prose, subtitles' cue text, transcripts'
    ``text`` fields); a file that cannot be read is skipped with a word."""
    suffix = path.suffix.lower()
    try:
        if suffix in SUBTITLES:
            yield from _subtitles(path)
        elif suffix in TRANSCRIPTS:
            yield from _transcript(path)
        else:
            yield from _prose(path)
    except OSError as error:
        print(f"  skipped {path}: {error}", file=sys.stderr)


# ------------------------------------------------------------------ counting
class Tally:
    """Token counts for one root, in a fixed array the size of the vocabulary."""

    def __init__(self, root: Path, width: int):
        self.root = root
        self.counts = np.zeros(width, dtype=np.int64)
        self.files = 0
        self.bytes = 0

    @property
    def tokens(self) -> int:
        """How many tokens were counted for this root."""
        return int(self.counts.sum())


def quotas(sizes: Sequence[int], budget: Optional[int]) -> List[Optional[int]]:
    """Split a byte budget fairly between roots of very different sizes.

    Water-filling: every root gets an equal share, a root smaller than its share is read
    whole, and what it leaves unused is shared among the rest. A life's transcripts —
    megabytes beside a library's gigabytes — are then read completely instead of being
    outvoted, and the library fills the remainder.
    """
    if budget is None:
        return [None] * len(sizes)
    out: List[Optional[int]] = [None] * len(sizes)
    remaining, open_roots = int(budget), sorted(range(len(sizes)), key=lambda i: sizes[i])
    while open_roots:
        share = remaining // len(open_roots)
        index = open_roots[0]
        if sizes[index] <= share:
            out[index] = int(sizes[index])
            remaining -= int(sizes[index])
            open_roots.pop(0)
            continue
        for index in open_roots:
            out[index] = share
        break
    return out


def _clip(block: str, limit: int) -> str:
    """At most about ``limit`` bytes of ``block``, cut after a line break if one is near."""
    if len(block.encode("utf-8")) <= limit:
        return block
    text = block.encode("utf-8")[:limit].decode("utf-8", errors="ignore")
    cut = text.rfind("\n")
    return text[: cut + 1] if cut > limit // 2 else text


def blocks(tallies: Sequence[Tally], listings: Sequence[List[Path]],
           limits: Sequence[Optional[int]]) -> Iterator[tuple]:
    """``(root index, path, block)`` in counting order, each block clipped to what is
    left of its root's quota. Each root's ``files`` and ``bytes`` are kept as it goes —
    the reading, and so the sample, is the same however the blocks are counted."""
    for index, (tally, files, limit) in enumerate(zip(tallies, listings, limits)):
        for path in files:
            if limit is not None and tally.bytes >= limit:
                break
            tally.files += 1
            for block in read_text(path):
                if limit is not None:
                    block = _clip(block, limit - tally.bytes)
                yield index, path, block
                tally.bytes += len(block.encode("utf-8"))
                if limit is not None and tally.bytes >= limit:
                    break


def count_block(vocab: _Vocabulary, block: str, width: int) -> np.ndarray:
    """Token counts of one block: cut into pieces, encoded as one parallel batch."""
    ids = vocab.encode_many(split_pieces(block))
    flat = np.fromiter(itertools.chain.from_iterable(ids), dtype=np.int64)
    if not flat.size:
        return np.zeros(width, dtype=np.int64)
    return np.bincount(flat, minlength=width)[:width].astype(np.int64, copy=False)


def count_corpus(
    tokenizer,
    roots: Sequence[Path],
    max_bytes: Optional[int] = None,
    seed: int = 0,
    report_every: float = 15.0,
    coordinator=None,
    shard_bytes: int = 16_000_000,
    local_workers: int = 1,
) -> List[Tally]:
    """Count teacher token usage under every root, streaming.

    With a byte budget each root reads up to its share (``quotas``), its files drawn in
    a seeded random order so a sample spans the whole root rather than its
    alphabetically first books. With a ``coordinator`` the counting is shared with the
    owner's enrolled devices (``count_distributed``); the counts are the same.
    """
    vocab = _Vocabulary(tokenizer)
    width = int(tokenizer.vocab_size)
    tallies = [Tally(Path(root), width) for root in roots]
    rng = random.Random(seed)
    listings = []
    for tally in tallies:
        files = find_sources(tally.root)
        if max_bytes is not None:
            rng.shuffle(files)
        listings.append(files)
        print(f"  {tally.root}: {len(files):,} readable files")
    sizes = [sum(_size(p) for p in files) for files in listings] if max_bytes else []
    limits = quotas(sizes, max_bytes) if max_bytes else [None] * len(tallies)
    stream = blocks(tallies, listings, limits)

    if coordinator is not None:
        sample = _sample(listings)
        shipped = shippable_tokenizer(tokenizer, sample)
        if shipped is None:
            print("  the tokenizer cannot be shipped so that a device's ids are this "
                  "machine's ids; counting here alone")
        else:
            count_distributed(vocab, tallies, stream, coordinator, shipped,
                              shard_bytes=shard_bytes, local_workers=local_workers,
                              report_every=report_every)
            return tallies

    started = last = time.time()
    for index, path, block in stream:
        tally = tallies[index]
        tally.counts += count_block(vocab, block, width)
        now = time.time()
        if now - last >= report_every:
            last = now
            total = sum(t.bytes for t in tallies) + len(block.encode("utf-8"))
            tokens = sum(t.tokens for t in tallies)
            print(
                f"  {total / 1e6:,.0f} MB · {tokens / 1e6:,.1f}M tokens · "
                f"{total / 1e6 / max(now - started, 1e-9):,.1f} MB/s · {path.name}",
                flush=True,
            )
    return tallies


# ---------------------------------------------------------- counting elsewhere
def _sample(listings: Sequence[List[Path]], chars: int = 1 << 16) -> str:
    """Text to check a shipped tokenizer on: the start of each root's first file, and
    a line of scripts and symbols the corpus may not have."""
    parts = ["Ellingsworth's 1987 summer — ø, é, ß, 日本語, Ελληνικά, кириллица, "
             "\t tabs\tand  spaces,\r\nCRLF, emoji 🙂, <tags> & {braces}\n\n\n"]
    for files in listings:
        for path in files[:1]:
            parts.append(next(iter(read_text(path)), "")[:chars])
    return "\n".join(parts)


def shippable_tokenizer(tokenizer, sample: str) -> Optional[Tuple[bytes, bool]]:
    """``(tokenizer.json bytes, add_special_tokens)`` with which a worker's
    ``tokenizers`` gives exactly the ids ``_Vocabulary.encode_many`` gives here — or
    None when that cannot be had (checked on ``sample``, not assumed).

    A ``BPETokenizer`` is a ``tokenizers.Tokenizer`` already, encoded with its defaults.
    A ``transformers`` tokenizer is its Rust backend called with
    ``add_special_tokens=False`` and no truncation or padding, which is how it is called
    here.
    """
    vocab = _Vocabulary(tokenizer)
    try:
        from tokenizers import Tokenizer

        if vocab.raw:
            raw, special = vocab.backend.to_str(), True
        else:
            backend = getattr(vocab.backend, "backend_tokenizer", None)
            if backend is None:
                return None
            data = json.loads(backend.to_str())
            data["truncation"] = None
            data["padding"] = None
            raw, special = json.dumps(data, ensure_ascii=False), False
        rebuilt = Tokenizer.from_str(raw)
        pieces = split_pieces(sample)
        theirs = [e.ids for e in rebuilt.encode_batch(pieces, add_special_tokens=special)]
        if theirs != vocab.encode_many(pieces):
            return None
        return raw.encode("utf-8"), special
    except Exception as error:
        print(f"  could not prepare the tokenizer for shipping: {error}", file=sys.stderr)
        return None


MAX_SHARD_BLOCKS = 1024     # a shard's block lengths travel in the task's header


def shards(stream: Iterator[tuple], shard_bytes: int) -> Iterator[Tuple[int, List[str]]]:
    """Consecutive blocks of one root, up to about ``shard_bytes`` characters."""
    root, pending, size = None, [], 0
    for index, _path, block in stream:
        if pending and (index != root or size + len(block) > shard_bytes
                        or len(pending) >= MAX_SHARD_BLOCKS):
            yield root, pending
            pending, size = [], 0
        root = index
        pending.append(block)
        size += len(block)
    if pending:
        yield root, pending


def count_distributed(vocab: _Vocabulary, tallies: Sequence[Tally], stream: Iterator[tuple],
                      coordinator, shipped: Tuple[bytes, bool], *, shard_bytes: int,
                      local_workers: int, report_every: float = 15.0) -> None:
    """Map: shards counted here and on enrolled devices. Reduce: summed here, into each
    root's array, in whatever order they finish (integer sums: the order is moot)."""
    from brain.distributed import tasks
    from brain.distributed.fanout import Fanout

    raw, special = shipped
    digest = hashlib.sha256(raw).hexdigest()
    width = len(tallies[0].counts) if tallies else 0

    def here(shard) -> np.ndarray:
        counts = np.zeros(width, dtype=np.int64)
        for block in shard[1]:
            counts += count_block(vocab, block, width)
        return counts

    def there(shard):
        params, body = tasks.pack_vocab_count(raw, shard[1], add_special_tokens=special)
        return params, body, None

    def received(result) -> Optional[np.ndarray]:
        """A device's counts as an array, or None if they cannot be right."""
        if result.verified is False or (result.meta or {}).get("tokenizer_sha256") != digest:
            return None
        try:
            pairs = json.loads(result.body.decode("utf-8"))["counts"]
            ids = np.array([int(i) for i, _ in pairs], dtype=np.int64)
            values = np.array([int(c) for _, c in pairs], dtype=np.int64)
        except (ValueError, KeyError, TypeError):
            return None
        if ids.size and (ids.min() < 0 or ids.max() >= width or values.min() < 0):
            return None
        if int(values.sum()) != int((result.meta or {}).get("tokens", -1)):
            return None
        counts = np.zeros(width, dtype=np.int64)
        np.add.at(counts, ids, values)
        return counts

    fan = Fanout(coordinator, "vocab_count", local=here if local_workers else None,
                 local_workers=local_workers, remote=there, fallback=True,
                 lookahead=max(2, local_workers) + 4,
                 on_wait=lambda text: print(f"  ({text})"))
    started = last = time.time()
    by_device: Dict[str, int] = {}
    for outcome in fan.run(shards(stream, shard_bytes)):
        root, texts = outcome.item
        if outcome.error is not None:
            raise RuntimeError(f"a shard could not be counted: {outcome.error}")
        counts = outcome.value if not outcome.remote else received(outcome.value)
        device = outcome.device
        if counts is None:
            print(f"  {device} answered a shard wrongly; counting it here", file=sys.stderr)
            counts, device = here(outcome.item), "local"
        tallies[root].counts += counts
        by_device[device] = by_device.get(device, 0) + sum(len(t) for t in texts)
        now = time.time()
        if now - last >= report_every:
            last = now
            total = sum(t.bytes for t in tallies)
            tokens = sum(t.tokens for t in tallies)
            print(f"  {total / 1e6:,.0f} MB read · {tokens / 1e6:,.1f}M tokens counted · "
                  + " · ".join(f"{name} {chars / 1e6 / max(now - started, 1e-9):,.1f} "
                               f"MB/s" for name, chars in sorted(by_device.items())),
                  flush=True)
    if by_device:
        print("  counted: " + " · ".join(f"{name} {chars / 1e6:,.1f} M chars"
                                         for name, chars in sorted(by_device.items())))


def _size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


# ------------------------------------------------------------------ measuring
def measure(counts: np.ndarray, lengths: np.ndarray, cut: np.ndarray) -> Dict[str, float]:
    """What a cut costs on a body of text.

    ``counts`` are teacher token counts, ``lengths`` each token's re-spelled length in
    student positions, ``cut`` which tokens were dropped.

    ``coverage``  the fraction of the teacher's tokens that map across unchanged.
    ``respelled`` the average number of student positions a cut token becomes.
    ``growth``    how much longer the brain's sequences are than the teacher's.
    """
    total = int(counts.sum())
    if total == 0:
        return {"tokens": 0, "coverage": 1.0, "respelled": 0.0, "growth": 1.0}
    cut_tokens = int(counts[cut].sum())
    respelled = float((counts[cut] * lengths[cut]).sum() / cut_tokens) if cut_tokens else 0.0
    return {
        "tokens": total,
        "coverage": 1.0 - cut_tokens / total,
        "respelled": respelled,
        "growth": int((counts * lengths).sum()) / total,
    }


def lexicon_parameters(rows: int, dim: int) -> int:
    """The tied embedding/head matrix plus the head's bias, one row per token."""
    return rows * (dim + 1)


def _teacher_spec_for(spec: str, out: Path) -> str:
    """Record a ``bpe:`` path relative to the output file when it sits beside it, so the
    checkpoint folder can move as a whole; anything else is kept as given."""
    kind, _, rest = spec.partition(":")
    if kind != "bpe":
        return spec
    path = Path(rest).resolve()
    folder = out.resolve().parent
    try:
        return f"bpe:{path.relative_to(folder)}"
    except ValueError:
        return f"bpe:{path}"


def main(argv: Optional[Sequence[str]] = None, *, coordinator=None) -> int:
    """The command line (the module docstring): count the corpus (here, or here and on the enrolled
    devices), print the thresholds table, check that the cut tokenizer gives back a piece of the corpus
    exactly, and write the vocabulary. Returns 1, writing nothing, when there is no text or the check
    fails. ``coordinator``: a running one to count with (the tests'); else ``--distributed`` starts the
    owner's."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("roots", nargs="+", type=Path, help="corpus folders or files")
    parser.add_argument("--teacher", required=True, help="hf:<model> or bpe:<tokenizer.json>")
    parser.add_argument("--out", type=Path, default=Path("checkpoints/vocabulary.json"))
    parser.add_argument("--min-count", type=int, default=10,
                        help="keep tokens seen at least this often (default 10)")
    parser.add_argument("--max-bytes", type=float, default=None,
                        help="read a sample of about this many bytes instead of everything")
    parser.add_argument("--model-dim", type=int, default=2816,
                        help="the brain's width, for the parameter arithmetic (default 2816)")
    parser.add_argument("--seed", type=int, default=0, help="sampling order with --max-bytes")
    parser.add_argument("--distributed", action="store_true",
                        help="also count on the owner's enrolled devices (same result)")
    parser.add_argument("--shard-bytes", type=float, default=16e6,
                        help="text per shard with --distributed (default 16e6 characters)")
    parser.add_argument("--local-workers", type=int, default=1,
                        help="shards counted at once on this machine with --distributed "
                             "(each already uses every core; 0: only on the devices)")
    parser.add_argument("--devices", type=Path, default=None,
                        help="device registry (default ~/.brain/devices.json)")
    parser.add_argument("--port", type=int, default=None,
                        help="coordinator port (default $BRAIN_COORDINATOR_PORT or 47475)")
    parser.add_argument("--wait-for-devices", type=float, default=15.0, metavar="SECONDS",
                        help="with --distributed, how long to wait for enrolled workers "
                             "to connect before counting (more may join later)")
    args = parser.parse_args(argv)
    if args.min_count < 1:
        parser.error("--min-count must be at least 1")
    if args.local_workers < 0 or args.shard_bytes < 1:
        parser.error("--local-workers must be 0 or more, --shard-bytes positive")
    max_bytes = int(args.max_bytes) if args.max_bytes else None

    print(f"Teacher tokenizer {args.teacher}")
    tokenizer = load_teacher_tokenizer(args.teacher)
    width = int(tokenizer.vocab_size)
    always = always_kept(tokenizer)
    required = always["bytes"] + always["special"]
    print(f"  {width:,} tokens · 256 byte tokens and {len(always['special'])} specials "
          f"always kept")

    print("\nCounting" + (f" a sample of about {max_bytes:,} bytes" if max_bytes else "")
          + (" here and on the owner's enrolled devices" if args.distributed else ""))
    started = time.time()
    own = args.distributed and coordinator is None
    if own:
        from brain.distributed.fanout import owner_coordinator

        coordinator = owner_coordinator(args.devices, args.port)
    try:
        if args.distributed:
            from brain.distributed.fanout import wait_for_devices

            wait_for_devices(coordinator, "vocab_count", args.wait_for_devices)
        tallies = count_corpus(
            tokenizer, args.roots, max_bytes=max_bytes, seed=args.seed,
            coordinator=coordinator if args.distributed else None,
            shard_bytes=int(args.shard_bytes), local_workers=args.local_workers)
    finally:
        if own:
            coordinator.stop()
    counts = np.sum([t.counts for t in tallies], axis=0)
    total_bytes = sum(t.bytes for t in tallies)
    total_tokens = int(counts.sum())
    if total_tokens == 0:
        print("No text found under those roots; nothing to count.", file=sys.stderr)
        return 1
    seen = int((counts > 0).sum())
    print(f"  {sum(t.files for t in tallies):,} files · {total_bytes / 1e6:,.1f} MB · "
          f"{total_tokens:,} tokens ({total_bytes / total_tokens:.2f} bytes/token) · "
          f"{seen:,} distinct ids seen · {time.time() - started:,.0f} s")

    # The trade-off table: one re-spelling table per threshold, all from one Respeller.
    respeller = Respeller(tokenizer)
    full = lexicon_parameters(width, args.model_dim)
    print(f"\nLexicon at width {args.model_dim}: {width:,} rows = {full / 1e6:,.1f}M parameters")
    print(f"  {'min-count':>9}  {'kept':>9}  {'coverage':>9}  {'re-spelled':>10}  "
          f"{'longer':>7}  {'lexicon':>9}  {'saved':>9}")
    chosen = None
    for threshold in sorted(set(THRESHOLDS) | {args.min_count}):
        kept = select_kept(counts, threshold, required)
        t2s = np.full(width, -1, dtype=np.int64)
        t2s[kept] = np.arange(len(kept))
        offsets, _ = respeller.table(t2s)
        lengths = np.diff(offsets)
        cut = t2s < 0
        stats = measure(counts, lengths, cut)
        params = lexicon_parameters(len(kept), args.model_dim)
        mark = " <" if threshold == args.min_count else ""
        print(f"  {threshold:>9,}  {len(kept):>9,}  {stats['coverage']:>9.3%}  "
              f"{stats['respelled']:>10.2f}  {stats['growth'] - 1:>7.2%}  "
              f"{params / 1e6:>8.1f}M  {(full - params) / 1e6:>8.1f}M{mark}")
        if threshold == args.min_count:
            chosen = (kept, lengths, cut, stats)

    kept, lengths, cut, stats = chosen
    cut_seen = np.flatnonzero((counts > 0) & cut)
    cut_bytes = (
        float(np.average([len(respeller.token_bytes(int(i))) for i in cut_seen],
                         weights=counts[cut_seen]))
        if cut_seen.size else 0.0
    )
    per_root = {}
    for tally in tallies:
        root_stats = measure(tally.counts, lengths, cut)
        per_root[str(tally.root)] = {
            "files": tally.files, "bytes": tally.bytes, **root_stats,
        }
    saved = full - lexicon_parameters(len(kept), args.model_dim)

    print(f"\nAt --min-count {args.min_count}: keep {len(kept):,} of {width:,} tokens "
          f"({len(kept) / width:.1%})")
    print(f"  coverage   {stats['coverage']:.3%} of corpus tokens map across unchanged")
    print(f"  re-spelled a cut token becomes {stats['respelled']:.2f} kept tokens on average "
          f"(it is {cut_bytes:.2f} bytes long)")
    print(f"  longer     sequences grow {stats['growth'] - 1:.2%} against the teacher's")
    for root, values in per_root.items():
        print(f"    {root}: coverage {values['coverage']:.3%}, "
              f"+{values['growth'] - 1:.2%} longer, {values['bytes'] / 1e6:,.1f} MB")
    print(f"  saves      {saved / 1e6:,.1f}M parameters at width {args.model_dim} "
          f"({saved * 2 / 1e9:.2f} GB in bf16, before optimizer state)")

    subvocab = SubVocabulary(
        teacher=_teacher_spec_for(args.teacher, args.out),
        teacher_vocab_size=width,
        kept=kept,
        counts=counts[kept].tolist(),
        fingerprint=fingerprint(tokenizer, kept),
        meta={
            "built": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "min_count": args.min_count,
            "model_dim": args.model_dim,
            "sampled_bytes": max_bytes,
            "roots": [str(r) for r in args.roots],
            "files": sum(t.files for t in tallies),
            "bytes": total_bytes,
            "seen": seen,
            "always": {"bytes": len(always["bytes"]), "special": always["special"]},
            "respelled_bytes": cut_bytes,
            "parameters_saved": saved,
            **stats,
            "per_root": per_root,
        },
    )
    # Proves the file is usable before anyone trains on it: the tokenizer it describes
    # must build, and must reproduce a piece of the corpus exactly.
    check = SubVocabTokenizer(tokenizer, subvocab, respeller=respeller)
    first = next((p for t in tallies for p in find_sources(t.root)[:1]), None)
    sample = next(iter(read_text(first)), "")[:20_000] if first is not None else ""
    if check.decode(check.encode_ids(sample)) != tokenizer.decode(tokenizer.encode(sample)):
        print("!! Round trip through the sub-vocabulary differs from the teacher's own; "
              "not writing it.", file=sys.stderr)
        return 1
    path = subvocab.save(args.out)
    print(f"\nWrote {path} — train with tokenizer='sub:{path}'")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
    sys.exit(main())
