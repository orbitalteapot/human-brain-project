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
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from brain.data.subvocab import (  # noqa: E402
    Respeller, SubVocabTokenizer, SubVocabulary, _Vocabulary, always_kept, fingerprint,
    load_teacher_tokenizer, select_kept,
)

PROSE = {".txt", ".text", ".md"}
SUBTITLES = {".srt", ".vtt"}
TRANSCRIPTS = {".jsonl"}
READABLE = PROSE | SUBTITLES | TRANSCRIPTS

_BLOCK_CHARS = 1 << 20      # read this much at a time, as the text loader does
_PIECE_CHARS = 1 << 16      # and encode it in pieces this size, as one parallel batch
THRESHOLDS = (1, 2, 3, 5, 10, 20, 50, 100, 1000)


# ------------------------------------------------------------------- reading
def find_sources(root: Path) -> List[Path]:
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


def split_pieces(text: str, size: int = _PIECE_CHARS) -> List[str]:
    """Cut a block into pieces for one parallel batch encode.

    Cuts go after a line break that is followed by visible text, so a run of blank
    lines — which byte-level pre-tokenizers keep together as one token — is never split.
    """
    pieces = []
    start = 0
    while len(text) - start > size:
        cut = start + size
        while cut < len(text) and not (text[cut - 1] == "\n" and not text[cut].isspace()):
            cut += 1
        pieces.append(text[start:cut])
        start = cut
    if start < len(text):
        pieces.append(text[start:])
    return pieces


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


def count_corpus(
    tokenizer,
    roots: Sequence[Path],
    max_bytes: Optional[int] = None,
    seed: int = 0,
    report_every: float = 15.0,
) -> List[Tally]:
    """Count teacher token usage under every root, streaming.

    With a byte budget each root reads up to its share (``quotas``), its files drawn in
    a seeded random order so a sample spans the whole root rather than its
    alphabetically first books.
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

    started = last = time.time()
    for tally, files, limit in zip(tallies, listings, limits):
        for path in files:
            if limit is not None and tally.bytes >= limit:
                break
            tally.files += 1
            for block in read_text(path):
                if limit is not None:
                    block = _clip(block, limit - tally.bytes)
                ids = vocab.encode_many(split_pieces(block))
                flat = np.fromiter(itertools.chain.from_iterable(ids), dtype=np.int64)
                if flat.size:
                    tally.counts += np.bincount(flat, minlength=width)[:width]
                tally.bytes += len(block.encode("utf-8"))
                now = time.time()
                if now - last >= report_every:
                    last = now
                    total = sum(t.bytes for t in tallies)
                    tokens = sum(t.tokens for t in tallies)
                    print(
                        f"  {total / 1e6:,.0f} MB · {tokens / 1e6:,.1f}M tokens · "
                        f"{total / 1e6 / max(now - started, 1e-9):,.1f} MB/s · {path.name}",
                        flush=True,
                    )
                if limit is not None and tally.bytes >= limit:
                    break
    return tallies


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


def main(argv: Optional[Sequence[str]] = None) -> int:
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
    args = parser.parse_args(argv)
    if args.min_count < 1:
        parser.error("--min-count must be at least 1")
    max_bytes = int(args.max_bytes) if args.max_bytes else None

    print(f"Teacher tokenizer {args.teacher}")
    tokenizer = load_teacher_tokenizer(args.teacher)
    width = int(tokenizer.vocab_size)
    always = always_kept(tokenizer)
    required = always["bytes"] + always["special"]
    print(f"  {width:,} tokens · 256 byte tokens and {len(always['special'])} specials "
          f"always kept")

    print("\nCounting" + (f" a sample of about {max_bytes:,} bytes" if max_bytes else ""))
    started = time.time()
    tallies = count_corpus(tokenizer, args.roots, max_bytes=max_bytes, seed=args.seed)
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
