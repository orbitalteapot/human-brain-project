"""Sleep: what it was told in conversation reaches the weights.

In conversation the self can choose to consult a model. What it is told goes to
episodic memory, marked ``told``, and to a journal inside the text corpus — and until
now nothing else happened to it. The next *full* training run would read the journal,
which on a life-sized run is weeks away. Between conversations nothing reached the
weights, so asking was how it heard things and never how it learned them.

Humans consolidate during sleep, and this is that step, done the way the rest of the
project does things: measured, and refused when the measurement says it did harm.

**What is trained.** Text steps through ``trainer.step("text", batch)``, so the loss,
the optimizer, the learning-rate schedule and distillation from a configured teacher
are exactly what training uses. Nothing here is a second training loop with its own
idea of how language is learned.

**Replay is what makes it safe.** Training on a few kilobytes of new material alone is
the textbook recipe for catastrophic forgetting: the weights move to fit the journal and
whatever they encoded before is overwritten. So every batch interleaves journal windows
with windows of the ordinary corpus — ``journal_share`` of the rows, a quarter by
default, spread evenly over rows and steps. The ordinary text is in the gradient at
every step, so the being is re-reading what it already knew while it learns what is
new.

**Two measurements, before and after**, both the brain's own next-token loss with no
gradient and in eval mode, on fixed windows so the difference is caused by the sleep and
not by which text happened to be drawn:

* on the journal windows — did it learn what it was told;
* on a held-out slice of the ordinary corpus that the sleep never trains on — did it
  forget. Held out means held out: those windows are skipped by the replay stream, or
  replay would be training on the very text that measures forgetting.

**The guard.** If held-out loss rises by more than ``max_forgetting`` (relative, 2% by
default) the sleep is undone: the brain, its EMA target, the step count, the
developmental clock and the schedule are restored to what they were before it began.
A non-finite loss is treated the same way. The optimizer's moments are not rolled back
(snapshotting them would double the optimizer's memory); neither ``sleep.py`` nor
``talk.py`` saves after a refusal, so nothing of an undone sleep reaches disk.

**What was consolidated is marked**, as a byte offset in ``<journal>.consolidated``,
only when the sleep is kept, at the end of a whole passage (``passage_end``: one a turn by day
is still appending when the night reads waits for the next sleep). The next sleep consolidates only what came after it; the
full training run still reads the whole journal, because the marker is not a ``.txt``
file and the journal itself is never edited. Episodes in the episodic store that came
from being told are marked ``consolidated`` too — and keep their source. Sleeping on
something it was told does not turn it into something it saw.

**Replay is not new experience**, so it writes no episodes. ``text_step`` normally
keeps a trace of surprising passages as ``reading``; during sleep that would file the
journal — things it was *told* — as things it *read*, which is a source-memory error,
so the trace is suppressed for the duration.

What this is not: a guarantee. Two percent of held-out loss is a threshold, not a proof
that nothing of value was lost, and a held-out slice of a few dozen windows is a sample
of what it knows, not all of it. It is the cheap check that makes leaving it unattended
reasonable.
"""

from __future__ import annotations

import copy
import json
import math
import os
import random
import tempfile
import time
import weakref
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Union

import torch

from ..data.text import TextCorpusDataset, find_text
from ..data.tokenizer import ByteTokenizer, tokenizer_for
from ..teacher import reading_losses

# The schedule length ``train.py`` uses when no ``--max-steps`` is given, which is how
# ``run_pipeline.py`` launches it. The learning-rate schedule is a closure over this, so
# a sleep must rebuild it with the same value to resume at the rate training had reached.
TRAINING_TOTAL_STEPS = 200_000
DEFAULT_MINUTES = 20.0

# A journal written to within this many seconds may be in the middle of a passage (a turn by
# day appends one as the night reads it); one older is whole, however it ends.
SETTLED_SECONDS = 60.0

# How far into each corpus file the held-out sample may reach: 256 KB of bytes at the
# default width, well past a Gutenberg licence header. Reading every byte of a large
# file to sample a few windows would make the measurement cost more than the sleep.
_SCAN_WINDOWS = 1024


# ------------------------------------------------------------------ the marker
def marker_path(journal: Union[str, Path]) -> Path:
    """``journal.txt`` -> ``journal.txt.consolidated``: beside it, and not ``.txt``, so
    the text loaders never read it as prose."""
    journal = Path(journal)
    return journal.with_suffix(journal.suffix + ".consolidated")


def passage_end(raw: bytes, start: int = 0, settled: bool = False) -> int:
    """Where the journal's whole passages end, from ``start``: every passage ends with a blank
    line (``Mind._learn``: a question, its answer and ``\n\n``), and a passage still being
    written when it was read (a turn by day appending as the night reads it) is left for the
    next sleep, so the marker never falls inside one. ``settled`` (nothing written lately):
    all of it is whole, however it ends."""
    if settled or raw.endswith(b"\n\n"):
        return len(raw)
    cut = raw.rfind(b"\n\n", start)
    return cut + 2 if cut >= 0 else start


def consolidated_offset(journal: Union[str, Path]) -> int:
    """How many bytes of the journal earlier sleeps have already consolidated."""
    path = marker_path(journal)
    try:
        return max(int(json.loads(path.read_text(encoding="utf-8"))["offset"]), 0)
    except (OSError, ValueError, KeyError, TypeError):
        return 0


def _write_marker(journal: Path, offset: int, report: Dict[str, object]) -> None:
    path = marker_path(journal)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps({
        "offset": int(offset),
        "updated": time.time(),
        "journal_loss": [report["journal_loss_before"], report["journal_loss_after"]],
        "corpus_loss": [report["corpus_loss_before"], report["corpus_loss_after"]],
    }, indent=1), encoding="utf-8")
    temporary.replace(path)


# ----------------------------------------------------------------- the windows
def _window_tokens(cfg, sequence_length: int) -> int:
    return sequence_length * cfg.text_tokens


def _count_tokens(cfg, text: str) -> int:
    """Tokens ``text`` becomes in the configured vocabulary."""
    tokenizer = tokenizer_for(cfg)
    if isinstance(tokenizer, ByteTokenizer):
        return len(text.encode("utf-8"))
    return len(tokenizer.encode_ids(text))


def _windows_from_text(text: str, cfg, sequence_length: int, limit: int) -> List[torch.Tensor]:
    """Up to ``limit`` windows of ``text``, tokenized exactly as the corpus loader does.

    Written to a scratch file and read through ``TextCorpusDataset`` rather than encoded
    here, so the journal and the corpus can never end up in different token spaces.
    """
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "journal.txt"
        path.write_text(text, encoding="utf-8")
        dataset = TextCorpusDataset(path, cfg, sequence_length=sequence_length, repeat=False)
        windows: List[torch.Tensor] = []
        for item in dataset:
            windows.append(item["text"])
            if len(windows) >= limit:
                break
    return windows


def window_bytes(rows, cfg) -> torch.Tensor:
    """UTF-8 bytes of prose covered by each ``[sequence_length, text_tokens]`` row.

    The same rule ``TextCorpusDataset`` applies: one byte a non-pad token in the byte
    vocabulary, the decoded text's UTF-8 length in any other.
    """
    tokenizer = tokenizer_for(cfg)
    if isinstance(tokenizer, ByteTokenizer):
        return torch.tensor([int((row != ByteTokenizer.PAD).sum()) for row in rows])
    return torch.tensor([
        len(tokenizer.decode(row.reshape(-1).tolist()).encode("utf-8")) for row in rows
    ])


def journal_windows(
    new: str, older: str, cfg, sequence_length: int
) -> List[torch.Tensor]:
    """Windows that cover all of ``new``, the part of the journal not yet consolidated.

    The loader drops a trailing partial window so the model never reads padding inside
    prose. On a corpus that loses nothing worth having; on a journal it would lose the
    end of the newest answer every time. So the new material is followed by filler —
    earlier journal text, already consolidated, or failing that one more copy of the
    new text when it is at least a window long — and exactly as many windows are taken
    as the new material needs. The last one ends in filler instead of being dropped.

    Less than one window of material in the whole journal yields nothing: it waits for
    the next thing it is told rather than being padded or tiled into a window.
    """
    width = _window_tokens(cfg, sequence_length)
    tokens = _count_tokens(cfg, new)
    needed = math.ceil(tokens / width)
    if needed == 0:
        return []
    # Earlier entries first; the copy only matters when they are too short to finish
    # the last window. Sixteen bytes a token is more than any subword vocabulary uses.
    filler = [older[-width * 16:].strip("\n")] if older.strip() else []
    if tokens >= width:
        filler.append(new.strip("\n"))
    content = "\n\n".join([new.rstrip("\n")] + filler) + "\n\n" if filler else new
    return _windows_from_text(content, cfg, sequence_length, limit=needed)


def held_out_windows(
    paths: Sequence[Path], cfg, sequence_length: int, count: int, seed: int
) -> List[torch.Tensor]:
    """A fixed sample of the ordinary corpus, spread across files.

    The first windows of a stream would all come from one book — and the first window
    of a Gutenberg book is its licence header, the most predictable text it contains.
    So files are visited in a seeded order and each contributes a reservoir sample of
    its first ``_SCAN_WINDOWS`` windows. Deterministic for a given seed, so before and
    after are measured on identical text.
    """
    rng = random.Random(seed)
    order = list(paths)
    rng.shuffle(order)
    per_file = max(1, math.ceil(count / max(len(order), 1)))
    chosen: List[torch.Tensor] = []
    for path in order:
        if len(chosen) >= count:
            break
        reservoir: List[torch.Tensor] = []
        dataset = TextCorpusDataset(path, cfg, sequence_length=sequence_length, repeat=False)
        for seen, item in enumerate(dataset):
            if seen >= _SCAN_WINDOWS:
                break
            if len(reservoir) < per_file:
                reservoir.append(item["text"])
            else:
                slot = rng.randint(0, seen)
                if slot < per_file:
                    reservoir[slot] = item["text"]
        chosen.extend(reservoir[: count - len(chosen)])
    return chosen


def _key(window: torch.Tensor) -> bytes:
    return window.contiguous().numpy().tobytes()


def _replay_stream(
    paths: Sequence[Path], cfg, sequence_length: int, exclude: set, seed: int,
    books: int = 8,
):
    """Ordinary corpus windows, forever, never one of the held-out windows.

    Drawn from ``books`` files at once, in random turn. One stream read front to back
    would replay a single book for the whole of a short sleep, and what protects
    against forgetting is breadth: a gradient that keeps touching everything it knew,
    not one novel it knew. Within a file the order is kept, as training keeps it.
    """
    rng = random.Random(seed)
    queue: List[Path] = []
    reading: List = []
    skipped = barren = 0
    while True:
        while len(reading) < min(books, len(paths)):
            if not queue:
                queue = list(paths)
                rng.shuffle(queue)
            reading.append(iter(TextCorpusDataset(
                queue.pop(), cfg, sequence_length=sequence_length, repeat=False,
            )))
        turn = rng.randrange(len(reading))
        try:
            window = next(reading[turn])["text"]
        except StopIteration:
            reading.pop(turn)
            barren += 1
            if barren > 2 * len(paths) + 8:
                raise ValueError("no file in the ordinary corpus is a window long") from None
            continue
        if _key(window) in exclude:
            skipped += 1
            if skipped > 10_000:
                raise ValueError(
                    "the ordinary corpus is too small to hold out a measurement slice "
                    "and still have anything left to replay; lower eval_windows"
                )
            continue
        skipped = barren = 0
        yield window


def corpus_paths(corpus: Union[str, Path], journal: Union[str, Path]) -> List[Path]:
    """The ordinary corpus: every text file under ``corpus`` except the journal."""
    journal = Path(journal).resolve()
    return [p for p in find_text(corpus) if p.resolve() != journal]


# ------------------------------------------------------------ the measurement
@torch.no_grad()
def language_loss(trainer, windows: Sequence[torch.Tensor], batch_size: int = 8) -> float:
    """Mean next-token cross-entropy of the brain's own language path, in nats/token.

    Eval mode and no gradient: a measurement, not a step. The same hidden-state and
    chunked-head path ``text_step`` trains, without a teacher, so it reads what the
    brain itself predicts.
    """
    model = trainer.model
    was_training = model.training
    model.eval()
    broca = model.language_production
    total, count = 0.0, 0
    try:
        for start in range(0, len(windows), batch_size):
            tokens = torch.stack(list(windows[start:start + batch_size])).to(trainer.device)
            tokens = tokens.reshape(tokens.shape[0], -1)
            with trainer._autocast():
                hidden = broca.language_hidden(tokens)
                loss = reading_losses(hidden, broca.head, tokens)["language_model"]
            predicted = tokens.shape[0] * (tokens.shape[1] - 1)
            total += float(loss) * predicted
            count += predicted
    finally:
        model.train(was_training)
    return total / max(count, 1)


def _spread(windows: Sequence[torch.Tensor], limit: int) -> List[torch.Tensor]:
    """At most ``limit`` windows, evenly spaced, so a long backlog is sampled throughout."""
    if len(windows) <= limit:
        return list(windows)
    stride = len(windows) / limit
    return [windows[int(i * stride)] for i in range(limit)]


# ------------------------------------------------------------ the snapshot
#: Where undo snapshots go instead of memory: a folder, or "" for memory. Unset, a
#: machine whose GPU shares the CPU's memory (a DGX Spark) writes them to disk.
SNAPSHOT_DIR_ENV = "HBP_SNAPSHOT_DIR"


def snapshot_folder(trainer) -> Optional[Path]:
    """The folder a snapshot of ``trainer`` is written to, or None to keep it in memory.

    On a discrete card a snapshot in the host's memory costs the card nothing. Where the
    GPU and the CPU share one pool (unified memory), "off the device" is the same pool:
    two nested snapshots of the weights and the EMA target held there were the largest
    thing a night allocated beside the trainer (``brain.hardware.life_plan``), so there
    they go to a file under ``$HBP_SNAPSHOT_DIR``, else ``~/.cache/hbp/snapshots`` (the
    life's home, on disk in its container; never ``/tmp``, a memory-backed tmpfs there).
    """
    chosen = os.environ.get(SNAPSHOT_DIR_ENV)
    if chosen is not None:
        return Path(chosen).expanduser() if chosen.strip() else None
    device = getattr(trainer, "device", torch.device("cpu"))
    if torch.device(device).type != "cuda":
        return None
    try:
        unified = bool(getattr(torch.cuda.get_device_properties(torch.device(device)),
                               "is_integrated", False))
    except Exception:  # noqa: BLE001 - no answer: keep it in memory, as before
        return None
    return Path.home() / ".cache" / "hbp" / "snapshots" if unified else None


class _Snapshot:
    """Everything an undone sleep must put back, held on the CPU, or on disk where the
    CPU's memory is the GPU's (``snapshot_folder``).

    The weights are copied off the device so that sleeping a brain that nearly fills
    its card does not need a second card's worth of memory to be reversible.
    """

    def __init__(self, trainer, folder: Optional[Path] = None):
        folder = snapshot_folder(trainer) if folder is None else folder
        self.file: Optional[Path] = None
        if folder is not None:
            folder.mkdir(parents=True, exist_ok=True)
            handle, name = tempfile.mkstemp(prefix="undo-", suffix=".pt", dir=str(folder))
            os.close(handle)
            self.file = Path(name)
            # A storage at a time through torch.save: the weights never sit whole in
            # memory a second time. The file goes when the snapshot does.
            torch.save({"model": trainer.model.state_dict(),
                        "target": trainer.target.state_dict()}, self.file)
            self._remove = weakref.finalize(self, Path.unlink, self.file, True)
            self.model = self.target = None
        else:
            self.model = {k: v.detach().to("cpu", copy=True)
                          for k, v in trainer.model.state_dict().items()}
            self.target = {k: v.detach().to("cpu", copy=True)
                           for k, v in trainer.target.state_dict().items()}
        # What the trainer holds on other machines keeps an undo point there (its own).
        hold = getattr(trainer, "hold_elsewhere", None)
        self.elsewhere = hold() if callable(hold) else None
        self.steps = trainer.steps
        self.curriculum = dict(trainer.curriculum.state())
        self.scheduler = copy.deepcopy(trainer.scheduler.state_dict())
        self.learning_rates = [group["lr"] for group in trainer.optimizer.param_groups]
        self.scaler = (copy.deepcopy(trainer.scaler.state_dict())
                       if trainer.scaler.is_enabled() else None)

    def restore(self, trainer) -> None:
        """Put the trainer back as it was when the snapshot was taken: the weights and the
        target's (from the file, mapped, where it was kept on disk), what it holds on other
        machines, the step count, the curriculum, the schedule, the learning rates and the loss
        scaler."""
        if self.file is not None:
            # Mapped, not read: each tensor is copied into its parameter from the file.
            saved = torch.load(self.file, map_location="cpu", weights_only=True, mmap=True)
            trainer.model.load_state_dict(saved["model"])
            trainer.target.load_state_dict(saved["target"])
            del saved
        else:
            trainer.model.load_state_dict(self.model)
            trainer.target.load_state_dict(self.target)
        if self.elsewhere is not None:
            trainer.restore_elsewhere(self.elsewhere)
        trainer.steps = self.steps
        trainer.curriculum.load_state(self.curriculum)
        trainer.scheduler.load_state_dict(self.scheduler)
        for group, rate in zip(trainer.optimizer.param_groups, self.learning_rates):
            group["lr"] = rate
        if self.scaler is not None:
            trainer.scaler.load_state_dict(self.scaler)


# ------------------------------------------------------------------ sleeping
def sleep(
    trainer,
    journal: Union[str, Path],
    corpus: Union[str, Path],
    episodic=None,
    self_model=None,
    *,
    max_steps: Optional[int] = None,
    minutes: Optional[float] = None,
    batch_size: int = 4,
    journal_share: float = 0.25,
    max_forgetting: float = 0.02,
    eval_windows: int = 32,
    sequence_length: int = 1,
    seed: int = 0,
    log: Optional[Callable[[str], None]] = None,
    log_every: int = 25,
    since: Optional[int] = None,
) -> Dict[str, object]:
    """Consolidate what the journal gained since the last sleep. Returns a report.

    ``since`` trains on the journal from that byte offset instead of from the marker,
    and leaves the marker where it is: a later phase of the same night (tuning, new
    connections) works on what the night began with, after consolidation marked it.

    ``corpus`` is the ordinary text corpus (``corpora/text``); the journal is excluded
    from it wherever it lives. The budget is ``max_steps``, ``minutes``, or whichever
    comes first; measurement is outside it. ``sequence_length`` is in rows of
    ``cfg.text_tokens`` — one by default, short enough that a single consultation fills
    a window. ``self_model`` defaults to the trainer's own.

    Ctrl-C during the steps wakes it early: what was trained so far is measured and
    guarded like any other sleep rather than left half-done and unchecked.
    """
    if max_steps is None and minutes is None:
        raise ValueError("give sleep a budget: max_steps, minutes, or both")
    if not 0.0 < journal_share <= 1.0:
        raise ValueError("journal_share must be in (0, 1]")
    journal, corpus = Path(journal), Path(corpus)
    cfg = trainer.cfg
    self_model = self_model if self_model is not None else trainer.self_model
    say = log or (lambda message: None)

    report: Dict[str, object] = {
        "journal": str(journal), "slept": False, "kept": False, "steps": 0,
        "max_forgetting": max_forgetting, "journal_share": journal_share,
        "unit": "nats/token",
    }

    # ---------------------------------------------------- what is new
    raw = journal.read_bytes() if journal.exists() else b""
    offset = consolidated_offset(journal) if since is None else max(int(since), 0)
    if offset > len(raw):
        say(f"The journal is shorter than its marker ({len(raw)} < {offset} bytes); "
            f"it was replaced, so all of it is new.")
        offset = 0
    settled = not raw or time.time() - journal.stat().st_mtime >= SETTLED_SECONDS
    end = passage_end(raw, offset, settled=settled)          # never inside a passage
    new = raw[offset:end].decode("utf-8", errors="replace")
    older = raw[:offset].decode("utf-8", errors="replace")
    report.update({"offset_before": offset, "offset_after": offset,
                   "new_bytes": end - offset})
    if not new.strip():
        report["reason"] = "nothing new in the journal since the last sleep"
        return report

    told = _windows_or_reason(new, older, cfg, sequence_length, report)
    if not told:
        return report

    # --------------------------------------------- what it already knows
    paths = corpus_paths(corpus, journal)
    if not paths:
        raise ValueError(
            f"no ordinary text under {corpus} besides the journal. Sleep needs it twice: "
            f"to replay, so learning the journal does not overwrite what it knew, and to "
            f"measure whether it did."
        )
    held_out = held_out_windows(paths, cfg, sequence_length, eval_windows, seed)
    if not held_out:
        raise ValueError(f"the ordinary text under {corpus} is shorter than one window")
    replay = _replay_stream(paths, cfg, sequence_length,
                            {_key(w) for w in held_out}, seed + 1)
    measured = _spread(told, eval_windows)

    # --------------------------------------------------------- before
    snapshot = _Snapshot(trainer)
    was_training = trainer.model.training
    journal_before = language_loss(trainer, measured, batch_size)
    corpus_before = language_loss(trainer, held_out, batch_size)
    say(f"Before sleep: what it was told {journal_before:.4f}, "
        f"ordinary reading {corpus_before:.4f} nats/token.")

    # ---------------------------------------------------------- sleep
    # Replay writes no episodes: see the module docstring. Infinity is a threshold no
    # passage clears; the running value is put back afterwards.
    reading_threshold = trainer._reading_threshold
    trainer._reading_threshold = float("inf")
    rng = random.Random(seed)
    order: List[int] = []
    row = 0
    losses: List[float] = []
    distilled: List[float] = []
    started = time.monotonic()
    woken = False
    stepped = int(getattr(trainer, "steps", 0))
    try:
        while True:
            if max_steps is not None and len(losses) >= max_steps:
                break
            if minutes is not None and time.monotonic() - started >= minutes * 60.0:
                break
            rows = []
            for _ in range(batch_size):
                # Bresenham's rule: row r is a journal row when the running count of
                # journal rows ticks over, so the share holds exactly over any span of
                # rows and is spread evenly rather than bunched into whole batches.
                if math.floor((row + 1) * journal_share) > math.floor(row * journal_share):
                    if not order:
                        order = list(range(len(told)))
                        rng.shuffle(order)
                    rows.append(told[order.pop()])
                else:
                    rows.append(next(replay))
                row += 1
            text = torch.stack(rows)
            metrics = trainer.step("text", {
                "text": text,
                "text_present": torch.ones(text.shape[:2], dtype=torch.bool),
                # The bytes of prose each row covers, as the loader reports them: the
                # developmental clock counts reading by bytes, and under a subword
                # vocabulary a token is ~4 of them, so counting tokens would age the
                # being ~4x too slowly while it sleeps.
                "text_bytes": window_bytes(rows, trainer.cfg),
            })
            losses.append(float(metrics["language_model"]))
            distilled.append(float(metrics.get("distillation", 0.0)))
            if log is not None and len(losses) % max(log_every, 1) == 0:
                say(f"  sleep step {len(losses)}: language {losses[-1]:.4f}"
                    + (f", distillation {distilled[-1]:.4f}" if distilled[-1] else ""))
    except KeyboardInterrupt:
        woken = True
        say("  woken early; measuring what the sleep did so far.")
    finally:
        trainer._reading_threshold = reading_threshold
    seconds = time.monotonic() - started

    # ---------------------------------------------------------- after
    journal_after = language_loss(trainer, measured, batch_size)
    corpus_after = language_loss(trainer, held_out, batch_size)
    forgetting = (corpus_after - corpus_before) / max(corpus_before, 1e-9)
    finite = all(math.isfinite(v) for v in (journal_after, corpus_after))
    # Steps that trained something: none where what trains tonight is not on its reading path (only
    # the smallest useful part trains, brain/growth/partial.py). Then nothing was learned, and the
    # journal waits for a night that can (its marker does not move).
    learned_any = int(getattr(trainer, "steps", 0)) > stepped or getattr(trainer, "frozen", None) is None
    kept = finite and forgetting <= max_forgetting and bool(losses) and learned_any

    report.update({
        "slept": bool(losses),
        "kept": kept,
        "woken": woken,
        "steps": len(losses),
        "seconds": round(seconds, 2),
        "journal_windows": len(told),
        "journal_windows_measured": len(measured),
        "corpus_windows_held_out": len(held_out),
        "journal_loss_before": journal_before,
        "journal_loss_after": journal_after,
        "corpus_loss_before": corpus_before,
        "corpus_loss_after": corpus_after,
        "learned": journal_before - journal_after,
        "forgetting": forgetting,
        "mean_step_language_loss": sum(losses) / max(len(losses), 1),
        "distillation": sum(distilled) / max(len(distilled), 1),
        "learning_rate": float(trainer.optimizer.param_groups[0]["lr"]),
    })

    if kept:
        if since is None:
            _write_marker(journal, end, report)
            report["offset_after"] = end
        report["told_episodes"] = _mark_consolidated(episodic)
        report["reason"] = "kept"
    else:
        snapshot.restore(trainer)
        report["told_episodes"] = 0
        report["reason"] = (
            "no steps were taken" if not losses
            else "nothing that trains tonight is on its reading path" if not learned_any
            else "a loss went non-finite" if not finite
            else f"held-out loss rose {forgetting:+.2%}, more than the "
                 f"{max_forgetting:+.2%} allowed"
        )
    trainer.model.train(was_training)

    if losses:
        self_model.remember_self(
            kind="sleep",
            text=_autobiographical(report),
            age_years=float(trainer.curriculum.age_years),
            salience=min(abs(report["learned"]) / max(journal_before, 1e-9), 1.0),
        )
    return report


def _windows_or_reason(new, older, cfg, sequence_length, report) -> List[torch.Tensor]:
    told = journal_windows(new, older, cfg, sequence_length)
    if not told:
        width = _window_tokens(cfg, sequence_length)
        report["reason"] = (
            f"too little to consolidate yet: {_count_tokens(cfg, new)} new tokens, and "
            f"the whole journal does not fill one window of {width}; it will be "
            f"consolidated together with what it is told next"
        )
    return told


def _mark_consolidated(episodic) -> int:
    """Mark told episodes as consolidated. Their source stays ``told``."""
    if episodic is None:
        return 0
    marked = 0
    now = time.time()
    for episode in episodic.episodes:
        if episode is None or episode.source != "told":
            continue
        if "consolidated" in episode.metadata:
            continue
        episode.metadata["consolidated"] = now
        marked += 1
    return marked


def _autobiographical(report: Dict[str, object]) -> str:
    """The sleep in the self-model's words: the measured numbers, not an impression."""
    head = (
        f"slept {report['steps']} steps on {report['new_bytes']} bytes it was told: "
        f"that material {report['journal_loss_before']:.3f} -> "
        f"{report['journal_loss_after']:.3f} nats/token, ordinary reading "
        f"{report['corpus_loss_before']:.3f} -> {report['corpus_loss_after']:.3f} "
        f"({report['forgetting']:+.1%})"
    )
    if report["kept"]:
        return head + "; kept"
    return head + f"; undone, because {report['reason']}"


def describe(report: Dict[str, object]) -> str:
    """A report for a person to read."""
    if not report.get("slept"):
        return f"Did not sleep: {report.get('reason', 'unknown')}."
    lines = [
        f"Slept {report['steps']} steps in {report['seconds']:.0f}s"
        + (" (woken early)" if report.get("woken") else "")
        + f" on {report['new_bytes']} new bytes of the journal "
          f"({report['journal_windows']} windows, a {report['journal_share']:.0%} share "
          f"of every batch).",
        f"  what it was told   {report['journal_loss_before']:.4f} -> "
        f"{report['journal_loss_after']:.4f} {report['unit']}  "
        f"({-report['learned']:+.4f})",
        f"  ordinary reading   {report['corpus_loss_before']:.4f} -> "
        f"{report['corpus_loss_after']:.4f} {report['unit']}  "
        f"({report['forgetting']:+.2%} on {report['corpus_windows_held_out']} held-out "
        f"windows; at most {report['max_forgetting']:+.2%} allowed)",
    ]
    if report.get("distillation"):
        lines.append(f"  distillation from the teacher, mean {report['distillation']:.4f}")
    if report["kept"]:
        lines.append(
            f"Kept. Consolidated up to byte {report['offset_after']} of the journal"
            + (f"; {report['told_episodes']} told episode(s) marked consolidated"
               if report.get("told_episodes") else "")
            + "."
        )
    else:
        lines.append(f"Undone — {report['reason']}. The weights are as they were before.")
    return "\n".join(lines)


# ------------------------------------------------------------ entry points
def training_on(checkpoint: Union[str, Path]):
    """A live training run writing this checkpoint, or None.

    Sleeping a checkpoint that a trainer is also writing would race its saves, and
    whichever wrote last would silently discard the other's work. The training run
    reads the whole journal anyway.
    """
    from ..runlock import held_devices

    checkpoint = Path(checkpoint).resolve()
    for lock in held_devices(checkpoint.parent).values():
        if lock.checkpoint and Path(lock.checkpoint).resolve() == checkpoint:
            return lock
    return None


def text_root(corpora: Union[str, Path]) -> Path:
    """``corpora/text`` when it exists, as ``train.py`` reads it; else ``corpora``."""
    corpora = Path(corpora)
    return corpora / "text" if (corpora / "text").is_dir() else corpora


def sleep_live(
    brain,
    cfg,
    device: torch.device,
    checkpoint: Union[str, Path],
    corpora: Union[str, Path],
    journal: Union[str, Path],
    episodic=None,
    self_model=None,
    loaded_steps: Optional[int] = None,
    total_steps: int = TRAINING_TOTAL_STEPS,
    run: Optional[Callable] = None,
    **options,
) -> Dict[str, object]:
    """Sleep the brain a conversation is using, then hand it back awake.

    ``run`` replaces the sleep itself with another measured round over the same
    trainer — ``tuning.tune`` with a plan the self chose — called as ``sleep`` is.

    A trainer is built around the live brain for the length of the sleep and dropped
    afterwards, so a conversation does not carry an optimizer's memory between sleeps.
    Its optimizer, schedule and clock come from the checkpoint; its weights stay the
    live ones, which carry what the policy learned in this conversation — the part that
    is plastic while awake and otherwise lost when the conversation ends.

    ``loaded_steps`` is the checkpoint's step count when the conversation loaded it. If
    the checkpoint has moved on since, saving would overwrite newer training with this
    older brain, so the sleep is refused. A kept sleep is saved; the report carries
    ``checkpoint_steps`` to pass as ``loaded_steps`` next time.
    """
    from ..curriculum import Curriculum
    from ..training import LifespanTrainer

    checkpoint = Path(checkpoint)
    busy = training_on(checkpoint)
    if busy is not None:
        return {"slept": False, "kept": False, "checkpoint_steps": loaded_steps,
                "reason": f"pid {busy.pid} is training {checkpoint} right now; sleeping "
                          f"it would race that run's saves, and the run reads the journal "
                          f"anyway"}

    # The live weights, off the device: the trainer's load overwrites them with the
    # checkpoint's, and they are put straight back.
    live = {k: v.detach().to("cpu", copy=True) for k, v in brain.state_dict().items()}
    awake_state = copy.deepcopy(brain.self_system.state())
    was_training = brain.training
    trainer = LifespanTrainer(brain, cfg, device, total_steps=total_steps,
                              curriculum=Curriculum(cfg))
    try:
        if checkpoint.exists():
            trainer.load(checkpoint)
            brain.load_state_dict(live)
            brain.self_system.load_state(awake_state)
            if trainer.steps != (loaded_steps or 0):
                return {"slept": False, "kept": False, "checkpoint_steps": loaded_steps,
                        "reason": f"{checkpoint} has moved on since this conversation "
                                  f"loaded it (step {loaded_steps or 0} -> {trainer.steps}); "
                                  f"saving this brain would overwrite that. Restart to "
                                  f"talk to the newer self, then sleep"}
        del live
        if self_model is not None:
            trainer.self_model = self_model
        report = (run or sleep)(trainer, journal, text_root(corpora), episodic,
                                trainer.self_model, **options)
        report["checkpoint_steps"] = loaded_steps
        if report["kept"]:
            saved = trainer.save(checkpoint)
            report["saved"] = bool(saved.get("saved"))
            if report["saved"]:
                report["checkpoint_steps"] = trainer.steps
    finally:
        brain.train(was_training)
        del trainer
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return report
