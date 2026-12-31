"""How far a night's text training moves the inherited speech's own weights, against its prefix.

    python scripts/measure_night_speech.py                         # 10 text steps, a tiny donor, CPU
    python scripts/measure_night_speech.py --steps 30 --json /tmp/night-speech.json

The night trains its language with the trainer's own text step (``brain/agency/sleep.py``:
``trainer.step("text", ...)``), and every trainable parameter of speech takes it: the donor's
decoder blocks and final norm (inherited, copied and never frozen), the word table and head, and
the prefix projections that put the brain's state and workspace into speech (grown from random).
This measures, per group, how far that moves them: the relative change ``||W_after - W_before|| /
||W_before||`` and the root-mean-square step of one weight.

Nothing is downloaded. The donor is a tiny made-up decoder of the real donor's architecture (its
hybrid blocks at toy widths, random weights, its norms perturbed as ``tests/test_language_donor.py``
makes its donors), its tokenizer a byte-pair vocabulary trained on a paragraph of prose; it is
grafted into a small brain (``donor.graft``) exactly as a new life inherits. The steps are the
night's (``trainer.step("text", ...)`` on windows of that prose, at a newborn's full plasticity,
with the trainer's schedule). What a tiny random donor cannot show: how a pretrained donor's
weights, whose scale and curvature differ, move under the same steps.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch                                                       # noqa: E402

#: The prose the tokenizer and the night's windows are made from.
PROSE = ("the quick brown fox jumps over the lazy dog while the cat watches from the warm windowsill "
         "and the kettle starts to sing. after the rain the street was quiet again, and she put the "
         "book back on the shelf before the light in the kitchen went out. ") * 60
#: Speech's parameters by what they are: the prefix (grown here), the lexicon and head (the
#: donor's table), and the inherited decoder (its blocks and final norm). First match wins.
GROUPS = (("prefix projections", ("state_proj", "context_proj", "prefix_norm")),
          ("word table and head", ("embedding", "head")),
          ("inherited decoder", ("blocks", "norm")))


def make_donor(folder: Path, vocab: int = 300, seed: int = 0) -> Path:
    """A tiny donor of the real one's architecture written to ``folder`` with its tokenizer (trained on ``PROSE``); returns
    the tokenizer's path."""
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    from brain.core.tokenizer import BPETokenizer

    folder.mkdir(parents=True, exist_ok=True)
    book = folder.parent / "book.txt"
    book.write_text(PROSE, encoding="utf-8")
    tokenizer_path = folder.parent / "tokenizer.json"
    tokenizer = BPETokenizer.train([book], vocab_size=vocab, save_to=tokenizer_path)
    torch.manual_seed(seed)
    config = Qwen3_5TextConfig(
        vocab_size=tokenizer.vocab_size, hidden_size=64, intermediate_size=128, num_hidden_layers=6,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, linear_num_key_heads=2,
        linear_num_value_heads=4, linear_key_head_dim=8, linear_value_head_dim=8, tie_word_embeddings=True)
    model = Qwen3_5ForCausalLM(config).eval()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "norm" in name or "dt_bias" in name or "A_log" in name:
                parameter.add_(torch.randn_like(parameter) * 0.3)
    model.save_pretrained(folder)
    shutil.copy(tokenizer_path, folder / "tokenizer.json")
    return tokenizer_path


def grafted_brain(folder: Path, tokenizer_path: Path, seed: int = 1):
    """A small brain built to inherit from the donor in ``folder`` and grafted (``donor.graft``),
    with its configuration."""
    from brain.brain import Brain
    from brain.config import Config
    from brain.regions import donor

    cfg = dataclasses.replace(
        Config(), tokenizer=f"bpe:{tokenizer_path}", model_dim=64, transformer_heads=4, memory_dim=96,
        transformer_layers=4, frame_encoder_layers=1, temporal_encoder_layers=1, auditory_layers=1,
        text_encoder_layers=2, language_production_layers=1, narrative_layers=1, video_frames=2,
        num_object_slots=3, workspace_audio_tokens=4, workspace_text_tokens=4, workspace_memory_tokens=2,
        text_tokens=32, param_dtype="fp32", sequence_length=2, negative_queue_size=64, warmup_steps=2,
        lifetime_experience_hours=1.0, language_init=f"donor:{folder}")
    cfg = donor.resolve(cfg, log=lambda _: None)
    torch.manual_seed(seed)
    brain = Brain(cfg)
    donor.graft(brain, cfg, log=lambda _: None)
    return brain, cfg


def windows(cfg, count: int) -> torch.Tensor:
    """``count`` rows of the night's shape ``[sequence_length, text_tokens]`` cut from ``PROSE``."""
    from brain.data.tokenizer import tokenizer_for

    tokenizer = tokenizer_for(cfg)
    per_row = cfg.sequence_length * cfg.text_tokens
    ids = tokenizer.encode(PROSE, max_tokens=len(PROSE))
    ids = ids[ids.ne(int(getattr(tokenizer, "pad_id", 0)))]
    rows = []
    for index in range(count):
        start = (index * 37) % max(1, len(ids) - per_row)
        rows.append(ids[start:start + per_row].reshape(cfg.sequence_length, cfg.text_tokens))
    return torch.stack(rows)


def group_of(name: str) -> str:
    """Which of ``GROUPS`` a parameter of speech belongs to (``other`` for none)."""
    first = name.split(".")[0]
    return next((group for group, keys in GROUPS if first in keys), "other")


def movement(before: Dict[str, torch.Tensor], after: Dict[str, torch.Tensor]) -> Dict[str, Dict[str, float]]:
    """Per group: its parameters, the relative change of their norm-concatenated weights
    (``||after - before|| / ||before||``) and the root-mean-square step of one weight."""
    sums: Dict[str, List[float]] = {}
    for name, old in before.items():
        delta = (after[name] - old).double()
        entry = sums.setdefault(group_of(name), [0.0, 0.0, 0.0])
        entry[0] += float(delta.pow(2).sum())
        entry[1] += float(old.double().pow(2).sum())
        entry[2] += old.numel()
    return {group: {"parameters": int(n), "relative_change": math.sqrt(change) / max(math.sqrt(size), 1e-12),
                    "rms_step": math.sqrt(change / max(n, 1)), "rms_weight": math.sqrt(size / max(n, 1))}
            for group, (change, size, n) in sorted(sums.items())}


def measure(steps: int = 10, batch: int = 4, seed: int = 0) -> Dict[str, object]:
    """Graft a tiny donor, take ``steps`` of the night's text steps on ``batch`` windows of prose,
    and return how far each group of speech's weights moved, with the language loss before and
    after."""
    from brain.agency.sleep import window_bytes
    from brain.curriculum import Curriculum
    from brain.data.tokenizer import _CACHE
    from brain.training import LifespanTrainer

    work = Path(tempfile.mkdtemp(prefix="night-speech-"))
    try:
        tokenizer_path = make_donor(work / "donor", seed=seed)
        brain, cfg = grafted_brain(work / "donor", tokenizer_path, seed=seed + 1)
        trainer = LifespanTrainer(brain, cfg, torch.device("cpu"), total_steps=max(steps * 5, 50),
                                  curriculum=Curriculum(cfg))
        speech = brain.language_production
        before = {n: p.detach().clone() for n, p in speech.named_parameters() if p.requires_grad}
        text = windows(cfg, batch)
        losses = []
        for _ in range(int(steps)):
            metrics = trainer.step("text", {"text": text, "text_present": torch.ones(text.shape[:2], dtype=torch.bool),
                                            "text_bytes": window_bytes(list(text), cfg)})
            losses.append(float(metrics["language_model"]))
        after = {n: p.detach().clone() for n, p in speech.named_parameters() if n in before}
        return {"steps": int(steps), "batch": int(batch), "learning_rate": float(cfg.learning_rate),
                "optimizer": trainer.optimizer_name, "language_loss": {"first": losses[0], "last": losses[-1]},
                "groups": movement(before, after)}
    finally:
        for key in [k for k in _CACHE if str(work) in str(k[0])]:     # this run's tokenizer only
            _CACHE.pop(key, None)
        shutil.rmtree(work, ignore_errors=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """The command line: measure, print a line a group, and write the JSON with ``--json``."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=int, default=10, help="the night's text steps to take")
    parser.add_argument("--batch", type=int, default=4, help="windows of prose a step")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", default="", help="also write the result here")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    result = measure(args.steps, args.batch, args.seed)
    loss = result["language_loss"]
    print(f"{result['steps']} text steps ({result['optimizer']}, learning rate {result['learning_rate']:g}): "
          f"language loss {loss['first']:.3f} -> {loss['last']:.3f}")
    for group, row in result["groups"].items():
        print(f"  {group:22s} {row['parameters']:>8,} parameters  relative change {row['relative_change']:.2%}  "
              f"rms step {row['rms_step']:.2e} (rms weight {row['rms_weight']:.2e})")
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
