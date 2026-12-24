"""Fetch, once, the pretrained models a machine serves: the only download of a model.

    python scripts/fetch_models.py --role gpu-pc     # the senses, the speaker model, the teacher
    python scripts/fetch_models.py --role spark --preset spark-donor   # the teacher's tokenizer, the donor
    python scripts/fetch_models.py Qwen/Qwen3.5-9B   # named models, whole
    python scripts/fetch_models.py --tokenizer Qwen/Qwen3.5-9B   # a tokenizer and config only
    python scripts/fetch_models.py --role gpu-pc --list          # what it would fetch, nothing more

The being is kept isolated: once its machines are set up, nothing in the running system
reaches the internet. Every model is read from the machine's Hugging Face cache with the
hub offline (``brain/hub.py``), and a model that is not cached fails with a message that
names this script. Run it on each machine while it still has internet, then each model is
loaded back from the cache with the network off, which shows that the machine can serve
it without a connection.

Roles:

* ``gpu-pc`` (feature, teacher and ASR host): DINOv2-B and Whisper large-v3-turbo (the
  frozen senses; Whisper whole, decoder and processor too, is also the ASR host's model
  for visitors' spoken words, ``world/asr_host.py``), the speaker model (voice prints),
  and the teacher's weights (``--teacher``, default the Spark's teacher, Qwen3.5-9B).
* ``spark`` (the brain): the teacher's tokenizer and config (the teacher runs on the GPU
  PC, but the brain speaks its vocabulary), and the donor's weights when the preset
  inherits language (``--preset spark-donor``: Qwen3.5-2B-Base, the plain pretrained
  model; ``--preset spark-donor-chat``: the chat model Qwen3.5-2B — docs/friendship.md).
* ``all``: both, for a single machine that serves everything.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

#: Tokenizer and config files only: what the Spark needs of a teacher it does not run.
TOKENIZER_PATTERNS = ("*.json", "tokenizer*", "*.txt", "*.model", "*.tiktoken", "*.md")

WHOLE, TOKENIZER = "whole", "tokenizer"


def teacher_model(preset: Optional[str], teacher: Optional[str]) -> Optional[str]:
    from brain.teachers import choose_teacher, model_id

    if teacher:
        return model_id(teacher)
    choice = choose_teacher(preset or "spark", "auto")
    return model_id(choice.name) if choice is not None else None


def donor_model(preset: Optional[str]) -> Optional[str]:
    from brain.config import Config, apply_preset

    if not preset:
        return None
    cfg = apply_preset(Config(), preset)
    init = str(getattr(cfg, "language_init", "") or "")
    return init.split(":", 1)[1] if init.startswith("donor:") else None


def plan(role: str, preset: Optional[str] = None,
         teacher: Optional[str] = None) -> List[Tuple[str, str, str]]:
    """``(name, what, why)`` for each model the role needs, in fetch order."""
    from brain.config import Config
    from brain.regions.frozen import SPEAKER_MODEL

    cfg = Config()
    wanted: List[Tuple[str, str, str]] = []
    model = teacher_model(preset, teacher)
    if role in ("gpu-pc", "all"):
        from world.asr_host import MODEL as ASR_MODEL

        words = "visitors' spoken words (ASR host)"
        same = cfg.hearing_encoder == ASR_MODEL
        wanted += [(cfg.vision_encoder, WHOLE, "vision (frozen sense, feature host)"),
                   (cfg.hearing_encoder, WHOLE, "hearing (frozen sense, feature host)"
                    + (f"; {words}" if same else "")),
                   (SPEAKER_MODEL, WHOLE, "voice prints (people memory, feature host)")]
        if not same:
            wanted.append((ASR_MODEL, WHOLE, words))
        if model:
            wanted.append((model, WHOLE, "the teacher (teacher host)"))
    if role in ("spark", "all"):
        if model and not any(name == model for name, _, _ in wanted):
            wanted.append((model, TOKENIZER, "the teacher's vocabulary (the brain speaks it)"))
        donor = donor_model(preset)
        if donor:
            wanted.append((donor, WHOLE, "the donor (inherited language, read at the run's start)"))
    return wanted


def check(name: str, what: str) -> str:
    """Load ``name`` back from the cache with the hub offline; say what it is."""
    from brain import hub

    if what == TOKENIZER:
        from transformers import AutoTokenizer

        tokenizer = hub.cached(AutoTokenizer.from_pretrained, name)
        return f"tokenizer with {len(tokenizer):,} entries"
    from transformers import AutoConfig

    config = hub.cached(AutoConfig.from_pretrained, name)
    return f"{type(config).__name__}"


def licence_lines(folder: str) -> str:
    card = Path(folder) / "README.md"
    if not card.exists():
        return "(no card fetched: check its page for the licence)"
    lines = [line.strip() for line in card.read_text(errors="replace").splitlines()
             if "licen" in line.lower() and line.strip()]
    return " / ".join(lines[:3]) if lines else "(no licence line on the card: check its page)"


def fetch_all(wanted: Sequence[Tuple[str, str, str]]) -> int:
    from brain import hub

    failed = 0
    for name, what, why in wanted:
        print(f"{name} ({'tokenizer and config' if what == TOKENIZER else 'whole'}): {why}")
        try:
            folder = hub.fetch(name, TOKENIZER_PATTERNS if what == TOKENIZER else None)
            print(f"  cached in {folder}")
            print(f"  licence: {licence_lines(folder)}")
            print(f"  loads with the network off: {check(name, what)}")
        except Exception as error:      # one model's failure does not stop the others
            failed += 1
            print(f"  FAILED: {type(error).__name__}: {error}")
    if failed:
        print(f"\n{failed} of {len(wanted)} could not be fetched; run this again to retry.")
        return 1
    print(f"\nAll {len(wanted)} cached. This machine can now serve them without the internet.")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", help="models to fetch whole, by hub name")
    parser.add_argument("--role", choices=("gpu-pc", "spark", "all"),
                        help="what this machine serves")
    parser.add_argument("--preset", default=None,
                        help="the brain's preset (the Spark's teacher and donor follow it)")
    parser.add_argument("--teacher", default=None, help="the teacher, if not the preset's")
    parser.add_argument("--tokenizer", action="append", default=[], metavar="NAME",
                        help="fetch only this model's tokenizer and config")
    parser.add_argument("--list", action="store_true", help="say what would be fetched, and stop")
    args = parser.parse_args(argv)

    wanted = plan(args.role, args.preset, args.teacher) if args.role else []
    wanted += [(name, WHOLE, "asked for") for name in args.names]
    wanted += [(name, TOKENIZER, "asked for") for name in args.tokenizer]
    whole = {name for name, what, _ in wanted if what == WHOLE}
    seen = set()
    wanted = [(name, what, why) for name, what, why in wanted          # a tokenizer comes
              if not (what == TOKENIZER and name in whole)              # with a whole model
              and not ((name, what) in seen or seen.add((name, what)))]
    if not wanted:
        parser.error("give --role, model names, or --tokenizer NAME")
    if args.list:
        for name, what, why in wanted:
            print(f"{name:40s} {what:9s} {why}")
        return 0
    return fetch_all(wanted)


if __name__ == "__main__":
    sys.exit(main())
