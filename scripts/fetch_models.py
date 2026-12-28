"""Fetch, once, the pretrained models a machine serves: the only download of a model.

    python scripts/fetch_models.py --role gpu-pc     # the senses, the speaker model, the teacher
    python scripts/fetch_models.py --role spark --preset spark-donor   # the teacher's tokenizer, the donor
    python scripts/fetch_models.py --role features --role teacher --preset spark-max  # the 32 GB PC
    python scripts/fetch_models.py --role asr --asr openai/whisper-large-v3            # the 16 GB PC
    python scripts/fetch_models.py Qwen/Qwen3.5-9B   # named models, whole
    python scripts/fetch_models.py --tokenizer Qwen/Qwen3.5-9B   # a tokenizer and config only
    python scripts/fetch_models.py --role gpu-pc --list          # what it would fetch, nothing more
    python scripts/fetch_models.py --role gpu-pc --missing       # only what is not here yet (no network if none)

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
* ``features``, ``teacher``, ``asr``: one GPU host each, for a GPU PC that runs only some
  of them (``./hbp setup gpu --card``: the 32 GB PC the senses and the teacher, the 16 GB
  PC the speech recogniser beside the world). ``gpu-pc`` is all three. The senses follow
  the preset the Spark runs (``--preset spark-max``: DINOv2-L) and the recogniser
  ``--asr`` (default Whisper large-v3-turbo).
* ``all``: everything, for a single machine that serves everything.

A role whose preset needs no model (``--role spark --preset cpu``: no teacher, no donor)
says there is nothing to fetch and succeeds, so ``./hbp fetch`` works on any preset.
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
    """The teacher's hub name: ``teacher``'s when given, else the one the preset (default the Spark's)
    chooses; None when it runs without one."""
    from brain.teachers import choose_teacher, model_id

    if teacher:
        return model_id(teacher)
    choice = choose_teacher(preset or "spark", "auto")
    return model_id(choice.name) if choice is not None else None


def donor_model(preset: Optional[str]) -> Optional[str]:
    """The hub name of the donor the preset inherits language from (its ``language_init``,
    ``donor:NAME``), or None."""
    from brain.config import Config, apply_preset

    if not preset:
        return None
    cfg = apply_preset(Config(), preset)
    init = str(getattr(cfg, "language_init", "") or "")
    return init.split(":", 1)[1] if init.startswith("donor:") else None


#: What each role fetches: ``gpu-pc`` is the three GPU hosts together.
GPU_HOSTS = ("features", "teacher", "asr")
ROLES = ("gpu-pc", "spark", "all") + GPU_HOSTS


def hosts_of(roles) -> Tuple[set, bool]:
    """``(GPU hosts, spark)`` the given roles mean."""
    roles = [roles] if isinstance(roles, str) else list(roles or [])
    hosts = set()
    for role in roles:
        if role in ("gpu-pc", "all"):
            hosts.update(GPU_HOSTS)
        elif role in GPU_HOSTS:
            hosts.add(role)
    return hosts, any(role in ("spark", "all") for role in roles)


def plan(role, preset: Optional[str] = None, teacher: Optional[str] = None,
         asr: Optional[str] = None) -> List[Tuple[str, str, str]]:
    """``(name, what, why)`` for each model the role(s) need, in fetch order."""
    from brain.config import Config, apply_preset
    from brain.regions.frozen import SPEAKER_MODEL

    cfg = apply_preset(Config(), preset) if preset else Config()
    hosts, spark = hosts_of(role)
    wanted: List[Tuple[str, str, str]] = []
    model = teacher_model(preset, teacher)
    if "features" in hosts:
        wanted += [(cfg.vision_encoder, WHOLE, "vision (frozen sense, feature host)"),
                   (cfg.hearing_encoder, WHOLE, "hearing (frozen sense, feature host)"),
                   (SPEAKER_MODEL, WHOLE, "voice prints (people memory, feature host)")]
    if "asr" in hosts:
        from world.asr_host import MODEL as ASR_MODEL

        words = "visitors' spoken words (ASR host)"
        name = asr or ASR_MODEL
        same = [i for i, (n, _, _) in enumerate(wanted) if n == name]
        if same:
            n, what, why = wanted[same[0]]
            wanted[same[0]] = (n, what, f"{why}; {words}")
        else:
            wanted.append((name, WHOLE, words))
    if "teacher" in hosts and model:
        wanted.append((model, WHOLE, "the teacher (teacher host)"))
    if spark:
        if model and not any(name == model for name, _, _ in wanted):
            wanted.append((model, TOKENIZER, "the teacher's vocabulary (the brain speaks it)"))
        donor = donor_model(preset)
        if donor:
            wanted.append((donor, WHOLE, "the donor (inherited language, read at the run's start)"))
    return wanted


def nothing_to_fetch(roles, preset: Optional[str] = None) -> str:
    """Why the role(s) need no model with this preset, in a sentence."""
    from brain.teachers import choose_teacher, describe

    roles = [roles] if isinstance(roles, str) else list(roles or [])
    asked = " ".join(f"--role {role}" for role in roles) + (f" --preset {preset}" if preset else "")
    why = [describe(choose_teacher(preset or "spark", "auto"))]
    if not donor_model(preset):
        why.append("it inherits no language from a donor")
    return f"Nothing to fetch for {asked}: {'; '.join(why)}. This machine needs no model."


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


def present(name: str, what: str) -> bool:
    """Whether ``name`` is already in this machine's cache as ``what`` asks: it loads back with the hub
    offline and, for a whole model, its weights are there. Anything that fails counts as missing, so
    ``--missing`` fetches it again (a fetch that was cut off is finished, not trusted)."""
    from brain import hub

    try:
        check(name, what)
        if what == TOKENIZER:
            return True
        from huggingface_hub import snapshot_download

        with hub.offline():
            folder = Path(snapshot_download(name, local_files_only=True))
        return any(folder.rglob("*.safetensors")) or any(folder.rglob("*.bin"))
    except Exception:  # noqa: BLE001 - not loadable from the cache is "missing", whatever the reason
        return False


def licence_lines(folder: str) -> str:
    """The licence lines of a fetched model's card (``README.md``), or a word to check its page."""
    card = Path(folder) / "README.md"
    if not card.exists():
        return "(no card fetched: check its page for the licence)"
    lines = [line.strip() for line in card.read_text(errors="replace").splitlines()
             if "licen" in line.lower() and line.strip()]
    return " / ".join(lines[:3]) if lines else "(no licence line on the card: check its page)"


def fetch_all(wanted: Sequence[Tuple[str, str, str]], missing: bool = False) -> int:
    """Fetch each model into the cache and load it back with the hub offline, saying where it is and its
    licence; one failure does not stop the others. ``missing``: a model already here (``present``) is
    only named, so a machine with everything needs no network. Returns 1 when any failed."""
    from brain import hub

    if missing:
        here = [(name, what) for name, what, _ in wanted if present(name, what)]
        for name, what in here:
            print(f"{name} ({'tokenizer and config' if what == TOKENIZER else 'whole'}): already here")
        wanted = [row for row in wanted if (row[0], row[1]) not in here]
        if not wanted:
            print("Everything it serves is already here: nothing fetched.")
            return 0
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
    """The command line (the module docstring): what the roles, names and ``--tokenizer`` ask for, each
    once (a whole model brings its tokenizer), listed with ``--list`` or fetched."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", help="models to fetch whole, by hub name")
    parser.add_argument("--role", action="append", choices=ROLES,
                        help="what this machine serves (repeat for several GPU hosts)")
    parser.add_argument("--asr", default=None,
                        help="the speech recogniser's model (default Whisper large-v3-turbo)")
    parser.add_argument("--preset", default=None,
                        help="the brain's preset (the Spark's teacher and donor follow it)")
    parser.add_argument("--teacher", default=None, help="the teacher, if not the preset's")
    parser.add_argument("--tokenizer", action="append", default=[], metavar="NAME",
                        help="fetch only this model's tokenizer and config")
    parser.add_argument("--list", action="store_true", help="say what would be fetched, and stop")
    parser.add_argument("--missing", action="store_true",
                        help="fetch only what is not already here whole (no network when nothing is missing)")
    args = parser.parse_args(argv)

    wanted = plan(args.role, args.preset, args.teacher, args.asr) if args.role else []
    wanted += [(name, WHOLE, "asked for") for name in args.names]
    wanted += [(name, TOKENIZER, "asked for") for name in args.tokenizer]
    whole = {name for name, what, _ in wanted if what == WHOLE}
    seen = set()
    wanted = [(name, what, why) for name, what, why in wanted          # a tokenizer comes
              if not (what == TOKENIZER and name in whole)              # with a whole model
              and not ((name, what) in seen or seen.add((name, what)))]
    if not wanted:
        if not args.role:
            parser.error("give --role, model names, or --tokenizer NAME")
        # A role whose preset needs no model (``--role spark --preset cpu``: no teacher, no
        # donor) is done, not a mistake: ``./hbp fetch`` asks every Spark for its models.
        print(nothing_to_fetch(args.role, args.preset))
        return 0
    if args.list:
        for name, what, why in wanted:
            print(f"{name:40s} {what:9s} {why}")
        return 0
    return fetch_all(wanted, missing=args.missing)


if __name__ == "__main__":
    sys.exit(main())
