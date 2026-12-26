"""How well it knows real voices: the speaker model against the old signature, on yours.

    python scripts/measure_voices.py --fetch                 # once, on each machine that serves it
    python scripts/measure_voices.py voices/                 # then measure
    python scripts/measure_voices.py voices/ --model stand-in --json report.json

``voices/`` holds one folder per person, each with their recordings (WAV, or anything
PyAV reads) — yours, and your family's **with their consent**: ``voices/alex/*.wav``,
``voices/marit/*.wav`` ... Several recordings per person, made on different days, in
different rooms, are what make the numbers mean something; a long recording is cut
into ``--seconds`` pieces. Nothing is kept: the script reads the files, prints a report
(and writes ``--json`` if asked), and stores no audio, signature or print anywhere.

**What it measures**, the way the people memory decides (``brain/memory/people.py``,
``voiceprint.py``), for the old signature (``voice.py``) and for the speaker model:

* each person in turn is the **stranger** and everyone else is known: the known are
  enrolled from their first ``--enrol`` recordings (one meeting each, by name, as when
  they are introduced), then every other piece is heard by voice alone;
* **hit** — a known person's piece recognised as them; **wrong** — taken for another
  known person; **not sure** — "someone I don't know yet"; **stranger accepted** — the
  stranger's piece taken for anyone known;
* **pair EER** — the equal-error rate of single piece-against-piece comparisons across
  different recordings (genuine: same person, different recordings), the number the
  model's published 4.26% (VoxCeleb1, ``voiceprint.PUBLISHED_EER``) is comparable to;
* the **closest pair of people** by voice — where family members sit.

**Where it runs**: the speaker model on this machine (from its cache; nothing is
downloaded except by ``--fetch``). Run it on one of your PCs or feature hosts, not the
Spark (the coordinator runs no frozen encoder unless you choose to).

Expected, from published numbers only (not measured here — that is what this script
is for): the model's 4.26% pair EER on VoxCeleb1 (WavLM paper, SUPERB), against which
the old signature's error on synthetic voices is far higher; simulated at that
published accuracy, the battery (``python -m brain.eval.memory``) finds the owner known
on day 0 ~94% of the time with no stranger accepted, and a household's members known
again after two meetings far more often than by signature. Relatives are the unknown:
nothing published says how close a sister's voice print is to yours.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from brain.memory import voice as voices  # noqa: E402
from brain.memory import voiceprint  # noqa: E402
from brain.memory.people import PeopleMemory  # noqa: E402

AUDIO = (".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus", ".webm", ".aac")
DAY = 86400.0


# ------------------------------------------------------------------ fetching, once
def fetch(name: str) -> int:
    """Download the speaker model into this machine's Hugging Face cache — the one step
    that uses the internet — then load it offline and say what it is."""
    from huggingface_hub import hf_hub_download, snapshot_download

    from brain.regions import frozen

    print(f"Fetching {name} into this machine's Hugging Face cache (the only download)...")
    try:
        snapshot_download(name, allow_patterns=["*.json", "*.safetensors", "*.md", "*.txt"])
        encoder = frozen.build_encoder({"kind": "wavlm-sv", "name": name})
    except frozen.SpeakerNotFetched:     # no safetensors in the repository: the .bin
        snapshot_download(name, allow_patterns=["*.json", "*.bin", "*.md", "*.txt"])
        encoder = frozen.build_encoder({"kind": "wavlm-sv", "name": name})
    print(f"  {name}: {encoder.parameters / 1e6:.1f}M parameters, fingerprint {encoder.digest()}, "
          f"input normalised: {encoder.normalize}")
    try:
        card = Path(hf_hub_download(name, "README.md")).read_text(errors="replace")
        lines = [line.strip() for line in card.splitlines()
                 if "licen" in line.lower() and line.strip()]
        print("  its card on licence: " + (" / ".join(lines[:4]) if lines
                                          else "(no licence line on the card: check its page)"))
    except Exception as error:      # a card is not needed to run
        print(f"  (could not read its card: {type(error).__name__})")
    print("Loaded back from the cache with the network off: hosts can serve it now.")
    return 0


# ------------------------------------------------------------------ reading
def pieces_of(path: Path, seconds: float) -> List[np.ndarray]:
    """A recording, resampled to the people memory's rate, cut into ``seconds``-long pieces (a recording
    shorter than one and a half pieces stays whole)."""
    from enrol_owner import read_audio

    audio, rate = read_audio(path)
    audio = voices.resample(np.asarray(audio, np.float32), int(rate))
    step = int(seconds * voices.RATE)
    if len(audio) < 1.5 * step:
        return [audio]
    return [audio[i:i + step] for i in range(0, len(audio) - step // 2, step)]


def read_people(folder: Path, seconds: float) -> Dict[str, List[List[np.ndarray]]]:
    """person -> recordings -> pieces."""
    people = {}
    for person in sorted(p for p in folder.iterdir() if p.is_dir()):
        recordings = [pieces_of(f, seconds) for f in sorted(person.rglob("*"))
                      if f.suffix.lower() in AUDIO]
        recordings = [r for r in recordings if r]
        if recordings:
            people[person.name] = recordings
    return people


# ------------------------------------------------------------------ measuring
class Signature:
    """The old voice signature (``voice.py``) as a cue maker: one piece's cues, and how alike two are."""
    name = "old signature"

    def __call__(self, audio) -> Dict[str, np.ndarray]:
        found = voices.signature(audio, voices.RATE)
        return {"voice": found} if found is not None else {}

    @staticmethod
    def similarity(a: Dict, b: Dict) -> Optional[float]:
        """How alike two pieces' signatures are, or None when either has none."""
        return voices.similarity(a["voice"], b["voice"]) if a and b else None


class Model:
    """The speaker model's voice print (``voiceprint.py``) as a cue maker, as ``Signature`` is."""
    def __init__(self, encoder):
        self.encoder = encoder
        self.name = f"speaker model ({encoder.spec.get('name') or 'stand-in: random'})"

    def __call__(self, audio) -> Dict[str, np.ndarray]:
        found = voiceprint.embed_with(self.encoder, audio)
        return {found[0]: found[1]} if found is not None else {}

    @staticmethod
    def similarity(a: Dict, b: Dict) -> Optional[float]:
        """The cosine of two pieces' voice prints, or None when either has none."""
        if not a or not b:
            return None
        return float(next(iter(a.values())) @ next(iter(b.values())))


def measure(people: Dict[str, List[List[np.ndarray]]], cue, enrol: int = 1) -> Dict[str, object]:
    """Each person in turn the stranger, the rest enrolled from their first ``enrol``
    recordings; the people memory's own decision on every other piece."""
    from brain.eval.voices import equal_error_rate

    names = sorted(people)
    cues = {n: [[cue(piece) for piece in recording] for recording in people[n]] for n in names}
    counts = {"hit": 0, "wrong": 0, "not_sure": 0, "known": 0, "stranger_accepted": 0, "stranger": 0}
    per_person = {n: {"hit": 0, "known": 0} for n in names}
    for stranger in names:
        memory = PeopleMemory()
        when = 0.0
        for name in names:
            if name == stranger:
                continue
            for recording in cues[name][:enrol]:
                when += DAY                       # each recording another meeting
                for found in recording:
                    if found:
                        memory.perceive(found, name=name, when=when)
        for name in names:
            tests = [c for recording in cues[name][(0 if name == stranger else enrol):] for c in recording if c]
            for found in tests:
                who = memory.identify(found).person
                if name == stranger:
                    counts["stranger"] += 1
                    counts["stranger_accepted"] += int(who is not None)
                    continue
                counts["known"] += 1
                per_person[name]["known"] += 1
                if who is None:
                    counts["not_sure"] += 1
                elif who.called(name):
                    counts["hit"] += 1
                    per_person[name]["hit"] += 1
                else:
                    counts["wrong"] += 1
    # Pairs: every piece against every piece of other recordings.
    flat = [(n, r, c) for n in names for r, recording in enumerate(cues[n]) for c in recording if c]
    genuine, impostor, closest = [], [], {}
    for i, (n1, r1, c1) in enumerate(flat):
        for n2, r2, c2 in flat[i + 1:]:
            if n1 == n2 and r1 == r2:
                continue
            score = cue.similarity(c1, c2)
            if score is None:
                continue
            if n1 == n2:
                genuine.append(score)
            else:
                impostor.append(score)
                key = tuple(sorted((n1, n2)))
                closest.setdefault(key, []).append(score)
    known = max(counts["known"], 1)
    pair = max(closest.items(), key=lambda kv: float(np.mean(kv[1])), default=None)
    return {
        "representation": cue.name,
        "hit": round(counts["hit"] / known, 3), "wrong": round(counts["wrong"] / known, 3),
        "not_sure": round(counts["not_sure"] / known, 3),
        "stranger_accepted": round(counts["stranger_accepted"] / max(counts["stranger"], 1), 3),
        "pieces_known": counts["known"], "pieces_stranger": counts["stranger"],
        "pair_eer": (round(equal_error_rate(np.array(genuine), np.array(impostor)), 3)
                     if genuine and impostor else None),
        "pairs": [len(genuine), len(impostor)],
        "closest_people": ({"who": list(pair[0]), "mean_similarity": round(float(np.mean(pair[1])), 3)}
                           if pair else None),
        "per_person_hit": {n: round(v["hit"] / v["known"], 3) for n, v in per_person.items() if v["known"]},
    }


def lines(results: List[Dict[str, object]]) -> List[str]:
    """The report's table: each representation's rates beside the published pair EER, and the closest
    voices."""
    out = [f"{'':32s} {'hit':>5s} {'wrong':>6s} {'not sure':>9s} {'stranger accepted':>18s} {'pair EER':>9s}"]
    for r in results:
        eer = "n/a" if r["pair_eer"] is None else f"{r['pair_eer']:.1%}"
        out.append(f"{r['representation'][:32]:32s} {r['hit']:5.0%} {r['wrong']:6.0%} {r['not_sure']:9.0%} "
                   f"{r['stranger_accepted']:18.0%} {eer:>9s}")
    out.append(f"{'published (VoxCeleb1, not here)':32s} {'':5s} {'':6s} {'':9s} {'':18s} "
               f"{voiceprint.PUBLISHED_EER:9.2%}")
    for r in results:
        if r["closest_people"]:
            c = r["closest_people"]
            out.append(f"  closest voices by {r['representation']}: {' and '.join(c['who'])} "
                       f"(mean similarity {c['mean_similarity']})")
    return out


def main(argv=None) -> int:
    """The command line (the module docstring): ``--fetch`` the speaker model once, or measure the old
    signature and the speaker model on the folder's recordings and print the report (and ``--json``)."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, nargs="?", help="one folder of recordings per person")
    parser.add_argument("--fetch", action="store_true",
                        help="download the speaker model into this machine's cache, once")
    parser.add_argument("--model", default=None,
                        help="speaker model: a name (the brain's speaker_encoder by default), "
                             "or stand-in (random: plumbing only)")
    parser.add_argument("--seconds", type=float, default=3.0, help="piece length (default 3 s)")
    parser.add_argument("--enrol", type=int, default=1,
                        help="recordings per person to enrol from (default 1: one meeting)")
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)

    from brain.config import Config
    from brain.regions import frozen

    model = args.model or Config().speaker_encoder
    if args.fetch:
        return fetch(model)
    if args.folder is None:
        parser.error("give a folder of recordings (one subfolder per person), or --fetch")
    people = read_people(args.folder, args.seconds)
    if len(people) < 2:
        raise SystemExit("Need recordings of at least two people (one folder each).")
    short = [n for n, recordings in people.items() if len(recordings) <= args.enrol]
    if short:
        print(f"(only {args.enrol} recording(s) of {', '.join(short)}: they are tested as strangers only)")
    print(f"{len(people)} people, {sum(len(r) for r in people.values())} recordings; consent is "
          f"yours to have asked — nothing is kept.")
    results = [measure(people, Signature(), args.enrol)]
    spec = frozen.speaker_spec(model)
    if spec is not None:
        try:
            encoder = frozen.build_encoder(spec)
        except frozen.SpeakerNotFetched as error:
            raise SystemExit(f"{error}") from error
        results.append(measure(people, Model(encoder), args.enrol))
    for line in lines(results):
        print(line)
    if spec is not None and not spec.get("name"):
        print("(the stand-in is a RANDOM model: its row checks the plumbing, not voices)")
    if args.json:
        args.json.write_text(json.dumps({"people": sorted(people), "results": results}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
