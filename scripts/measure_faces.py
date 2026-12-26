"""Does the borrowed vision encoder tell the world's faces apart? Measured, not assumed.

    python scripts/measure_faces.py                                   # DINOv2-B, from this machine's cache
    python scripts/measure_faces.py --encoder facebook/dinov2-large   # spark-max's
    python scripts/measure_faces.py --encoder stand-in --encoder pixels --json faces.json

The owner's rule (``brain/memory/faces.py``): faces are known through the vision encoder
the life already borrows (DINOv2, frozen, on the GPU PC), unless it clearly fails on the
household's faces; only then a dedicated face model, and only from its makers' official
repository under a licence that allows this use. This is the measure that decides.

**The faces.** The people of the house (``world/household.json``), the owner's avatar and
a few visitors, in the reference world, which draws each face as the realistic world does
(``world/being.py`` ``Looks``: each person of the house in their own look, from the
household file, and anyone else in skin, hair and eyes by their name, by the same palette
and hash as Godot's ``being.gd``; ``tests/looks.json``). Each is seen through the being's own eyes at
``--view`` pixels, as the life sees them: at 1 to 2.5 m, turned up to 57 degrees from
facing it, left, centre and right in the view, in two rooms' light. The face's box is the
world's (``Seen.face``) and the crop the life's (``faces.crop``); every view goes through
``--encoder``:

* a vision encoder by name, from this machine's Hugging Face cache (run it on the GPU PC,
  where DINOv2 is; nothing is downloaded), or ``stand-in`` (the tests' tiny random DINOv2:
  the code path, not a verdict);
* ``pixels``: the crop's mean colour in a 4x4 grid, the floor any encoder should beat.

**What it reports**, the way the people memory decides (``brain/memory/people.py``):

* **identification** — each person met once by name (two views, as a first meeting
  gives), then every other view by face alone: **hit**, **wrong** (taken for someone
  else), **not sure**; and each visitor, never met, taken for someone (**stranger
  accepted**);
* **pair EER** — single view against single view, same person or not;
* **faces the world draws alike** — people of the house drawn in the same skin and hair
  (no encoder can tell those apart; it is the world's limit, said, not counted against the
  encoder). There are none now: each has a look of their own, no two with the same skin
  and hair (when the looks came from the names, Marit and Ingrid's were the same).

**Verdict** (fixed before any run): the encoder is kept when, over the people whose faces
the world draws differently, the hit rate is at least ``KEEP_HIT`` (0.9), no view is taken
for someone else more than ``KEEP_WRONG`` (2%) of the time, and no stranger is accepted
more than ``KEEP_STRANGER`` (2%) of the time. Below that it "clearly fails", and the
report says so.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from brain.memory.faces import crop, unit  # noqa: E402
from brain.memory.people import PeopleMemory  # noqa: E402

KEEP_HIT = 0.9
KEEP_WRONG = 0.02
KEEP_STRANGER = 0.02
VISITORS = ("Owner", "Lena", "Sander", "Kari")
DISTANCES = (1.0, 1.5, 2.0, 2.5)
TURNS = (0.0, -0.5, 0.5, -1.0, 1.0)            # radians the person is turned from facing the eye
BEARINGS = (0.0, -0.35, 0.35)                  # where in the view: centre, right, left


def household_names() -> List[str]:
    """The household's names (``world/household.json``)."""
    data = json.loads((ROOT / "world" / "household.json").read_text())
    people = data["household"]
    people = people.get("people", people) if isinstance(people, dict) else people
    return [p["name"] for p in people]


def drawn_alike(names: Sequence[str]) -> List[Tuple[str, str]]:
    """Pairs whose faces the worlds draw in the same skin and hair (``being.Looks``: their
    own looks, or their names')."""
    from world.being import default_looks

    looks = default_looks()
    faces = {n: (looks.of(n).skin_color, looks.of(n).hair_color) for n in names}
    return [(a, b) for a, b in itertools.combinations(names, 2) if faces[a] == faces[b]]


# ------------------------------------------------------------------ the views
def views(names: Sequence[str], size: int = 448, seed: int = 0) -> Dict[str, List[np.ndarray]]:
    """Each person's face crops, through the being's eyes in the reference world."""
    from world import World

    rng = np.random.default_rng(seed)
    world = World(seed=seed, clock="sim", start="12:00", people=False, eyes=True, view_size=size)
    world.join("Eye")
    me = world.agent("Eye")
    for name in names:                             # everyone joins as a visitor, away until shown
        world.join(name, kind="visitor")
        world.agent(name).present = False
    out: Dict[str, List[np.ndarray]] = {n: [] for n in names}
    starts = [(me.x, me.y, me.heading), (me.x, me.y, me.heading + math.pi / 2)]
    for name in names:
        body = world.agent(name)
        for (x, y, heading), distance, turn, bearing in itertools.product(starts, DISTANCES, TURNS, BEARINGS):
            me.x, me.y, me.heading = x, y, heading
            direction = heading + bearing
            body.x = x + distance * math.cos(direction)
            body.y = y + distance * math.sin(direction)
            body.heading = direction + math.pi + turn + float(rng.normal(0.0, 0.05))
            body.present = True
            obs = world.observe("Eye")
            body.present = False
            seen = next((s for s in obs.seen if s.kind == "person" and s.face), None)
            if seen is None:
                continue
            image = crop(obs.view, seen.face, obs.view_size)
            if image is not None:
                out[name].append(image)
    return out


# ------------------------------------------------------------------ the encoders
def encoder_for(name: str, image_size: int = 448):
    """``embed(crop) -> (cue, unit vector)`` for ``name``: ``pixels``, ``stand-in``, or a
    vision encoder from this machine's cache."""
    if name == "pixels":
        def pixels(image: np.ndarray):
            h, w = image.shape[:2]
            grid = [image[i * h // 4:(i + 1) * h // 4, j * w // 4:(j + 1) * w // 4].reshape(-1, 3).mean(0)
                    for i in range(4) for j in range(4)]
            vector = np.concatenate(grid).astype(np.float32) / 255.0
            return "face:pixels", unit(vector - 0.5)
        return pixels
    from brain.memory.faces import embed_with
    from brain.regions import frozen

    if name == "stand-in":
        spec = frozen.stand_in_specs(image_size=28, width=32)[frozen.VISION]
    else:
        spec = {"kind": "dinov2", "name": name, "image_size": image_size,
                "pool": frozen.vision_pool_for(image_size)}
    encoder = frozen.build_encoder(spec)
    return lambda image: embed_with(encoder, image)


# ------------------------------------------------------------------ the measures
def eer(genuine: Sequence[float], impostor: Sequence[float]) -> float:
    """The equal error rate of two lists of scores: over every threshold, the lowest of the larger of
    the rate of genuine pairs missed and of impostors accepted (NaN when a list is empty)."""
    genuine, impostor = np.asarray(genuine), np.asarray(impostor)
    if not len(genuine) or not len(impostor):
        return float("nan")
    best = 1.0
    for threshold in np.unique(np.concatenate([genuine, impostor])):
        miss = float((genuine < threshold).mean())
        false = float((impostor >= threshold).mean())
        best = min(best, max(miss, false))
    return best


def measure(embedded: Dict[str, List[np.ndarray]], household: Sequence[str], visitors: Sequence[str],
            enrol: int = 2, seed: int = 0) -> Dict[str, object]:
    """One encoder's result. Each household member is met once by name (``enrol`` random views); then
    each of their other views is identified, and the visitors (strangers) are shown. Gives hit, wrong
    and not-sure rates over everyone and over the faces the world draws differently, the strangers
    accepted, the pairs' equal error rate and mean cosines, the confusions, and the verdict against
    ``KEEP_HIT``, ``KEEP_WRONG`` and ``KEEP_STRANGER``."""
    rng = np.random.default_rng(seed)
    alike = drawn_alike(list(household))
    twins = {n for pair in alike for n in pair}
    cue = next(iter(embedded.values()))[0][0] if any(embedded.values()) else "face:0"
    memory = PeopleMemory()
    when = 0.0
    held: Dict[str, List[np.ndarray]] = {}
    for name in household:
        rows = [v for _, v in embedded.get(name, [])]
        order = rng.permutation(len(rows))
        for index in order[:enrol]:               # met once, by name: a first meeting's views
            when += 1.0
            memory.perceive({cue: rows[index]}, name=name, when=when)
        held[name] = [rows[i] for i in order[enrol:]]
    counts = {"hit": 0, "wrong": 0, "unsure": 0, "n": 0}
    distinct = {"hit": 0, "wrong": 0, "unsure": 0, "n": 0}
    confusions: Dict[str, int] = {}
    for name, rows in held.items():
        for row in rows:
            found = memory.identify({cue: row})
            outcome = ("unsure" if found.person is None else
                       "hit" if found.person.called(name) else "wrong")
            for table in (counts, distinct) if name not in twins else (counts,):
                table[outcome] += 1
                table["n"] += 1
            if outcome == "wrong":
                key = f"{name} as {found.person.name}"
                confusions[key] = confusions.get(key, 0) + 1
    strangers = {"accepted": 0, "n": 0}
    for name in visitors:
        for _, row in embedded.get(name, []):
            found = memory.identify({cue: row})
            strangers["n"] += 1
            strangers["accepted"] += int(found.person is not None)
    genuine, impostor = [], []
    names = [n for n in embedded if embedded[n]]
    for a, b in itertools.combinations_with_replacement(names, 2):
        ra, rb = [v for _, v in embedded[a]], [v for _, v in embedded[b]]
        for i, x in enumerate(ra):
            for j, y in enumerate(rb):
                if a == b and j <= i:
                    continue
                if a != b and ((a, b) in alike or (b, a) in alike):
                    continue                       # the world draws them alike: not the encoder's
                (genuine if a == b else impostor).append(float(x @ y))

    def rate(table, key):
        return round(table[key] / table["n"], 4) if table["n"] else None

    result = {
        "cue": cue, "views": {n: len(embedded.get(n, [])) for n in names},
        "drawn_alike": [list(p) for p in alike],
        "all": {k: rate(counts, k) for k in ("hit", "wrong", "unsure")} | {"n": counts["n"]},
        "distinct": {k: rate(distinct, k) for k in ("hit", "wrong", "unsure")} | {"n": distinct["n"]},
        "stranger_accepted": (round(strangers["accepted"] / strangers["n"], 4) if strangers["n"] else None),
        "strangers": strangers["n"],
        "pair_eer": round(eer(genuine, impostor), 4),
        "genuine_mean": round(float(np.mean(genuine)), 4) if genuine else None,
        "impostor_mean": round(float(np.mean(impostor)), 4) if impostor else None,
        "confusions": confusions,
        "threshold": round(memory.calibration_for(cue).threshold, 4),
    }
    hit, wrong, accepted = result["distinct"]["hit"], result["distinct"]["wrong"], result["stranger_accepted"]
    kept = (hit is not None and hit >= KEEP_HIT and (wrong or 0.0) <= KEEP_WRONG
            and (accepted or 0.0) <= KEEP_STRANGER)
    result["verdict"] = "kept" if kept else "clearly fails"
    return result


def lines(name: str, result: Dict[str, object]) -> List[str]:
    """One encoder's result as the lines the report prints."""
    out = [f"{name} ({result['cue']})"]
    d, a = result["distinct"], result["all"]
    out.append(f"  identification, faces the world draws differently: hit {d['hit']}, wrong {d['wrong']}, "
               f"not sure {d['unsure']} (n={d['n']})")
    out.append(f"  everyone, those drawn alike too: hit {a['hit']}, wrong {a['wrong']}, not sure {a['unsure']} "
               f"(n={a['n']})")
    out.append(f"  strangers accepted {result['stranger_accepted']} (n={result['strangers']}); pair EER "
               f"{result['pair_eer']} (cosine: same person {result['genuine_mean']}, others {result['impostor_mean']})")
    if result["drawn_alike"]:
        out.append("  drawn alike by the worlds (no encoder can tell them apart): "
                   + ", ".join(" and ".join(p) for p in result["drawn_alike"]))
    if result["confusions"]:
        out.append("  confusions: " + ", ".join(f"{k} x{v}" for k, v in sorted(result["confusions"].items())))
    out.append(f"  verdict: {result['verdict']} (kept: hit >= {KEEP_HIT}, wrong <= {KEEP_WRONG}, strangers "
               f"accepted <= {KEEP_STRANGER}, over faces drawn differently)")
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    """The command line (the module docstring): the face crops through the being's eyes, then each
    ``--encoder`` measured and reported (and all of it written to ``--json``)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--encoder", action="append", default=[],
                        help="facebook/dinov2-base (default), another cached name, stand-in, or pixels; repeatable")
    parser.add_argument("--view", type=int, default=448,
                        help="the being's view, pixels a side (default 448, the presets' eye)")
    parser.add_argument("--image-size", type=int, default=448,
                        help="the encoder's input size (default 448, the presets'; the crop is "
                             "resized to it)")
    parser.add_argument("--enrol", type=int, default=2, help="views of a first meeting (default 2)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", type=Path, default=None, help="write the results here")
    args = parser.parse_args(argv)
    household = household_names()
    crops = views(list(household) + list(VISITORS), size=args.view, seed=args.seed)
    report = {"view": args.view, "household": household, "visitors": list(VISITORS), "encoders": {}}
    for name in args.encoder or ["facebook/dinov2-base"]:
        embed = encoder_for(name, args.image_size)
        embedded = {person: [embed(c) for c in rows] for person, rows in crops.items()}
        result = measure(embedded, household, VISITORS, enrol=args.enrol, seed=args.seed)
        report["encoders"][name] = result
        print("\n".join(lines(name, result)))
    if args.json:
        args.json.write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
