"""The test suite split by file into shards that take about as long, for CI (.github/workflows/ci.yml).

    python scripts/ci_shards.py --shard 1 --of 4            # shard 1 of 4 of the files that need no Godot
    python scripts/ci_shards.py --godot --shard 1 --of 3    # the same of the files that run Godot
    python scripts/ci_shards.py --check --of 4 --godot-of 3 # every file in one shard; each shard's time
    python scripts/ci_shards.py --update report.xml ...     # new timings from pytest --junitxml reports

**Two sets.** A test file that runs the realistic world needs a Godot binary (it imports the
tests' Godot finder, ``from test_realistic_world import ...``, or another file's ``GODOT``, or
looks for one itself: ``GODOT_SOURCE``); those run in CI's Godot job, where Godot is fetched and a display is
there (``xvfb-run``), and every other file in the main job. Each file is in exactly one set,
so nothing runs twice and nothing is left out: a new file is placed by what it says.

**Balanced by timings.** ``scripts/ci_durations.json`` holds how many seconds each file took
in a full run (one process, ``OMP_NUM_THREADS=1``: as CI runs it). Files are dealt longest
first, each to the shard with the least time so far (ties: the lower shard), so the split is
the same wherever it is made. A file with no timing yet counts as the median of the rest.
``--update`` reads the ``<testcase time=...>`` of JUnit reports (each CI shard uploads one)
and writes the timings anew, for the files it saw.

Only the standard library: it runs before anything is installed.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests"
DURATIONS = ROOT / "scripts" / "ci_durations.json"
#: What makes a test file one of the Godot job's: it takes the Godot binary the tests find
#: (test_realistic_world's GODOT, GodotWorld, needs_godot, godot_people_checks; another test
#: file's GODOT), finds one itself, or asks for one by name.
GODOT_SOURCE = re.compile(r"from test_realistic_world import|from test_\w+ import [^\n]*\bGODOT\b"
                          r"|^GODOT = |_godot_binary\(\)", re.MULTILINE)


def test_files(tests: Path = TESTS) -> List[str]:
    """Every test file, as ``tests/test_x.py``, sorted."""
    return sorted(f"{tests.name}/{path.name}" for path in tests.glob("test_*.py"))


def needs_godot(name: str, root: Path = ROOT) -> bool:
    return bool(GODOT_SOURCE.search((root / name).read_text(encoding="utf-8")))


def split_sets(files: Sequence[str], root: Path = ROOT) -> Tuple[List[str], List[str]]:
    """(the main job's files, the Godot job's files)."""
    godot = [name for name in files if needs_godot(name, root)]
    return [name for name in files if name not in godot], godot


def read_durations(path: Path = DURATIONS) -> Dict[str, float]:
    if not path.exists():
        return {}
    return {str(k): float(v) for k, v in json.loads(path.read_text(encoding="utf-8"))["seconds"].items()}


def deal(files: Sequence[str], seconds: Dict[str, float], shards: int) -> List[List[str]]:
    """``files`` in ``shards`` lists of about equal time: longest first, each to the lightest
    shard so far (the lower on a tie). A file without a timing counts as the median."""
    if shards < 1:
        raise ValueError("at least one shard")
    known = [seconds[name] for name in files if name in seconds]
    default = statistics.median(known) if known else 1.0
    cost = {name: seconds.get(name, default) for name in files}
    out: List[List[str]] = [[] for _ in range(shards)]
    load = [0.0] * shards
    for name in sorted(files, key=lambda n: (-cost[n], n)):
        lightest = min(range(shards), key=lambda i: (load[i], i))
        out[lightest].append(name)
        load[lightest] += cost[name]
    return [sorted(shard) for shard in out]


def shard(index: int, of: int, godot: bool = False, seconds: Optional[Dict[str, float]] = None,
          root: Path = ROOT) -> List[str]:
    """The files of shard ``index`` (1-based) of ``of``, of the Godot set or the main one."""
    if not 1 <= index <= of:
        raise ValueError(f"shard {index} of {of}: shards count from 1 to {of}")
    main, godot_files = split_sets(test_files(root / "tests"), root)
    files = godot_files if godot else main
    return deal(files, read_durations() if seconds is None else seconds, of)[index - 1]


def junit_seconds(reports: Iterable[Path]) -> Dict[str, float]:
    """Seconds per test file in JUnit reports (``pytest --junitxml``): their test cases'
    ``time``, summed by the file the ``classname`` names (``tests.test_x`` ->
    ``tests/test_x.py``)."""
    out: Dict[str, float] = {}
    for report in reports:
        for case in ET.parse(report).getroot().iter("testcase"):
            module = (case.get("classname") or "").split(".")
            if len(module) < 2 or not module[1].startswith("test_"):
                continue
            name = f"{module[0]}/{module[1]}.py"
            out[name] = out.get(name, 0.0) + float(case.get("time") or 0.0)
    return out


def check(of: int, godot_of: int, root: Path = ROOT) -> List[str]:
    """Problems with the split, in words (none: every file is in exactly one shard of one set)."""
    files = test_files(root / "tests")
    seen: Dict[str, int] = {}
    for godot, count in ((False, of), (True, godot_of)):
        for index in range(1, count + 1):
            for name in shard(index, count, godot=godot, root=root):
                seen[name] = seen.get(name, 0) + 1
    problems = [f"{name} is in no shard" for name in files if name not in seen]
    problems += [f"{name} is in {n} shards" for name, n in seen.items() if n != 1]
    return problems


def describe(of: int, godot_of: int) -> str:
    seconds = read_durations()
    main, godot = split_sets(test_files())
    known = [seconds[n] for n in main + godot if n in seconds]
    default = statistics.median(known) if known else 1.0
    lines = []
    for label, files, count in (("main", main, of), ("godot", godot, godot_of)):
        for index, names in enumerate(deal(files, seconds, count), 1):
            total = sum(seconds.get(n, default) for n in names)
            lines.append(f"{label} {index}/{count}: {len(names)} files, ~{total / 60:.1f} min")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="The test files of one CI shard, balanced by timings.")
    parser.add_argument("--shard", type=int, default=1, help="which shard, from 1 (default 1)")
    parser.add_argument("--of", type=int, default=1, help="how many shards (default 1)")
    parser.add_argument("--godot", action="store_true", help="of the files that run Godot (CI's Godot job)")
    parser.add_argument("--godot-of", type=int, default=1, help="with --check: the Godot job's shards")
    parser.add_argument("--check", action="store_true",
                        help="check that every test file is in exactly one shard, and say each shard's time")
    parser.add_argument("--update", nargs="+", type=Path, metavar="REPORT",
                        help="write scripts/ci_durations.json from these JUnit reports")
    args = parser.parse_args(argv)
    if args.update:
        seconds = read_durations()
        seconds.update({name: round(value, 2) for name, value in junit_seconds(args.update).items()})
        files = set(test_files())
        DURATIONS.write_text(json.dumps({
            "about": "Seconds each test file took in a full run (one process, OMP_NUM_THREADS=1), "
                     "for balancing CI's shards: python scripts/ci_shards.py --update REPORT.xml ...",
            "seconds": {name: seconds[name] for name in sorted(seconds) if name in files}},
            indent=1) + "\n", encoding="utf-8")
        print(f"{DURATIONS.relative_to(ROOT)}: {len(files & set(seconds))} files")
        return 0
    if args.check:
        problems = check(args.of, args.godot_of)
        print(describe(args.of, args.godot_of))
        for problem in problems:
            print(f"PROBLEM: {problem}", file=sys.stderr)
        return 1 if problems else 0
    try:
        names = shard(args.shard, args.of, godot=args.godot)
    except ValueError as error:
        parser.error(str(error))
    print("\n".join(names))
    return 0


if __name__ == "__main__":
    sys.exit(main())
