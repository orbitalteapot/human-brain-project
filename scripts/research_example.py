"""A worked example of analysing the research record, end to end, on a made-up life.

    python scripts/research_example.py [--out outputs/research-example]

It writes a synthetic record (three days, three visits, one visitor forgotten on
request; ``brain/research/synthetic.py``: nothing in it is a measurement), then does
what a researcher would do with a real one: check the chain, load a session, look at
the conversation and at the state around the markers, compare the first and last visit,
follow a measure across days, export the data pseudonymised, and write the reports.
``docs/research/analysis.md`` explains each step. On the Spark, point the same calls at
``research/`` instead of the synthetic folder.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from brain.research import analysis as an  # noqa: E402
from brain.research import export as ex  # noqa: E402
from brain.research import report as rp  # noqa: E402
from brain.research import synthetic  # noqa: E402

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 12)


def main(argv=None) -> int:
    """The worked example (the module docstring), step by step, printed as it goes; everything it writes
    goes under ``--out``, which it replaces."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=Path("outputs/research-example"),
                        help="where the synthetic record, the export and the reports go (replaced)")
    args = parser.parse_args(argv)
    if args.out.exists():
        shutil.rmtree(args.out)
    root = args.out / "research"

    # 1. a made-up life, written through ResearchRecord like a real one
    made = synthetic.make_record(root, days=3, forget="Ben")
    first, last = made["sessions"][0], made["sessions"][-1]
    print(f"synthetic record: {root} ({len(made['sessions'])} sessions; {made['forgotten_rows']} rows forgotten)")

    # 2. the chain is walked before anything is read; a broken one is refused
    data = an.load(root)
    print("\n" + data.describe())

    # 3. one session: the conversation
    visit = data.subset(session=first)
    print(f"\nsession {first}: {visit.sessions.iloc[0]['title']!r}")
    print(visit.utterances[["datetime", "kind", "speaker", "to", "text", "media"]].head(8).to_string(index=False))
    print("\nturns and response latency per person:")
    print(an.turns(visit)[["person", "heard", "said_to", "exchanges", "answered", "prompts",
                           "median_latency_s"]].to_string(index=False))

    # 4. the state around a kind of marker, averaged over every visit
    locked = an.marker_locked(data, ["valence", "arousal"], before=20, after=60, step=2, label="^ball shown$")
    around = locked.summary.pivot(index="offset", columns="column", values="mean")
    print(f"\nvalence and arousal around 'ball shown' (mean of {int(locked.summary['n'].max())} markers):")
    print(around.loc[[-10.0, -2.0, 0.0, 10.0, 30.0, 60.0]].round(3).to_string())

    # 5. what it did and where
    print("\nethogram of the first visit:")
    print(an.ethogram(visit).to_string(index=False))
    print("\ntime in each place:")
    print(an.time_in_place(visit).round(2).to_string(index=False))

    # 6. a comparison, with the numbers and nothing more
    result = an.compare_sessions(data, first, last, "valence", block=15, permutations=5000)
    print("\nfirst visit against the last, valence:\n  " + result.describe())

    # 7. development: each measure across days
    print("\nmeasures across days:")
    print(an.development(data)[["name", "field", "day", "mean", "versions"]].to_string(index=False))

    # 8. a pseudonymised export (the default for anything leaving the Spark)
    body = ex.export(data, args.out / "export")
    print(f"\nexport: {args.out / 'export'} — {len(body['tables'])} tables, the data dictionary and the manifest; "
          f"formats {body['formats']}, "
          f"chain {'intact' if body['record']['chain']['ok'] else 'BROKEN'}, head {body['record']['chain']['head'][:16]}")

    # 9. the reports
    session_html = args.out / f"{first}.html"
    session_html.write_text(rp.session_report(an.load(root, session=first), first), encoding="utf-8")
    development_html = args.out / "development.html"
    development_html.write_text(rp.development_report(data), encoding="utf-8")
    print(f"reports: {session_html} and {development_html} (open them in any browser, offline)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
