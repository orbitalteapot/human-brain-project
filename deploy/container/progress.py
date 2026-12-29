"""A page that says how a life's growing up goes, shown by the door while the life's own page is not up.

    progress.py --logs /srv/hbp/life/logs/life [--port 8071] [--name NAME]

Growing up (``--grow-when now``) takes hours, and the life opens its page only afterwards; until then
the door has nothing behind that address and its bare "502 Bad Gateway" says nothing. The door sends
such a request here instead (``error_page 502``; the status stays 502 for whoever checks it). This
reads only the life's log (``keep_log.py``), read-only, and shows the day, the step, the learning
error of each day and when it should be done. It refreshes itself, so the life's own page takes its
place once it is up. Only the standard library.

It runs as the service ``progress`` (deploy/compose.yaml): the life's account, the life's home read-only,
listening at an address of its own on the life's network (``--host 0.0.0.0`` there), which only the door
reaches. By hand it listens on this machine only (the default ``--host``).
"""

from __future__ import annotations

import argparse
import gzip
import html
import re
import time
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional

PLAN = re.compile(r"growing up: accelerated day (\d+) of (\d+) \((\d+)/(\d+) steps")
STEP = re.compile(r"\[grow\] day (\d+): step (\d+)/(\d+) .*?loss ([\d.]+|nan).*?([\d.]+)s/step")
DONE = re.compile(r"\[grow\] day (\d+) done in (\d+) s")
FAILED = re.compile(r"Traceback \(most recent call last\)|out of memory|NOT saved")
#: A day's night and save, before one has been timed (seconds).
NIGHT = 400.0


def lines_of(folder: Path) -> List[str]:
    """The log's lines of the last two days it has, oldest first (a compressed day is read too)."""
    days = {p.name.split(".")[0]: p for p in sorted(folder.glob("*.log*"), reverse=True)}
    out: List[str] = []
    for name in sorted(days)[-2:]:
        path = days[name]
        opened = gzip.open(path, "rt", encoding="utf-8", errors="replace") if path.suffix == ".gz" \
            else open(path, encoding="utf-8", errors="replace")
        with opened as f:
            out += f.read().splitlines()
    return out


def read(lines: List[str]) -> Dict[str, object]:
    """Where growing up is, from the log's lines: the last start's plan and what came after it. Days
    already lived before that start count as done."""
    state: Dict[str, object] = {"day": 0, "days": 0, "step": 0, "steps": 0, "pace": None, "night": NIGHT,
                                "losses": {}, "failed": False, "resting": False}
    for line in lines:
        if (m := PLAN.search(line)):
            state.update(day=int(m[1]), days=int(m[2]), step=int(m[3]), steps=int(m[4]), failed=False, resting=False)
        elif (m := STEP.search(line)):
            state.update(day=int(m[1]), step=int(m[2]), steps=int(m[3]), pace=float(m[5]),
                         resting=int(m[2]) == int(m[3]))
            if m[4] != "nan":
                state["losses"][int(m[1])] = float(m[4])
        elif (m := DONE.search(line)):
            if state["pace"]:
                state["night"] = max(float(m[2]) - float(state["pace"]) * int(state["steps"]), 30.0)
        elif FAILED.search(line):
            state["failed"] = True
    return state


def left(state: Dict[str, object], since: float) -> Optional[float]:
    """Seconds left, ``since`` seconds after the last line; None before a step has been timed."""
    if not state["pace"] or not state["days"]:
        return None
    days_after = int(state["days"]) - int(state["day"])
    a_day = float(state["pace"]) * int(state["steps"]) + float(state["night"])
    today = float(state["pace"]) * (int(state["steps"]) - int(state["step"])) + float(state["night"])
    return max(today - since, 0.0) + days_after * a_day


def page(state: Dict[str, object], name: str, now: datetime, since: float) -> str:
    """The page."""
    days, steps = int(state["days"]), int(state["steps"])
    lived = max(int(state["day"]) - 1, 0) + (int(state["step"]) / steps if steps else 0.0)
    share = min(lived / days, 1.0) if days else 0.0
    remaining = left(state, since)
    who = html.escape(name)
    if state["failed"]:
        head, say = f"{who}'s training has stopped", "Something went wrong in the training. Its log says what."
    elif not days:
        head, say = f"{who} is starting up", "The brain is loading. This takes a few minutes."
    elif share >= 1.0:
        head, say = f"{who} is waking up", "The training is done. This page is replaced once the mind is up."
    else:
        head, say = f"{who} is still growing up", ("You can talk here once the training is finished. "
                                                   "This page then turns into the mind by itself.")
    when = "Not timed yet"
    if remaining is not None and not state["failed"]:
        end = now + timedelta(seconds=remaining)
        minute = 15 * round(end.minute / 15)
        end = end.replace(minute=0, second=0) + timedelta(minutes=minute)
        when = f"About {end:%H:%M}" + ("" if end.date() == now.date() else " tomorrow" if
                                       end.date() == (now + timedelta(days=1)).date() else f" on {end:%d.%m}")
    today = "Resting and saving" if state["resting"] else f"{state['step']} of {steps}"
    losses = list(state["losses"].items())
    rows = "".join(f"<tr><td>Day {d}</td><td>{v:.1f}</td></tr>" for d, v in losses[-22:])
    table = (f"<details><summary>Learning error by day</summary><p>Lower is better. It goes up and down from step "
             f"to step.</p><table><tr><th>Day</th><th>Error</th></tr>{rows}</table></details>") if rows else ""
    seen = f"Last sign of progress: {int(since // 60)} min ago." if since < 7200 else \
        f"No sign of progress for {since / 3600:.0f} hours."
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{head}</title>
<meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="refresh" content="20">
<style>:root{{color-scheme:light dark;--bg:#f6f7f5;--ink:#1d2621;--soft:#5b675f;--line:#d5dbd6;--fill:#2f7a57}}
@media(prefers-color-scheme:dark){{:root{{--bg:#141a17;--ink:#e8eeea;--soft:#9aa8a0;--line:#2d3832;--fill:#5fbf8f}}}}
body{{margin:0;background:var(--bg);color:var(--ink);font:17px/1.5 system-ui,sans-serif}}
main{{max-width:34rem;margin:0 auto;padding:14vh 1.25rem 3rem}}h1{{font-size:1.9rem;line-height:1.2;margin:0 0 .5rem}}
p{{margin:.25rem 0;color:var(--soft)}}.bar{{height:12px;border-radius:6px;background:var(--line);margin:2rem 0 .5rem;overflow:hidden}}
.bar i{{display:block;height:100%;width:{share * 100:.1f}%;background:var(--fill)}}
dl{{display:grid;grid-template-columns:auto 1fr;gap:.4rem 1.5rem;margin:1.75rem 0}}dt{{color:var(--soft)}}dd{{margin:0;font-variant-numeric:tabular-nums}}
summary{{cursor:pointer}}table{{border-collapse:collapse;margin:.75rem 0}}td,th{{text-align:left;padding:.2rem 2rem .2rem 0;font-variant-numeric:tabular-nums}}</style></head>
<body><main><h1>{head}</h1><p>{say}</p>
<div class="bar" role="progressbar" aria-label="Training done" aria-valuemin="0" aria-valuemax="100" aria-valuenow="{share * 100:.0f}"><i></i></div>
<p>{share * 100:.0f}% done</p>
<dl><dt>Training day</dt><dd>{state['day']} of {days}</dd><dt>Steps today</dt><dd>{today}</dd><dt>Finished</dt><dd>{when}</dd></dl>
{table}<p>{seen} This page refreshes itself.</p></main></body></html>"""


def main() -> None:
    """Serve the page."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8071)
    parser.add_argument("--name", default="The young life")
    args = parser.parse_args()

    class Handler(BaseHTTPRequestHandler):
        """Every address answers with the page."""

        def do_GET(self) -> None:  # noqa: N802
            try:
                newest = max((p.stat().st_mtime for p in args.logs.glob("*.log*")), default=time.time())
                body = page(read(lines_of(args.logs)), args.name, datetime.now(), max(time.time() - newest, 0.0))
            except OSError as error:
                body = f"<!doctype html><title>No log yet</title><p>The life's log cannot be read: {html.escape(str(error))}"
            data = body.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_args) -> None:
            pass

    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
