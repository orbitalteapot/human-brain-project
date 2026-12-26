"""The research page: the record's sessions, their reports and exports, and the chain's
verdict, for researchers on the home network. It only reads, except blind coding
(``/coding``, ``brain/research/coding_page.py``), whose judgements are written as
``coding`` rows.

    python -m brain.research.page --root research --port 8090

Open ``http://<spark>:8090/`` from a PC on the home network, paste the research token
(``research/.token``, contract section 3: made owner-only, 0600, if there is none, and
reused after that), and the page lists the sessions; each has its report (opened in a
new tab, or saved) and its export (a zip of CSVs, the data dictionary and the
manifest). The head hash and the verdict of a fresh check of the chain are at the top
(the routine check: closed days the anchored verified prefix vouches for are confirmed by
their digest, the rest walked row by row; ``brain/research/verified.py``).

Every request must come from the home network (``world/home_network.py``); every
``/api`` request must carry ``Authorization: Bearer <token>``. The page itself (``/``)
holds no data, only the form that asks for the token. Everything served is
pseudonymised unless the page was started with ``--allow-identified`` and the request
asks with ``identified=1``.

Reading needs no lock: the page runs beside the living process, which keeps writing. A
last line still being written is not a break (``analysis.check``).

Reports and exports each load the record (or a session of it) into memory, so the page
makes at most ``HEAVY_AT_ONCE`` of them at once (another waits up to ``HEAVY_WAIT``
seconds, then is answered 503 with ``Retry-After``), and one address may ask for at most
``HEAVY_PER_CLIENT`` in ``HEAVY_WINDOW`` seconds (then 429 with ``Retry-After``): a token
holder cannot keep the Spark's CPU busy (``docs/security-review.md``, checklist item 11).
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import re
import secrets
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Iterator, Optional, Tuple

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response

from world.home_network import home_peer, uvicorn_proxy_options

from . import _charts as c
from .analysis import BrokenRecord, _sessions, check, head, load, read_registry
from .capture import ENDED_BY
from .export import Pseudonymiser, export_zip
from .record import DEFAULT_ROOT, Verdict, day_files, list_sessions
from .report import development_report, session_report
from .verified import DigestCache

_SID = re.compile(r"^[A-Za-z0-9._-]{1,80}$")
_HEADERS = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer"}
_REPORT_CSP = ("default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; "
               "frame-ancestors 'none'")
_PAGE_CSP = ("default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; "
             "img-src data:; frame-ancestors 'none'; form-action 'none'")


#: Reports and exports made at once; how long another waits for its turn (seconds).
HEAVY_AT_ONCE = 2
HEAVY_WAIT = 20.0
#: Reports and exports one address may ask for within ``HEAVY_WINDOW`` seconds.
HEAVY_PER_CLIENT = 30
HEAVY_WINDOW = 60.0
#: Addresses remembered at most (the oldest are forgotten first).
_CLIENTS_KEPT = 1024


class Limiter:
    """Bounds the page's heavy work: ``at_once`` at a time (a request waits ``wait``
    seconds for its turn, then 503), and ``per_client`` per address within ``window``
    seconds (then 429). Both say when to come back (``Retry-After``)."""

    def __init__(self, at_once: int = HEAVY_AT_ONCE, per_client: int = HEAVY_PER_CLIENT,
                 window: float = HEAVY_WINDOW, wait: float = HEAVY_WAIT,
                 clock: Callable[[], float] = time.monotonic):
        self.at_once, self.per_client = max(int(at_once), 1), max(int(per_client), 1)
        self.window, self.wait, self.clock = float(window), float(wait), clock
        self._slots = threading.BoundedSemaphore(self.at_once)
        self._asked: "collections.OrderedDict[str, Deque[float]]" = collections.OrderedDict()
        self._lock = threading.Lock()

    def _count(self, client: str) -> None:
        """Count one heavy request for ``client`` in its sliding window, or refuse it (429,
        with when to come back) when it has had ``per_client`` already; at most
        ``_CLIENTS_KEPT`` addresses are remembered."""
        now = self.clock()
        with self._lock:
            asked = self._asked.pop(client, None) or collections.deque()
            while asked and asked[0] <= now - self.window:
                asked.popleft()
            if len(asked) >= self.per_client:
                self._asked[client] = asked
                after = max(1, int(asked[0] + self.window - now) + 1)
                raise HTTPException(429, f"too many reports and exports from this address: at most "
                                         f"{self.per_client} in {self.window:g} s; try again in {after} s",
                                    headers={"Retry-After": str(after)})
            asked.append(now)
            self._asked[client] = asked                    # the newest at the end
            while len(self._asked) > _CLIENTS_KEPT:
                self._asked.popitem(last=False)

    @contextlib.contextmanager
    def heavy(self, client: str) -> Iterator[None]:
        """Around one report or export: counted for ``client``, then made in its turn."""
        self._count(client or "?")
        if not self._slots.acquire(timeout=self.wait):
            raise HTTPException(503, f"the page is making {self.at_once} reports or exports already; try "
                                     f"again in a moment", headers={"Retry-After": "10"})
        try:
            yield
        finally:
            self._slots.release()


def research_token(root: Path) -> str:
    """The research token (``research/.token``): made, readable only by its owner, if
    there is none; the same file the life's research API reads."""
    from world.hosting import owner_token

    return owner_token(Path(root) / ".token")


def token_from_file(path: Path) -> str:
    """The research token from a file this page reads but does not own: the record's
    ``.token`` when the record is written by its own account and read by the group
    ``hbp-research`` (``deploy/accounts.sh``: 0640), as the page's system unit runs. A
    regular file of its own (never a link), at least 32 characters; never made here."""
    import os
    import stat

    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(fd, "r", encoding="utf-8") as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise PermissionError(f"{path} is not a regular file")
        if os.fstat(handle.fileno()).st_mode & 0o007:
            raise PermissionError(f"{path} is readable by everyone: not trusted as the token")
        token = handle.read().strip()
    if len(token) < 32:
        raise ValueError(f"{path} holds no research token")
    return token


class Verifier:
    """The chain's verdict, walked again whenever a day file changed since the last
    walk (one walk at a time; callers during a walk wait for it). The closed days' digests
    are kept between walks by each file's identity (``verified.DigestCache``: device,
    inode, size, modification and change times), so a walk again hashes only a day file
    that changed: while the life writes, a request costs a ``stat`` per day and the rows
    walked (today's, and yesterday's until the next anchor), not the record's bytes."""

    def __init__(self, root: Path):
        self.root = root
        self._lock = threading.Lock()
        self._key: Optional[Tuple] = None
        self._verdict: Optional[Verdict] = None
        self.cache = DigestCache()
        self.checked_at: Optional[float] = None
        self.seconds: Optional[float] = None

    def _state(self) -> Tuple:
        """Every day file's name and identity: a day changed in any way (its times set back
        included) is walked again."""
        return tuple((p.name, *DigestCache.identity(p)) for p in day_files(self.root))

    def verdict(self, fresh: bool = False) -> Verdict:
        """The chain's verdict: walked again (``check``, with the digest cache) when any day
        file changed since the last walk or when asked ``fresh``, else the last one."""
        with self._lock:
            key = self._state()
            if fresh or key != self._key or self._verdict is None:
                started = time.monotonic()
                self._verdict = check(self.root, cache=self.cache)
                self.seconds = time.monotonic() - started
                self._key, self.checked_at = key, time.time()
            return self._verdict

    def describe(self, fresh: bool = False) -> Dict[str, Any]:
        """The chain's verdict as the page's API answers it, with when it was checked and
        how long it took."""
        verdict = self.verdict(fresh)
        return {"ok": verdict.ok, "rows": verdict.rows, "head": verdict.head, "problem": verdict.problem,
                "verdict": verdict.describe(), "checked_at": self.checked_at, "seconds": self.seconds}


def create_app(root: Path = DEFAULT_ROOT, token: Optional[str] = None, allow_identified: bool = False,
               limiter: Optional[Limiter] = None) -> FastAPI:
    """The page's app. ``token``: the bearer token (default: ``research/.token``, made
    if missing). ``allow_identified``: let a request ask for names (``identified=1``).
    ``limiter``: how many reports and exports, at once and per address (``Limiter``)."""
    root = Path(root)
    token = token or research_token(root)
    verifier = Verifier(root)
    limiter = limiter or Limiter()
    app = FastAPI(title="Research record", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.root, app.state.verifier, app.state.limiter = root, verifier, limiter

    def heavy(request: Request):
        return limiter.heavy(request.client.host if request.client else "")

    def home(request: Request) -> None:
        host = request.client.host if request.client else None
        if not home_peer(host):
            raise HTTPException(403, "the research page is for the home network only")

    def bearer(request: Request) -> None:
        home(request)
        given = request.headers.get("authorization", "")
        scheme, _, value = given.partition(" ")
        if scheme.lower() != "bearer" or not secrets.compare_digest(value.strip().encode(), token.encode()):
            raise HTTPException(401, "the research token is needed (Authorization: Bearer <token>)",
                                headers={"WWW-Authenticate": "Bearer"})

    def identified(request: Request) -> bool:
        asked = request.query_params.get("identified") in ("1", "true", "yes")
        if asked and not allow_identified:
            raise HTTPException(403, "names are not served from this page (start it with --allow-identified)")
        return asked

    def loaded(request: Request, **filters):
        allow = request.query_params.get("allow_broken") in ("1", "true", "yes")
        try:
            return load(root, verdict=verifier.verdict(), allow_broken=allow, **filters)
        except BrokenRecord as error:
            raise HTTPException(409, f"{error} Ask with allow_broken=1 to read it anyway.") from None

    def session_id(sid: str) -> str:
        if not _SID.match(sid) or not (root / "sessions" / f"{sid}.json").exists():
            raise HTTPException(404, f"no session {sid}")
        return sid

    @app.get("/", response_class=HTMLResponse, dependencies=[Depends(home)])
    def index():
        return HTMLResponse(_PAGE, headers={**_HEADERS, "Content-Security-Policy": _PAGE_CSP})

    @app.get("/api/head", dependencies=[Depends(bearer)])
    def get_head():
        return JSONResponse({"head": head(root), "chain": verifier.describe()}, headers=_HEADERS)

    @app.get("/api/verify", dependencies=[Depends(bearer)])
    def get_verify(fresh: bool = True):
        """A fresh check of the whole chain (``fresh=0``: the last one, if nothing changed)."""
        return JSONResponse({"head": head(root), "chain": verifier.describe(fresh)}, headers=_HEADERS)

    @app.get("/api/sessions", dependencies=[Depends(bearer)])
    def get_sessions(request: Request):
        names = identified(request)
        infos = {info["id"]: info for info in list_sessions(root) if info.get("id")}
        table = _sessions(root, list(infos), infos, [], pd.DataFrame(), verifier.verdict())
        out = []
        pseudonyms = None
        if not names:
            registry = read_registry(root)
            seen = [n for v in table["participant_names"].fillna("") for n in str(v).split(";")] if len(table) else []
            pseudonyms = Pseudonymiser(registry, seen)
        for row in table.to_dict(orient="records"):
            entry = {k: row.get(k) for k in ("id", "title", "protocol", "participant_names", "participant_roles",
                                             "started", "ended", "duration_s", "end_reason", "ended_by", "open",
                                             "learn", "live", "source")}
            entry = {k: (None if isinstance(v, float) and v != v else v) for k, v in entry.items()}
            if pseudonyms is not None:
                entry = {k: pseudonyms.text(v) for k, v in entry.items()}
            # A session no person ended says what did: the night, a timeout, a welfare rule.
            entry["state"] = ("open" if entry["open"] else ENDED_BY.get(str(entry.get("ended_by") or ""), "ended"))
            entry["start"], entry["end"] = c.when(entry["started"]), c.when(entry["ended"])
            out.append(entry)
        return JSONResponse({"sessions": out, "pseudonymised": not names}, headers=_HEADERS)

    @app.get("/api/sessions/{sid}/report", dependencies=[Depends(bearer)])
    def get_report(sid: str, request: Request):
        sid = session_id(sid)
        names = identified(request)
        with heavy(request):
            html = session_report(loaded(request, session=sid), sid, identified=names)
        return HTMLResponse(html, headers={**_HEADERS, "Content-Security-Policy": _REPORT_CSP})

    @app.get("/api/development/report", dependencies=[Depends(bearer)])
    def get_development(request: Request):
        names = identified(request)
        with heavy(request):
            html = development_report(loaded(request), identified=names)
        return HTMLResponse(html, headers={**_HEADERS, "Content-Security-Policy": _REPORT_CSP})

    @app.get("/api/milestones/report", dependencies=[Depends(bearer)])
    def get_milestones(request: Request):
        from .milestones_report import milestones_report

        names = identified(request)
        with heavy(request):
            html = milestones_report(loaded(request), identified=names)
        return HTMLResponse(html, headers={**_HEADERS, "Content-Security-Policy": _REPORT_CSP})

    @app.get("/api/export.zip", dependencies=[Depends(bearer)])
    def get_export(request: Request, session: Optional[str] = None, start: Optional[float] = None,
                   end: Optional[float] = None, min_confidence: Optional[float] = None):
        names = identified(request)
        if session is not None:
            session_id(session)
        with heavy(request):
            # min_confidence: without the speech the ASR host was unsure of (analysis.heard_kept)
            data = loaded(request, session=session, start=start, end=end, min_confidence=min_confidence)
            payload = export_zip(data, pseudonymised=not names)
        label = session or "record"
        kind = "identified" if names else "pseudonymised"
        return Response(payload, media_type="application/zip",
                        headers={**_HEADERS, "Content-Disposition": f'attachment; filename="{label}-{kind}.zip"'})

    from .coding_page import mount as mount_coding          # blind coding: docs/research/rigour.md

    mount_coding(app, root, home=home, bearer=bearer, verifier=verifier)
    return app


_PAGE = c.page("Research record", """
<header class="top"><div><div class="eyebrow">Research record</div><h1>Sessions, reports and exports</h1>
<p class="meta">Read-only. Everything here is pseudonymised. The chain is walked again whenever the record has
grown.</p></div><button id="theme" type="button" aria-label="Switch between light and dark">Dark</button></header>
<section class="card" id="login"><h2>Research token</h2>
<p class="sub">The token is in research/.token on the Spark (the owner gives each researcher a copy). It is kept in
this tab only.</p>
<form id="token-form"><input id="token" type="password" autocomplete="off" aria-label="Research token"
 style="font:inherit;padding:4px 8px;border:1px solid var(--axis);border-radius:8px;background:var(--surface);color:var(--ink);width:min(420px,100%)">
<button type="submit">Open</button> <span id="login-status" class="muted"></span></form></section>
<section class="card" id="chain" hidden><h2>The chain</h2><p class="sub" id="chain-verdict"></p>
<table><tbody><tr><td class="muted">Head hash (copy it as an anchor)</td><td class="mono" id="head-hash"></td></tr>
<tr><td class="muted">Head row</td><td id="head-row"></td></tr>
<tr><td class="muted">Last walked</td><td id="checked"></td></tr></tbody></table>
<p><button id="verify" type="button">Walk the chain again</button>
<button id="development" type="button">Development report</button>
<button id="milestones" type="button">Milestones</button>
<button id="export-all" type="button">Export the whole record</button>
<a href="/coding">Blind coding</a></p></section>
<section class="card" id="sessions" hidden><h2>Sessions</h2><p class="sub">Open a report in a new tab, save it, or
download the session's export (CSV tables, data dictionary, manifest).</p>
<div class="scroll"><table><thead><tr><th>began (UTC)</th><th>title</th><th>protocol</th><th>participants</th>
<th>length</th><th>state</th><th></th></tr></thead><tbody id="session-rows"></tbody></table></div></section>
<p id="error" class="muted" role="alert"></p>
<script>
(() => {
  const $ = id => document.getElementById(id);
  const key = 'research-token';
  const token = () => sessionStorage.getItem(key) || '';
  const say = text => { $('error').textContent = text; };
  async function api(path) {
    const r = await fetch(path, { headers: { Authorization: 'Bearer ' + token() } });
    if (!r.ok) { let detail = r.statusText; try { detail = (await r.json()).detail; } catch (e) {} throw new Error(r.status + ': ' + detail); }
    return r;
  }
  const length = s => s == null ? '–' : s < 60 ? Math.round(s) + ' s' : s < 3600 ? Math.floor(s / 60) + ' min' : (s / 3600).toFixed(1) + ' h';
  function chain(info) {
    const v = info.chain || info;
    $('chain-verdict').textContent = (v.ok ? '✓ ' : '✕ ') + v.verdict + (v.ok ? '' : ' — reports and exports are refused until this is understood.');
    $('head-hash').textContent = v.head;
    if (info.head) $('head-row').textContent = 'seq ' + info.head.seq + ' · day ' + info.head.day;
    $('checked').textContent = v.checked_at ? new Date(v.checked_at * 1000).toISOString().replace('.000', '') + ' (' + (v.seconds || 0).toFixed(2) + ' s)' : '';
  }
  async function openReport(path, button) {
    const tab = window.open('', '_blank');
    button.disabled = true;
    try {
      const html = await (await api(path)).text();
      const url = URL.createObjectURL(new Blob([html], { type: 'text/html' }));
      if (tab) tab.location = url; else window.location = url;
    } catch (e) { if (tab) tab.close(); say(e.message); }
    finally { button.disabled = false; }
  }
  async function download(path, name, button) {
    button.disabled = true;
    try {
      const blob = await (await api(path)).blob();
      const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = name; a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 10000);
    } catch (e) { say(e.message); }
    finally { button.disabled = false; }
  }
  const button = (text, action) => { const b = document.createElement('button'); b.type = 'button'; b.textContent = text; b.addEventListener('click', () => action(b)); return b; };
  async function load() {
    say('');
    try {
      chain(await (await api('/api/head')).json());
      const { sessions } = await (await api('/api/sessions')).json();
      const body = $('session-rows'); body.replaceChildren();
      for (const s of sessions.slice().reverse()) {
        const tr = document.createElement('tr');
        const cell = (text, cls) => { const td = document.createElement('td'); td.textContent = text == null ? '' : text; if (cls) td.className = cls; tr.append(td); return td; };
        cell(s.start, 'time'); cell(s.title); cell(s.protocol); cell((s.participant_names || '').split(';').join(', '));
        cell(length(s.duration_s), 'num'); cell(s.state || (s.open ? 'open' : 'ended'));
        const actions = cell('');
        actions.append(button('Report', b => openReport('/api/sessions/' + encodeURIComponent(s.id) + '/report', b)), ' ',
          button('Save', b => download('/api/sessions/' + encodeURIComponent(s.id) + '/report', s.id + '.html', b)), ' ',
          button('Export', b => download('/api/export.zip?session=' + encodeURIComponent(s.id), s.id + '-pseudonymised.zip', b)));
        body.append(tr);
      }
      if (!sessions.length) { const tr = document.createElement('tr'); const td = document.createElement('td'); td.colSpan = 7; td.className = 'empty'; td.textContent = 'No sessions yet.'; tr.append(td); body.append(tr); }
      $('chain').hidden = false; $('sessions').hidden = false; $('login-status').textContent = 'open';
    } catch (e) { say(e.message); $('login-status').textContent = ''; }
  }
  $('token-form').addEventListener('submit', e => { e.preventDefault(); sessionStorage.setItem(key, $('token').value.trim()); $('token').value = ''; load(); });
  $('verify').addEventListener('click', async () => { try { chain(await (await api('/api/verify')).json()); } catch (e) { say(e.message); } });
  $('development').addEventListener('click', e => openReport('/api/development/report', e.currentTarget));
  $('milestones').addEventListener('click', e => openReport('/api/milestones/report', e.currentTarget));
  $('export-all').addEventListener('click', e => download('/api/export.zip', 'record-pseudonymised.zip', e.currentTarget));
  if (token()) load();
})();
</script>
""")


def main(argv=None) -> int:
    """The command line: serve the research page on the home network."""
    parser = argparse.ArgumentParser(prog="python -m brain.research.page",
                                     description="The read-only research page: sessions, reports, exports, the chain.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="the record's folder")
    parser.add_argument("--host", default="0.0.0.0", help="where to listen (home-network clients only are served)")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--allow-identified", action="store_true",
                        help="let a request ask for names (identified=1); off by default")
    parser.add_argument("--token-file", type=Path, default=None,
                        help="read the token from this file instead of <root>/.token (the record "
                             "written by its own account: deploy/accounts.sh); never made here")
    args = parser.parse_args(argv)
    if not (args.root / "days").is_dir():
        print(f"{args.root} holds no record (no days/ folder)", file=sys.stderr)
        return 1
    import uvicorn

    token = token_from_file(args.token_file) if args.token_file else None
    app = create_app(args.root, token=token, allow_identified=args.allow_identified)
    where = args.token_file or args.root / ".token"
    print(f"Research page on port {args.port}; token: {where}"
          f"{'' if args.token_file else ' (readable only by you)'}. "
          f"{'Names can be asked for.' if args.allow_identified else 'Everything served is pseudonymised.'}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning", **uvicorn_proxy_options())
    return 0


if __name__ == "__main__":
    sys.exit(main())
