"""Blind coding on the research page: ``/coding`` and ``/api/coding/...``.

``mount(app, root, home, bearer)`` adds the routes to the research page
(``brain/research/page.py``), behind the same checks: every request from the home
network, every ``/api`` request with the research token. A coder names themselves by
pseudonym, gets their segments one at a time in their own order (``coding.blind_view``:
nothing says which session or condition a segment comes from), and their judgements are
written into the record as ``coding`` rows — directly while no one else writes it, else
through the life's research API (``$RESEARCH_LIFE``, default ``http://127.0.0.1:8080``),
with the same token. These are the only routes of the page that write. They refuse while
the chain does not verify (the page's last walk, at most ten minutes old).

Agreement and disagreements are shown only to a coder who has judged every segment, so
no one's judgements are swayed by another's; a disagreement is then settled with a
resolution row.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse

from . import _charts as c
from . import _rigour as rg
from . import coding as cd

#: Seconds a walk of the chain stands for the coding routes.
WALK_EVERY = 600.0
_HEADERS = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer"}
_CSP = ("default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; "
        "img-src data:; frame-ancestors 'none'; form-action 'none'")


def mount(app: FastAPI, root: Path, home: Callable, bearer: Callable, verifier: Any = None,
          writer: Optional[rg.RowWriter] = None, records: Optional[rg.Records] = None) -> None:
    """Add the blind-coding page and its API routes to ``app`` (see the module docstring):
    ``home`` and ``bearer`` are the page's own checks (the home network; the research
    token), ``verifier`` its chain walker, and ``writer`` and ``records`` where judgements
    go and which records are coded."""
    root = Path(root)
    writer = writer or rg.RowWriter(root, life=os.environ.get("RESEARCH_LIFE") or None)
    lock = threading.Lock()
    holder: Dict[str, cd.CodingIndex] = {}

    def index() -> cd.CodingIndex:
        with lock:
            if "index" not in holder:
                holder["index"] = cd.CodingIndex(root)
            return holder["index"].refresh()

    def all_records() -> rg.Records:
        return records or rg.Records.find(root, experiments=True)

    def intact() -> None:
        """The chain's verdict: the page's last walk if it is under ten minutes old (the life
        keeps writing, and a coder should not wait for a walk of the whole record at every
        segment), else a fresh one."""
        if verifier is None:
            return
        verdict = getattr(verifier, "_verdict", None)
        if verdict is None or time.time() - float(getattr(verifier, "checked_at", 0) or 0) > WALK_EVERY:
            verdict = verifier.verdict()
        if not verdict.ok:
            raise HTTPException(409, "the record's chain does not verify: coding waits until that is understood")

    def scheme_of(sid: str) -> cd.SchemeState:
        state = index().schemes.get(sid)
        if state is None or state.scheme is None:
            raise HTTPException(404, f"no prepared scheme {sid}")
        return state

    def coder_of(coder: Optional[str]) -> str:
        ok, why = cd.coder_allowed(root, coder or "")
        if not ok:
            raise HTTPException(400, why)
        return str(coder)

    def finished(state: cd.SchemeState, coder: str) -> None:
        left = sum(1 for sid in state.segments if coder not in state.judgements.get(sid, {}))
        if left:
            raise HTTPException(409, f"{left} segment(s) of yours are still to code: agreement and disagreements are "
                                     "shown once you have judged every segment, so your judgements stay your own")

    def write(work: Callable[[], Dict[str, Any]]) -> Dict[str, Any]:
        try:
            return work()
        except cd.CodingRefused as error:
            raise HTTPException(400, str(error)) from None
        except rg.WriteRefused as error:
            raise HTTPException(503, str(error)) from None

    async def body_of(request: Request) -> Dict[str, Any]:
        try:
            body = await request.json()
        except ValueError:
            raise HTTPException(400, "the body is not JSON") from None
        if not isinstance(body, dict):
            raise HTTPException(400, "send a JSON object")
        return body

    @app.get("/coding", response_class=HTMLResponse, dependencies=[Depends(home)])
    def coding_page():
        return HTMLResponse(_PAGE, headers={**_HEADERS, "Content-Security-Policy": _CSP})

    @app.get("/api/coding/schemes", dependencies=[Depends(bearer)])
    def schemes(coder: Optional[str] = None):
        who = coder_of(coder) if coder else None
        out = []
        for sid, state in sorted(index().schemes.items()):
            if state.scheme is None:
                continue
            out.append({"id": sid, "version": state.scheme.version, "segments": len(state.segments),
                        "coders": len(state.coders()), "done": state.done_by(who) if who else None})
        return JSONResponse({"schemes": out}, headers=_HEADERS)

    @app.get("/api/coding/{sid}/segment", dependencies=[Depends(bearer)])
    def segment_view(sid: str, coder: str, at: Optional[int] = None, segment: Optional[str] = None):
        intact()
        state, who = scheme_of(sid), coder_of(coder)
        order = state.order_for(who)
        done = state.done_by(who)
        if segment is not None:
            if segment not in state.segments:
                raise HTTPException(404, f"no segment {segment}")
            at = order.index(segment) + 1
        if at is None:
            nxt = state.next_for(who)
            if nxt is None:
                return JSONResponse({"done": True, "of": len(order), "coded": done}, headers=_HEADERS)
            at = order.index(nxt) + 1
        if not 1 <= at <= len(order):
            raise HTTPException(404, f"there are {len(order)} segments")
        segment_id = order[at - 1]
        view = cd.blind_view(state, segment_id, all_records(), at, len(order))
        mine = state.judgements.get(segment_id, {}).get(who)
        return JSONResponse({"done": False, "position": at, "of": len(order), "coded": done, "segment": segment_id,
                             "html": cd.segment_html(view), "codes": [k.as_dict() for k in state.scheme.codes],
                             "mine": None if mine is None else {"codes": mine.codes, "note": mine.note},
                             "description": state.scheme.description}, headers=_HEADERS)

    @app.post("/api/coding/{sid}/judgements", dependencies=[Depends(bearer)])
    async def judgement(sid: str, request: Request):
        intact()
        body = await body_of(request)
        state, who = scheme_of(sid), coder_of(body.get("coder"))
        seconds = body.get("seconds")
        row = write(lambda: cd.judge(state, who, str(body.get("segment") or ""), body.get("codes") or {}, root, writer,
                                     note=str(body.get("note") or ""),
                                     seconds=float(seconds) if isinstance(seconds, (int, float)) else None))
        return JSONResponse({"ok": True, "seq": row.get("seq"), "via": row.get("via", "record")}, headers=_HEADERS)

    @app.get("/api/coding/{sid}/reliability", dependencies=[Depends(bearer)])
    def agreement(sid: str, coder: str):
        state, who = scheme_of(sid), coder_of(coder)
        finished(state, who)
        stats = [cd.reliability(state, code.id) for code in state.scheme.codes]
        return JSONResponse({"codes": [s.as_dict() for s in stats], "summary": [cd.describe_reliability(s) for s in stats]},
                            headers=_HEADERS)

    @app.post("/api/coding/{sid}/resolutions", dependencies=[Depends(bearer)])
    async def resolution(sid: str, request: Request):
        intact()
        body = await body_of(request)
        state, who = scheme_of(sid), coder_of(body.get("coder"))
        finished(state, who)
        row = write(lambda: cd.resolve(state, who, str(body.get("segment") or ""), body.get("codes") or {}, root, writer,
                                       note=str(body.get("note") or "")))
        return JSONResponse({"ok": True, "seq": row.get("seq")}, headers=_HEADERS)

    @app.get("/api/coding/{sid}/segments/{segment_id}/replay", dependencies=[Depends(bearer)])
    def replay(sid: str, segment_id: str, coder: str):
        state, _ = scheme_of(sid), coder_of(coder)
        segment = state.segments.get(segment_id)
        if segment is None:
            raise HTTPException(404, f"no segment {segment_id}")
        found_root = all_records().by_label().get(segment.record)
        if found_root is None:
            raise HTTPException(404, "the segment's record is not here")
        from .record import session_info

        info = session_info(found_root, segment.session)
        found = cd.replay_of(found_root, info, rg.session_rows(found_root, info), segment)
        if not found or not found.get("url"):
            raise HTTPException(404, "no replay of this segment is recorded")
        from world.home_network import IsolationError, check_url

        try:
            check_url(str(found["url"]), "replay")
        except IsolationError as error:
            raise HTTPException(403, str(error)) from None
        return JSONResponse({"url": found["url"], "offset": found["offset"]}, headers=_HEADERS)


_PAGE = c.page("Blind coding", """
<header class="top"><div><div class="eyebrow">Research record</div><h1>Blind coding</h1>
<p class="meta">Judge each segment on what it shows. Nothing here says which session or condition it comes from; your
order is your own. Judgements go into the record under your pseudonym.</p></div>
<button id="theme" type="button" aria-label="Switch between light and dark">Dark</button></header>
<section class="card" id="login"><h2>Who is coding</h2>
<p class="sub">The research token (research/.token, as on the research page) and your pseudonym (R01), never your name.
Both are kept in this tab only.</p>
<form id="who-form"><input id="token" type="password" autocomplete="off" aria-label="Research token" placeholder="token">
<input id="coder" type="text" autocomplete="off" aria-label="Your pseudonym" placeholder="R01" size="6">
<button type="submit">Open</button> <span id="login-status" class="muted"></span></form></section>
<section class="card" id="schemes" hidden><h2>Schemes</h2><p class="sub">Choose what to code.</p>
<div id="scheme-list"></div></section>
<div id="work" hidden>
<p class="meta" id="progress"></p>
<div id="segment"></div>
<section class="card" id="questions"><h2>Your judgement</h2><form id="codes"></form>
<p><button id="prev" type="button">Previous</button> <button id="save" type="button">Save and next</button>
<span id="saved" class="muted"></span></p></section>
<section class="card" id="agreement"><h2>Agreement</h2><p class="sub" id="agreement-note">Shown once you have judged
every segment.</p><button id="show-agreement" type="button">Show agreement and disagreements</button>
<div id="agreement-body"></div></section>
</div>
<p id="error" class="muted" role="alert"></p>
<script>
(() => {
  const $ = id => document.getElementById(id);
  const token = () => sessionStorage.getItem('research-token') || '';
  const coder = () => sessionStorage.getItem('research-coder') || '';
  const say = text => { $('error').textContent = text; };
  let scheme = null, current = null, shownAt = 0;
  async function api(path, body) {
    const options = { headers: { Authorization: 'Bearer ' + token() } };
    if (body !== undefined) { options.method = 'POST'; options.headers['Content-Type'] = 'application/json'; options.body = JSON.stringify(body); }
    const r = await fetch(path, options);
    if (!r.ok) { let detail = r.statusText; try { detail = (await r.json()).detail; } catch (e) {} throw new Error(r.status + ': ' + detail); }
    return r.json();
  }
  const q = s => encodeURIComponent(s);
  const el = (tag, props, ...kids) => { const e = document.createElement(tag); Object.assign(e, props || {}); e.append(...kids); return e; };
  async function loadSchemes() {
    say('');
    try {
      const { schemes } = await api('/api/coding/schemes?coder=' + q(coder()));
      const list = $('scheme-list'); list.replaceChildren();
      for (const s of schemes) {
        list.append(el('p', {}, el('button', { type: 'button', textContent: s.id + ' (version ' + s.version + ')', onclick: () => open(s.id) }),
          ' ', el('span', { className: 'muted', textContent: s.done + ' of ' + s.segments + ' coded by you' })));
      }
      if (!schemes.length) list.append(el('p', { className: 'empty', textContent: 'No scheme is prepared yet.' }));
      $('schemes').hidden = false; $('login-status').textContent = coder();
    } catch (e) { say(e.message); }
  }
  async function open(id, at, segment) {
    scheme = id; say(''); $('saved').textContent = '';
    try {
      const view = await api('/api/coding/' + q(id) + '/segment?coder=' + q(coder()) + (at ? '&at=' + at : '')
        + (segment ? '&segment=' + q(segment) : ''));
      $('work').hidden = false;
      if (view.done) {
        current = null;
        $('progress').textContent = 'All ' + view.of + ' segments are coded. Thank you.';
        $('segment').replaceChildren(); $('questions').hidden = true; return;
      }
      current = view; shownAt = Date.now(); $('questions').hidden = false;
      $('progress').textContent = 'Scheme ' + id + ' · segment ' + view.position + ' of ' + view.of + ' · ' + view.coded + ' coded by you';
      $('segment').innerHTML = view.html;          // made on the server, every text escaped
      for (const b of $('segment').querySelectorAll('button.replay')) b.addEventListener('click', replay);
      const form = $('codes'); form.replaceChildren();
      for (const code of view.codes) {
        const set = el('fieldset', { className: 'code' }, el('legend', { textContent: code.question }),
          el('p', { className: 'sub', textContent: code.definition }));
        const had = view.mine ? view.mine.codes[code.id] : undefined;
        if (code.numeric) {
          set.append(el('input', { type: 'number', min: 0, max: code.maximum, name: code.id, value: had === undefined ? '' : had }));
        } else {
          for (const v of code.values) {
            const input = el('input', { type: 'radio', name: code.id, value: v, checked: had === v });
            set.append(el('label', {}, input, ' ' + v));
          }
        }
        form.append(set);
      }
      form.append(el('label', { className: 'sub' }, 'Note (optional) ', el('textarea', { name: 'note', rows: 2, value: view.mine ? view.mine.note : '' })));
    } catch (e) { say(e.message); }
  }
  async function save() {
    if (!current) return;
    const codes = {}; let note = '';
    for (const input of $('codes').elements) {
      if (!input.name) continue;
      if (input.name === 'note') { note = input.value; continue; }
      if (input.type === 'radio') { if (input.checked) codes[input.name] = input.value; continue; }
      if (input.value !== '') codes[input.name] = Number(input.value);
    }
    try {
      await api('/api/coding/' + q(scheme) + '/judgements', { coder: coder(), segment: current.segment, codes, note, seconds: (Date.now() - shownAt) / 1000 });
      $('saved').textContent = 'saved';
      open(scheme);
    } catch (e) { say(e.message); }
  }
  async function replay(event) {
    try {
      const found = await api('/api/coding/' + q(scheme) + '/segments/' + q(event.currentTarget.dataset.segment) + '/replay?coder=' + q(coder()));
      window.open(found.url + '#t=' + Math.round(found.offset), '_blank', 'noopener');
    } catch (e) { say(e.message); }
  }
  async function agreement() {
    try {
      const data = await api('/api/coding/' + q(scheme) + '/reliability?coder=' + q(coder()));
      const body = $('agreement-body'); body.replaceChildren();
      for (const line of data.summary) body.append(el('p', { textContent: line }));
      for (const stats of data.codes) {
        for (const d of stats.disagreements) {
          const row = el('p', {}, el('span', { className: 'mono', textContent: d.segment + ' ' + d.code + ': ' }),
            Object.entries(d.values).map(([k, v]) => k + ' ' + v).join(', ') + (d.resolved !== null ? ' → resolved: ' + d.resolved : ' '));
          if (d.resolved === null) {
            const pick = el('input', { type: 'text', size: 6, placeholder: 'value' });
            row.append(pick, ' ', el('button', { type: 'button', textContent: 'Resolve', onclick: async () => {
              const value = /^[0-9]+$/.test(pick.value) ? Number(pick.value) : pick.value;
              try { await api('/api/coding/' + q(scheme) + '/resolutions', { coder: coder(), segment: d.segment, codes: { [d.code]: value } }); agreement(); }
              catch (e) { say(e.message); } } }), ' ',
              el('button', { type: 'button', textContent: 'View', onclick: () => viewSegment(d.segment) }));
          }
          body.append(row);
        }
      }
    } catch (e) { say(e.message); }
  }
  const viewSegment = segment => { open(scheme, null, segment); window.scrollTo(0, 0); };
  $('who-form').addEventListener('submit', e => { e.preventDefault();
    if ($('token').value.trim()) sessionStorage.setItem('research-token', $('token').value.trim());
    sessionStorage.setItem('research-coder', $('coder').value.trim().toUpperCase()); $('token').value = ''; loadSchemes(); });
  $('save').addEventListener('click', save);
  $('prev').addEventListener('click', () => { if (current && current.position > 1) open(scheme, current.position - 1); });
  $('show-agreement').addEventListener('click', agreement);
  if (token() && coder()) { $('coder').value = coder(); loadSchemes(); }
})();
</script>
""").replace("</style>", cd.CODING_STYLE + "</style>", 1)
