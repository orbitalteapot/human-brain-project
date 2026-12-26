"""The life's research API, on its page server (``docs/research/contract.md`` section 3).

Every call needs ``Authorization: Bearer <token>`` (the token in ``research/.token``,
made at the life's first start, owner-only) and must come from the home network
(``world/home_network.py``: private, loopback, link-local and the owner's overlay
addresses). The address checked is the connection's own, never a header a client could
write. A caller off the home network, or one that names this machine by an internet name
(``trusted_host``: DNS rebinding), is refused before its token is even looked at. The token
is compared with ``hmac.compare_digest`` and taken from the header only, never a URL. A body
is at most ``MAX_BODY`` bytes of JSON (the page server also refuses anything that changes
state unless it is ``application/json`` from its own origin: ``brain/interface/server.py``).

``mount(app, capture)`` adds the routes; ``brain/interface/server.py`` does that when the
life gives it its ``Capture``.

While the welfare pause holds (a welfare rule ended sessions, and the entity has not had a
night since: ``record.py``), beginning a session answers 423 with the reason in words.
Lifting the pause early (``POST /api/research/resume``) is the owner's: it is answered
only on the life's own machine (loopback), with the token.

``POST /api/research/save`` asks the life to save itself now (``Living.save``, between two
ticks: its mind state, people and life memory, its Mind), so that a fork copied next is of
its present (``brain/research/targets.py``, ``life_snapshot``): by day the people memory
and the mind state are otherwise written only at the night's save. Like ``resume`` it is
answered on the life's own machine only (forks are made where its checkpoint is), and at
most once every ``SAVE_EVERY`` seconds (a save holds the life while it writes): a request
sooner is answered with the save just made (``recent``). It asks nothing of the being and
gives the life nothing: it holds its being token alone, as before.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, Optional

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

import ipaddress

from world.home_network import home_peer, trusted_host

from .capture import public, reason_refused, research_token, token_matches
from .record import ParticipantRefused, ResearchPaused
from .rows import RowRefused, accept

PREFIX = "/api/research"
#: The largest body a research call may send.
MAX_BODY = 1 << 20
#: A save asked for sooner than this after the last one (seconds) is answered with that one.
SAVE_EVERY = 10.0


def own_machine(request: Request) -> bool:
    """Whether the caller is on the life's own machine (loopback)."""
    host = request.client.host if request.client is not None else ""
    try:
        address = ipaddress.ip_address(host.split("%")[0])
        address = getattr(address, "ipv4_mapped", None) or address
        return address.is_loopback
    except ValueError:
        return False


def refusal(request: Request, token: str) -> Optional[JSONResponse]:
    """Why a request is refused, or None: off the home network (403), or without the
    token (401)."""
    host = request.client.host if request.client is not None else ""
    if not home_peer(host):
        return JSONResponse({"error": "the research API answers the home network only"},
                            status_code=403)
    if not trusted_host(request.headers.get("host")):
        return JSONResponse({"error": "the research API answers home-network names only (an address, "
                                      "a local name, or one in HBP_HOME_NAMES)"}, status_code=403)
    scheme, _, given = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer" or not token_matches(given.strip(), token):
        return JSONResponse({"error": "a research token is needed (Authorization: Bearer ...)"},
                            status_code=401, headers={"WWW-Authenticate": "Bearer"})
    return None


async def _body(request: Request) -> Dict[str, Any]:
    size = request.headers.get("content-length", "")
    if not size.isdigit() or int(size) > MAX_BODY:
        raise _Bad(f"send a JSON body of at most {MAX_BODY} bytes, with its length")
    try:
        body = await request.json()
    except ValueError:
        raise _Bad("the body is not JSON") from None
    if not isinstance(body, dict):
        raise _Bad("send a JSON object")
    return body


class _Bad(ValueError):
    """A request the research API refuses as malformed (a 400)."""

    pass


def _text(body: Dict[str, Any], key: str, required: bool = False) -> str:
    value = body.get(key, "")
    if value is None:
        value = ""
    if not isinstance(value, str):
        raise _Bad(f'"{key}" must be text')
    if required and not value.strip():
        raise _Bad(f'"{key}" is required')
    return value


def _flag(body: Dict[str, Any], key: str, default: bool) -> bool:
    value = body.get(key, default)
    if not isinstance(value, bool):                 # only a literal true or false
        raise _Bad(f'"{key}" must be true or false')
    return value


def _participants(body: Dict[str, Any]):
    people = body.get("participants") or []
    if not isinstance(people, list):
        raise _Bad('"participants" must be a list of {"name", "role"}')
    out = []
    for person in people:
        if not isinstance(person, dict) or not isinstance(person.get("name"), str) \
                or not isinstance(person.get("role", ""), str):
            raise _Bad('each participant is {"name": text, "role": text}')
        out.append({"name": person["name"], "role": person.get("role", "")})
    return out


def mount(app, capture, token: Optional[str] = None) -> None:
    """Add the research routes for ``capture`` (a ``brain.research.capture.Capture``)."""
    token = token or research_token(capture.root)

    def answer(work, *args, **kwargs):
        async def run(request: Request) -> JSONResponse:
            refused = refusal(request, token)
            if refused is not None:
                return refused
            try:
                status, value = await work(request, *args, **kwargs)
            except (_Bad, RowRefused) as error:
                return JSONResponse({"error": str(error)}, status_code=400)
            except KeyError as error:
                return JSONResponse({"error": str(error).strip("'\"")}, status_code=404)
            except ResearchPaused as error:          # the welfare pause: until its next night
                return JSONResponse({"error": str(error), "paused": error.pause}, status_code=423)
            except ParticipantRefused as error:      # the registry says they withdrew
                return JSONResponse({"error": str(error)}, status_code=403)
            return JSONResponse(value, status_code=status)
        return run

    async def head(request: Request):
        return 200, capture.head()

    async def sessions(request: Request):
        return 200, await run_in_threadpool(capture.sessions)

    async def begin(request: Request):
        body = await _body(request)
        options = dict(title=_text(body, "title", required=True),
                       protocol=_text(body, "protocol"), participants=_participants(body),
                       learn=_flag(body, "learn", True), notes=_text(body, "notes"),
                       live=_flag(body, "live", True), who=_text(body, "who"))
        meta = body.get("meta")
        if meta is not None:
            if not isinstance(meta, dict):
                raise _Bad('"meta" must be an object')
            options["meta"] = meta
        # The life's lock is taken to switch what may be learned from: off the event loop.
        sid = await run_in_threadpool(lambda: capture.begin(**options))
        return 200, {"id": sid}

    async def end(request: Request):
        sid = request.path_params["sid"]
        body = await _body(request)
        reason, who = _text(body, "reason"), _text(body, "who")
        if reason_refused(reason):
            raise _Bad(reason_refused(reason))
        info = await run_in_threadpool(lambda: capture.end(sid, reason=reason, who=who))
        return 200, info

    async def marker(request: Request):
        body = await _body(request)
        label, note, who = _text(body, "label", required=True), _text(body, "note"), _text(body, "who")
        return 200, public(await run_in_threadpool(lambda: capture.mark(label, note=note, who=who)))

    async def note(request: Request):
        body = await _body(request)
        text, who = _text(body, "text", required=True), _text(body, "who")
        return 200, public(await run_in_threadpool(lambda: capture.note(text, who=who)))

    async def state(request: Request):
        return 200, public(capture.newest_state)

    async def rows(request: Request):
        body = await _body(request)
        return 200, public(await run_in_threadpool(lambda: accept(capture.record, body)))

    async def alerts(request: Request):
        try:
            count = int(request.query_params.get("n", "20"))
        except ValueError:
            raise _Bad('"n" must be a whole number') from None
        count = min(max(count, 0), 500)
        found = await run_in_threadpool(lambda: capture.alerts(count))
        return 200, {"alerts": found, "paused": capture.paused}

    async def resume(request: Request):
        if not own_machine(request):
            return 403, {"error": "lifting the welfare pause is the owner's: run it on the life's "
                                  "own machine (--life http://127.0.0.1:<port>)"}
        body = await _body(request)
        reason, who = _text(body, "reason", required=True), _text(body, "who")
        row = await run_in_threadpool(lambda: capture.resume(reason, who=who))
        if row is None:
            return 409, {"error": "nothing to resume: research sessions are not paused"}
        return 200, public(row)

    saving, last = threading.Lock(), {}

    def save_now():
        saver = getattr(capture, "save_life", None)       # Living.save, set by the life
        with saving:
            if last and time.time() - last["t"] < SAVE_EVERY:
                return 200, {**last, "recent": True}
            began = time.monotonic()
            try:
                saver()
            except Exception as error:  # noqa: BLE001 — said; the fork falls back to its last save
                return 503, {"error": f"the life could not save: {type(error).__name__}: {error}"[:300]}
            now = time.time()
            last.update(saved=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)), t=now,
                        seconds=round(time.monotonic() - began, 3))
            return 200, {**last, "recent": False}

    async def save(request: Request):
        if not own_machine(request):
            return 403, {"error": "a save is asked for by a fork made on the life's own machine "
                                  "(--life http://127.0.0.1:<port>)"}
        await _body(request)
        if getattr(capture, "save_life", None) is None:
            return 409, {"error": "this life does not save on request (it is not living here)"}
        return await run_in_threadpool(save_now)

    app.add_api_route(f"{PREFIX}/head", answer(head), methods=["GET"])
    app.add_api_route(f"{PREFIX}/sessions", answer(sessions), methods=["GET"])
    app.add_api_route(f"{PREFIX}/sessions", answer(begin), methods=["POST"])
    app.add_api_route(PREFIX + "/sessions/{sid}/end", answer(end), methods=["POST"])
    app.add_api_route(f"{PREFIX}/markers", answer(marker), methods=["POST"])
    app.add_api_route(f"{PREFIX}/notes", answer(note), methods=["POST"])
    app.add_api_route(f"{PREFIX}/state", answer(state), methods=["GET"])
    app.add_api_route(f"{PREFIX}/rows", answer(rows), methods=["POST"])
    app.add_api_route(f"{PREFIX}/alerts", answer(alerts), methods=["GET"])
    app.add_api_route(f"{PREFIX}/resume", answer(resume), methods=["POST"])
    app.add_api_route(f"{PREFIX}/save", answer(save), methods=["POST"])
