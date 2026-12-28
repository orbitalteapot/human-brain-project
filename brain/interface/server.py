"""The web interface: one app, two modes.

``live`` is the conversation — camera and microphone up, text down. Nothing audible
comes back: the being has no voice, so its side of the exchange is always written.
``training`` is the dashboard — losses, the collapse monitor, reconstructions, and
playable audio of what it *heard* and what its auditory cortex rebuilt, so you can watch
and hear the being develop rather than reading numbers off a terminal.

The publish path always holds only the most recent frame. A browser that cannot keep up
gets stale frames dropped rather than backing up the training loop behind it — the one
property of the original visualization server worth carrying over verbatim.

**With a Mind attached, the self decides here too.** Without one, every turn went
straight to ``InteractionSession.respond``: the being answered, but its policy chose
nothing and a borrowed voice could never be reached for. Given a ``Mind``, a turn goes
through ``Mind.turn`` — the same loop ``talk.py`` runs — and the reply carries what it
chose, its measured confidence, its goal and how it is. Without one, the app behaves
exactly as it always did.

Tools the being writes wait for a person, and a person approves them here with a JSON
``POST``. Approval is deliberately not offered over the websocket: browsers apply no
same-origin rule to websockets, so any page open in the same browser could connect and
send ``approve``. A cross-site ``POST`` with a JSON content type is stopped by the
browser's preflight, and the endpoint refuses any other content type.

For the same reason, once a Mind is attached a conversation is refused from a page on
another origin. Without a Mind that was harmless; with one, a turn can consult a model,
write to the journal the next training run reads, and run tools a person approved.

**Who may use the page** (``docs/security-review.md`` M10). Every request must come from
the home network (``world/home_network.py``, the socket's own address) and name this machine
by a home-network name (``trusted_host``: not an internet name made to resolve here, DNS
rebinding). The two pages (``/``, ``/mind``) are static HTML with no data: they ask for the
owner's *page token* and keep it in the tab (``sessionStorage``); framed by the owner's console
(``brain/console``, the same host's ``HBP_CONSOLE_PORT``, the only page that may frame them:
``frame_policy``), they take the token from it by ``postMessage``, from its origin alone. Every other route needs
``Authorization: Bearer <page token>`` — the owner's, ``research/.page-token`` beside the
research token, made owner-only at the first start (``page_token_file``); never in a URL.
The research API (``/api/research/...``) keeps its own token (``brain/research/service.py``):
a researcher's token does not open the owner's page, nor the page token the research API.
Anything that changes state (every ``POST``) must be ``application/json`` (a cross-site page
cannot send that without a preflight) from this page's own origin (``Origin``), at most
``MAX_BODY`` bytes. The socket (``/live``) checks ``Origin`` before it is accepted and wants
the page token in its first message (``{"type": "auth", "token": ...}``; browsers cannot set
headers on a WebSocket; a program may send ``Authorization`` instead); its frames are bounded
(``MAX_FRAME`` bytes, camera frames ``MAX_PIXELS``, sound 8-48 kHz). ``/api/pipeline`` reads
the one pipeline state file it was given, never a path from the request.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import os
import secrets
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

from world.home_network import home_peer, same_origin, trusted_host, uvicorn_proxy_options

# Imported at module scope, not inside create_app: this file uses postponed annotation
# evaluation, and FastAPI resolves route signatures through the *module* namespace. A
# function-local `WebSocket` would leave it unable to see the type and it would treat
# the socket as a missing query parameter.
_STATIC = Path(__file__).with_name("static")
#: The owner's page token's file name, in the record's folder beside the research token.
PAGE_TOKEN_NAME = ".page-token"
#: The pipeline's state file, the one file ``/api/pipeline`` reads.
PIPELINE_STATE = Path("checkpoints/pipeline.state.json")
#: The largest request body (JSON) and socket message the page takes.
MAX_BODY = 1 << 20
MAX_FRAME = 8 << 20
#: The largest camera frame (pixels) and sound chunk (seconds) the socket takes.
MAX_PIXELS = 1920 * 1080
MAX_SOUND_SECONDS = 10.0
#: Pages that hold no data (only the form that asks for the token).
OPEN_PAGES = ("/", "/mind")
_HEADERS = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer", "X-Frame-Options": "DENY"}
#: The owner's console (``brain/console``): its port on this machine's door. Its page may frame
#: the two pages (Talk, Mind) and hand them the page token; nothing else may frame them.
CONSOLE_PORT_ENV = "HBP_CONSOLE_PORT"
CONSOLE_PORT = 8070


def frame_policy(host: Optional[str], scheme: str = "http") -> str:
    """The two pages' ``frame-ancestors``: this page itself, and the owner's console on the same
    host (``HBP_CONSOLE_PORT``, default ``CONSOLE_PORT``), whose page frames them as Talk and
    Mind, by the scheme this page came by (``scheme``: https behind the door's TLS, where the console
    is served over TLS too). The host is the request's own (already a home-network name: ``trusted_host``)."""
    from world.home_network import host_name

    port = os.environ.get(CONSOLE_PORT_ENV, "").strip() or str(CONSOLE_PORT)
    name = host_name(host)
    if not name or not port.isdigit():
        return "frame-ancestors 'self'"
    name = f"[{name}]" if ":" in name else name
    return f"frame-ancestors 'self' {'https' if scheme == 'https' else 'http'}://{name}:{port}"


def page_token(root: Optional[Path] = None) -> str:
    """The owner's page token: ``<root>/.page-token`` (``research/.page-token``), made
    owner-only at the first start (``world.hosting.owner_token``)."""
    from world.hosting import owner_token

    from ..research.record import DEFAULT_ROOT

    return owner_token(Path(root or DEFAULT_ROOT) / PAGE_TOKEN_NAME)


def bearer(app) -> Dict[str, str]:
    """The header a program on this machine uses with the page (``app.state.page_token``)."""
    return {"Authorization": f"Bearer {app.state.page_token}"}


def _token_matches(given: str, token: str) -> bool:
    return bool(token) and secrets.compare_digest(given.encode("utf-8"), token.encode("utf-8"))


def _bearer_of(headers) -> str:
    scheme, _, given = headers.get("authorization", "").partition(" ")
    return given.strip() if scheme.lower() == "bearer" else ""


def _client_refusal(client: Optional[str], headers) -> Optional[str]:
    """Why a request or socket is refused before its token is looked at: a client off the
    home network, an internet name in ``Host``, or a browser page from another origin.
    Starlette's in-process test client calls itself ``testclient``."""
    if client != "testclient" and not home_peer(client):
        return "the life's page answers the home network only"
    if not trusted_host(headers.get("host")):
        return "the life's page answers home-network names only (an address, a local name, or one in HBP_HOME_NAMES)"
    if not same_origin(headers.get("origin"), headers.get("host")):
        return "the life's page takes requests from its own page only"
    return None


def _json_safe(obj: Any) -> Any:
    """Coerce numpy scalars/arrays into something JSON can carry."""
    item = getattr(obj, "item", None)
    if callable(item):
        try:
            return obj.item()
        except (ValueError, TypeError):
            pass
    tolist = getattr(obj, "tolist", None)
    if callable(tolist):
        return obj.tolist()
    return str(obj)


class Broadcast:
    """Latest-frame-wins fan-out to every connected browser, plus a control channel.

    Over a run measured in weeks the browser needs to be able to *do* things, not only
    watch: pause to free the GPU, force a checkpoint before touching anything, or stop
    cleanly rather than killing a process mid-write. Commands are picked up by the
    training loop between steps, so they never interrupt a backward pass.
    """

    def __init__(self) -> None:
        self.frame: Dict[str, Any] = {}
        self.version = 0
        self._waiters: List[asyncio.Future] = []
        # The trainer publishes from its own thread while the browsers wait on the server's
        # event loop (``brain/cli.py``: ``start_dashboard``), so the frame, its version and
        # the waiters change together under this lock.
        self._lock = threading.Lock()
        self.paused = False
        self._pending: List[str] = []

    def command(self, action: str) -> Dict[str, Any]:
        """Queue a control action for the training loop to collect."""
        if action == "pause":
            self.paused = True
        elif action == "resume":
            self.paused = False
        elif action in {"save", "stop"}:
            self._pending.append(action)
        else:
            return {"error": f"unknown action {action!r}"}
        return {"ok": True, "action": action, "paused": self.paused}

    def take_commands(self) -> List[str]:
        """Drain queued one-shot commands. Called by the trainer between steps."""
        pending, self._pending = self._pending, []
        return pending

    def publish(self, frame: Dict[str, Any]) -> None:
        """Make ``frame`` the latest and wake every browser waiting for a new one. Safe to
        call from any thread."""
        with self._lock:
            self.frame = frame
            self.version += 1
            waiters, self._waiters = self._waiters, []
        for waiter in waiters:
            # A future belongs to the loop that made it, and setting it from another thread
            # does not wake that loop: the browser would see the frame only when its wait
            # timed out. So it is woken through its own loop.
            try:
                waiter.get_loop().call_soon_threadsafe(_wake, waiter)
            except RuntimeError:          # the server's loop has closed: nobody is waiting
                pass

    async def wait(self, seen: int, timeout: float = 20.0) -> tuple:
        """``(version, frame)`` as soon as there is a frame newer than version ``seen``, or after
        ``timeout`` seconds whether or not there is (so the event stream can send a keep-alive)."""
        with self._lock:
            if self.version != seen:
                return self.version, self.frame
            waiter = asyncio.get_running_loop().create_future()
            self._waiters.append(waiter)
        try:
            await asyncio.wait_for(waiter, timeout)
        except asyncio.TimeoutError:
            pass
        finally:
            # A wait that timed out (or was cancelled) is not left behind for a frame that
            # may never come: a conversation's page publishes none.
            with self._lock:
                if waiter in self._waiters:
                    self._waiters.remove(waiter)
        with self._lock:
            return self.version, self.frame


def _wake(waiter: asyncio.Future) -> None:
    """Resolve a browser's wait, on its own event loop, unless it already ended."""
    if not waiter.done():
        waiter.set_result(None)


def create_app(
    session=None,
    dashboard: Optional[Broadcast] = None,
    mode: str = "live",
    mind=None,
    checkpoint: Optional[Path] = None,
    learn_every: int = 4,
    devices_status: Optional[Path] = None,
    research=None,
    page_token: Optional[str] = None,
    pipeline_state: Optional[Path] = None,
):
    """Build the FastAPI app. ``session`` is an InteractionSession in live mode.

    ``page_token``: what every route but the two static pages and the research API wants
    (``Authorization: Bearer``); a random one, in ``app.state.page_token``, if not given
    (``page_token()`` reads the owner's file). ``pipeline_state``: the one file
    ``/api/pipeline`` reads (default ``checkpoints/pipeline.state.json``).

    ``mind`` is a ``brain.agency.Mind`` built on that session (``build_mind``); with it,
    turns are the self's to decide and the policy is trained every ``learn_every``
    turns, as in ``talk.py``. ``checkpoint`` is where its self-model is kept, so a
    browser closing saves it as well as the conversation.

    ``research``: the life's ``brain.research.capture.Capture``; with it the research
    API (``/api/research/...``, token and home network only) is served here, and while a
    research session that asked not to be learned from is open, the policy is not
    trained on the turns taken here (``docs/research/capture.md``).
    """
    if mind is not None:
        if session is None:
            session = mind.session
        elif mind.session is not session:
            raise ValueError("the mind must be built on the session it is served with")
    app = FastAPI(title="Human Brain Project")
    app.state.page_token = page_token or secrets.token_hex(24)
    pipeline_file = Path(pipeline_state) if pipeline_state is not None else PIPELINE_STATE

    @app.middleware("http")
    async def guard(request: Request, call_next):
        """The home network, a home-network name, this page's own origin; the page token
        for everything but the two static pages and the research API (its own token); JSON
        of a bounded size for anything that changes state."""
        why = _client_refusal(request.client.host if request.client else None, request.headers)
        if why is not None:
            return JSONResponse({"error": why}, status_code=403, headers=_HEADERS)
        path = request.url.path
        research_api = path == "/api/research" or path.startswith("/api/research/")
        if request.method not in ("GET", "HEAD"):
            size = request.headers.get("content-length")
            if size is None or not size.isdigit():
                return JSONResponse({"error": "send a body with a length"}, status_code=411, headers=_HEADERS)
            if int(size) > MAX_BODY:
                return JSONResponse({"error": "the body is too large"}, status_code=413, headers=_HEADERS)
            kind = request.headers.get("content-type", "").split(";")[0].strip().lower()
            if kind != "application/json":
                return JSONResponse({"error": "send application/json"}, status_code=415, headers=_HEADERS)
        open_page = request.method in ("GET", "HEAD") and path in OPEN_PAGES
        if not open_page and not research_api and not _token_matches(_bearer_of(request.headers),
                                                                     app.state.page_token):
            return JSONResponse({"error": "the owner's page token is needed (Authorization: Bearer ...)"},
                                status_code=401, headers={**_HEADERS, "WWW-Authenticate": "Bearer"})
        response = await call_next(request)
        if open_page:
            # Framed by the owner's console only (Talk, Mind): its policy, never X-Frame-Options' DENY.
            response.headers["Content-Security-Policy"] = frame_policy(
                request.headers.get("host"), (request.headers.get("x-forwarded-proto") or "").strip().lower())
        for key, value in _HEADERS.items():
            if not (open_page and key == "X-Frame-Options"):
                response.headers.setdefault(key, value)
        return response

    app.state.session = session
    app.state.dashboard = dashboard or Broadcast()
    app.state.mode = mode
    app.state.mind = mind
    app.state.turns = 0
    # The picture at /mind. Its forward hooks only read activations the brain computes
    # anyway, so watching costs nothing the being would notice.
    from .mindview import MindView

    if devices_status is None:
        default = Path.home() / ".brain" / "status.json"
        devices_status = default if default.exists() else None
    app.state.view = MindView(session=session, mind=mind, devices_status=devices_status) \
        if session is not None else None

    # Every handler that touches the session or the mind is `async def` on purpose:
    # they run one at a time on the event loop. A plain `def` would be sent to a thread
    # pool, and two turns could then interleave inside one hippocampal trace.
    def take_turn(text: str, source: str = "typed", confidence: Optional[float] = None,
                  **how: Any) -> Dict[str, Any]:
        """One turn, decided by the self when there is one. ``source``: how its words came,
        ``typed`` on the page or ``speech`` its microphone heard (``confidence``: how sure the
        ear was; ``how``: which ear); the life's record says so (``capture.reaching``)."""
        from ..research.capture import reaching

        with reaching(source, confidence, **how):
            return _turn(text)

    def _turn(text: str) -> Dict[str, Any]:
        if mind is None:
            result = session.respond(text)
            return {
                "type": "reply",
                "heard": result["heard"],
                "reply": result["reply"],
                "affect": result["affect"],
            }
        try:
            result = mind.turn(text)
        except Exception as error:                  # a turn failing must not end the talk
            return {"type": "reply", "heard": text,
                    "reply": f"[that turn failed: {type(error).__name__}: {error}]",
                    "affect": [0.0, 0.0, 0.0], "error": f"{type(error).__name__}: {error}"}
        state = mind.state()
        payload = {
            "type": "reply",
            "heard": text,
            "reply": result["reply"],
            "affect": [
                state.valence if state else 0.0,
                state.arousal if state else 0.0,
                state.control if state else 0.0,
            ],
            "deliberation": result["deliberation"],
            "confidence": result["confidence"],
            "goal": result["goal"],
            "how": result["how"],
            "learned": result["learned"],
            "pending_tools": sorted(mind.toolbox.pending),
        }
        app.state.turns += 1
        if app.state.turns % max(learn_every, 1) == 0 and (research is None or research.learning()):
            payload["policy_update"] = mind.improve()
        return payload

    def save() -> None:
        session.save()
        if mind is not None and checkpoint is not None:
            from ..agency.build import save_mind

            save_mind(mind, checkpoint)

    if research is not None:                     # the research API (docs/research/contract.md)
        from ..research.service import mount

        mount(app, research)

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        page = _STATIC / ("dashboard.html" if mode == "training" else "index.html")
        return page.read_text(encoding="utf-8")

    @app.get("/mind", response_class=HTMLResponse)
    async def mind_page() -> str:
        """A live picture of the brain, the self, its choices and its helpers."""
        return (_STATIC / "mind.html").read_text(encoding="utf-8")

    @app.get("/api/mind")
    async def mind_snapshot() -> JSONResponse:
        if app.state.view is None:
            return JSONResponse({"error": "no live session to show"}, status_code=404)
        return JSONResponse(app.state.view.snapshot())

    @app.get("/api/state")
    async def state() -> JSONResponse:
        if session is None:
            return JSONResponse({"mode": mode, "frame": app.state.dashboard.frame})
        return JSONResponse({"mode": mode, **session.summary()})

    @app.post("/api/settings")
    async def settings(payload: Dict[str, Any]) -> JSONResponse:
        if session is None:
            return JSONResponse({"error": "no live session"}, status_code=400)
        return JSONResponse(session.configure(**payload))

    @app.get("/api/memory")
    async def memory(query: str = "", top_k: int = 8) -> JSONResponse:
        """Read what it remembers, in the words it stored."""
        if session is None:
            return JSONResponse({"episodes": []})
        return JSONResponse(
            {
                "episodes": session.recall(query, top_k),
                "transcript": [
                    {"speaker": t.speaker, "text": t.text, "age_years": t.age_years}
                    for t in session.state.recent_dialogue(20)
                ],
            }
        )

    @app.post("/api/control")
    async def control(payload: Dict[str, Any]) -> JSONResponse:
        """Pause, resume, checkpoint, or stop a long run from the browser."""
        return JSONResponse(app.state.dashboard.command(str(payload.get("action", ""))))

    @app.get("/api/pipeline")
    async def pipeline() -> JSONResponse:
        """Which stage the unattended pipeline is on, and what it has finished: the one
        state file it was given (never a path from the request)."""
        state = pipeline_file
        if not state.exists():
            return JSONResponse({"running": False})
        try:
            return JSONResponse({"running": True, **json.loads(state.read_text())})
        except (ValueError, OSError) as error:
            return JSONResponse({"running": False, "error": str(error)})

    @app.get("/api/recognize")
    async def recognize(top_k: int = 3) -> JSONResponse:
        """Whether the being recognizes what the camera is currently showing."""
        if session is None:
            return JSONResponse({"familiarity": 0.0, "seen_before": False, "episodes": []})
        return JSONResponse(session.recognize(top_k))

    @app.post("/api/name")
    async def name(payload: Dict[str, Any]) -> JSONResponse:
        """Tell it who it is looking at."""
        if session is None:
            return JSONResponse({"named": False}, status_code=400)
        return JSONResponse(
            session.learn_name(str(payload.get("name", "")), payload.get("slot"))
        )

    @app.post("/api/say")
    async def say(payload: Dict[str, Any], request: Request) -> JSONResponse:
        """Take a turn over HTTP — the same reply the websocket sends."""
        if session is None:
            return JSONResponse({"error": "no live session"}, status_code=400)
        if mind is not None and not _same_origin(request.headers):
            return JSONResponse({"error": "conversation is taken only from this page"},
                                status_code=403)
        return JSONResponse(take_turn(str(payload.get("text", "")), source="typed"))

    @app.get("/api/tools")
    async def tools() -> JSONResponse:
        """What it can do, and what it wrote that is waiting — source included."""
        if mind is None:
            return JSONResponse({"error": "no mind attached"}, status_code=404)
        return JSONResponse({
            "tools": [mind.toolbox.tools[name].signature() for name in sorted(mind.toolbox.tools)],
            "pending": [
                {"name": tool.name, "description": tool.description,
                 "parameters": tool.parameters, "source": tool.source}
                for tool in sorted(mind.toolbox.pending.values(), key=lambda t: t.name)
            ],
        })

    @app.post("/api/tools/approve")
    async def approve(request: Request) -> JSONResponse:
        """A person lets a tool it wrote run. Nothing else calls this."""
        refused = await _refuse_unless_json(request, mind)
        if refused is not None:
            return refused
        body = await request.json()
        name = str(body.get("name", ""))
        # Only a literal JSON true grants network — not "false", not 1, not "yes".
        network = body.get("network") is True
        try:
            mind.toolbox.approve(name, needs_network=network)
        except (KeyError, ValueError) as error:
            return JSONResponse({"approved": False, "name": name, "error": str(error)},
                                status_code=400)
        mind.toolbox.save_authored()
        return JSONResponse({"approved": True, "name": name, "network": network})

    @app.post("/api/tools/reject")
    async def reject(request: Request) -> JSONResponse:
        """A person discards a tool it wrote."""
        refused = await _refuse_unless_json(request, mind)
        if refused is not None:
            return refused
        name = str((await request.json()).get("name", ""))
        if name not in mind.toolbox.pending:
            return JSONResponse({"rejected": False, "name": name,
                                 "error": f"no pending tool named {name!r}"}, status_code=400)
        mind.toolbox.reject(name)
        return JSONResponse({"rejected": True, "name": name})

    @app.get("/events")
    async def events() -> StreamingResponse:
        """Server-sent stream of training/brain frames."""

        async def generate():
            seen = -1
            while True:
                seen, frame = await app.state.dashboard.wait(seen)
                yield f"data: {json.dumps(frame, default=_json_safe)}\n\n"

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.websocket("/live")
    async def live(socket: WebSocket) -> None:
        """Camera frames and microphone audio up; text and activity down. The page token
        first: in the first message (a browser), or in ``Authorization`` (a program)."""
        if _client_refusal(socket.client.host if socket.client else None, socket.headers) is not None:
            await socket.close(code=1008)                # policy violation, before accepting
            return
        await socket.accept()
        if not _token_matches(_bearer_of(socket.headers), app.state.page_token):
            try:
                first = await asyncio.wait_for(socket.receive_text(), timeout=10.0)
                hello = json.loads(first) if len(first) <= 4096 else {}
            except (asyncio.TimeoutError, ValueError, WebSocketDisconnect):
                hello = {}
            if not (isinstance(hello, dict) and hello.get("type") == "auth"
                    and _token_matches(str(hello.get("token") or ""), app.state.page_token)):
                try:
                    await socket.send_json({"type": "error", "error": "the owner's page token is needed first"})
                    await socket.close(code=1008)
                except Exception:
                    pass
                return
            await socket.send_json({"type": "auth", "ok": True})
        if session is None:
            await socket.send_json({"error": "no live session"})
            await socket.close()
            return

        try:
            while True:
                raw = await socket.receive_text()
                if len(raw) > MAX_FRAME:
                    await socket.close(code=1009)        # too big
                    save()
                    return
                try:
                    message = json.loads(raw)
                except ValueError:
                    await socket.send_json({"type": "error", "error": "not JSON"})
                    continue
                if not isinstance(message, dict):
                    continue
                kind = message.get("type")

                if kind == "frame":
                    try:
                        frame = _decode_frame(message)
                    except (KeyError, TypeError, ValueError, binascii.Error) as error:
                        await socket.send_json({"type": "error", "error": f"bad frame: {error}"})
                        continue
                    session.see(frame)
                elif kind == "audio":
                    try:
                        chunk, rate = _decode_sound(message)
                    except (KeyError, TypeError, ValueError, binascii.Error) as error:
                        await socket.send_json({"type": "error", "error": f"bad sound: {error}"})
                        continue
                    session.listen(chunk, rate)
                elif kind == "say":
                    await socket.send_json(take_turn(str(message.get("text", "")), source="typed"))
                elif kind == "listen":
                    # The *user* has finished talking; transcribe what came in. This is
                    # the ear, not a mouth — nothing about it produces sound. The turn is
                    # speech, with how sure the ear was and which ear it was.
                    heard = session.transcribe()
                    if heard.get("text", "").strip():
                        await socket.send_json({"type": "heard", **heard})
                        ear = {"ear": str(heard["backend"])} if heard.get("backend") else {}
                        await socket.send_json(take_turn(heard["text"], source="speech",
                                                         confidence=heard.get("confidence"), **ear))
                    else:
                        await socket.send_json({"type": "heard", "text": "", **heard})
                elif kind == "settings":
                    await socket.send_json(
                        {"type": "settings", "settings": session.configure(**message.get("value", {}))}
                    )
                elif kind == "status":
                    await socket.send_json({"type": "status", **session.summary()})
        except WebSocketDisconnect:
            save()

    return app


def _same_origin(headers) -> bool:
    """Whether a browser request came from a page this server served.

    Browsers always send ``Origin`` on websocket handshakes and cross-site ``POST``s; a
    request without one did not come from another site's page.
    """
    origin = headers.get("origin")
    return not origin or origin.split("://", 1)[-1] == headers.get("host", "")


async def _refuse_unless_json(request: Request, mind) -> Optional[JSONResponse]:
    """Why a tool decision is not accepted, or None if it may go ahead.

    The content type is checked here rather than left to FastAPI, which parses a body
    with *no* content type as JSON — and a cross-site request can be sent without one.
    """
    if mind is None:
        return JSONResponse({"error": "no mind attached"}, status_code=404)
    kind = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if kind != "application/json":
        return JSONResponse({"error": "send the decision as application/json"},
                            status_code=415)
    if not _same_origin(request.headers):
        return JSONResponse({"error": "tool decisions are taken only from this page"},
                            status_code=403)
    try:
        body = await request.json()
    except ValueError:
        return JSONResponse({"error": "the body is not JSON"}, status_code=400)
    if not isinstance(body, dict):
        return JSONResponse({"error": 'send {"name": "<tool>"}'}, status_code=400)
    return None


def _decode_frame(message: Dict[str, Any]) -> np.ndarray:
    """Decode a browser camera frame (raw RGBA bytes) to ``[H, W, 3]``. The size is
    checked before anything is decoded: at most ``MAX_PIXELS``, and the data must be exactly
    that many RGBA pixels."""
    width, height = int(message["width"]), int(message["height"])
    if width <= 0 or height <= 0 or width * height > MAX_PIXELS:
        raise ValueError(f"{width}x{height} is not a camera frame this page takes")
    data = str(message["data"])
    if len(data) > (width * height * 4 + 2) // 3 * 4 + 4:
        raise ValueError("more data than the frame's size")
    raw = np.frombuffer(base64.b64decode(data, validate=True), dtype=np.uint8)
    if raw.size != width * height * 4:
        raise ValueError("the data is not the frame's size")
    return raw.reshape(height, width, 4)[..., :3]


def _decode_sound(message: Dict[str, Any]):
    """A microphone chunk (float32 samples) and its rate: 8-48 kHz, at most
    ``MAX_SOUND_SECONDS`` long, checked before it is decoded."""
    rate = int(message.get("sample_rate", 16_000))
    if not 8_000 <= rate <= 48_000:
        raise ValueError(f"a sample rate of {rate} Hz (8 to 48 kHz only)")
    data = str(message["data"])
    if len(data) > int(rate * MAX_SOUND_SECONDS) * 4 * 4 // 3 + 4:
        raise ValueError("a chunk longer than this page takes")
    chunk = np.frombuffer(base64.b64decode(data, validate=True), dtype=np.float32)
    return chunk, rate


def serve(app, host: str = "127.0.0.1", port: int = 8080) -> None:
    """Serve ``app`` with uvicorn on ``host``:``port`` until the process is stopped."""
    import uvicorn

    print(f"Interface: http://{host}:{port}  (it asks for the owner's page token)")
    # A client's own address: from the door's X-Forwarded-For in containers (HBP_TRUSTED_PROXY),
    # else the socket's, never a header anyone else sends (world/home_network.py).
    uvicorn.run(app, host=host, port=port, log_level="warning", ws_max_size=MAX_FRAME, **uvicorn_proxy_options())
