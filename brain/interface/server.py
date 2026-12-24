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
"""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

# Imported at module scope, not inside create_app: this file uses postponed annotation
# evaluation, and FastAPI resolves route signatures through the *module* namespace. A
# function-local `WebSocket` would leave it unable to see the type and it would treat
# the socket as a missing query parameter.
_STATIC = Path(__file__).with_name("static")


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
        self.frame = frame
        self.version += 1
        for waiter in self._waiters:
            if not waiter.done():
                waiter.set_result(None)
        self._waiters.clear()

    async def wait(self, seen: int, timeout: float = 20.0) -> tuple:
        if self.version != seen:
            return self.version, self.frame
        loop = asyncio.get_running_loop()
        waiter = loop.create_future()
        self._waiters.append(waiter)
        try:
            await asyncio.wait_for(waiter, timeout)
        except asyncio.TimeoutError:
            pass
        return self.version, self.frame


def create_app(
    session=None,
    dashboard: Optional[Broadcast] = None,
    mode: str = "live",
    mind=None,
    checkpoint: Optional[Path] = None,
    learn_every: int = 4,
    devices_status: Optional[Path] = None,
    research=None,
):
    """Build the FastAPI app. ``session`` is an InteractionSession in live mode.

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
    def take_turn(text: str) -> Dict[str, Any]:
        """One turn, decided by the self when there is one."""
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
    async def pipeline(path: str = "checkpoints/pipeline.state.json") -> JSONResponse:
        """Which stage the unattended pipeline is on, and what it has finished."""
        state = Path(path)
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
        return JSONResponse(take_turn(str(payload.get("text", ""))))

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
        """Camera frames and microphone audio up; text and activity down."""
        if mind is not None and not _same_origin(socket.headers):
            await socket.close(code=1008)                # policy violation
            return
        await socket.accept()
        if session is None:
            await socket.send_json({"error": "no live session"})
            await socket.close()
            return

        try:
            while True:
                message = await socket.receive_json()
                kind = message.get("type")

                if kind == "frame":
                    session.see(_decode_frame(message))
                elif kind == "audio":
                    chunk = np.frombuffer(
                        base64.b64decode(message["data"]), dtype=np.float32
                    )
                    session.listen(chunk, int(message.get("sample_rate", 16_000)))
                elif kind == "say":
                    await socket.send_json(take_turn(str(message.get("text", ""))))
                elif kind == "listen":
                    # The *user* has finished talking; transcribe what came in. This is
                    # the ear, not a mouth — nothing about it produces sound.
                    heard = session.transcribe()
                    if heard.get("text", "").strip():
                        await socket.send_json({"type": "heard", **heard})
                        await socket.send_json(take_turn(heard["text"]))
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
    """Decode a browser camera frame (raw RGBA bytes) to ``[H, W, 3]``."""
    width, height = int(message["width"]), int(message["height"])
    raw = np.frombuffer(base64.b64decode(message["data"]), dtype=np.uint8)
    return raw.reshape(height, width, 4)[..., :3]


def serve(app, host: str = "127.0.0.1", port: int = 8080) -> None:
    import uvicorn

    print(f"Interface: http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="warning")
