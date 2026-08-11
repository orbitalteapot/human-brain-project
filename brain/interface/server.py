"""The web interface: one app, two modes.

``live`` is the conversation — camera and microphone up, text down. Nothing audible
comes back: the being has no voice, so its side of the exchange is always written.
``training`` is the dashboard — losses, the collapse monitor, reconstructions, and
playable audio of what it *heard* and what its auditory cortex rebuilt, so you can watch
and hear the being develop rather than reading numbers off a terminal.

The publish path always holds only the most recent frame. A browser that cannot keep up
gets stale frames dropped rather than backing up the training loop behind it — the one
property of the original visualization server worth carrying over verbatim.
"""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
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


def create_app(session=None, dashboard: Optional[Broadcast] = None, mode: str = "live"):
    """Build the FastAPI app. ``session`` is an InteractionSession in live mode."""
    app = FastAPI(title="Human Brain Project")
    app.state.session = session
    app.state.dashboard = dashboard or Broadcast()
    app.state.mode = mode

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        page = _STATIC / ("dashboard.html" if mode == "training" else "index.html")
        return page.read_text(encoding="utf-8")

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
                    await _reply(socket, session, str(message.get("text", "")))
                elif kind == "listen":
                    # The *user* has finished talking; transcribe what came in. This is
                    # the ear, not a mouth — nothing about it produces sound.
                    heard = session.transcribe()
                    if heard.get("text", "").strip():
                        await socket.send_json({"type": "heard", **heard})
                        await _reply(socket, session, heard["text"])
                    else:
                        await socket.send_json({"type": "heard", "text": "", **heard})
                elif kind == "settings":
                    await socket.send_json(
                        {"type": "settings", "settings": session.configure(**message.get("value", {}))}
                    )
                elif kind == "status":
                    await socket.send_json({"type": "status", **session.summary()})
        except WebSocketDisconnect:
            session.save()

    return app


async def _reply(socket, session, text: str) -> None:
    result = session.respond(text)
    payload = {
        "type": "reply",
        "heard": result["heard"],
        "reply": result["reply"],
        "affect": result["affect"],
        "turn_logit": result["turn_logit"],
    }
    await socket.send_json(payload)


def _decode_frame(message: Dict[str, Any]) -> np.ndarray:
    """Decode a browser camera frame (raw RGBA bytes) to ``[H, W, 3]``."""
    width, height = int(message["width"]), int(message["height"])
    raw = np.frombuffer(base64.b64decode(message["data"]), dtype=np.uint8)
    return raw.reshape(height, width, 4)[..., :3]


def serve(app, host: str = "127.0.0.1", port: int = 8080) -> None:
    import uvicorn

    print(f"Interface: http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="warning")
