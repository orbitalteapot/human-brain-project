"""The world over a socket, and the owner's page.

    python -m world.server --port 8800                 # real clock, real time
    python -m world.server --clock sim --pace lockstep  # as fast as the beings act
    python -m world.server --clock sim --date 2026-12-24 --start 16:00   # Christmas Eve in Norway

One WebSocket endpoint, ``/ws``, for beings and visitors alike. JSON text frames, plus
one binary frame with the view after an observation that has one.

A being (``world.client.RemoteWorld``)::

    -> {"type": "join", "name": "Ada", "kind": "being", "view": 224}
    <- {"type": "observation", "observation": {...}, "view": true}   then the view's bytes
    -> {"type": "act", "action": {...}}
    <- {"type": "observation", ...}        after the tick that applied the action
    -> {"type": "leave"}

A client may name its run (``"run"``: an id of its own) in its join and number its acts
(``"seq"``; ``world.realistic_client`` does): every observation on that connection then
says the number of the last act of that run applied for the being, ``"acted"`` (0 for
none), beside ``"run"``, so a client that lost its connection on the way back can tell,
once joined again, whether its act was applied. An act of the run whose number is not past
``acted`` is not applied again: it is answered with the observation as it is.

API 3 (a robot's senses): a being that joins with ``"depth": true`` is given a depth
image aligned with its view, one binary frame right after the view (the observation says
``"depth": true``); ``"sensors"`` names its body's sensors (``world/sensors.py``).

API 2 (activities): a being that joins with ``"media": <size>`` is given the film frames
of a screen it watches at that size; each follows the observation (after the view) as
one binary frame per ``Media`` with a ``frame_size``, in order, and the message says
how many (``"frames": n``). Without ``media`` no frame bytes are sent.

``pace="realtime"`` steps the world every ``TICK_SECONDS`` (divided by ``speed``); a
being's action applies to the next tick and its observation comes back after it — a
being that thinks for longer than a tick simply does nothing in the ticks between, and
everything it heard or felt in them arrives with its next observation. ``pace="lockstep"``
steps as soon as every connected being has acted: accelerated life over a socket. A
connected being that has not acted for ``lockstep_patience`` seconds (30; 0: forever)
while the others waited is left out — it does nothing in the ticks, as a slow being does
in real time — until it acts again, so a client that stopped acting but left its
connection open cannot stop the world. A
being whose connection drops without ``leave`` keeps its body in the world (asleep in
bed overnight, say); joining again with the same name takes it back.

A being with no name yet joins with ``"unnamed": true`` (its ``name`` is then only a
handle no one in the house calls it by) and, once its owner gives it a name, sends
``{"type": "rename", "name": "Nova"}`` (<- ``{"type": "renamed", "name": "Nova"}``): it
is called that from then on, and joins again as that.

A visitor (the owner's page)::

    -> {"type": "join", "name": "Owner", "kind": "visitor"}
    <- {"type": "joined", "id": "p5", "map": {...}}
    -> {"type": "input", "forward": 1, "strafe": 0, "turn": 0}   held until changed
    -> {"type": "say", "text": "hello"}    /   {"type": "verb", "verb": "wave"}
    <- {"type": "tick", "state": {...}, "heard": [...], "events": [...]}   every tick
    -> {"type": "screen", "op": "play", "item": "film-..."}   the remote: play [item] | pause |
       resume | toggle | seek (seconds) | skip (seconds) | stop | next | volume
    -> {"type": "radio", "op": ...}      the same for the radio
    -> {"type": "catalogue"}           <- {"type": "catalogue", "items": [...]}

People hosted by a person-runner (``python -m world.people_host``; ``world/hosting.py``)::

    -> {"type": "host", "name": "Marit", "token": T}    the owner's admin token (--admin-token, or the
                                                       one written to --admin-token-file at start)
    <- {"type": "hosted", ...}   then {"type": "perception", ...} every few ticks
    -> {"type": "goal", "goal": {...}, "say": "..."} | {"type": "say", "text", "reply_to"} | {"type": "release"}

A host is never waited for: lockstep counts beings only.

Admin messages (the realistic world's, ``docs/realistic-world.md``; any connection, each
with the admin token in ``"token"`` and an ``"id"`` the reply echoes; only ``hello`` is
open, and ``snapshots`` (op begin, end, status) takes the being token too:
``join_tokens.BEING_MAY``)::

    -> {"type": "scenario", "id": 1, "token": T, "name": "false_belief", "options": {...}}
    <- {"type": "scenario", "id": 1, "result": {...}}    the scenario staged; it plays live
    -> {"type": "scenario_result", "id": 2, "token": T}
    <- {"type": "scenario_result", "id": 2, "result": {...}, "done": bool, "so_far": {...}}

and ``hello``, ``ask``, ``advance``, ``snapshot``, ``set_time``, ``log``, ``say_as``,
``mark``, ``cover_mirror``, ``place``, ``needs``, ``control``, ``catalogue`` and
``household``, as there. A scenario plays live (``world/live_scenarios.py``): staged in
this house, its beats played tick by tick around whatever being is connected, which acts
for itself. ``world.realistic_client.RealisticWorld`` speaks all of them.

The owner's library (``--library DIR``) is served under ``/library`` (``world/library.py``:
the catalogue, the files for the page's player, frames, pages), to the home network only.

**Sharing a screen to the television** (``world/screen_share.py``; how YouTube is watched
together, ``docs/films.md``): ``/share`` is the page that does it, from a browser on the home
network (``getDisplayMedia`` wants a secure context: open it through the door's HTTPS, or on
this machine as ``http://localhost:8800/share``). Any connection, with the owner's admin token
or a listed visitor's own join token, never a guest's::

    -> {"type": "share", "op": "start", "name": "Owner", "token": T, "rate": 16000}
    <- {"type": "share", "ok": true, "sharing": "Owner", "item": "shared:Owner", "title": ...}
    -> binary b"F" + a JPEG of the screen | b"A" + PCM16 mono at "rate"   (live; nothing kept)
    -> {"type": "share", "op": "stop"}     <- {"type": "share", "ok": true, "ended": {...}}

The share ends when they stop, when the connection closes, or when no picture has come for
``screen_share.IDLE_SECONDS``. Its bytes have a budget of their own (``screen_share.BUDGET``).

**A video call through the house's tablet** (``world/video_call.py``, ``docs/calls.md``):
``/call`` is the page (the browser's camera and microphone; a secure context, as for sharing).
The owner (the admin token) or a listed visitor (their own join token), never a guest::

    -> {"type": "call", "op": "start", "name": "Owner", "token": T, "rate": 16000}
    <- {"type": "call", "ok": true, "calling": "Owner", "item": "call:Owner", "by": "owner"}
    -> binary b"F" + a JPEG of their camera | b"A" + PCM16 mono at "rate"   (live; nothing kept)
    <- binary b"V" + a JPEG of the being's eye view | b"A" + rate (uint32 LE) + PCM16: its voice
    <- {"type": "call", "said": "..."}      -> {"type": "call", "op": "stop"}
    -> {"type": "call", "op": "listen" | "answer" | "decline", "name", "token"}   the being rings:
    <- {"type": "call", "ring": {"by", "since"}} ... {"type": "call", "ring": null, "why": ...}

``GET /api/house`` says this world keeps no house across restarts (``NO_HOUSE_KEPT``: it starts as
designed each time; the Godot world keeps one with ``--house-state``), for the owner's console.

``GET /api/call`` says whether it rings and who is on a call (never a picture or a sound): the
console's notice. ``--rings-per-hour`` (4) bounds its rings; ``--call-visitors`` lets it ring
the listed visitors too. ``--asr URL`` (a speech recogniser on the home network: ``python -m
world.asr_host``) hears a caller's words: their utterances are recognised and said from the tablet
as speech, as the Godot world's ``--asr`` does for its visitors' voices; without it a caller's voice
is sound only. A being hangs up by touching the tablet.

The page sees the whole house from above (it is the owner's view, not the being's).
Speech typed there travels like any speech, so a being near the owner's avatar hears it
as ``Heard(speaker=<owner's name>)``.

**The home network only.** Every request and every socket must come from a home-network
address (``world/home_network.py``) and name this machine by a home-network name (an
address, a local name, or one in ``HBP_HOME_NAMES``: not an internet name made to resolve
here, DNS rebinding), and a browser's socket must come from this server's own page
(``Origin``): browsers apply no same-origin rule to WebSockets, so without this any page
open in a browser on the home network could join as the being, or as a visitor speaking
in anyone's name.

**Who joins as whom** (``world/join_tokens.py``, the same rules as the realistic world's):
the being joins with the being token (``--being-token-file``, default ``world/.being-token``,
made owner-only at the first start; the life keeps a copy) or the admin token; a visitor
whose name is in the visitors file (``--visitors-file``, default ``world/visitors.json``,
written by ``python -m brain.research.participants``) joins only with their own join token
(``"token"`` in the join); anyone else only as "guest N", and only with ``--allow-guests``.
The ``joined`` reply carries the name joined as. At most ``--max-sessions`` sockets at once
(32), each with a message budget; a socket that sends too many refused tokens is closed.

Household modes for experiments (``world/household_control.py``,
``docs/research/household.md``), on any connection, with the admin token::

    -> {"type": "household_mode", "id": 7, "token": T, "mode": "quiet"|"elsewhere"|"away"|"normal",
        "people": [...] or "all", "room": "living room", "immediate": false}
    <- {"type": "household_mode", "id": 7, "ok": true, "event": {...}, "household": {...}}

(no ``mode``: the status only; ``/api/state`` carries it too, as ``household_modes``).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import secrets
import sys
import traceback
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse

from . import screen_share, video_call
from .api import TICK_SECONDS, VERBS, Action, checked_size
from .home_network import home_peer, not_home_ranges, own_ranges, same_origin, trusted_host
from .join_tokens import (MAX_FAILURES, MAX_SESSIONS, TRUSTED_BUDGET, VISITOR_BUDGET, Budget, JoinRules,
                          VISITORS_FILE, clean_name, refusal as join_refusal, refused_for_token, token_refusal)
from .world import World

#: The longest text frame a socket may send (every message here is small JSON).
MAX_MESSAGE = 256 * 1024
#: A visitor's lines waiting to be said (one a tick); a line past them is refused, so a
#: client that types faster than the world ticks cannot grow the server without bound.
VISITOR_SAYS = 16


def _size(message: Dict[str, Any], key: str) -> int:
    """A size a being asks for at its join (``view``, ``media``): a whole number of pixels from
    0 to ``MAX_VIEW``; ValueError for anything else."""
    return checked_size(message.get(key) or 0, key)


def refusal(client: Optional[str], headers) -> Optional[str]:
    """Why a request or a socket is refused, or None: a client off the home network (in
    containers Docker's own networks are not home, but for the world's own clients':
    ``home_peer``), a ``Host`` that is an internet name (DNS rebinding), or a browser page
    from another origin. Starlette's in-process test client calls itself ``testclient``."""
    if client != "testclient" and not home_peer(client):
        return "the world is for the home network only"
    host = headers.get("host")
    if not trusted_host(host):
        return "the world answers home-network names only (an address, a local name, or a name in HBP_HOME_NAMES)"
    if not same_origin(headers.get("origin"), host):
        return "the world takes sockets and requests from its own page only"
    return None


_STATIC = Path(__file__).with_name("static")
#: Seconds lockstep waits for a connected being that does not act while the others have
#: (the Godot world's --lockstep-patience too).
LOCKSTEP_PATIENCE = 30.0
#: The realistic world's admin messages (``docs/realistic-world.md``), spoken here too.
ADMIN = ("hello", "scenario", "scenario_result", "ask", "advance", "snapshot", "set_time", "log",
         "say_as", "mark", "cover_mirror", "place", "needs", "control", "catalogue", "household",
         "snapshots")
#: What ``GET /api/house`` says here: this world keeps no house across restarts (the Godot world's
#: ``--house-state`` does; ``world/realistic/scripts/house_state.gd``).
NO_HOUSE_KEPT = {"state": "off", "why": "the reference world keeps no house across restarts: it starts as designed"}


class Hub:
    """Who is connected, what each wants to do next tick, and the ticking itself."""

    def __init__(self, world: World, pace: str = "realtime", speed: float = 1.0,
                 lockstep_patience: float = LOCKSTEP_PATIENCE):
        if pace not in ("realtime", "lockstep"):
            raise ValueError("pace is 'realtime' or 'lockstep'")
        self.world = world
        self.pace = pace
        self.speed = speed
        self.lockstep_patience = max(float(lockstep_patience), 0.0)
        self.first_act: Optional[float] = None             # when a being first acted for the coming tick
        self.beings: Dict[str, Dict[str, Any]] = {}
        self.visitors: Dict[str, Dict[str, Any]] = {}
        self.hosts: Dict[str, Dict[str, Any]] = {}        # people played by a person-runner
        self.lock = asyncio.Lock()
        self.task: Optional[asyncio.Task] = None
        self.ticks = 0
        self.runner = None                                 # a scenario playing live
        self.acted: Dict[str, tuple] = {}                  # a being's last applied act: (run, seq)
        # Video calls (world/video_call.py): who calls on which socket, who listens for its rings
        # (socket -> (name, is the owner)), and each being's newest view (for the caller, in memory).
        self.callers: Dict[str, WebSocket] = {}
        self.listeners: Dict[WebSocket, tuple] = {}
        self.views: Dict[str, tuple] = {}

    async def observation(self, name: str, socket: WebSocket, applied: Optional[Action] = None) -> None:
        """Send ``name``'s observation down its socket: the JSON message, then the view, the
        depth and the film frames as binary messages, the depth and the frames only when it
        asked for them at its join. ``applied``: the action the observation answers, recorded
        by a scenario playing live. The view of a being on a call is kept (the newest only) for
        the caller (``call_out``)."""
        obs = self.world.observe(name)
        if applied is not None and self.runner is not None:
            self.runner.record(self.world, name, obs, applied)
        calls = getattr(getattr(self.world, "activities", None), "calls", None)
        if obs.view is not None and calls is not None and calls.call is not None and calls.call.being == name:
            self.views[name] = (obs.view, obs.view_size)   # its eyes, for the one it is on a call with
        frames = [m.frame for m in obs.media if m.frame is not None and m.frame_size]
        if not self.beings.get(name, {}).get("media"):
            frames = []
            for m in obs.media:                     # a client that did not ask gets no bytes
                m.frame, m.frame_size = None, 0
        depth = obs.depth if self.beings.get(name, {}).get("depth") else None   # API 3
        message = {"type": "observation", "observation": obs.to_dict(), "view": obs.view is not None,
                   "frames": len(frames)}
        run = self.beings.get(name, {}).get("run")
        if run:                                           # the last act of its run applied
            last = self.acted.get(name)
            message["run"], message["acted"] = run, (last[1] if last is not None and last[0] == run else 0)
        if depth is not None:
            message["depth"] = True
        else:
            message["observation"]["depth_size"] = 0
        await socket.send_text(json.dumps(message))
        if obs.view is not None:
            await socket.send_bytes(obs.view)
        if depth is not None:
            await socket.send_bytes(depth)
        for frame in frames:
            await socket.send_bytes(frame)

    async def tick(self) -> None:
        """One tick of the served world, under the lock: each being's waiting action and each
        visitor's next words, walk and verb are set, the world steps, and then each being that
        acted gets its observation, each hosted person due one its perception, and each
        visitor the world's state and what it heard; the tablet's rings and the call's way back go
        out (``call_out``). A send that fails is passed over. In
        lockstep, a tick another caller has just taken (no action is waiting) is not taken
        again."""
        async with self.lock:
            if self.pace == "lockstep" and self.beings and all(b["action"] is None for b in self.beings.values()):
                return                                  # a lockstep tick that another has just taken
            self.first_act = None
            world = self.world
            for name, being in self.beings.items():
                if being["action"] is not None and name in world.names:
                    world.set_action(name, being["action"])
                    being["applied"] = being["action"]
                    being["action"] = None
                    if being.get("seq") is not None:
                        self.acted[name] = being.pop("seq")
                    being["waiting"] = True
            for name, visitor in self.visitors.items():
                if name not in world.names:
                    continue
                say = visitor["say"].pop(0) if visitor["say"] else None
                verb, target = visitor["verb"] or ("none", None)
                visitor["verb"] = None
                world.set_action(name, Action(forward=visitor["forward"], strafe=visitor["strafe"],
                                              turn=visitor["turn"], say=say, verb=verb, target=target))
            try:
                world.step()
                if self.runner is not None:
                    self.runner.update(world)
            except Exception:                           # noqa: BLE001 — said, and the world goes on
                # A defect in one tick must not stop the clock for everyone (the realtime task
                # would die with it, and lockstep would take the acting being's connection):
                # it is printed in full, and those waiting still get their observations.
                print(f"world: tick {world.tick} failed; the world goes on:\n{traceback.format_exc()}",
                      file=sys.stderr, flush=True)
            self.ticks += 1
            for name, being in list(self.beings.items()):
                if being["waiting"]:
                    being["waiting"] = False
                    try:
                        await self.observation(name, being["socket"], being.get("applied") or Action())
                    except Exception:
                        pass
            for host in list(self.hosts.values()):
                channel = host["channel"]
                if channel.due():
                    try:
                        await host["socket"].send_text(json.dumps(channel.perception()))
                    except Exception:
                        pass
            await self.call_out()
            if self.visitors:
                state = world.snapshot()
                calls = getattr(getattr(world, "activities", None), "calls", None)
                on = calls.call.who if calls is not None and calls.call is not None else None
                for name, visitor in list(self.visitors.items()):
                    if name not in world.names:
                        continue
                    obs = world.observe(name)
                    # Who called: the owner's and the caller's to know (world/video_call.py ``state_for``).
                    told = video_call.state_for(state, bool(visitor.get("owner")) or name == on)
                    message = {"type": "tick", "state": told, "you": world.names[name],
                               "heard": [h.__dict__ for h in obs.heard], "events": obs.events,
                               "media": obs.to_dict()["media"]}
                    try:
                        await visitor["socket"].send_text(json.dumps(message))
                    except Exception:
                        pass

    async def call_out(self) -> None:
        """What a call through the tablet sends this tick (``world/video_call.py``): its rings to
        those who listen and may be rung, the end of a call the world ended to its caller, the
        being's words and voice, and (``EYE_FPS`` at most) a JPEG of the being's eyes, its newest
        view or, without one, one made for the call. Nothing of it is kept."""
        calls = getattr(getattr(self.world, "activities", None), "calls", None)
        if calls is None:
            return
        for what, value in calls.take_notices():
            if what == "ended":
                if calls.call is not None and calls.call.who == value["with"]:
                    continue                           # they called again since: that end is not this call's
                message, targets = {"type": "call", "ok": True, "ended": value}, \
                    [s for w, s in self.callers.items() if w == value["with"]]
                self.callers.pop(str(value["with"]), None)
                self.views.clear()                     # the being's eyes are kept for a call only
            else:
                ring = value.public() if what == "ring" else None
                message = {"type": "call", "ring": ring, **({} if ring else {"why": value})}
                targets = [s for s, (who, owner) in self.listeners.items() if calls.may_ring(who, owner)]
            for socket in targets:
                try:
                    await socket.send_text(json.dumps(message))
                except Exception:
                    pass
        call = calls.call
        socket = self.callers.get(call.who) if call is not None else None
        if socket is None:
            return
        try:
            while call.out:
                what, value = call.out.popleft()
                if what == "said":
                    await socket.send_text(json.dumps({"type": "call", "said": value}))
                else:
                    await socket.send_bytes(video_call.voice_message(*value))
            if calls.eye_due():
                view = self.views.get(call.being)
                if view is None and call.being in self.world.names and self.world.agent(call.being).present:
                    view = (self.world.render(self.world.agent(call.being), video_call.EYE_SIDE // 2),
                            video_call.EYE_SIDE // 2)
                if view is not None:
                    await socket.send_bytes(b"V" + video_call.eye_jpeg(*view))
        except Exception:
            pass

    async def run(self) -> None:
        """The clock, run as a task until the server stops: a tick every ``TICK_SECONDS /
        speed`` seconds of real time, giving up on catching up once it falls more than a
        second behind. In lockstep, while beings are joined, their acts drive the ticks, and
        this only looks every 50 ms for a being that has kept the others waiting too long
        (``maybe_lockstep``). A tick that fails is printed in full and the clock goes on."""
        loop = asyncio.get_running_loop()
        next_at = loop.time()
        while True:
            lockstep = self.pace == "lockstep" and bool(self.beings)
            if lockstep:
                await asyncio.sleep(0.05)              # lockstep ticks are driven by the beings
            else:
                next_at += TICK_SECONDS / self.speed
            try:
                if lockstep:
                    await self.maybe_lockstep(waited=True)  # ... and by the patience with a silent one
                else:
                    await self.tick()
            except Exception:                           # noqa: BLE001 — said; the clock goes on
                print(f"world: a tick failed; the world goes on:\n{traceback.format_exc()}",
                      file=sys.stderr, flush=True)
            if lockstep:
                continue
            await asyncio.sleep(max(0.0, next_at - loop.time()))
            if loop.time() - next_at > 1.0:            # fell far behind: do not try to catch up
                next_at = loop.time()

    async def maybe_lockstep(self, waited: bool = False) -> None:
        """Tick when every being lockstep waits for has acted (an act just came, or, seen by
        the run loop, the one it still waited for has left); with ``waited`` (the run loop),
        when one has not acted for ``lockstep_patience`` seconds while the others waited: it
        is left out until it acts again. A tick another caller has just taken is not taken
        again (``tick``)."""
        if self.pace != "lockstep":
            return
        counted = [(name, b) for name, b in self.beings.items() if not b.get("left_out")]
        silent = [(name, b) for name, b in counted if b["action"] is None]
        if len(silent) == len(counted):
            return                                      # nobody has acted for the coming tick
        if silent:
            now = asyncio.get_running_loop().time()
            if self.first_act is None:
                self.first_act = now
            if not waited or not self.lockstep_patience or now - self.first_act < self.lockstep_patience:
                return
            for name, being in silent:
                being["left_out"] = True
                print(f"lockstep: {name} has not acted in {self.lockstep_patience:g} s while the others waited; "
                      "the world goes on without it until it acts again")
        await self.tick()


def create_app(world: Optional[World] = None, pace: str = "realtime", speed: float = 1.0,
               admin_token: Optional[str] = None, being_token: Optional[str] = None,
               visitors_file: Optional[Path] = None, allow_guests: bool = False,
               max_sessions: int = MAX_SESSIONS, lockstep_patience: float = LOCKSTEP_PATIENCE) -> FastAPI:
    """``admin_token``: what a person-runner must show to host people, and the owner for
    anything (a random one, in ``app.state.admin_token``, if not given); ``being_token``:
    what the being joins with (random, in ``app.state.being_token``, if not given);
    ``visitors_file``: who may join under their own name (``world/join_tokens.py``; none:
    nobody but the owner); ``allow_guests``: unknown visitors join as "guest N";
    ``lockstep_patience``: how long lockstep waits for a being that does not act while the
    others have (0: forever)."""
    not_home_ranges()
    own_ranges()                       # a range that cannot be read stops the world: never a wider home
    world = world or World(clock="real")
    hub = Hub(world, pace, speed, lockstep_patience)

    @asynccontextmanager
    async def lifespan(app):
        hub.task = asyncio.create_task(hub.run())
        try:
            yield
        finally:
            hub.task.cancel()

    app = FastAPI(title="The being's world", lifespan=lifespan)

    @app.middleware("http")
    async def home_only(request: Request, call_next):
        why = refusal(request.client.host if request.client else None, request.headers)
        if why is not None:
            return JSONResponse({"detail": why}, status_code=403)
        return await call_next(request)

    app.state.world = world
    app.state.hub = hub
    app.state.admin_token = admin_token or secrets.token_hex(24)
    app.state.being_token = being_token or secrets.token_hex(24)
    rules = JoinRules(app.state.admin_token, app.state.being_token, visitors_file, allow_guests)
    app.state.join_rules = rules
    app.state.connections = 0
    activities = getattr(world, "activities", None)
    if activities is not None and activities.library is not None:
        from .library import router as library_router
        app.include_router(library_router(activities.library), prefix="/library")

    async def admin(message: Dict[str, Any]) -> Dict[str, Any]:
        """One admin request (the realistic world's extensions), with the admin token."""
        kind_of = str(message.get("type"))
        reply: Dict[str, Any] = {"type": kind_of, "id": message.get("id")}
        if kind_of != "hello" and not rules.is_admin(str(message.get("token") or "")) \
                and not rules.being_may(kind_of, message):       # the replay's snapshots (join_tokens.BEING_MAY)
            return token_refusal("this world wants an admin token", id=message.get("id"))
        from . import live_scenarios
        try:
            async with hub.lock:
                if kind_of == "hello":
                    from .household_control import status as household_status

                    from .homes import house_of

                    reply.update(world="reference", tick_seconds=TICK_SECONDS, pace=hub.pace,
                                 rendering=bool(world.eyes), scenarios=live_scenarios.names(),
                                 household_modes=household_status(world), house=house_of(world),
                                 body=world.body.name)
                elif kind_of == "scenario":
                    options = message.get("options") or {}
                    started = live_scenarios.start(world, str(message.get("name", "")),
                                                   options if isinstance(options, dict) else {})
                    if isinstance(started, live_scenarios.Runner):
                        hub.runner = started
                        reply["result"] = started.result
                    else:
                        reply["result"] = started
                elif kind_of == "scenario_result":
                    runner = hub.runner
                    reply["result"] = runner.result if runner is not None else {}
                    reply["done"] = runner.done if runner is not None else True
                    reply["so_far"] = runner.so_far() if runner is not None else {}
                elif kind_of == "ask":
                    asker = str(message.get("asker") or "")
                    reply["text"] = world.ask(str(message.get("person", "")), str(message.get("question", "")),
                                              asker or None)
                elif kind_of == "advance":
                    steps = max(0, min(int(round(float(message.get("seconds", 0.0)) / TICK_SECONDS)), 200_000))
                    for _ in range(steps):
                        world.step()
                        if hub.runner is not None:
                            hub.runner.update(world)
                    reply["tick"] = world.tick
                elif kind_of == "snapshot":
                    reply["state"] = world.snapshot()
                elif kind_of == "set_time":
                    day = int(message.get("day", -1))
                    world.set_time(float(message.get("hours", 7.0)), None if day < 1 else day)
                    reply["clock"] = world.clock
                elif kind_of == "log":
                    since = int(message.get("since", 0))
                    reply["entries"] = [list(e) for e in world.log if e[0] >= since][-5000:]
                elif kind_of == "say_as":
                    who, text = str(message.get("name", "")), str(message.get("text", "")).strip()[:300]
                    reply["ok"] = bool(text) and who in world.names
                    if reply["ok"]:
                        world.say(who, text)
                elif kind_of == "mark":
                    who = str(message.get("name", ""))
                    reply["ok"] = who in world.names
                    if reply["ok"]:
                        world.mark(who, str(message.get("text", "red spot")), str(message.get("place", "forehead")),
                                   bool(message.get("visible", True)))
                elif kind_of == "cover_mirror":
                    world.cover_mirror(bool(message.get("covered", True)))
                    reply["ok"] = True
                elif kind_of == "place":
                    who = str(message.get("name", ""))
                    reply["ok"] = who in world.names
                    if reply["ok"]:
                        agent = world.agent(who)
                        heading = message.get("heading")
                        world.place_agent(who, float(message.get("x", agent.x)), float(message.get("y", agent.y)),
                                          None if heading is None else float(heading))
                elif kind_of == "needs":
                    agent = world.agent(str(message.get("name", "")))
                    values = message.get("values") or {}
                    if agent.needs is not None and isinstance(values, dict):
                        for key, value in values.items():
                            if hasattr(agent.needs, key):
                                setattr(agent.needs, key, float(value))
                    reply["needs"] = dict(vars(agent.needs)) if agent.needs is not None else {}
                elif kind_of == "control":
                    if getattr(world, "activities", None) is None:
                        reply.update(ok=False, error="no activities here")
                    else:
                        seconds = message.get("seconds")
                        reply.update(world.activities.control(
                            str(message.get("op", "")), str(message.get("player") or "tv"),
                            item=message.get("item") or None,
                            seconds=float(seconds) if seconds is not None else None,
                            volume=message.get("volume")))
                elif kind_of == "catalogue":
                    items = world.activities.catalogue() if getattr(world, "activities", None) is not None else []
                    wanted = message.get("of_kind")
                    reply["items"] = [i for i in items if wanted is None or i.get("kind") == wanted]
                elif kind_of == "snapshots":
                    # Session replay (docs/research/replay.md): the life's record begins and
                    # ends the world's snapshot segments, as the realistic world's admin does.
                    writer = getattr(world, "snapshots", None)
                    if writer is None:
                        raise RuntimeError("this world runs without --snapshots")
                    op = str(message.get("op") or "status")
                    if op == "begin":                # the being's token is bounded (world/snapshots.py)
                        reply.update(writer.begin_session(str(message.get("session") or ""),
                                                          by_being=not rules.is_admin(str(message.get("token") or "")))
                                     or {})
                    elif op == "end":
                        reply["sealed"] = writer.end_session(str(message.get("session") or ""))
                    else:
                        reply.update(writer.status())
                elif kind_of == "household":
                    reply["household"] = getattr(world, "household", {})
                    reply["people"] = [{"name": p.agent.name, "id": p.agent.id, "present": p.agent.present,
                                        "routine": getattr(p, "routine", ""), "scripted": p.scripted}
                                       for p in world.people.values()]
        except (KeyError, ValueError, RuntimeError, TypeError) as error:
            return {"type": "error", "id": message.get("id"), "error": str(error).strip("'\"")}
        return reply

    @app.get("/", response_class=HTMLResponse)
    async def page() -> str:
        return (_STATIC / "index.html").read_text()

    @app.get("/share", response_class=HTMLResponse)
    async def share_page() -> HTMLResponse:
        # The page that shares a screen to the television (and watches YouTube together through
        # its official embedded player, in the owner's own browser). Its script only from here;
        # frames only YouTube's privacy-enhanced embed; the referrer its embed needs (the page's
        # origin, nothing of its path); the screen capture for this page alone.
        return HTMLResponse((_STATIC / "share.html").read_text(), headers=screen_share.PAGE_HEADERS)

    @app.get("/share.js")
    async def share_script():
        from fastapi.responses import Response

        return Response((_STATIC / "share.js").read_text(), media_type="text/javascript",
                        headers=screen_share.PAGE_HEADERS)

    @app.get("/call", response_class=HTMLResponse)
    async def call_page() -> HTMLResponse:
        # The page that calls the being through the house's tablet (world/video_call.py): its
        # script only from here, its socket only to here, the camera and microphone for it alone.
        return HTMLResponse((_STATIC / "call.html").read_text(), headers=video_call.PAGE_HEADERS)

    @app.get("/call.js")
    async def call_script():
        from fastapi.responses import Response

        return Response((_STATIC / "call.js").read_text(), media_type="text/javascript",
                        headers=video_call.PAGE_HEADERS)

    @app.get("/api/call")
    async def call_state(request: Request) -> JSONResponse:
        # Whether the tablet rings and a call is on (the console's notice): who, when and the calls
        # before to the owner's token alone (Authorization: Bearer); never a picture or a sound.
        calls = getattr(getattr(world, "activities", None), "calls", None)
        async with hub.lock:
            said = calls.snapshot() if calls is not None else {"ringing": None, "on": None}
        return JSONResponse(said if rules.is_admin(video_call.bearer(request.headers)) else video_call.told(said))

    @app.get("/api/house")
    async def house_state() -> JSONResponse:
        # The owner's console asks every world when it last kept the house (the Godot world's
        # --house-state); this one keeps none, and says so rather than not answering.
        return JSONResponse(NO_HOUSE_KEPT)

    @app.get("/api/map")
    async def plan() -> JSONResponse:
        return JSONResponse(world.place.to_dict())

    @app.get("/api/state")
    async def state(request: Request) -> JSONResponse:
        from .household_control import status as household_status

        async with hub.lock:
            said = {**world.snapshot(), "household_modes": household_status(world)}
        return JSONResponse(video_call.state_for(said, rules.is_admin(video_call.bearer(request.headers))))

    @app.websocket("/ws")
    async def socket(ws: WebSocket) -> None:
        if refusal(ws.client.host if ws.client else None, ws.headers) is not None:
            await ws.close(code=1008)                  # before accepting: the handshake is refused
            return
        if app.state.connections >= max_sessions:
            await ws.close(code=1013)                  # try again later: the world is full
            return
        app.state.connections += 1
        try:
            await ws.accept()
            await serve_socket(ws)
        finally:
            app.state.connections -= 1

    async def call_message(ws: WebSocket, message: Dict[str, Any], calling: Dict[str, Optional[str]],
                           sharing: Optional[str]) -> tuple:
        """A ``call`` message (``world/video_call.py``): ``(reply, refused tokens)``. ``listen``,
        ``start``, ``answer`` and ``decline`` want the owner's admin token or a listed visitor's own
        join token, never a guest's; the being's ring reaches the owner, and listed visitors only
        when the owner allows it. ``calling``: who calls on this connection (changed here);
        ``sharing``: whose screen it shares (a connection does one or the other)."""
        calls = getattr(getattr(world, "activities", None), "calls", None)
        op = str(message.get("op") or "start")
        if calls is None:
            return {"type": "call", "ok": False, "error": "no tablet here"}, 0
        if op == "stop":
            async with hub.lock:
                ended = calls.stop(calling["who"], "stopped") if calling["who"] else None
            hub.callers.pop(str(calling["who"]), None)
            calling["who"] = None
            return {"type": "call", "ok": True, "ended": ended}, 0
        if op not in ("listen", "start", "answer", "decline"):
            return {"type": "call", "ok": False, "error": f"unknown call op {op}"}, 0
        token = str(message.get("token") or "")
        ok, who, why = video_call.admit(rules, str(message.get("name") or ""), token)
        if not ok:
            return {**token_refusal(why), "type": "call", "ok": False}, 1
        owner = rules.is_admin(token)
        if op == "listen":
            if not calls.may_ring(who, owner):
                return {"type": "call", "ok": False, "error": "the owner has not let the being ring visitors"}, 0
            hub.listeners[ws] = (who, owner)
            async with hub.lock:
                said = calls.snapshot()
            return {"type": "call", "ok": True, "listening": who, **(said if owner else video_call.told(said))}, 0
        if op in ("answer", "decline") or calls.ring is not None:
            if not calls.may_ring(who, owner):
                return {"type": "call", "ok": False, "error": "the tablet rings the owner"}, 0
        if op == "decline":
            async with hub.lock:
                return {"type": "call", **calls.decline(who)}, 0
        if sharing is not None:
            return {"type": "call", "ok": False, "error": "this connection shares a screen: call from another"}, 0
        async with hub.lock:
            reply = (calls.answer(who, message.get("rate", 16000)) if op == "answer" else
                     calls.start(who, message.get("rate", 16000), str(message.get("being") or "")))
        if reply.get("ok"):
            calling["who"] = who
            hub.callers[who] = ws
        return {"type": "call", **reply}, 0

    async def serve_socket(ws: WebSocket) -> None:
        name: Optional[str] = None
        kind = "being"
        budget = Budget(*VISITOR_BUDGET)
        failures = 0
        admitted_as_owner = False
        sharing: Optional[str] = None                  # whose screen this connection shares (screen_share)
        share_bytes = screen_share.Budget()
        calling: Dict[str, Optional[str]] = {"who": None}   # who calls on this connection (video_call)
        try:
            while True:
                received = await ws.receive()
                if received["type"] == "websocket.disconnect":
                    raise WebSocketDisconnect(received.get("code", 1000))
                raw = received.get("text")
                if raw is None:                        # a binary message: a shared screen's picture or sound
                    data = received.get("bytes") or b""
                    if not budget.spend():             # charged first, whoever sends it (shares, calls or not)
                        await ws.close(code=1008, reason="too many messages")
                        return
                    if calling["who"] is not None and getattr(world, "activities", None) is not None:
                        if not share_bytes.spend(len(data)):
                            await ws.close(code=1008, reason="too much at once")
                            return
                        async with hub.lock:                # the caller's camera and microphone
                            why = (world.activities.calls.frame(calling["who"], data[1:]) if data[:1] == b"F" else
                                   world.activities.calls.audio(calling["who"], data[1:]) if data[:1] == b"A" else
                                   "a call's message is b'F' + a picture or b'A' + its sound")
                        if why:
                            await ws.send_text(json.dumps({"type": "call", "ok": False, "error": why}))
                        continue
                    if sharing is None or getattr(world, "activities", None) is None:
                        await ws.send_text(json.dumps({"type": "error", "error": "messages here are JSON text"}))
                        continue
                    if not share_bytes.spend(len(data)):
                        await ws.close(code=1008, reason="too much at once")
                        return
                    async with hub.lock:
                        if data[:1] == b"F":
                            why = world.activities.share_frame(sharing, data[1:])
                        elif data[:1] == b"A":
                            why = world.activities.share_audio(sharing, data[1:])
                        else:
                            why = "a shared screen's message is b'F' + a picture or b'A' + its sound"
                    if why:
                        await ws.send_text(json.dumps({"type": "share", "ok": False, "error": why}))
                    continue
                if len(raw) > MAX_MESSAGE:
                    await ws.close(code=1009)          # too big: every message here is small
                    return
                if not budget.spend():
                    await ws.close(code=1008, reason="too many messages")
                    return
                if failures >= MAX_FAILURES:
                    await ws.close(code=1008, reason="too many refused tokens")
                    return
                try:
                    message = json.loads(raw)
                except ValueError:
                    await ws.send_text(json.dumps({"type": "error", "error": "not JSON"}))
                    continue
                if not isinstance(message, dict):
                    await ws.send_text(json.dumps({"type": "error", "error": "not a JSON object"}))
                    continue
                kind_of = message.get("type")
                try:
                    if rules.is_admin(str(message.get("token") or "")):
                        budget = Budget(*TRUSTED_BUDGET)          # the owner's connection: not budgeted as a visitor's
                    if kind_of == "join":
                        wanted = str(message.get("name") or "")[:40]
                        asked = str(message.get("kind") or "being")
                        admission = rules.admit(asked, wanted, str(message.get("token") or ""))
                        if not admission.ok:
                            failures += admission.about_token
                            await ws.send_text(json.dumps(join_refusal(admission)))
                            continue
                        joining = admission.name
                        if joining in world.names and world.agent(joining).kind not in (asked, "person"):
                            await ws.send_text(json.dumps({"type": "error", "error":
                                                           f"{joining} is a {world.agent(joining).kind} here, not a {asked}"}))
                            continue
                        if name is not None and name != joining:
                            await ws.send_text(json.dumps({"type": "error", "error": "this connection has joined already"}))
                            continue
                        try:
                            size, media = (_size(message, "view"), _size(message, "media")) if asked == "being" else (0, 0)
                        except ValueError as error:
                            await ws.send_text(json.dumps({"type": "error", "error": str(error)}))
                            continue
                        name, kind = joining, asked
                        admitted_as_owner = admission.admin
                        if kind == "being":
                            budget = Budget(*TRUSTED_BUDGET)
                        async with hub.lock:
                            try:
                                world.join(name, kind, unnamed=bool(message.get("unnamed")) and kind == "being",
                                           body=message.get("body") if kind == "being" else None)   # API 3
                            except ValueError as error:
                                await ws.send_text(json.dumps({"type": "error", "error": str(error)}))
                                name = None
                                continue
                            if kind == "being":
                                world.set_view(name, size)
                                if hasattr(world, "set_media"):
                                    world.set_media(name, media)
                                # API 3: the body's sensors, and depth beside the view.
                                if message.get("sensors") and hasattr(world, "set_sensors"):
                                    try:
                                        world.set_sensors(name, message["sensors"])
                                    except (ValueError, TypeError) as error:
                                        await ws.send_text(json.dumps({"type": "error", "error": str(error)}))
                                if message.get("depth") and hasattr(world, "set_depth"):
                                    world.set_depth(name, True)
                                hub.beings[name] = {"socket": ws, "action": None, "waiting": False,
                                                    "media": media > 0, "depth": bool(message.get("depth")),
                                                    "run": str(message.get("run") or "")[:64]}
                                await hub.observation(name, ws)
                            else:
                                hub.visitors[name] = {"socket": ws, "forward": 0.0, "strafe": 0.0, "turn": 0.0,
                                                      "say": [], "verb": None, "owner": bool(admission.admin)}
                                await ws.send_text(json.dumps({"type": "joined", "id": world.names[name], "name": name,
                                                               "guest": admission.guest, "map": world.place.to_dict()}))
                    elif kind_of == "share":
                        # A screen shared to the television (world/screen_share.py): the owner's or a
                        # listed visitor's, with their own token; never a guest's.
                        reply: Dict[str, Any] = {"type": "share", "ok": False, "error": "no television here"}
                        op = str(message.get("op") or "start")
                        if getattr(world, "activities", None) is None:
                            pass
                        elif op == "start":
                            ok, who, why = screen_share.admit(rules, str(message.get("name") or ""),
                                                              str(message.get("token") or ""))
                            if not ok:
                                failures += 1
                                reply = {**token_refusal(why), "type": "share", "ok": False}
                            else:
                                rate = message.get("rate", 16000)
                                async with hub.lock:
                                    if sharing is not None and sharing != who:
                                        world.activities.share_stop(sharing, "stopped")
                                    reply = {"type": "share", **world.activities.share_start(
                                        who, str(message.get("screen") or "tv"), rate)}
                                sharing = who if reply.get("ok") else sharing
                        elif op == "stop":
                            async with hub.lock:
                                ended = world.activities.share_stop(sharing, "stopped") if sharing else None
                            sharing = None
                            reply = {"type": "share", "ok": True, "ended": ended}
                        else:
                            reply = {"type": "share", "ok": False, "error": f"unknown share op {op}"}
                        await ws.send_text(json.dumps(reply))
                    elif kind_of == "call":
                        reply, refused = await call_message(ws, message, calling, sharing)
                        failures += refused
                        await ws.send_text(json.dumps(reply))
                    elif kind_of == "household_mode":
                        # Household modes for experiments (world/household_control.py): the owner's only.
                        from .household_control import admin_reply
                        async with hub.lock:
                            reply = admin_reply(world, message, app.state.admin_token)
                        failures += reply.get("type") == "error" and not rules.is_admin(str(message.get("token") or ""))
                        await ws.send_text(json.dumps(reply, default=str))
                    elif kind_of == "host":
                        # A person-runner takes one of the people (world/hosting.py). Only the owner may.
                        if not rules.is_admin(str(message.get("token") or "")):
                            failures += 1
                            await ws.send_text(json.dumps(token_refusal("hosting people wants the admin token")))
                            continue
                        from .hosting import HostChannel
                        who = str(message.get("name", ""))[:40]
                        async with hub.lock:
                            try:
                                channel = HostChannel(world, who, message.get("every"))
                            except ValueError as error:
                                await ws.send_text(json.dumps({"type": "error", "error": str(error)}))
                                continue
                            old = hub.hosts.pop(who, None)
                            if old is not None:
                                try:
                                    await old["socket"].close()
                                except Exception:
                                    pass
                            # A connection hosts one person: the one it hosted goes back to their routine
                            # (no one else would ever release them).
                            before = hub.hosts.get(name) if kind == "host" and name not in (None, who) else None
                            if before is not None and before["socket"] is ws:
                                hub.hosts.pop(name, None)
                                before["channel"].release()
                            hub.hosts[who] = {"socket": ws, "channel": channel}
                            name, kind = who, "host"
                            await ws.send_text(json.dumps(channel.hello()))
                    elif kind_of in ADMIN and "id" in message:
                        reply = await admin(message)
                        failures += refused_for_token(reply)
                        await ws.send_text(json.dumps(reply, default=str))
                    elif name is None:
                        await ws.send_text(json.dumps({"type": "error", "error": "join first"}))
                    elif kind == "host" and kind_of in ("goal", "say", "release"):
                        host = hub.hosts.get(name)
                        if host is None or host["socket"] is not ws:
                            await ws.send_text(json.dumps({"type": "error", "error": "not hosting anyone"}))
                            continue
                        async with hub.lock:
                            reply = host["channel"].handle(message)
                        if kind_of == "release":
                            hub.hosts.pop(name, None)
                        if reply is not None:
                            await ws.send_text(json.dumps(reply))
                    elif kind_of == "act" and name in hub.beings:
                        action = Action.from_dict(message.get("action", {}))
                        if action.verb not in VERBS:
                            await ws.send_text(json.dumps({"type": "error", "error": f"unknown verb {action.verb}"}))
                            continue
                        seq = message.get("seq")
                        run = str(message.get("run") or hub.beings[name].get("run") or "")[:64]
                        seq = (run, seq) if isinstance(seq, int) and not isinstance(seq, bool) else None
                        last = hub.acted.get(name)
                        if seq is not None and last is not None and last[0] == run and seq[1] <= last[1]:
                            async with hub.lock:                 # applied already: answered, not again
                                await hub.observation(name, ws)
                            continue
                        hub.beings[name]["action"] = action
                        hub.beings[name]["seq"] = seq
                        if hub.beings[name].pop("left_out", False):
                            print(f"lockstep: {name} acts again; the world waits for it again")
                        await hub.maybe_lockstep()
                    elif kind_of == "input" and name in hub.visitors:
                        visitor = hub.visitors[name]
                        for axis in ("forward", "strafe", "turn"):
                            value = float(message.get(axis, 0.0))
                            visitor[axis] = 0.0 if math.isnan(value) else max(-1.0, min(1.0, value))
                    elif kind_of == "say" and name in hub.visitors:
                        text = str(message.get("text", "")).strip()[:300]
                        waiting = hub.visitors[name]["say"]
                        if text and len(waiting) >= VISITOR_SAYS:     # said one a tick: not a backlog
                            await ws.send_text(json.dumps({"type": "error", "error": "too many words at once: "
                                                           "this line was not said"}))
                        elif text:
                            waiting.append(text)
                    elif kind_of == "verb" and name in hub.visitors:
                        verb = message.get("verb", "none")
                        target = message.get("target")
                        if verb in VERBS:                  # a target is an id (text), never other JSON
                            hub.visitors[name]["verb"] = (verb, target[:80] if isinstance(target, str) else None)
                    elif kind_of in ("screen", "radio") and name in hub.visitors:
                        # The owner's remote for the television and the radio (API 2).
                        reply: Dict[str, Any] = {"type": "control", "ok": False, "error": "no activities here"}
                        if getattr(world, "activities", None) is not None:
                            player = str(message.get("player") or ("tv" if kind_of == "screen" else "radio"))
                            seconds = message.get("seconds")
                            async with hub.lock:
                                reply = {"type": "control", **world.activities.control(
                                    str(message.get("op", "")), player, item=message.get("item") or None,
                                    seconds=float(seconds) if seconds is not None else None,
                                    volume=message.get("volume"), who=world.agent(name))}
                        await ws.send_text(json.dumps(reply))
                    elif kind_of == "catalogue" and name in hub.visitors:
                        items = world.activities.catalogue() if getattr(world, "activities", None) is not None else []
                        await ws.send_text(json.dumps({"type": "catalogue", "items": items}))
                    elif kind_of == "rename" and name in hub.beings:
                        # The being was given a name: it is that from now on (and joins as it).
                        new = clean_name(message.get("name", ""))      # one line, no markup
                        if rules.taken(new) and not admitted_as_owner:
                            await ws.send_text(json.dumps({"type": "error",
                                                           "error": f"{new} is a visitor's name: the being cannot take it"}))
                            continue
                        try:
                            async with hub.lock:
                                world.rename(name, new)
                        except (KeyError, ValueError) as error:
                            await ws.send_text(json.dumps({"type": "error", "error": str(error)}))
                            continue
                        hub.beings[new] = hub.beings.pop(name)
                        if name in hub.acted:
                            hub.acted[new] = hub.acted.pop(name)
                        name = new
                        await ws.send_text(json.dumps({"type": "renamed", "name": new}))
                    elif kind_of == "leave" and kind != "host":
                        async with hub.lock:
                            world.leave(name)
                        hub.beings.pop(name, None)
                        hub.visitors.pop(name, None)
                        await ws.close()
                        return
                except (ValueError, TypeError, KeyError) as error:
                    # A field of the wrong kind (a word where a number goes, an action that is
                    # not an object): said to the client, and its connection kept.
                    await ws.send_text(json.dumps({"type": "error", "error": f"a message this world cannot use: "
                                                                             f"{error}"}))
        except WebSocketDisconnect:
            pass
        finally:
            if sharing is not None and getattr(world, "activities", None) is not None:
                async with hub.lock:
                    world.activities.share_stop(sharing, "left")     # the share ends with its connection
            hub.listeners.pop(ws, None)
            if calling["who"] is not None and getattr(world, "activities", None) is not None:
                if hub.callers.get(calling["who"]) is ws:
                    hub.callers.pop(calling["who"], None)
                async with hub.lock:
                    world.activities.calls.stop(calling["who"], "left")   # a call ends with its connection
            if kind == "host" and name is not None:
                host = hub.hosts.get(name)
                if host is not None and host["socket"] is ws:
                    hub.hosts.pop(name, None)
                    async with hub.lock:
                        host["channel"].release()      # back to the routine and the templates
            elif name is not None:
                # Only this connection's own entry: the same name may have joined again on a
                # newer connection before this one was seen to end (a dropped link the
                # keepalive gave up on late), and that one stays.
                if hub.beings.get(name, {}).get("socket") is ws:
                    hub.beings.pop(name, None)        # the body stays; only the connection goes
                if hub.visitors.get(name, {}).get("socket") is ws:
                    hub.visitors.pop(name, None)
                    async with hub.lock:
                        world.leave(name)              # a visitor's avatar leaves with them

    return app


def main() -> None:
    """The command line: build the world from the options (its clock, house, people, library
    and snapshots), make the admin and being tokens if there are none, and serve it with
    uvicorn until stopped."""
    parser = argparse.ArgumentParser(description="Serve the being's world.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8800)
    parser.add_argument("--clock", choices=("real", "sim"), default="real")
    parser.add_argument("--start", default="07:00", help="simulated start time (with --clock sim)")
    parser.add_argument("--date", default=None,
                        help="a simulated clock's first date, YYYY-MM-DD (with --clock sim): the year where the "
                             "house is, its sun, cold, snow and flag days (world/seasons.py), and Norway's days "
                             "for the household (world/household_days.py); none, and no calendar (a real clock "
                             "always has one)")
    parser.add_argument("--pace", choices=("realtime", "lockstep"), default="realtime")
    parser.add_argument("--speed", type=float, default=1.0, help="realtime ticks run this many times faster")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-people", action="store_true")
    parser.add_argument("--weather", action="store_true")
    parser.add_argument("--hide-reflections", action="store_true",
                        help="reflections look like any other body (no reflection flag, own ids)")
    parser.add_argument("--llm", default=None,
                        help="OpenAI-compatible endpoint for the open talk of people whose card in "
                             "the household file names no model of their own")
    parser.add_argument("--llm-model", default="local")
    parser.add_argument("--library", default=None,
                        help="the owner's library folder (films, books, music; local or a NAS mount)")
    parser.add_argument("--household", default=None, help="the household file (default world/household.json)")
    parser.add_argument("--body", default=None, help="the body a being lives in unless it joins with another "
                        "(world/bodies/NAME.json: human_adult by default, optimus_like; docs/body.md)")
    parser.add_argument("--being", default=None, help="how a being looks: the being file (default "
                        "world/being.json; world/being.py)")
    parser.add_argument("--home", default=None, help="an imported home (homes/NAME or a path) instead of the "
                        "designed house (docs/houses.md)")
    parser.add_argument("--vary", action="store_true", help="the house varied (variation.json; docs/houses.md)")
    parser.add_argument("--vary-seed", type=int, default=None, help="the variation's seed (default --seed)")
    parser.add_argument("--vary-level", type=float, default=0.5, help="0..1: how far the house is varied")
    parser.add_argument("--admin-token", default=None, help="what a person-runner must show to host people")
    parser.add_argument("--admin-token-file", default=str(Path(__file__).with_name(".admin-token")),
                        help="where the token is kept when none is given (made, readable only by you)")
    parser.add_argument("--snapshots", default=None,
                        help="record the world's global state into this folder, always (world/snapshots.py; "
                             "brain/research/replay.py plays it back)")
    parser.add_argument("--snapshots-rate", type=float, default=5.0, help="snapshot frames per second of world time")
    parser.add_argument("--snapshots-when", choices=("always", "session"), default="always",
                        help="always, or only between the admin messages snapshots begin/end (a life's sessions)")
    parser.add_argument("--snapshots-max-gb", type=float, default=20.0,
                        help="the being's token begins no snapshot session while the folder holds this many GB "
                             "(world/snapshots.py; it also begins at most 20 an hour, 4 open at once)")
    parser.add_argument("--being-token-file", default=str(Path(__file__).with_name(".being-token")),
                        help="the being's token: what the life joins with (made, readable only by you, "
                             "if there is none; give the life a copy: --being-token-file)")
    parser.add_argument("--visitors-file", default=str(VISITORS_FILE),
                        help="who may join under their own name, with their join token (written by "
                             "python -m brain.research.participants; default %(default)s)")
    parser.add_argument("--allow-guests", action="store_true",
                        help="let visitors without a join token in, as 'guest 1', 'guest 2', ...")
    parser.add_argument("--rings-per-hour", type=int, default=video_call.RINGS_PER_HOUR,
                        help="the being's tablet rings the owner at most this many times an hour (default %(default)s; "
                             "world/video_call.py)")
    parser.add_argument("--call-visitors", action="store_true",
                        help="the being's tablet rings the listed visitors too (who listen on the call page)")
    parser.add_argument("--asr", default="",
                        help="a speech recogniser on the home network (python -m world.asr_host: http://HOST:8300/v1) "
                             "for a caller's words; without it a call's voice is sound only")
    parser.add_argument("--max-sessions", type=int, default=MAX_SESSIONS,
                        help="sockets served at once (default %(default)s)")
    parser.add_argument("--lockstep-patience", type=float, default=LOCKSTEP_PATIENCE,
                        help="seconds lockstep waits for a connected being that does not act while the others "
                             "have; then it goes on without it until it acts again (0: forever; default %(default)s)")
    args = parser.parse_args()
    # The people's minds: each person's own model ("mind" in the household file), else
    # --llm for everyone without one, else templates (world/people_minds.py).
    from .people_minds import for_world
    mind = for_world(args.household, default=args.llm or "", default_model=args.llm_model)
    library = None
    if args.library:
        from .library import Library
        library = Library(args.library)
        print(f"The library: {len(library.items)} items from {library.root}")
    from .homes import household_for, place_for

    place = place_for(args.home, args.vary, args.seed if args.vary_seed is None else args.vary_seed,
                      args.vary_level) if (args.home or args.vary) else None   # docs/houses.md
    world = World(seed=args.seed, clock=args.clock, start=args.start, date=args.date,
                  people=not args.no_people and household_for(args.home),
                  weather=args.weather, reveal_reflections=not args.hide_reflections, mind=mind,
                  library=library, household=args.household, body=args.body, place=place, look=args.being)
    if world.activities is not None:
        world.activities.calls.configure(args.rings_per_hour, args.call_visitors)
        if args.asr:
            world.activities.calls.hear_with(video_call.recogniser(args.asr))   # a caller's words (docs/calls.md)
    snapshots = None
    if args.snapshots:
        from .snapshots import SnapshotWriter
        snapshots = SnapshotWriter(args.snapshots, rate=args.snapshots_rate, mode=args.snapshots_when,
                                   max_bytes=int(max(args.snapshots_max_gb, 0.0) * 1024 ** 3)).attach(world)
        print(f"Snapshots: {args.snapshots}, {args.snapshots_rate:g} frames a second of world time")
    import uvicorn

    from .hosting import owner_token

    token = args.admin_token or owner_token(args.admin_token_file)
    if not args.admin_token:
        print(f"Admin token (hosting people): {args.admin_token_file} (readable only by you)")
    being = owner_token(args.being_token_file)
    print(f"Being token (the life joins with it): {args.being_token_file} (readable only by you)")
    print(f"Visitors join with their join token ({args.visitors_file}); guests "
          + ("may join as 'guest N'" if args.allow_guests else "are not let in (--allow-guests)"))
    print(f"The world is at http://{args.host}:{args.port}/  (beings: ws://{args.host}:{args.port}/ws)")
    from .home_network import uvicorn_proxy_options

    # X-Forwarded-For only from the door (HBP_TRUSTED_PROXY), else never: uvicorn would
    # otherwise take any client address from a request made on this machine.
    uvicorn.run(create_app(world, args.pace, args.speed, admin_token=token, being_token=being,
                           visitors_file=Path(args.visitors_file), allow_guests=args.allow_guests,
                           max_sessions=args.max_sessions, lockstep_patience=args.lockstep_patience),
                host=args.host, port=args.port, log_level="warning", ws_max_size=MAX_MESSAGE,
                **uvicorn_proxy_options())
    if snapshots is not None:
        snapshots.close()


if __name__ == "__main__":
    main()
