"""The people of the house, played by small models: the person-runner.

    python -m world.people_host --world ws://127.0.0.1:8800/ws                  # every person with a 'mind'
    python -m world.people_host --world ws://worldpc:8800/ws --mind http://192.168.1.40:8080/v1 \\
        --model qwen2.5-1.5b-instruct --only Nora,Marit                         # a default endpoint for some
    python -m world.people_host --world ... --household world/household.json --memory world/.people

Each person of the household (``world/household.json``) is driven by a small model — an
OpenAI-compatible chat endpoint on the owner's home network: llama.cpp's server or Ollama
on a phone or a small PC — playing that person's **role card**. The runner works the
same with either world (the reference world's ``python -m world.server`` and the
realistic world in Godot), over the hosting protocol in ``world/hosting.py``:

* **Perceives egocentrically.** Every second or so of world time the world sends the
  person an ``Observation`` like the being's — what their eyes see now, what they heard,
  the sounds, their own events — and their own state: routine, goal, what was said to
  them, the day (the date, what the day is in Norway, the season, where they live:
  ``world/household_days.py``), and their beliefs (what *they* saw, did or were told;
  never the world's truth). Their role card says where they live too.
* **Remembers.** ``Memory`` keeps what they saw where and when (worked out from their own
  pose, as anyone would), what was said, what happened, and notes the model writes. It is
  kept on disk (``--memory``), so they remember the being from one day to the next. False
  beliefs arise by themselves: a thing moved while they were out is remembered where they
  last saw it.
* **Decides** what to say and what to do: a goal from the household's menu (go, pick up,
  put, give, open, close, sit, cook, play, put a film on, read, sleep, talk to someone,
  look, wave, wait, carry on with the routine). The world checks it and runs it with its
  own path planner and physics. The model is asked every ``decide_every_seconds`` of world
  time, and at once when someone speaks to the person.
* **Never blocks the world.** Calls run in threads; while one is pending the person
  follows their routine. A reply that is invalid, slow or failed changes nothing: the
  routine goes on, and the template answers what was said after ``reply_grace_seconds``.
  Calls are rate-limited per person (``min_call_real_seconds``, ``calls_per_minute``).
* **Says nothing about what they are.** The role card carries the owner's rule; every
  line passes ``world/nature.py``'s guard here and again in the world; questions about
  what they are never reach a model (the world deflects to the owner).
* **Steps aside for scenarios.** While a scenario runs (``scripted``), no model is asked
  and nothing is sent: the scenario's script and the templates speak for them.
* **Stays at home.** The world's URL and every model endpoint must be private, loopback
  or link-local addresses (``world/home_network.py``); proxies and redirects are refused.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional

from .home_network import IsolationError, check_url, opener
from .nature import Nature

Model = Callable[[List[Dict[str, str]]], str]

HOST_DEFAULTS = {"perceive_every_ticks": 5, "decide_every_seconds": 10.0, "reply_grace_seconds": 12.0,
                 "goal_max_seconds": 600.0, "min_call_real_seconds": 3.0, "calls_per_minute": 10,
                 "timeout_real_seconds": 30.0, "max_tokens": 160, "temperature": 0.7, "memory_lines": 40}


# ------------------------------------------------------------------- the model --
class ChatModel:
    """A small model on the home network behind an OpenAI-compatible chat endpoint
    (llama.cpp ``llama-server``, Ollama, LM Studio, vLLM). ``url`` is the base
    (``http://192.168.1.40:8080/v1``) or the full ``…/chat/completions``. Refuses any
    address outside the home network; ignores proxies; follows no redirects."""

    def __init__(self, url: str, model: str = "local", api_key: Optional[str] = None, timeout: float = 30.0,
                 max_tokens: int = 160, temperature: float = 0.7, json_mode: bool = True):
        check_url(url, "model endpoint")
        url = url.rstrip("/")
        self.url = url if url.endswith("/chat/completions") else url + "/chat/completions"
        self.model, self.api_key, self.timeout = model, api_key, timeout
        self.max_tokens, self.temperature, self.json_mode = max_tokens, temperature, json_mode

    def __call__(self, messages: List[Dict[str, str]]) -> str:
        body = {"model": self.model, "messages": messages, "max_tokens": self.max_tokens,
                "temperature": self.temperature, "stream": False}
        if self.json_mode:
            body["response_format"] = {"type": "json_object"}
        try:
            return self._post(body)
        except urllib.error.HTTPError as error:
            if self.json_mode and error.code in (400, 404, 415, 422, 500):
                self.json_mode = False                # an endpoint without JSON mode: plain text it is
                body.pop("response_format", None)
                return self._post(body)
            raise

    def _post(self, body: Dict[str, object]) -> str:
        request = urllib.request.Request(self.url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        if self.api_key:
            request.add_header("Authorization", f"Bearer {self.api_key}")
        with opener().open(request, timeout=self.timeout) as response:
            data = json.loads(response.read())
        return str(data["choices"][0]["message"]["content"] or "").strip()


def parse_reply(text: str) -> Dict[str, object]:
    """The model's answer as {say, goal, note}; plain text is taken as words to say."""
    text = str(text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text).strip()
    data = None
    for candidate in (text, text[text.find("{"): text.rfind("}") + 1] if "{" in text else ""):
        if not candidate:
            continue
        try:
            data = json.loads(candidate)
            break
        except ValueError:
            continue
    if not isinstance(data, dict):
        return {"say": " ".join(text.split())[:300] or None, "goal": None, "note": None, "plain": True}
    say = data.get("say")
    goal = data.get("goal")
    if isinstance(goal, str):
        goal = {"do": goal} if goal.strip() else None
    if not isinstance(goal, dict) or not goal.get("do"):
        goal = None
    note = data.get("note")
    return {"say": " ".join(str(say).split())[:300] if say else None, "goal": goal,
            "note": " ".join(str(note).split())[:200] if note else None, "plain": False}


# ------------------------------------------------------------------ the memory --
def _clock_words(clock: float) -> str:
    hour, minute = int(clock) % 24, int(round((clock % 1) * 60)) % 60
    return f"{hour:02d}:{minute:02d}"


class Memory:
    """One person's own memory, from their own senses: what they saw where and when,
    who they saw, what was said, what happened, and their notes. Kept on disk."""

    def __init__(self, name: str, path: Optional[Path] = None, lines: int = 40):
        self.name = name
        self.path = path
        self.lines = lines
        self.sightings: Dict[str, Dict[str, object]] = {}     # thing id -> what, where, when
        self.people: Dict[str, Dict[str, object]] = {}        # name -> where and when last seen
        self.talk: Deque[str] = deque(maxlen=200)
        self.events: Deque[str] = deque(maxlen=100)
        self.notes: Deque[str] = deque(maxlen=60)
        self.beliefs: List[Dict[str, object]] = []
        self.saved_at = 0.0
        if path is not None and path.exists():
            try:
                data = json.loads(path.read_text())
                self.sightings = dict(data.get("sightings", {}))
                self.people = dict(data.get("people", {}))
                self.talk.extend(data.get("talk", []))
                self.events.extend(data.get("events", []))
                self.notes.extend(data.get("notes", []))
            except (OSError, ValueError):
                pass

    @staticmethod
    def room_at(rooms: List[Dict[str, object]], x: float, y: float) -> str:
        """The room (of the world's ``rooms``, as its ``hosted`` message gives them) that
        holds (x, y), or "outside"."""
        for room in rooms:
            x0, y0, x1, y1 = room["rect"]
            if x0 <= x <= x1 and y0 <= y <= y1:
                return str(room["name"])
        return "outside"

    def update(self, perception: Dict[str, object], rooms: List[Dict[str, object]]) -> None:
        """Take in one perception as the person's own senses give it: where each thing seen is
        (worked out from their own pose and the thing's direction and distance; reflections
        left out), who was seen where, what was heard and what happened, and their beliefs as
        the world keeps them."""
        obs = perception.get("observation", {})
        me = perception.get("person", {})
        body = obs.get("body", {})
        when = f"day {obs.get('day', 1)} {_clock_words(float(obs.get('clock', 0.0)))}"
        px, py = (body.get("position") or [0.0, 0.0])[:2]
        yaw = float(body.get("heading", 0.0)) + float((body.get("gaze") or [0.0, 0.0])[0])
        kinds = {s.get("id"): s.get("kind") for s in obs.get("seen", [])}
        for seen in obs.get("seen", []):
            if seen.get("reflection"):
                continue
            distance = float(seen.get("distance", 0.0)) * math.cos(float(seen.get("elevation", 0.0)))
            angle = yaw + float(seen.get("bearing", 0.0))
            x, y = px + distance * math.cos(angle), py + distance * math.sin(angle)
            room = self.room_at(rooms, x, y)
            state = seen.get("state", {}) or {}
            if seen.get("kind") == "person":
                if seen.get("name"):
                    self.people[str(seen["name"])] = {"room": room, "when": when,
                                                      "holding": state.get("holding")}
                continue
            where = state.get("in") or state.get("on") or ("someone's hand" if state.get("held_by") else None)
            if where is None:
                continue                                   # furniture, doors: they stay put
            where_kind = kinds.get(where, where)
            if where == "floor":
                where_words = f"on the floor in the {room}"
            elif state.get("held_by"):
                where_words = f"in someone's hand in the {room}"
            else:
                where_words = f"{'in' if state.get('in') else 'on'} the {where_kind} in the {room}"
            self.sightings[str(seen["id"])] = {"kind": seen.get("kind"), "where": where_words, "when": when}
        for heard in obs.get("heard", []):
            who = "You" if heard.get("own") else (heard.get("speaker") or "someone")
            self.talk.append(f"[{when}] {who}: {heard.get('text', '')}")
        for event in obs.get("events", []):
            self.events.append(f"[{when}] {event}")
        if me.get("beliefs") is not None:
            self.beliefs = list(me["beliefs"])

    def note(self, text: str, when: str = "") -> None:
        """Keep a note the model wrote, stamped ``when`` if given."""
        if text:
            self.notes.append(f"[{when}] {text}" if when else text)

    def remembered(self) -> List[str]:
        """Where they believe things are: their beliefs, with when they saw it if they did."""
        out = []
        for belief in self.beliefs:
            sighting = self.sightings.get(str(belief.get("thing")))
            when = f", seen {sighting['when']}" if sighting else ""
            if belief.get("where") is None:
                out.append(f"the {belief.get('kind')}: you don't know where it is now (it was not where you last saw it)")
            else:
                how = {"saw": "you saw it", "did": "you put it there", "told": "you were told",
                       "assumed": "you assume so"}.get(str(belief.get("source")), "you believe so")
                out.append(f"the {belief.get('kind')}: {belief.get('words')} ({how}{when})")
        if not self.beliefs:
            for _thing_id, sighting in sorted(self.sightings.items()):      # in the order of their ids
                out.append(f"the {sighting['kind']}: {sighting['where']} (seen {sighting['when']})")
        return out

    def save(self, force: bool = False) -> None:
        """Write the memory to its file (the whole file replaced), at most every 30 seconds
        unless ``force``; nothing without a file."""
        if self.path is None or (not force and time.monotonic() - self.saved_at < 30.0):
            return
        self.saved_at = time.monotonic()
        data = {"name": self.name, "sightings": self.sightings, "people": self.people, "talk": list(self.talk),
                "events": list(self.events), "notes": list(self.notes)}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1))
        tmp.replace(self.path)


# ------------------------------------------------------------------- the pace --
class Pace:
    """Per-person rate limit: at least ``least`` real seconds apart (unless someone is
    waiting for an answer), and at most ``per_minute`` calls in any minute."""

    def __init__(self, least: float = 3.0, per_minute: int = 10, clock: Callable[[], float] = time.monotonic):
        self.least, self.per_minute, self.clock = least, max(1, int(per_minute)), clock
        self.calls: Deque[float] = deque()

    def ready(self, urgent: bool = False) -> bool:
        """Whether a call may start now: fewer than ``per_minute`` in the last minute and,
        unless ``urgent`` (someone waits for an answer), ``least`` seconds since the last."""
        now = self.clock()
        while self.calls and now - self.calls[0] > 60.0:
            self.calls.popleft()
        if not urgent and self.calls and now - self.calls[-1] < self.least:
            return False
        return len(self.calls) < self.per_minute

    def take(self) -> None:
        """Count a call starting now."""
        self.calls.append(self.clock())


# ------------------------------------------------------------------ a person --
#: What a hosted person is told while the household is not in its usual mode (the owner's
#: experiments, ``world/household_control.py``); the world enforces it all the same.
HOUSEHOLD_WORDS = {
    "quiet": "The owner has asked everyone to keep quiet for now: start no conversation, put nothing "
             "on, and answer only the young one who lives here when they speak to you.",
    "elsewhere": "The owner has asked everyone to keep out of the {room} for now: stay in another room.",
    "away": "The owner has asked everyone to be out of the house for now.",
}


def _where_words(seen: Dict[str, object]) -> str:
    bearing = math.degrees(float(seen.get("bearing", 0.0)))
    side = "ahead" if abs(bearing) < 30 else ("to your left" if bearing > 0 else "to your right")
    if abs(bearing) > 120:
        side = "behind you"
    return f"{float(seen.get('distance', 0.0)):.1f} m {side}"


class HostedPerson:
    """One person, played by one model."""

    def __init__(self, name: str, model: Model, settings: Dict[str, object], nature: Nature,
                 memory: Memory, log: Callable[[str], None], clock: Callable[[], float] = time.monotonic):
        self.name = name
        self.model = model
        self.settings = {**HOST_DEFAULTS, **settings}
        self.nature = nature
        self.memory = memory
        self.say_log = log
        self.pace = Pace(float(self.settings["min_call_real_seconds"]), int(self.settings["calls_per_minute"]), clock)
        self.hello: Dict[str, object] = {}
        self.latest: Optional[Dict[str, object]] = None
        self.pending: List[Dict[str, object]] = []           # said to them, waiting for a reply
        self.future: Optional[Future] = None
        self.call_for: List[Dict[str, object]] = []
        self.last_decided = -10**9                            # world tick
        self.last_result: str = ""
        self.calls = 0
        self.failures = 0
        self.skipped_scripted = 0
        self.history: List[Dict[str, object]] = []           # what was sent and what came back

    # what the world says --
    def receive(self, message: Dict[str, object]) -> None:
        """Take in a message from the world: a perception (into the memory; the lines said to
        them that still wait for an answer; the goals that ended, after which they choose
        again soon), or the reply to a goal or a line (a refusal, or a line the world guarded,
        logged)."""
        kind = message.get("type")
        if kind == "perception":
            self.latest = message
            self.memory.update(message, self.hello.get("rooms", []))
            person = message.get("person", {})
            for said in person.get("addressed", []):
                if said.get("answered") is None:
                    self.pending.append(said)
            for event in person.get("goal_events", []):
                self.last_result = f"{event.get('goal', {}).get('do')}: {event.get('status')}" + (
                    f" ({event['why']})" if event.get("why") else "")
                if event.get("why") != "a new goal":           # a goal ended: choose again soon
                    tick = int(message.get("observation", {}).get("tick", 0))
                    every = int(float(self.settings["decide_every_seconds"]) / float(self.hello.get("tick_seconds", 0.2)))
                    self.last_decided = min(self.last_decided, tick - every + 10)
            del self.pending[:-6]                         # the newest six lines said to them are enough
        elif kind in ("goal", "said"):
            self.history.append({"reply": message})
            if kind == "goal" and not message.get("ok"):
                self.last_result = f"{message.get('goal', {}).get('do')}: refused ({message.get('error')})"
                self.say_log(f"{self.name}: goal refused: {message.get('error')}")
            said = message if kind == "said" else message.get("said")
            if said and not said.get("ok"):
                self.say_log(f"{self.name}: words not spoken: {said.get('error') or said.get('text')}")
            if message.get("guarded") or (message.get("said") or {}).get("guarded"):
                self.say_log(f"{self.name}: the world guarded a line")

    # deciding --
    def step(self, executor: ThreadPoolExecutor, send: Callable[[Dict[str, object]], None]) -> None:
        """One turn of the runner for this person, never blocking. A finished answer is
        delivered. Otherwise, unless a scenario has them or they are away or asleep, the model
        is asked (on the executor's threads) when someone waits for an answer or
        ``decide_every_seconds`` have passed, as far as the pace allows."""
        if self.future is not None and self.future.done():
            future, self.future = self.future, None
            self._deliver(future, send)
        latest = self.latest
        if latest is None or self.future is not None:
            return
        person = latest.get("person", {})
        if person.get("scripted"):
            self.skipped_scripted += 1                        # a scenario: its script speaks for them
            self.pending.clear()
            return
        if not person.get("present") or person.get("asleep"):
            self.pending.clear()
            return
        tick = int(latest["observation"].get("tick", 0))
        every = int(float(self.settings["decide_every_seconds"]) / float(self.hello.get("tick_seconds", 0.2)))
        awaiting = set(person.get("awaiting", []))
        self.pending = [p for p in self.pending if p.get("id") in awaiting]
        if not self.pending and tick - self.last_decided < every:
            return
        if not self.pace.ready(urgent=bool(self.pending)):
            return
        self.pace.take()
        self.last_decided = tick
        self.call_for = list(self.pending)
        self.pending = []
        messages = self.prompt(latest, self.call_for)
        self.calls += 1
        self.future = executor.submit(self.model, messages)

    def _deliver(self, future: Future, send: Callable[[Dict[str, object]], None]) -> None:
        """Act on the model's finished answer: its note kept, its words passed through the
        honesty rule, and its goal (with the words) or the words alone sent to the world, as
        the reply to the last line said to them. A failed call, an answer that comes after a
        scenario began, a goal already under way, and plain-text chatter nobody asked for
        change nothing."""
        try:
            text = future.result()
        except Exception as error:                          # slow, down, refused: the routine goes on
            self.failures += 1
            self.say_log(f"{self.name}: the model failed ({type(error).__name__}: {error}); routine and templates")
            return
        reply = parse_reply(text)
        if self.latest is not None and self.latest.get("person", {}).get("scripted"):
            return                                          # a scenario began meanwhile
        when = ""
        if self.latest is not None:
            obs = self.latest["observation"]
            when = f"day {obs.get('day')} {_clock_words(float(obs.get('clock', 0.0)))}"
        if reply.get("note"):
            self.memory.note(str(reply["note"]), when)
        say = reply.get("say")
        if say:
            say, why = self.nature.guard(str(say), self.name)
            if why:
                self.say_log(f"{self.name}: guarded a {why}: replaced with the deflection")
        reply_to = self.call_for[-1]["id"] if self.call_for else None
        goal = reply.get("goal")
        current = (self.latest or {}).get("person", {}).get("goal")
        if goal is not None and current is not None and goal == current:
            goal = None                                     # already doing that: let it run
        if reply.get("plain") and not self.call_for:
            say = None                                      # unasked chatter in plain text: keep quiet
        message: Optional[Dict[str, object]] = None
        if goal is not None:
            message = {"type": "goal", "goal": goal}
            if say:
                message["say"] = say
                if reply_to is not None:
                    message["reply_to"] = reply_to
        elif say:
            message = {"type": "say", "text": say}
            if reply_to is not None:
                message["reply_to"] = reply_to
        self.history.append({"model": text, "sent": message})
        if message is not None:
            send(message)

    # the prompt --
    def prompt(self, perception: Dict[str, object], said: List[Dict[str, object]]) -> List[Dict[str, str]]:
        """The chat messages for the model. The system message: their role card, the honesty
        rule, how to answer (one JSON object), the goals and the places. Then what they
        perceive now (where they are, the day, what they know of it, their routine and goal,
        the household's mode, what they see and what is playing), what they remember, the talk and events of late,
        their notes, and the lines said to them that wait for an answer."""
        hello = self.hello
        card = hello.get("card", {})
        goals = hello.get("goals", {})
        menu = []
        for do, spec in goals.items():
            if not isinstance(spec, dict):
                continue
            args = ", ".join(f"{a}: {t.split('=')[0]}" + (f" (default {t.split('=')[1]})" if "=" in t else "")
                             for a, t in dict(spec.get("args", {})).items())
            menu.append(f'- {{"do": "{do}"{", " if args else ""}{args}}}: {spec.get("say", "")}')
        rooms = ", ".join(r["name"] for r in hello.get("rooms", []))
        furniture = ", ".join(p for p in hello.get("places", []) if p not in {r["name"] for r in hello.get("rooms", [])})
        system = "\n".join([
            str(card.get("role") or f"You are {self.name}, {card.get('description', 'a person')}."),
            str(hello.get("nature", {}).get("rule", self.nature.rule)),
            "You speak aloud only through 'say', in one or two short spoken sentences, in character. "
            "Say where things are only from what you remember below; if you do not know, say so.",
            "You follow your daily routine by yourself; choose a goal only when you want to do something "
            "else, or null to carry on.",
            "Answer with one JSON object and nothing else: "
            '{"say": "words to speak aloud, or empty", "goal": {"do": ...} or null, '
            '"note": "anything you want to remember, or empty"}',
            "Goals:", *menu,
            f"Rooms: {rooms}. Places: {furniture}.",
        ])
        obs = perception["observation"]
        person = perception.get("person", {})
        body = obs.get("body", {})
        seen = []
        for s in [s for s in obs.get("seen", []) if s.get("id") != body.get("holding")][:16]:
            if s.get("kind") == "person":
                who = s.get("name") or "someone you do not know"
                extra = f", holding the {s['state']['holding']}" if (s.get("state") or {}).get("holding") else ""
                seen.append(f"{who} ({_where_words(s)}, {(s.get('state') or {}).get('posture', 'standing')}{extra})")
            else:
                state = s.get("state") or {}
                where = state.get("in") or state.get("on")
                seen.append(f"the {s.get('kind')}" + (f" {'in' if state.get('in') else 'on'} the {where}" if where else "")
                            + (" (open)" if state.get("open") is True and s.get("kind") != "door" else "")
                            + f" ({_where_words(s)})")
        media = [f"{m.get('source')}: {m.get('title')}" + (f" — \"{m['text']}\"" if m.get("text") else "")
                 for m in obs.get("media", [])]
        lines = [
            f"It is {_clock_words(float(obs.get('clock', 0.0)))}, day {obs.get('day')}. You are in the "
            f"{person.get('room', 'house')}, {body.get('posture', 'standing')}"
            + (f", holding the {body.get('holding')}" if body.get("holding") else "") + ".",
            *([str(person["today"]["words"])] if (person.get("today") or {}).get("words") else []),
            *(["What you know of today: " + " ".join(str(k) for k in person["known"])]   # household_life.known
              if person.get("known") else []),
            f"Your routine now: {hello.get('doings', {}).get(person.get('routine')) or person.get('routine')}."
            + (f" Your goal: {json.dumps(person['goal'])}." if person.get("goal") else ""),
            "You see: " + ("; ".join(seen) if seen else "nothing in particular") + ".",
        ]
        household = person.get("household") or {}
        if household.get("mode") in HOUSEHOLD_WORDS:          # world/household_control.py
            lines.append(HOUSEHOLD_WORDS[household["mode"]].format(room=household.get("room") or "room"))
        if media:
            lines.append("Going on: " + "; ".join(media) + ".")
        remembered = self.memory.remembered()
        if remembered:
            lines.append("You remember where things are: " + "; ".join(remembered[:24]) + ".")
        if self.memory.people:
            lines.append("You last saw: " + "; ".join(f"{n} in the {p['room']} ({p['when']})"
                                                      for n, p in list(self.memory.people.items())[:8]) + ".")
        if self.memory.notes:
            lines.append("Your notes: " + " | ".join(list(self.memory.notes)[-8:]))
        recent = list(self.memory.talk)[-(int(self.settings.get("memory_lines", 40)) // 3):]   # a third of it
        if recent:
            lines.append("Recent talk:\n" + "\n".join(recent))
        if self.memory.events:
            lines.append("What happened lately: " + "; ".join(list(self.memory.events)[-6:]))
        if self.last_result:
            lines.append(f"Your last goal: {self.last_result}.")
        if said:
            for entry in said:
                lines.append(f"{entry.get('speaker') or 'Someone'} says to you: \"{entry.get('text')}\"")
            lines.append("Answer them now (JSON).")
        else:
            lines.append("What do you do now? (JSON; say may be empty and goal null.)")
        return [{"role": "system", "content": system}, {"role": "user", "content": "\n".join(lines)}]


# ------------------------------------------------------------------- the host --
class PeopleHost:
    """Runs the hosted people of one world. ``link`` is ``world.hosting.LocalLink`` (in
    process) or ``SocketLink`` (either world over its socket). ``models``: a model per
    person's name (``ChatModel`` or any callable taking chat messages)."""

    def __init__(self, link, models: Dict[str, Model], household: Optional[Dict[str, object]] = None,
                 memory_dir: Optional[os.PathLike] = None, log: Optional[Callable[[str], None]] = None,
                 every: Optional[int] = None, clock: Callable[[], float] = time.monotonic):
        if household is None:
            from .people import load_household
            household = load_household()
        self.link = link
        self.household = household
        self.nature = Nature(household.get("nature"))
        self.settings = {**HOST_DEFAULTS, **dict(household.get("host", {}))}
        self.lines: List[str] = []
        self._log = log
        self.every = every
        self.people: Dict[str, HostedPerson] = {}
        self.executor = ThreadPoolExecutor(max_workers=max(1, len(models)), thread_name_prefix="person")
        for name, model in models.items():
            path = Path(memory_dir) / f"{name}.json" if memory_dir else None
            memory = Memory(name, path, int(self.settings["memory_lines"]))
            self.people[name] = HostedPerson(name, model, self.settings, self.nature, memory, self.log, clock)

    def log(self, line: str) -> None:
        """Keep ``line`` (the newest 2,000) and pass it to the log given."""
        self.lines.append(line)
        del self.lines[:-2000]
        if self._log is not None:
            self._log(line)

    def start(self) -> None:
        """Host every person it has a model for (``link.open``), keeping each one's ``hosted``
        message."""
        for name, person in self.people.items():
            person.hello = self.link.open(name, self.every)
            self.log(f"{name}: hosted ({person.hello.get('world', 'world')})")

    def pump(self) -> None:
        """Take in what arrived, deliver finished replies, start due calls. Never blocks."""
        for name, person in self.people.items():
            for message in self.link.poll(name):
                if message.get("type") == "hosted":
                    person.hello = message
                    continue
                person.receive(message)
            person.step(self.executor, lambda message, name=name: self.link.send(name, message))
            person.memory.save()

    def busy(self) -> bool:
        """Whether any person's model call is still running."""
        return any(p.future is not None and not p.future.done() for p in self.people.values())

    def settle(self, timeout: float = 10.0) -> None:
        """Wait for calls in flight (tests), then deliver them."""
        deadline = time.monotonic() + timeout
        while self.busy() and time.monotonic() < deadline:
            time.sleep(0.01)
        self.pump()

    def run(self, seconds: Optional[float] = None, interval: float = 0.05) -> None:
        """Pump every ``interval`` seconds, for ``seconds`` (default: until interrupted)."""
        end = None if seconds is None else time.monotonic() + seconds
        while end is None or time.monotonic() < end:
            self.pump()
            time.sleep(interval)

    def close(self) -> None:
        """Save every memory and release everyone back to their routines; calls in flight are
        dropped."""
        for person in self.people.values():
            person.memory.save(force=True)
        try:
            self.link.close()
        finally:
            self.executor.shutdown(wait=False, cancel_futures=True)


# ------------------------------------------------------------- over a socket --
class SocketLink:
    """The hosting protocol over either world's socket (one connection per person)."""

    def __init__(self, url: str, token: str, timeout: float = 15.0):
        from .realistic_client import normalize_url

        self.url = normalize_url(url)
        check_url(self.url, "world")
        self.token = token
        self.timeout = timeout
        self.sockets: Dict[str, object] = {}
        self.queues: Dict[str, Deque[Dict[str, object]]] = {}
        self.every: Dict[str, Optional[int]] = {}
        self.retry_at: Dict[str, float] = {}
        self.lock = threading.Lock()

    def open(self, name: str, every: Optional[int] = None) -> Dict[str, object]:
        """Host ``name`` on a connection of its own (``every``: ticks between perceptions) and
        start reading it on a thread; returns the ``hosted`` message. Raises PermissionError
        when the world refuses."""
        from websockets.sync.client import connect

        self.every[name] = every
        socket = connect(self.url, open_timeout=self.timeout, max_size=None, proxy=None).__enter__()
        message = {"type": "host", "name": name, "token": self.token}
        if every:
            message["every"] = int(every)
        socket.send(json.dumps(message))
        deadline = time.monotonic() + self.timeout
        while True:
            reply = json.loads(socket.recv(timeout=max(0.1, deadline - time.monotonic())))
            if reply.get("type") == "hosted":
                break
            if reply.get("type") == "error":
                socket.close()
                raise PermissionError(f"the world will not let {name} be hosted: {reply.get('error')}")
        self.sockets[name] = socket
        self.queues[name] = deque()
        threading.Thread(target=self._read, args=(name, socket), daemon=True, name=f"read-{name}").start()
        return reply

    def _read(self, name: str, socket) -> None:
        """The reading thread for ``name``: each JSON message queued for ``poll`` until the
        connection ends, then the person is marked to be hosted again in two seconds."""
        try:
            for raw in socket:
                if isinstance(raw, (bytes, bytearray)):
                    continue
                try:
                    message = json.loads(raw)
                except ValueError:
                    continue
                with self.lock:
                    self.queues[name].append(message)
        except Exception:
            pass
        with self.lock:
            if self.sockets.get(name) is socket:
                self.sockets.pop(name, None)
                self.retry_at[name] = time.monotonic() + 2.0

    def poll(self, name: str) -> List[Dict[str, object]]:
        """The messages that came for ``name`` since the last poll. A connection that dropped
        is opened again here (the world restarted, or the line dropped), its ``hosted``
        message among them; a failed try is tried again five seconds later."""
        with self.lock:
            queue = self.queues.get(name)
            out = list(queue) if queue else []
            if queue:
                queue.clear()
            gone = name not in self.sockets and name in self.retry_at
        if gone and time.monotonic() >= self.retry_at[name]:
            try:                                        # the world restarted, or the line dropped
                hello = self.open(name, self.every.get(name))
                self.retry_at.pop(name, None)
                out.append(hello)
            except Exception:
                self.retry_at[name] = time.monotonic() + 5.0
        return out

    def send(self, name: str, message: Dict[str, object]) -> None:
        """Send ``message`` for ``name``; nothing when it has no connection or the send fails
        (the reading thread notices a dropped connection)."""
        socket = self.sockets.get(name)
        if socket is None:
            return
        try:
            socket.send(json.dumps(message))
        except Exception:
            pass

    def close(self, name: Optional[str] = None) -> None:
        """Release ``name`` (default: everyone hosted) and close their connections."""
        for each in ([name] if name else list(self.sockets)):
            socket = self.sockets.pop(each, None)
            self.retry_at.pop(each, None)
            if socket is None:
                continue
            try:
                socket.send(json.dumps({"type": "release"}))
                time.sleep(0.05)
            except Exception:
                pass
            try:
                socket.close()
            except Exception:
                pass


# --------------------------------------------------------------- the command --
def token_from(explicit: Optional[str] = None) -> str:
    """The world's admin token: ``--token``, ``$WORLD_ADMIN_TOKEN``, or the owner's token file
    on this PC (the reference world's ``world/.admin-token``, the realistic world's
    ``world/realistic/.admin-token``)."""
    if explicit:
        return explicit
    if os.environ.get("WORLD_ADMIN_TOKEN"):
        return os.environ["WORLD_ADMIN_TOKEN"].strip()
    here = Path(__file__).resolve().parent
    for path in (here / ".admin-token", here / "realistic" / ".admin-token"):
        try:
            token = path.read_text().strip()
        except OSError:
            continue
        if token:
            return token
    return ""


def models_for(household: Dict[str, object], default_url: Optional[str], default_model: str,
               only: Optional[List[str]] = None, api_key: Optional[str] = None) -> Dict[str, Model]:
    """A model for each person: their own ``mind`` endpoint, else the default; people with
    neither stay on routines and templates."""
    settings = {**HOST_DEFAULTS, **dict(household.get("host", {}))}
    out: Dict[str, Model] = {}
    for card in household.get("household", []):
        name = str(card.get("name"))
        if only and name not in only:
            continue
        mind = dict(card.get("mind") or {})
        url = mind.get("url") or default_url
        if not url:
            continue
        out[name] = ChatModel(str(url), str(mind.get("model") or default_model), api_key=api_key,
                              timeout=float(settings["timeout_real_seconds"]),
                              max_tokens=int(settings["max_tokens"]), temperature=float(settings["temperature"]))
    return out


def main(argv: Optional[List[str]] = None) -> int:
    """The command line: host every person with a model (their own ``mind``, or ``--mind``) in
    the world at ``--world`` until stopped. Returns the exit status: 2 for an address off the
    home network, 1 when there is no one to host. With ``--wait``, no one to host is said once
    and waited out quietly, the household file read again every ``--wait`` seconds (the
    person-runner's container: it starts again when ./hbp gives the people minds), never a
    restart loop (docs/local-test-report.md, issue 8)."""
    parser = argparse.ArgumentParser(description="Play the people of the house with small models on the home network.")
    parser.add_argument("--world", default="ws://127.0.0.1:8800/ws", help="the world's socket (either world)")
    parser.add_argument("--household", default=None, help="the household file (default world/household.json)")
    parser.add_argument("--mind", default=None, help="default model endpoint for people without their own "
                                                       "(OpenAI-compatible base URL, e.g. http://192.168.1.40:8080/v1)")
    parser.add_argument("--model", default="local", help="default model name at that endpoint")
    parser.add_argument("--key-env", default=None, help="environment variable holding an endpoint key, if any")
    parser.add_argument("--only", default=None, help="host only these people (comma-separated names)")
    parser.add_argument("--token", default=None, help="the world's admin token (default: $WORLD_ADMIN_TOKEN or the token file)")
    parser.add_argument("--memory", default=str(Path(__file__).resolve().parent / ".people"),
                        help="where each person's memory is kept ('' for none)")
    parser.add_argument("--every", type=int, default=None, help="ticks between perceptions")
    parser.add_argument("--seconds", type=float, default=None, help="stop after this long (default: run on)")
    parser.add_argument("--wait", type=float, default=0.0,
                        help="with no one to host, wait quietly, reading the household file again every this "
                             "many seconds, instead of stopping (0: stop)")
    args = parser.parse_args(argv)
    from .people import load_household

    only = [n.strip() for n in args.only.split(",")] if args.only else None
    key = os.environ.get(args.key_env) if args.key_env else None
    said = False
    while True:
        try:
            models = models_for(load_household(args.household), args.mind, args.model, only, key)
        except IsolationError as error:
            print(f"Refused: {error}", file=sys.stderr)
            return 2
        if models:
            break
        if args.wait <= 0:
            print("No one to host: give people a 'mind' in the household file, or a default --mind.",
                  file=sys.stderr)
            return 1
        if not said:
            print(f"No one to host yet: no one in the household has a 'mind' (./hbp places the household's "
                  f"models where a machine holds them; a phone's goes in the household file). The people live "
                  f"by their routines and templates meanwhile; waiting quietly, the household file read again "
                  f"every {args.wait:g} s.", flush=True)
            said = True
        time.sleep(args.wait)
    household = load_household(args.household)
    try:
        link = SocketLink(args.world, token_from(args.token))
    except IsolationError as error:
        print(f"Refused: {error}", file=sys.stderr)
        return 2
    host = PeopleHost(link, models, household, memory_dir=args.memory or None, every=args.every,
                      log=lambda line: print(time.strftime("%H:%M:%S"), line, flush=True))
    host.start()
    print(f"Hosting {', '.join(models)} in {link.url}", flush=True)
    try:
        host.run(args.seconds)
    except KeyboardInterrupt:
        pass
    finally:
        host.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
