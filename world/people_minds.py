"""The people's minds, configured in one place: each person's ``mind`` in ``world/household.json``.

The people of the house (Marit, Tobias, Ingrid and Nora, the housemate) talk with templates
grounded in their own beliefs (``world/minds.py``, ``world/realistic/scripts/minds.gd``)
unless a small language model is given to them. The owner's small models — llama.cpp's
``llama-server`` on a phone (Termux), Ollama or LM Studio on a PC — serve the
OpenAI-compatible API, and the household file (``world/household.json``, the one file
both worlds and the person-runner read) says which person talks through which, on their
role card::

    {"name": "Marit", ..., "mind": {"url": "http://192.168.1.31:8080/v1", "model": "qwen3-1.7b"}}

``url`` is the API's base (``.../v1``: ``/chat/completions`` and ``/models`` are under it);
an empty ``mind`` means the world's own default (``--llm`` on the reference server,
``--mind`` on the realistic one), else templates. ``key_env`` names an environment
variable holding a key, for a server that wants one (never the key itself). How they are
used when they only talk is the file's ``"minds"`` section::

    "minds": {"timeout": 12, "max_tokens": 90, "retry_seconds": 300}

Both worlds read it — the realistic world (``godot ... -- --server [--household PATH]``)
and the reference server (``python -m world.server [--household PATH]``) — and
``system_check.py`` checks every endpoint in it. **Templates when none is reachable**:
every endpoint is probed when the world starts (``GET <url>/models``); a person whose
model does not answer talks with templates, and the endpoint is tried again every
``retry_seconds``; a request that fails or times out is answered by the template. Where
things are, what is in a box, who someone is and what they are (the owner's to answer,
``world/nature.py``) are never the model's to say. People who also *act* on their own
are the person-runner's (``world/people_host.py``), from the same ``mind``.

**Isolated.** The being's world never reaches the internet: an endpoint must be on the
home network (``world/home_network.py``) — a private, loopback or link-local address (or
100.64.0.0/10, the address space a private overlay such as Tailscale gives the owner's
own devices), or a name that resolves only to such addresses. Any other endpoint is
refused (that person talks with templates) and ``system_check.py`` marks it red.
"""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .home_network import OVERLAY, home_address, home_network, opener   # noqa: F401 — one implementation
from .minds import LLMMind, TemplateMind

HERE = Path(__file__).resolve().parent
#: The household file: the one place a person's model is named (``world/people.py``).
DEFAULT_PATH = HERE / "household.json"


@dataclass
class Endpoint:
    """One person's model: the OpenAI-compatible API's base ``url``, the ``model`` asked for,
    and ``key_env``, the environment variable that holds a key for a server that wants one.
    False when it has no http(s) URL: that person talks with templates."""

    url: str = ""                       # the OpenAI-compatible base, ".../v1"
    model: str = "local"
    key_env: str = ""

    @property
    def base(self) -> str:
        """The API's base (``.../v1``): the URL without a trailing slash, or a
        ``/chat/completions`` or ``/completions`` given by mistake."""
        url = self.url.strip().rstrip("/")
        for tail in ("/chat/completions", "/completions"):
            if url.endswith(tail):
                url = url[: -len(tail)]
        return url

    @property
    def chat(self) -> str:
        """The chat completions address under the base."""
        return self.base + "/chat/completions"

    @property
    def key(self) -> Optional[str]:
        """The key from the environment variable ``key_env``, or None."""
        return os.environ.get(self.key_env) if self.key_env else None

    def __bool__(self) -> bool:
        return self.base.startswith(("http://", "https://"))


@dataclass
class MindsConfig:
    """The people's minds as the household file sets them: each person's own endpoint
    (``people``), the world's default for the rest, everyone on a role card (``household``),
    and the ``"minds"`` settings (a request's timeout and length, and how long until an
    endpoint that did not answer is tried again)."""

    path: Optional[Path] = None
    default: Endpoint = field(default_factory=Endpoint)     # the world's --llm / --mind
    people: Dict[str, Endpoint] = field(default_factory=dict)
    household: List[str] = field(default_factory=list)      # everyone on a role card
    timeout: float = 12.0
    max_tokens: int = 90
    retry_seconds: float = 300.0

    @classmethod
    def load(cls, path=None, default: Optional[Endpoint] = None) -> "MindsConfig":
        """The household file at ``path`` (``world/household.json`` by default): each
        person's ``mind``, and the ``"minds"`` settings. ``default``: the endpoint for a
        person without one of their own (the world's ``--llm``/``--mind``). No file:
        templates for all."""
        path = Path(path) if path else DEFAULT_PATH
        config = cls(path=path if path.exists() else None, default=default or Endpoint())
        if not path.exists():
            return config
        data = json.loads(path.read_text(encoding="utf-8"))
        for card in data.get("household") or []:
            if not isinstance(card, dict) or not card.get("name"):
                continue
            name = str(card["name"])
            config.household.append(name)
            mind = card.get("mind") or {}
            if isinstance(mind, dict) and str(mind.get("url", "") or "").strip():
                config.people[name] = _endpoint(mind)
        settings = data.get("minds") or {}
        config.timeout = float(settings.get("timeout", config.timeout))
        config.max_tokens = int(settings.get("max_tokens", config.max_tokens))
        config.retry_seconds = float(settings.get("retry_seconds", config.retry_seconds))
        return config

    def endpoint_for(self, person: str) -> Endpoint:
        """The person's own ``mind``, else the default (empty: templates for them)."""
        return self.people.get(person, self.default)

    def endpoints(self) -> Dict[str, Endpoint]:
        """Every person of the household with their endpoint."""
        names = list(self.household) + [n for n in self.people if n not in self.household]
        return {name: self.endpoint_for(name) for name in names}


def _endpoint(spec: Dict[str, object]) -> Endpoint:
    return Endpoint(url=str(spec.get("url", "") or ""), model=str(spec.get("model", "local") or "local"),
                    key_env=str(spec.get("key_env", "") or ""))


def probe(endpoint: Endpoint, timeout: float = 3.0) -> Tuple[bool, str]:
    """Does the endpoint answer? ``GET <base>/models`` — llama-server, Ollama, vLLM and LM
    Studio all serve it. Returns (reachable, what it serves or why not)."""
    if not endpoint:
        return False, "no url (templates)"
    home, why = home_network(endpoint.base)
    if not home:
        return False, f"refused: {why}"
    request = urllib.request.Request(endpoint.base + "/models")
    if endpoint.key:
        request.add_header("Authorization", f"Bearer {endpoint.key}")
    try:                              # the owner's LAN: no proxies, no redirects
        with opener().open(request, timeout=timeout) as response:
            data = json.loads(response.read() or b"{}")
    except urllib.error.HTTPError as error:
        return False, f"HTTP {error.code} from {endpoint.base}/models"
    except (urllib.error.URLError, OSError, ValueError) as error:   # IsolationError too
        return False, f"{endpoint.base} unreachable: {getattr(error, 'reason', error)}"
    served = [str(m.get("id", "")) for m in (data.get("data") or []) if isinstance(m, dict)]
    if served and endpoint.model not in ("", "local") and endpoint.model not in served:
        return True, f"answers, but serves {', '.join(served[:3])} (not {endpoint.model}; it is asked anyway)"
    return True, "serves " + (", ".join(served[:3]) if served else "a model")


def status(config: MindsConfig, timeout: float = 3.0) -> Dict[str, Tuple[str, str]]:
    """Per person: ("model" | "templates", detail) — what ``system_check.py`` prints."""
    out = {}
    for name, endpoint in config.endpoints().items():
        if not endpoint:
            out[name] = ("templates", "no model configured")
            continue
        ok, detail = probe(endpoint, timeout)
        out[name] = ("model" if ok else "templates",
                     f"{endpoint.model} at {endpoint.base}: {detail}")
    return out


class PeopleMinds(TemplateMind):
    """Each person's own mind: their endpoint's model when it answers, else templates —
    and the endpoint tried again every ``retry_seconds`` while it does not."""

    def __init__(self, config: MindsConfig, probe_now: bool = True,
                 log=print):
        self.config = config
        self.log = log
        self.minds: Dict[str, LLMMind] = {}
        self.reachable: Dict[str, bool] = {}
        self.checked: Dict[str, float] = {}
        self.failures_seen: Dict[str, int] = {}       # each model's failures already acted on
        self._lock = threading.Lock()
        for name, endpoint in config.endpoints().items():
            if not endpoint:
                continue
            home, why = home_network(endpoint.base)
            if not home:                       # isolated: never a model outside the home
                self.log(f"[people] {name}: talks with templates ({why})")
                continue
            self.minds[name] = LLMMind(url=endpoint.chat, model=endpoint.model,
                                       api_key=endpoint.key, timeout=config.timeout,
                                       max_tokens=config.max_tokens)
            if probe_now:
                self._probe(name, endpoint)

    def _probe(self, name: str, endpoint: Endpoint) -> bool:
        ok, detail = probe(endpoint, timeout=min(self.config.timeout, 5.0))
        with self._lock:
            was = self.reachable.get(name)
            self.reachable[name] = ok
            self.checked[name] = time.monotonic()
        if was != ok:
            self.log(f"[people] {name}: " + (f"talks through {endpoint.model} ({detail})" if ok
                                            else f"talks with templates ({detail})"))
        return ok

    def _mind_of(self, person) -> Optional[LLMMind]:
        name = person.agent.name
        mind = self.minds.get(name)
        if mind is None:
            return None
        if not self.reachable.get(name):
            if time.monotonic() - self.checked.get(name, 0.0) >= self.config.retry_seconds:
                endpoint = self.config.endpoint_for(name)
                threading.Thread(target=self._probe, args=(name, endpoint), daemon=True).start()
                self.checked[name] = time.monotonic()
            return None
        return mind

    def _failed(self, name: str, mind: LLMMind) -> bool:
        """Whether a call to ``name``'s model failed since this was last asked. A model is
        asked on a thread and fails there, after ``reply`` has returned, so this is asked each
        tick (``poll``) and before each line: a failure sets the model aside (templates) until
        a probe ``retry_seconds`` from now finds it answering."""
        with self._lock:
            if mind.failures <= self.failures_seen.get(name, 0):
                return False
            self.failures_seen[name] = mind.failures
            self.reachable[name] = False
            self.checked[name] = time.monotonic()
        return True

    def reply(self, person, speaker, text: str) -> Optional[str]:
        """``person``'s answer to ``text`` from ``speaker``: through their model while it
        answers, else the template's."""
        mind = self._mind_of(person)
        if mind is None or self._failed(person.agent.name, mind):
            return TemplateMind.reply(self, person, speaker, text)
        return mind.reply(person, speaker, text)

    def poll(self, person) -> List[str]:
        """The lines ``person``'s model has said since it was last asked (it answers on a
        thread; a call that failed gives the template's line); none for a person without a
        model."""
        mind = self.minds.get(person.agent.name)
        if mind is None:
            return []
        lines = mind.poll(person)
        self._failed(person.agent.name, mind)
        return lines

    def describe(self) -> List[str]:
        """One line a person: templates, or their model, where it is and whether it answers."""
        lines = []
        for name, endpoint in self.config.endpoints().items():
            if name not in self.minds:
                lines.append(f"{name}: templates")
            else:
                lines.append(f"{name}: {endpoint.model} at {endpoint.base} "
                             f"({'answering' if self.reachable.get(name) else 'unreachable: templates'})")
        return lines


def for_world(path=None, probe_now: bool = True, log=print, default: str = "",
              default_model: str = "local") -> TemplateMind:
    """The minds a world's people talk with, from the household file (``path``; default
    ``world/household.json``); ``default``: the world's own endpoint for a person whose
    card names none (``--llm``)."""
    config = MindsConfig.load(path, default=Endpoint(url=default or "", model=default_model or "local"))
    if not any(config.endpoints().values()):
        return TemplateMind()
    minds = PeopleMinds(config, probe_now=probe_now, log=log)
    for line in minds.describe():
        log(f"[people] {line}")
    return minds
