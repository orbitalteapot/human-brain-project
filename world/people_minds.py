"""The people's minds, configured in one place: ``world/minds.json``.

Mara, Teo and Ilse talk with templates grounded in their own beliefs (``world/minds.py``,
``world/realistic/scripts/minds.gd``) unless a small language model is given to them. The
owner's small models — llama.cpp's ``llama-server`` on a phone (Termux), Ollama or LM
Studio on a PC — serve the OpenAI-compatible API, and this file says which person talks
through which::

    {
      "default": {"url": "", "model": "local"},
      "people": {
        "Mara": {"url": "http://192.168.1.31:8080/v1", "model": "qwen3-1.7b"},
        "Teo":  {"url": "http://192.168.1.32:8080/v1", "model": "qwen3-0.6b"},
        "Ilse": {"url": "http://pc-kitchen:11434/v1", "model": "qwen3:1.7b"}
      },
      "timeout": 12, "max_tokens": 90, "retry_seconds": 300
    }

``url`` is the API's base (``.../v1``: ``/chat/completions`` and ``/models`` are under it);
an empty one means templates. A person without an entry uses ``default``. ``key_env`` names
an environment variable holding a key, for a server that wants one (never the key itself).

Both worlds read it — the realistic world (``godot ... -- --server --minds world/minds.json``;
by default it reads this file when it exists) and the reference server
(``python -m world.server --minds world/minds.json``) — and ``system_check.py`` checks every
endpoint in it. **Templates when none is reachable**: every endpoint is probed when the
world starts (``GET <url>/models``); a person whose model does not answer talks with
templates, and the endpoint is tried again every ``retry_seconds``; a request that fails or
times out is answered by the template. Where things are, what is in a box and who someone
is are always answered from the person's own beliefs, never by a model.

**Isolated.** The being's world never reaches the internet: an endpoint must be on the
home network — a private, loopback or link-local address (or 100.64.0.0/10, the address
space a private overlay such as Tailscale gives the owner's own devices), or a name that
resolves only to such addresses. Any other endpoint is refused (that person talks with
templates) and ``system_check.py`` marks it red.

``world/minds.example.json`` is the template to copy; ``world/minds.json`` is git-ignored
(it names the owner's machines).
"""

from __future__ import annotations

import ipaddress
import json
import os
import socket
import threading
import urllib.parse
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .minds import LLMMind, TemplateMind

HERE = Path(__file__).resolve().parent
DEFAULT_PATH = HERE / "minds.json"
EXAMPLE_PATH = HERE / "minds.example.json"
HOUSEHOLD = ("Mara", "Teo", "Ilse")


@dataclass
class Endpoint:
    url: str = ""                       # the OpenAI-compatible base, ".../v1"
    model: str = "local"
    key_env: str = ""

    @property
    def base(self) -> str:
        url = self.url.strip().rstrip("/")
        for tail in ("/chat/completions", "/completions"):
            if url.endswith(tail):
                url = url[: -len(tail)]
        return url

    @property
    def chat(self) -> str:
        return self.base + "/chat/completions"

    @property
    def key(self) -> Optional[str]:
        return os.environ.get(self.key_env) if self.key_env else None

    def __bool__(self) -> bool:
        return self.base.startswith(("http://", "https://"))


@dataclass
class MindsConfig:
    path: Optional[Path] = None
    default: Endpoint = field(default_factory=Endpoint)
    people: Dict[str, Endpoint] = field(default_factory=dict)
    timeout: float = 12.0
    max_tokens: int = 90
    retry_seconds: float = 300.0

    @classmethod
    def load(cls, path=None) -> "MindsConfig":
        """``path``, else ``world/minds.json`` if it exists; no file: templates for all."""
        path = Path(path) if path else DEFAULT_PATH
        config = cls(path=path if path.exists() else None)
        if not path.exists():
            return config
        data = json.loads(path.read_text(encoding="utf-8"))
        config.default = _endpoint(data.get("default") or {})
        config.people = {str(name): _endpoint(spec or {})
                         for name, spec in (data.get("people") or {}).items()}
        config.timeout = float(data.get("timeout", config.timeout))
        config.max_tokens = int(data.get("max_tokens", config.max_tokens))
        config.retry_seconds = float(data.get("retry_seconds", config.retry_seconds))
        return config

    def endpoint_for(self, person: str) -> Endpoint:
        """The person's own entry (an empty ``url`` there: templates for them), else the
        default."""
        return self.people.get(person, self.default)

    def endpoints(self) -> Dict[str, Endpoint]:
        """Every person of the household (and anyone else named) with their endpoint."""
        names = list(HOUSEHOLD) + [n for n in self.people if n not in HOUSEHOLD]
        return {name: self.endpoint_for(name) for name in names}


def _endpoint(spec: Dict[str, object]) -> Endpoint:
    return Endpoint(url=str(spec.get("url", "") or ""), model=str(spec.get("model", "local") or "local"),
                    key_env=str(spec.get("key_env", "") or ""))


#: The owner's own devices over a private overlay (Tailscale and the like).
OVERLAY = ipaddress.ip_network("100.64.0.0/10")


def home_address(address: str) -> bool:
    """A private, loopback, link-local or private-overlay address."""
    try:
        ip = ipaddress.ip_address(address.split("%", 1)[0])
    except ValueError:
        return False
    if ip.version == 6 and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return bool(ip.is_private or ip.is_loopback or ip.is_link_local
                or (ip.version == 4 and ip in OVERLAY)) and not ip.is_unspecified


def home_network(url_or_host: str, resolve: bool = True) -> Tuple[bool, str]:
    """Is this on the home network? An address is checked as it is; a name must resolve,
    and only to home addresses (a name that does not resolve here is not trusted)."""
    text = (url_or_host or "").strip()
    host = urllib.parse.urlsplit(text).hostname if "://" in text else text.rsplit(":", 1)[0] \
        if text.count(":") == 1 else text.strip("[]")
    if not host:
        return False, "no host"
    if home_address(host):
        return True, f"{host} is a home-network address"
    try:
        ipaddress.ip_address(host)
        return False, f"{host} is a public address: the being's world never reaches the internet"
    except ValueError:
        pass
    if not resolve:
        return False, f"{host} is a name (not checked)"
    try:
        addresses = {info[4][0] for info in socket.getaddrinfo(host, None)}
    except OSError:
        return False, f"{host} does not resolve here"
    outside = sorted(a for a in addresses if not home_address(a))
    if outside:
        return False, (f"{host} resolves to {', '.join(outside[:2])}, outside the home network: "
                       f"the being's world never reaches the internet")
    return True, f"{host} resolves to {', '.join(sorted(addresses)[:2])} (home network)"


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
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # the owner's LAN
    try:
        with opener.open(request, timeout=timeout) as response:
            data = json.loads(response.read() or b"{}")
    except urllib.error.HTTPError as error:
        return False, f"HTTP {error.code} from {endpoint.base}/models"
    except (urllib.error.URLError, OSError, ValueError) as error:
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

    def reply(self, person, speaker, text: str) -> Optional[str]:
        mind = self._mind_of(person)
        if mind is None:
            return TemplateMind.reply(self, person, speaker, text)
        failures = mind.failures
        answer = mind.reply(person, speaker, text)
        if mind.failures > failures:                  # a failure: try it again later
            self.reachable[person.agent.name] = False
        return answer

    def poll(self, person) -> List[str]:
        mind = self.minds.get(person.agent.name)
        return mind.poll(person) if mind is not None else []

    def describe(self) -> List[str]:
        lines = []
        for name, endpoint in self.config.endpoints().items():
            if name not in self.minds:
                lines.append(f"{name}: templates")
            else:
                lines.append(f"{name}: {endpoint.model} at {endpoint.base} "
                             f"({'answering' if self.reachable.get(name) else 'unreachable: templates'})")
        return lines


def for_world(path=None, probe_now: bool = True, log=print) -> TemplateMind:
    """The minds a world's people talk with, from the one configuration."""
    config = MindsConfig.load(path)
    if not any(config.endpoints().values()):
        return TemplateMind()
    minds = PeopleMinds(config, probe_now=probe_now, log=log)
    for line in minds.describe():
        log(f"[people] {line}")
    return minds
