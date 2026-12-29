"""Aux brains: small models a device's owner runs there, relayed for the self to consult.

A phone cannot realistically run PyTorch, but llama.cpp runs a small quantized model
(a 0.5–3B model in Q4) under Termux, and on a CPU-only PC so does Ollama. Both serve a
local HTTP API. The worker's owner names each one when starting the worker::

    --aux NAME=llamacpp:http://127.0.0.1:PORT
    --aux NAME=ollama:MODEL[@http://127.0.0.1:11434]

and the worker relays ``complete`` tasks (``tasks.py``) to it: text in, text out. The
name is the allow-list — a task names an aux brain, never a URL, so the coordinator
cannot point a worker anywhere its owner did not.

**Loopback only.** The URL's host must be ``127.0.0.1``, ``::1`` or ``localhost``, and
every address it resolves to must be a loopback address; the address is resolved once,
at startup, and requests go to that address — so a worker can never become a relay to
another machine or to the internet. Requests ignore proxy settings (``http_proxy``
would otherwise send them off the device) and refuse redirects. Plain HTTP only: the
link never leaves the device.

**Bounded.** A request timeout, a maximum prompt size, a maximum number of output
tokens (a larger request is cut to it, and says so), and a maximum response size (a
larger answer is refused, not truncated).

**Shapes.** Written against the servers' documented APIs, and tested against fakes:

* llama.cpp ``llama-server``: ``POST /completion`` ``{"prompt", "n_predict",
  "temperature", "top_p", "stop"}`` → ``{"content"}``; ``GET /health`` (200 when the
  model is loaded); ``GET /props`` (``model_path``, or the older
  ``default_generation_settings.model``) for which model it serves; ``GET /v1/models``
  (``data[0].meta.n_params``) for its size, where the server reports it.
* Ollama: ``POST /api/generate`` ``{"model", "prompt", "stream": false, "options":
  {"num_predict", "temperature", "top_p", "stop", "num_thread"}}`` → ``{"response"}``;
  ``GET /api/tags`` for the models it has pulled (health: the named model is there;
  size: its ``details.parameter_size``, e.g. ``"1.5B"``).

The size is what the server says, or nothing: it is never read off a model's name.
The self uses it as one part of an innate prior over its advisors
(``brain/selfhood/body.py``).

llama.cpp's thread count is fixed when the owner starts ``llama-server`` (``-t``), so
the worker's CPU share cannot be applied per request there; Ollama is sent
``num_thread`` from the worker's ``--cpu`` share.

Standard library only: this runs on a phone with nothing else installed.
"""

from __future__ import annotations

import ipaddress
import json
import re
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from .tasks import Cancelled, Invalid, TaskError

BACKENDS = ("llamacpp", "ollama")
DEFAULT_PORTS = {"llamacpp": 8080, "ollama": 11434}
#: The only host names an aux brain may be reached at.
LOOPBACK_NAMES = ("127.0.0.1", "::1", "localhost")
#: An aux brain's name: what a task and the self call it (``<device>/<name>``).
NAME = r"[A-Za-z0-9][A-Za-z0-9._-]{0,31}"
_NAME = re.compile(NAME)
_OLLAMA_MODEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/+-]{0,199}")

TIMEOUT = 120.0                 # seconds for one completion
HEALTH_TIMEOUT = 2.0            # seconds for a health or model-info probe
MAX_PROMPT_BYTES = 32 * 1024
MAX_NEW_TOKENS = 512
MAX_RESPONSE_BYTES = 1 << 20    # the server's whole JSON answer
MAX_AUX = 8                     # aux brains one worker may declare
MAX_STOPS = 4


# ----------------------------------------------------------------- the spec
@dataclass(frozen=True)
class AuxSpec:
    """One aux brain as its owner declared it."""

    name: str
    backend: str
    host: str
    port: int
    model: str = ""         # Ollama: which pulled model

    @property
    def url(self) -> str:
        """The server's base URL, with an IPv6 address in brackets."""
        host = f"[{self.host}]" if ":" in self.host else self.host
        return f"http://{host}:{self.port}"

    def __str__(self) -> str:
        if self.backend == "ollama":
            return f"{self.name}=ollama:{self.model}@{self.url}"
        return f"{self.name}=llamacpp:{self.url}"


def parse_url(text: str, backend: str) -> Tuple[str, int]:
    """``http://127.0.0.1:PORT`` to (host, port): plain HTTP, a loopback name, a port,
    and nothing else — no user, path, query or fragment."""
    try:
        parts = urllib.parse.urlsplit(text)
        port = parts.port
    except ValueError as error:
        raise ValueError(f"aux URL {text!r}: {error}") from None
    if parts.scheme != "http":
        raise ValueError(f"aux URL {text!r}: only http:// (the link stays on this device)")
    if parts.username is not None or parts.password is not None:
        raise ValueError(f"aux URL {text!r}: no user or password")
    if parts.path not in ("", "/") or parts.query or parts.fragment:
        raise ValueError(f"aux URL {text!r}: give the server's address only, no path")
    host = (parts.hostname or "").lower()
    if host not in LOOPBACK_NAMES:
        raise ValueError(f"aux URL {text!r}: the host must be 127.0.0.1, ::1 or "
                         f"localhost — an aux brain runs on this device")
    return host, port if port is not None else DEFAULT_PORTS[backend]


def parse_aux(text: str) -> AuxSpec:
    """``NAME=llamacpp:http://127.0.0.1:PORT`` or ``NAME=ollama:MODEL[@URL]``."""
    if not isinstance(text, str):
        raise ValueError(f"aux {text!r}: expected NAME=BACKEND:...")
    name, sep, rest = text.strip().partition("=")
    if not sep or not _NAME.fullmatch(name):
        raise ValueError(f"aux {text!r}: expected NAME=llamacpp:URL or NAME=ollama:MODEL"
                         f"[@URL], NAME being letters, digits, '.', '_' or '-'")
    backend, sep, target = rest.partition(":")
    if not sep or backend not in BACKENDS:
        raise ValueError(f"aux {text!r}: the backend is llamacpp or ollama")
    if backend == "llamacpp":
        host, port = parse_url(target, backend)
        return AuxSpec(name, backend, host, port)
    model, at, url = target.rpartition("@")
    if not at or not url.startswith("http"):
        model, url = target, "http://127.0.0.1:%d" % DEFAULT_PORTS["ollama"]
    if not _OLLAMA_MODEL.fullmatch(model or ""):
        raise ValueError(f"aux {text!r}: name the Ollama model, e.g. ollama:qwen2.5:1.5b")
    host, port = parse_url(url, backend)
    return AuxSpec(name, backend, host, port, model)


def loopback_address(host: str, port: int) -> str:
    """The address ``host`` resolves to, checked to be loopback — every address it
    resolves to, so a ``localhost`` pointed elsewhere in a hosts file is refused."""
    if host not in LOOPBACK_NAMES:
        raise ValueError(f"aux host {host!r} is not 127.0.0.1, ::1 or localhost")
    try:
        found = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as error:
        raise ValueError(f"aux host {host!r} does not resolve: {error}") from None
    addresses = []
    for *_, sockaddr in found:
        address = str(sockaddr[0]).split("%")[0]
        if not ipaddress.ip_address(address).is_loopback:
            raise ValueError(f"aux host {host!r} resolves to {address}, which is not "
                             f"this device")
        addresses.append(address)
    if not addresses:
        raise ValueError(f"aux host {host!r} resolves to nothing")
    # Prefer IPv4 where both are offered: llama.cpp listens on 127.0.0.1 by default.
    return sorted(addresses, key=lambda a: ":" in a)[0]


# --------------------------------------------------------------------- HTTP
class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect is an error: following one could leave the device."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        """Refuse every redirect, so ``urllib`` raises the 3xx as an error."""
        return None


# No proxy handler entries: ``http_proxy`` in the environment must not take a request
# off the device.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())


class AuxUnavailable(TaskError):
    """The local server did not answer, or answered something unusable. Permanent: the
    task names this device's aux brain, so no other device could do it, and the self is
    better told now than after retries."""

    def __init__(self, message: str):
        super().__init__(message, permanent=True)


# ---------------------------------------------------------------- the brain
class AuxBrain:
    """One declared aux brain: its server, its bounds, and what it last said about
    itself."""

    def __init__(self, spec: Union[AuxSpec, str], *, timeout: float = TIMEOUT,
                 max_prompt_bytes: int = MAX_PROMPT_BYTES,
                 max_new_tokens: int = MAX_NEW_TOKENS,
                 max_response_bytes: int = MAX_RESPONSE_BYTES,
                 health_timeout: float = HEALTH_TIMEOUT):
        self.spec = parse_aux(spec) if isinstance(spec, str) else spec
        if self.spec.backend not in BACKENDS:
            raise ValueError(f"aux backend {self.spec.backend!r}")
        # Checked again here (an AuxSpec can be built by hand), and pinned: requests go
        # to the address resolved now, whatever the name resolves to later.
        parse_url(self.spec.url, self.spec.backend)
        self.address = loopback_address(self.spec.host, self.spec.port)
        if not 0 < timeout <= 3600:
            raise ValueError("aux timeout must be in (0, 3600] seconds")
        if not 1 <= max_new_tokens <= 4096:
            raise ValueError("aux max_new_tokens must be from 1 to 4096")
        self.timeout = float(timeout)
        self.max_prompt_bytes = int(max_prompt_bytes)
        self.max_new_tokens = int(max_new_tokens)
        self.max_response_bytes = int(max_response_bytes)
        self.health_timeout = float(health_timeout)
        self._lock = threading.Lock()
        self._state: Dict[str, object] = {"healthy": None, "model": self.spec.model or None,
                                          "detail": "not checked yet"}

    @property
    def name(self) -> str:
        """The name its owner gave it."""
        return self.spec.name

    @property
    def backend(self) -> str:
        """Which server it talks to (one of ``BACKENDS``)."""
        return self.spec.backend

    def _base(self) -> str:
        host = f"[{self.address}]" if ":" in self.address else self.address
        return f"http://{host}:{self.spec.port}"

    # ------------------------------------------------------------- requests
    def _request(self, method: str, path: str, payload: Optional[dict] = None,
                 timeout: Optional[float] = None) -> dict:
        """One JSON request to the local server, bounded in time and size."""
        timeout = self.timeout if timeout is None else timeout
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self._base() + path, data=data, method=method,
            headers={"Content-Type": "application/json", "Accept": "application/json"})
        deadline = time.monotonic() + timeout
        where = f"{self.backend} at {self.spec.host}:{self.spec.port}"
        try:
            with _OPENER.open(request, timeout=timeout) as response:
                length = response.headers.get("Content-Length")
                if length is not None and length.isdigit() and \
                        int(length) > self.max_response_bytes:
                    raise AuxUnavailable(
                        f"{where} answered {int(length):,} bytes; the limit is "
                        f"{self.max_response_bytes:,}")
                chunks, size = [], 0
                while True:
                    if time.monotonic() > deadline:
                        raise AuxUnavailable(f"{where}: no full answer within {timeout:g} s")
                    chunk = response.read(64 * 1024)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > self.max_response_bytes:
                        raise AuxUnavailable(
                            f"{where} answered more than {self.max_response_bytes:,} bytes")
                    chunks.append(chunk)
        except urllib.error.HTTPError as error:
            raise AuxUnavailable(f"{where} answered HTTP {error.code} for {path}") from None
        except (urllib.error.URLError, OSError, ValueError) as error:
            if isinstance(error, TaskError):
                raise
            reason = getattr(error, "reason", error)
            raise AuxUnavailable(f"{where} did not answer: {reason}") from None
        try:
            value = json.loads(b"".join(chunks).decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise AuxUnavailable(f"{where} did not answer JSON for {path}") from None
        if not isinstance(value, dict):
            raise AuxUnavailable(f"{where} answered {type(value).__name__}, not an object")
        return value

    def _note(self, healthy: bool, detail: str, model: Optional[str] = None,
              parameters: Optional[int] = None) -> None:
        with self._lock:
            self._state["healthy"] = healthy
            self._state["detail"] = detail[:200]
            if model:
                self._state["model"] = model[:200]
            if parameters:
                self._state["parameters"] = int(parameters)
            self._state["checked"] = round(time.time(), 1)

    # ---------------------------------------------------------- completion
    def complete(self, prompt: str, *, max_new_tokens: int = 128, temperature: float = 0.4,
                 top_p: float = 0.9, stop: Sequence[str] = (), threads: Optional[int] = None,
                 cancel: Optional[threading.Event] = None) -> Tuple[str, dict]:
        """The server's continuation of ``prompt`` and what is known about how it was
        made. ``max_new_tokens`` above this brain's limit is cut to it."""
        raw = prompt.encode("utf-8")
        if not raw:
            raise Invalid("an empty prompt")
        if len(raw) > self.max_prompt_bytes:
            raise Invalid(f"prompt of {len(raw):,} bytes exceeds this aux brain's "
                          f"{self.max_prompt_bytes:,}")
        tokens = min(int(max_new_tokens), self.max_new_tokens)
        stops = [s for s in stop][:MAX_STOPS]
        if self.backend == "llamacpp":
            path = "/completion"
            payload = {"prompt": prompt, "n_predict": tokens,
                       "temperature": float(temperature), "top_p": float(top_p),
                       "stop": stops}
            field = "content"
        else:
            path = "/api/generate"
            options = {"num_predict": tokens, "temperature": float(temperature),
                       "top_p": float(top_p)}
            if stops:
                options["stop"] = stops
            if threads:
                options["num_thread"] = int(threads)
            payload = {"model": self.spec.model, "prompt": prompt, "stream": False,
                       "options": options}
            field = "response"
        started = time.monotonic()
        try:
            answer = _interruptible(lambda: self._request("POST", path, payload),
                                    cancel, self.timeout + 5.0)
        except AuxUnavailable as error:
            self._note(False, str(error))
            raise
        text = answer.get(field)
        if not isinstance(text, str):
            self._note(False, f"no {field!r} in the answer")
            raise AuxUnavailable(f"{self.backend} answered without {field!r}")
        model = answer.get("model") if self.backend == "ollama" else None
        self._note(True, "answered", model if isinstance(model, str) else None)
        meta = {"aux": self.name, "backend": self.backend,
                "model": self.describe().get("model"), "max_new_tokens": tokens,
                "cut": tokens < int(max_new_tokens),
                "compute_seconds": round(time.monotonic() - started, 4)}
        for key in ("tokens_predicted", "eval_count"):
            if isinstance(answer.get(key), int):
                meta["tokens"] = answer[key]
        return text, meta

    # -------------------------------------------------------------- health
    def health(self) -> dict:
        """Ask the server whether it is up and what it serves; remembered for
        ``describe``."""
        try:
            if self.backend == "llamacpp":
                self._request("GET", "/health", timeout=self.health_timeout)
                model = None
                try:
                    props = self._request("GET", "/props", timeout=self.health_timeout)
                    model = props.get("model_path") or (
                        props.get("default_generation_settings") or {}).get("model")
                except AuxUnavailable:
                    pass
                if isinstance(model, str) and model:
                    model = model.replace("\\", "/").rsplit("/", 1)[-1]
                parameters = None
                try:
                    listed = self._request("GET", "/v1/models", timeout=self.health_timeout)
                    entries = listed.get("data") or []
                    meta = (entries[0] or {}).get("meta") if entries and \
                        isinstance(entries[0], dict) else None
                    if isinstance(meta, dict):
                        parameters = _count(meta.get("n_params"))
                except AuxUnavailable:
                    pass
                self._note(True, "ok", model if isinstance(model, str) else None,
                           parameters)
            else:
                tags = self._request("GET", "/api/tags", timeout=self.health_timeout)
                pulled = {}
                for entry in tags.get("models") or []:
                    if isinstance(entry, dict):
                        for key in ("name", "model"):
                            if isinstance(entry.get(key), str):
                                pulled[entry[key]] = entry
                wanted = self.spec.model
                entry = pulled.get(wanted) or pulled.get(f"{wanted}:latest")
                if entry is None:
                    self._note(False, f"Ollama has not pulled {wanted!r}")
                else:
                    details = entry.get("details") or {}
                    size = details.get("parameter_size")
                    quant = details.get("quantization_level")
                    extra = " ".join(str(x) for x in (size, quant) if x)
                    self._note(True, "ok", wanted + (f" ({extra})" if extra else ""),
                               parameter_count(size))
        except AuxUnavailable as error:
            self._note(False, str(error))
        return self.describe()

    def describe(self) -> dict:
        """What it last said about itself: name, backend, model, health and its detail,
        and its parameter count where the server reported one. Sent to the coordinator
        with the worker's capabilities."""
        with self._lock:
            state = dict(self._state)
        return {"name": self.name, "backend": self.backend, "model": state.get("model"),
                "healthy": state.get("healthy"), "detail": state.get("detail"),
                "parameters": state.get("parameters")}


_SIZE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([KMBT])\s*$", re.IGNORECASE)


def parameter_count(text) -> Optional[int]:
    """Ollama's ``parameter_size`` (``"1.5B"``, ``"494.03M"``) as a number, or None."""
    if not isinstance(text, str):
        return None
    match = _SIZE.match(text)
    if not match:
        return None
    scale = {"K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}[match.group(2).upper()]
    return _count(float(match.group(1)) * scale)


def _count(value) -> Optional[int]:
    """A plausible parameter count (1M to 10T), or None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value:
        return None
    return int(value) if 1e6 <= value <= 1e13 else None


def _interruptible(call: Callable[[], dict], cancel: Optional[threading.Event],
                   limit: float) -> dict:
    """``call()`` in a helper thread, given up when ``cancel`` is set. The request
    itself is bounded by its own timeout; an abandoned one finishes on its own."""
    if cancel is None:
        return call()
    box: Dict[str, object] = {}

    def run():
        try:
            box["value"] = call()
        except BaseException as error:        # handed to the task's thread
            box["error"] = error

    thread = threading.Thread(target=run, name="aux-request", daemon=True)
    thread.start()
    deadline = time.monotonic() + limit
    while thread.is_alive():
        if cancel.is_set():
            raise Cancelled("cancelled")
        if time.monotonic() > deadline:
            raise AuxUnavailable(f"no answer within {limit:g} s")
        thread.join(0.05)
    if "error" in box:
        raise box["error"]                    # type: ignore[misc]
    return box["value"]                       # type: ignore[return-value]


# ------------------------------------------------------------ the worker's set
class AuxBrains:
    """The aux brains one worker's owner declared, by name."""

    def __init__(self, specs: Iterable[Union[str, AuxSpec, AuxBrain]] = (), **options):
        self.brains: Dict[str, AuxBrain] = {}
        for item in specs or ():
            brain = item if isinstance(item, AuxBrain) else AuxBrain(item, **options)
            if brain.name in self.brains:
                raise ValueError(f"aux brain {brain.name!r} is declared twice")
            self.brains[brain.name] = brain
        if len(self.brains) > MAX_AUX:
            raise ValueError(f"at most {MAX_AUX} aux brains per worker")

    def __len__(self) -> int:
        return len(self.brains)

    def __contains__(self, name) -> bool:
        return name in self.brains

    def names(self) -> List[str]:
        """The declared names, sorted."""
        return sorted(self.brains)

    def get(self, name: str) -> AuxBrain:
        """The aux brain called ``name``; ``Invalid`` (a permanent task error) when this
        worker has none by that name."""
        brain = self.brains.get(name)
        if brain is None:
            raise Invalid(f"no aux brain named {name!r} on this worker")
        return brain

    def probe(self) -> List[dict]:
        """Every server's health, asked at once (each bounded by its health timeout)."""
        threads = [threading.Thread(target=brain.health, daemon=True)
                   for brain in self.brains.values()]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(HEALTH_TIMEOUT * 3)
        return self.describe()

    def describe(self) -> List[dict]:
        """Every aux brain's ``describe()``, by name."""
        return [self.brains[name].describe() for name in self.names()]
