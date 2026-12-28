"""Who writes its code changes when the owner's code writer is not there: its home advisor, small changes only.

The night's ``code`` means (``brain/agency/improve.py``) asks a writer for the change it decided on, and puts
what comes back to the self-change gate (``brain/guard/gatekeeper.py``), which keeps it only if the whole test
suite passes, contained. The owner's writer is a Claude model through the Anthropic API, on the gateway PC
(``world/code_writer.py``, reached through ``world/code_relay.py``): it needs the owner's API key, which a first
deployment does not have. Without any writer self-change cannot happen at all. Where the advisor runs beside
the life (docs/advisor.md: a large open model under llama.cpp's own server, on the advisor's own network, with
no route out), this asks it instead, through the same requests, the same checks and the same gate:

* **The same shapes.** ``choose`` (which files) and ``write`` (those files, whole), checked by
  ``world.code_writer``'s own ``check_request`` before they are asked and ``check_patch`` after: only code and
  text paths that are not protected, every size within its limit. The answer must be the same JSON (the
  server is asked for it by schema: llama.cpp's ``response_format``); anything else is refused.
* **Small changes.** The advisor's server holds one conversation of ``context`` tokens (8,192), so only files
  small enough for the request, the file and its whole new copy to fit are offered and sent (``MAX_FILE_CHARS``);
  a larger one is refused, said so.
* **Within the night.** At most ``REQUESTS`` requests a night (a change takes two), each given at most the
  seconds the night has left for it; on a night the advisor yields its memory to the night's training
  (``/run/hbp-advisor/yield``) it is not asked, and says why.
* **Nothing leaves the house.** The advisor's network has no route out; the URL must be on the home network
  (``world.home_network``), asked through its opener (no proxy, no redirect).

The owner's code writer, where the relay reaches one that is set up, is always asked first
(``EitherWriter``). ``./hbp`` gives the life this as ``--home-writer advisor:http://advisor:8090`` where the
advisor runs beside it (``./hbp code-writer --no-home`` turns it off). Standard library only.
"""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .code_writer import (CHOOSE_SCHEMA, MIN_SECONDS, PATCH_SCHEMA, Refused, check_patch, check_request, night_key,
                          refusal, system_prompt, user_message)

#: The advisor's server's conversation, in tokens (brain/machines.py ADVISOR_CONTEXT), and what a request may
#: take of it: the prompt, the files and the answer, estimated at three characters a token.
CONTEXT = 8192
CHARS_PER_TOKEN = 3.0
#: The largest file it is offered or sent, in characters: the file and its whole new copy fit beside the prompt.
MAX_FILE_CHARS = 7000
#: The answer's room for ``choose``, in tokens.
CHOOSE_TOKENS = 400
#: Requests a night at most (a change takes two: the files chosen, then written).
REQUESTS = 6
#: The longest one request is given, in seconds.
MAX_SECONDS = 1800.0
#: The most of a response read, in bytes.
MAX_RESPONSE = 4 << 20
#: Where the life is told the advisor yields its memory for the night (brain/night_teacher.py).
YIELD_FILE = "/run/hbp-advisor/yield"


def _tokens(text: str) -> int:
    """A request's tokens, estimated on the high side."""
    return int(len(text) / CHARS_PER_TOKEN) + 16


class HomeWriter:
    """The advisor as the writer of its code changes (the module docstring): ``status``, ``present``,
    ``unavailable``, ``choose`` and ``write``, as ``world.code_relay.CodeWriterClient`` answers them.
    ``repo``: the life's code, where the sizes of the files it may be offered are read; ``call``: the
    server's chat request in place of HTTP (tests); ``clock``: wall time, for the night's count."""

    name = "the home advisor"

    def __init__(self, url: str, repo: Optional[Path] = None, context: int = CONTEXT,
                 call: Optional[Callable[[Dict[str, Any], float], Dict[str, Any]]] = None,
                 clock: Callable[[], float] = time.time, yield_file: str = YIELD_FILE):
        from .home_network import check_url, opener

        self.url = check_url(str(url).rstrip("/"), "the home advisor")
        self.repo = Path(repo) if repo is not None else None
        self.context = int(context)
        self.clock = clock
        self.yield_file = yield_file
        self._call = call
        self._opener = None if call is not None else opener()
        self._lock = threading.Lock()
        self._used: Dict[str, int] = {}
        self._health: Tuple[float, str] = (float("-inf"), "")

    # -------------------------------------------------------------- the server
    def _request(self, path: str, body: Optional[Dict[str, Any]], seconds: float) -> Dict[str, Any]:
        """``GET`` (or ``POST`` with ``body``) ``path`` on the server; its JSON, or ``Refused``."""
        if self._call is not None:
            return self._call(dict(body or {}, path=path), seconds)
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(self.url + path, data=data, method="GET" if body is None else "POST",
                                         headers={"Content-Type": "application/json"})
        try:
            with self._opener.open(request, timeout=seconds) as response:
                raw = response.read(MAX_RESPONSE + 1)
        except urllib.error.HTTPError as error:
            raise Refused(f"the home advisor answered {error.code}", "unavailable") from None
        except (urllib.error.URLError, OSError, ValueError) as error:
            raise Refused(f"the home advisor could not be reached ({getattr(error, 'reason', error)})",
                          "unavailable") from None
        if len(raw) > MAX_RESPONSE:
            raise Refused("the home advisor's answer was too long to read", "answer")
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise Refused("the home advisor's answer was not JSON", "answer") from None

    def _asleep(self) -> str:
        """Why the advisor is not asked tonight: it yields its memory to the night's training; "" else."""
        return ("the home advisor yields its memory to the night's training tonight"
                if self.yield_file and os.path.exists(self.yield_file) else "")

    def _healthy(self) -> str:
        """"" when the server answers its health, else why (asked at most once a minute)."""
        at, said = self._health
        if time.monotonic() - at < 60.0:
            return said
        try:
            self._request("/health", None, 5.0)
            said = ""
        except Refused as error:
            said = error.reason
        self._health = (time.monotonic(), said)
        return said

    # -------------------------------------------------------------- what the night asks
    def status(self) -> Dict[str, Any]:
        """What it is now: reachable or why not, the night's requests used of ``REQUESTS``."""
        why = self._asleep() or self._healthy()
        night = night_key(self.clock())
        return {"writer": self.name, "reachable": not why, "configured": True, "open": True, "why": why,
                "requests": REQUESTS, "tonight": self._used.get(night, 0), "night": night}

    def present(self) -> bool:
        """Whether it can be asked now."""
        return not self.unavailable()

    def unavailable(self) -> str:
        """Why it cannot write a change now ("" when it can)."""
        why = self._asleep() or self._healthy()
        if why:
            return f"the home advisor cannot write code now: {why}"
        used = self._used.get(night_key(self.clock()), 0)
        if REQUESTS - used < 2:
            return f"the home advisor has written all it may tonight ({used} of {REQUESTS} requests: a change takes two)"
        return ""

    def _small(self, path: str) -> bool:
        """Whether a file of the life's code is small enough to offer (``MAX_FILE_CHARS``)."""
        if self.repo is None:
            return True
        try:
            return (self.repo / path).stat().st_size <= MAX_FILE_CHARS
        except OSError:
            return False

    def choose(self, weakness: str, tests: str, catalogue: List[Dict[str, str]], seconds: float) -> Dict[str, Any]:
        """Which files a change for ``weakness`` needs, from the small ones of ``catalogue`` (as many as the
        conversation holds); a refusal otherwise."""
        listed = [item for item in catalogue if self._small(str(item.get("path") or ""))]
        room = self.context - _tokens(system_prompt()) - _tokens(weakness) - CHOOSE_TOKENS - 64
        tests = tests[: max(0, int(room * CHARS_PER_TOKEN / 4))]
        room -= _tokens(tests)
        kept = []
        for item in listed:
            cost = _tokens(f"- {item['path']}: {item.get('summary') or ''}")
            if cost > room:
                break
            kept.append({"path": item["path"], "summary": str(item.get("summary") or "")})
            room -= cost
        if not kept:
            return refusal("no file it may change is small enough for the home advisor to rewrite", "size")
        return self._ask("choose", {"weakness": weakness, "tests": tests, "catalogue": kept, "seconds": seconds},
                         CHOOSE_TOKENS)

    def write(self, weakness: str, tests: str, files: List[Dict[str, str]], seconds: float) -> Dict[str, Any]:
        """The change to ``files`` (whole), if they and their new copies fit the conversation; a refusal
        otherwise."""
        sent = sum(len(f.get("content") or "") for f in files)
        if any(len(f.get("content") or "") > MAX_FILE_CHARS for f in files):
            return refusal(f"a file is larger than the home advisor can rewrite ({MAX_FILE_CHARS:,} characters)",
                           "size")
        answer = int(sent / CHARS_PER_TOKEN * 1.25) + 300
        room = self.context - _tokens(system_prompt()) - _tokens(weakness) - int(sent / CHARS_PER_TOKEN) - \
            16 * len(files) - answer
        if room < 0:
            return refusal("the files and their new copies do not fit the home advisor's conversation", "size")
        tests = tests[: int(room * CHARS_PER_TOKEN)]
        return self._ask("write", {"weakness": weakness, "tests": tests, "files": files, "seconds": seconds}, answer)

    def _ask(self, op: str, request: Dict[str, Any], max_tokens: int) -> Dict[str, Any]:
        """One request: checked as the owner's code writer checks it, asked for its schema's JSON, the
        answer checked; counted in the night's requests. A refusal for anything that fails."""
        try:
            asked = check_request(op, request)
        except Refused as error:
            return refusal(error.reason, error.code)
        why = self.unavailable()
        if why:
            return refusal(why, "unavailable")
        night = night_key(self.clock())
        with self._lock:
            self._used[night] = self._used.get(night, 0) + 1
        seconds = min(max(float(asked.get("seconds") or MAX_SECONDS), MIN_SECONDS), MAX_SECONDS)
        schema = CHOOSE_SCHEMA if op == "choose" else PATCH_SCHEMA
        body = {"messages": [{"role": "system", "content": system_prompt()},
                             {"role": "user", "content": user_message(asked)}],
                "max_tokens": int(max_tokens), "temperature": 0.2, "stream": False,
                "response_format": {"type": "json_schema", "json_schema": {"name": op, "schema": schema}}}
        try:
            said = self._request("/v1/chat/completions", body, seconds)
            text = str(((said.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
            answer = check_patch(op, json.loads(text), asked)
        except Refused as error:
            return refusal(error.reason, error.code)
        except (ValueError, AttributeError, IndexError, TypeError):
            return refusal("the home advisor's answer was not the JSON asked for", "answer")
        return dict(answer, writer=self.name)


class EitherWriter:
    """The owner's code writer where it can write now, else the home advisor (``HomeWriter``): the night asks
    one writer, and this is it. Each change is written whole by one of them (the one that chose its files)."""

    def __init__(self, first, second):
        self.first, self.second = first, second
        self._chosen = None

    def _now(self):
        """The writer to ask now: the owner's where it is there, else the home advisor where it is."""
        if self.first is not None and self.first.present():
            return self.first
        if self.second is not None and self.second.present():
            return self.second
        return None

    def present(self) -> bool:
        """Whether either can be asked."""
        return self._now() is not None

    def status(self) -> Dict[str, Any]:
        """The status of the one that would be asked now (else the owner's)."""
        writer = self._now() or self.first or self.second
        return writer.status() if writer is not None else {}

    def unavailable(self) -> str:
        """"" when one can write now, else why neither can."""
        writer = self._now()
        if writer is not None:
            return writer.unavailable()
        reasons = [w.unavailable() for w in (self.first, self.second) if w is not None]
        return "; ".join(r for r in reasons if r) or "no writer of its code changes is set up"

    def choose(self, *args, **kwargs) -> Dict[str, Any]:
        """The files, asked of the writer there is now (kept for the write that follows)."""
        self._chosen = self._now()
        if self._chosen is None:
            return refusal(self.unavailable(), "unavailable")
        return self._chosen.choose(*args, **kwargs)

    def write(self, *args, **kwargs) -> Dict[str, Any]:
        """The change, asked of the writer that chose its files."""
        writer, self._chosen = self._chosen or self._now(), None
        if writer is None:
            return refusal(self.unavailable(), "unavailable")
        return writer.write(*args, **kwargs)
