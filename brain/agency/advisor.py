"""Its advisor: a large open model at home, asked only when its own policy chooses to consult.

The owner wanted extremely capable helpers, controlled by the main brain. This is one: a large
open model (``brain/machines.py`` ``ADVISOR``: Qwen3.5-35B-A3B, in llama.cpp's 4-bit k-quant)
served by llama.cpp's own server beside the life (docs/advisor.md). It is an *instrument* of the
self (``brain/agency/mind.py``), held as one of its consultants, and nothing more:

* **The being decides when.** It is asked only under a ``consult`` its policy chose, and only
  if its advisors' standing (``Advisors``) makes it the one asked; nothing else in the life
  calls ``submit``. Every call is on the Mind's instrument log with purpose ``consult``, and
  ``InstrumentAudit`` counts ``submit`` as a borrowed model being asked, so ``who_decides``
  (``brain/eval/selfhood.py``) checks that each one was licensed by a chosen consult.
* **The being decides what.** The advisor is sent the question the Mind composed and a fixed
  instruction (``ROLE``), nothing else: not the conversation, not its memory, not its state,
  no tools (llama.cpp's server runs with none; the request carries none), so it can neither
  look anything up nor do anything. It is a server: it cannot begin anything; it answers the
  question it was sent.
* **Its answer is the advisor's.** It arrives later, on the life's own thread (``collect``,
  through ``Mind.take_advice``), as words the being perceives marked as the advisor's
  (``advisor: ...``, never ``me: ...``), kept in its memory as something it was *told*
  (``source="told"``). It is never said for it: what the being does with it (say something,
  ask more, ignore it) is its own policy's. Its effect on the being's confidence is credited
  to the advisor and to the consult that asked, the same signal every advisor is judged by.
* **It never holds the life up.** A question is asked on a thread of its own, one at a time;
  the world's tick (in lockstep, the being's thinking) never waits for it: it answers in wall
  time, as the household's models do. Asked while it is still answering, it is not
  consultable; down, slow (``TIMEOUT``) or refusing, the consult says it is unavailable, the
  being perceives that, and its life goes on; after a failure it is not asked again for
  ``RETRY_SECONDS``.
* **Every consultation is recorded**: an ``advice`` row in the research record
  (``brain/research/record.py``) when its answer (or its failure) is taken in: ``asked`` (when),
  ``answered``, ``seconds``, the question as ``text`` and the answer as ``reply`` (both sealed as
  every person's words are, so governance can forget them), ``reason`` when it did not answer,
  the ``tokens`` it read and wrote and the ``model``.

Standard library only: the server's own HTTP API (OpenAI-compatible ``/v1/chat/completions``,
``/health``, ``/v1/models``, llama.cpp's README at its ``release``), through
``world.home_network``'s opener (no proxy, no redirect, home addresses only).
"""

from __future__ import annotations

import json
import math
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Tuple

#: What the advisor is told it is, before the question: the whole of what it is given.
ROLE = ("You are an advisor to a developing mind that is learning about the world. It asks you one "
        "question at a time; you see nothing else of it. Answer that question accurately and plainly, "
        "in a few sentences. If you are unsure, say so. You cannot act, look anything up or speak to "
        "anyone else: your answer is advice the mind may use or ignore.")
#: The longest it is given to answer, in seconds of wall time (a typical answer is ~15 s on the
#: owner's PC: ``brain/growth/speed.py`` ``advisor_speed``).
TIMEOUT = 180.0
#: How long it is not asked again after it did not answer, in seconds.
RETRY_SECONDS = 60.0
#: The most it writes for one answer, in tokens, and the most of a question it is sent.
MAX_TOKENS = 320
MAX_QUESTION_CHARS = 2000
#: The most of an answer kept (characters), and of its server's whole response (bytes).
MAX_ANSWER_CHARS = 4000
MAX_RESPONSE_BYTES = 1 << 20
#: Sampling, as the Mind's other consultants are asked (``Instruments._generate``).
TEMPERATURE, TOP_P = 0.4, 0.9
#: What the self calls it (its consultants' names: ``build.consultant_name``).
NAME = "advisor"



def _asleep() -> str:
    """Why the advisor is asleep tonight ("" when it is not): it yielded its memory to the night's
    training (``night_teacher.advisor_asleep``)."""
    from ..night_teacher import advisor_asleep

    return advisor_asleep()

class AdvisorUnavailable(RuntimeError):
    """Its server did not answer, or answered something unusable: the words say why."""


def check_url(url: str) -> str:
    """The server's base URL, checked: plain ``http://HOST:PORT`` with nothing else (no user,
    path, query). Where the host is is checked as each connection is made (home addresses only:
    ``world.home_network.opener``). ValueError otherwise."""
    parts = urllib.parse.urlsplit(str(url or "").strip())
    if parts.scheme != "http" or not parts.hostname:
        raise ValueError(f"advisor URL {url!r}: give http://HOST:PORT (its own network, never the internet)")
    if parts.username is not None or parts.password is not None or parts.path not in ("", "/") \
            or parts.query or parts.fragment:
        raise ValueError(f"advisor URL {url!r}: the server's address only (no user, path or query)")
    try:
        port = parts.port
    except ValueError as error:
        raise ValueError(f"advisor URL {url!r}: {error}") from None
    host = f"[{parts.hostname}]" if ":" in parts.hostname else parts.hostname
    return f"http://{host}:{port or 8090}"


# ------------------------------------------------------------------ the server
class LlamaServer:
    """llama.cpp's ``llama-server`` at ``url``: its health, what model it serves, and one
    question asked of it (the OpenAI-compatible chat endpoint, with no tools)."""

    def __init__(self, url: str, timeout: float = TIMEOUT, max_tokens: int = MAX_TOKENS):
        from world.home_network import opener

        self.url = check_url(url)
        self.timeout = float(timeout)
        self.max_tokens = int(max_tokens)
        self._opener = opener()

    def _call(self, path: str, body: Optional[Dict[str, Any]] = None, timeout: Optional[float] = None) -> Any:
        """``GET`` (or ``POST`` with ``body`` as JSON) ``path``; its JSON. AdvisorUnavailable
        for anything but a 200 with JSON of at most ``MAX_RESPONSE_BYTES``."""
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(self.url + path, data=data, method="GET" if body is None else "POST",
                                         headers={"Content-Type": "application/json"})
        try:
            with self._opener.open(request, timeout=self.timeout if timeout is None else timeout) as response:
                raw = response.read(MAX_RESPONSE_BYTES + 1)
        except urllib.error.HTTPError as error:
            raise AdvisorUnavailable(f"its server answered {error.code}"
                                     + (" (still loading its model)" if error.code == 503 else "")) from None
        except (urllib.error.URLError, OSError, ValueError) as error:
            reason = getattr(error, "reason", error)
            if isinstance(reason, TimeoutError) or "timed out" in str(reason):
                raise AdvisorUnavailable(f"it did not answer within {timeout or self.timeout:g} s") from None
            raise AdvisorUnavailable(f"its server could not be reached ({reason})") from None
        if len(raw) > MAX_RESPONSE_BYTES:
            raise AdvisorUnavailable("its answer was too long to read")
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise AdvisorUnavailable("its server's answer was not JSON") from None

    def healthy(self, timeout: float = 3.0) -> Tuple[bool, str]:
        """Whether its server has its model loaded and answers (``GET /health``), and why not."""
        try:
            self._call("/health", timeout=timeout)
        except AdvisorUnavailable as error:
            return False, str(error)
        return True, ""

    def model(self, timeout: float = 3.0) -> Dict[str, Any]:
        """What it serves (``GET /v1/models``): ``id`` and, where the server says, ``parameters``;
        {} when it does not answer."""
        try:
            listed = self._call("/v1/models", timeout=timeout)
        except AdvisorUnavailable:
            return {}
        first = ((listed or {}).get("data") or [{}])[0] if isinstance(listed, dict) else {}
        meta = first.get("meta") or {}
        out = {"id": str(first.get("id") or "")}
        if isinstance(meta.get("n_params"), (int, float)) and meta["n_params"] > 0:
            out["parameters"] = int(meta["n_params"])
        return out

    def ask(self, question: str) -> Dict[str, Any]:
        """The question asked (``ROLE``, then the question, and nothing else); its answer's
        ``text``, ``tokens`` (read and written, as the server counts them) and ``seconds``."""
        body = {"messages": [{"role": "system", "content": ROLE},
                             {"role": "user", "content": str(question)[:MAX_QUESTION_CHARS]}],
                "max_tokens": self.max_tokens, "temperature": TEMPERATURE, "top_p": TOP_P, "stream": False}
        began = time.monotonic()
        answer = self._call("/v1/chat/completions", body)
        try:
            text = str(answer["choices"][0]["message"]["content"] or "")
        except (KeyError, IndexError, TypeError):
            raise AdvisorUnavailable("its server's answer had no message") from None
        usage = answer.get("usage") or {}
        return {"text": " ".join(text.split())[:MAX_ANSWER_CHARS],
                "tokens": {"read": int(usage.get("prompt_tokens") or 0), "written": int(usage.get("completion_tokens") or 0)},
                "seconds": time.monotonic() - began}


# ------------------------------------------------------------------ the instrument
class Advisor:
    """The life's side of its advisor: a consultant of its Mind that answers later.

    ``submit`` (the Mind's ``consult``, nothing else) asks the server on a thread of its own and
    says at once whether the question went; ``collect`` (the life's thread: ``Mind.take_advice``)
    takes in what came back, writing its ``advice`` row. ``available`` is False while it is
    answering, and for ``RETRY_SECONDS`` after it did not answer: the Mind does not offer it to
    its policy then. ``research``: the record's capture (``advice`` rows); ``log``: where its
    words to the owner go."""

    asynchronous = True

    def __init__(self, server: LlamaServer, research=None, name: str = NAME,
                 clock: Callable[[], float] = time.monotonic, log: Callable[[str], None] = print):
        self.server = server
        self.research = research
        self.advisor_name = name
        self.clock = clock
        self.log = log
        self.tick: Optional[int] = None
        self.waiting: Optional[Dict[str, Any]] = None
        self.asked = 0                         # questions sent, ever (one per licensed consult)
        self.answered = 0
        self.failed_at = -math.inf
        self.reason = ""                       # why it last did not answer
        self.reported: Dict[str, Any] = {}     # what its server said of itself; its last answer's seconds
        self._back: List[Dict[str, Any]] = []
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

    @property
    def busy(self) -> bool:
        """Whether a question is under way (one at a time)."""
        return self.waiting is not None

    @property
    def available(self) -> bool:
        """Whether its policy may consult it now: not answering, not failed lately, and not asleep
        (a night it yields its memory to the night's training: ``brain/night_teacher.py``)."""
        return not self.busy and self.clock() - self.failed_at >= RETRY_SECONDS and not _asleep()

    def unavailable_reason(self) -> str:
        """Why it may not be consulted now, in words ("" when it may)."""
        asleep = _asleep()
        if asleep:
            return asleep
        if self.busy:
            return "it is still answering the last question"
        if self.clock() - self.failed_at < RETRY_SECONDS:
            return f"it did not answer lately ({self.reason})"
        return ""

    def prior(self) -> Optional[Tuple[float, str]]:
        """An innate prior from what its server says it is (``Advisors.instinct``): its size on
        the body's scale (0.3B to 70B parameters, log), or None when the server says nothing."""
        model = self.server.model()
        if model.get("id"):
            self.reported["model"] = model["id"]
        count = model.get("parameters")
        if not count:
            return None
        self.reported["parameters"] = count
        score = min(max(math.log(count / 3e8) / math.log(7e10 / 3e8), 0.0), 1.0)
        return round(score, 4), f"{count / 1e9:.0f}B parameters, as its server reports"

    # -------------------------------------------------------------- asking
    def submit(self, question: str) -> Dict[str, Any]:
        """Ask ``question`` on a thread of its own (the Mind's ``consult`` alone calls this). What
        it says at once: ``{"pending": True}``, or ``{"unavailable": why}`` when it is answering
        another or did not answer lately (that refusal is written as its row now)."""
        question = " ".join(str(question or "").split())
        why = self.unavailable_reason() or ("there is nothing to ask" if not question else "")
        if why:
            self._row({"question": question, "asked_at": time.time(), "answered": False, "reason": why,
                       "seconds": 0.0})
            return {"unavailable": why}
        job = {"question": question, "asked_at": time.time(), "began": self.clock()}
        self.waiting = job
        self.asked += 1
        thread = threading.Thread(target=self._ask, args=(job,), name="advisor", daemon=True)
        self._thread = thread
        thread.start()
        return {"pending": True}

    def _ask(self, job: Dict[str, Any]) -> None:
        """The server's call, off the life's thread; what came back waits to be taken in."""
        try:
            got = self.server.ask(job["question"])
            job.update(answered=bool(got["text"]), answer=got["text"], tokens=got["tokens"],
                       reason="" if got["text"] else "it answered nothing")
        except AdvisorUnavailable as error:
            job.update(answered=False, answer="", reason=str(error))
        except Exception as error:  # noqa: BLE001 — anything else is an advisor that did not answer
            job.update(answered=False, answer="", reason=f"{type(error).__name__}: {error}")
        job["seconds"] = self.clock() - job["began"]
        with self._lock:
            self._back.append(job)

    # -------------------------------------------------------------- answers
    def collect(self) -> List[Dict[str, Any]]:
        """Take in what came back since (on the life's thread): each answer's ``advice`` row, and
        the answers themselves: ``question``, ``answer`` ("" when it did not answer), ``answered``,
        ``reason``, ``seconds``."""
        with self._lock:
            back, self._back = [j for j in self._back if not j.get("abandoned")], []
        out = []
        for job in back:
            if self.waiting is job:
                self.waiting = None
            if job["answered"]:
                self.answered += 1
                self.reported["seconds"] = round(float(job["seconds"]), 3)
            else:
                self.failed_at, self.reason = self.clock(), job["reason"]
                self.log(f"[advisor] no answer: {job['reason']}")
            self._row(job)
            out.append({k: job.get(k) for k in ("question", "answer", "answered", "reason", "seconds", "tokens")})
        return out

    def wait(self, timeout: Optional[float] = None) -> List[Dict[str, Any]]:
        """Wait for the question under way to come back, and take it in (tests, a life closing)."""
        thread = self._thread
        if thread is not None:
            thread.join(timeout)
        return self.collect()

    def close(self, timeout: float = 5.0) -> List[Dict[str, Any]]:
        """Its life closes: the question under way is waited for (at most ``timeout``) so its row
        is written; one still not back is written as unanswered, never left out."""
        out = self.wait(timeout if self.waiting is not None else 0.0)
        job = self.waiting
        if job is not None:
            self.waiting, job["abandoned"] = None, True
            job = dict(job, answered=False, answer="", reason="no answer came back before its life closed",
                       seconds=self.clock() - job["began"])
            self._row(job)
            out.append({k: job.get(k) for k in ("question", "answer", "answered", "reason", "seconds", "tokens")})
        return out

    def _row(self, job: Dict[str, Any]) -> None:
        """An ``advice`` row of the research record for one consultation (the module docstring);
        nothing without a record, and a row that cannot be written never stops the life."""
        if self.research is None:
            return
        data: Dict[str, Any] = {"advisor": self.advisor_name, "asked": round(float(job["asked_at"]), 3),
                                "answered": bool(job.get("answered")), "seconds": round(float(job.get("seconds") or 0.0), 3),
                                "text": job.get("question") or ""}
        if job.get("answered"):
            data["reply"] = job.get("answer") or ""
            data["chars"] = len(data["reply"])
        else:
            data["reason"] = job.get("reason") or ""
        if job.get("tokens"):
            data["tokens"] = dict(job["tokens"])
        if self.reported.get("model"):
            data["model"] = self.reported["model"]
        try:
            self.research.write("advice", data, who="entity", tick=self.tick)
        except Exception as error:  # noqa: BLE001 — recording never stops it
            self.log(f"[advisor] an advice row was not written: {type(error).__name__}: {error}")


def advisor_instrument(spec: str, research=None, log: Callable[[str], None] = print) -> Advisor:
    """The advisor a consult spec names: ``advisor:http://HOST:PORT`` (``build.load_instrument``).
    Nothing is reached here: its server is asked only when the being consults it (and once
    for what it is, for an innate prior: ``Advisor.prior``)."""
    kind, _, url = str(spec).partition(":")
    if kind != "advisor" or not url:
        raise ValueError(f"advisor spec {spec!r}: expected advisor:http://HOST:PORT")
    return Advisor(LlamaServer(url), research=research, log=log)
