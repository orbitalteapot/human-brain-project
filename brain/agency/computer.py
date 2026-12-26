"""Its computer: looking things up on the internet, read-only, while it sits at the study desk.

The being has a computer on the study desk (``world/activities.py``, the Godot world's
``activities.gd``). It sits at the desk, opens it, and while it is open its observation
carries the screen (``Media(source="computer")``): that is what "at its computer" means
here, read from what it perceives, never set by hand. While it is there, its toolbox has
two tools more, and only then:

* ``look_up(query)`` — a search, through the house's read-only web gateway
  (``world/web_gateway.py``: SearXNG with safe search, names stripped first);
* ``open_page(link)`` — a page: a number from its screen (a search result, or a link
  ``[n]`` in a page it is reading), or an address.

**It goes on living while it waits.** A look-up is asked of the gateway on a thread of its
own, so the world's tick never waits for the internet (the gateway may take 20 s): the
tool's answer to the Mind is at once and short — that its computer is looking it up. What
comes back arrives later: on the life's next tick (``observe``, ``collect``) its ``web``
row is written and the page is put on its screen with its next action (``Action.page``,
``take_page``); the world says "your computer shows ..." and its next observation carries
the screen. It reads it there like a book, a screenful at a time, and it enters its
perception the way reading does (``brain/embodiment/activities.py``) and its life memory
as something it read (``brain/memory/recollection.py``). A refusal comes back the same way,
as a short page that says why. One look-up at a time: asked for another meanwhile, its
computer is still busy. An answer that comes back after it left its desk, or after a
protocol switched its connection off, is recorded and not shown (``shown`` in its row).

**Who decides.** A look-up is the Mind's ``use_tool``, chosen by its policy like any
other action (``brain/agency/mind.py``): in a conversation (someone asked it something),
or on its own at the computer (``Mind.browse``, which the life calls now and then while
it sits there with nothing asked of it and the screen read through). The query is the
voice's, which proposes the call from the catalogue; with no voice it is what it was
asked, or what it wonders about (``wondering``): the least familiar words of what it
heard and read lately (curiosity), else the goal it is pursuing (its want).

**The record.** Every look-up is a ``web`` row (``brain/research/record.py``), written on
the life's thread when its answer is taken in: ``op``, ``query`` as it asked it (sealed: it
may name someone), ``url``, ``title``, ``chars`` and the text's ``sha256``, ``results``,
``refused`` and ``reason``, ``sanitised`` and ``removed`` (how many names, emails and phone
numbers the gateway took out before it left the house), ``shown`` (whether it reached its
screen) and ``seconds`` (how long the gateway took). The text itself is not in the record;
it is in its life memory.

**Switching it off.** A research protocol may switch the connection off for its session
(``do = "computer"``, ``on = false``: ``brain/research/protocol.py``). The step's row is
seen here (``watch``): look-ups are refused, said so in their ``web`` rows, until a step
switches it on again or that session ends.

This file is its own to change (``brain/guard/selfchange.py``): what it may reach is the
gateway's to decide, and the gateway is not its to change.
"""

from __future__ import annotations

import re
import threading
import time
from collections import Counter, deque
from typing import Any, Callable, Deque, Dict, List, Optional

#: Words too common to be what it wonders about.
_COMMON = frozenset("""
a about above after again against all also am an and any are as at be because been before being
below between both but by can could did do does doing down during each few for from further had has
have having he her here hers herself him himself his how i if in into is it its itself just me more
most my myself no nor not now of off on once only or other our ours ourselves out over own same she
should so some such than that the their theirs them themselves then there these they this those
through to too under until up very was we were what when where which while who whom why will with
would you your yours yourself yourselves said says say page computer look open one two three like
well yes okay oh hello thing things something someone time
""".split())
TOOLS = ("look_up", "open_page")
#: The words it keeps a count of (``Computer.vocabulary``): every distinct word it met on its
#: screen and in what it heard was kept, and saved, for as long as it lived. Past this many,
#: the least met are let go (never one it met lately, which is what it wonders about) down to
#: three quarters of it; a word let go and met again counts from one, as rare as it was.
VOCABULARY_KEPT = 20_000


class Computer:
    """The life's side of its computer. ``client``: the gateway's (``WebClient``; anything
    with ``search(query)`` and ``open(url)``), None when the house gave it none.
    ``research``: the record's capture, for ``web`` rows."""

    def __init__(self, client=None, research=None, idle_seconds: float = 60.0,
                 clock: Callable[[], float] = time.monotonic, log: Callable[[str], None] = print):
        self.client = client
        self.research = research
        self.idle_seconds = float(idle_seconds)
        self.clock = clock
        self.log = log
        self.mind = None
        self.at = False                       # at its open computer (its observation says so)
        self.read_through = True              # the page on its screen read to its last screen
        self.allowed = True                   # a protocol may switch the connection off
        self.off_by: Optional[str] = None     # the session whose protocol switched it off
        self.page: Optional[Dict[str, str]] = None
        self.kind = ""                        # "results" | "page": what its screen shows
        self.links: List[str] = []            # what the numbers on its screen stand for
        self.opened: set = set()              # results it opened from the screen
        self.pending: Optional[Dict[str, str]] = None
        self.tick: Optional[int] = None
        self.history: Deque[Dict[str, Any]] = deque(maxlen=200)
        self.vocabulary: Counter = Counter()  # how often it has met each word
        self._recent: Deque[str] = deque(maxlen=400)
        self._last_browse = float("-inf")
        #: The look-up under way (asked of the gateway, not yet taken in), or None.
        self.waiting: Optional[Dict[str, Any]] = None
        self._answered: List[Dict[str, Any]] = []     # back from the gateway, not yet taken in
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

    # -------------------------------------------------------------- wiring
    def attach(self, mind) -> "Computer":
        """Give ``mind`` this computer: its tools come and go as it sits down and gets up."""
        self.mind = mind
        mind.computer = self
        self._tools(self.at)
        return self

    def watch(self, research) -> None:
        """See the record's rows as they are written, for protocol steps that switch the
        connection off or on (and the sessions they belong to ending)."""
        record = getattr(research, "record", None)
        listeners = getattr(record, "listeners", None)
        if listeners is not None and self._seen not in listeners:
            listeners.append(self._seen)

    def _seen(self, row: Dict[str, Any]) -> None:
        kind, data = row.get("kind"), row.get("data") or {}
        if kind == "protocol.step" and data.get("do") == "computer" and isinstance(data.get("on"), bool):
            self.allowed = bool(data["on"])
            session = row.get("session")
            self.off_by = None if self.allowed else (session if isinstance(session, str) else
                                                     (session[-1] if session else ""))
            self.log(f"[computer] a protocol switched its connection {'on' if self.allowed else 'off'}")
        elif kind == "session.end" and not self.allowed and data.get("id") == self.off_by:
            self.allowed, self.off_by = True, None
            self.log("[computer] the session that switched its connection off ended: on again")

    def _tools(self, present: bool) -> None:
        """Give its Mind's toolbox ``look_up`` and ``open_page`` while it is at its computer
        (``present``), and take them away when it leaves."""
        box = getattr(self.mind, "toolbox", None)
        if box is None:
            return
        if present:
            if "look_up" not in box:
                box.add("look_up", "search the internet from your computer (read-only); the results appear "
                        "on its screen", lambda query: self.look_up(query), query="str")
            if "open_page" not in box:
                box.add("open_page", "open a page from your computer: a number on its screen (a result or a "
                        "link) or an address; it appears on the screen", lambda link: self.open_page(link),
                        link="str")
        else:
            for name in TOOLS:
                box.remove(name)

    # -------------------------------------------------------------- perceiving
    def observe(self, obs) -> None:
        """Each observation: whether it is at its open computer, how far it has read, the
        words it met (what it may wonder about), and what its look-up brought back since
        (``collect``)."""
        self.tick = getattr(obs, "tick", None)
        screen = next((m for m in getattr(obs, "media", []) or [] if m.source == "computer"), None)
        at = screen is not None
        if at != self.at:
            self.at = at
            self._tools(at)
            if not at:
                self.page, self.kind, self.links, self.pending = None, "", [], None
                self.opened = set()
        if screen is not None:
            self.read_through = not screen.item or float(screen.position) >= float(screen.duration)
            if screen.item and screen.text:
                self._meet(screen.text)
        for heard in getattr(obs, "heard", []) or []:
            if heard.text and not heard.own:
                self._meet(heard.text)
        self.collect()

    def _meet(self, text: str) -> None:
        """Count the uncommon words of ``text`` it met, and keep them among those it met lately."""
        words = re.findall(r"[a-z][a-z'-]{2,}", str(text).lower())
        fresh = [w for w in words if w not in _COMMON]
        self._recent.extend(fresh)
        self.vocabulary.update(fresh)
        self._bound()

    def _bound(self) -> None:
        """At most ``VOCABULARY_KEPT`` words counted: past it, the least met that it has not met
        lately are let go, down to three quarters of it."""
        if len(self.vocabulary) <= VOCABULARY_KEPT:
            return
        lately = set(self._recent)
        spare = sorted((w for w in self.vocabulary if w not in lately), key=lambda w: self.vocabulary[w])
        for word in spare[:len(self.vocabulary) - VOCABULARY_KEPT * 3 // 4]:
            del self.vocabulary[word]

    def state(self) -> Dict[str, Any]:
        """What to keep across a restart: how often it has met each word, the words it met
        lately (what it wonders about) and its last look-ups. The screen and a look-up under
        way are not: they are the world's and the gateway's, and gone when it stops."""
        return {"vocabulary": dict(self.vocabulary), "recent": list(self._recent),
                "history": list(self.history)}

    def load_state(self, state: Optional[Dict[str, Any]]) -> None:
        """Take back what ``state`` kept (None, or an empty one: nothing kept yet)."""
        state = state or {}
        self.vocabulary = Counter({str(w): int(n) for w, n in dict(state.get("vocabulary") or {}).items()})
        self._recent = deque((str(w) for w in state.get("recent") or []), maxlen=self._recent.maxlen)
        self.history = deque(list(state.get("history") or []), maxlen=self.history.maxlen)
        self._bound()

    def wondering(self, mind=None) -> str:
        """What it wonders about now: the least familiar words of what it met lately
        (curiosity), else the goal it is pursuing (its want), else nothing."""
        recent = list(dict.fromkeys(reversed(self._recent)))
        rare = sorted(recent[:120], key=lambda w: (self.vocabulary[w], -len(w)))[:3]
        if rare:
            return " ".join(rare)
        mind = mind if mind is not None else self.mind
        goal = getattr(mind, "goal", None)
        if goal is not None and getattr(mind, "pursuing", False):
            return f"how to get better at {str(goal.domain).replace('_', ' ')}"
        return ""

    # -------------------------------------------------------------- the tools
    def look_up(self, query: str) -> str:
        """The ``look_up`` tool: search for ``query`` through the gateway, in the background. What
        it says now (looking it up, or why not); the results come to its screen later."""
        query = " ".join(str(query or "").split())
        if not self.at:
            return "you are not at your computer: sit at the study desk and open it"
        if not query:
            return "there is nothing to look up"
        return self._busy() or self._ask("search", query)

    def open_page(self, link: str) -> str:
        """The ``open_page`` tool: open a page, by its number on the screen (a result or a link)
        or by its address, in the background. What it says now; the page comes to its screen
        later. A result opened is remembered, so browsing moves on to the next."""
        if not self.at:
            return "you are not at your computer: sit at the study desk and open it"
        if self._busy():
            return self._busy()
        text = str(link or "").strip().strip("[]")
        if text.isdigit():
            number = int(text)
            if not 1 <= number <= len(self.links):
                return f"there is no {number} on your screen"
            url = self.links[number - 1]
            if self.kind == "results":
                self.opened.add(number)
        else:
            url = text
        if not url:
            return "there is no address to open"
        return self._ask("open", url)

    def direct(self, mind, heard: str) -> str:
        """``use_tool`` with no voice to propose a call: it looks up what it was asked, or
        what it wonders about; with a results page read through and nothing asked, it
        opens the next result it has not opened. Scored (``using_tools``) when the answer
        comes back: whether the gateway brought something or refused."""
        asked = " ".join(str(heard or "").split())
        if not asked and self.kind == "results":
            unopened = [n for n in range(1, len(self.links) + 1) if n not in self.opened]
            if unopened:
                answer = self._for(mind, lambda: self.open_page(str(unopened[0])))
                return f"[open_page] {answer}"
        query = asked or self.wondering(mind)
        if not query:
            return "[look_up] it wonders about nothing yet"
        return f"[look_up] {self._for(mind, lambda: self.look_up(query))}"

    def _for(self, mind, ask: Callable[[], str]) -> str:
        """A look-up its Mind chose with no voice: scored now when it could not even be
        asked, else when its answer comes back (``collect``)."""
        before = self.waiting
        answer = ask()
        if self.waiting is not None and self.waiting is not before:
            self.waiting["by"] = mind                     # scored when it comes back
        elif answer.startswith(("your computer could not", "you are not", "your computer is still busy",
                                "there is no")):
            mind._record("using_tools", 0.0)
        else:
            mind._record("using_tools", 1.0)
        return answer

    # -------------------------------------------------------------- the screen
    def _show(self, page: Dict[str, str], kind: str, links: List[str]) -> None:
        self.page, self.kind, self.links = page, kind, links
        if kind == "results":
            self.opened = set()
        self.pending = page
        self.read_through = False

    def take_page(self) -> Optional[Dict[str, str]]:
        """The page to put on its screen with the action it sends now (once): what its
        look-up brought back, as soon as it is back."""
        self.collect()
        page, self.pending = self.pending, None
        return page

    def idle(self, mind=None) -> Optional[str]:
        """Called by the life when nothing was asked of it: at its computer, with its
        screen read through and a while since it last chose, its policy may choose to
        look something up (``Mind.browse``). Returns what it did, or None."""
        mind = mind if mind is not None else self.mind
        self.collect()
        if mind is None or not self.at or self.pending is not None or not self.read_through \
                or self.waiting is not None:
            return None
        now = self.clock()
        if now - self._last_browse < self.idle_seconds:
            return None
        self._last_browse = now
        browse = getattr(mind, "browse", None)
        return browse(self.wondering(mind)) if browse is not None else None

    # -------------------------------------------------------------- the gateway
    def _ask(self, op: str, asked: str) -> str:
        """Ask the gateway, on a thread of its own: what it is told at once. A look-up that
        needs no gateway (a protocol switched the connection off, the house gave it none) is
        refused at once, its row written now; one already under way keeps it busy."""
        if self._busy():
            return self._busy()
        job: Dict[str, Any] = {"op": op, "asked": asked, "at": self.at, "asked_at": time.monotonic(),
                               "background": False}
        if not self.allowed:
            job["result"] = {"refused": True, "reason": "a research protocol switched its computer's connection "
                                                        "off for this session"}
        elif self.client is None:
            job["result"] = {"refused": True, "reason": "its computer has no connection (the house gave it no "
                                                        "web gateway)"}
        if "result" in job:
            return self._arrived(job)
        job["background"] = True
        self.waiting = job
        thread = threading.Thread(target=self._fetch, args=(job,), name="computer look-up", daemon=True)
        self._thread = thread
        thread.start()
        if op == "search":
            return f"your computer is looking up {asked!r}: the results will be on its screen"
        return f"your computer is opening {asked}: the page will be on its screen"

    def _busy(self) -> str:
        """What it is told while a look-up is under way (one at a time), else ""."""
        if self.waiting is None:
            return ""
        doing = "looking up " + repr(self.waiting["asked"]) if self.waiting["op"] == "search" \
            else "opening " + self.waiting["asked"]
        return f"your computer is still busy {doing}: its answer will be on the screen"

    def _fetch(self, job: Dict[str, Any]) -> None:
        """The gateway's call, off the life's thread; its answer waits to be taken in."""
        try:
            result = self.client.search(job["asked"]) if job["op"] == "search" else self.client.open(job["asked"])
        except Exception as error:  # noqa: BLE001 — a gateway down is a refusal it reads
            result = {"refused": True, "reason": f"the web gateway did not answer ({type(error).__name__}: "
                                                 f"{error})"}
        job["result"] = result if isinstance(result, dict) else {"refused": True, "reason": "the web gateway "
                                                                 "gave no answer it could read"}
        job["seconds"] = time.monotonic() - job["asked_at"]
        with self._lock:
            self._answered.append(job)

    def collect(self) -> List[str]:
        """Take in what the gateway brought back since (on the life's thread): each answer's
        ``web`` row, and its page for the screen. What each brought, in words."""
        with self._lock:
            done, self._answered = [j for j in self._answered if not j.get("abandoned")], []
        out = []
        for job in done:
            if self.waiting is job:
                self.waiting = None
            out.append(self._arrived(job))
        return out

    def wait(self, timeout: Optional[float] = None) -> List[str]:
        """Wait for the look-up under way to come back, and take it in (tests, scripts, a
        life closing). What it brought, in words."""
        thread = self._thread
        if thread is not None:
            thread.join(timeout)
        return self.collect()

    def close(self, timeout: float = 25.0) -> None:
        """Its life closes: the look-up under way is waited for (at most ``timeout``; the
        gateway's own limit is 20 s) so that its row is written; one that is still not back
        is written as unanswered, never left out."""
        self.wait(timeout if self.waiting is not None else 0.0)
        job = self.waiting
        if job is None:
            return
        self.waiting, job["abandoned"] = None, True
        self._arrived({**job, "background": False,
                       "result": {"refused": True, "reason": "no answer came back before its life closed"}})

    def _arrived(self, job: Dict[str, Any]) -> str:
        """An answer taken in: its row, its page on the screen (only while it is still at
        its computer and its connection is on), and what it brought, in words."""
        op, asked, result = job["op"], job["asked"], job["result"]
        show = bool(job["background"]) and self.at and self.allowed
        refused = bool(result.get("refused"))
        if refused:
            answer = f"your computer could not {'search' if op == 'search' else 'open it'}: {result.get('reason')}"
            if show:                                       # a refusal it reads, as a browser shows one
                self._show({"title": "Your computer could not " + ("search" if op == "search" else "open the page"),
                            "text": answer[:1].upper() + answer[1:] + ".", "url": ""}, "refusal", [])
        elif op == "search":
            results = result.get("results") or []
            lines = [f"Search: {result.get('query') or asked}", ""]
            for item in results:
                lines += [f"{item['n']}. {item.get('title') or item.get('url')}",
                          *([f"   {item['snippet']}"] if item.get("snippet") else []), f"   {item.get('url')}", ""]
            lines.append("(open_page with a number to read one)" if results else "Nothing was found.")
            if show:
                self._show({"title": f"Search: {result.get('query') or asked}", "text": "\n".join(lines).strip(),
                            "url": ""}, "results", [str(item.get("url")) for item in results])
            if not results:
                answer = f"nothing came up for {result.get('query') or asked!r}"
            else:
                titles = "; ".join(f"{item['n']}. {item.get('title') or item.get('url')}" for item in results[:5])
                answer = f"{len(results)} results on your screen: {titles}"
        else:
            links = result.get("links") or []
            body = str(result.get("text") or "")
            if links:
                body += "\n\nLinks:\n" + "\n".join(
                    f"[{link['n']}] {link.get('text') or ''} {link.get('url')}".strip() for link in links[:60])
            title = str(result.get("title") or result.get("url") or "")
            if show:
                self._show({"title": title, "text": body, "url": str(result.get("url") or asked)}, "page",
                           [str(link.get("url")) for link in links])
            cut = " (cut short: it was long)" if result.get("truncated") else ""
            first = " ".join(str(result.get("text") or "").split())[:400]
            answer = f"{title} is on your screen{cut}: {first}"
        self._row(op, asked, result, at=bool(job["at"]), shown=show,
                  seconds=job.get("seconds") if job["background"] else None)
        self.history.append({"op": op, "asked": asked, "title": result.get("title"), "refused": refused,
                             "shown": show, "t": time.time()})
        by = job.get("by")
        if by is not None and callable(getattr(by, "_record", None)):
            by._record("using_tools", 0.0 if refused else 1.0)
        return answer

    def _row(self, op: str, asked: str, result: Dict[str, Any], at: Optional[bool] = None,
             shown: bool = False, seconds: Optional[float] = None) -> None:
        """Write a ``web`` row of the research record for one look-up: what was asked, what came
        back (or why it was refused), whether it was at its computer and was shown it, and how
        long it took. Nothing without a record; a row that cannot be written is logged and never
        stops it."""
        if self.research is None:
            return
        data: Dict[str, Any] = {"op": op, "refused": bool(result.get("refused")),
                                "sanitised": bool(result.get("sanitised")),
                                "at_computer": self.at if at is None else at, "shown": bool(shown)}
        if seconds is not None:
            data["seconds"] = round(float(seconds), 3)
        if op == "search":
            data.update(query=asked, results=int(result.get("count") or len(result.get("results") or [])))
        else:
            data.update(url=str(result.get("url") or asked), title=str(result.get("title") or ""),
                        chars=int(result.get("chars") or 0), sha256=result.get("sha256"),
                        truncated=bool(result.get("truncated")))
        if result.get("removed"):
            data["removed"] = dict(result["removed"])
        if result.get("refused"):
            data["reason"] = str(result.get("reason") or "")
        try:
            self.research.write("web", data, who="entity", tick=self.tick)
        except Exception as error:  # noqa: BLE001 — recording never stops it
            self.log(f"[computer] a web row was not written: {type(error).__name__}: {error}")


def open_computer(mind, research=None, socket: Optional[str] = None, log: Callable[[str], None] = print,
                  **options) -> Computer:
    """Its computer, given to ``mind``: connected through the gateway's socket when there
    is one (``socket``, or ``$HBP_WEB_SOCKET``), and recording into ``research``."""
    from world.web_gateway import WebClient, web_socket

    path = web_socket(socket)
    computer = Computer(WebClient(path) if path else None, research=research, log=log, **options)
    computer.attach(mind)
    if research is not None:
        computer.watch(research)
    if path:
        log(f"[computer] its computer reaches the internet read-only through {path}")
    return computer
