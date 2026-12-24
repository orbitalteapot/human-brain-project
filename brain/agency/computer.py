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

What comes back is put on its screen with its next action (``Action.page``,
``take_page``): it reads it there like a book, a screenful at a time, and it enters its
perception the way reading does (``brain/embodiment/activities.py``) and its life memory
as something it read (``brain/memory/recollection.py``). The tool's own answer to the
Mind is short — what came up, and that it is on the screen.

**Who decides.** A look-up is the Mind's ``use_tool``, chosen by its policy like any
other action (``brain/agency/mind.py``): in a conversation (someone asked it something),
or on its own at the computer (``Mind.browse``, which the life calls now and then while
it sits there with nothing asked of it and the screen read through). The query is the
voice's, which proposes the call from the catalogue; with no voice it is what it was
asked, or what it wonders about (``wondering``): the least familiar words of what it
heard and read lately (curiosity), else the goal it is pursuing (its want).

**The record.** Every look-up is a ``web`` row (``brain/research/record.py``): ``op``,
``query`` as it asked it (sealed: it may name someone), ``url``, ``title``, ``chars`` and
the text's ``sha256``, ``results``, ``refused`` and ``reason``, ``sanitised`` and
``removed`` (how many names, emails and phone numbers the gateway took out before it left
the house). The text itself is not in the record; it is in its life memory.

**Switching it off.** A research protocol may switch the connection off for its session
(``do = "computer"``, ``on = false``: ``brain/research/protocol.py``). The step's row is
seen here (``watch``): look-ups are refused, said so in their ``web`` rows, until a step
switches it on again or that session ends.

This file is its own to change (``brain/guard/selfchange.py``): what it may reach is the
gateway's to decide, and the gateway is not its to change.
"""

from __future__ import annotations

import re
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
        """Each observation: whether it is at its open computer, how far it has read, and
        the words it met (what it may wonder about)."""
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

    def _meet(self, text: str) -> None:
        words = re.findall(r"[a-z][a-z'-]{2,}", str(text).lower())
        fresh = [w for w in words if w not in _COMMON]
        self._recent.extend(fresh)
        self.vocabulary.update(fresh)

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
        query = " ".join(str(query or "").split())
        if not self.at:
            return "you are not at your computer: sit at the study desk and open it"
        if not query:
            return "there is nothing to look up"
        result = self._ask("search", query=query)
        if result.get("refused"):
            return f"your computer could not search: {result.get('reason')}"
        results = result.get("results") or []
        lines = [f"Search: {result.get('query') or query}", ""]
        for item in results:
            lines += [f"{item['n']}. {item.get('title') or item.get('url')}",
                      *( [f"   {item['snippet']}"] if item.get("snippet") else []), f"   {item.get('url')}", ""]
        if not results:
            lines.append("Nothing was found.")
        else:
            lines.append("(open_page with a number to read one)")
        self._show({"title": f"Search: {result.get('query') or query}", "text": "\n".join(lines).strip(),
                    "url": ""}, "results", [str(item.get("url")) for item in results])
        if not results:
            return f"nothing came up for {result.get('query') or query!r}"
        titles = "; ".join(f"{item['n']}. {item.get('title') or item.get('url')}" for item in results[:5])
        return f"{len(results)} results on your screen: {titles}"

    def open_page(self, link: str) -> str:
        if not self.at:
            return "you are not at your computer: sit at the study desk and open it"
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
        result = self._ask("open", url=url)
        if result.get("refused"):
            return f"your computer could not open it: {result.get('reason')}"
        links = result.get("links") or []
        body = str(result.get("text") or "")
        if links:
            body += "\n\nLinks:\n" + "\n".join(f"[{l['n']}] {l.get('text') or ''} {l.get('url')}".strip()
                                             for l in links[:60])
        title = str(result.get("title") or result.get("url") or "")
        self._show({"title": title, "text": body, "url": str(result.get("url") or url)}, "page",
                   [str(l.get("url")) for l in links])
        cut = " (cut short: it was long)" if result.get("truncated") else ""
        first = " ".join(str(result.get("text") or "").split())[:400]
        return f"{title} is on your screen{cut}: {first}"

    def direct(self, mind, heard: str) -> str:
        """``use_tool`` with no voice to propose a call: it looks up what it was asked, or
        what it wonders about; with a results page read through and nothing asked, it
        opens the next result it has not opened."""
        asked = " ".join(str(heard or "").split())
        if not asked and self.kind == "results":
            unopened = [n for n in range(1, len(self.links) + 1) if n not in self.opened]
            if unopened:
                answer = self.open_page(str(unopened[0]))
                mind._record("using_tools", 0.0 if answer.startswith("your computer could not") else 1.0)
                return f"[open_page] {answer}"
        query = asked or self.wondering(mind)
        if not query:
            return "[look_up] it wonders about nothing yet"
        answer = self.look_up(query)
        mind._record("using_tools", 0.0 if answer.startswith(("your computer could not", "you are not")) else 1.0)
        return f"[look_up] {answer}"

    # -------------------------------------------------------------- the screen
    def _show(self, page: Dict[str, str], kind: str, links: List[str]) -> None:
        self.page, self.kind, self.links = page, kind, links
        if kind == "results":
            self.opened = set()
        self.pending = page
        self.read_through = False

    def take_page(self) -> Optional[Dict[str, str]]:
        """The page to put on its screen with the action it sends now (once)."""
        page, self.pending = self.pending, None
        return page

    def idle(self, mind=None) -> Optional[str]:
        """Called by the life when nothing was asked of it: at its computer, with its
        screen read through and a while since it last chose, its policy may choose to
        look something up (``Mind.browse``). Returns what it did, or None."""
        mind = mind if mind is not None else self.mind
        if mind is None or not self.at or self.pending is not None or not self.read_through:
            return None
        now = self.clock()
        if now - self._last_browse < self.idle_seconds:
            return None
        self._last_browse = now
        browse = getattr(mind, "browse", None)
        return browse(self.wondering(mind)) if browse is not None else None

    # -------------------------------------------------------------- the gateway
    def _ask(self, op: str, **arguments) -> Dict[str, Any]:
        """One call to the gateway, its ``web`` row written whatever came of it."""
        asked = arguments.get("query") if op == "search" else arguments.get("url")
        if not self.allowed:
            result = {"refused": True, "reason": "a research protocol switched its computer's connection "
                                                 "off for this session"}
        elif self.client is None:
            result = {"refused": True, "reason": "its computer has no connection (the house gave it no web "
                                                 "gateway)"}
        else:
            try:
                result = self.client.search(asked) if op == "search" else self.client.open(asked)
            except Exception as error:  # noqa: BLE001 — a gateway down is a refusal it reads
                result = {"refused": True, "reason": f"the web gateway did not answer ({type(error).__name__}: "
                                                     f"{error})"}
        self._row(op, asked, result)
        self.history.append({"op": op, "asked": asked, "title": result.get("title"),
                             "refused": bool(result.get("refused")), "t": time.time()})
        return result

    def _row(self, op: str, asked: str, result: Dict[str, Any]) -> None:
        if self.research is None:
            return
        data: Dict[str, Any] = {"op": op, "refused": bool(result.get("refused")),
                                "sanitised": bool(result.get("sanitised")), "at_computer": self.at}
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
