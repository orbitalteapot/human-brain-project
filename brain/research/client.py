"""The life's research API, from a researcher's PC or a protocol (``docs/research/contract.md`` §3).

    client = ResearchClient("http://spark:8080", token_from())
    sid = client.begin("Mirror mark", protocol="mirror-mark@1", participants=[...], learn=False)
    client.mark("mark placed", who="Anna")
    client.row("measure", {"name": "awareness", "result": {...}, "fork": True})
    client.end(sid, "done")

Every call carries ``Authorization: Bearer <token>``. The address must be on the home
network (``world/home_network.py``): anything else is refused before a byte is sent, the
environment's proxy settings are ignored and no redirect is followed. The token is
``research/.token`` on the life's machine (a copy goes to each researcher), or
``--token``/``$RESEARCH_TOKEN``.

``row`` writes a protocol's own kinds (``brain/research/rows.py``) through
``POST /api/research/rows``. A life whose API does not have that call yet answers 404;
the row then goes in as a ``note`` holding its JSON (``fallback="note"``, the default),
so nothing a protocol measured is lost, and the client says so once.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

#: Where the token is on the life's machine (contract §3); a researcher keeps a copy.
TOKEN_FILE = Path("research") / ".token"
TOKEN_ENV = "RESEARCH_TOKEN"


class ResearchAPIError(RuntimeError):
    """The life refused or could not answer a call."""

    def __init__(self, message: str, status: int = 0):
        super().__init__(message)
        self.status = status


def token_from(path: Optional[os.PathLike] = None, token: str = "") -> str:
    """``token`` if given; else the file at ``path``; else ``$RESEARCH_TOKEN``; else
    ``research/.token`` here; "" if none has one."""
    if token:
        return token.strip()
    if path:
        return Path(path).expanduser().read_text(encoding="utf-8").strip()
    if os.environ.get(TOKEN_ENV, "").strip():
        return os.environ[TOKEN_ENV].strip()
    try:
        return TOKEN_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


class ResearchClient:
    def __init__(self, base: str, token: str, timeout: float = 30.0, fallback: str = "note",
                 log=print):
        from world.home_network import check_url, opener

        self.base = check_url(str(base).rstrip("/"), "life's research API")
        self.token = token
        self.timeout = float(timeout)
        self.fallback = fallback
        self.log = log
        self._open = opener()
        self._rows_missing = False

    # ---------------------------------------------------------------- the wire
    def _call(self, method: str, path: str, body: Optional[Dict[str, Any]] = None) -> Any:
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(self.base + path, data=data, method=method,
                                         headers={"Authorization": f"Bearer {self.token}",
                                                  "Content-Type": "application/json",
                                                  "Accept": "application/json"})
        try:
            with self._open.open(request, timeout=self.timeout) as response:
                text = response.read().decode("utf-8")
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", "replace")[:300]
            raise ResearchAPIError(f"{method} {path}: {error.code} {detail}", error.code) from None
        except urllib.error.URLError as error:
            raise ResearchAPIError(f"{method} {path}: the life did not answer ({error.reason})") from None
        return json.loads(text) if text.strip() else None

    # ---------------------------------------------------------------- contract §3
    def head(self) -> Dict[str, Any]:
        return self._call("GET", "/api/research/head")

    def sessions(self) -> List[Dict[str, Any]]:
        return self._call("GET", "/api/research/sessions")

    def state(self) -> Dict[str, Any]:
        return self._call("GET", "/api/research/state") or {}

    def begin(self, title: str, protocol: str = "", participants: Sequence[Dict[str, str]] = (),
              learn: bool = True, notes: str = "", live: bool = True) -> str:
        answer = self._call("POST", "/api/research/sessions", {
            "title": title, "protocol": protocol, "participants": [dict(p) for p in participants],
            "learn": bool(learn), "notes": notes, "live": bool(live)})
        return str(answer["id"])

    def end(self, sid: str, reason: str = "") -> Dict[str, Any]:
        return self._call("POST", f"/api/research/sessions/{sid}/end", {"reason": reason})

    def mark(self, label: str, note: str = "", who: str = "") -> Dict[str, Any]:
        return self._call("POST", "/api/research/markers", {"label": label, "note": note, "who": who})

    def note(self, text: str, who: str = "") -> Dict[str, Any]:
        return self._call("POST", "/api/research/notes", {"text": text, "who": who})

    # ---------------------------------------------------------------- added by protocols
    def row(self, kind: str, data: Dict[str, Any], who: str = "", tick: Optional[int] = None) -> Dict[str, Any]:
        """A protocol's row (``brain/research/rows.py``): ``POST /api/research/rows``."""
        body = {"kind": kind, "data": data, "who": who, "tick": tick}
        if not self._rows_missing:
            try:
                return self._call("POST", "/api/research/rows", body)
            except ResearchAPIError as error:
                if error.status not in (404, 405) or self.fallback != "note":
                    raise
                self._rows_missing = True
                self.log("[research] this life's API has no POST /api/research/rows yet: protocol rows "
                         "go in as notes holding their JSON (docs/research/protocols.md)")
        text = json.dumps({"kind": kind, "data": data}, sort_keys=True, default=str)
        return self.note(f"[{kind}] {text}", who=who)
