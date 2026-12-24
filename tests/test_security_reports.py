"""Security: the research reports and the research page with hostile text in the record.

Researchers' words, notes, titles and names reach the reports verbatim (from typed text,
from speech turned into words, from the being's own replies). A report is opened from the
research page as a page of the same origin, so markup in the record must never become
markup in a report: every piece of text is escaped, and nothing a visitor said can start
a script. The page itself serves no token and no data without it, and a session id that
is not a plain id is not a path.
"""

from __future__ import annotations

import json
import re
from html.parser import HTMLParser
from pathlib import Path

import pytest

from brain.research.analysis import load
from brain.research.record import ResearchRecord
from brain.research.report import development_report, session_report

PAYLOADS = (
    "<script>alert('x')</script>",
    "<img src=x onerror=alert(1)>",
    "\"><svg onload=alert(2)>",
    "</script><script>alert(3)</script>",
    "javascript:alert(4)",
    "<!--",
)
NAME = "Eve<script>alert(5)</script>"


class Clock:
    def __init__(self, t: float):
        self.t = t

    def __call__(self) -> float:
        self.t += 1.0
        return self.t


def _hostile_record(root: Path) -> str:
    clock = Clock(1_800_000_000.0)
    with ResearchRecord(root, clock=clock, provenance_of={"commit": "<b>x</b>"}) as record:
        sid = record.begin(PAYLOADS[0], protocol=PAYLOADS[1], participants=[{"name": NAME, "role": PAYLOADS[2]}],
                           notes=PAYLOADS[3], who=NAME)
        for i, text in enumerate(PAYLOADS):
            record.event("heard", {"text": text, "speaker": NAME}, who=NAME, tick=i)
            record.event("said", {"text": text, "to": NAME, "kind": "reply"}, who="entity", tick=i)
            record.event("action", {"verb": text, "target": NAME}, who="entity", tick=i)
            record.event("state", {"valence": 0.1 * i, "arousal": 0.2, "needs": {text: 0.5}}, who="entity")
            record.mark(text, note=PAYLOADS[-1 - i], who=NAME)
            record.note(text, who=NAME)
            record.event("world", {"text": text, "kind": text})
            record.event("measure", {"name": text, "version": text, "result": {text: 1.0}})
            record.event("welfare", {"channel": text, "value": 0.9, "rule": text, "action": text})
            record.event("scenario", {"name": text, "args": {"x": text}})
        record.end(sid, reason=PAYLOADS[4], who=NAME)
    return sid


class Elements(HTMLParser):
    """Every element and attribute as a browser's tokenizer would see them."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tags, self.handlers, self.links = [], [], []

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        for name, value in attrs:
            if name.lower().startswith("on"):
                self.handlers.append((tag, name))
            if name.lower() in ("href", "src", "action", "xlink:href") and value:
                self.links.append(value)


def _assert_inert(html: str) -> None:
    for payload in PAYLOADS[:4] + (NAME,):
        assert payload not in html, payload
    elements = Elements()
    elements.feed(html)
    assert not elements.handlers, elements.handlers                 # no event handler attribute
    assert not any(link.strip().lower().startswith("javascript:") for link in elements.links)
    assert set(elements.tags).isdisjoint({"img", "iframe", "object", "embed", "form", "base"})
    # The only scripts are the report's own two kinds.
    scripts = re.findall(r"<script[^>]*>", html, flags=re.I)
    assert all(s in ("<script>", '<script type="application/json" class="chart-data">') for s in scripts), scripts


@pytest.mark.parametrize("identified", [False, True])
def test_reports_escape_every_piece_of_text(tmp_path, identified):
    root = tmp_path / "research"
    sid = _hostile_record(root)
    data = load(root)
    _assert_inert(session_report(load(root, session=sid), sid, identified=identified))
    _assert_inert(development_report(data, identified=identified))


def test_the_page_serves_no_token_and_no_data_without_it(tmp_path):
    from fastapi.testclient import TestClient

    from brain.research.page import create_app

    root = tmp_path / "research"
    sid = _hostile_record(root)
    token = "t" * 48
    app = create_app(root, token=token)
    home = TestClient(app, client=("192.168.1.20", 4000))
    page = home.get("/")
    assert page.status_code == 200 and token not in page.text
    assert "default-src 'none'" in page.headers["content-security-policy"]
    for path in ("/api/head", "/api/sessions", f"/api/sessions/{sid}/report", "/api/export.zip"):
        assert home.get(path).status_code == 401
        assert home.get(path, headers={"Authorization": "Bearer " + "t" * 47 + "u"}).status_code == 401
    good = {"Authorization": f"Bearer {token}"}
    listing = home.get("/api/sessions", headers=good)
    assert listing.status_code == 200 and listing.headers["content-type"].startswith("application/json")
    json.loads(listing.text)
    for sid_bad in ("..", "../participants", "..%2F..%2Fhead", "s/../../head"):
        assert home.get(f"/api/sessions/{sid_bad}/report", headers=good).status_code in (404, 422)
        assert home.get("/api/export.zip", params={"session": sid_bad}, headers=good).status_code == 404
    assert TestClient(app, client=("203.0.113.9", 1)).get("/").status_code == 403    # documentation range
    assert TestClient(app, client=("198.18.0.1", 1)).get("/", headers=good).status_code == 403   # fake-IP range
