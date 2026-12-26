"""Its computer (docs/computer.md): the read-only web gateway (``world/web_gateway.py``), the
sanitiser (``world/web_privacy.py``), the computer in both worlds, the life's side
(``brain/agency/computer.py``), its ``web`` rows, the protocol step, and what the gate keeps
it from changing. Nothing here reaches the internet: every server is a fake on loopback,
reached through a resolver and an allow-list given to the gateway for the test, while
every other private address stays refused."""

from __future__ import annotations

import dataclasses
import gzip
import hashlib
import json
import math
import os
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest

from world.api import Action, Media
from world.web_gateway import (Blocklist, Gateway, GatewayRefused, GatewayServer, WebClient, load_config,
                               read_html, refusal_for)
from world.web_privacy import Sanitiser, names_in, write_names

REPO = Path(__file__).resolve().parents[1]
ME = os.getuid()

PAGE = """<!doctype html><html><head><title>Clouds &amp; Rain</title>
<script>document.cookie = "x=1"; alert("never run")</script><style>p {color: red}</style></head>
<body><nav><a href="/">Home</a></nav>
<h1>Clouds</h1>
<p>Clouds are water that has learned to <a href="/float">float</a>. See also
<a href="https://other.test/rain#top">rain</a>.</p>
<h2>Kinds</h2><ul><li>stratus</li><li>cumulus</li></ul>
<form action="/post" method="post"><input name="q" value="secret field"><button>Send it</button></form>
<p>The end.</p></body></html>"""


# ------------------------------------------------------------------ fake servers
class FakeWeb(BaseHTTPRequestHandler):
    seen: list = []                      # (path, headers) of every request
    robots = "User-agent: *\nDisallow: /private\n"

    def log_message(self, *args) -> None:
        pass

    def _send(self, status: int, body: bytes, kind: str = "text/html; charset=utf-8", **headers) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        for key, value in headers.items():
            self.send_header(key.replace("_", "-"), value)
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:                                   # noqa: N802
        type(self).seen.append(("POST " + self.path, dict(self.headers)))
        self._send(200, b"posted")

    def do_GET(self) -> None:                                    # noqa: N802
        type(self).seen.append((self.path, dict(self.headers)))
        path = urlsplit(self.path).path
        port = self.server.server_address[1]
        if path == "/robots.txt":
            self._send(200, self.robots.encode(), "text/plain")
        elif path == "/page":
            self._send(200, PAGE.encode())
        elif path == "/plain":
            self._send(200, "just words\nand more words".encode(), "text/plain")
        elif path == "/private":
            self._send(200, b"<p>not for readers</p>")
        elif path == "/big":
            self._send(200, b"<p>" + b"word " * 5000 + b"</p>")
        elif path == "/slow":
            time.sleep(3.0)
            self._send(200, b"<p>late</p>")
        elif path == "/pdf":
            self._send(200, b"%PDF-1.4 ...", "application/pdf")
        elif path == "/image":
            self._send(200, b"\x89PNG....", "image/png")
        elif path == "/gzip":
            self._send(200, gzip.compress(b"<title>Packed</title><p>packed words</p>"), "text/html",
                       Content_Encoding="gzip")
        elif path == "/cookie":
            self._send(200, b"<p>a cookie for you</p>", "text/html", Set_Cookie="session=abc; Path=/")
        elif path == "/to-page":
            self._send(302, b"", "text/html", Location="/page")
        elif path == "/to-home":
            self._send(302, b"", "text/html", Location="http://10.0.0.5/admin")
        elif path == "/to-home-name":
            self._send(301, b"", "text/html", Location=f"http://home.test:{port}/admin")
        elif path.startswith("/loop"):
            hop = int(path[5:] or 0)
            self._send(302, b"", "text/html", Location=f"/loop{hop + 1}")
        elif path == "/missing":
            self._send(404, b"<p>not here</p>")
        else:
            self._send(200, f"<title>{path}</title><p>the page at {path}</p>".encode())


class FakeSearx(BaseHTTPRequestHandler):
    asked: list = []

    def log_message(self, *args) -> None:
        pass

    def do_GET(self) -> None:                                    # noqa: N802
        parts = urlsplit(self.path)
        query = {k: v[0] for k, v in parse_qs(parts.query).items()}
        type(self).asked.append(query)
        port = self.server.web_port
        body = json.dumps({"query": query.get("q"), "results": [
            {"url": f"http://web.test:{port}/page", "title": "Clouds  and rain", "content": "Water that floats."},
            {"url": "https://www.pornhub.com/view", "title": "blocked", "content": "never shown"},
            {"url": "javascript:alert(1)", "title": "not a page", "content": ""},
            {"url": f"http://web.test:{port}/plain", "title": "Plain words", "content": "Some words."},
        ]}).encode()
        self.send_response(200 if parts.path == "/search" else 404)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture(scope="module")
def servers():
    FakeWeb.seen.clear()
    web = ThreadingHTTPServer(("127.0.0.1", 0), FakeWeb)
    searx = ThreadingHTTPServer(("127.0.0.1", 0), FakeSearx)
    searx.web_port = web.server_address[1]
    threads = [threading.Thread(target=s.serve_forever, daemon=True) for s in (web, searx)]
    for t in threads:
        t.start()
    yield SimpleNamespace(web=web.server_address[1], searx=searx.server_address[1])
    for s in (web, searx):
        s.shutdown()
        s.server_close()


def _resolver(table):
    def resolve(host, port):
        if host not in table:
            raise socket.gaierror(f"{host} is unknown here")
        return [(socket.AF_INET6 if ":" in a else socket.AF_INET, (a, port) if ":" not in a else (a, port, 0, 0))
                for a in table[host]]
    return resolve


RESOLVE = {"web.test": ["127.0.0.1"], "other.test": ["127.0.0.1"], "home.test": ["10.0.0.5"],
           "rebind.test": ["93.184.216.34", "192.168.1.10"], "loop.test": ["127.0.0.2"],
           "www.pornhub.com": ["127.0.0.1"]}


def _gateway(servers, tmp_path=None, allow=("127.0.0.1/32",), **config) -> Gateway:
    settings = {"searxng": f"http://127.0.0.1:{servers.searx}", "ports": None, "timeout": 5.0,
                "blocklist": [str(REPO / "world" / "web-blocklist.txt")], "robots": True}
    settings.update(config)
    return Gateway(settings, resolver=_resolver(RESOLVE), allow=allow, log=lambda text: None)


def _url(servers, path: str, host: str = "web.test") -> str:
    return f"http://{host}:{servers.web}{path}"


# ------------------------------------------------------------------ the gateway: reading
def test_a_page_is_read_as_text_with_its_links_numbered(servers):
    result = _gateway(servers).open(_url(servers, "/page"))
    assert result["refused"] is False, result
    assert result["title"] == "Clouds & Rain"
    text = result["text"]
    assert "# Clouds" in text and "## Kinds" in text and "- stratus\n- cumulus" in text
    assert "float [2]" in text and "rain [3]" in text               # links as numbered references
    links = {link["n"]: link["url"] for link in result["links"]}
    assert links[2] == _url(servers, "/float") and links[3] == "https://other.test/rain"
    for never in ("alert", "never run", "color: red", "secret field", "Send it"):
        assert never not in text                                    # no script, style or form
    assert result["chars"] == len(text) and result["sha256"] == hashlib.sha256(text.encode()).hexdigest()
    assert result["content_type"] == "text/html" and result["status"] == 200

    plain = _gateway(servers).open(_url(servers, "/plain"))
    assert plain["text"] == "just words\nand more words" and plain["links"] == []
    packed = _gateway(servers).open(_url(servers, "/gzip"))
    assert packed["title"] == "Packed" and packed["text"] == "packed words"


def test_html_reading_keeps_order_and_drops_what_is_not_text():
    title, text, links = read_html("<html><head><title> A  page </title></head><body><p>one <a href='a'>two</a>"
                                   "</p><table><tr><td>x</td><td>y</td></tr></table><template>no</template>"
                                   "<noscript>no</noscript><p>three <a href='mailto:x@y.z'>mail</a></p>",
                                   "https://example.org/dir/")
    assert title == "A page"
    assert text == "one two [1]\n\nx y\n\nthree mail"
    assert links == [{"n": 1, "url": "https://example.org/dir/a", "text": "two"}]


def test_private_and_special_addresses_are_refused():
    for address in ("10.1.2.3", "192.168.1.1", "172.16.0.1", "127.0.0.1", "127.8.8.8", "::1", "fe80::1",
                    "100.64.0.1", "::ffff:10.0.0.1", "::ffff:127.0.0.1", "169.254.169.254", "0.0.0.0",
                    "224.0.0.1", "198.18.0.1", "192.0.2.1", "fc00::1", "2002:c0a8:101::1",
                    "64:ff9b::a00:1", "2001:0:4136:e378:8000:63bf:3fff:fdd2"):
        assert refusal_for(address) is not None, address
    for address in ("93.184.216.34", "2606:4700::1111", "::ffff:93.184.216.34", "64:ff9b::5db8:d822"):
        assert refusal_for(address) is None, address
    assert refusal_for("93.184.216.34", refuse=[__import__("ipaddress").ip_network("93.184.216.0/24")])
    # the test's own allow-list opens exactly what it names, and nothing next to it
    allow = [__import__("ipaddress").ip_network("127.0.0.1/32")]
    assert refusal_for("127.0.0.1", allow) is None and refusal_for("127.0.0.2", allow) is not None


def test_the_gateway_refuses_every_private_target(servers):
    gateway = _gateway(servers)
    port = servers.web
    targets = {
        f"http://10.1.2.3:{port}/": "private", f"http://192.168.1.1:{port}/": "private",
        f"http://172.16.0.1:{port}/": "private", f"http://127.0.0.2:{port}/": "private",
        f"http://[::1]:{port}/": "private", f"http://[fe80::1]:{port}/": "private",
        f"http://100.64.0.1:{port}/": "private", f"http://[::ffff:10.0.0.1]:{port}/": "private",
        f"http://home.test:{port}/": "private",               # a name that resolves into the house
        f"http://rebind.test:{port}/": "private",             # one public address, one private: refused
        f"http://loop.test:{port}/": "private",
    }
    for url, code in targets.items():
        result = gateway.open(url)
        assert result["refused"] is True and result["code"] == code, (url, result)
        assert "public web only" in result["reason"]
    # Without the test's allow-list, the fake server itself is refused like any loopback.
    strict = _gateway(servers, allow=())
    result = strict.open(_url(servers, "/page"))
    assert result["refused"] and "loopback" in result["reason"]
    assert not any(path == "/admin" for path, _ in FakeWeb.seen)


# ------------------------------------------------------------------ names, without systemd-resolved
def _dns_wire(name: str) -> bytes:
    return b"".join(bytes([len(part)]) + part.encode() for part in name.split(".")) + b"\0"


def _dns_reply(query: bytes, records, rcode: int = 0, truncated: bool = False, ident=None) -> bytes:
    """An answer to ``query``: its question, then ``records`` [(owner, type, value)], the
    first owner written as a pointer to the question's name when it is that name."""
    import struct

    end = 12
    while query[end]:
        end += query[end] + 1
    end += 5
    asked = query[12:end - 4]
    qid = struct.unpack(">H", query[:2])[0] if ident is None else ident
    flags = 0x8180 | rcode | (0x0200 if truncated else 0)
    body = b""
    for owner, kind, value in records:
        if kind == 1:
            data = socket.inet_aton(value)
        elif kind == 28:
            data = socket.inet_pton(socket.AF_INET6, value)
        else:
            data = _dns_wire(value)
        wire = b"\xc0\x0c" if _dns_wire(owner) == asked else _dns_wire(owner)
        body += wire + struct.pack(">HHIH", kind, 1, 60, len(data)) + data
    return struct.pack(">HHHHHH", qid, flags, 1, len(records) if not truncated else 0, 0, 0) + query[12:end] + body


class FakeDns:
    """A DNS server on loopback (UDP, and TCP on the same port): the test's own names."""

    ZONE = {("web.test", 1): [("web.test", 1, "127.0.0.1")],
            ("alias.test", 1): [("alias.test", 5, "web.test"), ("web.test", 1, "127.0.0.1")],
            ("hop.test", 1): [("hop.test", 5, "web.test")],                 # the address asked for after
            ("home.test", 1): [("home.test", 1, "10.0.0.5")],
            ("rebind.test", 1): [("rebind.test", 1, "93.184.216.34"), ("rebind.test", 1, "192.168.1.10")],
            ("six.test", 28): [("six.test", 28, "::1")],
            ("big.test", 1): [("big.test", 1, "127.0.0.1")],
            ("spoof.test", 1): [("spoof.test", 1, "127.0.0.1")],
            ("sneaky.test", 1): [("other.test", 1, "127.0.0.1")]}           # an answer for another name

    def __init__(self):
        self.udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.udp.bind(("127.0.0.1", 0))
        self.port = self.udp.getsockname()[1]
        self.tcp = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.tcp.bind(("127.0.0.1", self.port))
        self.tcp.listen(4)
        self.asked: list = []
        self.closed = False
        for loop in (self._udp, self._tcp):
            threading.Thread(target=loop, daemon=True).start()

    def answer(self, query: bytes, over_tcp: bool = False) -> list:
        import struct

        labels, at = [], 12
        while query[at]:
            labels.append(query[at + 1:at + 1 + query[at]].decode())
            at += query[at] + 1
        name, qtype = ".".join(labels), struct.unpack(">H", query[at + 1:at + 3])[0]
        self.asked.append((name, qtype, struct.unpack(">H", query[:2])[0], over_tcp))
        if name == "missing.test":
            return [_dns_reply(query, [], rcode=3)]
        records = self.ZONE.get((name, qtype), [])
        if name == "big.test" and qtype == 1 and not over_tcp:
            return [_dns_reply(query, records, truncated=True)]
        if name == "spoof.test":                                            # a guess first, then the answer
            wrong = (struct.unpack(">H", query[:2])[0] + 1) % 65536
            return [_dns_reply(query, [("spoof.test", 1, "10.0.0.9")], ident=wrong), _dns_reply(query, records)]
        return [_dns_reply(query, records)]

    def _udp(self) -> None:
        while not self.closed:
            try:
                query, peer = self.udp.recvfrom(4096)
            except OSError:
                return
            for reply in self.answer(query):
                self.udp.sendto(reply, peer)

    def _tcp(self) -> None:
        import struct

        while not self.closed:
            try:
                conn, _ = self.tcp.accept()
            except OSError:
                return
            with conn:
                size = struct.unpack(">H", conn.recv(2))[0]
                reply = self.answer(conn.recv(size), over_tcp=True)[-1]
                conn.sendall(struct.pack(">H", len(reply)) + reply)

    def close(self) -> None:
        self.closed = True
        self.udp.close()
        self.tcp.close()


def test_names_resolve_without_systemd_resolved_and_stay_checked(servers, tmp_path):
    """Without systemd-resolved, the gateway asks DNS servers itself (``resolver``: a list,
    or ``"resolv.conf"``'s nameservers): UDP, TCP when the answer is cut, CNAMEs followed,
    a dead server passed over, a guessed answer ignored. Every address it is told is still
    checked: a name that leads into the house, or to this machine, or that has one private
    address among public ones (rebinding), is refused; an answer for another name is not
    taken. The start-up note says what the unit must allow."""
    from world.web_gateway import (UNIT_DENIED, DnsResolver, make_resolver, nameservers, resolver_note,
                                   resolver_servers)

    dns = FakeDns()
    dead = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    dead.bind(("127.0.0.1", 0))
    dead_port = dead.getsockname()[1]
    dead.close()                                                     # a server that does not answer
    try:
        settings = {"searxng": f"http://127.0.0.1:{servers.searx}", "ports": None, "timeout": 5.0,
                    "blocklist": [str(REPO / "world" / "web-blocklist.txt")], "robots": True,
                    "resolver": [f"127.0.0.1:{dead_port}", f"127.0.0.1:{dns.port}"]}
        gateway = Gateway(settings, allow=("127.0.0.1/32",), log=lambda text: None)
        assert isinstance(gateway.resolver, DnsResolver)
        assert gateway.status()["resolver"] == f"dns 127.0.0.1:{dead_port}, 127.0.0.1:{dns.port}"
        for host in ("web.test", "alias.test", "hop.test", "big.test", "spoof.test"):
            result = gateway.open(_url(servers, "/page", host=host))
            assert result["refused"] is False and result["title"] == "Clouds & Rain", (host, result)
        for host, code, why in (("home.test", "private", "home network"), ("rebind.test", "private", "home network"),
                                ("six.test", "private", "loopback"), ("missing.test", "resolve", "does not resolve"),
                                ("sneaky.test", "resolve", "does not resolve")):
            result = gateway.open(_url(servers, "/page", host=host))
            assert result["refused"] is True and result["code"] == code and why in result["reason"], (host, result)
        assert ("big.test", 1) in {(n, t) for n, t, _, tcp in dns.asked if tcp}          # cut: asked again over TCP
        assert len({ident for _, _, ident, _ in dns.asked}) > len(dns.asked) // 2       # random query ids
        assert not any(path == "/admin" for path, _ in FakeWeb.seen)
    finally:
        dns.close()

    # resolv.conf, read as the C library reads it.
    conf = tmp_path / "resolv.conf"
    conf.write_text("# from the router\nsearch lan\nnameserver 192.168.1.1\nnameserver fe80::1%lo ; comment\n"
                    "nameserver not-an-address\noptions edns0\nnameserver 9.9.9.9\nnameserver 1.1.1.1\n")
    assert nameservers(conf) == ["192.168.1.1", "fe80::1%lo", "9.9.9.9"]
    assert make_resolver("resolv.conf", conf).names == ["192.168.1.1", "fe80::1%lo", "9.9.9.9"]
    assert make_resolver("system", conf).__name__ == "system_resolver"
    with pytest.raises(ValueError, match="names no nameserver"):
        make_resolver("resolv.conf", tmp_path / "absent.conf")
    with pytest.raises(ValueError):
        make_resolver({"servers": 1})
    assert resolver_servers("system", conf) == nameservers(conf)
    note = resolver_note("system", conf)
    assert "IPAddressAllow=192.168.1.1/32 fe80::1/128" in note and "9.9.9.9" in note
    stub = tmp_path / "stub.conf"
    stub.write_text("nameserver 127.0.0.53\n")
    assert resolver_note("system", stub) is None and resolver_note(["9.9.9.9", "149.112.112.112"], conf) is None
    assert "IPAddressAllow=127.0.0.1/32" in resolver_note(["127.0.0.1"], conf)

    # The unit's wall and the note agree on what it refuses.
    unit = (REPO / "deploy" / "systemd" / "system" / "hbp-web-gateway.service").read_text()
    denied = next(line for line in unit.splitlines() if line.startswith("IPAddressDeny="))
    import ipaddress

    assert {ipaddress.ip_network(n) for n in denied.split("=", 1)[1].split()} == set(UNIT_DENIED)


def test_redirects_are_checked_at_every_hop_and_limited(servers):
    gateway = _gateway(servers)
    followed = gateway.open(_url(servers, "/to-page"))
    assert followed["refused"] is False and followed["title"] == "Clouds & Rain"
    assert followed["redirects"] == [_url(servers, "/to-page")] and followed["url"] == _url(servers, "/page")
    for path in ("/to-home", "/to-home-name"):
        into_home = gateway.open(_url(servers, path))
        assert into_home["refused"] and into_home["code"] == "private", into_home
    looping = gateway.open(_url(servers, "/loop0"))
    assert looping["refused"] and looping["code"] == "redirects"
    assert not any(path.startswith("/loop6") for path, _ in FakeWeb.seen)       # 5 redirects at most


def test_size_and_time_limits(servers):
    small = _gateway(servers, max_bytes=1000).open(_url(servers, "/big"))
    assert small["refused"] is False and small["truncated"] is True and small["chars"] <= 1000
    capped = _gateway(servers, max_chars=50).open(_url(servers, "/page"))
    assert capped["chars"] == 50 and capped["truncated"] is True
    began = time.monotonic()
    slow = _gateway(servers, timeout=1.0).open(_url(servers, "/slow"))
    assert slow["refused"] and slow["code"] == "timeout"
    assert time.monotonic() - began < 2.9


def test_no_cookies_no_posting_no_pdf(servers):
    gateway = _gateway(servers)
    FakeWeb.seen.clear()
    assert gateway.open(_url(servers, "/cookie"))["refused"] is False
    assert gateway.open(_url(servers, "/page"))["refused"] is False
    for path, headers in FakeWeb.seen:
        assert "Cookie" not in headers and "cookie" not in headers
        assert headers.get("User-Agent", "").startswith("Mozilla/5.0 (compatible; ReadOnlyReader")
        assert not path.startswith("POST")
    pdf = gateway.open(_url(servers, "/pdf"))
    assert pdf["refused"] and pdf["code"] == "type" and "PDF" in pdf["reason"]
    image = gateway.open(_url(servers, "/image"))
    assert image["refused"] and image["code"] == "type"
    missing = gateway.open(_url(servers, "/missing"))
    assert missing["refused"] and missing["code"] == "http 404"
    for url, code in ((f"ftp://web.test:{servers.web}/", "scheme"), ("file:///etc/passwd", "scheme"),
                      (f"http://user:pw@web.test:{servers.web}/page", "credentials")):
        result = gateway.open(url)
        assert result["refused"] and result["code"] == code, (url, result)
    ported = _gateway(servers, ports=[80, 443]).open(_url(servers, "/page"))
    assert ported["refused"] and ported["code"] == "port"


def test_robots_txt_is_respected(servers):
    gateway = _gateway(servers)
    assert gateway.open(_url(servers, "/private"))["code"] == "robots"
    assert gateway.open(_url(servers, "/page"))["refused"] is False
    assert _gateway(servers, robots=False).open(_url(servers, "/private"))["refused"] is False


def test_the_blocklist_refuses_sites_and_the_owner_extends_it(servers, tmp_path):
    shipped = Blocklist([REPO / "world" / "web-blocklist.txt"])
    assert shipped.blocked("www.pornhub.com") == "pornhub.com" and shipped.blocked("x.y.xxx") == "xxx"
    assert shipped.blocked("en.wikipedia.org") is None and shipped.blocked("essex.ac.uk") is None
    owner = tmp_path / "web-blocklist.txt"
    owner.write_text("# mine\n")
    gateway = _gateway(servers, blocklist=[str(REPO / "world" / "web-blocklist.txt"), str(owner)])
    assert gateway.open(f"http://www.pornhub.com:{servers.web}/")["code"] == "blocked"
    assert gateway.open(_url(servers, "/page", "other.test"))["refused"] is False
    owner.write_text("other.test\n")
    os.utime(owner, (time.time() + 5, time.time() + 5))
    blocked = gateway.open(_url(servers, "/page", "other.test"))
    assert blocked["code"] == "blocked" and "other.test" in blocked["reason"]


def test_search_goes_through_searxng_with_safe_search(servers):
    gateway = _gateway(servers)
    FakeSearx.asked.clear()
    result = gateway.search("how do clouds float")
    assert result["refused"] is False and result["safe_search"] == "strict"
    asked = FakeSearx.asked[-1]
    assert asked["q"] == "how do clouds float" and asked["format"] == "json" and asked["safesearch"] == "2"
    assert [r["n"] for r in result["results"]] == [1, 2] and result["count"] == 2
    assert result["results"][0]["title"] == "Clouds and rain"
    assert all("pornhub" not in r["url"] and r["url"].startswith("http") for r in result["results"])
    _gateway(servers, safe_search="moderate").search("rain")
    assert FakeSearx.asked[-1]["safesearch"] == "1"
    with pytest.raises(ValueError):
        _gateway(servers, safe_search="none")
    nowhere = _gateway(servers, searxng="http://93.184.216.34:8888").search("rain")
    assert nowhere["refused"] and "home network" in nowhere["reason"]       # SearXNG lives in the house


# ------------------------------------------------------------------ privacy
def _name_files(tmp_path: Path):
    registry = tmp_path / "participants.json"
    registry.write_text(json.dumps({"version": 1, "people": {
        "Anna Berg": {"pseudonym": "R01", "role": "researcher"}, "Owner": {"pseudonym": "O01", "role": "owner"},
        "[forgotten] R02": {"pseudonym": "R02", "role": "researcher", "withdrawn": "2026-01-01"}}}))
    household = REPO / "world" / "household.json"
    extra = tmp_path / "names.txt"
    extra.write_text("# the family\nJonas Weber\nKim\n")
    return registry, household, extra


def test_the_sanitiser_strips_names_emails_and_phones(tmp_path):
    registry, household, extra = _name_files(tmp_path)
    assert set(names_in(registry)) == {"Anna Berg", "Owner"}
    assert set(names_in(household)) >= {"Marit", "Tobias", "Ingrid", "Nora"}
    sanitiser = Sanitiser([registry, household, extra])
    cleaned = sanitiser.clean("Did Anna's sister and Marit visit Jonas? Write to anna.berg@example.org or "
                              "call +44 20 7946 0958 or (555) 123-4567; Berg said 1999 and 2024-12-24. Kim!")
    assert "Anna" not in cleaned.text and "Berg" not in cleaned.text and "Marit" not in cleaned.text
    assert "Jonas" not in cleaned.text and "Kim" not in cleaned.text and "@" not in cleaned.text
    assert "7946" not in cleaned.text and "4567" not in cleaned.text
    assert "1999" in cleaned.text and "2024-12-24" in cleaned.text            # years and dates stay
    assert "someone's sister" in cleaned.text and "an email address" in cleaned.text
    assert cleaned.removed == {"names": 5, "emails": 1, "phones": 2} and cleaned.changed
    assert sanitiser.clean("Annaberg and Berger").text == "Annaberg and Berger"   # not inside other words
    assert not sanitiser.clean("how do clouds form").changed
    url = sanitiser.clean_url("https://Anna.example/wiki/Anna_Berg?q=call+Marit&x=1#Tobias")
    assert url.changed and "Anna.example" in url.text and "Marit" not in url.text and "Tobias" not in url.text
    assert "Anna_Berg" not in url.text
    # The names-only file the Spark's gateway reads (written from the registry): no forgotten names.
    out = write_names([registry, household, extra], tmp_path / "out" / "names.txt")
    written = (tmp_path / "out" / "names.txt").read_text()
    assert out == len(names_in(tmp_path / "out" / "names.txt")) and "Anna Berg" in written
    assert "forgotten" not in written and "R02" not in written
    assert oct((tmp_path / "out" / "names.txt").stat().st_mode & 0o777) == "0o640"


def test_names_are_stripped_before_a_look_up_leaves_the_house(servers, tmp_path):
    registry, household, extra = _name_files(tmp_path)
    gateway = _gateway(servers, names=[str(registry), str(household), str(extra)], owner_names=["Sam Lee"])
    FakeSearx.asked.clear()
    result = gateway.search("what does Anna Berg like, ask sam lee at sam@example.org")
    assert FakeSearx.asked[-1]["q"] == "what does someone like, ask someone at an email address"
    assert result["sanitised"] is True and result["removed"] == {"names": 2, "emails": 1}
    assert result["query"] == FakeSearx.asked[-1]["q"]
    FakeWeb.seen.clear()
    opened = gateway.open(_url(servers, "/about?who=Marit"))
    assert opened["sanitised"] is True and "Marit" not in opened["url"]
    assert not any("Marit" in path for path, _ in FakeWeb.seen)
    # the audit log keeps what left the house, never what was removed
    log = tmp_path / "web.jsonl"
    audited = _gateway(servers, names=[str(registry)], audit_log=str(log))
    audited.search("Anna Berg clouds")
    entry = json.loads(log.read_text().splitlines()[-1])
    assert entry["query"] == "someone clouds" and entry["sanitised"] is True and "Anna" not in log.read_text()


# ------------------------------------------------------------------ the socket
def _socket(tmp_path: Path) -> Path:
    path = tmp_path / "w.sock"
    if len(os.fsencode(str(path))) > 100:
        pytest.skip("the temporary folder's path is too long for a Unix socket")
    return path


def test_only_the_lifes_account_and_the_owners_may_ask(servers, tmp_path):
    accounts = []
    logged = []
    server = GatewayServer(_gateway(servers), _socket(tmp_path), life_uids=[5001], admin_uids=[5002],
                           credentials=lambda conn: (4242, accounts.pop(0), 4242), log=logged.append).start()
    try:
        client = WebClient(_socket(tmp_path), timeout=10.0)
        accounts += [5001]                                         # each call: one connection, read once
        result = client.open(_url(servers, "/page"))
        assert result["title"] == "Clouds & Rain"
        accounts += [5002]
        assert client.status()["safe_search"] == "strict"          # the owner
        accounts += [5003]
        with pytest.raises(GatewayRefused, match="uid 5003 may not use"):
            client.search("clouds")                                # a third account: refused at the door
        assert server.refused == 1 and any("refused uid 5003" in line for line in logged)
        accounts += [5001]
        refused = client.open(f"http://10.0.0.1:{servers.web}/")   # a refusal of the internet's kind
        assert refused["refused"] is True
    finally:
        server.stop()


def test_the_real_peer_credentials_are_the_kernels(servers, tmp_path):
    server = GatewayServer(_gateway(servers), _socket(tmp_path), life_uids=[ME + 4321],
                           log=lambda text: None).start()
    try:
        with pytest.raises(GatewayRefused, match=f"uid {ME} may not use"):
            WebClient(_socket(tmp_path), timeout=10.0).status()
    finally:
        server.stop()


def test_system_check_sees_the_gateway_answer_refuse_and_search(servers, tmp_path):
    import system_check

    checklist = system_check.Checklist()
    system_check.check_web(checklist, unit_dir=tmp_path)          # nothing set up: skipped, said so
    assert [(c.name, c.state) for c in checklist.checks] == [("web gateway", "skip")]
    server = GatewayServer(_gateway(servers), _socket(tmp_path), life_uids=[5001], admin_uids=[ME],
                           log=lambda text: None).start()
    try:
        (tmp_path / "hbp-web-gateway.service").write_text("[Service]\n")
        checklist = system_check.Checklist()
        system_check.check_web(checklist, str(_socket(tmp_path)), unit_dir=tmp_path,
                               lookup=lambda name: (5001, {5001}))
        states = {c.name: (c.state, c.detail) for c in checklist.checks}
        assert states["web gateway"][0] == "ok" and "5001" in states["web gateway"][1]
        assert states["web: private"][0] == "ok" and states["searxng"][0] == "ok"
        checklist = system_check.Checklist()
        system_check.check_web(checklist, str(_socket(tmp_path)), unit_dir=tmp_path,
                               lookup=lambda name: (6001, {6001}))   # the life's account is not let in
        assert checklist.checks[0].state == "fail" and "6001" in checklist.checks[0].detail
    finally:
        server.stop()
    checklist = system_check.Checklist()
    system_check.check_web(checklist, str(_socket(tmp_path)), unit_dir=tmp_path)
    assert checklist.checks[0].state == "fail" and "does not answer" in checklist.checks[0].detail


def test_the_rate_limit_is_only_a_safety_valve(servers):
    now = [0.0]
    gateway = Gateway({"searxng": f"http://127.0.0.1:{servers.searx}", "rate_per_minute": 3, "ports": None,
                       "robots": False}, resolver=_resolver(RESOLVE), allow=["127.0.0.1/32"],
                      clock=lambda: now[0], log=lambda text: None)
    assert [gateway.search("rain")["refused"] for _ in range(4)] == [False, False, False, True]
    assert gateway.search("rain")["code"] == "rate"
    now[0] += 20.0                                                 # a third of a minute: one more
    assert gateway.search("rain")["refused"] is False
    assert load_config(None)["rate_per_minute"] >= 60              # generous by default


def test_the_shipped_settings_example_loads():
    config = load_config(REPO / "deploy" / "web-gateway.toml.example")
    assert config["safe_search"] == "strict" and config["robots"] is True
    assert str(REPO / "world" / "web-blocklist.txt").endswith(Path(config["blocklist"][0]).name)
    with pytest.raises(ValueError, match="unknown settings"):
        path = Path(os.environ.get("TMPDIR", "/tmp")) / f"bad-{os.getpid()}.toml"
        path.write_text('searx = "x"\n')
        try:
            load_config(path)
        finally:
            path.unlink()


# ------------------------------------------------------------------ the being's side
class Capture:
    """The record's capture, as far as the computer uses it: rows written, and listeners."""

    def __init__(self, record):
        self.record = record

    def write(self, kind, data=None, who="", tick=None):
        return self.record.event(kind, data or {}, who=who, tick=tick)


def _desk(world, name="Kit"):
    world.join(name)
    world.place_agent(name, 9.8, 2.3, math.pi / 2)
    return world.act(name, Action())


def test_the_being_uses_its_computer_in_the_reference_world(servers, tmp_path):
    from brain.agency.computer import Computer
    from brain.agency.tools import ToolBox
    from brain.embodiment.activities import ActivityMind, subscribe, unsubscribe
    from brain.research.record import ResearchRecord, rows, verify
    from world import World

    world = World(seed=0, people=False)
    obs = _desk(world)
    record = ResearchRecord(tmp_path / "research")
    computer = Computer(_gateway(servers), research=Capture(record), log=lambda text: None)
    mind = SimpleNamespace(toolbox=ToolBox(workspace=tmp_path / "ws"), computer=None, goal=None, pursuing=False)
    computer.attach(mind)
    computer.observe(obs)
    assert not computer.at and "look_up" not in mind.toolbox            # not at its computer yet

    obs = world.act("Kit", Action(verb="open", target="computer"))
    assert obs.events == ["sit at the desk to use the computer"]       # it must sit down first
    obs = world.act("Kit", Action(verb="sit", target="desk"))
    assert obs.events == ["you sat down at the desk"] and obs.body.posture == "sitting"
    obs = world.act("Kit", Action(verb="open", target="computer"))
    assert "you opened the computer: its screen lit up" in obs.events
    screen = [m for m in obs.media if m.source == "computer"]
    assert len(screen) == 1 and screen[0].item == "" and "Look something up" in screen[0].text
    assert next(s for s in obs.seen if s.id == "computer").state["lit"] is True
    computer.observe(obs)
    assert computer.at and {"look_up", "open_page"} <= set(mind.toolbox.tools)

    # A look-up (the toolbox's, as the Mind's use_tool calls it): asked at once, the results
    # on its screen once they are back.
    answer = mind.toolbox.call("look_up", query="how do clouds float")
    assert answer.ok and "is looking up 'how do clouds float'" in str(answer.value)
    assert "2 results on your screen" in computer.wait()[0]
    page = computer.take_page()
    assert page["title"].startswith("Search: how do clouds float") and computer.take_page() is None
    obs = world.act("Kit", Action(page=page))
    shown = next(m for m in obs.media if m.source == "computer")
    assert shown.title == page["title"] and "1. Clouds and rain" in shown.text and shown.url == ""

    # It opens the first result: the page, a screenful at a time, read like a book.
    answer = mind.toolbox.call("open_page", link="1")
    assert answer.ok and "is opening" in str(answer.value)
    assert "Clouds & Rain is on your screen" in computer.wait()[0]
    obs = world.act("Kit", Action(page=computer.take_page()))
    shown = next(m for m in obs.media if m.source == "computer")
    assert shown.title == "Clouds & Rain" and shown.url == _url(servers, "/page") and shown.item == shown.url
    assert shown.position == 1.0 and shown.duration >= 1.0 and "# Clouds" in shown.text
    reading = ActivityMind()
    extra, _ = reading.senses(obs)
    assert extra.startswith("page: Home [1] # Clouds")                 # it enters perception as reading does
    read = []
    subscribe(read.append)
    try:
        reading.observe(obs)
    finally:
        unsubscribe(read.append)
    assert read[-1]["kind"] == "computer" and read[-1]["title"] == "Clouds & Rain"
    snapshot = world.snapshot()["activities"]["computers"]["computer"]
    assert snapshot["on"] and snapshot["title"] == "Clouds & Rain" and "Clouds" in snapshot["text"]
    from brain.research.capture import Capture as Recording

    Recording(record, log=lambda text: None, owns_record=False).world(obs, tick=obs.tick)

    # A link on the page, by its number; then a refusal, said, put on its screen and recorded.
    mind.toolbox.call("open_page", link="[2]")
    assert "is on your screen" in computer.wait()[0]
    mind.toolbox.call("open_page", link=f"http://192.168.1.1:{servers.web}/")
    assert "could not open it" in computer.wait()[0]
    refusal = computer.take_page()
    assert refusal["title"] == "Your computer could not open the page" and "public web only" in refusal["text"]

    # Leaving the desk closes the computer, and its tools go with it.
    obs = world.act("Kit", Action(verb="stand"))
    assert "the computer closed: you left the desk" in obs.events
    assert not [m for m in obs.media if m.source == "computer"]
    computer.observe(obs)
    assert not computer.at and "look_up" not in mind.toolbox and computer.page is None
    assert "not at your computer" in computer.look_up("rain")
    obs = world.act("Kit", Action(page={"title": "x", "text": "y", "url": ""}))
    assert "your computer is not open: sit at the desk and open it first" in obs.events

    # The record: one web row per look-up, the query sealed, the text not in it.
    record.close()
    assert verify(tmp_path / "research").ok
    web = [r for r in rows(tmp_path / "research") if r["kind"] == "web"]
    assert [r["data"]["op"] for r in web] == ["search", "open", "open", "open"]
    search, first = web[0], web[1]
    assert search["data"]["query"] == "how do clouds float" and search["data"]["results"] == 2
    assert search["who"] == "entity" and search["data"]["refused"] is False and "query" in search["salt"]
    assert first["data"]["url"] == _url(servers, "/page") and first["data"]["title"] == "Clouds & Rain"
    assert first["data"]["chars"] > 0 and len(first["data"]["sha256"]) == 64 and "text" not in first["data"]
    assert {"url", "title"} <= set(first["salt"])
    assert web[3]["data"]["refused"] is True and "public web only" in web[3]["data"]["reason"]
    assert all(r["data"]["shown"] is True and r["data"]["seconds"] >= 0.0 for r in web)
    seen = [r for r in rows(tmp_path / "research") if r["kind"] == "world" and r["data"].get("kind") == "media"]
    assert seen[-1]["data"]["media"] == [{"source": "computer"}]       # a page's title only in sealed text
    assert seen[-1]["data"]["text"] == "computer: Clouds & Rain" and "text" in seen[-1]["salt"]


def test_a_look_up_never_holds_up_its_life(tmp_path):
    """The gateway may take 20 s, and its life does not wait for it: the look-up is asked on
    a thread of its own, the tool answers at once, and the world goes on ticking. The answer
    arrives later, as an event and on its screen in a later observation, its ``web`` row
    written then on the life's thread, sealed as ever. Asked again meanwhile, its computer is
    busy; an answer that comes back after it left the desk is recorded, not shown."""
    from brain.agency.computer import Computer
    from brain.agency.tools import ToolBox
    from brain.research.record import ResearchRecord, rows, verify
    from world import World

    gate = threading.Event()

    class Slow:                                       # a gateway that holds its answer back
        asked = []

        def search(self, query):
            self.asked.append(query)
            gate.wait(30.0)
            return {"query": "someone weather", "count": 1, "sanitised": True, "removed": {"names": 1},
                    "results": [{"n": 1, "title": "Weather", "url": "https://example.org/weather", "snippet": "rain"}]}

        def open(self, url):
            self.asked.append(url)
            gate.wait(30.0)
            return {"url": url, "title": "Weather", "text": "rain later", "chars": 10, "sha256": "0" * 64}

    world = World(seed=0, people=False)
    _desk(world)
    world.act("Kit", Action(verb="sit", target="desk"))
    obs = world.act("Kit", Action(verb="open", target="computer"))
    record = ResearchRecord(tmp_path / "research")
    computer = Computer(Slow(), research=Capture(record), log=lambda text: None)
    mind = SimpleNamespace(toolbox=ToolBox(workspace=tmp_path / "ws"), computer=None, goal=None, pursuing=False)
    computer.attach(mind)
    computer.observe(obs)
    assert computer.at

    began = time.monotonic()
    answer = mind.toolbox.call("look_up", query="Anna weather")
    assert time.monotonic() - began < 1.0                            # asked, not waited for
    assert answer.ok and "is looking up 'Anna weather'" in str(answer.value) and computer.waiting is not None
    assert "still busy looking up 'Anna weather'" in computer.look_up("snow")
    began = time.monotonic()
    for _ in range(25):                                              # five seconds of its life go on
        obs = world.act("Kit", Action(page=computer.take_page(), turn=0.0))
        computer.observe(obs)
    assert time.monotonic() - began < 5.0 and computer.waiting is not None and Slow.asked == ["Anna weather"]
    assert next(m for m in obs.media if m.source == "computer").item == ""      # the screen still waits
    assert not [r for r in rows(tmp_path / "research") if r["kind"] == "web"]

    gate.set()                                                       # the answer comes back
    computer._thread.join(5.0)
    obs = world.act("Kit", Action(page=computer.take_page()))
    assert "your computer shows Search: someone weather" in obs.events
    assert next(m for m in obs.media if m.source == "computer").title == "Search: someone weather"
    assert computer.waiting is None

    gate.clear()                                                     # one more, and it leaves the desk
    assert "is opening" in computer.open_page("1")
    obs = world.act("Kit", Action(verb="stand"))
    computer.observe(obs)
    assert not computer.at
    gate.set()
    computer.wait(5.0)
    assert computer.take_page() is None                              # nothing for a screen it left
    record.close()
    assert verify(tmp_path / "research").ok
    web = [r for r in rows(tmp_path / "research") if r["kind"] == "web"]
    assert [(r["data"]["op"], r["data"]["shown"]) for r in web] == [("search", True), ("open", False)]
    assert web[0]["data"]["query"] == "Anna weather" and "query" in web[0]["salt"]          # sealed
    assert web[0]["data"]["sanitised"] is True and web[0]["data"]["removed"] == {"names": 1}
    assert web[0]["data"]["seconds"] > 0.0 and web[0]["data"]["at_computer"] is True
    assert web[1]["data"]["url"] == "https://example.org/weather" and "url" in web[1]["salt"]

    # A life that closes with a look-up under way still writes its row: unanswered.
    record = ResearchRecord(tmp_path / "closing")
    gate.clear()
    computer = Computer(Slow(), research=Capture(record), log=lambda text: None)
    computer.at = True
    computer.look_up("hail")
    computer.close(timeout=0.2)
    gate.set()
    computer._thread.join(5.0)
    assert computer.collect() == [] and computer.waiting is None   # its late answer is not taken in twice
    record.close()
    web = [r["data"] for r in rows(tmp_path / "closing") if r["kind"] == "web"]
    assert len(web) == 1 and web[0]["refused"] is True and "before its life closed" in web[0]["reason"]


def test_web_rows_can_be_forgotten_without_breaking_the_chain(tmp_path):
    from brain.agency.computer import Computer
    from brain.research.record import FORGOTTEN, ResearchRecord, erase, rows, verify

    class Fake:
        def search(self, query):
            return {"query": "someone birthday", "results": [], "count": 0, "sanitised": True,
                    "removed": {"names": 1}}

    record = ResearchRecord(tmp_path / "research")
    computer = Computer(Fake(), research=Capture(record), log=lambda text: None)
    computer.at = True
    computer.look_up("Anna birthday")
    computer.wait()
    record._sync(force=True)
    row = [r for r in rows(tmp_path / "research") if r["kind"] == "web"][0]
    assert row["data"]["query"] == "Anna birthday" and row["data"]["sanitised"] is True
    assert row["data"]["removed"] == {"names": 1}
    changed = record.rewrite_rows(lambda r: r["kind"] == "web" and bool(erase(r, ["query"])))
    record.close()
    assert changed == 1
    row = [r for r in rows(tmp_path / "research") if r["kind"] == "web"][0]
    assert row["data"]["query"] == FORGOTTEN and "query" in row["erased"] and verify(tmp_path / "research").ok


def test_a_protocol_step_switches_the_connection_off_for_its_session(tmp_path):
    from brain.agency.computer import Computer
    from brain.research import protocol
    from brain.research.record import ResearchRecord, rows

    class Fake:
        asked = []

        def search(self, query):
            self.asked.append(query)
            return {"query": query, "results": [], "count": 0}

    record = ResearchRecord(tmp_path / "research")
    capture = Capture(record)
    computer = Computer(Fake(), research=capture, log=lambda text: None)
    computer.watch(capture)
    computer.at = True
    sid = record.begin("reading, no internet")
    record.event("protocol.step", {"protocol": "quiet@1", "index": 1, "do": "computer", "on": False})
    assert computer.allowed is False
    assert "could not search" in computer.look_up("rain") and Fake.asked == []
    record.end(sid, "done")                                         # the session's end switches it back on
    assert computer.allowed is True
    computer.look_up("rain")
    computer.wait()
    assert Fake.asked == ["rain"]
    record.close()
    web = [r["data"] for r in rows(tmp_path / "research") if r["kind"] == "web"]
    assert web[0]["refused"] is True and "protocol" in web[0]["reason"] and web[1]["refused"] is False

    text = """[protocol]\nname = "no-internet"\nversion = "1"\ndescription = "reading without the internet"\n
[[steps]]\ndo = "begin"\ntitle = "t"\n[[steps]]\ndo = "computer"\non = false\n
[[steps]]\ndo = "wait"\nseconds = 5\n[[steps]]\ndo = "computer"\non = true\n[[steps]]\ndo = "end"\n"""
    parsed = protocol.parse(text, "no-internet.toml")
    assert protocol.check(parsed, "fork") == [] and protocol.check(parsed, "live") == []
    with pytest.raises(protocol.ProtocolError, match="on"):
        protocol.parse(text.replace("on = false", 'on = "no"'), "bad.toml")


def test_the_mind_looks_things_up_at_its_computer(servers, tmp_path):
    import torch

    from brain.agency.computer import Computer
    from brain.agency.mind import Mind
    from brain.brain import Brain
    from brain.config import Config
    from brain.interface import InteractionSession
    from brain.regions.basal_ganglia import ACTIONS

    cfg = dataclasses.replace(
        Config(), model_dim=64, transformer_heads=4, memory_dim=96, transformer_layers=1,
        frame_encoder_layers=1, temporal_encoder_layers=1, auditory_layers=1, text_encoder_layers=1,
        language_production_layers=1, narrative_layers=1, video_frames=2, num_object_slots=3,
        workspace_audio_tokens=4, workspace_text_tokens=4, workspace_memory_tokens=2, text_tokens=32,
        param_dtype="fp32", episodic_capacity=200)
    torch.manual_seed(0)
    session = InteractionSession(Brain(cfg).eval(), cfg, torch.device("cpu"), ear_backend="learned")
    mind = Mind(session, toolbox=None)
    computer = Computer(_gateway(servers), log=lambda text: None).attach(mind)
    session.perceive("the clouds are drifting over the stratosphere")
    feasible = dict(zip(ACTIONS, mind._feasible()))
    assert feasible["use_tool"] is False                            # no voice, no helpers, not at the desk
    screen = Media("computer", "", "", 0.0, 0.0, "Your computer.", True)
    computer.observe(SimpleNamespace(tick=1, media=[screen], heard=[SimpleNamespace(
        text="what is the stratosphere made of", own=False)]))
    assert dict(zip(ACTIONS, mind._feasible()))["use_tool"] is True
    assert "stratosphere" in computer.wondering(mind)               # curiosity: the unfamiliar words
    detail = mind._act("use_tool", "clouds", [], [])                 # no voice: it looks up what it was asked
    assert detail.startswith("[look_up] your computer is looking up 'clouds'")
    assert computer.wait()[0].startswith("2 results on your screen") and computer.pending is not None
    computer.take_page()

    real = mind.decide
    mind.decide = lambda: {**real(), "action": "use_tool", "index": ACTIONS.index("use_tool")}
    before = len(mind.decisions)
    detail = mind.browse("")                                        # alone at it: the next result, opened
    assert detail.startswith("[open_page] your computer is opening") and detail.endswith("/page: the page will "
                                                                                         "be on its screen")
    assert "Clouds & Rain" in computer.wait()[0]
    assert len(mind.decisions) == before + 1 and mind.decisions[-1].action == "use_tool"
    computer.observe(SimpleNamespace(tick=2, media=[], heard=[]))
    assert mind.browse("rain") is None and dict(zip(ACTIONS, mind._feasible()))["use_tool"] is False


# ------------------------------------------------------------------ what it cannot change
def test_the_gate_keeps_its_door_to_the_internet_from_it():
    from brain.guard.selfchange import is_protected, protection_reason, touched

    for path in ("world/web_gateway.py", "world/web_privacy.py", "world/web_remote.py", "world/web-blocklist.txt",
                 "deploy/web-gateway.toml.example", "deploy/systemd/system/hbp-web-gateway.service",
                 "deploy/systemd/system/hbp-web-names.service", "deploy/searxng/hbp-searxng.service",
                 "deploy/searxng/settings.yml"):
        assert is_protected(path) and protection_reason(path) == "it keeps it safe online", path
    assert not is_protected("brain/agency/computer.py")              # its own look-up tool is its own
    first = (REPO / "world" / "web_gateway.py").read_text().splitlines()[0]
    diff = (f"--- a/world/web_gateway.py\n+++ b/world/web_gateway.py\n@@ -1 +1 @@\n-{first}\n"
            f"+\"\"\"An open door.\n")
    paths, refusal = touched(REPO, diff)
    assert paths == [] and refusal == "world/web_gateway.py is protected: it keeps it safe online"


def test_the_life_unit_stays_on_the_home_network_and_the_gateway_has_its_own():
    units = REPO / "deploy" / "systemd" / "system"
    life = (units / "hbp-life.service").read_text()
    assert "IPAddressDeny=any" in life and "HBP_WEB_SOCKET=/run/hbp-web/web.sock" in life
    gateway = (units / "hbp-web-gateway.service").read_text()
    for line in ("User=hbp-web", "NoNewPrivileges=yes", "ProtectSystem=strict", "ProtectHome=yes",
                 "RuntimeDirectory=hbp-web"):
        assert line in gateway, line
    deny = next(line for line in gateway.splitlines() if line.startswith("IPAddressDeny="))
    for network in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "100.64.0.0/10", "169.254.0.0/16",
                    "fc00::/7", "fe80::/10"):
        assert network in deny, network
    assert "/srv/hbp/research" in gateway and "/srv/hbp/life" in gateway       # inaccessible to it
    accounts = (REPO / "deploy" / "accounts.sh").read_text()
    assert "hbp-web" in accounts


# ------------------------------------------------------------------ the Godot world
def test_godot_computer_shows_the_page_on_its_screen():
    from test_realistic_world import GODOT, GodotWorld

    if GODOT is None:
        pytest.skip("no Godot 4.3+ binary (set GODOT_BIN or run get_godot.py)")
    server = GodotWorld()
    try:
        world = server.client(timeout=60)
        world.join("Kit")
        world.place("Kit", 9.8, 2.3, math.pi / 2)
        assert world.act("Kit", Action(verb="sit", target="desk")).events == ["you sat down at the desk"]
        obs = world.act("Kit", Action(verb="open", target="computer"))
        assert "you opened the computer: its screen lit up" in obs.events
        assert [m.text for m in obs.media if m.source == "computer"][0].startswith("Your computer.")
        page = {"title": "Clouds", "text": "Clouds are water that floats.\n" * 60, "url": "https://example.org/c"}
        obs = world.act("Kit", Action(page=page))
        shown = next(m for m in obs.media if m.source == "computer")
        assert (shown.title, shown.url, shown.item, shown.position) == ("Clouds", page["url"], page["url"], 1.0)
        assert shown.duration == 2.0 and shown.text.startswith("Clouds are water")
        state = world.snapshot()["activities"]["computers"]["computer"]
        assert state["on"] and state["title"] == "Clouds"
        assert state["screen_text"].startswith("Clouds\n\nClouds are water that floats.")   # the scene's label
        obs = world.act("Kit", Action(verb="stand"))
        assert "the computer closed: you left the desk" in obs.events
        assert world.snapshot()["activities"]["computers"]["computer"]["screen_text"] == ""
        world.close()
    finally:
        out = server.output()
        server.close()
    assert "SCRIPT ERROR" not in out, out[-4000:]


def test_godot_renders_the_lit_screen():
    import shutil

    np = pytest.importorskip("numpy")
    from test_realistic_world import GODOT, GodotWorld

    if GODOT is None or shutil.which("xvfb-run") is None:
        pytest.skip("rendering needs a Godot binary and xvfb-run")
    server = GodotWorld(render=True)
    try:
        world = server.client(view_size=128, timeout=120)
        world.join("Kit")
        world.place("Kit", 9.8, 2.3, math.pi / 2)
        world.act("Kit", Action(verb="sit", target="desk"))
        dark = np.frombuffer(world.act("Kit", Action(look=(0.0, -0.35))).view, dtype=np.uint8).reshape(128, 128, 3)
        world.act("Kit", Action(verb="open", target="computer"))
        obs = world.act("Kit", Action(page={"title": "Clouds", "text": "Clouds are water.\n" * 30, "url": ""}))
        obs = world.act("Kit", Action())
        lit = np.frombuffer(obs.view, dtype=np.uint8).reshape(128, 128, 3)
        assert lit.astype(int).mean() > dark.astype(int).mean() + 2.0          # the screen lit up in its view
        world.close()
    finally:
        out = server.output()
        server.close()
    assert "SCRIPT ERROR" not in out, out[-4000:]


def test_a_dns_server_that_never_answers_does_not_take_the_next_ones_turn():
    """A server that is up but silent (no answer, no refusal) must not use the whole look-up's
    time: each server gets its share, so the next is asked in time. Before, the first silent
    server waited out the deadline and the working one was never asked."""
    from world.web_gateway import DnsResolver

    dns = FakeDns()
    silent = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    silent.bind(("127.0.0.1", 0))                       # open, and never answers
    try:
        resolver = DnsResolver([f"127.0.0.1:{silent.getsockname()[1]}", f"127.0.0.1:{dns.port}"],
                               timeout=3.0)
        started = time.monotonic()
        found = resolver("web.test", 80)
        assert (socket.AF_INET, ("127.0.0.1", 80)) in found
        assert time.monotonic() - started < 3.0
    finally:
        silent.close()
        dns.close()
