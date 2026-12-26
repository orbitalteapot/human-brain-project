"""The being's one door to the internet: its computer's read-only web gateway.

    python -m world.web_gateway --config /etc/hbp/web-gateway.toml        # serve (hbp-web)
    python -m world.web_gateway search "how do clouds form" --socket /run/hbp-web/web.sock
    python -m world.web_gateway open https://en.wikipedia.org/wiki/Cloud --socket ...
    python -m world.web_gateway status --socket ...

**What it is for** (``docs/computer.md``; the owner's decision). The being has a computer
on the study desk. When it sits there and uses it, it may look things up on the live
internet: search, and read pages as text. Nothing else of the system reaches the internet
(``brain/hub.py``, ``world/home_network.py``): the life, its world and the code it writes
for itself stay on the home network. This process is the only way out, and only for
reading.

**Who may ask.** It listens on a Unix socket. The peer's account is read from the socket
itself (``SO_PEERCRED``), never from anything it says: the life's account (``--life-user``,
``hbp-life``) and the owner's (``--admin-user``) may ask; anyone else is refused before a
byte of theirs is read. On the Spark it runs as its own account, ``hbp-web``
(``deploy/systemd/system/hbp-web-gateway.service``), which owns nothing of the life's or the
record's; the life reaches it only through the socket, and its own unit still allows the
home network only.

**What it does.** Two operations:

* ``search {"query"}`` — through the house's own SearXNG (``searxng``: a ``unix:`` socket
  path, or an ``http://`` address on the home network), JSON API, safe search strict by
  default (``safe_search``). Results whose address is blocked are dropped. Up to
  ``max_results``, numbered, each with its title, address and snippet.
* ``open {"url"}`` — HTTP ``GET`` of one page: https preferred (an address without a
  scheme is tried as https first), http allowed; HTML or plain text only (a PDF or
  anything else is refused: there is no standard-library way to read a PDF reliably);
  no cookies are kept or sent, no JavaScript is run, nothing is downloaded to be run,
  no forms are filled, nothing is posted. HTML becomes readable text: the title,
  headings as ``#`` lines, list items, and every link as a numbered reference ``[n]``
  whose address is in ``links``, so the being can ``open`` one next.

**What it refuses.** Any address that resolves to loopback, private (RFC 1918), link-local,
carrier-grade NAT or a private overlay (``100.64.0.0/10``), multicast, reserved,
documentation or benchmarking ranges, the IPv6 transition ranges (Teredo, 6to4), the home
network (``world/home_network.HOME_RANGES``) or the owner's own list (``refuse``: the
house's public address, say). A name is resolved once, every address it resolves to is
checked (one private address refuses the name: DNS rebinding), and the connection is
made to a checked address, never to the name again. Every redirect is checked the same
way, at most ``redirects`` (5) of them.

**Names** (``resolver``). ``"system"`` (the default) asks this machine's resolver (the C
library: systemd-resolved's stub on Ubuntu, the one home address the unit lets it reach).
Without systemd-resolved, it asks DNS servers itself (``DnsResolver``: UDP, TCP when the
answer is cut, a random query id from a random port, only the server's own answer to the
question asked taken, CNAMEs followed, within ``DNS_SECONDS``): ``"resolv.conf"`` asks
the ``nameserver`` lines of ``resolv_conf`` (``/etc/resolv.conf``), and a list asks those
servers (``["9.9.9.9", "149.112.112.112"]``: public ones need nothing allowed in the unit).
Whichever answers, every address is checked as above. ``resolver_note`` says at start,
and ``python -m world.web_gateway resolver`` on demand, when the servers are on the home
network or this machine, which the unit refuses unless they are allowed. Ports other than ``ports`` (80, 443, 8080, 8443),
addresses with a user name or password in them, and schemes other than http(s) are
refused. Pages are read up to ``max_bytes`` (the rest is cut, and said so), each
operation within ``timeout`` seconds. A **blocklist** (domains and their subdomains,
suffixes like ``.xxx``, ``keyword:`` entries matched inside a host name) refuses sites
and drops search results: the shipped ``world/web-blocklist.txt`` (adult content) and
the owner's own (``/etc/hbp/web-blocklist.txt``), read again when they change.
``robots.txt`` is respected (RFC 9309: a missing one allows all; one that cannot be
read because the server failed allows nothing). A **rate limit** is a safety valve only,
generous by default (the owner chose free use): ``rate_per_minute``.

**Privacy.** Before a search or an address leaves the house, ``world/web_privacy.py``
strips the names of everyone the house knows (the participants registry, the
household, the owner's list), email addresses and phone numbers; the reply says whether
it did (``sanitised``) and how many of each (``removed``), never what.

**What it keeps.** An audit log of its own (``audit_log``, JSON lines; the being's code
cannot write it): each operation, who asked, the query or address as it left the
house, refused and why, how much came back and its SHA-256. Never the page's text. The
life writes the same as ``web`` rows into the research record (``docs/computer.md``).

**On another PC** (``world/web_remote.py``; the owner's choice, so the Spark can be cut off
the internet): this process runs on the gateway PC with ``listen`` (one TCP port, the
Spark's address alone, TLS 1.3 with a pre-shared key) and ``audit_detail = "minimal"`` (no
query or address in its log), and on the Spark a relay answers this socket in its place
(``remote``), strips the names there, and asks it.

**The protocol** is the record writer's (``brain/research/recorder.py``): a 4-byte
big-endian length, then that many bytes of UTF-8 JSON. A request is ``{"op": ...}``; a
reply ``{"ok": true, "result": {...}}`` or ``{"ok": false, "error": {"type", "message"}}``.
A refusal of the internet's kind (a private address, the blocklist, robots.txt, a PDF)
is a result, ``{"refused": true, "reason": ...}``, so the life can record it.

The standard library only (``http.client``, ``html.parser``, ``urllib.robotparser``).
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import ipaddress
import json
import os
import re
import secrets
import signal
import socket
import ssl
import stat
import struct
import sys
import threading
import time
import tomllib
import zlib
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union
from urllib.parse import quote, urlencode, urljoin, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser

from .home_network import HOME_RANGES, IsolationError, check_url, home_connection
from .web_privacy import Sanitiser

PathLike = Union[str, Path]

PROTOCOL = 1
#: Where the system unit puts the socket, and the variable the life's unit sets.
DEFAULT_SOCKET = "/run/hbp-web/web.sock"
SOCKET_ENV = "HBP_WEB_SOCKET"
DEFAULT_CONFIG = "/etc/hbp/web-gateway.toml"
#: The blocklist shipped with the code (adult content); the owner's extends it.
SHIPPED_BLOCKLIST = Path(__file__).resolve().with_name("web-blocklist.txt")
OWNER_BLOCKLIST = "/etc/hbp/web-blocklist.txt"
#: How it introduces itself: a generic reader, nothing about the house.
USER_AGENT = "Mozilla/5.0 (compatible; ReadOnlyReader/1.0; text only)"
ROBOTS_AGENT = "ReadOnlyReader"
SAFE_SEARCH = {"strict": 2, "moderate": 1, "off": 0}
PAGE_TYPES = ("text/html", "application/xhtml+xml", "text/plain")
REDIRECTS = (301, 302, 303, 307, 308)
MAX_REQUEST = 64 * 1024
MAX_QUERY = 400
MAX_URL = 2048
MAX_LINKS = 200
IO_SECONDS = 10.0
_HEADER = struct.Struct(">I")
#: Ranges never reached whatever ``ipaddress`` says of them (relay anycast, NAT64 for
#: local use, the old site-local range).
NEVER = tuple(ipaddress.ip_network(n) for n in ("192.88.99.0/24", "64:ff9b:1::/48", "fec0::/10"))
OVERLAY = ipaddress.ip_network("100.64.0.0/10")
NAT64 = ipaddress.ip_network("64:ff9b::/96")

DEFAULTS: Dict[str, Any] = {
    "socket": DEFAULT_SOCKET,
    "life_user": ["hbp-life"],
    "admin_user": [],
    "searxng": "unix:/run/hbp-searxng/searxng.sock",
    "safe_search": "strict",
    "language": "",
    "max_results": 10,
    "blocklist": [str(SHIPPED_BLOCKLIST), OWNER_BLOCKLIST],
    "names": [],
    "owner_names": [],
    "max_bytes": 2_000_000,
    "max_chars": 200_000,
    "timeout": 20.0,
    "redirects": 5,
    "rate_per_minute": 120,
    "ports": [80, 443, 8080, 8443],
    "refuse": [],
    "robots": True,
    "audit_log": "",
    "user_agent": USER_AGENT,
    "resolver": "system",            # "system" | "resolv.conf" | ["9.9.9.9", ...] (DnsResolver)
    "resolv_conf": "/etc/resolv.conf",
    # "full": the query and the address as they left the house, the reason of a refusal and the
    # page's SHA-256; "minimal" (the gateway PC): when, what kind, who, refused and its code, how
    # much came back, never a query, an address, a host or a hash.
    "audit_detail": "full",
    # The gateway on another PC (world/web_remote.py). On the Spark (the relay): its address and
    # the key shared with it; on the gateway PC: where it listens, its key, and the Spark's
    # address(es), the only ones it answers.
    "remote": "",
    "remote_key": "",
    "listen": "",
    "listen_key": "",
    "listen_from": [],
}
AUDIT_DETAIL = ("full", "minimal")


class Refused(Exception):
    """What the gateway will not do for a look-up (its reason is said to the being)."""

    def __init__(self, reason: str, code: str = "refused"):
        super().__init__(reason)
        self.reason, self.code = reason, code


class GatewayError(RuntimeError):
    """The gateway did not answer, or answered outside the protocol."""


class GatewayRefused(PermissionError):
    """The gateway refused this account, or this request."""


# ------------------------------------------------------------------ addresses
def refusal_for(text: str, allow: Sequence[ipaddress._BaseNetwork] = (),
                refuse: Sequence[ipaddress._BaseNetwork] = ()) -> Optional[str]:
    """None if ``text`` is a public address the gateway may connect to; else why not.

    ``allow``: ranges treated as public anyway (tests only: a fake server on loopback).
    ``refuse``: the owner's extra ranges never reached."""
    try:
        address = ipaddress.ip_address(str(text).strip("[]").split("%")[0])
    except ValueError:
        return f"{text!r} is not an address"
    for network in allow:
        if network.version == address.version and address in network:
            return None
    if address.version == 6:
        mapped = address.ipv4_mapped
        if mapped is not None:
            inner = refusal_for(str(mapped), allow, refuse)
            return f"{address} is an IPv4-mapped address: {inner}" if inner else None
        if address in NAT64:
            inner_v4 = ipaddress.IPv4Address(int(address) & 0xFFFFFFFF)
            inner = refusal_for(str(inner_v4), allow, refuse)
            return f"{address} is a NAT64 address: {inner}" if inner else None
        if address.teredo is not None or address.sixtofour is not None:
            return f"{address} is a transition address (Teredo or 6to4), which can lead anywhere"
    for network in refuse:
        if network.version == address.version and address in network:
            return f"{address} is on the owner's list of addresses never reached"
    if address.is_loopback:
        return f"{address} is this machine (loopback)"
    if address.is_link_local:
        return f"{address} is link-local"
    if address.version == 4 and address in OVERLAY:
        return f"{address} is carrier-grade NAT or the house's private overlay (100.64.0.0/10)"
    if any(address in network for network in HOME_RANGES if network.version == address.version):
        return f"{address} is a private address: the home network"
    if address.is_multicast:
        return f"{address} is multicast"
    if address.is_unspecified:
        return f"{address} is unspecified"
    if any(address in network for network in NEVER if network.version == address.version):
        return f"{address} is a special-purpose address"
    if address.is_reserved or address.is_private or not address.is_global:
        return f"{address} is not a public address (reserved, documentation or benchmarking)"
    return None


def _networks(values: Iterable[str]) -> List[ipaddress._BaseNetwork]:
    return [ipaddress.ip_network(str(v), strict=False) for v in values]


def system_resolver(host: str, port: int) -> List[Tuple[int, Tuple]]:
    """``[(family, sockaddr)]`` for a name, from this machine's resolver."""
    infos = socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM, socket.IPPROTO_TCP)
    seen, out = set(), []
    for family, _, _, _, where in infos:
        if (family, where[0]) not in seen:
            seen.add((family, where[0]))
            out.append((family, where))
    return out


# ------------------------------------------------------------------ names, without systemd-resolved
#: systemd-resolved's stub resolver: the one home address the gateway's unit allows.
RESOLVED_STUB = "127.0.0.53"
#: Docker's embedded name server, in a container's own network namespace (deploy/compose.yaml:
#: the gateway's firewall, deploy/container/fence.py, lets the namespace's loopback through).
DOCKER_DNS = "127.0.0.11"
#: What the gateway's unit refuses (``IPAddressDeny`` in
#: ``deploy/systemd/system/hbp-web-gateway.service``; a test keeps the two the same): a DNS
#: server in these ranges must be allowed by address in a drop-in.
UNIT_DENIED = tuple(ipaddress.ip_network(n) for n in (
    "0.0.0.0/8", "10.0.0.0/8", "100.64.0.0/10", "127.0.0.0/8", "169.254.0.0/16", "172.16.0.0/12",
    "192.168.0.0/16", "198.18.0.0/15", "224.0.0.0/4", "240.0.0.0/4", "::1/128", "fc00::/7", "fe80::/10",
    "ff00::/8"))
#: Seconds for one name, every server and both address families together.
DNS_SECONDS = 5.0
DNS_A, DNS_CNAME, DNS_AAAA = 1, 5, 28
_DNS_HEADER = struct.Struct(">HHHHHH")
_DNS_MAX = 65535
_CNAME_HOPS = 8


def nameservers(path: PathLike = "/etc/resolv.conf") -> List[str]:
    """The ``nameserver`` addresses of a resolv.conf, at most three, as the C library reads
    them (comments and other lines passed over; an address that is not one, left out)."""
    out: List[str] = []
    try:
        lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return out
    for line in lines:
        words = line.split("#", 1)[0].split(";", 1)[0].split()
        if len(words) >= 2 and words[0] == "nameserver":
            try:
                ipaddress.ip_address(words[1].split("%", 1)[0])
            except ValueError:
                continue
            if words[1] not in out:
                out.append(words[1])
    return out[:3]


def _server(text: str) -> Tuple[int, Tuple]:
    """``(family, sockaddr)`` of a DNS server given as ``1.2.3.4``, ``1.2.3.4:5353``,
    ``2001:db8::1``, ``[2001:db8::1]:5353`` or ``fe80::1%eth0``."""
    text = str(text).strip()
    port = 53
    if text.startswith("["):
        host, _, rest = text[1:].partition("]")
        if rest.startswith(":"):
            port = int(rest[1:])
    elif text.count(":") == 1:
        host, _, number = text.partition(":")
        port = int(number)
    else:
        host = text
    address = ipaddress.ip_address(host.split("%", 1)[0])
    if not 0 < port < 65536:
        raise ValueError(f"{text}: no such port")
    if address.version == 6:
        scope = socket.if_nametoindex(host.split("%", 1)[1]) if "%" in host else 0
        return socket.AF_INET6, (str(address), port, 0, scope)
    return socket.AF_INET, (str(address), port)


def _dns_name(host: str) -> bytes:
    """A host name as DNS writes it (labels, IDNA for letters beyond ASCII)."""
    name = host.rstrip(".").lower()
    if not name or len(name) > 253:
        raise UnicodeError(f"{host!r} is not a host name")
    out = b""
    for label in name.split("."):
        raw = label.encode("idna")
        if not 0 < len(raw) <= 63:
            raise UnicodeError(f"{host!r} is not a host name")
        out += bytes([len(raw)]) + raw
    return out + b"\0"


def _read_name(data: bytes, offset: int) -> Tuple[str, int]:
    """A (possibly compressed) name at ``offset``: the name, and where it ends in place."""
    labels: List[str] = []
    end, jumps = None, 0
    while True:
        if offset >= len(data):
            raise ValueError("a name runs past the answer")
        length = data[offset]
        if length & 0xC0 == 0xC0:
            if offset + 1 >= len(data) or jumps > 32:
                raise ValueError("a bad name pointer")
            if end is None:
                end = offset + 2
            offset, jumps = ((length & 0x3F) << 8) | data[offset + 1], jumps + 1
            continue
        if length & 0xC0:
            raise ValueError("a bad label")
        offset += 1
        if length == 0:
            break
        if offset + length > len(data):
            raise ValueError("a label runs past the answer")
        labels.append(data[offset:offset + length].decode("ascii", "replace").lower())
        offset += length
    return ".".join(labels), (end if end is not None else offset)


def _dns_answer(data: bytes, ident: int, name: bytes, qtype: int) -> Tuple[int, bool, List[Tuple[str, int, str]]]:
    """``(rcode, truncated, [(owner, type, value)])`` of an answer to exactly the question
    asked (``ident``, ``name``, ``qtype``), else ValueError: an answer to another question,
    or from someone guessing, is not taken."""
    if len(data) < _DNS_HEADER.size:
        raise ValueError("a short answer")
    got, flags, questions, answers, _, _ = _DNS_HEADER.unpack_from(data)
    if got != ident or not flags & 0x8000 or (flags >> 11) & 0xF:
        raise ValueError("not the answer to its question")
    if questions != 1:
        raise ValueError("an answer to another question")
    offset = _DNS_HEADER.size
    end = offset + len(name)
    if data[offset:end].lower() != name or data[end:end + 4] != struct.pack(">HH", qtype, 1):
        raise ValueError("an answer to another question")
    offset = end + 4
    records: List[Tuple[str, int, str]] = []
    for _ in range(answers):
        owner, offset = _read_name(data, offset)
        if offset + 10 > len(data):
            raise ValueError("a record runs past the answer")
        kind, klass, _, length = struct.unpack_from(">HHIH", data, offset)
        offset += 10
        if offset + length > len(data):
            raise ValueError("a record runs past the answer")
        if klass == 1 and kind == DNS_A and length == 4:
            records.append((owner, kind, str(ipaddress.IPv4Address(data[offset:offset + 4]))))
        elif klass == 1 and kind == DNS_AAAA and length == 16:
            records.append((owner, kind, str(ipaddress.IPv6Address(data[offset:offset + 16]))))
        elif klass == 1 and kind == DNS_CNAME:
            records.append((owner, kind, _read_name(data, offset)[0]))
        offset += length
    return flags & 0xF, bool(flags & 0x0200), records


class DnsResolver:
    """Names resolved by asking DNS servers itself (``resolver``: ``"resolv.conf"`` or a
    list of servers), for a machine without systemd-resolved: UDP, TCP when the answer is
    cut, a random query id from a random port on a socket connected to the server (the
    kernel drops datagrams from anyone else), only an answer to the very question asked,
    CNAMEs followed (``_CNAME_HOPS``), all within ``timeout``. A server that fails or
    refuses, the next is asked. It returns what it was told; ``Gateway._addresses``
    checks every address (a private one refuses the name), as with the system's."""

    def __init__(self, servers: Sequence[str], timeout: float = DNS_SECONDS):
        self.servers = [_server(s) for s in servers]
        if not self.servers:
            raise ValueError("no DNS server to ask")
        self.names = [str(s) for s in servers]
        self.timeout = float(timeout)

    def __call__(self, host: str, port: int) -> List[Tuple[int, Tuple]]:
        deadline = time.monotonic() + self.timeout
        found: List[Tuple[int, Tuple]] = []
        for qtype in (DNS_A, DNS_AAAA):
            for address in self._lookup(host, qtype, deadline):
                if qtype == DNS_A:
                    entry = (socket.AF_INET, (address, port))
                else:
                    entry = (socket.AF_INET6, (address, port, 0, 0))
                if entry not in found:
                    found.append(entry)
        if not found:
            raise socket.gaierror(f"{host} has no address")
        return found

    def _lookup(self, host: str, qtype: int, deadline: float) -> List[str]:
        """The addresses of type ``qtype`` (A or AAAA) for ``host``, following its CNAME chain
        as the answers give it, and asking again for the name the chain ends at when an answer
        stops there (``_CNAME_HOPS`` names at most). Empty for a name that does not exist
        (NXDOMAIN)."""
        name = host.rstrip(".").lower()
        for _ in range(_CNAME_HOPS):
            rcode, records = self._ask(name, qtype, deadline)
            if rcode == 3:                                         # no such name
                return []
            chain, followed = {name}, False
            for owner, kind, value in records:                     # the chain, in the order given
                if kind == DNS_CNAME and owner in chain:
                    name = value.rstrip(".")
                    chain.add(name)
                    followed = True
            addresses = [value for owner, kind, value in records if kind == qtype and owner in chain]
            if addresses or not followed:
                return addresses
            # The chain ends at a name this answer gave no address for: ask for that one.
        raise socket.gaierror(f"{host}: more than {_CNAME_HOPS} names in a row")

    def _ask(self, name: str, qtype: int, deadline: float) -> Tuple[int, List[Tuple[str, int, str]]]:
        """Ask each server in turn for ``name``'s records of ``qtype`` (a fresh random id each
        time), over UDP and again over TCP when the answer was cut, until one answers or
        ``deadline`` passes; each server waits its share of the time left. Returns ``(rcode, records)`` for an answer or "no such name";
        raises the last failure when no server gave either."""
        wire = _dns_name(name)
        last: Exception = socket.gaierror(f"{name}: no DNS server answered")
        for turn, (family, where) in enumerate(self.servers):
            now = time.monotonic()
            if now >= deadline:
                break
            # Each server waits its share of the time left, not all of it: a server that is up but
            # silent would otherwise use the whole look-up, and the next would never be asked.
            share = now + (deadline - now) / (len(self.servers) - turn)
            ident = secrets.randbits(16)
            # Flags 0x0100: a standard query, recursion desired; one question, no other records.
            query = _DNS_HEADER.pack(ident, 0x0100, 1, 0, 0, 0) + wire + struct.pack(">HH", qtype, 1)
            try:
                rcode, truncated, records = self._udp(family, where, query, ident, wire, qtype, share)
                if truncated:
                    rcode, _, records = self._tcp(family, where, query, ident, wire, qtype, share)
            except (OSError, ValueError) as error:
                last = error if isinstance(error, OSError) else socket.gaierror(f"{name}: {error}")
                continue
            if rcode in (0, 3):
                return rcode, records
            last = socket.gaierror(f"{name}: the DNS server {where[0]} answered with code {rcode}")
        raise last if isinstance(last, OSError) else socket.gaierror(str(last))

    @staticmethod
    def _udp(family: int, where: Tuple, query: bytes, ident: int, wire: bytes, qtype: int,
             deadline: float) -> Tuple[int, bool, List[Tuple[str, int, str]]]:
        """One question over UDP on a socket connected to the server (the kernel drops
        datagrams from anyone else), waiting until ``deadline`` for a datagram that answers
        it: one that is not its answer is passed over. Returns ``(rcode, truncated,
        records)``."""
        with socket.socket(family, socket.SOCK_DGRAM) as sock:
            sock.connect(where)                              # only the server's datagrams arrive
            sock.send(query)
            while True:
                left = deadline - time.monotonic()
                if left <= 0:
                    raise socket.timeout("the DNS server took too long")
                sock.settimeout(left)
                data = sock.recv(_DNS_MAX)
                try:
                    return _dns_answer(data, ident, wire, qtype)
                except ValueError:
                    continue                                 # not its answer: keep waiting

    @staticmethod
    def _tcp(family: int, where: Tuple, query: bytes, ident: int, wire: bytes, qtype: int,
             deadline: float) -> Tuple[int, bool, List[Tuple[str, int, str]]]:
        with socket.socket(family, socket.SOCK_STREAM) as sock:
            sock.settimeout(max(deadline - time.monotonic(), 0.01))
            sock.connect(where)
            sock.sendall(struct.pack(">H", len(query)) + query)
            size = struct.unpack(">H", _exactly(sock, 2, deadline))[0]
            return _dns_answer(_exactly(sock, size, deadline), ident, wire, qtype)


def make_resolver(setting: Any = "system", resolv_conf: PathLike = "/etc/resolv.conf",
                  timeout: float = DNS_SECONDS) -> Callable[[str, int], List[Tuple[int, Tuple]]]:
    """The resolver the settings name: ``"system"`` (this machine's), ``"resolv.conf"``
    (its ``nameserver`` lines, asked by ``DnsResolver``), or a list of DNS servers."""
    if setting in (None, "", "system"):
        return system_resolver
    if setting == "resolv.conf":
        servers = nameservers(resolv_conf)
        if not servers:
            raise ValueError(f"resolver = \"resolv.conf\", but {resolv_conf} names no nameserver")
        return DnsResolver(servers, timeout)
    if isinstance(setting, str):
        setting = [setting]
    if isinstance(setting, (list, tuple)) and all(isinstance(s, str) for s in setting):
        return DnsResolver(list(setting), timeout)
    raise ValueError(f"resolver is \"system\", \"resolv.conf\" or a list of DNS servers, not {setting!r}")


def resolver_servers(setting: Any = "system", resolv_conf: PathLike = "/etc/resolv.conf") -> List[str]:
    """The addresses names are sent to under ``setting`` (for ``"system"``: what
    ``resolv_conf`` names, as the C library would ask)."""
    if setting in (None, "", "system", "resolv.conf"):
        return nameservers(resolv_conf)
    return [str(s) for s in ([setting] if isinstance(setting, str) else setting)]


def resolver_note(setting: Any = "system", resolv_conf: PathLike = "/etc/resolv.conf") -> Optional[str]:
    """What the owner must do for names to resolve inside the gateway's unit, or None: the
    unit refuses the home network and this machine (``IPAddressDeny``) but systemd-resolved's
    stub, so a DNS server there must be allowed by address in a drop-in, or a public one
    given (``resolver = ["9.9.9.9", "149.112.112.112"]``, nothing to allow)."""
    blocked = []
    for text in resolver_servers(setting, resolv_conf):
        try:
            host = _server(text)[1][0]
        except (ValueError, OSError):
            continue
        address = ipaddress.ip_address(host)
        if host == DOCKER_DNS and os.environ.get("HBP_CONTAINER"):
            continue                 # Docker's own name server, on the container's loopback: its firewall allows it
        if host != RESOLVED_STUB and any(address in n for n in UNIT_DENIED if n.version == address.version):
            blocked.append(host)
    if not blocked:
        return None
    allow = " ".join(f"{h}/{32 if ':' not in h else 128}" for h in blocked)
    where = f"the nameservers of {resolv_conf}" if setting in (None, "", "system", "resolv.conf") else "its resolver setting"
    return (f"names are resolved by {', '.join(blocked)} ({where}), which the gateway's unit refuses (the "
            f"home network, or this machine): allow it with `sudo systemctl edit hbp-web-gateway` ([Service] "
            f"IPAddressAllow={allow}), or give public DNS servers in its settings (resolver = "
            f"[\"9.9.9.9\", \"149.112.112.112\"]: nothing to allow)")


# ------------------------------------------------------------------ the blocklist
class Blocklist:
    """Sites it never opens and search results it drops. Each line of each file: a domain
    (``example.com``: it and every subdomain), a suffix (``.xxx``, ``*.example``), or
    ``keyword:word`` (any host name containing it); ``#`` comments. Files are read again
    when they change; a missing file adds nothing."""

    def __init__(self, paths: Sequence[PathLike] = (), entries: Sequence[str] = ()):
        self.paths = [Path(p) for p in paths]
        self.given = list(entries)
        self._lock = threading.Lock()
        self._stamp: Tuple = ()
        self.domains: set = set()
        self.keywords: List[str] = []
        self._load()

    def _load(self) -> None:
        """Read the blocklist again when a file changed (or was never read): the entries given
        and each file's lines, a ``#`` comment cut off, as domains (``*.`` and dots trimmed)
        and ``keyword:`` entries. A file that cannot be read adds nothing."""
        with self._lock:
            stamp = []
            for path in self.paths:
                try:
                    info = path.stat()
                    stamp.append((str(path), info.st_mtime_ns, info.st_size))
                except OSError:
                    stamp.append((str(path), None))
            if tuple(stamp) == self._stamp and (self.domains or self.keywords or not stamp):
                return
            lines = list(self.given)
            for path in self.paths:
                try:
                    lines += path.read_text(encoding="utf-8").splitlines()
                except OSError:
                    pass
            domains, keywords = set(), []
            for line in lines:
                entry = line.split("#", 1)[0].strip().lower()
                if not entry:
                    continue
                if entry.startswith("keyword:"):
                    word = entry[len("keyword:"):].strip()
                    if word:
                        keywords.append(word)
                    continue
                entry = entry.removeprefix("*.").strip(".")
                if entry:
                    domains.add(entry)
            self.domains, self.keywords, self._stamp = domains, keywords, tuple(stamp)

    def blocked(self, host: str) -> Optional[str]:
        """The entry that blocks ``host``, or None."""
        self._load()
        host = (host or "").lower().rstrip(".")
        labels = host.split(".")
        for i in range(len(labels)):
            candidate = ".".join(labels[i:])
            if candidate in self.domains:
                return candidate
        for word in self.keywords:
            if word in host:
                return f"keyword:{word}"
        return None

    def __len__(self) -> int:
        self._load()
        return len(self.domains) + len(self.keywords)


# ------------------------------------------------------------------ HTML as text
_SKIP = {"script", "style", "noscript", "template", "svg", "math", "iframe", "object", "embed",
         "canvas", "form", "button", "select", "textarea", "head", "audio", "video", "map"}
_VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param",
         "source", "track", "wbr"}
_BLOCK = {"p", "div", "section", "article", "header", "footer", "nav", "aside", "main", "blockquote",
          "table", "tr", "ul", "ol", "dl", "dt", "dd", "figure", "figcaption", "address", "details",
          "summary", "caption", "tbody", "thead", "tfoot"}
_HEADINGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}


class Reader(HTMLParser):
    """HTML read as a person would read it aloud: the title, the headings, paragraphs,
    list items, and links as ``[n]`` references (``links``). Scripts, styles, forms and
    anything else that is not text are passed over, never run."""

    def __init__(self, base: str, max_links: int = MAX_LINKS):
        super().__init__(convert_charrefs=True)
        self.base = base
        self.max_links = max_links
        self.title = ""
        self.links: List[Dict[str, Any]] = []
        self._numbers: Dict[str, int] = {}
        self._out: List[str] = []
        self._skip = 0
        self._in_title = False
        self._pre = 0
        self._link: Optional[Tuple[str, int]] = None        # (url, length of out when it began)
        self._breaks = 0                                     # line breaks waiting for the next text

    # -------------------------------------------------------------- the parser
    def handle_starttag(self, tag: str, attrs) -> None:
        """An element begins: the title is collected apart; a skipped element (script, style,
        a form...) hides everything inside it; a heading becomes a ``#`` line, a list item a
        ``-`` line, a block a paragraph or a line, a table cell a space; a link to an http(s)
        address begins."""
        tag = tag.lower()
        if tag == "title":
            self._in_title = True
            return
        if tag == "body":
            self._skip = 0                                  # a head left unclosed ends here
            return
        if tag in _SKIP:
            if tag not in _VOID:
                self._skip += 1
            return
        if self._skip:
            return
        if tag in _HEADINGS:
            self._newline(2)
            self._emit("#" * _HEADINGS[tag] + " ")
        elif tag == "li":
            self._newline(1)
            self._emit("- ")
        elif tag == "br":
            self._newline(1)
        elif tag == "hr":
            self._newline(2)
        elif tag == "pre":
            self._newline(2)
            self._pre += 1
        elif tag in ("td", "th"):
            self._emit(" ")
        elif tag in _BLOCK:
            self._newline(2 if tag in ("p", "blockquote", "table") else 1)
        elif tag == "a":
            href = dict(attrs).get("href")
            if href:
                url = urljoin(self.base, href.strip())
                if urlsplit(url).scheme in ("http", "https"):
                    self._link = (url.split("#", 1)[0] or url, len(self._out))

    def handle_endtag(self, tag: str) -> None:
        """An element ends: a skipped one ends its hiding; a link ends and, when it has text,
        gets its number ``[n]`` after that text; a heading, a block or a list item ends its
        line or paragraph."""
        tag = tag.lower()
        if tag == "title":
            self._in_title = False
            return
        if tag in _SKIP:
            if tag not in _VOID and self._skip:
                self._skip -= 1
            return
        if self._skip:
            return
        if tag == "a" and self._link is not None:
            url, start = self._link
            self._link = None
            text = " ".join("".join(self._out[start:]).split())
            if text:
                number = self._number(url, text)
                if number:
                    self._emit(f" [{number}]")
        elif tag in _HEADINGS or tag in ("p", "blockquote", "table"):
            self._newline(2)
        elif tag == "pre":
            self._pre = max(self._pre - 1, 0)
            self._newline(2)
        elif tag in _BLOCK or tag == "li":
            self._newline(1)

    def handle_data(self, data: str) -> None:
        """Text: kept for the title, nothing inside a skipped element, as it is inside
        ``pre``, and otherwise with its white space made single."""
        if self._in_title:
            self.title += data
            return
        if self._skip:
            return
        if self._pre:
            self._emit(data)
            return
        data = re.sub(r"\s+", " ", data)
        if data.strip() or not self._breaks:
            self._emit(data)

    # -------------------------------------------------------------- helpers
    def _newline(self, count: int) -> None:
        """A line break (1) or a paragraph break (2) before the next text; breaks in a row
        are one break, the larger."""
        self._breaks = max(self._breaks, count)

    def _emit(self, text: str) -> None:
        if self._breaks:
            self._out.append("\n" * self._breaks)
            self._breaks = 0
        self._out.append(text)

    def _number(self, url: str, text: str) -> int:
        if url in self._numbers:
            return self._numbers[url]
        if len(self.links) >= self.max_links:
            return 0
        number = len(self.links) + 1
        self._numbers[url] = number
        self.links.append({"n": number, "url": url, "text": text[:200]})
        return number

    def text(self) -> str:
        """The text read so far: lines trimmed of extra spaces, empty lines dropped, and
        paragraphs one blank line apart."""
        raw = "".join(self._out)
        paragraphs = []
        for block in re.split(r"\n\s*\n", raw):
            lines = [re.sub(r"[ \t\u00a0]+", " ", line).strip() for line in block.split("\n")]
            lines = [line for line in lines if line]
            if lines:
                paragraphs.append("\n".join(lines))
        return "\n\n".join(paragraphs).strip()


def read_html(html: str, base: str) -> Tuple[str, str, List[Dict[str, Any]]]:
    """``(title, text, links)`` of an HTML page."""
    reader = Reader(base)
    try:
        reader.feed(html)
        reader.close()
    except Exception:  # noqa: BLE001 — a broken page still gives what was read of it
        pass
    return " ".join(reader.title.split()), reader.text(), reader.links


# ------------------------------------------------------------------ connections
class _PinnedHTTP(http.client.HTTPConnection):
    """A connection to ``host`` made to one already-checked address (never resolved again)."""

    def __init__(self, host: str, port: int, addresses: Sequence[Tuple[int, Tuple]], timeout: float):
        super().__init__(host, port, timeout=timeout)
        self._addresses = list(addresses)
        self._create_connection = self._pinned

    def _pinned(self, address, timeout=None, source_address=None, *args, **kwargs):
        last: Optional[OSError] = None
        for family, where in self._addresses:
            sock = socket.socket(family, socket.SOCK_STREAM)
            try:
                sock.settimeout(self.timeout)
                sock.connect(where)
                return sock
            except OSError as error:
                last = error
                sock.close()
        raise last if last is not None else OSError(f"cannot connect to {self.host}")


class _PinnedHTTPS(http.client.HTTPSConnection):
    """HTTPS to ``host``, made to one of ``addresses`` (already checked, never resolved
    again), the certificate checked for ``host``."""

    def __init__(self, host: str, port: int, addresses: Sequence[Tuple[int, Tuple]], timeout: float,
                 context: ssl.SSLContext):
        super().__init__(host, port, timeout=timeout, context=context)
        self._addresses = list(addresses)
        self._create_connection = _PinnedHTTP._pinned.__get__(self)      # the same pinning


class _UnixHTTP(http.client.HTTPConnection):
    """HTTP over a Unix socket (SearXNG served on one only the gateway may open)."""

    def __init__(self, path: str, timeout: float):
        super().__init__("localhost", timeout=timeout)
        self._path = path

    def connect(self) -> None:
        """Connect to the Unix socket at its path."""
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        try:
            sock.connect(self._path)
        except OSError:
            sock.close()
            raise
        self.sock = sock


class _HomeHTTP(http.client.HTTPConnection):
    """HTTP to an address on the home network only (``home_network.home_connection``)."""

    def __init__(self, host: str, port: int, timeout: float):
        super().__init__(host, port, timeout=timeout)
        self._create_connection = home_connection


@dataclass
class Response:
    """A page as it came back: where it ended up (after ``redirects``), its status, content
    type, charset, the body (up to the size limit: ``truncated`` when cut) and the headers
    (never a cookie)."""

    url: str
    status: int
    content_type: str
    charset: str
    body: bytes
    truncated: bool
    redirects: List[str] = field(default_factory=list)
    headers: Dict[str, str] = field(default_factory=dict)


# ------------------------------------------------------------------ the gateway
class Gateway:
    """The rules, in process (the server below puts a socket in front of it).

    ``resolver(host, port) -> [(family, sockaddr)]`` and ``allow`` (ranges treated as
    public) are for tests: a fake web server on loopback is reached by giving its name to
    the resolver and its address to ``allow``; nothing else private is."""

    def __init__(self, config: Optional[Dict[str, Any]] = None, *,
                 resolver: Optional[Callable[[str, int], List[Tuple[int, Tuple]]]] = None,
                 allow: Sequence[str] = (), clock: Callable[[], float] = time.monotonic,
                 log: Callable[[str], None] = print):
        self.config = {**DEFAULTS, **(config or {})}
        cfg = self.config
        if cfg["safe_search"] not in SAFE_SEARCH:
            raise ValueError(f"safe_search is one of {', '.join(SAFE_SEARCH)}, not {cfg['safe_search']!r}")
        if cfg["audit_detail"] not in AUDIT_DETAIL:
            raise ValueError(f"audit_detail is one of {', '.join(AUDIT_DETAIL)}, not {cfg['audit_detail']!r}")
        # Names: this machine's resolver, or DNS servers it asks itself (no systemd-resolved).
        self.resolver = resolver if resolver is not None else make_resolver(cfg["resolver"], cfg["resolv_conf"])
        self.allow = _networks(allow)
        self.refuse = _networks(cfg["refuse"])
        self.ports = None if cfg["ports"] in (None, "any") else {int(p) for p in cfg["ports"]}
        self.blocklist = Blocklist(cfg["blocklist"])
        self.sanitiser = Sanitiser(cfg["names"], cfg["owner_names"])
        self.clock = clock
        self.log = log
        self.context = ssl.create_default_context()
        self._robots: Dict[str, Tuple[float, Optional[RobotFileParser], bool]] = {}
        self._robots_lock = threading.Lock()
        self._bucket = float(max(int(cfg["rate_per_minute"]), 1))
        self._bucket_at = clock()
        self._bucket_lock = threading.Lock()
        self._audit_lock = threading.Lock()
        self.counts = {"search": 0, "open": 0, "refused": 0, "sanitised": 0}

    # -------------------------------------------------------------- the operations
    def search(self, query: str, page: int = 1, who: str = "") -> Dict[str, Any]:
        """A search through the house's SearXNG, safe search on; a result dict (refusals
        included, ``refused``/``reason``)."""
        # Cleaned whole, then cut: a cut first could leave half a phone number too short to be seen.
        cleaned = self.sanitiser.clean(" ".join(str(query or "").split()))
        cleaned.text = cleaned.text[:MAX_QUERY]
        result: Dict[str, Any] = {"op": "search", "query": cleaned.text, "sanitised": cleaned.changed,
                                  "removed": cleaned.removed, "results": [], "count": 0,
                                  "safe_search": self.config["safe_search"], "refused": False}
        try:
            if not cleaned.text.strip():
                raise Refused("there is nothing to search for", "empty")
            self._spend()
            result["results"] = self._searxng(cleaned.text, max(int(page or 1), 1))
            result["count"] = len(result["results"])
        except Refused as refusal:
            result.update(refused=True, reason=refusal.reason, code=refusal.code)
        return self._done(result, who)

    def open(self, url: str, who: str = "") -> Dict[str, Any]:
        """One page, read as text; a result dict (refusals included). The address is cleaned
        whole; one longer than ``MAX_URL`` is then refused (``_check``), never cut."""
        asked = str(url or "").strip()
        if asked and "://" not in asked:
            asked = "https://" + asked
        cleaned = self.sanitiser.clean_url(asked)
        result: Dict[str, Any] = {"op": "open", "requested": cleaned.text[:MAX_URL], "url": cleaned.text[:MAX_URL],
                                  "sanitised": cleaned.changed, "removed": cleaned.removed, "refused": False}
        try:
            if not asked:
                raise Refused("there is no address to open", "empty")
            self._spend()
            deadline = self.clock() + float(self.config["timeout"])
            try:
                response = self._get(cleaned.text, deadline, PAGE_TYPES, int(self.config["max_bytes"]))
            except Refused as refusal:
                # https preferred; an address given without a scheme may still be http only
                if refusal.code != "connect" or str(url).strip().lower().startswith(("https:", "http:")):
                    raise
                plain = "http://" + cleaned.text.split("://", 1)[1]
                response = self._get(plain, deadline, PAGE_TYPES, int(self.config["max_bytes"]))
            result.update(self._page(response))
        except Refused as refusal:
            result.update(refused=True, reason=refusal.reason, code=refusal.code)
        return self._done(result, who)

    def status(self) -> Dict[str, Any]:
        """What it is, for ``status`` and the start-up line: the protocol, safe search, where
        its search engine is, the blocklist's size, how names are resolved, how many names it
        strips, robots.txt, the rate limit, and its counts."""
        return {"protocol": PROTOCOL, "safe_search": self.config["safe_search"],
                "searxng": _where(self.config["searxng"]), "blocklist": len(self.blocklist),
                "resolver": ("dns " + ", ".join(self.resolver.names)) if isinstance(self.resolver, DnsResolver)
                else "system" if self.resolver is system_resolver else "given",
                "names": self.sanitiser.count, "robots": bool(self.config["robots"]),
                "rate_per_minute": int(self.config["rate_per_minute"]), "counts": dict(self.counts)}

    # -------------------------------------------------------------- the pieces
    def _done(self, result: Dict[str, Any], who: str) -> Dict[str, Any]:
        op = result["op"]
        self.counts[op] = self.counts.get(op, 0) + 1
        if result.get("refused"):
            self.counts["refused"] += 1
        if result.get("sanitised"):
            self.counts["sanitised"] += 1
        self._audit(result, who)
        return result

    @property
    def minimal(self) -> bool:
        """Whether it keeps no trace of what was looked up (the gateway PC: audit_detail)."""
        return self.config.get("audit_detail") == "minimal"

    def _audit(self, result: Dict[str, Any], who: str) -> None:
        """Append one line to its own audit log (``audit_log``, never through a link): who
        asked, what and with what result. ``audit_detail = "minimal"`` (the gateway PC) keeps
        no query, no address and no reason; never the page's text either way. A log it cannot
        write is said, and the answer goes on."""
        path = self.config.get("audit_log")
        if not path:
            return
        if self.minimal:
            entry = {"t": round(time.time()), "who": who, "op": result.get("op"), "refused": result.get("refused"),
                     "code": result.get("code") if result.get("refused") else None, "chars": result.get("chars"),
                     "count": result.get("count"), "sanitised": result.get("sanitised"),
                     "removed": result.get("removed") or None}
        else:
            entry = {"t": round(time.time(), 3), "who": who, "op": result.get("op"),
                     "query": result.get("query"), "url": result.get("url"), "refused": result.get("refused"),
                     "reason": result.get("reason"), "chars": result.get("chars"), "sha256": result.get("sha256"),
                     "count": result.get("count"), "sanitised": result.get("sanitised"),
                     "removed": result.get("removed") or None}
        line = json.dumps({k: v for k, v in entry.items() if v is not None}, ensure_ascii=False) + "\n"
        try:
            with self._audit_lock:
                descriptor = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW, 0o640)
                with os.fdopen(descriptor, "a", encoding="utf-8") as handle:
                    handle.write(line)
        except OSError as error:
            self.log(f"[web] the audit log {path} was not written: {error}")

    def _spend(self) -> None:
        """The safety valve: ``rate_per_minute`` look-ups, refilled continuously."""
        rate = float(max(int(self.config["rate_per_minute"]), 1))
        with self._bucket_lock:
            now = self.clock()
            self._bucket = min(rate, self._bucket + (now - self._bucket_at) * rate / 60.0)
            self._bucket_at = now
            if self._bucket < 1.0:
                raise Refused(f"too many look-ups at once (more than {int(rate)} a minute): wait a moment",
                              "rate")
            self._bucket -= 1.0

    def _check(self, url: str) -> Tuple[str, str, int, str]:
        """(scheme, host, port, request target) of an address it may open, or Refused."""
        if len(url) > MAX_URL:
            raise Refused("the address is too long", "url")
        parts = urlsplit(url)
        scheme = parts.scheme.lower()
        if scheme not in ("http", "https"):
            raise Refused(f"only web pages (http or https), not {scheme or 'that'}", "scheme")
        if parts.username is not None or parts.password is not None or "@" in parts.netloc:
            raise Refused("an address with a name or password in it is not opened", "credentials")
        host = (parts.hostname or "").rstrip(".").lower()
        if not host:
            raise Refused("the address has no host", "url")
        try:
            port = parts.port or (443 if scheme == "https" else 80)
        except ValueError:
            raise Refused("the address has a port that is not a number", "url") from None
        if self.ports is not None and port not in self.ports:
            raise Refused(f"port {port} is not a web port it opens ({', '.join(map(str, sorted(self.ports)))})",
                          "port")
        blocked = self.blocklist.blocked(host)
        if blocked:
            raise Refused(f"{host} is on the blocklist ({blocked})", "blocked")
        # The request target as HTTP wants it: spaces and letters outside ASCII escaped,
        # escapes already there kept.
        target = urlunsplit(("", "", quote(parts.path or "/", safe="/%:@!$&'()*+,;=-._~"),
                             quote(parts.query, safe="=&%+:/?@!$'()*,;-._~"), ""))
        return scheme, host, port, target

    def _addresses(self, host: str, port: int) -> List[Tuple[int, Tuple]]:
        """Every address ``host`` resolves to, each checked; one that is not public refuses
        the name (DNS rebinding)."""
        try:
            literal = ipaddress.ip_address(host.strip("[]"))
        except ValueError:
            literal = None
        if literal is not None:
            found = [(socket.AF_INET6 if literal.version == 6 else socket.AF_INET,
                      (str(literal), port) if literal.version == 4 else (str(literal), port, 0, 0))]
        else:
            try:
                found = list(self.resolver(host, port))
            except (OSError, UnicodeError) as error:
                raise Refused(f"{host} does not resolve ({error})", "resolve") from None
        if not found:
            raise Refused(f"{host} does not resolve", "resolve")
        for _, where in found:
            why = refusal_for(where[0], self.allow, self.refuse)
            if why:
                raise Refused(f"{host} leads to {why}: it reads the public web only", "private")
        return found

    def _get(self, url: str, deadline: float, accept: Sequence[str], max_bytes: int,
             robots: bool = True) -> Response:
        """GET ``url``: each hop's address checked (``_check``) and its host resolved and
        checked (``_addresses``), robots.txt asked unless ``robots`` is False, the connection
        pinned to a checked address, and each redirect followed and checked the same way,
        ``redirects`` at most, within ``deadline``. Raises ``Refused`` (with its code) for
        every way it can fail."""
        hops: List[str] = []
        current = url
        for _ in range(int(self.config["redirects"]) + 1):
            scheme, host, port, target = self._check(current)
            addresses = self._addresses(host, port)
            if robots and self.config["robots"] and not self._robots_allow(scheme, host, port, current, deadline):
                raise Refused(f"{host}'s robots.txt asks readers like it not to open {target}", "robots")
            left = deadline - self.clock()
            if left <= 0:
                raise Refused("the page took too long", "timeout")
            if scheme == "https":
                connection: http.client.HTTPConnection = _PinnedHTTPS(host, port, addresses, min(left, IO_SECONDS),
                                                                      self.context)
            else:
                connection = _PinnedHTTP(host, port, addresses, min(left, IO_SECONDS))
            try:
                connection.request("GET", target, headers={
                    "User-Agent": self.config["user_agent"], "Accept": ", ".join(accept) + ";q=1.0, */*;q=0.1",
                    "Accept-Language": "en;q=1.0, *;q=0.5", "Accept-Encoding": "gzip, identity",
                    "Connection": "close"})
                response = connection.getresponse()
                if response.status in REDIRECTS:
                    location = response.getheader("Location")
                    response.close()
                    if not location:
                        raise Refused(f"{host} redirected nowhere", "redirect")
                    hops.append(current)
                    current = urljoin(current, location.strip())
                    continue
                return self._read(response, current, deadline, max_bytes, hops)
            except Refused:
                raise
            except ssl.SSLError as error:
                raise Refused(f"{host}'s secure connection failed ({error.reason or error})", "connect") from None
            except socket.timeout:
                raise Refused(f"{host} took too long to answer", "timeout") from None
            except (OSError, http.client.HTTPException) as error:
                raise Refused(f"{host} could not be reached ({type(error).__name__}: {error})", "connect") from None
            finally:
                connection.close()
        raise Refused(f"more than {self.config['redirects']} redirects", "redirects")

    def _read(self, response, url: str, deadline: float, max_bytes: int, hops: List[str]) -> Response:
        """Read a response's body up to ``max_bytes`` (``truncated`` when cut, or when
        ``deadline`` passed), unpacking gzip or deflate; any other content encoding is
        refused, and so is broken compressed data. Its cookies are dropped."""
        kind = (response.getheader("Content-Type") or "").split(";")
        mime = kind[0].strip().lower()
        charset = ""
        for part in kind[1:]:
            key, _, value = part.partition("=")
            if key.strip().lower() == "charset":
                charset = value.strip().strip('"').lower()
        encoding = (response.getheader("Content-Encoding") or "identity").strip().lower()
        if encoding not in ("identity", "", "gzip", "x-gzip", "deflate"):
            raise Refused(f"the page came encoded as {encoding}, which it cannot read", "encoding")
        chunks, size, truncated = [], 0, False
        # Compressed, up to four times the limit is read; what it unpacks to past the limit is cut below.
        raw_limit = max_bytes + 1 if encoding in ("identity", "") else max_bytes * 4 + 1
        while True:
            if self.clock() > deadline:
                truncated = True
                break
            chunk = response.read(min(65536, raw_limit - size))
            if not chunk:
                break
            chunks.append(chunk)
            size += len(chunk)
            if size >= raw_limit:
                truncated = True
                break
        body = b"".join(chunks)
        if encoding in ("gzip", "x-gzip", "deflate"):
            try:
                inflate = zlib.decompressobj(zlib.MAX_WBITS | 32 if encoding != "deflate" else zlib.MAX_WBITS)
                body = inflate.decompress(body, max_bytes + 1)
            except zlib.error:
                raise Refused("the page's compressed data is broken", "encoding") from None
        if len(body) > max_bytes:
            body, truncated = body[:max_bytes], True
        headers = {k.lower(): v for k, v in response.getheaders() if k.lower() != "set-cookie"}
        return Response(url, int(response.status), mime, charset, body, truncated, hops, headers)

    def _page(self, response: Response) -> Dict[str, Any]:
        """A response as a page it can read: an error status, a PDF, or anything but HTML or
        plain text is refused. The text is decoded by its charset (the header's, else the
        page's own ``meta``, else UTF-8), HTML read as text with numbered links, cut at
        ``max_chars``, and hashed."""
        if response.status >= 400:
            raise Refused(f"the site answered {response.status}", f"http {response.status}")
        mime = response.content_type
        sniffed = response.body[:512].lstrip().lower()
        if not mime:
            mime = "text/html" if sniffed.startswith((b"<!doctype html", b"<html")) else ""
        if mime == "application/pdf" or sniffed.startswith(b"%pdf"):
            raise Refused("it is a PDF: the computer reads web pages as text only", "type")
        if mime not in PAGE_TYPES:
            raise Refused(f"it is {mime or 'of an unknown kind'}, not a web page it can read", "type")
        charset = response.charset or _meta_charset(response.body) or "utf-8"
        try:
            text = response.body.decode(charset, errors="replace")
        except LookupError:
            text = response.body.decode("utf-8", errors="replace")
        if mime == "text/plain":
            title, body, links = "", text.strip(), []
        else:
            title, body, links = read_html(text, response.url)
        limit = int(self.config["max_chars"])
        cut = len(body) > limit
        body = body[:limit]
        return {"url": response.url, "title": title or urlsplit(response.url).hostname or "",
                "text": body, "links": links, "chars": len(body),
                "sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
                "truncated": bool(response.truncated or cut), "content_type": mime,
                "status": response.status, "redirects": response.redirects}

    # -------------------------------------------------------------- robots.txt
    def _robots_allow(self, scheme: str, host: str, port: int, url: str, deadline: float) -> bool:
        """Whether robots.txt lets it read ``url``, read once an hour for each scheme, host
        and port. A server error, or a site that cannot be reached, allows nothing; a missing
        robots.txt, or one it may not fetch (an address it refuses itself), allows everything:
        the page is then checked on its own."""
        key = f"{scheme}://{host}:{port}"
        now = self.clock()
        with self._robots_lock:
            cached = self._robots.get(key)
        if cached is None or now - cached[0] > 3600.0:
            parser: Optional[RobotFileParser] = None
            everything = True
            default_port = 443 if scheme == "https" else 80
            netloc = host if port == default_port else f"{host}:{port}"
            try:
                response = self._get(f"{scheme}://{netloc}/robots.txt", deadline, ("text/plain",), 500_000,
                                     robots=False)
                if response.status >= 500:
                    everything = False                       # unreachable: assume disallowed
                elif response.status < 400:
                    parser = RobotFileParser()
                    parser.parse(response.body.decode("utf-8", errors="replace").splitlines())
            except Refused as refusal:
                if refusal.code in ("connect", "timeout"):
                    everything = False
                elif refusal.code in ("private", "blocked", "redirects", "port", "scheme", "resolve"):
                    everything = True                        # the page itself is checked on its own
            cached = (now, parser, everything)
            with self._robots_lock:
                self._robots[key] = cached
        _, parser, everything = cached
        if parser is None:
            return everything
        return parser.can_fetch(ROBOTS_AGENT, url)

    # -------------------------------------------------------------- SearXNG
    def _searxng(self, query: str, page: int) -> List[Dict[str, Any]]:
        """Ask the house's SearXNG (a ``unix:`` socket, or http on the home network only) for
        ``query``'s ``page`` of results, in JSON with the configured safe search and language:
        each http(s) result once, not on the blocklist, numbered with its title, address and
        snippet, up to ``max_results``. Raises ``Refused`` when there is no search engine, it
        is off the home network, or it does not answer in JSON."""
        where = str(self.config["searxng"] or "")
        if not where:
            raise Refused("the house has no search engine set up (searxng in the gateway's settings)",
                          "no searxng")
        parameters = {"q": query, "format": "json", "safesearch": SAFE_SEARCH[self.config["safe_search"]],
                      "pageno": page}
        if self.config.get("language"):
            parameters["language"] = self.config["language"]
        timeout = float(self.config["timeout"])
        try:
            if where.startswith("unix:"):
                connection: http.client.HTTPConnection = _UnixHTTP(where[len("unix:"):], timeout)
                path = "/search"
            else:
                check_url(where, "search engine")
                parts = urlsplit(where)
                if parts.scheme != "http":
                    raise Refused("the house's search engine is reached by http on the home network "
                                  "or a unix: socket", "no searxng")
                connection = _HomeHTTP(parts.hostname, parts.port or 80, timeout)
                path = (parts.path.rstrip("/") or "") + "/search"
            try:
                connection.request("GET", f"{path}?{urlencode(parameters)}",
                                   headers={"Accept": "application/json", "User-Agent": "hbp-web-gateway"})
                response = connection.getresponse()
                body = response.read(4_000_001)
                status = response.status
            finally:
                connection.close()
        except IsolationError as error:
            raise Refused(f"the search engine must be on the home network ({error})", "no searxng") from None
        except (OSError, http.client.HTTPException) as error:
            raise Refused(f"the house's search engine did not answer ({type(error).__name__}: {error})",
                          "searxng") from None
        if status != 200:
            raise Refused(f"the house's search engine answered {status} (is the json format on?)", "searxng")
        try:
            data = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise Refused("the house's search engine did not answer in JSON", "searxng") from None
        out: List[Dict[str, Any]] = []
        seen = set()
        for item in data.get("results") or []:
            if not isinstance(item, dict):
                continue
            url = str(item.get("url") or "")
            parts = urlsplit(url)
            if parts.scheme not in ("http", "https") or not parts.hostname or url in seen:
                continue
            if self.blocklist.blocked(parts.hostname):
                continue
            seen.add(url)
            out.append({"n": len(out) + 1, "title": " ".join(str(item.get("title") or "").split())[:300],
                        "url": url[:MAX_URL], "snippet": " ".join(str(item.get("content") or "").split())[:600]})
            if len(out) >= int(self.config["max_results"]):
                break
        return out


def _meta_charset(body: bytes) -> str:
    match = re.search(rb"<meta[^>]+charset=[\"']?([A-Za-z0-9_\-]+)", body[:4096], re.I)
    return match.group(1).decode("ascii").lower() if match else ""


def _where(searxng: str) -> str:
    return "a unix socket" if str(searxng).startswith("unix:") else ("set" if searxng else "not set")


# ------------------------------------------------------------------ the wire
def _exactly(conn: socket.socket, size: int, deadline: float) -> bytes:
    """Exactly ``size`` bytes from ``conn`` before ``deadline``. Raises on a timeout, or when
    the connection closes before they have all come."""
    chunks, got = [], 0
    while got < size:
        left = deadline - time.monotonic()
        if left <= 0:
            raise socket.timeout("the message did not arrive in time")
        conn.settimeout(left)
        chunk = conn.recv(min(size - got, 1 << 16))
        if not chunk:
            raise ConnectionError("the connection closed mid-message")
        chunks.append(chunk)
        got += len(chunk)
    return b"".join(chunks)


def send_message(conn: socket.socket, value: Any, timeout: float = IO_SECONDS) -> None:
    """Send ``value`` as one message: a 4-byte big-endian length, then its compact UTF-8 JSON."""
    body = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    conn.settimeout(timeout)
    conn.sendall(_HEADER.pack(len(body)) + body)


def receive_message(conn: socket.socket, limit: int, timeout: float = IO_SECONDS,
                    idle: Optional[float] = None) -> Optional[Any]:
    """The next message from ``conn`` (the framing of ``send_message``), or None when the peer
    closed the connection, or, with ``idle``, sent nothing for that long. Once its first byte
    has come, the rest must within ``timeout``. Raises ``GatewayError`` for a message over
    ``limit`` bytes or one that is not JSON."""
    conn.settimeout(idle if idle is not None else timeout)
    try:
        first = conn.recv(1)
    except socket.timeout:
        if idle is not None:
            return None
        raise
    if not first:
        return None
    deadline = time.monotonic() + timeout
    (size,) = _HEADER.unpack(first + _exactly(conn, _HEADER.size - 1, deadline))
    if size > limit:
        raise GatewayError(f"a message of {size} bytes is over the limit of {limit}")
    try:
        return json.loads(_exactly(conn, size, deadline).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise GatewayError(f"a message that is not JSON: {error}") from None


def peer_credentials(conn: socket.socket) -> Tuple[int, int, int]:
    """(pid, uid, gid) of the process at the other end, from the kernel (``SO_PEERCRED``)."""
    data = conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
    return struct.unpack("3i", data)


def account_ids(names: Iterable[Union[str, int]]) -> List[int]:
    """The numeric account ids of ``names`` (a number is taken as it is, a name is looked up).
    Raises KeyError for an account this machine does not have."""
    import pwd

    out = []
    for name in names:
        text = str(name).strip()
        if text:
            out.append(int(text) if text.isdigit() else pwd.getpwnam(text).pw_uid)
    return out


class GatewayServer:
    """``Gateway`` behind a Unix socket: only ``life_uids`` and ``admin_uids`` may ask.
    ``credentials(conn)`` is the kernel's (``SO_PEERCRED``) unless a test injects one.
    ``max_request`` and ``tag`` (its log's) are a subclass's to change (the code relay's
    socket, ``world/code_relay.py``, takes a night's files)."""

    max_request = MAX_REQUEST
    tag = "web"
    what = "the web gateway"

    def __init__(self, gateway: Gateway, socket_path: PathLike, life_uids: Iterable[int],
                 admin_uids: Iterable[int] = (), socket_mode: int = 0o666, max_clients: int = 8,
                 credentials: Callable[[socket.socket], Tuple[int, int, int]] = peer_credentials,
                 log: Callable[[str], None] = print, idle_seconds: float = 600.0):
        self.gateway = gateway
        self.socket_path = Path(socket_path)
        if len(os.fsencode(str(self.socket_path))) > 107:
            raise ValueError(f"{self.socket_path} is too long for a Unix socket")
        self.life_uids = frozenset(int(u) for u in life_uids)
        self.admin_uids = frozenset(int(u) for u in admin_uids)
        if not self.life_uids and not self.admin_uids:
            raise ValueError("no account may ask: give the life's account (--life-user)")
        self.socket_mode, self.max_clients = socket_mode, int(max_clients)
        self.credentials, self.log, self.idle_seconds = credentials, log, float(idle_seconds)
        self._server: Optional[socket.socket] = None
        self._thread: Optional[threading.Thread] = None
        self._stopping = threading.Event()
        self._clients: Dict[int, socket.socket] = {}
        self._lock = threading.Lock()
        self.refused = 0

    def bind(self) -> "GatewayServer":
        """Make its socket, with mode ``socket_mode``. A stale socket left by an earlier run
        is replaced; anything else at that path, or a socket another gateway answers, is a
        ValueError."""
        path = self.socket_path
        if path.is_symlink() or path.exists():
            if not stat.S_ISSOCK(os.lstat(path).st_mode):
                raise ValueError(f"{path} exists and is not a socket: not replaced")
            probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            probe.settimeout(2.0)
            try:
                probe.connect(str(path))
            except OSError:
                path.unlink()
            else:
                raise ValueError(f"another gateway answers at {path}")
            finally:
                probe.close()
        path.parent.mkdir(parents=True, exist_ok=True)
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(str(path))
        os.chmod(path, self.socket_mode)
        server.listen(16)
        self._server = server
        return self

    def start(self) -> "GatewayServer":
        """Serve on a thread of its own, binding first if it is not yet bound."""
        if self._server is None:
            self.bind()
        self._thread = threading.Thread(target=self.serve_forever, daemon=True, name="web-gateway")
        self._thread.start()
        return self

    def serve_forever(self) -> None:
        """Accept connections until stopped. Each peer's account is read from the socket
        (``credentials``): one that is neither the life's nor the owner's is refused, told
        why, and so is one past ``max_clients`` at once; each other is served on a thread of
        its own (``_client``)."""
        if self._server is None:
            self.bind()
        server = self._server
        server.settimeout(0.5)
        while not self._stopping.is_set():
            try:
                conn, _ = server.accept()
            except socket.timeout:
                continue
            except OSError:
                if self._stopping.is_set():
                    break
                time.sleep(0.05)
                continue
            try:
                pid, uid, _ = self.credentials(conn)
            except OSError as error:
                self._refuse(conn, f"whose connection this is cannot be read: {error}")
                continue
            role = "admin" if uid in self.admin_uids else "life" if uid in self.life_uids else None
            if role is None:
                self.log(f"[{self.tag}] refused uid {uid} (pid {pid}): not the life's account nor the owner's")
                self._refuse(conn, f"uid {uid} may not use {self.what} (only the life's account and "
                                   f"the owner's)")
                continue
            with self._lock:
                busy = len(self._clients) >= self.max_clients
                if not busy:
                    self._clients[id(conn)] = conn
            if busy:
                self._refuse(conn, f"the gateway serves {self.max_clients} connections at once; try again")
                continue
            threading.Thread(target=self._client, args=(conn, role, uid), daemon=True,
                             name="web-gateway-client").start()

    def _refuse(self, conn: socket.socket, message: str) -> None:
        self.refused += 1
        try:
            send_message(conn, {"ok": False, "error": {"type": "Refused", "message": message}}, timeout=2.0)
        except OSError:
            pass
        finally:
            conn.close()

    def _client(self, conn: socket.socket, role: str, uid: int) -> None:
        """Serve one connection: answer its requests (``role``: the life or the owner) until
        it closes, it is idle ``idle_seconds``, or the server stops. A request outside the
        framing is answered with a protocol error and the connection closed."""
        try:
            while not self._stopping.is_set():
                try:
                    request = receive_message(conn, self.max_request, IO_SECONDS, idle=self.idle_seconds)
                except GatewayError as error:
                    send_message(conn, {"ok": False, "error": {"type": "Protocol", "message": str(error)}})
                    return
                if request is None:
                    return
                send_message(conn, self.handle(request, role, uid), timeout=IO_SECONDS)
        except (OSError, ValueError):
            pass
        finally:
            with self._lock:
                self._clients.pop(id(conn), None)
            try:
                conn.close()
            except OSError:
                pass

    def handle(self, request: Any, role: str, uid: int) -> Dict[str, Any]:
        """The gateway's answer to one request from ``role``'s account ``uid``."""
        return answer(self.gateway, request, f"{role}:{uid}",
                      {"protocol": PROTOCOL, "role": role, "uid": uid,
                       "allowed": {"life": sorted(self.life_uids), "admin": sorted(self.admin_uids)}}, self.log)

    def interrupt(self) -> None:
        """Ask ``serve_forever`` to stop (safe from a signal handler: it only shuts the
        listening socket)."""
        self._stopping.set()
        if self._server is not None:
            try:
                self._server.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def stop(self) -> None:
        """Stop serving: the listening socket closed, every client's connection shut down, the
        serving thread joined (up to five seconds), and the socket file removed."""
        self.interrupt()
        if self._server is not None:
            self._server.close()
        with self._lock:
            clients = list(self._clients.values())
        for conn in clients:
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=5.0)
        try:
            if self.socket_path.is_socket():
                self.socket_path.unlink()
        except OSError:
            pass

    def __enter__(self) -> "GatewayServer":
        return self

    def __exit__(self, *_) -> None:
        self.stop()


def answer(gateway: Any, request: Any, who: str, hello: Dict[str, Any],
           log: Callable[[str], None] = print) -> Dict[str, Any]:
    """One request to ``gateway`` (``hello``, ``status``, ``search``, ``open``), checked, and
    its reply: the socket's and the gateway PC's listener's (world/web_remote.py) alike."""
    if not isinstance(request, dict) or not isinstance(request.get("op"), str):
        return {"ok": False, "error": {"type": "Protocol", "message": 'a request is {"op": ...}'}}
    op = request["op"]
    try:
        if op == "hello":
            return {"ok": True, "result": {**hello, **gateway.status()}}
        if op == "status":
            return {"ok": True, "result": gateway.status()}
        if op == "search":
            query = request.get("query")
            if not isinstance(query, str):
                raise ValueError('"query" must be text')
            page = request.get("page", 1)
            if isinstance(page, bool) or not isinstance(page, int):
                raise ValueError('"page" must be a whole number')
            return {"ok": True, "result": gateway.search(query, min(max(page, 1), 10), who=who)}
        if op == "open":
            url = request.get("url")
            if not isinstance(url, str):
                raise ValueError('"url" must be text')
            return {"ok": True, "result": gateway.open(url, who=who)}
        return {"ok": False, "error": {"type": "Protocol", "message": f"no operation {op!r} (hello, search, "
                                                                      f"open, status)"}}
    except ValueError as error:
        return {"ok": False, "error": {"type": "ValueError", "message": str(error)}}
    except Exception as error:  # noqa: BLE001 — answered, logged; the gateway goes on
        # Where it keeps no trace of look-ups (the gateway PC), not the message either: it may
        # carry an address.
        quiet = bool(getattr(gateway, "minimal", False))
        log(f"[web] {op} failed: {type(error).__name__}" + ("" if quiet else f": {error}"))
        return {"ok": False, "error": {"type": "Error", "message": f"{type(error).__name__}: {error}"}}


# ------------------------------------------------------------------ the life's side
class WebClient:
    """The life's side: ``search`` and ``open`` through the gateway's socket. Each call
    connects, says hello and asks once (a Unix socket costs nothing to open), so a
    gateway restarted meanwhile is simply reached again. Errors of the wire raise
    ``GatewayError``; a refusal of the account ``GatewayRefused``; a refusal of the
    internet's kind is a result (``refused``)."""

    def __init__(self, socket_path: PathLike, timeout: float = 60.0):
        self.socket_path = str(socket_path)
        self.timeout = float(timeout)

    def call(self, op: str, **arguments) -> Dict[str, Any]:
        """Say hello and then ask ``op`` with ``arguments``, on a connection of its own.
        Returns the result. Raises ``GatewayRefused`` when the gateway refuses this account,
        and ``GatewayError`` when it does not answer or answers outside the protocol; a
        refusal sent before the gateway closed is read even when the request could no longer
        be written."""
        conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            conn.settimeout(self.timeout)
            try:
                conn.connect(self.socket_path)
            except OSError as error:
                raise GatewayError(f"the web gateway at {self.socket_path} did not answer ({error})") from None
            for request in ({"op": "hello"}, {"op": op, **arguments}):
                unsent: Optional[OSError] = None
                try:
                    send_message(conn, request, timeout=self.timeout)
                except OSError as error:
                    # A refused account's refusal is sent before the gateway closes: it may be
                    # waiting to be read though our request could no longer be written.
                    unsent = error
                try:
                    reply = receive_message(conn, 32 << 20, timeout=self.timeout)
                except OSError as error:
                    error = unsent or error
                    raise GatewayError(f"the web gateway stopped answering ({type(error).__name__}: "
                                       f"{error})") from None
                if unsent is not None and not (isinstance(reply, dict) and not reply.get("ok")):
                    raise GatewayError(f"the web gateway stopped answering ({type(unsent).__name__}: "
                                       f"{unsent})")
                if not isinstance(reply, dict):
                    raise GatewayError("the web gateway closed the connection")
                if not reply.get("ok"):
                    error = reply.get("error") or {}
                    message = str(error.get("message") or "the gateway refused")
                    if error.get("type") == "Refused":
                        raise GatewayRefused(message)
                    raise GatewayError(message)
            return reply.get("result") or {}
        finally:
            conn.close()

    def search(self, query: str, page: int = 1) -> Dict[str, Any]:
        """Search the web for ``query`` (``page`` of the results)."""
        return self.call("search", query=str(query), page=int(page))

    def open(self, url: str) -> Dict[str, Any]:
        """Read the page at ``url`` as text, its links numbered."""
        return self.call("open", url=str(url))

    def status(self) -> Dict[str, Any]:
        """The gateway's status."""
        return self.call("status")

    def hello(self) -> Dict[str, Any]:
        """Who the gateway takes this account for, whom it lets ask, and its settings."""
        return self.call("hello")


def web_socket(given: Optional[PathLike] = None) -> Optional[str]:
    """The gateway's socket the life should use: ``given``, else ``$HBP_WEB_SOCKET``,
    else None (its computer has no connection)."""
    if given:
        return str(given)
    return os.environ.get(SOCKET_ENV, "").strip() or None


# ------------------------------------------------------------------ settings
def load_config(path: Optional[PathLike]) -> Dict[str, Any]:
    """The gateway's settings: ``DEFAULTS`` with the TOML file's on top (unknown keys are
    a mistake, said so). A missing default file is no settings; a named one must exist."""
    config = dict(DEFAULTS)
    if path is None:
        return config
    path = Path(path)
    if not path.exists():
        if str(path) == DEFAULT_CONFIG:
            return config
        raise ValueError(f"{path} does not exist")
    with open(path, "rb") as handle:
        data = tomllib.load(handle)
    unknown = sorted(set(data) - set(DEFAULTS))
    if unknown:
        raise ValueError(f"{path}: unknown settings {', '.join(unknown)} (known: {', '.join(sorted(DEFAULTS))})")
    for key in ("life_user", "admin_user", "blocklist", "names", "owner_names", "refuse", "ports", "listen_from"):
        if key in data and isinstance(data[key], (str, int)) and key != "ports":
            data[key] = [data[key]]
    config.update(data)
    return config


def _serve(args) -> int:
    """``serve``: the gateway on its socket (the Spark's relay instead when ``remote`` is
    set), and the gateway PC's TLS listener for the Spark when ``listen`` is set, until
    SIGTERM or SIGINT. Returns the exit status, 1 when it could not start."""
    try:
        config = load_config(args.config)
    except (ValueError, tomllib.TOMLDecodeError) as error:
        print(f"The web gateway did not start: {error}", file=sys.stderr)
        return 1
    for key in ("socket", "searxng"):
        if getattr(args, key, None):
            config[key] = getattr(args, key)
    if args.life_user:
        config["life_user"] = args.life_user
    if args.admin_user:
        config["admin_user"] = args.admin_user
    remote = listener = None
    try:
        if config.get("remote"):
            # The Spark's relay: the gateway PC does the look-ups (world/web_remote.py).
            from .web_remote import RemoteGateway

            gateway = remote = RemoteGateway(config)
        else:
            gateway = Gateway(config)
        server = GatewayServer(gateway, config["socket"], account_ids(config["life_user"]),
                               account_ids(config["admin_user"]), socket_mode=int(args.socket_mode, 8))
        if config.get("listen"):
            # The gateway PC: the Spark asks over TLS with the pre-shared key, its address alone.
            from .web_remote import RemoteServer

            listener = RemoteServer(gateway, config["listen"], config["listen_key"], config["listen_from"])
            listener.bind()
        server.bind()
    except (ValueError, OSError, KeyError, ImportError) as error:
        print(f"The web gateway did not start: {error}", file=sys.stderr)
        if listener is not None:
            listener.stop()
        return 1
    def stop(*_):
        server.interrupt()
        if listener is not None:
            listener.interrupt()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    if remote is None:
        note = resolver_note(config["resolver"], config["resolv_conf"])
        if note:
            print(f"[web] {note}", flush=True)
        status = gateway.status()
        print(f"[web] serving {config['socket']} for uid(s) {sorted(server.life_uids)} (the life) and "
              f"{sorted(server.admin_uids)} (the owner); search: {status['searxng']}, safe search "
              f"{status['safe_search']}; {status['blocklist']} blocklist entries; {status['names']} names "
              f"stripped; robots.txt {'respected' if status['robots'] else 'IGNORED'}"
              + ("; audit: minimal (no query, no address)" if gateway.minimal else ""), flush=True)
    else:
        print(f"[web] serving {config['socket']} for uid(s) {sorted(server.life_uids)} (the life) and "
              f"{sorted(server.admin_uids)} (the owner); {remote.sanitiser.count} names stripped here, "
              f"{len(remote.blocklist)} blocklist entries here; the look-ups themselves on the gateway PC at "
              f"{config['remote']} (TLS 1.3, a pre-shared key)", flush=True)
    if listener is not None:
        print(f"[web] answering the Spark ({', '.join(sorted(str(a) for a in listener.allow))}) on "
              f"{listener.host or '0.0.0.0'}:{listener.port}, TLS 1.3 with a pre-shared key; anyone else is "
              f"refused before a byte is read", flush=True)
        listener.start()
    try:
        server.serve_forever()
    finally:
        server.stop()
        if listener is not None:
            listener.stop()
    return 0


def _ask(args) -> int:
    """``search``, ``open`` or ``status`` through the gateway's socket, printed: an open page
    as its text and links (as JSON with ``--json``), anything else as JSON. Returns 1 for a
    refusal or a gateway that does not answer."""
    client = WebClient(args.socket or web_socket() or DEFAULT_SOCKET)
    try:
        if args.command == "search":
            result = client.search(args.query)
        elif args.command == "open":
            result = client.open(args.url)
        else:
            result = client.status()
    except (GatewayError, GatewayRefused) as error:
        print(str(error))
        return 1
    if args.command == "open" and not args.json and not result.get("refused"):
        print(f"{result.get('title')}\n{result.get('url')}\n\n{result.get('text')}")
        for link in result.get("links", [])[:40]:
            print(f"[{link['n']}] {link['url']}")
        return 0
    print(json.dumps(result, ensure_ascii=False, indent=1))
    return 1 if result.get("refused") else 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    """The command line: ``serve`` (the default), ``search``, ``open``, ``status``, and
    ``resolver``, which says where names go and what the gateway's unit must allow. Returns
    the exit status."""
    argv = list(sys.argv[1:] if argv is None else argv)
    command = argv.pop(0) if argv and argv[0] in ("serve", "search", "open", "status", "resolver") else "serve"
    parser = argparse.ArgumentParser(prog=f"python -m world.web_gateway {command}",
                                     description="The being's read-only web gateway (docs/computer.md).")
    parser.add_argument("--socket", default=None, help=f"the gateway's Unix socket (default {DEFAULT_SOCKET})")
    if command == "serve":
        parser.add_argument("--config", default=DEFAULT_CONFIG, help=f"its settings (default {DEFAULT_CONFIG})")
        parser.add_argument("--life-user", action="append", default=[], metavar="ACCOUNT")
        parser.add_argument("--admin-user", action="append", default=[], metavar="ACCOUNT")
        parser.add_argument("--searxng", default=None, help="unix:/path or http://home-address:port")
        parser.add_argument("--socket-mode", default="666",
                            help="the socket's mode, octal (default 666: the peer's account decides)")
        return _serve(parser.parse_args(argv))
    if command == "resolver":                       # where names go, and what the unit must allow
        parser.add_argument("--config", default=DEFAULT_CONFIG, help=f"its settings (default {DEFAULT_CONFIG})")
        args = parser.parse_args(argv)
        try:
            config = load_config(args.config)
            make_resolver(config["resolver"], config["resolv_conf"])
        except (ValueError, OSError, tomllib.TOMLDecodeError) as error:
            print(f"The resolver setting does not work: {error}")
            return 1
        servers = resolver_servers(config["resolver"], config["resolv_conf"])
        print(f"resolver = {config['resolver']!r}: names go to {', '.join(servers) or 'nothing it can see'}")
        note = resolver_note(config["resolver"], config["resolv_conf"])
        print(note or "nothing to allow in the gateway's unit")
        return 0
    if command == "search":
        parser.add_argument("query")
    if command == "open":
        parser.add_argument("url")
        parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    args.command = command
    return _ask(args)


if __name__ == "__main__":
    sys.exit(main())
