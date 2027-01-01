"""Nothing leaves the house: every address the people use must be on the home network.

A person's model runs on the owner's own phones and PCs (llama.cpp, Ollama); the world
runs on the owner's PC. ``check_url`` refuses any URL whose host is not a private,
loopback or link-local address (or 100.64.0.0/10, the address space a private overlay
such as Tailscale gives the owner's own devices) — an IP literal is checked as it is, a
name is resolved and every address it resolves to must be private (as
``world/library.py`` refuses its clients). ``home_network`` says the same as a verdict
and a reason, for ``system_check.py`` and the people's minds (``world/people_minds.py``).
``opener()`` is a urllib opener that ignores proxy settings in the environment and
follows no redirects, and checks every address again when it connects (a name is
resolved once, checked, and that very address is the one connected to: a name that
answered with a home address for the check cannot answer with another for the
connection), so a request goes exactly where it was checked to go, or nowhere.

The home ranges are listed here, not taken from ``ipaddress``'s ``is_private``, which
also counts documentation, benchmarking and reserved ranges (``192.0.2.0/24``,
``198.18.0.0/15``, ``240.0.0.0/4``, ``2001:db8::/32``...), the IPv6 transition ranges
that carry traffic to the internet (Teredo, 6to4, local NAT64) and ``0.0.0.0/8``. A
"fake-IP" proxy (some VPN tools) answers every name with an address in ``198.18.0.0/15``
and carries the connection to the real host, so those ranges must not count as home.

``trusted_host(header)`` is for the servers: a browser on the home network can be made
to send requests by a page from the internet (cross-site requests, and DNS rebinding,
where an internet name is made to resolve to a home address). Such a request names the
internet name in its ``Host`` header; a request a person or a program on the home network
makes names an address, a single-label name, a local suffix (``.local``, ``.lan``,
``.home.arpa``, ``.internal``, ``.ts.net``...), this machine's own name, or a name listed
in ``HBP_HOME_NAMES`` (comma-separated).

``home_peer(address)`` is for the servers' clients: a home address that is not one of
Docker's own networks (``HBP_NOT_HOME``, comma-separated ranges, which ./hbp sets for the
life's page and the research page). Behind Docker's NAT a server can see a client as the
bridge's gateway address (its userland proxy, or a container elsewhere on the machine),
which is a private address: counted as home, every such client would be home. In
containers the pages see each client's own address from the door (``trusted_proxy``), and
Docker's ranges are never home, so a client the door did not vouch for is refused.

``trusted_proxy()`` is the address a server takes ``X-Forwarded-For`` from
(``HBP_TRUSTED_PROXY``, the door's address as the container sees it: the pages', and on one
machine the world's, whose share and call pages the door relays from its own address on the
life's network), or None: then the header is ignored, whoever sends it.

This is the one implementation in Python; the realistic world's ``minds.gd``
(``home_address``) checks the same ranges.
"""

from __future__ import annotations

import http.client
import ipaddress
import os
import socket
import urllib.request
from typing import Optional, Tuple
from urllib.parse import urlsplit


class IsolationError(ValueError):
    """An address outside the home network."""


#: The owner's own devices over a private overlay (Tailscale and the like).
OVERLAY = ipaddress.ip_network("100.64.0.0/10")
#: The home ranges, and only these (the same list as ``minds.gd`` ``home_address``):
#: private (RFC 1918), loopback, link-local, the private overlay; IPv6 loopback,
#: unique-local (``fc00::/7``, which Tailscale's IPv6 addresses are in) and link-local.
HOME_RANGES = tuple(ipaddress.ip_network(n) for n in (
    "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "127.0.0.0/8", "169.254.0.0/16", str(OVERLAY),
    "::1/128", "fc00::/7", "fe80::/10"))
#: Name suffixes that never resolve on the internet (RFC 6762, RFC 8375, ICANN's
#: ``.internal``, common router defaults, Tailscale's MagicDNS).
LOCAL_SUFFIXES = (".local", ".lan", ".home", ".home.arpa", ".internal", ".localdomain", ".localhost",
                  ".intranet", ".ts.net")


def private_address(host: Optional[str]) -> bool:
    """Whether an IP address is on the home network: private, loopback, link-local or on
    a private overlay (``HOME_RANGES``; never the unspecified address, never a
    documentation, benchmarking, reserved or transition range)."""
    try:
        address = ipaddress.ip_address((host or "").strip("[]").split("%")[0])
    except ValueError:
        return False
    if getattr(address, "ipv4_mapped", None):
        address = address.ipv4_mapped
    if address.is_unspecified:
        return False
    return any(address in network for network in HOME_RANGES if network.version == address.version)


#: Ranges that are never home for a server's clients, whatever ``HOME_RANGES`` says:
#: Docker's own networks in containers (./hbp writes them).
NOT_HOME_ENV = "HBP_NOT_HOME"
#: The networks whose members are a server's own clients though ``HBP_NOT_HOME`` lists them
#: (the world's: the people's network and, on one machine, the life's; compose sets it), all
#: but each one's gateway, its first address: Docker's NAT and proxy give that address to
#: whatever comes from elsewhere on the machine (the web relay, which reaches the internet).
HOME_NETS_ENV = "HBP_HOME_NETS"
#: The one address a server takes a client's own address from (``X-Forwarded-For``).
TRUSTED_PROXY_ENV = "HBP_TRUSTED_PROXY"


def _ranges(name: str, text: Optional[str]) -> Tuple[ipaddress._BaseNetwork, ...]:
    """The ranges in the environment variable ``name`` (or ``text``): comma- or
    space-separated CIDRs. A range that cannot be read is an error, never a silently wider
    home."""
    value = os.environ.get(name, "") if text is None else text
    out = []
    for word in value.replace(",", " ").split():
        try:
            out.append(ipaddress.ip_network(word, strict=False))
        except ValueError:
            raise ValueError(f"{name}: {word!r} is not an address range") from None
    return tuple(out)


def not_home_ranges(text: Optional[str] = None) -> Tuple[ipaddress._BaseNetwork, ...]:
    """The ranges in ``HBP_NOT_HOME`` (or ``text``): comma- or space-separated CIDRs. A
    range that cannot be read is an error, never a silently wider home."""
    return _ranges(NOT_HOME_ENV, text)


def own_ranges(text: Optional[str] = None) -> Tuple[ipaddress._BaseNetwork, ...]:
    """The ranges in ``HBP_HOME_NETS`` (or ``text``), read as ``not_home_ranges`` reads
    ``HBP_NOT_HOME``."""
    return _ranges(HOME_NETS_ENV, text)


def home_peer(host: Optional[str], not_home: Optional[Tuple[ipaddress._BaseNetwork, ...]] = None,
              own: Optional[Tuple[ipaddress._BaseNetwork, ...]] = None) -> bool:
    """Whether a server's client at ``host`` is on the home network: a home address
    (``private_address``) outside Docker's own networks (``HBP_NOT_HOME``), unless it is a
    member of one of the server's own clients' networks (``HBP_HOME_NETS``: any of its
    addresses but its gateway, the first). The realistic world's minds.gd home_peer is the
    same."""
    if not private_address(host):
        return False
    address = ipaddress.ip_address((host or "").strip("[]").split("%")[0])
    if getattr(address, "ipv4_mapped", None):
        address = address.ipv4_mapped
    for network in own_ranges() if own is None else own:
        if network.version == address.version and address in network and address != network.network_address + 1:
            return True
    ranges = not_home_ranges() if not_home is None else not_home
    return not any(address in network for network in ranges if network.version == address.version)


def trusted_proxy() -> Optional[str]:
    """The address whose ``X-Forwarded-For`` a server believes (``HBP_TRUSTED_PROXY``: the
    door in containers), or None: the header is then never believed."""
    value = os.environ.get(TRUSTED_PROXY_ENV, "").strip()
    if not value:
        return None
    ipaddress.ip_address(value)                  # an address, never a name or "*"
    return value


def uvicorn_proxy_options() -> dict:
    """uvicorn.run's options for client addresses: believe ``X-Forwarded-For`` from the door
    only (``trusted_proxy``), else never (uvicorn would otherwise take it from 127.0.0.1)."""
    proxy = trusted_proxy()
    if proxy is None:
        return {"proxy_headers": False}
    return {"proxy_headers": True, "forwarded_allow_ips": proxy}


def home_network(url_or_host: str, resolve: bool = True) -> Tuple[bool, str]:
    """Is this on the home network? ``(verdict, reason)``. A URL (any scheme), a
    ``host:port`` or a host; an address is checked as it is; a name must resolve, and
    only to home addresses (a name that does not resolve here is not trusted)."""
    text = (url_or_host or "").strip()
    if "://" in text:
        host = urlsplit(text).hostname or ""
    elif text.count(":") == 1:
        host = text.rsplit(":", 1)[0]
    else:
        host = text.strip("[]")
    if not host:
        return False, "no host"
    if private_address(host):
        return True, f"{host} is a home-network address"
    try:
        ipaddress.ip_address(host.strip("[]").split("%")[0])
        return False, f"{host} is a public address: the being's world never reaches the internet"
    except ValueError:
        pass
    if not resolve:
        return False, f"{host} is a name (not checked)"
    try:
        addresses = sorted({info[4][0] for info in socket.getaddrinfo(host, None)})
    except OSError:
        return False, f"{host} does not resolve here"
    outside = [a for a in addresses if not private_address(a)]
    if not addresses or outside:
        return False, (f"{host} resolves to {', '.join((outside or addresses)[:2]) or 'nothing'}, "
                       f"outside the home network: the being's world never reaches the internet")
    return True, f"{host} resolves to {', '.join(addresses[:2])} (home network)"


def check_url(url: str, what: str = "endpoint") -> str:
    """Return the URL if its host is on the home network; raise IsolationError if not."""
    parts = urlsplit(str(url))
    if parts.scheme not in ("http", "https", "ws", "wss"):
        raise IsolationError(f"the {what} {url!r} is not an http(s) or ws(s) URL")
    host = parts.hostname
    if not host:
        raise IsolationError(f"the {what} {url!r} has no host")
    if private_address(host):
        return url
    try:
        ipaddress.ip_address(host.strip("[]").split("%")[0])
        literal = True
    except ValueError:
        literal = False                          # a name: resolve it
    if literal:
        raise IsolationError(f"the {what} {url!r} is not on the home network (private, loopback or "
                             "link-local addresses only): nothing leaves the house")
    try:
        infos = socket.getaddrinfo(host, parts.port or 80, proto=socket.IPPROTO_TCP)
    except OSError as error:
        raise IsolationError(f"the {what} {url!r}: cannot resolve {host!r} ({error})") from None
    addresses = sorted({info[4][0] for info in infos})
    outside = [a for a in addresses if not private_address(a)]
    if not addresses or outside:
        raise IsolationError(f"the {what} {url!r} resolves to {', '.join(outside or addresses) or 'nothing'}, "
                             "not the home network: nothing leaves the house")
    return url


def home_connection(address, timeout=socket._GLOBAL_DEFAULT_TIMEOUT, source_address=None,
                    *args, **kwargs) -> socket.socket:
    """``socket.create_connection`` that resolves ``(host, port)`` once, refuses it unless
    every address it resolves to is a home address, and connects to one of those very
    addresses (so a name cannot answer the check with one address and the connection
    with another)."""
    host, port = address[0], address[1]
    try:
        infos = socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM)
    except OSError as error:
        raise IsolationError(f"cannot resolve {host!r} ({error}): nothing leaves the house") from None
    outside = sorted({info[4][0] for info in infos if not private_address(info[4][0])})
    if not infos or outside:
        raise IsolationError(f"{host!r} resolves to {', '.join(outside) or 'nothing'}, not the home "
                             "network: nothing leaves the house")
    last: Optional[OSError] = None
    for family, kind, proto, _, where in infos:
        sock = socket.socket(family, kind, proto)
        try:
            if timeout is not socket._GLOBAL_DEFAULT_TIMEOUT:
                sock.settimeout(timeout)
            if source_address:
                sock.bind(source_address)
            sock.connect(where)
            return sock
        except OSError as error:
            last = error
            sock.close()
    raise last if last is not None else OSError(f"cannot connect to {host!r}")


class _HomeHTTPConnection(http.client.HTTPConnection):
    """An HTTP connection made only to a home address, checked as it connects
    (``home_connection``)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._create_connection = home_connection


class _HomeHTTPSConnection(http.client.HTTPSConnection):
    """An HTTPS connection made only to a home address, checked as it connects
    (``home_connection``)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._create_connection = home_connection


class _HomeHTTP(urllib.request.HTTPHandler):
    """urllib's HTTP handler, connecting with ``_HomeHTTPConnection``."""

    def http_open(self, req):
        """Open ``req`` over a connection to a home address only."""
        return self.do_open(_HomeHTTPConnection, req)


class _HomeHTTPS(urllib.request.HTTPSHandler):
    """urllib's HTTPS handler, connecting with ``_HomeHTTPSConnection`` (in its TLS context)."""

    def https_open(self, req):
        """Open ``req`` over a TLS connection to a home address only."""
        return self.do_open(_HomeHTTPSConnection, req, context=self._context)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect handler that follows none: a redirect could lead out of the house."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        """Refuse the redirect (``IsolationError``)."""
        raise IsolationError(f"refused a redirect to {newurl!r}: nothing leaves the house")


def door_certificate() -> str:
    """The main machine's door certificate where this machine has a copy (``HBP_DOOR_CERT``; on the main
    machine itself, ``door-tls/cert.pem`` in the owner's settings, which ``./hbp up`` makes): the door serves
    the life's page, the research page and the console over TLS with it, self-signed. "" where there is none."""
    given = os.environ.get("HBP_DOOR_CERT", "").strip()
    home = os.environ.get("HBP_HOME", "").strip() or os.path.join(os.path.expanduser("~"), ".config", "hbp")
    for path in (given, os.path.join(home, "door-tls", "cert.pem")):
        if path and os.path.isfile(path):
            return path
    return ""


def opener() -> urllib.request.OpenerDirector:
    """A urllib opener with no proxies, no redirects, and connections only to home
    addresses, checked as they are made (``home_connection``); over https it trusts the
    system's authorities and the door's own certificate where this machine has it
    (``door_certificate``), its names checked as always."""
    import ssl

    context = ssl.create_default_context()
    if door_certificate():
        context.load_verify_locations(cafile=door_certificate())
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect(),
                                       _HomeHTTP(), _HomeHTTPS(context=context))


# ------------------------------------------------------------------ for servers
def _own_names() -> set:
    names = {"localhost"}
    for name in (socket.gethostname(), socket.getfqdn()):
        if name:
            names.add(name.lower().rstrip("."))
    for name in os.environ.get("HBP_HOME_NAMES", "").split(","):
        if name.strip():
            names.add(name.strip().lower().rstrip("."))
    return names


def host_name(header: Optional[str]) -> str:
    """The host in a ``Host`` header (or an ``Origin``'s host and port), without the port
    or brackets, lower case."""
    text = (header or "").strip().lower()
    if "://" in text:
        text = text.split("://", 1)[1]
    text = text.split("/", 1)[0]
    if text.startswith("["):
        return text[1:].split("]", 1)[0]
    if text.count(":") == 1:
        text = text.rsplit(":", 1)[0]
    return text.rstrip(".")


def trusted_host(header: Optional[str]) -> bool:
    """Whether a request's ``Host`` header names this machine the way the home network
    does (an address on the home network, a single-label name, a local suffix, this
    machine's own name or ``HBP_HOME_NAMES``), not an internet name a page from the
    internet made a browser send (DNS rebinding). No header at all (HTTP/1.0, some
    programs) is accepted: a browser always sends one."""
    if header is None or not header.strip():
        return True
    host = host_name(header)
    if not host:
        return False
    try:
        ipaddress.ip_address(host.split("%")[0])
        return private_address(host)
    except ValueError:
        pass
    if "." not in host:
        return True                                    # a single-label name: the LAN's own
    return host.endswith(LOCAL_SUFFIXES) or host in _own_names()


def same_origin(origin: Optional[str], host: Optional[str]) -> bool:
    """A browser's ``Origin`` is absent (not a browser, or a same-origin ``GET``) or names
    the same host and port as the request's ``Host``."""
    if origin is None or origin == "":
        return True
    if origin.strip().lower() == "null":
        return False
    text = origin.strip().lower().split("://", 1)[-1].rstrip("/")
    return bool(host) and text == host.strip().lower()
