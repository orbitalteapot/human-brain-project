"""Nothing leaves the house: every address the people use must be on the home network.

A person's model runs on the owner's own phones and PCs (llama.cpp, Ollama); the world
runs on the owner's PC. ``check_url`` refuses any URL whose host is not a private,
loopback or link-local address (or 100.64.0.0/10, the address space a private overlay
such as Tailscale gives the owner's own devices) — an IP literal is checked as it is, a
name is resolved and every address it resolves to must be private (as
``world/library.py`` refuses its clients). ``home_network`` says the same as a verdict
and a reason, for ``system_check.py`` and the people's minds (``world/people_minds.py``).
``opener()`` is a urllib opener that ignores proxy settings in the environment and
follows no redirects, so a request goes exactly where it was checked to go, or nowhere.

This is the one implementation in Python; the realistic world's ``minds.gd``
(``home_address``) checks the same ranges.
"""

from __future__ import annotations

import ipaddress
import socket
import urllib.request
from typing import Optional, Tuple
from urllib.parse import urlsplit


class IsolationError(ValueError):
    """An address outside the home network."""


#: The owner's own devices over a private overlay (Tailscale and the like).
OVERLAY = ipaddress.ip_network("100.64.0.0/10")


def private_address(host: Optional[str]) -> bool:
    """Whether an IP address is private, loopback, link-local or on a private overlay
    (never the unspecified address)."""
    try:
        address = ipaddress.ip_address((host or "").strip("[]").split("%")[0])
    except ValueError:
        return False
    if getattr(address, "ipv4_mapped", None):
        address = address.ipv4_mapped
    if address.is_unspecified:
        return False
    return (address.is_private or address.is_loopback or address.is_link_local
            or (address.version == 4 and address in OVERLAY))


#: The same test by its older name (``world/people_minds.py``).
home_address = private_address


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


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):     # noqa: D401
        raise IsolationError(f"refused a redirect to {newurl!r}: nothing leaves the house")


def opener() -> urllib.request.OpenerDirector:
    """A urllib opener with no proxies and no redirects."""
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
