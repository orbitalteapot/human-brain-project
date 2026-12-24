"""Nothing leaves the house: every address the people use must be on the home network.

A person's model runs on the owner's own phones and PCs (llama.cpp, Ollama); the world
runs on the owner's PC. ``check_url`` refuses any URL whose host is not a private,
loopback or link-local address — an IP literal is checked as it is, a name is resolved
and every address it resolves to must be private (as ``world/library.py`` refuses its
clients). ``opener()`` is a urllib opener that ignores proxy settings in the
environment and follows no redirects, so a request goes exactly where it was checked
to go, or nowhere.
"""

from __future__ import annotations

import ipaddress
import socket
import urllib.request
from typing import Optional
from urllib.parse import urlsplit


class IsolationError(ValueError):
    """An address outside the home network."""


def private_address(host: Optional[str]) -> bool:
    """Whether an IP address is private, loopback or link-local."""
    try:
        address = ipaddress.ip_address((host or "").strip("[]").split("%")[0])
    except ValueError:
        return False
    if getattr(address, "ipv4_mapped", None):
        address = address.ipv4_mapped
    return address.is_private or address.is_loopback or address.is_link_local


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
