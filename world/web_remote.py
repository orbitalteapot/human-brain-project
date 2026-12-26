"""Its computer's gateway on another PC of the house, and the Spark's way to it.

    python -m world.web_remote probe --config /etc/hbp/web-gateway.toml    # ./hbp check, on the Spark

**What it is for** (``docs/computer.md``, "Where it runs"). The owner runs the being's web
gateway (``world/web_gateway.py``) and the house's SearXNG on one of their PCs (the 32 GB
GPU PC by default), not on the Spark, so the Spark and every other machine can be cut off
the internet after set-up. Two halves, each the same ``GatewayServer`` the life has always
asked, with something else behind it:

* **On the Spark, the relay** (``RemoteGateway``, the container ``web-relay``). It answers
  on the gateway's own socket, ``/run/hbp-web/web.sock``, exactly as the gateway did: the
  life's account and the owner's (``SO_PEERCRED``), anyone else refused before a byte is
  read. Before anything leaves the Spark it strips the house's names, email addresses and
  phone numbers with the same ``Sanitiser`` and the same name sources (the registry's
  names through ``web-names``, the household, the owner's list), so the participants'
  names never leave the Spark, not even to the gateway PC. It refuses the owner's
  blocklist and literal home addresses itself, writes the gateway's audit log on the Spark
  as before, and asks the gateway PC for the rest. The life's client
  (``brain/agency/computer.py``) is unchanged, and so is its record: ``web`` rows sealed,
  look-ups asynchronous.
* **On the gateway PC, the listener** (``RemoteServer``, inside the gateway's own process,
  behind its firewall): one TCP port. A connection from any address but the Spark's is
  closed before a byte of it is read; the Spark's must then complete a TLS 1.3 handshake
  with the pre-shared key both were given (``./hbp pair gateway`` on the Spark, ``./hbp
  setup gateway --join CODE`` here): the same handshake as the device links
  (``brain/distributed/transport.py``: no certificates, forward secrecy, an unknown
  identity or a wrong key fails it). Then the gateway's own framing (4-byte length, JSON)
  and operations: ``hello``, ``status``, ``search``, ``open``. Every rule of the gateway
  holds there (names stripped again, private addresses, DNS rebinding, redirects, ports,
  robots.txt, the blocklist, limits).

**The way between them.** The relay sits on an internal network of its own (no route
out). The Spark's door (nginx, the host's network) listens on that network's gateway
address, port 47480, for that network alone, and passes it to the gateway PC's address
and that one port. The life's own network has no route to it: the life reaches the
gateway PC only by asking the relay over its socket.

**What the gateway PC keeps.** Its key, the Spark's address, its settings, the blocklist,
SearXNG's settings, and an audit log of when and what kind (``audit_detail =
"minimal"``: the operation, who asked, refused and its code, how much came back), never a
query, an address, a host or a page's hash. Nothing it logs names a look-up.

**The key file** (``/etc/hbp/gateway.key``, the relay's and the gateway's, read again at
every connection so a new pairing needs no restart): JSON, ``{"identity": ..., "key":
<64 hex digits>}``.

The standard library only.
"""

from __future__ import annotations

import argparse
import hmac
import ipaddress
import json
import secrets
import socket
import ssl
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Optional, Sequence, Tuple, Union

from brain.distributed.transport import client_context, require_psk, server_context

from .web_gateway import (MAX_QUERY, MAX_REQUEST, MAX_URL, PROTOCOL, Gateway, GatewayError, IO_SECONDS,
                          Refused, answer, load_config, receive_message, refusal_for, send_message)

PathLike = Union[str, Path]

#: The gateway PC's one port for the Spark (the door relays to it; its firewall lets the
#: Spark's address alone reach it).
GATEWAY_PORT = 47480
#: The most a reply may be (a page of 200,000 characters and its links, as JSON).
MAX_REPLY = 32 << 20
#: Seconds to connect and complete the handshake.
CONNECT_SECONDS = 10.0
#: How long the relay keeps the gateway PC's status (a hello answers from it).
STATUS_SECONDS = 30.0
KEY_BYTES = 32


class RemoteError(GatewayError):
    """The gateway PC did not answer, did not let this house in, or answered outside the
    protocol. ``code``: ``connection``, ``unauthenticated`` or ``remote``."""

    def __init__(self, message: str, code: str = "remote"):
        super().__init__(message)
        self.code = code


# ------------------------------------------------------------------ the key
def new_key() -> Tuple[str, bytes]:
    """A fresh identity and key for one pairing."""
    return "hbp-spark-" + secrets.token_hex(4), secrets.token_bytes(KEY_BYTES)


def key_text(identity: str, key: bytes) -> str:
    """The key file's text for ``identity`` and ``key`` (JSON, the key in hex). Raises
    ValueError for an empty identity or a key that is not 32 bytes."""
    if not identity or len(key) != KEY_BYTES:
        raise ValueError("a gateway key is an identity and 32 bytes")
    return json.dumps({"identity": identity, "key": key.hex()}) + "\n"


def load_key(path: PathLike) -> Tuple[str, bytes]:
    """(identity, key) from the key file; ValueError if it is missing or not one."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        identity, key = str(data["identity"]), bytes.fromhex(str(data["key"]))
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ValueError(f"{path} holds no gateway key ({type(error).__name__}): ./hbp pair gateway on the "
                         f"Spark, ./hbp setup gateway --join CODE on the gateway PC") from None
    if not identity or len(key) != KEY_BYTES:
        raise ValueError(f"{path} holds no gateway key (an identity and 32 bytes)")
    return identity, key


def split_address(text: str, port: int = GATEWAY_PORT) -> Tuple[str, int]:
    """``host``, ``host:port``, ``[v6]`` or ``[v6]:port`` to (host, port)."""
    text = str(text).strip()
    if "://" in text:
        text = text.split("://", 1)[1]
    text = text.split("/", 1)[0]
    if text.startswith("["):
        host, _, rest = text[1:].partition("]")
        return host, int(rest[1:]) if rest.startswith(":") else port
    if text.count(":") == 1:
        host, _, given = text.partition(":")
        return host, int(given)
    return text, port


def _address(text: str) -> ipaddress._BaseAddress:
    address = ipaddress.ip_address(str(text).split("%", 1)[0])
    if address.version == 6 and address.ipv4_mapped is not None:
        return address.ipv4_mapped
    return address


def _role(who: str) -> str:
    role = str(who or "").split(":", 1)[0]
    return role if role in ("life", "admin") else "life"


# ------------------------------------------------------------------ the Spark's side: the relay
class RemoteGateway(Gateway):
    """The gateway, as the life has always asked it, with the gateway PC behind it.

    Here, on the Spark: the names, emails and phone numbers stripped (the same sanitiser
    and name sources the gateway had), the owner's blocklist and literal home addresses
    refused, the audit log written (as before, on the Spark). There, over TLS with the
    pre-shared key: everything else. A gateway PC that cannot be reached, or does not let
    this house in, is a refusal with its reason, which the life reads and records like any
    other ("its computer's connection is down")."""

    def __init__(self, config: Optional[Dict[str, Any]] = None, *,
                 connect: Optional[Callable[[Tuple[str, int], float], socket.socket]] = None, **options):
        super().__init__(config, **options)
        if not self.config.get("remote"):
            raise ValueError("remote: the gateway PC's address (host:port) is not set")
        if not self.config.get("remote_key"):
            raise ValueError("remote_key: the key file shared with the gateway PC is not set")
        require_psk()
        self.where = split_address(self.config["remote"])
        self.connect = connect or (lambda where, timeout: socket.create_connection(where, timeout=timeout))
        self.remote_seconds = float(self.config["timeout"]) + 25.0
        # The gateway PC's status, kept a little while: every call of the life's client says hello
        # first, and a hello need not cost a connection each time.
        self._status: Tuple[float, Dict[str, Any]] = (float("-inf"), {})
        self._status_lock = threading.Lock()

    # -------------------------------------------------------------- the wire
    def _ask(self, op: str, who: str = "life", key: Optional[Tuple[str, bytes]] = None,
             **arguments) -> Dict[str, Any]:
        """One request to the gateway PC on a connection of its own (a PSK handshake costs
        little), its result; RemoteError otherwise (and its status kept no longer). ``key``:
        (identity, key) in place of the key file's (the probe's wrong key)."""
        try:
            return self._ask_once(op, who, key, **arguments)
        except RemoteError:
            if key is None:
                with self._status_lock:
                    self._status = (float("-inf"), {})
            raise

    def _ask_once(self, op: str, who: str, key: Optional[Tuple[str, bytes]], **arguments) -> Dict[str, Any]:
        """One request to the gateway PC: connect, complete the TLS 1.3 handshake with the
        pre-shared key, send ``op`` for ``who`` (the life or the owner) and read the reply,
        closing the connection either way. Returns the result; raises ``RemoteError``
        (``unauthenticated``, ``connection`` or ``remote``) for each way it can fail."""
        try:
            identity, secret = key or load_key(self.config["remote_key"])
        except ValueError as error:
            raise RemoteError(str(error), "unauthenticated") from None
        host, port = self.where
        try:
            raw = self.connect((host, port), CONNECT_SECONDS)
        except OSError as error:
            raise RemoteError(f"the gateway PC ({host}:{port}) did not answer ({type(error).__name__}: {error})",
                              "connection") from None
        try:
            raw.settimeout(CONNECT_SECONDS)
            try:
                conn = client_context(identity, secret).wrap_socket(raw, server_hostname=None)
            except (ssl.SSLError, OSError) as error:
                raise RemoteError(f"the gateway PC ({host}:{port}) did not let this house in: its key, or this "
                                  f"Spark's address, is not the one it was given ({type(error).__name__}); "
                                  f"./hbp check on both machines", "unauthenticated") from None
            try:
                send_message(conn, {"op": op, "who": _role(who), **arguments}, timeout=IO_SECONDS)
                reply = receive_message(conn, MAX_REPLY, timeout=self.remote_seconds)
            except (OSError, GatewayError) as error:
                raise RemoteError(f"the gateway PC ({host}:{port}) stopped answering ({type(error).__name__})",
                                  "connection") from None
            finally:
                try:
                    conn.close()
                except OSError:
                    pass
        finally:
            try:
                raw.close()
            except OSError:
                pass
        if not isinstance(reply, dict):
            raise RemoteError(f"the gateway PC ({host}:{port}) closed the connection", "connection")
        if not reply.get("ok"):
            error = reply.get("error") or {}
            raise RemoteError(f"the gateway PC could not answer: {error.get('message') or 'no reason given'}")
        result = reply.get("result")
        return result if isinstance(result, dict) else {}

    @staticmethod
    def _refusal(result: Dict[str, Any], error: RemoteError) -> Dict[str, Any]:
        reason = ("its computer's connection is down: " if error.code == "connection" else "") + str(error)
        result.update(refused=True, reason=reason, code=error.code)
        return result

    @staticmethod
    def _merge_removed(here: Dict[str, int], there: Any) -> Dict[str, int]:
        out = dict(here)
        for kind, count in (there or {}).items() if isinstance(there, dict) else ():
            if isinstance(count, int) and count > 0:
                out[kind] = out.get(kind, 0) + count
        return out

    def _blocked(self, url: str) -> Optional[str]:
        host = (urlsplit_host(url) or "").rstrip(".").lower()
        return self.blocklist.blocked(host) if host else None

    # -------------------------------------------------------------- the operations
    def search(self, query: str, page: int = 1, who: str = "") -> Dict[str, Any]:
        """Search the web for ``query`` (``page`` of the results) through the gateway PC: the
        query cleaned of the house's names, email addresses and phone numbers here first, and
        results on the owner's blocklist left out. Returns the result as the gateway gives it,
        audited here; a refusal (nothing to search for, a gateway PC that does not answer or
        refuses) is a result too."""
        # Cleaned whole, then cut: a cut first could leave half a phone number too short to be seen.
        cleaned = self.sanitiser.clean(" ".join(str(query or "").split()))
        cleaned.text = cleaned.text[:MAX_QUERY]
        result: Dict[str, Any] = {"op": "search", "query": cleaned.text, "sanitised": cleaned.changed,
                                  "removed": cleaned.removed, "results": [], "count": 0,
                                  "safe_search": self.config["safe_search"], "refused": False}
        if not cleaned.text.strip():
            result.update(refused=True, reason="there is nothing to search for", code="empty")
            return self._done(result, who)
        try:
            there = self._ask("search", who, query=cleaned.text, page=max(int(page or 1), 1))
        except RemoteError as error:
            return self._done(self._refusal(result, error), who)
        found = []
        for item in there.get("results") or []:
            if isinstance(item, dict) and not self._blocked(str(item.get("url") or "")):
                found.append({**item, "n": len(found) + 1})
        removed = self._merge_removed(cleaned.removed, there.get("removed"))
        result.update({key: there[key] for key in ("query", "safe_search", "refused", "reason", "code")
                       if key in there})
        result.update(results=found, count=len(found), removed=removed,
                      sanitised=bool(cleaned.changed or there.get("sanitised")))
        return self._done(result, who)

    def open(self, url: str, who: str = "") -> Dict[str, Any]:
        """Read the page at ``url`` through the gateway PC. The address is cleaned here first
        (``https://`` assumed when it names no scheme) and refused here for what the Spark can
        tell itself (the scheme, a name or password in it, its port, the blocklist, a literal
        home address); a page a redirect brought from a blocked site is refused after the fact
        and its text not kept. Returns the result, audited here."""
        asked = str(url or "").strip()                      # cleaned whole; too long is refused (_check)
        given_scheme = "://" in asked
        cleaned = self.sanitiser.clean_url(asked if given_scheme or not asked else "https://" + asked)
        result: Dict[str, Any] = {"op": "open", "requested": cleaned.text[:MAX_URL], "url": cleaned.text[:MAX_URL],
                                  "sanitised": cleaned.changed, "removed": cleaned.removed, "refused": False}
        try:
            if not asked:
                raise Refused("there is no address to open", "empty")
            # Here first: the scheme, a name or password in it, its port, the owner's blocklist,
            # and a literal home address (the gateway PC refuses each again).
            _, host, _, _ = self._check(cleaned.text)
            try:
                ipaddress.ip_address(host.strip("[]"))
            except ValueError:
                pass
            else:
                why = refusal_for(host, self.allow, self.refuse)
                if why:
                    raise Refused(f"{host} leads to {why}: it reads the public web only", "private")
        except Refused as refusal:
            result.update(refused=True, reason=refusal.reason, code=refusal.code)
            return self._done(result, who)
        sent = cleaned.text if given_scheme else cleaned.text.split("://", 1)[1]
        try:
            there = self._ask("open", who, url=sent)
        except RemoteError as error:
            return self._done(self._refusal(result, error), who)
        removed = self._merge_removed(cleaned.removed, there.get("removed"))
        result.update({key: value for key, value in there.items() if key not in ("op", "requested", "removed",
                                                                                 "sanitised")})
        result.update(removed=removed, sanitised=bool(cleaned.changed or there.get("sanitised")))
        blocked = None if result.get("refused") else self._blocked(str(result.get("url") or ""))
        if blocked:
            # Redirected onto a site the owner blocked here: refused, its text not kept.
            for key in ("text", "links", "title", "chars", "sha256", "truncated"):
                result.pop(key, None)
            result.update(refused=True, reason=f"{urlsplit_host(result['url'])} is on the blocklist ({blocked})",
                          code="blocked")
        return self._done(result, who)

    def status(self) -> Dict[str, Any]:
        """The relay's own state (its names, blocklist and counts, and where the gateway PC
        is) with the gateway PC's status, which is kept ``STATUS_SECONDS``; ``reachable``
        False, and why, when it does not answer."""
        here = {"protocol": PROTOCOL, "names": self.sanitiser.count, "blocklist": len(self.blocklist),
                "counts": dict(self.counts), "remote": "%s:%d" % self.where,
                "via": "TLS 1.3 with a pre-shared key, through the door"}
        with self._status_lock:
            at, kept = self._status
        if self.clock() - at < STATUS_SECONDS:
            there = kept
        else:
            try:
                there = self._ask("status", "admin")
            except RemoteError as error:
                return {**here, "reachable": False, "safe_search": None, "error": str(error), "code": error.code}
            with self._status_lock:
                self._status = (self.clock(), there)
        return {**there, **here, "reachable": True, "remote_names": there.get("names"),
                "remote_blocklist": there.get("blocklist"), "remote_counts": there.get("counts")}


def urlsplit_host(url: str) -> str:
    """The host in ``url``, or "" when it names none or cannot be read."""
    from urllib.parse import urlsplit

    try:
        return urlsplit(str(url)).hostname or ""
    except ValueError:
        return ""


# ------------------------------------------------------------------ the gateway PC's side: the listener
class RemoteServer:
    """``gateway`` on one TCP port, for the Spark alone.

    ``allow_from``: the Spark's addresses. Anyone else's connection is closed before a byte
    of it is read (no handshake, no request). The Spark's must complete a TLS 1.3 handshake
    with the key in ``key_path`` (read again at every connection), then asks in the
    gateway's own framing. ``max_request`` and ``tag`` (its log's) are a subclass's to change
    (the code writer's listener, ``world/code_writer.py``, takes a night's files)."""

    max_request = MAX_REQUEST
    tag = "web"

    def __init__(self, gateway: Gateway, listen: str, key_path: PathLike, allow_from: Iterable[str], *,
                 max_clients: int = 8, log: Callable[[str], None] = print, handshake_seconds: float = CONNECT_SECONDS,
                 idle_seconds: float = 120.0):
        require_psk()
        self.gateway = gateway
        self.host, self.port = split_address(listen, GATEWAY_PORT)
        self.key_path = Path(key_path)
        load_key(self.key_path)                     # a listener without its key does not start
        self.allow = {_address(a) for a in allow_from if str(a).strip()}
        if not self.allow:
            raise ValueError("listen_from: no address may ask (give the Spark's address)")
        self.max_clients, self.log = int(max_clients), log
        self.handshake_seconds, self.idle_seconds = float(handshake_seconds), float(idle_seconds)
        self._server: Optional[socket.socket] = None
        self._thread: Optional[threading.Thread] = None
        self._stopping = threading.Event()
        self._clients: Dict[int, socket.socket] = {}
        self._lock = threading.Lock()
        self.refused = 0
        self.failed = 0
        self.answered = 0

    def bind(self) -> "RemoteServer":
        """Listen on the configured address and port (port 0: a free one, read back into
        ``port``)."""
        host = self.host or "0.0.0.0"
        family = socket.AF_INET6 if ":" in host else socket.AF_INET
        server = socket.socket(family, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((host, self.port))
        server.listen(16)
        self._server = server
        self.port = server.getsockname()[1]
        return self

    def start(self) -> "RemoteServer":
        """Serve on a thread of its own, binding first if it is not yet bound."""
        if self._server is None:
            self.bind()
        self._thread = threading.Thread(target=self.serve_forever, daemon=True, name="web-remote")
        self._thread.start()
        return self

    def allowed(self, address: str) -> bool:
        """Whether ``address`` is one of the Spark's (an IPv4-mapped IPv6 address read as
        IPv4)."""
        try:
            return _address(address) in self.allow
        except ValueError:
            return False

    def serve_forever(self) -> None:
        """Accept connections until stopped. One from an address not allowed is closed before
        a byte of it is read, one past ``max_clients`` at once is closed, and each other is
        served on a thread of its own (``_client``)."""
        if self._server is None:
            self.bind()
        server = self._server
        server.settimeout(0.5)
        while not self._stopping.is_set():
            try:
                conn, peer = server.accept()
            except socket.timeout:
                continue
            except OSError:
                if self._stopping.is_set():
                    break
                time.sleep(0.05)
                continue
            if not self.allowed(peer[0]):
                # Before a byte is read: no handshake, no request.
                self.refused += 1
                self.log(f"[{self.tag}] refused a connection from {peer[0]}: it answers the Spark alone")
                _close(conn)
                continue
            with self._lock:
                busy = len(self._clients) >= self.max_clients
                if not busy:
                    self._clients[id(conn)] = conn
            if busy:
                _close(conn)
                continue
            threading.Thread(target=self._client, args=(conn, peer[0]), daemon=True,
                             name="web-remote-client").start()

    def _lookup(self, identity: str) -> Optional[bytes]:
        try:
            known, key = load_key(self.key_path)
        except ValueError:
            return None
        return key if hmac.compare_digest(identity.encode("utf-8"), known.encode("utf-8")) else None

    def _client(self, raw: socket.socket, address: str) -> None:
        """Serve one connection from the Spark: the TLS handshake with the pre-shared key (a
        failure is logged and the connection closed), then requests in the gateway's framing
        until the Spark closes it, it is idle ``idle_seconds``, or the server stops. A request
        outside the framing is answered with a protocol error, and the connection closed."""
        conn: Optional[socket.socket] = None
        try:
            raw.settimeout(self.handshake_seconds)
            try:
                conn = server_context(self._lookup).wrap_socket(raw, server_side=True)
            except (ssl.SSLError, OSError) as error:
                self.failed += 1
                self.log(f"[{self.tag}] the handshake from {address} failed ({type(error).__name__}): not this "
                         f"house's key")
                return
            while not self._stopping.is_set():
                try:
                    request = receive_message(conn, self.max_request, IO_SECONDS, idle=self.idle_seconds)
                except GatewayError as error:
                    send_message(conn, {"ok": False, "error": {"type": "Protocol", "message": str(error)}})
                    return
                if request is None:
                    return
                self.answered += 1
                send_message(conn, self.handle(request), timeout=IO_SECONDS)
        except (OSError, ValueError):
            pass
        finally:
            with self._lock:
                self._clients.pop(id(raw), None)
            _close(conn or raw)

    def handle(self, request: Any) -> Dict[str, Any]:
        """The gateway's answer to one request from the Spark, as the life or the owner it was
        asked for."""
        role = _role(request.get("who") if isinstance(request, dict) else "")
        return answer(self.gateway, request, f"spark-{role}", {"protocol": PROTOCOL, "role": "spark", "as": role},
                      self.log)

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
        """Stop serving: the listening socket closed, every client's connection shut down, and
        the serving thread joined (up to five seconds)."""
        self.interrupt()
        if self._server is not None:
            _close(self._server)
        with self._lock:
            clients = list(self._clients.values())
        for conn in clients:
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=5.0)

    def __enter__(self) -> "RemoteServer":
        return self

    def __exit__(self, *_) -> None:
        self.stop()


def _close(conn: Optional[socket.socket]) -> None:
    if conn is None:
        return
    try:
        conn.close()
    except OSError:
        pass


# ------------------------------------------------------------------ ./hbp check on the Spark
def probe(config: Dict[str, Any], connect: Optional[Callable] = None) -> Dict[str, Any]:
    """Whether the gateway PC answers this Spark with its key, and refuses a wrong one:
    ``{"reachable", "authenticated", "wrong_key_refused", "status" | "error"}``."""
    out: Dict[str, Any] = {"remote": config.get("remote")}
    gateway = RemoteGateway({**config, "audit_log": ""}, connect=connect, log=lambda text: None)
    try:
        out["status"] = gateway._ask("status", "admin")
        out.update(reachable=True, authenticated=True)
    except RemoteError as error:
        out.update(reachable=error.code != "connection", authenticated=False, error=str(error), code=error.code)
        return out
    # The same, with a key the gateway PC was never given: it must not let it in.
    identity, _ = load_key(config["remote_key"])
    try:
        gateway._ask("status", "admin", key=(identity, secrets.token_bytes(KEY_BYTES)))
        out["wrong_key_refused"] = False
    except RemoteError as error:
        out["wrong_key_refused"] = error.code == "unauthenticated"
        out["wrong_key"] = str(error)
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    """The command line: ``probe`` prints whether the gateway PC answers this Spark's key and
    refuses a wrong one (JSON). Returns 0 only when both hold."""
    parser = argparse.ArgumentParser(prog="python -m world.web_remote",
                                     description="Its computer's gateway on another PC (docs/computer.md).")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("probe", help="the gateway PC answers this Spark's key and refuses a wrong one (JSON)")
    p.add_argument("--config", default="/etc/hbp/web-gateway.toml")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
    except ValueError as error:
        print(json.dumps({"reachable": False, "authenticated": False, "error": str(error)}))
        return 1
    if not config.get("remote"):
        print(json.dumps({"reachable": False, "authenticated": False,
                          "error": "no remote gateway in its settings (remote)"}))
        return 1
    result = probe(config)
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result.get("authenticated") and result.get("wrong_key_refused") else 1


if __name__ == "__main__":
    sys.exit(main())
