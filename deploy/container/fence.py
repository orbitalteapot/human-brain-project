"""The second wall of its computer's web gateway, in containers (docs/computer.md).

    fence.py --apply      (root, CAP_NET_ADMIN, in the web-net container: once, then holds)
    fence.py --check      (the gateway and SearXNG, before they start: is the wall there?)

The gateway refuses every address of the house itself (world/web_gateway.py). On the
accounts' Spark its unit added a second wall, ``IPAddressDeny`` of the home ranges
(hbp-web-gateway.service). Here the gateway and SearXNG share one network namespace, held
by the ``web-net`` container, and this puts the same list into that namespace's firewall
(nftables): no connection from it to the house, the host, Docker's networks or any private,
loopback, link-local, carrier-grade, benchmarking, multicast or reserved range. Loopback
inside the namespace stays open (Docker's own name server is there, 127.0.0.11). Neither
the gateway nor SearXNG has CAP_NET_ADMIN: they cannot change it.

``--check`` sends a datagram to a few home addresses. Behind the wall the kernel refuses
each at once (EPERM: only a local firewall's verdict gives that); anything else means the
wall is not up, and the caller does not start (fail closed: its restart policy tries
again). A connection the gateway tries there fails at once (no route to host). Only the standard library: it also runs in
SearXNG's image.
"""

from __future__ import annotations

import errno
import signal
import socket
import subprocess
import sys
from pathlib import Path

#: What hbp-web-gateway.service denied (world/web_gateway.py UNIT_DENIED: a test keeps the
#: three the same).
DENIED_V4 = ("0.0.0.0/8", "10.0.0.0/8", "100.64.0.0/10", "127.0.0.0/8", "169.254.0.0/16", "172.16.0.0/12",
             "192.168.0.0/16", "198.18.0.0/15", "224.0.0.0/4", "240.0.0.0/4")
DENIED_V6 = ("::1/128", "fc00::/7", "fe80::/10", "ff00::/8")
TABLE = "hbp_fence"
MARK = Path("/tmp/fenced")
PROBES = (("192.168.255.254", 9), ("10.255.255.254", 9), ("172.31.255.254", 9))


def ruleset() -> str:
    return "\n".join((
        f"table inet {TABLE} {{",
        "    chain output {",
        "        type filter hook output priority 0; policy accept;",
        '        oif "lo" accept',
        f"        ip daddr {{ {', '.join(DENIED_V4)} }} counter reject with icmpx admin-prohibited",
        f"        ip6 daddr {{ {', '.join(DENIED_V6)} }} counter reject with icmpx admin-prohibited",
        "    }",
        "}",
        ""))


def apply() -> int:
    subprocess.run(["nft", "delete", "table", "inet", TABLE], capture_output=True)
    done = subprocess.run(["nft", "-f", "-"], input=ruleset(), text=True, capture_output=True)
    if done.returncode != 0:
        print(f"[web-net] the firewall could not be set: {done.stderr.strip()}", file=sys.stderr, flush=True)
        return 1
    if not check(quiet=True):
        print("[web-net] the firewall is set but a home address is not refused", file=sys.stderr, flush=True)
        return 1
    MARK.write_text("fenced\n")
    print("[web-net] its computer's network: the public internet only (the house, the host and Docker's "
          "networks refused); holding the namespace", flush=True)
    def stop(*_):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    while True:
        signal.pause()


def check(quiet: bool = False) -> bool:
    for host, port in PROBES:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.sendto(b"fence", (host, port))
        except PermissionError:
            continue                                 # refused by the kernel's firewall: the wall is there
        except OSError as error:
            if not quiet:
                print(f"[fence] {host}:{port} was not refused by the firewall "
                      f"({errno.errorcode.get(error.errno, error)}): not starting", file=sys.stderr, flush=True)
            return False
        else:
            if not quiet:
                print(f"[fence] a datagram to {host}:{port} left: no firewall here, not starting",
                      file=sys.stderr, flush=True)
            return False
        finally:
            sock.close()
    return True


def main(argv) -> int:
    if argv[:1] == ["--apply"]:
        return apply()
    if argv[:1] == ["--check"]:
        return 0 if check() else 1
    if argv[:1] == ["--rules"]:
        print(ruleset(), end="")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
