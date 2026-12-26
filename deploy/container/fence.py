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

Nothing of the house may open a connection into the namespace either (its input chain drops
a new one from any of those ranges), with one exception on the gateway PC
(``deploy/compose.gateway.yaml``): the Spark's address (``HBP_FENCE_FROM``) may reach the
gateway's one port (``HBP_FENCE_PORT``), and the namespace may answer that connection, and
only that one (``ct state established``): it still cannot open one to the Spark.

``--check`` sends a datagram to a few home addresses. Behind the wall the kernel refuses
each at once (EPERM: only a local firewall's verdict gives that); anything else means the
wall is not up, and the caller does not start (fail closed: its restart policy tries
again). A connection the gateway tries there fails at once (no route to host). Only the
standard library: it also runs in SearXNG's image.
"""

from __future__ import annotations

import errno
import ipaddress
import os
import signal
import socket
import subprocess
import sys
from pathlib import Path
from typing import Sequence, Union

#: What hbp-web-gateway.service denied (world/web_gateway.py UNIT_DENIED: a test keeps the
#: three the same).
DENIED_V4 = ("0.0.0.0/8", "10.0.0.0/8", "100.64.0.0/10", "127.0.0.0/8", "169.254.0.0/16", "172.16.0.0/12",
             "192.168.0.0/16", "198.18.0.0/15", "224.0.0.0/4", "240.0.0.0/4")
DENIED_V6 = ("::1/128", "fc00::/7", "fe80::/10", "ff00::/8")
TABLE = "hbp_fence"
MARK = Path("/tmp/fenced")
PROBES = (("192.168.255.254", 9), ("10.255.255.254", 9), ("172.31.255.254", 9))


def spark_from(text: str = "") -> list:
    """The Spark's addresses (``HBP_FENCE_FROM``, comma-separated): each an address, never a
    range (a range would let more than the Spark in)."""
    out = []
    for word in (text if text else os.environ.get("HBP_FENCE_FROM", "")).replace(" ", ",").split(","):
        if word.strip():
            out.append(ipaddress.ip_address(word.strip()))
    return out


def ruleset(spark: Sequence = (), port: Union[int, Sequence[int]] = 0) -> str:
    """The namespace's firewall; with ``spark`` and ``port`` (the gateway PC), the one way in
    (a port each for the gateway and, where there is one, the code writer)."""
    spark4 = sorted(str(a) for a in spark if a.version == 4)
    spark6 = sorted(str(a) for a in spark if a.version == 6)
    way_in, way_back = [], []
    for one in ([port] if isinstance(port, int) else list(port)):
        if not one:
            continue
        for family, found in (("ip", spark4), ("ip6", spark6)):
            if found:
                way_in.append(f"        {family} saddr {{ {', '.join(found)} }} tcp dport {one} accept")
                way_back.append(f"        {family} daddr {{ {', '.join(found)} }} tcp sport {one} ct state established "
                                "accept")
        way_in.append(f"        tcp dport {one} counter drop")
    return "\n".join((
        f"table inet {TABLE} {{",
        "    chain input {",
        "        type filter hook input priority 0; policy accept;",
        '        iif "lo" accept',
        "        ct state established,related accept",
        "        icmpv6 type { nd-neighbor-solicit, nd-neighbor-advert, nd-router-advert } accept",
        *way_in,
        f"        ip saddr {{ {', '.join(DENIED_V4)} }} counter drop",
        f"        ip6 saddr {{ {', '.join(DENIED_V6)} }} counter drop",
        "    }",
        "    chain output {",
        "        type filter hook output priority 0; policy accept;",
        '        oif "lo" accept',
        *way_back,
        f"        ip daddr {{ {', '.join(DENIED_V4)} }} counter reject with icmpx admin-prohibited",
        f"        ip6 daddr {{ {', '.join(DENIED_V6)} }} counter reject with icmpx admin-prohibited",
        "    }",
        "}",
        ""))


def configured() -> str:
    """This namespace's rules, from its environment (the gateway PC's Spark and port, if any)."""
    ports = fence_ports()
    spark = spark_from()
    if bool(ports) != bool(spark):
        raise SystemExit("[web-net] HBP_FENCE_FROM and HBP_FENCE_PORT go together (the Spark's address and the "
                         "gateway's port)")
    return ruleset(spark, ports)


def fence_ports(text: str = "") -> list:
    """The ports the Spark may reach (``HBP_FENCE_PORT``: the gateway's, and the code writer's
    where there is one, comma-separated)."""
    given = text if text else os.environ.get("HBP_FENCE_PORT", "")
    return [int(word) for word in given.replace(" ", ",").split(",") if word.strip() and int(word)]


def apply() -> int:
    """--apply, as root with CAP_NET_ADMIN in the web-net container: the namespace's firewall set
    (an earlier table replaced) and checked, a mark left for its health check (/tmp/fenced), then held
    until stopped, so the container keeps the namespace for the gateway and SearXNG. Returns 1 when
    the rules could not be set or do not refuse a home address."""
    subprocess.run(["nft", "delete", "table", "inet", TABLE], capture_output=True)
    done = subprocess.run(["nft", "-f", "-"], input=configured(), text=True, capture_output=True)
    if done.returncode != 0:
        print(f"[web-net] the firewall could not be set: {done.stderr.strip()}", file=sys.stderr, flush=True)
        return 1
    if not check(quiet=True):
        print("[web-net] the firewall is set but a home address is not refused", file=sys.stderr, flush=True)
        return 1
    MARK.write_text("fenced\n")
    spark = spark_from()
    print("[web-net] its computer's network: the public internet only (the house, the host and Docker's "
          "networks refused)" + (f"; the Spark ({', '.join(map(str, spark))}) alone may reach port "
                                 f"{', '.join(map(str, fence_ports()))}" if spark else "")
          + "; holding the namespace", flush=True)
    def stop(*_):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    while True:
        signal.pause()


def check(quiet: bool = False) -> bool:
    """Whether the wall is up: a datagram to each of a few home addresses (``PROBES``) must be
    refused by the kernel at once (EPERM: only a local firewall gives that). Unless ``quiet``, it says
    why not."""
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
    """``fence.py --apply | --check | --rules`` (--rules prints the rules this environment makes);
    the usage and 2 for anything else."""
    if argv[:1] == ["--apply"]:
        return apply()
    if argv[:1] == ["--check"]:
        return 0 if check() else 1
    if argv[:1] == ["--rules"]:
        print(configured(), end="")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
