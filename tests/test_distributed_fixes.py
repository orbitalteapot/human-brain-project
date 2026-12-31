"""Fixes in the code that spans machines, each held by the test that would have caught it.

A core shard turned away at the Spark's door (``brain/regionparallel/corelink.py``,
``knock``): an enrolled device that is not a shard of this run, or a revoked one, fails the
door's TLS-PSK handshake. ``knock`` used to let the raw ``ssl.SSLError``
(``SSLV3_ALERT_HANDSHAKE_FAILURE``) through, which tells the owner nothing; it says
``LinkRefused`` with the reason now, the refusal its documentation promised.

Half-open connections at the region port (``brain/regionparallel/server.py``): each new
connection got a handshake thread of its own, with nothing bounding how many were waiting
at once, so anyone on the network could hold any number of threads for ``hello_timeout``
each. ``RegionServer`` sheds connections past ``max_handshakes`` as the task coordinator
does, and a host still gets in once the others have timed out.
"""

from __future__ import annotations

import socket
import ssl
import threading
import time

import pytest

pytestmark = pytest.mark.skipif(not getattr(ssl, "HAS_PSK", False),
                                reason="TLS-PSK needs Python 3.13+ built against OpenSSL")


def test_a_shard_turned_away_at_the_door_is_told_why(tmp_path):
    from brain.distributed.devices import Registry
    from brain.regionparallel.corelink import REFUSED_AT_THE_DOOR, CoreDoor, LinkRefused, knock

    registry = Registry(tmp_path / "devices.json")
    named = registry.add("core1")
    other = registry.add("phone")
    gone = registry.add("old")
    gone_code = registry.join_code(gone, "127.0.0.1:1")      # its code, kept from before
    registry.revoke("old")
    door = CoreDoor(registry, ["core1"], "127.0.0.1", [], allow_loopback=True, port=0,
                    log=lambda _: None).open()
    said = {}

    def admit():
        said["admitted"] = door.admit(timeout=60)

    thread = threading.Thread(target=admit, daemon=True)
    thread.start()
    try:
        for code in (registry.join_code(other, "127.0.0.1:1"), gone_code):
            with pytest.raises(LinkRefused, match="did not accept this device") as refused:
                knock(code, "127.0.0.1", "127.0.0.1", port=door.port, timeout=5)
            assert str(refused.value) == REFUSED_AT_THE_DOOR
            assert isinstance(refused.value.__cause__, ssl.SSLError)    # the TLS error kept
        # The shard that is named still gets in after the refusals.
        assigned_thread = threading.Thread(
            target=lambda: said.update(knocked=knock(registry.join_code(named, "127.0.0.1:1"),
                                                     "127.0.0.1", "127.0.0.1", port=door.port,
                                                     timeout=30)), daemon=True)
        assigned_thread.start()
        thread.join(timeout=30)
        assert [a.name for a in said["admitted"]] == ["core1"]
        door.assign("gloo")
        assigned_thread.join(timeout=30)
        assert said["knocked"]["rank"] == 1 and said["knocked"]["backend"] == "gloo"
    finally:
        door.close()


def _handshake_threads() -> int:
    return sum(1 for thread in threading.enumerate() if thread.name == "region-handshake")


def _closed_by_server(raw: socket.socket) -> bool:
    """Whether the server has closed ``raw`` (it says nothing to a client that says nothing)."""
    raw.settimeout(0.2)
    try:
        return raw.recv(1) == b""
    except socket.timeout:
        return False
    except OSError:
        return True


def test_the_region_port_bounds_handshakes_in_progress(tmp_path):
    from brain.distributed import transport
    from brain.distributed.devices import JoinCode, Registry
    from brain.regionparallel.handles import PROTOCOL
    from brain.regionparallel.server import RegionServer

    registry = Registry(tmp_path / "devices.json")
    join = JoinCode.decode(registry.join_code(registry.add("pc32"), "127.0.0.1:1"))
    server = RegionServer(registry, host="127.0.0.1", port=0, hello_timeout=4.0, max_handshakes=2,
                          log=lambda _: None).start()
    stalled = []
    try:
        before = _handshake_threads()
        # Four connections that never start a handshake: two take the slots, two are shed.
        stalled = [socket.create_connection(server.address, timeout=5) for _ in range(4)]
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and sum(map(_closed_by_server, stalled)) < 2:
            pass
        assert _handshake_threads() - before == 2
        assert sum(map(_closed_by_server, stalled)) == 2
        # While both slots are held, a proper host is shed too, before its handshake.
        with pytest.raises(OSError):
            transport.connect(server.address, join.device_id, join.secret, timeout=5).recv(timeout=5)
        # Once the stalled handshakes time out, the host gets in.
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and _handshake_threads() > before:
            time.sleep(0.1)
        connection = transport.connect(server.address, join.device_id, join.secret, timeout=5)
        connection.send("region_hello", device=join.device_id, version=PROTOCOL, capabilities={})
        assert server.session("pc32", timeout=10) is not None
    finally:
        for raw in stalled:
            raw.close()
        server.stop()


def test_a_host_paired_with_another_life_is_told_how_to_pair_again_and_the_life_says_so(tmp_path):
    """docs/local-test-report.md, issue 26: after a new life replaced the old one on kept settings, the feature
    host kept the old join code and failed its handshake (SSLV3_ALERT_HANDSHAKE_FAILURE) for ever, and the life
    paused its training with no hint. Now the host's error says the life does not know its code and how to pair
    it again, and the life's region port says once which device it refused and the same."""
    from brain.distributed import transport
    from brain.distributed.devices import JoinCode, Registry
    from brain.regionparallel.server import RegionServer

    old = Registry(tmp_path / "old" / "devices.json")
    join = JoinCode.decode(old.join_code(old.add("gpu-pc"), "127.0.0.1:1"))
    new = Registry(tmp_path / "new" / "devices.json")              # the new life's own registry
    said = []
    server = RegionServer(new, host="127.0.0.1", port=0, hello_timeout=4.0, log=said.append).start()
    try:
        for _ in range(2):
            with pytest.raises(transport.NotPaired) as refused:
                transport.connect(server.address, join.device_id, join.secret, timeout=5)
            assert "does not know this device's join code" in str(refused.value)
            assert "./hbp pair hosts" in str(refused.value) and "./hbp up" in str(refused.value)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not said:
            time.sleep(0.05)
        assert len(said) == 1, said                                 # once, however often it tries
        assert join.device_id in said[0] and "not paired with this life" in said[0]
        assert "./hbp pair hosts" in said[0] and server.refused >= 2
        # A device the life knows is not refused, and nothing more is said.
        known = JoinCode.decode(new.join_code(new.add("gpu-pc"), "127.0.0.1:1"))
        transport.connect(server.address, known.device_id, known.secret, timeout=5).close()
        assert len(said) == 1
    finally:
        server.stop()
