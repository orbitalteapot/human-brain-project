"""Fixes in the code that spans machines, each held by the test that would have caught it.

A core shard turned away at the Spark's door (``brain/regionparallel/corelink.py``,
``knock``): an enrolled device that is not a shard of this run, or a revoked one, fails the
door's TLS-PSK handshake. ``knock`` used to let the raw ``ssl.SSLError``
(``SSLV3_ALERT_HANDSHAKE_FAILURE``) through, which tells the owner nothing; it says
``LinkRefused`` with the reason now, the refusal its documentation promised.
"""

from __future__ import annotations

import ssl
import threading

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
