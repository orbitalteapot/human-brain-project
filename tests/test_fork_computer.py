"""A fork's computer reaches the house's web gateway as the life's does.

The life's unit gives it ``HBP_WEB_SOCKET``; a fork is made by the battery's unit or by hand,
which do not. So a fork's computer takes ``$HBP_WEB_SOCKET`` when it is set, else the
gateway's system unit's socket (``/run/hbp-web/web.sock``) when one is there, else none: no
connection, as the life has none without a gateway (``brain/research/targets.py``,
``fork_web_socket``; ``docs/research/protocols.md``, "Forks").
"""

from __future__ import annotations

import socket
from pathlib import Path
from types import SimpleNamespace

import pytest

from brain.research import targets


@pytest.fixture
def unit_socket(tmp_path, monkeypatch):
    """A socket where the gateway's unit puts its own, and no ``$HBP_WEB_SOCKET``."""
    import world.web_gateway as gateway

    path = tmp_path / "web.sock"
    if len(str(path).encode()) > 100:
        pytest.skip("the temporary folder's path is too long for a Unix socket")
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(path))
    monkeypatch.delenv(gateway.SOCKET_ENV, raising=False)
    monkeypatch.setattr(gateway, "DEFAULT_SOCKET", str(path))
    yield path
    server.close()


def test_the_units_socket_when_nothing_else_is_said(unit_socket, tmp_path, monkeypatch):
    assert targets.fork_web_socket() == str(unit_socket)
    monkeypatch.setenv("HBP_WEB_SOCKET", "/somewhere/else.sock")     # what the environment says wins
    assert targets.fork_web_socket() == "/somewhere/else.sock"
    monkeypatch.delenv("HBP_WEB_SOCKET")
    unit_socket.unlink()                                              # no gateway: no connection
    assert targets.fork_web_socket() is None
    unit_socket.write_text("not a socket")
    assert targets.fork_web_socket() is None


def test_a_forked_life_is_given_the_gateways_socket(unit_socket, tmp_path, monkeypatch):
    """``ForkLife`` hands the socket to the life it builds (``--web-socket``), which gives it to
    its computer (``brain/agency/computer.py``, ``open_computer``)."""
    import live_in_world

    class Built(Exception):
        pass

    given = {}

    def living(args, cfg, device, research=None):
        given["args"] = args
        raise Built

    monkeypatch.setattr(live_in_world, "Living", living)
    monkeypatch.setattr(live_in_world, "embodied_config", lambda args: SimpleNamespace(modalities="text"))
    run = SimpleNamespace(checkpoint=tmp_path / "life.pt", state=tmp_path / "world.state",
                          journal=tmp_path / "journal.txt", workspace=tmp_path / "workspace", root=tmp_path)
    with pytest.raises(Built):
        targets.ForkLife(run, log=lambda *_: None)
    assert given["args"].web_socket == str(unit_socket)
    assert Path(given["args"].web_socket).is_socket()
