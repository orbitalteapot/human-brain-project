"""Every combination of compose files ./hbp uses merges into lists with no item twice.

Compose adds a later file's list to the earlier one's (security_opt, cap_add, aliases, ...).
Some versions drop what is then repeated; others refuse it ("services.life.security_opt items
at 0 and 1 are equal"), and with it ``./hbp up``. So the files themselves must not repeat
anything, whichever Compose an owner has: these files are merged here the way Compose merges
them (lists appended; ``networks`` by name; a command replaced) without dropping anything, for
every set of files ``hbp.compose_files`` gives for any machine, and no list may hold an item
twice. ``docker compose config`` is not used: it would show only what the local version does.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import itertools
import json
from pathlib import Path
from typing import Iterator, List, Tuple

import pytest

yaml = pytest.importorskip("yaml", reason="PyYAML reads the compose files (pip install pyyaml)")

ROOT = Path(__file__).resolve().parents[1]
_loader = importlib.machinery.SourceFileLoader("hbp_compose_files", str(ROOT / "hbp"))
hbp = importlib.util.module_from_spec(importlib.util.spec_from_loader(_loader.name, _loader))
_loader.exec_module(hbp)

#: Lists Compose replaces rather than adds to (a command's words may repeat).
REPLACED = {"command", "entrypoint", "test"}


def merged(base, over, key: str = ""):
    """``over`` merged onto ``base`` as Compose merges files, without dropping repeats."""
    if key == "networks":
        base, over = (dict.fromkeys(x) if isinstance(x, list) else x for x in (base, over))
    if isinstance(base, dict) and isinstance(over, dict):
        out = dict(base)
        for name, value in over.items():
            out[name] = merged(base[name], value, name) if name in base else value
        return out
    if over is None:
        return base
    if isinstance(base, list) and isinstance(over, list) and key not in REPLACED:
        return base + over
    return over


def repeats(node, path: Tuple[str, ...] = ()) -> Iterator[Tuple[str, List[str]]]:
    """(where, what) for every list under ``node`` holding an item twice."""
    if isinstance(node, dict):
        for name, value in node.items():
            yield from repeats(value, path + (str(name),))
    elif isinstance(node, list) and (not path or path[-1] not in REPLACED):
        items = [json.dumps(item, sort_keys=True) for item in node]
        twice = sorted({item for item in items if items.count(item) > 1})
        if twice:
            yield ".".join(path), twice


def combinations() -> dict:
    """Each set of compose files ./hbp uses, with one machine's settings that give it."""
    found = {}
    for size in range(1, len(hbp.ROLES) + 1):
        for roles in itertools.combinations(hbp.ROLES, size):
            for variant, life_gpu, display, sandbox, gateway, core, writer, robot, advisor, backup in itertools.product(
                    ("cpu", "gpu"), ("", "cdi"), ("", ":0"), (True, False), ("", "gatewaypc"), (False, True),
                    (False, True), (False, True), (False, True), (False, True)):
                cfg = hbp.defaults()
                cfg["roles"] = list(roles)
                cfg["variant"] = variant
                cfg["spark"].update(life_gpu=life_gpu, self_change_sandbox=sandbox, gateway=gateway)
                cfg["world"]["display"] = display
                if robot:                 # it lives in a robot body: the robot role beside it
                    cfg["spark"]["lives_in"] = "robot"
                if core:                  # a core shard here, or the life's way to its shards
                    cfg["spark"].update(core_shards=["spark2"], core_link="192.168.100.0/24",
                                        core_iface="eth1", core_address="192.168.100.11")
                    cfg["gpu"].update(core_join="hbp1.core", core_spark="192.168.100.11",
                                      core_link="192.168.100.0/24", core_iface="eth1",
                                      core_address="192.168.100.12")
                if writer:                # the writer of its code changes beside the gateway
                    cfg["gateway"]["code_writer"].update(enabled=True, model="test-model")
                if advisor:               # its advisor beside it (docs/advisor.md), on this machine's CPU
                    cfg["placement"] = {"roles": {"advisor": {"machine": "this", "card": "cpu"}}}
                if backup:                # the nightly backup (brain/backup.py), to a machine of the house
                    cfg["backup"]["to"] = "me@nas.lan:/backups/hbp"
                files = tuple(path.name for path in hbp.compose_files(cfg))
                found.setdefault(files, (roles, variant, life_gpu, display, sandbox, gateway, core, writer, robot,
                                         advisor, backup))
    return found


def merged_files(files) -> dict:
    out: dict = {}
    for name in files:
        out = merged(out, yaml.safe_load((ROOT / "deploy" / name).read_text(encoding="utf-8")))
    return out


def test_the_check_finds_a_repeat_compose_would_refuse():
    base = {"services": {"life": {"security_opt": ["no-new-privileges:true"], "networks": ["world"],
                                  "command": ["sh", "-c", "x", "-c"]}}}
    over = {"services": {"life": {"security_opt": ["no-new-privileges:true", "apparmor=hbp-life"],
                                  "networks": {"world": {"aliases": ["life"]}, "life": None},
                                  "command": ["sh", "-c", "y", "-c"]}}}
    both = merged(base, over)
    assert both["services"]["life"]["networks"] == {"world": {"aliases": ["life"]}, "life": None}
    assert list(repeats(both)) == [("services.life.security_opt", ['"no-new-privileges:true"'])]


def test_every_compose_file_is_in_a_combination_hbp_uses():
    used = {name for files in combinations() for name in files}
    assert used == {path.name for path in (ROOT / "deploy").glob("compose*.yaml")}


@pytest.mark.parametrize("files", sorted(combinations()), ids=lambda files: "+".join(
    name[len("compose."):-len(".yaml")] or "base" for name in files))
def test_no_list_holds_an_item_twice_once_the_files_are_merged(files):
    services = merged_files(files).get("services") or {}
    assert services
    assert dict(repeats(services, ("services",))) == {}, f"settings: {combinations()[files]}"
    # What a repeat was dropped for is still there: every service keeps no-new-privileges.
    for name, service in services.items():
        if name in ("life", "gate"):
            assert "no-new-privileges:true" in service["security_opt"], name
