"""Fixes found while explaining scripts/ and world/realistic/: each test fails without its fix.

* a scanned wall turned round keeps its gaps whole (``import_home.Wall.order``): the door's
  scanned element and the rooms on its two sides, swapped, so ``_house`` can read them;
* ``get_godot.find_binary`` finds the macOS release's binary inside ``Godot.app``;
* ``scripts/measure_improvement.py`` leaves no temporary folder behind, even when it fails.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_a_wall_turned_round_keeps_its_doors_scanned_element_and_swaps_its_rooms():
    from world.realistic.import_home import Wall

    scanned = SimpleNamespace(open=True)
    wall = Wall((5.0, 0.0), (0.0, 0.0))                    # east to west: the wrong way round
    wall.gaps = [[1.0, 2.0, "door", "kitchen_door", scanned, ("kitchen", "hall")],
                 [3.5, 4.5, "window", "", scanned]]        # placed, not yet styled
    wall.order()
    assert (wall.a, wall.b) == ((0.0, 0.0), (5.0, 0.0))
    door, window = wall.gaps
    assert door == [3.0, 4.0, "door", "kitchen_door", scanned, ("hall", "kitchen")]
    assert window == [0.5, 1.5, "window", "", scanned]
    # The hall lies north of the wall: on its right going west, on its left going east.
    left, right = door[5]
    assert left == "hall" and right == "kitchen"


def test_a_wall_in_order_is_left_as_it_is():
    from world.realistic.import_home import Wall

    wall = Wall((0.0, 0.0), (0.0, 4.0))                    # south to north: in order
    gap = [1.0, 2.0, "arch", "hall_opening", None, ("hall", "")]
    wall.gaps = [list(gap)]
    wall.order()
    assert wall.gaps == [gap]


def _get_godot():
    sys.path.insert(0, str(ROOT / "world" / "realistic"))
    try:
        import get_godot
    finally:
        sys.path.remove(str(ROOT / "world" / "realistic"))
    return get_godot


def test_find_binary_finds_the_macos_binary_inside_godot_app(tmp_path):
    binary = tmp_path / "Godot.app" / "Contents" / "MacOS" / "Godot"
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"\xcf\xfa\xed\xfe")                 # a Mach-O magic number, nothing more
    (tmp_path / "Godot.app" / "Contents" / "Info.plist").write_text("<plist/>")
    assert _get_godot().find_binary(tmp_path) == binary


def test_find_binary_still_finds_the_linux_and_windows_binaries(tmp_path):
    get_godot = _get_godot()
    linux = tmp_path / "linux" / "Godot_v4.4.1-stable_linux.x86_64"
    linux.parent.mkdir()
    linux.write_bytes(b"\x7fELF")
    assert get_godot.find_binary(tmp_path / "linux") == linux
    windows = tmp_path / "windows" / "Godot_v4.4.1-stable_win64.exe"
    windows.parent.mkdir()
    windows.write_bytes(b"MZ")
    (tmp_path / "windows" / "Godot_v4.4.1-stable_win64_console.exe").write_bytes(b"MZ")
    assert get_godot.find_binary(tmp_path / "windows") == windows
    assert get_godot.find_binary(tmp_path / "empty") is None


def test_measure_improvement_removes_its_temporary_folder_when_it_fails(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import measure_improvement
    finally:
        sys.path.remove(str(ROOT / "scripts"))

    def broken(cfg, seed):
        made = list(tmp_path.glob("measure-improvement-*"))
        assert made and (made[0] / "text" / "learned" / "journal.txt").exists()   # it got this far
        raise RuntimeError("a brain that would not build")

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(measure_improvement, "trainer", broken)
    monkeypatch.setattr(sys, "argv", ["measure_improvement.py", "--nights", "0"])
    with pytest.raises(RuntimeError, match="would not build"):
        measure_improvement.main()
    assert not list(tmp_path.glob("measure-improvement-*"))
