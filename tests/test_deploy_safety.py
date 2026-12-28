"""The deployment's data safety and its ways in, without Docker: a restore over a living life keeps what it
replaces (copied aside, checked, the record's rows lived since sealed, removed by the owner alone), the door
serves the console and the life's page over TLS with a certificate of the owner's, a handover makes sure the
new main machine has the models the life needs before anything stops, the agents' link runs whatever the
host's Python is, and a machine with the world backs it up itself. Stand-ins for Docker and the machines, as
tests/test_hbp.py and tests/test_main_machine.py use."""

from __future__ import annotations

import hashlib
import importlib.machinery
import importlib.util
import json
import os
import stat
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    loader = importlib.machinery.SourceFileLoader(name, str(path))
    spec = importlib.util.spec_from_loader(name, loader)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    loader.exec_module(module)
    return module


hbp = _load("hbp_deploy_safety", REPO / "hbp")


def _run(tmp_path, monkeypatch, *argv):
    """``./hbp ARGV`` with this test's settings folder, every docker command recorded and none run."""
    monkeypatch.setenv("HBP_HOME", str(tmp_path / "hbp"))
    ran = []
    real = hbp.Docker.__init__

    def recording(self, dry=False, verbose=False):
        real(self, dry=True, verbose=False)
        ran.append(self)

    monkeypatch.setattr(hbp.Docker, "__init__", recording)
    code = hbp.main(list(argv))
    return code, [command for docker in ran for command in docker.ran]


class Living(hbp.Docker):
    """A running deployment: every volume is here and holds something (``held``), ``size`` bytes each on a disk
    with ``free`` bytes free; a volume aside answers its label."""

    def __init__(self, size=4096, free=500 << 30):
        super().__init__(dry=False)
        self.dry = False                    # not a dry run, even where a test's ./hbp made every Docker one
        self.size, self.free = size, free
        self.labels = {}

    def run(self, command, check=True, input=None, capture=False, cwd=None):
        self.ran.append(list(command))
        if command[:3] == ["docker", "volume", "create"] and "--label" in command:
            label = command[command.index("--label") + 1]
            if label.startswith("org.hbp.replaced="):
                self.labels[command[-1]] = label.split("=", 1)[1]
        return subprocess.CompletedProcess(command, 0, "", "")

    def output(self, command, check=True):
        self.ran.append(list(command))
        if "du -sb /v" in command[-1]:
            return f"{self.size}\n{self.free}\n"
        if command[:3] == ["docker", "volume", "inspect"] and "--format" in command:
            return self.labels.get(command[-1], "")
        return "checkpoints\n" if "ls -A /v | head -1" in command else ""


def _setup_all(tmp_path, monkeypatch):
    _run(tmp_path, monkeypatch, "setup", "all", "--yes", "--owner-name", "Kari", "--no-build", "--cpu",
         "--owner-uid", "1000:1000")
    backup = tmp_path / "hbp-2026-12-25"
    backup.mkdir()
    for volume in ("life-home", "record"):
        (backup / f"{volume}.tar").write_bytes(b"")
    return backup


# ------------------------------------------------------------------ I7: a restore keeps what it replaces
def test_a_restore_over_a_living_life_copies_it_aside_checked_before_anything_is_replaced(tmp_path, monkeypatch,
                                                                                          capsys):
    backup = _setup_all(tmp_path, monkeypatch)
    docker = Living()
    monkeypatch.setattr(hbp, "Docker", lambda dry=False, verbose=False: docker)
    monkeypatch.setattr(hbp, "missing_images", lambda cfg, d: [])
    assert hbp.main(["restore", str(backup), "--force"]) == 0
    words = [" ".join(c) for c in docker.ran]
    stop = next(i for i, w in enumerate(words) if w.endswith(" stop"))
    copies = [i for i, w in enumerate(words) if "cp -a /from/. /to/ && diff -r --no-dereference /from /to" in w]
    emptied = [i for i, w in enumerate(words) if "find /v -mindepth 1 -delete" in w]
    assert len(copies) == 2 and len(emptied) == 2
    assert stop < copies[0] and copies[-1] < emptied[0], "copied aside, checked, only then replaced"
    kept = hbp.replaced_copies(tmp_path / "hbp")
    assert len(kept) == 1 and kept[0]["kept"] == "volume" and kept[0]["from"] == backup.name
    names = {v["name"] for v in kept[0]["volumes"].values()}
    assert names == {f"hbp_life-home_replaced-{kept[0]['id']}", f"hbp_record_replaced-{kept[0]['id']}"}
    assert all(docker.labels.get(n) == kept[0]["id"] for n in names), "each copy labelled as this restore's"
    seal = next(c for c in docker.ran if "--entrypoint" in c and c[c.index("--entrypoint") + 1] == "python")
    assert f"hbp_record_replaced-{kept[0]['id']}:/a:ro" in seal and "hbp_record:/v:ro" in seal
    out = capsys.readouterr().out
    assert "What it replaced is kept" in out and f"--remove-replaced {kept[0]['id']}" in out
    # Listed where the owner looks: ./hbp moved, and the console's Data (./hbp backup --list --json).
    code, _ = _run(tmp_path, monkeypatch, "moved")
    assert code == 0 and f"Kept by a restore: {kept[0]['id']}" in capsys.readouterr().out
    _run(tmp_path, monkeypatch, "backup", "--list", "--json")
    listed = json.loads(capsys.readouterr().out)
    assert [e["id"] for e in listed["replaced"]] == [kept[0]["id"]]


def test_a_restore_with_no_room_for_the_copy_refuses_before_anything_stops(tmp_path, monkeypatch):
    backup = _setup_all(tmp_path, monkeypatch)
    docker = Living(size=40 << 30, free=10 << 30)
    monkeypatch.setattr(hbp, "Docker", lambda dry=False, verbose=False: docker)
    monkeypatch.setattr(hbp, "missing_images", lambda cfg, d: [])
    with pytest.raises(SystemExit, match="no room for the copy"):
        hbp.main(["restore", str(backup), "--force"])
    assert not any(c[-1:] == ["stop"] for c in docker.ran) and not any("-delete" in " ".join(c) for c in docker.ran)
    # A folder for full backups with room takes the copy instead, as tars the owner's alone.
    folder = tmp_path / "disk"
    cfg = hbp.load(tmp_path / "hbp")
    cfg["backup"]["folder"] = str(folder)
    folder.mkdir()
    hbp.save(cfg, tmp_path / "hbp")
    monkeypatch.setattr(hbp.shutil, "disk_usage", lambda path: SimpleNamespace(free=1 << 50, total=1 << 51, used=0))
    docker.ran.clear()
    assert hbp.main(["restore", str(backup), "--force"]) == 0
    kept = hbp.replaced_copies(tmp_path / "hbp")[-1]
    assert kept["kept"] == "folder" and kept["folder"] == str(folder / f"hbp-replaced-{kept['id']}")
    tars = [" ".join(c) for c in docker.ran if "tar -C /from --numeric-owner --xattrs -cpf" in " ".join(c)]
    assert len(tars) == 2 and all("tar -C /from --numeric-owner -df" in t and "chmod 0400" in t for t in tars)
    assert not hbp.FULL_BACKUP.match(Path(kept["folder"]).name), "never taken for a full backup to restore"


def test_the_copy_aside_and_its_check_do_what_they_say(tmp_path):
    source, copy = tmp_path / "from", tmp_path / "to"
    (source / "checkpoints").mkdir(parents=True)
    (source / "checkpoints" / "life.pt").write_bytes(b"the brain")
    (source / "link").symlink_to("checkpoints/life.pt")
    copy.mkdir()
    script = "cp -a /from/. /to/ && diff -r --no-dereference /from /to >/dev/null"
    here = script.replace("/from", str(source)).replace("/to", str(copy))
    assert subprocess.run(["sh", "-c", here]).returncode == 0
    assert (copy / "checkpoints" / "life.pt").read_bytes() == b"the brain" and os.readlink(copy / "link")
    # A copy that is not whole is caught by the same check.
    (copy / "checkpoints" / "life.pt").write_bytes(b"something else")
    check = "diff -r --no-dereference /from /to >/dev/null".replace("/from", str(source)).replace("/to", str(copy))
    assert subprocess.run(["sh", "-c", check]).returncode != 0


def _record(root: Path, rows) -> None:
    """A record's day files: each row ``(day, seq)``, its hash made up."""
    (root / "days").mkdir(parents=True, exist_ok=True)
    for day, seq in rows:
        with open(root / "days" / f"{day}.jsonl", "a") as handle:
            handle.write(json.dumps({"seq": seq, "hash": f"h{seq}", "kind": "row"}) + "\n")


@pytest.mark.parametrize("as_tar", [False, True])
def test_the_rows_lived_since_the_backup_are_sealed_exactly_as_written(tmp_path, as_tar):
    restored, aside, out = tmp_path / "v", tmp_path / "a", tmp_path / "out"
    _record(restored, [("2026-12-24", 1), ("2026-12-25", 2), ("2026-12-25", 3)])
    _record(aside, [("2026-12-24", 1), ("2026-12-25", 2), ("2026-12-25", 3), ("2026-12-25", 4), ("2026-12-26", 5)])
    out.mkdir()
    where = str(aside)
    if as_tar:
        where = str(tmp_path / "record.tar")
        with tarfile.open(where, "w") as tar:
            tar.add(str(aside), arcname=".")
    script = hbp.ROWS_SINCE.replace("'/v'", repr(str(restored))).replace("'/out/record-since.jsonl'",
                                                                         repr(str(out / "record-since.jsonl")))
    done = subprocess.run([sys.executable, "-I", "-c", script, where, str(os.getuid()), str(os.getgid())],
                          capture_output=True, text=True)
    said = json.loads(done.stdout.strip().splitlines()[-1])
    sealed = out / "record-since.jsonl"
    assert said["after"] == 3 and said["rows"] == 2 and (said["first"], said["last"], said["hash"]) == (4, 5, "h5")
    assert [json.loads(line)["seq"] for line in sealed.read_text().splitlines()] == [4, 5]
    assert said["sha256"] == hashlib.sha256(sealed.read_bytes()).hexdigest()
    assert stat.S_IMODE(sealed.stat().st_mode) == 0o400


def test_only_the_owner_removes_a_copy_a_restore_kept(tmp_path, monkeypatch, capsys):
    backup = _setup_all(tmp_path, monkeypatch)
    docker = Living()
    monkeypatch.setattr(hbp, "Docker", lambda dry=False, verbose=False: docker)
    monkeypatch.setattr(hbp, "missing_images", lambda cfg, d: [])
    hbp.main(["restore", str(backup), "--force"])
    kept = hbp.replaced_copies(tmp_path / "hbp")[0]
    (tmp_path / "hbp" / hbp.REPLACED_FOLDER / kept["id"]).mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(hbp, "tty", lambda: False)
    assert hbp.main(["moved", "--remove-replaced", kept["id"]]) == 1, "not without the owner's word"
    assert hbp.replaced_copies(tmp_path / "hbp")
    # A volume of that name that is not this restore's copy is never removed.
    name = next(iter(kept["volumes"].values()))["name"]
    docker.labels[name] = "another"
    with pytest.raises(SystemExit, match="not this restore's copy"):
        hbp.main(["moved", "--remove-replaced", kept["id"], "--yes"])
    docker.labels[name] = kept["id"]
    docker.ran.clear()
    assert hbp.main(["moved", "--remove-replaced", kept["id"], "--yes"]) == 0
    removed = [c[-1] for c in docker.ran if c[:3] == ["docker", "volume", "rm"]]
    assert sorted(removed) == sorted(v["name"] for v in kept["volumes"].values())
    assert not hbp.replaced_copies(tmp_path / "hbp") and not (tmp_path / "hbp" / hbp.REPLACED_FOLDER / kept["id"]).exists()
