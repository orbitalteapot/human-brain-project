"""The libraries' caches go where the account running them may write: never a new folder in a
home it does not own (the life's home is root's: docs/self-change.md, "The gate's own process").

``deploy/caches.env`` is the one list. ``./hbp`` writes it, its folder filled in, as the env file of
each container that loads torch or CUDA (the life's, the GPU hosts', the speech recogniser's), so
every process there has it, what ``./hbp as-life`` and ``./hbp check`` run in it included;
``deploy/accounts.sh`` writes it as ``/etc/hbp/caches.env``, which the life's units read. Shown here:

* the list names every cache the life's libraries would otherwise keep outside it (``~/.nv``,
  ``~/.triton``, ``/tmp/torchinductor_USER``, ``~/.local/share`` and ``state``, ...), and with it
  torch's, the hub's, transformers' and Triton's own defaults fall inside the one folder;
* the life's container names, for each, a folder in its own ``.cache``, which provisioning makes
  its own; its units read the same list;
* the GPU hosts and core shards keep theirs in their home's volume, the speech recogniser in a
  volume of its own (its home is the image's, read-only);
* the folders are made at start, and one that cannot be is said; ``system_check`` says whether the
  life can make them.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml", reason="PyYAML reads the compose files (pip install pyyaml)")

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "deploy"


def _load(name: str, path: Path):
    loader = importlib.machinery.SourceFileLoader(name, str(path))
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, loader))
    sys.modules[name] = module
    loader.exec_module(module)
    return module


hbp = _load("hbp_caches", ROOT / "hbp")
provision = _load("hbp_caches_provision", DEPLOY / "container" / "provision.py")

#: Every cache a library the life loads keeps outside ~/.cache by default, and the XDG folders.
REQUIRED = {"XDG_CACHE_HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "CUDA_CACHE_PATH",
            "TRITON_HOME", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "PYTORCH_KERNEL_CACHE_PATH",
            "TORCH_EXTENSIONS_DIR", "MPLCONFIGDIR", "NUMBA_CACHE_DIR", "HF_MODULES_CACHE"}
COMPOSE = yaml.safe_load((DEPLOY / "compose.yaml").read_text(encoding="utf-8"))["services"]
ENTRY = (DEPLOY / "container" / "entry.sh").read_text(encoding="utf-8")


def _entry_block(role: str) -> str:
    match = re.search(rf"^{re.escape(role)}\)\n(.*?)^    ;;", ENTRY, re.M | re.S)
    assert match, role
    return match.group(1)


def _env_file(path: Path) -> dict:
    return dict(line.split("=", 1) for line in path.read_text().splitlines() if line and not line.startswith("#"))


def test_the_list_names_every_cache_outside_its_folder():
    caches = hbp.cache_env("/c")
    assert set(caches) >= REQUIRED, REQUIRED - set(caches)
    assert all(value == "/c" or value.startswith("/c/") for value in caches.values()), caches
    assert len(set(caches.values()) - {"/c/torch", "/c/triton"}) >= len(caches) - 2   # each its own folder


def test_with_the_list_the_libraries_own_defaults_fall_inside_it(tmp_path):
    """Read from the libraries themselves, with a home nothing may be made in: torch's hub and
    its XDG helpers, the hub's and transformers' folders, Triton's cache."""
    home, cache = tmp_path / "home", tmp_path / "cache"
    home.mkdir()
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(home), "OMP_NUM_THREADS": "1",
           **hbp.cache_env(str(cache))}
    probe = (
        "import json\nimport torch.hub, torch._appdirs as a\nimport huggingface_hub.constants as h\n"
        "out = {'torch hub': torch.hub.get_dir(), 'torch cache': a.user_cache_dir('x'),\n"
        "       'torch data': a.user_data_dir('x'), 'torch state': a.user_state_dir('x'),\n"
        "       'torch config': a.user_config_dir('x'), 'hub': h.HF_HOME, 'hub assets': h.HF_ASSETS_CACHE}\n"
        "try:\n    from transformers.utils import hub as t; out['remote code'] = t.HF_MODULES_CACHE\n"
        "except ImportError:\n    pass\n"
        "try:\n    import triton.knobs as k; out['triton'] = k.cache.dir\nexcept ImportError:\n    pass\n"
        "print(json.dumps(out))\n")
    done = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    found = json.loads(done.stdout.strip().splitlines()[-1])
    outside = {name: path for name, path in found.items() if not path.startswith(str(cache) + "/")}
    assert not outside, outside
    assert not list(home.iterdir())                                     # nothing made in the home


def test_the_lifes_container_names_a_folder_of_its_own_for_each(tmp_path):
    home = tmp_path / "hbp"
    cfg = hbp.defaults()
    cfg["roles"] = ["spark"]
    cfg["nets"] = hbp.choose_nets([])
    hbp.render(cfg, home)
    given = _env_file(home / "caches-life.env")
    root = hbp.CACHE_ROOTS["life"]
    assert set(given) >= REQUIRED
    assert all(value == root or value.startswith(root + "/") for value in given.values()), given
    # Its .cache is its own: provisioning makes it the life's (its home being root's).
    assert Path(root) == provision.LIFE_HOME / ".cache" and ".cache" in provision.HOME_OWN
    life = COMPOSE["life"]
    assert life["environment"]["HOME"] == str(provision.LIFE_HOME)
    assert "${HBP_CONFIG}/caches-life.env" in life["env_file"]       # every process of the container has it
    assert "    caches\n" in _entry_block("life")                     # the folders made at its start
    # Its units, without containers: the same list, its folder filled in by accounts.sh.
    for name in ("hbp-life", "hbp-night", "hbp-battery", "hbp-coordinator"):
        unit = (DEPLOY / "systemd" / "system" / f"{name}.service").read_text()
        assert "EnvironmentFile=/etc/hbp/caches.env" in unit.splitlines(), name
    accounts = (DEPLOY / "accounts.sh").read_text()
    assert 'sed "s#@CACHE@#$LIFE_HOME/.cache#g" "$HERE/caches.env"' in accounts
    written = subprocess.run(["sed", "s#@CACHE@#/srv/hbp/life/.cache#g", str(DEPLOY / "caches.env")],
                             capture_output=True, text=True, check=True).stdout
    unit_env = dict(line.split("=", 1) for line in written.splitlines() if line and not line.startswith("#"))
    assert unit_env == hbp.cache_env(root)


def test_the_gpu_hosts_keep_theirs_where_they_may_write():
    """The feature and teacher hosts (and a core shard) in their home's volume; the speech
    recogniser, whose home is the image's and read-only, in a volume of its own. The same on the
    Pascal helpers' image, which runs them as the same account."""
    for name in ("features", "teacher"):
        service = COMPOSE[name]
        assert service["env_file"] == ["${HBP_CONFIG}/caches-host.env"], name
        assert "host-home:/srv/hbp/host" in service["volumes"] and service["environment"]["HOME"] == "/srv/hbp/host"
        assert "    caches\n" in _entry_block(name)
    assert hbp.CACHE_ROOTS["host"] == "/srv/hbp/host/.cache"
    shard = yaml.safe_load((DEPLOY / "compose.core-shard.yaml").read_text())["services"]["core-shard"]
    assert shard["env_file"] == ["${HBP_CONFIG}/caches-host.env"] and "host-home:/srv/hbp/host" in shard["volumes"]
    assert "    caches\n" in _entry_block("core-shard")
    asr = COMPOSE["asr"]
    assert asr["env_file"] == ["${HBP_CONFIG}/caches-asr.env"] and hbp.CACHE_ROOTS["asr"] == "/srv/hbp/asr-cache"
    assert "asr-cache:/srv/hbp/asr-cache" in asr["volumes"] and "host-home:/srv/hbp/host" not in asr["volumes"]
    assert "    caches\n" in _entry_block("asr")
    # The volume's owner comes from the image's mount point (Docker copies it into a new volume).
    assert "/srv/hbp/asr-cache:10011:10011:0700" in (DEPLOY / "container" / "Dockerfile").read_text()


def test_the_folders_are_made_at_start_and_one_that_cannot_be_is_said(tmp_path):
    cache = tmp_path / "cache"
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "CODE": str(ROOT), **hbp.cache_env(str(cache))}
    done = subprocess.run(["sh", "-c", '. "$CODE/deploy/container/caches.sh"; caches'], env=env,
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0 and not done.stderr, done.stderr
    assert all(Path(folder).is_dir() for folder in hbp.cache_env(str(cache)).values())
    (tmp_path / "a-file").write_text("not a folder")
    env["CUDA_CACHE_PATH"] = str(tmp_path / "a-file" / "nv")           # under a file: even root cannot make it
    done = subprocess.run(["sh", "-c", '. "$CODE/deploy/container/caches.sh"; caches'], env=env,
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0 and "[caches] cannot make" in done.stderr and "CUDA_CACHE_PATH" in done.stderr


def test_system_check_says_whether_the_life_can_keep_its_caches(tmp_path, monkeypatch):
    import system_check

    def row(**options):
        checklist = system_check.Checklist()
        system_check.check_caches(checklist, unit_dir=tmp_path / "no-units", **options)
        return checklist.checks[-1].state, checklist.checks[-1].detail

    # In its container, as the life (./hbp check runs it there).
    monkeypatch.setattr(system_check, "in_containers", lambda: True)
    monkeypatch.setattr(system_check.os, "getuid", lambda: 10001)
    good = hbp.cache_env(str(tmp_path / "cache"))
    assert row(environ=good)[0] == system_check.OK
    state, detail = row(environ={k: v for k, v in good.items() if k != "CUDA_CACHE_PATH"})
    assert state == system_check.FAIL and "CUDA_CACHE_PATH is not set" in detail
    (tmp_path / "a-file").write_text("x")
    state, detail = row(environ={**good, "TRITON_CACHE_DIR": str(tmp_path / "a-file" / "triton")})
    assert state == system_check.FAIL and "TRITON_CACHE_DIR" in detail and "cannot be made" in detail
    monkeypatch.setattr(system_check.os, "getuid", lambda: 4242)       # anyone else in the containers
    assert row(environ=good)[0] == system_check.SKIP
    # The accounts' way: the units' copy names each in the life's own .cache.
    monkeypatch.setattr(system_check, "in_containers", lambda: False)
    units = tmp_path / "units"
    units.mkdir()
    (units / "hbp-life.service").write_text("[Service]\nUser=hbp-life\n")
    life_cache = tmp_path / "life" / ".cache"
    life_cache.mkdir(parents=True)
    unit_env = tmp_path / "caches.env"
    unit_env.write_text("".join(f"{k}={v}\n" for k, v in hbp.cache_env(str(life_cache)).items()))
    owner = (os.stat(life_cache).st_uid, {os.getgid()})

    def accounts_row(lookup):
        checklist = system_check.Checklist()
        system_check.check_caches(checklist, environ={}, unit_env=unit_env, unit_dir=units, life_cache=life_cache,
                                  lookup=lambda name: lookup)
        return checklist.checks[-1].state, checklist.checks[-1].detail

    assert accounts_row(owner)[0] == system_check.OK
    assert accounts_row((owner[0] + 1, set()))[0] == system_check.FAIL              # its .cache not the life's
    unit_env.write_text("".join(f"{k}={v}\n" for k, v in hbp.cache_env("/elsewhere").items()))
    state, detail = accounts_row(owner)
    assert state == system_check.FAIL and "does not put" in detail
