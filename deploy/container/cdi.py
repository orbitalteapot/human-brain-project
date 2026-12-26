#!/usr/bin/env python3
"""The life's GPU through the Container Device Interface (CDI), with nothing under /proc.

Why: NVIDIA's legacy container hook (libnvidia-container, Docker's `nvidia` runtime and its
device reservations) mounts a tmpfs at /proc/driver/nvidia in every container it gives the
GPU. The kernel lets a user namespace mount a fresh /proc only where nothing is mounted over
the container's own, so in the life's container the self-change gate's sandbox
(brain/guard/containment.py) could not make its box. With CDI, Docker itself puts in the
container exactly what a spec lists: device nodes, the driver's libraries, hooks. NVIDIA's
spec (`nvidia-ctk cdi generate`) is read here, and the life gets a copy of its own:

* the same device nodes, libraries, environment and hooks,
* without any mount whose container path is /proc or under it,
* without a hook that mounts under /proc: NVIDIA's `disable-device-node-modification` (it
  binds a changed /proc/driver/nvidia/params over the driver's, so the driver in a container
  does not try to make device nodes: the life has no capability to make one anyway), or any
  hook whose arguments name a path under /proc,
* under a vendor and class of its own (`hbp.local/gpu`), so it never collides with NVIDIA's
  own spec (`nvidia.com/gpu`) in the same folder; the life asks for `hbp.local/gpu=all`.

    cdi.py write [--out /etc/cdi/hbp-life.json] [--nvidia /etc/cdi/nvidia.yaml]   # as root
    cdi.py filter SPEC.json OUT.json          # a spec (JSON) without its /proc mounts
    cdi.py check [/etc/cdi/hbp-life.json]     # every host file it names is still there

`write` is what ./hbp setup spark runs (as root, through sudo), and what hbp-cdi.service runs
at every boot before Docker (a driver update changes the libraries' names: a spec naming the
old ones would keep the life's container from starting). Standard library only; Python 3.9+.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import posixpath
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

#: The life's own vendor and class, and the device it asks for (deploy/compose.life-cdi.yaml).
KIND = "hbp.local/gpu"
DEVICE = KIND + "=all"
SPEC_NAME = "hbp-life.json"
NVIDIA_NAME = "nvidia.yaml"
#: NVIDIA's hooks known to mount under /proc (nvidia-cdi-hook's subcommands).
PROC_HOOKS = frozenset({"disable-device-node-modification"})


def under_proc(path: Any) -> bool:
    """A container path that is /proc or below it (normalised: /proc/../proc/x counts)."""
    if not isinstance(path, str) or not path:
        return False
    normal = posixpath.normpath("/" + path.lstrip("/"))
    return normal == "/proc" or normal.startswith("/proc/")


def hook_reason(hook: Dict[str, Any]) -> str:
    """Why a hook is left out of the life's spec ("" when it is kept)."""
    args = [str(a) for a in (hook.get("args") or [])]
    for word in args[1:3]:
        if word in PROC_HOOKS:
            return f"hook {word} (it mounts under /proc)"
    for word in args:
        for part in word.replace("::", "=").replace(":", "=").split("="):
            if under_proc(part) and part.startswith("/"):
                return f"hook {' '.join(args[1:3]) or hook.get('path')} (it names {part})"
    return ""


def _filter_edits(edits: Dict[str, Any], where: str, removed: List[str]) -> None:
    """Takes out of one ``containerEdits``, in place, every mount and device node whose
    container path is /proc or under it and every hook ``hook_reason`` refuses; each is named in
    ``removed``, after ``where`` (the device it was in)."""
    mounts = edits.get("mounts")
    if isinstance(mounts, list):
        kept = []
        for mount in mounts:
            if isinstance(mount, dict) and under_proc(mount.get("containerPath")):
                removed.append(f"{where}mount {mount.get('containerPath')} ({mount.get('type') or 'bind'} of "
                               f"{mount.get('hostPath')})")
            else:
                kept.append(mount)
        edits["mounts"] = kept
    hooks = edits.get("hooks")
    if isinstance(hooks, list):
        kept = []
        for hook in hooks:
            reason = hook_reason(hook) if isinstance(hook, dict) else ""
            if reason:
                removed.append(where + reason)
            else:
                kept.append(hook)
        edits["hooks"] = kept
    nodes = edits.get("deviceNodes")
    if isinstance(nodes, list):
        kept = []
        for node in nodes:
            if isinstance(node, dict) and under_proc(node.get("path")):
                removed.append(f"{where}device node {node.get('path')}")
            else:
                kept.append(node)
        edits["deviceNodes"] = kept


def life_spec(spec: Dict[str, Any], kind: str = KIND) -> Tuple[Dict[str, Any], List[str]]:
    """The life's copy of NVIDIA's spec: its own kind, nothing under /proc. Returns the copy
    and what was left out. ``ValueError`` for a spec that is not one, or has no ``all``."""
    if not isinstance(spec, dict) or not isinstance(spec.get("devices"), list) or not spec.get("cdiVersion"):
        raise ValueError("not a CDI spec (no cdiVersion or devices)")
    names = [d.get("name") for d in spec["devices"] if isinstance(d, dict)]
    if "all" not in names:
        raise ValueError(f"the spec has no device named all (it has {', '.join(map(str, names)) or 'none'})")
    out = copy.deepcopy(spec)
    out["kind"] = kind
    removed: List[str] = []
    if isinstance(out.get("containerEdits"), dict):
        _filter_edits(out["containerEdits"], "", removed)
    for device in out["devices"]:
        if isinstance(device, dict) and isinstance(device.get("containerEdits"), dict):
            _filter_edits(device["containerEdits"], f"device {device.get('name')}: ", removed)
    return out, removed


def host_files(spec: Dict[str, Any]) -> List[str]:
    """Every host path the spec names (device nodes, mount sources, hook programs)."""
    found: List[str] = []
    edits = [spec.get("containerEdits") or {}] + [(d or {}).get("containerEdits") or {} for d in spec.get("devices") or []]
    for edit in edits:
        for node in edit.get("deviceNodes") or []:
            found.append(node.get("hostPath") or node.get("path"))
        for mount in edit.get("mounts") or []:
            if (mount.get("type") or "bind") == "bind" or "bind" in (mount.get("options") or []):
                found.append(mount.get("hostPath"))
        for hook in edit.get("hooks") or []:
            found.append(hook.get("path"))
    return [p for p in dict.fromkeys(found) if isinstance(p, str) and p]


def missing(spec: Dict[str, Any], root: str = "/") -> List[str]:
    """The host files a spec names that are not there (a driver updated since it was written)."""
    return [p for p in host_files(spec) if not os.path.lexists(os.path.join(root, p.lstrip("/")))]


def nvidia_spec(ctk: str = "nvidia-ctk", extra: Sequence[str] = ()) -> Dict[str, Any]:
    """NVIDIA's spec for this machine, as JSON (``nvidia-ctk cdi generate --format=json``)."""
    with tempfile.TemporaryDirectory(prefix="hbp-cdi-") as scratch:
        out = Path(scratch) / "nvidia.json"
        done = subprocess.run([ctk, "cdi", "generate", "--format=json", f"--output={out}", *extra],
                              capture_output=True, text=True, timeout=300)
        if done.returncode != 0 or not out.exists():
            said = (done.stderr or done.stdout).strip().splitlines()
            raise RuntimeError(f"{ctk} cdi generate failed: {said[-1] if said else done.returncode}")
        return json.loads(out.read_text())


def write_atomically(path: Path, text: str, mode: int = 0o644) -> None:
    """Writes ``text`` to ``path`` whole: a new file with ``mode`` (never written through a
    link), renamed over the old."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.new")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0), mode)
    with os.fdopen(fd, "w") as handle:
        handle.write(text)
    os.chmod(tmp, mode)
    os.replace(tmp, path)


def write(out: Path, nvidia: Optional[Path], ctk: str = "nvidia-ctk") -> Dict[str, Any]:
    """NVIDIA's own spec (``nvidia`` as NVIDIA documents it, where asked) and the life's copy
    at ``out``. An old copy is kept when this fails (better a spec that may still be right
    than none)."""
    said: Dict[str, Any] = {"out": str(out), "kind": KIND}
    if nvidia is not None:
        others = [p.name for p in nvidia.parent.glob("nvidia.*") if p.name != nvidia.name] \
            if nvidia.parent.is_dir() else []
        if others:
            said["nvidia"] = f"left as it is: {', '.join(others)} in {nvidia.parent} already define nvidia.com/gpu"
        else:
            nvidia.parent.mkdir(parents=True, exist_ok=True)
            done = subprocess.run([ctk, "cdi", "generate", f"--output={nvidia}"], capture_output=True, text=True,
                                  timeout=300)
            if done.returncode != 0:
                lines = (done.stderr or done.stdout).strip().splitlines()
                raise RuntimeError(f"{ctk} cdi generate failed: {lines[-1] if lines else done.returncode}")
            said["nvidia"] = str(nvidia)
    spec, removed = life_spec(nvidia_spec(ctk))
    write_atomically(out, json.dumps(spec, indent=1, sort_keys=True) + "\n")
    said.update(removed=removed, device=DEVICE)
    return said


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``cdi.py write | filter | check``. What it did, or the error, goes to standard output as one
    line of JSON, the last (./hbp reads it). Returns 1 on an error or, for check, when a file the
    spec names is gone; else 0."""
    parser = argparse.ArgumentParser(prog="cdi.py", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="action", required=True)
    w = sub.add_parser("write", help="NVIDIA's spec and the life's copy (as root)")
    w.add_argument("--out", default=f"/etc/cdi/{SPEC_NAME}")
    w.add_argument("--nvidia", default=f"/etc/cdi/{NVIDIA_NAME}", help="NVIDIA's own spec ('' for none)")
    w.add_argument("--ctk", default=shutil.which("nvidia-ctk") or "nvidia-ctk")
    f = sub.add_parser("filter", help="a spec (JSON) without its /proc mounts")
    f.add_argument("spec")
    f.add_argument("out")
    c = sub.add_parser("check", help="every host file the life's spec names is still there")
    c.add_argument("spec", nargs="?", default=f"/etc/cdi/{SPEC_NAME}")
    args = parser.parse_args(argv)
    try:
        if args.action == "write":
            said = write(Path(args.out), Path(args.nvidia) if args.nvidia else None, args.ctk)
        elif args.action == "filter":
            spec, removed = life_spec(json.loads(Path(args.spec).read_text()))
            write_atomically(Path(args.out), json.dumps(spec, indent=1, sort_keys=True) + "\n")
            said = {"out": args.out, "removed": removed}
        else:
            gone = missing(json.loads(Path(args.spec).read_text()))
            said = {"spec": args.spec, "missing": gone}
            print(json.dumps(said))
            return 1 if gone else 0
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(json.dumps({"error": str(error)}))
        return 1
    print(json.dumps(said))
    return 0


if __name__ == "__main__":
    sys.exit(main())
