"""What a device has, measured on the device with the standard library alone.

``probe(workdir)`` returns a JSON-ready dict: CPU cores, RAM, GPUs (through torch, only
if torch is importable — a phone has none and needs none), whether ffmpeg is on PATH,
whether the ``tokenizers`` package is importable (``vocab_count`` needs it), whether a
language model could be hosted (torch and the brain package importable: ``hosting``),
free disk in the work folder, platform, architecture, Python version, and battery state.

Battery: Linux and Android expose ``/sys/class/power_supply/*/{type,status,capacity}``;
recent Android versions hide that from apps, and there Termux's
``termux-battery-status`` (from the Termux:API add-on) answers instead. A device with
neither reports ``"charging": None`` — unknown — and a worker whose owner asked for
charging-only work treats unknown as not charging. A machine whose power-supply folder
is readable and lists no battery is on mains by construction, and reports
``"present": False``.

Link bandwidth is not here: it is measured by the coordinator, which sees the bytes
arrive.
"""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional

POWER_SUPPLY = Path("/sys/class/power_supply")


def is_android() -> bool:
    """Whether this is an Android device (Termux included), where sysfs battery state is
    often hidden and charging-only work is the default."""
    return ("ANDROID_ROOT" in os.environ or "ANDROID_DATA" in os.environ
            or "com.termux" in os.environ.get("PREFIX", "")
            or hasattr(sys, "getandroidapilevel"))


def cpu_cores() -> int:
    """The cores this process may run on (its CPU affinity where the platform says),
    else every core the machine has; at least 1."""
    try:
        return len(os.sched_getaffinity(0)) or (os.cpu_count() or 1)
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def memory_bytes() -> Dict[str, Optional[int]]:
    """Total and available RAM in bytes from ``/proc/meminfo``; total falls back to
    ``sysconf`` where there is no ``/proc``, and either is None when unknown."""
    total = available = None
    try:
        with open("/proc/meminfo", encoding="ascii") as handle:
            for line in handle:
                name, _, rest = line.partition(":")
                if name in ("MemTotal", "MemAvailable"):
                    value = int(rest.split()[0]) * 1024
                    if name == "MemTotal":
                        total = value
                    else:
                        available = value
    except (OSError, ValueError):
        pass
    if total is None:
        try:
            total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except (AttributeError, ValueError, OSError):
            total = None
    return {"total": total, "available": available}


def gpus(enabled: bool = True) -> List[dict]:
    """GPUs torch can see, if torch is installed. Never installs or requires it."""
    if not enabled or importlib.util.find_spec("torch") is None:
        return []
    try:
        import torch
    except Exception:
        return []
    found = []
    try:
        if torch.cuda.is_available():
            for index in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(index)
                found.append({
                    "index": index,
                    "kind": "cuda",
                    "name": props.name,
                    "memory": int(props.total_memory),
                    "compute_capability": f"{props.major}.{props.minor}",
                })
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            found.append({"index": 0, "kind": "mps", "name": "Apple MPS", "memory": None,
                          "compute_capability": None})
    except Exception:
        pass
    return found


def _sysfs_battery(root: Path) -> Optional[dict]:
    """Battery and mains state from sysfs, or None if the folder cannot be read."""
    try:
        supplies = sorted(root.iterdir())
    except OSError:
        return None
    batteries, mains_online = [], None
    for supply in supplies:
        try:
            kind = (supply / "type").read_text().strip()
        except OSError:
            continue
        if kind == "Battery":
            entry = {}
            for name in ("status", "capacity"):
                try:
                    entry[name] = (supply / name).read_text().strip()
                except OSError:
                    pass
            batteries.append(entry)
        elif kind in ("Mains", "USB", "USB_PD", "USB_C", "Wireless"):
            try:
                online = (supply / "online").read_text().strip() == "1"
            except OSError:
                continue
            mains_online = bool(mains_online) or online
    if not batteries:
        if mains_online is None and not supplies:
            return {"present": False, "charging": None, "percent": None,
                    "source": "sysfs"}
        return {"present": False, "charging": True if mains_online else None,
                "percent": None, "source": "sysfs"}
    battery = batteries[0]
    status = battery.get("status", "").lower()
    if status in ("charging", "full"):
        charging: Optional[bool] = True
    elif status in ("discharging", "not charging"):
        charging = bool(mains_online) if status == "not charging" else False
    else:
        charging = mains_online
    try:
        percent = int(battery.get("capacity", ""))
    except ValueError:
        percent = None
    return {"present": True, "charging": charging, "percent": percent,
            "status": battery.get("status"), "source": "sysfs"}


def _termux_battery(command: str = "termux-battery-status",
                    timeout: float = 10.0) -> Optional[dict]:
    """Battery state from Termux:API's ``termux-battery-status``, or None when the
    command is missing, fails, times out or prints something that is not a JSON object.
    Plugged in counts as charging unless the battery says it is discharging."""
    executable = shutil.which(command)
    if executable is None:
        return None
    try:
        done = subprocess.run([executable], capture_output=True, timeout=timeout,
                              stdin=subprocess.DEVNULL)
        data = json.loads(done.stdout.decode("utf-8", errors="replace") or "{}")
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    status = str(data.get("status", "")).upper()
    plugged = str(data.get("plugged", "")).upper()
    charging = status in ("CHARGING", "FULL") or (plugged not in ("", "UNPLUGGED")
                                                  and status != "DISCHARGING")
    percent = data.get("percentage")
    return {"present": True, "charging": charging,
            "percent": percent if isinstance(percent, int) else None,
            "status": status.lower() or None, "source": "termux"}


def battery(root: Path = POWER_SUPPLY, termux: str = "termux-battery-status") -> dict:
    """The device's battery state: ``present``, ``charging`` and ``percent`` (each None
    when unknown), and ``source``, which says where it was read. sysfs is asked first
    and Termux second; see the module docstring for what each answer means."""
    found = _sysfs_battery(root)
    android = is_android()
    # On Android a readable but empty sysfs folder is SELinux hiding it, not a desktop.
    if found is not None and (found["present"] or not android):
        return found
    found = _termux_battery(termux)
    if found is not None:
        return found
    return {"present": None, "charging": None, "percent": None, "source": None}


def can_host_models() -> bool:
    """torch and the brain's model code are both importable — looked up, not imported.
    A phone running this folder on its own has neither."""
    try:
        return (importlib.util.find_spec("torch") is not None
                and importlib.util.find_spec("brain") is not None)
    except (ImportError, ValueError):
        return False


def probe(workdir: Optional[Path] = None, *, gpu: bool = True,
          power: Optional[Callable[[], dict]] = None) -> dict:
    """Everything this device has, as the JSON-ready dict described in the module
    docstring. ``workdir`` is the folder whose free disk is reported; ``gpu=False``
    skips looking for GPUs, and ``power`` replaces ``battery`` (tests use it)."""
    workdir = Path(workdir) if workdir is not None else Path.cwd()
    try:
        disk_free = shutil.disk_usage(workdir).free
    except OSError:
        disk_free = None
    return {
        "cpu_cores": cpu_cores(),
        "memory": memory_bytes(),
        "gpus": gpus(gpu),
        "ffmpeg": shutil.which("ffmpeg") is not None,
        "tokenizers": importlib.util.find_spec("tokenizers") is not None,
        "hosting": can_host_models(),
        "disk_free": disk_free,
        "platform": sys.platform,
        "system": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "android": is_android(),
        "battery": (power or battery)(),
    }
