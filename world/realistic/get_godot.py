"""Download the Godot engine for the world PC (official release, checked against its
published SHA-512), into world/realistic/bin/.

    python world/realistic/get_godot.py                    # latest stable, this OS
    python world/realistic/get_godot.py --version 4.4.1    # a given version (no API call; checksum required)
    python world/realistic/get_godot.py --platform windows # for another machine
    python world/realistic/get_godot.py --print            # just say where it is (--version: that one's)
    python world/realistic/get_godot.py --allow-unchecked  # take a release that publishes no checksum

A release whose SHA-512 is not published is not installed unless --allow-unchecked says so.

Godot is MIT-licensed (https://godotengine.org/license). The world needs Godot 4.4 or
newer (Jolt physics is built in from 4.4; 4.3 also runs, with Godot Physics). No export
templates are needed: the world runs from the project folder. On Ubuntu 25.10 and newer
``sudo apt install godot`` also works (that is how the tests here run it).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import stat
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Optional

HERE = Path(__file__).resolve().parent
BIN = HERE / "bin"
API = "https://api.github.com/repos/godotengine/godot/releases"
DOWNLOAD = "https://github.com/godotengine/godot/releases/download"
UA = {"User-Agent": "hbp-realistic-world-get-godot/1.0"}
MIN_VERSION = (4, 3)


def _get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
        return r.read()


def asset_name(version: str, plat: str) -> str:
    """The release file's name for a Godot version on a platform (on Linux, for this machine's
    processor)."""
    if plat == "windows":
        return f"Godot_v{version}-stable_win64.exe.zip"
    if plat == "linux":
        arch = "arm64" if platform.machine().lower() in ("aarch64", "arm64") else "x86_64"
        return f"Godot_v{version}-stable_linux.{arch}.zip"
    if plat == "macos":
        return f"Godot_v{version}-stable_macos.universal.zip"
    raise ValueError(plat)


def this_platform() -> str:
    """This machine's platform, as ``asset_name`` names them."""
    return {"win32": "windows", "darwin": "macos"}.get(sys.platform, "linux")


def _version_of(path: Path) -> tuple:
    """The version a release file's name gives (``Godot_v4.4.1-stable_...``: (4, 4, 1)); ()
    for a name without one."""
    found = re.match(r"Godot_v(\d+(?:\.\d+)*)", path.name)
    return tuple(int(part) for part in found.group(1).split(".")) if found else ()


def find_binary(root: Path = BIN, version: Optional[str] = None) -> Optional[Path]:
    """The Godot executable get_godot.py put in bin/, if any: Linux's and Windows' release
    files are the binary itself (``Godot_v...``), macOS's is an app bundle whose binary is
    ``Godot.app/Contents/MacOS/Godot``.

    bin/ keeps every version fetched: the newest is the one (by its version, not the name's
    sorted order, which puts 4.3 before 4.4.1), or with ``version`` that version's. A
    macOS bundle's name has no version: it is the one unpacked last."""
    if not root.exists():
        return None
    binaries = [path for path in root.rglob("Godot_v*")
                if path.is_file() and (path.suffix in ("", ".exe") or ".x86_64" in path.name or ".arm64" in path.name)
                and "console" not in path.name.lower() and not path.name.endswith(".zip")]
    if version is not None:
        wanted = tuple(int(part) for part in version.split("."))
        binaries = [path for path in binaries if _version_of(path) == wanted]
    if binaries:
        return max(binaries, key=lambda path: (_version_of(path), str(path)))
    for app in sorted(root.rglob("Godot*.app")):
        binary = app / "Contents" / "MacOS" / "Godot"
        if binary.is_file():
            return binary
    return None


def main(argv=None) -> int:
    """The command line (the module docstring): download the release, check it against the published
    SHA-512 (one with none is refused unless ``--allow-unchecked``) and unpack it into ``bin/``.
    Returns 1 when nothing was installed."""
    parser = argparse.ArgumentParser(description="Download Godot for the realistic world.")
    parser.add_argument("--version", default="latest", help="e.g. 4.4.1 (default: latest stable)")
    parser.add_argument("--platform", default=this_platform(), choices=("linux", "windows", "macos"))
    parser.add_argument("--print", action="store_true", help="only print the installed binary")
    parser.add_argument("--allow-unchecked", action="store_true",
                        help="install a release that publishes no SHA-512 (it cannot be checked)")
    args = parser.parse_args(argv)
    if args.print:                                   # with --version: that version's, else the newest
        found = find_binary(version=None if args.version == "latest" else args.version)
        print(found or "not installed (run without --print)")
        return 0 if found else 1
    if args.version == "latest":
        release = json.loads(_get(f"{API}/latest"))
        version = release["tag_name"].replace("-stable", "")
        assets = {a["name"]: a["browser_download_url"] for a in release.get("assets", [])}
    else:
        # A given version needs no API call (which is rate-limited, and refused behind some
        # proxies, as in a container build): its files are at the release's own address,
        # and its checksum is then required.
        version = args.version
        base = f"{DOWNLOAD}/{version}-stable/"
        assets = {name: base + name for name in (asset_name(version, args.platform), "SHA512-SUMS.txt")}
    major_minor = tuple(int(x) for x in version.split(".")[:2])
    if major_minor < MIN_VERSION:
        print(f"Godot {version} is older than {MIN_VERSION}; pick a newer one", file=sys.stderr)
        return 1
    name = asset_name(version, args.platform)
    if name not in assets:
        print(f"no {name} in release {version}", file=sys.stderr)
        return 1
    sums = {}
    if "SHA512-SUMS.txt" in assets:
        for line in _get(assets["SHA512-SUMS.txt"]).decode().splitlines():
            parts = line.split()
            if len(parts) == 2:
                sums[parts[1]] = parts[0]
    if name not in sums and not args.allow_unchecked:
        print(f"no published checksum for {name} in {version}: not installed (--allow-unchecked takes it unchecked)",
              file=sys.stderr)
        return 1
    print(f"Downloading {name} ...")
    blob = _get(assets[name])
    if name in sums and hashlib.sha512(blob).hexdigest() != sums[name]:
        print("checksum mismatch: not installed", file=sys.stderr)
        return 1
    BIN.mkdir(parents=True, exist_ok=True)
    zip_path = BIN / name
    zip_path.write_bytes(blob)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(BIN)
    zip_path.unlink()
    exe = find_binary(version=version)
    if exe and args.platform != "windows":
        exe.chmod(exe.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    print(f"Godot {version} is at {exe}  (checksum {'verified' if name in sums else 'not published'})")
    print(f"Run the world:  \"{exe}\" --path {HERE} -- --server")
    return 0


if __name__ == "__main__":
    sys.exit(main())
