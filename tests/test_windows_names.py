"""Every tracked path can be checked out on Windows (docs/local-test-report.md, issue 13).

Windows keeps some names for its devices: CON, PRN, AUX, NUL, COM1 to COM9 and LPT1 to LPT9
(and the same with the superscript digits ¹ ² ³), in any case, with any extension, and with
trailing dots or spaces, which it strips. A file or folder so named cannot be written there: ``git
clone`` stops with "invalid path" and leaves no files. Names that end in a dot or a space, or hold
a character Windows refuses (``<>:"|?*`` and the control characters), cannot be either.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

#: The device names Windows keeps (Microsoft's "Naming Files, Paths, and Namespaces").
RESERVED = ({"CON", "PRN", "AUX", "NUL"}
            | {f"{port}{n}" for port in ("COM", "LPT") for n in [*"123456789", "¹", "²", "³"]})
#: Characters no Windows file name may hold.
REFUSED = set('<>:"|?*') | {chr(c) for c in range(32)}


def windows_refuses(name: str) -> str:
    """Why Windows cannot hold a file or folder called ``name``, "" when it can."""
    if not name:
        return ""
    bad = sorted(REFUSED & set(name))
    if bad:
        return f"it holds {''.join(bad)!r}, which Windows refuses in a name"
    if name[-1] in ". ":
        return "it ends in a dot or a space, which Windows strips"
    # Windows strips trailing dots and spaces, then reads the device name before the first dot.
    stem = name.rstrip(". ").split(".", 1)[0].rstrip(" ")
    if stem.upper() in RESERVED:
        return f"{stem.upper()} is a device name Windows keeps"
    return ""


def tracked_paths() -> list:
    """Every path git tracks here; every file under the checkout where git is not there."""
    try:
        done = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z"], capture_output=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        done = None
    if done is not None and done.returncode == 0 and done.stdout:
        return [p for p in done.stdout.decode("utf-8", "surrogateescape").split("\0") if p]
    out = []
    for folder, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in (".git", "__pycache__", ".pytest_cache")]
        out += [str(Path(folder, f).relative_to(ROOT)) for f in files]
    return out


#: Names the check must refuse (each a way Windows reads a device name), and names it must pass.
REFUSED_NAMES = ("aux.py", "AUX.py", "Aux", "aux.", "aux ", "aux .py", "nul.tar.gz", "con", "Com1.txt", "lpt9",
                 "COM\u00b9", "prn.md", "notes.", "notes ", "a:b", "what?.md")
PASSED_NAMES = ("auxbrain.py", "console.py", "com10.txt", "lpt0", "nullable.py", "conf.d", "aux_brains.py",
                ".github", "prn_check.py", "con-tent")


def test_every_tracked_path_can_be_checked_out_on_windows():
    """The check refuses every way Windows reads a device name (any case, any extension, trailing dots
    or spaces) and passes ordinary names; then no tracked path has such a name."""
    assert all(windows_refuses(name) for name in REFUSED_NAMES), [n for n in REFUSED_NAMES if not windows_refuses(n)]
    assert not any(windows_refuses(name) for name in PASSED_NAMES), [n for n in PASSED_NAMES if windows_refuses(n)]
    paths = tracked_paths()
    assert paths, "no tracked paths found"
    bad = []
    for path in paths:
        for part in path.split("/"):
            why = windows_refuses(part)
            if why:
                bad.append(f"{path}: {why}")
                break
    assert not bad, "rename these (git clone on Windows stops at them):\n" + "\n".join(bad)
