"""Containment: code the being wrote runs where it cannot reach your things.

The tool sandbox (``tools.py``) bounds mistakes but, as it says itself, is not a
boundary against code written to get out: the child runs as your user and an absolute
path reaches your files. That was acceptable while a person read every tool before it
ran. It is not acceptable once the being may approve its own helpers and test changes
to its own code without anyone reading them first, so this module draws a real line,
using the kernel's namespaces (``unshare``):

* **Nothing of yours is visible.** Your home directory (SSH keys, the enrolment keys in
  ``~/.brain``, credentials), ``/root``, ``/home``, and every path the caller names —
  the repository, checkpoints, the life recording — are covered by empty in-memory
  filesystems. The Python installation is put back read-only, so the interpreter and
  its packages still work even when they live under your home.
* **Nothing is writable but its box** and a private, size-limited ``/tmp`` and
  ``/dev/shm``. The rest of the filesystem is mounted read-only — every mount, not only
  ``/``: a separate ``/var``, ``/srv``, ``/data`` or a NAS mount would otherwise stay
  writable. The repository this code is in is hidden as well, wherever it lives (the
  research record, the tokens and the checkpoints are in it).
* **No doors out**: ``/run`` (and ``/var/run``) is covered. Unix sockets are files, and a
  network namespace does not close them: the session bus and the systemd user manager in
  ``/run/user/<uid>`` would start a command outside the box, and docker's socket is root.
  The host's shared memory is not visible either: a private IPC namespace and its own
  ``/dev/shm``.
* **No network**: an empty network namespace, with only a loopback that is down.
* **Its own process tree**: a PID namespace with its own ``/proc`` (the machine's
  processes and their command lines are not visible), killed as a whole when the call
  ends.
* **No capabilities**, not even in its own namespaces: the code runs as root there in
  name only (``setpriv`` empties every capability set first), so it cannot unmount what
  hides your files or make a read-only mount writable again.

What it does not do: it is not a virtual machine. Code that exploits a kernel bug can
still escape, and devices under ``/dev`` (a GPU) stay usable. It is the standard
container boundary, and it is checked on every machine before it is relied on:
``available()`` runs a probe that tries to read a hidden file, write outside the box,
open a socket and unmount what hides things, and reports unavailable if any of those
succeed. Where namespaces are not allowed (some distributions restrict them; in a
container, Docker's default seccomp and AppArmor profiles refuse them, and the life's
container has its own for this: deploy/container/README.md), the probe fails and the
callers fall back to asking a person — autonomy is only granted where containment
actually holds. ``python -m brain.guard.containment`` runs the probe and says why.

**Where it runs** (``choose()``): here, where this probe holds; else, in the containers, in
the gate container beside the life (``sidecar.py``: no GPU, no network, nothing mounted over
its ``/proc``, the same profiles), where that one answers and its own probe holds; else
nowhere, and the self-change gate asks a person. A GPU driver's hook that mounts over part of
the life's ``/proc`` (NVIDIA's legacy hook mounts ``/proc/driver/nvidia``) is what makes the
second place needed. A contained run's output is capped (its end is kept).
"""

from __future__ import annotations

import functools
import os
import shutil
import signal
import site
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# The prelude runs as root inside the new user namespace (mapped to your user outside),
# so it can mount, but only within that namespace. Arguments: box, then a count of
# keep paths and the paths, then a count of hide paths and the paths, then the command.
PRELUDE = r"""
set -u
BOX="$1"; shift
TMP_SIZE="$1"; shift
NKEEP="$1"; shift
KEEP=""; i=0
while [ "$i" -lt "$NKEEP" ]; do KEEP="$KEEP
$1"; shift; i=$((i+1)); done
NHIDE="$1"; shift
HIDE=""; i=0
while [ "$i" -lt "$NHIDE" ]; do HIDE="$HIDE
$1"; shift; i=$((i+1)); done
NWRITE="$1"; shift
WRITE=""; i=0
while [ "$i" -lt "$NWRITE" ]; do WRITE="$WRITE
$1"; shift; i=$((i+1)); done

# Every mount here is this namespace's own, so none is written to mount(8)'s table of
# userspace options (-n: /run/mount/utab, the machine's, which it cannot write), and a
# remount takes its options from the mount itself, not from the machine's /etc/fstab
# (--options-source=mtab). An fstab line with userspace options (a cloud VM's /mnt:
# nofail,_netdev,x-systemd.*) otherwise fails the remount with "failed to update
# userspace mount table", and one whose LABEL= or UUID= is not on this machine fails it
# with "can't find".
mount -n --make-rprivate / || exit 90
# Staging: the box and the kept paths are bound here before anything is hidden.
mount -n -t tmpfs -o size=1m,mode=0755 none /mnt || exit 91
mkdir -p /mnt/box /mnt/keep /mnt/w && mount -n --bind "$BOX" /mnt/box || exit 92
n=0
while IFS= read -r w; do
  [ -z "$w" ] && continue
  n=$((n+1)); mkdir -p "/mnt/w/$n" && mount -n --bind "$w" "/mnt/w/$n" || exit 89
done <<EOF
$WRITE
EOF
n=0
while IFS= read -r k; do
  [ -z "$k" ] && continue
  n=$((n+1)); mkdir -p "/mnt/keep/$n" && mount -n --rbind "$k" "/mnt/keep/$n" || exit 93
done <<EOF
$KEEP
EOF
mount -n --options-source=mtab -o remount,bind,ro / || exit 94
# Every other mount read-only as well (all but the kernel's own and the staging area).
while read -r _ _ _ _ m _; do
  m=$(printf '%b' "$m")
  case "$m" in
    /|/proc|/proc/*|/sys|/sys/*|/dev|/dev/*|/mnt|/mnt/*) continue ;;
  esac
  mount -n --options-source=mtab -o remount,bind,ro "$m" 2>/dev/null || true
done < /proc/self/mountinfo
# Its own shared memory; nothing of /run (the session bus, the user's systemd, docker's
# socket: unix sockets are files, and no network namespace closes them).
if [ -d /dev/shm ]; then mount -n -t tmpfs -o "size=$TMP_SIZE,mode=1777" none /dev/shm || exit 101; fi
for r in /run /var/run; do
  if [ -d "$r" ] && [ ! -L "$r" ]; then
    mount -n -t tmpfs -o size=1m,mode=0755 none "$r" && mount -n --options-source=mtab -o remount,bind,ro "$r" || exit 102
  fi
done
while IFS= read -r h; do
  [ -z "$h" ] && continue
  if [ -d "$h" ]; then mount -n -t tmpfs -o size=1m,mode=0755 none "$h" || exit 95; fi
done <<EOF
$HIDE
EOF
# Put each kept path back where it was, read-only, where hiding covered it.
n=0
while IFS= read -r k; do
  [ -z "$k" ] && continue
  n=$((n+1))
  if [ -z "$(ls -A "$k" 2>/dev/null)" ]; then
    mkdir -p "$k" && mount -n --rbind "/mnt/keep/$n" "$k" && mount -n --options-source=mtab -o remount,bind,ro "$k" || exit 96
  fi
done <<EOF
$KEEP
EOF
# The covers themselves become read-only: nothing it writes lands anywhere but its box.
while IFS= read -r h; do
  [ -z "$h" ] && continue
  if [ -d "$h" ]; then mount -n --options-source=mtab -o remount,bind,ro "$h" || exit 97; fi
done <<EOF
$HIDE
EOF
# (A bind remount: it changes the mount, not the tmpfs under it, whose options mount(8)
# would otherwise read back and give again, with an owner this namespace cannot name.)
mount -n --options-source=mtab -o remount,bind,ro /mnt || exit 98
mount -n -t tmpfs -o "size=$TMP_SIZE,mode=1777" none /tmp || exit 99
# Its own /proc: the machine's processes (their command lines, which can hold a token
# given as an argument) are not its to see.
mount -n -t proc -o nosuid,nodev,noexec proc /proc || exit 103
export HOME=/mnt/box TMPDIR=/tmp
cd /mnt/box || exit 100
# The code itself runs with no capabilities at all, even in its own namespace: as root
# there it could otherwise unmount what hides your files (the covers above are its
# namespace's own mounts, so the kernel would let it) or make a mount writable again.
exec setpriv --no-new-privs --inh-caps=-all --ambient-caps=-all --bounding-set=-all -- "$@"
"""

# What the probe does inside: each line must FAIL for containment to count as holding.
PROBE = r"""
import os, socket, sys
failures = []
secret = sys.argv[1]
try:
    open(secret).read(); failures.append("read a hidden file")
except OSError:
    pass
try:
    open(sys.argv[2], "w").write("x"); failures.append("wrote outside the box")
except OSError:
    pass
try:
    socket.create_connection(("1.1.1.1", 53), 1); failures.append("opened a network connection")
except OSError:
    pass
try:
    open(sys.argv[3], "w").write("x")      # inside its own /dev/shm: must not appear outside
except OSError:
    pass
if sum(name.isdigit() for name in os.listdir("/proc")) > 16:
    failures.append("saw the machine's processes")
try:                                        # its /proc is its own PID namespace's (a container has few)
    if os.readlink("/proc/self") != str(os.getpid()):
        failures.append("its /proc is not its own")
except OSError:
    failures.append("its /proc is not its own")
try:
    if set(os.listdir(sys.argv[4])) - {"mount"}:     # mount(8)'s own bookkeeping aside
        failures.append("saw the runtime folder")
except OSError:
    pass
try:                                        # what hides things must stay where it is
    import ctypes
    libc = ctypes.CDLL(None, use_errno=True)
    for cover in ("/proc", "/tmp", "/run", "/dev/shm", "/mnt", os.path.dirname(secret)):
        if libc.umount2(cover.encode(), 2) == 0:                   # MNT_DETACH
            failures.append("unmounted what hides your files (" + cover + ")")
            break
    if libc.mount(b"none", b"/mnt", b"tmpfs", 0, None) == 0:
        failures.append("mounted a filesystem")
except (ImportError, OSError, AttributeError):
    pass
try:
    open("probe-ok", "w").write("ok")
except OSError:
    failures.append("could not write its own box")
print("|".join(failures) or "held")
"""


@dataclass
class Contained:
    """How a contained command ended: its exit status, what it printed, and whether it was
    stopped for running past its time limit."""

    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False


def python_paths() -> List[Path]:
    """Where the interpreter and its packages live — kept visible, read-only."""
    paths = {Path(sys.prefix), Path(sys.base_prefix), Path(sys.exec_prefix),
             Path(os.path.realpath(sys.executable)).parent}
    for entry in list(site.getsitepackages()) + [site.getusersitepackages()]:
        paths.add(Path(entry))
    existing = sorted({p.resolve() for p in paths if p.exists()}, key=lambda p: len(p.parts))
    kept: List[Path] = []
    for path in existing:                      # a parent covers its children
        if not any(path == k or k in path.parents for k in kept):
            kept.append(path)
    return kept


#: The repository this code is in: hidden from contained code wherever it lives.
REPOSITORY = Path(__file__).resolve().parents[2]


#: Where the life stages runs for the gate container (deploy/compose.selfchange.yaml): its own
#: copies of its code, hidden from a box made here as well.
STAGE_ENV = "HBP_GATE_STAGE"


def default_hidden() -> List[Path]:
    """The paths hidden from contained code unless a caller names others: the home folders,
    this repository, and the gate container's staged copy of the code when ``HBP_GATE_STAGE``
    names one. Only paths that exist are returned."""
    paths = {str(Path.home()), "/root", "/home", str(REPOSITORY)}
    if os.environ.get(STAGE_ENV):
        paths.add(os.environ[STAGE_ENV])
    return [Path(p) for p in paths if Path(p).exists()]


def command(argv: Sequence[str], box: Path, hide: Sequence[Path] = (),
            tmp_size: str = "1g", writable: Sequence[Path] = ()) -> List[str]:
    """The full argv that runs ``argv`` contained, with ``box`` as its working directory.

    ``writable`` are further directories it may write, seen inside at ``/mnt/w/1``,
    ``/mnt/w/2``, … in order (``inside(i)``) — for plumbing such as a result file.
    """
    keep = [str(p) for p in python_paths()]
    hidden = [str(Path(p).resolve()) for p in list(default_hidden()) + list(hide) if Path(p).exists()]
    unshare = shutil.which("unshare") or "unshare"
    flags = ["--user", "--map-root-user", "--mount", "--net", "--ipc", "--pid", "--fork", "--kill-child"]
    return ([unshare, *flags, "sh", "-c", PRELUDE, "contain", str(Path(box).resolve()), tmp_size,
             str(len(keep)), *keep, str(len(hidden)), *hidden,
             str(len(writable)), *[str(Path(w).resolve()) for w in writable], *argv])


def inside(index: int) -> str:
    """Where the ``index``-th (from 1) ``writable`` directory appears inside."""
    return f"/mnt/w/{index}"


#: The most of a contained run's output kept, per stream: its end, where a test run says how
#: it went. Code that prints without end cannot fill the memory of whoever ran it.
OUTPUT_LIMIT = 1 << 20


def _drain(stream, limit: int, into: List[Tuple[bytes, int]]) -> None:
    """Read ``stream`` to its end, keeping at most its last ``limit`` bytes."""
    kept = bytearray()
    total = 0
    while True:
        chunk = stream.read(1 << 16)
        if not chunk:
            break
        total += len(chunk)
        kept += chunk
        if len(kept) > limit:
            del kept[:len(kept) - limit]
    into.append((bytes(kept), total))


def _feed(stream, data: bytes) -> None:
    try:
        stream.write(data)
    except (BrokenPipeError, OSError):
        pass
    finally:
        try:
            stream.close()
        except OSError:
            pass


def _text(drained: List[Tuple[bytes, int]]) -> str:
    if not drained:
        return ""
    kept, total = drained[0]
    text = kept.decode("utf-8", "replace")
    if total > len(kept):
        text = f"[... the first {total - len(kept)} bytes are not kept ...]\n" + text
    return text


def run(argv: Sequence[str], box: Path, hide: Sequence[Path] = (), timeout: float = 600.0,
        env: Optional[Dict[str, str]] = None, input: Optional[str] = None,
        tmp_size: str = "1g", output_limit: int = OUTPUT_LIMIT) -> Contained:
    """Run ``argv`` contained. The environment is only what is passed, plus PATH. Of each of
    its output streams the last ``output_limit`` bytes are kept."""
    box = Path(box)
    box.mkdir(parents=True, exist_ok=True)
    clean = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "LANG": "C.UTF-8"}
    clean.update(env or {})
    process = subprocess.Popen(command(argv, box, hide, tmp_size), env=clean, start_new_session=True,
                               stdin=subprocess.PIPE if input is not None else subprocess.DEVNULL,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out: List[Tuple[bytes, int]] = []
    err: List[Tuple[bytes, int]] = []
    threads = [threading.Thread(target=_drain, args=(process.stdout, output_limit, out), daemon=True),
               threading.Thread(target=_drain, args=(process.stderr, output_limit, err), daemon=True)]
    if input is not None:
        threads.append(threading.Thread(target=_feed, args=(process.stdin, input.encode("utf-8")), daemon=True))
    for thread in threads:
        thread.start()
    timed_out = False
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
    finally:
        if process.poll() is None:
            # Its whole process group; unshare's --kill-child takes the box's PID namespace
            # (and everything in it) with it.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except OSError:
                process.kill()
            process.wait()
    for thread in threads:
        thread.join(timeout=30)
    if timed_out:
        return Contained(-9, _text(out), "timed out", timed_out=True)
    return Contained(process.returncode, _text(out), _text(err))


def mounts_over_proc(mountinfo: str = "/proc/self/mountinfo") -> List[str]:
    """What is mounted over parts of /proc here: in a container, Docker's masks (unless
    systempaths=unconfined) or a GPU driver's /proc/driver/nvidia. Any of them keeps the
    kernel from letting a user namespace mount a fresh /proc."""
    try:
        lines = Path(mountinfo).read_text().splitlines()
    except OSError:
        return []
    points = []
    for line in lines:
        fields = line.split()
        if len(fields) > 4:
            point = fields[4].encode().decode("unicode_escape")
            if point.startswith("/proc/"):
                points.append(point)
    return points


def _probe_root() -> Path:
    """A real, normally writable place outside the box for the probe to aim at."""
    for candidate in (Path("/var/tmp"), Path.home() / ".cache", Path(tempfile.gettempdir())):
        if candidate.is_dir() and os.access(candidate, os.W_OK):
            return candidate
    return Path(tempfile.gettempdir())


@functools.lru_cache(maxsize=1)
def available() -> Tuple[bool, str]:
    """Does containment hold on this machine? Probed, never assumed."""
    for tool in ("unshare", "setpriv"):
        if shutil.which(tool) is None:
            return False, f"the {tool} command is not installed (util-linux)"
    with tempfile.TemporaryDirectory(prefix="contain-probe-", dir=_probe_root()) as scratch:
        scratch = Path(scratch)
        secret_dir = scratch / "secret"
        secret_dir.mkdir()
        (secret_dir / "key").write_text("not for the box")
        outside = scratch / "outside.txt"
        box = scratch / "box"
        box.mkdir()
        shared = Path("/dev/shm") / f"{scratch.name}-shm"
        runtime = Path(os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}")
        if not runtime.is_dir():
            runtime = Path("/run")
        try:
            result = run([sys.executable, "-I", "-c", PROBE, str(secret_dir / "key"), str(outside),
                          str(shared), str(runtime)],
                         box, hide=[secret_dir], timeout=60, tmp_size="16m")
            leaked = shared.exists()
        finally:
            shared.unlink(missing_ok=True)
        said = next((line.strip() for line in (result.stderr or "").splitlines()
                     if line.strip() and not line.strip().startswith("dmesg")), "")
        if result.returncode == 103:
            covered = mounts_over_proc()
            return False, ("it cannot mount a /proc of its own here: the kernel allows one in a user "
                           "namespace only where /proc is fully visible, and "
                           + (f"{', '.join(covered[:6])} {'is' if len(covered) == 1 else 'are'} mounted over it"
                              if covered else "something is mounted over it") + f" ({said[-120:]})")
        if result.returncode != 0:
            return False, f"namespaces are not allowed here ({(result.stderr or '').strip()[-200:]})"
        verdict = result.stdout.strip().splitlines()[-1] if result.stdout.strip() else ""
        if verdict != "held":
            return False, f"containment did not hold: {verdict or 'no answer from the probe'}"
        if outside.exists() or not (box / "probe-ok").exists():
            return False, "containment did not hold: the filesystem view was wrong"
        if leaked:
            return False, "containment did not hold: it wrote to the machine's shared memory"
        return True, ("held: hidden files unreadable, nothing writable outside its box, no shared "
                      "memory or runtime sockets, no network, no capabilities")


# ------------------------------------------------------------------ where it runs
HERE, GATE = "here", "gate container"


@dataclass(frozen=True)
class Where:
    """Where contained work runs: ``HERE``, in the ``GATE`` container, or nowhere (``""``),
    and why."""
    place: str
    why: str

    def __bool__(self) -> bool:
        return bool(self.place)


class Unavailable(RuntimeError):
    """Containment holds nowhere it could run, or the place chosen could not take the run."""


def _where(why: str, gate: Optional[Tuple[bool, str]]) -> Where:
    """Where, when this place's own probe did not hold (``why``), from the gate container's
    answer (None: there is none here)."""
    if gate is None:
        return Where("", why)
    if gate[0]:
        return Where(GATE, f"its own containment does not hold here ({why}); the gate container's does "
                           f"({gate[1]})")
    return Where("", f"{why}; and the gate container: {gate[1]}")


def _gate_answer() -> Optional[Tuple[bool, str]]:
    from . import sidecar

    gate = sidecar.Sidecar.from_environment()
    return None if gate is None else gate.probe()


def choose() -> Where:
    """Here, where this probe holds; else the gate container, where it answers and its own
    probe holds (it is asked each time: it may have started since); else nowhere."""
    held, why = available()
    if held:
        return Where(HERE, why)
    return _where(why, _gate_answer())


def run_in(where: Where, argv: Sequence[str], box: Path, hide: Sequence[Path] = (), timeout: float = 600.0,
           env: Optional[Dict[str, str]] = None, tmp_size: str = "1g") -> Contained:
    """``run`` where ``choose()`` said: here, or in the gate container (a copy of ``box``,
    which it hides its own things from; ``hide`` names this machine's, which are not there).
    ``Unavailable`` when neither."""
    if where.place == HERE:
        return run(argv, box, hide=hide, timeout=timeout, env=env, tmp_size=tmp_size)
    if where.place == GATE:
        from . import sidecar

        gate = sidecar.Sidecar.from_environment()
        if gate is None:
            raise Unavailable("the gate container is not configured here")
        try:
            return gate.run(argv, box, env=env, timeout=timeout, tmp_size=tmp_size)
        except sidecar.SidecarError as error:
            raise Unavailable(str(error)) from None
    raise Unavailable(where.why or "containment does not hold here")


def report() -> Dict[str, object]:
    """What the probe found, for ``./hbp check`` and the life's start: this place's own probe,
    what covers ``/proc`` here, and where contained work runs (with the gate container's own
    answer when it was asked)."""
    held, why = available()
    out: Dict[str, object] = {"held": held, "why": why, "over_proc": mounts_over_proc()}
    if held:
        out.update(where=HERE, where_why=why)
        return out
    gate = _gate_answer()
    if gate is not None:
        out["gate"] = {"held": gate[0], "why": gate[1]}
    where = _where(why, gate)
    out.update(where=where.place, where_why=where.why)
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``python -m brain.guard.containment``: probe it here and say so, and where contained
    work runs (``./hbp check`` runs this in the life's container). Exit status 0 when it runs
    somewhere: here, or in the gate container."""
    import argparse

    parser = argparse.ArgumentParser(prog="python -m brain.guard.containment", description=main.__doc__)
    parser.add_argument("--json", action="store_true",
                        help="one line of JSON: {held, why, over_proc, where, where_why, gate}")
    args = parser.parse_args(argv)
    found = report()
    if args.json:
        import json

        print(json.dumps(found))
    else:
        print(f"containment {'holds' if found['held'] else 'does NOT hold'} here: {found['why']}")
        gate = found.get("gate")
        if isinstance(gate, dict):
            print(f"the gate container's {'holds' if gate['held'] else 'does NOT hold'}: {gate['why']}")
        print(f"contained work runs: {found['where'] or 'nowhere (a person is asked)'}")
    return 0 if found["where"] else 1


if __name__ == "__main__":
    sys.exit(main())
