#!/usr/bin/env python3
"""The life's seccomp profile (seccomp-life.json): Docker's own default profile and two rules more.

The self-change gate tests the code the being wrote in a sandbox of its own
(brain/guard/containment.py): `unshare` makes user, mount, network, IPC and PID
namespaces, and mount(8) hides your files under empty filesystems inside them. Docker's
default profile lets a container do none of that without CAP_SYS_ADMIN, which the life's
container does not have (and must not). These are exactly the system calls the sandbox
makes that the default refuses, traced with `strace -f` in the life's container (README.md
beside this file says how), and nothing else:

* ``unshare``, only with a new user namespace (CLONE_NEWUSER), and among the other
  namespaces only those the sandbox makes (mount, network, IPC, PID): never a new UTS,
  cgroup or time namespace;
* ``mount`` and the kernel's newer mount calls (``fsopen``, ``fsconfig``, ``fsmount``,
  ``move_mount``, ``open_tree``, ``mount_setattr``): util-linux 2.39 (Ubuntu 24.04, an NGC
  base) mounts with mount(2); 2.41 (Debian trixie, the default base) with the newer calls,
  and with mount(2) for the propagation change `unshare` makes itself.

What is not added, and why: ``clone``/``clone3`` with namespace flags (util-linux calls
unshare(2) and then forks without them; clone3's flags cannot be filtered, so it keeps
answering ENOSYS and glibc uses clone), ``umount2``, ``fspick``, ``pivot_root`` and
``setns`` (the sandbox does not call them). The kernel still requires CAP_SYS_ADMIN in a
user namespace that owns the mount namespace for every mount call: the life has no
capability in its own, and the sandboxed code runs with none in its (containment.py drops
them all before it starts), so only the sandbox's own set-up mounts anything.

    python3 deploy/container/seccomp_life.py           # write seccomp-life.json
    python3 deploy/container/seccomp_life.py --check   # is it upstream plus ADDITIONS?
    python3 deploy/container/seccomp_life.py --fetch seccomp/v0.4.0   # refresh upstream

Upstream: github.com/moby/profiles, seccomp/default.json, Copyright The Moby Authors,
Apache License 2.0 (LICENSE.moby-profiles). seccomp-life.json is a modified copy: its
added rules say so in their "comment".
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
UPSTREAM = HERE / "seccomp-default.json"
LIFE = HERE / "seccomp-life.json"
#: The pinned upstream: moby/profiles at this tag (and commit), this file's SHA-256.
UPSTREAM_TAG = "seccomp/v0.3.0"
UPSTREAM_COMMIT = "4b8214fc4971e06172938a1f1554ccff6647ee80"
UPSTREAM_SHA256 = "6416b47770785a41ac59073cdc77d9fe98517df2799dc83ef207e622de3053f6"
UPSTREAM_URL = "https://raw.githubusercontent.com/moby/profiles/{ref}/seccomp/default.json"

CLONE_NEWTIME = 0x00000080
CLONE_NEWCGROUP = 0x02000000
CLONE_NEWUTS = 0x04000000
CLONE_NEWUSER = 0x10000000
NOTE = "Added for the life's container (human-brain-project, deploy/container/seccomp_life.py): "

#: What the self-change gate's sandbox needs beyond Docker's default, appended to its rules.
ADDITIONS = [
    {
        "names": ["unshare"],
        "action": "SCMP_ACT_ALLOW",
        "args": [{
            # (flags & (NEWUSER|NEWUTS|NEWCGROUP|NEWTIME)) == NEWUSER: a new user namespace,
            # with any of mount, network, IPC and PID beside it, and nothing else.
            "index": 0,
            "value": CLONE_NEWUSER | CLONE_NEWUTS | CLONE_NEWCGROUP | CLONE_NEWTIME,
            "valueTwo": CLONE_NEWUSER,
            "op": "SCMP_CMP_MASKED_EQ",
        }],
        "comment": NOTE + "the self-change gate's sandbox (brain/guard/containment.py) makes a user "
                   "namespace, with mount, network, IPC and PID namespaces in it",
    },
    {
        "names": ["mount", "fsopen", "fsconfig", "fsmount", "move_mount", "open_tree", "mount_setattr"],
        "action": "SCMP_ACT_ALLOW",
        "comment": NOTE + "the sandbox mounts inside its own user namespace (the kernel still wants "
                   "CAP_SYS_ADMIN there; the life has none outside it)",
    },
]


def render(upstream: dict) -> dict:
    """Upstream's profile with ADDITIONS appended to its rules (nothing of it changed)."""
    profile = copy.deepcopy(upstream)
    profile["syscalls"] = list(profile["syscalls"]) + copy.deepcopy(ADDITIONS)
    return profile


def text(profile: dict) -> str:
    """A profile as seccomp-life.json holds it: JSON indented with tabs, as upstream's is."""
    return json.dumps(profile, indent="\t") + "\n"


def upstream_problem() -> str:
    """Why the vendored upstream is not the pinned one ('' when it is)."""
    digest = hashlib.sha256(UPSTREAM.read_bytes()).hexdigest()
    if digest != UPSTREAM_SHA256:
        return (f"{UPSTREAM.name} is not moby/profiles {UPSTREAM_TAG} (sha256 {digest}, pinned "
                f"{UPSTREAM_SHA256}): fetch it again, or pin the new one (--fetch)")
    return ""


def check() -> str:
    """'' when seccomp-life.json is the pinned upstream plus ADDITIONS, else what differs."""
    problem = upstream_problem()
    if problem:
        return problem
    want = text(render(json.loads(UPSTREAM.read_text())))
    if not LIFE.exists() or LIFE.read_text() != want:
        return f"{LIFE.name} is not {UPSTREAM.name} plus ADDITIONS: python3 {Path(__file__).name} writes it"
    return ""


def fetch(ref: str) -> str:
    """Download upstream at ``ref`` (a tag or commit) over the vendored copy; returns its SHA-256."""
    with urllib.request.urlopen(UPSTREAM_URL.format(ref=ref), timeout=60) as answer:
        data = answer.read()
    json.loads(data)                                          # a profile, not an error page
    UPSTREAM.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def main(argv=None) -> int:
    """Writes seccomp-life.json from the vendored upstream plus ``ADDITIONS`` (refused when the
    upstream is not the pinned one); --fetch REF downloads upstream first, --check only says whether
    the file is as it should be (exit 1 when not)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="exit 1 unless seccomp-life.json is upstream + ADDITIONS")
    parser.add_argument("--fetch", metavar="REF", help="replace seccomp-default.json with moby/profiles at REF first")
    args = parser.parse_args(argv)
    if args.check:
        problem = check()
        print(problem or f"{LIFE.name}: moby/profiles {UPSTREAM_TAG} plus {len(ADDITIONS)} rules")
        return 1 if problem else 0
    if args.fetch:
        digest = fetch(args.fetch)
        print(f"{UPSTREAM.name}: moby/profiles {args.fetch}, sha256 {digest}\n"
              f"Pin it: UPSTREAM_TAG, UPSTREAM_COMMIT and UPSTREAM_SHA256 in {Path(__file__).name}.")
    elif upstream_problem():
        print(upstream_problem(), file=sys.stderr)
        return 1
    LIFE.write_text(text(render(json.loads(UPSTREAM.read_text()))))
    print(f"wrote {LIFE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
