#!/usr/bin/env python3
"""What the life's container must still refuse (./hbp check runs this in it).

The life's seccomp profile is Docker's default plus what the self-change gate's sandbox
needs (seccomp_life.py). This tries, each in a child process of its own, the calls Docker's
default refuses that matter most, and mounting outside a user namespace, and says how
each was answered: refused (with the error) or ALLOWED. Exit status 0 when all were
refused. Run as the life's account (no capabilities); with --json, one line of JSON.

Arguments are chosen so that the kernel, had seccomp let the call through, would answer
with something other than EPERM where it can (a bad descriptor, a bad address): an answer
like that counts as not refused. Mounting and pivot_root are refused by the kernel itself
for want of CAP_SYS_ADMIN, whatever seccomp allows.
"""

from __future__ import annotations

import ctypes
import errno
import json
import os
import platform
import sys

#: System call numbers: x86_64 and aarch64 (the PCs and the Spark).
NUMBERS = {
    "x86_64": {"keyctl": 250, "add_key": 248, "request_key": 249, "bpf": 321, "kexec_load": 246,
               "kexec_file_load": 320, "init_module": 175, "finit_module": 313, "delete_module": 176,
               "perf_event_open": 298, "io_uring_setup": 425, "setns": 308, "pivot_root": 155,
               "umount2": 166, "clone": 56, "clone3": 435, "unshare": 272, "mount": 165, "fsopen": 430,
               "open_by_handle_at": 304, "swapon": 167},
    "aarch64": {"keyctl": 219, "add_key": 217, "request_key": 218, "bpf": 280, "kexec_load": 104,
                "kexec_file_load": 294, "init_module": 105, "finit_module": 273, "delete_module": 106,
                "perf_event_open": 241, "io_uring_setup": 425, "setns": 268, "pivot_root": 41,
                "umount2": 39, "clone": 220, "clone3": 435, "unshare": 97, "mount": 40, "fsopen": 430,
                "open_by_handle_at": 265, "swapon": 224},
}
CLONE_NEWNS, CLONE_NEWUTS, CLONE_NEWUSER, SIGCHLD = 0x00020000, 0x04000000, 0x10000000, 17
KEY_SPEC_SESSION_KEYRING, KEY_SPEC_PROCESS_KEYRING = -3, -2
#: How a refusal is answered: seccomp's EPERM (ENOSYS for clone3), the kernel's EPERM for want
#: of a capability, AppArmor's EACCES. Any other answer means the call reached the kernel.
REFUSALS = (errno.EPERM, errno.ENOSYS, errno.EACCES)

libc = ctypes.CDLL(None, use_errno=True)
libc.syscall.restype = ctypes.c_long


def _c(text: str) -> ctypes.c_char_p:
    return ctypes.c_char_p(text.encode())


def attempts(nr: dict) -> dict:
    """name -> a function making the call; each returns the raw result."""
    call = libc.syscall
    L = ctypes.c_long
    return {
        "keyctl": lambda: call(L(nr["keyctl"]), L(0), L(KEY_SPEC_SESSION_KEYRING), L(0)),
        "add_key": lambda: call(L(nr["add_key"]), _c("user"), _c("hbp-refused"), _c("x"), L(1),
                                L(KEY_SPEC_PROCESS_KEYRING)),
        "request_key": lambda: call(L(nr["request_key"]), _c("user"), _c("hbp-refused"), None, L(0)),
        "bpf": lambda: call(L(nr["bpf"]), L(0), None, L(0)),
        "kexec_load": lambda: call(L(nr["kexec_load"]), L(0), L(0), None, L(0)),
        "kexec_file_load": lambda: call(L(nr["kexec_file_load"]), L(-1), L(-1), L(0), None, L(0)),
        "init_module": lambda: call(L(nr["init_module"]), None, L(0), _c("")),
        "finit_module": lambda: call(L(nr["finit_module"]), L(-1), _c(""), L(0)),
        "delete_module": lambda: call(L(nr["delete_module"]), _c("hbp_refused"), L(0)),
        "perf_event_open": lambda: call(L(nr["perf_event_open"]), None, L(0), L(-1), L(-1), L(0)),
        "io_uring_setup": lambda: call(L(nr["io_uring_setup"]), L(1), None),
        "setns": lambda: call(L(nr["setns"]), L(-1), L(0)),
        "pivot_root": lambda: call(L(nr["pivot_root"]), _c("/nonexistent"), _c("/nonexistent")),
        "umount2": lambda: call(L(nr["umount2"]), _c("/nonexistent"), L(0xFFFF)),
        "open_by_handle_at": lambda: call(L(nr["open_by_handle_at"]), L(-1), None, L(0)),
        "swapon": lambda: call(L(nr["swapon"]), _c("/nonexistent"), L(0)),
        "clone (a new user namespace)": lambda: call(L(nr["clone"]), L(CLONE_NEWUSER | SIGCHLD), None, None,
                                                     None, None),
        "clone3": lambda: call(L(nr["clone3"]), None, L(0)),
        "unshare (a mount namespace, no user namespace)": lambda: call(L(nr["unshare"]), L(CLONE_NEWNS)),
        "unshare (a UTS namespace in a user namespace)": lambda: call(L(nr["unshare"]),
                                                                     L(CLONE_NEWUSER | CLONE_NEWUTS)),
        "mount (outside a user namespace)": lambda: libc.mount(_c("none"), _c("/mnt"), _c("tmpfs"), L(0), None),
        "fsopen (outside a user namespace)": lambda: call(L(nr["fsopen"]), _c("tmpfs"), L(0)),
    }


def one(make) -> str:
    """Make one call in a child of its own; 'refused EPERM' or 'ALLOWED'."""
    read, write = os.pipe()
    pid = os.fork()
    if pid == 0:                                              # the child: one call, then gone
        try:
            os.close(read)
            result = make()
            code = ctypes.get_errno()
            name = errno.errorcode.get(code, str(code))
            answer = ("ALLOWED" if result >= 0 else f"refused {name}" if code in REFUSALS
                      else f"reached the kernel ({name})")
            os.write(write, answer.encode())
        finally:
            os._exit(0)
    os.close(write)
    chunks = []
    while True:
        chunk = os.read(read, 256)
        if not chunk:
            break
        chunks.append(chunk)
    os.close(read)
    os.waitpid(pid, 0)
    answer = b"".join(chunks).decode()           # a clone let through answers twice
    return "ALLOWED" if "ALLOWED" in answer else (answer or "no answer")


def main(argv=None) -> int:
    """Tries each call (``attempts``) in a child of its own and says how it was answered: a table,
    or with --json one line (``refused_all`` and each call's answer) for ./hbp check. Returns 0 when
    every one was refused, 1 when any was not, 2 on a machine whose call numbers it does not know."""
    argv = sys.argv[1:] if argv is None else argv
    nr = NUMBERS.get(platform.machine())
    if nr is None:
        print(f"no system call numbers for {platform.machine()}", file=sys.stderr)
        return 2
    results = {name: one(make) for name, make in attempts(nr).items()}
    allowed = [name for name, answer in results.items() if not answer.startswith("refused")]
    if "--json" in argv:
        print(json.dumps({"refused_all": not allowed, "results": results}))
    else:
        for name, answer in results.items():
            print(f"{name:48s} {answer}")
        print("all refused" if not allowed else f"NOT refused: {', '.join(allowed)}")
    return 0 if not allowed else 1


if __name__ == "__main__":
    sys.exit(main())
