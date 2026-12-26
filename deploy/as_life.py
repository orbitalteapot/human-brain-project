#!/usr/bin/env python3
"""Run a command as the life's account, inside the life's own sandbox (DGX Spark).

    deploy/as_life.py [OPTIONS] [--] COMMAND [ARG...]

    /srv/hbp/code/deploy/as_life.py git -C /srv/hbp/life/human-brain-project log --oneline -10
    /srv/hbp/code/deploy/as_life.py /srv/hbp/code/.venv/bin/python -m brain.research.fork deposit
    /srv/hbp/code/deploy/as_life.py --cwd /srv/hbp/code /srv/hbp/code/.venv/bin/python -m brain.research.protocol ...

Why (docs/security-review.md, H1): what the owner runs as ``hbp-life`` (forks for
researchers, live protocols with measure steps, ``fork deposit``, a fork's ``resume``, the
life pass of a withdrawal) loads what the life wrote: its pickles, its workspace, and the
code its kept changes made (its clone is the self-change gate's to write, H7: read-only to
it). Its changes themselves are the gate's to decide (``brain/guard/gatekeeper.py``), never
asked through this. ``sudo -u hbp-life`` applies none of its
service's sandbox, so nothing kept that run from the internet. This runs the command in a
transient systemd unit (``systemd-run --uid --gid --pipe --wait --collect``) with every
setting of ``hbp-life.service`` that is not about how a service starts and restarts:
``IPAddressDeny``/``IPAddressAllow`` (home addresses only), ``ProtectSystem``,
``ProtectHome``, ``ReadWritePaths``, ``InaccessiblePaths``, ``NoNewPrivileges``,
``PrivateTmp``, ``UMask``, its environment and the rest. They are read from the unit as
systemd has it (``systemctl cat``: the file and its drop-ins) each time, never written down
here, so the two cannot drift. Its standard input, output and error are your terminal's;
it exits with the command's exit code.

It runs in the life's clone (the unit's ``WorkingDirectory``) unless ``--cwd`` names
another folder: ``--cwd /srv/hbp/code`` runs your checkout's code, which the life cannot
change, as the life's account.

Where systemd is not running (it is not PID 1: no ``/run/systemd/system``) it refuses and
runs nothing. ``--no-sandbox`` then runs the command through ``sudo -u`` as before, with the
unit's user, umask, folder and environment but none of its sandbox: said on the terminal
and logged (``~/.local/state/hbp/as-life.log``, and syslog where there is one).

Only the standard library: it runs with any python3, and from the owner's checkout
(``deploy/`` is in the self-change gate's protected set).
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import pwd
import re
import secrets
import shlex
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

ACCOUNT = "hbp-life"
UNIT = "hbp-life.service"
#: Where accounts.sh installs the units: read directly when systemd cannot be asked.
UNITS = Path("/etc/systemd/system")
#: systemd's own sign that it runs this machine (sd_booted): this folder exists only then.
SYSTEMD_RUNTIME = Path("/run/systemd/system")
#: systemd-run takes --expand-environment from this version on; before it, PID 1 always
#: expands $VAR in a service's command line, so a literal $ is written $$.
EXPAND_FLAG_SINCE = 254

#: How the life's service starts, restarts and is scheduled: not its sandbox. A command run
#: once has its own command line, must not run again when it ends (Restart=always would),
#: and takes no share of the life's priority (Nice). User and Group become --uid and --gid.
NOT_FOR_A_RUN = frozenset({
    "Type", "ExecStart", "ExecStartPre", "ExecStartPost", "ExecCondition", "ExecReload", "ExecStop",
    "ExecStopPost", "Restart", "RestartSec", "RestartSteps", "RestartMaxDelaySec", "RestartMode",
    "RestartPreventExitStatus", "RestartForceExitStatus", "SuccessExitStatus", "RemainAfterExit",
    "PIDFile", "BusName", "NotifyAccess", "WatchdogSec", "TimeoutStartSec", "TimeoutSec",
    "RuntimeMaxSec", "RuntimeRandomizedExtraSec", "Nice", "User", "Group",
})

#: Exit codes of its own: a refusal (nothing ran) and a mistake in how it was called.
REFUSED, USAGE = 3, 2

#: Its options; everything after them (or after --) is the command.
_VALUED = ("--account", "--unit", "--unit-file", "--cwd")
_FLAGS = ("--no-sandbox", "--dry-run", "-h", "--help")


class Refused(Exception):
    """Nothing was run, and this says why."""


# ------------------------------------------------------------------ the unit
def service_settings(text: str) -> List[Tuple[str, str]]:
    """The ``[Service]`` settings of a unit's text (a file, or ``systemctl cat``'s file and
    drop-ins one after another), in order, as systemd reads them: comments (``#``, ``;``)
    skipped, a line ending in ``\\`` continued on the next, space around the key and the
    value taken off."""
    settings: List[Tuple[str, str]] = []
    section = ""
    pending = ""
    for raw in text.splitlines():
        line = (pending + raw).strip() if pending else raw.strip()
        pending = ""
        if not line or line.startswith(("#", ";")):
            continue
        if line.endswith("\\"):
            pending = line[:-1] + " "
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip()
            continue
        if section != "Service" or "=" not in line:
            continue
        key, value = line.split("=", 1)
        settings.append((key.strip(), value.strip()))
    if pending.strip() and section == "Service" and "=" in pending:
        key, value = pending.split("=", 1)
        settings.append((key.strip(), value.strip()))
    return settings


def read_unit(unit: str, unit_file: Optional[Path], ask_systemd: bool,
              run: Optional[Callable[..., subprocess.CompletedProcess]] = None) -> str:
    """The unit's text: ``unit_file`` and its drop-ins (``<file>.d/*.conf``) when given;
    else systemd's own view (``systemctl cat``) when ``ask_systemd``; else the file
    accounts.sh installed."""
    if unit_file is None and ask_systemd:
        systemctl = shutil.which("systemctl")
        if not systemctl:
            raise Refused("there is no systemctl here to read the life's unit from")
        done = (run or subprocess.run)([systemctl, "cat", "--no-pager", "--", unit], capture_output=True, text=True)
        if done.returncode != 0 or not done.stdout.strip():
            raise Refused(f"systemd does not know {unit} ({(done.stderr or '').strip() or 'no answer'}): "
                          f"install the units first (sudo deploy/accounts.sh --owner $USER --install-units)")
        return done.stdout
    path = Path(unit_file) if unit_file is not None else UNITS / unit
    try:
        parts = [path.read_text(encoding="utf-8")]
        drop_ins = Path(f"{path}.d")
        if drop_ins.is_dir():
            parts += [p.read_text(encoding="utf-8") for p in sorted(drop_ins.glob("*.conf"))]
    except OSError as error:
        raise Refused(f"the life's unit could not be read ({error}): give it with --unit-file") from None
    return "\n".join(parts)


def sandbox_of(settings: Sequence[Tuple[str, str]], account: str, unit: str) -> Tuple[str, str, List[Tuple[str, str]]]:
    """(user, group, the settings a run takes, in order). Refuses a unit that does not
    run as ``account``, and a setting with a specifier (``%h``): systemd expands those in
    a unit file but not in a property given to systemd-run, so the run would differ."""
    users = [v for k, v in settings if k == "User"]
    groups = [v for k, v in settings if k == "Group"]
    if not users or users[-1] != account:
        raise Refused(f"{unit} runs as {users[-1] if users else 'no named account'!r}, not {account}: "
                      f"this runs a command as the account a unit runs as, inside that unit's sandbox")
    kept = [(k, v) for k, v in settings if k not in NOT_FOR_A_RUN]
    for key, value in kept:
        if "%" in value:
            raise Refused(f"{unit} sets {key}={value}, with a specifier systemd-run would not expand: "
                          f"write it out in the unit")
    return users[-1], (groups[-1] if groups else users[-1]), kept


# ------------------------------------------------------------------ systemd here
def systemd_runs() -> bool:
    """systemd is this machine's init (PID 1): sd_booted()'s test."""
    return SYSTEMD_RUNTIME.is_dir()


def takes_expand_flag(systemd_run: str,
                      run: Optional[Callable[..., subprocess.CompletedProcess]] = None) -> bool:
    """Whether this systemd-run takes ``--expand-environment`` (systemd 254 and later)."""
    try:
        done = (run or subprocess.run)([systemd_run, "--version"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return False
    found = re.match(r"\s*systemd\s+(\d+)", done.stdout or "")
    return bool(found) and int(found.group(1)) >= EXPAND_FLAG_SINCE


def _plain_program(command: Sequence[str]) -> None:
    if not command:
        raise Refused("which command? deploy/as_life.py [OPTIONS] [--] COMMAND [ARG...]")
    if any(c in command[0] for c in "$=") or command[0].startswith("-"):
        raise Refused(f"{command[0]!r}: a program's name with $ or = in it, or starting with -, is not "
                      f"taken; give its path plainly")


def _as_root(program: List[str], sudo: Optional[str]) -> List[str]:
    return program if os.geteuid() == 0 else [sudo or "sudo", "--", *program]


def sandboxed_command(command: Sequence[str], user: str, group: str, settings: Sequence[Tuple[str, str]],
                      systemd_run: str, cwd: Optional[str] = None, expand_flag: bool = True,
                      sudo: Optional[str] = None, unit_name: str = "", owner: str = "") -> List[str]:
    """The ``systemd-run`` command line (through ``sudo`` unless this is root). Each of the
    unit's settings becomes one ``-p KEY=VALUE``, as one word: no shell ever reads it. The
    command's words are passed as words too; the one thing PID 1 would still read in them,
    ``$VAR``, is turned off (``--expand-environment=no``), or, where systemd-run is older
    than that flag, each ``$`` is written ``$$``, which PID 1 reads back as ``$``."""
    _plain_program(command)
    properties = [(k, cwd if k == "WorkingDirectory" and cwd is not None else v) for k, v in settings]
    if cwd is not None and not any(k == "WorkingDirectory" for k, _ in properties):
        properties.append(("WorkingDirectory", cwd))
    words = list(command) if expand_flag else [command[0]] + [w.replace("$", "$$") for w in command[1:]]
    line = [systemd_run, f"--uid={user}", f"--gid={group}", "--pipe", "--wait", "--collect",
            "--service-type=exec"]
    if unit_name:
        line.append(f"--unit={unit_name}")
    # No arguments in the description: every local account can read it (systemctl), and an
    # argument may be a person's name.
    line.append(f"--description={user}: a command {owner or 'the owner'} ran through deploy/as_life.py")
    if expand_flag:
        line.append("--expand-environment=no")
    for key, value in properties:
        line += ["-p", f"{key}={value}"]
    return _as_root(line + ["--", *words], sudo)


def unsandboxed_command(command: Sequence[str], account: str, settings: Sequence[Tuple[str, str]],
                        cwd: Optional[str] = None, sudo: Optional[str] = None) -> Tuple[List[str], str]:
    """``sudo -u ACCOUNT`` as before, with the unit's umask, folder and ``Environment`` (not
    its sandbox, nor its ``EnvironmentFile``, which only the life's account reads). The
    shell's script is fixed; the folder, the assignments and the command reach it as
    arguments, never as script. (the command line, the folder it runs in)"""
    _plain_program(command)
    try:
        home = pwd.getpwnam(account).pw_dir
    except KeyError:
        raise Refused(f"there is no account {account} here") from None
    assignments: List[str] = []
    umask, workdir = "0077", ""
    for key, value in settings:
        if key == "Environment":
            assignments += [a for a in shlex.split(value) if re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", a)]
        elif key == "UMask" and re.fullmatch(r"0?[0-7]{3,4}", value):
            umask = value
        elif key == "WorkingDirectory":
            workdir = value.lstrip("-")
    if not any(a.startswith("HOME=") for a in assignments):
        assignments.insert(0, f"HOME={home}")
    workdir = cwd or (home if workdir in ("", "~") else workdir)
    script = 'umask "$1" && cd -- "$2" && shift 2 && exec env "$@"'
    line = ["sh", "-c", script, "as-life", umask, workdir, *assignments, *command]
    if pwd.getpwuid(os.geteuid()).pw_name != account:
        line = [sudo or "sudo", "-u", account, "--", *line]
    return line, workdir


# ------------------------------------------------------------------ said and logged
def _who() -> str:
    try:
        return os.environ.get("SUDO_USER") or pwd.getpwuid(os.getuid()).pw_name
    except KeyError:
        return f"uid {os.getuid()}"


def _what(command: Sequence[str]) -> str:
    """The program, and the module or script it runs; the other words are left out of the
    log: one may be a person's name (``enrol_owner.py --name``), which forgetting would not
    reach there."""
    words = [command[0]]
    rest = list(command[1:])
    if rest[:1] == ["-m"] and len(rest) > 1:            # python -m MODULE (not git commit -m TEXT)
        words += rest[:2]
    elif rest and rest[0].endswith(".py"):
        words.append(rest[0])
    others = len(command) - len(words)
    return " ".join(words) + (f" (and {others} more argument{'s' if others != 1 else ''})" if others else "")


def log_path() -> Path:
    """Where a run without the sandbox is logged: the caller's own
    ~/.local/state/hbp/as-life.log (under ``XDG_STATE_HOME`` when that is set)."""
    state = os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    return Path(state) / "hbp" / "as-life.log"


def log_unsandboxed(account: str, workdir: str, command: Sequence[str], why: str) -> Path:
    """One line, in the caller's own log (0600) and in syslog where there is one."""
    when = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    line = (f"{when} {_who()} ran a command as {account} WITHOUT its sandbox (--no-sandbox; {why}), "
            f"in {workdir}: {_what(command)}")
    path = log_path()
    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as out:
            out.write(line + "\n")
    except OSError as error:
        print(f"as_life: the warning could not be logged in {path}: {error}", file=sys.stderr)
    try:
        import syslog

        syslog.openlog("hbp-as-life", 0, syslog.LOG_AUTH)
        syslog.syslog(syslog.LOG_WARNING, line)
        syslog.closelog()
    except (ImportError, OSError):
        pass
    return path


# ------------------------------------------------------------------ running it
def _split(argv: Sequence[str]) -> Tuple[List[str], List[str]]:
    """Its own options, and the command after them (after the first word that is not one
    of its options, or after --)."""
    argv = list(argv)
    i = 0
    while i < len(argv):
        word = argv[i]
        if word == "--":
            return argv[:i], argv[i + 1:]
        name = word.split("=", 1)[0]
        if name in _VALUED:
            i += 1 if "=" in word else 2
        elif word in _FLAGS:
            i += 1
        else:
            break
    return argv[:i], argv[i:]


def _parser() -> argparse.ArgumentParser:
    """Its own options; ``_split`` has already taken the command off after them."""
    parser = argparse.ArgumentParser(
        prog="deploy/as_life.py", usage="deploy/as_life.py [OPTIONS] [--] COMMAND [ARG...]",
        description="Run a command as the life's account inside its service's sandbox (a transient "
                    "systemd unit with hbp-life.service's own settings; docs/security-review.md, H1).")
    parser.add_argument("--account", default=ACCOUNT, help="the account (default %(default)s); the unit "
                                                           "must run as it")
    parser.add_argument("--unit", default=UNIT, help="the unit whose sandbox it takes (default %(default)s)")
    parser.add_argument("--unit-file", type=Path, default=None,
                        help="read the unit from this file (and its .d/*.conf) instead of asking systemd")
    parser.add_argument("--cwd", default=None,
                        help="run in this folder instead of the unit's WorkingDirectory (the life's "
                             "clone): /srv/hbp/code runs your checkout's code")
    parser.add_argument("--no-sandbox", action="store_true",
                        help="where systemd does not run: through sudo -u as before, without the sandbox "
                             "(the internet open to it); said and logged")
    parser.add_argument("--dry-run", action="store_true", help="print the command line it would run; run nothing")
    return parser


def _stop_after_interrupt(unit_name: str, sudo: Optional[str]) -> None:
    """Ctrl-C reached systemd-run, which may stop waiting and leave the run going: stop its
    unit (KillSignal and TimeoutStopSec are the life's: SIGINT, a while to save)."""
    systemctl = shutil.which("systemctl")
    if not systemctl:
        return
    print(f"as_life: interrupted; stopping {unit_name}", file=sys.stderr)
    subprocess.call(_as_root([systemctl, "stop", "--", unit_name], sudo), stderr=subprocess.DEVNULL)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Runs the command as the life's account and returns its exit code: in a transient systemd
    unit with the sandbox of ``--unit``, or, with --no-sandbox, through ``sudo -u`` without it (said
    on the terminal and logged). A refusal runs nothing and returns ``REFUSED`` (``USAGE`` when no
    command was given). After Ctrl-C it makes sure the run's unit is stopped too."""
    options, command = _split(sys.argv[1:] if argv is None else argv)
    parser = _parser()
    args = parser.parse_args(options)
    sudo = shutil.which("sudo")
    cwd = str(Path(args.cwd).absolute()) if args.cwd else None
    try:
        _plain_program(command)
        if args.no_sandbox:
            settings = service_settings(read_unit(args.unit, args.unit_file, ask_systemd=False))
            sandbox_of(settings, args.account, args.unit)          # the unit runs as that account
            line, workdir = unsandboxed_command(command, args.account, settings, cwd=cwd, sudo=sudo)
            why = "systemd is not running here" if not systemd_runs() else "asked for although systemd runs here"
            if args.dry_run:
                print(shlex.join(line))
                return 0
            print(f"as_life: WARNING: running as {args.account} WITHOUT its sandbox (--no-sandbox): the "
                  f"internet, new privileges and whatever the files' modes allow are open to this run, and "
                  f"what it runs may be the life's own code (docs/security-review.md, H1). Run it only while "
                  f"you watch.", file=sys.stderr)
            path = log_unsandboxed(args.account, workdir, command, why)
            print(f"as_life: logged in {path}", file=sys.stderr)
            return subprocess.call(line)
        if not systemd_runs() and not args.dry_run:
            raise Refused(f"systemd is not running this machine (it is not PID 1: no {SYSTEMD_RUNTIME}), so "
                          f"the life's sandbox (home addresses only, no home folders, {args.unit}'s settings) "
                          f"cannot be applied. Nothing was run. Run it on the Spark, where systemd runs the "
                          f"life; or, knowing it then runs uncontained, with --no-sandbox")
        systemd_run = shutil.which("systemd-run")
        if not systemd_run:
            raise Refused("there is no systemd-run here: the life's sandbox cannot be applied. Nothing was run")
        settings = service_settings(read_unit(args.unit, args.unit_file, ask_systemd=systemd_runs()))
        user, group, kept = sandbox_of(settings, args.account, args.unit)
        unit_name = f"hbp-as-life-{os.getpid()}-{secrets.token_hex(3)}.service"
        line = sandboxed_command(command, user, group, kept, systemd_run, cwd=cwd,
                                 expand_flag=takes_expand_flag(systemd_run), sudo=sudo,
                                 unit_name=unit_name, owner=_who())
    except Refused as refusal:
        print(f"as_life: refused: {refusal}", file=sys.stderr)
        return REFUSED if command else USAGE
    if args.dry_run:
        print(shlex.join(line))
        if not systemd_runs():
            print("as_life: (systemd is not running here: it would refuse)", file=sys.stderr)
        return 0
    # Ctrl-C goes to systemd-run too (one process group); here it only marks that it came,
    # so this waits for systemd-run to end and then makes sure the run's unit ends as well.
    interrupted: List[int] = []
    try:
        previous = signal.signal(signal.SIGINT, lambda number, frame: interrupted.append(number))
    except ValueError:                          # not the main thread: Ctrl-C is not ours to see
        previous = None
    try:
        code = subprocess.call(line)
    finally:
        if previous is not None:
            signal.signal(signal.SIGINT, previous)
    if interrupted:
        _stop_after_interrupt(unit_name, sudo)
        return code or 130
    return code


if __name__ == "__main__":
    sys.exit(main())
