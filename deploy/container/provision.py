"""Folders, owners, modes, tokens and keys in the volumes: what deploy/accounts.sh did for the
accounts, done for the containers (./hbp up runs it first, every time; it is idempotent).

    provision.py spark | gateway | world | gpu     (as root, in the image, the volumes mounted)

It runs as root with only the capabilities to give files their owners, and no network. What
is inside a role's own folder is written as that role's account (``setpriv``), never as root,
so a link the life planted in its folder is never followed by root (as accounts.sh used
``runuser``). The owner's own copies of the tokens go to the owner's settings folder
(``/hbp-config``, ~/.config/hbp on the host), owner-only and the owner's.

Accounts (deploy/container/Dockerfile): hbp-life 10001, hbp-record 10002 (group
hbp-research 10100), hbp-web 10003, hbp-page 10004, hbp-gate 10005, hbp-code-relay 10006,
hbp-code-writer 10007, hbp-selfchange 10008, hbp-world 10010, hbp-host 10011, hbp-people 10012,
hbp-library 10013; SearXNG's own 977. The owner: HBP_OWNER_UID.

**The life's code is not the life's to write** (docs/self-change.md, "The gate's own process").
Its home (/srv/hbp/life) is root's (0751): the life cannot rename or replace what is in it. Its
clone of the code there is made as hbp-selfchange, the self-change gate's account, which alone
may write it (umask 022: the life reads it). The folders in the clone the life writes (``DATA``)
and .config, .brain, .cache, day-frames and logs in its home are the life's own.
"""

from __future__ import annotations

import os
import secrets
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Sequence

LIFE, RECORD, WEB, PAGE, GATE, WORLD, HOST, PEOPLE = 10001, 10002, 10003, 10004, 10005, 10010, 10011, 10012
CODE_RELAY, CODE_WRITER, SELFCHANGE = 10006, 10007, 10008
RESEARCH, SEARXNG = 10100, 977
CONFIG = Path("/hbp-config")
CODE = Path("/opt/hbp/code")
OWNER = int(os.environ.get("HBP_OWNER_UID") or 0)

LIFE_HOME = Path("/srv/hbp/life")
LIFE_REPO = LIFE_HOME / "human-brain-project"
#: The folders in its clone the life writes (brain/guard/gatekeeper.py DATA_FOLDERS: data, never
#: code, all protected from self-change), all its alone to read; and its own in its home.
DATA = ("checkpoints", "workspace", "corpora", "research", "experiments")
#: Its own in its home: its settings, its devices' keys, its caches (its day's raw frames among
#: them), what it saw (day-frames: kept for good, docs/data.md) and its own output (logs: a file
#: a day, deploy/container/keep_log.py).
HOME_OWN = (".config", ".brain", ".cache", "day-frames", "logs")
RECORD_ROOT = Path("/srv/hbp/research")
RECORD_HOME = Path("/srv/hbp/record")


def say(text: str) -> None:
    """One line of provisioning's log."""
    print(f"[provision] {text}", flush=True)


def new_token() -> str:
    """A new random token: 48 hexadecimal characters (24 bytes)."""
    return secrets.token_hex(24)


def as_user(uid: int, gid: int, argv: Sequence[str], data: Optional[str] = None,
            groups: Sequence[int] = (), umask: str = "077") -> subprocess.CompletedProcess:
    """``argv`` as that account (no capabilities, umask 077 unless given), never as root."""
    group_args = ["--groups", ",".join(str(g) for g in groups)] if groups else ["--clear-groups"]
    command = ["setpriv", f"--reuid={uid}", f"--regid={gid}", *group_args, "--inh-caps=-all", "--",
               "sh", "-c", f'umask {umask}; exec "$@"', "sh", *argv]
    done = subprocess.run(command, input=data, text=True, capture_output=True,
                          env={"PATH": os.environ["PATH"], "HOME": "/tmp", "LANG": "C.UTF-8"})
    if done.returncode != 0:
        raise SystemExit(f"[provision] as uid {uid}: {' '.join(argv)}: {done.stderr.strip() or done.stdout.strip()}")
    return done


def write_as(uid: int, gid: int, path: Path, text: str, mode: int) -> None:
    """``path`` written by that account: a new file moved into place (never through a link)."""
    as_user(uid, gid, ["sh", "-c", 'tmp="$1.new.$$"; rm -f "$tmp"; cat > "$tmp" && chmod "$2" "$tmp" && mv -f "$tmp" "$1"',
                       "sh", str(path), f"{mode:o}"], data=text)


def read_as(uid: int, gid: int, path: Path) -> str:
    """``path``'s text as that account reads it (so root never follows a link the account
    planted), or "" when it cannot."""
    done = subprocess.run(["setpriv", f"--reuid={uid}", f"--regid={gid}", "--clear-groups", "--inh-caps=-all",
                           "--", "cat", str(path)], capture_output=True, text=True)
    return done.stdout if done.returncode == 0 else ""


def root_dir(path: Path, uid: int, gid: int, mode: int) -> None:
    """A volume's own folder (the mount point), or a folder in a folder root or the gate's account
    owns, with its owner and mode; never through a link (one there is refused)."""
    if path.is_symlink():
        raise SystemExit(f"[provision] {path} is a link, not a folder: not followed")
    path.mkdir(parents=True, exist_ok=True)
    os.lchown(path, uid, gid)
    os.chmod(path, mode)


def root_file(path: Path, text: str, uid: int, gid: int, mode: int) -> None:
    """A file in a folder only root writes (web-config, search-config)."""
    tmp = path.with_name(path.name + ".new")
    if tmp.is_symlink() or tmp.exists():
        tmp.unlink()
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(fd, "w") as handle:
        handle.write(text)
    os.chown(tmp, uid, gid)
    os.chmod(tmp, mode)
    os.replace(tmp, path)


def token_in(text: str) -> str:
    """The token a file's text holds (one line of 32 characters or more), else ""."""
    value = (text or "").strip()
    return value if len(value) >= 32 and "\n" not in value else ""


def owner_file(name: str) -> Path:
    """``name`` in the owner's settings folder as mounted here (``CONFIG``)."""
    return CONFIG / name


def read_owner(name: str) -> str:
    """The owner's copy of ``name`` (never through a link), or "" when there is none."""
    path = owner_file(name)
    if path.is_symlink() or not path.is_file():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


def write_owner(name: str, text: str, mode: int = 0o600) -> None:
    """The owner's own copy, in the owner's settings folder (the host's ~/.config/hbp)."""
    if not OWNER:
        raise SystemExit("[provision] HBP_OWNER_UID is not set (./hbp setup)")
    as_user(OWNER, OWNER, ["sh", "-c", 'tmp="$1.new.$$"; rm -f "$tmp"; cat > "$tmp" && chmod "$2" "$tmp" && mv -f "$tmp" "$1"',
                           "sh", str(owner_file(name)), f"{mode:o}"], data=text)


# ------------------------------------------------------------------ the Spark
def life_home() -> None:
    """The life's home and its code: the home root's (0751: the life reads it and cannot rename or
    replace its clone; the gate's account may pass through), its own folders there; its clone of
    this image's code, made as the self-change gate's account (umask 022: the life reads it, and
    only the gate writes it); the folders in the clone the life writes (``DATA``), its own. The
    gate's own state and its socket's folders."""
    root_dir(LIFE_HOME, 0, LIFE, 0o751)
    for own in HOME_OWN:
        root_dir(LIFE_HOME / own, LIFE, LIFE, 0o700)
    as_user(LIFE, LIFE, ["mkdir", "-p", str(LIFE_HOME / ".config/hbp")])
    as_user(LIFE, LIFE, ["chmod", "0700", str(LIFE_HOME / ".config/hbp")])
    if not (LIFE_REPO / ".git").is_dir():
        root_dir(LIFE_REPO, SELFCHANGE, SELFCHANGE, 0o755)
        say(f"the life's own clone of the code, the self-change gate's to write: {LIFE_REPO}")
        as_user(SELFCHANGE, SELFCHANGE, ["git", "clone", "--quiet", "--no-local", str(CODE), str(LIFE_REPO)],
                umask="022")
    for part in DATA:
        root_dir(LIFE_REPO / part, LIFE, LIFE, 0o700)
    if os.path.ismount("/var/lib/hbp-selfchange"):
        root_dir(Path("/var/lib/hbp-selfchange"), SELFCHANGE, SELFCHANGE, 0o700)
    if os.path.ismount("/run/hbp-selfchange"):
        root_dir(Path("/run/hbp-selfchange"), SELFCHANGE, SELFCHANGE, 0o755)


def spark() -> None:
    """The Spark's volumes. The life's home and its clone of the code (``life_home``: the clone the
    self-change gate's to write, its folders the life's); an
    earlier checkout's data, copied only into empty places; the record's owners and modes; the research
    and page tokens (each kept, else made) with the owner's and the life's copies; the world-being
    token given to the life (an admin token there taken back); the record's anchor key and its ssh
    settings for the door's relay; its computer's gateway (or relay) settings and the code relay's."""
    # The volumes' own folders (the life's home: life_home, below).
    root_dir(RECORD_ROOT, RECORD, RESEARCH, 0o2750)
    root_dir(RECORD_HOME, RECORD, RESEARCH, 0o750)
    root_dir(Path("/run/hbp-record"), RECORD, RESEARCH, 0o755)
    # Its computer's way out: the gateway's socket, settings and audit log (here the gateway's own,
    # or the web relay's when the gateway runs on another PC), the names it strips.
    web_folders()
    root_dir(Path("/run/hbp-web-names"), RECORD, WEB, 0o750)
    root_dir(Path("/srv/hbp/models"), 0, 0, 0o755)
    # The gate container's (with the gate's sandbox: compose.selfchange.yaml mounts them here):
    # the stage is the self-change gate's process's to write and the gate container's group's to
    # read (setgid: what is put there is the gate's group's); the socket's folder is the gate
    # container's.
    if os.path.ismount("/srv/hbp/gate-stage"):
        root_dir(Path("/srv/hbp/gate-stage"), SELFCHANGE, GATE, 0o750)
        # setgid by its owner, with the gate's group: root here has no CAP_FSETID, and the kernel
        # drops the bit from a chmod by anyone outside the folder's group.
        as_user(SELFCHANGE, SELFCHANGE, ["chmod", "2750", "/srv/hbp/gate-stage"], groups=[GATE])
    if os.path.ismount("/run/hbp-gate"):
        root_dir(Path("/run/hbp-gate"), GATE, GATE, 0o755)
    if os.path.ismount("/run/hbp-advisor"):     # the life's word that its advisor yields for a night
        root_dir(Path("/run/hbp-advisor"), LIFE, LIFE, 0o755)
    if os.path.ismount("/run/hbp-robot"):       # the robot role's socket: the owner's to serve
        owner = int(os.environ.get("HBP_OWNER_UID") or 0)
        root_dir(Path("/run/hbp-robot"), owner, owner, 0o755)

    # The life's home and its own clone of the code: the self-change gate's process commits its
    # self-changes there, and the owner's changes come in as merges (./hbp update); the life
    # cannot write it.
    life_home()

    # An earlier checkout's data, when a folder is mounted at /hbp-from (by hand: no ./hbp
    # command mounts one): copied only into empty places.
    source = Path("/hbp-from")
    if source.is_dir():
        for part, target, who in (("checkpoints", LIFE_REPO / "checkpoints", (LIFE, LIFE)),
                                  ("workspace", LIFE_REPO / "workspace", (LIFE, LIFE)),
                                  ("corpora", LIFE_REPO / "corpora", (LIFE, LIFE)),
                                  ("research", RECORD_ROOT, (RECORD, RESEARCH))):
            if not (source / part).is_dir():
                continue
            if any(p.name not in (".token", ".page-token", "anchors.jsonl", "verified.jsonl")
                   for p in target.iterdir()):
                say(f"kept {target} as it is ({part} not copied over it)")
                continue
            say(f"copying {part} into {target}")
            subprocess.run(["cp", "-a", "--no-preserve=ownership", f"{source / part}/.", f"{target}/"], check=True)
            subprocess.run(["chown", "-R", "-h", f"{who[0]}:{who[1]}", str(target)], check=True)

    # The record: the writer's account owns it, its readers' group reads it; the visitors'
    # join tokens stay the record account's alone (deploy/record-modes.sh, as accounts.sh).
    subprocess.run(["chown", "-R", "-h", f"{RECORD}:{RESEARCH}", str(RECORD_ROOT)], check=True)
    as_user(RECORD, RESEARCH, ["touch", str(RECORD_ROOT / "anchors.jsonl"), str(RECORD_ROOT / "verified.jsonl")])
    modes = (CODE / "deploy" / "record-modes.sh").read_text()
    as_user(RECORD, RESEARCH, ["sh", "-s", "--", str(RECORD_ROOT)], data=modes)

    # The research token: one value, two copies (the record's, which its readers' group reads;
    # the life's own, which its research API answers with).
    token = (token_in(read_as(RECORD, RESEARCH, RECORD_ROOT / ".token"))
             or token_in(read_as(LIFE, LIFE, LIFE_REPO / "research" / ".token")) or new_token())
    write_as(RECORD, RESEARCH, RECORD_ROOT / ".token", token + "\n", 0o640)
    write_as(LIFE, LIFE, LIFE_REPO / "research" / ".token", token + "\n", 0o600)

    # The owner's page token: the owner's copy and the life's own.
    page = (token_in(read_owner("page-token"))
            or token_in(read_as(LIFE, LIFE, LIFE_REPO / "research" / ".page-token")) or new_token())
    write_owner("page-token", page + "\n")
    write_as(LIFE, LIFE, LIFE_REPO / "research" / ".page-token", page + "\n", 0o600)

    # The world's being token: what the life joins its world with, its only key to it. The
    # admin token stays the owner's (a copy here is taken back).
    being = token_in(read_owner("world-being-token"))
    if being:
        write_as(LIFE, LIFE, LIFE_HOME / ".config/hbp/world-being-token", being + "\n", 0o600)
    else:
        say("NOTE: no world-being-token in ~/.config/hbp yet: copy the world PC's there "
            "(./hbp setup spark --being-token-file FILE); the life cannot join its world without it")
    as_user(LIFE, LIFE, ["rm", "-f", str(LIFE_HOME / ".config/hbp/world-admin-token")])
    devices = read_owner("devices.json")
    if devices.strip():
        write_as(LIFE, LIFE, LIFE_HOME / ".brain" / "devices.json", devices, 0o600)

    # The anchor key (the record's alone) and how it reaches the anchors' machine: through
    # the door's relay, "anchors" port 47422 on the record network's gateway.
    as_user(RECORD, RESEARCH, ["mkdir", "-p", str(RECORD_HOME / ".ssh")])
    as_user(RECORD, RESEARCH, ["chmod", "0700", str(RECORD_HOME / ".ssh")])
    key = RECORD_HOME / ".ssh" / "hbp-anchor"
    if not key.exists():
        as_user(RECORD, RESEARCH, ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C",
                                   "hbp-record@spark anchors", "-f", str(key)])
        say("made the anchor key")
    port = os.environ.get("HBP_ANCHOR_RELAY_PORT", "47422")
    write_as(RECORD, RESEARCH, RECORD_HOME / ".ssh" / "config",
             "# The anchors' machine, through the door's relay on the record network (./hbp).\n"
             f"Host anchors\n    Port {port}\n    IdentityFile {key}\n    IdentitiesOnly yes\n"
             f"    UserKnownHostsFile {RECORD_HOME}/.ssh/known_hosts\n", 0o600)
    public = read_as(RECORD, RESEARCH, key.with_suffix(".pub"))
    if public.strip():
        write_owner("anchor-key.pub", public, 0o644)

    web_files()
    code_relay()
    say("spark: done (the life's clone, the record's modes, the tokens, the anchor key, its computer's "
        "settings, its code relay's)")


# ------------------------------------------------------------------ its computer's gateway
#: What the gateway (or, on the Spark, the web relay) reads from the owner's settings: root's,
#: its group's to read, never its to change. gateway.key: the pre-shared key between the
#: Spark's relay and the gateway PC (./hbp pair gateway; ./hbp setup gateway --join CODE).
WEB_FILES = ("web-gateway.toml", "web-names.txt", "web-blocklist.txt", "gateway.key")


def web_folders() -> None:
    """The gateway's (or the web relay's) folders: its socket's, its audit log's (its own), and
    its settings' (root's, its group's to read)."""
    root_dir(Path("/run/hbp-web"), WEB, WEB, 0o755)
    root_dir(Path("/var/lib/hbp-web"), WEB, WEB, 0o750)
    root_dir(Path("/etc/hbp-web"), 0, WEB, 0o750)


def web_files() -> None:
    """The gateway's settings from the owner's copies (``WEB_FILES``), root's and its group's to
    read; without a gateway key from the owner, none here either."""
    for name in WEB_FILES:
        path = Path("/etc/hbp-web") / name
        text = read_owner(name)
        if text or name != "gateway.key":
            root_file(path, text, 0, WEB, 0o640)
        elif path.exists() or path.is_symlink():
            path.unlink()                       # no key on file: none here either


def gateway() -> None:
    """The gateway's machine (the gateway PC, or the Spark on one machine): its folders and
    settings, and the house's SearXNG with a secret key of its own (kept)."""
    web_folders()
    root_dir(Path("/etc/hbp-searxng"), 0, SEARXNG, 0o750)
    root_dir(Path("/run/hbp-searxng"), SEARXNG, SEARXNG, 0o750)
    web_files()
    settings = Path("/etc/hbp-searxng/settings.yml")
    old = settings.read_text() if settings.is_file() and not settings.is_symlink() else ""
    secret = ""
    for line in old.splitlines():
        if line.strip().startswith("secret_key:"):
            secret = line.split(":", 1)[1].strip().strip('"')
    if len(secret) < 32:
        secret = secrets.token_hex(32)
    template = (CODE / "deploy" / "searxng" / "settings.yml").read_text()
    root_file(settings, template.replace("REPLACED-BY-INSTALL", secret), 0, SEARXNG, 0o640)
    code_writer()
    say("gateway: done (its settings, its key, SearXNG's settings, the code writer's)")


# ------------------------------------------------------------------ the writer of its code changes
def _owned(folder: Path, name: str, uid: int, gid: int, mode: int, text: str) -> None:
    """``name`` in a folder only root writes, from the owner's copy; none there when the owner
    has none (a key removed at setup is removed here too)."""
    path = folder / name
    if text:
        root_file(path, text, uid, gid, mode)
    elif path.exists() or path.is_symlink():
        path.unlink()


def code_relay() -> None:
    """The Spark's code relay (world/code_relay.py): its socket's folder (the life connects there),
    its ledger, and its settings: code-relay.toml, the pairing key it shares with the gateway PC
    and the owner's names (root's, its group's to read). Never an API key."""
    if not os.path.ismount("/etc/hbp-code-relay"):
        return
    root_dir(Path("/run/hbp-code"), CODE_RELAY, CODE_RELAY, 0o755)
    root_dir(Path("/var/lib/hbp-code-relay"), CODE_RELAY, CODE_RELAY, 0o750)
    folder = Path("/etc/hbp-code-relay")
    root_dir(folder, 0, CODE_RELAY, 0o750)
    settings = read_owner("code-relay.toml")
    for name in ("code-relay.toml", "gateway.key", "web-names.txt"):
        _owned(folder, name, 0, CODE_RELAY, 0o640, read_owner(name) if settings else "")


def code_writer() -> None:
    """The gateway's machine's code writer (world/code_writer.py): its settings, the owner's API
    key (its account's alone, 0600) and, on the gateway PC, the pairing key; its ledger and log;
    the socket's folder a relay on this machine reaches it by. Without code-writer.toml (the owner
    has none, or removed it): no key here either."""
    if not os.path.ismount("/etc/hbp-code-writer"):
        return
    folder = Path("/etc/hbp-code-writer")
    root_dir(folder, 0, CODE_WRITER, 0o750)
    root_dir(Path("/var/lib/hbp-code-writer"), CODE_WRITER, CODE_WRITER, 0o750)
    root_dir(Path("/run/hbp-code-link"), CODE_WRITER, CODE_RELAY, 0o750)
    settings = read_owner("code-writer.toml")
    _owned(folder, "code-writer.toml", 0, CODE_WRITER, 0o640, settings)
    _owned(folder, "code-writer.key", CODE_WRITER, CODE_WRITER, 0o600, read_owner("code-writer.key") if settings else "")
    _owned(folder, "gateway.key", 0, CODE_WRITER, 0o640, read_owner("gateway.key") if settings else "")


# ------------------------------------------------------------------ the world PC
def world() -> None:
    """The world PC's volumes: the world's home and the assets' and the person-runner's folders;
    its admin and being tokens (each kept, else made) with the owner's copies; the admin token for the
    person-runner; the visitors file and the household from the owner's settings."""
    home = Path("/srv/hbp/world")
    root_dir(home, WORLD, WORLD, 0o750)
    root_dir(Path("/srv/hbp/world-assets"), 0, 0, 0o755)
    root_dir(Path("/srv/hbp/people"), PEOPLE, PEOPLE, 0o700)
    as_user(WORLD, WORLD, ["mkdir", "-p", str(home / "godot-import")])
    # Its admin token (the owner's: scenarios, the remote, the embodied measures) and its being
    # token (the life's), each kept by the world and copied to the owner (~/.config/hbp).
    for name, own in (("world-admin-token", "admin-token"), ("world-being-token", "being-token")):
        value = (token_in(read_owner(name)) or token_in(read_as(WORLD, WORLD, home / own)) or new_token())
        write_as(WORLD, WORLD, home / own, value + "\n", 0o600)
        write_owner(name, value + "\n")
    admin = token_in(read_owner("world-admin-token"))
    # The person-runner hosts people with the admin token, as on the world PC before.
    write_as(PEOPLE, PEOPLE, Path("/srv/hbp/people/admin-token"), admin + "\n", 0o600)
    for name, mode in (("visitors.json", 0o640), ("household.json", 0o640)):
        text = read_owner(name)
        if text.strip():
            write_as(WORLD, WORLD, home / name, text, mode)
            if name == "household.json":
                write_as(PEOPLE, PEOPLE, Path("/srv/hbp/people/household.json"), text, 0o600)
    say("world: done (its tokens, the visitors file, the household)")


# ------------------------------------------------------------------ the GPU PC
def gpu() -> None:
    """The GPU PC's volumes: the hosts' home (theirs alone) and the models' folder."""
    root_dir(Path("/srv/hbp/host"), HOST, HOST, 0o700)
    root_dir(Path("/srv/hbp/models"), 0, 0, 0o755)
    say("gpu: done")


def main(argv: List[str]) -> int:
    """Provisions each role named in ``argv``, in order; the usage and 2 without one."""
    roles = argv or []
    if not roles:
        print(__doc__)
        return 2
    for role in roles:
        {"spark": spark, "gateway": gateway, "world": world, "gpu": gpu}[role]()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
