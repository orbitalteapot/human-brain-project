"""The containers, for real (docs/setup.md): run only with HBP_DOCKER_TESTS=1 and a Docker
daemon (DOCKER_HOST, or the default socket). One machine plays every role, as `./hbp setup
all` makes it: the CPU images, the tiny brain (``--preset cpu``) and the reference world (the
Godot world in its own container is the second test), then the anchors' machine beside it.

What it shows, end to end:

* the life lives and talks: its owner joins the world and names it, and it answers in the
  world under its new name;
* the writer records what it lives, and the chain verifies;
* the life's page answers a client on the home network through the door, and refuses one
  off it, one in Docker's own ranges, and the host reaching past the door; a header a
  client sends does not change who it is;
* the boundaries: the life cannot reach the internet, see the record or change the image's
  code; it holds its being token only; the writer reads each peer's account across
  containers (SO_PEERCRED: the life's and the owner's may write, another is refused); the
  gateway refuses private addresses and its firewall refuses the house; the daily anchor
  reaches the anchors' sshd through the door, whose forced command takes an anchor line
  and nothing else;
* ./hbp check is green on the boundaries.

The images are built when they are missing (or HBP_DOCKER_BUILD=1): `./hbp build --cpu`,
with HBP_DOCKER_CA (a CA file) for a proxy that inspects TLS and HBP_DOCKER_TORCH_INDEX
(``pypi`` where PyTorch's own index cannot be reached). Everything the test makes it
removes: its containers, networks and volumes (project ``hbpit``)."""

from __future__ import annotations

import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(os.environ.get("HBP_DOCKER_TESTS") != "1" or shutil.which("docker") is None,
                                reason="the containers are tested with HBP_DOCKER_TESTS=1 and Docker")
PROJECT = "hbpit"
LAN = "192.168.77.0/24"                     # a stand-in for a PC on the home network (made after up)


def _docker(*argv, check=True, timeout=600, input=None):
    done = subprocess.run(["docker", *argv], capture_output=True, text=True, timeout=timeout, input=input)
    if check and done.returncode != 0:
        raise AssertionError(f"docker {' '.join(argv[:4])}: {done.stderr[-2000:]}")
    return done


class Stack:
    def __init__(self, home: Path):
        self.home = home
        self.env = dict(os.environ, HBP_HOME=str(home))

    def hbp(self, *argv, check=True, timeout=1800, input=None) -> subprocess.CompletedProcess:
        done = subprocess.run([sys.executable, str(REPO / "hbp"), *argv], env=self.env, capture_output=True,
                              text=True, timeout=timeout, input=input)
        if check and done.returncode != 0:
            raise AssertionError(f"./hbp {' '.join(argv)}: {done.returncode}\n{done.stdout[-3000:]}\n{done.stderr[-3000:]}")
        return done

    def compose(self, *argv, check=True, timeout=300):
        return self.hbp("compose", *argv, check=check, timeout=timeout)

    def exec(self, service, *command, check=False):
        return self.compose("exec", "-T", service, *command, check=check)

    def owner(self, *command, live=False, check=False):
        return self.hbp("owner", *(["--live"] if live else []), "--", *command, check=check)

    def cfg(self) -> dict:
        return json.loads((self.home / "hbp.json").read_text())

    def ip(self, net: str, host: int) -> str:
        import ipaddress

        return str(ipaddress.ip_network(self.cfg()["nets"][net]).network_address + host)


def _status(url: str, headers=None, timeout=10.0):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(urllib.request.Request(url, headers=headers or {}), timeout=timeout) as answer:
            return answer.status, answer.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode("utf-8", "replace")
    except OSError as error:
        return None, str(error)


def _wait(predicate, seconds: float, what: str, every: float = 3.0):
    deadline = time.monotonic() + seconds
    last = None
    while time.monotonic() < deadline:
        last = predicate()
        if last:
            return last
        time.sleep(every)
    raise AssertionError(f"waited {seconds:.0f} s for {what}: {last!r}")


def _images(stack: Stack, roles=("spark", "world")):
    missing = [i for i in ("hbp:cpu", "hbp-world:cpu") if _docker("image", "inspect", i, check=False).returncode]
    if missing or os.environ.get("HBP_DOCKER_BUILD") == "1":
        extra = []
        if os.environ.get("HBP_DOCKER_CA"):
            extra += ["--ca-file", os.environ["HBP_DOCKER_CA"]]
        for role in roles:
            stack.hbp("build", "--cpu", "--role", role, *extra, timeout=7200)
    if _docker("image", "inspect", "hbp-anchors:local", check=False).returncode or os.environ.get("HBP_DOCKER_BUILD") == "1":
        stack.hbp("build", "--role", "anchors", timeout=1800)


def _night_far_away() -> str:
    """A night window twelve hours from now by the house's clock, so the life is awake."""
    sys.path.insert(0, str(REPO))
    from world.locale import load_locale

    start = load_locale().now() + dt.timedelta(hours=12)
    end = start + dt.timedelta(hours=1)
    return f"{start:%H:%M}-{end:%H:%M}"


@pytest.fixture(scope="module")
def stack(tmp_path_factory):
    home = tmp_path_factory.mktemp("hbp-home")
    stack = Stack(home)
    uid = os.getuid() or 1000
    torch_index = os.environ.get("HBP_DOCKER_TORCH_INDEX", "")
    stack.hbp("setup", "all", "--yes", "--no-build", "--cpu", "--project", PROJECT, "--owner-name", "Kari Nordmann",
              "--owner-uid", f"{uid}:{uid}", "--world-kind", "reference", "--preset", "cpu",
              "--modalities", "text,scene", "--anchors", "127.0.0.1:2222", "--asr-args=--stand-in",
              "--life-args", f"--accelerated-days 0 --fast --self-change propose --window {_night_far_away()}",
              *(["--torch-index", torch_index] if torch_index else []))
    if os.getuid() == 0:
        subprocess.run(["chown", "-R", f"{uid}:{uid}", str(home)], check=True)
    _images(stack)
    try:
        stack.hbp("up", timeout=1800)
        # The anchors' machine beside it, with the key the Spark's provisioning made.
        key = (home / "anchor-key.pub").read_text().strip()
        stack.hbp("setup", "anchors", "--yes", "--no-build", "--key", key)
        if os.getuid() == 0:
            subprocess.run(["chown", "-R", f"{uid}:{uid}", str(home)], check=True)
        stack.hbp("up", timeout=1800)
        _wait(lambda: _status("http://127.0.0.1:8080/")[0] == 200, 900, "the life's page through the door")
        yield stack
    finally:
        logs = stack.hbp("logs", "--tail", "60", check=False)
        print(logs.stdout[-20000:])
        stack.hbp("down", check=False, timeout=600)
        volumes = _docker("volume", "ls", "-q", "--filter", f"label=com.docker.compose.project={PROJECT}",
                          check=False).stdout.split()
        # The anchors' log is append-only even for root: the attribute comes off first.
        if f"{PROJECT}_anchor-home" in volumes:
            _docker("run", "--rm", "--cap-add", "LINUX_IMMUTABLE", "--entrypoint", "sh", "-v",
                    f"{PROJECT}_anchor-home:/v", "hbp-anchors:local", "-c", "chattr -a /v/anchors.jsonl", check=False)
        if volumes:
            _docker("volume", "rm", "-f", *volumes, check=False)
        _docker("network", "rm", f"{PROJECT}-lan", check=False)


def test_the_life_lives_and_talks_and_its_record_holds(stack):
    sys.path.insert(0, str(REPO))
    from world.realistic_client import RealisticWorld
    from world.visitor import Visitor

    admin = (stack.home / "world-admin-token").read_text().strip()
    world = RealisticWorld("ws://127.0.0.1:8800/ws", admin_token=admin, reconnect=False)
    try:
        def being():
            agents = world.snapshot().get("agents") or []
            return next((a for a in agents if a.get("kind") == "being"), None)

        _wait(being, 300, "the life in its world")
        with Visitor("ws://127.0.0.1:8800/ws", name="Owner", admin_token=admin) as owner:
            heard = None
            deadline = time.monotonic() + 600
            while heard is None and time.monotonic() < deadline:
                found = being()                                   # it walks: stand beside it again
                world.place("Owner", found["x"] + 0.8, found["y"], 3.14)
                time.sleep(2)
                owner.say("your name is Nova")
                heard = owner.wait_for(lambda h: h.get("speaker") == "Nova", timeout=60)
            assert heard is not None, f"it did not answer under the name its owner gave it: {owner.heard[-5:]}"
            assert being()["name"] == "Nova"
    finally:
        world.close()
    # What it lived is in the record, written by the writer, and the chain holds.
    verdict = stack.owner("python", "-m", "brain.research", "--root", "/srv/hbp/research", "verify")
    assert verdict.returncode == 0, verdict.stdout + verdict.stderr
    rows = stack.owner("sh", "-c", "cat /srv/hbp/research/days/*.jsonl | grep -c '\"kind\": *\"heard\"' || true")
    assert int((rows.stdout.strip() or "0").splitlines()[-1]) >= 1, rows.stdout


def test_the_page_answers_the_home_network_through_the_door_and_no_one_else(stack):
    page = (stack.home / "page-token").read_text().strip()
    # A PC on the home network (a network Docker made after `up`: not one of its known ranges).
    _docker("network", "create", "--subnet", LAN, f"{PROJECT}-lan")
    gateway = LAN.replace("0/24", "1")

    def from_lan(url, *headers):
        script = ("import sys, urllib.request, urllib.error\n"
                  "r = urllib.request.Request(sys.argv[1])\n"
                  "for h in sys.argv[2:]:\n    k, v = h.split(': ', 1); r.add_header(k, v)\n"
                  "try:\n    print(urllib.request.build_opener(urllib.request.ProxyHandler({})).open(r, timeout=10).status)\n"
                  "except urllib.error.HTTPError as e:\n    print(e.code)\n")
        done = _docker("run", "--rm", "--network", f"{PROJECT}-lan", "--entrypoint", "python", "hbp:cpu", "-c", script,
                       url, *headers, check=False)
        return done.stdout.strip() or done.stderr.strip()[-300:]

    assert from_lan(f"http://{gateway}:8080/api/state") == "401"                       # home: a token is wanted
    assert from_lan(f"http://{gateway}:8080/api/state", f"Authorization: Bearer {page}") == "200"
    assert from_lan(f"http://{gateway}:8080/api/state", "X-Forwarded-For: 203.0.113.9") == "401"   # still itself
    assert from_lan(f"http://{gateway}:8090/") in ("200", "401")                        # the research page
    # Off the home network: this machine's own address here is TEST-NET-1 (documentation).
    host = subprocess.run(["hostname", "-I"], capture_output=True, text=True).stdout.split()
    public = next((a for a in host if a.startswith("192.0.2.")), None)
    if public:
        assert _status(f"http://{public}:8080/api/state")[0] == 403
        assert _status(f"http://{public}:8080/api/state", {"X-Forwarded-For": "192.168.1.5"})[0] == 403
    # From one of Docker's own networks (docker0): never home, whatever it says.
    done = _docker("run", "--rm", "--entrypoint", "python", "hbp:cpu", "-c",
                   "import urllib.request, urllib.error\n"
                   "try:\n    urllib.request.build_opener(urllib.request.ProxyHandler({})).open("
                   "'http://172.17.0.1:8080/api/state', timeout=10)\nexcept urllib.error.HTTPError as e:\n    print(e.code)\n",
                   check=False)
    assert done.stdout.strip() == "403", done.stdout + done.stderr
    # Past the door, from the host through Docker's bridge: the page itself refuses it (the
    # bridge's gateway is one of Docker's ranges, never home).
    status, body = _status(f"http://{stack.ip('life', 10)}:8080/api/state")
    assert status == 403 and "home network only" in body, (status, body)


def test_the_boundaries_hold(stack):
    probe = ("import socket\ntry:\n    socket.create_connection(('1.1.1.1', 443), 5)\n    print('reached')\n"
             "except OSError as e:\n    print('refused', e)\n")
    assert stack.exec("life", "python", "-c", probe).stdout.startswith("refused")
    mounts = stack.exec("life", "sh", "-c", "grep -o ' /srv/hbp[^ ]*' /proc/self/mounts").stdout.split()
    assert sorted(mounts) == ["/srv/hbp/life", "/srv/hbp/models"], mounts       # not the record, nor its home
    assert "refused" in stack.exec("life", "sh", "-c", "touch /opt/hbp/code/x 2>/dev/null || echo refused").stdout
    assert "refused" in stack.exec("life", "sh", "-c", "touch /run/hbp-record/x 2>/dev/null || echo refused").stdout
    keys = stack.exec("life", "sh", "-c", "ls /srv/hbp/life/.config/hbp; stat -c '%u %a' "
                      "/srv/hbp/life/.config/hbp/world-being-token").stdout.split()
    assert keys == ["world-being-token", "10001", "600"], keys
    # The life wrote through the writer's socket; the writer names both accounts it lets write.
    logs = stack.compose("logs", "writer").stdout
    assert f"uid(s) [10001] (the life) and [{stack.cfg()['owner']['uid']}] (the owner)" in logs, logs[-1500:]
    status = ["python", "-m", "brain.research.recorder", "status", "--socket", "/run/hbp-record/record.sock"]
    mine = stack.owner(*status)
    assert '"role": "admin"' in mine.stdout, mine.stdout + mine.stderr
    other = stack.hbp("compose", "run", "--rm", "--no-deps", "-T", "--user", "10004:10100", "owner", "run", *status,
                      check=False)
    assert "refused" in other.stdout, other.stdout + other.stderr
    # Its computer's gateway: a private address refused; its own firewall refuses the house.
    opened = stack.owner("python", "-m", "world.web_gateway", "open", "http://192.168.1.1/", "--socket",
                         "/run/hbp-web/web.sock")
    assert "refused" in (opened.stdout + opened.stderr).lower(), opened.stdout + opened.stderr
    assert stack.exec("gateway", "python", "/opt/hbp/code/deploy/container/fence.py", "--check").returncode == 0
    reach = stack.exec("gateway", "python", "-c", "import socket\ntry:\n    socket.create_connection(('%s', 8080), 5)\n"
                       "    print('reached')\nexcept OSError as e:\n    print('refused', e)\n" % stack.ip("life", 10))
    assert reach.stdout.startswith("refused"), reach.stdout
    # SearXNG's socket is in a volume only the gateway mounts.
    assert stack.exec("life", "sh", "-c", "test -S /run/hbp-searxng/searxng.sock || echo absent").stdout.strip() == "absent"
    assert stack.exec("gateway", "sh", "-c", "test -S /run/hbp-searxng/searxng.sock && echo there").stdout.strip() == "there"


def test_the_daily_anchor_reaches_the_anchors_machine_and_only_appends(stack):
    pushed = stack.hbp("record", "--net", "--", "python", "-m", "brain.research.anchor", "push", "--root",
                       "/srv/hbp/research", "--key", "/srv/hbp/record/.ssh/hbp-anchor", "--ssh", "hbp-anchor@anchors",
                       check=False)
    assert pushed.returncode == 0 and "anchored" in pushed.stdout.lower(), pushed.stdout + pushed.stderr
    log = stack.exec("anchors", "cat", "/home/hbp-anchor/anchors.jsonl").stdout
    assert log.count('"hash"') >= 1
    refused = stack.hbp("record", "--net", "--", "ssh", "-i", "/srv/hbp/record/.ssh/hbp-anchor", "-o", "BatchMode=yes",
                        "hbp-anchor@anchors", "rm -f anchors.jsonl", check=False)
    assert "refused" in refused.stderr + refused.stdout
    assert stack.exec("anchors", "cat", "/home/hbp-anchor/anchors.jsonl").stdout == log
    checked = stack.hbp("record", "--net", "--", "python", "-m", "brain.research.anchor", "check", "--root",
                        "/srv/hbp/research", "--key", "/srv/hbp/record/.ssh/hbp-anchor", "--ssh", "hbp-anchor@anchors",
                        check=False)
    assert checked.returncode == 0, checked.stdout + checked.stderr


def test_the_owner_is_enrolled_as_the_life_in_its_own_container(stack, tmp_path):
    """./hbp enrol: the owner's voice into the life's people memory, as the life, with the
    life stopped (scripts/enrol_owner.py in a container of the life's own); then it lives on."""
    import math
    import struct
    import wave

    voice = tmp_path / "me.wav"
    with wave.open(str(voice), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(b"".join(struct.pack("<h", int(8000 * math.sin(2 * math.pi * (180 + 40 * math.sin(i / 900))
                                                                     * i / 16000))) for i in range(16000 * 3)))
    done = stack.hbp("enrol", "--voice", str(voice), check=False, timeout=900)
    assert done.returncode == 0 and "Enrolled Kari Nordmann as its person" in done.stdout, done.stdout + done.stderr
    people = stack.hbp("as-life", "--", "sh", "-c", "ls checkpoints/memory/people && stat -c '%u %a' "
                       "checkpoints/memory/people").stdout
    assert "10001" in people, people                         # the life's own, as it wrote it
    stack.hbp("up", timeout=1800)
    _wait(lambda: _status("http://127.0.0.1:8080/")[0] == 200, 900, "the life's page after the enrolment")


def test_a_researcher_is_registered_handed_over_and_forgotten_between_the_containers(stack, tmp_path):
    """Registering as the record's account, the hand-over, a visit with the join token, then a
    withdrawal: the record pass in the writer, the life pass in a fresh life container through
    the socket ./hbp holds for it (deploy/container/bridge.py)."""
    sys.path.insert(0, str(REPO))
    from world.visitor import Visitor

    added = stack.hbp("participants", "add", "Anna", "--role", "researcher", "--consent-version", "2",
                      "--recorded", "words,voice", check=False)
    assert added.returncode == 0 and "Anna is R01 (researcher)" in added.stdout, added.stdout + added.stderr
    handover = tmp_path / "handover"
    stack.hbp("participants", "handover", "R01", str(handover))
    for name in ("R01.token", "research.token"):
        assert (handover / name).stat().st_mode & 0o777 == 0o600 and len((handover / name).read_text().strip()) >= 32
    assert "Anna" in (stack.home / "visitors.json").read_text()   # out of the record, for the world PC
    # The world took the visitors file (one machine: ./hbp put it in the world's volume).
    def joins(token_file):
        try:
            with Visitor("ws://127.0.0.1:8800/ws", name="Anna", token_file=str(token_file), admin_token=""):
                return True
        except Exception:                                   # noqa: BLE001 — refused
            return False

    _wait(lambda: joins(handover / "R01.token"), 60, "her join with her token")
    assert not joins(handover / "research.token")           # another token is not hers
    stack.compose("stop", "coordinator", "life")
    dry = stack.hbp("participants", "withdraw", "R01", "--dry-run", check=False, timeout=900)
    assert dry.returncode == 0, dry.stdout[-3000:] + dry.stderr[-3000:]
    done = stack.hbp("participants", "withdraw", "R01", input="R01\n", check=False, timeout=900)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    listed = stack.hbp("participants", "list").stdout
    assert "Anna" not in listed and "R01" in listed, listed
    stack.hbp("visitors")
    assert "Anna" not in (stack.home / "visitors.json").read_text()
    stack.hbp("up", timeout=1800)
    _wait(lambda: not joins(handover / "R01.token"), 60, "her join refused after the withdrawal")
    _wait(lambda: _status("http://127.0.0.1:8080/")[0] == 200, 900, "the life's page after the withdrawal")


def test_up_registers_the_owner_once_and_the_visit_joins_with_their_own_token(stack, tmp_path):
    """./hbp up registered the owner (role owner, O01) and wrote their join token to
    ~/.config/hbp/owner.token (0600), and the world (one machine) took the visitors file: they
    join under their name with it, never the admin token. Another ./hbp up registers no one
    again; a missing token is issued anew and the old one stops."""
    sys.path.insert(0, str(REPO))
    from world.visitor import Visitor

    token_file = stack.home / "owner.token"
    assert token_file.stat().st_mode & 0o777 == 0o600
    old = token_file.read_text().strip()
    listed = stack.hbp("participants", "list").stdout
    assert [line.split()[:2] for line in listed.splitlines() if line.startswith("O")] == [["O01", "owner"]], listed

    def joins(path):
        try:
            with Visitor("ws://127.0.0.1:8800/ws", name="Owner", token_file=str(path), admin_token=""):
                return True
        except Exception:                                   # noqa: BLE001 — refused
            return False

    _wait(lambda: joins(token_file), 60, "the owner's join with their own token")
    token_file.unlink()
    again = stack.hbp("up", timeout=1800)
    assert "a new one is issued (participants token O01)" in again.stdout, again.stdout[-3000:]
    listed = stack.hbp("participants", "list").stdout
    assert [line.split()[:2] for line in listed.splitlines() if line.startswith("O")] == [["O01", "owner"]], listed
    stale = tmp_path / "old.token"
    stale.write_text(old + "\n")
    stale.chmod(0o600)
    _wait(lambda: joins(token_file) and not joins(stale), 60, "the new token let in, the old one refused")
    printed = stack.hbp("visit", "--dry-run").stdout
    assert f"--visit 127.0.0.1:8800 --name Owner --join-token-file {token_file} --mic --tts" in printed, printed
    _wait(lambda: _status("http://127.0.0.1:8080/")[0] == 200, 900, "the life's page after ./hbp up")


def test_an_update_merges_the_owners_commit_and_keeps_the_lifes_own(stack):
    """./hbp update: the images from the owner's code again, and a merge into the life's own
    clone that keeps what it changed in itself (here a commit as the self-change gate makes
    them: its author)."""
    repo = "/srv/hbp/life/human-brain-project"
    own = stack.hbp("as-life", "--", "sh", "-c",
                    f"cd {repo} && printf '# a note of its own\\n' > workspace_note.py && git add workspace_note.py && "
                    "git -c user.name=Self-change -c user.email=self-change@brain.local commit -q -m 'its own change' "
                    "&& git rev-parse HEAD", check=False)
    assert own.returncode == 0, own.stdout + own.stderr
    mine = own.stdout.strip().splitlines()[-1]
    extra = ["--ca-file", os.environ["HBP_DOCKER_CA"]] if os.environ.get("HBP_DOCKER_CA") else []
    stack.hbp("update", "--dirty", *extra, timeout=3600)
    log = stack.hbp("as-life", "--", "git", "-C", repo, "--no-pager", "log", "--format=%H %an %s", "-6").stdout
    assert mine in log, log                                  # its own change is still there
    built = stack.hbp("as-life", "--", "cat", "/opt/hbp/source").stdout.split()[0]
    merged = stack.hbp("as-life", "--", "git", "-C", repo, "merge-base", "--is-ancestor", built, "HEAD", check=False)
    assert merged.returncode == 0, (built, log)              # the owner's build is in its history
    _wait(lambda: _status("http://127.0.0.1:8080/")[0] == 200, 900, "the life's page after the update")


def test_hbp_check_is_green_on_the_boundaries(stack):
    done = stack.hbp("check", "--no-system-check", check=False)
    assert "[FAIL]" not in done.stdout, done.stdout
    assert done.returncode == 0, done.stdout + done.stderr


# ------------------------------------------------------------------ the Godot world in its container
@pytest.mark.parametrize("render", ["cpu", "gpu"])
def test_the_godot_world_renders_the_beings_eyes_in_its_container_on_the_cpu(tmp_path, render):
    """The world PC's container (hbp-world:cpu): Godot under Xvfb with Mesa's llvmpipe, the
    fallback of the GPU path (deploy/container/world.sh); a being joins and sees. ``gpu``:
    the GPU mode's whole path (Xvfb, VirtualGL's EGL back end, Godot through it), with
    Mesa's software EGL device standing in for NVIDIA's, which this machine has not."""
    stack = Stack(tmp_path / "hbp")
    torch_index = os.environ.get("HBP_DOCKER_TORCH_INDEX", "")
    stack.hbp("setup", "world", "--yes", "--no-build", "--cpu", "--project", f"{PROJECT}-godot", "--asr", "",
              *(["--torch-index", torch_index] if torch_index else []))
    if any(_docker("image", "inspect", i, check=False).returncode for i in ("hbp:cpu", "hbp-world:cpu")):
        _images(stack, roles=("spark", "world"))
    name = f"{PROJECT}-godot"
    volume = f"{PROJECT}-godot-home"
    token = "b" * 48
    _docker("volume", "create", volume)
    try:
        _docker("run", "--rm", "-v", f"{volume}:/w", "--entrypoint", "sh", "hbp-world:cpu", "-c",
                f"umask 077; printf '%s\\n' {token} > /w/being-token; printf '%s\\n' {'a' * 48} > /w/admin-token; "
                "mkdir -p /w/godot-import; chown -R 10010:10010 /w")
        _docker("run", "-d", "--name", name, "--user", "10010:10010", "--read-only", "--tmpfs", "/tmp",
                "--cap-drop", "ALL", "--security-opt", "no-new-privileges:true", "-e", f"HBP_RENDER={render}",
                "-e", "WORLD_ARGS=--clock sim --start 12:00 --pace lockstep",
                "-v", f"{volume}:/srv/hbp/world", "-p", "127.0.0.1:18800:8800", "hbp-world:cpu", "world")
        sys.path.insert(0, str(REPO))
        from world.api import Action
        from world.realistic_client import RealisticWorld

        def ready():
            return "ready" in _docker("logs", name, check=False).stdout + _docker("logs", name, check=False).stderr

        _wait(ready, 240, "the Godot world to start")
        world = RealisticWorld("ws://127.0.0.1:18800/ws", view_size=64, being_token=token, reconnect=False,
                               timeout=120)
        try:
            obs = world.join("newborn")
            for _ in range(3):
                obs = world.act("newborn", Action(forward=0.5))
            assert obs.view is not None and len(obs.view) == 64 * 64 * 3
            assert len(set(obs.view)) > 8, "a picture, not a fill"
        finally:
            world.close()
        logs = _docker("logs", name, check=False)
        assert f"rendering: {render}" in logs.stderr + logs.stdout
        if render == "gpu":
            faked = _docker("exec", name, "sh", "-c", "grep -c vglfaker /proc/1/maps /proc/[0-9]*/maps 2>/dev/null "
                            "| grep -v ':0$' | head -1", check=False).stdout
            assert faked.strip(), "Godot did not run through VirtualGL"
    finally:
        print(_docker("logs", "--tail", "40", name, check=False).stderr[-4000:])
        _docker("rm", "-f", name, check=False)
        _docker("volume", "rm", "-f", volume, check=False)
