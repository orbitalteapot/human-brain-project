"""Its computer's gateway on the gateway PC, in Docker (HBP_DOCKER_TESTS=1): the namespace's
real firewall (deploy/container/fence.py, nftables) and the gateway's listener
(world/web_remote.py) as deploy/compose.gateway.yaml runs them, with "the Spark" and "another
PC of the house" as containers on one Docker network. The image is ./hbp build --cpu's
(``hbp:cpu``), or HBP_GATEWAY_TEST_IMAGE: any image with this checkout's code at
/opt/hbp/code, Python 3.13 and nft.

What it shows: the namespace lets the Spark's address alone reach the gateway's port, and the
gateway answers it over TLS with the key; another address is dropped by the firewall (its
counter grows) and never gets a handshake; a wrong key is refused; the namespace cannot open a
connection to the Spark, nor to anything of the house; the gateway's log keeps no query.
What it does not: Docker's published port from another machine (the rehearsal's checklist)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import uuid
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("HBP_DOCKER_TESTS") != "1" or shutil.which("docker") is None,
                                reason="HBP_DOCKER_TESTS=1 and a Docker daemon run the containers")

REPO = Path(__file__).resolve().parents[1]
IMAGE = os.environ.get("HBP_GATEWAY_TEST_IMAGE", "hbp:cpu")
SUBNET, GATEWAY_PC, SPARK, STRANGER = "10.97.31.0/24", "10.97.31.2", "10.97.31.10", "10.97.31.11"
FAKE_SEARXNG = """
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        body = json.dumps({"results": [{"url": "https://example.org/clouds", "title": "Clouds", "content": "water"}]}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
HTTPServer(("127.0.0.1", 8888), H).serve_forever()
"""


def docker(*args, check=True, timeout=120):
    done = subprocess.run(["docker", *args], capture_output=True, text=True, timeout=timeout)
    if check and done.returncode:
        raise AssertionError(f"docker {' '.join(args[:4])}: {done.stderr.strip()[-600:]}")
    return done


@pytest.fixture
def house(tmp_path):
    if docker("image", "inspect", IMAGE, check=False).returncode:
        pytest.skip(f"no image {IMAGE} (./hbp build --cpu, or HBP_GATEWAY_TEST_IMAGE)")
    tag = "hbpgw" + uuid.uuid4().hex[:6]
    settings = tmp_path / "etc"
    settings.mkdir()
    import secrets

    key = {"identity": "hbp-spark-test", "key": secrets.token_hex(32)}
    (settings / "gateway.key").write_text(json.dumps(key) + "\n")
    (settings / "names.txt").write_text("Anna Berg\n")
    (settings / "gateway.toml").write_text(
        'socket = "/tmp/web.sock"\nlife_user = []\nadmin_user = ["10003"]\nsearxng = "http://127.0.0.1:8888"\n'
        'names = []\naudit_log = "/tmp/web.jsonl"\naudit_detail = "minimal"\nresolver = ["9.9.9.9"]\n'
        f'listen = "0.0.0.0:47480"\nlisten_key = "/etc/hbp/gateway.key"\nlisten_from = ["{SPARK}"]\n')
    (settings / "relay.toml").write_text(
        f'socket = "/tmp/relay.sock"\nlife_user = ["10001"]\nremote = "{GATEWAY_PC}:47480"\n'
        'remote_key = "/etc/hbp/gateway.key"\nnames = ["/etc/hbp/names.txt"]\naudit_log = ""\n')
    for path in [settings, *settings.iterdir()]:
        os.chmod(path, 0o755 if path.is_dir() else 0o644)
    mount = ["-v", f"{settings}:/etc/hbp:ro"]
    docker("network", "create", "--subnet", SUBNET, "-o", f"com.docker.network.bridge.name={tag}", tag)
    names = []

    def run(name, *args):
        """A container of the test's: its options, then IMAGE, then its command (the image's own
        entry point, entry.sh, is passed over: the command's first word is the entry point)."""
        at = args.index(IMAGE)
        names.append(f"{tag}-{name}")
        docker("run", "-d", "--name", f"{tag}-{name}", *args[:at], "--entrypoint", args[at + 1], IMAGE,
               *args[at + 2:])

    try:
        # The gateway PC's namespace and its wall (as compose.gateway.yaml: the Spark's address, the port).
        run("web-net", "--network", tag, "--ip", GATEWAY_PC, "--user", "0:0", "--cap-drop", "ALL", "--cap-add",
            "NET_ADMIN", "-e", f"HBP_FENCE_FROM={SPARK}", "-e", "HBP_FENCE_PORT=47480", IMAGE,
            "python", "/opt/hbp/code/deploy/container/fence.py", "--apply")
        for _ in range(60):
            if docker("exec", f"{tag}-web-net", "sh", "-c", "test -e /tmp/fenced", check=False).returncode == 0:
                break
            time.sleep(0.5)
        else:
            said = docker("logs", f"{tag}-web-net", check=False)
            raise AssertionError(said.stdout + said.stderr)
        net = ["--network", f"container:{tag}-web-net"]
        run("searxng", *net, "--user", "977:977", "--cap-drop", "ALL", IMAGE, "python", "-c", FAKE_SEARXNG)
        run("gateway", *net, "--user", "10003:10003", "--cap-drop", "ALL", "--read-only", "--tmpfs", "/tmp:mode=1777",
            *mount, IMAGE, "sh", "-c", "python /opt/hbp/code/deploy/container/fence.py --check && "
                               "exec python -m world.web_gateway serve --config /etc/hbp/gateway.toml")
        for _ in range(60):
            if docker("exec", f"{tag}-gateway", "python", "/opt/hbp/code/deploy/container/health.py", "listening",
                      "47480", check=False).returncode == 0:
                break
            time.sleep(0.5)
        else:
            said = docker("logs", f"{tag}-gateway", check=False)
            raise AssertionError(said.stdout + said.stderr)
        # The Spark, and another PC of the house: each a listener, to be asked from them and reached.
        listen = "import socket; s = socket.create_server(('0.0.0.0', 9000)); s.accept(); import time; time.sleep(600)"
        run("spark", "--network", tag, "--ip", SPARK, "--user", "10001:10001", *mount, IMAGE, "python", "-c", listen)
        run("stranger", "--network", tag, "--ip", STRANGER, "--user", "10001:10001", *mount, IMAGE, "python", "-c",
            listen)
        yield tag
    finally:
        for name in names:
            docker("rm", "-f", name, check=False)
        docker("network", "rm", tag, check=False)


def _probe(tag, who):
    done = docker("exec", f"{tag}-{who}", "python", "-m", "world.web_remote", "probe", "--config",
                  "/etc/hbp/relay.toml", check=False, timeout=60)
    return json.loads(done.stdout.strip().splitlines()[-1])


def _drops(tag) -> int:
    rules = docker("exec", f"{tag}-web-net", "nft", "list", "table", "inet", "hbp_fence").stdout
    line = next(line for line in rules.splitlines() if "tcp dport 47480 counter packets" in line)
    return int(line.split("packets", 1)[1].split()[0])


def test_the_gateway_pc_answers_the_spark_alone_behind_its_wall(house):
    tag = house
    # The Spark: answered over TLS with the key; a wrong key refused.
    spark = _probe(tag, "spark")
    assert spark["reachable"] and spark["authenticated"] and spark["wrong_key_refused"], spark
    assert spark["status"]["safe_search"] == "strict"
    found = docker("exec", f"{tag}-spark", "python", "-c",
                   "import json\nfrom world.web_remote import RemoteGateway\nfrom world.web_gateway import load_config\n"
                   "g = RemoteGateway({**load_config('/etc/hbp/relay.toml'), 'audit_log': ''}, log=lambda t: None)\n"
                   "print(json.dumps(g.search('what does Anna Berg think of clouds')))").stdout
    result = json.loads(found.strip().splitlines()[-1])
    assert result["count"] == 1 and result["query"] == "what does someone think of clouds" and result["sanitised"]
    # Another PC of the house, with the right key: its firewall drops it, nothing is read.
    before = _drops(tag)
    stranger = _probe(tag, "stranger")
    assert stranger["authenticated"] is False and stranger["reachable"] is False, stranger
    assert _drops(tag) > before
    logs = docker("logs", f"{tag}-gateway").stdout + docker("logs", f"{tag}-gateway").stderr
    assert "answering the Spark" in logs and "clouds" not in logs and "someone" not in logs
    # The namespace reaches neither the Spark nor anything else of the house, and passes its own check.
    reach = ("import socket, sys\nfor host in sys.argv[1:]:\n    try:\n        socket.create_connection((host, 9000), 4)"
             ".close()\n        print('reached', host)\n    except OSError as error:\n        print('refused', host)\n")
    out = docker("exec", f"{tag}-gateway", "python", "-c", reach, SPARK, STRANGER).stdout
    assert out.split() == ["refused", SPARK, "refused", STRANGER], out
    assert docker("exec", f"{tag}-gateway", "python", "/opt/hbp/code/deploy/container/fence.py", "--check",
                  check=False).returncode == 0
    # The Spark itself can reach the stranger (the house is open to it): the wall is the namespace's.
    out = docker("exec", f"{tag}-spark", "python", "-c", reach, STRANGER).stdout
    assert out.split() == ["reached", STRANGER], out
    # Its log: when and what kind, never what.
    kept = docker("exec", f"{tag}-gateway", "python", "-c", "print(open('/tmp/web.jsonl').read())").stdout
    assert '"op": "search"' in kept and "clouds" not in kept and "someone" not in kept and "example.org" not in kept
