"""A review of the deployment (./hbp, deploy/, brain/console/, brain/placement.py) against the first
deployment's guide (docs/first-deployment.md): the owner's PC (two Pascal cards, 128 GB, one machine for
every role) and what moves between the house's machines. Each test pins a defect found in review: it
failed on the code as it was, for the reason its docstring gives.

No Docker, no GPU: ./hbp runs dry (its commands recorded), nvidia-smi and the machine's memory are
stand-ins, as tests/test_cpu_life.py and tests/test_moves.py do.
"""

from __future__ import annotations

import base64
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_hbp import _run, hbp  # noqa: E402

from brain.growth import fit  # noqa: E402

#: The owner's PC as nvidia-smi says it: a GTX 1080 (card 0) and a GTX 1070 (card 1), both Pascal.
OWNER_GPUS = [{"name": "NVIDIA GeForce GTX 1080", "memory_gib": 8.0, "unified": False, "capability": "6.1"},
              {"name": "NVIDIA GeForce GTX 1070", "memory_gib": 8.0, "unified": False, "capability": "6.1"}]


def _owner_machine(monkeypatch):
    """This test's machine is the owner's PC: two Pascal cards, 128 GB, an old 12-core Xeon."""
    monkeypatch.setattr(hbp, "_nvidia_gpus", lambda: [dict(g) for g in OWNER_GPUS])
    monkeypatch.setattr(hbp, "machine_resources", lambda: {
        "host": "owner", "cores": 24, "memory_gib": 128.0, "gpus": [dict(g) for g in OWNER_GPUS], "docker": True,
        "cpu": fit._cpu_spec("12x2.7avx")})
    monkeypatch.setattr(hbp.socket, "gethostname", lambda: "owner")


def _join_code(address: str = "10.231.1.10:47475") -> str:
    """A join code as ``python -m brain.distributed pair`` prints one (brain/distributed/devices.py's
    layout: version, device id, secret and beacon key, the address, a checksum)."""
    text = address.encode()
    raw = bytes([1]) + bytes(range(8)) + bytes(64) + bytes([len(text)]) + text
    raw += hashlib.sha256(raw).digest()[:4]
    return "brain1." + base64.urlsafe_b64encode(raw).decode().rstrip("=")


def _set_up_the_pc(tmp_path, monkeypatch):
    """docs/first-deployment.md, step 1 on the owner's PC: ./hbp setup all with the Pascal cards, then the
    senses' feature host beside it, joined by the code ./hbp pair gpu-pc printed."""
    _owner_machine(monkeypatch)
    code, _ = _run(tmp_path, monkeypatch, "setup", "all", "--gpu", "--preset", "small-donor", "--owner-name", "Kari",
                   "--address", "owner", "--anchors", "", "--yes", "--no-build", "--owner-uid", "1000")
    assert code == 0
    code, _ = _run(tmp_path, monkeypatch, "setup", "all", "--join", _join_code(), "--no-build")
    assert code == 0
    cfg = hbp.load(tmp_path / "hbp")
    cfg["_home"] = str(tmp_path / "hbp")
    assert "features" in hbp.role_profiles(cfg)          # the feature host runs here, beside the life
    return cfg


# ------------------------------------------------------------------ step 5: ./hbp enrol on one machine
def test_enrol_on_one_machine_starts_the_feature_host_that_makes_the_voice_print(tmp_path, monkeypatch):
    """Step 5 (before the life's first moment): "The voice print is made by the senses' speaker model:
    on the PC's CPU now". The enrolment's speaker model is served by the feature host, which connects
    to the enrolment's feature port (scripts/enrol_owner.py ``encoder_source``). On one machine that host
    is a container here (profile features), which nothing has started before the first ./hbp up: ./hbp
    enrol started only the door, so the enrolment waited its 30 s for a host that never came and
    enrolled the owner by signature alone, with no voice print. It must start the feature host here too,
    before the enrolment, and wait for it long enough to connect (its backoff is up to 45 s)."""
    _set_up_the_pc(tmp_path, monkeypatch)
    voice = tmp_path / "me.wav"
    voice.write_bytes(b"RIFF")
    _, ran = _run(tmp_path, monkeypatch, "enrol", "--voice", str(voice))
    enrol = next(i for i, c in enumerate(ran) if "scripts/enrol_owner.py" in c)
    started = [c for c in ran[:enrol] if "up" in c and "-d" in c]
    assert any("features" in c[c.index("up"):] for c in started), started
    words = ran[enrol]
    assert "--feature-wait" in words and float(words[words.index("--feature-wait") + 1]) >= 60
