"""The core across machines: the workspace pipelined over two processes, held equal to one.

Two real processes on this CPU (``tests/core_pipeline_run.py``): the shard is admitted
over TLS-PSK as an enrolled device, the gloo group starts on the (here: loopback) link and
both prove the session's token; then a media step of a tiny brain with the workspace's
later layers on the shard gives

* the same loss, and the same gradient on every parameter on both sides, as one process
  (within float rounding: micro-batches change the order of sums) — and the same weights
  after the step, the shard's slow copy and Adam included;
* the same again after a growth step (one layer deeper, 64 units wider), which gathers the
  stack, grows it as one machine would and cuts it again with new bounds;
* a checkpoint saved whole, which loads on one process with every weight and moment and
  trains on;
* and a fault made on purpose on the shard, one step at a time from the same weights, is
  caught by a wide margin: its gradients dropped before its step, a micro-batch dropped, its
  slow copy not updated (``core_pipeline_run.STEP_FAULTS``).

Both processes run in float64 throughout with plain AdamW, as the night's test does
(``core_night_run.exact`` says why). In float32 the step's comparison was the CPU's: with
AVX2 kernels here (``ATEN_CPU_CAPABILITY=avx2``, ``MKL_ENABLE_INSTRUCTIONS=AVX2``) the
weights after the growth step were 1.8e-2 of a step apart, past the margin of 1e-2 it had,
while a slow copy that did not move came out only 0.4% past it. Measured on this machine
under every CPU capability torch's and MKL's kernels can be held to, with 1, 2 and 4
threads and with bitsandbytes installed (twice 30 runs, three of each, all passed; the
worst is the floor), and the faults the same in all of them:

=================  =========================  ==============  ==============
check              margin                     floor, float64  floor, float32
=================  =========================  ==============  ==============
loss               1e-12 relative             1.5e-16         2.1e-7
gradients          1e-12 of the largest       1.4e-15         1.5e-6
weights            1e-7 of a step             4.6e-11         1.8e-2
slow copy          1e-10 of a step            1.9e-13         5.0e-5
=================  =========================  ==============  ==============

====================  =========  =========  =========
fault, in one step    gradients  weights    slow copy
====================  =========  =========  =========
no_gradient           floor      1.0 step   4.0e-3
dropped_micro_batch   0.19       1.4 steps  5.7e-3
slow_copy_still       floor      1.0e-2     1.0e-2
====================  =========  =========  =========

And the link: only an address on the core link the owner declared, never a wildcard or a
public address; only the named, enrolled devices are admitted; the token's proof is the
rank's own; the being cannot reach any of it.
"""

from __future__ import annotations

import ast
import json
import os
import socket
import subprocess
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "tests" / "core_pipeline_run.py"


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    from brain.distributed.devices import Registry

    pytest.importorskip("torch.distributed")
    folder = tmp_path_factory.mktemp("core")
    registry = Registry(folder / "devices.json")
    code = registry.join_code(registry.add("core1"), "127.0.0.1:47475")
    (folder / "devices.code").write_text(code)
    out = folder / "report.json"
    ports = [str(free_port()), str(free_port())]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", GLOO_SOCKET_IFNAME="lo")
    shard = subprocess.Popen([sys.executable, str(RUN), "1", *ports, str(out), str(folder / "devices.json")],
                             env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        head = subprocess.run([sys.executable, str(RUN), "0", *ports, str(out), str(folder / "devices.json")],
                              env=env, capture_output=True, text=True, timeout=900)
        shard_out, _ = shard.communicate(timeout=120)
    finally:
        if shard.poll() is None:
            shard.kill()
    assert head.returncode == 0, head.stdout[-3000:] + head.stderr[-3000:]
    assert shard.returncode == 0, shard_out[-3000:]
    return json.loads(out.read_text())


#: The margins: the loss (relative), every gradient (relative to the largest), the weights
#: with the slow copy and the slow copy alone (as a share of the learning rate: of a step).
LOSS, GRADS, WEIGHTS, SLOW_COPY = 1e-12, 1e-12, 1e-7, 1e-10
#: Each fault made on purpose, the check that must catch it and that check's margin; it is
#: caught by a wide margin: ``WIDE`` times past it or more.
WIDE = 100.0
CAUGHT_BY = {"no_gradient": ("weights", WEIGHTS), "dropped_micro_batch": ("grads", GRADS),
             "slow_copy_still": ("target", SLOW_COPY)}


def test_a_split_step_is_the_one_process_step(report):
    before = report["before"]
    assert report["dtype"] == "torch.float64"
    assert report["bounds"] == [0, 1, 3] and report["local_layers"] == 1
    assert abs(before["loss"] - before["reference"]) <= LOSS * abs(before["reference"])
    assert before["missing"] == [] and before["count"] > 300
    assert before["shard_grads"] == 18                       # two layers' nine tensors, on the shard
    assert before["grads"] < GRADS, before                   # relative to the largest gradient
    assert before["weights"] < WEIGHTS * before["lr"], before        # slow copy included
    assert before["target"] < SLOW_COPY * before["lr"], before
    assert before["sent"] > 0


def test_after_growth_and_a_new_partition_it_is_still_the_one_process_step(report):
    assert report["gathered_layers"] == 3
    # Gathered back whole, as it was: what the first step left.
    assert report["gathered_weights"] < WEIGHTS * report["before"]["lr"]
    assert report["bounds_after"] == [0, 2, 4]               # cut again over four layers
    assert any("4 layers" in g for g in report["grown"]) and any("units" in g for g in report["grown"])
    after = report["after"]
    assert abs(after["loss"] - after["reference"]) <= LOSS * abs(after["reference"])
    assert after["missing"] == []
    assert after["grads"] < GRADS, after
    assert after["weights"] < WEIGHTS * after["lr"], after
    assert after["target"] < SLOW_COPY * after["lr"], after


def test_saved_whole_it_moves_back_to_one_machine(report):
    assert report["loaded_layers"] == 4
    assert report["loaded_weights"] == 0.0
    worst, missing = report["loaded_moments"]
    assert worst == 0.0 and missing == []
    assert report["loaded_step"] == report["loaded_step"]   # finite: it trains on


@pytest.mark.parametrize("fault", sorted(CAUGHT_BY))
def test_a_fault_made_on_purpose_is_caught_by_a_wide_margin(report, fault):
    measured = report["faults"][fault]
    check, margin = CAUGHT_BY[fault]
    scale = measured["lr"] if check in ("weights", "target") else 1.0
    assert measured[check] > WIDE * margin * scale, (fault, check, measured)


# ------------------------------------------------------------------ the link
def test_tensors_travel_only_on_the_core_link():
    from brain.regionparallel.corelink import LinkRefused, check_link

    link = ["192.168.100.0/30"]
    for address, why in (("0.0.0.0", "everywhere"), ("8.8.8.8", "public"), ("spark.lan", "not an IP"),
                         ("192.168.1.20", "not on the core link"), ("127.0.0.1", "loopback")):
        with pytest.raises(LinkRefused, match=why):
            check_link(address, link, local=False)
    assert check_link("192.168.100.2", link, local=False) == "192.168.100.2"
    with pytest.raises(LinkRefused, match="not an address of this machine"):
        check_link("192.168.100.2", link)
    with pytest.raises(LinkRefused, match="no core link declared"):
        check_link("192.168.100.2", [], local=False)
    assert check_link("127.0.0.1", [], allow_loopback=True) == "127.0.0.1"


def test_the_token_proof_is_each_ranks_own():
    from brain.regionparallel.corelink import proof

    token = os.urandom(32)
    assert proof(token, 1) == proof(token, 1) != proof(token, 2)
    assert proof(token, 1) != proof(os.urandom(32), 1)


def test_only_the_named_enrolled_shards_are_admitted(tmp_path):
    from brain.distributed.devices import Registry
    from brain.regionparallel.corelink import CoreDoor, LinkRefused, knock

    registry = Registry(tmp_path / "devices.json")
    named = registry.add("core1")
    other = registry.add("phone")
    gone = registry.add("old")
    registry.revoke("old")
    with pytest.raises(LinkRefused, match="not an enrolled device"):
        CoreDoor(registry, ["old"], "127.0.0.1", [], allow_loopback=True)
    door = CoreDoor(registry, ["core1"], "127.0.0.1", [], allow_loopback=True, port=0,
                    log=lambda _: None).open()
    said = {}

    def admit():
        said["admitted"] = door.admit(timeout=60)
        said["assigned"] = door.assign("gloo")

    thread = threading.Thread(target=admit, daemon=True)
    thread.start()
    # An enrolled device that is not a shard of this run, and a revoked one: refused.
    for device in (other, gone):
        with pytest.raises(LinkRefused):
            knock(registry.join_code(device, "127.0.0.1:1"), "127.0.0.1", "127.0.0.1", port=door.port,
                  timeout=5)
    assigned = knock(registry.join_code(named, "127.0.0.1:1"), "127.0.0.1", "127.0.0.1", port=door.port,
                     timeout=30)
    thread.join(timeout=30)
    door.close()
    assert [a.name for a in said["admitted"]] == ["core1"]
    assert assigned["rank"] == 1 and assigned["world"] == 2 and assigned["backend"] == "gloo"
    assert assigned["token"] == said["assigned"][1] and len(assigned["token"]) == 32


def test_the_partition_follows_the_shares():
    from brain.regionparallel.pipeline import PipelineError, plan_bounds

    assert plan_bounds(24, [1.0, 1.0]) == [0, 12, 24]
    assert plan_bounds(24, [64.0, 128.0]) == [0, 8, 24]
    assert plan_bounds(4, [0.0, 1.0, 1.0]) == [0, 0, 2, 4]      # every shard at least one layer
    with pytest.raises(PipelineError):
        plan_bounds(1, [1.0, 1.0, 1.0])


def test_the_being_cannot_reach_the_core_across_machines():
    from brain.guard.selfchange import is_protected

    for name in ("pipeline.py", "corelink.py", "lifecore.py", "__main__.py"):
        assert is_protected(f"brain/regionparallel/{name}")
    # The budget across machines and the growth operations that read it, too.
    for name in ("budget.py", "ops.py", "owner.py", "cli.py"):
        assert is_protected(f"brain/growth/{name}")
    for path in sorted((ROOT / "brain" / "agency").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert "regionparallel" not in node.module and "distributed" not in node.module, path
            if isinstance(node, ast.Import):
                assert not any("regionparallel" in a.name or "distributed" in a.name for a in node.names), path
        # Nor does it name the pipeline: its nights take undo points through the trainer.
        assert "core_pipeline" not in path.read_text(encoding="utf-8"), path


def test_a_check_during_a_night_across_the_shards_says_they_are_training_it(tmp_path):
    """Found in the two-machine rehearsal: ./hbp check on the Spark while a night trained
    across the shard said FAIL "not reachable ... it did not knock (is its core-shard service
    up, and the cable?)": the night closes the door once its shards are in, and they knock
    again only when it ends. Now they are busy with it; once the night has said it ended (or a
    night that never did is old), a shard that does not knock is red as before."""
    import time

    from brain.distributed.devices import Registry
    from brain.regionparallel import lifecore

    registry = Registry(tmp_path / "devices.json")
    registry.add("core1")
    status = tmp_path / "core.json"
    night = {"decision": "pipeline", "why": "across this Spark and core1: layers 0-1 on this Spark; layers 2-2 on core1",
             "shards": [{"name": "core1"}], "at": time.time()}
    status.write_text(json.dumps({"night": night}))
    settings = lifecore.CoreSettings(shards=["core1"], link="127.0.0.1", networks=[], allow_loopback=True,
                                     port=free_port(), store_port=free_port(), registry=tmp_path / "devices.json",
                                     status=status)
    row, = lifecore.check_spark(settings, seconds=0.5, megabytes=1)
    assert row["busy"] and "training tonight's night" in row["detail"]
    status.write_text(json.dumps({"night": {**night, "ended": time.time()}}))
    row, = lifecore.check_spark(settings, seconds=0.5, megabytes=1)
    assert not row.get("busy") and row["reachable"] is False and "did not knock" in row["detail"]
    status.write_text(json.dumps({"night": {**night, "at": time.time() - 9 * 3600}}))
    row, = lifecore.check_spark(settings, seconds=0.5, megabytes=1)
    assert not row.get("busy")


def test_a_night_across_the_shards_says_when_it_ended(tmp_path):
    from types import SimpleNamespace

    from brain.regionparallel import lifecore

    status = tmp_path / "core.json"
    settings = lifecore.CoreSettings(shards=["core1"], link="127.0.0.1", networks=[], status=status)
    night = lifecore.NightCore(settings=settings, decision="pipeline", why="across", bounds=[0, 1, 2],
                               pipe=SimpleNamespace(close=lambda: None), log=lambda _: None)
    night.write_status()
    assert "ended" not in json.loads(status.read_text())["night"]
    night.close()
    assert json.loads(status.read_text())["night"]["ended"] > 0
