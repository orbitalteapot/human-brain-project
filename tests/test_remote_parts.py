"""Parts of the brain on another machine (``brain/regionparallel/remote.py``), held equal to one.

Two real processes on this CPU (``tests/remote_parts_run.py``), the shard admitted over TLS-PSK as an
enrolled device and the group proved by the session's token on loopback, as the core pipeline's test
does: a tiny brain whose language is a donor's has, on the shard, the workspace's later layers (as
before) and beside them a region whole (the hippocampus), three of speech's donor layers, one of
reading's (with its slow copy's) and one of the self cortex's; here, on a second stand-in card, two
regions and a layer of speech's. Both in float64 with plain AdamW.

* one media step is the one-process step: the loss, every gradient on both sides (the shard's parts'
  included), and the weights after it, slow copy and moments included;
* saved, it is one brain: a checkpoint by name that loads on one process with every weight and
  moment, and that the split brain loads back by name (each part's to its shard);
* by day a living brain with the same parts on the shard lives the same moment and says the same
  words, without a gradient, a round trip a call; in the morning its share comes home whole, from the
  shard, or from the checkpoint when the shard is lost.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "tests" / "remote_parts_run.py"


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    from brain.distributed.devices import Registry

    pytest.importorskip("torch.distributed")
    folder = tmp_path_factory.mktemp("parts")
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


#: The margins (``tests/test_core_pipeline.py``'s): the loss (relative), every gradient (relative to
#: the largest), the weights with the slow copy and the slow copy alone (a share of one step).
LOSS, GRADS, WEIGHTS, SLOW_COPY = 1e-12, 1e-12, 1e-7, 1e-10


def test_regions_and_language_layers_on_another_machine_train_as_on_one(report):
    assert report["dtype"] == "torch.float64"
    # On the shard: a region whole, three of speech's donor layers, one of reading's with its slow
    # copy's, one of the self cortex's (its next layer, not named, stays here).
    assert report["parts"] == ["hippocampus", "language_cortex.transformer.layers.1",
                               "language_production.blocks.layers.3", "language_production.blocks.layers.4",
                               "language_production.blocks.layers.5", "modules_.language_cortex.transformer.layers.1",
                               "self_cortex.stack.layers.1"]
    # Here they are hollow: shapes on the meta device, out of the optimizer.
    assert set(report["hollow"]) == {"hippocampus", "language_cortex", "language_production", "self_cortex"}
    step = report["step"]
    assert abs(step["loss"] - step["reference"]) <= LOSS * abs(step["reference"])
    assert step["missing"] == [] and step["names"] == []
    assert step["shard_grads"] > 20                       # the shard's parts were trained there
    assert step["grads"] < GRADS, step
    assert step["weights"] < WEIGHTS * step["lr"], step
    assert step["target"] < SLOW_COPY * step["lr"], step
    assert step["trips"] > 0 and step["crossings"] > 0    # calls over the link, moves between cards here


def test_saved_across_machines_it_is_one_brain(report):
    assert report["loaded_names"] == []
    assert report["loaded_weights"] == 0.0
    worst, missing = report["loaded_moments"]
    assert worst == 0.0 and missing == []
    assert report["reloaded_weights"] == 0.0              # each part back from the file, by name


def test_by_day_the_living_brain_lives_across_machines(report):
    assert report["day_moment"] < 1e-12
    assert report["day_words"]
    assert report["day_trips"] > 0


def test_the_living_copys_share_comes_home_whole(report):
    # From the shard: every part, nothing hollow left, the same moment here.
    assert report["home_came"] == 6 and report["home_hollow"] == 0
    assert report["home_moment"] < 1e-12
    # Its shard lost: from the checkpoint the night started from, by name, and the buffers kept.
    assert report["restored_came"] == 6
    assert report["restored_moment"] < 1e-12
