"""A life's night across machines: the same night as on one machine, and a lost shard.

Two real processes on this CPU (``tests/core_night_run.py``, gloo on the loopback link):
a core shard service, and the Spark living the same night twice from the same checkpoint —
on one process, and with the workspace's later layers on the shard
(``brain/regionparallel/lifecore.py``). The night is the life's: relive (the day's moments
through the workspace), consolidate (text steps, undo points), connect (moments) and tune
with the owner's growth plan, one layer deeper and 64 units wider, trained as moments and
settled, after which the stages are cut again (a layer moves to the Spark).

* every phase measures the same losses, and the saved brain (whole, by name) has the one
  machine's weights and slow copy within float tolerance (micro-batches change the order
  of sums; nothing else differs);
* the living brain takes the night's brain from that checkpoint, grows its shape, and its
  next moment is the one-machine life's;
* an undo point holds on the shard too: a step taken and undone leaves every layer, on
  both machines, as it was; a practice night (it answers through the pipeline, then learns)
  that forgot is undone on both;
* a shard killed in the middle of a night abandons it: nothing is saved, the report says
  why, once and plainly; the next night, with the shard gone, trains on the Spark alone (the brain fits), or
  waits and says so (the owner's limit says it does not).

What this cannot show: NCCL, a real link's speed, a real Spark's memory, how a large brain
learns across machines (``docs/region-parallel.md``).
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
RUN = ROOT / "tests" / "core_night_run.py"


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    from brain.distributed.devices import Registry

    pytest.importorskip("torch.distributed")
    folder = tmp_path_factory.mktemp("night")
    registry = Registry(folder / "devices.json")
    (folder / "devices.code").write_text(registry.join_code(registry.add("core1"), "127.0.0.1:47475"))
    ports = [str(free_port()), str(free_port())]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", GLOO_SOCKET_IFNAME="lo",
               HOME=str(folder / "home"))
    shard = subprocess.Popen([sys.executable, str(RUN), "shard", *ports, str(folder)], env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        spark = subprocess.run([sys.executable, str(RUN), "spark", *ports, str(folder), str(shard.pid)],
                               env=env, capture_output=True, text=True, timeout=1200)
    finally:
        if shard.poll() is None:
            shard.kill()
        shard.communicate(timeout=60)
    assert spark.returncode == 0, spark.stdout[-3000:] + spark.stderr[-3000:]
    return json.loads((folder / "report.json").read_text())


def test_the_night_starts_across_machines_with_the_shard_building_its_own_layers(report):
    assert report["decision"] == "pipeline", report["why"]
    assert report["bounds_at_start"] == [0, 1, 3] and report["local_layers_at_start"] == 1
    assert "core1" in report["why"]


def test_every_phase_measures_what_one_machine_measures(report):
    nights = report["nights"]
    reference, split = nights["reference"], nights["split"]
    assert set(reference) == set(split)
    for phase in ("relive", "consolidate", "connect", "tune"):
        assert reference[phase]["values"]["kept"] == split[phase]["values"]["kept"], phase
        for name, value in reference[phase]["values"].items():
            if name in ("seconds", "room_to_grow_gb", "layers_left"):
                continue                    # the time taken; the room is the machines'
            assert split[phase]["values"][name] == pytest.approx(value, rel=1e-4, abs=1e-6), (phase, name)
    # The losses each phase reports in words, too (relive's, tune's learned and forgetting).
    for phase in ("relive", "tune"):
        words = lambda text: text.split(" room to grow")[0]          # noqa: E731
        assert words(reference[phase]["summary"]) == words(split[phase]["summary"]), phase
    assert "grew from 3 to 4 layers" in split["tune"]["summary"]
    assert "256 to 320 units" in split["tune"]["summary"]


def test_the_saved_brain_is_the_one_machines_and_the_stages_were_cut_again(report):
    worst, where, unmatched = report["weights"]
    assert unmatched == [] and worst < 1e-5, (worst, where)
    worst, where, unmatched = report["target"]
    assert unmatched == [] and worst < 1e-5, (worst, where)
    assert report["layers_saved"] == [4, 4] and report["hidden_saved"] == [320, 320]
    # Grown on the last stage, then cut again evenly: a layer moved to the Spark.
    assert report["bounds_after"] == [0, 2, 4] and report["local_layers_after"] == 2
    assert report["spooled_left"] == []          # the shards' stages came through disk, and went


def test_the_living_brain_takes_it_and_lives_the_same_next_moment(report):
    assert report["living_grew"] == ["4 workspace layers", "feed-forward 320 units"]
    # It takes exactly the brain the split night saved.
    worst, where, unmatched = report["tick_saved"]
    assert unmatched == [] and worst < 1e-6, (worst, where)
    # And that brain lives the moment the one-machine night's brain lives, up to the rounding
    # a whole night of training leaves: the two nights' weights agree to 1e-5 of the largest
    # (above), which a forward pass through the grown workspace carries to about 1e-4; a
    # machine with other BLAS kernels lands either side of that (GitHub's runner: 1.04e-4).
    # A night that trained a stage wrongly is off by orders of magnitude more.
    worst, where, unmatched = report["tick"]
    assert unmatched == [] and worst < 1e-3, (worst, where)


def test_an_undo_point_holds_on_the_shard_too(report):
    assert report["undo"]["moved"] > 0.0            # the step changed the brain, the shard's layers too
    assert report["undo"]["restored"] == 0.0         # and undoing it put every layer back exactly


def test_practice_runs_across_the_shard_and_is_undone_there_too(report):
    practised = report["practice"]
    assert practised["items"] > 0 and practised["slept"] and not practised["kept"]
    assert practised["restored"] == 0.0


def test_a_shard_lost_mid_night_abandons_it_and_saves_nothing(report):
    lost = report["lost"]
    assert lost["abandoned"] == "consolidate" and not lost["changed"]
    assert lost["lost"].startswith("core1 was lost during consolidate: it stopped answering")
    assert "nothing of tonight is saved" in lost["describe"] and lost["describe"].count(lost["lost"]) == 1
    later = [summary for phase, summary in lost["phases"] if phase in ("connect", "tune")]
    assert later and all(s == "skipped: the night was abandoned in consolidate" for s in later)
    assert report["checkpoint_untouched"]


def test_the_next_night_trains_alone_if_it_fits_or_waits_and_says_so(report):
    after = report["after_loss"]
    assert after["decision"] == "spark" and after["missing"] == ["core1"]
    assert "core1 did not come" in after["why"] and "this Spark alone" in after["why"]
    limited = report["limited"]
    assert limited["decision"] == "wait" and "nothing trains tonight" in limited["why"]
    assert limited["phases"]["kept"] is False and limited["phases"]["summary"].startswith("waits:")
    night = report["status"]["night"]                 # ./hbp status reads what the last night found
    assert night["decision"] == "wait"
