"""A life's night across machines: the same night as on one machine, and a lost shard.

Two real processes on this CPU (``tests/core_night_run.py``, gloo on the loopback link):
a core shard service, and the Spark living the same night twice from the same checkpoint —
on one process, and with the workspace's later layers on the shard
(``brain/regionparallel/lifecore.py``). The night is the life's: relive (the day's moments
through the workspace), consolidate (text steps, undo points), connect (moments) and tune
with the owner's growth plan, one layer deeper and 64 units wider, trained as moments and
settled, after which the stages are cut again (a layer moves to the Spark).

* every phase measures the same losses, and the saved brain (whole, by name) has the one
  machine's weights, slow copy and optimizer moments within float tolerance (micro-batches
  change the order of sums; nothing else differs);
* the living brain takes the night's brain from that checkpoint, grows its shape, and its
  next moment is the one-machine life's;
* an undo point holds on the shard too: a step taken and undone leaves every layer, on
  both machines, as it was; a practice night (it answers through the pipeline, then learns)
  that forgot is undone on both;
* a shard killed in the middle of a night abandons it: nothing is saved, the report says
  why, once and plainly; the next night, with the shard gone, trains on the Spark alone (the brain fits), or
  waits and says so (the owner's limit says it does not).

**In float64, so the CPU's last bits do not decide it.** The two nights add the same
terms in different orders (two micro-batches on two machines, one batch on one), and a
night of training carries those last bits on: Adam turns the last bits of a gradient near
its epsilon (the layer the night grew starts at zero) into a share of a whole step. Which
last bits a sum gets is the CPU's: the CPU wheel of torch picks its BLAS and vectorized
kernels by what the CPU has. In float32 the same night ended 4.8e-7 apart here; 1.34e-5
apart on one of GitHub's runners, which installs bitsandbytes and so trained with 8-bit
moments; and 4.9e-5 apart here with AVX2 kernels and bitsandbytes, past the margin of 1e-5
it had. Now both nights, and the shard, train in float64 throughout, with plain AdamW
whatever is installed (``core_night_run.exact`` and ``tiny``), and end about 1e-14 apart.

Measured on this machine with every CPU capability torch's and MKL's kernels can be held to
(``ATEN_CPU_CAPABILITY`` default, avx2 or avx512 with ``MKL_ENABLE_INSTRUCTIONS`` SSE4_2,
AVX2 or AVX512, and mixed), with 1, 2 and 4 threads (``HBP_CORE_TEST_THREADS``), and with
bitsandbytes installed: twice 30 runs of this file, three of each, and every comparison
held in every run; the worst of each check over them is its floor. (The practice night has
six seconds of the clock: in three runs with 4 threads a process on 4 cores beside other
tests, five to seven times slower than alone, it ran out of them before it learned.)
``HBP_CORE_TEST_PRECISION=float32`` gives the brain's own precision back, and ``islands``
float64 with what the brain computes in float32 on purpose left in float32 (its norms, its
losses, some running statistics): those islands alone kept the nights 1.9e-11 (AVX-512) to
3e-8 (no SIMD) apart.

=================  ===============================  ================  ================
check              margin                           floor, float64    floor, float32
=================  ===============================  ================  ================
losses             1e-10 relative (or absolute)     3.8e-15           1.8e-6
weights            1e-10 of the largest weight      1.4e-14           5.5e-7
slow copy          1e-10 of its largest             1.8e-16           6.1e-8
moments            1e-10 of the largest, each kind  3.7e-15           2.4e-7
next moment        1e-9 of its largest output       4.9e-13           2.0e-6
=================  ===============================  ================  ================

**A fault made on purpose is caught, by a wide margin.** After the honest night the Spark
lives the same night again on the same shard, from the same checkpoint, once for each fault
(``core_night_run.FAULTS``, made by the runner in the shard's process; nothing shipped is
touched), and measures it as it measured the honest one. The same in all 60 runs (a "fault"
that breaks nothing measures the honest night's floor, bit for bit):

====================  =======  =======  ========  =======  ===========
fault                 losses   weights  slow cp.  moments  next moment
====================  =======  =======  ========  =======  ===========
no_gradient           1.3e-5   6.1e-3   8.4e-5    0.13     0.21
dropped_micro_batch   9.6e-5   8.7e-3   1.0e-4    0.039    0.66
slow_copy_still       7.0e-10  1.2e-4   1.5e-6    7.4e-4   7.5e-3
units_not_copied      floor    4.3e-3   5.0e-5    0.069    0.092
moments_left_behind   floor    floor    floor     0.25 [*] floor
====================  =======  =======  ========  =======  ===========

[*] and the moved layer's moments are missing from the checkpoint by name. The weakest,
the slow copy that does not move, is about 15,000 times past its margin. In float32, with the
margins it had (1e-5 of the largest weight, 1e-3 of the next moment), the slow copy's own
check missed that fault (1.5e-6), the weights saw it by 17 times; and nothing saw the
moments left behind: it compared no moments.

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

#: The margins (the module's docstring says how they were chosen).
LOSSES, WEIGHTS, MOMENTS, TICK = 1e-10, 1e-10, 1e-10, 1e-9
#: A fault is caught by a wide margin: the check that names it is this many times past its margin.
WIDE = 100.0
#: Each fault the runner makes (``core_night_run.FAULTS``), the check that must catch it,
#: and its margin.
CAUGHT_BY = {"no_gradient": ("weights", WEIGHTS), "dropped_micro_batch": ("weights", WEIGHTS),
             "slow_copy_still": ("target", WEIGHTS), "units_not_copied": ("weights", WEIGHTS),
             "moments_left_behind": ("moments", MOMENTS)}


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
            assert split[phase]["values"][name] == pytest.approx(value, rel=LOSSES, abs=LOSSES), (phase, name)
    # The losses each phase reports in words, too (relive's, tune's learned and forgetting).
    for phase in ("relive", "tune"):
        words = lambda text: text.split(" room to grow")[0]          # noqa: E731
        assert words(reference[phase]["summary"]) == words(split[phase]["summary"]), phase
    assert "grew from 3 to 4 layers" in split["tune"]["summary"]
    assert "256 to 320 units" in split["tune"]["summary"]


def test_the_saved_brain_is_the_one_machines_and_the_stages_were_cut_again(report):
    assert report["dtype"] == "torch.float64"          # both nights trained in float64
    worst, where, unmatched = report["weights"]
    assert unmatched == [] and worst < WEIGHTS, (worst, where)
    worst, where, unmatched = report["target"]
    assert unmatched == [] and worst < WEIGHTS, (worst, where)
    # Its optimizer's moments by name, the shards' among them (the layer the re-cut moved too).
    worst, where, unmatched = report["moments"]
    assert unmatched == [] and worst < MOMENTS, (worst, where)
    assert report["steps_saved"][0] == report["steps_saved"][1] > 0
    assert report["layers_saved"] == [4, 4] and report["hidden_saved"] == [320, 320]
    # Grown on the last stage, then cut again evenly: a layer moved to the Spark.
    assert report["bounds_after"] == [0, 2, 4] and report["local_layers_after"] == 2
    assert report["spooled_left"] == []          # the shards' stages came through disk, and went


def test_the_living_brain_takes_it_and_lives_the_same_next_moment(report):
    assert report["living_grew"] == ["4 workspace layers", "feed-forward 320 units"]
    # It takes exactly the brain the split night saved.
    worst, where, unmatched = report["tick_saved"]
    assert unmatched == [] and worst < 1e-6, (worst, where)
    # And that brain lives the moment the one-machine night's brain lives: in float64 the
    # nights' moments agree to 1e-12 or better on any CPU; a night that trained a stage
    # wrongly is off by 1e-2 or more.
    worst, where, unmatched = report["tick"]
    assert unmatched == [] and worst < TICK, (worst, where)


@pytest.mark.parametrize("fault", sorted(CAUGHT_BY))
def test_a_fault_made_on_purpose_is_caught_by_a_wide_margin(report, fault):
    """The same night with one thing broken on the shard (``core_night_run.FAULTS``): the
    check that names it fails, by ``WIDE`` times its margin or more."""
    measured = report["faults"][fault]
    check, margin = CAUGHT_BY[fault]
    worst, where = measured[check][:2]
    assert worst > WIDE * margin, (fault, check, worst, where)
    if fault == "moments_left_behind":
        # The moved layer's moments are not in the checkpoint at all; its weights are right.
        assert any(".layers.1." in name for name in measured["moments"][2]), measured["moments"]
        assert measured["weights"][0] < WEIGHTS and measured["tick"][0] < TICK
    else:
        # A fault in training shows in the next moment too, by as wide a margin.
        assert measured["tick"][0] > WIDE * TICK, (fault, measured["tick"])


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
