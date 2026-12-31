"""A life on a small PC (8 or 16 GB of RAM, no GPU or a 4-6 GB card): ``brain/memory_budget.py``.

* the memory a life reads: the kernel's, its container's limit, the owner's word;
* the sizes it chooses from it scale with that memory and never rise above what was asked:
  its infancy's beings, its night's rows and text rows, its episodic ring, its day's ticks;
* a living life holds the ring and the ticks it was given, and loses no episode for it (the
  oldest go to the ring's archive, still recalled).
"""

from __future__ import annotations


import pytest
import torch

from brain import memory_budget as mb
from brain.memory_budget import GB, GIB, Brain, Memory, plan, read
from test_embodiment import tiny

#: The three small PCs: what their kernel reports (a little under the label), and a card.
EIGHT = Memory(7.6 * GIB, "an 8 GB PC")
SIXTEEN = Memory(15.3 * GIB, "a 16 GB PC")
SIXTEEN_CARD = Memory(15.3 * GIB, "a 16 GB PC", card=6.0 * GIB, card_name="a 6 GB card")


def test_the_memory_a_life_reads_is_the_kernels_its_containers_or_its_owners(tmp_path):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       16000000 kB\nMemFree:         9000000 kB\nMemAvailable:   12000000 kB\n")
    cgroup = tmp_path / "cgroup"
    cgroup.mkdir()
    machine = read({}, meminfo, cgroup, card=(0.0, ""))
    assert machine.total == 16000000 * 1024 and machine.available == 12000000 * 1024
    assert machine.source == "/proc/meminfo" and not machine.given
    (cgroup / "memory.max").write_text("max\n")                      # a container without a limit
    assert read({}, meminfo, cgroup, card=(0.0, "")).total == 16000000 * 1024
    (cgroup / "memory.max").write_text(str(6 * 2**30) + "\n")       # a container's own limit
    limited = read({}, meminfo, cgroup, card=(0.0, ""))
    assert limited.total == 6 * 2**30 and limited.available == 6 * 2**30
    assert limited.source == "the container's limit"
    v1 = tmp_path / "v1"
    (v1 / "memory").mkdir(parents=True)
    (v1 / "memory" / "memory.limit_in_bytes").write_text("9223372036854771712\n")  # v1: no limit
    assert mb.container_limit(v1) is None
    owner = read({mb.LIFE_MEMORY_ENV: "5"}, meminfo, cgroup, card=(4 * 2**30, "a card"))
    assert owner.given and owner.total == 5 * GB and owner.card == 4 * 2**30
    assert "HBP_LIFE_MEMORY_GB=5" in owner.describe() and "a card" in owner.describe()


def _brain(**changes) -> Brain:
    """A brain of the ``6gb`` preset's size in fp32 on a CPU (229M trainable, its vocabulary in
    bytes), as ``Brain.of`` counts it: weights 0.92 GB, training state 4.1 GB."""
    figures = dict(weights=0.92 * GB, state=4.1 * GB, day=0.05 * GB, row=0.9 * GB, fixed=0.0,
                   text_row=0.3 * GB, episode=2.8e3, capacity=100_000)
    figures.update(changes)
    return Brain(**figures)


def test_its_sizes_scale_with_the_memory_and_never_rise_above_what_was_asked():
    cfg = tiny("text,scene", episodic_capacity=250_000)
    small, middle, carded = (plan(cfg, _brain(in_ram=ram), memory, environ={})
                             for memory, ram in ((EIGHT, True), (SIXTEEN, True), (SIXTEEN_CARD, False)))
    huge = plan(cfg, _brain(), Memory(128 * GIB, "a Spark"), environ={})
    for sizes in (small, middle, carded, huge):
        assert 1 <= sizes.beings <= 4 and 1 <= sizes.night_rows <= 4 and 1 <= sizes.text_batch <= 4
        assert mb.FEWEST_EPISODES <= sizes.ring <= 250_000 and mb.FEWEST_TICKS <= sizes.day_ticks <= 20_000
        assert sizes.lines[0].startswith("[memory]") and len(sizes.lines) == 5
    # More memory, never less of anything.
    for name in ("beings", "night_rows", "text_batch", "ring", "day_ticks"):
        assert getattr(small, name) <= getattr(middle, name) <= getattr(huge, name), name
    # 8 GB: the system's 2 GB kept; one being and one row beside a 4.1 GB training state, said why.
    assert small.share == pytest.approx(7.6 * GIB - 2 * GB)
    assert small.beings == 1 and small.night_rows == 1 and not small.fits
    assert "1 being at once (of 4 asked" in small.lines[2] and "does not fit" in small.lines[1]
    assert small.ring < 250_000 and small.day_ticks < 20_000
    # 16 GB: room for more of its day; the Spark-sized machine keeps every default.
    assert middle.beings > 1 and middle.night_rows > 1 and middle.fits
    assert (huge.beings, huge.night_rows, huge.text_batch, huge.ring, huge.day_ticks) == (4, 4, 4, 250_000, 20_000)
    # A brain on its 6 GB card: its rows are the card's (one, beside 5 GB of state), its stores the RAM's.
    assert carded.night_rows == 1 and carded.ring == middle.ring and carded.day_ticks == middle.day_ticks
    # Never above what was asked, and its neighbours on the machine counted (HBP_NEIGHBOURS_GB).
    asked = plan(cfg, _brain(), SIXTEEN, beings=2, night_rows=1, text_batch=1, environ={})
    assert (asked.beings, asked.night_rows, asked.text_batch) == (2, 1, 1)
    crowded = plan(cfg, _brain(), SIXTEEN, environ={mb.NEIGHBOURS_ENV: "6"})
    assert crowded.share == pytest.approx(middle.share - 6 * GB) and crowded.beings < middle.beings


def test_a_life_given_its_sizes_lives_by_them_and_loses_no_episode(tmp_path):
    import live_in_world
    from brain.memory.episodic import EpisodicStore
    from test_growing_up import _args

    cfg = tiny("text,scene", episodic_capacity=250_000)
    args = _args(tmp_path, beings=4, night_rows=4)
    said = []
    sizes = mb.for_life(args, cfg, torch.device("cpu"), log=said.append, environ={mb.LIFE_MEMORY_ENV: "1.2"})
    assert sizes is args.memory_sizes and sizes.share == 1.2 * GB
    assert sum(line.startswith("[memory]") for line in said) == 5
    assert mb.for_life(args, cfg, torch.device("cpu"), log=said.append) is sizes      # decided once
    assert args.beings == sizes.beings and args.night_rows == sizes.night_rows
    assert sizes.ring < 250_000 and sizes.day_ticks < 20_000
    # Its old store, fuller than the ring it may hold now.
    store = EpisodicStore(cfg.model_dim, 250_000, identity_dim=cfg.identity_dim)
    for i in range(sizes.ring + 50):
        store.write(torch.randn(cfg.model_dim), text=f"moment {i}", timestamp=float(i))
    store.save(args.state.with_suffix(".episodes"))
    living = live_in_world.Living(args, cfg, torch.device("cpu"))
    try:
        ring = living.session.episodic
        assert ring.capacity == sizes.ring and len(ring) == sizes.ring
        assert living.recorder.limit == sizes.day_ticks
        ring.save(args.state.with_suffix(".episodes"))
        again = EpisodicStore.load(args.state.with_suffix(".episodes"))
        kept = {e.text for e in again.episodes if e is not None} | {row[3]["text"] for row in again.archive.rows()}
        assert kept == {f"moment {i}" for i in range(sizes.ring + 50)}           # every one, somewhere
        assert {row[3]["text"] for row in again.archive.rows()} == {f"moment {i}" for i in range(50)}
    finally:
        living.close()
