"""What recording costs the life: ticks per second with and without the research record,
and how many bytes of record an hour of life writes.

    python scripts/measure_capture_cost.py                       # the reference world, tiny brain
    python scripts/measure_capture_cost.py --world fake --ticks 500 --repeats 5
    python scripts/measure_capture_cost.py --preset spark-donor --modalities text,hearing,vision,scene

After one discarded warm-up run, each repeat lives ``--ticks`` ticks as fast as it can
(``--fast``) without recording and recording, in alternating order, each in a fresh world
with a fresh brain from the same seed (so every run lives the same ticks), and reports the
median. Recording is measured twice: at ``--state-hz`` of real time
(what a life does), and with its inside sampled on every tick (the most a tick can cost).
Ticks per second on a shared machine vary more from run to run than recording costs, so
the time spent inside the record's writer is also measured directly, per tick (rows made,
hashed, written and synced; the region hooks are in the "each tick" run's difference).
Bytes per hour are for a real-time life: five ticks a second, its inside once a second —
the rows a tick writes, from the run that recorded, scaled to an hour, plus 3600 state rows
of the size measured.

``docs/research/capture.md`` keeps the numbers this printed on the repository's machine.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

TINY = dict(model_dim=64, transformer_heads=4, memory_dim=96, transformer_layers=1,
            frame_encoder_layers=1, temporal_encoder_layers=1, auditory_layers=1,
            text_encoder_layers=1, language_production_layers=1, narrative_layers=1,
            video_frames=2, num_object_slots=3, image_size=32, patch_size=8,
            workspace_audio_tokens=4, workspace_text_tokens=4, workspace_memory_tokens=2,
            text_tokens=32, param_dtype="fp32", sequence_length=3, scene_objects=8,
            negative_queue_size=64, warmup_steps=2, lifetime_experience_hours=1.0)


def config(options):
    """The tiny brain (the tests'), or ``--preset``'s, with ``--modalities``; a life needs the scene."""
    from brain import modalities
    from brain.config import Config, apply_preset

    if options.preset:
        cfg = apply_preset(Config(), options.preset)
    else:
        cfg = dataclasses.replace(Config(), **TINY)
    cfg = dataclasses.replace(cfg, modalities=options.modalities)
    assert modalities.embodied(cfg), "a life needs the scene modality"
    return cfg


def live(options, cfg, where: Path, record: bool, state_hz: float):
    """One run: a fresh life in a fresh world from the seed, ``--warmup`` ticks untimed, then
    ``--ticks`` as fast as it can, recording or not. Returns its ticks a second, the milliseconds a tick
    spent inside the record's writer, and, when recording, the rows and bytes of each kind the record
    holds."""
    import live_in_world

    args = SimpleNamespace(
        world=options.world, checkpoint=where / "brain.pt", state=where / "world.state",
        name="Kit", kind="being", window="01:00-05:00", corpora=where / "corpora",
        journal=where / "journal.txt", workspace=where / "workspace", voice="", consult=[],
        no_mind=False, fast=True, total_steps=100, seed=options.seed, owner="Owner",
        research_root=where / "research" if record else None, no_research=not record,
        research_state_hz=state_hz)
    torch.manual_seed(options.seed)
    living = live_in_world.Living(args, cfg, torch.device("cpu"))
    living.run(ticks=options.warmup)
    spent = [0.0]
    if living.research is not None:          # the time inside the writer, measured directly
        write = living.research.write

        def timed(*a, **k):
            began = time.perf_counter()
            try:
                return write(*a, **k)
            finally:
                spent[0] += time.perf_counter() - began
        living.research.write = timed
    began = time.perf_counter()
    living.run(ticks=options.ticks)
    seconds = time.perf_counter() - began
    living.close()
    out = {"ticks_per_second": options.ticks / seconds,
           "write_ms_per_tick": 1000 * spent[0] / options.ticks}
    if record:
        kinds, sizes = {}, {}
        for path in sorted((where / "research" / "days").glob("*.jsonl")):
            for line in path.read_text(encoding="utf-8").splitlines():
                kind = json.loads(line)["kind"]
                kinds[kind] = kinds.get(kind, 0) + 1
                sizes[kind] = sizes.get(kind, 0) + len(line.encode("utf-8")) + 1
        out.update(kinds=kinds, sizes=sizes, ticks=options.ticks + options.warmup)
    return out


def main(argv=None) -> int:
    """The command line (the module docstring): a discarded warm-up, then ``--repeats`` rounds of the
    three runs (not recording, recording at ``--state-hz``, recording each tick) in alternating order,
    and the medians, the writer's time and the bytes an hour of life writes."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--world", default="inprocess", help="inprocess (the reference world) or fake")
    parser.add_argument("--modalities", default="text,scene")
    parser.add_argument("--preset", default=None, help="a brain preset (default: the tests' tiny brain)")
    parser.add_argument("--ticks", type=int, default=300)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--state-hz", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    options = parser.parse_args(argv)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    cfg = config(options)

    runs = {"off": [], "on": [], "every": []}
    writing = {"on": [], "every": []}
    recorded = None
    with tempfile.TemporaryDirectory(prefix="capture-cost-", dir=os.environ.get("TMPDIR")) as where:
        live(options, cfg, Path(where), record=False, state_hz=0.0)    # warm up, discarded
    for repeat in range(options.repeats):
        order = ["off", "on", "every"] if repeat % 2 == 0 else ["every", "on", "off"]
        for mode in order:
            with tempfile.TemporaryDirectory(prefix="capture-cost-", dir=os.environ.get("TMPDIR")) as where:
                result = live(options, cfg, Path(where), record=mode != "off",
                              state_hz=options.state_hz if mode == "on" else 1e9)   # 1e9 Hz: each tick
            runs[mode].append(result["ticks_per_second"])
            if mode != "off":
                writing[mode].append(result["write_ms_per_tick"])
            if mode == "every":
                recorded = result
            print(f"  repeat {repeat + 1} {mode:5s} {result['ticks_per_second']:7.1f} ticks/s", flush=True)

    off, on, every = (statistics.median(runs[m]) for m in ("off", "on", "every"))
    print(f"\n{options.world} world, {options.ticks} ticks x {options.repeats} (median):")
    print(f"  not recording            {off:7.1f} ticks/s  {1000 / off:6.2f} ms/tick")
    print(f"  recording, state {options.state_hz:g} Hz    {on:7.1f} ticks/s  {1000 / on:6.2f} ms/tick"
          f"  ({(1000 / on - 1000 / off):+.2f} ms, {(off / on - 1) * 100:+.1f}%)")
    print(f"  recording, state each tick {every:5.1f} ticks/s  {1000 / every:6.2f} ms/tick"
          f"  ({(1000 / every - 1000 / off):+.2f} ms, {(off / every - 1) * 100:+.1f}%)")
    print(f"  time inside the writer, measured: {statistics.median(writing['on']):.3f} ms/tick "
          f"(state {options.state_hz:g} Hz), {statistics.median(writing['every']):.3f} ms/tick "
          f"(state each tick); a real-time tick is {1000 * 0.2:.0f} ms")
    kinds, sizes, ticks = recorded["kinds"], recorded["sizes"], recorded["ticks"]
    state_row = sizes.get("state", 0) / max(kinds.get("state", 1), 1)
    per_tick = {k: sizes[k] / ticks for k in sizes if k in ("heard", "said", "action", "world")}
    hour = sum(per_tick.values()) * 5 * 3600 + state_row * 3600
    print(f"  rows per tick: " + ", ".join(f"{k} {kinds[k] / ticks:.2f}" for k in sorted(per_tick)))
    print(f"  bytes per tick: " + ", ".join(f"{k} {v:.0f}" for k, v in sorted(per_tick.items()))
          + f"; a state row {state_row:.0f}")
    print(f"  an hour of real-time life (5 ticks/s, state 1 Hz): {hour / 1e6:.1f} MB "
          f"({hour * 24 / 1e9:.2f} GB a day)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
