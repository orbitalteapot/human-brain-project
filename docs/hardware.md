# Hardware

*Moved here from the README, word for word: what size of brain each machine trains, and
what to watch for. The machines the life runs on (the DGX Spark, the world PC, the GPU PC,
the phones) are in [setup.md](setup.md); the training they serve is
[training.md](training.md).*

The brain's cortices use a current transformer block — RMSNorm, grouped-query
attention, SwiGLU, and rotary positions where the sequence is one-dimensional. That
matters for sizing as much as for quality: measured against the
`nn.TransformerEncoderLayer` stack it replaced, it stores **61% of the activation
memory** for 96% of the parameters, so every entry below is larger than it was.

| Machine | Brain | Batch × seq | Windows/step | Est. peak |
|---|---|---|---|---|
| 6 GB | 196M | 2 × 12 | 24 | ~4.3 GB |
| 8 GB | 264M | 3 × 12 | 36 | ~6.7 GB |
| 12 GB | 548M | 2 × 16 | 32 | ~8.5 GB |
| 16 GB | 688M | 3 × 16 | 48 | ~12.3 GB |
| 24 GB | 1.02B | 4 × 16 | 64 | ~18.4 GB |
| 32 GB | 1.41B | 5 × 16 | 80 | ~25.4 GB |
| **128 GB unified** (`--preset spark`) | **3.94B** | 10 × 16 | **160** | ~70 GB |

`--preset` sizes the brain; `python scripts/vram_probe.py --write` measures *your*
machine and writes a sidecar the trainers pick up. The probe is the authority — an
earlier revision of that table trusted linear arithmetic and asked a 32 GB card for
38 GB.

## A big-memory machine is not a bigger card

A Grace Blackwell desktop (DGX Spark and relatives) has 128 GB of coherent LPDDR5X at
roughly 273 GB/s — four times a 32 GB card's memory at about a quarter of its
bandwidth. **Bandwidth is the constraint, not capacity**, and it changes what to do
with the machine. Every optimizer step streams the whole training state twice, so the
useful shape is a *larger brain taking fewer, bigger steps* rather than the same brain
going faster.

Two consequences that are easy to get backwards:

**Gradient checkpointing stays on**, despite the headroom. Measured against each
other, the same 3.9B brain without recompute fits 64 windows per step; with recompute
it fits 160. Recompute costs ~30% more arithmetic, and arithmetic is the cheaper
resource here. Switching it off to "use the memory" is the trade run backwards.

**A fifth of the machine is left alone.** The pool is shared with the operating system,
the page cache and twenty cores of video decoding — nothing like the one gigabyte of
allocator slack a discrete card needs. `pin_memory` is also switched off
automatically: pinning stages a copy that unified memory does not make.

```bash
python run_pipeline.py --days 60 --preset spark --gpu-decode --workers 8
```

## Watch for the silent optimizer fallback

`build_optimizer` tries bitsandbytes, then torchao, then plain AdamW — and plain AdamW
keeps fp32 moments, **13.4 bytes per parameter instead of 7.4**. Every figure above
assumes the 8-bit path. On aarch64, where a bitsandbytes wheel may not exist, that
fallback pushes the 8, 16, 24 and 32 GB entries past their card. The trainer now prints
which backend it got and what the state costs; believe it over the table. `pip install
torchao` is usually the fix.

The 128 GB entry is the only one where the fallback still fits, at about 92 GB.

## Two cards

Do **not** combine a mismatched pair for one training run. Data-parallel over 16 GB and
32 GB is limited by the smaller card: 2 × 48 = 96 windows at 688M, against the 80
windows at 1.41B the 32 GB card reaches alone. Use them for different jobs instead —
the lock in [`runlock.py`](../brain/runlock.py) is per device, so a conversation takes the
free card by itself rather than falling back to the CPU:

```bash
python run_pipeline.py --days 60 --preset 32gb --device cuda:0
python live.py                                  # takes cuda:1 on its own
```

Or grow two cortices at once, which one card cannot do:

```bash
python train_reading.py corpora/text  --preset 32gb --device cuda:0
python train_vision.py  corpora/video --preset 16gb --device cuda:1
```

## Growing the main brain

The core — workspace, memory, self, choosing, drives — trains on the Spark. It can grow,
and the owner can give it more to grow into. What decides how far is measured, not set.

**The room to grow** (`brain/growth/budget.py`). Every start and every night the budget is
measured on the core's device: its memory as the driver reports it, less a headroom (a
fifth of a unified pool, at least 16 GiB; a gigabyte of a card), less what stays resident
beside the training state — activations at the training batch, the episodic stores at full
capacity, a local teacher, the life's own copy of the weights while the night trains a
second, and on the Spark the other containers' share (page, record writer, coordinator,
door, gateway, and the self-change gate at its 16 GB limit: estimates, listed one by one,
`HBP_NEIGHBOURS_GB` replaces them). What is left is what weights, gradients, Adam moments
and the slow copy may take, at the bytes per parameter of the optimizer *actually built*
(the trainer records it). Before this, every tuner was built without a budget and growth
was bounded only by 48 layers. A tuner nobody measured a budget for does not grow now, and
`--memory-budget-gb` can only lower the measured figure.

```bash
python -m brain.growth room --checkpoint checkpoints/life.pt     # ./hbp check prints it too
```

The `spark` preset on a GB10 as the budget computes it (a simulated device: these are the
module's own estimates, not a measurement on a Spark):

| | 8-bit AdamW | plain AdamW (fp32 moments) |
|---|---|---|
| the training state may reach | 45.8 GB | 45.8 GB |
| training state now (4.20B) | 31.1 GB (7.4 B/param) | 56.3 GB (13.4 B/param) |
| room to grow | **14.7 GB, about 20 more layers** | **none** |
| `./hbp grow --plan` | 24 → 29 layers, 6,912 → 10,816 units, 5.41B, over 7 nights | nothing to grow |

So the silent optimizer fallback above matters twice: on plain AdamW the preset itself is
past what the Spark can give it with the life running beside it, and it will not grow.

**Three ways to grow, each keeping what it computes** (`brain/growth/ops.py`):

* **deeper** — a workspace layer appended with its output projections at zero: an exact
  identity until training moves them;
* **wider** — new feed-forward units in every workspace layer, Net2Net-style: each copies an
  existing unit's incoming weights with a little noise and starts with outgoing weights of
  zero, so the outputs are unchanged at the moment of growth (to float rounding) and the new
  units diverge from the copies from the first step (Net2Net's split of outgoing weights
  leaves copies that never diverge under Adam). Adam's moments are extended in place: old
  entries kept, new first moments zero, second moments the copied unit's;
* **remembering more** — the episodic stores' capacity raised by half, every episode kept
  and found as before (taken only when the stores are nearly full).

Each refuses past the budget, which it measures itself (a budget a caller passes can only
make it stricter), and can be undone; the night checks the brain it ends with and undoes
whatever grew past the budget, whoever grew it. The model's width (`model_dim`) is the whole
brain's residual stream and does not grow; a grown brain rebuilds from its config sidecar
(`transformer_layers`, `workspace_ffn_hidden`, `episodic_capacity`), and its Adam moments
load by parameter name (`optimizer_names` in the checkpoint).

**The night chooses** among them (`brain/agency/tuning.py`: `grow`, `widen`, `remember`)
once practice has stopped paying, with the same credit it gives every plan: untried first,
then by what each did for it. What grew is trained on the night's rows read as moments and
kept only if held-out moments are better with it than without it
([night.md](night.md#growing-inside-the-budget)); new units are tried as a feed-forward of
their own beside each layer's until then, and folded in when they stay.

**The owner asks** after adding hardware:

```bash
./hbp grow --plan      # the largest brain the Spark now allows; changes nothing
./hbp grow             # asked: the next nights grow it, one step each, in the night's tune phase
./hbp grow --status    # how far it has come
```

The plan is measured again and spends most of the room (85%: the rest is for the estimates'
error) on a deeper and wider workspace, alternately, and on memory when it is filling. Each
night takes the next step, checked against that night's budget (one that no longer fits
waits, and says so). It never shrinks. Each step is a `growth` episode in its autobiography
("I grew, as my owner asked: …") and a `night` row with phase `growth` in the research
record, and `brain/eval/growth.py` holds the continuity checks `body_change.py` holds for a
new body: every tensor carried, the autobiography kept with the growth told, self-predictions
unchanged, every memory found (tests/test_growth_*.py).

**Beyond one machine** the workspace can be pipelined over core shards
([region-parallel.md](region-parallel.md#the-core-across-machines)): a second Spark on the
direct cable, or a large GPU on its own link.

What only the real machine can show: the activation and neighbour figures (the probe and
`free` measure what they can; the budget refuses past what the device reports free right
now), whether 85% is the right share to spend, and how a grown workspace trains.
