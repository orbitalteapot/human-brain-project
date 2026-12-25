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
