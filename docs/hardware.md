# Hardware

*What size of brain each machine holds, and what to watch for. First the owner's
machines and the largest life they hold, part by part (computed, measured or estimated,
each said); then, moved here from the README, the sizes each card trains. Setting the
machines up is [setup.md](setup.md); the training they serve is
[training.md](training.md).*

## The owner's machines, and the largest brain they hold

A DGX Spark (128 GB of memory shared by its CPU and GPU), a PC with a 32 GB card, a PC with
a 16 GB card, two PCs with a GeForce GTX 1080 each (8 GB, Pascal: helpers for inference only,
[below](#cards-older-than-turing-the-gtx-1080s-as-helpers)), and phones. **The Spark holds
only what is trained**, so the brain gets all
of it: every borrowed model that is not trained there runs on a GPU PC (the senses' frozen
encoders, the speaker model, the teacher, the speech recogniser), and the phones run the
people's small models. The donor is the one exception, because its layers *become* the
brain's at the run's start. Set up with `./hbp setup spark --preset spark-max`, `./hbp setup
gpu --card 32gb` and `./hbp setup world gpu --card 16gb` ([setup.md](setup.md)).

| Machine | What runs there | Memory each part takes (GB) | Total | Headroom |
|---|---|---|---|---|
| **DGX Spark**, 128 GB | the life with `spark-max`: an 8.06B-parameter brain (the Qwen3.5-4B base model's layers as its language, the self grown), its record's writer, its pages, the gate container | **by night**: the living brain 16.1, the night's trainer (weights, gradients, 8-bit moments, EMA target) 55.6, a relived day's activations (4 x 16 windows) 22.3, two episodic stores at half a million episodes each 6.4, allocator slack 5.0; **by day**: the living brain 16.1, a fork for the daily battery or a protocol and the checkpoint it loads 35.4, the session's store 3.2, the gate container's limit 16 | night 127, day 97 | 21 kept in every phase (the OS 6, the other containers 3, the life's runtime 4, page cache 8), and 1 more at the peak |
| **GPU PC**, 32 GB card | `features`: DINOv2 ViT-L/14, Whisper large-v3-turbo's encoder, the speaker model; `teacher`: Qwen3.5-27B in 4-bit; the being's web gateway (`web-net`, `gateway`, `searxng`: the `gateway` role, moved off the Spark so it can be cut off the internet) | on the card: DINOv2-L 2.1, Whisper's encoder 1.8, speaker model 0.4, the teacher 21.9 (18.9 of weights, 3 for a 4,096-token row), two CUDA contexts 1.2; in the PC's own memory: the gateway ~1-2, a little CPU, no GPU | card 27.4 | card 4.6 (14%) |
| **World PC**, 16 GB card | `world` (Godot: the house, the being's eyes), `asr`: Whisper large-v3 (the full model), `people`, `library` | the world 6 (medium quality), Whisper large-v3 4.6, a CUDA context 0.6 | 11.2 | 4.8 (30%) |
| **GTX 1080 PCs**, 8 GB card each (Pascal, 6.1) | one helper role each, inference only, in fp32, from the Pascal helpers' image: the senses (`encoders`), or the speech recogniser (`asr`: Whisper turbo), or the household's models (`people`, under llama.cpp) | the senses: DINOv2-L 2.0, Whisper's encoder 2.7, speaker model 0.7, a CUDA context 0.6; or Whisper turbo whole with four uploads at once 5.1 and its context 0.6; or Qwen3-1.7B (Q4_K_M) for four people 3.4 and its context 0.6 | 6.0, 5.7 or 4.0 | 2.0, 2.3 or 4.0 (25-50%) |
| **Phones** | the people's small models (llama.cpp), aux brains | a 1.7B model in 4-bit ~1.1 each | | |

The same machines with `spark-donor` (the 2B base model's layers, as before): 4.08B
parameters, peak 89 GB (infancy) of 128 — and it fits without the
8-bit optimizer too. One GPU PC of 12 GB for every host (`--card 12gb`, the default, as
the project began) is over its card by these estimates once the teacher scores a
4,096-token row (~16.6 GB of parts on a 12 GB card): with two PCs the teacher belongs on
the 32 GB one.

### What is computed, what is measured, what is estimated

* **Computed** (exact for the configuration): every parameter count, on PyTorch's meta
  device (no memory, no download; `brain.hardware.meta_counts`), and so the weights,
  gradients, EMA target and the episodic stores' tensors. The donors' shapes are the Qwen3.5
  configurations *as recalled* (`brain.hardware.DONOR_SHAPES`: the 2B's reproduces the
  4.08B this project counted for `spark-donor` with its body, the 9B's equals `transformers`' own
  defaults); the run reads the real `config.json` and the plan is recomputed from it by
  `./hbp check` and `scripts/preflight.py` once the donor is fetched.
* **Measured here, on this repository's 4-core CPU**: the optimizer's state (torchao's
  8-bit AdamW holds 2.03 bytes a parameter for its two moments; plain AdamW keeps its
  moments in the weights' dtype, 4 bytes on bf16 weights), Python's memory per stored
  episode (~0.6 KB, 1 KB counted), and the **activations** of a training step:
  `scripts/vram_probe.py --activations` runs the preset's brain with every depth, token
  count, head count and head size real and only its residual, feed-forward and memory
  widths scaled down (widths 32 and 64 at two and four windows with an 8,192-token
  vocabulary; widths 128 and 256 with the full 248,320 for the vocabulary's own term, on
  the 2B's structure, whose lexicon the 4B's shares), each point in a process of its own
  under 1.5 GB, and fits what it holds as linear in each (`brain.hardware.ACTIVATION_FITS`).
  At the life's 4 x 16 windows a step holds ~14.8 GB at `spark-donor`'s width and ~22.3 GB
  at `spark-max`'s. Held out, the point at width 128, four windows and the full vocabulary
  was predicted to 0.01% (516.73 MB against 516.66). That is a 10-40x extrapolation in
  width: on a GPU flash attention holds less than the CPU's, so it leans high, and
  `scripts/vram_probe.py` on the Spark, at full width, is the authority.
* **Estimated**: the headroom (the OS, the other containers, the life's runtime, the page
  cache), the allocator's slack (5%), the working memory of the life by day (2 GB), and
  everything on the GPU PCs (the frozen models' published parameter counts at their
  precision, plus an allowance for one request; the world's from
  [realistic-world.md](realistic-world.md)'s VRAM table). **Nothing has run on the Spark
  or on the two PCs.**

### The Spark, phase by phase

`brain.hardware.life_plan` holds the life to the Spark in each part of its day and night
(`python scripts/preflight.py --preset spark-max` prints it; `./hbp check` on the Spark holds
the machine to it). GB, with the 21 GB of headroom and the allocator's slack inside every
figure:

| Phase | what it holds beyond the headroom | `spark-donor` | `spark-max` | `spark-max`, no 8-bit optimizer |
|---|---|---|---|---|
| day | the living brain, a fork and its checkpoint, the gate | 76 | 97 | 97 |
| infancy | the trainer, 4 x 16 windows, the gate | 89 | 123 | 139 |
| night | the living brain beside the trainer, a relived day, two stores | 87 | 127 | 143 |
| night, self-change | the same at rest, the gate | 87 | 119 | 136 |
| night, start | the checkpoint loading beside the living brain | 75 | 110 | 127 |
| pipeline | the trainer at the preset's batch | 87 | 113 | 130 |

* **Day**: the living brain (bf16, no gradient) and its working memory, the session's
  episodic store, a fork (the daily battery at 05:30, or a researcher's protocol: its
  weights, its copy of the store, and the checkpoint it is loading), the gate container at
  its limit (a self-change the owner asked for).
* **Infancy**: the accelerated days, a trainer stepping 4 beings x 16 windows and its
  compressed nights; no living copy beside it.
* **Night**: the living brain kept for the page and the Mind, the night's trainer, a
  relived day's activations (4 rows x 16 windows), both episodic stores (the session's
  and the trainer's).
* **Night, self-change**: the improve phase testing a change to its code in the gate
  container (at its 16 GB limit) beside the trainer at rest.
* **Night, start**: the trainer loading the checkpoint (weights, EMA target and moments)
  beside the living brain.
* **Pipeline**: `run_pipeline.py` training on a recorded life, the life stopped, at the
  preset's batch (`spark-max`: 6 x 16 windows; `spark-donor`: 10 x 16).

**Sight at 448 px moves none of these figures.** DINOv2 reads 448-pixel frames (32 × 32
patches) at the presets that borrow vision, pooled 4 × 4 to the same 8 × 8 scene grid, so
the brain, its activations and its features in flight are what they were at 224 (0.28 GB
for `spark-donor`, 0.36 for `spark-max`, in the night's phase). What 448 adds is the day's
frames the life keeps for its night: 20,000 ticks of 448 × 448 × 3 bytes are 12.0 GB (3.0
at 224), which this plan never counted. Held in memory, they put `spark-max`'s night at
138 GB (129 at 224): over. So the life now keeps them on disk, one file for each closed
stretch with its leading frames (`Recorder(spill=...)`, under `$HBP_DAY_FRAMES_DIR` or
`~/.cache/hbp/day-frames`: ~17 GB of the Spark's disk a day at 448), and holds only the
stretch being lived and the one being relived (`brain.hardware.day_frames_gb`). The files
go when the night has relived them; a life that crashed or was killed before its night
leaves its folder behind, and the next life to start deletes every such folder whose
process has ended (`sweep_day_frames`), so a run of crashes cannot fill the disk. With them
there, `spark-max`'s night is 125.6 GB with the full 248,320-token vocabulary (2.4 to
spare) at either size, and `spark-donor`'s peak 88.0 (infancy, 40 to spare).

On the GPU PC, DINOv2's card memory does not move either (a shard's frames go through it in
passes sized to the image: `FRAMES_PER_PASS`), but its work does: DINOv2-L is 724 GFLOP a
frame at 448 against 162 at 224 (DINOv2-B 214 against 46), counted with a random model of
its shape; on this CPU 5.9 s a frame against 1.3. The feature sources now send each frame
to the hosts once however many windows hold it (`FrameMemo`), where every tick used to
send its whole window of 8: a live being asks ~3.6 TFLOP a second of DINOv2-L at 448 (5 new
frames), an accelerated step of 4 beings x 16 ticks 64 frames, ~46 TFLOP, a relived night
step 92 frames, ~67 TFLOP — at an assumed ~50 TFLOPS that the card sustains in fp16 beside
the teacher (an estimate: the host measures its own at start), 7% of the card, 0.9 s and
1.3 s, less than 224 px cost before (512 frames a step at 162 GFLOP: 83 TFLOP).

### Sharper sight as growth: a 16 × 16 scene grid

A brain may grow a scene grid twice as fine (`brain/growth/ops.py`: `sharpen`; DINOv2's
32 × 32 patches at 448 px pooled 2 × 2), never a preset's default. At the moment it grows it
computes exactly what it did: each fine token begins as its parent (the 2 × 2 children's
features pooled back to the coarse grid, the parent's position) and a gate a channel wide,
zero at birth, opens it to its own feature and position (`brain/regions/borrowed.py`:
`grow_grid`). Four identical tokens weigh what one did in slot attention without any
bias: its softmax runs across the slots for each token, and each slot's update is a
weighted mean over the tokens, whose numerator and denominator four copies scale alike.
The hosts pool in steps of 2 rounded to fp16, so the finer features pooled are the coarse
grid's bit for bit (`tests/test_growth_sight.py`). The scene tokens reach the core only
through the slots (12 a frame): the workspace's inputs are the same in number; what grows
is the grouping over four times the tokens, the decoder that rebuilds every patch, and
vision's features in flight.

What it costs, by `brain.hardware.life_plan` with the grid's activations measured
(`GRID_16_FIT`: `scripts/vram_probe.py --activations` at grids 8 and 16, the forward's
peak, an upper bound), GB of 128 with the headroom inside:

| phase | `spark-donor` 8 × 8 | `spark-donor` 16 × 16 | `spark-max` 8 × 8 | `spark-max` 16 × 16 |
|---|---|---|---|---|
| day | 75.6 | 75.6 | 95.8 | 95.8 |
| infancy (4 x 16 windows) | 88.0 | 100.0 | 121.6 | **136.7** |
| night | 86.1 | 98.1 | 125.6 | **140.7** |
| night, self-change | 86.3 | 86.3 | 117.8 | 117.8 |
| night, start | 74.6 | 74.6 | 109.1 | 109.1 |
| pipeline (the preset's batch) | 86.4 | 116.4 | 112.1 | **134.7** |
| peak, to spare | 88.0, 40.0 | 100.0, 28.0 | 125.6, 2.4 | 140.7, **12.7 over** |

Per window the finer grid holds ~166 MB more at `spark-donor`'s width and ~208 MB at
`spark-max`'s, and its features are four times as many (257 tokens a frame: 3.2 MB a
window for DINOv2-B, 4.2 for -L). Its compute: the brain's forward for a moment grows by
0.34 TFLOP at `spark-max`'s width (0.67 to 1.01, counted at three small widths and fitted;
the slot decoder is most of it) and by ~0.22 at `spark-donor`'s (from the same formula), so
a training step's compute by about half where the step is the brain's forward and
backward. DINOv2's own work on the GPU PC does not change (the same frames, pooled less).

**So `spark-donor` can afford it** (28 GB still to spare at its peak), **`spark-max` cannot**
(over at night by 12.7 GB, in its infancy by 8.7, in the pipeline by 6.7). The owner chooses:
`./hbp grow --plan --sight` shows whether the budget measured on the Spark now allows it,
and `./hbp grow --sight` asks for it — its step comes first, and a night takes it only if
that night's budget allows it too; it is recorded as growth (its autobiography and a
`night` row with phase `growth`), and the night's tuner never chooses it by itself.

### Why not bigger

* **The 9B donor does not fit.** Its decoder alone is 9B parameters (untied embeddings,
  32 layers at 4,096): with 8 workspace layers the brain counts 15.2B, whose training
  state is ~102 GB before a living copy, an activation or a store.
* **A deeper workspace on the 4B donor** (24 layers: 8.94B) is over the night by
  8 GB.
* **A million episodes a store**, as `spark-donor` keeps, puts `spark-max`'s night 6 GB
  over (the session's store and the night trainer's, 6.4 GB each at width 2,560), so it
  keeps half a million: full in three weeks to half a year of life rather than six weeks
  to a year, and the nights' consolidation and pruning are what keep it from filling.
  The margin left is thin (~1 GB beyond the 21 GB of headroom): if the Spark's own measure
  of the night is higher, a smaller `--set episodic_capacity=` gives it back before the
  brain has to shrink.
* **Without an 8-bit optimizer** `spark-max` is over by 15 GB at night. The 8-bit
  path is expected on the Spark: bitsandbytes 0.51.0 publishes a manylinux aarch64 wheel
  whose CUDA 13.0-13.5 libraries carry sm_121 code (the GB10's), read from the wheel itself
  where this was written, and the image installs it (torchao, pure Python, is the second
  8-bit backend). `scripts/preflight.py` says which backend loads; if neither does, run
  `spark-donor`.
* **With undo snapshots in memory** `spark-max` would not fit either: a night's phases
  snapshot the weights and the EMA target to undo a change that made it forget, up to two
  at a time (23 GB each). Where the GPU shares the CPU's memory there is no "off the
  device", so `brain/agency/sleep.py` now writes them to disk there (`~/.cache/hbp/snapshots`
  in the life's home, or `$HBP_SNAPSHOT_DIR`), a few seconds each.

### Found while sizing

* **The fallback optimizer was over-counted.** Plain AdamW keeps its moments in the
  weights' dtype: 9.4 bytes a parameter on bf16 weights, not the 13.4 the planner assumed
  (it took them for fp32). Measured, and `brain.hardware.optimizer_state_bytes` corrected.
* **The night holds two brains.** The living brain stays for the page while the night's
  trainer (a second copy, with gradients, moments and EMA target) trains; the earlier
  sizing counted one training run only.
* **The life had no teacher.** A new life (`run_life.py`) never asked for its preset's
  teacher, so a `spark-donor` life stopped at its start (a donor needs its teacher's
  vocabulary) and its nights had nothing to distil. It now takes the preset's teacher and
  vocabulary as the trainers do (`--teacher`, `auto` by default).
* **The Spark was suggested a card's preset.** `scripts/preflight.py` read its 128 GB as a
  card and suggested `32gb`; a unified machine is now held to the life's plan.

### Still to verify on the machines

* that `Qwen/Qwen3.5-4B-Base`, `Qwen/Qwen3.5-27B`, `facebook/dinov2-large` and
  `openai/whisper-large-v3` are on Hugging Face under those names (it was not reachable
  from here; the 27B is named by the installed `transformers`' Qwen3.5 configuration), and
  the 4B's real shape (`./hbp fetch` on the Spark, then `./hbp check`);
* the activations at full width on the GPU (`scripts/vram_probe.py --preset spark-max` on
  the Spark), the seconds per step, and whether PyPI's PyTorch wheels carry GB10 kernels;
* that bitsandbytes' 8-bit optimizer loads in the Spark's image, and its 4-bit teacher on
  the 32 GB PC (the teacher prints what it holds when it loads);
* the world's VRAM at the being's 512 x 512 eyes, and Whisper large-v3's latency on the 16
  GB card (`docs/realistic-world.md` estimates turbo's; large-v3's decoder is eight times
  deeper);
* what the OS and the containers really take beside the life (`./hbp check`'s memory row
  holds the Spark to the plan with them counted as estimated);
* on the GTX 1080s: that the Pascal helpers' image builds there (its build checks its torch
  has Pascal code), what the hosts really hold in fp32 (they print it when they load), and
  how fast the card encodes (the feature host measures its own throughput at start).

## Cards older than Turing: the GTX 1080s as helpers

*What a card can run is told by its **compute capability**, not only its memory
(`brain/machines.py`: `card_abilities`, `refusal`). A GeForce GTX 1080 is Pascal, 6.1: it
serves the brain inference, one helper role a card, and trains nothing.*

**Why a 1080 cannot run the main image.** The images take PyTorch from PyPI, now a CUDA 13.2
build. Its code is for sm_75, 80, 86, 90, 100 and 120 (read from torch 2.16.0+cu132 itself,
`torch._C._cuda_getArchFlags()`): Turing and newer. CUDA 13 has no code for Pascal at all, so
no later build of it will run there either. And Pascal has no bf16, and a GeForce 10xx runs
fp16 at 1/64 of its fp32 rate (the throughput table of NVIDIA's CUDA programming guide): the
brain's training (bf16) does not belong there, and its inference runs in fp32.

| Card (compute capability) | Image it runs | Inference in | Trains | Roles it may run |
|---|---|---|---|---|
| Maxwell, Pascal, Volta (5.0-7.2): a GTX 1080 is 6.1 | the Pascal helpers' (`hbp:pascal`) | fp32 (fp16 on 5.3, 6.0, 6.2 and 7.x, whose fp16 is fast) | no | the senses, the speech recogniser, the household's models |
| Turing (7.5) | the main image (`hbp:gpu`) | fp16 | yes, but no bf16 of its own | those, and the teacher |
| Ampere and newer (8.0+): the 5080 and 5090 are 12.0, the Spark's GB10 12.1 | the main image | fp16 | yes | every role, a core shard too |

A role a card cannot run is refused with why, wherever it is asked for: "the teacher needs
Turing or newer: this card is Pascal (6.1); it runs from the main image, whose PyTorch (CUDA
13.2) has code for 7.5 and newer only", or "a core shard needs Ampere or newer: this card is
Pascal (6.1); it trains the brain's layers in bf16". A region host on such a card refuses to
train a sense the same way.

**The Pascal helpers' image** (`deploy/container/Dockerfile`, `VARIANT=pascal`; `./hbp` builds
it by itself for a card older than Turing) is the same image on another torch: **torch
2.7.1 from PyPI**, the newest official torch on PyPI with Pascal code. Its Linux x86_64
wheel is PyTorch's CUDA 12.6 build (PyPI's metadata: it requires
`nvidia-cuda-runtime-cu12==12.6.77`), it has a wheel for the images' Python 3.13, and the
wheel's own `torch/include/ATen/cuda/CUDAConfig.h`, read from files.pythonhosted.org by HTTP
range requests (one small file, not the 821 MB wheel), says what it was compiled for:
`compute_50/sm_50`, 60, 70, 75, 80, 86 and 90. A 6.1 card runs sm_60's code (CUDA runs code
built for X.y on any X.z with z >= y), and PyTorch 2.7.1's memory-efficient attention runs on
sm_50 to sm_120 (its `sdp_utils.cpp`), so DINOv2 and Whisper never hold an attention matrix
there. On PyPI, 2.8.0 is a CUDA 12.8 build that starts at sm_70, and 2.11 and later are CUDA
13. (PyTorch's own build tables say its cu126 wheels on download.pytorch.org kept sm_50 and
sm_60 up to 2.14.1, and 2.15 has no cu126 at all; that index was not reachable from where
this was written, so the image takes the build that was read.) transformers 5.27.1 needs
torch 2.6 or newer, and every torch function `brain/` and `world/` call is in 2.7 (checked by
name, not run: a 2.7.1 wheel was not installed here). The image
has no bitsandbytes (no teacher, no optimizer there), and its build stops with the reason if
its torch has no Pascal code, or if a later transformers turns torch 2.7.1 off (then pin
transformers for it).

**The NVIDIA driver on a 1080 PC**: 525.60.13 or newer for the image's CUDA 12.6, and 570 or
newer for llama.cpp's CUDA 12 server image (the household's models: its Pascal code is PTX
from CUDA 12.8, compiled for the card when it first starts); and no newer than the 580 branch,
which NVIDIA has said is the last to support Pascal. So: the 580 branch, with the NVIDIA
Container Toolkit as on the other PCs.

### What fits on an 8 GB 1080

Every size below is counted or measured, not guessed. The parameters are counted on
PyTorch's meta device from each model's configuration (`brain/machines.py` `FROZEN` and
`HOUSEHOLD`; `tests/test_pascal_helpers.py` counts them again): DINOv2-L 304,368,640,
Whisper large-v3-turbo 808,878,080 (its encoder 636,968,960), large-v3 1,543,490,560,
WavLM Base+ with its x-vector head 101,112,153, Qwen3-1.7B 1,720,574,976. The working memory
of one request was measured in fp32 on this repository's CPU, at its real size, with one layer
at full width (a layer's activations are let go before the next runs, so depth does not add
to the peak), as the process's peak resident memory above what it held before:

| Request (fp32) | Working memory, measured |
|---|---|
| DINOv2-L, 16 frames at 448 px (one pass of a shard) | 0.76 GB (DINOv2-B: 0.57) |
| Whisper's encoder, a shard of 16 two-second windows | 0.14 GB |
| WavLM Base+ (speaker model), one 20 s utterance | 0.34 GB |
| Whisper turbo as the recogniser: a 30 s window to its longest transcript (444 tokens, the scores kept) | 0.47 GB (large-v3, its 28 more decoder layers' caches counted exactly: 1.03) |

The plan for an 8 GB card older than Turing is `8gb-pascal`: the weights at 4 bytes a
parameter, the measured working memory (the recogniser's for its four uploads at once,
`world/asr_host.py` `MAX_UPLOADS`), a CUDA context of 0.6 GB a process (an estimate), and
10% of the card kept free (7.2 GB usable):

| On one 1080 | GB | Fits |
|---|---|---|
| the senses at `spark-max`'s size (`encoders`): DINOv2-L 2.0, Whisper's encoder 2.7, the speaker model 0.7, a context 0.6 | 6.0 | yes, 1.2 to spare (2.0 of the card free) |
| the senses at `spark-donor`'s (DINOv2-B) | 5.0 | yes |
| the speech recogniser (`asr`): Whisper turbo whole 3.2, four uploads 1.9, a context 0.6 | 5.7 | yes, 1.5 to spare |
| the household's models (`people`): Qwen3-1.7B in Q4_K_M 1.05 (4.9 bits a weight, llama.cpp's own figure for Q4_K_M), a 4,096-token fp16 cache for each of the four people 1.9 (exact from its shape), compute buffers ~0.5, a context 0.6 | 4.0 | yes, 3.2 to spare |
| Whisper large-v3 whole as the recogniser | 7.8 for one upload, 10.9 for four | no: the helpers serve turbo |
| two of the helper roles | 9.7-11.7 | no: one helper role a card |
| the teacher, a core shard, the life | | refused: Pascal (6.1) |

`./hbp add --join` takes the senses on a 1080 by default and asks before a second helper
role; two that do not fit one card are refused with these numbers.

### What the 1080s take off the 32 GB and 16 GB PCs

| Moved to a 1080 | Frees, on | The card before, after (of its usable) | What the room is for |
|---|---|---|---|
| the senses (`encoders`) | 4.9 GB on the 32 GB PC: DINOv2-L 2.1, Whisper's encoder 1.8, the speaker model 0.4, a CUDA context 0.6 | 27.4 GB, then 22.5 (of 28.8): 9.5 GB of the card free instead of 4.6 | a core shard beside the 27B teacher holds about twice the layers ([below](#adding-machines-raises-the-ceiling): ~5 GB free before) |
| the speech recogniser (`asr`) | 5.2 GB on the 16 GB world PC: Whisper large-v3 4.6, a CUDA context 0.6 | 11.2 GB, then 6.0 (of 14.4): 10 GB free instead of 4.8 | the world rendering the being's eyes at high quality (12 GB: 2K textures, SDFGI), which does not fit beside large-v3 (17.2 GB) |
| the household's models (`people`) | the phones | | the people's models on one card, for four people at once |

The trade: a 1080's recogniser is Whisper turbo (large-v3 whole does not fit 8 GB in fp32),
the faster model and the weaker transcriber; and a 1080 is slower than the 32 GB card.
DINOv2-L at 448 px is 724 GFLOP a frame (above). NVIDIA publishes ~8.9 TFLOPS of fp32 for
a GTX 1080 (not measured here; the feature host measures its own at start): at ~7 TFLOPS
sustained a frame takes ~0.1 s, so a live being's 5 new frames a second take about half the
card, and a relived night step's 92 frames ~10 s (against ~1.3 s on the 32 GB card at its
assumed 50 TFLOPS), inside a night step of ~24 s, with the features computed ahead
(`FeaturePool.stream`). If both serve the senses, the pool gives each shards by the rate it
measured, and the 32 GB card keeps its memory: move them for the room, keep both for speed.

## Training on one machine, by its memory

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
keeps its moments in the weights' dtype, **9.4 bytes per parameter instead of 7.45** on
bf16 weights (measured; an earlier revision of this page took them for fp32, 13.4). Every
figure above assumes the 8-bit path. The trainer prints which backend it got and what the
state costs; believe it over the table. bitsandbytes publishes aarch64 wheels (0.51.0's
CUDA 13 libraries carry the GB10's sm_121 code, read from the wheel), and the image falls
back to torchao where it cannot install it.

On the Spark, `spark-donor` fits without the 8-bit path and `spark-max` does not (the
table above).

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
measured on the core's device: its memory as the driver reports it, less what is not the
brain and what stays resident beside the training state. On the Spark it is built on the
life's plan (`brain/machines.py`, `brain.hardware.life_plan`): the system, the other
containers, the life's runtime and the page cache kept free; the larger of a step's
activations (the plan's measured fits) and the self-change gate at its 16 GB limit (the gate
runs while the trainer rests); both episodic stores at full capacity; the life's own copy of
the weights while the night trains a second; and 5% allocator slack. Elsewhere the headroom is
the machine's reserve, and undo snapshots kept in memory count too. What is left is what
weights, gradients, Adam moments and the slow copy may take, at the bytes per parameter of
the optimizer *actually built* (the trainer records it). Before this, every tuner was built
without a budget and growth was bounded only by 48 layers. A tuner nobody measured a budget
for does not grow now, and `--memory-budget-gb` can only lower the measured figure;
`HBP_NEIGHBOURS_GB` says what other processes take.

```bash
python -m brain.growth room --checkpoint checkpoints/life.pt     # ./hbp check prints it too
```

What the budget computes on a GB10's 128 GB (a simulated device: the plan's estimates and
counts on the meta device, not a measurement on a Spark):

| preset | optimizer | the state may reach | state now | room to grow | `./hbp grow --plan` |
|---|---|---|---|---|---|
| `spark-donor` (3.48B) | 8-bit | 71.6 GB | 27.3 GB | 44.3 GB, ~77 layers | 16 → 33 layers, 6,144 → 18,816 units: 6.95B |
| `spark-donor` | plain AdamW | 71.6 GB | 34.5 GB | 37.1 GB | 16 → 25 layers, → 18,816 units: 5.90B |
| `spark-max` (7.29B) | 8-bit | 65.5 GB | 57.0 GB | 8.5 GB, ~7 layers | 16 → 19 layers, 9,216 → 11,520 units: 7.95B |
| `spark-max` | plain AdamW | 65.5 GB | 72.1 GB | **none** | nothing to grow |

(The plan starts from the width the workspace really has — a donor's is its donor's, 6,144
and 9,216 units here; it used to start from the block's default and plan a smaller brain
than the one that lives.)

So the largest preset leaves little room on one Spark, and none at all on the silent
optimizer fallback above (9.4 bytes a parameter against 7.5): growth past it needs more
machine — the core across machines below.

**Four ways to grow, each keeping what it computes** (`brain/growth/ops.py`):

* **deeper** — a workspace layer appended with its output projections at zero: an exact
  identity until training moves them;
* **wider** — new feed-forward units in every workspace layer, Net2Net-style: each copies an
  existing unit's incoming weights with a little noise and starts with outgoing weights of
  zero, so the outputs are unchanged at the moment of growth (to float rounding) and the new
  units diverge from the copies from the first step (Net2Net's split of outgoing weights
  leaves copies that never diverge under Adam). Adam's moments are extended in place: old
  entries kept, new first moments zero, second moments the copied unit's;
* **remembering more** — the episodic stores' capacity raised by half, every episode kept
  and found as before (taken only when the stores are nearly full);
* **sharper** — borrowed vision's scene grid from 8 × 8 to 16 × 16, each fine token its
  parent until a gate opens it (above, "Sharper sight as growth"): only when the owner asks
  (`./hbp grow --sight`), never the night's own choice.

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
./hbp grow --sight     # and a 16x16 scene grid too, if the budget measured now allows it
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

### Adding machines raises the ceiling

The owner grows the living brain by adding hardware: `./hbp add NAME --roles core` enrols a
**core shard** (a second Spark on the direct cable, or a GPU PC on a link of its own), and
`./hbp grow` grows the brain into it over the next nights
([region-parallel.md](region-parallel.md#the-core-across-machines),
[setup.md](setup.md#adding-a-core-shard)).

**By day and by night.** By day the living brain runs whole on the Spark, inference only,
its weights in bf16, so a tick never waits on the network. At night its training — the
workspace's layers with their weights, gradients, optimizer moments and slow copy — is cut
into stages over the Spark and its shards (`brain/regionparallel/lifecore.py`), every
growth happens where the layers are, and the stages are cut again after it; in the morning
the brain is saved whole by parameter name and the living brain takes it as it always has.
So the brain's size is bounded by:

* **the night's training state across the machines** — each shard holds a stage of whole
  layers at ~8 bytes a parameter (weights, gradients, 8-bit moments and a whole slow copy),
  less what its machine keeps (a second Spark its system, runtime and page cache, 18 GB; a
  card its CUDA context, and on a card that also serves the teacher only what is free when
  the night starts);
* **the Spark's own share** — everything that is not the workspace (the readers, speech,
  memory, self: 5.6B of `spark-max`'s 7.3B) stays there with its training state, the
  activations and both stores, plus **the living brain's whole copy** (2 bytes for every
  parameter, wherever its layer trains), and at least one workspace layer;
* **the Spark's day** — the living brain, a fork for the daily battery and the checkpoint
  that fork loads: three copies of the weights (6.3 bytes a parameter with slack) beside
  the gate container; `spark-max` leaves 36 GB of that day. When the weights themselves would
  outgrow it, `./hbp grow --plan` says so: the next step, inference across machines by day,
  is not built;
* the owner's limit, if given (`--memory-budget-gb`).

`./hbp grow --plan` counts every shard that answers the core door now (one that does not is
shown, not counted) and says how the target is cut. What the plan computes for `spark-max`
(the 8-bit optimizer; a simulated GB10 of 128 GB; estimates, not measurements):

| machines | room now | the plan's target | trainable | cut at the target | what stops it |
|---|---|---|---|---|---|
| one Spark | 8.5 GB, 7 layers | 19 layers × 11,520 units | 7.95B (+9%) | all on the Spark | the Spark's night |
| two Sparks, their 200 Gb/s direct cable | 117 GB | 31 layers × 22,464 units | **12.05B (+65%)** | layers 0–2 on the Spark, 3–30 on the second | the Spark's day (its living brain, a fork and its checkpoint) |
| the Spark + the 32 GB PC beside its teacher | 13 GB | 18 layers × 14,400 units | 8.22B (+13%) | 0–13 on the Spark, 14–17 on the PC | the PC's card: 5 GB free beside the 27B teacher and the senses |
| the Spark + a 32 GB card as a shard alone | 42 GB | 24 layers × 22,464 units | 10.59B (+45%) | 0–7 on the Spark, 8–23 on the card | the card (a 32 GB card holds ~16 such layers) |

Without the day's bound two Sparks would reach the 48 layers the plan allows (15.6B); the
Spark's own share — the rest of the brain and the living copy — is what stops them then.
A third Spark adds little more: the day on the first binds first.

**The 32 GB PC as a shard may not pay.** On a home network's 1 GbE a step moves ~187 MB each
way across a stage boundary: ~3 s of a ~24 s step (12%), more than the four layers it holds
are worth; it pays on a direct 10 Gb/s or faster cable (0.3 s, 1%), and its own subnet is
needed anyway (the core's tensors are not encrypted: [region-parallel.md](region-parallel.md#the-core-across-machines)).
`./hbp check` measures the link and warns when it is too slow to pay. And beside the 27B
teacher its card has ~5 GB free: it adds a few layers, not a second brain's worth; a card
that only holds a shard (the teacher served elsewhere) holds ~16.

**What is tested here and what only real hardware shows.** On this CPU with gloo
(`tests/test_core_night.py`): a life's night across two processes gives the one-machine
night's losses and weights, through a growth and a re-cut; a lost shard abandons the night;
an offline shard shrinks the budget (`tests/test_growth_budget.py`), and a night whose shard
did not come trains the layers the Spark holds (`tests/test_night_partial.py`). Only real machines show
NCCL between two Sparks, the link's real speed in containers, the real memory each night
takes against these estimates, and how a brain larger than one Spark learns.

What only the real machine can show: the activation and neighbour figures (the probe and
`free` measure what they can; the budget refuses past what the device reports free right
now), whether 85% is the right share to spend, and how a grown workspace trains.

### Removing machines lowers it: the brain trains less, and stays whole

A brain grown into a core shard is larger than the Spark alone can train. When that shard is
gone — it did not come tonight, the owner took it away, or the brain moved to a smaller
machine — the owner's decision is **keep it whole, train less**: the brain is never cut down
to fit. It lives by day as long as running it fits (the living brain is whole on the Spark,
inference only, 2 bytes a parameter, whatever trains at night), and each night trains what
fits ([night.md](night.md#a-brain-larger-than-its-machines-it-trains-less)):

* **the whole brain** when its training state fits (alone, or across the shards that came);
* **part of its workspace** when it does not: the rest of the brain trains in full beside k
  of its L workspace layers, and the other layers are frozen — their weights and slow copy
  resident for every forward pass, their gradients and optimizer moments not (the moments wait
  on disk in the checkpoint, and come back by name the night their layer trains again). The k
  layers turn by rotation, so every layer trains once in ⌈L / k⌉ nights;
* **nothing** when not even one layer fits beside the rest of the brain and every layer's
  weights and slow copy: the night says why, and waits for the hardware.

What decides it is `brain/growth/partial.py`'s `plan_night`, plain arithmetic on the budget
above (a frozen layer costs its weights and slow copy, 2 × 2 bytes a parameter in bf16; a
layer that trains ~10 with plain AdamW, ~8 with 8-bit moments; the Spark's 5% allocator slack
on each): what `./hbp fit` is to answer for any machine. On `spark-max` with plain AdamW (the
72.1 GB its state needs against the 65.5 GB one Spark leaves it: the table above) a night
trains the 5.6B parameters outside the workspace and **6 of its 16 workspace layers**, every
layer once in three nights (counted on a simulated GB10, as the table: an estimate, not a
measurement); with 8-bit moments it fits whole. Every growth waits until the whole brain
fits again.
