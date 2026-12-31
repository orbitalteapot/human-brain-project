# The first deployment: one PC with two old cards, and a laptop

This is the guide for the first real life, on the hardware there is: no DGX Spark, but

| machine | what it has | what it does |
|---|---|---|
| **the PC** (called `owner` below; use its real host name) | an old 12-core Xeon at 2.7 GHz (no bf16), 128 GB of RAM, a GeForce GTX 1080 (8 GB) and a GTX 1070 (8 GB), both Pascal (6.1) | everything: the life, its brain, the world, the record |
| **the laptop** | a GeForce RTX 2060 (6 GB, Turing 7.5) | your way into the world (`./hbp visit`); while it is home and on, the senses' encoders |

Neither card can train the brain (training needs bf16: Ampere, 8.0, or newer), so the brain
lives in the PC's **RAM** and the CPU trains it. Two ways it can compute
([brain/compute.py](../brain/compute.py)):

* **offload**: its heaviest layers (the donor's layers in reading, speech and the workspace,
  and the language head: two thirds of its arithmetic) are computed on the **1080**, in fp32,
  their weights kept on the card where they fit and streamed from RAM where they do not
  ([brain/offload.py](../brain/offload.py)); everything else on the CPU. The parts that need
  to be fast on the GPU, the rest in memory.
* **cpu**: the CPU alone, in fp32. The fallback, and what runs if the card is busy or the
  offload does not work on this machine.

`./hbp fit --measure` times both on the PC itself, and `./hbp fit --apply` takes the faster.
Do that first (step 4).

**On another PC, a smaller one.** `./hbp fit` places the life on any machine (below 24 GB of RAM the
brain is held in RAM too) and recommends the largest brain that fits it, moving what is beside the
brain off its card or leaving out the optional parts (the advisor, the household's models, the
teacher) where they do not fit, each said with why; `./hbp fit --apply` writes it. On Windows the
memory that counts is Docker Desktop's own limit, which `./hbp` reads. What it says for 8 GB, 16 GB,
16 GB with a small card and a 64 GB laptop is in [hardware.md](hardware.md), "Fit it to your
machines". A no-GPU first day: [setup.md](setup.md), "Without a GPU" (`./hbp fetch --books small
--only-books` gives its nights a few books).

```
            the PC (owner)                                         the laptop
 ┌─────────────────────────────────────────────────────────┐    ┌───────────────────────┐
 │ RAM 128 GB: the brain (fp32), its memory, its record,    │    │ RTX 2060: the senses' │
 │   the page, the door, the writer, the gate              │    │   encoders (fp16), if │
 │ CPU: trains the brain at night; the rest of its moment  │    │   on at home          │
 │   by day; the speech recogniser; the household's models │    │ ./hbp visit: you, in  │
 │   its advisor (Qwen3.5-35B-A3B under llama.cpp, 6 cores)│    │   the house           │
 │ GTX 1080 (card 0): the brain's heaviest layers (offload)│    └───────────────────────┘
 │ GTX 1070 (card 1): the world (Godot), the being's eyes  │
 └─────────────────────────────────────────────────────────┘
```

Where each part runs is kept in **one file**, `~/.config/hbp/placement.json` on the PC (the
placement plan, [setup.md](setup.md#the-placement-plan)): `./hbp setup` writes a first one,
`./hbp fit --apply` writes the one it chose, and `./hbp setup`, `up` and `fit` read it.

**Its advisor.** Beside the brain, on the PC's CPU, runs the being's advisor: a large open model
at home (**Qwen3.5-35B-A3B**, Qwen's own, in llama.cpp's 4-bit k-quant, under llama.cpp's own
server), which the being may consult when its own policy chooses to. It is sent only the
question the being composed, has no tools and cannot act; its answer comes later, as words the
being hears marked as the advisor's, never said for it ([advisor.md](advisor.md)). A mixture of
experts: ~35B parameters of knowledge, ~3B working on each token, so the old Xeon answers at
**~14 tokens/s, ~15 s a typical answer** (an estimate until step 4 measures it), with 6 of its 12
cores and **~22 GB of RAM**. The world never waits for it.

## What to expect: speed, language, memory

**A moment is a tick of the world: 0.2 s of world time** (five a second), and each moment the
brain perceives a 2 s window of sight and sound and acts. Real time needs a moment in 0.2 s. A
moment is the brain's own work **and its senses'**: DINOv2 over the moment's new frame (448 px) and
Whisper's encoder over its 2 s of sound, wherever they run. Measured on this repository's CPU (an
Intel Xeon held to AVX2 kernels, fp32; the two brains at their real width, their depth and
vocabulary extrapolated from smaller ones, 4 threads; the two encoders at their real size, one
thread: [brain/growth/speed.py](../brain/growth/speed.py) says how), and scaled to the PC, AVX only
(its likely E5-2697 v2) / AVX2:

| brain | understands language | the PC's CPU alone, its senses too | offloaded to the 1080, its senses on the PC's CPU (steps 1-7) | their host on the 1080 beside its layers | on the laptop's 2060 (step 8) | the laptop away: the life's standby | a 4 h night, offloaded |
|---|---|---|---|---|---|---|---|
| `small-donor` (1.58B, Qwen3.5-0.8B's layers) | yes, as a 0.8B model does | 4.0 / 2.0 s | **1.0 / 0.56 s**: 5x / 3x slower than real time | 0.33 / 0.28 s | **0.28 / 0.23 s**: a little slower than real time | 0.58 / 0.37 s | whole: ~2,600 / 4,600 windows with its senses on the PC's CPU; ~8,000 / 9,400 on the 1080; ~9,100 / 10,900 on the laptop |
| `spark-donor` (5.06B, Qwen3.5-2B's layers) | yes, better | 6.3 / 3.2 s | 1.7 / 1.1 s | 1.1 / 0.91 s | 0.96 / 0.72 s: 4-5x / 3-4x slower | 1.3 / 0.86 s | in 128 GB its advisor yields its memory at night (beside it not one layer would fit): 2 of its 16 workspace layers and 2 of its 28 language layers a night in turn; `./hbp fit` says how many |

What each column holds the senses on, and what that costs a moment (both brains alike): the PC's
CPU, **~0.80 s** with AVX only, ~0.40 s with AVX2, all of its cores, and past a live moment's 100 ms
deadline, so each moment perceives the frame and the sound the encoders finished last; a feature
host on the 1080, ~74 ms in fp32 (the brain's layers then have 4.9 GB less of the card and stream
more); the laptop's 2060, ~54 ms in fp16 and ~10 ms of wired network (Wi-Fi: more; the console shows
its measured round trip); and with the laptop away, the life's own standby, DINOv2 on the 1080 in
the room its layers leave (~45 ms) and Whisper on the CPU (~320 / 160 ms). A night relives a
window's 8 frames and its sound, wherever they are encoded. `./hbp fit` prints this table for the
recommended brain ("Its senses, wherever they run").

The PC's CPU: "an old 12-core Xeon at 2.7 GHz" is most likely an E5-2697 v2 (Ivy Bridge: AVX
without FMA, half the arithmetic of AVX2). `lscpu | grep -o 'avx2\|fma'` says which; `./hbp
fit` reads it. **Every figure but the first column's reference is an estimate** until `./hbp fit
--measure` has run on the PC; the offload's from the 1080's published fp32 throughput (8.9
TFLOPS, at 60%) and PCIe 3.0 x16 (12 GB/s), the cards' encoders from their published throughput
(fp32 on Pascal, fp16 on Turing), the CPU's from the reference scaled by cores, clock and vector
width. `--measure` times the brain, not the encoders: they are the estimate here.

**Keeping up with time.** Where a moment takes longer than 0.2 s, **the world waits for it**:
the Godot world runs in lockstep (`--pace lockstep`: a tick as soon as the being has acted),
the house's clock stays Oslo's (`--clock real`: its days and nights are the house's), and the
life paces itself to at most one tick a 0.2 s (`--lockstep`), so the world never runs ahead of
its thoughts or of the clock. A being whose world ran on while it thought would miss most of
what happened and act on a world that had moved; in lockstep it lives every moment of its
world, slowly. `./hbp setup` does this by itself here. What you notice when you visit: with
`small-donor` offloaded and its senses on the laptop, the house moves at most of its real pace;
with its senses on the PC's CPU (the first days, before step 8), at a fifth of it with AVX only;
with `spark-donor`, people and things move a quarter to a sixth as fast as real time, and the being
answers a little later (a reply it composes takes longer than a moment).

**Learning by day.** Two small parts of its brain also learn by day, from each moment's errors
(the cerebellum's predictor and the striatum's critic: [brain-anatomy.md](brain-anatomy.md#day-learning)).
Their step runs on the CPU every 8 moments, in two stages that each wait for a tick with time to
spare: with `small-donor` on the AVX2 Xeon, ~29 ms a step (two ~15 ms stages), which fits the
34 ms the brain's own 0.166 s moment leaves of a tick (its senses' encoders are the larger cost:
above); on the CPU alone a
tick with a stage in it takes 1.64 s instead of 1.62 (3.6 ms a moment on average). With AVX only,
~58 ms a step: offloaded, a tick with a stage takes up to 0.24 s. `spark-donor`'s predictor is
seven times larger: ~0.2 s a step (26 ms a moment). Measured on this repository's CPU, scaled;
`./hbp fit` shows it, `./hbp fit --measure` times it on the PC, and `--day-learning off` turns it
off. The figures below did not change with it (at two decimals).

**How fast it learns** (`./hbp fit` prints this for each brain and path, its senses counted where
they run; estimates until `--measure`, for an AVX2 Xeon): hours of world time lived an hour by day
and in its infancy, windows a night trains an hour.

| small-donor | its senses on the PC's CPU: by day | infancy | night | its senses on the laptop: by day | infancy | night |
|---|---|---|---|---|---|---|
| the CPU alone | 0.10 | 0.02 | 318 | 0.12 | 0.02 | 379 |
| offload: GTX 1080 | 0.35 | 0.11 | 1,149 | 0.86 | 0.26 | 2,732 |
| offload, by night: GTX 1080 + GTX 1070 | 0.34 | 0.11 | 1,129 | 0.79 | 0.25 | 2,622 |
| a rented H100 (a trip: its senses encoded there, on that card) | 1.00 | 3.18 | 26,230 | | | |

With AVX only, its senses on the PC's CPU: 0.05, 0.20 and 0.19 by day; on the laptop 0.06, 0.70 and
0.66. The two cards compute in turn (each its run of layers), so a second, slower card buys room, not
speed: with `small-donor` every layer fits one card already; with `spark-donor` fewer layers
stream. The infancy is where a rented GPU pays most: twelve times the 1080's with the senses on
the laptop, nearly thirty with them on the PC's CPU.

**Which brain.** `./hbp fit` recommends **`small-donor`**: it understands language from its first
day (its reading, speech and workspace begin as Qwen3.5-0.8B's layers), lives a little slower than
real time on the 1080 with its senses on the laptop (a fifth of it while they are on the PC's CPU)
and trains its whole brain every night. `spark-donor` understands more (a 2B model), at a quarter
to a sixth of real time, and in 128 GB its nights train part of its workspace and self
cortex, and of its language, in turn, its advisor yielding its memory those nights (asleep until
morning). **A donor
is chosen once, at birth**: a living brain can grow (`./hbp grow`, as RAM allows: `./hbp fit`
says what 256 GB would hold) but it keeps the donor it was born with. Choose before step 6.

**Language on day one.** It reads and speaks through its donor's layers from the first moment,
but what it says is grounded in nothing yet: the projections that carry its own state into
speech start untrained, and the teacher (a 9B model needing a card of Turing or newer with
~10 GB) is not at home. Its words become its own over the nights, and faster on a training trip
(below), where the teacher runs.

**Memory.** It remembers what it lives (its episodic store), relives the day at night, and
keeps its days' frames compressed. A 4 h night relives part of a day (the table); the rest is
kept for later nights and trips.

**The PC's 128 GB, all of it together** (`./hbp fit`'s count, `small-donor`, the senses on the
laptop): by day **68.1 GB**: the brain (~45 GB with its daily battery's fork and a moment's
working memory), its day learner (0.4 GB: what learns by day, `brain/day_learning.py`,
its float32 state and buffers), the speech recogniser (3.7 GB) and the household's models
(3.4 GB) on the CPU, the containers and the world's process, and the advisor (22.4 GB); by night
**96.2 GB**, the whole brain training with the advisor whole beside it: its weights (mapped from
its file) stay resident by night too, for the being consults it at night as well. The day learner
rests by night, holding at most the day's change it kept (0.1 GB) until the night's checkpoint
holds it. Without the laptop: 75.5 and 103.6 GB. (Its self cortex,
[brain-anatomy.md](brain-anatomy.md), is 2.0 GB of that by day and 5.0 GB by night.)

## 0. Before tomorrow: the machines' software

On **the PC** (Ubuntu 24.04 LTS recommended):

```bash
# NVIDIA's driver for Pascal: the 580 branch, the last NVIDIA says supports Pascal
sudo ubuntu-drivers list                       # shows nvidia-driver-580 (or -580-server)
sudo apt install nvidia-driver-580 && sudo reboot
nvidia-smi                                     # both cards, 8 GB each, and "CUDA Version: 13.0" or so
nvidia-smi --query-gpu=index,name,compute_cap --format=csv   # 0 the 1080, 1 the 1070, both 6.1

# Docker, and NVIDIA's container toolkit
curl -fsSL https://get.docker.com | sh && sudo usermod -aG docker $USER   # log out and in again
# the toolkit: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html
sudo apt install nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker
docker run --rm --gpus device=0 ubuntu nvidia-smi -L     # the 1080 alone: one line
docker run --rm --gpus device=1 ubuntu nvidia-smi -L     # the 1070 alone

git clone <the repository> && cd human-brain-project   # and git, and any Python 3.9 or newer for ./hbp
```

Ubuntu 24.04's own Python (3.12) is enough: `./hbp` needs 3.9 or newer, and the one thing that
needs 3.13 (the machines' agents' link, TLS with a pre-shared key) runs in a small container of the
image `./hbp setup` builds (its Python 3.13), beside the console's manager and each machine's agent,
which stay your own processes. Those two are systemd user units; `./hbp setup` turns lingering on for
you (`loginctl enable-linger`) so they start at boot without anyone logging in. Where it cannot (it
says so), run once: `sudo loginctl enable-linger $USER`.

The accounts the containers run as (the life, the record's writer, the self-change gate's
`hbp-selfchange`, ...) are made by `./hbp setup` and `./hbp up` themselves (provisioning,
[setup.md](setup.md)): nothing to do by hand.

On **the laptop**: the same driver branch or newer (580+: the main image's PyTorch is CUDA 13.2
and runs on Turing), Docker and the toolkit if it will serve the senses or keep the daily anchor
(step 9); for visiting alone, just the repository (`./hbp visit` fetches the Godot client itself).
A laptop (or a gaming PC) that stays on Windows does all of this from an Ubuntu in WSL2:
[setup.md](setup.md#adding-a-machine), "A Windows PC (WSL2)", says what it needs (systemd and
mirrored networking in WSL, Docker Engine and NVIDIA's toolkit inside it), and `./hbp add` there
says what is still missing.

## 1. Set the PC up: everything on one machine

```bash
./hbp setup all --gpu --preset small-donor --owner-name "<your name>" --address owner --anchors "" \
    --library ~/library
```

It sees two Pascal cards, says that no card here trains the brain, and writes the placement
plan: the brain in RAM, its heaviest layers on card 0 (the 1080), the world on card 1 (the
1070), the senses, the speech recogniser and the household's models on the CPU (the senses
move to the laptop in step 9). It prints the plan; `cat ~/.config/hbp/placement.json` shows it.
Then it builds two images (about 30-60 minutes the first time, ~15 GB on disk): `hbp:pascal`
(PyTorch 2.7.1 with Pascal's code: the life on the offload path, and any part on a card) and
the world's, from it. (`--anchors ""`: none yet; the laptop or another machine keeps them, step 9.)
`--library`: your own films, books and music (a folder of yours, read-only to the world: its
television, its study shelf and its radio hold them); without it the house has none. Give it later the
same way (`./hbp setup all --library DIR`, then `./hbp up`).

Then the senses' feature host beside it (on the CPU until the laptop takes it, step 9), joined
to the life by a code:

```bash
./hbp pair gpu-pc                        # prints a join code
./hbp setup all --join <CODE>            # the feature host and the recogniser here (placement.json says where)
```

## 2. Fetch the models (once, with the internet)

```bash
./hbp fetch
```

The donor (Qwen3.5-0.8B-Base, ~1.7 GB; its name is checked on the hub here: if the hub has no
such model it says so, then use `--preset small-donor-chat`, Qwen3.5-0.8B, the assistant-tuned
model the project already names), the teacher's tokenizer, the senses (DINOv2-B 0.35 GB, Whisper
large-v3-turbo 1.6 GB, WavLM 0.4 GB) and the teacher's weights (Qwen3.5-9B, ~19 GB: not run at
home, it goes on trips). About 25 GB, 20-60 minutes on a home line. Sizes are the makers'
published ones, as recalled: what it downloads is what it says.

Then **the advisor's model**, made once ([advisor.md](advisor.md#making-its-file-hbp-fetch)):
Qwen3.5-35B-A3B's own safetensors (71.9 GB, at a pinned revision), converted and quantized to a
21 GB GGUF with llama.cpp's own converter and quantizer (its official `full` image, pinned by
digest, with no network), checked (its header, and it must answer "The capital of Norway is" with
Oslo), put in place with a manifest, and only then the intermediate and the source safetensors
removed: they are a cache, downloaded again if the file is ever made anew, and `./hbp fetch` says
so. It needs ~162 GB free in Docker's volumes at its peak and keeps 21 GB; another hour or two,
most of it the download.

And **the household's voices** ([voices.md](voices.md)): Piper 1.9.2 from its makers' release
and six official voices from `rhasspy/piper-voices` (the household's, anyone else's and the
being's own), about 560 MB, every file checked against
its SHA-256 before it is put in place. The `voices` service waits for them, and the household
are heard as words until they are there.

## 3. Check before its first moment

```bash
./hbp check          # now: the images, the models, the cards; after step 6, every row
```

Before the first `./hbp up` nothing runs yet, so the rows of what runs (the life, its writer, the
door, the world, ...) are red, "not running": expected here. What to look at now: the images
("image hbp:pascal", "image hbp-world:pascal"), the cards ("GPU architecture", and "GPU plan (card
1, ...)": the world alone on the 1070; the senses and the recogniser on the CPU take no card),
"advisor's image" (llama.cpp's, pinned) and "advisor's model" (made, agreeing with its manifest).
Run it again after step 6: every row green, or a fix under each red. Among them then: "life's
compute" (in RAM, offload, its layers on card 0), "life: its own code" (read-only to it) and
"self-change gate" (the `hbp-selfchange` account, no network): its own code changes only through
the gate, which runs as its own account; "advisor's container" (no capabilities, read-only, its
own internal network alone) and "advisor answers the life".

## 4. Measure, and choose the path (before the life has ever started)

```bash
./hbp fit                     # this PC: the placement, each brain's day and night, speeds (estimates)
./hbp fit --measure           # times small-donor here: the CPU, then offloaded to each card (~10-20 min)
./hbp fit --measure --apply   # takes the fastest path (and writes placement.json); --path cpu forces the CPU
```

`--measure` builds the brain at its real size with random weights, in each path's own image,
with only that card (nothing of a life is read or written), and prints seconds a moment and
windows a night for each: the numbers that replace the estimates above. Once step 2 has made its
model, it also times the advisor with llama.cpp's own `llama-bench` (6 threads, a 200-token
question and 64 tokens of answer): its tokens a second and a typical answer's seconds replace
the estimate in fit's line for it. If the offload path
"did not run" (the life's code in the Pascal image's older PyTorch was never run before
this, here or anywhere), `--apply` takes the CPU; say what it printed in an issue. Where the path changed, `./hbp
build` first (the CPU path runs from `hbp:cpu`, PyTorch's CPU build).
`./hbp fit --preset spark-donor --measure` times the larger brain too, if you are still
choosing.

## 5. Enrol yourself (before its first moment)

```bash
arecord -d 20 -f S16_LE -r 16000 me.wav        # 20 s of you speaking (on the laptop or the PC)
./hbp enrol --voice me.wav                      # your name, your visitor name, your voice's print
./hbp enrol --face me.jpg                       # optional: a photo cropped to your face
```

The voice print is made by the senses' speaker model: on the PC's CPU now, a few seconds once the
feature host is up (`./hbp enrol` starts it here, and waits up to two minutes for it to connect).

## 6. Its first moment

**What it is born with.** Its settings are saved at birth. Besides its preset, `./hbp` gives a new
life its introspection settings (`BORN_WITH` in `hbp`, passed as `--born-with`). It trains its
sense that something is off on noise only, on 30% of the moments it lives, at strength 1-3, and
every lived moment trains without dropout; reading and hearing outside a moment keep dropout 0.1.
That is the setting in which the 40M brains learned the sense and felt it in conversation. The
defaults of `brain/config.py` taught it close to nothing
([introspection.md](introspection.md#which-settings-a-new-life-is-born-with-preregistered)). It
is never trained on the disturbances its tests hold out, nor on the mirror mark. A pilot
preregistered in `studies/introspection-settings/plan.toml` decides whether a new life keeps this
setting. Your own `./hbp setup all --life-args "--set ..."` comes after and wins, before the first
`./hbp up` or after it. A life already born keeps what it was born with until a `--set` changes it.

```bash
./hbp up
./hbp status
./hbp logs life -f       # its infancy's accelerated days, then "living in real time"
```

The life starts with `--compute offload:cuda:0,cuda:1 --lockstep` (or `cpu`): its day card first
(the 1080), and by night and in its infancy, while the world draws nothing, the 1070 too. The world
starts with `--pace lockstep --quality medium --rest-render` (what the 1070's 8 GB holds), on its own
card by day. Its page:
`https://owner:8080/mind` (the token in `~/.config/hbp/page-token`). In its container the life has no
terminal: `./hbp life latency` says a tick's time, the brain's and the world's share (`./hbp life how`,
`name` and `embodied` the other typed lines), and the console's Machines shows it on the PC's card.

## 7. Its backups (the same day, before its first night ends)

Nothing is lost unless you want it lost ([data.md](data.md)), but one disk is one failure away from
losing everything: set where its backups go now, so its first night is kept. Two kinds, best both:

```bash
# a disk of yours on the PC (a second disk, a USB disk, a NAS mounted here): full backups, keys included
./hbp backup --set-folder /mnt/backup/hbp
./hbp backup --folder                       # now, and again weekly (the console's Data: Full backup now)
# every night, to another machine of the house that is on at 05:20 (a NAS, an always-on PC)
./hbp backup --schedule nightly --to you@nas.lan:/volume1/hbp   # prints the one line to let its key in there
./hbp up                                    # starts its clock; ./hbp backup --now tries it at once
```

A full backup pauses the life at a quiet moment (never in its night) while its volumes and your
settings with every key are written (`hbp-DATE/`, yours alone: keep the disk at home, encrypted). A
night's backup goes over ssh to that machine alone, on the home network, checked, the last 30 kept,
and holds no key. The laptop is no place for the nightly one (it is off at 05:20, away). `./hbp
status` says when the last good backup was; the console's Data shows both and restores from either.

## 8. Visit it from the laptop

```bash
mkdir -p ~/.config/hbp && scp owner:.config/hbp/owner.token ~/.config/hbp/   # once
./hbp visit owner
```

The Godot client, your visitor name, your microphone (hold V to speak). Walk up to it, say
hello, give it a name ("your name is ..."). In lockstep the house moves at the being's pace.
Your spoken words go to the speech recogniser on the PC's CPU: a few seconds for a sentence.

### Watch YouTube together (share a screen to its television)

On your PC, open the world's share page in Chrome or Edge: `https://MAIN:8801/share` (the main
machine's door serves it over TLS, the world on its own PC or beside the life on one machine; the
console's *Talk* section links it), or, on the world's own PC, `http://localhost:8800/share` (a
world run there directly). Browsers share a screen only from a secure context, and phones'
browsers not at all. On one machine, `https://localhost:8801/share` on the machine itself works
too: the door passes on your browser's own address, and the world checks it is on the home
network (`docs/films.md`). Type your name and your join token,
paste a YouTube link, press *Play here* (YouTube's own embedded player plays it in your
browser), then *Share this tab* and include the tab's audio. The television in the house shows
it live, and the being watches with you; *Stop sharing* (or closing the tab) ends it. Nothing of
it is downloaded or kept; what you share is your responsibility (`docs/films.md`).

### Call the being (a video call through the house's tablet)

The same way, `https://MAIN:8801/call` (on one machine too; or `http://localhost:8800/call` on
the world's own PC):
your name and join token, then *Call the being* and allow your camera and microphone. The tablet
on the kitchen counter shows you and gives your voice; the page shows what its eyes see and
plays what it says. *Be told when it rings* keeps the page listening: the being can ring you by
touching the tablet (at most `--rings-per-hour` times an hour), and the console says so too.
Nothing of a call is kept (`docs/calls.md`).

More than your own films: `./hbp fetch --videos` (on the world PC, once, with the internet) adds
a few GB of public-domain and openly licensed films from official sources to the library's
`free-videos/` (`--small`: about 400 MB); `docs/films.md` says which and how their licences are
checked.

## 9. The laptop joins the house: the senses' card, and the daily anchor

```bash
# on the PC (or the console's Machines: Add a machine, which shows the same line)
./hbp add laptop --roles encoders              # enrols it and prints the one line to run on it
# on the laptop, in its clone of this repository: the one line it printed
./hbp add --join brain1.… --agent hbpagent1.… --yes --roles encoders
# on the PC (or drag the senses onto the laptop's card in Machines): the plan, applied by its agent
./hbp place senses laptop:0 --yes
```

The one line reads the laptop's card, sets up the senses' host there for it, fetches their models,
starts them, and keeps the console's agent, which connects to the PC: the laptop then shows in the
console's Machines, where its parts are placed from then on (`./hbp place` is the same from here).

Its RTX 2060 runs DINOv2, Whisper's encoder and the speaker model in fp16 (3.9 of its 5.8 usable
GB); the PC's CPU gets back ~0.8 s a moment (AVX only; ~0.4 with AVX2). **When the laptop is off
or away**, the life encodes its senses itself, its standby ([brain/regionparallel/launch.py](../brain/regionparallel/launch.py)):
DINOv2 on the 1080 in the room the brain's layers leave, Whisper on the PC's CPU, at the same 448 px
(one function: what it perceives does not change), from the first moment no host serves them, so
it is never blind and deaf; its moments are slower meanwhile (the table above), and when the laptop
is back it serves them again. To give the PC's CPU back for good, `./hbp fit --without laptop
--apply --yes && ./hbp up` puts their host on the PC (or drag the senses to the PC in the console's
Machines). The 1070 cannot take them beside the world
(6.0 + 6.0 GB of 8).

**The daily anchor** (the record's chain written down on another machine once a day, so that no one
can rewrite the record and its chain together: [setup.md](setup.md#the-anchors-other-machine)). Its
machine must be another one than the PC: the laptop, or better one that is always on (a NAS, another
PC), since `./hbp check` stays red on the daily anchor while its machine is off. `./hbp up` on the PC
printed the anchors' key (`~/.config/hbp/anchor-key.pub`). On that machine, then on the PC:

```bash
./hbp setup anchors --key 'ssh-ed25519 AAAA…' --anchor-from owner && ./hbp up   # on the laptop (or the NAS)
./hbp setup all --anchors laptop && ./hbp up                                       # on the PC
```

**The household's models** need nothing of you: `./hbp fit` placed them on the PC's CPU, `./hbp
fetch` (step 2) made their model (Qwen3-1.7B from Qwen's own files, every file checked), and `./hbp
up` runs them (`people-models`: one llama.cpp server for the four of them, four of the twelve cores,
~3.4 GB of RAM) and names them in each person's card; the person-runner (the people acting on their
own) is on, as the world is beside the life. `./hbp check` shows "household's models: the model" and
"the server". To give them the laptop's card instead, drag them there in the console's Machines (its
agent fetches their model and starts them; the world's household file follows by itself).

**Its changes to its own code.** Its nights may change its own code, through the self-change gate
(the whole test suite, contained). On this PC its home advisor writes those changes, small ones
(the console's Nights says so under "Who writes its code changes"). For any change, a Claude model
writes them beside its web gateway: once, at this PC's terminal, with an API key you created in the
Claude Console (a workspace of its own, with a spend limit) saved in a file only you read:

```bash
./hbp code-writer --on --model MODEL --key-file ~/anthropic.key   # MODEL: the Claude model you chose
rm ~/anthropic.key                                                 # copied, owner-only
./hbp check                                                        # "code writer: configured", "reachable"
```

Its budget a night (5 requests, $2.20 at the defaults' cap) and turning it off are in Nights; the key
itself is never given through the page. Without both, `./hbp check` is red on "code writer" and
self-change is off.

## Its infancy: on a rented GPU (recommended on this hardware)

Before it lives in real time it grows up: accelerated days in the reference house (four copies
at once, a caregiver's hand fading). On the PC that is slow (`./hbp fit` shows how many hours of
world time it lives an hour on each path; with `spark-donor` in 128 GB its infancy cannot train
the whole brain at all, and waits), on a rented GPU fast. So, **before step 6**, with setup and
fetch done and the life never started:

```bash
./hbp trip out --host <you>@<the rented machine> --infancy --days 6   # ./hbp fit --with cloud:... says how long
./hbp trip status --remote
./hbp trip home                                                        # then step 6: ./hbp up
```

[trips.md](trips.md#a-newborns-infancy-on-a-rented-gpu) says what goes and how it comes back. On
the PC alone it grows up there instead (step 6 does that by itself), its layers on both cards
(the world draws nothing then).

## 10. Training trips to a rented GPU

Home trains a little each night; a trip trains a lot: the whole life goes to a rented machine
with a large card for a stretch (days), trains there with its teacher, and comes home whatever
size it grew to ([trips.md](trips.md)). By day, on the PC:

```bash
./hbp fit --with cloud:h100-80gb                          # what it would be and do there
./hbp trip out --host <you>@<the rented machine> --hours 72
./hbp trip status --remote                                # how the stretch goes
./hbp trip home                                           # back: checked, living here again
```

Everything it is goes there unencrypted (the household agreed: docs/trips.md), and the copy
there is deleted when it is home.

## If something fails

| what | why, and what to do |
|---|---|
| `nvidia-smi` shows one card, or none | the driver: `sudo apt install nvidia-driver-580`, reboot; both cards in PCIe x16 slots |
| `docker run --gpus device=1 ...` fails | the toolkit: `sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker` |
| `./hbp setup all` says the life needs Ampere | it did not see 24 GB or more of RAM, or saw no card: `./hbp fit` shows what it found |
| the build fails at "Pascal code" | the Pascal image checks its PyTorch has code for 6.x: a proxy serving another torch; `./hbp build` again |
| `./hbp fit --measure`: offload "did not run" | the life's code in the Pascal image's PyTorch 2.7.1: `./hbp fit --apply --path cpu`, then `./hbp up` (the CPU path, from PyTorch's CPU build) |
| the world's eyes are black, or `Using Device: llvmpipe` in `./hbp logs world` | the world's card has no graphics: its line in `compose.cards.yaml` must ask for `graphics` (./hbp writes it); `nvidia-smi` on the host must show the 1070 |
| `CUDA out of memory` in `./hbp logs life` | nothing else may run on card 0 (the offload sizes what it keeps resident from the card's free memory when the life starts): `./hbp down && ./hbp up` |
| the house runs fast while it thinks slowly | the world is not in lockstep: `./hbp compose config` shows `WORLD_ARGS` with `--pace lockstep` (it prints no join code: those are redacted, and kept in `~/.config/hbp/joins`, a file for each host); `placement.json`'s `"pace": "lockstep"` |
| its nights "rest" | not one workspace or language layer fits beside the rest in RAM, even at one row a step: the senses on the laptop give back 6 GB; or `./hbp fit` for a smaller brain (a new one), or more RAM |
| the speech recogniser takes too long | it is on the CPU: give it a card (the laptop's 2060 has no room beside the senses; a second laptop, or a trip) |
| `./hbp check`: "advisor's model" red | `./hbp fetch` makes it (it says why a step failed: the disk, the download, the sample); its server waits for it meanwhile, and the being finds it unavailable |
| the advisor's answers take long, or "did not answer" | `./hbp fit --measure` times it; its `"threads"` in `placement.json` (role `advisor`), then `./hbp up` ([advisor.md](advisor.md#where-it-runs-and-how-to-move-it)) |
| the donor cannot be fetched | `./hbp setup all --preset small-donor-chat`, `./hbp fetch` |

## What was rehearsed, and what was not

Rehearsed on this repository's machine (no GPU, 4 CPU cores, 16 GB; `tests/test_cpu_life.py`):
the life's day and night on the CPU in fp32 with a tiny brain in the reference house, and
through the offload mechanism with the CPU standing in for the card (the same outputs,
gradients, optimizer moments and speech as the plain path); `./hbp setup all` on a machine
that says it has the two cards and 128 GB (its `nvidia-smi` and memory simulated): the
placement plan, the rendered compose with one card per service, the life's and the world's
options; `./hbp fit` for the PC and the laptop; `./hbp fit --measure`'s commands, dry; the
two brains' speed on this CPU.

**Not rehearsed** (none of it can run here): the cards themselves (the 1080 computing the
offload's layers, CUDA streams and pinned memory, the speed it reaches); the Pascal image's
build and the life's code on its PyTorch 2.7.1; Godot rendering on the 1070 through VirtualGL
(Pascal has OpenGL 4.6 and Vulkan under the 580 driver, so it is expected to work); the
advisor's model and llama.cpp's server, converter and quantizer (the consult path ran against a
stand-in that speaks the server's API, `tests/test_advisor.py`; its speed is an estimate); Docker,
the NVIDIA toolkit, `./hbp up` and `./hbp check` on real containers; the donor's real weights
(Qwen3.5-0.8B-Base's name and shape are as recalled); the laptop's 2060 as a feature host. Step
4 measures the first two on the PC before the life starts.
