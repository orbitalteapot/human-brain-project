# Hardware

*What size of brain each machine holds, and what to watch for. First the one command that
answers it for the machines you have, or are thinking of (`./hbp fit`); then the owner's
machines and the largest life they hold, part by part (computed, measured or estimated,
each said); then, moved here from the README, the sizes each card trains. Setting the
machines up is [setup.md](setup.md); the training they serve is
[training.md](training.md).*

## Fit it to your machines

**One command: `./hbp fit`.** It says which brain fits the machines there are, where each part
runs, and how its nights train, and it asks the same of any machines you are thinking of:

```bash
./hbp fit                                     # the machines there are (on the Spark: every one)
./hbp fit --with spark                        # and a second Spark on a direct cable
./hbp fit --without all --with gpu:16gb       # one 16 GB card alone
./hbp fit --with cloud:h100-80gb              # a training trip to a rented H100 (./hbp trip)
./hbp fit --with cloud:h100-80gb*2            # one rented machine with two H100s
./hbp fit --without gtx1080-b                 # one machine away
./hbp fit --apply                             # a new brain: set the recommended size (says what first)
./hbp fit --json                              # the same for a script (schema hbp-fit/1)
```

```
 the machines                  where each part runs              which brain fits
 this one (nvidia-smi,         the life and its core: the        every preset, as a new life makes it:
 /proc/meminfo), every         Spark (else the largest card      its day, its night, whether it fits,
 enrolled one as it last  -->  that trains in bf16); a second -> whether it understands language,
 reported, --with/--without    Spark: a core shard; teacher,     how its nights train; the largest,
 (absent: listed, not          world, senses, recogniser on      the recommended one, what ./hbp grow
 counted)                      the PCs by their cards' plans     reaches; your living brain's nights
```

**Before a size is rejected, what is beside it moves.** On a PC whose card holds the brain, the
teacher is left out, then the speech recogniser and the world go to the machine's CPU (the world
drawn in software, resting while no being watches), and only for a brain that could not live by day
otherwise the senses' encoders too; the optional parts (the advisor, the household's models: the
people then speak from their templates, the speech recogniser) are left out where the machine's RAM
does not hold them beside the brain. Each row says what it moved (`--json`: `moved`), the verdict
says it for the brain recommended, and `--apply` writes the placement that way. The machine's RAM is
counted beside the card too (the life's own process and stores, the containers, what runs on the
CPU), and where Docker has a limit of its own (Docker Desktop on Windows and macOS) that limit is
the machine's memory. A machine of any size gets a place for the life: below 24 GB the brain is held
in RAM too, where the small presets and the `cpu` one are counted, and fit recommends the largest
that fits whole (else the largest that lives by day, its nights said), or says plainly what the least
of them needs. The count runs on one thread and takes about half a minute (docs/local-test-report.md,
issues 5, 10 and 15). What it says for small PCs, by these estimates:

| Machine | A new life gets | Left out, moved |
|---|---|---|
| 8 GB, no GPU | none lives: the `cpu` preset needs ~11 GB by day | the household's models, the recogniser, the advisor; no feature host (grown senses) |
| 16 GB, no GPU | `cpu`, whole every night (6gb and 8gb live by day, their nights rest) | the household's models, the advisor; no feature host |
| 16 GB and a 4-6 GB card (2060, 3050) | `cpu` in RAM (its layers on the card where it computes them) | the same |
| 64 GB and a 16 GB laptop card (5080), Docker Desktop's 31 GB | `12gb` resident; `small-donor` lives there by day beside the senses, its nights resting | the teacher; the world and the recogniser on the CPU |
| the same with all 64 GB | `small-donor` in RAM, its heaviest layers on the card, whole every night | the household's models and the recogniser (RAM) |

For the owner's machines, on the Spark (the four PCs enrolled with `./hbp add` and reported
through `./hbp status`):

```
$ ./hbp fit
Machines:
  spark      DGX Spark, 128 GB unified (NVIDIA GB10, Blackwell (12.1))  [this machine, now]
  pc32       NVIDIA GeForce RTX 5090 32 GB, Blackwell (12.0); 64 GB memory  [reported 2 h ago]
  pc16       NVIDIA GeForce RTX 5080 16 GB, Blackwell (12.0); 32 GB memory  [reported 2 h ago]
  gtx1080-a  NVIDIA GeForce GTX 1080 8 GB, Pascal (6.1); 16 GB memory  [reported 26 h ago]
  gtx1080-b  NVIDIA GeForce GTX 1080 8 GB, Pascal (6.1); 16 GB memory  [reported 26 h ago]

Where each part runs:
  spark      the life and its core: the brain, its memory, its record and its pages
  pc32       the teacher; its computer's web gateway; card 22.5 of 30.7 GB (32gb plan)
  pc16       the world (Godot: the house, the being's eyes); card 6.0 of 15.4 GB (16gb plan)
  gtx1080-a  the senses' frozen encoders; card 6.0 of 7.7 GB (8gb-pascal plan), inference only
  gtx1080-b  the speech recogniser; card 5.7 of 7.7 GB (8gb-pascal plan), inference only
  phones     the household's models

Brain sizes on spark:
  GB of spark's 128: by day, and by night with the whole brain training on spark alone (AdamW8bit (bitsandbytes))
  preset         size  understands language             day  night  fits  its nights
  6gb           0.41B  no: grown from nothing            42     44  yes   whole
  8gb           0.52B  no: grown from nothing            43     46  yes   whole
  12gb          0.86B  no: grown from nothing            46     50  yes   whole
  16gb          0.95B  no: grown from nothing            47     54  yes   whole
  24gb          1.37B  no: grown from nothing            51     58  yes   whole
  32gb          1.90B  no: grown from nothing            55     64  yes   whole
  spark         4.97B  no: grown from nothing            84    101  yes   whole
  spark-donor   4.08B  yes: Qwen3.5-2B-Base's layers     76     88  yes   whole
  spark-max     8.06B  yes: Qwen3.5-4B-Base's layers     97    126  yes   whole   <- largest that fits, recommended
  grown         8.16B  yes: Qwen3.5-4B-Base's layers                      spark-max grown by ./hbp grow after its birth: 17 layers x 9,216 units
  fits: yes (by day and whole at night); day (it lives by day, its nights train part of it or rest); no

Recommended: spark-max (8.06B trainable; understands language: yes: Qwen3.5-4B-Base's layers): 2.1 GB of its night's 60.5 to spare: at the edge of the estimates. If the machine measures more, its nights train part of its workspace in turn, and nothing is lost.
With room to spare: spark-donor (4.08B; yes: Qwen3.5-2B-Base's layers): 40.7 GB of its night's 70.9 to spare (./hbp fit --apply --preset spark-donor sets it).

On the other machines (--apply says it; nothing is run there from here):
  on pc32: ./hbp setup gpu --serves spark-max --hosts teacher
  on pc16: ./hbp setup world --asr gtx1080-b   # its speech recogniser is gtx1080-b's
  on gtx1080-a: ./hbp setup gpu --serves spark-max --hosts features
  on gtx1080-b: ./hbp setup gpu --serves spark-max --hosts asr
```

**What it reads.** This machine as nvidia-smi and `/proc/meminfo` say; each enrolled machine as it
last reported to the life's coordinator (`./hbp status` keeps that in `machines.json`, with when),
else as the last night found a core shard, else by the card it was enrolled with (`./hbp add NAME
--card 32gb`). One that never said is shown as absent, not counted, with how to make it say (a
1080 that only serves the senses talks to the life's feature port, not to the coordinator: enrol
it with `--card 8gb-pascal`, or describe it, `--with gtx1080-a=1080`). Nothing is reached on the
network, and nothing needs the internet.

**`--with` and `--without`.** `--with spark`, `gpu:32gb` (and its compute capability, `gpu:32gb:8.9`,
when it matters: Pascal cards serve inference only), a card by name (`5090`, `5080`, `4090`, `3090`,
`1080`, `1080ti`), `cloud:h100-80gb` (also `h200`, `a100-80gb`, `a100-40gb`, `l40s`, `rtx6000-ada`,
`b200`, or `cloud:80gb`) for a rented machine, `cloud:h100-80gb*2` for one rented machine with two
(up to eight) of that card, `cpu:64gb`, or a PC with its RAM, its cards and its CPU
(`cpu:128gb+5090+1080:16x4.5avx2`: cores x GHz and its widest vector); `NAME=SPEC` names it, or
describes an enrolled machine anew. `--without NAME`, `this`, or `all`.

**How it decides.** Each preset is counted on the meta device as a new life makes it (its
teacher's 248,320-token vocabulary, every sense and a body), in the life's container as `./hbp
grow --plan` is: its **day** is the life's plan for the Spark (the living brain, a fork for the
daily battery and the checkpoint it loads, the gate, the Spark's headroom) or, on a card, the
living brain and a fork beside what shares the card; its **night** is the budget the night itself
measures (`brain/growth/budget.py`, on the machine as described) and what that night does
(`brain/growth/partial.py`: the whole brain, across the core shards, k of its L workspace layers in
turn, or nothing). A size **fits** when it lives by day and its nights train it whole. It
**understands language** only when its language begins as a donor model's layers
(`spark-donor`: the Qwen3.5-2B base model's, `spark-max`: the 4B's); a brain grown from nothing
learns words from a teacher's targets and does not really understand language. **Recommended** is
the largest that fits and understands language; when its night has less than a tenth to spare
beyond the machine's own headroom, fit says it is at the edge and names the size with room. The
**grown** row is what `./hbp grow` reaches from the largest after its birth.

**A PC whose card trains the brain, with RAM to hold it too, is counted both ways.** A 5090 or
5080 trains the brain resident on the card (bf16, the 8-bit optimizer), its world, senses,
recogniser and teacher beside it; and its RAM can hold the brain too, in fp32, its heaviest layers
computed on that card (the **offload** path, [brain/compute.py](../brain/compute.py)), the card
then lending what its layers leave to the world and the senses, never to the teacher or the
household's models. Fit places and counts both, recommends the better, says which and why, and
what the other would hold: a brain that understands language over one grown from nothing (a 32 GB
card resident holds nothing that does, beside its parts; in 128 GB of RAM `small-donor` fits whole
and `spark-donor` lives), then the faster. `./hbp fit --apply` writes the plan of the way it
recommends (`--path offload` chooses the RAM; the console's brain move, mode `resident`, the card).
A card older than Turing (a 1080) is the brain's alone on the offload path, as before.

**Its senses are in every speed.** A moment is the brain's work and its senses': DINOv2 over the
moment's new frame at 448 px and Whisper's encoder over its 2 s of sound
([brain/growth/speed.py](../brain/growth/speed.py) ``SENSES``: both timed at their real size here,
one thread, and scaled; on a card from its published throughput, fp32 on Pascal, fp16 from Turing
on). On the brain's own CPU or card they add all of their time (the same CPU or card does both in
turn: ~0.8 s on an old AVX-only Xeon, past a live moment's 100 ms deadline, so each moment
perceives what they finished last); on another card or machine the moment waits for them, at most
that deadline. A night waits for a relived window's frames wherever they are encoded. Where the
brain is held in RAM fit also says what each place for them costs ("Its senses, wherever they
run"), and the console's preview says it before a move. When their host leaves (a laptop taken
away) the life encodes them itself, a **standby** on the brain's card where its layers leave room,
else its CPU ([brain/regionparallel/launch.py](../brain/regionparallel/launch.py)): never blind
and deaf, and the same 448 px, one fingerprint (a host at 224 px would be another function, refused
beside the others: a brain sees one world).

**Where a PC's card trains the brain** (the card way), every other part is placed card by card across
all the machines' cards, as the RAM way does: the world on a card that draws (never a compute-only
card), the senses on the fastest card, the teacher, the recogniser and the household's models where
there is most room, never more than a card holds, and each card's parts named; the advisor goes to
the RAM of the machine with the most room. On the owner's machines (a 5080 PC, the Xeon with a 1080
and a 1070, the laptop's 2060) that puts the brain on the 5080, the world on the 1080, the
recogniser on the 1070, the senses on the 2060 and the advisor in the Xeon's 128 GB; no card there
holds the teacher (~10 GB, Turing or newer) beside them, so at home it learns without distillation.
Before, the card way handed the helper roles out machine by machine and gave the laptop 20 GB of
its 6.

**What it found for each of your set-ups** (8-bit optimizer; `--plain-adamw` counts without it):

| Machines | Where the brain lives | What fits | Understands language | Its nights |
|---|---|---|---|---|
| **The Spark + the GPU PCs** (now) | the Spark; the 32 GB PC the teacher and the gateway, the 16 GB PC the world, the 1080s the senses and the speech recogniser | every preset; `spark-max` (8.06B) the largest and recommended, 2.1 GB of its night's 60.5 to spare: at the edge; `spark-donor` with 40.7 GB to spare | yes | whole; grown by `./hbp grow`: 17 layers, 8.16B |
| **Two Sparks** (`--with spark`) | the first; the second a core shard | `spark-max` with 111 GB to spare across the two | yes | whole, across the cable; grown: 28 layers x 22,464 units, 12.20B (the Spark's day stops it) |
| **One GPU PC alone, 32 GB** (`--without all --with gpu:32gb`) | the card, with the world (6.0 GB), the senses (3.9-4.9), the recogniser (2.7) and the teacher beside it | `12gb` (0.86B), grown from nothing, 5.0 GB to spare | **no**: `spark-donor` needs 42 GB by day and 75 by night there | whole |
| **One GPU PC alone, 16 GB** (`--with gpu:16gb`) | the card, with the same beside it | **nothing trains**: the smallest lives by day, and its nights rest | **no** | rest |
| **The first deployment's PC: an AVX Xeon, 128 GB, a GTX 1080 and a 1070** (`--with xeon=cpu:128gb+1080+1070:12x2.7avx`) | its RAM, the 1080 computing its heaviest layers; the world on the 1070; the senses, the recogniser and the advisor on its CPU | `small-donor` (1.59B), 33.8 GB of its night's 61.9 to spare: ~1.0 s a moment (its brain ~0.21 s, its senses ~0.80 on the CPU), ~2,600 windows a night; ~0.28 s with its senses on a laptop's 2060 | yes | whole; `spark-donor` lives (~1.7 s), 2 of its 16 layers a night |
| **The same PC with a 5090 added** (`...+5090+1080+1070`) | counted both ways: its RAM, the 5090 computing its heaviest layers (on this board's PCIe 3.0), the world on the 1080, the senses on the 1070 (resident on the 5090 only `32gb`, grown, trains whole) | `small-donor`, 38.1 GB to spare: ~0.20 s a moment, ~9,600 windows a night | yes | whole; `spark-donor` lives (~0.60 s), 4 of its 16 layers a night |
| **A modern PC with a 5090 and 128 GB** (`cpu:128gb+5090:16x4.5avx2`) | counted both ways: its RAM, its heaviest layers on the 5090 with the world and the senses beside them (resident on the card only `24gb`, grown, trains whole) | `small-donor`, 38.1 GB to spare: ~0.04 s a moment, ~35,900 windows a night | yes | whole; `spark-donor` lives in real time (~0.15 s), 4 of its 16 layers a night |
| **A modern PC with a 5080 and 64 GB** (`cpu:64gb+5080:16x4.5avx2`) | counted both ways: its RAM, its heaviest layers and the world on the 5080, the senses on its CPU, no advisor (its 22 GB are the brain's there) | nothing that understands language trains whole either way; `small-donor` lives in its RAM (~0.22 s a moment), recommended over the `6gb` (grown) that alone trains whole resident on the card | yes | in turn: 9 of its 12 workspace layers and 10 of its 28 language layers a night, every layer in 3 nights |
| **A rented H100, 80 GB** (`--with cloud:h100-80gb`) | the whole life, on a trip; the house waits; its teacher (at most 30% of the card) and its senses' encoders share the card | `spark-donor` (5.07B), 5.4 GB of its night's 40.1 to spare; `spark-max` lives there, its nights train part of it | yes | whole; grown: 18 layers x 9,600 units, 5.56B |
| **One rented machine with several H100s** (`--with cloud:h100-80gb*3`) | the brain spans every card; its teacher and its senses beside its last stage | `spark-max` (8.17B), across them | yes | across the cards, the whole brain cut; grown on these machines ~21.2B with three, ~35.1B with five ([below](#a-machines-cards-one-brain)) |

* **The 1080s as helpers.** They never run the life, the teacher or a core shard (no bf16, no
  main image: [below](#cards-older-than-turing-the-gtx-1080s-as-helpers)); fit gives each one helper
  role, the senses first, then the speech recogniser, then the household's models, and says what
  each PC then runs (`./hbp setup gpu --hosts ...` there, `./hbp setup world --asr gtx1080-b` on the
  world PC): the 32 GB PC keeps 8 GB of its card free beside the teacher, the 16 GB PC 9.4.
* **One GPU PC alone understands no language.** What the owner was told earlier, that a
  language-capable brain needs about 24-32 GB at night, was for a smaller donor brain than any preset
  here: the smallest that understands language, `spark-donor`, needs 75 GB at night on a card
  (45 on a trip, with no living copy beside it). A smaller donor preset would be needed for one PC.
* **A trip and coming home.** On a rented machine the life trains whole and may grow there
  (it grows to ~22.6B on a machine with three H100s, 5.56B on one, whose card its teacher and its
  senses share); it comes home whatever size it grew to, and at home its nights train what fits:
  `./hbp fit` there says how. Rent **one machine with several GPUs**: two machines of one GPU each
  train nothing together ([below](#two-cards)). The extra cards buy room for the brain itself, not
  a faster moment: `spark-max` thinks a moment in ~0.05 s and trains ~56,000 windows a 4 h night
  on three H100s, as one would were it large enough.

**With a living brain** (its checkpoint is there), fit adds its own size, whether it lives by day on
these machines, how its nights train (where the rotation of partial nights stands, and in how many
nights every layer has trained once) and its room to grow (`./hbp grow --plan`'s plan); it never
offers a smaller brain. A brain that grew into a second Spark and lost it trains part of its
workspace a night, its language's layers taking turns too where they must; it rests only if not
one layer fits even then, until the machine is back ([below](#removing-machines-lowers-it-the-brain-trains-less-and-stays-whole)).

**`--apply`.** For a new brain it sets the recommended preset (or `--preset NAME`) where `./hbp
setup` keeps it, the Spark's preset (and on a GPU PC, the preset it serves and the hosts its part
runs), after saying each change, and only with your yes (`--yes` at a script). It changes nothing
for a "what if" this machine is not in, or for a trip, and nothing of a living brain's size (`./hbp
grow` grows it, and it says so). What the other machines would run is said, never run from here.

The console's **Scale** section ([setup.md](setup.md#the-owners-console)) draws the same answer: each
size's day and night against what the machine has and its seconds a moment against a tick of the
world (0.2 s: real time; slower, the world waits for it), how fast it learns on each path, with the
what-ifs as a menu; its **Machines** section moves a part to another card or machine
(`./hbp place`) after a preview made from these numbers.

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
  gradients, EMA target and the episodic stores' tensors. The donors' shapes
  (`brain.hardware.DONOR_SHAPES`) and the frozen senses' (`brain.machines.FROZEN`) were checked
  field by field against each model's published `config.json` on Hugging Face (December 2026;
  the 2B's reproduces the 4.08B this project counted for `spark-donor` with its body); the run
  reads the real `config.json` and the plan is recomputed from it by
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
stretch being lived and the one being relived (`brain.hardware.day_frames_gb`). Once the
night has relived them (and a stretch let go from its sample, as soon as there are a few),
they are archived for good as video (~1.2 GB a day, [data.md](data.md), "What it saw") and
the raw files go; a life that crashed or was killed before its night leaves its folder
behind, and the next life to start archives every such folder whose process has ended
(`sweep_day_frames`), so a run of crashes cannot fill the disk with raw frames. With them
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

**Renting for a trip: one machine with several GPUs, not several machines.** A training trip goes
to one machine ([trips.md](trips.md#its-cards-its-teacher-and-its-senses-there)); two rented
machines of one H100 each have nothing faster than the internet between them, and nothing here
trains one brain across them (`./hbp fit` with two `cloud:` machines takes the larger and says the
other waits). One machine's cards share its own link, and the brain spans them all
([below](#a-machines-cards-one-brain)): every card holds a stage of it, the teacher and the senses
beside its last stage (`brain/trip.py` `trip_cards`).

## A machine's cards, one brain

A machine with more than one card that trains the brain (Ampere or newer) holds **one brain across
all of them**, and so do several machines: **the whole brain is cut**, by one device map
([brain/growth/stages.py](../brain/growth/stages.py),
[region-parallel.md](region-parallel.md#the-whole-brain-across-cards-and-machines)). With no setting
(`--brain-cards auto`; `off` keeps the first card; `stages` the older workspace-only processes).

* **Every large stack is cut into layers** — the donor's reading and speech (the language layers
  inherited at birth), the self cortex, the workspace, the senses' trainable encoders — and **every
  region is placed whole** on some card (regions that share a parameter together: reading's lexicon
  is speech's). Nothing stays pinned to the first card.
* **The map** follows `balanced_bounds`' rules, generalised: a machine's own cards first and
  contiguous; the regions on the life's card first (glue runs there, and a region elsewhere costs two
  crossings a call), the largest moved off first, each to a card of the life's machine with room for
  the whole of it; the stacks' layers in one run, the stacks that grow (workspace, self cortex) first,
  each card's share by its speed within its memory, so no card waits on a much slower one holding as
  many. It is made again after every growth and at every night's start: a card added or taken away is
  used or left by itself.
* **Within a machine: model parallel, in the life's own process**
  ([brain/regionparallel/devicemap.py](../brain/regionparallel/devicemap.py)): each module on its card,
  tensors moved at the boundaries over PCIe or NVLink. Every card keeps its parts' weights,
  gradients, optimizer moments, slow copy and living copy; one global clip covers them all; a grown
  layer or region lands on a card and the map moves whole layers and regions with their slow copy and
  moments. The checkpoint is one brain, by name, loaded mapped so no card holds all of it.
* **Across machines** the workspace's stages as before where they hold the brain; where the rest does
  not fit the first machine, the other stacks' layers go to the core shards as parts of the brain
  ([brain/regionparallel/remote.py](../brain/regionparallel/remote.py)): the same core link, door, token
  proof and refusal of the plain home LAN. A layer on another machine does not grow there (the
  workspace's own stages do), and the regions stay on the life's machine: the night's growth and
  the day's learner reach their weights directly.
* **What remains bounded** is only the sum of the hardware, and each region against the largest
  card of the life's machine (a region is never split). `./hbp fit` says both.
* **Pascal cards** (a GTX 1080 or 1070, a Tesla P40: no bf16, no Pascal code in the main image)
  are not stages of the core: they stay helpers (the senses, the speech recogniser, the household's
  models), as before.
* **Helpers.** The brain grows into what the teacher, the senses, the world and the household's
  models leave free first. It takes a helper's card whole only where its stage beside the helper
  would hold less than one workspace layer: then the teacher moves to the CPU (4-bit, in RAM) or
  another machine, the senses' encoders and the speech recogniser to the CPU (their deadline is
  counted where they run), the household's models to the phones. **The world never moves for it**
  and never onto a card that only computes: it renders the house. `./hbp place` makes the move;
  nothing moves a helper by itself.

**What the spread gives: room, not a faster moment.** A moment passes the cards in turn, so a
moment by day takes what the whole brain takes on one card (at the slowest card's pace) plus each
crossing. At night each stack's rows in flight go through its cards as micro-batches (GPipe's
schedule: the slowest card's share times `(rows + cards - 1) / rows`) and the regions in turn, so
the cards can be busy at once; `./hbp fit` estimates a night's windows from that (estimates: nothing
here has run on several GPUs).

**By day.** The living brain runs whole on the first card in bf16 while it fits (it and the daily
battery's fork); past that, **across the machine's cards by the day's map**, one moment at a time
(`devicemap.living`, built): each boundary a moment crosses there and back, ~0.03 ms on PCIe. 8-bit
weights by day are counted (~1.05 GB a billion parameters) and not built. Across machines a moment
would cross each core-link boundary (~0.7 ms on 10 GbE, ~6 ms on 1 GbE: `lifecore.moment_ms`), counted
against the 0.2 s tick and the live senses' 100 ms deadline and refused over Wi-Fi, the internet or
too many hops; the mechanism is built and held equal in the tests, and a shard serving a living
brain all day is not.

**What fit counts** (`./hbp fit --without all --with SPEC`, a new brain, 8-bit optimizer; the whole
brain cut across the cards; estimates):

| machines | largest that trains whole | grown on these machines | by day | a moment | a night |
|---|---|---|---|---|---|
| one H100, rented (`cloud:h100-80gb`) | `spark-donor` 5.07B (`spark-max` lives, its nights train part) | 5.56B | whole, bf16 | ~0.04 s | ~84,000 windows |
| one machine, three H100s, rented (`cloud:h100-80gb*3`) | `spark-max` 8.18B, across all three | ~21.2B | whole, bf16 | ~0.05 s | ~68,000 windows (one card's pace x1.21) |
| one machine, five H100s, rented (`cloud:h100-80gb*5`) | `spark-max`, across all five | ~35.1B | whole, bf16 | ~0.05 s | ~87,000 (x1.55) |
| five H100s as the home machine (`home=gpu:h100-80gb*5`) | `spark-max`, across all five (it trained in turn while its rest and living copy had to fit card 0) | ~28.8B (the world's 6 GB on card 0) | whole, bf16 | ~0.05 s | ~86,000 (x1.54) |
| eight RTX 5090s, 256 GB (`server=cpu:256gb+5090*8:32x3.0avx2`) | `spark-max` 8.18B, across all eight (it rested while its 7.3B rest had to fit one 32 GB card) | ~16.9B | across two cards, bf16, +0.15 ms a moment | ~0.10 s | ~43,000 (x1.65) |
| the owner's Xeon, a 1080 and a 1070, with the laptop's 2060 (`xeon=cpu:128gb+1080+1070:12x2.7avx`, `laptop=2060`) | `small-donor` 1.59B in its RAM (offload): no card here trains the core (Pascal, Turing: no bf16), they stay helpers | ~2.7B | in RAM | ~0.28 s | ~9,100 |
| that Xeon and the laptop, with a 5080 PC (`orbital=cpu:32gb+5080:12x3.7avx2`) | `12gb` 0.88B on the 5080, its only card that trains the core (the Xeon's and the laptop's stay helpers: the world, the recogniser, the advisor, the senses); `small-donor` 1.59B lives there and its nights train 3 of its 12 workspace and 3 of its 28 language layers in turn (all in 10) | ~0.97B (`12gb`) | whole, bf16 | ~0.03 s (`small-donor` ~0.11 s) | ~82,000 (`small-donor` ~29,000) |

The grown figures alternate depth and width while the cards hold them, with no widest width: past
the old ceiling the shapes run wide (five H100s: 21 layers x ~168,000 units), and the night grows
where a part's need asks, not toward that shape. What bounds each is the cards' sum (and each region
against the largest card, which none of these comes near: the largest, the lexicon reading and speech
share, is 6.5 GB with its training state at `spark-max`).

### Many machines on a network

**Eight gaming PCs with one 5090 each** (`--with pcN=gpu:5090`, eight times; `--link 10gbe` or
`1gbe`): their cards can be core shards (`./hbp add pcN --roles core`). Counted with the whole brain
cut (`brain/growth/stages.py`; estimates):

* `small-donor` (1.59B) trains whole; its workspace's own stages across the PCs grow it as before
  (~6.6B), the life's night taking them first.
* `spark-donor` (5.07B), which the workspace's stages alone could not train (its rest does not fit
  one 32 GB card), **trains whole across seven of them**: the first PC keeps its 27 regions, the
  workspace and the self cortex go to the second, reading's, speech's and the senses' layers to the
  others. It does not grow there: the stacks that grow keep to the life's machine for any shape they
  grow to, and one 32 GB card holds its regions and not them too. Each of its layers on another PC is
  a round trip of its own (a run of them on one shard is not yet sent as one): a night window crosses
  for ~0.1 s on a 10 Gb link (~41,000 windows a night, 0.95x one card's pace, were one large enough)
  and ~1 s on 1 GbE (~11,500, 0.27x).
* `spark-max` (8.18B) does not: the regions that stay on the life's machine (the lexicon it shares
  between reading and speech, 6.5 GB with its training state; the cerebellum; the self's parts) and
  what a step keeps resident there do not fit one 32 GB card. A first PC with two 5090s holds them:
  `spark-max` then trains whole across all nine cards and grows to ~8.8B there (the growing stacks
  on the first PC's two cards).

**Supported** on a link declared as the core's own (a direct cable, or a switch of their own on their
own subnet); **not** on the ordinary home network, which `corelink.py` refuses (the core's tensors have
no authentication or encryption of their own) and which is too slow to pay at a Spark preset's step
(`./hbp check`). By day the living brain stays on the first PC while it fits there.

### A Spark-size brain on many old cards

The owner's question: `spark-max` (8.17B), trained whole over many older cards on 10 or 100 Gb
networking. Counted honestly:

* **Not supported today.** A core stage trains in bf16 from the main image, which needs Ampere
  (8.0) or newer (`brain/machines.py` `ROLE_NEEDS`): a GTX 1080 or a Tesla P40 (Pascal, 6.1) has no
  bf16, and the main image's PyTorch has no Pascal code (the Pascal image is for inference
  helpers). Fit counts such a card as it would be: fp32 weights with plain AdamW (~20 bytes a
  parameter with the slow copy), its fp32 rate (8.9 TFLOPS a 1080, 11.8 a P40), and says it is not
  supported. bitsandbytes' 8-bit optimizer is not counted there: nothing here says it runs on 6.x.
* **Every part is cut now** (the language's stacks too: `brain/growth/stages.py`), so nothing about
  the brain stops it, only the cards: they stay **helpers** (the senses, the speech recogniser, the
  household's models), not stages of the core, and `./hbp fit` places the brain on the cards that
  train it. The arithmetic, were Pascal supported: ~163 GB of fp32 training state and its activations
  would need **~22 GTX 1080s** (7.7 GB usable each) or **~8 P40s** (23 GB usable each), and a night
  would cross ~21 or ~7 boundaries a window (~0.5 ms each on 10 GbE, ~0.05 ms on 100 GbE, ~0.1 ms on
  a PC's PCIe 3.0; a cut keeps each PC's four cards contiguous, so 4 PCs cross the network three
  times). Its pace would be the cards': fit estimates a `spark-max` moment at ~1.7 s on a 1080's
  fp32 (the world waits for it), and a night window at ~10 s of one 1080's work, pipelined over the
  stages.
* **By day** its weights alone are ~33 GB in fp32 (Pascal has no bf16): across ~5 1080s, ~1 ms a
  moment on 10 GbE, inside the live deadline but past the tick, the moment itself being slow.
  Whole on the main machine it needs ~17 GB in bf16 for one copy and ~35 GB with the daily
  battery's fork: a 48 GB card, or a 24 GB Ampere card (a 3090 or 4090) in 8-bit (~18 GB).

What is **measured** here: nothing on GPUs (this repository's machine has none): the cuts, the
crossings and the speeds are the budget's counts and published figures; the whole brain placed
across stand-in cards is held equal to one card on this CPU, every move counted and no operation
mixing cards (`tests/test_devicemap.py`), parts of it on a core shard too (`tests/test_remote_parts.py`,
gloo), the local stages' pipeline as before (`tests/test_cards.py`); and the speeds are scaled from the
reference CPU (`brain/growth/speed.py`). Everything else in this section is an estimate.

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
`HBP_NEIGHBOURS_GB` says what other processes take. **No size caps it any more**: no count of
layers (it was 48), no widest feed-forward (it was 4x the block's), no count of pathways (it was
32); the budget across every card, the RAM and the core shards is the only limit on size, and the
continuity battery the only one on change. The night grows the part that needs it
([night.md](night.md#growing-inside-the-budget)); when nothing it needs fits, it says so and what
would let it grow, and resumes by itself when hardware is added.

```bash
python -m brain.growth room --checkpoint checkpoints/life.pt     # ./hbp check prints it too
```

What the budget computes on a GB10's 128 GB for the brain a new life makes (its teacher's
248,320-token vocabulary, every sense and a body: 4.08B and 8.06B), the life's copy of the
weights resident at night (a simulated device: the plan's estimates and counts on the meta
device, not a measurement on a Spark; `./hbp fit` prints the same for any machine):

| preset | optimizer | the state may reach | state now | room to grow | `./hbp grow --plan` |
|---|---|---|---|---|---|
| `spark-donor` (4.08B) | 8-bit | 70.3 GB | 30.2 GB | 40.2 GB, ~70 layers | 16 → 30 layers, 6,144 → 18,816 units: 7.15B |
| `spark-donor` | plain AdamW | 70.3 GB | 38.6 GB | 31.7 GB | 16 → 22 layers, → 18,816 units: 6.11B |
| `spark-max` (8.06B) | 8-bit | 60.0 GB | 58.4 GB | 1.6 GB, 1 layer | 16 → 17 layers: 8.16B |
| `spark-max` | plain AdamW | 60.0 GB | 75.0 GB | **none**: its nights rest (below) | nothing to grow |

(The plan starts from the width the workspace really has — a donor's is its donor's, 6,144
and 9,216 units here; it used to start from the block's default and plan a smaller brain
than the one that lives. And the slow target is counted as it is: a brain whose language is a
donor's mirrors 43% of itself, not the 71% of a grown one, so `spark-max`'s state is 6.9 bytes
a parameter with 8-bit moments, 8.9 without. An earlier revision of this table counted the
presets without the life's vocabulary and body, 3.48B and 7.29B, and the target at 71%.)

So the largest preset leaves almost no room on one Spark, and none at all on the silent
optimizer fallback above: growth past it needs more machine — the core across machines
below.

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
  memory, self: 6.3B of `spark-max`'s 8.1B) stays there with its training state, the
  activations and both stores, plus **the living brain's whole copy** (2 bytes for every
  parameter, wherever its layer trains), and at least one workspace layer;
* **the Spark's day** — the living brain, a fork for the daily battery and the checkpoint
  that fork loads: three copies of the weights (6.3 bytes a parameter with slack) beside
  the gate container; `spark-max` leaves 31 GB of that day. When the weights themselves would
  outgrow it, `./hbp grow --plan` says so: the next step, inference across machines by day,
  is not built;
* the owner's limit, if given (`--memory-budget-gb`).

`./hbp grow --plan` counts every shard that answers the core door now (one that does not is
shown, not counted) and says how the target is cut. What the plan computes for `spark-max`
(the 8-bit optimizer; a simulated GB10 of 128 GB; estimates, not measurements):

| machines | room now | the plan's target | trainable | cut at the target | what stops it |
|---|---|---|---|---|---|
| one Spark | 1.6 GB, 1 layer | 17 layers × 9,216 units | 8.16B (+1%) | all on the Spark | the Spark's night |
| two Sparks, their 200 Gb/s direct cable | 110 GB | 28 layers × 22,464 units | **12.20B (+51%)** | layers 0–1 on the Spark, 2–27 on the second | the Spark's day (its living brain, a fork and its checkpoint) |
| the Spark + the 32 GB PC beside its teacher and the senses | 5.6 GB | 18 layers × 11,520 units | 8.59B (+7%) | 0–13 on the Spark, 14–17 on the PC | the PC's card: 5 GB free beside the 27B teacher and the senses |
| the same, the senses on a 1080 | 11 GB | 21 layers × 11,520 units | 8.97B (+11%) | 0–11 on the Spark, 12–20 on the PC | the PC's card: 9.5 GB free beside the teacher |
| the Spark + a 32 GB card as a shard alone | 34 GB | 21 layers × 22,464 units | 10.73B (+33%) | 0–4 on the Spark, 5–20 on the card | the card (a 32 GB card holds ~16 such layers) |

Without the day's bound two Sparks would reach 41 layers (14.9B); the Spark's own share —
the rest of the brain and the living copy — is what stops them then. A third Spark adds
little more: the day on the first binds first. `./hbp fit --with spark` shows it for the
brain you have.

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
on each): what `./hbp fit` answers for any machine ([above](#fit-it-to-your-machines)). Counted on
a simulated GB10, as the tables (estimates, not measurements):

* `spark-max` with 8-bit moments fits whole. With plain AdamW (75.0 GB of state against the 60.0
  one Spark leaves it) **its nights rest**: the 6.3B parameters outside the workspace training,
  beside every workspace layer's weights and slow copy, already need 64.2 GB. (An earlier
  revision said 6 of its 16 layers would train; it counted the 7.29B brain without the life's
  vocabulary and body.)
* A `spark-max` life grown into a second Spark, to 24 workspace layers (8.94B), trains **7 of
  its 24** a night on one Spark alone, every layer once in four nights; grown to fill the two
  (28 layers × 22,464 units, 12.20B) it **rests** on one alone, though it still lives by day
  (123 GB of 128). `./hbp fit --without spark-2` shows it for the brain you have, before you
  take a machine away.

Every growth waits until the whole brain fits again.
