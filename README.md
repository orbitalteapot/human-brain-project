# 🧠 Human Brain Project — a neural simulation of the brain, region by region

A from-scratch, self-supervised agent that learns the way a person might: it lives a
compressed **developmental lifecycle** by watching raw video (pixels + sound), then
continues learning inside a **simple 3D world** where it controls a body — limbs,
an eye, and a voice — while you watch its brain light up in real time.

Every module is a neural network standing in for one **section of the brain**. Nothing
is pretrained: no pretrained image classifier, object detector, or language model. All
structure is learned locally from raw experience.

> ⚠️ **Expectations.** This is a research-scale sandbox (~900M parameters on one 16 GB GPU),
> not a digital person. "Self-awareness" is the *goal that shapes the design*, not a
> claim about the result. See [Will it become intelligent?](#will-it-become-intelligent).

---

## Table of contents
- [How it works](#how-it-works)
- [Brain regions](#brain-regions)
- [Information flow](#information-flow)
- [Project structure](#project-structure)
- [Installation](#installation)
- [What data to feed it](#what-data-to-feed-it)
- [Usage](#usage)
- [Hardware, memory & batch size](#hardware-memory--batch-size)
- [Training time estimate](#training-time-estimate)
- [Will it become intelligent?](#will-it-become-intelligent)

---

## How it works

Two complementary training modes share **one brain** and **one checkpoint**:

1. **Lifecycle via video** (`train.py`) — the being passively watches media. It learns
   to see, hear, segment objects, predict the near future, and (later in "life") ground
   spoken words to what it sees. This is the bulk of learning.
2. **Embodied life in a 3D sim** (`embody.py`) — the being acts. Its motor cortex drives
   a jointed body; the world reacts; it learns to walk and vocalize by reinforcement while
   vision keeps refining itself and the cerebellum's world-model supplies curiosity.

A **developmental clock** gates learning by simulated age — for example, speech is ignored
until ~1 simulated year and phased in over the next two, so the being learns to *see*
before it learns *words*.

---

## Brain regions

| Module | Brain region | Role |
|---|---|---|
| [`VisualCortex`](brain/regions/visual_cortex.py) | Occipital / ventral stream | Raw RGB → features → object "slots" (via `SlotAttention`) |
| [`AuditoryCortex`](brain/regions/auditory_cortex.py) | Temporal lobe | Waveform → prosody / sound features |
| [`LanguageCortex`](brain/regions/language_cortex.py) | Wernicke | Comprehends language locally from ASR bytes |
| [`LanguageProductionCortex`](brain/regions/language_production.py) | Broca | Generates text token-by-token from the cognitive state |
| [`Thalamus`](brain/regions/thalamus.py) | Thalamus | Relays proprioceptive/sensor input |
| [`Brainstem`](brain/regions/brainstem.py) | Brainstem | Homeostasis: telemetry + drives + age |
| [`PrefrontalCortex`](brain/regions/prefrontal_cortex.py) | Prefrontal cortex | **Global workspace** — integrates all senses |
| [`Hippocampus`](brain/regions/hippocampus.py) | Hippocampus | Recurrent episodic memory + recall |
| [`BasalGanglia`](brain/regions/basal_ganglia.py) | Basal ganglia | Action selection + value |
| [`Amygdala`](brain/regions/amygdala.py) | Amygdala | Affect |
| [`Hypothalamus`](brain/regions/hypothalamus.py) | Hypothalamus | Drive regulation |
| [`MotorCortex`](brain/regions/motor_cortex.py) | Motor cortex | Continuous limb + voice control |
| [`Cerebellum`](brain/regions/cerebellum.py) | Cerebellum | Forward / world models, curiosity |
| [`AssociationCortex`](brain/regions/association_cortex.py) | Association cortex | Cross-modal binding, word→object grounding |

The [`Brain`](brain/brain.py) wires them together (~**900M** parameters, trained with an
8-bit optimizer + gradient checkpointing to fit 16 GB).

---

## Information flow

### 1. One perceptual moment (`Brain.encode`)

```mermaid
flowchart LR
    V[Video RGB] --> VC[Visual cortex]
    A[Audio wave] --> AC[Auditory cortex]
    T[ASR bytes] --> LC[Language cortex]
    S[Proprioception] --> TH[Thalamus]
    B[Telemetry + drives + age] --> BS[Brainstem]

    VC --> PFC[Prefrontal cortex<br/>global workspace]
    AC --> PFC
    LC -->|× speech gate| PFC
    TH --> PFC
    BS --> PFC

    VC -. objects .-> ASSOC[Association cortex]
    LC -. words .-> ASSOC
    ASSOC --> HIP

    PFC --> HIP[Hippocampus<br/>memory GRU]
    HIP --> BG[Basal ganglia<br/>action + value]
    HIP --> AM[Amygdala<br/>affect]
    HIP --> HY[Hypothalamus<br/>drives]
    HIP --> MC[Motor cortex<br/>limbs + voice]
    HIP --> LP[Language production<br/>grounded text out]
    HIP --> CB[Cerebellum<br/>predict next]
```

### 2. Lifecycle training from video (`train.py`)

```mermaid
flowchart TB
    M[Media file .mp4/.mkv/...] --> D[Decode ~2s windows<br/>RGB · audio · ASR text]
    D --> P[Pair consecutive windows<br/>current + next]
    P --> E[Brain.encode current]
    P --> E2[Brain.encode next · no grad]
    E --> L{Self-supervised losses}
    E2 --> L
    L --> W[world prediction]
    L --> PX[pixel reconstruction]
    L --> SL[slot dynamics]
    L --> AV[audio↔visual alignment]
    L --> SP[speech↔object grounding<br/>age-gated]
    L --> LG[text production<br/>age-gated]
    L --> MM[memory recall]
    W & PX & SL & AV & SP & LG & MM --> O[AdamW update]
```

### 3. Embodied closed loop (`embody.py`)

```mermaid
flowchart LR
    WORLD[3D world] -->|eye image| BRAIN[Brain]
    WORLD -->|audio| BRAIN
    WORLD -->|proprioception| BRAIN
    BRAIN -->|motor: joints + voice| WORLD
    WORLD -->|reward: walk / balance / imitate| RL[Actor-critic + curiosity]
    RL --> BRAIN
    BRAIN -->|activations + cause→effect| VIZ[Browser dashboard]
    WORLD -->|body / eye view| VIZ
```

### 4. Developmental curriculum

```mermaid
timeline
    title Simulated age (gates what can be learned)
    0y : See, hear, segment objects, predict
    1y : Speech grounding + text production fade in
    3y : Speech fully integrated
    18y : Configured end of the lifecycle
```

---

## Project structure

```
train.py                     # entry point — lifecycle training from video
embody.py                    # entry point — 3D simulation + live brain viz
transcribe.py                # helper — generate Whisper transcript sidecars
requirements.txt
brain/
├── config.py                # all hyperparameters / brain scale
├── brain.py                 # Brain — wires every region together
├── checkpoint.py            # tolerant loading across architecture changes
├── instrumentation.py       # BrainProbe — live per-region activations
├── losses.py                # self-supervised objectives
├── training.py              # LifespanTrainer (video)
├── data/                    # media decoding + byte tokenizer
├── regions/                 # one file per brain region
├── embodiment/              # world.py · loop.py · config.py
└── viz/                     # server.py (SSE) + index.html (three.js)
```

---

## Installation

Requires Python 3.11+ and a CUDA GPU (tested on an RTX 5080, 16 GB).

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch numpy av bitsandbytes    # or: pip install -r requirements.txt
```

`bitsandbytes` provides the 8-bit optimizer the default ~900M brain needs to fit 16 GB.
Without it, set `use_8bit_optimizer=False` and shrink the model in [config.py](brain/config.py),
or training will OOM. `av` (PyAV) is only needed for video training; the 3D simulation
runs without it.

---

## What data to feed it

**Video training** consumes a **folder of video files** (searched recursively):

```
video/
├── documentary.mp4
├── walk_in_the_park.mkv
└── cartoons/episode01.webm
```

- **Supported formats:** `.mp4 .mkv .mov .avi .webm .m4v`
- Each file is decoded into synchronized ~2-second windows of **raw RGB frames**
  (resized to 112×112), a **16 kHz mono waveform**, and optional **text**.
- Frame size/labels don't matter — there are **no labels**. It learns from pixels and sound.

**What kind of video works best**

- **Long, continuous, natural footage with sound.** Think life-like streams: walks,
  daily life, nature, conversations, children's programming. Continuity matters because
  the being learns by predicting the *next* moment.
- **Variety over time** — many scenes, objects, voices, environments.
- **More hours = more "life."** The design targets a *lifespan* of experience; tens to
  hundreds of hours is a reasonable starting scale, more is better.
- Egocentric / first-person video is ideal (closest to "eyes"), but not required.

**Optional: language grounding & speech.** To let the being learn to *understand* and
*produce* words, drop an ASR transcript next to each video as a JSON-Lines sidecar.
Generate it with any speech-to-text tool (e.g. Whisper). Transcripts train both the
comprehension cortex (word↔object grounding) and Broca's area (grounded text generation).

```
documentary.mp4
documentary.transcript.jsonl      # preferred  (documentary.jsonl also accepted)
```

Each line is one timestamped segment:

```json
{"start": 12.30, "end": 14.10, "text": "the fox jumps over the log"}
```

**Auto-generate transcripts** with the bundled Whisper helper (uses `faster-whisper`,
which decodes via PyAV — no ffmpeg needed):

```bash
pip install faster-whisper
.venv/bin/python transcribe.py video/ --model small     # writes *.transcript.jsonl next to each video
```

It skips files that already have a sidecar, reports files with no speech, and falls back
from GPU to CPU automatically if CUDA libraries mismatch. Use talkative footage — a
wordless clip yields an empty transcript and no language learning.

Without transcripts the being still learns vision, audio, objects, and prediction — it
just stays pre-verbal.

**Making it talk.** Once trained, `Brain.speak(state)` autoregressively generates text
from a cognitive-state vector (e.g. the current `memory_latent`), decoded back to a string
with `ByteTokenizer.decode(...)`. Text output stays age-gated, so early in "life" it says
nothing.

**3D simulation** needs **no data** — the world generates the being's eye images, sounds,
and proprioception procedurally.

---

## Usage

### Train on video (the lifecycle)

```bash
.venv/bin/python train.py video/ --batch-size 8 --workers 8
```

| Flag | Default | Meaning |
|---|---|---|
| `media_root` | — | Folder of video files (required) |
| `--checkpoint` | `checkpoints/brain.pt` | Save/resume path |
| `--batch-size` | `8` | See [memory guidance](#hardware-memory--batch-size) |
| `--workers` | `4` | DataLoader decode workers (raise to feed the GPU) |
| `--save-every` | `1000` | Steps between checkpoints |
| `--max-steps` | `0` | `0` = run the full 18-year lifecycle |
| `--device` | `auto` | `auto` / `cuda` / `cpu` |
| `--set` | — | Override any `Config` field, repeatable (e.g. `--set model_dim=1536`) |

Training **auto-resumes** if the checkpoint exists, rebuilding the exact architecture from
the `*.config.json` sidecar saved next to it.

### Live in the 3D world (and watch the brain)

```bash
.venv/bin/python embody.py --viz          # open http://127.0.0.1:8080
```

| Flag | Default | Meaning |
|---|---|---|
| `--checkpoint` | `checkpoints/brain.pt` | **Same brain as video training** |
| `--viz` | off | Serve the browser dashboard |
| `--steps` | `0` | `0` = run until Ctrl-C |
| `--update-every` | `8` | RL rollout length before each update |
| `--port` | `8080` | Dashboard port |
| `--device` | `auto` | `auto` / `cuda` / `cpu` |
| `--set` | — | Override any `Config` field (normally inherited from the checkpoint) |

The dashboard shows the 3D body, the being's eye view, a **brain-activity graph** (which
region is firing), the highlighted **cause → effect** pathway, and live reward/loss charts.
Toggle each overlay from the header.

### Recommended workflow

```bash
# 1) Give it a childhood of video
.venv/bin/python train.py video/ --batch-size 8 --workers 8

# 2) Then let it wake up in a body, reusing everything it learned
.venv/bin/python embody.py --viz
```

Because both modes share `checkpoints/brain.pt`, you can alternate freely.

---

## Hardware, memory & batch size

Measured on an RTX 5080 (16 GB), bf16 compute, **8-bit optimizer + gradient checkpointing**,
full training step:

| Batch | Peak VRAM | Notes |
|---|---|---|
| 8 | ~14.0 GB | Default (~900M params); drop to batch 6 if you hit OOM |

The two memory-saving levers are on by default in [config.py](brain/config.py):
`gradient_checkpointing=True` (recompute activations in backward) and
`use_8bit_optimizer=True` (bitsandbytes AdamW8bit). Together they turn what would be a
~2 GB-of-VRAM 258M model into a **900M** model that still fits. The embodied loop is
single-agent and peaks ~9.7 GB. Checkpoints are ~5.1 GB (weights + 8-bit optimizer state).

To scale differently, edit `model_dim` / the per-area `*_layers` in `config.py`. Measured
ceiling on 16 GB is ~900M (batch 8); `dim1280` OOMs.

### Scaling to bigger hardware

Every `Config` field is overridable from the command line with `--set field=value` (no
code edits needed), and each checkpoint saves a `*.config.json` sidecar so resumes and the
embodied loop always rebuild the **exact** architecture they were trained with.

On a larger GPU (e.g. A100/H100 40–80 GB) push scale and batch up:

```bash
# ~2–3B-parameter brain on an 80 GB card
.venv/bin/python train.py /data/videos --batch-size 24 --workers 16 \
    --set model_dim=1792 --set memory_dim=2048 \
    --set transformer_layers=28 --set frame_encoder_layers=16 \
    --set text_encoder_layers=12 --set language_production_layers=12
```

Data scaling is already handled: the loader streams and shards a whole folder tree of
videos (`RANK`/`WORLD_SIZE`-aware) and loops indefinitely, so it ingests arbitrarily
large datasets without loading them into memory. Point `media_root` at the full corpus
and raise `--workers` to keep the GPU fed.

> **Multi-GPU note:** the dataset shards across `RANK`/`WORLD_SIZE`, but gradient-synced
> multi-GPU training (DDP) is not wired into the trainer yet — today, scale via a single
> larger GPU. DDP is the natural next step for a multi-GPU node.

---

## Training time estimate

The lifecycle is **157,785 steps** (18 simulated years at 1 simulated hour/step).
Compute-only throughput on the RTX 5080 at the default ~900M scale:

| Batch | Steps/s | 1 sim-year | Speech onset (1y) | Full 18-year lifecycle |
|---|---|---|---|---|
| 8 | ~1.45 | ~1.7 h | ~1.7 h | **~30 h** |

> These are **compute-bound floors**. Real wall-clock is usually **1.5–3× longer**
> because video decoding (PyAV, CPU) is the true bottleneck — raise `--workers` and use
> fast local storage to keep the GPU fed. (The smaller 258M brain ran ~3× faster; scale
> trades speed for capacity.)

**What "progress" looks like (one lifecycle):**

- **Minutes:** pixel-reconstruction and prediction losses fall fast.
- **~30 min (sim age ~1y):** object slots stabilize; audio↔visual alignment forms;
  speech grounding begins.
- **Hours (sim age 3y+):** words start binding to objects and the being begins emitting
  short **grounded text** — naming/describing what it perceives (needs transcripts).
- **In the sim:** balancing/standing emerges before directed walking; babbling before
  tone imitation — typically **tens of thousands** of embodied steps.

---

## Will it become intelligent?

Honest answer: **a single 18-year lifecycle will not produce a self-aware being.**

- **Scale.** 900M parameters fills a 16 GB GPU (via 8-bit optimizer + checkpointing) but is
  still *many orders of magnitude* smaller and slower than a biological brain.
- **What matters more than size.** Any emergent competence comes from the *learning
  signals* — predictive world-modeling, cross-modal grounding, and the embodied
  action↔consequence loop — and from the *amount and diversity of experience*. Feeding it
  far more varied video, and running many lifecycles, matters more than one long pass.
- **Reasonable near-term outcomes:** stable object perception, short-horizon prediction,
  audio-visual and word-object associations, and a body that learns to balance, walk, and
  babble toward heard tones — all learned from scratch, with the whole brain visible as it
  happens.

Treat "self-awareness via a simulated lifecycle" as the **north star** guiding the
architecture, and this repository as a working, inspectable substrate to experiment
toward it.
