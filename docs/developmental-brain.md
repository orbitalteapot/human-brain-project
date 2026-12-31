# 🧠 Human Brain Project — a mind that sees, hears, reads, and writes

A from-scratch, self-supervised being, first built with **no body and no motor system of
any kind**. It watches through a camera, listens through a microphone, reads what you give
it, and answers in writing — while you watch its brain work in a browser. (It has a body
now where it lives in a world: a brain made with the `scene` modality has a motor cortex.
See [Brain regions](#brain-regions).)

Vision and hearing in; text out. That boundary is the design, not a stage still to be
built: speaking is motor output — the motor cortex is precisely what drives the larynx —
so there is no vocal cortex, no larynx, and no text-to-speech anywhere in the repository.

Every module is a neural network standing in for one **section of the brain**. Nothing
inside `brain/regions/` is pretrained: no image classifier, no language model, no ASR.
What *is* borrowed lives in `brain/periphery/`, deliberately outside the brain, so the
boundary stays visible.

> ⚠️ **Expectations.** This is a research-scale sandbox, not a digital person.
> "Self-awareness" is the *goal that shapes the design*, not a claim about the result.
> See [What to actually expect](#what-to-actually-expect).

---

## Start here

```bash
# 0. Verify the machine is ready — catches a dead driver, a full disk, an empty
#    video folder. Everything it reports is something that would otherwise cost days.
python scripts/preflight.py --preset 32gb --gpu-decode

# 1. Put your own footage in place. This is the one corpus you supply.
mkdir -p corpora/video && cp /your/footage/*.mp4 corpora/video/

# 2. Start. It fetches every other corpus (~80 GB), trains each part in turn,
#    assembles them, and lives the lifecycle. Leave it alone.
python run_pipeline.py --days 14 --preset 32gb --gpu-decode --workers 8
```

Watch it at **http://127.0.0.1:8080** — the same URL through every stage. Pause, force a
checkpoint, or stop cleanly from there.

| | |
|---|---|
| Check progress | `python run_pipeline.py --status` |
| Resume after a crash or reboot | re-run the same command; finished stages are skipped |
| Talk to it mid-run | `python chat.py` — falls back to the CPU on its own so it does not fight training for VRAM |
| See the schedule first | `python run_pipeline.py --days 14 --plan` |

**~14 days** gets a brain that reads, writes, sees objects, and holds a conversation —
using Whisper to hear, and writing its side of it. Training its own ear is **off by
default** because it buys authenticity rather than capability; add `--own-senses yes`
if you want it.

Smaller card? `--preset 16gb` gives a real 748M brain, roughly 2–3× slower. Smaller still? `--preset 6gb` is the floor that learns anything. No GPU yet?
`--preset cpu` checks the plumbing runs and learns nothing.

---

## Table of contents
- [How it works](#how-it-works)
- [Brain regions](#brain-regions)
- [Information flow](#information-flow)
- [Memory](#memory)
- [Curiosity and autonomy](#curiosity-and-autonomy)
- [Installation](#installation)
- [The data it needs](#the-data-it-needs)
- [Usage](#usage--step-by-step)
- [Hardware and model size](#hardware-and-model-size)
- [Verifying it works](#verifying-it-works)
- [What to actually expect](#what-to-actually-expect)

---

## How it works

Training happens in two stages, because training one brain end-to-end on video is the
slowest possible route to any of this — video decoding dominates the wall clock, most of
what language needs has nothing to do with pixels, and when something fails to learn
there is no way to tell which part failed.

**1. Grow the organs.** Each capability trains alone, against its own corpus and its own
metric. [`checkpoint.py`](../brain/checkpoint.py) merges the results by copying every tensor
whose name and shape still match.

| Trainer | Learns | Corpus | Gate |
|---|---|---|---|
| [`train_reading.py`](../train_reading.py) | reading, writing | Gutenberg | bits/byte well below 8.0 |
| [`train_vision.py`](../train_vision.py) | seeing, objects | your video | slots separate; retrieval above chance |
| [`train_hearing.py`](../train_hearing.py) | hearing | LibriSpeech | WER < 30% |

There is no fourth trainer. A `train_voice.py` would be training a vocal motor output, and
the being has none: with or without a body, its words come out as text.

**2. Live the lifecycle.** [`train.py`](../train.py) loads all three and trains the workspace,
memory, and grounding jointly on a mixed corpus, over eighteen simulated years.

Every weight is still trained from scratch by you. The sensory cortices simply develop
before the whole mind runs, which is roughly the order it happens in anyway.

---

## Brain regions

| Module | Brain region | Role |
|---|---|---|
| [`VisualCortex`](../brain/regions/visual_cortex.py) | Occipital / ventral stream | RGB → features → object "slots" |
| [`AuditoryCortex`](../brain/regions/auditory_cortex.py) | Temporal lobe | Waveform → **mel frame sequence** → CTC, prosody |
| [`LanguageCortex`](../brain/regions/language_cortex.py) | Wernicke | Comprehension, as a **token sequence** |
| [`LanguageProductionCortex`](../brain/regions/language_production.py) | Broca | Writes text with a KV cache (bytes, or a teacher's tokens; the donor's decoder when language is inherited) — the only output of a brain without a body |
| [`Thalamus`](../brain/regions/thalamus.py) | Thalamus | Relays interoceptive input; with borrowed senses, the top-down gain on their tokens |
| [`Brainstem`](../brain/regions/brainstem.py) | Brainstem | Homeostasis: drives + developmental age |
| [`PrefrontalCortex`](../brain/regions/prefrontal_cortex.py) | Prefrontal cortex | **Token workspace** — binds words to things |
| [`Hippocampus`](../brain/regions/hippocampus.py) | Hippocampus | Recurrent trace + episodic recall |
| [`BasalGanglia`](../brain/regions/basal_ganglia.py) | Basal ganglia | **Epistemic** action, eight of them: attend / ask / consult / use_tool / read / replay / report / think |
| [`Insula`](../brain/regions/insula.py) | Insula | The felt state: measured, as the workspace's self tokens, and felt as one vector |
| [`Amygdala`](../brain/regions/amygdala.py) | Amygdala | A fast route over the percepts; core affect from appraisal — and it changes what is attended to and remembered |
| [`AnteriorCingulate`](../brain/regions/cingulate.py) | Anterior cingulate | How confident it is that its own answer is right; the sense that something is off; control to choosing and the workspace |
| [`Parietal`](../brain/regions/parietal.py) | Parietal cortex | Agency (what its own choice changes) and the body schema |
| [`TemporoparietalJunction`](../brain/regions/temporoparietal.py) | Temporoparietal junction | Self and other; with a body, how someone feels |
| [`SelfCortex`](../brain/regions/self_cortex.py) | Default-mode and salience networks' cortex | The self's own cortex: the donor's layers, as deep as the workspace |
| [`DefaultMode`](../brain/regions/default_mode.py) | Medial prefrontal and posterior cingulate | The self-model; writes into the self tokens, choosing and speech |
| [`VentralTegmental`, `LocusCoeruleus`, `BasalForebrain`](../brain/regions/neuromodulators.py) | VTA/SNc, locus coeruleus, basal forebrain | Dopamine, noradrenaline, acetylcholine: broadcast gains |
| [`Hypothalamus`](../brain/regions/hypothalamus.py) | Hypothalamus | Curiosity, boredom, sleep pressure |
| [`Cerebellum`](../brain/regions/cerebellum.py) | Cerebellum | World model; supplies surprise |
| [`AssociationCortex`](../brain/regions/association_cortex.py) | Association cortex | Word ↔ object binding |
| [`InquiryCortex`](../brain/regions/inquiry.py) | — | Turns uncertainty into a question |
| [`NarrativeCortex`](../brain/memory/narrative.py) | — | The slow timescale a plot lives on |
| [`SceneCortex`](../brain/embodiment/scene.py) | Dorsal stream, body schema | With a body: each thing, voice and sound it perceives, its body and its last action, as workspace tokens |
| [`SocialCortex`](../brain/selfhood/empathy.py) | Orbitofrontal / ventromedial PFC | With a body: each person's bond added to their token |
| [`MotorCortex`](../brain/regions/motor_cortex.py) | Motor cortex | With a body: what to aim at, how to move, which verb, whether to speak — every moment |
| [`Connectome`](../brain/regions/connectome.py) | Long-range white matter | Pathways between regions, formed and pruned at night |

**Each part has its own job, as in a human brain.** The audit of every module against the
structure it stands for, the self split into its regions, the self's own cortex, the
neuromodulators, the loops and every pathway's anatomical basis — and what is deliberately
not human-like — are in **[brain-anatomy.md](brain-anatomy.md)**. The table of regions with
stable keys is `scripts/brain_map.py`'s.

**A motor cortex only with a body.** A brain made without the `scene` modality has no
body, so it has no motor cortex and nothing inherits its role: there are no limbs to
drive, and a vocal cortex would not have been a way around that — the motor cortex is
exactly what drives the larynx, so speaking is motor output wearing a sensory-sounding
name. A brain made with `scene` — the life's brain, living in a world — has a body, and
with it [`MotorCortex`](../brain/regions/motor_cortex.py) (built by
[`brain/embodiment/wiring.py`](../brain/embodiment/wiring.py)). Each moment it reads the
workspace's tokens of the things it sees and of its own body, and chooses what to aim at,
how to move, which verb to do and whether to speak. What it says is still Broca's, as
text: there is no vocal cortex in either brain. Every action's efference copy goes to the
cerebellum. The body is in [body.md](body.md); every region and connection, with its
shapes, is in [brain-map.md](brain-map.md).

Without a body, what that leaves is genuinely asymmetric, and deliberately so: two senses
in (sight and hearing), one channel out (text). `AuditoryCortex` stays because hearing is sensory;
`LanguageProductionCortex` stays because bytes are expression with no muscle anywhere in
the path. Nothing in `brain/` synthesizes audio, and `brain/periphery/` holds one
peripheral — the borrowed ear.

---

## Information flow

### One perceptual moment (`Brain.encode`)

```mermaid
flowchart LR
    V[Camera] --> VC[Visual cortex]
    A[Microphone] --> AC[Auditory cortex]
    T[Text] --> LC[Language cortex]
    B[Drives + age] --> BS[Brainstem]

    VC -->|12 object slots| PFC[Prefrontal cortex<br/>token workspace]
    AC -->|audio frames| PFC
    LC -->|word tokens| PFC
    BS --> PFC
    EP[(Episodic store)] -->|recalled| PFC

    AC -.->|CTC| HEARD[heard text]
    PFC --> HIP[Hippocampus]
    HIP --> EP
    HIP --> LP[Broca → writes<br/>the only way out]
    HIP --> BG[Basal ganglia<br/>what to do next]
    HIP --> CB[Cerebellum<br/>predicts next]
    CB -.->|surprise| CUR[curiosity + event boundaries]
```

Nothing is pooled to a single vector before the workspace. That is the change that makes
word-to-object binding expressible at all: attention can align *this word* with *that
object* only if both are still present as separate tokens.

### The workspace's order

With an inherited language (`language_init=donor:`, every Spark preset) the workspace is
the donor's hybrid stack, and that stack is causal. Its Gated DeltaNet layers are a
recurrence, so they cannot read the future. Its attention layers were trained causal. So
each of the workspace's tokens reads only the tokens before it, and the order of the
streams decides what each one can see. A causal workspace takes its streams in this
order (`percepts-first` in [`WORKSPACE_ORDERS`](../brain/config.py);
`cfg.workspace_order` is `auto`):

| | Streams, in order | Why there |
|---|---|---|
| 1 | object slots, audio, the scene (its things, its body, its last action), the thalamic relay, the brainstem | What it perceives comes first, so perception is not conditioned on the words or on itself. Top-down attention reaches perception through the thalamus's gain instead (the last moment's memory, narrative and affect). |
| 2 | words | After everything perceived, so each word can attend to the objects and the things it names. |
| 3 | memory: recalled episodes, its life memory, the narrative | Reads what it perceives and what was just said. |
| 4 | the self (5 tokens) | How it is, read against what it perceives, is told and recalls. |
| 5 | CLS | Reads everything. Its LayerNorm is the workspace's readout. |

Measured on the tiny brain of [`scripts/brain_map.py`](../scripts/brain_map.py), by
gradient (how much a stream's outputs depend on another's inputs):

- **The self's tokens** now depend on the scene, the relay and the brainstem. In the
  order before (slots, audio, words, memory, self, scene, relay, brainstem, CLS) they
  could not depend on any of the three.
- **The words** still attend to the object slots. Untrained, in the tiny brain's one
  attention block, that was 38% of their attention before and is 21% now. They now also
  attend to the scene's things (35%), which before they could not reach at all.

Other considerations:

- **Readouts by position.** Nothing reads a stream back by its position. The workspace
  returns each stream's span, and the motor cortex finds the scene's tokens by that span.
- **Positions.** The rotary positions on the attention layers are relative, and the
  stream embeddings are indexed by stream, not by place.
- **Bidirectional attention over the percepts** is possible for the 4 attention layers,
  but not for the 12 DeltaNet layers beside them, and the donor's attention was trained
  causal. So the order is the lever.
- **Checkpoints.** A brain keeps the order it was saved with. `--set workspace_order=...`
  moves it, and its workspace then relearns.
- **A grown workspace** is bidirectional, so every token sees every other in any order.
  `auto` keeps the order it always had (`legacy`). There the order moves only the rotary
  distances, and the one place it showed was a small body learning to eat. Over 8
  seeds it learned to eat in 0.7 to 1.0 of trials in the old order, and in 0.3 to 1.0
  in the new one.

### Running as one brain

`Brain.encode` stops at the workspace's readers, which is right for a trainer scoring a
subset of objectives and wrong for a brain meant to be running whole — it leaves several
regions dormant. **`Brain.moment` (formerly `think`) runs all of them, in their anatomical
order**, and it is the one function every lived moment goes through: a conversation, the
practice and infancy lives, the brain map and the evaluators
([brain-anatomy.md](brain-anatomy.md#one-moment-of-the-brain)). `active_regions()` says which
ran.

Four connections make it an integrated system rather than its regions in a row (the loops
through the basal ganglia, the cingulate and the default mode are in
[brain-anatomy.md](brain-anatomy.md#the-pathways-added-each-with-its-anatomical-basis)):

| Connection | Why it matters |
|---|---|
| **Top-down modulation** ([`modulation.py`](../brain/regions/modulation.py)) | Memory and narrative state produce per-channel gain and shift on the visual and auditory cortices. Without it the workspace only ever *reads* from perception and never writes back, so attention has no mechanism to exist. Zero-initialized, so it starts as the identity and must earn its influence. |
| **Writing attends the workspace** | Broca's area conditions on the workspace *tokens*, not one summary vector — the same bottleneck that made word-object binding impossible on the input side, avoided on the output side. |
| **Narrative joins the workspace** | Where the being is in a longer arc is available to what it perceives and says next. |
| **One surprise signal, two consumers** | The cerebellum's prediction error drives *both* curiosity and event segmentation, so the two can never disagree about what was surprising. |

A gradient from a language loss reaches the visual cortex — there is a test for exactly
that. Integration is not general intelligence, but it is the prerequisite that was
missing: a mind whose parts can condition on each other.

### The developmental curriculum

| Sim age | Stage | Diet | Switches on |
|---|---|---|---|
| 0–1y | perception | video 70 / speech 30 | Pixels, masked-mel, world model, slots |
| 1–3y | words | video 50 / speech 50 | Grounding and hearing fade in |
| 3–6y | conversation | speech 60 / video 30 / text 10 | CTC full weight, turn-taking, answered in writing |
| 6–12y | reading | text 50 / speech 35 / video 15 | Text corpus, listening while it reads |
| 12–18y | integration | balanced | Everything, longer context, dialogue |

No stage has a share for a voice, because there is nothing to train on the way out. The
share that would have gone there is spent on hearing instead.

Age advances on **experience actually consumed**, not step count, so the curriculum fires
at the same point regardless of batch size or GPU.

### How its wiring forms with age

The same age decides how its wiring forms ([brain-anatomy.md](brain-anatomy.md#how-its-wiring-forms)):

* **Born over-connected.** A newborn life opens every candidate connection between its regions at
  once, weakly, as an infant brain's exuberant connections spread early signals widely; its nights
  prune those that never come to matter (the keep or let-go test of its fast connections), all of
  the rest staying open at birth, half at six, none from twelve. On a small machine a prioritised
  subset opens, and the log says why.
* **Sensitive periods.** Each part's plasticity follows its age as in people: the senses are most
  plastic early and settle first, then the body, language, regulation and association cortex; the
  front of the brain (the workspace, the self, the anterior cingulate, the default mode) stays
  plastic longest and the hippocampus for life. The day's traces, the day's small steps and the
  night's training each take a part at its rate. A life is born with the table
  (`--born-with sensitive_periods=off` for none, or `human,front=25/20/0.6` to change one kind).
* **Spontaneous waves.** In its first year, before its senses mean anything, each morning begins
  with a short phase of its own structured activity: retinal waves sweeping across patches of its
  field and cochlear bursts of neighbouring frequencies, as a baby's retina and cochlea fire before
  birth. They are internal patterns, never words, and the wiring forms on them first
  (`--spontaneous-waves`, `brain/spontaneous.py`).

---

## Memory

Four timescales, previously all collapsed into one GRU that reset every step and did not
survive a restart.

| System | Span | Where |
|---|---|---|
| Working | seconds | Workspace + attention |
| Recurrent trace | ~16s | Hippocampal GRU, trained with truncated BPTT |
| **Fast connections** | hours | [`plasticity.py`](../brain/plasticity.py), [`plasticity_layers.py`](../brain/plasticity_layers.py) — synaptic traces between regions and on every layer, by day |
| **Episodic** | hours–years | [`EpisodicStore`](../brain/memory/episodic.py) — searchable, on disk |
| Semantic | permanent | Cortical weights, via sleep consolidation |

**Fast connections form by day; sleep decides what stays.** Every moment it lives writes a
low-rank trace on its main pathways (what it holds in mind into its self, the words and its
feeling bound into memory, the workspace back to its relay, its feeling into what it says and
does): a fast weight, added to the night's weights and never changing them, so a connection made
in the morning changes what it thinks and does that day, and decays over hours unless kept. As
the night begins each trace is judged on moments of the day it never learned from, with it and
without it; what helped becomes one of the connectome's pathways (the slow weights then do what
the trace did), and the rest is let go. A few MiB and a few milliseconds a moment on any PC
([brain-anatomy.md](brain-anatomy.md#fast-connections-by-day-kept-by-sleep)).

**Every layer adjusts by day.** Beside the pathways, every weight matrix of every part, the
inherited language layers included, carries a low-rank fast trace added to its night's weight
([`plasticity_layers.py`](../brain/plasticity_layers.py)): written each moment by a Hebbian rule
gained by how much the moment mattered (the VTA's reward error, whose sign keeps good and bad apart,
the locus coeruleus's surprise, the amygdala's salience, the basal forebrain's attention), bounded,
fading over hours. Links form, strengthen, weaken and fade while it lives; a guard on its speech
slows or stops the language layers' traces if what it inherited would suffer. At night what helped
is made permanent in the layer's own weights, the rest is removed, and what grew is turned down
([brain-anatomy.md](brain-anatomy.md#every-layer-by-day)).

Episodes are written from **everything it experiences** — video, passages it reads,
utterances it hears, and live conversation — gated by surprisal, so material it already
predicted well does not take a slot.

**Event boundaries fall out of machinery already present.** The cerebellum's prediction
error is the same signal that drives curiosity; when it spikes, an episode closes and is
written. A [`NarrativeCortex`](../brain/memory/narrative.py) then runs over *events* rather
than windows, so its horizon is minutes — which is what following a plot requires.

Episodes store **raw text beside the embeddings**, so memory is inspectable and it can
quote you rather than merely behave as though it remembered.

[`MindState`](../brain/memory/state.py) persists separately from the weights and far more
often. Close the interface and reopen it tomorrow and the conversation continues.

### Recognizing people

It recognizes you the way a person does: not by matching one stored picture, but by
building an **identity** across every time it has seen you.

| Piece | What it does |
|---|---|
| **Identity head** ([`visual_cortex.py`](../brain/regions/visual_cortex.py)) | Each object slot gets an embedding of *what it is*, separate from where it is or how it is lit. Slot attention has already separated you from the background, so changing rooms does not change the vector. |
| **Invariance objective** ([`losses.py`](../brain/losses.py)) | The same slot at two moments of a window is a free positive pair — different pose, light, part-occluded — and every other object in the batch is a negative. This is what makes the embedding survive appearance change rather than track it. |
| **Entity store** ([`entities.py`](../brain/memory/entities.py)) | Each identity keeps several *exemplars*, not an average. Averaging views of a face blurs exactly what separates one person from another; matching the nearest exemplar lets one identity cover front-on and profile. Every encounter adds a view, so recognition improves over time. |
| **Names** | `POST /api/name` binds a name to whoever is on camera. Tell it once, and afterwards it knows. |

Measured on a controlled task where identity and nuisance occupy separate subspaces,
training the invariance objective raised same-object separation from **+0.20 to +1.07**,
giving **30/30 recognition under conditions never seen**, **0/150 false positives**, and
exactly one entity per object.

`GET /api/recognize` returns who is visible, how familiar, and how many times seen.
Entities persist, so it recognizes you tomorrow.

**What decides whether this works is training, not scale.** In an untrained identity
space views of one person land far apart and fragment into several entities — there is a
test asserting exactly that. The fix is not a looser threshold, which would merge
different people, but the invariance objective doing its job. Expect fragmentation early
in a run and consolidation as vision trains.

---

## Curiosity and autonomy

Run `live.py --autonomous` and, once nobody has spoken for a while (`--quiet`, 20 s), it
acts by itself: each moment goes through the conversation's own session, its policy
chooses, and the choice is carried out — it attends, reads the next passage of a document
from a folder you allow (`--library`), asks you about what it could not make out (the
question waits on the page until someone speaks), or replays what a passage brings back
([`brain/autonomy/loop.py`](../brain/autonomy/loop.py): `unprompted`, run by `drive` on the
page server's own loop, one at a time with your turns). `/api/state` shows what it chose
and why, what it is reading, and its question.

**Curiosity rewards learning progress, not prediction error.** An agent maximizing raw
error is captured by noise — point a camera at wind-blown leaves and it stares forever.
[`curiosity.py`](../brain/curiosity.py) rewards the *derivative* instead, so noise (high
error, flat) and mastered material (low error, flat) both score zero, and only the edge
of comprehension pays out. Each action is credited with the surprise of the moment that
followed it, and each document with the surprise its passages brought.

**It learns at night, not while it wanders.** Sleep pressure (its waking moments, or the
hypothalamus's drive) sends it to rest, and its curiosity is saved with its state. The
learning is the night's: `night.py --wait` on the same checkpoint and state replays what
it already knew beside what it lived, measures every change on held-out text and **undoes
it** if it forgot ([night.md](night.md)). That undo is what makes leaving it running
overnight reasonable. (An awake-time consolidator with an anchor penalty and a regression
alarm was once described here; nothing ever ran it, and it is gone.)

---

## Installation

Requires Python 3.11+ and, for training, a CUDA GPU.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Optional borrowed ear, so speech reaches it before its own ear works:

```bash
pip install faster-whisper
```

---

## The data it needs

**Each capability needs a different diet, and using the wrong one is the most expensive
mistake available here.** A thousand hours of film will not teach speech: the speech in it
is multi-speaker, buried under a score, and labelled by an ASR model that was guessing.

| Capability | Corpus | Why this one |
|---|---|---|
| Hearing | **LibriSpeech** 960h | Clean and accurately labelled — the only kind CTC converges on |
| Reading | **Gutenberg** | Volume of clean prose |
| Objects, grounding | **your video** | What film is genuinely good for: binding words to things |

There is no single-speaker corpus in that table. LJSpeech was fetched to train a voice;
with no voice to train, speech is fetched to be *heard* and LibriSpeech is the better
corpus for that. (`brain/data/speech.py` still reads an LJSpeech directory if you happen
to have one — it is perfectly good labelled speech to listen to.)

```bash
python scripts/fetch_corpora.py --all --root corpora
python transcribe.py corpora/video/          # Whisper sidecars for grounding
```

Expected layout — `train.py` uses whichever subfolders exist:

```
corpora/
├── video/     documentary.mp4 + documentary.transcript.jsonl
├── speech/    LibriSpeech tree, or a JSONL manifest
└── text/      *.txt
```

---

## Leave it running

One command runs everything — fetch, train each organ, assemble, live the lifecycle —
and resumes from where it stopped if anything interrupts it.

```bash
python run_pipeline.py --days 18            # start it and walk away (downloads everything)
python run_pipeline.py --days 18 --plan     # see the schedule first
python run_pipeline.py --status             # where is it up to?
```

Re-running the same command after a crash, a reboot, or a deliberate stop **skips
finished stages** and continues. Video is the one corpus you supply; everything else is
fetched.

**It asks before training its own ear.** That gate is deliberate — the stage costs a
large block of compute for something Whisper already does well, and what it buys is
authenticity rather than capability. Answer at the terminal, or from anywhere:

```bash
touch checkpoints/approve_own_senses        # yes, train it
touch checkpoints/approve_own_senses.no     # no, keep the borrowed ear
python run_pipeline.py --days 18 --own-senses no   # decide up front
```

### Progress cannot be lost halfway

Four separate protections, because a fortnight is a long time for one file to survive:

| | |
|---|---|
| **Refused bad saves** | A checkpoint containing NaN or infinity is **not written**. The last good one stays intact and the run halts loudly, rather than a single bad step silently destroying two weeks of work. |
| **Rotating generations** | `brain.pt`, `.pt.1`, `.pt.2`, `.pt.3` — loading walks back through them until one is readable, so a power cut mid-write costs one generation, not the run. |
| **A durable history** | Every save is also kept in `checkpoints/history/` (a hard link, no copy): the newest of each of the last 7 days, 52 weeks and every month for good (`HBP_CHECKPOINT_HISTORY`, [data.md](data.md)). The rotation never deletes the only copy of a save, and loading falls back through the history too. |
| **Milestones** | Finishing a stage copies its checkpoint to `checkpoints/milestones/`, outside the rotation, where nothing later can overwrite it. |
| **Disk guard** | A save is refused if the free space could only hold part of it. Half a checkpoint is a corrupt checkpoint. |

Lower `--save-every` to lose less to an unexpected crash; the default is 500 steps.

### What you can do from the browser while it develops

The dashboard at `http://127.0.0.1:8080` stays on the same URL through every stage.

**Watch:**
- Loss curves for all objectives, and held-out metrics as they are computed
- The **collapse monitor** — the panel that catches silent failure. If workspace spread
  heads to zero, stop the run; everything training on top of it is learning from nothing
- Curriculum stage, simulated age, and which gates are open
- Input frames beside their reconstructions, and **slot masks as a colour overlay** — you
  watch objects separate
- **Playable audio**: what it heard, and what its auditory cortex reconstructed from a
  masked copy of it. The second catching up to the first is what learning to hear sounds
  like. Nothing on this dashboard is the being talking — it has no voice
- Which pipeline stage is running and how many hours have gone in

**Do:**
- **Pause / Resume** — frees the GPU without losing anything, e.g. to use the machine
- **Checkpoint now** — force a save before you touch anything
- **Stop & save** — end the stage cleanly rather than killing a process mid-write

Controls are honoured *between* steps, so a click never interrupts a backward pass or a
checkpoint write.

### Video decoding

Decoding 1080p footage on the CPU runs at about **3.6 windows/second per worker**
(measured, 7x realtime). Training at batch 6 x sequence 8 consumes ~48 windows/second at
one step/second, so 16 CPU workers roughly *match* the GPU with no headroom.

NVDEC decoding moves that off the CPU entirely:

```bash
python run_pipeline.py --days 18 --gpu-decode --workers 4
```

Two things to know. NVDEC is separate silicon from the SMs, so it does not compete with
training for compute — but every decoding worker holds its own CUDA context (~200-300 MB),
so **pair `--gpu-decode` with few workers**, not many. Each worker is far faster, so you
need fewer anyway.

If the hardware path produces nothing — a driver problem rather than an unsupported
codec — it says so, switches to CPU decoding for the rest of the run, and carries on.
Slow training is recoverable; silently training on an empty corpus is not.

### Talking to it while it trains

You can, but not on the GPU at the same time. The arithmetic at the default 1.3B:

| | |
|---|---|
| Training | ~9 GB state + ~14 GB activations = **~23 GB** |
| A second process for inference | weights + activations + CUDA context = **~5 GB** |
| Together | **~28 GB of 32** — almost no headroom, so fragmentation kills one of them |

So the trainers record that they hold the card, and `chat.py` and `live.py` notice and
**run on the CPU instead**. Replies take a few seconds rather than milliseconds, and the
training run is not touched:

```bash
python chat.py                    # says why it chose the CPU, then works
```

If you want a fast reply, press **Pause** on the dashboard first — that frees the whole
card, and nothing is lost. Resume when you are done.

Reading the checkpoint while training writes it is safe: saves go to a temporary file
and are moved into place atomically, so a reader sees either the old file or the new one
and never a half-written one. Milestones are a stable alternative:

```bash
python chat.py --checkpoint checkpoints/milestones/lifecycle.pt --device cpu
```

---

## Usage — step by step

Every step below is a command you can copy. Times assume one modern GPU; see
[what to actually expect](#what-to-actually-expect).

### Step 0 — Check the machine

```bash
python scripts/preflight.py --preset 32gb --gpu-decode   # the one that matters
pytest tests/                                            # 394 tests, fixtures synthesized — no corpus needed
python scripts/vram_probe.py --write                     # optional: measure precisely
```

Preflight checks the driver, VRAM against the preset, free disk, PyAV and NVDEC, and
which corpora are present — and prints what to do about anything it finds. The pipeline
runs it first and refuses to start on a blocking problem, because a run that begins
without a working GPU is still running a fortnight later with nothing to show.

`vram_probe` is optional and advisory: it measures the largest configuration that
actually fits and writes a config sidecar. `--preset` is usually enough.

### Step 1 — Get the corpora (~80 GB, a few hours)

```bash
python scripts/fetch_corpora.py --all --root corpora
mkdir -p corpora/video && cp /your/footage/*.mp4 corpora/video/
python transcribe.py corpora/video/          # Whisper sidecars, for grounding
```

### Step 2 — Grow the organs

Each trains alone against its own metric. Run them **one at a time** — two at 1.3B would
need 27 GB of a 32 GB card and contend badly.

```bash
# Critical path — nothing works without these
python train_reading.py corpora/text  --viz --workers 16    # ~100 GPU-h
python train_vision.py  corpora/video --viz --workers 16    # 50–100 GPU-h

# Background track — Whisper covers this meanwhile, so it never blocks
python train_hearing.py corpora/speech --viz --workers 16   # 100–200 GPU-h
```

Three trainers, not four. There is no voice to train.

Watch [http://127.0.0.1:8080](http://127.0.0.1:8080) while they run. Stop when the gate
in the table above is met — or when a metric flatlines, which means something is wrong
rather than finished.

### Step 3 — Assemble one brain

```bash
python scripts/merge_brains.py --out checkpoints/brain.pt
```

This is the step that connects the modular stage to the joint one. Each region is taken
from the module that owned it; it reports what percentage came from trained weights.
Missing modules are left at initialization and named in the output.

### Step 4 — Live the lifecycle

```bash
python train.py corpora --checkpoint checkpoints/brain.pt --viz --workers 16
```

Now every region trains together, the corpus mix shifts with simulated age, and grounding
binds words to things. Resumes automatically if interrupted.

### Step 5 — Talk to it

```bash
python live.py                                        # http://127.0.0.1:8080
python live.py --ear learned                          # its own ear only
python live.py --autonomous --library ~/documents     # left alone, it reads and asks
python chat.py                                        # headless text, same memory
```

Pick camera and microphone in the settings panel. Typing and talking reach the brain the
same way once the words exist; the microphone just goes through its ear first. It always
answers in writing — there is no audio coming back. Close it and reopen tomorrow — the
conversation continues.

### Verify everything is running as one brain

```bash
python -c "
from brain import Brain, Config
from brain.config import read_config_sidecar
import torch
cfg = read_config_sidecar('checkpoints/brain.pt') or Config()
m = Brain(cfg).eval()
s = dict(video=torch.rand(1,cfg.video_frames,3,112,112), audio=torch.randn(1,cfg.audio_samples)*.1,
         text=torch.randint(1,200,(1,cfg.text_tokens)), sensors=torch.zeros(1,cfg.sensor_dim),
         telemetry=torch.zeros(1,cfg.telemetry_dim), drives=torch.zeros(1,cfg.drive_dim),
         age_fraction=torch.ones(1,1), language_gate=torch.ones(1,1))
with torch.no_grad(): out = m.think(text_target=s['text'], **s)
for region, live in m.active_regions(out).items(): print(('  OK ' if live else '  -- ') + region)
"
```

All fourteen should read `OK`. A brain made with a body (`scene`) also lists its scene
cortex and its motor cortex. There is no vocal cortex in either: words come out as text.

**The training dashboard** (`--viz`) shows loss curves, the collapse monitor, curriculum
gates, input beside its reconstruction, slot masks as a colour overlay so you can watch
objects separate, and **playable audio** — what it heard, and what the auditory cortex
rebuilt from a masked copy. Both panels are the ear; neither is the being talking.

**The live interface** has device pickers for camera and microphone, plus a switch
between its own ear and Whisper. Typing and talking reach the brain the same way once the
words exist; the microphone just goes through its ear first, and the reply comes back as
text. A/B-ing the learned ear against the borrowed one is itself a progress readout.

---

## Hardware and model size

Sized against what each capability demonstrably needs, not against available VRAM:

| Capability | Module | Needs | Reference point |
|---|---|---|---|
| Hearing | Auditory + CTC | 150–250M | Whisper-base is 74M and works |
| Writing | Language production | 300–500M | Byte-level needs more than subword |
| Reading | Language cortex | 150–250M | — |
| Objects | Visual + slots | 200–300M | SAVi-class 10–50M is adequate |
| Integration | Workspace, memory, heads | 100–150M | — |
| **Total** | | **~900M floor · ~1.1B sweet spot** | |

Speaking has no row. It used to cost 50–100M for a vocal cortex; that budget is not spent
at all, which is why the shipped default fell from 1.52B to 1.32B.

### Smaller cards

`--preset` sizes the brain for what you have. A 16 GB card gives a **real brain**, not a
broken one — it is at the floor in the table above, not below it.

| Preset | Params | Batch | Seq | Windows/step | Notes |
|---|---|---|---|---|---|
| `--preset 6gb` | 196M | 2 | 12 | 24 | ~4.3 GB of 6 · 24 windows/step · the floor that still learns |
| `--preset 8gb` | 264M | 3 | 12 | 36 | ~6.7 GB of 8 · 36 windows/step |
| `--preset 12gb` | 548M | 2 | 16 | 32 | ~8.5 GB of 12 · 32 windows/step |
| `--preset 16gb` | 688M | 3 | 16 | 48 | ~12.3 GB of 16 · 48 windows/step |
| `--preset 24gb` | 1.02B | 4 | 16 | 64 | ~18.4 GB of 24 · 64 windows/step |
| `--preset 32gb` | 1.41B | 5 | 16 | 80 | ~25.4 GB of 32 · 80 windows/step · the discrete-card default |
| `--preset spark` | 3.94B | 10 | 16 | 160 | ~70 GB of 128 · 160 windows/step (320s of continuous experience) |
| `--preset cpu` | 17M | 1 | 2 | 2 | for checking the plumbing works, not for learning anything |

The small batch a 16 GB card forces would normally cripple the contrastive objectives —
two in-batch negatives is not a learning signal. The negative queue is exactly the
mitigation: it supplies thousands of negatives regardless of batch size, so this is the
one scaling problem already solved.

A preset is ignored when resuming a checkpoint, because resizing mid-run would make every
saved tensor the wrong shape.

**Spend spare VRAM on experience, not parameters.** Training state costs ~11 bytes per
parameter (fp32 weights + gradients + 8-bit Adam + a bf16 EMA target), or ~6 with
`param_dtype=bf16`. Everything left over buys `batch × sequence_length` — how much
*continuous* experience each gradient step sees. Language lives across seconds and
sentences, so under truncated BPTT a **900M model at S=16 learns more language than a
1.8B model at S=2**.

A note on 8-bit: `use_8bit_optimizer` quantizes **optimizer state only**. Weights and
compute stay bf16/fp32. Genuine 8-bit *weights* are not offered — post-training
quantization is a different problem from training, and int8 training from scratch diverges.

---

## Verifying it works

**Losses going down is not evidence.** Every degenerate solution here — a constant
workspace, one slot owning the whole image, a contrastive loss satisfied by noise —
produces clean-looking curves. That is why [`brain/eval/`](../brain/eval/) exists and why
the collapse monitor ships from the first run rather than the last.

```bash
pytest tests/                     # 394 tests, fixtures synthesized — no corpus needed
```

| What | Signal | Baseline |
|---|---|---|
| Collapse monitor | workspace spread and effective rank hold up | spread → 0 means stop |
| Audio-visual retrieval | R@1 | chance is `k/n`, reported alongside |
| Slot usage | uniformity near 1 | near 0 means one slot took everything |
| World model | beats copy-the-current-frame | if not, it has learned no dynamics |
| Hearing | WER | emitting nothing scores 1.0 |
| Reading | bits/byte | uniform over bytes is 8.0 |

---

## What to actually expect

**A single lifecycle will not produce a self-aware being.** Some honest numbers, on one
modern GPU running continuously:

| Stage | GPU-hours | Yields |
|---|---|---|
| Reading | ~100 | Coherent sentence structure |
| Vision + objects | 50–100 | Stable object slots |
| Integration | 100–200 | Grounding, dialogue, turn-taking |
| **Working brain, borrowed ear** | **~250–400** | ≈ 1.5–2.5 weeks |
| Hearing from scratch | 100–200 | WER 20–30% — its own ear |
| **Fully self-contained** | **~350–600** | ≈ 2–3.5 weeks |

For calibration: **30 hours on 1000 hours of kids' films produces a transcript that is
mostly wrong and a workspace that has barely separated objects.** The gap is roughly 10×
the compute, on the right data.

What is reasonable to expect: stable object perception, short-horizon prediction,
word-object association, conversations it can resume tomorrow, self-directed reading, and
questions asked unprompted about what it cannot resolve — all learned from scratch, with
the whole brain visible and audible while it happens.

Treat "self-awareness via a simulated lifecycle" as the **north star** guiding the
architecture, and this repository as a working, inspectable substrate to experiment toward it.
