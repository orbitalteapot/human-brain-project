# Training a brain on recordings, and talking at the terminal

*Moved here from the README, word for word. This is the older path, beside the life in the
house: a brain trained on a life's recordings (books and speech fetched, the video yours),
then talked to at the terminal. The commands that start it are in the README's
["Start here"](../README.md#start-here), under "Another way". The hardware it needs is
[hardware.md](hardware.md).*

## Learning by day and by night

How a life in the house learns is split as a brain's is ([night.md](night.md),
[brain-anatomy.md](brain-anatomy.md#day-learning)):

| | By day | By night (01:00–05:00) |
|---|---|---|
| **What learns** | two small parts: the cerebellum's predictor of the next moment (19.3M parameters of `small-donor`'s 1.58B) and the striatum's critic (0.5M) | the whole brain (or the part of it that fits: [night.md](night.md#a-brain-larger-than-its-machines-it-trains-less)) |
| **From what** | each moment just lived: the prediction error against the moment as it came (graded as the night's world model is trained to predict it), and dopamine's error (the progress the moment brought, less what the critic expected) | the day relived, what it was told, practice, new connections, its own tuning |
| **How** | a small Adam step of its own (a tenth of the night's learning rate) every 8 moments on the newest 32, clipped, never on NaN or Inf, in the time a tick has to spare (`brain/day_learning.py`) | `LifespanTrainer` and every phase's own guard |
| **Bounded** | the day's change is a delta of at most 2% of each group's norm on top of the night's weights | each phase is measured and kept or undone |
| **Checked** | at the start of the night, on held-out moments of the day: kept (folded into what the night trains) or dropped | every phase, the same night |

The Mind's policy also learns from conversation by day, as before (`Mind.improve`, every few
turns); its critic is the same value head, and what the Mind changes is the night's weights'
part, not the day's delta. Training on recordings (below) has no day: everything trains in
`train.py`'s steps.

`--day-learning on|frozen|off` is the owner's (`./hbp setup spark --life-args "--day-learning
off"`, then `./hbp up`). A research session that asked not to be learned from (`learn = false`)
freezes it while it is open, as does a protocol with `day_learning = false`; a fork's is frozen
unless its protocol says `day_learning = true`.

## At the terminal: aux brains, its body, and several machines

**Aux brains.** Phones and CPU-only PCs can run small models (llama.cpp under Termux,
Ollama) and lend them as extra consultants: enroll the device, start its worker with
`--aux NAME=llamacpp:http://127.0.0.1:8080` (loopback only), then `python talk.py
--aux` (or `chat.py` / `live.py`) offers every one whose device is connected, as
`<device>/<NAME>`. They are weak and hallucinate; the self learns which ones help from
what their answers do to its confidence (`/advisors`). See
[docs/distributed.md](distributed.md).

**Its body.** An enrolled device is part of the self, not only compute the scheduler
uses: whenever devices are enrolled, the conversation entry points keep a body schema
of this machine and every device that connects — its kind, cores, memory, GPUs, battery,
what it offers (a hosted model, aux brains, transcoding) and whether it is usable now,
all from what the device measured, never from its name. A device that connects
mid-conversation is taken up at once (its aux brain becomes a consultant, with an innate
prior from its measured size and hardware that a few real answers outweigh), one that
leaves is let go, both are remembered in its autobiography, and how much of its body it
can use is two of its interoceptive channels. It knows its body; it cannot enroll,
start or command any part of it. `/body` shows it.

**One brain across several machines.** With the senses as frozen pretrained encoders
(DINOv2 for vision, Whisper's encoder for hearing), any number of the owner's machines —
small GPUs, or CPUs, slower — serve them as feature servers: `python -m
brain.regionparallel host --join CODE --media <its copy of the corpus>` on each, and the
coordinator's `FeaturePool` shards every batch's windows over them in proportion to
their measured throughput, prefetches ahead, and re-shards when one leaves or joins.
For a sense that trains away from the coordinator, `train.py --split` keeps the core (workspace,
memory, self, choosing, reading, speaking, …) on the training machine and trains vision
and hearing on the owner's enrolled GPU machines, each running `python -m
brain.regionparallel host --join CODE --media <its copy of the corpus>`. Placement is
computed from what each part measured (`--place vision=<device>` overrides it; `python
scripts/preflight.py --split` shows it), frames never cross the network, a checkpoint is
one `brain.pt` that loads on one machine, and a host that disappears pauses training
(or, with `--fallback-local`, its sense comes back here). The one difference from
training on one machine — the top-down context a remote sense receives is detached — is
held exact by tests. See [docs/region-parallel.md](region-parallel.md).

In conversation: `/how` shows its measured state (and its body), `/body` the parts it
is made of, `/goal` what it is working on, and `/value` how much each kind of action
has helped it. `/pending` and `/show NAME` list the tools it wrote and their exact
source. `/approve NAME [network]` lets one run. `/sleep` consolidates what it was told.

---

## Language from day one

A life recording teaches perception magnificently and language barely at all. Thirty
years at 16 hours a day is 316M visual windows. The text it comes with is about 6.4B
word-equivalent tokens of pre-1928 fiction, against the ~79B a 3.9B model wants. So the
*shape* of language is borrowed: a frozen teacher model's next-token distribution is
distilled into the brain's own language path from step 0. Reading still waits for
school; being spoken to does not.

- **One vocabulary for life.** The brain adopts the teacher's tokenizer, and it can
  never change. The recommended teachers (Qwen3.5 / 3.6 / 3.8 / Qwen4) share one
  248,320-entry vocabulary, so the teacher can be upgraded over the years without
  breaking distillation. The check compares vocabulary *identity*, not size.
- **Trimmed to the corpus.** At width 2816 that vocabulary would make ~700M parameters,
  18% of the brain, a lexicon of tokens it will rarely meet. `scripts/build_vocabulary.py`
  keeps the tokens your corpus uses and spells any other along its BPE merges. That is
  lossless, and distillation runs over the kept tokens.
- **At full size without running out of memory.** Logits are produced a chunk at a time
  under activation checkpointing. The teacher sends its top-64 tokens per position,
  which at full width equals the exact KL.
- **Does it work?** On a small brain, with teaching on, the KL to the teacher fell
  6.41 → 3.89 in 25 steps. Reading the same text alone moved it *away*, 6.41 → 9.32.

| Machine | Teacher (default) | Resident |
|---|---|---|
| The 32 GB GPU PC, for `spark-max` ([hardware.md](hardware.md)) | `Qwen/Qwen3.5-27B`, 4-bit | ~19 GB (estimated) |
| DGX Spark, 128 GB | `Qwen/Qwen3.5-9B`, bf16 | ~20 GB |
| 32 GB card | `Qwen/Qwen3.5-4B`, 4-bit | ~3.5 GB |
| 16 GB card | `Qwen/Qwen3.5-2B`, bf16 | ~4.5 GB |

These ids come from the Qwen release notes. Hugging Face was unreachable from where this
was written, so confirm them on first download. If 4-bit cannot load, the loader falls
back to 8-bit, then bf16, and says so at each step. bitsandbytes ≥ 0.49 ships aarch64
builds for GB10. It leaves fused MoE experts unquantized, so MoE teachers do not shrink
under 4-bit.

---

## Training on a life

The thing this is built for: a first-person recording of a childhood, birth to thirty,
video and audio. The curriculum was written for that shape — vision and hearing from
birth, words around one, reading at six, and a long adult stretch that is mostly
consolidation. What it was not written for is the *size*.

```bash
# 1. Shrink the archive to what the brain actually looks at. Do this first.
python scripts/transcode_life.py /archive/life --out corpora/video --workers 16
#    ...or with the owner's enrolled devices too, reading it from shared storage
#    (docs/distributed.md):
#    python scripts/transcode_life.py /nas/life --out corpora/video --distributed --shared-root /nas

# 2. Transcribe it. Dialogue is what binds words to things.
python transcribe.py corpora/video/

# 3. Measure it, and calibrate the curriculum to what is actually there.
python scripts/index_corpus.py corpora/video --write-config checkpoints/brain.pt --years 30

# 4. Live it.
python run_pipeline.py --days 60 --preset spark --gpu-decode --workers 8
```

### Senses are optional

The goal is a self that knows itself, and that does not have to come through video.
`--modalities` says what the brain is made to take in — `text` alone, `text,hearing`,
or `text,hearing,vision` (the default). A sense left out is not built at all: no
region, no parameter, no feature host, no loader, and nothing in the core that only
served it (`brain/modalities.py`). Without sight no video frame is ever decoded and
`transcode_life.py --modalities text,hearing` keeps only the sound; with text alone
the brain lives by reading. Its body says "I do not see; I was made without sight",
not that its sight is unavailable. A brain can gain a sense later — the same command
with `--modalities text,hearing,vision` on its checkpoint keeps every weight and
optimizer moment of the core and builds the new sense fresh.

```bash
python run_pipeline.py --days 30 --preset spark --modalities text,hearing
python scripts/preflight.py --preset spark --modalities text   # what it costs, what it needs
```

### Why step 1 is not optional

| | 1080p archive | transcoded to 128p |
|---|---|---|
| Storage for 175,000 h | **350 TB** | **~14 TB** |
| Decode, one pass, 20 cores | **51 days** | under 2 days |
| GPU, one pass (Spark) | 11–23 days | 11–23 days |

The brain sees **112×112 pixels**. A 1080p frame carries 165 times that many, every one
of them decoded, scaled and discarded on every pass. At life scale decode is the
bottleneck by a factor of two to four, and the fix is to stop storing detail the model
has never had access to. `transcode_life.py` goes to 128p — a little above the 112 the
loader crops to — keeps the aspect ratio so people are not stretched, keeps audio at the
16 kHz the cochlea wants, and copies the transcript sidecars across. It does not touch
the originals.

### Why step 3 is not optional either

The developmental clock divides experience consumed by `lifetime_experience_hours` to
get an age. **Nobody can set that by hand**, because nobody knows the duration of their
own archive. Set it too low and the being is thirty years old in its first week: it
runs the entire curriculum against the opening hours of infancy and spends the rest of
the run at full gates with none of the arc behind it. The default of 3,000 hours is
**58× too small** for a recorded life.

So it is measured. `index_corpus.py` reads every container header — no decoding — caches
the file list, and writes the true figure into the config sidecar where the trainers
read it. It refuses to write a lifespan under an hour, because that value is the one
that silently ruins a run.

The cache is not a nicety either: `find_media` used to walk the corpus tree once per
DataLoader worker, so a life-sized archive meant twenty simultaneous recursive scans of
tens of terabytes every time a trainer started. The cache is used only while every folder
in it is as it was when indexed: footage added since (a recorded life grows every day)
sends the loaders back to walking the tree, and says so, until `index_corpus.py` runs
again (it reuses every duration it already read).

### What a pass actually costs

At `--preset spark` — 3.94B parameters, 160 windows a step — 175,000 hours is **1.97M
optimizer steps** for one pass, which is roughly three weeks of GPU time once decode is
out of the way. Expect to want several passes. The curriculum re-reads the same life at
different ages, which is the point: a four-year-old and a fourteen-year-old watching the
same afternoon are not doing the same thing.

Thirty years of recording is also far more than any single pass needs. The sampler draws
a *diet*, not an exhaustive sweep, so coverage matters more than completeness — and
there is no harm in the archive being larger than the training run.

---

## What to expect after a life has been trained

Grounded in the arithmetic above rather than in hope. The budget is a 3.94B brain, one
pass of 1.97M steps, and a Spark holding maybe 25% MFU on a bandwidth-bound machine.

| Run length | FLOPs | Compute-optimal size | What the 3.94B brain gets |
|---|---|---|---|
| 3 months | 2.5e20 | 1.4B | 10B tokens — 2.6 per parameter |
| 6 months | 4.9e20 | 2.0B | 21B — 5.3 per parameter |
| 12 months | 9.9e20 | 2.9B | 42B — 10.6 per parameter |
| 24 months | 2.0e21 | 4.1B | 83B — 21 per parameter |

Chinchilla wants about **79B tokens** for a model this size, so by that measure
`--preset spark` is sized for a run of roughly **two years**. Started at full size, as
this one is, the first year is under-trained by that yardstick. Two things soften it.
Chinchilla counts tokens with one-hot targets, and distillation gives every token the
teacher's whole distribution, which is worth more per token; how much more is not
measured here. And a full-size brain is one that never has to be grown mid-life: a run
cannot change its width without starting over. These figures exclude the teacher's
forward passes.

**What should work, and work well.** Object perception and slot separation: 316M windows
of one home is an enormous amount of visual data for a 112×112 model, and this is the
part the architecture is strongest at. Recognising the people in that life, through the
identity head and the invariance objective — the faces recur tens of thousands of times.
Episodic recall, which you can read back in plain text. Word-to-object grounding for
concrete, frequently-named things. Confidence that predicts its own errors above chance.

**What the teacher changes.** The brain's own language is no longer learned from bytes
of Victorian fiction alone. Every text token now carries the teacher's whole
distribution rather than one correct answer, and in the teacher's vocabulary the same
256-token context holds about 190 words instead of 57. The cost is a teacher forward
pass per text token: about 16 GFLOP for a 9B teacher against about 24 to train a 4B
brain on that token, so text steps take roughly 1.7× as long. Expect its *own* voice to
be far beyond byte-level fragments — and still well below the teacher's. It is a
3.9B-parameter brain that spends most of its capacity seeing and hearing.

**What you will talk to.** A self whose perception, memory, state and choices are its
own, speaking through a borrowed voice. Fluency comes from the voice model, and new
knowledge from what it decides to consult. What comes from thirty years of the life is
what it saw, who it knows, what happened, how sure it is, and whether it thinks asking
is worth it. `/how` shows which is which, from measurements.

**What will not happen.** It will not be a person. It will not know the world beyond
that one life, its books, and what it has asked. None of this establishes experience.

## The gap that scale does not close — and what now narrows it

A child does not learn language from 175,000 hours of *watching*. They learn from being
spoken to, corrected, and attended to jointly. The training loop here is still passive
prediction: it learns to predict the next moment of a recording. The teacher speaking
from day one narrows that gap for language, and is the largest change since the first
version, but it is still being shown, not answered.

**Conversation is where it gets answered.** Its questions go to you, or to a model it
chooses to consult. What it is told is kept as told. `/sleep` consolidates that into its
weights, and undoes itself if it made it forget. Over months of conversation that is a
loop with correction in it — at conversational speed, not at training speed. Making
that loop run *inside* training, with a teacher answering the inquiry cortex's questions
as they arise, is the next step, and is not built.
