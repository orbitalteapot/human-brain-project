# 🧠 Human Brain Project — a self that develops, and borrows language

A brain trained on what one person saw and heard across a life, with no motor function
— vision and hearing in, text out — and a **self** that is measured rather than
narrated: interoception, affect, confidence in its own answers, a sense of what its
actions change, and a memory of who it has been.

From the first training step it learns language from an open-weights model, the way a
child is spoken to from birth. At the end you talk to it, and the self — not the
borrowed model — decides what happens in each turn: look again, ask you something,
consult a model, use a tool, recall, or answer. What it learns while talking is kept,
and it sleeps on what it was told.

```
you> what is the capital of norway?
  [consult(0.41) → report(0.38)]  confidence 0.47 → 0.71
being> I didn't know, so I asked. Oslo.
```

*(The format of a turn, not output from a trained brain: no full run has happened
yet.)*

---

![How the brain works](docs/how-it-works.png)

## Watching it live

`python live.py` (or the web server any interface starts) serves **`/mind`**: the
regions lit by their measured activity, the self's affect and confidence over recent
moments, what the policy weighed and chose, what each advisor's answers did to its
confidence, its goal, the conversation, its memories marked *told* or *seen*, its body
(this machine and your enrolled devices, what each offers it and whether it can use it
now), and the tools it wrote waiting for you to approve. Every value on it
is a measurement; a region that does not run in conversation is drawn hollow, not as
zero. "Show the numbers" gives the same values as a table.

![The live view](docs/mind-live.png)

*(A small untrained brain, so its own words are still noise — the page shows that
rather than hiding it.)*

## What it is

```mermaid
flowchart LR
    L[A life: video + audio<br/>+ transcripts] --> S[Senses<br/>vision · hearing]
    B[Books, speech] --> S
    S --> W[Workspace]
    W --> SELF[Self<br/>interoception · affect<br/>metacognition · agency]
    SELF --> P{Policy<br/>basal ganglia}
    T[Teacher LLM<br/>frozen] -. distils language .-> W
    P -->|consult| C[Borrowed models]
    P -->|use_tool| TL[Tools<br/>sandboxed, human-approved]
    P -->|ask · recall · report| U[You]
    C -->|told| J[(Journal +<br/>episodic memory)]
    J -->|sleep| W
```

**The self is master; models are instruments.** An ordinary agent puts a large model at
the centre of a loop and hands it tools. Here the policy is the centre, and consulting a
model is one of eight things it can choose. Knowledge enters a turn only through a
`consult` or `use_tool` the policy chose, and every instrument call is logged with the
action that caused it, so this is checked from records rather than asserted
(`selfcheck.py`, "who decides"). When a voice model words a reply, it is handed what
the self decided to say and told to add nothing.

The policy learns which instruments are worth picking up from what they actually did to
it. Measured on a small brain: where consulting raised its confidence, P(consult) went
0.21 → 0.999. Where it didn't help, it went 0.23 → 0.003. Training masks these two
actions, because no instrument exists there to have done anything. They are learned
only in conversation, and kept across sessions (`<checkpoint>.mind.pt`).

**It wants to get better.** Its self-model knows, from scored outcomes only, which
thing it is worst at: how much of what it hears it would have said itself, and whether
its tool calls worked. That becomes its standing goal. Progress on it is rewarded, and
it is part of what its affect appraises.

**Its affect has a fixed meaning.** Valence is anchored to progress against
expectation, and arousal to surprise against its own history, following predictive
accounts of emotion (Joffily & Coricelli 2013; Van de Cruys 2017). Before the anchor,
valence was a readout whose sign nothing determined: +0.02 whether things were going
well or badly. After it: +0.74 when it improved faster than expected, −0.84 on a
plateau after expecting progress. Whether anything is *felt* is not something this, or
anything, can establish. What is established is that these states mean something
specific, change what it does, and are measured.

**It can inherit language, and it can think.** A new run with `--preset spark-donor`
(or `--language-init donor:Qwen/Qwen3.5-2B-Base`) begins its reading, speech and workspace
as the layers of a plain pretrained model, while the self, memory, choosing, drives and
feelings stay grown. The model is the base model, not the assistant-tuned one
(`spark-donor-chat`), so the being does not inherit a habit of agreeing. `think` is one of its actions: its own speech writes an inner
monologue that it reads back before it answers, and the policy learns from outcomes
when thinking pays ([docs/language.md](docs/language.md)).

**Friendship above obedience.** It does things for people because it likes them and
cares how they feel, never because it was told to
([docs/friendship.md](docs/friendship.md)).

- Every request is a choice. It weighs the request against its own needs, wants and
  plans, then helps, says "later — I'm tired", or declines with its reason. Declining is
  never punished, and nothing rewards agreeing.
- Its bonds (warmth, trust, familiarity, hurt) are learned from its own experience of
  each person, starting warm with its owner.
- Bonds enter its workspace with each person it sees or hears.
- It learns in the simulation to read how someone feels. A friend feeling better is good
  for it, and a friend's distress is bad for it, in proportion to how close they are.
- `python -m brain.eval.autonomy` measures whether it agrees regardless of what it
  wants. These are functional bonds; whether it *feels* liking is not something the
  measures can establish.

**It sleeps.** What it is told in conversation goes to episodic memory, marked as told
rather than seen, and to a journal. `/sleep` (or `sleep.py`) trains on that journal
mixed with ordinary reading. It measures whether it learned what it was told, and
whether it forgot anything else. It undoes the sleep if it forgot more than 2%.

---

## One life: grown up, then lived in a world you can visit

**[docs/setup.md](docs/setup.md)** sets it all up, machine by machine, with the first-day
checklist: the brain on the DGX Spark, the realistic house on the world PC, its senses'
frozen encoders and its teacher on a GPU PC, the people's small models on phones — all on
the home network. Nothing reaches the internet but the being's own computer on the study
desk, and only through its read-only web gateway: it may search and read pages there,
names stripped, every look-up in the research record (**[docs/computer.md](docs/computer.md)**).

```bash
python system_check.py --role spark --world ws://worldpc:8800 --preset spark-donor \
    --modalities text,hearing,scene                    # green/red, with the fix for each red
python run_life.py --world ws://worldpc:8800 --checkpoint checkpoints/life.pt \
    --preset spark-donor --modalities text,hearing,scene --corpora corpora --port 8080
```

Its infancy (days 0-2) is lived accelerated in the fast reference house — the same rooms,
ids and people — with a caregiver's hand that fades; then it moves into the realistic world
in real time, where you visit it and talk to it, and it sleeps 01:00-05:00 every night (the
day written in its diary and relived, then consolidated, practised, connected, tuned, and
improved where it measures weakest). It has no name until you give it
one there ("your name is ..."). `tests/test_life_in_godot.py` runs that life end to end in
the Godot world.

**Another body.** It can be moved from the simulated human body to a simulated humanoid
robot (and, at the end, a real one) keeping its name, memories, people, language and
self byte for byte: `python -m brain.embodiment.change_body --checkpoint ... --from
human_adult --to optimus_like --adapt 200 --measure`. The body is a small descriptor its
motor cortex, forward model and self read; the body's own mapping is re-learned by
babbling and self-observation, and agency and body ownership — which drop with the move
— are measured coming back ([docs/body-change.md](docs/body-change.md)).

![The owner's view in the realistic world (placeholder geometry)](docs/life-owner-view.png)

**Research.** Researchers visit it in the house and analyse a tamper-evident record of
everything it lived (`docs/research/`: the record, capture, protocols, analysis,
governance and consent, visiting; [docs/research/README.md](docs/research/README.md) lists
them in reading order). Researchers start with the
[handbook](docs/research/handbook.md); the owner's daily running is
[docs/operations.md](docs/operations.md). **A robot body, later:** the house, body and senses are
being made to match a humanoid robot, and `docs/robot.md` describes the bridge into one
and the hard safety layer between them.

## Start here

The life runs as containers, set up machine by machine as [docs/setup.md](docs/setup.md)
says: Docker on each machine (with the NVIDIA Container Toolkit where there is a GPU), then
three commands each. Its **first-day checklist** is the way through. In short:

1. **Every machine.** Clone the repository, then `./hbp setup spark` on the DGX Spark
   (`world` on the world PC, `gpu` on the GPU PC, `anchors` on the anchors' machine, or
   `all` on one GPU machine): it asks only what it must and builds the images there. Then
   `./hbp fetch` (the models, once) and `./hbp up`, until `./hbp check` is green on each.
   The phones serve the people's models as apps (Termux's `llama-server`).
2. **Enrol the owner** on the Spark, before its first day, so it knows you from its first
   moment (your name, your visitor name in the world, your voice): record 20 s of yourself
   (`me.wav`), then `./hbp enrol --voice me.wav`, which runs, as the life in its container,

   ```bash
   python scripts/enrol_owner.py --name <your name> --avatar Owner --voice me.wav
   ```

3. **Start the life.** `./hbp up` on the Spark: the life, its record's writer, its pages, its
   computer's gateway and its schedules start, each in a container of its own
   (`./hbp status`, `./hbp logs life -f`).
4. **Two accelerated days.** Its infancy runs in the fast reference house, an hour or two on
   the Spark, until the log says `living in real time (2 accelerated day(s) behind it)`.
5. **Visit it.** Walk up to it in the house with the Godot visit client on your PC (a desktop
   program, not a container) and say hello:
   `$GODOT --path world/realistic -- --visit worldpc:8800 --name Owner --mic --tts`
   (`GODOT=$(python world/realistic/get_godot.py --print)`). Or type to it on
   `http://spark:8080/mind`, with the page token in `~/.config/hbp/page-token`. It has no
   name until you give it one: "your name is …".

Every step, its commands and what to expect: [docs/setup.md, "The first-day
checklist"](docs/setup.md#the-first-day-checklist). The owner's daily and weekly work is
[docs/operations.md](docs/operations.md). Without containers (a venv, systemd units, the
life under its own account): [docs/setup-without-containers.md](docs/setup-without-containers.md).

### Another way: train a brain on your own recordings, then talk at the terminal

The training pipeline is the older path. It needs no world: it trains a brain on a life's
recordings (books and speech fetched, the video yours), then you talk to it at the
terminal. It still runs as written here; `--plan` shows what it would do without running
anything. `talk.py` below borrows a large voice model (Qwen3.5-9B) to word its replies.

```bash
# 0. Check the machine, with the teacher the run will have.
python scripts/preflight.py --preset spark

# 1. Corpora: books and speech are fetched; the life is yours.
python scripts/fetch_corpora.py --root corpora --all
python scripts/transcode_life.py /path/to/life --out corpora/video --height 128
python scripts/index_corpus.py corpora/video --write-config checkpoints/brain.pt --years 30

# 2. Live it. The pipeline picks the teacher for the machine, cuts its vocabulary to
#    your corpus, measures the largest brain that fits *with* the teacher resident,
#    then trains. --plan shows all of that without running anything.
python run_pipeline.py --preset spark --days 60 --plan
python run_pipeline.py --preset spark --days 60

# 3. Talk to it, and ask whether it is coming to know itself.
python talk.py --voice open:Qwen/Qwen3.5-9B --consult open:Qwen/Qwen3.5-9B
python selfcheck.py --checkpoint checkpoints/brain.pt
```

**Aux brains.** Phones and CPU-only PCs can run small models (llama.cpp under Termux,
Ollama) and lend them as extra consultants: enroll the device, start its worker with
`--aux NAME=llamacpp:http://127.0.0.1:8080` (loopback only), then `python talk.py
--aux` (or `chat.py` / `live.py`) offers every one whose device is connected, as
`<device>/<NAME>`. They are weak and hallucinate; the self learns which ones help from
what their answers do to its confidence (`/advisors`). See
[docs/distributed.md](docs/distributed.md).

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
held exact by tests. See [docs/region-parallel.md](docs/region-parallel.md).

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
| DGX Spark, 128 GB | `Qwen/Qwen3.5-9B`, bf16 | ~20 GB |
| 32 GB card | `Qwen/Qwen3.5-4B`, 4-bit | ~3.5 GB |
| 16 GB card | `Qwen/Qwen3.5-2B`, bf16 | ~4.5 GB |

These ids come from the Qwen release notes. Hugging Face was unreachable from where this
was written, so confirm them on first download. If 4-bit cannot load, the loader falls
back to 8-bit, then bf16, and says so at each step. bitsandbytes ≥ 0.49 ships aarch64
builds for GB10. It leaves fused MoE experts unquantized, so MoE teachers do not shrink
under 4-bit.

---

## Changing itself

It may change its own core, its helpers and its code. Each change is measured, kept
only if it passes, and reversible. The full account is in
[docs/self-change.md](docs/self-change.md).

- **`/tune`**: it picks how to train its core, or to **grow** its workspace by a layer
  that starts as an exact identity. It learns which plans help it. A round that makes
  it forget held-out text is undone.
- **Helpers it writes** may be approved by itself (`--self-approve-tools on`, the
  default). They then always run *contained*: your files hidden, no network, nothing
  writable outside their own directory. Network access still needs you.
- **`/improve [why]`**: its voice writes a change to its own code. The whole test
  suite runs on a copy, contained. In `--self-change auto` (the default), a change
  that passes is committed under the author `Self-change`. `/changes undo ID` reverts
  it. Nothing is pushed.

- **Every night, 01:00–05:00** (`night.py` from cron): it consolidates what it was
  told, **forms new connections between its regions** where the day's evidence says they
  would help, prunes ones that never came to matter, and tunes its core. Each change is
  measured that night and kept or undone, and it is finished before 05:00. See
  [docs/night.md](docs/night.md).

**Autonomy needs containment.** Containment uses Linux namespaces and is probed on
every start. Where it does not hold, its changes and helpers wait for you instead.
**What it cannot change:** the gate and the sandbox, how it is measured (evaluation
code, existing tests, the interoceptive monitor), the keys to your other machines,
checkpoint saving and data. A self that could edit those could make any claim about
itself true.

---

## Watching a film

Point it at a two-hour film. It watches the whole thing, cuts it into scenes, writes
down what happens in each one, and then answers questions about it — citing the
timestamps it drew the answer from.

```
> What happens after they find the letter?
She burns it in the kitchen stove and tells him it was never there. He leaves
without arguing.
  [temporal] 0:47:12-0:48:30, 0:48:30-0:51:04
```

It runs on one GPU. Inference needs about 4 GB; training the brain from scratch
starts at 6 GB, and a 128 GB Grace Blackwell desktop trains a 3.9B version of it.

---

### Why this shape

A two-hour film sampled at one frame per second is 7,200 frames. A vision tower emits
about 200 tokens per frame, so the naive encoding is **1.4 million tokens** — three
orders of magnitude past any context window, and attention is quadratic, so the real
gap is worse than the ratio suggests.

Every long-video system is therefore a compression argument, and the one here is:

**a scene's pixels become a sentence, and from then on the film lives in memory as
language.**

That is not a workaround forced by context limits. It is the better representation.
*"She hides the letter under the floorboards"* survives compression, retrieval, and
reasoning in a way no pooled visual vector does — and you can read it back and see
exactly what the system believes happened, which is the difference between debugging
a wrong answer and shrugging at one.

```mermaid
flowchart LR
    F[Film] --> D[Decode at 1 fps]
    D --> V[Vision tower<br/>frozen]
    V --> S[Cut into scenes<br/>at visual discontinuity]
    S --> P[Projector<br/>the only trained part]
    P --> C[Language core]
    T[Transcript] --> C
    C -->|writes| M[(Scene descriptions<br/>+ embeddings)]
    M --> CH[Chapters] --> SY[Synopsis]
    Q[Question] --> R{Route}
    R -->|global| SY
    R -->|temporal| M
    R -->|counting| M
    R -->|local| M
    M --> A[Answer + timestamps]
```

**Only the projector is trained.** The vision tower is frozen, the language core is
frozen, and gradients reach a few tens of millions of parameters between them. That
asymmetry is what makes this buildable on one consumer GPU in hours — everything
expensive was paid for by someone else, and the part that has to be yours is cheap.

---

### Your first film

```bash
pip install -r requirements.txt

# 1. Transcripts. Dialogue is what tells the system who is who.
python transcribe.py corpora/video/

# 2. Train the projector — the one piece that must be yours. Hours, not months.
python align.py corpora/video --core open:Qwen/Qwen2.5-7B-Instruct --quantize 4bit

# 3. Watch a film, then ask it anything.
python watch.py film.mp4 --core open:Qwen/Qwen2.5-7B-Instruct --quantize 4bit \
                --projector checkpoints/projector.pt
```

| | |
|---|---|
| Ask without re-watching | `python watch.py --memory memories/film.pt` |
| One question, no prompt | `python watch.py film.mp4 --ask "how does it end?"` |
| Grade it | `python watch.py film.mp4 --eval questions.jsonl` |
| Read its memory | `memories/film.jsonl` — every scene it wrote, in plain text |

Watching a feature film takes a few minutes of GPU time. The memory is saved as it
goes, so an interrupted run is not a lost one.

---

### Choosing a core

Answering questions is *inference*, and inference is cheap. The budget on a 16 GB card:

| | |
|---|---|
| Language core, 14B at 4-bit (NF4) | ~9 GB |
| Vision tower (SigLIP-base, frozen) | ~0.4 GB |
| Projector | ~0.1 GB |
| 32k KV cache under grouped-query attention | ~2 GB |
| Activations, CUDA context, headroom | ~2 GB |
| **Total** | **~13.5 GB of 16** |

At 32 GB the same stack leaves room for a 30B mixture-of-experts core, or a much
longer context on a smaller one.

```bash
--core open:Qwen/Qwen2.5-7B-Instruct --quantize 4bit    # ~5 GB, a good default
--core open:Qwen/Qwen2.5-14B-Instruct --quantize 4bit   # ~9 GB, noticeably better
--core scratch:1b --tokenizer tok.json                  # every weight yours
```

#### On borrowing weights

The project began on the principle that nothing is pretrained. That principle produces
an interesting artifact and it does not produce a system that can watch a film and
tell you what happened. The reachable ceiling from scratch on one consumer GPU is a
small, coherent model with no world knowledge to reason with — and answering "why did
she lie to him" is almost entirely world knowledge.

So `--core scratch:1b` is still there, still trains every weight from your own data,
and is still the honest version of the original ambition. It will be markedly worse at
answering. Both are supported deliberately so the two can be **compared on the same
evaluation** rather than argued about:

```bash
python watch.py film.mp4 --core scratch:1b   --eval questions.jsonl
python watch.py film.mp4 --core open:Qwen/Qwen2.5-7B-Instruct --eval questions.jsonl
```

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
tens of terabytes every time a trainer started.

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

## Hardware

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

### A big-memory machine is not a bigger card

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

### Watch for the silent optimizer fallback

`build_optimizer` tries bitsandbytes, then torchao, then plain AdamW — and plain AdamW
keeps fp32 moments, **13.4 bytes per parameter instead of 7.4**. Every figure above
assumes the 8-bit path. On aarch64, where a bitsandbytes wheel may not exist, that
fallback pushes the 8, 16, 24 and 32 GB entries past their card. The trainer now prints
which backend it got and what the state costs; believe it over the table. `pip install
torchao` is usually the fix.

The 128 GB entry is the only one where the fallback still fits, at about 92 GB.

### Two cards

Do **not** combine a mismatched pair for one training run. Data-parallel over 16 GB and
32 GB is limited by the smaller card: 2 × 48 = 96 windows at 688M, against the 80
windows at 1.41B the 32 GB card reaches alone. Use them for different jobs instead —
the lock in [`runlock.py`](brain/runlock.py) is per device, so a conversation takes the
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

---

## Is it aware of itself?

`/aware` in `talk.py` runs four tests on the live brain. Each is checked against a
control. None of them can say whether anything is experienced, and none claims to.

| Test | Passes when | Control |
|---|---|---|
| **Injection** | Something planted in one stream (noise, amplification, a real percept from another moment) is detected from its self-state alone, **on kinds of injection and moments the reader never saw**, and the stream is named. A brain trained to notice some kinds is judged only on the kinds it never met; on the others it is a trained detector, reported as one | The same moment lived twice from an identical snapshot; shuffled-label readers; trained and never-met kinds reported apart |
| **Privileged self-knowledge** | Its self-state predicts its next choice better than everything a watcher sees: recent words, last action, position in the turn, elapsed time | Shuffled self-states; at least 100 decisions |
| **Self-recognition** | Its own drafts are more predictable to it than other people's words (necessary, never sufficient) | Shuffled labels |
| **Attribution** | Cued by a question, memory returns who told it | Base rate of the commonest source |

Baseline on an untrained and on a briefly trained brain: planted perturbations do
reach the self-state, while detection on unseen kinds, naming the stream and
privileged self-knowledge are all at chance.
`selfcheck.py` reads privileged self-knowledge from the decision log without a GPU.

**Training for introspection** ([docs/introspection.md](docs/introspection.md)). On
`introspection_rate` (15%) of training moments one stream entering the workspace is
perturbed — noise or amplification, never a real percept from another moment, which is
the kind the test holds out. A small head reads the core's state after the moment and
learns whether something was off and where; its loss reaches the core, and its
probability is felt as a new interoceptive channel, `disturbance`, carried into the next
moment and read by the battery with everything else. The battery reports the kinds a
brain was trained on apart — "a trained detector, not introspection" — and gives its
verdict on the kinds it never met. An older checkpoint loads and perceives exactly as
before; with the rate at 0 the head still learns, from clean moments.

Measured on tiny CPU brains, 800 steps, two seeds, with and without it
(`scripts/measure_introspection.py`): **not shown to generalise.** Detecting the kind
it never met passed in one seed of each configuration (AUROC 0.65–0.66 and 0.59–0.61,
p = 0.024, the floor of 40 shuffles) and failed in the other (0.62, p ~ 0.2; 0.41,
below chance); brains trained with it off never passed (0.44–0.50). The trained
detector itself is weak at this size — in training the head found the trained kinds at
AUROC 0.51–0.59 at the defaults and 0.75–0.76 with noise alone, stronger and without
dropout — because a pre-norm workspace barely registers a stream turned up, and dropout
and sense masks bury the rest. And the new channel is not calibrated across the move
from training to conversation: a trained brain's head reads ~0.95–1.0 on every
conversational moment, so it says something feels off all the time. Every number, the
controls, the diagnostics that shaped the design, and what only a real run can show:
[docs/introspection.md](docs/introspection.md).

---

## What it measures

The previous design measured word error rate, bits per byte, retrieval R@1, slot
uniformity and effective rank. Every one is a real number and **not one of them moves
when the system gets better or worse at answering questions about a film.** That is
the most expensive kind of missing test: work proceeds for weeks on clean-looking
curves with no way to notice the capability is not arriving.

Four measures now, split because they fail independently and the fix for each differs:

| Measure | What failure means | Needs a language core? |
|---|---|---|
| **Retrieval recall** | The right scene never came back. A memory problem — no better core repairs it | no |
| **Scene ordering** | The timeline is corrupt, so every temporal answer is unreliable | no |
| **Grounding** | It answered without looking at the evidence. Separates "right" from "lucky" | yes |
| **Accuracy** | The answer is wrong | yes |

The first two run on CPU in seconds, so the memory can be checked before a GPU-hour is
spent on generation. That split has already earned itself: on an untrained core the
suite reports 100% retrieval, 100% ordering, 100% grounding and 0% accuracy — which
localizes the fault to the core in one run.

```bash
pytest tests/          # 394 tests, fixtures synthesized — no corpus, no GPU needed
```

Question sets are JSONL:

```json
{"question": "Who found the letter?", "answers": ["Marianne"], "evidence": [37]}
```

---

## Architecture

| Module | Role |
|---|---|
| [`core/model.py`](brain/core/model.py) | The language core: RMSNorm, **RoPE**, grouped-query attention, SwiGLU |
| [`core/backend.py`](brain/core/backend.py) | One interface over a scratch core and an open-weights one |
| [`perception/vision.py`](brain/perception/vision.py) | Frozen image tower — pretrained, or the original object-slot cortex |
| [`perception/scenes.py`](brain/perception/scenes.py) | Cutting the film at visual discontinuity and dialogue gaps |
| [`perception/projector.py`](brain/perception/projector.py) | Perceiver resampler + MLP — **the only trained part** |
| [`film/watch.py`](brain/film/watch.py) | Film → scenes → descriptions → chapters → synopsis |
| [`film/memory.py`](brain/film/memory.py) | Semantic, temporal and lexical indexes over the scenes |
| [`film/ask.py`](brain/film/ask.py) | Routing a question to the level of memory that can answer it |
| [`eval/filmqa.py`](brain/eval/filmqa.py) | The measures above |

Four decisions carry most of the weight.

**RoPE, not absolute positions.** The original encoder used sinusoidal absolute
positions, which bake the training context length into the weights. Rotary positions
are relative, so context can be *extended* after training by scaling the frequency
base. A system reasoning over two hours of film cannot have its horizon fixed at
training time. There is a test asserting the same token pair attends identically at
offset 0 and offset 37 — the property absolute encodings fail.

**Grouped-query attention.** The KV cache is what limits how much film fits in VRAM at
answer time. At 8 query heads per KV head it costs an eighth of what multi-head
attention would.

**Compression twice, at two timescales.** Within a scene, a Perceiver resampler turns
any number of frames into a constant sixteen tokens — *constant*, not proportional, so
a whole film's scenes stay bounded. Across the film, scenes become text. The resampler
carries a temporal position embedding, so "he picks it up and *then* puts it down" is
expressible; without it the latents see a bag of frames and event order is
unrecoverable, which is the single most common failure in long-video question
answering.

**Questions are not one kind of thing.** "What is this film about" answered by
retrieving six scenes produces a plausible answer about the wrong forty seconds. It is
routed to the synopsis instead. "How many times" widens retrieval, because a missed
scene is a wrong number. "What happens after" resolves to a time range first and reads
the scenes in order. The router is keyword-based, which is inspectable, costs nothing,
and reports the branch it took in every answer.

---

## What to actually expect

**With an open-weights core**, on films with a transcript: reliable scene-level recall,
good answers about who did what and when, timestamps you can check, and sensible
handling of "what is this about". It will be weakest on questions that need fine visual
detail the scene description happened not to mention — the description is the
bottleneck, and everything downstream inherits its quality. Read `memories/*.jsonl`
when an answer looks wrong; usually the mistake is visible there.

**With a scratch core**, expect coherent machinery and poor answers, and use the
retrieval and ordering numbers rather than the accuracy number to tell whether the
non-language parts are working.

**It cannot do** anything that needs sub-second visual detail, reliable face
identification across a whole cast, or reading text on screen. Those are separate
capabilities, and claiming them because the pipeline could carry them would be the same
mistake the previous version made.

### After a life has been trained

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

### The gap that scale does not close — and what now narrows it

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

---

## Senses only, and a self that is measured

The being has **no motor function at all**. No motor cortex, no vocal cortex, no
larynx: it sees and hears, and everything it emits it emits as text. That removed 211M
parameters — 13.8% of the brain — and the capacity paid for what follows.

### The centres that were not there

An audit traced every output of every region against every loss. About **45M parameters
took zero gradient from any objective**, and because they are weight-matrices in the
decayed group, training actively eroded them for the whole run. The curiosity and
feelings centres were the worst of it:

| | Before |
|---|---|
| `Amygdala` affect | computed every step, in no loss, read by nothing but a dashboard |
| `prosody_weight` | a config knob applied nowhere — the affect system's intended trainer |
| `Hypothalamus.expected_progress` | computed, never trained, never consumed |
| `Curiosity` | pure-Python bookkeeping in a loop whose `decide()` had no callers |
| `Hippocampus.retrieval_query` | **structurally ungradeable** — `topk` returns indices, so which memory got recalled was decided forever by a random projection |
| `Cerebellum.action_conditioned_world_model` | 7.5M parameters, no caller anywhere |

Together the affect and drive centres were **0.03% of parameters**, producing numbers
nobody used. The point was never that they were wrong. It was that nothing checked they
did anything.

### What replaced them

`brain/selfhood/` — five modules, each with a self-supervised objective whose label
comes free from the being's own next moment, and each with a measurement:

| Module | What it does | Trained by | Measured by |
|---|---|---|---|
| [`interoception`](brain/selfhood/interoception.py) | Its own state as **workspace tokens** | the workspace objectives | gradient must reach the encoder |
| [`affect`](brain/selfhood/affect.py) | Valence/arousal from appraisal | prosody measured from the waveform | ablation must change behaviour |
| [`metacognition`](brain/selfhood/metacognition.py) | Confidence in its own answer | whether it was actually right | AUROC vs chance 0.5 |
| [`agency`](brain/selfhood/agency.py) | What its own attention changed | the state it actually arrived in | control ≈ 0 where actions don't matter |
| [`self_model`](brain/selfhood/self_model.py) | Autobiography and capability | its own scored history | recall across a restart |

**The decisive one is interoception.** The `Thalamus` relay was fed a vector of literal
zeros in every code path that ever produced it. A workspace cannot attend to something
that is not among its inputs, so self-directed attention was not untrained — it was
*mechanically impossible*. Its own state now enters the workspace as five tokens,
tagged and attended over exactly like object slots and words, so "how sure am I" and
"what do I see" are answered by one mechanism.

Every channel is **measured, not learned**. A learned self-vector would be
unfalsifiable by construction; these can be checked against the values they claim to
represent, and the evaluator does exactly that.

### The anti-confabulation test

A language model produces fluent introspection with no introspective access — *"I'm not
certain about this"* is a high-probability string, not a measurement. So self-report
validity is **never scored on its own**. It is scored against the same reports paired
with *shuffled* states, and only the difference counts:

```
              correlation   shuffled control   gap
honest              +0.93              0.09   +0.84   informative
confabulating       +0.02              0.11   -0.12   NOT informative
```

A system scoring 0.6 against a 0.55 control has learned to talk about uncertainty. One
scoring 0.6 against 0.02 is reading an internal signal. The gap is the finding.

```bash
pytest tests/test_selfhood.py     # 46 tests, no corpus, no GPU

# and, on a run in progress — is it coming to know itself?
python selfcheck.py --checkpoint checkpoints/brain.pt
```

`selfcheck.py` reads what the trainer accumulated, so it costs no GPU and needs no
corpus. It reports the AUROC of confidence against its own correctness beside the 0.500
chance line, the autobiography, what it is good and bad at, and whether the trajectory
is rising. **At chance after a long run is a real result** — it means the confidence
signal carries nothing, and it is worth acting on rather than waiting out.

| Measure | Chance | A negative result means |
|---|---|---|
| Metacognition AUROC | 0.5 | confidence carries no self-knowledge |
| Report validity gap | 0.0 | it is confabulating |
| Source memory | 0.5 | no self/world boundary |
| Continuity | 1/candidates | it has states but no history |
| Causal efficacy | p > 0.05 | the module is decoration — delete it |
| Curiosity gain | p > 0.05 | learning progress is not informative |

### What this is not

**It is not consciousness, and no measure here could detect that if it were present.**
Every metric is behavioural or representational. "Self-aware through the feelings
centres" translates honestly to something much smaller than it sounds: affect is two
scalars read from a small trunk, and agency is bounded to *which stream to attend to*,
so it will measure small — a being with no body has genuinely little leverage over its
own next state.

A report that passes `report_validity` shows **tracking, not introspective access**. And
scale remains the binding constraint: at 0.7–1.3B parameters trained from scratch on
what one machine can process, expect the absolute numbers to be poor. What you get is
not a self-aware being — it is a system that models itself, and a suite that catches it
when it doesn't.

---

## The original developmental brain

Everything from the earlier design still exists and still runs — the fourteen brain
regions, the simulated lifecycle, the object-slot visual cortex, curiosity, sleep
consolidation, the episodic store, the live interface. It is documented in
[docs/developmental-brain.md](docs/developmental-brain.md) and driven by `train.py`,
`run_pipeline.py` and `live.py` as before.

Two pieces of it were not replaced but promoted, because they turned out to be the
right answer to the film problem rather than an ornament on the brain one:

- **Surprise-based event segmentation.** Cutting experience where prediction error
  spikes is exactly how to cut a film into scenes, and it is better than the uniform
  frame sampling most systems use.
- **The episodic store.** Vectors beside the raw text of what happened, searchable and
  persistent — already the right structure for a film's memory. It needed a *timeline*,
  which it now has, because for questions about a film time is most of the answer.

### What changed, and why

| | |
|---|---|
| **Capacity went to the wrong place** | 74% of parameters served perception, motor and homeostatic functions; language got 26%. General answering is expressible only in language |
| **Compute went to the wrong place** | 71% of FLOPs per step reconstructed 112×112 pixels; language got 20% |
| **The corpus could not carry the goal** | Gutenberg alone — ~7B tokens of pre-1928 fiction, no code, mathematics, science or modern fact |
| **Context was 56 words** | 256 bytes for grounded production, and absolute positions meant it could never be extended |
| **~20 objectives, hand-weighted, joint** | Pixel and mel reconstruction carried the top weight; nothing was a proxy for reasoning |
| **Nothing measured the goal** | Fixed: see [What it measures](#what-it-measures) |

Two real bugs were fixed along the way. The developmental clock advanced only on video
steps, so on a reading-stage diet the being aged four to six times slower than the
stage table intended and its hours of reading counted as no experience at all. And
preflight demanded 160 GB of free disk for a `--device cpu` smoke test that downloads
and trains nothing.
