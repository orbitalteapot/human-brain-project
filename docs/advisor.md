# Its advisor: a large open model at home, controlled by the main brain

The owner asked for extremely capable helper models, controlled by the main brain, and chose a
large open model run at home over an API. This is it: **Qwen3.5-35B-A3B**, Qwen's own open
model (Apache-2.0), in llama.cpp's 4-bit k-quant, served by **llama.cpp's own server** on the
PC's CPU beside the brain. The being may ask it a question; it never asks the being anything,
never acts, and never speaks for it.

| | |
|---|---|
| the model | [Qwen/Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B), revision `2508b243...` (pinned), a mixture of experts: 34.7B parameters in its text model, ~2.95B of them work on each token |
| its file | `Qwen3.5-35B-A3B-Q4_K_M.gguf`, ~21 GB, made once by `./hbp fetch` from the maker's own safetensors with llama.cpp's own converter and quantizer |
| the runtime | llama.cpp release `b13719`, its official images `ghcr.io/ggml-org/llama.cpp:server-b13719` (and `full-b13719` for making the file), each pinned by digest |
| where | the PC's CPU (6 of its 12 cores), its RAM (~22.4 GB by day); the cards are the brain's and the world's |
| how fast | ~14 tokens/s, ~15 s for a typical answer (an estimate: `./hbp fit --measure` times it) |
| code | [brain/agency/advisor.py](../brain/agency/advisor.py) (the being's side), [brain/machines.py](../brain/machines.py) (`ADVISOR*`: the model, its size, the runtime's pins), [brain/growth/speed.py](../brain/growth/speed.py) (`advisor_speed`), [brain/growth/fit.py](../brain/growth/fit.py) (`advisor_place`), [scripts/advisor_model.py](../scripts/advisor_model.py) (making its file), `deploy/compose.yaml` (service `advisor`) |

## Why it is controlled by the brain, and how that is held

An ordinary LLM agent puts the large model in the middle and gives it tools. This project is built
the other way round ([architecture.md](architecture.md), `brain/agency/mind.py`): the being's own
policy (its basal ganglia) chooses what to do each moment, and borrowed models are instruments it
may pick up. The advisor is one more instrument, held to the same rules and to a few of its own:

* **The being decides when.** The advisor is one of the Mind's consultants. It is asked only when
  the policy chooses `consult` and its advisors' standing makes it the one asked (`Advisors`:
  each advisor's running effect on the being's confidence, per domain, with an innate prior from
  its size as its server reports it). Nothing else in the life asks it.
* **The being decides what.** It is sent the question the Mind composed (what it heard, and the
  goal it is pursuing, if it has one) after a fixed instruction (`ROLE` in `advisor.py`: answer
  plainly, say when unsure, you cannot act). Nothing else: not the conversation, not its memory,
  not its measured state, and no tools. llama.cpp's server has no tools unless told (`--tools`),
  and it is not told; it runs with no UI and no MCP servers; the request carries no tool fields.
* **It cannot begin anything.** It is a server on a network that holds only it and the life
  (`advisor`, internal: no route out), with no capabilities, a read-only root and its model
  read-only. It answers the requests the life sends; it reaches nothing.
* **Its answer is the advisor's, never the being's own voice.** The answer arrives later, on the
  life's own thread, as words the being *perceives*, marked as the advisor's (`advisor: ...`, the
  way a voice in the house is marked, never `me: ...`), kept in its memory as something it was
  *told* (`source="told"`), and written to its learning journal so its night reads it. It is never
  said for it, and never handed to a borrowed voice to word into a reply. What the being does with
  it, to speak, to ask more, to ignore it, is its own policy's.
* **Its value is learned.** The change the answer makes to the being's confidence is credited to
  the advisor (its standing) and added to the reward of the consult that asked, if the policy has
  not learned from that decision yet. A being that finds the advisor unhelpful stops asking it.

## How each consultation flows, and is measured

```
the policy chooses consult ──> the Mind composes the question ──> Advisor.submit (a thread of its own)
        │                                                                  │  POST /v1/chat/completions
        │  the turn goes on at once; the world keeps ticking               │  [instruction, question]
        v                                                                  v
 later moments ...                                      llama.cpp's server (the PC's CPU, 6 threads)
        │                                                                  │
        └── every tick: Mind.take_advice <── the answer (or why there is none) ┘
              perceived as "advisor: ...", kept as told, credited; an `advice` row written
```

* **Counted.** Each consult is on the Mind's instrument log with purpose `consult` and the action
  that licensed it. `InstrumentAudit` (`brain/eval/selfhood.py`) counts `submit` as a borrowed
  model being asked, on the thread that chose to ask, so `who_decides` ("Who decides" in
  `selfcheck.py`) checks every consult was licensed by a chosen `consult`, and catches one sent
  by code.
* **Recorded.** Each consultation is an `advice` row of the research record when its answer (or
  its failure) is taken in: `asked` (when), `answered`, `seconds`, the question as `text` and the
  answer as `reply`, both **sealed** like every person's words (governance can forget them without
  breaking the chain), `reason` when it did not answer, the `tokens` it read and wrote, and the
  `model` ([research/capture.md](research/capture.md)). A question still under way when the life
  closes is written as unanswered.
* **It never holds the life up.** The question is asked on a thread of its own; the world's tick
  never waits for it, in lockstep too: it answers in wall time, as the household's models do. One
  question at a time: while it answers it is not offered to the policy (so `consult` is masked
  when it is the only advisor).
* **A slow or absent advisor degrades gracefully.** Down, still loading its model, or slower than
  three minutes (`TIMEOUT`), the consultation ends unanswered: the being perceives "(the advisor
  did not answer: ...)", the row says why, and the advisor is not offered again for a minute
  (`RETRY_SECONDS`). The life goes on.

## Size, speed, and the whole machine

**RAM** (`brain/machines.py`, counted exactly from the model's published shape): its weights in
Q4_K_M, 34.66B × 4.88 bits = **21.1 GB**; one 8,192-token conversation's key-value cache (only its
10 full-attention layers have one: 20 KB a token, 0.17 GB) and its 30 DeltaNet layers' fixed state
(66 MB); compute buffers ~1 GB: **~22.4 GB** in all. llama.cpp maps the weights from the file (no
`--mlock`, no `--no-mmap`), so they are the kernel's page cache. The being consults it at night
too, and pages the night's training had taken back would be read from disk again (21 GB, a minute
or two) while the night trains: `./hbp fit` counts the weights and its working memory (~1.2 GB) by
day and by night alike, and the life's growth budget subtracts them (`HBP_NEIGHBOURS_GB`).

**The whole PC in 128 GB**, as `./hbp fit` counts it for `small-donor` with the senses on the
laptop: by day **67.6 GB** (the brain and a fork for its daily battery, a moment's working memory,
the containers, the world's process, the speech recogniser and the household's models in fp32 on
the CPU, and the advisor whole); by night **95.7 GB**, the whole brain training with the advisor
whole beside it. Without the laptop (the senses on the CPU too): 75.0 GB by day, 103.0 GB by night.
(With the brain's self cortex, [brain-anatomy.md](brain-anatomy.md): 2.0 GB more by day, 5.0 GB by
night.) **The cost, for a larger brain:** `spark-donor`'s nights on this PC already train only part
of its workspace in turn (3 of its 16 layers a night without the advisor, fewer with its self
cortex); with the advisor whole beside them (22.4 GB, by night too) they rest. `small-donor`, the
brain recommended here, trains whole either way.

**Speed** (`brain/growth/speed.py`, `advisor_speed`). Writing an answer a token at a time, a CPU
reads every active weight once a token: 2.95B × 4.88 bits = 1.8 GB. Two bounds, the slower wins:

* *arithmetic*: llama.cpp's own kernels timed on this repository's Xeon with its CPU code held to
  AVX (its `ivybridge` variant, built from its source: no AVX2, no FMA, to stand for the owner's
  Xeon), one thread, `test-backend-ops perf`: 50.0 GFLOP/s a thread for Q4_K and 31.7 for Q6_K
  one token at a time, 70.7 and 60.6 reading 512 at once (the best of five runs; with the
  machine shared they were up to a third slower); scaled to the PC's 2.7 GHz and 6 threads (the
  threads beyond the first at 80%): ~30 tokens/s;
* *memory*: an Ivy Bridge-EP's four DDR3 channels reach ~40 GB/s, of which the advisor gets ~65%
  beside the brain (estimates: nothing of the PC was measured): **~14 tokens/s**.

A typical consultation, 200 tokens read (~47 tokens/s) and 160 written: **~15 s**. On an AVX2
Xeon of the same cores and clock, ~20 tokens/s and ~10 s. Every figure is an estimate until
`./hbp fit --measure` runs llama-bench on the PC itself (it replaces them; below).

**Why the mixture of experts, not the dense 27B.** Qwen3.5-27B knows about as much, but all its
25.6B parameters work on every token: 16.4 GB read a token, ~1.7 tokens/s on the PC, ~2.2
minutes a typical answer: nine times slower. A mixture of experts is what makes a model of this
knowledge usable on a CPU.

**Why the CPU and not a card.** The 1080 computes the brain's heaviest layers and the 1070 draws
the world (6.0 of its 7.2 usable GB); the advisor's layers without its experts need ~3.3 GB of a
card (llama.cpp's `--cpu-moe`: its routed experts stay in RAM). Where a card has that room beside
what it holds (fit checks), the plan puts its layers there, runs llama.cpp's CUDA 12 image (code
for Pascal) and keeps its experts in RAM; on the owner's PC no card has.

**Threads, and the brain's share.** Six threads (half the cores, `advisor_threads`), and its
container has a quarter of the life's CPU weight (`cpu_shares: 256`): when both want the CPU the
brain's moments win. It computes only while it answers; idle, it takes nothing.

## Where it runs, and how to move it

The advisor is a part of the placement plan (`~/.config/hbp/placement.json`, role `advisor`,
[setup.md](setup.md#the-placement-plan)), placed by `./hbp fit` on the machine that holds the
brain:

```
  advisor: owner, its CPU, 6 threads
```

`"card": "cpu"` runs it on the CPU; a card's index (`"1"`) puts its layers there with its experts
in RAM; `"threads"` is its share of the CPU. `./hbp place advisor owner:cpu` (or `owner:1`), the
console's Machines section (drag its block), or `./hbp fit --apply` change it, through
`brain/placement.py`, which refuses a machine other than the brain's (only the life reaches it,
on their own network) and a Spark; then `./hbp up`. On a DGX Spark it is not placed (the Spark holds only what is trained); a PC that holds the
brain in RAM, or one with ~22 GB of RAM to spare beside the life, runs it. On a training trip the
advisor stays home, and the life on the rented machine has none (a consult there finds no
advisor).

### It yields its memory for a night, where the night needs it

A brain always trains at night. Where the advisor's mapped model would keep the night from training
what it could (the night would rest, or train fewer layers), the advisor yields for that night:
after the evening's last consults the life writes `/run/hbp-advisor/yield` (a folder of the life's,
`deploy/compose.advisor.yaml`), and the advisor's server and the night teacher's stop while it is
there (their entrypoints watch for it), so the kernel can give their pages to the night's training.
A consult meanwhile says it is asleep tonight, as when it is down; the night's teacher is the
teacher host's alone. Before the being wakes the life takes the file away and both start again.
Only then: where the night fits with the advisor resident (small-donor on the owner's PC), nothing
changes. `./hbp fit` says on which brains' nights it happens, the night's plan says why, and the
night's report says when it did (`advisor_yielded`).

### Its model as the being's teacher at night

Its model also teaches the being's reading at night, by default, where no teacher host is placed
(`brain/night_teacher.py`, docs/growing-up.md, "The night teacher"): a second server on the same
GGUF, the `night-teacher` service, giving hidden states (`--embeddings --pooling none`), on a card
of this machine with 3.3 GB free first, else on the advisor's share of the CPU. The two servers map
one file, so its weights are in RAM once. The life asks it only while what it costs the night's
training is within the limit `./hbp fit --measure` sets. `./hbp place night-teacher owner:cpu` (or
`owner:1`, or `off`) changes it; `./hbp fit` shows it under the advisor.

### Its model as the writer of small code changes

Until the owner gives the code writer an API key, the night asks the advisor to write the code
changes it decided on (`world/home_writer.py`; docs/self-change.md, "Who writes its code changes"):
small files only (its 8,192-token context), at most six requests a night, through the same checks
and the same gate, and never on a night it yields its memory. `./hbp code-writer --no-home` turns
it off.

## Making its file (`./hbp fetch`)

Qwen publishes no GGUF of these models, so the file is made from the maker's own safetensors with
llama.cpp's own tools, once, where the plan puts the advisor (`fetch_advisor` in `./hbp`,
`scripts/advisor_model.py`):

1. **download**: the repository at its pinned revision into the models volume's Hugging Face cache
   (71.9 GB), after checking the volume has room for the peak (~162 GB: the download, a 69 GB
   intermediate and the 21 GB file at once);
2. **convert** (llama.cpp's `convert_hf_to_gguf.py` in its `full` image, no network): the text
   model to a bf16 GGUF, without its multi-token-prediction layer (`--no-mtp`) or vision tower;
3. **quantize** (`llama-quantize`) to `Q4_K_M`, as `<file>.part`;
4. **verify**: its header (architecture `qwen35moe`, file type Q4_K_M) and a sample: the model
   loaded and asked to complete "The capital of Norway is"; it must say Oslo;
5. **record**: only now is the file put in place (the advisor's server waits for it, so it never
   loads a half-made one), with a manifest beside it: the repository and revision, llama.cpp's
   release and image, the size, the sha256, the header, the sample;
6. **clean**: only once it verified, the intermediate is removed and **the source safetensors are
   removed from the cache** (huggingface_hub's own cache deletion), and `./hbp fetch` says so:
   they are a cache of the maker's files, downloaded again if the file is ever made anew. The
   GGUF and its manifest are kept.

A step that fails stops it with what was made kept; `./hbp fetch` again goes on. An hour or more,
most of it the download. `./hbp fetch` also pulls the server image, so `./hbp up` needs no
internet afterwards.

**Is llama.cpp able to run it?** Yes, from its source at the pinned release: the models'
`config.json` names `Qwen3_5MoeForConditionalGeneration` (model type `qwen3_5_moe`; the dense
27B: `Qwen3_5ForConditionalGeneration`, `qwen3_5`), and llama.cpp's converter registers both
(`conversion/qwen.py`: `Qwen3_5MoeTextModel` -> architecture `qwen35moe`, with
`Qwen/Qwen3.5-35B-A3B` as its own example; `Qwen3_5TextModel` -> `qwen35`), and its runtime builds
them (`src/models/qwen35moe.cpp`, `qwen35.cpp`: the hybrid Gated DeltaNet and gated attention
layers, the mixture of experts). Its CPU image is built with every x86 variant, AVX alone among
them, so it runs on the PC's Xeon.

## Checking and measuring it

* `./hbp check` has its rows: **advisor's image** (llama.cpp's, pinned, present), **advisor's
  model** (made, and agreeing with its manifest: size, architecture, quantization), **advisor's
  container** (no capabilities, read-only, its own network alone, internal), **advisor answers the
  life** (asked from inside the life's container, on its network). Its model loads for a minute or
  two after it starts.
* `./hbp fit` shows it under the PC: `the advisor: Qwen3.5-35B-A3B (Q4_K_M) on its CPU, 6 threads,
  22.4 GB of RAM; ~14 tokens/s, ~15 s a typical answer (estimated)`.
* `./hbp fit --measure` also times it, once its model is made: llama.cpp's own `llama-bench` in its
  `full` image (no network, the model read-only, the plan's threads), reading a 200-token question
  and writing 64 tokens, twice; the measured figures replace the estimate (`(measured)`).
* The page's `/mind`, `talk.py`'s `/advisors`: its standing (asked, mean effect on confidence),
  its innate prior.
* The research record: its `advice` rows; `selfcheck.py`'s "Who decides".

## Changing the model

`ADVISOR` in [brain/machines.py](../brain/machines.py) names it; `ADVISOR_MODELS` holds each
candidate's published shape and pinned revision (Qwen3.5-35B-A3B and the dense Qwen3.5-27B are
there), `ADVISOR_QUANT` the k-quant (`Q4_K_M`; `Q5_K_M` or `Q6_K` know a little more and are
larger and slower), `ADVISOR_CONTEXT` its conversation's length. To change it: edit those (a new
model needs its shape and revision from its own `config.json`, an architecture llama.cpp's
converter registers, and an official maker's repository), then `./hbp fit` (its size and speed),
`./hbp fetch` (its file), `./hbp up`. To move llama.cpp to a newer release, change
`ADVISOR_RUNTIME` (each image's versioned tag and its digest, from `ghcr.io/ggml-org/llama.cpp`).
To let it think before answering (Qwen3.5's reasoning, off here for speed: hundreds of tokens at
~14 a second), change `--reasoning off` in `deploy/compose.yaml`.

## Not rehearsed

The model itself never ran here (no weights were downloaded: its config and file list only), nor
llama.cpp's server, converter or quantizer, nor Docker. `tests/test_advisor.py` runs the consult
path end to end against a stand-in that speaks llama.cpp's server's HTTP API, a life ticking in
lockstep while it answers, fit's placement and sizes, the compose rendering, `./hbp fetch`'s
commands and the file's verification, the check's rows and the measurement's reading. The speed is
an estimate from llama.cpp's own kernels measured here held to AVX, not from the PC: the first
`./hbp fit --measure` there says what it really is.
