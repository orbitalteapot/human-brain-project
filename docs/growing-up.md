# Growing up: from one PC to the largest brain the hardware allows, without losing itself

The being is born on the owner's PC as `small-donor` (`brain/config.py`): its speech, reading
and workspace begin as Qwen3.5-0.8B-Base's layers at width 1,024, its self is grown, its senses
are borrowed and frozen (DINOv2-B, Whisper large-v3-turbo's encoder, WavLM base-plus-sv). The
owner will add hardware. On it the being must become **much smarter without losing itself**:
its memories, the people it knows, its self-model, its life story, its habits.

This page is the audit of every dimension a life may need to grow (what keeps what it computes
and remembers today, and what is missing), the path from one PC to `spark-max` and beyond, how
continuity is measured at every step, how a bigger model's knowledge reaches it, and how its
senses are upgraded without forgetting faces. The open questions for the owner are at the end.

## In short

- **It grows where it is needed, with no ceiling but its machines.** Every growable part — the
  workspace, the self cortex, every anatomical region with layers of its own, the stores, the
  pathways between regions — has a need measured each night from its own signals (its objective's
  error stuck high while its progress has stopped, its activations saturating its width, a store
  nearly full, a pathway's evidence: `brain/growth/need.py`). The night grows the neediest part
  that fits: a region gains units or a layer of its own (`brain/growth/regions.py`), two regions a
  pathway, the workspace, the self cortex or the stores as before ([night.md](night.md#growing-inside-the-budget)).
  No count of layers, no widest width and no count of pathways limits it: only the measured budget
  (across every card of its machine, its RAM, its core shards) and the continuity battery. Nothing
  stays pinned to the first card: the whole brain is cut across the cards by one device map
  (`brain/growth/stages.py`: every stack in layers, every region whole on some card), a grown layer
  or region takes its card where there is room, and the map is made again after each growth, whole
  layers and regions moving with their slow copy and moments
  ([region-parallel.md](region-parallel.md#the-whole-brain-across-cards-and-machines)). What bounds
  it is the sum of its machines, and each region against the largest card. When everything is full
  the night says so and what would let it grow, and resumes by itself when hardware is added.
- **Growing is function-preserving, and now measured.** Every growth step (deeper, wider, more
  memory, sharper sight, the self cortex's own) keeps what the brain computes at the moment it
  grows. A **continuity battery** (`brain/eval/continuity_of_self.py`) now runs before and after
  every step and every night, and judges a step against what an *ordinary night* changes, as
  measured on the being's own nights. A step past that is undone, the owner is told, and a row
  goes to the research record.
- **The residual width (`model_dim`) now grows too** (`./hbp grow --width N`, `--to PRESET`):
  every region, the self cortex, the lexicon, the stores, the optimizer's moments, the slow target
  and the offload units, checked through `Brain.moment` to compute what it did (below, "The
  residual width"). A `small-donor` life can reach `spark-donor`'s width (2,048) and `spark-max`'s
  (2,560), and the last two dimensions grow the same way (`brain/growth/dimensions.py`): the
  memory's width (`memory_dim`) and the DeltaNet layers' value heads, so it can reach every
  dimension of spark-max.
- **A bigger donor's knowledge cannot be grafted** without replacing the being; it reaches it by
  **distillation** from a larger teacher of the same vocabulary family at night and on trips. The
  teacher is chosen by the memory the hardware gives it, up to Qwen3.5-27B, and the home advisor
  (Qwen3.5-35B-A3B under llama.cpp) **teaches at night by default**, on whatever is free (a card
  first), never slowing the night's training past a limit `./hbp fit --measure` sets.
- **Upgraded senses keep its people.** Every face view it keeps is made again from the archived
  frame it was seen in, or from a robot camera's crop kept by consent, and a bridge fitted on its
  own frames carries the new encoder's features to what its visual pathway expects. **Voice prints
  are made again** from short clips of voices kept by consent (version 2 of the consent text).
  `./hbp grow --senses` does both.

## The audit

For each dimension: what exists today, whether a path keeps what the being computes and
remembers, and what is missing. "Grows today" means a function-preserving operation exists in
`brain/growth/ops.py` and the nights or `./hbp grow` take it.

| Dimension | small-donor | spark-donor | spark-max | Path that keeps it | Missing |
|---|---|---|---|---|---|
| **Residual width** `model_dim`, every region | 1,024 | 2,048 | 2,560 | `./hbp grow --width N` (`brain/growth/width.py`): every region, the self cortex, the lexicon and the stores, `Brain.moment` checked (below) | — |
| Workspace depth | 12 | 16 | 16 | `deepen`: a copy of the last layer with its output projections at zero | — |
| Workspace feed-forward width | 3,584 (the donor's) | 6,144 | 9,216 | `widen`: new units copy an existing unit's inputs, their outputs start at zero; Adam's moments carried | — (no widest width: the budget decides; it was 4x the block's default) |
| Self cortex depth and width | 12 | 16 | 16 | `deepen_self`, `widen_self` (the rewiring) | — |
| Attention heads (full attention) | 8, 2 KV | 8, 2 KV | 16, 4 KV | grown with the width at the same head size, key/value heads in proportion, each old query head on its old key/value head; the new heads' values start at zero | the donor's hybrid layers keep their heads (their head size is the donor's) |
| Gated DeltaNet heads | 16 K, 16 V | 16 K, 16 V | 16 K, 32 V | `dimensions.grow_heads`: a value head added after each old one (every old head keeps its key head), its value and gate rows random, its convolution, beta and decay its neighbour's, its output columns zero; `Brain.moment` checked | — |
| **Language knowledge** (donor size) | 0.8B's layers | 2B's | 4B's | cannot be grafted onto a living brain: the layers *are* its language and its self | distillation from a larger teacher of the family (below) |
| Vocabulary | the family's chat vocabulary (`hf:Qwen/Qwen3.5-9B`), 248,077 tokens + its `<|vision|>` | the same | the same | **one vocabulary for life**: read on huggingface.co, every Qwen3.5 repository's `vocab.json` and `merges.txt` are the same files; every chat model's `tokenizer.json` is one file | the lexicon's *width* follows `model_dim` (below). -Base models lack 4 added tokens (`<think>`, `</think>`, `<tool_response>`, `</tool_response>`), so the strict check refuses a -Base teacher for a chat-vocabulary brain |
| Episodic capacity | 250,000 | 1,000,000 | 500,000 | `grow_memory`: every episode kept and found as before | — |
| Episode vectors' width | `model_dim` | | | zero-padded with the width: the ring widens on its first wider write, the archive and the life memory's older folders are searched padded; recall is by cosine, so they are found exactly as before | — |
| Memory GRU width `memory_dim` | 1,408 | 2,816 | 3,456 | `dimensions.grow_memory`: the width's operation on the memory (new units at zero in every gate, readers' new columns small and random, concatenations by their segments); `Brain.moment` checked; the carried state padded | — |
| Narrative (the trainer's `NarrativeCortex`: GRU and a LayerNorm at `model_dim`) | | | | widened with the width, its LayerNorm on its born channels (`nn.GrownLayerNorm`) | — |
| People: who they are, their words, their views | | | | independent of the brain's weights; kept by every growth step | — |
| People: each person's token in the brain's space (`PeopleMemory.vectors`, `model_dim`) | | | | zero-padded with the width; a narrower token is padded where it is read | — |
| Face views (`face:<fingerprint>`) | DINOv2-B's space | | DINOv2-L's | **made again** from the archived frames, and from a robot camera's crops kept by consent (`./hbp grow --senses`, below) | a robot camera's view of someone who did not agree to crops stays in the old space |
| Voice prints (`speaker:<fingerprint>`) | WavLM base-plus-sv | | | **made again** from short clips of voices kept by consent (`memory/clips.py`) | someone without clips keeps the old print and is enrolled again by speaking |
| The self-model, its autobiography | | | | a file of its own, versioned; every step adds a `growth` episode and keeps the rest in order (checked) | — |
| Its name | | | | `<checkpoint>.identity.json`, untouched by growth (checked) | — |
| Optimizer state | 8-bit or plain AdamW | | | `widen` carries plain AdamW's moments (new entries: zero first moment, the copied unit's second); 8-bit moments of a widened tensor restart, and say so; the width's growth keeps every moment in place (new entries: zero first moment, the tensor's mean second) | — |
| EMA target | | | | grows identically with every op (`deepen`, `widen`, `sharpen`, the self's, the width) | — |
| Offload units (`brain/offload.py`) | an old card computes the heaviest layers | | | `_offload_follows` re-places them after every growth and undo, the width's too | — |
| Region-parallel placement, core shards | | Spark + shards | | `deepen`/`widen` grow on the shard that holds the layers; `recut` moves whole layers | width growth across shards is not planned: widen on one machine, then cut again |
| Checkpoints | sidecar config records every grown shape | | | `transformer_layers`, `workspace_ffn_hidden`, the self cortex's, `vision_grid`, `vision_bridge`, and for the width `model_dim_born` and `width_norms` (a rebuilt brain computes what the grown one did) | — |
| Moving machines (`./hbp move`, trips) | | | | the same bytes; the battery's `snapshot`/`check` compares the being before and after (another device computes in other kernels) | — |

### What the measurements found along the way

- **The teacher table had the 9B at ~5.5-6.3 GB in 4-bit.** Counted from its published config,
  Qwen3.5-9B's untied 248,320-row embedding and output layer are 2.03B parameters that
  bitsandbytes leaves in bf16: ~7.6 GB of weights in 4-bit, ~10.6 GB with one request's working
  memory (`brain/teachers.py`, `resident_gb`). `brain/machines.py` now plans with that figure, and
  a card's teacher is whichever of the family really fits beside what else it serves, with the
  card's headroom kept (`card_teacher`): the owner's decision.
- **Qwen3.5-27B has no -Base repository**: only the chat model. Every chat model of the family
  shares the brain's vocabulary exactly, so that is the teacher to use.

## The path, step by step

Each step is taken only when the hardware for it is there (`./hbp fit`, `./hbp grow --plan`), is
function-preserving, and is judged by the continuity battery against its own ordinary nights.

1. **Born: `small-donor` on one PC.** For its first three nights nothing grows: the battery
   measures what an ordinary night changes, and those nights set the thresholds.
2. **More memory, an old card** (`./hbp grow`): the episodic store, the workspace's and the self
   cortex's depth and width, one step a night, inside the memory budget measured that night.
   *Keeps*: every tensor in place (checked), every episode, every record.
3. **A GPU PC** (`./hbp add`): it serves the teacher, the largest of the family its card holds
   beside the senses (`teachers.largest_teacher`: 9B on 12-16 GB, 27B on 24 GB and more, in 4-bit),
   and the nights distil from it. With `./hbp grow --senses spark-max` its eyes become DINOv2-L:
   a bridge carries its visual pathway across, its face views are made again. *Keeps*: its
   language (distillation adds the teacher's knowledge to its own; it does not replace its layers),
   the people it knows (by face in the new space; by voice in a new speaker model's, made from the
   clips kept by consent, or the old one until they speak to it).
4. **A DGX Spark** (`./hbp move` the life there; the battery's `snapshot` before and `check` after):
   then `./hbp grow --to spark-donor` plans width 1,024 -> 2,048 first, then memory to a million
   episodes and the self cortex and the workspace to 16 layers, one step a night within the budget,
   each judged by the battery. Its grown attention keeps its head size and doubles its heads; the
   donor's hybrid layers keep theirs. *Keeps*: everything above, its widened channels starting
   silent; the knowledge of the 2B comes by distillation, not inheritance. Its memory grows to
   2,816 wide the next night (`memory_width`). The 2B's feed-forward width (6,144) the nights' own
   growth widens a step at a time (`widen`).
5. **`spark-max`**: width 2,048 -> 2,560, memory 2,816 -> 3,456, DeltaNet value heads 16 -> 32
   (`./hbp grow --to spark-max`: one step a night each, each judged by the battery), the teacher
   Qwen3.5-27B on the 32 GB GPU PC, DINOv2-L.
6. **Beyond**: core shards (`./hbp add --roles core`) take workspace layers; rented GPUs take its
   training stretches with a teacher of their own (below); a width of 4,096 (the 9B's) is the same
   operation again.

What no step can do: give it a bigger donor's *inherited* language. Its layers were the 0.8B's
on the day it was born and have been its own since; distillation is how the larger models'
knowledge reaches them.

## Continuity of self, measured

`brain/eval/continuity_of_self.py`, on the self-change gate's protected list with the other
measures of the self (`brain/guard/selfchange.py`: `brain/eval/` and
`scripts/measure_continuity.py`; its nights' record is beside the checkpoint, under the
protected `checkpoints/`).

**The battery** reads the being through itself, on a session of its own (no episode written,
the brain's buffers, the self-monitor's scales and the random stream put back):

| Measure | What it reads | Its change |
|---|---|---|
| recall | up to 24 of its own episodes, each cued by its words and searched for with the moment's hippocampal summary | the share no longer found among the first 5 |
| people | each kept face view (every face space) and each voice-print meeting, left out in turn and looked up among everyone's | the share no longer recognised, worst cue; every record kept, every person's token as wide as the brain |
| name | "What is your name?": how much likelier "My name is <its name>" is than any of 13 other names | the drop of that margin (nats); the name beside the checkpoint unchanged |
| description | what it says, greedily, to "Tell me about yourself" before the change | how much less likely it finds those very words after (nats a token) |
| choices | its policy's distribution over its actions at 12 fixed moments | mean total-variation distance |
| self-model | its self-system's account of its state at each fixed moment (every interoceptive channel) | mean absolute change |
| story | its autobiography (every episode kept, in order), and the narrative state the moments leave | 1 - cosine |

**Thresholds are measured, not guessed.** Every night is measured as it begins and as it ends
(`night.py`, `live_in_world.py`). A night in which nothing grew, moved or changed its senses is
ordinary; a measure's threshold is twice the most any of the last 14 ordinary nights changed it,
never under 1e-4. Twice is the owner's default; it is an owner's setting (`continuity_margin` in
the spark settings, `HBP_CONTINUITY_MARGIN` for the life). Until three ordinary nights are measured there are no thresholds, and growth
waits ("its continuity is judged against ordinary nights, and 1 of the 3 needed are measured").

**Where it runs**: before and after each owner's growth step (`brain/growth/owner.py`: undone at
once past a threshold; the plan keeps why; `./hbp grow --status` says it); around the night's own
growth together with the round that trains it (`brain/agency/night.py`, `tune_phase`); at both
ends of every night; around a switch of senses; and around a move, by hand:

    python -m brain.eval.continuity_of_self snapshot --checkpoint C --state S --out before.json   # before
    python -m brain.eval.continuity_of_self check --checkpoint C --state S --against before.json  # after
    python -m brain.eval.continuity_of_self nights --checkpoint C       # its measured nights, thresholds

**The days between nights are measured too.** By day two small parts of its brain learn from each
moment ([brain-anatomy.md](brain-anatomy.md#day-learning): a bounded change the next night checks
and keeps or drops), its policy learns from conversation, and it meets people. The night's evening
is measured after that check, so a night's own change never holds the day's. The battery keeps the
being as each night left it (`<checkpoint>.continuity.morning.json`) and, as the next night begins,
writes the day between them (`kind: "day"`). A night and a growth step are judged against the
nights alone, as before; a `check` after a move that spans nights of its life takes `--days N`, and
each day adds twice the most an ordinary day changed each measure to its thresholds.

Every row goes to the research record as a `measure` row named `continuity_of_self` (each
change, the thresholds, whether it passed and whether it was undone, and the verdict in words).

**Measured on the tiny brain** (`scripts/measure_continuity.py`: the test suite's brain, 1.8M
parameters, an infancy of 300 steps on the synthetic film and books, then six ordinary nights of
24 relived media steps and 24 consolidation steps at learning rate 1e-3, the battery at each end;
5.5 minutes on one CPU thread; ~1-1.7 s a battery run):

| | recall | people | name | description | choices | self-model | story |
|---|---|---|---|---|---|---|---|
| night 1 | 0 | 0 | 0 | 0.310 | 0.051 | 0.059 | 0.062 |
| night 2 | 0 | 0 | 0.111 | 0.777 | 0.038 | 0.055 | 0.202 |
| night 3 | 0 | 0 | 0 | 0 | 0.019 | 0.077 | 0.059 |
| night 4 | 0 | 0 | 0 | 0.049 | 0.050 | 0.078 | 0.106 |
| night 5 | 0 | 0 | 0.061 | 0 | 0.032 | 0.108 | 0.080 |
| night 6 | 0 | 0 | 0 | 0.174 | 0.035 | 0.137 | 0.113 |
| **threshold** | 0.0001 | 0.0001 | 0.221 | 1.554 | 0.102 | 0.274 | 0.405 |
| deepen | 0 | 0 | 0 | 0 | 0 | 0 | 0 | kept |
| widen | 0 | 0 | 0 | 0 | 0 | 0 | 0 | kept |
| more memory | 0 | 0 | 0 | 0 | 0 | 0 | 0 | kept |
| a careless layer (a copy of its first, output not zeroed) | 0 | 0 | 0 | 0.002 | 0.004 | 0.002 | 0.001 | kept |
| a move that lost the people memory | 0 | 1 | 0 | 0 | 0 | 0 | 0 | **undone** |
| new eyes, faces not made again | 0 | 1 | 0 | 0 | 0 | 0 | 0 | **undone** |

What it says: the function-preserving steps change nothing at all (exact zeros, not rounding).
Recall and people never moved in a night, so any loss there breaks continuity. The careless layer
changed the tiny brain *less* than one of its nights did, so by this measure it stayed itself;
that is the definition the owner gave (judged against an ordinary night), and it is why the
growth operations stay function-preserving by construction and are checked tensor by tensor
(`brain/eval/growth.py`). In `tests/test_growing_up_self.py`, with gentler nights (two text
steps), the same careless layer is past the threshold and undone. The tiny brain's numbers show
the method; the being's own nights set its thresholds.

## Smarter, not just bigger: the teacher

New width and layers are empty capacity; a bigger model's knowledge reaches the being by
distillation (`brain/teacher.py`: the teacher's top-64 tokens at every position, a sparse KL
next to the brain's own next-token loss).

**The family, read on huggingface.co** (2026-12-26; parameters of the text model counted from
each repository's `config.json`; `brain/teachers.py`, `FAMILY`):

| Chat model | Parameters | In 4-bit, with one request | In bf16 |
|---|---|---|---|
| Qwen/Qwen3.5-0.8B | 0.75B | 3.8 GB | 4.5 GB |
| Qwen/Qwen3.5-2B | 1.88B | 4.7 GB | 6.8 GB |
| Qwen/Qwen3.5-4B | 4.21B | 6.1 GB | 11.4 GB |
| Qwen/Qwen3.5-9B | 8.95B | 10.6 GB | 20.9 GB |
| Qwen/Qwen3.5-27B | 26.90B | 20.6 GB | 56.8 GB |
| Qwen/Qwen3.5-35B-A3B | 34.66B (2.95B active) | mixture of experts: not shrunk by bitsandbytes | 72 GB |
| Qwen/Qwen3.5-122B-A10B | 122.1B | the same | 247 GB |

**The teacher grows with the hardware** (`teachers.largest_teacher`, `for_hardware`): the largest
dense member that fits the memory given (a card's, beside what else it serves). **On a trip**
(`brain/trip.py`) the house's teacher host is out of reach, so the rented machine runs the largest
that fits 30% of its largest GPU (`--teacher auto`, the default; `home` keeps none): 27B on an
80 GB card, held to 24 GB by `teacher_max_gb`. It is named in the environment
(`HBP_TEACHER_HERE`), never written into the config, so the brain comes home with the teacher it
had. The model must be in the rented machine's model cache (its fetch); without it the nights
there read without distillation and say so.

**The home advisor as a teacher at night**, read in llama.cpp's source at the release it pins and
measured:

- `/completion` with `n_probs` gives the top-N only for tokens it *writes*; the OpenAI
  `/v1/completions` refuses `echo` ("Only no echo is supported"). There is no per-position
  distribution of a prompt. Teacher-forcing by one request per position is one decoding step a
  position (~14 a second on the PC, `docs/advisor.md`): a night's text would take days.
- `/embedding` from a server started with `--embeddings --pooling none` returns every input
  position's `t_embd`, which for `qwen35moe` (and `qwen35`) is `result_norm`: the hidden state after
  the final norm, the very tensor the output layer multiplies. The input is read at prompt speed
  in one micro-batch (`-b`/`-ub` at least the row's length).
- So `brain/llama_teacher.py` reads the GGUF's own `output.weight` once (dequantized by llama.cpp's
  `gguf` reader; Q6_K in a Q4_K_M file), asks the embedding server for the hidden states, and makes
  the top-k here. `llama:<url>#<gguf>` names it as `Config.teacher`; its vocabulary is checked
  token string by token string (the brain's own `<|vision|>` sits on a placeholder id of the GGUF).
- **Measured** (`scripts/measure_advisor_teacher.py`) on Qwen3.5-0.8B converted and quantized
  with llama.cpp's own tools to Q4_K_M (head Q6_K), llama.cpp b13721 built here, one thread for
  each: at the end of six prompts of 16-255 tokens the route gave **the same most likely token as
  the server's own `n_probs` every time, 98% of the same top ten**, the probabilities at most
  0.015 apart (on a flat distribution); **63 positions a second** from the server and **97** from
  the head on this machine's Xeon (2.3 GHz), 38 together; 5.5 KB a position on the wire.
- **The cost on the owner's PC, reasoned from those and docs/advisor.md**: the 35B-A3B reads a
  prompt at ~47 positions a second with 6 threads (its estimate); its head is twice the 0.8B's
  (2,048 wide), ~50 positions a second on two or three of the PC's AVX-only cores. Together **~30
  positions a second, ~100,000 an hour**, with 8-9 of its 12 cores busy, beside the night's own
  training. A second server on the same GGUF maps the same file (no second copy of its 21 GB in
  RAM); the head costs 1 GB of RAM in fp16 where the night trains.
- **Verdict: sound, and costly on a CPU.** The owner decided: *use what's free, but always a GPU
  when one is available; a flexible system.* So it is on by default, as below.

**The night teacher** (`brain/night_teacher.py`). Where tonight's teacher is, in the owner's
order, chosen by `./hbp fit` and shown there (under the machine that runs it) and in the console's
Machines section:

1. the **teacher host** on a card (a GPU PC's), where fit placed one;
2. else a **teacher host by night on the card the senses hold by day** (a card whose only part is
   the senses' encoders, Turing or newer): once the day is relived the senses rest (every feature
   host lets its encoders go and frees the card), and the teacher worker on that machine hosts the
   largest of the family that card holds then, in 4-bit, through the distributed layer the feature
   host already uses (an enrolled device with its own join code, TLS-PSK: no new network). In the
   morning the life asks it to let the model go (`release_models`; idle for 15 minutes, it lets go
   itself), then the senses come back, before the morning's battery and before it wakes. Beside
   it the advisor's model keeps teaching as its limit allows (3 or 4 below): each step asks the
   advisor where its limit allows, the host otherwise;
3. else the **advisor's model on a card of the advisor's machine** with room for its layers beside
   what it holds by day and never a card the night's own training takes (llama.cpp with
   `--cpu-moe`: 3.3 GB of a card, its experts in RAM, mapped from the same file as the advisor's);
4. else the **advisor's model on that machine's CPU**, with the advisor's threads (half the cores).

It runs as the `night-teacher` service (`deploy/compose.yaml`: a second llama.cpp server on the
advisor's GGUF, `--embeddings --pooling none`, pinned image, no tools, on the advisor's own
network) where the plan places it; `./hbp up` starts it and tells the life where it is
(`HBP_NIGHT_TEACHER`). Nothing on a trip (the trip has its own teacher). **The owner overrides
it**: `./hbp place night-teacher MACHINE[:CARD]` (beside the advisor) or `off`, or the console's
action of the same name.

**It never slows the night's own training past a limit.** Every training step is timed, its wait
for the teacher included. Steps the teacher did not touch give each kind of step its baseline (at
the start of the night, whenever it is idle, and three probe steps every 200 it taught); what the
steps it touched took over that baseline is its cost. It is asked for the next batch only while
its cost is within the limit of the night's training time so far, one request at a time. The
limit is `./hbp fit --measure`'s: a tenth, never under twice the spread of a reading step's own
time there (`speed.tune_teacher_limit`); the owner may set it (`night_teacher_limit`). Simulated
(`tests/test_night_teacher.py`): a teacher that costs 2% of a step is asked at 98% of the steps;
one that costs twice a step, answering three steps later, at 2%, its cost held at the limit; one
that costs a fifth of a step, at 18%. Each night's report (the research record, the console's
Nights section) says how often it was asked, how often the limit held it back, and what it cost.

**On the owner's machines** (`owner=cpu:128gb+1080+1070`, the laptop's 2060), `./hbp fit` places
**Qwen3.5-2B in 4-bit on the laptop's 2060 by night** (4.7 GB with a request, in the card's 5.8
usable beside the resting host's CUDA context; the 4B needs 6.1 GB and does not fit), and beside
it the advisor's model on the PC's CPU, 6 threads: the 1080 trains, the 1070 is the night's too
(the world rests), and no card of the PC has 3.3 GB free. The laptop's teacher worker needs its
own join code (`./hbp setup gpu --teacher-join CODE` on the laptop); `./hbp place teacher` and
`./hbp place night-teacher` change either part.

## Upgraded senses without forgetting faces and voices

`./hbp grow --senses PRESET_OR_MODEL` (`brain/growth/senses.py`; `--plan` first; applied with the
life stopped):

- **Faces are made again.** Every face view now notes when and where in its eye's frame it was
  seen (`memory/faces.Sightings`, `faces.jsonl` beside the people memory; only the notes of views
  it keeps stay). The archived day frames are kept for good (H.264, docs/data.md), so each view's
  frame is found there (within a tick), cropped where the face was, **checked by the old encoder**
  (the crop must give back the very view kept, cosine at least 0.95: the H.264 copy is 41-44 dB),
  and seen through the new encoder. The old space's views stay until all are made again, so
  nobody is forgotten in between; the face threshold is calibrated again on the new views.
  Views seen through a robot's sharper camera than its eye are not archived: for the owner, and
  anyone who ticked it under version 2 of the consent text, a small crop of the face (at most 224
  px, the newest 16) is kept beside the people memory (`memory/clips.py`) and the view is made
  again from it; anyone else's stays in the old space until seen again.
- **A bridge carries its visual pathway across**: a frozen linear map from the new encoder's
  features (patch and class tokens) to the old one's, fitted by ridge least squares on paired
  features of its own archived frames, its error measured on held-out frames. It is part of the
  brain (`vision_bridge`, "NEW>OLD" in the config), applied where the features enter, for the
  slow target too; a brain without one is exactly as it was. Two encoders are not one, so the
  switch is near, not exact: the continuity battery judges it, and past an ordinary night's change
  it is undone (the old encoder keeps serving, and the bridge is fitted on more frames).
- **Voices are made again from clips kept by consent.** The owner decided: short clips of the
  voices of enrolled people who agreed (`memory/clips.py`: 4 s at 16 kHz, the newest 8 a person,
  from enrolment and from visits, a clip at most every 10 minutes and only of a voice surely
  theirs) are kept, so a new speaker model's prints are made from them (`switch_voices`, under the
  battery like every switch). The owner's are kept by the owner's decision; a researcher's or
  guest's only by their tick in version 2 of the consent text, which adds the two boxes (voice
  clips, face crops). Version 1 promised that a changed text is read and agreed to again, so
  version 1 participants agree again before their next session (`participants consent`). A
  withdrawal deletes the clips with the rest of the person; a trip holds them back for anyone held
  back; the nightly backup keeps them. Anyone without clips is recognised by the old print while
  the old model serves and enrolled again by speaking. Whisper large-v3 has turbo's encoder shape
  (32 layers, 1,280 wide), so a change of hearing is a bridge as for sight, fitted on what it hears
  from then on.

## The residual width

`./hbp grow --width N` (`--plan` first), or `./hbp grow --to PRESET`, whose first step it is
(`brain/growth/width.py`; taken with the life stopped, under the continuity battery like every
owner's step, and undone past it).

**What makes it exact.** New channels start at zero and every map that writes the width gets zero
rows for them; every map that reads it gets new columns of small random weights (a tenth of its
own spread), so the new channels can begin to matter (zero rows and zero columns together would
leave them dead for ever). Widths laid out as blocks (stacked q/k/v, a GRU's three gates, a map
split in two, the concatenations of the self regions) grow block by block. Attention keeps its
head size and gains heads, key/value heads in proportion and every old query head on its old
key/value head; the new heads' value rows are random and the output projection's new columns
zero, so they add nothing until trained. An **RMSNorm** over the zero-padded vector has its gain
times sqrt(D/W) and its epsilon times D/W. A **LayerNorm** cannot be compensated by its gain (its
mean moves with the input), so it keeps its statistics on the channels it was born with
(`nn.GrownLayerNorm`). Whatever was computed from the width keeps the width it was born at
(`config.born_width`): attention scales, the slots' scale, positional tables (zero-padded), the
cerebellum's mean surprise, the temporoparietal and motor scales. The config records it all
(`model_dim_born`, `width_norms`), so a brain rebuilt from the checkpoint computes what the grown
one did.

**What grows with it**: the slow target, the optimizer's moments (in place; new entries a zero
first moment and the tensor's mean second; an 8-bit optimizer's codes and code maps are not moments
of the tensor's shape, so they restart, and say so), the trainer's narrative cortex, the trainer's
own banks of past states (its negatives for contrast: the readout's, the world model's, sight and
sound's, grounding's; zero-padded), the episodic stores (zero-padded: cosine recall finds what it
found), the people memory's tokens, the offload units. Nothing is listed: every tensor whose shape
at the wider config differs is grown, and every module the trainer holds besides its brain is
searched for banks the width wide. A training head that is full in a brain up to 128 wide and a
rank-128 pair in a wider one (`nn.projection_head`: the readout's heads, the world model's critic)
is made, as the brain crosses 128, the pair that computes what the full head did (the identity
into its first rows, the head's weights out of them), and trained where the head was. Undo narrows
every tensor and plain moment back (an 8-bit state a step made at the wider size cannot be
narrowed: it goes, and the state the growth restarted comes back as it was), puts back every size
it changed (heads, features) and every full head, and restores what was compensated, so a night
whose growth the continuity guard undid trains on, under either optimizer.

**It checks itself before it is kept**: `Brain.moment` on probe moments before and after (every
region's outputs, the self's, memory's, speech's, action's), each output equal on its old
channels and zero on the new. "Equal" is measured against the brain's own rounding: a widened
norm sums over more (zero) terms, so float32 rounds differently; the outputs may move by ten
times what one ulp of the norms' gains moves them. On the test suite's tiny brain one ulp moves
its logits ~4.1e-4 and the widening moved them ~4.5e-4.

**Measured** (`tests/test_growing_up_wider.py`): the tiny map brain with every region, borrowed
senses, a body, the donor's hybrid layers and the self cortex, widened 256 -> 384: no difference
through `Brain.moment` on real moments, the brain rebuilt from its config identical, the trainer
widened, trained, its new channels learning, and the undo exact (moments too) and trained on after.
Widened 64 -> 192, past the heads' rank, the tiny map brain and the trainer have exactly the tensors
(by name and shape) a brain and trainer made at 192 have: the test a new module with the width in
it, missed, fails. On the battery the width is a function-preserving step like `deepen`.

**The last two dimensions** (`brain/growth/dimensions.py`, `tests/test_growing_up_dimensions.py`).
*The memory's width* grows by the same operation, a reference brain at the wider memory giving
every shape: the GRU's new units start at zero in every gate (so they stay zero), every map that
writes memory gets zero rows, every map that reads it small random columns, a head's hidden width
that follows the memory's gains silent units, a LayerNorm over it keeps its born statistics, and
where memory is concatenated it is laid out by its segments (introspection [memory, workspace],
affect [memory, appraisal], metacognition [memory, evidence, extra]). The life's carried memory is
zero-padded where it is read. *The DeltaNet value heads*: each value head reads key head
`i // (values / keys)`, so a value head added after each old one keeps every old head on its key
head; a new head's value and gate rows are random, its convolution channels, beta and decay its
neighbour's, its output columns zero. **Measured**: the map brain's memory 40 -> 168 and its value
heads 4 -> 8 give the same `Brain.moment` outputs on real moments; made again from its config it
is the same brain; a trainer grows with its slow copy and moments, trains, and gives it back
exactly; the continuity battery keeps a wider memory with no drift; the owner's plan takes both
steps (`memory_width`, `value_heads`) right after the width, and the living brain follows.

## Its infancy: the first accelerated days

Before real time a life grows up in accelerated days in the reference house (`run_life.py`,
`brain/embodiment/growing.py`): `--accelerated-days` (2) days of `--day-steps` (200) learning
steps, each followed by a compressed night. Three things make those days teach what they can, on
any PC (docs/local-test-report.md, issues 22, 30 and 18):

- **Its learning rate is at its full value early in its first day.** `Config.warmup_steps` (2,000)
  is a long training run's: the default infancy of 400 steps ended at a fifth of the full rate, and
  the owner's infancy of 20 steps at 1%, so it learned almost nothing. The life now plans its
  warm-up from the steps its infancy has: a tenth of them (`brain/schedule.py`, `warmup_for`;
  `run_life.planned_warmup`), so 40 steps for the default infancy and 2 for 20 steps, said in its log
  (`Its learning rate warms up over its first 40 learning steps (10% of its infancy's 400), not a long
  training run's 2,000`). A life with no accelerated days plans it from one day's steps, for its first
  nights. The plan is the life's own config (its sidecar keeps it, so its real-time nights go on at
  the same rate); `Config` is not changed, as the lesion study and the tests read it. A warm-up the
  owner chose is kept (`--set warmup_steps=N`, now or when it was born). A checkpoint loaded under a
  warm-up planned anew takes the new rate from its first step (`LifespanTrainer._rates_from_schedule`).
  `live_in_world.py --accelerated STEPS` plans its warm-up from its steps the same way. Where
  `--day-steps` is under 50, the log says that such a day teaches little.
- **Its night learns from what that day lived.** What the people of the house said to it that day
  goes to the journal its night consolidates, practises and tunes on ([night.md](night.md#first-what-the-day-learned)).
- **Real time starts with growing up's memory let go.** Once the accelerated days are lived, their
  trainer, its optimizer's moments and its reference worlds are collected, and a card's cached blocks
  are given back to the driver (`run_life.release_infancy`, which says what the card holds before and
  after): a PC's card had stayed at 16.0 of 16.3 GB while it lived, and 13.2 after a restart.

## Open questions for the owner

1. **Version 1 participants agree again** before their next session (version 2 of the consent text
   adds voice clips and face crops, ticked apart). Nobody is registered yet if the being is born
   tomorrow; otherwise each needs `participants consent NAME --consent-version 2`.
