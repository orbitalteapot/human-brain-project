# Language: inherited or grown, and thinking

Two things are described here: a brain whose language layers begin as a pretrained
open model's (the **donor**), and **`think`**, the action in which it speaks to itself.

## Inherited and grown

`--language-init donor:<model>` on a new run (or `--preset spark-donor`) begins the
being's language from a pretrained model instead of from zero. The code is in
`brain/regions/donor.py`; the block types in `brain/nn.py` (`HybridStack`).

| | Inherited from the donor | Grown from its life |
|---|---|---|
| lexicon | its token embeddings, by row (a `sub:` cut selects rows) | rows the brain added (`<|vision|>`) |
| speech (Broca) | its whole decoder, final norm and LM head (tied to the lexicon when the donor ties them) | the prefix projections that put the brain's state and workspace into speech |
| reading (language cortex) | its first `text_encoder_layers` layers | the output norm |
| workspace (prefrontal) | `transformer_layers` of its layers, evenly spaced | the entry norm, the modality embeddings, the pools that make every region's output a workspace token |
| the self, memory, choosing, drives, feelings, prediction, the senses above their encoders | — | all of it |

Everything inherited is **copied, trainable, and the being's own from the first step**:
nothing is frozen, nothing is shared with a model outside the brain, and nothing of the
donor is kept on the machine but these weights. A run started this way is a new life;
`--language-init` on a brain that has lived is refused.

**With no prefix, speech is the donor.** Its next-token distribution is the donor's
exactly (fp32), until training moves it. What it says while living is conditioned on a
prefix from its own state and workspace, which is trained from scratch.

**Why the workspace takes evenly spaced layers.** The workspace reads tokens no language
model has seen — object slots, sounds, memories, interoception — so what it needs from
the donor is its processing from the first layer (embeddings into working
representations) to the last (what is said), not one layer's features. Pretrained
transformers lose little when layers are skipped evenly and a lot when the first or last
goes; evenly spaced keeps both, and on Qwen3.5's 3:1 pattern keeps about the same mix
(16 of 24 layers: 12 DeltaNet, 4 attention). The workspace stays causal (its recurrent
layers have no future to read), and its readout is the token placed last, which sees
every other. A layer the brain's own tuning adds later is a copy of the last.

**The vocabulary is the teacher's family.** The brain keeps its teacher's tokenizer —
full (`hf:`) or the corpus cut (`sub:`) — so distillation stays defined. The donor's
rows are matched by token string against the donor's own tokenizer, and a donor without
rows for 98% of the brain's tokens is refused. A brain that reads bytes cannot inherit.
A cut keeps the donor's thinking markers (`<think>`, `</think>`, `<|im_start|>`,
`<|im_end|>`) whatever the corpus counts say.

### What Qwen3.5 is

Read from the installed `transformers` (5.27, `models/qwen3_5`): Qwen3.5 is **not** a
stack of standard blocks. It is a hybrid, built on Qwen3-Next without its experts:

* three of every four layers are **Gated DeltaNet** — linear attention: a fused q/k/v
  projection through a causal depthwise convolution (kernel 4, SiLU), L2-normed queries
  and keys, a fast-weight state per value head updated by the delta rule under a learned
  decay `g = -exp(A_log) · softplus(a + dt_bias)` and rate `β = sigmoid(b)`, read out
  through an RMSNorm gated by `silu(z)`;
* the fourth is **gated full attention** — grouped-query, head dimension 256, queries
  and keys RMS-normed per head, rotary positions on the first quarter of each head only
  (its multimodal M-RoPE sections reduce to plain RoPE for text), and every head's output
  multiplied by a sigmoid gate computed with the query;
* SwiGLU feed-forward; every RMSNorm stores its weight as an offset from one
  (`x̂ · (1 + w)`); a 248,320-token vocabulary; the hub checkpoints are the multimodal
  `Qwen3_5ForConditionalGeneration` (text under `model.language_model.`, a vision tower
  and an MTP head beside it — both ignored here).

These block types are written in `brain/nn.py` parameter for parameter, and grafted as
they are; against `transformers`' own reference implementation a grafted stack computes
the same logits (difference 0.0 in fp32 on the tests' random donor), with or without a
cache. A donor of another architecture (or a mixture of experts) is refused, with why.

### The Spark, with inherited language

`--preset spark-donor`: Qwen3.5-2B as the donor (the 4B would make the whole brain
6.2–6.7B), so the core's width is 2048. It uses the **plain** model,
`Qwen/Qwen3.5-2B-Base`, which is pretrained and not chat-tuned. That way the being does
not inherit an assistant's habit of agreeing and pleasing (the owner's decision,
[friendship.md](friendship.md)). The chat model stays available as
`--preset spark-donor-chat`. Both have the same architecture, width and vocabulary, so
everything below holds for either. Counted on the meta device with the full 248k
vocabulary (with a 64k `sub:` cut, 3.61B and 2.65B):

| Region | Trainable | of which inherited |
|---|---|---|
| speech (lexicon 0.51B + 24 donor layers 1.37B + prefix) | 1.89B | 1.88B |
| workspace (16 donor layers 0.92B + pools, entry) | 0.95B | 0.92B |
| reading (4 donor layers) | 0.23B | 0.23B |
| narrative | 0.22B | — |
| cerebellum | 0.17B | — |
| vision above DINOv2 / hearing above Whisper | 0.33B | — |
| hippocampus | 0.10B | — |
| self, thalamus, association, inquiry, choosing, drives | 0.10B | — |
| its body: scene and motor cortices, bonds, the cerebellum's efference model | 0.09B | — |
| **total** | **4.08B** (3.99B without a body) | **3.03B** |

(The grown Spark is 4.83B with the same vocabulary.) Training memory at batch 10 × 16
windows: ~69 GB of 128 by `brain.hardware.training_memory` — whose activation figure
was measured on the grown blocks, so `scripts/vram_probe.py` is the authority. The
donor's shape above is Qwen3.5-2B's published configuration as recalled (hidden 2048,
24 layers, 8 heads / 2 KV, DeltaNet 16 × 128 heads, tied embeddings): huggingface.co
was not reachable where this was written. The run reads the real `config.json`, the
width follows it, and the graft prints what it inherited of how much.

## Thinking

`think` is the eighth action of the basal ganglia (appended; an older policy is carried
forward by name and `think` starts neutral). Code: `brain/agency/thinking.py`.

* **What it is.** Its own speech region — grown or inherited — writes an inner
  monologue, conditioned on its state and workspace and on the question in front of it,
  up to a budget (`ThinkConfig.budget`, 96 tokens). Nothing is said aloud and no
  borrowed model is asked anything.
* **Re-perceived before it acts or answers.** The monologue is read back through its
  reading region into the workspace, as one moment of its life; what memory keeps of it
  is marked as its own thought. How far that moved the workspace is measured. Its reply
  then continues from the thought, and in practice the options are scored after it.
* **In the donor's format.** A thinking donor's convention is used: with Qwen3.5's
  tokens the question is a user turn and the thought fills `<think> … </think>` in the
  answer. A brain without them thinks in plain text.
* **In a talk, in the talk's own words.** Inherited speech is given the talk as text
  (`talk.py`: a neutral transcript of the talk so far and what was said). It thinks there too:
  the same talk, then a line of its own, `(Child thinks: …)`, which a line break ends
  (`talk.thinking`; `Thought.format` is `talk`). Its answer then continues from **both**: the
  talk, its thought's line, then its turn (`talk.frame(thought=…)`). Before, inherited speech
  answered from the talk alone and the thought it had just had was dropped (the owner's
  deployment, issue 17), so thinking changed nothing it said. A borrowed voice, where there is
  one, is given the thought as the self's own content too.
* **Across ticks on a slow machine.** A turn is a generator of steps (`Mind.turn_steps`): each
  token its speech writes, thinking or answering, and each moment it perceives is one step. The
  life (`live_in_world.py`) takes the steps that fit what a tick has to spare and goes on the next
  tick, so the house never waits for it: answering someone it stops to think (it stands, says
  nothing of its own), its mind wandering it goes on doing what it does. A line said to it while it
  is answering waits for that turn. Measured on the tiny life with a token made to take 80 ms
  (24 tokens of thought, 24 of answer): all at once the turn held one tick for 4.1 s; across ticks
  it took 17 ticks, none longer than 0.28 s (a tick is 0.2 s; at least one token a tick, so it
  moves on however slow the machine). `Living.thinking_cost()` says what turns cost lately.
* **Its mind wanders.** With nothing asked of it, an opening comes now and then (`Wander`: at most
  every 30 s, never within 10 s of anyone speaking or of its own words, at most 20 an hour), and
  its policy chooses between `think` and nothing (`Mind.wander_steps`). A thought had this way is
  never said aloud (the owner once heard 235 lines in 13 minutes; `talk.Pace` still spaces out what
  it says), is re-perceived and so forms connections like any moment (`brain/plasticity.py`), and
  is learned from as every choice is: the decision is logged with what the thought did to its
  confidence and `improve` trains on it, so how often its mind wanders is learned. This is the
  default mode network's thought, the region the brain already has (`regions/default_mode.py`,
  which reads when it is thinking). `--mind-wandering off` turns it off.
* **Its own act.** It is licensed by its own choice and logged as inner speech
  (`<checkpoint>.thoughts.jsonl`), never as an instrument call: `who_decides` finds a
  turn in which `think` was chosen and no knowledge entered.
* **Learned from outcomes.** Every action is rewarded by what it did to its confidence;
  in practice also by whether the answer it then gave was right, so `think` is credited
  when thinking raises accuracy. On a small brain where thinking was what made answers
  right, P(think) went 0.23 → 1.00 over 96 practised items. Passive training masks it,
  as it masks the instruments.
* **Distilled reasoning (at night).** The teacher, in thinking mode, writes the reasoning
  that reaches a practised item's right answer — correcting the being's own thought when
  it had one — and those traces join the night's practice text in its thinking format,
  trained under the same forgetting guard as everything else. Without a reachable
  teacher this is skipped and said.
* **Where.** Conversation (`talk.py` prints `[thought] …` in the trace), practice, and
  the world: `thinking.think(session, question, where="world")` is the whole act. The
  current thought is on `/mind`; a thought its mind wandered to is a `said` row of kind
  `thought` in the research record, and every thought is a row of `<checkpoint>.thoughts.jsonl`
  (`where`: conversation, practice, world or idle).

## Its name, and words in its mouth

The text its inherited speech continues is a **neutral transcript**: speaker labels and lines —
what people said, what it said itself, its own thought of the turn, its turn. No narrator line
describes it, no instruction tells its speech how to talk, and nothing it sees or feels is
written in words for it: its state reaches its speech through the prefix (`donor.py`). Its own
lines carry a neutral label (`talk.NAMELESS`), never the name the household gave it; it hears
people call it by its name, as words they say, and learns the name it answers to by being called
it (`embodiment/addressee.py`: `own_name`). Nothing it says is preprogrammed: no fixed reasons for
declining a request, no ready-made question when it chooses to ask, no word a caregiver's hand
says for it, no objective that teaches it fixed sentences about how it is (`selfhood/report.py`
is a probe only), no night item whose answer is a first-person sentence (practice's `source` is
measured only).

## The borrowed voice

An optional instrument (`--voice`, off unless the life is given one). The brain decides whether
and when to speak, and what: the voice is asked only when its inherited speech wrote a draft,
and renders only the brain's own content, never what was said to it nor what an advisor or a
tool brought in. A choice about a request is never rendered.

* **A local voice** (`open:` and `scratch:` specs, `brain/core/backend.py`'s `Core`) is wired by
  a learned connection of the brain's own (`brain/regions/voice_bridge.py`): the state its speech
  speaks from, projected to four prefix vectors in the voice's embedding space (`inputs_embeds`),
  with a gain that starts at 0. The voice is given those vectors and the brain's draft — no
  instruction prompt. Its objective trains only the bridge (the voice frozen): given the state,
  the voice should find the brain's own words likely. By day each rendering is a small step of
  the bridge (one in four held out); as the night begins (its `voice` phase says so) the day's
  change is kept where it lowered the held-out loss and undone where not, before its linear layer's
  fast trace is judged and before the night's brain takes the living one's weights. The bridge is
  part of the brain: in every checkpoint (made in the night's brain from the living one's, and by
  `checkpoint.load_compatible` before its weights load), under the night's guard, and its linear
  layer carries the day's fast trace as every layer does.
* **A text-only voice** (`remote:`, `advisor:`) has no embeddings to give vectors to: it is given
  the brain's content as a prompt (draft, thought, measured state and confidence, goal), with no
  instruction to say anything of its own. Proper wiring needs local weights.

What the voice rendered goes back into the brain (`Mind._heard_itself`): perceived as its own
words, and written into the journal after what it answered, so its own inherited speech learns
from the rendering at night. The night's text training updates the inherited speech's own
weights: the donor's layers are copied, never frozen, and its decoder stack, word table and head
take the night's text step. Its prefix does not: the text step reads without one, so the prefix
learns from the moment steps' `production` term instead (measured in
[night.md](night.md#how-much-a-nights-reading-changes-its-speech)).

## What only real weights can show

* whether 16 evenly spaced Qwen3.5-2B layers, reading regions' tokens through the entry
  norm, are a better workspace than a grown one — and how much of the donor's language
  survives the life's objectives;
* whether its first thoughts — the donor's reasoning behind a still-untrained prefix —
  help, so that `think` raises practice accuracy and the policy learns to use it;
* the real configuration of Qwen3.5-2B, its tokenizer's markers as single tokens, the
  speed of the reference (PyTorch) DeltaNet on the Spark and the hybrid blocks' real
  activation memory.
