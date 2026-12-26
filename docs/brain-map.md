# The brain's map: every region, its layers and matrices, and how they connect

These pictures are read from the code, not drawn from a description of it.
[`scripts/brain_map.py`](../scripts/brain_map.py) builds the brain a new life makes with the
`spark-donor` preset (its teacher's vocabulary, every sense and a body) and walks it. It
records three things:

- **The modules.** Each region's layer stacks, the shape of every matrix, and every
  parameter, counted once. The brain is built on the meta device, which holds no memory.
- **The connections.** It runs two moments of a life through `Brain.think`, with the
  motor cortex acting, Broca's area writing, the episode stored and the narrative
  stepping. It tracks where every tensor came from, and records each one that enters a
  region. This runs twice:
  - on a tiny brain on the CPU, with real numbers through the real code;
  - on the preset's own brain at full size on the meta device, so every shape is one the
    preset computes.

  Both runs must record the same connections, and they do: 109 of them, between 79 pairs
  of nodes.
- **The JSON.** [`img/brain-map.json`](img/brain-map.json) holds all of it. The four
  pictures are drawn from that file by
  [`scripts/brain_map_draw.py`](../scripts/brain_map_draw.py).

A shape on an arrow is what one moment of one being carries: the batch dimension is
left out. A matrix is written `[out × in]`, the way `nn.Linear` stores it.

```bash
python scripts/brain_map.py --preset spark-donor --out docs/img/      # these pictures, and the JSON
python scripts/brain_map.py --preset spark-max --out /tmp/map/ --png  # another preset, with PNGs at 2x
```

`tests/test_brain_map.py` holds the map to the code:

- On the tiny brain, its parameter count is the real model's, every region is on it,
  and every connection a hooked pass records is in the JSON and drawn.
- The committed JSON and pictures are the ones the code makes now. A change to a region,
  a connection or a shape fails that test until the pictures are drawn again.

## 1. Perception: from the world into the workspace

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/brain-map-perception-dark.svg">
  <img alt="Perception: its eyes, ears, words, world and measured state; DINOv2 and Whisper's encoder frozen on a GPU PC; the visual and auditory cortex, reading with the shared lexicon, the scene cortex and bonds, the thalamus and brainstem; the thalamus's gain on slots and frames; and the workspace's 98-token sequence each stream enters, every arrow labelled with its shape." src="img/brain-map-perception-light.svg" width="100%">
</picture>

- **Outside the brain.** The world gives it, each 2 s window:
  - 8 frames at 448 px;
  - 32,000 samples of sound;
  - the words it reads or hears;
  - the things, voices and sounds it perceives, its body, and its last action;
  - its measured state: telemetry, drives, age, and its own 24 interoceptive channels.
- **Frozen, on a GPU PC.** DINOv2-B turns each frame into a 32 × 32 patch grid, pooled
  4 × 4 to 8 × 8: 64 patches × 768, plus the CLS token (the pool follows the image size to
  the brain's scene grid: at 224 px it was 16 × 16 pooled 2 × 2). Whisper's encoder turns the
  window into 25 positions × 1280. Neither is part of the brain or trained.
- **Senses and relay.**
  - Slot attention groups the patches into 12 object slots of 2048, carried from frame
    to frame.
  - A small transformer reads the Whisper positions.
  - Reading is the donor's first 4 layers above the shared lexicon (248,320 × 2048).
    The lexicon is one table: reading's embedding, writing's embedding and its tied head,
    and the words of the scene.
  - The scene cortex makes a token for each thing, voice and sound, one for its body
    and one for its last action. Each person's bond is added to their token.
  - The thalamus relays the measured state as one token. The brainstem makes one from
    telemetry, drives and age.
- **The thalamus's gain.** The frozen encoders cannot be modulated, so top-down
  attention sits at the relay. The last moment's memory, narrative and affect gain set
  a gain and shift on the slots and frames before they enter the workspace. The gain
  starts at the identity, and a first moment has no context, so nothing is changed then.
- **The workspace's sequence.** The workspace reads 98 tokens × 2048, in this order:

  | Stream | Tokens |
  |---|---|
  | object slots | 12 |
  | audio, pooled from 25 | 16 |
  | words, pooled from 256 | 32 |
  | memory: 8 recalled, 3 from its life memory, 1 narrative | 12 |
  | self | 5 |
  | scene: 16 things, its body, its last action | 18 |
  | relay, brainstem and CLS | 1 each |

  The readout is the LayerNorm of the CLS.

## 2. The mind: from the workspace to choosing and acting

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/brain-map-mind-dark.svg">
  <img alt="The mind: the workspace's readout to memory, prediction, the self and the motor cortex; memory with its life memory, episodic store, event boundaries and narrative; prediction, curiosity, the self, drives and association; choosing, inquiry, speaking and the motor cortex; the action sent and its efference copy; the instruments it picks up and its teacher; and the grid of pathways the night may form." src="img/brain-map-mind-light.svg" width="100%">
</picture>

- **Memory.**
  - The workspace's readout (2048) updates the memory trace, a GRU of 2816, every moment.
  - Recall searches the episodic store (1,000,000 × 2048) for the top 8. Those, and the
    3 life-memory tokens, become workspace tokens.
  - When surprise passes its own 85th percentile, an event closes. The memory,
    summarised to 2048, is written to the store and steps the narrative.
- **The self and prediction.**
  - The cerebellum predicts the next workspace from memory. Its error against the next
    readout is surprise, one number, which goes to curiosity, the event boundaries and
    the self.
  - The self reads memory, surprise, the policy's choice and the readout. It produces
    the 24 channels the next moment's self tokens and relay are made from, and the
    affect gain the senses' context carries.
- **Choosing and output.**
  - The basal ganglia read memory (2816) and give logits for eight actions: attend, ask,
    consult, use_tool, read, replay, report, think.
  - Inquiry, speaking and the motor cortex act from memory's readout (2048).
  - Speaking also attends all 98 workspace tokens. Its logits are 257 × 248,320.
  - The motor cortex aims at one of 18 options (nothing, its body, 16 things), moves on
    5 axes, chooses one of 23 verbs, and decides whether to speak.
  - The efference copy of the action it sends (33 numbers) goes to the cerebellum's
    efference model, and to its scene the next moment.
- **Off the Spark.** These are drawn dotted:
  - consult and use_tool, two of the eight actions, pick up the advisers, the tools and
    its computer;
  - the teacher distils language in training and is never chosen;
  - the code writer is asked only by the night's improve.
- **At night.** The connectome may form up to 32 delayed, low-rank pathways (rank 64)
  among 72 candidate pairs; none exists at birth. Each one is a LayerNorm, a down
  projection and an up projection. The up projection starts at zero, so a new pathway
  changes nothing until it learns a use.

## 3. Inside one block

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/brain-map-block-dark.svg">
  <img alt="Inside one workspace block: the 16 blocks in order with the donor layer each came from; a gated attention block and a Gated DeltaNet block, every matrix with its shape and what flows between them; and the grown block of hearing, vision's integration and the narrative." src="img/brain-map-block-light.svg" width="100%">
</picture>

The workspace is 16 of the donor's 24 layers, evenly spaced: 0, 2, 3, 5, 6, 8, 9, 11,
12, 14, 15, 17, 18, 20, 21 and 23. The donor repeats three Gated DeltaNet layers to one
attention layer, so the workspace has 12 of one kind and 4 of the other.

- **Gated attention.** Grouped-query attention: 8 query heads of 256, each with a
  sigmoid gate, share 2 key/value heads. Each head's queries and keys are RMS-normed.
  Rotary positions turn the first 64 of every 256 dimensions. 52.4M parameters a block.
- **Gated DeltaNet.** Linear attention: one projection gives q, k and v (16 heads of 128
  each), followed by a short causal convolution. A 128 × 128 fast-weight state per head
  decays and is corrected toward each new value by the delta rule. 58.8M parameters a
  block.
- **The grown block** is the one hearing (3), vision's temporal integration (2) and the
  narrative (4) are made of: RMSNorm, 16 query heads and 4 key/value heads of 128,
  rotary positions (vision's integration adds learned positions instead), and a SwiGLU
  of 5632. 45.1M parameters a block.

## 4. Where the parameters are

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/brain-map-parameters-dark.svg">
  <img alt="Where the parameters are: every region of spark-donor and spark-max, its total, the part inherited from the donor and the part grown, with bars; the brain's totals; and the frozen models off the Spark." src="img/brain-map-parameters-light.svg" width="100%">
</picture>

| | spark-donor | spark-max |
|---|---|---|
| In the brain, on the Spark | 4.08B | 8.06B |
| of which inherited from the donor | 3.03B (74%) | 6.44B (80%) |
| of which grown | 1.05B | 1.62B |
| Frozen on a GPU PC: vision, hearing, speaker | 0.82B | 1.04B |
| Teacher, a GPU PC (training only) | 9B | 27B |

Every parameter in the brain is trainable. The inherited ones are the donor's layers,
copied in when a life begins and trained from then on. The life's brain has a body, so
the counts include the scene cortex, the motor cortex and bonds.

## What the map shows that the prose did not

The trace and the modules found these. They are in the JSON, and the pictures show them.

- **With an inherited language, the workspace is causal.** The donor's hybrid stack
  cannot read the future, so each of the 98 tokens attends only to those before it.
  The object slots come first, so they see none of the words, sounds, memory or self
  after them. The CLS is last and sees everything, so the readout integrates all of
  it. A grown workspace lets every token see every other.
- **`Brain.think` does not run metacognition.** The self-loop reads
  `outputs.get("language_logits")` before Broca's area has produced them, so it always
  gets none, and confidence stays at its default of 0.5 there. A conversation calls the
  self-loop with its own logits, so this applies to `think` only.
- **The thalamic relay reads 16 of the 24 interoceptive channels** (`sensor_dim` 16).
  These 8 never reach the relay:
  - parts and compute available;
  - the sense of disturbance;
  - the body's energy, rest, warmth, pain and health, which the world writes into the
    state.

  All 24 do reach the workspace, through the self's five tokens.
- **What is not on a moment's path.** These are trained, but nothing in a moment reads
  them:
  - the association cortex's word-to-object alignment, a training objective (the live
    view's `mindview.EDGES` draws an association → workspace edge the code does not
    have);
  - the cerebellum's slot-dynamics heads (33.6M);
  - the hippocampus's three recall heads (3 × 10.0M).
- **The presets' notes count different brains.**
  - `spark-donor`'s note says 3.99B. That is the brain without a body; the life's brain,
    with its body, is 4.08B.
  - `spark-max`'s note (8.06B) already counts the body.
  - `donor.parameter_table` leaves out speech's final norm, which `graft` copies. The
    map counts it as inherited.
- **What the meta device was told.** A meta tensor has no values, so a few questions
  are answered for it, and listed in the JSON:
  - a number read from one is 1 (the language gate is open);
  - a yes/no is no (no padding row is empty, no utterance has ended);
  - `unique` of the decoded frames returns them as they are;
  - the log-mel, which has no weights, is measured on the CPU.

  The tiny brain's real pass records the same connections, which is how a wrong answer
  would show.
