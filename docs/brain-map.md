# The brain's map: every region, its layers and matrices, and how they connect

<picture>
  <source media="(max-width: 700px) and (prefers-color-scheme: dark)" srcset="img/brain-anatomy-narrow-dark.svg">
  <source media="(max-width: 700px)" srcset="img/brain-anatomy-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="img/brain-anatomy-dark.svg">
  <img alt="The brain drawn as a human brain, in two views with the front to the left. From the side, the left hemisphere: the prefrontal cortex (the workspace), Broca's area (speaking), the motor cortex (acting), the auditory cortex (hearing), Wernicke's area (reading), the angular gyrus (association), the parietal cortex (felt agency, its body), the temporoparietal junction (self and other), the visual cortex, and the insula beneath the lateral sulcus (the felt state). Cut down the middle: the medial prefrontal cortex (the self-model), the anterior cingulate (metacognition, control), the posterior cingulate (the self's own cortex), the precuneus (the narrative), the paracentral lobule, the thalamus (relay, gain), the hypothalamus (drives), the brainstem, the cerebellum (prediction), the primary visual cortex, and, projected from off the midline, the basal ganglia (choosing), the hippocampus (memory) and the amygdala (what matters); its small nuclei, labelled together, are the VTA and substantia nigra (dopamine), the locus coeruleus (noradrenaline) and the basal forebrain (acetylcholine), each broadcasting as one fan. Outside the brain: the eyes and DINOv2 on the optic path to the visual cortex, the ears and Whisper's encoder to the auditory cortex, the mouth from Broca's area, the words it reads, and its world and measured state coming up the spinal cord and the action it sends going down it. The main pathways: the senses to the thalamus and the workspace; the workspace to memory, prediction, the self's regions, speaking and the motor cortex; memory to choosing, drives and the narrative; top-down gain onto the thalamus. Connections between the two views are short ticks, listed by name in a box beneath: the thalamus, brainstem and hippocampus to the prefrontal cortex, the insula with the cingulate, the thalamus and the nuclei. In a margin box, with no single place: inquiry, the scene cortex, its bonds, the connectome's night pathways, and the lexicon, life memory, the episodic store, event boundaries and curiosity." src="img/brain-anatomy-light.svg" width="100%">
</picture>

**The brain drawn as a human brain.** Every region of the map sits at the place in a human
brain it stands for, and every connection a moment makes is a line between them, drawn the way
tracts are. [`scripts/brain_anatomy_draw.py`](../scripts/brain_anatomy_draw.py) draws it from the
same JSON as the pictures below; its outlines are its own coordinates, from general anatomy.

- **Two views, front to the left**, side by side (on a narrow screen, one above the other).
  - The left hemisphere from the side. The insula, beneath the lateral sulcus, is a dashed
    outline.
  - The brain cut down the middle. The hippocampus, the amygdala and the basal ganglia lie off
    the midline, so they are projected onto the cut, dashed.
  - A region whose area shows in both views is drawn in both: the motor cortex and the visual
    cortex.
- **Outside the brain.**
  - The eyes, with DINOv2 on the optic path, which runs past the thalamus to the visual cortex.
  - The ears, with Whisper's encoder, below the temporal lobe.
  - The mouth, from Broca's area.
  - What it is given of its world and its body comes up the spinal cord, and the action it
    sends goes down it.
- **The lines.**
  - One line stands for all the tensors between two nodes. Its width is the numbers they carry
    each moment.
  - A line is drawn in the view where both its ends are. A connection between the views is a
    short tick at each end: one a region for what it sends there and one for what it gets, so
    a region has two at most. Where each goes is listed by name under "Between the two views".
  - A small nucleus's broadcasts are one fan: a trunk that branches to each region it reaches.
  - Colour, dash and the legend tell the kinds apart: onward from the senses, top-down, to
    action and speech, memory and loops, a neuromodulator's broadcast, and the pathways the
    night may grow (faint and dotted).
- **The labels.** Each region's name and job sit where no line runs: inside its patch when they
  fit, else at the nearest clear spot, with a leader line to it, as atlases set them. The small
  nuclei share one block in the margin, a leader from each entry to its nucleus.
- **The margin.** What has no single place is in a box beside the views, each with where its
  connections come from and go:
  - inquiry, the scene cortex and its bonds, whose area is "no single area";
  - the connectome;
  - the stores and processes the code keeps beside the brain: the lexicon, life memory, the
    episodic store, event boundaries, curiosity.
- **Where each thing is.** One table, `ANATOMY`, keyed by the map's keys. A region it does not
  name yet is placed by the anatomy its area names. `tests/test_brain_map.py` fails if a region
  has no place, a connection is not drawn once, two of its words overlap, or a label sits on a
  line.

```bash
python scripts/brain_map_draw.py anatomy        # redraw it from docs/img/brain-map.json
```

The pictures are read from the code, not drawn from a description of it.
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

  Both runs must record the same connections, and they do: 182 of them, between 136 pairs
  of nodes. They also build the workspace's sequence in the same order.
- **The JSON.** [`img/brain-map.json`](img/brain-map.json) holds all of it. The pictures,
  the four below and the human brain above, are drawn from that file by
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
  - The thalamus relays the measured state, all 24 channels, as one token. The brainstem
    makes one from telemetry, drives and age.
- **The thalamus's gain.** The frozen encoders cannot be modulated, so top-down
  attention sits at the relay. The last moment's memory, narrative and affect gain set
  a gain and shift on the slots and frames before they enter the workspace. The gain
  starts at the identity, and a first moment has no context, so nothing is changed then.
- **The workspace's sequence.** The workspace reads 98 tokens × 2048. The stack is causal,
  so each token sees only the tokens before it, and the order decides what each stream
  sees. A causal workspace takes the order `percepts-first` (`brain.config.WORKSPACE_ORDERS`;
  the reasons are in [developmental-brain.md](developmental-brain.md#the-workspaces-order)).
  A grown workspace is bidirectional, so it keeps the order it had:

  | Stream | Tokens | Sees |
  |---|---|---|
  | object slots | 12 | themselves |
  | audio, pooled from 25 | 16 | the slots |
  | scene: 16 things, its body, its last action | 18 | the slots and the sounds |
  | relay, brainstem | 1 each | everything it perceives |
  | words, pooled from 256 | 32 | everything it perceives, the objects and things they name among it |
  | memory: 8 recalled, 3 from its life memory, 1 narrative | 12 | what it perceives, and what was said |
  | self | 5 | all of it |
  | CLS | 1 | everything |

  The readout is the LayerNorm of the CLS. The workspace also returns each stream's span,
  and that is how the motor cortex finds the scene's tokens.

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
- **The self and prediction** (each part's job and its anatomy: [brain-anatomy.md](brain-anatomy.md)).
  - The cerebellum predicts the next workspace from memory. Its error against the next
    readout is surprise, one number, which goes to curiosity, the event boundaries and
    the locus coeruleus.
  - The self is regions of its own. After the workspace: the insula's felt vector, the
    amygdala's fast evaluation of the percepts, the temporoparietal junction's self and
    other, the parietal cortex's body and agency, and the anterior cingulate's control
    (to the striatum now, to the workspace next moment). The self cortex, 16 of the donor's
    layers, reads them with the workspace pooled to 16 tokens, memory and the narrative;
    the default mode predicts its own coming felt state and writes into the next moment's
    self tokens, the choice and speech's state.
  - After the moment, the self-loop: the parietal cortex's agency, the cingulate's
    metacognition (it reads the answer the moment gives: four numbers from Broca's logits)
    and its sense that something is off, dopamine's and noradrenaline's errors, the
    amygdala's appraisal, the locus coeruleus's exploration, and the insula's 24 channels
    that the next moment's self tokens, relay and nuclei read.
  - The nuclei read the felt state at the moment's start: dopamine sets a gain on the
    striatum's input, noradrenaline on each workspace stream, acetylcholine on the
    relayed senses; the basal ganglia's last choice gates the relay too.
- **Choosing and output.**
  - The basal ganglia read memory (2816), with the cingulate's control and the default
    mode added, which words it heard (its attention over Wernicke's area's word tokens,
    each against the sentence it came in) and dopamine's gain, and give logits for eight
    actions: attend, ask, consult, use_tool, read, replay, report, think.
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
  among 73 candidate pairs; none exists at birth. Each one is a LayerNorm, a down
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
| In the brain, on the Spark | 5.07B | 8.16B |
| of which inherited from the donor | 3.94B (78%) | 6.44B (79%) |
| of which grown | 1.13B | 1.72B |
| Frozen on a GPU PC: vision, hearing, speaker | 0.82B | 1.04B |
| Teacher, a GPU PC (training only) | 9B | 27B |

Every parameter in the brain is trainable. The inherited ones are the donor's layers,
copied in when a life begins and trained from then on. The life's brain has a body, so
the counts include the scene cortex, the motor cortex and bonds.

## What the map found, and what was done

The trace and the modules found these. The JSON and the pictures now show the code as it
was fixed. A test holds each fix.

- **The workspace's order.** With an inherited language the workspace is causal. Its
  12 Gated DeltaNet layers cannot read the future, and its 4 attention layers were
  trained causal. The old order was slots, audio, words, memory, self, scene, relay,
  brainstem, CLS. In it, the self's 5 tokens could not see the scene, the relay or the
  brainstem, and the words could not see the scene's things.
  - **Fix:** in a causal workspace, percepts first, then the words, memory, the self and
    the CLS (the table above). A grown workspace sees everything in any order and keeps
    its own.
  - **Measured on the tiny brain, by gradient:** the self's tokens now depend on the
    scene, the relay and the brainstem. Before, their dependence on each was exactly 0.
  - **Attention, untrained:** in the attention block, the words still attend to the
    object slots (38% of their attention before, 21% now), and now also to the scene's
    things (35%, where before they put none).
  - **Checkpoints:** a brain saved in the old order keeps it (`legacy`), and that is said
    when it loads.
  - **Tests:** `tests/test_regions.py`.
- **`Brain.think` ran no metacognition.**
  - **The fault:** its self-loop read `language_logits` before Broca's area had written
    them, so it got none, and confidence stayed at its default of 0.5.
  - **Fix:** Broca now writes first. Metacognition reads this moment's answer, or, when
    it does not speak, its own attempt at the words it perceived. That is what training
    and a conversation read. With no words at all, confidence is neutral, as in training
    before language.
  - **Who was affected:** `think` runs only in the body-change continuity check (which
    compared no confidence), in this map, and in tests. The living being's moments go
    through `InteractionSession.perceive`, which already judged its own answer. So its
    confidence always moved, and its affect, its Mind's choosing and the `/mind` page
    read the real value.
  - **Tests:** `tests/test_integration_whole_brain.py`.
- **The thalamic relay read 16 of the 24 interoceptive channels.** It dropped parts and
  compute available, the sense of disturbance, and the five body channels the world
  writes.
  - **Fix:** `sensor_dim` is 24, and the thalamus refuses a narrower relay. The 8 new
    columns start at zero, as the self's appended channels do. So a new brain's relay
    starts as the 16-wide one did, and every other region draws exactly what it drew
    before. Those channels are never all zero, so their columns learn.
  - **Checkpoints:** a checkpoint made at 16 is widened when it is read, and that is said.
    Its 16 columns are carried over and the 8 new ones start at zero, so it relays
    exactly what it did before.
  - **Tests:** `tests/test_regions.py`.
- **What is not on a moment's path.** These are trained, but nothing in a moment reads
  them:
  - the association cortex's word-to-object binding;
  - the cerebellum's slot-dynamics heads (33.6M);
  - the hippocampus's three recall heads (3 × 10.0M).

  Each is kept as an auxiliary objective, because its gradient shapes what a moment does
  read:
  - the grounding loss reaches the reading cortex and the visual cortex (mean |gradient|
    per parameter 0.064 and 0.0058 on the tiny brain, against 0.018 in the association
    cortex itself);
  - slot dynamics reach the slots;
  - recall reaches the memory trace and the workspace.

  The association cortex's binding was not fed back into the workspace. Its grounded
  words are a softmax-weighted mixture of the slots, so a token of them would add no
  information the workspace lacks: in the new order the words already attend to the
  slots in every layer. It would also add a stream that neither the introspection test
  nor the thalamic gain covers.

  `tests/test_dead_parameters.py` holds that each of these objectives reaches the
  shared parts. The live page's `mindview.EDGES` drew association → workspace, reading
  → thalamus, workspace → choosing and workspace → asking. The code has none of them.
  It now draws the connections this map traces between its regions, plus the two that
  only a conversation's loop makes (`tests/test_interfaces_mind.py`).
- **The presets' notes.**
  - `spark-donor`'s note said 3.99B, which is the brain without a body. A life's brain
    has a body and is 4.08B; the note now says so.
  - `donor.parameter_table` now counts speech's final norm, which `graft` copies.
- **What the meta device was told.** A meta tensor has no values, so a few questions
  are answered for it, and listed in the JSON:
  - a number read from one is 1 (the language gate is open);
  - a yes/no is no (no padding row is empty, no utterance has ended);
  - `unique` of the decoded frames returns them as they are;
  - the log-mel, which has no weights, is measured on the CPU.

  The tiny brain's real pass records the same connections, which is how a wrong answer
  would show.
