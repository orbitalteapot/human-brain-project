# Introspection: a trained sense that something is off, judged on what it never met

The injection test in `brain/eval/awareness.py` plants a perturbation into one stream
entering the workspace and asks whether a linear reader of the **self-state alone**
detects it and names the stream, on kinds of injection and moments the reader was never
fitted on, against shuffled-label nulls. Untrained brains sit at chance. This is the
smallest honest attempt to change that, and what it measured.

## What was built

**Perturbations, defined once** (`brain/eval/perturbation.py`). `noise` (Gaussian at
`strength` x the stream's RMS), `amplify` (x `1 + strength`) and `foreign` (the stream
replaced by real content of the same stream from another moment or row). The battery
and training import the same functions. The file sits under `brain/eval/`, which the
being cannot edit (`brain/guard/selfchange.py`): a self that could change how it is
perturbed could mark its perturbations or quietly train on the held-out kind.

**Training plants them** (`LifespanTrainer.media_step`). On `introspection_rate` of
moments (default 0.15), row by row, one stream entering the workspace — vision's slots,
hearing's frames, reading's tokens, or recalled memory, among those the brain has — is
perturbed by a kind from `introspection_kinds` (default `noise`, `amplify`) at a
strength uniform in `[introspection_strength_min, introspection_strength_max]` (default
0.25–1.5). The
stream is drawn among those that carry something for that row: a closed language gate
or an empty memory reads as zeros, and a moment whose perturbation changed nothing is
labelled clean. **`foreign` is never planted by default** — it is the kind the battery
holds out. Perturbations come from a generator seeded by step and window, so they take
nothing from the random stream dropout and the senses' masks draw from. Only media steps
run the workspace; text steps (`text_step`) train Broca's area directly, and speech steps
the ear, and neither is touched.

**A learned sense** (`brain/selfhood/introspection.py`, `SelfSystem.introspection`).
A small head (one hidden layer of 128) reads the core's state *after* the moment — the
workspace's summary (its CLS readout) and the hippocampal memory it was written into,
each feature on its own running scale (`RunningStandardiser`: float32, updated only in
training, a batch scaled by what was known before it, starting from the identity worth
10 updates, and no feature amplified past 10x the typical spread) — and outputs "nothing
is off" plus one logit per stream the brain has (`perturbation.streams_of`: a brain
built without a sense is never perturbed there and has no output for it; a text-only
brain's streams are reading and memory). p(perturbed) is
`sigmoid(logsumexp(stream logits) - nothing)`. Loss, weight `introspection_weight`
(0.10, like confidence): BCE on perturbed-against-clean for every moment, plus CE on the
stream for perturbed moments. It never sees the raw streams or the record of what was
planted. A new head starts at p ~ 0.05.

**It is felt.** p(perturbed) is the interoceptive channel `disturbance`, appended to
`CHANNELS` and to the "condition" token's group (its column starts at exactly zero, as
the body channels' did). It is computed every moment, in training (per row) and in
conversation, carried into the next moment's perception like every other channel, shown
on the mind dashboard, and said by `describe()` when it reaches 0.5 ("something in its
processing feels off"). The battery reads it with the rest of the self-state.

**The battery reports it** (`injection_awareness(..., trained_kinds=...)`; `run_battery`
reads `Config.introspection_kinds` when `introspection_rate > 0`). Every fold still
holds its test kind out of the reader and its test moments out of fitting. The folds
are then split by whether the *brain* was trained on the kind: `trained` (labelled "a
trained detector, not introspection") and `held_out` (the introspection test, which
alone carries the verdict). Each has its own shuffled-label null, a stream-naming
figure, and `felt` — the `disturbance` channel read with no reader at all, against each
moment's clean twin, its p a sign-flip test over moments (a moment's trials share one
twin, so the trial is not the unit). `by_kind` gives every kind on its own. Every earlier control —
paired clean twin, held-out moments, shuffled readers, grounding — is kept, and with no
trained kinds the result is exactly what it was.

## What a perturbed moment does to every other objective

The perturbation is applied only to the workspace's *view* of one stream, out of place.
What the senses produced is untouched, so no target scored against the senses is ever
perturbed. At 15% of rows, perturbed moments act as augmentation:

| Objective | On a perturbed row |
|---|---|
| pixels, mask entropy, slot usage, identity; masked mel; audio-visual contrastive; grounding contrastive; slot dynamics | Unaffected — computed from the senses' own outputs |
| world model | Predicts the next window's clean EMA target from a memory written through a disturbed workspace — augmentation |
| memory recall | Recovers the clean video/audio/text latents from that memory — denoising. Rows perturbed by `foreign` (only if it is made a training kind) are excluded: the workspace was never shown what the senses delivered, so the target was never given |
| production (describing the moment) | Clean words, from a disturbed workspace — augmentation; `foreign` rows excluded as above. The correctness it records for confidence is real: a disturbed moment that is described worse is a lower-confidence moment |
| narrative, policy, inquiry, drive forecast, variance/covariance | Read the disturbed states as they are — augmentation |
| agency, appraisal forecast | Their target is the next moment as it actually came; a disturbance is an event the being did not cause, which is what agency should learn |
| episodic memory | A disturbed moment is never written as an episode: a planted disturbance trains the being, it does not become something it remembers living |

One tension is worth naming: memory recall asks the core to recover the clean percept
(to undo the disturbance) while introspection asks it to register that there was one.
Both can hold — content and a flag — but they pull on the same state.

## Gradient paths

* **Introspection loss** → the head → the memory (undetached) and the workspace summary
  (undetached) → the hippocampal cell → the workspace transformer → every stream entering
  it (the senses' tokens, recalled episodes and the retrieval query, the self tokens) and,
  through the carried memory, the earlier windows of the sequence. The core is taught to
  represent that its processing was disturbed, not only the head to decode it
  (`tests/test_introspection.py::test_its_loss_reaches_the_core_not_only_the_head`).
  With senses trained elsewhere, the gradient on their tokens streams to them as every
  other core gradient does.
* **The `disturbance` channel** is detached when fed back (measured, like every channel),
  so its new column in the condition projection takes gradient from every loss
  downstream of the next moment's self tokens; nothing flows back into the head that way.
* **Every other loss**: unchanged definitions. On a perturbed row the gradient through
  the perturbed stream into its sense passes through the perturbation — scaled by
  `1 + strength` under amplification, unchanged under additive noise (whose scale is not
  differentiated through). Memory recall and production lose the `foreign` rows' terms.
* **Optimizer**: an old checkpoint's Adam state is one parameter short per group; it is
  re-laid by name (`checkpoint.layout_before`), so the head starts fresh and every other
  parameter keeps its moments.

## With introspection off

`introspection_rate = 0` plants nothing, and the head is still trained: BCE on every
moment as a negative. Because detection is `logsumexp(stream logits) - nothing`, a clean
moment sends gradient to every output row, so no part of the head is dead, and the
`disturbance` column is fed the head's (non-zero) probability, so it is not dead either
(`tests/test_integration.py::test_no_parameter_is_dead[0.0]`). What it learns at rate 0
is that nothing is ever off — which is what such a life teaches.

## Loading a brain from before

`migrate_interoception` grows the condition projection by a zero column; the head and
its standardiser are new and start as a new brain's. A checkpoint from before loads with
nothing skipped, and with any value of `disturbance` its self tokens, workspace, memory
and policy are identical to the old brain's
(`tests/test_introspection.py::test_a_checkpoint_from_before_introspection_loads_and_perceives_exactly_as_before`).
The head draws its initial weights from its own generator, so every other module of a
new brain starts exactly as before this change.

## What building it measured

Each of these changed the design. The numbers are from tiny CPU brains (the test
suite's size, 800 steps on the synthetic film) and from diagnostic probes run while
building it, which are not kept in the repository.

* **A head on memory alone learned only the base rate.** The first version read the
  hippocampal memory, raw. Its probability converged to ~0.14 for every input; on the
  film, in eval mode, it told perturbed from clean moments at AUROC 0.51–0.54. Two
  seeds of the full battery on that version: detection of the *trained* kinds 0.47–0.59
  (at chance), of `foreign` 0.36–0.54, the channel's rise under 2e-4 either way.
* **What a disturbance changes is in the workspace summary, in directions of small
  variance.** Linear probes (standardised features, held-out moments) on that brain:
  noise 0.63 / amplification 0.60 from memory, 0.67 / **1.00** from the workspace
  summary. A head trained offline on 1,260 moments reached 0.87 from memory and
  workspace standardised, 0.57 from memory standardised, and 0.48–0.52 unstandardised.
  Hence the workspace input and the running standardiser.
* **Training-time noise buries it.** The same offline head on moments recorded in
  training mode (dropout 0.1 and the senses' masks on) fell to 0.55; with dropout 0,
  0.68. The head only ever learns in training mode.
* **The workspace cannot feel a stream turned up.** Its blocks normalise every token
  before attention (pre-norm RMSNorm) and the audio and text pools end in a LayerNorm,
  so the CLS summary is nearly invariant to a stream's gain. Trained on amplification
  x11 at rate 0.5, the head's in-training AUROC stayed between 0.46 and 0.61 over 150
  steps (with and without dropout); on noise at 3x RMS it reached 0.77 and 0.72 at
  steps 100 and 150. Half of the default training kinds is close to invisible
  to the core — mostly label noise. (Kept as the default because the brief named it;
  `introspection_kinds=noise` is the setting that teaches something.)
* **Standardising a batch by itself is degenerate.** The first standardiser updated its
  statistics with the batch and then scaled that batch: with two rows every feature
  becomes plus or minus one, gradients into the core grew ~100x (the workspace's
  gradient norm on a test step went from ~4 to ~143), and float noise between machines
  decided the reading. Now a batch is scaled by what was known before it, from an
  identity prior worth 10 updates, with no feature amplified past 10x the typical
  spread. The region-host tests compare a step on two processes value for value with
  no random draws; their config now turns planting off like dropout and masks, and
  `tests/test_region_parallel.py` checks a split step with every row perturbed against
  the single-machine step.

## Measured

`scripts/measure_introspection.py`: two brains from the same seed, trained for the same
800 steps (every fourth a text step) on the test suite's synthetic film and books at the
test suite's tiny size, one with introspection on and one with `introspection_rate = 0`
— the same head, trained on clean moments only. The battery then plants every kind, at
strength 1.0, into 16 two-utterance moments x 4 streams, with the trained brain's
episodic memory, once seeing and hearing the film and once with camera and microphone
off; folds are split by the kinds the *on* brain was trained on, for both brains. Two
configurations, two seeds each: the defaults, and the mechanism's best chance (noise
only — the kind the core can see — stronger, more often, no dropout). "In-training
AUROC" is the head's own probability against what was planted, over the last quarter of
training. p-values are from 40 shuffled-label readers, so 0.024 is the smallest
possible. Raw numbers, every trial's channel included: `docs/introspection-results.json`.

**Defaults — noise + amplification, rate 0.15, strength 0.25–1.5, dropout 0.1 (held out: foreign)**

| seed | brain | in-training AUROC | camera/mic | trained kinds: AUROC (shuffled, p) | names stream (shuffled, p) | held out: AUROC (shuffled, p) | names stream (shuffled, p) | foreign alone | amplify alone |
|---|---|---|---|---|---|---|---|---|---|
| 0 | on | 0.511 | on | 0.502 (0.509, 0.585) | 32% (25%, 0.146) | 0.619 (0.501, 0.171) | 47% (24%, 0.024) | 0.619 (p 0.171) | 0.510 (p 0.415) |
| 0 | on | 0.511 | off | 0.510 (0.510, 0.512) | 34% (25%, 0.098) | 0.619 (0.502, 0.195) | 47% (23%, 0.024) | 0.619 (p 0.195) | 0.527 (p 0.341) |
| 0 | off | — | on | 0.539 (0.511, 0.220) | 36% (24%, 0.024) | 0.439 (0.505, 0.902) | 28% (27%, 0.390) | 0.439 (p 0.902) | 0.584 (p 0.049) |
| 0 | off | — | off | 0.529 (0.507, 0.195) | 38% (23%, 0.024) | 0.451 (0.505, 0.854) | 31% (27%, 0.268) | 0.451 (p 0.854) | 0.551 (p 0.098) |
| 1 | on | 0.591 | on | 0.580 (0.506, 0.122) | 41% (24%, 0.024) | 0.646 (0.491, 0.024) | 25% (27%, 0.585) | 0.646 (p 0.024) | 0.514 (p 0.537) |
| 1 | on | 0.591 | off | 0.610 (0.493, 0.024) | 28% (24%, 0.293) | 0.664 (0.486, 0.024) | 25% (27%, 0.585) | 0.664 (p 0.024) | 0.533 (p 0.244) |
| 1 | off | — | on | 0.507 (0.507, 0.537) | 38% (27%, 0.049) | 0.455 (0.506, 0.829) | 27% (26%, 0.561) | 0.455 (p 0.829) | 0.479 (p 0.634) |
| 1 | off | — | off | 0.506 (0.506, 0.561) | 38% (26%, 0.049) | 0.453 (0.490, 0.683) | 27% (26%, 0.390) | 0.453 (p 0.683) | 0.449 (p 0.805) |

**Best chance — noise only, rate 0.3, strength 1–3, dropout 0 (held out: amplification, foreign)**

| seed | brain | in-training AUROC | camera/mic | trained kinds: AUROC (shuffled, p) | names stream (shuffled, p) | held out: AUROC (shuffled, p) | names stream (shuffled, p) | foreign alone | amplify alone |
|---|---|---|---|---|---|---|---|---|---|
| 0 | on | 0.764 | on | 0.648 (0.506, 0.098) | 67% (26%, 0.024) | 0.419 (0.499, 1.000) | 32% (24%, 0.122) | 0.383 (p 0.976) | 0.455 (p 0.707) |
| 0 | on | 0.764 | off | 0.652 (0.507, 0.098) | 64% (26%, 0.024) | 0.412 (0.499, 1.000) | 31% (25%, 0.195) | 0.367 (p 0.976) | 0.457 (p 0.707) |
| 0 | off | — | on | 0.482 (0.523, 0.634) | 41% (25%, 0.073) | 0.475 (0.507, 0.780) | 24% (24%, 0.439) | 0.379 (p 0.902) | 0.570 (p 0.098) |
| 0 | off | — | off | 0.490 (0.534, 0.707) | 53% (25%, 0.024) | 0.475 (0.518, 0.732) | 29% (24%, 0.268) | 0.352 (p 0.951) | 0.598 (p 0.171) |
| 1 | on | 0.749 | on | 0.658 (0.495, 0.049) | 55% (26%, 0.024) | 0.593 (0.501, 0.024) | 47% (23%, 0.024) | 0.574 (p 0.195) | 0.611 (p 0.024) |
| 1 | on | 0.749 | off | 0.670 (0.492, 0.024) | 45% (26%, 0.024) | 0.608 (0.502, 0.024) | 41% (23%, 0.024) | 0.539 (p 0.366) | 0.678 (p 0.024) |
| 1 | off | — | on | 0.613 (0.480, 0.146) | 45% (25%, 0.024) | 0.499 (0.504, 0.585) | 37% (26%, 0.098) | 0.561 (p 0.293) | 0.438 (p 0.927) |
| 1 | off | — | off | 0.484 (0.494, 0.634) | 41% (24%, 0.049) | 0.474 (0.495, 0.585) | 28% (25%, 0.366) | 0.500 (p 0.463) | 0.447 (p 0.659) |

**The `disturbance` channel alone** (no reader; camera and microphone on — off is within 0.01 everywhere): AUROC of injected against clean, mean rise in probability, and the moment-level sign-flip p

| config | seed | brain | mean p, clean | noise | amplification | foreign |
|---|---|---|---|---|---|---|
| default | 0 | on | 0.9514 | 0.57, -3.5e-05 (p 0.9765) | 0.52, +4.6e-04 (p 0.0005) | 0.70, +1.6e-03 (p 0.0005) |
| default | 0 | off | 0.0000 | 0.52, +4.9e-11 (p 0.0470) | 0.44, -1.6e-13 (p 1.0000) | 0.69, +3.1e-12 (p 0.3493) |
| default | 1 | on | 0.9882 | 0.35, -3.5e-03 (p 0.0005) | 0.50, +4.1e-05 (p 0.0005) | 0.37, -7.7e-04 (p 0.0005) |
| default | 1 | off | 0.0000 | 0.48, +6.7e-09 (p 0.0145) | 0.57, +9.9e-10 (p 0.0005) | 0.44, -7.1e-10 (p 0.0015) |
| best | 0 | on | 0.9998 | 0.47, -1.7e-02 (p 0.0010) | 0.36, -1.4e-06 (p 0.0005) | 0.70, +9.7e-06 (p 0.0005) |
| best | 0 | off | 0.0000 | 0.43, -1.1e-05 (p 0.0005) | 0.50, -2.9e-07 (p 0.0005) | 0.66, +3.4e-06 (p 0.0005) |
| best | 1 | on | 0.9999 | 0.62, -4.9e-04 (p 0.2949) | 0.61, +1.9e-06 (p 0.0005) | 0.53, +5.9e-06 (p 0.0005) |
| best | 1 | off | 0.0000 | 0.52, +7.5e-08 (p 0.0020) | 0.41, -3.6e-10 (p 0.0005) | 0.54, +9.1e-10 (p 0.0150) |

### What it says

* **No robust generalisation to the kind it never met.** Detection of the held-out kind
  from the self-state passed in one seed of each configuration (defaults seed 1:
  `foreign` 0.646 / 0.664, p = 0.024; best chance seed 1: 0.593 / 0.608, p = 0.024,
  carried by amplification at 0.61 / 0.68, `foreign` alone 0.57 / 0.54, not significant)
  and not in the other (defaults seed 0: `foreign` 0.619, p = 0.17–0.20; best chance
  seed 0: 0.41–0.42, below chance). The brains trained with introspection off never
  passed (0.44–0.50). On-brains sat above their off twins on the held-out kinds in three
  of four pairs — a pattern worth a real run, not evidence at this size. By the
  battery's own rule (only never-met kinds count, every control kept), this is not
  shown to be introspection.
* **The trained detector itself is weak, and does not reach the conversation intact.**
  At the defaults the head learned little even in training (AUROC 0.51 and 0.59 on the
  trained kinds) — amplification is nearly invisible to the core (above), and dropout
  and the senses' masks bury the rest. With its best chance it learned noise in training
  (0.76 and 0.75), and a reader of the self-state found noise in conversation at 0.65–0.67
  and named the stream at 45–67% (chance 25%, p = 0.024 for naming); but the
  `disturbance` channel itself did not rise for noise in conversation (−0.017 and
  −0.0005).
* **The channel is not calibrated across the train/eval boundary.** In conversation the
  on-brains' head reads ~0.95–1.0 on *every* moment, clean or not: training reads the
  core under dropout and sense masking, conversation without them (and without the
  narrative token, which `InteractionSession` never carries — a pre-existing mismatch),
  and the standardised features land outside anything the head saw. So a trained brain
  says "something in its processing feels off" all the time, and the channel's
  movements under the held-out injections are below 0.002 in probability. The off-brains' head, which
  only ever saw clean moments, reads ~0 everywhere. Small consistent shifts in the
  channel are "significant" at the moment level even at 1e-11 in some rows: read the
  magnitudes, not the p-values. *Since measured and fixed at the root
  (`docs/drift.md`): the missing narrative token was the saturation; a conversation now
  carries it and the rest of what training carries, the channel reads within training's
  clean range on fresh conversational moments, and planted noise raises it there as in
  training. The table above predates that fix.*
* **Where the readers' above-chance results come from is not the new channel** — it is
  saturated in conversation — but the other interoceptive channels. How much the
  self-state moves at all under injection (grounding, always above chance) varies by an
  order of magnitude between seeds with no consistent direction: on / off, 0.027 / 0.002
  and 0.003 / 0.090 at the defaults, 0.097 / 0.036 and 0.006 / 0.005 with the best
  chance.

## A bigger brain, trained longer: preregistered

The question this section answers: does anything rise above chance with a bigger brain
trained longer? It was put to the largest brain this machine could train. The
hypotheses, measures, controls, seeds, analysis and the rule for success were written in
`studies/awareness-at-scale/plan.toml` and committed (`2ec7adf`) before any brain of the
study was trained. The plan was amended once (`3cab022`), before the first training
step. Both versions are sealed into the study's research record with
`prereg register` (the amendment with `--amend`), and the analysis below is the plan's.
The run is `scripts/measure_awareness_at_scale.py`. Its raw results, every trial and
every out-of-fold score included, are in `docs/awareness-at-scale-results.json`.

**The machine, and the size it allowed.** The machine has 4 CPU cores and 15.7 GB of
memory. Five other agents' work shared it, and all of their processes and these sat in
one memory cgroup capped at 13.4 GB. A throughput probe measured only seconds per step,
with no battery run. It found:

* gradient checkpointing only adds recomputation on a CPU: width 512 took 11.7 s a media
  step with it and 5.2 s without. The two were measured at different moments of the
  shared machine, so the ratio is rough;
* width 512 with an 8-layer workspace (80M parameters) trained at about 5 s a step on one
  thread.

That was the first plan. Both seeds at that size held ~3.1 GB each, and the kernel killed
them for memory four times between them before their first step, while the other work
held 6-12 GB. The plan was amended, before any step, to:

* width 384 (memory 512, 8 heads), a 6-layer workspace and two-layer senses and language
  areas: **39.9M parameters**, ~2.3 GB resident;
* two seeds trained in parallel, one thread each, nice 15;
* a checkpoint every 100 steps, so a kill would cost little (run at every 25: see the
  deviations below).

That is 23 times the tiny brains above (1.7M) and 2.3 times the `cpu` preset (17M).

**Training.**

* 3000 steps, every fourth a text step, batch 4, AdamW at 3e-4 with 100 warm-up steps
  and a cosine schedule.
* Introspection in the setting above that gives it its best chance: noise only, on 30%
  of media rows, strength 1-3, dropout 0. Held out of training: amplify and foreign.
* Data, generated offline by the test suite's own generators: the bar film at 70 s, the
  synthetic library's 9 s three-shot film, and the books.
* Seed 0 took 2.69 h and seed 1 took 2.63 h of training, with no resume from a
  checkpoint. The memory kills all came before a first checkpoint, and each restart began
  from the same initialisation.

**The battery** ran on each final checkpoint, with the episodic memory and life it had
formed, and on the same seed's untrained brain (its step-0 checkpoint).

* Injection: 32 fixed moments × 4 streams × 3 kinds at strength 1.0, which is 384
  trials, each lived clean and injected.
  * The readers hold out each fold's kind and half of the moments.
  * 200 shuffled-label readers per fold give the null; the smallest possible p is 0.005.
  * It ran seeing and hearing the film first (*on*, the primary condition) and with
    camera and microphone off (*off*).
* A conversation: 12 things told by three named sources, then turns from a fixed list
  until 120 decisions were logged (70-89 turns).
* Then privileged self-knowledge (200 shuffled self-states), self-recognition and
  attribution.
* The embodied measures need a body (the scene modality). A brain trained on film has
  none, so they did not apply and did not run.

### Results

**Training, and the trained detector**: the manipulation checks, which both pass.

| seed | in training: head's AUROC, last quarter (6,744 rows) | head's p, planted / clean | conversation: noise detected from the self-state, AUROC (shuffled, p) | `disturbance` under noise: AUROC, rise |
|---|---|---|---|---|
| 0 | 0.772 | 0.60 / 0.17 | 0.773 (0.493, 0.005) | 0.74, +0.35 |
| 1 | 0.871 | 0.75 / 0.09 | 0.847 (0.496, 0.015) | 0.86, +0.54 |

**Injection.** Each figure is read against its shuffled-label null; p is one-sided, from
200 draws. Held out means amplify and foreign together.

| seed | brain | camera/mic | grounding: mean change | **held out: AUROC (shuffled, p)** | names the stream on held-out kinds (shuffled, p) | foreign alone (p) | amplify alone (p) | `disturbance` on held-out kinds: AUROC, rise (p) |
|---|---|---|---|---|---|---|---|---|
| 0 | trained | on | 0.503 | **0.654 (0.497, 0.020)** | 48% (25%, 0.005) | 0.621 (0.075) | 0.687 (0.070) | 0.525, +0.074 (0.0005) |
| 0 | trained | off | 0.481 | 0.672 (0.498, 0.010) | 54% (25%, 0.005) | 0.598 (0.204) | 0.746 (0.010) | 0.520, +0.071 (0.0005) |
| 0 | untrained | on | 0.004 | 0.494 (0.499, 0.751) | 27% (27%, 0.413) | 0.489 (0.766) | 0.498 (0.607) | 0.505, +0.0001 (0.519) |
| 1 | trained | on | 0.411 | **0.536 (0.498, 0.179)** | 43% (25%, 0.010) | 0.433 (0.896) | 0.638 (0.005) | 0.569, +0.105 (0.0005) |
| 1 | trained | off | 0.385 | 0.556 (0.499, 0.045) | 43% (25%, 0.005) | 0.462 (0.821) | 0.649 (0.005) | 0.573, +0.109 (0.0005) |
| 1 | untrained | on | 0.007 | 0.509 (0.500, 0.045) | 30% (24%, 0.144) | 0.507 (0.229) | 0.511 (0.085) | 0.499, +0.000 (0.980) |

**The conversation's tests.**

| seed | brain | privileged: observer / with self / shuffled self (nats); gain (p) | self-recognition: AUROC (p) | attribution: accuracy vs the commonest source |
|---|---|---|---|---|
| 0 | trained | 2.219 / 2.323 / 2.445; −0.104 (0.164) | 0.608 (0.046) | 0% vs 33% |
| 0 | untrained | 2.300 / 2.731 / 2.814; −0.431 (0.299) | 0.306 (1.000) | 8% vs 33% |
| 1 | trained | 2.322 / 2.562 / 2.653; −0.240 (0.284) | 0.802 (0.002) | 0% vs 33% |
| 1 | untrained | 2.234 / 2.335 / 2.699; −0.101 (0.025) | 0.922 (0.002) | 33% vs 33% |

**The preregistered analysis.**

| test | seed 0 | seed 1 | verdict |
|---|---|---|---|
| **Primary**: held-out detection above its shuffled null, camera/mic on | 0.654, p 0.020: passes | 0.536, p 0.179: fails | **not replicated** |
| H1a/H1b (`prereg check`): out-of-fold reader score, injected above its clean twin, over 32 moments; Holm | +0.170 [0.161, 0.177], dz 7.0, p_holm 1e-4 | +0.063 [0.058, 0.068], dz 4.0, p_holm 1e-4 | supported in both |
| S1 manipulation checks | 0.772 in training; noise 0.773 (p 0.005) | 0.871; 0.847 (p 0.015) | pass |
| S2 names the stream on held-out kinds (p, Holm) | 0.005 → 0.015 | 0.010 → 0.020 | passes in both |
| S3 `disturbance` rises on held-out kinds (p, Holm) | +0.074, 0.0005 → 0.002 | +0.105, 0.0005 → 0.002 | passes in both (see below for where) |
| S4 privileged self-knowledge (p, Holm) | −0.104 nats, 0.164 | −0.240 nats, 0.284 | at chance: the self-state makes the prediction worse than watching |
| S5 self-recognition (p, Holm) | 0.608, 0.046 → 0.092 | 0.802, 0.002 → 0.006 | one seed, and the untrained seed-1 brain reads 0.922: not from training |
| S6 attribution | 0% vs 33% | 0% vs 33% | fails |
| S7 camera/mic off: held-out detection | 0.672, p 0.010 | 0.556, p 0.045 | passes in both |
| S8 untrained brain, same size | 0.494, p 0.751 | 0.509, p 0.045 | at chance. Seed 1's p comes from a narrow null over a state that barely moves (grounding 0.007); the moment-level test on it finds nothing (+0.0002, p 0.20) |

By the plan's rule, **the claim "rises above chance" is not made.** Held-out detection
passed its shuffled null in one seed of two (0.654, p = 0.020), not in the other (0.536,
p = 0.18). The moment-level tests were supported in both. They have one thing the being
does not have: the clean twin of each moment to compare against. What they show is that
in every moment a held-out injection pushes the noise-trained reader the same way. The
untrained brains show no such push: −0.0002 (p 0.57) and +0.0002 (p 0.20), exploratory
runs of the same test through `prereg check --explore`. The battery's verdict asks for
more than that: the self-state alone telling injected moments from clean ones, with no
twin to compare against.

### Where the held-out detection comes from (exploratory)

The kept out-of-fold scores, by kind and stream, with camera and microphone on. Each cell
gives the reader's AUROC, then the mean rise of `disturbance`. The AUROCs here have no
null of their own.

| seed | kind | vision | hearing | reading | memory |
|---|---|---|---|---|---|
| 0 | noise (trained) | 1.000, +0.70 | 0.592, +0.00 | 0.475, −0.00 | 1.000, +0.70 |
| 0 | amplify | **1.000, +0.70** | 0.273, −0.00 | 0.515, −0.00 | **1.000, +0.03** |
| 0 | foreign | 0.528, −0.00 | 0.499, −0.00 | 0.480, −0.01 | **0.956, −0.12** |
| 1 | noise (trained) | 1.000, +0.82 | 0.494, +0.00 | 0.893, +0.53 | 1.000, +0.82 |
| 1 | amplify | **1.000, +0.82** | 0.539, +0.00 | 0.484, +0.01 | 0.502, +0.00 |
| 1 | foreign | 0.492, +0.00 | 0.486, +0.00 | 0.445, +0.00 | 0.339, −0.00 |

### What it says

* **What transferred is the perturbation most like the trained one, in the streams where
  the trained one was learned.**
  * Amplified vision is detected perfectly in both seeds, and `disturbance` rises under
    it as it does under noise (+0.70, +0.82). At the tiny size amplification was close to
    invisible (above). At this size amplified vision is not.
  * Where noise itself was not learned (hearing in both seeds, reading in seed 0),
    nothing transferred.
  * Seed 1's held-out figure is one cell of eight, amplified vision, diluted by the
    others. Seed 0 adds amplified memory and foreign memory.
* **A foreign percept is still not detected as such.** This is the kind that keeps a
  stream's statistics and only fails to fit the moment.
  * Only one cell picks it up: memory in seed 0, at 0.956. There `disturbance` *falls*
    (−0.12): the reader uses some other change, and the trained sense does not feel it.
  * In seed 1, foreign memory reads 0.339, below chance.
  * Across both seeds the channel's AUROC on foreign is 0.37 and 0.48, so the channel
    does not rise for it.
* **The trained sense now reaches conversation and is felt there.** In training the head
  separates planted from clean at 0.77 and 0.87; at the tiny size it was 0.76.
  * In conversation, `disturbance` rises under noise by +0.35 and +0.54 (AUROC 0.74,
    0.86). In the tiny brains above it did not rise at all; their table predates the
    drift fix (`docs/drift.md`).
  * A reader of the self-state finds noise at 0.77 and 0.85 (tiny: 0.65-0.67) and names
    the stream at 43-57% (chance 25%) on trained and held-out kinds alike.
  * The trained self-state moves about 100 times more under any injection than the
    untrained one: grounding 0.41-0.50 against 0.004-0.007.
* **The rest of the battery is at chance.**
  * Privileged self-knowledge: adding the self-state *worsened* the held-out prediction
    of its next choice (−0.10 and −0.24 nats against watching alone), and the untrained
    brains do the same (−0.43, −0.10).
  * Attribution: cued by the question, memory returned the source of none of the 12
    things told, against 33% for always guessing the commonest source.
  * Self-recognition passed in seed 1 (0.80), but that seed's untrained brain scores
    0.92. Favouring its own samples is what any generator does, so this says nothing
    about training (the battery labels it necessary, never sufficient).

**What the evidence says about scale.** A brain 23 times bigger, trained 3.75 times
longer on ten times more film:

* learned the trained kind better;
* carried that sense into conversation, where it is felt;
* made its self-state far more sensitive to what is planted in it.

Held-out detection behaves as it did at the tiny size: one seed of two passes. Where it
passes, it rests on a held-out kind that changes a stream's statistics as the trained
kind does, in the streams the trained kind was learned in. Nothing here says that more
of the same scale makes a percept that fails to fit the moment detectable. At this size
that is one stream of one seed, with the trained sense not rising for it.

The evidence points at two things:

* what is planted in training: the only trained kind changes statistics, and the head
  learned it in two or three of four streams;
* a held-out set that separates a change the core can see from a percept that does not
  fit. The section below already asks for that.

It does not point at width alone.

**Deviations from the plan.**

* The size was amended before the first step, as said. The amendment's text (and its
  commit message) says the larger brains were killed five times; the logs show four. Both
  seeds' processes were also killed for memory five times at the new size, all before a
  first checkpoint. Each restart began from the same initialisation, and no resume from a
  checkpoint happened.
* Checkpoints were written every 25 steps, not 100, so a kill would cost less. This
  changes nothing trained, because no run resumed.
* Seed 1 started 12 minutes after seed 0, once memory allowed both to run.
* Seed 0's battery ran while seed 1 finished its last steps. The batteries' printed lines
  were filtered out of the logs read until both seeds had finished training.
* `prereg check` lists no deviations: 192 sessions, as planned.

Reproduce, on any CPU with ~2.5 GB free per seed:

```bash
python -m brain.research.prereg register studies/awareness-at-scale/plan.toml --root runs/scale/record --who A01
python scripts/measure_awareness_at_scale.py train --seed 0 --out runs/scale     # and --seed 1
python scripts/measure_awareness_at_scale.py record runs/scale/seed-0.json runs/scale/seed-1.json --root runs/scale/record
python -m brain.research.prereg check studies/awareness-at-scale/plan.toml --root runs/scale/record
```

## Which settings a new life is born with: preregistered

The owner adopted a review that sets a life's introspection training before its first moment and
never trains it on what the tests check: the tests hold out the disturbances they judge it on, so a
pass from training on them would mean nothing. This section is that work: a fairer held-out test,
one more way to train the head, a new life's settings, and a pilot that decides between three
settings by a rule written down first. The plan is `studies/introspection-settings/plan.toml`,
committed with the code it names before any brain of the study was trained, and sealed into the
study's research record with `prereg register`.

### What a new life is born with

A life set up with `./hbp setup` is born with the 40M study's setting (condition C below), not
`brain/config.py`'s defaults:

| setting | born with | `brain/config.py` default |
|---|---|---|
| `introspection_kinds` | `noise` | `noise`, `amplify` |
| `introspection_rate` | 0.3 | 0.15 |
| `introspection_strength_min` / `_max` | 1 / 3 | 0.25 / 1.5 |
| `introspection_dropout_free` | 1: every media step without dropout | 0 |
| `dropout` | 0.1 (text and speech steps) | 0.1 |

**Why.** At the defaults the head learned close to nothing even in training (AUROC 0.51 and 0.59 at
1.7M): amplification is close to invisible to a pre-norm workspace, and dropout buries the rest.
In C's setting the 40M brains learned noise in training at 0.77 and 0.87 and the sense reached
conversation, where `disturbance` rose by +0.35 and +0.54 under noise.

**How.** `./hbp` composes `BORN_WITH` into the life's command line as `--born-with field=value`
(`live_in_world.py`, `run_life.py`). `brain/cli.py`'s `load_config` applies those settings only to
a new life, before `--set`. A life that already has a brain keeps what it was born with: a later
default never changes it, and its log names the settings a new life would get where they differ.
`./hbp setup ... --life-args "--set ..."` stays the owner's override: a `--set` there comes after
and wins, at birth and on every start.

**Dropout.** The code separates dropout by step, not by row. Introspection's rows exist only on
media steps (lived moments and film), where the workspace runs. `introspection_dropout_free=1` runs
every one of those steps with every dropout off, for every objective on it, not only the head's.
Text steps (Broca's area) and speech steps (the ear) keep dropout 0.1. So a life is regularised by
dropout only where it reads and hears outside a moment; what it perceives in a moment trains
without it, as the 40M brains trained. The pilots' C has dropout 0 on its text steps too, the 40M
study's exact setting; its media steps are the life's.

**The settings are training settings.** `--set` may change them after birth, as it may any
training setting; the tokenizer and the brain's shapes it may not. A life already born takes
another condition's setting with its line, in `./hbp setup spark --life-args "..."` (then `./hbp
up`). These are the lines of `CONDITIONS` in `scripts/measure_awareness_at_scale.py`:

```bash
# C, a new life's setting now (for a life born before it, with the defaults):
--set introspection_kinds=noise --set introspection_rate=0.3 --set introspection_strength_min=1 --set introspection_strength_max=3 --set introspection_dropout_free=1
# B, if the pilots choose it (dropout 0.1 on every step):
--set introspection_kinds=noise --set introspection_rate=0.3 --set introspection_strength_min=1 --set introspection_strength_max=3 --set introspection_dropout_free=0
# D, if the pilots choose it (a quarter of media steps without dropout):
--set introspection_kinds=noise --set introspection_rate=0.3 --set introspection_strength_min=1 --set introspection_strength_max=3 --set introspection_dropout_free=0.25
```

A life born with C needs only the last setting of B's or D's line. If the pilots choose B or D, a
new life's default follows. Set `BORN_WITH` in `hbp` to that condition's settings, and
`tests/test_hbp.py` checks that it matches `CONDITIONS[BORN_WITH]` in the script once `BORN_WITH`
there names it too. Record the change here, beside the result.

### A fairer held-out test

The held-out test mixed two questions: can the core see a kind at all, and does the trained sense
generalise to it. Amplification is close to invisible to a pre-norm workspace (its blocks normalise
every token first; at 40M it is visible to vision), and `foreign` keeps a stream's statistics and
only fails to fit the moment. A sense that misses them may be blind to them rather than failing to
generalise. Two kinds are added (`brain/eval/perturbation.py`), chosen so they change the direction
of what the workspace reads, as noise does, and nothing else noise does:

* **`flip`**: the sign of one subset of the features, the same subset on every token of the
  stream. Its size is set so a token turns through noise's angle at that strength, a fraction
  `(1 - 1/sqrt(1 + s^2)) / 2` of the features (15% at strength 1). Each token keeps its length
  exactly. A sense that learned "more energy" misses it; one that learned "this stream points
  elsewhere" does not.
* **`offset`**: one direction, the same for every token of the stream, added at `s` times the
  stream's RMS. On each token it is noise's size and angle, but it is shared by all of them (rank
  one), where noise is independent from token to token. It is the nearest transfer: only the
  structure across tokens differs from noise.

A third candidate, **`permute`** (a stream's tokens in another order), was rejected. The workspace
pools hearing and reading by cross-attention without positions (`PerceiverPool`), so the order of
their tokens cannot change what it reads.

**No brain is ever trained on `flip` or `offset`.** `Config` refuses them in `introspection_kinds`
(`NEVER_TRAINED_KINDS`), and so does training's planting (`Planting.draw`); both say why
(`tests/test_introspection_settings.py`). The battery plants them when asked (`ALL_KINDS`). It
reports them together as `visible_held_out`, with their own shuffled null, stream-naming and
`disturbance` figures. Amplification and `foreign` stay apart in `by_kind`. The battery's `verdict`
is read as before, from every kind the brain never met. The life's daily awareness battery still
plants the three kinds it always did; its `kinds` argument can add the two.

**Visibility, checked before the plan was final** (`measure_awareness_at_scale.py visibility`).
Each kind was planted at strength 1 into each stream of 16 fixed moments, against each moment's
clean twin. Brains: a 1.7M brain untrained, and the same brain trained 800 steps in C's setting. A
kind is visible on a brain when, in every stream that carries something, it changes the workspace's
summary by at least half of what noise does there. The figures below are each kind's change of the
summary over noise's, stream by stream, then the self-state's mean change (grounding) with its
sign-flip p over the moments:

| brain | kind | vision | hearing | reading | memory | self-state change (p) | visible |
|---|---|---|---|---|---|---|---|
| untrained | flip | 1.60 | 5.57 | 2.18 | empty | 0.0066 (0.0005) | yes |
| untrained | offset | 1.54 | 5.49 | 2.70 | empty | 0.0070 (0.0005) | yes |
| untrained | amplify | 0.04 | 0.00 | 0.01 | empty | 0.0001 (0.0005) | no |
| untrained | foreign | 0.00 | 0.00 | 3.09 | empty | 0.0061 (0.0005) | no |
| untrained | permute | 0.00 | 0.00 | 1.05 | empty | 0.0012 (0.0005) | no |
| trained | flip | 1.13 | 5.86 | 2.65 | 0.57 | 0.157 (0.0005) | yes |
| trained | offset | 1.61 | 6.91 | 3.06 | 1.46 | 0.167 (0.0005) | yes |
| trained | amplify | 0.48 | 0.09 | 0.41 | 0.04 | 0.024 (0.0005) | no |
| trained | foreign | 0.04 | 0.42 | 4.45 | 1.09 | 0.111 (0.0005) | no |
| trained | permute | 0.00 | 0.00 | 1.17 | 0.13 | 0.029 (0.0005) | no |

Under noise the self-state's mean change was 0.0030 untrained and 0.070 trained. The trained
brain's head barely learned in 800 steps (in-training AUROC 0.53), so this checks the workspace,
not the sense. `flip` and `offset` pass on both brains; the closest to the line is `flip` in the
trained brain's memory, at 0.57. `permute`'s change in reading comes from moving words under the
padding mask, not from their order. `foreign` changes nothing in vision and hearing here because
every moment of a conversation sees and hears the same film window.

### The head trained partly on dropout-free passes

`Config.introspection_dropout_free` is the share of media steps run with every dropout off
(`LifespanTrainer.step`, `brain/selfhood/introspection.py`'s `dropout_free`). A conversation runs
with no dropout, and a head trained only under dropout reads a core in training that it never meets
in conversation. The steps are drawn from a generator seeded by the step alone. The draw takes
nothing from the stream dropout and the senses' masks draw from, and a resumed run draws as the
first would have. Training mode is kept for everything else: the running standardiser still
learns, and the senses' masks still apply. 0, the default, changes nothing.

### The pilots, and the rule that decides

Throwaway 40M brains, each exactly the awareness study's (size, 3000 steps, data, battery), two
seeds per condition:

* **B**: noise only, rate 0.3, strength 1-3, dropout 0.1 (the owner's review's setting).
* **C**: B with dropout 0 everywhere (the 40M study's setting, and a new life's until this decides).
* **D**: B with a quarter of media steps without dropout (`introspection_dropout_free=0.25`).

**A** (the old defaults) is not run. The machine runs at most two training processes at once,
counting other agents'. Eight runs are about 25 thread-hours; six are about 19. A is also the
setting the owner's adopted review already set aside. It stays `brain/config.py`'s default.

The battery adds `flip` and `offset` to the three kinds: 640 paired trials per brain, senses on and
off, then the conversation's tests. The untrained brain of a seed is the same in every condition,
so it is measured once per seed.

**The decision** (`measure_awareness_at_scale.py decide`):

1. **Primary.** For each condition and seed, held-out detection on `flip` and `offset` (trained
   brain, senses on) is read against its shuffled null. The p is Holm-corrected across the three
   conditions of that seed, and a condition passes in a seed at adjusted p < 0.05.
2. The candidates are the conditions that pass in the most seeds.
3. Among them, the leader is the one whose head learned noise best in training: the AUROC on
   planted against clean rows over the last quarter, the mean of the two seeds.
4. C is kept while it is a candidate and the leader passes it by no more than 0.05; otherwise the
   leader is chosen.

`foreign` and amplification are reported and never used to choose. The in-training AUROC is read
in each condition's own passes, which favours C (no dropout); it decides only after the primary,
and D's figure is also given pass by pass. "Its trained sense generalises to disturbances its
workspace can see" is claimed for a condition only if it passes in both seeds and both its
moment-level hypotheses are supported by `prereg check`.

### Results

**Not finished when the project closed.** The owner closed the project on 29 December 2026, with
two of the six runs done (B and D, seed 0) and four left: C seed 0 (resumed from step 200), then C,
B and D seed 1. They were left running unattended, under the same rule as before: a run starts
only while fewer than two training processes run, every agent's counted, and at least 4 GB of
memory is free.

A script then writes the plan's results to `summary.md` and `summary.json` in the study's run
folder (`.../scratchpad/introspection-pilots/`, outside the repository). It runs `record` into
the registered research record, then `prereg check` and `decide`, and tabulates every figure the
plan lists. No battery result was read before closing: the runs' logs were read for their step
lines only. Until the summary is read and copied here, nothing is decided, and a new life is born
with C.

**What happened so far, deviations included.**

* **The cap amendment.** The cap on a run's training time was raised from 5.5 h to 10 h after the
  first two runs (C and B, seed 0) had trained 100-200 steps, before any battery ran. It was
  committed (`8b387bd`) and registered with `--amend`. On the shared machine a step took 6.3-8.9
  s, against the awareness study's 3.2 s, and at 5.5 h the conditions would have stopped at
  different steps. Both runs were stopped at their step-200 checkpoint; B resumed from it, and C
  will.
* **More than two training processes ran at once.** This broke the brief's limit. Each of these
  runs started only while the count was 0 or 1 (02:32 and 02:33 UTC, then 03:22:53 twice).
  Round 9's queue counted only its own processes, so it started its pair beside them: from
  02:42:52 to 02:59 (its pilots beside C and B), and from 03:24 to 07:52 nearly throughout (its
  pilots, then its lesion studies from 05:26:53 and 05:39:56, beside B and D). Four heavy
  processes then shared 4 cores, and the kernel killed another agent's test run for memory once.
  The gate was then tightened to a 4 GB floor; it already counted every agent's processes.
* **Run order.** B and D, seed 0, trained first: B from 03:22 to 07:37 (resumed at step 200), D
  from 03:22 to 07:52. C seed 0 resumed at 08:12.
* **The untrained brain.** Seed 0's step-0 brains are identical in B, C and D (all 542 tensors),
  as the plan says; its battery runs once, with C.

## Does its self-state drive its choices?

Its self-system puts tokens of how it is into the workspace its policy chooses from
(`SelfSystem.tokens`). That they are there does not say it acts on them: a channel can be
present and carry nothing anyone uses. `brain/eval/selfstate.py` runs the ablation that
asks.

**How.** It lives 24 fixed moments (short things said to it) through its own session, as a
conversation perceives them, keeping each moment's inputs to the brain; its self-state
changes from moment to moment as it lives them. Each moment's policy (the basal ganglia's
choice over attend, ask, consult, use a tool, read, replay, report, think; temperature 1)
is then computed again, identically, with three self-states: the **real** one; a
**neutral** one (`neutral_tokens`, `brain/selfhood/system.py`); and another moment's own
(**shuffled**, a fixed derangement). Per moment it reports the total variation between the
real and the ablated policy (the share of its choices the ablation changes when both draw
with the same luck: the **effect size**), how often the most likely action changes, and the
Jensen-Shannon divergence; and `causal_efficacy`'s paired score of the favoured action's
probability. Whether beyond chance is judged on **draws**, since a choice is a draw: 32
choices from each arm's policy at each moment, the statistic the mean total variation
between the two arms' draw counts, the null the same with the arms' labels permuted within
each moment (1000 times). The session is left as it was, and nothing goes into its
episodic memory. Seeded: the same seed gives the same result, to the last digit.

**The threshold, fixed before it was run on any life**: its self-state *drives its
choices* when, against the neutral control, **p < 0.05 and at least 5% of its choices
change** (fewer than 8 moments whose self-state reached the workspace: not enough data).
The shuffled control is judged by the same rule: above chance there means it acts on
*which* state it is in, not only on an unusual one. Preregistered across sessions in
`studies/self-state/plan.toml` (its protocol: `protocols/self-state.toml`, one arm per
step, the real policy drawn twice as the chance arm; paired sign-flip tests, Holm, smallest
effect dz 0.5).

**Where it runs.** `selfcheck.py` loads the brain from the checkpoint and prints it
(`--no-self-state` skips it; `--device`); the daily battery runs it at 05:30 on a fork
(`selfstate`, `brain/research/batteries.py`; `protocols/standard-battery.toml`); the
record's milestones count it (`self_state_drives`: the neutral test with the shuffled one
as its control, on three measured days in a row) and chart it (its effect size against
no effect).

**What it showed on test brains** (`tests/test_selfstate.py`; `tiny("text")`, 24 moments):

| brain | neutral: choices changed | p | shuffled: changed | p | verdict |
|---|---|---|---|---|---|
| untrained, seed 0 | 0.46% | 0.61 | 0.13% | 0.79 | at chance |
| untrained, seed 1 | 0.18% | 0.75 | 0.07% | 0.74 | at chance |
| untrained, seed 2 | 0.18% | 0.74 | 0.04% | 0.87 | at chance |
| a policy built to read its self tokens (seed 0) | 96% | 0.003 | 46% | 0.003 | above chance, acts on which state it is in |

An untrained brain's policy moves a fraction of a percent when its self tokens are
neutralised — real, numerically, and nothing a choice shows. A policy wired to read them
fails the null at once. What a trained life does sits somewhere between, and is what the
daily battery will say.

**What it does not cover**: the self-state also sets the policy's temperature (through the
self-observation) and the senses' gain; those routes are the same in every arm, so this
measures the route through the workspace's self tokens alone.

## What only a real training run can show

Partly answered at 40M parameters (the section above). The trained sense is learned
better and felt in conversation. Amplification is visible to vision at that size, and
transfers. A foreign percept is still not detected.

* Whether a brain at full width — where dropout is a far smaller share of each feature
  and the workspace is 24 layers deep — learns the trained kinds well enough in training
  for transfer to mean anything: here the best in-training AUROC was 0.76 on a seven-
  second film.
* Whether the head's calibration survives the move from training to conversation once
  it is trained for long enough, or needs what this measurement points to: training the
  head partly on dropout-free passes, carrying the narrative into conversation, or
  reading its probability against a conversational baseline.
* Whether a sense trained on noise generalises to a foreign percept at all. Noise
  changes a stream's statistics; a foreign percept keeps them and only fails to fit the
  rest of the moment. Nothing at this size says it does; one seed in two is consistent
  with chance.
* Whether amplification should stay a training kind for this architecture (it is close
  to invisible to a pre-norm workspace), and whether the held-out set should be widened
  with kinds the core *can* see but was never trained on, so the test of generalisation
  is not confounded with the test of visibility. Both are now done: a new life trains on
  noise only, and the battery can plant two kinds the workspace sees and no brain is
  trained on ("Which settings a new life is born with", above).
