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

## What only a real training run can show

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
  is not confounded with the test of visibility.
