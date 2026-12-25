# Conversation drift: feeling a moment the way training felt it

Every interoceptive channel is read by heads that only ever met moments assembled by the
trainer (`LifespanTrainer.media_step`). A conversation (`InteractionSession`) assembled
its moments differently, and the feelings read there lost their meaning. The clearest
symptom, found by the introspection work (`docs/introspection.md`): the trained
`disturbance` head read 0.93-1.0 on every clean conversational moment, against ~0.10 on
clean training moments, so a trained brain said "something in its processing feels off"
all the time and had no room left to feel a real disturbance.

## The instrument

`brain/eval/drift.py` records the self-state, every channel, on

* **training moments**: the trainer's own `media_step`, training mode, perturbations
  planted as in training, the weights frozen (`frozen`: the step is taken, its loss
  computed, no parameter moves), split into clean and planted rows;
* **conversational moments**: the same film through a session, each window's frames
  seen, its sound heard, its words perceived. *Fresh viewings* start a new stream at
  each viewing, as training starts one; *continuous* carries memory across viewings, as
  a conversation does; *words only* has camera and microphone off; *empty store* begins
  with no episodes, as a first `talk.py` conversation does.

A channel *sits within* training when the conversational median lies inside training's
central 90% and at least 90% of the conversational values inside its 1st-99th
percentile range (each widened by 0.02). `felt_response` plants a perturbation
(`brain/eval/perturbation.py`, the battery's injection) into one live stream of a
conversational moment, paired against the same moment clean.
`scripts/measure_drift.py` trains tiny brains (the test suite's size and film, the
setup of `scripts/measure_introspection.py`, introspection at its defaults, 800 steps),
loads them as `talk.py` does, and runs all of it. It runs on any revision of the
session, so the same script gave the "before" numbers below (on the commit before this
change) and the "after" numbers.

## What differed, measured

Ablations on two brains trained 800 steps on the 7 s film (one chunk a viewing), the
old session watching the film continuously, each change applied alone and then all
together (disturbance, conversational mean, seed 0 / seed 1; clean training 0.10 / 0.10;
probes kept out of the repository):

| as it was (empty store) | + narrative token (zeros) | + the life's episodes | + both, monitor, drives, age, telemetry, gain, own state |
|---|---|---|---|
| 0.22 / 0.17 | 0.25 / 0.15 | **0.96 / 0.93** | 0.22 / 0.18 |

Resetting memory at each viewing as well brought the last column to 0.13 / 0.11.

* **The narrative token.** Training hands the workspace a narrative state at every
  window (zeros for a fresh stream); the session passed `narrative=None`, so the
  workspace had one memory token fewer. With an empty episodic store this hardly
  mattered; with recalled episodes in the other memory tokens — any conversation once
  its store fills, and the introspection battery, which recalls the life's episodes —
  the workspace was one the head had never seen, and it saturated: this was the
  symptom.
* **The life the conversation did not carry.** `talk.py`, `chat.py` and `live.py` loaded
  the weights and nothing else of the trainer's checkpoint: the self-monitor's running
  scales (32 moments of warm-up, normalised channels at 0.5, `time_since_boundary` 0.36
  where training reads 1.0), the drives (0 where training reads its own), the age
  (`age_fraction` 0 on the mind state's clock where training reads the curriculum's,
  1.0 here), the brainstem's telemetry (zeros where training gives a circadian phase and
  the age), affect's gain on perception (never carried), and its own state at a first
  moment (absent: no self tokens at all).
* **Surprise graded against the wrong thing.** The cerebellum is trained to predict the
  next moment as the EMA target modules perceive it — perception alone, no memory, no
  self (`_target_workspace`). The session graded it against the online workspace, memory
  and all: 0.92-1.06 raw against training's 0.19. And training's self-loop feels the
  *last step's* mean surprise at every window, the session each moment's own.
* **A silent moment's confidence.** Training reads its own answer at every window; the
  session only when words were said, leaving confidence at 0.5 otherwise.
* **Not a cause: blank frames.** With camera and microphone off the session feeds zero
  frames and silence, which training never shows a sighted brain; removing the senses'
  tokens instead (structural absence, simulated by a hook on the workspace) was measured
  no better (two-chunk brain, fresh viewings: 16/19 channels within with blank frames,
  15/19 structurally absent, disturbance 0.142 against 0.145) — a workspace missing
  streams is exactly the kind of change that saturated the head over the narrative
  token. Blank frames stay.

## What changed

`brain/interface/continuity.py` assembles each conversational moment the way training
assembles a window, from what the conversation carries of the life it was trained in
(`Life.from_checkpoint(payload, cfg, device, model=...)`; `Life.from_trainer` for a
night's practice). Small delimited hooks in `InteractionSession.perceive` use it (an
autonomous moment, `AutonomyLoop.unprompted`, goes through the session too); `talk.py`, `chat.py`, `live.py` and
`brain/agency/practice.py` pass the life. What is carried persists in `MindState`
(`narrative`, `drives`, `interoception`, and `continuity`: the narrative chunk's pending
events, affect's gain, the monitor's scales, the felt surprise) and survives a restart.

* **The narrative**, a token at every moment: the trained `NarrativeCortex` from the
  checkpoint, advanced through each whole chunk (`sequence_length` moments) of events
  (`hippocampus.summarize` of each moment's memory), the cadence training advances it
  at. Folded over as many chunks as training ever carried one: the trainer now records
  it (`LifespanTrainer.narrative_horizon`, bookkeeping only, saved in the checkpoint).
  It is small. A batch is `batch_size` consecutive chunks of one film from one loader
  worker, so only its first row continues a stored stream, and that row was stored from
  the last row of the batch before, which began fresh: one chunk, never more, for films
  longer than a batch of chunks; zero for the tiny brains here, whose 7 s film is one
  chunk. A checkpoint from before records nothing and gets one chunk. A narrative folded
  over more chunks than the brain had ever perceived saturated the head again: folded over
  one chunk on the one-chunk brains, which never perceived one, continuous conversation
  read 0.87-0.89.
* **Its own state** never absent (neutral at a first moment), **affect's gain** carried,
  **drives** the life's (or a new life's 0, 0.5, 0) regulated by the hypothalamus each
  moment, **age and telemetry** on the curriculum's clock (`telemetry_at` is
  `_telemetry`), **the monitor's scales** the life's unless the mind state has its own.
* **Surprise** graded against the moment as the target modules perceive it
  (`perceived_target` is `_target_workspace`; the checkpoint's EMA copy when the model
  is given, the brain's own modules otherwise), and **felt** by the self-loop as the
  last whole chunk's mean over the predictions made inside it, as training's
  `_last_surprise` is; the moment's own still segments episodes and drives curiosity.
  The first chunk feels the life's last surprise. The price is a second perception pass
  a moment (measured on the tiny brain: `perceive` 24 -> 35 ms, a reply 50 -> 66 ms; the
  EMA copy costs the senses' and workspace's memory once more), and a night's practice
  answers fewer items a minute (two of its tests were given 0.2 minutes, not 0.1).
* **Its own answer read at every moment** the language gate is open, words or none.

Nothing changes what a trained brain computes in training: the trainer gains only the
horizon count.

## Before and after

Disturbance on clean conversational moments (mean; training's clean mean and central
90% beside it), channels of 19 sitting within training, and the felt response to noise
planted at strength 1.0 in conversation, against training's own planted rows.

**One-chunk brains** (7 s film, four rows a batch: `measure_introspection.py`'s setup,
the brains whose head saturated), retrained with the horizon recorded (0):

| seed | condition | training clean: mean [q05, q95] | before: disturbance (channels within) | after: disturbance (channels within) |
|---|---|---|---|---|
| 0 | fresh viewings | 0.107 [0.064, 0.163] | 0.955 (11/19) | 0.121 (16/19) |
| 0 | continuous | 0.107 [0.064, 0.163] | 0.958 (11/19) | 0.202 (16/19) |
| 0 | words only, camera/mic off | 0.107 [0.064, 0.163] | 0.958 (11/19) | 0.200 (16/19) |
| 0 | fresh, empty store | 0.107 [0.064, 0.163] | 0.131 (13/19) | 0.188 (16/19) |
| 1 | fresh viewings | 0.103 [0.067, 0.152] | 0.927 (14/19) | 0.107 (18/19) |
| 1 | continuous | 0.103 [0.067, 0.152] | 0.930 (12/19) | 0.186 (16/19) |
| 1 | words only, camera/mic off | 0.103 [0.067, 0.152] | 0.931 (12/19) | 0.186 (16/19) |
| 1 | fresh, empty store | 0.103 [0.067, 0.152] | 0.130 (13/19) | 0.119 (17/19) |

| seed | training: planted rows' rise | before: clean -> rise under noise | after: clean -> rise under noise |
|---|---|---|---|
| 0 | +0.156 (AUROC 0.55) | 0.915 -> -0.0005 (AUROC 0.47) | 0.120 -> +0.2153 (AUROC 0.60) |
| 1 | +0.167 (AUROC 0.65) | 0.890 -> +0.0003 (AUROC 0.51) | 0.107 -> +0.2070 (AUROC 0.58) |

Retrained with this change, these brains came out bit for bit the brains trained before
it (every tensor of model, narrative and EMA target equal): the trainer computes what it
did. Before, the head was saturated in every condition with recalled episodes, and
planted noise moved it by nothing; after, it reads within training on fresh viewings
and rises under noise by more than training's own planted rows do. Outside training
after the change, fresh viewings: surprise, valence, arousal (seed 0), surprise
(seed 1); before: also drives, `time_since_boundary`, `age_fraction` and `disturbance`.
With an empty store (no training brain ever had one at this age) seed 0 reads 0.19,
just above training's range, where the old session happened to land at 0.13.

**Two-chunk brains** (13 s film, three rows a batch, so training continues a stream for
one chunk in every other batch; horizon 1, the default for a checkpoint from before the
count and what this training reaches):

| seed | condition | training clean: mean [q05, q95] | before: disturbance (channels within) | after: disturbance (channels within) |
|---|---|---|---|---|
| 0 | fresh viewings | 0.102 [0.069, 0.132] | 0.158 (14/19) | 0.141 (16/19) |
| 0 | continuous | 0.102 [0.069, 0.132] | 0.164 (14/19) | 0.154 (14/19) |
| 0 | words only, camera/mic off | 0.102 [0.069, 0.132] | 0.165 (14/19) | 0.155 (14/19) |
| 0 | fresh, empty store | 0.102 [0.069, 0.132] | 0.183 (13/19) | 0.147 (14/19) |
| 1 | fresh viewings | 0.095 [0.052, 0.139] | 0.159 (13/19) | 0.143 (18/19) |
| 1 | continuous | 0.095 [0.052, 0.139] | 0.213 (13/19) | 0.178 (16/19) |
| 1 | words only, camera/mic off | 0.095 [0.052, 0.139] | 0.212 (13/19) | 0.178 (16/19) |
| 1 | fresh, empty store | 0.095 [0.052, 0.139] | 0.137 (14/19) | 0.111 (15/19) |

| seed | training: planted rows' rise | before: clean -> rise under noise | after: clean -> rise under noise |
|---|---|---|---|
| 0 | +0.011 (AUROC 0.56) | 0.158 -> +0.0320 (AUROC 0.60) | 0.141 -> +0.0413 (AUROC 0.63) |
| 1 | +0.000 (AUROC 0.49) | 0.158 -> -0.0008 (AUROC 0.48) | 0.144 -> -0.0012 (AUROC 0.45) |

These brains never saturated (their head learned little: planted rows rise by 0.01 and
0.00 in training); the fix still brings fresh viewings from 0.158 to 0.141-0.143 and
from 13-14 to 16-18 channels within. The noise response follows training's: a little in
seed 0, nothing in seed 1.

## What remains, and why

* **Surprise reads low** (0.13-0.15 against training's ~0.5), and with it the channels
  appraised from it (valence, expected progress) sit off training's centre. Training's
  surprise is measured in training mode: dropout and the senses' masks on the prediction
  *and* on its EMA target (the trainer never sets the target to eval). The conversation's
  is the same quantity without that noise, and smaller in fact. The monitor's running
  scale is not frozen in conversation and re-centres on it at its usual rate (momentum
  0.99, a few hundred moments); the affect anchors' scales are frozen and keep reading it
  as low novelty. Matching it exactly would mean grading conversation with noise, or
  training on eval-mode passes — a training change.
* **A long conversation is a longer stream than any training lived.** The continuous
  condition carries memory through 24 moments; training carries it through at most two
  chunks (one, three windows, on the one-chunk brains; 16 windows at full size). It is
  the remaining drift in the continuous rows (disturbance 0.19-0.20 against 0.10-0.11 on
  the one-chunk brains, 0.15-0.18 on the two-chunk ones; within when each viewing starts
  fresh, as training's do). The fix belongs in training — give each batch row its own
  stream, so streams are continued for as long as films last — and would change what
  training computes, so it is not made here. Until then the narrative is held to the
  horizon training reached.
* **A first conversation's store is empty** (`talk.py` keeps a conversation's episodes
  apart from the life's), so `familiarity` reads 0 and recall gives zero tokens. That is
  an honest reading, not drift; the head reads within training there on three brains of
  four (0.19 against a range to 0.16 on the fourth).
* **A sleep taken in conversation** (`talk.py`'s `/sleep`) trains the brain in place; the
  narrative module and EMA target the conversation loaded at its start stay as they were
  until it is restarted.
* **The detector itself is weak at this size.** In training the head separates planted
  from clean rows at AUROC 0.55-0.66; amplification and `foreign` move it by nothing in
  conversation as in training. What the fix restores is the channel's calibration and
  its room to rise, not a better detector.

## What only a full-size brain can show

* Whether the narrative horizon a real run records is one chunk, as reading the loader
  says, and whether a conversation's narrative held there carries the arc the module
  exists for — or whether training should continue every row's stream so the narrative
  can be carried as far as a conversation goes.
* Whether long-carried memory still moves the self-state off training's distribution
  when training streams are films of hours rather than seven seconds.
* Whether eval-mode surprise sits as far below training's at full width, where dropout
  is a smaller share of each feature, and whether the affect anchors need an eval-mode
  scale.
* Whether the disturbance channel, calibrated, detects in conversation what it detects
  in training once the head is trained long enough to detect anything well.
