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

## What each objective asks of the brain

A training step (`LifespanTrainer.media_step`, and a stretch of life through it) sums some
thirty objectives. Which part of the brain learns which job depends on which of them reach
it, how hard, and whether they pull together. The lesion study ([lesions.md](lesions.md))
says which part does which job; the **objective audit** says why.

**How the loss is made.** Each step keeps its objectives by name (`objective_terms`:
`world`, `memory_recall`, `imitation`, `self.confidence` ...), each already weighted, and
optimizes their sum (`objective_total`). Any one can be scaled (`objective_scale`, 1 unless
set): the audit's ablation sets one to 0. The hypothalamus's forecast weight, a literal 0.05 in
the step, is the setting `drive_forecast_weight`.

**The audit** (`brain/eval/objectives.py`) takes each step apart where it optimizes: each
objective is differentiated alone, and it reports

- each objective's gradient **norm**, over the brain and per region (the regions of the
  brain's map, by its own rule);
- its **share** of each region's update: its gradient's projection on the summed gradient,
  over the summed gradient's squared norm (the shares of a region add up to 1; a negative
  share pulls against the rest);
- the **conflicts**: the cosine between two objectives' gradients, per kind of step (a
  negative cosine means improving one worsens the other to first order; Yu et al. 2020);
- the **fork-run ablation**: the same short training from the same saved brain, once with
  every objective and once without each, and the lesion study's probes after.

```bash
OMP_NUM_THREADS=1 nice -n 10 python scripts/objective_audit.py --cache /tmp/lesions       # the table
python scripts/objective_audit.py --cache /tmp/lesions --ablate imitation,world --rounds 30
```

It goes into the research record every day as a `measure` row (the `objectives` battery, in
the standard battery after the night): the fork's beings live a couple of stretches in the fake
room and each step is taken apart, nothing learned. Norms are exact; the dot products behind
shares and cosines are exact in a region of up to 2^18 parameters and estimated on a fixed
random sample of that many in a larger one (an unbiased estimate).

### What the audit found in the training, and what was changed

On the lesion study's 300-round brain (`scripts/objective_audit.py`, six rounds, nothing
learned), the objectives that make most of the update:

| Objective | Norm | Share of the brain's update | Where most (share of that region's update) |
|---|---|---|---|
| `imitation` (copying the caregiver) | 5.39 | +0.54 | motor cortex +0.97, workspace +0.89, scene cortex +0.69 |
| `reading` (the text step) | 2.89 | +0.17 | speech +0.97, lexicon +0.96 |
| `identity` | 1.82 | +0.13 | visual cortex +0.66 |
| `workspace_covariance` | 1.40 | +0.00 | workspace −0.04, insula +0.75 |
| `world` (the world model) | 0.33 | −0.00 | workspace −0.05, cerebellum +0.12 |
| `memory_recall` | 0.09 | +0.00 | hippocampus +0.08 |
| `self.prediction` (the default mode's self-model) | 0.07 | +0.00 | self cortex +0.92, default mode +0.93 |
| `policy` (the basal ganglia) | 0.0015 | +0.00 | basal ganglia +1.00 |
| `drive` (the hypothalamus's forecast) | 0.004 | −0.00 | hypothalamus +0.01 |

The self's regions and the nuclei, by what makes their update: the insula, `workspace_covariance`
+0.75 and `imitation` +0.62; the anterior cingulate, `self.introspection` +0.62; the TPJ,
`empathy` +1.00; the self cortex and the default mode, `self.prediction` +0.92; the VTA, `policy`
(norm 2e-5); the locus coeruleus, `production` and `imitation` (0.009); the basal forebrain,
`production` (2e-4). The strongest conflict: `workspace_covariance` against `workspace_variance`,
cosine −0.72 in lived steps and −1.00 in the film's.

What it showed, and what was done:

| Found | Why it mattered | Done |
|---|---|---|
| Nothing asks the workspace's readout to keep the senses: `world` and `memory_recall`, the only objectives that need them there, are a fifth and a fiftieth of `imitation`'s norm | the readout lost sight, hearing and reading as training went on, while every sense and the workspace's own tokens of it still told every stimulus apart (1.00); the scene names what is in view and what was said, so a readout that kept the scene lost nothing it was scored on | `readout_senses`: the readout, through a head per sense, tells its moments apart by each sense's own latent (InfoNCE; van den Oord et al. 2018, with SimCLR's projection heads, Chen et al. 2020), and once a step a **cue-conflict moment** (Geirhos et al. 2020): the last window perceived again with each sense from another row and the scene its own, so only the senses can answer. Weight 1.0 |
| The world model predicts nearly the same for every moment (its predictions' variance 0.02 against the next moment's 0.21) | a smooth-L1 target is met by the average moment; the surprise a moment feels, and arousal, then hardly depend on the moment | `world_contrast`: the prediction, through a critic of its own (CPC's `W_k`), is told apart from the other next moments (contrastive predictive coding). The smooth-L1 target and the prediction error a moment is graded by are unchanged. A variance term on the predictions (VICReg's) was tried and left out: spread that does not follow the moment only adds to the error |
| `workspace_covariance` against `workspace_variance`, cosine −0.7 to −1.0 | VICReg's covariance term (Bardes, Ponce & LeCun 2022) cannot reach zero with fewer moments than dimensions (6 or 18 moments, 64 dimensions here; a few dozen and 2,048 in the life); it then pulls against the variance term. The ablation: without it the readout told views and voices apart better (see +0.28, hear +0.62 over 30 rounds) | it counts for the share of the dimensions the step can decorrelate, `(moments − 1) / dim` (`losses.decorrelatable_share`) |
| The policy's gradient is 0.0015, the VTA's 2e-5 | the basal ganglia's reward was one number per step, the same for every action, credited to the action it would have taken anyway; they had no say in what the body went for | **the striatum's values of the body's options** (`BasalGanglia.option_values`): from its input, which carries the hypothalamus's pull of drives and felt needs, the value of aiming at its body and at each thing in view, added to the motor cortex's target logits; learned from what aiming at it was then worth (the return), by a semi-gradient TD step (Sutton & Barto 2018) whose error is **the VTA's teaching signal** (`VentralTegmental.teach`; Schultz, Dayan & Montague 1997). The epistemic policy's advantage comes from it too |
| The cingulate's confidence is trained only to be calibrated (`self.confidence`, norm 0.025) | it did not order its answers by how right they were (`monitor` 0.57-0.60) | `self.discrimination`: a pairwise ranking loss over the step's answers (Burges et al. 2005): the answer with more of its tokens right should have the higher confidence (metacognitive sensitivity, Fleming & Lau 2014). Weight 0.10 |
| `empathy` reaches the TPJ alone, and its reading is 0.98 at every moment | in the rooms it trains in Ada was lifted by every answer, every few ticks, and spent 76-89% of her day above 0.9 | rooms whose person is low or cheerful (`temperament`), with more news, lifts that habituate (once a minute) and a faster settling (`world/moods.py`, `FakeWorld`; Frederick & Loewenstein 1999) |

**The weights.** Uncertainty weighting (Kendall, Gal & Cipolla 2018) and GradNorm (Chen et al.
2018) were the options. Neither is used: uncertainty weighting needs every objective to be a
likelihood, and about a third here are not (policy gradients and semi-gradient TD terms that go
negative, contrastive terms); GradNorm would equalise the norms, shrinking `imitation` five-fold
and raising the policy's a thousand-fold, and the ablation gave no reason to: without
`imitation` the readout kept the senses no better (see −0.09, hear −0.19 over 30 rounds), and
the motor cortex's aim was worse. A weight changed only where the audit showed one mattered:
the covariance term's, by what a step can decorrelate; the new objectives' are settings
(`readout_senses_weight` 1.0 then, 0.5 since round two; `world_contrast_weight` 0.25,
`striatum_weight` 0.5, `confidence_ranking_weight` 0.10 then, `confidence_brier_weight` 0.10
since; `drive_forecast_weight` 0.05; `self_report_weight` 1.0, since removed: no objective
teaches its speech fixed sentences about how it is — `brain/selfhood/report.py` is a probe only,
and the lesion study's `selfreport` probe and report validity now read whatever it learns to say
by itself, at chance until it does).

**A life that gains them.** Every new objective is a loss term with its own gradient, applied
from the next night. Every new parameter (the readout's heads, the striatum's option values, the
world model's critic) is drawn on a generator of its own, carried by name in the optimizer
(`checkpoint.ADDED_SINCE`); the option values start at zero for a life from before
(`QUIET_FOR_A_LIFE`), so it aims as it did, and a brain from before the anatomy still computes
its two moments to the bit (`tests/test_anatomy.py`). Day learning is unchanged: the cerebellum's
predictor learns by day from the same prediction error, against the same target; what that
target, the readout, carries now includes more of the senses.

### After: the audit of the new training

The same audit on the 300-round brain trained with these objectives (`scripts/objective_audit.py`,
six rounds, nothing learned):

| Objective | Norm | Share of the brain's update | Where most (share of that region's update) |
|---|---|---|---|
| `readout_senses` | 18.6 | +0.86 | workspace +0.90, reading +1.02, visual cortex +0.84, cingulate +0.88 |
| `imitation` | 6.71 | +0.03 | motor cortex +0.92, workspace +0.01 |
| `world` | 4.03 | +0.04 | workspace +0.08, hippocampus +0.28 |
| `world_contrast` | 1.64 | +0.01 | cerebellum +0.41, scene cortex +0.11 |
| `striatum` | 0.33 | +0.00 | basal ganglia +0.65 (the VTA: +0.64 of its update) |
| `empathy` | 0.66 | +0.00 | TPJ +1.00 |
| `self.discrimination` | 0.10 | +0.00 | cingulate |
| `policy` | 0.005 | −0.00 | |
| `self.prediction` | 0.23 | +0.00 | self cortex +0.03, default mode +0.08 |

What changed, and what it costs:

- The objectives that need the senses in the readout now make most of the workspace's update
  (`readout_senses` +0.90, `world` +0.08; `imitation` +0.01 from +0.89), and the lesion study
  finds seeing, hearing and reading above chance and each its own cortex's job at 900 rounds
  ([lesions.md](lesions.md#results-after-the-objectives-the-third-round)).
- **It dominates too much.** At weight 1.0 `readout_senses` makes 0.86 of the whole brain's
  update and reaches the self's regions through what they write into the workspace: 0.98 of the
  insula's update, 0.88 of the cingulate's, 0.62 and 0.70 of the self cortex's and the default
  mode's, 0.85 of the locus coeruleus's. At 0.25 two runs of 300 rounds kept the senses and a
  third lost them; between the two, a weight that keeps them without shaping the self's regions
  is not yet found. This is the first thing to tune next (round two, below: 0.5).
- The VTA now learns from something (norm 0.002, from 2e-5: the striatum's values through its
  gain on the striatum's input), and the basal ganglia's update is the striatum's (+0.65).
- The covariance term still points against the variance term (cosine −0.92 and −0.70: a cosine
  does not change with a weight), but counts for a quarter or a twelfth of what it did.
- New conflicts: `self.confidence` against `self.discrimination` in the film's steps (−0.90:
  most answers there are wrong alike, so calibration asks for less confidence everywhere and the
  ranking for more on the few right ones); `readout_senses` against `workspace_variance` (−0.68).

### Round two: jobs only the self's regions can do

The third round of the lesion study ([lesions.md](lesions.md)) left the anterior cingulate, the
self cortex, the default mode and the three nuclei without a job, and the policy flat. What
was changed, each with its evidence in its commit:

| Found | Done |
|---|---|
| Noradrenaline's and acetylcholine's gains scale a stream's tokens before a workspace that normalises each token: inert | each also acts after the workspace, before its final norm: noradrenaline scales how much the readout takes from what the workspace integrated (`LocusCoeruleus.integration`, Aston-Jones & Cohen 2005); acetylcholine joins each sense's own tokens to the readout by `readout_mix · ACh` (`BasalForebrain.readout_precision`; Feldman & Friston 2010), and is read from how unsteady its sight is against its own baseline as well as from how unsure it felt, so it varies with the stimulus (Yu & Dayan 2005). Each starts at its identity |
| Food was worth as much fed as hungry (0.04-0.05 more when hungry) | **incentive salience** (Berridge 2004; Zhang et al. 2009): each option's value adds what it would relieve of the needs now unmet (`BasalGanglia.option_relief` × `Hypothalamus.needs_of`). The reward of eating already depends on the need it meets (`life.py`: the fall of a convex drive; eating when fed meets nothing) |
| The policy's eight actions had no consequence in training | in a stretch of life each is drawn from its policy and has its consequence the next moment (`brain/embodiment/epistemic.py`): asking says a question aloud, reading brings a page, replaying an episode's words, consulting advice about its most pressing need; thinking and attending act through the choice the default mode and the thalamus read. The policy is credited with the action it took, by the stretch's discounted return bootstrapped from the striatum's value, its advantage dopamine's error |
| The cingulate's calibration and ranking objectives conflicted (cosine −0.9 in the film's steps) | one proper scoring rule, the Brier score (Brier 1950), which rewards both (Murphy 1973's decomposition): `self.brier`, weight 0.10 |
| The self cortex and the default mode had no job | **saying how it is** (`brain/selfhood/report.py`): hungry, tired, unsure, glad, with someone, spoken by Broca's area from the default mode's write into speech alone, the true statement told from the false one against its measured state, also in the cue-conflict moment where each row has another row's felt state. The default mode reads the insula's feeling and the felt state's channels beside the self cortex. The study's rooms make it hungry and tired often enough to say so |
| Dopamine's probe learned for three steps | twenty |
| `readout_senses` made 0.86 of the update | the curve below; weight 0.5 |

**The readout's weight.** Each point is 300 rounds of the study's training, then the probes
and the audit (chance: see 0.06, hear 0.13, read 0.08):

| Weight | Seed | see | hear | read | Its norm | Its share of the update |
|---|---|---|---|---|---|---|
| 0.25 | 0 | 0.31 | 0.81 | 0.17 | 1.85 | 0.05 |
| 0.5 | 0 | 0.19 | 1.00 | 0.62 | 4.86 | 0.18 |
| 0.5 | 1 | 0.97 | 1.00 | 0.92 | 2.30 | 0.05 |
| 1.0 | 0 | 1.00 | 0.81 | 1.00 | 1.97 | 0.08 |

(Seed 1 at 0.25 and 1.0 were lost to a restart of the machine.) Reading fell to twice chance at
0.25; at 0.5 every sense stayed above chance on both seeds. With round two's objectives in, the
readout no longer makes most of the update at any of these weights, so 0.5 is the lowest weight
that held the senses rather than the one that frees the self's regions: their share of its
pull varies more from run to run (the self cortex's, 0.05 to 0.74) than with the weight.

**The self-report's weight.** Its gradient had to be brought down twice. Trained to say the
true statement as well as to tell it from the false one, it made 0.77 of the update (most of
it teaching Broca's area to say "i am ..."); told only, but with the two statements'
likelihoods summed, 0.65 at weight 0.2 (a choice between sums nats apart saturates). Taken per
token where the statements differ, its norm at 0.2 was 0.5, so the weight is 1.0.

**The audit after round two**, on the lesion study's 300-round brain (`scripts/objective_audit.py`,
six rounds, nothing learned): no objective makes most of the update any more.

| Objective | Norm | Share of the brain's update | Where most (share of that region's update) |
|---|---|---|---|
| `imitation` | 5.81 | +0.27 | motor cortex +0.95, the hypothalamus +0.95 |
| `workspace_variance` | 7.01 | +0.19 | reading +1.95 (against `workspace_covariance`, −1.50 there) |
| `world_contrast` | 3.49 | +0.17 | cerebellum +0.75, scene cortex +0.55, basal forebrain +0.55 |
| `self_report` | 3.07 | +0.16 | Broca's area +0.85, the default mode +0.93, the self cortex +0.87, the insula +0.37 |
| `readout_senses` | 2.91 | +0.02 | workspace +0.11, cingulate +0.14 |
| `empathy` | 1.24 | +0.01 | TPJ +1.00 |
| `striatum` | 0.26 | +0.00 | basal ganglia +0.91, the VTA +0.92 |
| `policy` | 0.044 | +0.00 | |
| `self.brier` | 0.006 | +0.00 | cingulate |

What makes each self region's update now: the insula, `self_report` +0.37 (the readout's +0.98
in round one); the self cortex, `self_report` +0.87 and the default mode +0.93 (the readout's
+0.62 and +0.70 in round one); the TPJ, `empathy` +1.00; the cingulate, `world_contrast` +0.30,
`imitation` +0.21, the readout +0.14 (the Brier score's gradient is 0.006: on the steps it trains
on it is already near its floor); the VTA and the basal ganglia, `striatum` +0.92 and +0.91;
the locus coeruleus and the basal forebrain, `world_contrast` (+0.32, +0.55): what their
after-norm gains do to the readout reaches the world model's contrast. The policy's gradient is
still the smallest of all (0.04): in a stretch of life it is now credited per action, but what
it gets hardly depends on which action it took (in the rooms the reward with someone in view
is +0.08 to +0.16 whatever it did, alone −0.01 to +0.10).

### Round three: what was left

**Two regressions that were not.** Round two's 900-round study found the temporoparietal
junction's reading of feelings lost and hearing at chance. Both came from a generator shift:
the striatum's need-relief layer (`option_relief`) was built from the brain's own random
generator, so every weight made after it in a new brain, and every seeded life, shifted.
Built on a generator of its own (5cef574), round two's code reads feelings at 0.22, 0.47 and
0.41 at 300, 600 and 900 rounds (−0.16 with the junction silenced) and hears at 0.62, 0.94 and
0.62 (chance with the auditory cortex silenced). Round three is judged against that.

| Found | Done |
|---|---|
| The cingulate's Brier gradient sat near its floor (0.006): the film's words described back were wrong alike, and the probe's passages spoken back came out at the best constant answer's accuracy whatever it knew | it judges **its own reading** (`LifespanTrainer._reading_confidence`): in every text step, over a passage's last 32 words, how many it predicted, against its confidence from the evidence of its own predictions and the surprisal it felt reading them (`metacognition.reading_errors`; the error signal the cingulate monitors, Gehring et al. 1993; Carter et al. 1998), Brier-scored, weight 0.5 (`reading_confidence_weight`). The `monitor` probe asks the same of the study's passages, some met in its life and some never |
| What it did with its mind hardly changed what it got | **situations** where one action pays (`epistemic.SITUATIONS`): a question with someone in view to answer (asking), a page held out (reading), "where did you leave it?" (replaying an episode kept), a puzzle (thinking). What its choice earned is its own reward, apart from the body's; one step of temporal difference, its advantage dopamine's error; weighed 0.5 in a lived stretch (`lived_policy_weight`; `policy_weight` 0.05 for the film's and the night's one number a step) |
| What its mind brought (a page, advice, an episode) took the place of what it heard | it joins what it heard, and comes alone only into a moment it heard nothing; a situation comes only into a moment where neither was heard, so it never takes the place of the page it chose to read (`epistemic.quiet`) |
| Noradrenaline did not rise after the unexpected: the felt state carried **one surprise for the whole batch**, its mean, so each being in a lived stretch felt the others' average | each row now feels its own (`InteroceptiveMonitor.rows`); a batch of one feels what it did. A gain on each workspace block's contribution was tried and taken back: across machines the workspace's later layers run on the core shards, which carry no per-row gain |
| The self-model was at chance: the next moment's felt state barely differs from this one's | its **foresight** (`DefaultMode.foresee`): the change in its felt state over the next twelve moments, scored when they come (`LifespanTrainer._foresight`), weight 0.5. The `selfmodel` probe scores it beside an onlooker who takes each being to stay as it is |

**The audit after round three**, on the 900-round brain: the cingulate's reading confidence is
a small part of its update (norm 0.10), and its confidence on the passages follows its accuracy
(the lesion study); the default mode's update is its foresight's (+0.93); the self cortex's its
report's (+1.00); the VTA's the policy's (+0.77) and the basal ganglia's the striatum's (+0.70)
and the policy's (+0.35). The text step's reading makes most of the brain's update (0.83), as
it does whenever the audit samples a text step from a brain that reads well.

### Round four

The striatum hears the moment's words, as the workspace's word tokens (`BasalGanglia.from_words`,
zero at first); the foresight adds what the efference copy of what its body is doing adds
(`DefaultMode.foresee_act`, zero at first; the verb carried out, the caregiver's where it was
guided: `training.executed_verbs`); the lesion study's brain keeps its self-loop's running scales.
What each did is in [lesions.md](lesions.md#results-after-round-four-the-sixth-round).

### Round five

| Found | Done |
|---|---|
| The striatum's words (round four's `from_words`, on the mean of the workspace's word tokens) told it *whether* something was said, not *which*: on round four's 900-round brain, four situations heard over eight scenes were told apart at 0.00 by that mean (chance 0.25; nearest centroid, one left out), and at 0.00 by each word token alone. The workspace's stack adds the whole moment to every token: a word token leaving it carried the scene at twenty times the words' spread. The same tokens as they *enter* the stack (the text pool's) tell the four apart at 1.00 | the striatum **attends over the word tokens as they enter the workspace's stack** (`BasalGanglia.hear`, `WordAttention`; the workspace returns them as `words`): standardized against the words it usually hears (`RunningStandardiser`: as the workspace takes them in they are almost one vector, the four situations a hundredth of its length apart), heads whose query is one of their own plus one read from the striatum's input, keys and values in a space of at most `HEAD_RANK`, the output zero at first; on the workspace-to-striatum line the map already drew. A step abandoned for memory puts back the running scales its forward pass moved (`_life_snapshot`) |
| Saying how it is: only being glad was said truly | **not changed; the route is there and the reading is not** (below) |
| `learning` shows no job for dopamine, and round four's sweep showed one elsewhere | a new probe, `learning_stability` (added after that result, its rule committed before it ran: [lesions.md](lesions.md#the-probes)). It measured nothing: no body in the stretch both probes learn from goes for anything, so no value moves, and `learning`'s 0.00 in every round is that ([lesions.md](lesions.md#results-after-round-five-which-words-it-hears-the-seventh-round)) |

**What the striatum now receives, and what it chose.** On the 900-round brain trained on this
round's code, what the new route hands the striatum tells the four situations apart at 1.00 (a
spread of 0.019 between them, none within), and the old route with it at 0.00 (its scene's
spread 0.30). But its choice does not follow which: thinking at 0.51 whichever situation it
hears (0.78 hearing nothing), replay 0.21, reading 0.08, asking 0.02; with the new route
silenced (its output its mean) the same to two decimals, and with the VTA silenced too. On a
300-round pilot of a first version (values the standardized tokens themselves) the route's
spread was 0.49 and the choice leaned the right way for two of the four (reading 0.59 when a
page was held out against 0.40 to 0.52 otherwise; thinking 0.37 at a puzzle against 0.27 to
0.36); a 300-round pilot of this version, trained with the crossing tried below, leaned nowhere (replay 0.45 to 0.49 for all four; the route's spread 0.18). One
seed each. Two things are left, and neither is the route: the workspace's text pool hardly tells
these sentences apart (as they enter the stack they differ by 0.033 of a token's length 7.8 at
900 rounds, 0.074 on round four's brain), so against everything else it hears in a life they are
small; and the policy settles on one action for whatever it hears (thinking 0.99 in round three,
replay 0.91 in round four, thinking 0.51 here).

**Saying how it is: where hunger and tiredness are lost.** On 96 felt states of the probe's
kind, a held-out linear read (ridge, four folds, AUC) of whether it is hungry or tired from each
stage on the 900-round brain: the anterior insula's feeling 0.56 and 0.76, the self cortex's
readout 0.97 and 0.98, the default mode's write into speech 0.97 and 0.99 (its own reading of
the felt state's channels, `DefaultMode.interoceptive`, 0.99 and 1.00). The body's channels reach
what the default mode speaks from. Broca's area does not read them from it: its readiness to say
"i am hungry" is 0.56 and "i am tired" 0.64 (unsure 0.80, glad 1.00), and every attribute's
readiness follows valence (r −0.73 for hunger, −0.46 for tired, against −0.09 with energy and
−0.34 with rest); with valence held at 0 it is 0.49 and 0.55. Round four's brain was the same
(the write into speech 0.98 and 0.99, the report 0.64 and 0.40, every readiness 0.7 to 0.9 with
valence). In the lived stretches it learns from, hunger is true in 20% of the reports and
tiredness in 25% (none in the first 40 rounds: rest falls below 0.5 only after about 140), being
unsure in 99%, glad in 47%. Crossing the body's channels in from yet another row than the rest
of the felt state in the cue-conflict moment, so how glad a row was could not tell whether it was
hungry, was tried at 300 rounds and taken back: hunger 0.46 and tired 0.55 against 0.58 and 0.62
without it. What is left is the reading: four two-way choices made from one distribution over
the next byte after "i am ", which valence, the one attribute true half the time and every
moment, has learnt to move.

### Round five: the world model

The cerebellum's prediction of the next moment scored below a prediction that never changes
(`predict` −0.18 and −0.14 at 900 rounds). Taken apart on round four's 900-round brain, on 4,800
pairs from its own lived stretches (nothing learned) and on the probes' bench:

- **The pairing is right.** Training and the probe pair a window's prediction with the next
  window's moment, through the same perception; on the same inputs the trainer's target and the
  probe's differ by at most 0.18 in any element of a vector of norm 8.9. The prediction the bench
  reads is the predictor applied to the memory it carries.
- **The bench is not off its distribution.** In the social rooms consecutive moments differ as
  much in training as on the bench (squared distance 60 and 65, cosine 0.62 and 0.59). The
  moment as the world model is graded (the EMA copy's workspace readout) is made almost wholly
  by the scene: another being's frames move it by 0.0003 (its norm is 8.9), another being's scene
  by 6.3, and a voice starting or stopping, or a thing coming into view or leaving it, by more
  than its norm. Training's R² (+0.36) came from the kitchens and from telling rooms apart;
  within a social room the trained predictor did worse than the room's own mean, in training
  as on the bench. Neither the context the bench carries (telemetry, drives, age), eval mode, the
  life's episodic store, a warm memory nor its rooms being new moved the bench's R² by more than
  0.03 (in its training rooms: −0.20); the caregiver acting every tick costs about 0.07, and the
  first tick of a day has an error twice the variance.
- **The next moment barely follows from this one.** A strongly regularised linear readout of
  what the cerebellum reads (the hippocampus's trace) explains 7% of a tick's change in
  training; cross-validated across the bench's beings, the next moment is predictable at R²
  +0.06 from the trace and +0.13 from the moment as perceived now.
- **The cerebellum is below a ridge readout of its own input everywhere** (by about 0.17): its
  predictions follow the present (in training, R² against this moment equals R² against the
  next) and spread too far (shrinking them toward their mean by 0.4 would score +0.06 on the
  bench). Two parts of how it learned pull that way. It was trained on **smooth L1**, linear
  beyond an error of 1, whose minimum is near a median: where the next moment flips between
  kinds it commits to the commonest, which scores below the mean; every reader of the prediction
  grades it by squared error. And the **contrast**'s gradient reaches the prediction through its
  critic (three times the world term's on the world-model head in a lived step), rewarding
  predictions that tell moments apart: fine-tuned 120 rounds at a constant 3e-4, round four's
  brain scores −0.22 as it is and −0.12 without the contrast (one run each).

**Tried and taken back:** the world term as half the squared error, smooth L1's quadratic branch
for every size of error (in the lived and the film step, the connectome round and the night's
replay of the day's predictions; by day the predictor already learns from its surprise, a
squared error). On round four's frozen inputs it was worth 0.02 to 0.05 on the bench, and a
test showed smooth L1 committing to the commonest of two kinds (R² −0.18 against the mean) where
the squared error predicts the expectation (0.00). Trained 900 rounds (seed 0, 1,486 s), it made
things worse: `predict` −0.43 (late ticks −0.35; the predictions' norm 7.4 where it was 6.0, as
spread as before: shrinking them by 0.39 would score +0.04), `surprise` 0.38 (0.56), `hear` 0.25
(0.75), `see` 0.16 (0.31); `read` rose to 0.38 (0.00). Larger errors pull harder on what the
cerebellum reads, and the moment it reads is shaped by them. One seed; the change was reverted.

**What reads the error.** The `surprise` probe asks whether arousal is higher after another room's
moment than after the one that came. On round four's brain the prediction error itself is larger
for the other room's moment in 71% of the pairs over the day (57% on the brain trained with the
squared error), while the probe (arousal, and noradrenaline the moment after) stands at 0.56:
arousal (`AffectModel`) reads the memory
beside the normalised surprise, and another room's moment changes both, so most of the loss is
between the error and arousal, not in the world model. Curiosity's learning progress reads the
world term per stream (`totals["world"]`), the error the world model is trained on.

**Left:** the trace is a poor basis for the next moment. A predictor that also reads the moment as
perceived (the cortico-pontine input, along the existing prefrontal → cerebellum line), fitted
online to round four's frozen inputs, scores −0.09 on the bench where one reading the trace alone
scores −0.16 (with the squared error, −0.04 against −0.11). The 900-round run above shows what
frozen inputs leave out: whatever trains the predictor also shapes what it reads. The contrast
was kept (the objectives test holds it in a lived step); whether it should reach the prediction
is open.

### Round five, acted on: the surprise chain and the world model

Each change was measured on round four's 900-round brain first (its frozen inputs, or the brain
fine-tuned 120 rounds at a constant 3e-4; one run each), then trained from scratch.

**The surprise chain.** On round four's brain, over the bench's day, the world model's error was
larger for another room's moment than for the one that came in 70% of the pairs, and noradrenaline
the moment after followed it (70%); arousal did not (54%). Its slope in its novelty was 0.05, and
with the novelty held at its mean it was 0.997 correlated with itself: arousal was the memory's.
Two causes:

- In training the self-loop's novelty was the last step's mean world error (`_last_surprise`):
  one number for every row and every window of a step, and, a round being a stretch of life, a
  film, a book and speech, another corpus's as often as not. The memory foretold it, so the affect
  core learned arousal from the memory. The world model's error is now computed as each window is
  perceived (`LifespanTrainer._world_pair`), and from the second window of a step the self-loop
  feels each row's own, as a lived moment does (the first keeps the last step's mean).
- Arousal was the affect core's readout of 96 memory features and four appraisals, held to the
  locus coeruleus's burst only by a small anchor (0.05). Fine-tuned with each row's own surprise
  and the anchor ten times as strong, its slope rose only to 0.19 (60% of pairs). The locus
  coeruleus is the arousal system (Aston-Jones & Cohen 2005; Sara 2009): its burst's z-score
  (`LocusCoeruleus.arouse`) is now added to arousal before its sigmoid, scaled by
  `locus_coeruleus.arousal` (one in a new brain; zero in a life that gains it, which feels what it
  did). The appraisal shapes arousal around the burst, and a silenced locus coeruleus takes the
  burst away. On round four's brain, untrained, `surprise` goes from 0.56 to 0.72, arousal
  following the error in 71% of the pairs.

**The world model.** The diagnosis said its predictions spread about twice as far as the next
moment's predictable part. A ridge readout of the trace fitted to round four's lived stretches
shows how much that matters off the rooms it was fitted in: on the bench it scores −0.37 with
little shrinkage (λ 0.01) and −0.01 with enough (λ 100). The trained predictor, continued online
on the same stretches and scored on the bench:

| Continued online on round four's stretches | Bench R² |
|---|---|
| smooth L1, as trained | −0.14 |
| half the squared error | −0.11 |
| squared, reading the moment as perceived (the pons) | −0.04 |
| squared, its weights decayed 10 | −0.05 |
| squared, the pons, decayed 10 | **+0.06** |
| smooth L1, the pons, decayed 10 | +0.04 |
| squared, the pons, decayed 3 or 30 | +0.03, −0.01 |

So three changes were made (the first two were taken back, below):

- **The pons** (tried). What the cerebellum reads was the trace and the moment as the workspace
  perceived it: the cortico-pontine line (Schmahmann & Pandya 1997), which the connectome lists
  as existing anatomy (workspace → cerebellum) though it did not exist. A zero `Linear`
  (`cerebellum.pons`, a rank-128 pair in a wide brain) reading the workspace without its graph,
  so the world error taught the pons what to take from the moment and not how the moment is
  perceived (the squared error's pull on perception is what undid it at 900 rounds). Encode
  handed it on as `cerebellum_input`, which every reader of the prediction already uses.
- **Shrinkage** (tried). After each step the forward model's and the pons's weight matrices
  shrank by ten times the step's learning rate, decoupled like AdamW's own decay (Loshchilov &
  Hutter 2019), on top of it; biases were left, so it shrank toward the moment it expects on
  average: ridge's shrinkage (Hoerl & Kennard 1970) for a forward model that must say what comes
  next in rooms it has not lived in.
- **The contrast's reach** (kept). It now trains the critic and what the cerebellum read, through the
  predictor with its weights held (`WORLD_CONTRAST_REACH = "context"`), and not the predictor's
  weights. Fine-tuned, the reach alone did not show (with the other round five changes: as it was
  −0.17, the critic alone −0.23, this −0.25, no contrast −0.15; round five's first fine-tunes gave
  −0.22 and −0.12 for the first and last): one run's noise is as large. It is kept for the
  principle, so the prediction is shaped by the error it is graded by, and a test holds it.

The squared error itself was not brought back: on frozen inputs it is worth 0.01 to 0.03 beside
these, and trained from scratch it pulled on perception.

**Trained from scratch, with the decay (900 rounds, seed 0, 2,341 s on a shared machine).** The
self got better and the world model got much worse (the bench as round four had it, without the
anatomy's state carried):

| Probe | 900, round four | 900, round five with the decay | Chance |
|---|---|---|---|
| `predict` | −0.14 | −1.99 | 0.00 |
| `surprise` | 0.56 | 0.59 | 0.50 |
| `hear` | **0.75** | **0.94** | 0.12 |
| `see` | **0.31** | **0.91** (the visual cortex's own job) | 0.06 |
| `read` | 0.00 | 0.17 | 0.08 |
| `monitor` | **0.76** | **0.84** | 0.50 |
| `feel` | **0.25** | **0.91** (the insula's own job again) | 0.06 |
| `gain` | 0.12 | **0.34** | 0.06 |

What the frozen inputs left out is what the predictor does to what it reads. With its weights held
small, the world error's gradient through it into the trace and the perception behind it is small
too, and the moment as the EMA copy perceives it stopped being made by the scene: on the bench it
varies a tenth as much (variance 4.7 where round four's is 46.6) and carries the frames and the
voices (`see` 0.91). Its next moment is then barely predictable even where it lived: the forward
model refitted online on 150 rounds of its own lived stretches, every decay from 0 to 10 and
either loss, scores −0.02 to −0.10 on held-out stretches; and the bench's rooms sit 3.7 from the
mean of the rooms it lived in, against a variance of 4.7, so a forward model that has learned that
mean misses every new room by more than the moment moves (−1.99; +0.01 with that offset taken
out). The best that anything did there was the running mean of the being's own day so far
(+0.08): the moment of a room it has not lived in follows from what this room has been, which a
forward model fitted to six rooms does not learn. The error then barely tells another room's
moment from the one that came (51%), so `surprise` has nothing to follow, and a silenced locus
coeruleus costs it nothing (0.59 either way).

**Without the decay (the pons and the rest kept).** The moment varies as it did (variance 43.7 on
the bench) and the decay's gift to the self went with it: `feel` 0.16, `monitor` 0.66, `hear`
0.69 (`see` stayed high, 0.84). `predict` −0.68 (with the bench carrying the anatomy's state,
−1.10): the forward model's mean is 5.1 from the bench's mean moment (round four's was 1.9),
and with that offset taken out it scores −0.09. The pons learned a use (its weights' norm
2.6), and what it reads, the workspace's readout, holds the memory's and the self's tokens beside
the moment: on the bench they may sit away from where they were in the rooms it lived in (but the
brain kept without the pons, below, is further off still). Its error told another room's moment
from the one that came in 57% of the pairs over the day; `surprise`
was 0.69 with the bench carrying (above chance), but a silenced locus coeruleus lowered it only to
0.59 (q 1.0), and a silenced cerebellum raised it to 0.84: a prediction that never changes finds
another room's moment the more unexpected more often than this forward model does. The running
mean of the being's own day scores +0.16 here, and a fifth of the present beside four fifths of
that mean +0.17.

The decay and the pons were taken back.

**What round five keeps, trained from scratch** (the surprise chain, the contrast's reach and the
bench carrying the anatomy's state; 900 rounds, seed 0, 1,345 s single-threaded; the matrix is
[`img/lesions-900.json`](img/lesions-900.json), [lesions.md](lesions.md#results-after-round-five-surprise-and-the-world-model-the-seventh-round)
has the table). `surprise` is 0.72 (0.56 to 0.88: above chance), and arousal follows the error
wherever the error follows the unexpected; a silenced locus coeruleus takes it to 0.56 (a deficit
of 0.71, but on 32 pairs q is 1.0: not yet a job the study can count). `hear` 0.81, `see` 0.66,
`read` 0.75 and `monitor` 0.87, every one above round four's (0.75, 0.31, 0.00, 0.76), and ten
parts have a job of their own where round four had six. The world model did not get its job:
`predict` −0.38 (−0.99 with the bench as before; round four's −0.35 and −0.14), and its error tells
another room's moment from the one that came in 52% of the pairs over the day. As in every round
five brain, its mean prediction sits far from the bench's mean moment (6.5, the moment's mean
norm 5.8; round four's 1.9); with that offset taken out it scores −0.12 (round four's −0.07).
Why its mean drifted further from the rooms it had not lived in than round four's did is not
known: the changes it shares with the two brains above are the self-loop's own surprise, the
locus coeruleus's drive of arousal (which reaches the senses' gain and exploration, so what it
lives and how it sees) and the contrast no longer reaching the predictor. One seed each.

**Left.** The next moment of a room the being has not lived in follows from what that room has
been: on every round five brain the running mean of its own day so far scores +0.08 to +0.16 on
the bench, and a fifth of the present beside four fifths of that mean up to +0.17, where a forward
model fitted to six rooms predicts their mean. A forward model that reads a slow trace of the
moment as perceived in this place (or is a residual on it) would carry that without having to
learn six rooms' worth of it; and the anterior cingulate's control, carried over a day, drifts
(lesions.md, round five), so a probe of a whole day measures that loop beyond the three moments
it is ever trained over.

### Round six: the choice follows what it hears

Round five's striatum received which of the four situations it heard, and chose the same in all
four. Round six took that apart on round five's code: trained again from scratch (seed 0) with
every lived moment recorded (its situation, the distribution its choice was drawn from, what it
was paid, the distribution the loss scored and every gradient reaching the policy), and on the
900-round brain's frozen inputs. What stood in the way, one thing behind the other:

| Found | Done |
|---|---|
| **How often each situation comes, and what it did there.** Over the first 250 rounds (4,500 lived moments): a question 3%, a page held out 14%, "where did you leave it?" 15%, a puzzle 15%, none 53% (a situation comes only into a quiet moment). The choice of mind is always drawn from the policy: the caregiver guides the body, never the mind. Thinking was drawn at 82% of the puzzles; replaying at 6% of the memories, reading at 0.9% of the pages and asking at 1 of the 135 questions | — |
| **The loss trained a distribution the choice was not drawn from.** `epistemic.choose` drew at a temperature of one; the lived policy loss scored the choice at the felt temperature (the locus coeruleus's exploration outlet), which that same loss trained. It fell from 1.03 to 0.49 by round 50 and to its floor, 0.31, by round 100. At round 75 the distribution trained put 0.99 on thinking where the one drawn from put 0.84, and at every unrewarded moment (most of them) the difference pushed the top choice up, whatever the situation (a policy gradient is the gradient of what was drawn only under the distribution it was drawn from: Williams 1992). Thinking was 0.85 in every situation by round 75 and 0.98 by round 225; asking was drawn with probability 0.10 at round 25, 0.003 at round 75 and 0.001 after | **in a stretch of life the choice is scored under the distribution it was drawn from** (`LifespanTrainer._policy_loss`); the film's step, whose action is the argmax and not drawn, keeps the temperature. Trained so for 300 rounds the temperature stayed near one for a hundred rounds and the policy no longer collapsed (its top choice 0.3 to 0.5), but it still chose the same whatever it heard. `test_a_lived_choice_is_scored_under_the_distribution_it_was_drawn_from` |
| **What the striatum heard of which words was a hundredth of what it received.** Round five's route read the workspace's word tokens as they enter its stack: the language cortex's tokens pooled by the workspace's four learnt queries, an average over the sentence. On round five's 900-round brain the four sentences differed there by 0.4% of those tokens' length (3% standardized); what the route handed on differed by 0.019, and the striatum's input by 0.028 between situations against 2.43 from scene to scene. On that brain's frozen inputs, a fresh route and policy learning on-policy from the situations' reward told none of the four apart in 600 updates (of 900, one per round) reading the pooled tokens, and three of the four within 300 reading the language cortex's own word tokens | **the striatum attends over the language cortex's word tokens** (`BasalGanglia.hear` reads Wernicke's area's output, its padding never attended to, a moment with no words adding nothing; Yeterian & Van Hoesen 1978). The workspace no longer hands back its entering word tokens, which nothing else read. `test_the_striatum_hears_the_words_the_language_cortex_hands_on_and_nothing_in_silence` |
| **Those tokens are one vector that turns.** In the trained brains the language cortex's word tokens are nearly the same vector (a feature's spread 0.014 to 0.046 of a length of 8.2); they tell words apart only standardized against words, and that vector turns as reading trains the language cortex, faster than a running mean follows: on a 300-round pilot the running mean lagged the words' mean by 4.2 (half a token's length), every sentence was read alike and the attention was even over the words (its entropy the logarithm of their number). A first pilot also counted a silent moment's zeroed column as a word | **each word is taken against the mean of the sentence it came in**, then standardized against words alone (`RunningStandardiser`'s `mask`: never padding, never silence). `test_the_striatum_reads_each_word_against_its_sentence_never_padding_or_silence` |
| **The body's terms taught the route.** 85% of the gradient reaching the route's output came from the body's (the striatum's values of the body's options 0.008 to 0.019, imitating the caregiver's aim through them 0.010 to 0.016, the motor policy 0.003) and 10 to 15% from the policy over its mind (0.002 to 0.004); under one Adam step per weight, the policy's share moved the route a tenth as far | **the body's option values read the same input, but which words it heard is learnt from what its choices of mind earn** (the route's part of their input carries no gradient back). Not tried apart from the centring |

With all of these, on 300-round pilots, the policy began to follow what it heard by round 100 to
200: a puzzle 0.84 to 0.99 (0.17 to 0.35 in the other three), a memory 0.59 to 0.88 (0.21 to
0.34), a page 0.24 to 0.91 (0.05 to 0.35). Not steadily: in each pilot one situation now and then
went over to another's action for 25 to 50 rounds (at round 250 of one, all four went to thinking,
and back by round 275). Questions were learnt in none: one moment in fifty, with someone in view to
answer, and asking drawn at 0.02 there, asking was paid twice in 300 rounds.

**Tried and not kept** (300-round pilots, one seed each): an entropy bonus five times larger
(0.05): the policies were broader and flipped as often, and leaned right in fewer windows; the
film's step without its policy term (its argmax credited with the step's learning progress, which
moved the action every situation favoured): three situations leaned right at rounds 200 to 275,
and at round 300 the page went over to replaying (0.92). Neither was a clear gain on one seed.

**The language cortex was being rewritten by the policy.** Reading Wernicke's area's tokens with
their graph, the policy over its mind made 54% of the language cortex's gradient in a lived step
and 46% in a film's (where its argmax is credited, not drawn). On two 900-round seeds trained so,
hearing was 0.38 and 0.56 and feeling 0.12 and 0.19, below every earlier round (round five 0.94
and 0.66; silencing the scene cortex lifted both to 0.9 to 1.0 in every run: the scene's tokens
swamp what the senses bring the workspace). **The striatum now reads the words without teaching
the language cortex** (its tokens reach it detached: what the striatum learns from its choices is
learnt at its own synapses). Trained so (seed 0, 1,501 s), hearing is 0.69 and feeling 0.56
([lesions.md](lesions.md#results-after-round-six-what-it-hears-the-eighth-round)). On a 300-round pilot of this
code the policy followed three situations by round 225: a page 0.82 to 0.97 (the other three at
most 0.29), a memory 0.97 to 1.00 (at most 0.02), a puzzle 0.61 to 0.98 (at most 0.34).

**At 900 rounds** the choice follows what it hears in some runs and not in others. On the bench's
eight scenes, the probability of each situation's right action when it hears that situation, and
in brackets the most it has in any of the other three:

| Situation (its action) | Round five | Round six, taught line, seed 0 | taught line, seed 1 | Round six (seed 0) |
|---|---|---|---|---|
| a question (ask) | 0.02 (0.02) | 0.007 (0.012) | **0.43** (0.002) | 0.000 (0.000) |
| a page (read) | 0.08 (0.08) | **1.000** (0.632) | 1.000 (0.998) | 0.000 (0.000) |
| "where did you leave it?" (replay) | 0.21 (0.22) | **0.93** (0.915) | 0.000 (0.066) | 0.000 (0.000) |
| a puzzle (think) | 0.51 (0.51) | 0.008 (0.006) | **1.000** (0.068) | 0.996 (1.000) |

By the letter of the round's test (the right action likelier in its own situation than in each of
the other three) the two runs of the taught line pass three of four: the first a page decisively,
a memory by 0.011 (a puzzle brings a replay too) and the puzzle by 0.002 at under 1%; the second a
question and a puzzle decisively and a page by 0.001 (a memory brings reading too). The final
code's run passes none:
every situation went over to thinking (1.00; with nothing heard the choice is spread, thinking
0.26). Silencing the word attention takes away what there is: in the first run the page's lead
(0.42 against up to 0.44) and most of the memory's (0.34 against 0.28 to 0.29, the rest carried by
round four's route on the workspace's tokens as they leave its stack); in the second, every
situation chooses alike (thinking 0.75). Silencing the VTA changes nothing at four decimals: it
teaches the policy, and the policy reads the striatum's input.

**What is left is how it learns, not what it hears.** In the final run the word attention tells
the four apart at 1.00 (nearest centroid, one left out; its spread 9.96 between situations, 0.34
within). In every run some situation went over to another's action and stayed: the puzzle to
replaying (0.91) in the first, the memory to reading (1.00) in the second, everything to thinking
in the third. In the first run's lived stretches after round 900 thinking is drawn at 0 to 17% of
the puzzles and every replay there is paid less than expected (advantage −0.15), so the gradient
points back; but a policy gradient moves an action in proportion to how often it is drawn, the
critic soon expects nothing of a situation it fails, and the learning rate is at its floor. What
pays in one situation is pushed up wherever the situations' input is alike, and an action rarely
drawn in its own situation has nothing to bring it back but the entropy bonus. The question was
learnt in one run of three: one moment in fifty, with someone in view, and asking is paid once or
twice in a few hundred rounds. Values of each action of mind, learnt from what each choice earned
as the striatum learns its values of the body's options, would keep an action's worth where it is
not drawn; that is for the next round.

**Found, not changed.** The body's efference copy for the default mode's foresight
(`training.executed_verbs`, round four) is the caregiver's verb wherever a caregiver offered one,
not where its action was carried out: `world["guided"]` says a guide was offered (always, in a
life with guidance), `world["own"]` which action was sent. In a three-being stretch of six ticks
it gave the caregiver's verb at all 12 moments where the being's own, different verb was carried
out. The striatum's values of the body's options learn the value of its own aim even where the
caregiver's was carried out, while their docstring says "its own or the caregiver's". Both bear on
other rounds' probes (the self-model, the body's aim) and were left for them.

### Round six: saying how it is

Round five left the report saying only how glad it was (`selfreport` 0.68 on the striatum's
900-round brain, 0.60 on the world model's, no lesion counting). Taken apart on those brains,
on 96 felt states of the probe's kind (AUC of its readiness per attribute; hunger 0.56, tired
0.64, unsure 0.80, glad 1.00 on the first, 0.55, 0.65, 0.53, 1.00 on the second):

| Where | What was found |
|---|---|
| The reading | Its readiness was summed over the whole statement, and most of it was not the choice. For hunger the bytes after the first ("ungry" against "ot hungry") spread three times as far as the choice ("h" against "n") and followed valence (r −0.75). "i am sure" and "i am sad" began with the same letter: the two readout directions there had a cosine of 0.68, and the choice for unsure followed valence (r +0.90) |
| The write it reads | The body's channels reached the default mode's write as a ripple. In the probe's quiet moment a unit of energy moved it 0.2, of rest 0.24, of confidence 1.6, of valence 3.7 (its norm 9). In lived moments its norm was 18 and its spread 9.3, the insula's feeling 8.5 of that and the readout 2.7, and a unit of energy moved it 0.1. The default mode's read of the channels (`interoceptive`) was where its initialisation put it: its energy column moves the write 0.26 a unit after 900 rounds, about what it was born with. A ridge read standardises every direction and finds energy (0.97); Broca's area reads the write as one token through a norm, and does not |
| The labels | The felt state's confidence and valence are the self-loop's, one value for a step's six rows (their spread within a step 0.000): glad and unsure had one label a step. Unsure, its confidence below 0.5, was true in 99% of the reports of a 400-round training (88% at 900 rounds); hunger in 20%, tiredness in 25%, none of it in the first 140 rounds |
| The signal | It reaches: in a lived step the report's gradient is 96–98% of the whole gradient on Broca's area and 70–94% on the default mode's projections (a 300-round brain) |

**What the reading can learn, given the states.** Trained on the probe's own kind of states alone
(balanced, every channel independent; only the default mode and Broca's area learning, 32 a
step, from the world model's 900-round brain), the report as it was reached hunger 0.67 and
tired 0.63 in 300 steps at 3e-4; with the default mode's read of the felt state twenty times as
large, 0.95 and 0.98; at 1e-3 and 800 steps, 0.98 and 0.96 as it was. With the default mode's
read of the felt state on a token of its own beside the write, 0.99 and 0.93 in 300 steps at 1e-3
(0.75 and 0.88 as it was); six a step, 0.98 and 0.97 by step 500; six a step with the read below
(each channel against how it usually feels, through a new layer from zero), hunger 0.96 by step
200 and every attribute 0.95 or more by step 300. So the reading can be learnt, slowly, and the
size at which the body reaches it is what makes it slow.

**What the study's training gives it.** Trained from scratch for 300 rounds, the report did not
learn hunger or tiredness even on its own training moments: on round five's code 0.55, 0.60,
0.46, 1.00 on the probe's kind of states; with a first version of the changes below (each answer
its own letter, unsure against a running mean, the balance, and the default mode's existing read
of the felt state as the second token), 0.53, 0.39, 0.41 (unsure against its usual), 0.95. Given
the probe's own kind of states in its cue-conflict moment every step (a screen, not a training to
keep), 0.50 and 0.40, and on those very training moments 0.51 and 0.54: six such states a step,
beside the six it lives, are far fewer than the reading needs. Fine-tuned 150 rounds with only the
report learning and only lived steps, 0.46 and 0.70 on its training moments: the other objectives
were not what stopped it.

**Changed.**

- **Each answer its own choice.** "i am certain" is the opposite of "i am unsure", so after
  "i am " every statement begins with a letter no other begins with; a test holds it.
- **Unsure against its usual.** Being unsure is its felt confidence below how sure it usually is
  where it says how it is: a running median of the felt confidence of the lived moments it
  reports in (`InteroceptiveMonitor.usual`, kept with the self-loop's scales; a mean sat above two
  values in three). The `selfreport` probe asks the same of its states
  ([lesions.md](lesions.md#the-probes), committed before it was run).
- **A rare answer counts as much.** Each answer of the report counts by how rare it has been
  (`report.ReportShares`, a running share per attribute; weights 0.5/share and 0.5/(1 − share),
  the share held within 0.1 and 0.9).
- **Its felt state on a token of its own.** What it says of how it is is spoken from two prefix
  tokens: the default mode's write into speech as before, and its read of the felt state's
  channels, each against how it usually feels (`RunningStandardiser` over its life, rate 1e-4)
  and squashed (`tanh(z/2)`), through a new linear layer, zero at first
  (`DefaultMode.felt_now`, `felt_token`). Broca's area normalises each prefix token on its own, so
  how hungry it is is no longer a ripple on the feeling. A test trains a new default mode and
  Broca's area on moments whose readout and feeling vary as lived ones do: summed into the write,
  hunger stays at chance (0.52 after 200 steps); on its own token, 1.00 by step 150.
- **The states it says how it is in come from its life.** The cue-conflict moment's felt state is
  no longer another row's: each of its channels is drawn on its own from the felt states it has
  said how it is in, a uniform sample over its life (`report.LivedStates`, a reservoir of 2,048).
  A step's rows are six beings at one moment, sharing one valence and one confidence; drawn so,
  every combination of what its life has felt comes up, and no channel can answer for another.
- **Rehearsal.** Each row also says how it felt in eight more drawn states, from the default
  mode's read of each beside this moment's write, held (`LifespanTrainer._rehearsed`): only the
  read and Broca's area learn from it. At 300 rounds, with it and without (one seed each): hunger
  0.66 and 0.53, tired 0.61 and 0.62, unsure 0.65 and 0.53, glad 0.67 and 0.98 (on round five's
  code 0.55, 0.60, 0.46, 1.00).

**Tried and taken back.** Reading the report only at the letter after "i am " (its log-odds, the
rest of the statement left out, so no attribute's answer is diluted by its length): from a trained
brain it learnt as fast; trained from scratch for 300 rounds nothing was learnt, glad included,
on the training moments (0.4 to 0.8 at round 300; on the probe's kind of states hunger 0.47,
tired 0.61 to 0.64, glad 1.00). The default mode's standardiser at its usual rate (0.01): it
followed the last few steps, so a step's felt state read as how it had changed lately, and glad,
which holds for whole stretches, fell to chance on the training moments.

**Trained from scratch (900 rounds, seed 0, 1,147 s).** It did not come: `selfreport` 0.61 (round
five 0.60; the merged code it began from, 0.65 on round five's probe), and no lesion of its parts
counts ([lesions.md](lesions.md#results-after-round-six-saying-how-it-is-the-eighth-round)). On 96 states of the probe's kind,
hungry 0.72 (round five 0.55; the merged code 0.42), tired 0.46 (0.65; 0.80), unsure 0.47, glad
1.00: hunger and tiredness swing by 0.3 between brains that differ in little, and one seed cannot
say what this round did to them. On its own lived moments it is right (hungry 0.88, and 0.95 in states drawn from its
life; unsure 0.77; glad 1.00): what it learnt holds where it has lived and not over the probe's
whole range of each channel. The default mode's read does resolve the probe's states (rest from 0
to 1 reads −0.85 to +0.34 against its life's mean of 0.78 and spread of 0.31; energy −0.83 to
+0.42), and its weight on how glad it is is twice to three times its weight on any other channel
(2.0 against 0.7 to 0.9); held at its mean, tiredness is read better (0.64), so Broca's area reads
the new token the wrong way for it on states it has not lived. Why is not known. How sure it
usually is had risen to 0.76 by the end (the felt confidence of its last lived reports), so the
probe called 89% of its states unsure. Being unsure is now true in 65% of its lived reports (98%
before).

The other probes and what silencing costs are in [lesions.md](lesions.md#results-after-round-six-saying-how-it-is-the-eighth-round).
Against a brain of the merged code trained the same way: `monitor` 0.92 (0.91), `selfmodel` 0.62
(0.53), `hear` 0.94 (1.00), `feel` 0.75 (0.81); `see` 0.25 (0.41), `read` 0.17 (0.33) and
`empathy` 0.32 (0.47) lower, within their intervals but all one way; `surprise` 0.25 (0.31), below
chance in both.

**Left.** The report learns to say what it has felt and not to extrapolate to what it has not:
the probe draws every channel over its whole range and independently, where a life of six rooms
lives in a corner of it. Either the lived range has to widen (bodies that are tired and hungry as
often as not, from the first rounds; a mood that is low as often as high), or the probe should ask
about states drawn from the being's own life. Which of the changes above cost tiredness is not
known: one seed, no ablation at 900 rounds.

### Round six, continued: values for the choice of mind

Round six left the striatum hearing which of four situations it was in and choosing the same in all
four: in every run some situation went over to another's action and stayed there. The merged code
(round six's striatum; its efference copy and its values following what was carried out; round
five's arousal drive) was trained again first, seed 0, 900 rounds (1,114 s of training): **every
situation went over to reading** (a question 0.55, a page 0.90, a memory 0.96, a puzzle 0.91), and
no right action was likelier in its own situation than elsewhere by more than 0.03. Its word
attention still told the four apart at 0.97. What stood in the way, one thing behind the other (seed
0 unless said; the 900-round runs on the 900-round schedule, read every 25 rounds from what it met
and did):

| Found | Done |
|---|---|
| **A question met was paid by who was there after it.** A question comes only into a moment with someone in view, but its payment was judged after the moment's actions were sent: with the right action always taken, 5 of 60 questions met on the study's life went unpaid (8%), in the rarest situation | **paid in the moment it was met** (`Life.rollout`). `test_a_question_met_is_paid_by_who_was_there_when_it_was_asked` |
| **Questions are rare by the life's make, not by a fault.** A situation comes only into a quiet moment, a question only with someone in view. Two of the six beings live in the feeding rooms, where nobody is; in the four social rooms someone is in view at 54% of the moments, but she talks, so only 26% are both quiet and in company. Over 60 rounds with every right action taken: questions 5.6% of the moments, pages 13%, memories 16%, puzzles 16.5% | left as it is: drawing questions more often where someone is in view would let who is in view say which situation it is |
| **A policy's gradient leaves a rarely drawn action where it is** (round six). | **the striatum's values of its actions of mind** (`BasalGanglia.action_values`, zero at first: the striatum's action values, Samejima et al. 2005), each moved only where its action is carried out, by a temporal-difference step whose error is dopamine's (`policy_loss`'s `values`); the choice's logits gain `VALUE_GAIN` times each value. `test_an_action_of_mind_not_chosen_keeps_its_worth` |
| **A value can be carried below nothing.** With values read from the striatum's input and the head still trained: by round 300 a page was read at 0.78 (0.17 elsewhere), reading's value there +0.33; by 350 it was −0.38 as the input moved under it, reading was drawn at one page in a hundred, too seldom to be put right, and no page was read again by round 400 | **the choice reads each value rectified**, worth nothing at worst (`BasalGanglia.forward`) |
| **The head's policy gradient outweighed the values.** It pushes up an action paid in one situation in all of them, and corrects it elsewhere only by how little the critic expects there: with values (unrectified, then rectified) every situation read, or thought, by round 225 to 275 (reading 0.69 in all four at 225, the values about 0.1). Kept beside values that read the words directly (below), at a gain of 40, it reshaped which words the striatum hears faster than the values followed: by round 325 a question's value of asking was −1.18 and every situation replayed (0.59 to 0.79) | **where its choices of mind are carried out, the values choose**: the head's policy gradient and the entropy bonus are left out of the lived loss. The head keeps learning from films' learning progress, and its logits stay in the choice as a habit the values outweigh |
| **A film's step trained which words the striatum hears.** Its argmax, credited with the film's learning progress, is drawn and carried out nowhere; through the striatum's input a film's step put nine times the lived step's gradient on the word attention's query, keys and values, and twice on its output (25 rounds on the merged brain) | **in a brain that lives in a world, a film reads which words it heard without teaching the route** (`Brain.encode`: no world, nothing carried out; a brain with no world has only films to learn it from, and does). `test_a_film_reads_which_words_it_heard_without_teaching_them` |
| **A film's argmax had become the values' favourite.** With the values in the logits, a film credited what the values favour, not the head's own choice, with its learning progress and taught the head about it: the head's margin against reading a page went from −1.6 to −6.8 in a hundred rounds while the values chose reading | **a film's argmax is the head's own**: the values are taken out of a film's logits (`LifespanTrainer._policy_loss`). In the same test |
| **A new brain's attention reads the four sentences nearly alike**, and values reading the striatum's input learn which words only as the attention does, which nothing but the values taught once the head's gradient was gone. Each word is taken against its sentence's mean, and an even attention over them averages to nothing: with its word attention as a new brain's, the merged brain's heads told the four apart at 0.59 (spread 0.20 between situations, 0.10 within; trained, 1.00 at 1.52 and 0.08). Over 225 rounds values reading only the striatum's input told no situation apart | **the values read what the word attention finds as well** (`word_values`, zero at first; `hear` hands on the heads' readout and `into` maps it into the striatum's input) |
| **What the striatum heard moved faster than its values learnt.** On the frozen inputs of a 300-round brain (round six's code with values), a fresh striatum learning on-policy at the life's frequencies passed all four situations within 300 updates; in the life, fine-tuned from the same brain, it passed none in 125 rounds. The language cortex's word tokens moved 3 to 11% of their length a round as reading trained it, and what the heads found in the four sentences moved 5 to 30% of its length a round, as far as the sentences differ from each other within a few rounds; values taught a few moments a round never caught up (a linear turning of words and state as large, on frozen inputs, did not slow them: what moves is which words look alike). The lexicon's rows of the same words moved 1% a round | **the striatum hears the words as the lexicon holds them** (`Brain.encode`, as the scene cortex reads its things' names), read without teaching it. `test_the_striatum_hears_the_words_as_the_lexicon_holds_them_and_nothing_in_silence` |
| **The values taught the striatum's input, which the body reads too.** The striatum's input is the memory, the hypothalamus's pull, the cingulate's control and the default mode's self; the motor cortex and the body's values read the same. Taught by the values' error, a hungry body in the feeding rooms no longer learnt to walk to food and eat it (`test_a_hungry_body_learns_to_walk_to_food_and_eat_it`: 0.15 of its trials on seeds 0 to 2, against 1.00 before; 0.95 with the input read and not taught) | **the values read the striatum's input without teaching it**; which words it heard, the striatum's own attention, learns from them (`BasalGanglia.worth`). In the same test |
| **How far a value moves the choice.** One lived step a round under a learning rate falling to a twentieth: a choice that waits for a value to stand out waits too long. On the merged brain's frozen inputs, with words that pay nothing in two moments of five as in its life, values passed 1 situation of 4 by 450 updates at a gain of 20 and 4 at 40 | `VALUE_GAIN` 40: a value 0.05 above the rest makes an action seven times as likely as each of them |

**Tried and not kept** (seed 0, the 900-round schedule, read every 25 rounds from what it met and
did; each stopped when what it showed was clear):

- values read from the striatum's input, the head's gradient kept, a gain of 10 (no
  rectification): every situation read by round 225; the page learnt by 300, its value
  carried to −0.38 by 350 and never read again by 400. Rectified: every situation thought by 275;
- values alone, from the striatum's input (no head gradient, gain 10): no situation told apart
  by 200, the puzzle beginning at 225;
- values from the input and the words, gain 10, then 20 with a film no longer teaching the word
  route: no situation told apart by 400 (at 20 the words' part of a memory's value reached +0.24
  at round 150 and fell back);
- the same at 40, the head's gradient kept: a question's value of asking −1.18 and every
  situation replaying by round 325;
- the same at 40 without it: the puzzle (1.00) and the page (0.89) by round 175, lost again by
  200, nothing by 450;
- reading the lexicon (the change that made the difference), a film's argmax still the values'
  favourite: all four by round 225 (0.92 to 1.00, at most 0.08 elsewhere), the head's margin
  against the page's reading growing (above);
- with that fixed, the values still teaching the striatum's input: all four by round 300 (0.96 to
  1.00, at most 0.03 elsewhere), and the hungry body's test failing (above).

On the frozen inputs, three things that did not help: a value readout four times faster (at 20:
three of four by 900 updates, as without it), a sharper attention at birth (its query's own part
fifty times larger: no faster at 10), and turning the words and the state a little each update
(no slower).

**At 900 rounds** the choice follows what it hears in every situation, on both seeds (the merged
code, trained again on seed 1 for the comparison, 1,022 s: no situation by 0.2, its lived choices
reading or replaying wherever it was). In the lived stretches of seed 0 all four were met by round
300 (the right action 0.96 to 1.00 in its own situation, at most 0.04 in the others) and stayed met
(1.00, at most 0.00, over rounds 875 to 900); on seed 1 by round 200 (0.92 to 1.00, at most 0.08
elsewhere), and 1.00 (at most 0.00) over rounds 875 to 900. On the bench's eight scenes, the
probability of each situation's right action when it hears that situation, and in brackets the most
it has in any of the other three:

| Situation (its action) | Merged, seed 0 | Merged, seed 1 | This round, seed 0 | This round, seed 1 |
|---|---|---|---|---|
| a question (ask) | 0.03 (0.004) | 0.08 (0.05) | **0.84** (0.000) | **1.00** (0.015) |
| a page (read) | 0.90 (0.96) | 0.51 (0.34) | **1.00** (0.04) | **1.00** (0.000) |
| "where did you leave it?" (replay) | 0.000 (0.07) | 0.27 (0.26) | **1.00** (0.03) | **0.99** (0.004) |
| a puzzle (think) | 0.02 (0.10) | 0.16 (0.22) | **1.00** (0.09) | **1.00** (0.001) |

**Silencing the word attention** (its readout replaced by its mean over the moments measured, as a
lesion does) takes it all away: every situation chooses alike (seed 0: reading 0.43 to 0.44 and
replaying 0.43 to 0.45 in all four, asking 0.02; seed 1: asking 0.95 to 0.97 in all four). Silencing
the values' part read from the striatum's input leaves every margin as it was: the words carry it.
With nothing heard the choice is spread (seed 0: thinking 0.38, replaying 0.29, reading 0.14, asking
0.10), as the values there are small (0.05 to 0.07).

**Silencing the VTA** changes nothing at four decimals, on both seeds: dopamine teaches the values
and the choice reads them, so its silence costs the learning, not the choice already learnt.
Silenced through life instead (its teaching signal held at nothing in every step; seed 0, the same
schedule, 300 rounds), the values never moved from zero and at round 300 every situation chose alike
(the right action 0.12 to 0.13 in its own situation, 0.12 to 0.14 in the others), where the intact
run had met all four (0.96 to 1.00, at most 0.04). Dopamine's job here is to teach the choice, and a
lesion of the trained brain cannot show it.

**What it cost elsewhere.** Hearing (0.44 and 1.00 on the round's two seeds, against 0.94 and 0.50
on the merged code's), the report (0.75 and 0.62, against 0.64 and 0.56) and noradrenaline's rise
after the unexpected (0.47 and 0.62, against 0.36 and 0.75) are no lower taken over both seeds;
feeling (0.44 and 0.53, against 0.94 and 0.66) and reading (0.38 and 0.29, against 0.54 and 0.71)
are lower on both, seeing (0.69 and 0.16, against 0.88 and 0.69) on average, and the cingulate's
`monitor` a little (0.85 and 0.77, against 0.87 and 0.86). The striatum does not reach perception as
the brain runs (silencing it moves none of them); how the round changed what the being lives and
learns from does, and which part of it is not yet taken apart
([lesions.md](lesions.md#results-after-round-six-continued-values-for-the-choice-of-mind)).

**Parameters.** The values add 1,296 to the lesion study's brain (2,046,725) and 23,568 to
`spark-donor` (still 5.07B); a brain without a world has none (where its choices of mind are
carried out nowhere, nothing could teach them, and every configuration's day of training would
leave them dead).

### Round six: the world model

The cerebellum's prediction of the next moment had never scored above a prediction that never
changes (`predict` −0.35 and −0.14 in round four, −0.38 in round five), and silencing it scored
better on `predict` and on `surprise`; on round six's merged code, trained 900 rounds, `surprise`
was below chance (0.31) and a silenced cerebellum lifted it to 0.81 (q 0.01). Taken apart first on
that brain (seed 0, the code before round six's striatum fixes; `predict` −0.21), on its frozen
inputs and on 2,688 moments of its own lived stretches (300 rounds of the study's training,
nothing learned), then on this round's pilots:

| Found | Done |
|---|---|
| **Where its error came from.** Over a next-moment variance of 27.6 on the bench, its mean prediction sat 1.8 from the bench's mean moment: a prediction that never changes, at its own mean, scores −0.12, so that offset was most of the deficit (−0.09 with it taken out). The first moments of each day were the worst (−1.52, −0.79, −0.43 at the first three): the bench starts a being's memory empty, which training never does (a stream's memory goes on from its last stretch), and the prediction from it was small (norm 2.7 at the first moment, 8 later) | the prediction stands on a trace of the place (below), which begins from the moments of the places it has lived in |
| **What the moment is.** Two kinds: with words heard it sits 6.8 from the bench's mean, without 3.3; words in 40% of the moments, and heard next after words 62%, after silence 29%. The room's own mean over the whole day (an oracle) would score +0.11, its running mean over the day so far −0.04 | — |
| **What carries to a room it has not lived in.** Fitted on its lived stretches and scored on held-out stretches and on the bench: every readout of the memory (ridge, λ 1,000 to 1) +0.28 to +0.31 held out and −0.08 to −0.94 on the bench; a trace of the place (a running mean of the moments perceived there, then an exponential trace at a tenth a moment, from the usual moment) +0.32 and +0.00; that trace and a ridge map of how the present stands from it +0.32 and +0.04 to +0.06; the trace and the memory +0.33 and −0.82 to +0.04. What a forward model learns from the memory is the six rooms; the trace carries a new room without learning it | **the forward model predicts the next moment as a correction on a slow trace of the moment as perceived in this place** (`Cerebellum.place`, below) |
| **The surprise probe on that brain.** At the two moments of each day it asks about, the moment that came was mostly one with words (8 to 10 from the prediction) and another room's mostly a silent one (2.5 to 4): the error was larger for the moment that came in 69% of the pairs, for the cerebellum's prediction and for one that never changes alike, and arousal followed the error (r 0.91 between the pairs' differences) | weighed by precision (tried and taken back, below) |
| **The bench perceived the moment its own way.** `Brain.moment` grades its last prediction against the moment as the EMA copy perceives it, in training, in a life and in a conversation; the bench never handed it the copy, so it perceived through the brain's own modules (0.5 to 1.3 from the copy's moment on 900-round brains, whose norm is 8.7 to 9.0; 10.9 on the first 300-round pilot of this round's code, where the trace took in the wrong moment: `predict` −0.88 on the bench as it was, +0.05 as it is now) | **the bench hands the brain the EMA copy, as a life does** (its rule committed before it ran: [lesions.md](lesions.md#the-probes)); the baseline's probes are the same on both benches to 0.02 |

**What the cerebellum does now** (`brain/regions/cerebellum.py`):

- **The trace of the place** (`Cerebellum.place`). Each moment as perceived (`perceived_target`,
  the EMA copy where the caller has one) moves the trace of where it is by `1 / seen`, never less
  than `PLACE_RATE` (a tenth: a running mean of the first ten moments, an exponential trace after).
  A new place begins from the usual moment of the places it has lived in (`usual`, a running mean of
  the lived stretches' moments in training: a film is not a place it lives in), counted as one
  moment. It is the anatomy's state (`sources["anatomy.place"]`, `["anatomy.place_seen"]`), so the
  bench, a conversation and a life carry it moment to moment, and training carries it from step to
  step and a life from stretch to stretch with each stream's memory (`LifespanTrainer._resumed_places`,
  `Life._places`). Every window's moment is perceived in a training step now, the first too.
- **The prediction stands on it**: `place_gain` times the trace, plus a correction read from the
  memory (the forward model's residual blocks and head, as before). The gain is one in a new brain
  and zero in a life that gains it (`checkpoint.QUIET_FOR_A_LIFE`), which predicts what it did; it
  is not learnt (below). Without a place (a caller that has none) the usual moment stands in.
- **The correction shrinks toward nothing** after each step, `Cerebellum.DECAY` (1) times the
  step's learning rate beyond the optimizer's decay, weights and biases (decoupled, as AdamW's:
  Loshchilov & Hutter 2019; ridge's shrinkage, Hoerl & Kennard 1970): it keeps what the error asks
  of it step after step, not what fitted the six rooms. At ten (the pilots' and the first 900-round
  runs') the correction was nothing (its mean 0.11 on the bench), the world model's error no longer
  reached the memory through it, and a hungry body no longer learnt to walk to food within a hundred
  steps (`tests/test_embodiment.py`: 0.3 where it needs 0.4); at three it learnt under one of the
  suite's interpreters and not under the other (0.15); at one and with no shrinkage, under both.
- The contrast's gradient reaches what the cerebellum read through the whole predictor with its
  weights held (`_held_prediction`), the memory's part with its graph and the trace's without.

No parameter is added: `place_gain`, `usual` and `usual_seen` are buffers (`cerebellum.place_gain`
and `cerebellum.usual` in `checkpoint.ADDED_SINCE`; the gain in `QUIET_FOR_A_LIFE`). The spark-donor
brain is 5,068,591,111 parameters, as it was.

**Tried and taken back**, on 300-round pilots (seed 0, the bench with the EMA copy; the baseline's
probes on the bench as it was, which differs from it by at most 0.07 on `surprise`):

| Pilot (300 rounds) | `predict` | silenced | `surprise` | silenced | Changed most elsewhere |
|---|---|---|---|---|---|
| this round's baseline (00d6d6d) | −0.33 [−0.41, −0.26] | −0.30 (p 0.47) | 0.34 | 0.31 | — |
| the trace, the memory's correction and a map from how the present stands from the trace (zero at first) | 0.05 [−0.12, 0.21] | −1.25 (q 0.01) | 0.61 | 0.66 | `read` 0.83 (0.25), `hear` 1.00 (0.44), `feel` 1.00 (0.69) |
| the trace and the memory's correction | 0.08 [−0.05, 0.19] | −0.26 (q 0.005) | 0.53 | 0.63 | `selfother` 0.10 (0.85) |
| the trace and the correction shrunk at ten | 0.15 [0.03, 0.28] | −0.86 (q 0.01) | 0.59 | 0.88 (p 0.02) | `read` 1.00, `salience` 0.00 (0.50), `selfother` 0.50 |

- **A map from how the present stands from the trace** (`from_place`, a zero-initialised linear map
  of the moment less its trace). Trained on films and lived stretches alike it learned that a
  deviation lasts (eigenvalues up to 0.78), where on the bench words come back after words 62% of
  the time and after silence 29%: on that pilot's bench the trace alone scores +0.14 and with the map
  +0.06.
- **The memory's correction left as it was fitted.** Its mean on the bench was 1.7 and its spread
  cost as much again: the trace alone +0.18, with the correction +0.08 (+0.14 with its mean taken
  out).
- **The gain on the trace learnt.** At 900 rounds it reached 1.11: training's moments drift as it
  learns, and a gain past one keeps up with a trace that lags them; no room on the bench drifts, and
  the prediction missed every room by 0.8 (`predict` 0.12 [−0.00, 0.25] against 0.15 [0.04, 0.26]
  with the same trace at one).
- **Surprise weighed by precision** (the error against the inverse of its errors' running
  covariance, scaled so that errors spread evenly weigh what they always did, shrunk toward their
  mean variance: Feldman & Friston 2010; Ledoit & Wolf 2004). Learnt from training's errors, it
  lifted the first pilot's `surprise` from 0.48 to 0.61 on the same brain, but a conversation's
  surprise then sat below any training's (`tests/test_continuity.py`: median 0.33 against 0.66, and
  arousal outside training's range): training's errors carry its dropout and its senses' masks, and
  the precision weighed up exactly the directions those fill. Learnt from the errors of the moments
  the life lives (its rollout), trained 900 rounds: the lived errors had two directions of variance
  4.4 and 1.3 against a mean of 0.1, so every other direction weighed up to a hundredfold; `surprise`
  0.31, and silenced 0.78 (q 0.02); applied to training's noisier errors it made the self-loop's
  surprise erratic, and `feel` fell to 0.50 (0.94), `monitor` to 0.70 (0.88), `act` to 0.65 (0.83).
  On that brain no weighing tried ordered the probe's pairs: the plain error 0.44, the lived
  precision 0.31, a precision from the bench's own errors 0.38, one that only discounted the
  loosest direction 0.50.

**Trained 900 rounds (seed 0)** on the way to the kept code, each against this round's baseline
(00d6d6d, the same seed, its full matrix), on the bench with the EMA copy; the silenced columns from
a matrix of the cerebellum and the locus coeruleus alone (p, paired permutation):

| 900 rounds, seed 0 | `predict` | cerebellum silenced | `surprise` | cerebellum silenced | Fell below the baseline's interval |
|---|---|---|---|---|---|
| baseline | −0.27 [−0.37, −0.18] | −0.19 (p 0.07) | 0.56 [0.38, 0.72] | 0.69 (p 0.51) | — |
| shrunk at ten, surprise weighed by the lived errors' precision | 0.12 [−0.03, 0.26] | −0.57 (p 0.0005) | 0.31 [0.16, 0.47] | 0.78 (p 0.0015) | `feel` 0.50, `act` 0.65, `monitor` 0.70 |
| shrunk at ten, the gain on the trace learnt (1.11) | 0.12 [−0.00, 0.25] | −0.89 (p 0.0005) | 0.64 [0.47, 0.80] | 0.72 (p 0.61) | `monitor` 0.81 |
| shrunk at three, the gain one | 0.11 [−0.01, 0.23] | −0.44 (p 0.0005) | 0.69 [0.53, 0.84] | 0.66 (p 1.0) | `see` 0.59, `monitor` 0.72, `learning_stability` 0.71 |

In every one the prediction beat one that never changes and silencing the cerebellum cost it (a
drop of 0.44 to 1.0, p 0.0005); none had its interval above zero. How much the trace alone scores
moves between trainings that differ in little (+0.15 at ten, −0.02 at three, where the memory's
correction added +0.13).

**What round six keeps, trained from scratch** (the correction shrunk at one; 900 rounds, seeds 0
and 1, 1,288 s and 1,491 s on a shared machine; the matrices and the table are in
[lesions.md](lesions.md#results-after-round-six-the-world-model-the-eighth-round)). It did not
come:

- **`predict`** is above a prediction that never changes on both seeds (0.09 [−0.02, 0.21] and
  0.04 [−0.04, 0.11]; the baselines −0.27 and −0.97), and silencing the cerebellum costs it (to −0.88 and
  −0.38, p 0.001 or less), but neither interval clears zero, so the study counts no deficit.
  On seed 0 the trace alone scores 0.15 and the correction from the memory takes 0.05 of it (its
  mean on the bench 0.89, its spread 0.73).
- **`surprise`** is 0.52 and 0.47 (the baselines 0.56 and 0.56), and silencing the cerebellum
  lifts it to 0.84 and 0.91: on seed 0 not a rise the study counts (q 0.19), on seed 1 one it does
  (q 0.038).
- **Elsewhere** (each seed against its own baseline's interval): on seed 0 `selfother` fell (0.95
  to 0.50), and `learning_stability` (0.87 to 0.78) and `empathy` (0.51 to 0.38); on seed 1 `hear`
  (0.94 to 0.56), `feel` (0.50 to 0.22), `selfreport` (0.94 to 0.63), `learning_stability` (0.86 to
  0.72) and `choose` (1.00 to 0.97). `read` rose on both (1.00 and 0.50 from 0.21 and 0.29), and on
  seed 0 three more parts have a job of their own (the auditory and language cortices and the
  cingulate). Which probes fall differs between the seeds.

**Left.**

- The next moment of a room it has not lived in is predictable here only as far as the room is (the
  trace alone scores −0.02 to 0.15 on the 900-round brains, the room's own mean over the whole day
  0.11 to 0.25), and the
  probe's interval over its 184 moments is ±0.12: a prediction about as good as the room's mean is at
  the edge of what this bench can count. What else in a moment the next one follows from (words come
  back after words two times in three) is what a correction from the memory, fitted to six rooms,
  could learn, and it did not carry to new rooms with any shrinkage tried.
- `surprise` asks about two moments of each day; on these benches the moment that came was mostly one
  with words and the other room's mostly a silent one, so an error that does not foresee words finds
  the moment that came the more surprising, and arousal follows the error. No weighing of the error
  tried ordered those pairs; the probe's verdict moves with which moments the day happens to give.
- Every probe swings between seeds as much as between versions (the baseline's `see` 0.78 and 0.22,
  `feel` 0.94 and 0.50, `salience` 0.00 and 0.88): one seed each cannot say what the world model's
  change did to them.
- Shrinking the correction is a trade: at ten the prediction stood on the trace and the memory no
  longer learnt from the world model (a hungry body did not learn to eat); at one it learns, and the
  correction costs the prediction in new rooms.

### Round six: the felt body

Round six, continued, left two things: the felt state and the words reached the workspace's readout
less after the values for the choice of mind than before them (`feel` 0.44 and 0.53 against the
merged code's 0.94 and 0.66, `read` 0.38 and 0.29 against 0.54 and 0.71), and the report said how it
was in the states it had lived and not on the probe's, where every channel is drawn over its whole
range (hungry 0.72, tired 0.46, unsure 0.47 on 96 states; `selfreport` 0.61, no lesion counting).
One change to the life it lives went most of the way on both.

**The bench.** The merged code (8b1e79b) trained again from scratch, 900 rounds, seeds 0 and 1
(1,216 s and 1,220 s of training): `feel` 0.56 and 0.22, `read` 0.54 and 0.17,
`selfreport` 0.81 and 0.74; on 96 states of the probe's kind hungry 0.79 and 0.75, tired 0.81 and
0.78, unsure 0.61 and 0.69, glad 1.00 and 0.89. Its choice of mind met all four situations on both
(each right action 0.94 to 1.00 in its own situation, at most 0.06 in the others). On seed 1
silencing the scene cortex lifts `feel` to 1.00 and `read` to 1.00, on seed 0 `read` to 1.00: the
scene's tokens swamp the readout, as in every matrix since round five
([lesions.md](lesions.md#results-after-round-six-the-felt-body-the-eighth-round)).

**A probe moves between snapshots.** On a 300-round pilot a probe moved by up to half its range
between snapshots 25 rounds apart (`read` 0.17, 0.58 and 0.17 at rounds 225, 250 and 275 of one run;
`feel` 0.28 to 0.81 within 75 rounds of another). Each pilot here is scored by its mean over seven
snapshots (rounds 150 to 300, every 25), on the 900-round schedule, so the 300-round brain is the one
a 900-round run passes through (training is deterministic for a code and a seed: the bench's
300-round snapshot, trained twice, was the same brain).

**What cost `feel` and `read`.** One change at a time on the merged code, seeds 0 and 1 (each cell
the mean over the seven snapshots; – not run):

| On the merged code (8b1e79b) | `feel` s0 | `feel` s1 | `read` s0 | `read` s1 |
|---|---|---|---|---|
| as it is | 0.64 | 0.51 | 0.24 | 0.42 |
| the values taken out (00d6d6d, with a question paid when it is met) | 0.84 | 0.77 | 0.56 | 0.52 |
| the lived step's policy gradient and entropy bonus sent again into what the striatum chooses from, not into its head (candidate 2) | 0.93 | 0.38 | 0.76 | 0.47 |
| the same, the word route held | 0.51 | – | 0.64 | – |
| its mind brings no words: no page, no episode, no question aloud (candidate 1) | 0.76 | 0.33 | 0.45 | 0.36 |
| a film teaches the word route again | 0.74 | 0.75 | 0.35 | 0.38 |
| the striatum hears the language cortex's tokens, not the lexicon's rows | 0.52 | 0.53 | 0.35 | 0.28 |
| the values' error does not reach the memory through the word attention's query | 0.49 | 0.61 | 0.33 | 0.33 |
| how sure it usually is learnt where it lives (below) | 0.51 | 0.42 | 0.34 | 0.34 |
| that, and a new day every 75 ticks (below) | **0.99** | **0.95** | **0.80** | **0.92** |
| that, with the values taken out | 0.59 | 0.80 | 0.32 | 0.57 |

Taken out together, the values' changes gave both back on both seeds. Put back one at a time, none
gave both back on both:

- *Candidate 1, more words after its situations, is not what happened.* The being lives with fewer
  words its mind brings, not more. On round six, continued's own logs the merged code before it read,
  replayed or asked at 71-83% of its lived moments (it read at 59% of them over its first 300 rounds
  on seed 1), the values' code at 47-64% (their 900-round runs, by stretches of 300 rounds).
  Taking those words away entirely lifted seed 0 a little (`feel` 0.76, `read` 0.45) and seed 1 not
  at all (0.33 and 0.36).
- *Candidate 2, the policy's gradient no longer reaching the memory,* lifted seed 0 most of all
  (`feel` 0.93, `read` 0.76; the choice still met all four situations by round 200) and seed 1 not
  at all (`feel` 0.38); with the word route held it lifted neither. The objective audit (6 rounds,
  nothing learnt) puts the policy's whole gradient on the prefrontal cortex at most at 0.09 of norm,
  against 0.5 to 3.5 for imitation's and the world model's, with the values and without them: too
  little to carry the readout by itself.
- *Films no longer teaching the word route* is the one part that, put back, lifted `feel` on both
  seeds (0.74 and 0.75, most of the values' 0.84 and 0.77), but not `read` (0.35 and 0.38), and it
  cost the choice of mind what round six, continued, found it costs: a memory's replaying leaked
  into the other situations (up to 0.93 on seed 0 and 0.63 on seed 1 at round 150, 0.23 and 0.35 at
  round 300) and a question was met at 0.02 to 0.77 on seed 0 and 0.03 to 0.99 on seed 1. Not a fix.
- *The striatum reading the lexicon* moved neither (`feel` 0.52 and 0.53, `read` 0.35 and 0.28),
  nor did the values' error reaching the memory through the attention's query (0.49 and 0.61,
  0.33 and 0.33).

What every low score shares is what the readout keeps of the felt state across two surroundings. A
ridge read of each channel from the workspace in one surroundings, tested in the other (64 states):
energy and rest reach it at most a tenth of their variance in every brain, trained any way; what
carries `feel` is valence, arousal, confidence and sleep pressure, where they survive the change of
scene (the merged code's seed 1 at 300 rounds: valence 0.09 and arousal −0.60, with the values taken
out 0.68 and 0.51; with the new days 0.85 and 0.37).

**What gave both back, on both seeds and further than taking the values out, is a life whose body
varies** (the felt body, below): `feel` 0.99 and 0.95, `read` 0.80 and 0.92 on the pilots, and at
900 rounds `feel` 1.00 and 0.91, `read` 1.00 and 0.46 (on seed 1 still below the merged code's 0.71
before the values, and silencing the scene cortex still lifts it to 1.00), the choice of mind
meeting all four situations on both. And with the days, taking the values out costs both instead: `feel` 0.59 and
0.80, `read` 0.32 and 0.57. What the values cost was not a property of the values: in the rooms as
they were, taking them out gave the senses back; in rooms whose days move the body, taking them out
took them away. The readout's balance between the scene and the rest is fragile, and how a life
trains it decides it more than any one part of the values does; which of the values' parts tipped it
in the old rooms is not separable on two seeds at 300 rounds. The change kept is the life's, not the
values': they stay as round six, continued, left them.

**Saying how it is on states it has not lived.** Found:

| Found | Done |
|---|---|
| **How sure it usually is was learnt from films as well.** Being unsure is its felt confidence below how sure it usually is where it says how it is in its life (a running median). Every step that said how it was moved the median, a film's included, and a film's felt confidence was 1.00 where in the rooms it was 0.30 to 0.45 (the bench's two 900-round brains, 30 rounds each). Half of what the median took in was a film's, so it wandered between the two: 0.62 and 0.46 at the end of the two lives. Unsure was true in 93% of seed 1's lived reports over its life (84-100% in a stretch), and the probe asked about a usual that was neither its life's nor a film's | **only a lived step tells it how sure it usually is** (`LifespanTrainer._self_report`); a film's report is told against that usual and leaves it as it was. `test_how_sure_it_usually_is_is_learnt_where_it_lives_and_not_in_a_film` |
| **Its body lived in a corner.** Each being joined fed and rested, the caregiver fed it at 0.6 of its energy (`caregiver.py`), and the two kitchens never tired it (no bed, and their fatigue rate the default). Over the bench's lives hunger was true in 20-37% of the lived reports, tiredness in 19-31%, in the first 150 rounds 17-18% and 4%; its energy's lowest twentieth was below 0.18 to 0.30, its rest's below 0.34 to 0.57. The probe draws every channel over its whole range | **each day of its life begins hungry or fed, rested or tired** (`FakeWorld`'s `day_ticks`: its energy and rest drawn anew over their whole range each day and on joining, on a generator of its own, so the room and Ada do what they did); the study's rooms have a day every 75 ticks (`lesion_study.DAY_TICKS`, 36 days of a 900-round life). Hunger is then true in 39% of the lived reports, tiredness in 57%, unsure in 55%, glad in 40% (seed 0), from the first rounds (37%, 55%, 61%, 45% in the first 150). `test_each_day_of_its_life_begins_hungry_or_fed_rested_or_tired` |
| **What confused the report off its life.** On the bench's 900-round brain (seed 0), each attribute read alone, every other channel at its lived mean, is said truly at 1.00 on the probe's states; drawn over its range beside it, valence costs hunger 0.20, tiredness 0.14 and being unsure 0.15, rest costs hunger 0.11, energy costs tiredness 0.06 and being unsure 0.14. On seed 1, hunger read alone at the others' lived means was said the wrong way round (0.25). What it learnt was right where its life had been and nothing beyond | the days above: each channel lived over its range, beside the others drawn as they come |

How it went: in the pilots the report on the probe's states was no better at 300 rounds with the days
than without (hungry 0.51 and 0.51, tired 0.48 and 0.38; without them 0.54 and 0.62, 0.69 and 0.47):
it learns from more kinds of state, and comes later. At 900 rounds it came on seed 0: hungry 0.89,
tired 0.80, unsure 0.80, glad 0.99 (96 states of the probe's kind; the bench 0.79, 0.81, 0.61, 1.00),
`selfreport` 0.90 [0.81, 0.97], and silencing the default mode or the insula takes it to chance
(q 0.010). On seed 1 hungry 0.77, unsure 0.82 and glad 0.99 came (the bench 0.75, 0.69, 0.89),
`selfreport` 0.82 [0.70, 0.91], the same two lesions counting (q 0.011; on the bench q 0.051), and
tiredness did not: 0.43 (the bench 0.78). On its own lived moments seed 1 says how tired it is at
0.69 to 0.83 (seed 0 0.91 to 0.95; 30 rounds, nothing learnt); on the probe's states its read of the
felt state on its own token says it the wrong way round (0.40 with the write into speech held at its
mean, 0.59 with the read held), and with every other channel at its lived mean, rest drawn alone is
said wholly the wrong way (0.00; seed 0 1.00). What seed 1 learnt of tiredness is weak where it lives
and turned over in the probe's quiet moment; why is not known
([lesions.md](lesions.md#results-after-round-six-the-felt-body-the-eighth-round)).

**Tried and not kept.** Sending the lived step's policy gradient and entropy bonus back into the
striatum's input with the head held (candidate 2, above): the largest lift on seed 0, none on seed 1,
none on seed 0 with the word route held. How sure it usually is learnt where it lives, alone, moved
nothing at 300 rounds (unsure 0.63 and 0.71, the bench 0.59 and 0.70); it is kept as the fix of a
fault, with the days.

**Parameters.** None added: the days are the life's, not the brain's.

### Round eight: salience's pathways, the readout's balance, its own voice

Round seven, continued (525897d) counted `feel` and `selfreport` on all three seeds and left three
things ([lesions.md](lesions.md#results-after-round-seven-round-sixs-parts-together-the-ninth-round)):
salience counted on none, a readout whose streams crowded one another out (`read` on one seed, `see`
on another), and drops not taken apart (`gain`, `predict`, `selfother`, `see` and `read` on one seed
each). An audit of the same code added a fourth: its own voice was told by labels its world gave it,
not by what it did. Taken apart on round seven's and the merged code's 900-round brains, nothing
trained:

| Found | Done |
|---|---|
| **Pain reached the insula and stopped there.** In the probe's twins a bump that hurts (pain 0.8) moved the anterior insula's feeling by 0.83, 0.56 and 0.59 (round seven, continued, seeds 0 to 2; its spread over the sixteen calm scenes 0.69, 0.33 and 0.59) and the amygdala's salience by 0.0002 or less: the amygdala reads the memory and the four appraisals it is handed, and the memory moved by 0.01 to 0.19 | **the amygdala's lateral nucleus takes in the felt state as the insula holds it** (below) |
| **The crying face reached only the temporoparietal junction.** Its reading of the crying person (crying, "ow! stop it!") was −0.27 against +0.05 calm on seed 0, +0.05 against +0.09 on seed 1, −0.14 against −0.02 on seed 2; salience moved −0.006, −0.002 and +0.001, by the words. In the rooms the person's face is crying in 93 of the 1,272 moments she is in view (7%; 600 ticks in each of the four rooms, the caregiver acting), and someone in view is upset below −0.3 in 9% of all moments | **and each person in view: the cues of their face and voice and the junction's reading of them** (below) |
| **Salience's label was one number per step.** The larger of the arousal target (per moment, since round five) and the valence target's size (the step's learning progress against what was expected: one number for all its moments, \|valence\| 0.81 to 0.90 on the mean); what mattered was added on top of that, and counted for little | **the label is about the moment** (below) |
| **The felt state's term pulled on the readout four to ten times as hard as a sense's.** The norm of each term's gradient on the readout over six lived steps (nothing learnt): the felt state 0.48, 0.40 and 0.37 (round seven, continued, seeds 0 to 2), sight 0.045, 0.16 and 0.065, words 0.048, 0.16 and 0.097; on round seven's seed 2 0.38, 0.08 and 0.05. Where its body reached the readout it took the words' place: `read` on seed 1 falls to 0.50 with only the second surroundings' body changed (0.79 with only its scene changed); on seed 2 to 0.42 (0.92). Where its body could not reach it (round seven, its columns near zero), the readout took the scene in its place: on seed 2 `see` 0.12 with only the scene changed, 0.91 with only the body | **the readout's streams are weighed against each other** (below) |
| **`gain` fell because sight's mark on the readout shrank.** The sixteen views spread the readout by 0.0001, 0.0011 and 0.0057 (round seven, continued; a readout normed to about 8.3), the merged code's by 0.0040, 0.0036 and 0.0017; two draws of heavy noise moved it by 0.0001, 0.0017 and 0.0017 (the merged 0.0011, 0.0014, 0.0004). With the surroundings the same, noise alone takes `gain` to 0.28 and 0.19 on seeds 0 and 1 (the merged 0.59 and 0.50): the felt state's term, above | the same |
| **`predict` fell because what it predicts stopped varying.** Over the bench's 1,472 moments the moment the world model is trained to predict (perception through the EMA copy) spread by 7.66 and 0.31 (round seven, continued, seeds 0 and 2; round seven's seed 2 0.035), the merged code's by 31.0 and 24.0; the cerebellum's error fell with it (9.5, 0.62 and 0.089 against 32.6 and 25.5), less than the spread did, and an R² against the mean is the ratio (seed 2: −0.97, of which the prediction's offset from the mean is 0.24 of 0.62) | the same: the readout perception makes is what is predicted |
| **`selfother` on the merged seed 0 was the voice token's `own` flag.** With the words made the same for both (only the voice token differing) it was told at 0.95, with the voice token the same 0.75; round seven, continued, 0.70 and 0.65. The flag was a label its world gave it | **its own voice, by what it did** (below) |
| **Its own voice was labelled, and its efference copy one bit.** Its lines came back as text marked "me: ..." and as a voice token with an `own` flag; its efference copy said only that it spoke, on the moment after. On the study's brain (the merged code) its own voice was told apart by the sound (1.00, as well with the copy shuffled) and the double (another speaking in its voice) not at all (0.54); on round seven, continued's seed 0 (900 rounds) 1.00 by the sound and 0.59 (its auditory pathway 0.38, its self 0.59). WavLM's speaker embedding reached only the people memory's voice prints | **its own voice, by what it did; who is speaking, heard** (below) |

**What round eight changes** (a42f9f0):

- **The amygdala's lateral nucleus** (`Amygdala.weigh`, `lateral`): the felt state as the insula
  holds it (`Insula.carry`: its pain among it) through one linear weighing (`lateral.body`), and,
  for each person in view, the cues of their face and voice (`empathy.cues_of`: crying, frowning, a
  raised voice, a sob ...) with the temporoparietal junction's reading of them (`other_valence`)
  through another (`lateral.others`), the one weighed most counting; added to the slow appraisal's
  salience before its sigmoid (`AffectCore`'s `salience_drive`). Zero at first; its inputs read
  without being taught (detached) and at eight times their size (`LATERAL_GAIN`: under Adam a
  weight moves about the same each step whatever its size, so its inputs' size sets how fast what
  it makes of them can change). The insula's and the faces' and voices' pathways to the amygdala
  are in [brain-anatomy.md](brain-anatomy.md#the-pathways-added-each-with-its-anatomical-basis).
- **Salience's label is about the moment** (`affect.salience_target`): something new (the arousal
  target: its surprise against what it usually meets) and, in a lived moment, what mattered in it
  (`LifespanTrainer._what_matters`: its pain, the most upset person's distress, the hurt the moment
  brought), as the chance of any of them, each moment its own. The hurt a tick brought its body
  where its world says what happened (a bump) is recorded with the tick (`life.hurt_of`); a new
  day's hurt is not. The valence target is out of it.
- **The readout's streams are weighed against each other** (`LifespanTrainer._balanced`): each
  stream's term scaled so its gradient on the readout is no larger than the median stream's, from
  the step and taking no gradient; the louder scaled down, none raised (Chen et al. 2018's
  normalization of tasks' gradients at the layer they share, held to a ceiling).
- **Its own voice, by what it did.** Nothing it hears says a voice is its own: each line is the
  speaker's as its world names them, its own as anyone's, and a voice token carries no `own` flag.
  The efference copy carries what it said and when (`senses.speech_copy`): the words its ear's
  window should hold by its plan (from the moment after they were sent, a quarter second a word at
  its pace) and whether it is speaking, how much of the window, how far through the line. The
  cerebellum's forward model of its voice (`cerebellum.speech`, live in a new brain, zero for a life
  from before) turns that into the sound it expects, and the hearing pathway takes it from what the
  auditory cortex hands on (`embodiment.wiring.discharge`); where its ear holds sound while it
  speaks, the forward model learns the sound of its voice. The own-voice measure shuffles the whole
  copy, the action's and the speech's, as its control.
- **Who is speaking, heard** (borrowed senses): the frozen speaker model's embedding of the window
  (`frozen.voice_specs`) into every hearing token (`auditory_cortex.voice`, zero at first), given
  with the moment or asked of the feature source; a training run asks the hosts for it too
  (`regionparallel/launch.py`, one line), for the raw sound of a life lived in a world.

**Parameters.** In the tiny brain the lateral nucleus has 36 (25 for the felt state's channels,
11 for each person) and the forward model of its voice 4,352: 2,054,273 in all (round seven,
continued, 2,049,885). The spark-donor brain is 5,072,909,411 (5.07B; 5,068,663,855 before): the
forward model of its voice 4,202,496, who is speaking into borrowed hearing 43,024, the nucleus 36;
the map regenerated.

**Tried and taken back**, on 300-round pilots (seeds 0 and 1, the 900-round schedule; each brain
measured on 13 probes and 12 parts):

- *The lateral nucleus through a layer of its own, from the anterior insula's feeling* (its
  vector, normed, through a hidden layer 64 wide, its output at zero; the people through another):
  after 300 rounds salience followed its pain on lived moments at r 0.14 (seed 0), and in the
  probe a bump that hurts moved it by +0.0008 and +0.003 (seeds 0 and 1): the output layer's weights
  had grown to a norm of 0.07 and 0.13.
- *A linear weighing of the felt state's channels and of each person's cues, read at their own
  size:* a bump moved salience by +0.038 and +0.039, but it weighed a pain of 1 at 0.15 to 0.19 of a
  logit and a crying face at 0.04 to 0.12 (four pilots), where the label asks about 2; on one seed
  the crying half fell to −0.09 (the words "ow! stop it!" moved its memory by 3.3, against a spread
  of 0.23 over the calm scenes) and `salience` was 0.50. Read at eight times their size (kept): a
  bump +0.26 and +0.17, a crying face +0.14 and +0.15, `salience` 1.00 on both.
- *The readout's streams weighed to their mean* (every stream's gradient on the readout made the
  same: the louder lowered, the quieter raised), against held to the median (kept) and against not
  weighed at all, the same code otherwise (before its own voice; the linear nucleus at its own size):

  | 300 rounds, seeds 0 and 1 | to the mean | to the median (kept) | not weighed |
  |---|---|---|---|
  | `read` | 0.17, **1.00** | **1.00**, **0.75** | **0.67**, **0.62** |
  | `hear` | **1.00**, **1.00** | **1.00**, **1.00** | **0.38**, **0.69** |
  | `see` | **0.94**, **0.88** | **1.00**, **0.84** | **0.88**, **0.94** |
  | `feel` | **1.00**, **0.91** | **1.00**, **0.81** | **0.28**, **1.00** |
  | `gain` | 0.19, **0.38** | **0.34**, **0.28** | **0.28**, **0.34** |

  On the round's own code (its own voice, the nucleus at eight times) the two 300-round pilots had
  `see` 0.88 and 0.91, `hear` 0.94 and 0.94, `read` 0.83 and 0.83, `feel` 0.78 and 1.00, `gain` 0.50
  and 0.50, `salience` 1.00 and 1.00, each its part's own job on both.
- *Who is speaking through a full map of the speaker embedding* (512 by the width): the 16gb card's
  training estimate went to 14.403 GB, past its ceiling of 14.4 (14.399 before); through 16
  dimensions it is 14.399.

**Round eight, trained for the record** (900 rounds, seeds 0, 1 and 2; the matrices and the rule's
verdict are in [lesions.md](lesions.md#results-after-round-eight-saliences-pathways-the-readouts-balance-its-own-voice-the-tenth-round)):

| 900 rounds | continued, s0 | s1 | s2 | round eight, s0 | s1 | s2 |
|---|---|---|---|---|---|---|
| `salience` (the amygdala's) | 0.31 | 0.44 | 0.75 | **1.00** (own job) | **1.00** (own job) | **1.00** (own job) |
| `feel` (the insula's) | **0.97** (own job) | **0.97** (own job) | **1.00** (own job) | **1.00** (own job) | **0.94** (own job) | **0.22** |
| `selfreport` (the default mode's) | **0.81** (own job) | **0.82** (own job) | **0.82** (own job) | **0.92** (own job) | **0.73** (q 0.082) | **0.75** (q 0.092) |
| `read` | **0.83** | **0.38** | **0.46** | **1.00** | **0.79** | **0.83** |
| `see` | **0.88** | **0.81** | **0.69** | **0.94** | **0.84** | **0.72** |
| `hear` | **1.00** | **0.94** | **0.88** | **1.00** | **0.75** | 0.38 |
| `gain` | **0.28** | 0.19 | **0.47** | **0.44** | **0.38** | **0.25** |
| salience against its pain, lived moments (r) | 0.23 | 0.27 | −0.08 | 0.53 | 0.53 | 0.55 |
| the double told apart (its own voice, by the copy) | 0.59 | – | – | 1.00 | 1.00 | 1.00 |

(bold: above chance; salience over 15 rounds of lived moments, nothing learnt; the double on round
seven, continued's seed 0 measured with its own code.)

- *Salience is the amygdala's own job on every seed.* A bump that hurts moves it by +0.29 and +0.36 in
  the probe's twins (seeds 0 and 1), a person crying by +0.29 and +0.22; on lived moments it follows
  its pain at r 0.53 to 0.55 and its label at 0.82 to 0.88.
- *The readout's balance holds `read` and `see` where the body or the scene took them* (with only the
  body changed, `read` 1.00 and 0.88 on seeds 0 and 1), and `gain` is above chance on every seed; but
  on seed 2 the words moved the readout the length of itself (11.2 apart where the felt state's
  sixteen states spread it 0.27) and took `feel` to 0.22, and the voices' mark was too small to carry
  `hear` (0.38). The balance holds how hard each stream's term pulls, not how far each stream moves
  the readout.
- *The report:* the default mode's own job on seed 0 (0.92), above chance on seeds 1 and 2 (0.73 and
  0.75) but not counted: one of its four attributes is at chance on each (unsure on seed 1, tired on
  seed 2).
- *Its own voice* is told by what it did: the double at 1.00 on the study's brain and on every
  900-round seed, at chance with the copy shuffled, at chance with the cerebellum silenced.
- *Cost:* 50 rounds of round seven, continued's training and of round eight's, side by side on the
  same machine: 152.4 s and 153.4 s.

**Left.**

- How far a stream may move the readout, beside how hard its term pulls: on one seed of three the
  words still took the felt state's mark, and the voices' mark was too small for `hear`.
- The report's attributes: one at chance on two seeds of three (unsure, tired), which leaves its
  dependence on the default mode, the insula and Broca's area uncounted at 64 items.
- `predict` grades the readout of perception alone, which since the readout keeps the felt state
  barely varies across the bench's moments (0.083 on seed 0, the merged code's 31): its R² against the
  mean (−4.87, −0.35, −0.03) says little of the cerebellum.
- Who is speaking reaches borrowed hearing from the speaker model where the hosts serve the raw sound
  (a life's, a conversation's); the hosts serve it for no corpus window, so a borrowed brain trained
  on films alone does not learn it.

### Round seven: round six's parts together

Round six's parts were trained together for the first time on the merged code (0052b77: the values
for the choice of mind, the world model, the felt body and the decided probes; 900 rounds,
`--no-measures`, seeds 0, 1 and 2). Measured alone, the world model and the felt body each had
`feel` at 1.00 on seed 0 with the insula owning it, and the felt body had `selfreport` at 0.90 and
0.82 with silencing the default mode, the insula or Broca's area taking it to chance. Together:

| The merged code, 900 rounds | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| `feel` (the insula's) | 0.16 | **1.00** (own job) | **0.59** (own job) |
| `salience` (the amygdala's) | **1.00** (own job) | 0.50 | 0.00 |
| `selfreport` (the default mode's) | **0.69** (silenced 0.50, q 0.28) | **0.70** (q 0.21) | **0.75** (q 0.083) |

What looked like `feel` and `salience` trading off is two things, each of which goes one way or
the other by seed. Taken apart on these brains and on the world model's and the felt body's own
(round six's 900-round brains, seeds 0 and 1), nothing trained:

| Found | Done |
|---|---|
| **The surroundings turn the felt state's mark on the readout.** `feel` asks whether sixteen felt states seen in two surroundings (one moment of the day with "hello", another with "what is this") are matched by the workspace's readout. Where it holds, the two surroundings' readouts sit 0.2 to 0.9 apart and the states' spread over the readout is the same in both (the share of it that is the same, 0.99 to 1.00); where it falls, they sit 7.4 apart (the merged code's seed 0, a readout normed to about 8), 2.8 (seed 2) and 8.4 (the world model's seed 1), and that share is 0.74, 0.98 and 0.82. The words did it on the merged seeds (the same scene with each text: 0.75 on seed 0; silencing the language cortex lifts `feel` to 1.00 on both, q 0.009 and 0.013), the scene on the world model's (silencing the scene cortex lifts it to 1.00). Nothing asks the readout to keep the felt state: its heads ask it to keep sight, sound and words (`_readout_senses`), and how it feels rides on what else is there | **the readout keeps how it feels** (below) |
| **Its body never reaches the readout.** Within one surroundings, a linear read of each channel of 128 drawn felt states from the readout: valence, arousal and confidence at R² 0.74 to 1.00 on every brain; its energy, rest, warmth, pain and health at 0.2 or less, from the memory and from the anterior insula's felt vector too. Its body reaches what it says of itself only through the default mode's own read of the channels (`felt_token`) | the readout keeps them too: its target is every channel of the felt state, its body's among them |
| **Salience reads its label off its inputs.** Its label is the larger of the arousal target and the valence target's size, and the slow appraisal is handed exactly those two as novelty and goal congruence: on 240 lived moments (the merged seed 0, 20 rounds, nothing learnt) salience follows its label at r 0.85, and follows its pain at r 0.03. In the probe's moments (no last prediction, so both twins appraise the same novelty) it barely moves at all: over the sixteen calm scenes its spread is at most 0.007 | **what matters to it counts in the label, never as an appraisal it is handed** (below) |
| **What moves it in the probe is the words.** The crying face reaches only the temporoparietal junction's reading of how she feels (its cues), not the workspace: with her words taken away the crying twin's salience is its calm twin's. A bump that hurts (pain 0.8) moved it by 0.002 or less on the merged brains. The words "ow! stop it!" moved it by +0.068, −0.014 and −0.018 (the merged seeds 0, 1, 2), −0.013 and −0.053 (the felt body's), +0.038 and +0.187 (the world model's), mostly through how sure it is of its own reading of them (certainty, one of the four appraisals: 0.79 to 0.97 with them on seed 0, 0.77 to 0.55 on seed 1). The probe's verdict is the sign of that: 1.00, 0.50 and 0.00 on the merged seeds | — |
| **Its body hardly ever hurts, and no one says "ow".** In the rooms its pain is above 0.1 in 1.7% of the lived moments (mean 0.007); in 30 rounds Ada said "ow!" not once; someone in view was upset (mood below −0.3) in 7% of the moments | half its days begin with a hurt (below) |
| **The report says hunger and tiredness weakly where valence is drawn beside them.** On 96 states of the probe's kind the merged seeds say hungry at 0.57, 0.57 and 0.77, tired at 0.52, 0.86 and 0.50 (the felt body's seed 0: 0.89 and 0.80). Its read of the felt channels carries the report (with the write into speech held at its mean, hungry 0.61 where the whole says 0.57; the write alone says it the wrong way round, 0.28). With valence and sleep pressure held at their lived means it says hungry at 0.73 and tired at 0.75 (seed 0); holding the body's unlived channels (warmth, pain, health) changes nothing | not changed this round |

**What round seven changes** (9c1a87d):

- **The workspace's readout keeps how it feels** (`LifespanTrainer._readout_felt`). In a lived
  step the readout is read through a head of its own (`readout_heads.felt`, a linear map to the
  felt state's channels) against each moment's felt state, its body's channels in it, as the
  default mode reads them (`DefaultMode.against_usual`: against how it usually feels, squashed, read
  without moving how it usually feels: `RunningStandardiser.scaled`); in the lived windows and in
  the cue-conflict moment, where the felt state was drawn apart from what is seen, heard and said,
  so that only the readout's keeping it can answer. The squared error summed over the channels,
  weighed as one sense more beside the three. A film's step asks nothing of it.
- **What hurts and who is upset count in how strongly a moment is felt** (`_what_matters`,
  `affect.salience_target`). In a lived moment salience's label has, on top of the larger of the
  two appraisals, the larger of its pain and how far below neutral the most upset person in view
  is (the world's truth, as the reading of feelings learns from it): `felt + matters x (1 − felt)`.
  It is never an appraisal it is handed, so the amygdala has to find it in the moment.
- **Half its days begin with a hurt** (`FakeWorld._new_day`): its pain drawn over its range on half
  of them, fading as pain does (a twentieth a tick), on a generator of its own (each day's energy
  and rest as they were). With them its pain is above 0.1 in 14% to 22% of the lived moments.

**Parameters.** The felt head: 1,560 in the tiny brain, 49,176 in the spark-donor brain (still
5.07B; the map regenerated). Its prefix is the readout heads', already in `ADDED_SINCE` and
`test_anatomy`'s `NEW`. It is drawn as the senses' heads are, not zero: it is read in training only,
so it changes nothing a moment computes, and a head of zeros hands the readout no gradient toward a
channel it does not already carry.

**Tried and taken back**, on 300-round pilots (seed 0, the 900-round schedule):

- *The felt head at zero.* After 300 rounds the readout carried none of its body's channels (the
  head's read of energy and rest on lived moments, r −0.04 and −0.04).
- *What matters as one more term of the larger* (the label the larger of the two appraisals, its
  pain and her upset). The two appraisals' larger is 0.6 on the mean in a lived moment, and what
  matters beat it in 2% of the lived moments with the hurt days (0.4% without): it barely entered
  the label, and over sixteen calm scenes salience still spread by less than 0.001.

**Round seven, trained for the record** (900 rounds, seeds 0, 1 and 2; the matrices and the rule's
verdict are in [lesions.md](lesions.md#results-after-round-seven-round-sixs-parts-together-the-ninth-round)):
`feel` came back on seed 0 (0.62, the insula's own job; the merged code's 0.16) and held on seeds 1
and 2 (1.00 and 0.88); `selfreport` was counted to the default mode on seeds 1 and 2 (0.79 and 0.84,
q 0.022 and 0.009) and fell to chance on seed 0 (0.59); `salience` was 0.50, 0.50 and 0.00, the
amygdala's job on none; and on seed 2 the scene swamped sight (`see` 0.16; silencing the scene cortex
lifts it to 0.91). Taken apart:

- *The readout kept none of its body.* A linear read of energy, rest, warmth, pain and health from
  the readout or the memory explained R² 0.02 or less on every seed (valence 0.79, 0.98 and 0.59).
  On seed 0 the words still moved the readout (the two surroundings 1.9 apart, the states' spread
  0.85 the same in both; silencing the language cortex lifts `feel` to 0.91, q 0.052).
- *Salience did not find what matters.* On lived moments it followed its pain at r 0.03, 0.23 and
  0.08 (15 rounds each, nothing learnt); in the probe's moments the bump moved it by 0.0011 or
  less, and over sixteen calm scenes it spread by 0.0012 or less.

**Why the readout kept none of its body.** Its body's five channels were appended to the felt
state after the relay and the insula's tokens were wired, through columns that begin at zero so
that a brain from before computes what it did (`interoception._grown_linear`; a new brain draws the
rest of its weights as it did before them). They stayed near zero: after 900 rounds their norms are
0.13 to 0.37 in every brain measured (the merged code's, the felt body's, round seven's), where
valence's are 1.0 to 1.2 in the relay and sleep pressure's 2.9 in the insula's "condition" token.
The default mode reads the channels directly (`felt_token`, `interoceptive`), so what it says of how
it is could carry its body; nothing it perceived could.

**Round seven, continued** (ebb7736): **a brain made with a body feels it from the start**
(`embodiment.wiring.feel_the_body`). In a brain made with a body, the body's columns of the relay and
of the insula's "condition" token are drawn as the columns beside them were (uniform within a
linear layer's bound for their fan-in), on a generator of its own: every other weight is what it
was; a brain without a body, and a life that gains one, keep them as they were. No parameter is
added. On 300-round pilots (seeds 0 and 1) the memory carried its energy at R² 0.75 and 0.61 and its
pain at 0.61 and 0.37 by round 100.

**Round seven, continued, trained for the record** (900 rounds, seeds 0, 1 and 2):

| 900 rounds | merged, s0 | s1 | s2 | round seven, s0 | s1 | s2 | continued, s0 | s1 | s2 |
|---|---|---|---|---|---|---|---|---|---|
| `feel` | 0.16 | **1.00** | **0.59** | **0.62** | **1.00** | **0.88** | **0.97** | **0.97** | **1.00** |
| `salience` | **1.00** | 0.50 | 0.00 | 0.50 | 0.50 | 0.00 | 0.31 | 0.44 | 0.75 |
| `selfreport` | **0.69** | **0.70** | **0.75** | 0.59 | **0.79** | **0.84** | **0.81** | **0.82** | **0.82** |
| its body in the anterior insula's feeling (R², the five channels) | ≤ 0.03 | ≤ 0.18 | ≤ 0.10 | ≤ 0.03 | ≤ 0.16 | ≤ 0.37 | 0.88 to 0.97 | 0.69 to 0.89 | 0.58 to 0.91 |
| its body in the readout | ≤ 0.04 | ≤ 0.20 | ≤ 0.11 | ≤ 0.01 | < 0 | ≤ 0.01 | ≤ 0.18 | 0.20 to 0.69 | 0.17 to 0.84 |
| hungry, tired, unsure on 96 states | 0.57, 0.52, 0.68 | 0.57, 0.86, 0.62 | 0.77, 0.50, 0.71 | 0.54, 0.52, 0.67 | 0.57, 0.97, 0.70 | 0.77, 0.51, 0.87 | 0.88, 0.48, 0.72 | 0.73, 0.85, 0.79 | 0.69, 0.83, 0.76 |
| salience against its pain, lived moments (r) | 0.03 | – | – | 0.03 | 0.23 | 0.08 | 0.23 | 0.27 | −0.08 |

(bold: above chance; the R² read within one surroundings, 128 drawn states, as above; the report's
AUC on 96 states of the probe's kind; salience over 15 to 20 rounds of lived moments, nothing learnt.)

- *Its body reaches the insula's feeling, and what it says.* The anterior insula's felt vector
  carries its energy, rest, warmth, pain and health at R² 0.58 to 0.97, and the default mode's
  write into speech says hunger with it: held alone (its read of the felt channels at their mean)
  the write says hungry at 0.98 and 0.89 on seeds 0 and 2, where on the merged seed 0 it said it
  the wrong way round (0.28). `selfreport` is 0.81, 0.82 and 0.82, and silencing the default mode,
  the insula or Broca's area takes it to chance on all three (q 0.013, 0.023 and 0.009).
- *`feel` holds on every seed* (0.97, 0.97 and 1.00; the two surroundings' readouts 0.4, 1.0 and
  0.3 apart, 0.99 of the states' spread the same in both). The readout keeps less of its body than
  the feeling does (seed 0: 0.18 at most).
- *`salience` still does not come.* On lived moments it follows its pain on two seeds (r 0.23 and
  0.27; −0.08 on seed 2), but in the probe's moments a bump that hurts moves it by 0.0001 or less,
  and over sixteen calm scenes it spreads by 0.0005 or less: its label is still mostly the two
  appraisals it is handed, and the valence target among them is near its ceiling on seeds 0 and 2
  (|valence| 0.88 and 0.81 on the mean, one number per step: the step's learning progress against
  what was expected), so what matters adds little on top of it. The crying twin still differs from
  its calm twin only by its words (−0.006, −0.002 and +0.001; on seed 2 that sign gave `salience`
  0.75, its interval touching chance).
- *`read` falls on seed 1* (0.38; the merged seed 1 0.92, round seven's 1.00): silencing the
  language cortex takes it to chance (q 0.080, not counted), and silencing the insula's encoder
  lifts it to 0.92 (q 0.013). The felt state, now with its body in it, crowds the words out of the
  readout on that seed: the merged code's `feel`, turned round. On seed 2 it falls too (0.83 to
  0.46), the language cortex's job still.

**Left.**

- Salience. Its label is the larger of two appraisals the amygdala is handed, one of them a single
  number per step; it reads them, and what matters to it (its pain, her upset) counts only on top of
  them. The crying face reaches only the temporoparietal junction's reading of feelings; nothing in
  the life says "ow! stop it!", and its pain in the probe (0.8) is beyond almost every moment it
  lives. A salience that tags a bump that hurts and a person in distress needs the felt state and
  the people's cues to reach the amygdala itself, and a label about the moment, not the step.
- The readout's balance. Asked to keep how it feels, and given its body to keep, the readout lets
  the felt state crowd out the words on one seed of three (`read` 0.38), where before the words
  crowded out the felt state (`feel` 0.16 and 0.59); in round seven the scene crowded out sight on
  one (`see` 0.16). Nothing weighs the streams it keeps against each other.
- `gain` (acetylcholine's identification of noisy views) fell on five of the six seeds of the two
  rounds (the merged 0.56, 0.50 and 0.31; round seven 0.34, 0.16 and 0.12; continued 0.28, 0.19 and
  0.47), `predict` on seed 2 (−0.06 to −1.56 and −0.97) and `selfother` on seed 0 (0.90 to 0.80 and
  0.70); not taken apart.

### Round six, merged: three seeds

Each part of round six was measured on the code it began from, which did not yet hold the
others. Trained together (the merged code, three 900-round seeds and the study's 300-round brain;
[lesions.md](lesions.md#results-after-round-six-merged-three-seeds-the-eighth-round)), ten parts
keep their own job on every seed:
- seeing, hearing and reading;
- the basal ganglia's choice and the motor cortex's act;
- the hypothalamus's drive;
- the VTA's learning and its stability;
- the parietal cortex's agency;
- the junction's empathy.

Two of round six's gains do not hold together:
- **Felt body and salience trade off.** The insula's felt body counts on two seeds and the
  amygdala's salience on one, and each seed keeps one of the two.
- **Self-report is no longer counted on its parts.** Saying how it is stays above chance on all
  three seeds (0.69 to 0.75), but at those scores silencing the default mode, the insula or
  Broca's area is no longer counted, although each takes it to chance.

On the study's brain, two measures move for the first time:
- **Its choices read its felt state.** 0.15 of its choices change with neutral self tokens, and
  silencing the insula takes that away.
- **The locus coeruleus has a counted job:** rising at the unexpected.

### Sources

- Bardes A, Ponce J, LeCun Y (2022) VICReg: variance-invariance-covariance regularization for
  self-supervised learning. *ICLR*.
- Aston-Jones G, Cohen JD (2005) An integrative theory of locus coeruleus-norepinephrine
  function: adaptive gain and optimal performance. *Annu Rev Neurosci* 28:403-450.
- Berridge KC (2004) Motivation concepts in behavioral neuroscience. *Physiol Behav* 81:179-209.
- Brier GW (1950) Verification of forecasts expressed in terms of probability. *Mon Weather Rev*
  78:1-3.
- Burges C, Shaked T, Renshaw E, et al. (2005) Learning to rank using gradient descent. *ICML*.
- Carter CS, Braver TS, Barch DM, Botvinick MM, Noll D, Cohen JD (1998) Anterior cingulate cortex,
  error detection, and the online monitoring of performance. *Science* 280:747-749.
- Chen T, Kornblith S, Norouzi M, Hinton G (2020) A simple framework for contrastive learning of
  visual representations. *ICML*.
- Chen Z, Badrinarayanan V, Lee C-Y, Rabinovich A (2018) GradNorm: gradient normalization for
  adaptive loss balancing in deep multitask networks. *ICML*.
- Feldman H, Friston KJ (2010) Attention, uncertainty, and free-energy. *Front Hum Neurosci*
  4:215.
- Fleming SM, Lau HC (2014) How to measure metacognition. *Front Hum Neurosci* 8:443.
- Frederick S, Loewenstein G (1999) Hedonic adaptation. In Kahneman D, Diener E, Schwarz N (eds)
  *Well-being*. Russell Sage.
- Gehring WJ, Goss B, Coles MGH, Meyer DE, Donchin E (1993) A neural system for error detection
  and compensation. *Psychol Sci* 4:385-390.
- Geirhos R, Jacobsen J-H, Michaelis C, et al. (2020) Shortcut learning in deep neural networks.
  *Nat Mach Intell* 2:665-673.
- Hoerl AE, Kennard RW (1970) Ridge regression: biased estimation for nonorthogonal problems.
  *Technometrics* 12:55-67.
- Kendall A, Gal Y, Cipolla R (2018) Multi-task learning using uncertainty to weigh losses for
  scene geometry and semantics. *CVPR*.
- Ledoit O, Wolf M (2004) A well-conditioned estimator for large-dimensional covariance
  matrices. *J Multivar Anal* 88:365-411.
- Loshchilov I, Hutter F (2019) Decoupled weight decay regularization. *ICLR*.
- Murphy AH (1973) A new vector partition of the probability score. *J Appl Meteorol*
  12:595-600.
- Reynolds JNJ, Hyland BI, Wickens JR (2001) A cellular mechanism of reward-related learning.
  *Nature* 413:67-70.
- Samejima K, Ueda Y, Doya K, Kimura M (2005) Representation of action-specific reward values in
  the striatum. *Science* 310:1337-1340.
- Sara SJ (2009) The locus coeruleus and noradrenergic modulation of cognition. *Nat Rev Neurosci*
  10:211-223.
- Schmahmann JD, Pandya DN (1997) The cerebrocerebellar system. *Int Rev Neurobiol* 41:31-60.
- Schultz W, Dayan P, Montague PR (1997) A neural substrate of prediction and reward. *Science*
  275:1593-1599.
- Sutton RS, Barto AG (2018) *Reinforcement Learning: An Introduction*, 2nd ed. MIT Press.
- van den Oord A, Li Y, Vinyals O (2018) Representation learning with contrastive predictive
  coding. arXiv:1807.03748.
- Williams RJ (1992) Simple statistical gradient-following algorithms for connectionist
  reinforcement learning. *Mach Learn* 8:229-256.
- Yeterian EH, Van Hoesen GW (1978) Cortico-striate projections in the rhesus monkey: the
  organization of certain cortico-caudate connections. *Brain Res* 139:43-63.
- Yu AJ, Dayan P (2005) Uncertainty, neuromodulation, and attention. *Neuron* 46:681-692.
- Yu T, Kumar S, Gupta A, et al. (2020) Gradient surgery for multi-task learning. *NeurIPS*.
- Zhang J, Berridge KC, Tindell AJ, Smith KS, Aldridge JW (2009) A neural computational model of
  incentive salience. *PLoS Comput Biol* 5:e1000437.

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
