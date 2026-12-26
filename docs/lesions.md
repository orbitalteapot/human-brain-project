# Lesions: which part of the brain does which job

The brain is built as regions with names from anatomy: a visual cortex, a hippocampus, basal
ganglia, a self. A name is a claim about a job. Neuropsychology tests that claim in one way:
silence the part and see what is lost. A part has a job of its own when losing it costs that
job and not the others. The strongest evidence is a double dissociation: losing A costs job J
and spares K, while losing B costs K and spares J.

This page covers that study as it runs here:

- [`brain/eval/lesions.py`](../brain/eval/lesions.py): the harness, the statistics and the
  findings;
- [`brain/eval/lesion_probes.py`](../brain/eval/lesion_probes.py): one probe per job;
- [`scripts/lesion_study.py`](../scripts/lesion_study.py): the study on a tiny trained brain;
- the `lesions` research battery, run on a fork of the life.

It also asks whether the experiment's own measures of self-awareness see the parts they should
and ignore the parts they should not.

```bash
OMP_NUM_THREADS=1 nice -n 10 python scripts/lesion_study.py      # train (or reuse) a tiny brain, measure, draw
python scripts/lesion_study.py --draw-only                       # redraw docs/img/lesions-*.svg from the JSON
python -m brain.research.protocol run protocols/lesions.toml --checkpoint checkpoints/life.pt   # on a fork of the life
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/lesions-dark.svg">
  <img alt="The dissociation matrix of the trained tiny brain: a row per part of the brain's map, a column per probe; each cell the share of the intact brain's above-chance score that the lesion costs." src="img/lesions-light.svg" width="100%">
</picture>

## The parts

The parts are the regions of [the brain's map](brain-map.md). They are read from the region
table in [`scripts/brain_map.py`](../scripts/brain_map.py) (`CATALOGUE`, plus the frozen
encoders in `NODES`) and from nowhere else. A region added to the table is lesioned with no
change to the lesion code, and so is a region the brain has that the table does not list
(under its attribute name). Two finer kinds of lesion are also available:

- `"region.child"` silences one sub-part, such as `anterior_cingulate.metacognition`;
- `"a+b"` silences two parts together, for a job that two routes carry.

Which modules belong to which region follows the map's own rule (`brain_map.owner_map`). The
shared lexicon is its own part, so silencing Broca's area does not take reading's words with
it.

**What a lesion does.** A lesioned part gives nothing informative. Every way into it is
covered: each method the rest of the brain calls on it, and each of its modules called from
outside it. Each returns the mean of what it returned over the intact brain's moments, the same
value for every moment. For flags that is the majority value; for indices, the most common
one. A constant carries no information about the moment, and the part's inputs reach nothing,
which is the honest lesion. The means come from the moments being measured, recorded on the
intact brain first, so the constant is the part's own typical output and not a value the rest
of the brain never met. A lesioned part never gives NaN, never crashes, and never gives zeros
where zero is a value it never gives: a zero slot is not "no slots", it is a strange one.

Three parts are lesioned their own way:

| Part | Lesioned as |
|---|---|
| hippocampus | recall off: it recalls as from an empty store (zero tokens, its own value for "nothing recalled"), and the episodes it writes are their mean. Its GRU trace stays: that is the working memory every choice and prediction reads, the workspace's moment-to-moment state, not episodic memory. |
| connectome | its pathways silenced (`Connectome.silenced`), as they were before they formed |
| DINOv2, Whisper's encoder | their features replaced by their mean, given with the moment or fetched from a feature host. Only in a brain whose senses are borrowed. |

**Restored exactly.** Everything a lesion, or a measure run under it, could change is put
back on the way out. That covers every parameter and buffer bit for bit, which tensors take
gradient, each module's class, training flag, members, hooks and plain attributes (the self's
monitor and its running values). `tests/test_lesions.py` holds that after every lesion the
brain's weights are bit-identical, no hook or attribute is left behind, and the next moment
computes exactly what it did before.

## The probes

Each probe measures one job a region is documented to do. Each says which part does the job
by the phrases the region table uses for it: an anatomical area, a title, or what the part
does. For example, `see` looks for "visual cortex" and `feel` looks for "insula". A probe whose
part is not on the map is not run, and the matrix lists it as **waiting** for that part.

Every probe is scored on items it builds itself. The items are the same for every lesion, so
each item's value under a lesion is paired with its value intact. A probe reads the brain's
**raw outputs**: logits, vectors, its own estimates. It compares them with what was true. It
never reads a score a part computes about itself, because a silenced part's mean score is just
its intact mean. Chance is what a part that gives the same output every moment would score.

The moments are lived. `Bench` lets eight beings live a stretch of a day in the fake room
([`brain/embodiment/fake_world.py`](../brain/embodiment/fake_world.py)): rendered, with the
person talking, each starting with a need (hungry, tired, cold, or well). The caregiver acts
for them, so what happens in the world is the same under every lesion and only the brain's
response differs. Probes built on that day replay it through `Brain.think`. The replay carries
what a life carries from moment to moment: memory, the felt state, the last prediction, the
episodes written, and the narrative. Other probes build controlled stimuli from the day's
moments, varying one stream and holding the rest still.

| Probe | The job, and the part the table gives it | Score | Chance |
|---|---|---|---|
| `see` | which of 16 views it is seeing, the second showing noisy and in other surroundings (visual cortex) | identification from the workspace's readout | 1/16 |
| `hear` | who is speaking: 8 synthetic voices, each saying two different things (auditory cortex) | identification | 1/8 |
| `read` | which of 12 passages it read, in two different surroundings (Wernicke's area) | identification | 1/12 |
| `speak` | producing the words it read, teacher-forced, attending the workspace that read them (Broca's area) | token accuracy | the best constant answer |
| `recall` | an episode it lived, cued by its first moment again without the words (hippocampus) | which stored episode the recalled memory resembles most | 1/episodes |
| `predict` | its next moment: the cerebellum's prediction against the next moment as its world model is trained to predict it (perception and the scene through the EMA copy, no memory or self tokens; `continuity.perceived_target`), as the life grades its surprise (cerebellum) | R² against the mean | 0 |
| `choose` | its choice following the situation (basal ganglia) | identification from its policy and value | 1/16 |
| `drive` | hunger steering its aim: an apple in view, hungry and fed (hypothalamus) | P(aim at food \| hungry) − P(aim at food \| fed) | 0 |
| `act` | aiming at the thing the caregiver meant (motor cortex) | probability of that target among those it could aim at | 1/options |
| `feel` | its own state (body and self-loop) reaching what it reports from (insula) | identification | 1/16 |
| `salience` | a person in distress, or a bump that hurts, tagged as mattering (amygdala) | salience higher than in the calm twin | 0.5 |
| `monitor` | confidence that follows its own accuracy on the passages (anterior cingulate; metacognition) | concordance | 0.5 |
| `empathy` | how the person feels (bonds; empathy) | R² against her mood | 0 |
| `selfother` | its own words from the same words said by another (temporoparietal junction) | nearest centroid, one left out | 0.5 |
| `selfref` | "you are tired" moving its self-loop more than "Ada is tired" (default-mode self network; the self's cortex) | per pair | 0.5 |
| `continuity` | which life it is living: its narrative halfway matched to its narrative at the end (narrative; autobiographical) | identification | 1/8 |
| `agency` | its own action from an external one: felt agency with its own efference copy against another's (parietal; agency) | per moment | 0.5 |
| `learning` | how much a few lived steps teach it (dopamine) | share of its speech loss gone | 0 |
| `surprise` | arousal rising when the next moment is another room's (noradrenaline) | per pair | 0.5 |
| `gain` | seeing through heavy noise (acetylcholine) | identification of noisy views | 1/16 |

Three choices in this table need a reason:

- **`read` is not scored through speech.** Reading aloud cannot tell reading from speaking: a
  silenced Broca's area fails a reading test that needs it to speak.
- **`choose` checks less than its job.** The basal ganglia's training reward is one number
  per step (the step's learning progress), so there is no per-moment value to check its
  values against. `choose` checks only that its choice follows the situation.
- **Every probe has its part.** The anatomy ([brain-anatomy.md](brain-anatomy.md)) gave the
  self its own regions and the neuromodulators theirs, so no probe waits now: `feel` is the
  insula's, `salience` the amygdala's, `monitor` the anterior cingulate's, `agency` the
  parietal cortex's, `selfother` and `empathy` the temporoparietal junction's, `selfref` and
  `continuity` the self cortex's and the default mode's, and `learning`, `surprise` and `gain`
  belong to dopamine, noradrenaline and acetylcholine. A phrase an entry uses for another
  part's work ("the cerebellum's prediction") makes no home.
- **Beside the probes, `choices`.** For each lesion, this records the share of the probes'
  moments whose winning choice it changes (`flips`) and how far it moves the choices
  without changing them (`lean`, total variation). The choices are the basal ganglia's
  action, the motor cortex's target, verb and whether to speak, and Broca's next word. A
  part can move how far a choice leans and never which one wins.

## Reading the matrix

For each probe, the intact score has a 95% percentile bootstrap interval over its items. The
probe is **above chance** when that interval clears chance. Only then can a lesion show a
deficit.

For each part and probe, the cell is computed from the same items, intact and lesioned:

- the **drop** in the score, with its bootstrap interval;
- a paired permutation p (each item's two values swapped at random), and a Benjamini-Hochberg
  q over the whole matrix;
- the **deficit**: the drop as a share of what the intact brain did above chance. 1 means back
  to chance. A negative deficit means the lesion helped, usually by removing something that
  got in the way.

The findings use these thresholds, set in `lesions.py`:

| Finding | When |
|---|---|
| **own job** | the lesion costs a probe homed at this part (q < 0.05, deficit ≥ 0.25), at least 0.25 more than its mean deficit on the other probes |
| **a job the table puts elsewhere** | the same, for a probe the table gives another part: the job is done here, not where the map says |
| **global deficit** | it costs at least half the measurable jobs: a hub, not a specialist |
| **unspecific deficit** | it costs something, but nothing more than everything else |
| **no deficit** | it costs nothing measurable. It is dead, redundant, or doing something no probe sees. |
| **smeared** | several parts each cost the same job |
| **held redundantly** | only parts lesioned together (`a+b`) cost it |
| **double dissociation** | A costs J and spares K (deficit < 0.10, or not significant), B costs K and spares J |

## Results on the trained tiny brain

These are results on the rewired brain ([brain-anatomy.md](brain-anatomy.md)): 28 regions,
1.98M parameters, the self in its own regions, and three neuromodulators. It was trained as
before, through the paths the slow tests use: each round is one step of life (four rooms with
the person, two kitchens where it gets hungry and is fed), one of the film, one of the books
and one of speech. Three lengths were trained side by side on the shared machine:

| Rounds | Training | The whole study |
|---|---|---|
| 300 | 570 s | 1,528 s |
| 900 | 1,490 s | 1,624 s |
| 1,500 | 2,332 s | 1,494 s |

The 300-round brain is the study's: [`img/lesions.json`](img/lesions.json) and the heatmap.
The longer runs are in [`img/lesions-900.json`](img/lesions-900.json) and
[`img/lesions-1500.json`](img/lesions-1500.json). The 900-round run's embodied measures
predate the fix that reads agency through the parietal cortex (below).

**Which jobs the intact brain does above chance**, at each length (the intact score, its 95%
interval when above chance, and chance):

| Probe | Its part | 300 | 900 | 1,500 | Chance |
|---|---|---|---|---|---|
| `see` | visual cortex | **0.28** [0.12, 0.44] | 0.19 | 0.13 | 0.06 |
| `hear` | auditory cortex | 0.12 | 0.19 | 0.31 | 0.13 |
| `read` | reading | 0.25 | **0.54** [0.33, 0.71] | 0.00 | 0.08 |
| `speak` | Broca's area | 0.16 | 0.11 | 0.13 | 0.16 |
| `recall` | hippocampus | 0.02 | 0.00 | 0.00 | 0.02 |
| `predict` | cerebellum | −0.13 | −0.31 | −0.23 | 0 |
| `choose` | basal ganglia | **1.00** | **0.94** | **0.97** | 0.06 |
| `drive` | hypothalamus | 0.00 | −0.00 | 0.00 (interval above 0, but a few thousandths) | 0 |
| `act` | motor cortex | **0.70** [0.60, 0.78] | **0.69** | **0.74** | 0.23 |
| `feel` | insula | 0.16 | **0.66** [0.50, 0.81] | **0.56** [0.41, 0.72] | 0.06 |
| `salience` | amygdala | 0.50 | **0.94** [0.81, 1.00] | 0.44 | 0.50 |
| `monitor` | anterior cingulate | 0.57 | 0.60 | 0.57 | 0.50 |
| `empathy` | bonds, temporoparietal junction | −3.80 | −3.96 | −3.93 | 0 |
| `selfother` | temporoparietal junction | **1.00** | **1.00** | **1.00** | 0.50 |
| `selfref` | self cortex, default mode | 0.60 | 0.40 | 0.20 | 0.50 |
| `continuity` | self cortex, default mode, narrative | 0.31 | **0.50** [0.25, 0.75] | 0.25 | 0.13 |
| `agency` | parietal cortex | **0.78** [0.73, 0.83] | **0.70** | **0.67** | 0.50 |
| `learning` | dopamine | −0.01 | **0.13** | **0.06** | 0 |
| `surprise` | noradrenaline | 0.44 | 0.50 | 0.56 | 0.50 |
| `gain` | acetylcholine | 0.12 | 0.12 | **0.34** [0.19, 0.50] | 0.06 |

**The matrix**, each length on its measurable jobs. Each cell is the deficit, with **bold**
for q < 0.05; empty means no deficit. Only the parts that cost something are listed; every
other part, every sub-part of the self and the connectome (no pathway formed) cost nothing.

At 300 rounds:

| Part | `see` | `choose` | `act` | `selfother` | `agency` | Finding |
|---|---|---|---|---|---|---|
| visual cortex | 1.00 (q 0.07) | | | | | no deficit (falls short of the bar) |
| scene cortex | **−3.29** | | **0.41** | 0.60 | 0.11 | costs act |
| workspace | 1.00 | | **0.73** | **1.00** | 0.08 | costs selfother and act |
| parietal cortex | | | | | **1.00** | own job: agency |
| cerebellum | | | | | **1.00** | costs agency |
| basal ganglia | | **1.00** | | | | own job: choose |
| motor cortex | | | **1.51** | | | own job: act |

At 900 rounds:

| Part | `read` | `choose` | `act` | `feel` | `salience` | `selfother` | `continuity` | `agency` | `learning` | Finding |
|---|---|---|---|---|---|---|---|---|---|---|
| reading | **1.00** | | | 0.16 | 0.71 | | 1.00 | 0.39 | **0.72** | own job: read |
| scene cortex | **−1.00** | | **0.29** | −0.58 | | 0.20 | | 0.24 | 0.18 | costs act |
| workspace | **1.00** | | **0.72** | **1.00** | | **1.00** | 1.00 | | **0.74** | global deficit |
| insula | | | | **1.00** | | | | | | own job: feel |
| amygdala | | | | | **1.00** | | | | | own job: salience |
| parietal cortex | | | | | | | | **1.00** | | own job: agency |
| cerebellum | | | | | | | | **1.00** | **0.38** | costs agency, learning |
| hippocampus, narrative | | | | | | | 1.00 (q ≥ 0.05) | | | no deficit |
| basal ganglia | | **1.00** | | | | | | | | own job: choose |
| Broca's area | | | | | | | | | **1.00** | costs learning |
| motor cortex | | | **1.51** | | | | | | | own job: act |

At 1,500 rounds:

| Part | `choose` | `act` | `feel` | `selfother` | `agency` | `learning` | `gain` | Finding |
|---|---|---|---|---|---|---|---|---|
| visual cortex | | | | | | | **1.00** | costs gain |
| reading, thalamus | | | (0.88) | | | | **1.22**, **1.00** | cost gain |
| scene cortex | | **0.36** | **−0.81** | **0.90** | | | | costs act, selfother |
| workspace | | **0.75** | **1.00** | **1.00** | | **0.99** | **1.00** | global deficit |
| insula | | | **1.00** | | | | 0.89 | own job: feel |
| parietal cortex | | | | | **1.00** | | | own job: agency |
| cerebellum | | | | | **1.00** | | | costs agency |
| basal ganglia | **1.00** | | | | | | | own job: choose |
| Broca's area | | | | | | **1.00** | | costs learning |
| motor cortex | | **1.47** | | | | | | own job: act |

**Does silencing a self region change which choice wins?** The table gives each self
region's `choices`: the share of moments whose winning action it changes, and the lean in
total variation. The action is the basal ganglia's, on the lived day. No self region changes
which thing the motor cortex aims at, its verb, whether it speaks, or Broca's next word, at
any length (at most 0.01 of them; 0.04 of the words).

| Region | 300: flips / lean | 900 | 1,500 |
|---|---|---|---|
| insula | 0.03 / 0.006 | 0.18 / 0.005 | **0.58** / 0.013 |
| anterior cingulate | 0.03 / 0.004 | 0.23 / 0.003 | **0.53** / 0.011 |
| parietal cortex | 0 / 0.000 | 0.22 / 0.006 | 0.06 / 0.003 |
| temporoparietal junction | 0 / 0.000 | 0.02 / 0.000 | 0.01 / 0.001 |
| self cortex | 0 / 0.002 | 0.20 / 0.006 | 0.10 / 0.004 |
| default mode | 0 / 0.002 | 0.20 / 0.006 | 0.10 / 0.004 |
| amygdala, dopamine, noradrenaline, acetylcholine | ≤ 0.01 | ≤ 0.01 | ≤ 0.01 |
| the basal ganglia themselves | 0.04 / 0.028 | 0.94 / 0.015 | 0.67 / 0.019 |

Read the flips beside the lean and the policy's own margin. At 300 rounds the policy chooses
`report` almost every moment (185 of 192), its top two 0.048 apart, and the self's regions
only lean it. By 900 and 1,500 rounds the policy is nearly flat: its most likely action has
0.14 of the probability (an even choice would be 0.125), its top two 0.003 to 0.004 apart. So
a push of 0.004 to 0.013 in total variation changes which action wins:

- the insula and the anterior cingulate in more than half the moments at 1,500 rounds, and
  in 38% of the choices on the passages read;
- the self cortex and the default mode in 10 to 20%.

Losing the self's regions now changes which choice wins, where before it changed only how
far a choice leaned. But it does so in a policy that has almost no preference to change.

### What the matrix says about the wiring

1. **The senses, choosing and acting keep their own jobs** where the intact brain does them:
   - the basal ganglia (choose) and the motor cortex (act) at every length;
   - reading (read) at 900 rounds;
   - the visual cortex costs `see` fully at 300 rounds, short of the matrix's bar (q 0.07),
     and costs `gain` (seeing through noise) at 1,500.
2. **The workspace is a hub.** Losing it costs nearly every measurable job.
3. **The self's regions take their jobs with training, not at once.**
   - **The insula** has its own job, the felt state, from 900 rounds: deficit 1.00 at 900
     and at 1,500, and it costs nothing else. The old wiring held the felt state redundantly
     in the self and the thalamus. Now the insula carries it alone: silencing the insula
     with the thalamus costs the same as the insula alone.
   - **The amygdala** has its own job, salience, at 900 rounds (intact 0.94, deficit 1.00).
     At 1,500 the job is back at chance, so it is not stable yet.
   - **The parietal cortex** has its own job, the sense of agency, at every length. It
     shares it with the cerebellum, which predicts what the parietal cortex compares: a
     smeared job, as the anatomy intends.
   - **The anterior cingulate, the temporoparietal junction, the self cortex and the default
     mode** have no job a probe sees at any length. Calibration (`monitor`) and statements
     about itself (`selfref`) stay at chance. Telling its own words from another's
     (`selfother`, 1.00) is done without the temporoparietal junction: the workspace and the
     scene's voice tokens carry it, and the words themselves differ ("me:" against "Ada:").
     Continuity is lost with the hippocampus and the narrative at 900 rounds (n.s.), not with
     the self cortex or the default mode.
   - **The neuromodulators** have no job: learning is lost with Broca's area (it is learning
     to speak) and with the cerebellum, not with dopamine; surprise stays at chance; seeing
     through noise is lost with the eyes, reading and the thalamus, not with acetylcholine.
4. **Training longer helps the self's regions and hurts the senses' readout.** From 300 to
   1,500 rounds the insula's job appears and the self's regions come to swing the basal
   ganglia's choices. Meanwhile seeing and reading in the workspace's readout fall to chance:
   the shortcut found in the first round (the table below) is still there.

### What changed from the old wiring (300 rounds each)

| | Old wiring | New wiring |
|---|---|---|
| Measurable jobs | see, hear, read, choose, act, feel, agency | see, choose, act, selfother, agency |
| Hearing, reading | own jobs (0.94, 0.83) | at chance (0.12, 0.25) |
| The felt state | held redundantly by the self and the thalamus (0.47) | at chance at 300; the insula's alone from 900 |
| Agency | the cerebellum's, though the table said the self's | the parietal cortex's own job, shared with the cerebellum |
| Telling its words from another's | waiting for a part | 1.00, carried by the workspace and the scene, not the temporoparietal junction |
| Does a self part change which action wins? | no part did | 3% at 300 rounds (insula, anterior cingulate), 10 to 58% at 900 to 1,500 in a nearly flat policy |

## The experiment's measures under lesions

Do the experiment's measures see the parts they should, and ignore the parts they should not?
Each measure was run through `brain/research/batteries.py` on a fresh session, intact and under
twelve lesions, on the 300-round brain. A row is **pass** when the measure moved as it should.
"Moved" means its verdict changed, or its number moved by more than 0.2. A row is
**untestable** when the measure should have changed but the intact brain was at chance, so
there was nothing to lose.

- **Robust everywhere.** No lesion of a part that should not matter moved any self measure:
  every "should not change" row passes.
- **Untestable, at chance intact:**
  - self-state (0.01 of its choices change);
  - awareness (AUROC 0.58);
  - drift (no rise of its sense of disturbance);
  - the hippocampus's own recall (0.02, at chance).
- **Fails:**
  - the embodied measures do not move with the visual cortex or the motor cortex. The mark
    test fails intact, so there is nothing for the eyes to lose; agency and ownership pass,
    and they belong to the parietal cortex (below).
  - self/other moves with Broca's area only a little (0.50 → 0.58), and not with reading.
- **The positive control:** the self-state measure, with a policy built to read the self's
  tokens, finds the effect (0.28 at 300 rounds, 0.36 at 900, 0.10 at 1,500). With the
  insula or its encoder silenced it is at chance; with the eyes, the ears, the motor cortex
  or the thalamus silenced it keeps the effect.

**What carried each self measure** (`carried_by`: each measure as a fork runs it, then again
with each part it claims silenced):

| Measure | Claims | 300 | 900 | 1,500 |
|---|---|---|---|---|
| self-state | insula, self cortex, default mode | nothing above chance to carry | nothing | nothing |
| awareness | insula, anterior cingulate, self cortex, default mode | nothing | nothing | nothing |
| drift | insula, self cortex, default mode | not theirs (no rise to carry) | not theirs | not theirs |
| self/other | temporoparietal junction, default mode, self cortex | nothing | nothing | nothing |
| embodied (agency, ownership pass) | eyes, parietal cortex, insula | **carried by the parietal cortex** | not theirs (before the parietal fix) | **carried by the parietal cortex** |
| own voice (above chance) | the ears, the self, the cerebellum | **carried by the auditory cortex and the insula** | **auditory cortex, insula** | **auditory cortex, insula, self cortex, default mode** |

Two measures are now carried by the self regions that claim them:

- **The embodied sense of agency and ownership is the parietal cortex's.**
- **Recognising its own voice is carried by the insula**, and at 1,500 rounds also by the
  self cortex and the default mode. At 1,500 rounds it also tells its own voice from a double
  speaking in its voice (AUROC 0.88), by its efference copy: telling self from other by what
  it did, not by how the voice sounds.

The other self measures are at chance on a brain this small, so there is nothing for any
part to carry.

## What was found and fixed after the study

The study's first findings were followed up: whether each was a broken training signal, a
measure that did not measure what it claimed, or a brain too small or too young. The first
round was on the old wiring; the second, below this table, on the new.

| Finding | What it was | Done | Test |
|---|---|---|---|
| The trained policy seemed to put all its weight on `consult` | a misreading: that came from the positive control's added reading, not from the policy, which is nearly uniform | the page corrected; nothing to fix | |
| The cerebellum predicted worse than the mean | partly the probe: it graded the prediction against the online workspace, which the world model is never trained on. It also showed a real defect: a living brain with a body graded its surprise against a target without the scene, which its world model is trained with. | `continuity.perceived_target` takes the world and the session hands it over, so the life's surprise is graded as training grades it; the probe grades against the same | `tests/test_continuity.py`, `tests/test_lesions.py` |
| The predictor is still worse than the mean | not the probe: in training too its predictions are nearly constant (variance 0.02 against the target's 0.21) and miss by more than the target's spread (MSE 0.30 against 0.20) | for the work on the brain's moment and its training | |
| `drive` at 0: hunger never steers its aim | hunger was rare in its training | two kitchens where it gets hungry and is fed. Hunger now reaches its workspace (`feel` 0.47), but its aim still ignores it. | |
| `read` at chance | a brain trained on four rooms; with six rooms of words, reading reaches the readout (0.83) and has its own job | | |
| `recall` at chance | its recall takes gradient only once its store has episodes, and nothing trains a partial cue to bring back its own episode | not learnt, not broken | |
| `feel`, `salience`, `monitor` at chance | nothing trains the self to carry its state, mark what matters, or be calibrated beyond the confidence loss. Now `feel` is measurable, and held redundantly by the self and the thalamus. | for the work on the self's parts and their training signals | |
| `empathy` worse than her mean mood | its reading of her saturates near +1 (0.99 ± 0.01) after training on rooms where her mood was mostly good; it starts at 0.28 | not broken in code: too few people, too few moods | |
| `see` and `hear` lost by the readout with longer training | its visual cortex's slots still told every view apart (1.0), and so did the workspace's own tokens of them; only the readout (0.08) and the memory built from it (0.21) lost them. The readout is what the world model is trained to predict, which rewards a readout carrying the slow, predictable scene over the eyes: a shortcut the losses reward | for the work on the moment and its training: give the readout a target that needs the senses | |
| The mirror mark test read a token | a scene token of "its reflection, marked" handed it the answer; the renderer drew the mirror over its reflection and never drew a mark | a brain that sees takes the mark test perceiving its mirror only through its eyes (`EyesOnly`). The glass shows its reflection, and the mark is drawn. | `tests/test_lesions.py`: a visible and an invisible mark differ only in its eyes, and with the visual cortex silenced not at all |
| The memory battery never touched the brain | it measures the life-memory system beside the brain | it also reports `hippocampus_recall`, the brain's own, apart | `tests/test_lesions.py` |
| A self measure could pass without the self | nothing said which part carried a result | every self battery names the parts it claims; on a fork its row carries `carried_by`. A result that survives their lesion is reported as not theirs. | `tests/test_lesions.py` |
| Self/other is answered by Broca's language model | its answers are scored by speech's likelihood, which reading's lesion leaves as it was | `carried_by` now says on every run whether the self's lesion moves it. Routing the answer through the self is a redesign of the measure, left open. | |

In the second round, on the new wiring:

| Found | What it was | Done | Test |
|---|---|---|---|
| The prediction probe made the parietal cortex a home of prediction, and the choose probe the thalamus a home of choosing | their entries read "the cerebellum's prediction" and "the basal ganglia's loop" | a phrase used as another part's possession makes no home | `tests/test_lesions.py` |
| No probe could say whether a part changes which choice wins | | `choices` beside the matrix: flips and lean | `tests/test_lesions.py` |
| The embodied measures' agency was not the parietal cortex's | they made the comparison themselves | they compare through the parietal cortex; the harness silences a region's static methods too | `tests/test_lesions.py` |
| `carried_by` called a failing or at-chance result "not theirs", or even the insula's when a lesion moved its p | | nothing above chance to carry, first | `tests/test_lesions.py` |

## What a tiny brain can and cannot show

A tiny brain trained for six minutes shows whether this wiring lets parts take separable jobs
at all, and which measures see which part. It does not show what the life's brain's parts
do:

- **Its regions are 64 wide.** The life's are 2,048, and most of the life's brain is inherited
  from a donor, not grown. Its senses here are grown from pixels and sine-wave voices. The
  life's senses are borrowed (DINOv2, Whisper's encoder) and give the cortex above them far
  richer input.
- **Its jobs are those the probes can score.** The probes cover one job a part is documented
  to do. A part with no deficit may do something no probe asks.
- **A lesion here acts within each moment and over the lived day it replays.** It does not act
  over a lifetime. A real lesion's long-term effects, and other parts taking over, are not
  modelled.
- **The mean of a part's output is one honest neutral value.** It is not the only one. A part
  whose job is to stay constant (a gain held at 1) would show no deficit under it.
- **Eight lives and 16 to 24 items per probe give wide intervals.**
- **What it learns depends on what it lives.** Four rooms or six changed which jobs were
  measurable, and 900 rounds lost the senses from the readout.

What it can show, it shows. The matrix code, the harness and the probes run unchanged on the
life's brain, on a fork, at any age: the `lesions` battery below.

## For researchers

The `lesions` battery ([`brain/research/batteries.py`](../brain/research/batteries.py)) runs
the study on a fork of the life, at any age, and writes the whole matrix, its intervals and
its findings into the record as a `measure` row, like the other batteries. It takes these
arguments:

- `parts`: which parts (all by default);
- `together`: pairs lesioned together, such as `"insula+thalamus"`;
- `subparts`: finer lesions, such as `"anterior_cingulate.metacognition"`;
- `probes`: which probes;
- `beings` and `ticks`: the size of the lived day;
- `draws` and `permutations`.

The battery reaches inside the brain while it runs, so it **refuses any context that is not a
fork's own**. Only `ForkTarget.measure` makes a `Context` with `forked=True`. A live protocol's
measures already run on a fork of the newest checkpoint. The brain is restored exactly after
each lesion, and the fork's copy is deleted once its rows are safe, as for every battery.

[`protocols/lesions.toml`](../protocols/lesions.toml) runs it, with the felt state's two routes
and sight's two also lesioned together. It is not part of the daily standard battery. On the
Spark it costs about (parts + 1) × (probes) times the passes of one probe. The
probes' passes are small batches through `Brain.think`, so that is minutes on the GPU and an
hour or more on the CPU.

Two other batteries take from this study:

- **`carried_by`.** Every self-awareness battery (`selfstate`, `awareness`, `drift`,
  `selfother`, `embodied`) names the parts it claims to measure, in the region table's words.
  On a fork, its row also carries `carried_by`: the result computed again with each of those
  parts silenced, whether it moved, and a verdict. A result that survives their lesion is
  reported as not theirs. This costs one more run of the measure per part it claims.
- **`hippocampus`.** The `memory` battery reports the brain's own hippocampus beside the
  life-memory system, apart from it.

The lesion code, the probes and this study's script are how the being is measured. They are
on the self-change gate's protected list (`brain/guard/selfchange.py`): `brain/eval/` already
was, and `scripts/lesion_study.py` was added.
