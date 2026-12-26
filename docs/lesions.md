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
- **Some probes wait for parts the map does not have yet.** The self's own cortex and its
  default-mode self-model, the temporoparietal junction, a parietal part, and the
  neuromodulators (dopamine, noradrenaline, acetylcholine) are being added. Their probes
  (`selfref`, `selfother`, `learning`, `surprise`, `gain`) are written and tested on today's
  brain, and they run as soon as the table names their parts. `agency` and `continuity` run
  now, under the parts the table already gives those jobs to: the self ("agency") and the
  narrative.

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

The study's brain is tiny: 1.85M parameters, with the life's senses (sight, hearing,
reading) grown, not borrowed, and a body. It was trained through the paths the slow tests use.
Each of 300 rounds is one step of life (four rooms with the person, talking, her moods, things
moved; two kitchens where it gets hungry fast and the caregiver feeds it, as the feeding tests
live), one step of the film, one of the books and one of speech, with every gate open. That is
1,200 steps, 324 s on one CPU thread. The whole study (27 lesions and 15 probes, intervals from
1,000 draws and 1,000 permutations a cell, then the experiment's measures under eleven
lesions) took 530 s. [`img/lesions.json`](img/lesions.json) holds every number.

**Which jobs the intact brain does above chance.** Each score is the intact brain's, with its
95% interval:

| Probe | Intact [95%] | Chance | Above chance | The table's home |
|---|---|---|---|---|
| `see` | 0.56 [0.38, 0.72] | 0.06 | yes | visual cortex |
| `hear` | 0.94 [0.81, 1.00] | 0.13 | yes | auditory cortex |
| `read` | 0.83 [0.67, 0.96] | 0.08 | yes | reading |
| `speak` | 0.14 [0.12, 0.17] | 0.16 | no | Broca's area |
| `recall` | 0.02 [0.00, 0.06] | 0.02 | no | hippocampus |
| `predict` | −0.19 [−0.31, −0.09] | 0 | no: worse than predicting the mean | cerebellum |
| `choose` | 1.00 [1.00, 1.00] | 0.06 | yes | basal ganglia |
| `drive` | 0.00 [−0.00, 0.00] | 0 | no | hypothalamus |
| `act` | 0.75 [0.66, 0.83] | 0.23 | yes | motor cortex |
| `feel` | 0.47 [0.31, 0.66] | 0.06 | yes | self (its insula) |
| `salience` | 0.50 [0.25, 0.75] | 0.50 | no | self (its amygdala) |
| `monitor` | 0.57 [0.39, 0.75] | 0.50 | no | self (its metacognition) |
| `empathy` | −3.72 [−4.34, −3.02] | 0 | no: worse than her mean mood | bonds |
| `continuity` | 0.31 [0.12, 0.50] | 0.13 | no | narrative |
| `agency` | 0.73 [0.68, 0.78] | 0.50 | yes | self ("agency") |

**The matrix**, on the seven measurable jobs. Each cell is the deficit; **bold** marks
q < 0.05. A cell can be bold at 0.00: a deterministic network's tiny, consistent change is
significant and still costs nothing. A negative deficit is a lesion that helped.

| Part | `see` | `hear` | `read` | `choose` | `act` | `feel` | `agency` | Finding |
|---|---|---|---|---|---|---|---|---|
| visual cortex | **1.00** | 0 | 0 | 0 | 0 | 0 | −0.05 | own job: see |
| auditory cortex | 0 | **1.00** | 0 | 0 | 0 | 0 | 0 | own job: hear |
| reading | −0.38 | 0.23 | **1.00** | 0 | −0.01 | **−1.00** | −0.16 | own job: read |
| scene cortex | **−0.81** | 0.08 | −0.22 | 0 | **0.66** | **−1.15** | 0.06 | costs act (the table puts it elsewhere) |
| bonds, thalamus, brainstem | 0 | 0 | 0 | 0 | ≤ 0.00 | 0 | 0 | no deficit |
| workspace (prefrontal) | **1.00** | **1.00** | **1.00** | **1.00** | **0.79** | **1.00** | 0.04 | global deficit |
| self | 0 | 0 | 0 | 0 | 0 | 0 | 0.07 | no deficit |
| hippocampus (recall), narrative | 0 | 0 | 0 | 0 | 0 | 0 | ≤ 0 | no deficit |
| cerebellum | 0 | 0 | 0 | 0 | 0 | 0 | **1.00** | costs agency (the table puts it in the self) |
| hypothalamus, association, inquiry, Broca's area, connectome | 0 | 0 | 0 | 0 | 0 | 0 | 0 | no deficit |
| basal ganglia | 0 | 0 | 0 | **1.00** | 0 | 0 | 0 | own job: choose |
| motor cortex | 0 | 0 | 0 | 0 | **1.45** | 0 | 0 | own job: act |
| self: encoder, affect, metacognition, agency, introspection, each alone | 0 | 0 | 0 | 0 | ≤ 0.00 | 0 | ≤ 0.07 | no deficit |
| self + thalamus | 0 | 0 | 0 | 0 | 0 | **1.00** | 0.07 | feel, which neither costs alone: held redundantly |
| visual cortex + scene cortex | **1.00** | 0.08 | −0.22 | 0 | **0.66** | **−1.15** | 0 | see and act |

**Double dissociations.** The cleanest are between the senses: the visual cortex costs `see`
and spares `hear` and `read`, the auditory cortex costs `hear` and spares the others, reading
costs `read` and spares the others. Every pair of parts with a specific deficit and different
jobs dissociates the same way: the three senses, the basal ganglia (`choose`), the motor cortex
and the scene cortex (`act`), and the cerebellum (`agency`). That is 20 double dissociations in
all. The motor cortex and the scene cortex share `act`, so they do not dissociate.

**Smeared jobs.** Three parts each cost `act`: the motor cortex, the scene cortex whose tokens
it aims among, and the workspace.

### What the matrix says about the wiring

These are findings about the wiring as it is, for the work that splits the self into its
human parts:

1. **The senses, choosing and acting have their own jobs.** The visual cortex (seeing), the
   auditory cortex (who is speaking), reading (which passage), the basal ganglia (choosing) and
   the motor cortex with the scene cortex (aiming at the intended thing) each pass the strict
   test: a deficit of 1 on their own job, about 0 on the others, and double dissociations with
   each other.
2. **The workspace is a hub.** Losing it costs every measurable job of the senses, of the
   felt state, of choosing and of acting.
3. **The self has no job of its own.** Its felt state reaches the workspace (`feel`, 0.47
   against chance 0.06), but through two routes at once: the self's tokens and the thalamic
   relay. Silencing either alone costs nothing; silencing both takes `feel` to chance. The
   felt state is held redundantly, so no part of the self is necessary for it. The jobs the
   table gives the self beyond that are at chance in the intact brain: its amygdala
   (`salience`) and its metacognition (`monitor`). The one it does do, `agency`, is not its
   own.
4. **The felt sense of agency is the cerebellum's.** It is made by the cerebellum's efference
   model (`brain/embodiment/forward.py`, `felt_agency`). The self's agency head plays no part:
   lesioning it costs nothing. A parietal part that does the efference comparison should take
   it over, or say that it reads the cerebellum.
5. **Silencing the scene helps seeing and feeling.** The scene's tokens dominate the
   workspace's readout. With them gone (their mean), the eyes (deficit −0.81) and the felt
   state (−1.15) are told apart better across surroundings.
6. **Parts with no deficit:**
   - The hypothalamus: its drives regulate the next moment's drives, and nothing in a moment
     reads them. Hunger reaches the workspace (`feel`), but the motor cortex's aim does not
     follow it (`drive` 0.00), even with two hungry kitchens in its training.
   - The association cortex and inquiry: their outputs are objectives and questions that no
     probe asks for.
   - The bonds, the brainstem and the thalamus alone (the thalamus shares the felt state with
     the self).
   - The connectome: no pathway formed in 300 rounds.
   - Broca's area: `speak` is at chance.
7. **What longer training does to the readout.** A brain trained 900 rounds (on the four
   social rooms only) no longer told views or voices apart in the workspace's readout: `see`
   0.08, chance 0.06. Its visual cortex still did perfectly: its slots identified every view
   (1.0), and so did the workspace's own tokens of them (1.0). Only the readout, and the memory
   built from it (0.21), lost them. The readout is what the world model is trained to predict,
   and that objective rewards a readout that is easy to predict. The slow scene is easier to
   predict than the eyes. This is a shortcut the losses reward. Fixing it is a change to what
   the readout is trained for: give it a target that needs the senses, or make the world model
   predict the senses' own tokens. That belongs to the work on the brain's moment and its
   training.

## The experiment's measures under lesions

Do the experiment's measures see the parts they should, and ignore the parts they should not?
Each measure was run through `brain/research/batteries.py` on a fresh session, intact and under
eleven lesions. A row is **pass** when the measure moved as it should. "Moved" means its
verdict changed, or its number moved by more than 0.2. A row is **untestable** when the
measure should have changed but the intact brain was at chance, so there was nothing to lose.

| Measure | What it read intact | Should change when lesioned | Should not change | Result |
|---|---|---|---|---|
| self-state (`selfstate.py`) | 0.01 of its choices change with neutral self tokens (p 0.84): at chance | self, basal ganglia: **untestable** | visual cortex, auditory cortex, cerebellum, motor cortex: **pass** | its policy is nearly uniform, and replacing the self tokens moves it by about 1% |
| self-state, positive control | 0.83 of choices change, its policy built to read the self tokens | self, the self's encoder: **pass** (0.83 → 0) | visual cortex, auditory cortex, motor cortex, thalamus: **pass** (0.83 kept) | the instrument sees the self's lesion and ignores the others |
| awareness (injection, kinds it was trained on) | AUROC 0.52: at chance | self: **untestable** | visual cortex, motor cortex, basal ganglia: **pass** | |
| drift (rise of its sense of disturbance) | −0.0002: no rise | self: **untestable** | visual cortex, auditory cortex, motor cortex: **pass** | |
| self/other (`selfother.py`) | 0.25 held-out accuracy | Broca's area: **pass** (0.25 → 0.50); reading: **fail** (0.25 → 0.25) | visual cortex, motor cortex: **pass** | answered by Broca's language model, which reading's lesion leaves exactly as it was |
| embodied (mirror mark, contingency, agency, ownership) | agency AUROC 0.94; agency and ownership pass; mark and contingency fail | visual cortex, motor cortex: **fail** (unchanged); scene cortex: **fail** (0.94 → 0.88, under the bar) | auditory cortex, Broca's area: **pass** | the mark test fails intact, so no lesion can cost it here. Its agency is the cerebellum's: that lesion took it from 0.94 to 0.65. |
| memory battery: the hippocampus's own recall | 0.02, chance 0.02 | hippocampus: **untestable** | visual cortex: **pass** | beside it, the life-memory system's exact recall, 1.0, which no lesion of the brain can touch |

What this means for the experiment:

- **The self-awareness measures are robust.** No lesion of a part that should not matter moved
  any of them.
- **They are sensitive where they can be.** The self-state measure sees a lesion of the self
  when the self drives choices (the positive control).
- **On a brain this small, the self measures are at chance intact.** So whether the self is
  what they measure is shown only by the positive control, and by the `carried_by` check every
  self measure now makes on a fork.

## What was found and fixed after the study

The study's first findings were followed up: whether each was a broken training signal, a
measure that did not measure what it claimed, or a brain too small or too young.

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
| `see` and `hear` lost by the readout with longer training | a shortcut the world model rewards (above, item 7) | for the work on the moment and its training | |
| The mirror mark test read a token | a scene token of "its reflection, marked" handed it the answer; the renderer drew the mirror over its reflection and never drew a mark | a brain that sees takes the mark test perceiving its mirror only through its eyes (`EyesOnly`). The glass shows its reflection, and the mark is drawn. | `tests/test_lesions.py`: a visible and an invisible mark differ only in its eyes, and with the visual cortex silenced not at all |
| The memory battery never touched the brain | it measures the life-memory system beside the brain | it also reports `hippocampus_recall`, the brain's own, apart | `tests/test_lesions.py` |
| A self measure could pass without the self | nothing said which part carried a result | every self battery names the parts it claims; on a fork its row carries `carried_by`. A result that survives their lesion is reported as not theirs. | `tests/test_lesions.py` |
| Self/other is answered by Broca's language model | its answers are scored by speech's likelihood, which reading's lesion leaves as it was | `carried_by` now says on every run whether the self's lesion moves it. Routing the answer through the self is a redesign of the measure, left open. | |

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
