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

- `"region.child"` silences one sub-part, such as `self_system.metacognition`;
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
| `predict` | its next moment: the cerebellum's prediction against the next workspace (cerebellum) | R² against the mean next workspace | 0 |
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
Each of 300 rounds is one step of life in the fake room (rendered, the caregiver guiding, the
person talking), one of the film, one of the books and one of speech, with every gate open.
That is 1,200 steps, 347 s on one CPU thread. This was the shortest training that gave signal.
A 900-round brain was measured too: its workspace's readout no longer told the views or the
voices apart across surroundings (`see` 0.12, interval [0.04, 0.24], against chance 0.06;
`hear` 0.19 [0.00, 0.38] against 0.13). With longer training the readout comes to carry the
surroundings, not the eyes or the ears. The matrix (27 lesions and 15 probes, intervals from
1,000 draws, 1,000 permutations a cell) took about 60 s. The experiment's measures took 35 s
a condition. [`img/lesions.json`](img/lesions.json) holds every number.

**Which jobs the intact brain does above chance.** Each score is the intact brain's, with its
95% interval:

| Probe | Intact [95%] | Chance | Above chance | The table's home |
|---|---|---|---|---|
| `see` | 0.75 [0.59, 0.88] | 0.06 | yes | visual cortex |
| `hear` | 0.81 [0.62, 1.00] | 0.13 | yes | auditory cortex |
| `read` | 0.17 [0.04, 0.33] | 0.08 | no | reading |
| `speak` | 0.19 [0.16, 0.23] | 0.16 | yes, barely | Broca's area |
| `recall` | 0.02 [0.00, 0.06] | 0.02 | no | hippocampus |
| `predict` | −0.43 [−0.50, −0.36] | 0 | no: worse than predicting the mean | cerebellum |
| `choose` | 0.97 [0.91, 1.00] | 0.06 | yes | basal ganglia |
| `drive` | 0.00 [−0.00, 0.00] | 0 | no | hypothalamus |
| `act` | 0.58 [0.53, 0.64] | 0.23 | yes | motor cortex |
| `feel` | 0.19 [0.06, 0.34] | 0.06 | no | self (its insula) |
| `salience` | 0.50 [0.25, 0.75] | 0.50 | no | self (its amygdala) |
| `monitor` | 0.50 [0.34, 0.65] | 0.50 | no | self (its metacognition) |
| `empathy` | −3.91 [−4.56, −3.19] | 0 | no: worse than her mean mood | bonds |
| `continuity` | 0.44 [0.19, 0.69] | 0.13 | yes | narrative |
| `agency` | 0.79 [0.74, 0.83] | 0.50 | yes | self ("agency") |

**The matrix**, on the seven measurable jobs. Each cell is the deficit; **bold** marks
q < 0.05. A cell can be bold at 0.00: a deterministic network's tiny, consistent change is
significant and still costs nothing.

| Part | `see` | `hear` | `speak` | `choose` | `act` | `continuity` | `agency` | Finding |
|---|---|---|---|---|---|---|---|---|
| visual cortex | **1.00** | 0.00 | −0.05 | 0.00 | −0.00 | 0.00 | 0.02 | own job: see |
| auditory cortex | 0.00 | **1.00** | 0.15 | 0.00 | **0.00** | 0.00 | 0.00 | own job: hear |
| reading | **0.64** | 0.18 | −0.55 | −0.03 | 0.03 | 0.20 | 0.01 | costs see (the table puts it elsewhere) |
| scene cortex | −0.36 | 0.00 | −0.48 | 0.10 | **0.87** | 0.40 | 0.10 | costs act (the table puts it elsewhere) |
| bonds | 0 | 0 | 0 | 0 | 0 | 0 | 0 | no deficit |
| thalamus | 0 | 0 | 0 | 0 | **0.00** | 0 | 0.02 | no deficit |
| brainstem | 0 | 0 | 0.18 | 0.03 | **−0.00** | 0 | 0 | no deficit |
| workspace (prefrontal) | **1.00** | **1.00** | −0.44 | **1.00** | **0.69** | 1.00 | 0.02 | global deficit |
| self | 0 | 0 | 0.05 | 0 | 0 | 0 | 0.02 | no deficit |
| hippocampus (recall) | 0 | 0 | 0 | 0 | 0 | 1.00 | 0 | no deficit (continuity: p 0.025, q 0.15) |
| narrative | 0 | 0 | 0 | 0 | 0 | 1.00 | 0 | no deficit (continuity: p 0.025, q 0.15) |
| cerebellum | 0 | 0 | 0 | 0 | **0.00** | 0 | **1.00** | costs agency (the table puts it in the self) |
| hypothalamus | 0 | 0 | 0 | 0 | 0 | 0 | 0 | no deficit |
| association | 0 | 0 | 0 | 0 | 0 | 0 | 0 | no deficit |
| inquiry | 0 | 0 | 0 | 0 | 0 | 0 | 0 | no deficit |
| basal ganglia | 0 | 0 | 0 | **1.00** | 0 | 0 | 0 | own job: choose |
| Broca's area | 0 | 0 | 1.06 | 0 | 0 | 0 | 0 | no deficit (speak: p 0.007, q 0.051) |
| motor cortex | 0 | 0 | 0 | 0 | **1.68** | 0 | 0 | own job: act |
| connectome | 0 | 0 | 0 | 0 | 0 | 0 | 0 | no deficit (no pathway formed) |
| self: encoder, affect, metacognition, agency, introspection, each alone | 0 | 0 | ≤ 0.05 | 0 | 0 | 0 | ≤ 0.02 | no deficit |
| self + thalamus | 0 | 0 | 0.05 | 0 | 0 | 0 | 0.02 | no deficit together |
| visual cortex + scene cortex | **1.00** | 0 | −0.48 | 0.17 | **0.87** | 0.40 | 0.10 | see and act |

**Double dissociations.** The cleanest is between the visual cortex and the auditory cortex,
on `see` and `hear`: each lesion costs its own job fully and the other not at all. The parts
with a specific deficit are the visual cortex and reading (`see`), the auditory cortex
(`hear`), the basal ganglia (`choose`), the motor cortex and the scene cortex (`act`), and the
cerebellum (`agency`). Every pair of them with different jobs dissociates the same way: 19
double dissociations in all. For example, the basal ganglia cost `choose` and spare `act`, and
the motor cortex costs `act` and spares `choose`. Two parts that share a job do not
dissociate: the motor cortex and the scene cortex, or the visual cortex and reading.

**Smeared jobs.** Three parts each cost `act`: the motor cortex, the scene cortex whose tokens
it aims among, and the workspace. Seeing is cost by the visual cortex, by reading (below) and
by the workspace.

### What the matrix says about the wiring

These are findings about the wiring as it is, for the work that splits the self into its
human parts:

1. **The senses and the output regions have their own jobs.** The visual cortex (seeing), the
   auditory cortex (who is speaking), the basal ganglia (choosing), and the motor cortex with
   the scene cortex (aiming at the intended thing) each pass the strict test: a deficit of 1
   on their own job, about 0 on the others, and double dissociations with each other.
2. **The workspace is a hub, not a part with a job.** Losing it costs every measurable job of
   the senses and of choosing and acting. That is what a global workspace is.
3. **The self has no job this study can see.** Lesioning the whole self, any one of its five
   sub-parts, or the self with the thalamus together costs nothing measurable. The jobs the
   table gives it are at chance in the intact brain: its insula (`feel`), its amygdala
   (`salience`) and its metacognition (`monitor`). The one it does do, `agency`, is not its
   own. A brain whose self can be lesioned without loss has a self that does no work yet.
   Three facts explain it:
   - its tokens barely move with its state (`feel` at chance; the self-state measure's
     positive control below had to scale the difference to unit length);
   - its felt state also reaches the workspace through the thalamic relay;
   - nothing downstream depends on its outputs.
4. **The felt sense of agency is the cerebellum's.** It is made by the cerebellum's efference
   model (`brain/embodiment/forward.py`, `felt_agency`). The self's agency head (its `control`
   channel) plays no part: lesioning it costs nothing. The map says the self does agency;
   the code says the cerebellum does. A parietal part that does the efference comparison
   should take it over, or say that it reads the cerebellum.
5. **Reading's silence disturbs seeing.** Lesioning reading costs 0.64 of `see`. A constant
   stream of words (their mean) changes how the workspace's readout weighs the eyes: the
   readout's streams are entangled, not separate channels. In the other direction, lesioning
   the scene cortex improves reading and seeing across surroundings (negative deficits): the
   scene's tokens dominate the readout, and what the being reads barely reaches it
   (`read` 0.17, at chance). Words reach speech through the workspace's tokens, which Broca's
   area attends. They hardly reach the readout that memory, choosing and prediction read.
6. **Memory and narrative carry continuity together.** Silencing the hippocampus's recall or
   the narrative takes `continuity` back to chance (deficit 1.0 each, p 0.025), but eight
   lives are too few for the matrix's false discovery rate (q 0.15). Episodic recall itself
   (`recall`) is at chance: a partial cue does not bring its own episode back.
7. **Parts with no deficit:**
   - The hypothalamus: its drives regulate the next moment's drives, and nothing in a moment
     reads them. Hunger still steers nothing (`drive` 0.00).
   - The association cortex and inquiry: their outputs are training objectives and questions
     that no probe asks for.
   - The bonds.
   - The brainstem and the thalamus: what they carry, other routes carry too.
   - The connectome: no pathway formed in 300 rounds.
   - Broca's area: it falls just short of the bar on `speak`, whose intact score is barely
     above the best constant answer.
8. **Several jobs are not learnt at this size and age:** `read`, `recall`, `predict` (worse
   than the mean), `drive`, `feel`, `salience`, `monitor` and `empathy`. A part whose job is at
   chance cannot be tested by its lesion. These are the first things to measure again on a
   larger brain, with the battery on a fork of the life.

## The experiment's measures under lesions

Do the experiment's measures see the parts they should, and ignore the parts they should not?
Each measure was run through `brain/research/batteries.py` on a fresh session, intact and under
eleven lesions. A row is **pass** when the measure moved as it should. "Moved" means its
verdict changed, or its number moved by more than 0.2. A row is **untestable** when the
measure should have changed but the intact brain was at chance, so there was nothing to lose.

| Measure | What it read intact | Should change when lesioned | Should not change | Result |
|---|---|---|---|---|
| self-state (`selfstate.py`) | 0.02 of its choices change with neutral self tokens (p 0.43): at chance | self, basal ganglia: **untestable** (nothing to lose) | visual cortex, auditory cortex, cerebellum, motor cortex: **pass** | its policy is nearly uniform (each of the eight actions 0.11 to 0.18), and replacing its self tokens moves it by about 1%: the self tokens differ little from state to state, and the basal ganglia read memory, which they barely move |
| self-state, positive control | 0.80 of choices change, its policy built to read the self tokens | self, the self's encoder: **pass** (0.80 → 0) | visual cortex, auditory cortex, motor cortex, thalamus: **pass** (0.80 kept) | the instrument sees the self's lesion and ignores the others |
| awareness (injection, kinds it was trained on) | AUROC 0.50: at chance | self: **untestable** | visual cortex, motor cortex, basal ganglia: **pass** | |
| drift (rise of its sense of disturbance) | −0.0006: no rise | self: **untestable** | visual cortex, auditory cortex, motor cortex: **pass** | |
| self/other (`selfother.py`) | 0.00 held-out accuracy: below chance | Broca's area: **pass** (0 → 0.42); reading: **untestable** (0 → 0: nothing to lose) | visual cortex, motor cortex: **pass** | answered by Broca's own language model, which prefers the wrong answer every time; reading's lesion leaves it exactly as it was. The self's lesion moved it too (0 → 0.25). |
| embodied (mirror mark, contingency, agency, ownership) | agency AUROC 0.93; contingency, agency, ownership pass; mark fails | visual cortex: **fail** (unchanged); motor cortex: **fail** (unchanged); scene cortex: **fail** (0.93 → 0.80, under the 0.2 bar) | auditory cortex, Broca's area: **pass** | it reads the mirror through the scene's tokens (a reflection is a sighting), not through the eyes. Its agency is the cerebellum's: that lesion took it from 0.93 to 0.63. |
| memory battery (`eval/memory.py`) | exact recall 1.0 | hippocampus: **fail** (unchanged) | visual cortex: **pass** | it measures the life-memory system beside the brain (`brain/memory/recollection.py`), not the hippocampus region: no lesion of the brain can touch it |

What this means for the experiment:

- **The self-awareness measures are robust.** No lesion of a part that should not matter moved
  any of them.
- **They are sensitive where they can be.** The self-state measure sees a lesion of the self
  when the self drives choices (the positive control).
- **Three measures do not measure what their names suggest.** These are design facts, not
  noise:
  - the **mirror and embodied tests do not use vision**;
  - the **self/other test is a test of Broca's language model** (reading's lesion leaves it
    exactly as it was; Broca's moves it);
  - the **memory battery does not test the brain's hippocampus**.

  The expectation that losing vision would break the mirror test fails for that reason. A researcher reading those measures as evidence about the eyes, about
  understanding others, or about the hippocampus would be misreading them.
- **On a brain this small, the self measures are at chance intact.** So whether the self is
  what they measure is shown only by the positive control. The battery is the way to see it
  on the life itself.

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
- **Eight lives and 16 to 24 items per probe give wide intervals.** A deficit of 1 on
  `continuity` did not survive the matrix's false discovery rate.
- **Training longer is not guaranteed to show more.** The 900-round brain lost the signal on
  seeing and hearing that the 300-round brain had.

What it can show, it shows. The matrix code, the harness and the probes run unchanged on the
life's brain, on a fork, at any age: the `lesions` battery below.

## For researchers

The `lesions` battery ([`brain/research/batteries.py`](../brain/research/batteries.py)) runs
the study on a fork of the life, at any age, and writes the whole matrix, its intervals and
its findings into the record as a `measure` row, like the other batteries. It takes these
arguments:

- `parts`: which parts (all by default);
- `together`: pairs lesioned together, such as `"self_system+thalamus"`;
- `subparts`: finer lesions, such as `"self_system.metacognition"`;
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

The lesion code, the probes and this study's script are how the being is measured. They are
on the self-change gate's protected list (`brain/guard/selfchange.py`): `brain/eval/` already
was, and `scripts/lesion_study.py` was added.
