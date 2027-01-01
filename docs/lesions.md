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
# one seed's brain and its matrix, each seed in a cache of its own (without --seed: the cache's brain, whatever its seed)
OMP_NUM_THREADS=1 nice -n 10 python scripts/lesion_study.py --seed 1 --cache ~/.cache/hbp-lesions/seed-1 --rounds 900 --no-measures --out /tmp/lesions-seed-1
python scripts/lesion_study.py --summarize /tmp/lesions-seed-0 /tmp/lesions-seed-1 /tmp/lesions-seed-2   # seeds side by side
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
The `heading` probe (which way it faces, kept by the inner compass: [brain-anatomy.md](brain-anatomy.md#the-inner-compass))
came after round eight's study, whose brain had no compass; it waited until
[the eleventh round](#the-study-on-todays-brain-the-inner-compass-and-instincts-the-eleventh-round) ran it.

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
| `predict` | its next moment: the cerebellum's prediction against the next moment as its world model is trained to predict it (perception and the scene through the EMA copy, no memory or self tokens; `continuity.perceived_target`), as the life grades its surprise (cerebellum); **on eight days of the bench's kind from the eighth round (post hoc), see below**: 1,472 moments | R² against the mean | 0 |
| `heading` | which way it faces, kept by its inner compass from its own turns and steps and what it sees: over the lived day, each being's believed heading from its first tick against how far it truly turned (its world's own heading, never an input to it) (entorhinal cortex; head direction) | cosine of the error | a heading that never moves: the cosine of how far it truly turned |
| `choose` | its choice following the situation (basal ganglia) | identification from its policy and value | 1/16 |
| `drive` | hunger steering its aim: an apple in view, hungry and fed (hypothalamus) | P(aim at food \| hungry) − P(aim at food \| fed) | 0 |
| `act` | aiming at the thing the caregiver meant (motor cortex) | probability of that target among those it could aim at | 1/options |
| `feel` | its own state (body and self-loop) reaching what it reports from (insula) | identification | 1/16 |
| `salience` | a person in distress, or a bump that hurts, tagged as mattering (amygdala) | salience higher than in the calm twin | 0.5 |
| `monitor` | confidence that follows its own accuracy on the passages (anterior cingulate; metacognition) | concordance | 0.5 |
| `empathy` | how the person feels (bonds; empathy) | R² against her mood | 0 |
| `selfother` | its own words from the same words said by another (temporoparietal junction) | nearest centroid, one left out | 0.5 |
| `selfref` | "you are tired" moving its self-loop more than "Ada is tired" (default-mode self network; the self's cortex) | per pair | 0.5 |
| `selfmodel` | its self-model predicting its own coming felt state: each tick's predictions matched to the beings' felt states (default mode; the self's cortex) | identification | 1/8 |
| `selfreport` | saying truly how it is: for 16 felt states in a quiet moment, is it readier to say "i am hungry" (tired, unsure, glad) than the opposite in the states where it is so, spoken by Broca's area from the default mode's write into speech alone (default mode; the self's cortex); **changed in round six (post hoc), see below**: unsure is less sure than it usually is, and its opposite is "i am certain" | concordance of that readiness, standardized within each attribute, with its being so | 0.5 |
| `continuity` | which life it is living: its narrative halfway matched to its narrative at the end (narrative; autobiographical) | identification | 1/8 |
| `agency` | its own action from an external one: felt agency with its own efference copy against another's (parietal; agency) | per moment | 0.5 |
| `learning` | how much twenty steps of learning from a lived stretch teach its striatum what the body's choices were worth: only the striatum learning, from its own objective, scored on the values' differences from their mean; **its stretch rebuilt in round six (post hoc), see below**: kitchens where the bodies go for things, scored on the moments they do (dopamine) | per moment a body goes for something, the error gone | 0 |
| `learning_stability` | **added after round four (post hoc), see below**: the same stretch and the same striatum-only learning at a step six times larger, for forty steps; does the learning settle or run on (dopamine) | per moment a body goes for something, the share of its value's movement made in the first twenty steps | 0.5 |
| `surprise` | arousal rising when the next moment is another room's (noradrenaline); **matched from the eighth round (post hoc), see below**: the other room's moment as the one that came in whether words are heard and the person is in view, 640 items on eight days | per pair | 0.5 |
| `gain` | seeing through heavy noise (acetylcholine) | identification of noisy views | 1/16 |

Three choices in this table need a reason:

- **`read` is not scored through speech.** Reading aloud cannot tell reading from speaking: a
  silenced Broca's area fails a reading test that needs it to speak.
- **`choose` checks less than its job.** It checks only that its choice follows the
  situation. In a stretch of life its eight actions now have consequences and each is credited
  with the stretch's own reward (docs/training.md), but what it gets hardly depends on which it
  took, so there is still no per-moment value worth checking them against.
- **`selfreport` is a concordance, not a share right.** One answer for every state is right
  as often as that answer happens to be true; ordered by its readiness to say so, a report that
  does not follow the state scores exactly 0.5.
- **`selfreport` was changed in round six, after seeing round five's result (post hoc).** Round
  five found the report said only being glad truly ([training.md](training.md#round-five)), and
  round six took apart why ([training.md](training.md#round-six-saying-how-it-is)). Two of the
  things it found are in what the probe asks, and the probe asks them as training now does; its
  rationale and rule were written here and committed before the changed probe was first run, and
  are reported whatever they show.
  - *Being unsure is being less sure than it usually is.* Its felt confidence is its
    metacognition's chance that its answer is right. In the study's lived stretches that sat
    below 0.5 in 99% of the reports (a brain that is mostly wrong about what it hears), so "i am
    unsure" was true almost always and there was nothing to learn or to score. As surprise is
    for its self-loop (surprising relative to how things usually go), unsure is now confidence
    below how sure it usually is where it says how it is: the value its felt confidence has
    lately been above as often as below in the lived moments it reports from (a running median,
    `InteroceptiveMonitor.usual`, saved with the self-loop's scales). The probe reads it once from the brain it is given, so every lesion
    is scored against the same answers; a brain with none is scored against 0.5, as before.
  - *"i am certain" is the opposite of "i am unsure".* "i am sure" and "i am sad" began with the
    same letter after "i am ", so one next-letter choice and the one after it ("ure" or "ad")
    answered two attributes at once: learning to say "sad" moved the readiness to say "unsure".
    Every statement now begins with a letter of its own (a test holds it).
  - *Unchanged:* the sixteen states (energy, rest, warmth, pain, health, valence, arousal,
    confidence and sleep pressure drawn uniformly over their ranges, each independently), the
    quiet moment, the readiness (how much likelier Broca's area finds the statement that it is
    so than the one that it is not, the whole statement), and the score: the concordance of that
    readiness, standardized within each attribute, with its being so; chance 0.5.
- **Every probe has its part.** The anatomy ([brain-anatomy.md](brain-anatomy.md)) gave the
  self its own regions and the neuromodulators theirs, so no probe waits now: `feel` is the
  insula's, `salience` the amygdala's, `monitor` the anterior cingulate's, `agency` the
  parietal cortex's, `selfother` and `empathy` the temporoparietal junction's, `selfref`,
  `selfmodel`, `selfreport` and `continuity` the self cortex's and the default mode's, and
  `learning`, `surprise` and `gain`
  belong to dopamine, noradrenaline and acetylcholine. A phrase an entry uses for another
  part's work ("the cerebellum's prediction") makes no home.
- **`learning_stability` was added after round four's result (post hoc).** Round four found
  that `learning` shows no job for dopamine: twenty steps leave the striatum's value error where
  it was, intact or with the VTA silenced. A sweep run afterwards (a larger step, 0.3) found the
  difference somewhere else: with the VTA silenced the value learning runs away (the error on
  the values' differences −0.29 after 20 steps, −70 after 60), while intact it stays put
  (−0.02). `learning` is kept as it was; this probe asks the other question, and because the
  question was chosen after seeing that result, its rationale and its scoring rule were written
  here and committed before it was first run, and are reported whatever they show.
  - *Rationale.* The striatum learns its values from the VTA's teaching signal, what came less
    what it expected (`VentralTegmental.teach`, the third factor of a three-factor rule). An
    error closes on itself: as the values reach what follows, it shrinks, and the learning
    slows and stops where the values are right. A teaching signal that is the same whatever
    happened (a silenced VTA gives its mean, a constant) never closes: it moves the values as
    far late as early, or farther. A striatum that does not learn does not move them at all.
  - *Items and steps.* `learning`'s lived stretch (four beings, two of them hungry in a kitchen)
    and its learning (only the striatum's synapses, only its own objective, plain gradient
    steps), at a step of 0.3 (`STABILITY_RATE`) for 40 steps (`STABILITY_STEPS`). One item per
    moment of the stretch: the striatum's value of what that body went for, taken at the start
    (v0), after 20 steps (v20) and after 40 (v40), without learning while it is taken.
  - *Score.* Per moment, the share of its value's movement made in the first half:
    |v20 − v0| / (|v20 − v0| + |v40 − v20|); 0.5 where it did not move at all; 0 where a value
    is no longer a finite number (it ran past any number). The probe's score is the mean over the
    moments. **Chance is 0.5**: a teaching signal that is the same every moment moves the values
    as far in the second half as in the first (to first order; farther, where the movement feeds
    on itself), and a striatum that does not move them scores exactly 0.5. Above 0.5 the learning
    slows as its error closes.
  - *What it can and cannot show.* The VTA's teaching signal is a subtraction with no weights of
    its own: a deficit here shows that the striatum learns only through the error the VTA hands
    it, and that this error is what bounds the learning, not that the VTA learned anything. A
    silenced basal ganglia gives constant values that do not move, so it scores chance too: the
    striatum is where the learning happens. The step and the number of steps were chosen from
    round four's sweep, on a brain trained on the same code before this round; the study's
    numbers below come from a brain trained after it.
  - *Its first run* ([round five](#results-after-round-five-which-words-it-hears-the-seventh-round)): exactly 0.50
    under every lesion. Not a result about the VTA: no body in the stretch goes for anything, so
    no value moves.
- **Round six rebuilt the stretch both learning probes learn from (post hoc: a change made after
  seeing round five's null result).** In round five's stretch (two fed beings in social rooms and
  two hungry ones in kitchens, three ticks) the body's own aim was "nothing" at all twelve
  moments, and the striatum's value of nothing is a constant zero: `learning` scored exactly
  0.00 and `learning_stability` exactly 0.50 intact and under every lesion, and `learning`'s
  0.00 in every round before was the same. The stretch, the items and the scoring below were
  written down and committed before either probe was run on them, and are reported whatever they
  show.
  - *Rationale.* What the striatum's value learning can show needs values that can move: moments
    at which the body goes for something. A hungry body goes for food it can see (a body with
    none in view searches, aiming at nothing), and a fed one sometimes does too, so a stretch of
    hungry and fed bodies each with food in view gives values of the same thing whose returns
    differ by need: what the values have to learn. The values of nothing are left out: they are
    not learnt, and every one of them would score as if nothing were learnt.
  - *The stretch.* Eight kitchens (`FakeWorld.feeding`, seeds 510 to 517, rendered when the brain
    sees), one body each, standing where it joins (the middle of the room, facing north) with an
    apple placed 1.8 m ahead of it; the first, third, fifth and seventh hungry (energy 0.25), the
    others fed; the caregiver guiding as in training (half the moments); eight ticks. It is lived
    once, by the brain as it is the first time either probe runs (the study runs the intact brain
    first), and kept: every lesion learns from the same stretch, so the items are the same moments
    under every lesion (round five's was lived again under each lesion). Checked before this was
    written, without running either probe: on round five's 900-round brain 36 of the 64 moments
    have the body's own aim on a thing.
  - *Items.* The moments at which the body's own aim (the motor cortex's target, the option whose
    value the striatum's objective learns: `world["target"]`) is not "nothing". None: the probes
    are missing on that brain.
  - *`learning`'s score.* As before on these items: per item, the squared error of the value's
    difference from the items' mean value against the return's difference from the items' mean
    return (the returns as first measured), before learning minus after 20 steps at 0.05. Chance 0.
  - *`learning_stability`'s score.* As before on these items: per item, |v20 − v0| / (|v20 − v0| +
    |v40 − v20|) over 40 steps at 0.3, 0.5 where it did not move, 0 where it is no longer a finite
    number. Chance 0.5.
  - *Its first runs* ([round six](#results-after-round-six-what-it-hears-the-eighth-round)): on round five's
    900-round brain `learning` 0.10 and `learning_stability` 0.63, both above chance, and with the
    VTA silenced −0.55 and 0.03; on round six's, 0.08 (not above chance) and 0.64, with the VTA
    silenced −12.1 and 0.15 (the VTA's own job).
- **Round six (the world model) made the bench hand the brain the moment as its life does (post
  hoc: a change made after seeing a pilot's bench).** Its rationale and rule were written here and
  committed before the changed bench was first run, and are reported whatever they show.
  - *Rationale.* `Brain.moment` grades the last prediction against this moment as the world model
    is trained to predict it: perceived through `target_regions`, the slow EMA copy, in training,
    in a life (`Life.rollout` hands it the trainer's) and in a conversation (`InteractionSession`
    hands it the life's). The bench never handed it one, so every replayed moment was perceived
    through the brain's own modules, which only the bench does. From round six the cerebellum also
    takes that moment into its trace of the place (the anatomy's state the bench already carries),
    which makes the gap matter more: on a 300-round brain of this round's code the moment as the
    bench let it perceive it sat 10.9 from the EMA copy's (whose norm is 8.6); on 900-round brains
    0.5 to 1.3 (norm 8.7 to 9.0). `predict` and `surprise`'s targets were always the EMA copy's.
  - *The change.* `Bench.think` passes the bench's EMA copy (`Bench.target`, the life's) as
    `target_regions`, as the life does. Nothing else: the same items, the same targets, the same
    scores, chance and statistics; `probe_predict` still asks whether the cerebellum's prediction
    of the next moment beats one that never changes. A bench without an EMA copy, or a brain whose
    senses are borrowed, perceives as before.
  - *Reported both ways.* The round's baseline and final brains are given on the bench as it was
    and as it is now (their intact probes), whatever they show.
- **The eighth round made `surprise` compare like with like and gave `surprise` and `predict`
  enough items to decide (post hoc: changes made after seeing that neither could give a
  verdict).** The world-model round found that neither probe can, as it stands
  ([round six](#results-after-round-six-the-world-model-the-eighth-round),
  [training.md](training.md#round-six-the-world-model)). The rationale and rules below were
  written here and committed before either changed probe was first run; their counts come from
  what the confound is and from the intervals already published, not from the changed probes'
  outcomes, and are reported whatever they show.
  - *More days, the same day.* The bench lives its day (eight beings, 24 ticks: a social room
    each, the caregiver acting, the same temperaments and needs at the start) as before, and for
    these two probes seven more days of eight beings lived the same way, each from its own seed
    (the bench's seed plus 1,000 times the day's number, for the rooms, the caregiver and the
    draws): `Bench.days`, 8 by default. Each day is replayed as the bench replays its own, apart:
    its eight beings share their episodic store, as the bench's do, and nothing else. The first
    day is the bench's own, so every other probe's items are what they were. A day is as long as
    before (the trace of the place has seen as many moments at each point of a day), its rooms are
    of the same kind, and its moments are perceived and graded as before: more items, not an
    easier question.
  - *`predict`'s items.* Every moment after the first of every being of every day: 8 × 8 × 23 =
    1,472 (184 before). The score is as before: per moment, the error a prediction that never
    changes would make less the cerebellum's own error, over the mean of the first; the prediction
    that never changes is the mean of all 1,472 moments (one constant for all 64 rooms, as before
    one for the bench's eight); chance 0. *Why 1,472:* over 184 moments the interval is about
    ±0.12 (0.09 [−0.02, 0.21] and 0.04 [−0.04, 0.11] on round six's brains: a per-moment spread
    of 0.53 to 0.79). Over 1,472 it is about ±0.03 to ±0.04, so an R² of 0.05 has an interval
    above zero and one of 0.1 is well clear; the room's own mean over its whole day scored 0.11 to
    0.25 on those brains.
  - *`surprise`'s confound.* At the two moments of each day the old probe asks about, the other
    room's moment was taken from the being three along, five ticks later. On the bench's day
    (which is the world's, the same for every brain) the moment that came has words in 10 of the
    16 pairs and the other room's in 5; the two share whether words are heard in 9 of the 16,
    whether the person is in view in 8, whether the body is moving in 8. And a moment with words is
    further from any prediction: graded against the predictions the seven other rooms made the
    tick before (expected in none of them), a moment with words gives an error 1.84 times one
    without on round six's seed-0 brain (0.92 against 0.50) and 1.36 times on its baseline (1.17
    against 0.87). On that baseline, among moments with words, its own voice among them gave 0.60
    times the error of others' words alone, and a moving body 1.63 times a still one; among silent
    moments the person in view gave 0.80 times; on the round's brain each of these was within 0.05
    of 1. So the old pairs ordered which kind of moment the day put on each side, and round six
    found the error larger for the moment that came in 69% of them, and arousal following it.
  - *`surprise`'s pairs.* For each moment that came (a being's own next moment, tick n), its
    counterfactual is a moment of another room of the same day (another of its eight beings, whose
    episodes share the store as the old probe's did) that matches it on whether words are heard
    (its text stream not empty) and whether the person is in view (seen, in the room or in the
    mirror). Among those: the nearest tick of the day; then the fewest differences in whose words
    they are (its own voice among them, or only others') and whether its body is moving; then the
    earlier tick; then the room order (the being one along, two along, ...). Ticks before the fourth
    are never taken (every thing there is new, as `Bench.scenes` leaves them out). Every room of the
    bench is of one kind (a social room with the same furniture: the seeds move the portable things,
    the person and the being), so room kind is matched by construction. A moment with no match in
    its day is left out and counted in the probe's note (on the eight days at seed 0, before any
    brain: every one of the 320 is matched, 274 at the same tick, none more than six ticks away, 306
    matched by whose words and 259 by moving).
  - *`surprise`'s moments.* In every day, every being at ticks 5, 9, 13, 17 and 21 (the second
    moment of each stretch of four after the first: one per episode written), each with both of
    the old probe's halves: 8 × 8 × 5 × 2 = 640 items (32 before). *Why 640:* round five saw the
    locus coeruleus silenced take the probe from 0.72 to 0.56, a drop of 0.16, on 32 items, q 1.0.
    Even if every item's two values differed by the most they can (a spread of 1), a drop of 0.16
    is 4 standard errors over 640 items, past the permutation floor (p = 1/1001); in each of round
    six's six 900-round matrices this round re-measures, 47 to 98 of its 1,012 cells sit at that
    floor, and every one of them has q below 0.05.
  - *Unchanged in `surprise`:* the question and the halves. Per pair, its arousal at the
    counterfactual against at the moment that came, both begun from the same carried state (memory,
    felt state, last prediction, the anatomy's state, the episodes and the narrative of the replay
    at that tick); and its noradrenaline at the moment after (the being's own, both times) begun from
    the felt state, memory and anatomy each left. 1 when higher with the counterfactual, 0.5 a tie,
    0 otherwise; chance 0.5. The moment that came is the replay's own moment (the same computation
    the old probe made again).
  - *The old readings kept.* Each changed probe also gives its old reading (`readings["v1"]`: the
    old pairs, or the 184 moments of the bench's day with their own mean, computed as before on the
    same brain and the same replay). The matrix reports it beside the new (`readings` in its JSON,
    and in its text), with its own interval, drops, deficits, qs (the matrix's Benjamini-Hochberg
    over the same cells with the old reading's p in place of the new) and findings: the old and the
    new on the same brains.
  - *What it costs.* About seven replays and 40 counterfactual moments of eight more per lesion: on
    this machine about 20 s on a lesion's 45 to 55 s. The matrix's run time is reported with its
    first runs.
  - *Corrected after its first three runs (a fault in carrying out the rule, found in them; the rule
    is as above).* "The moment that came is the replay's own moment (the same computation the old
    probe made again)" was not so. Every moment thought moves the self-loop's running scales
    (`InteroceptiveMonitor`: the running mean and spread its felt surprise is read against), and the
    noradrenaline at the moment after is that felt surprise. The replay thought the moment that came
    with the scales as they stood at that tick; the counterfactual was thought after the whole day
    had moved them (on round six's baseline, seed 0, the running mean of surprise from 0.48 to 0.56
    over one day), so the two halves of a pair began from different selves. Arousal was the same to
    four decimals; the noradrenaline after a moment that came, thought again after the replay, was
    −0.01 where the replay's was 0.14 (tick 5). Corrected so that both are begun from the same
    state, all of it: the moment that came is thought again beside its counterfactual, and each of
    the four moments of a pair is thought from the brain as the probe began with it (`preserved`);
    and each day is replayed from that state too, as the bench's own day is (the seven others had
    each begun from a self-loop the days before it had moved). The old reading is as it was (its two
    moments thought one after the other, as before). The three runs with the fault (round six's
    world-model brains and its baseline at seed 0) are reported in the results, beside the corrected.
  - *Its first runs* ([the eighth round](#the-surprise-and-prediction-probes-made-to-decide-the-eighth-round)):
    on six brains of round six, `surprise` at chance on five (0.475 to 0.515) and 0.56 on one, where
    the locus coeruleus silenced costs it nothing counted; `predict` at or below a prediction that
    never changes on all six, decided (0.02 [−0.01, 0.05] at best); no job of the locus coeruleus or
    the cerebellum counted.
- **Round seven is judged by a rule written before it was trained for the record.** Round six's
  parts trained together for the first time (the merged code, 0052b77, 900 rounds, seeds 0 to 2)
  kept `feel` on two seeds and `salience` on one, and on none did silencing the default mode count
  against `selfreport` (its intact score 0.69 to 0.75, silenced 0.50, q 0.08 to 0.28). Round seven
  changes training, not a probe (9c1a87d: the workspace's readout keeps how it feels; what hurts and
  who is upset count in how strongly a moment is felt; half its days begin with a hurt). The rule
  below was committed before any brain of that code was trained for the record, and is reported
  whatever it shows.
  - *The runs.* The round's code trained from scratch, 900 rounds, `scripts/lesion_study.py --seed N
    --rounds 900 --no-measures`, seeds 0 and 1, and seed 2 if the machine allows (counted with them
    if it is run; one that is not is said not to be). Each seed against the merged code's own
    matrix on the same seed. The 300-round pilots that came before are not the record.
  - *Success, on every seed trained, in its own matrix:* `feel` above chance and the insula's own
    job; `salience` above chance and the amygdala's own job; `selfreport` above chance and the
    default mode's own job (what silencing the insula and Broca's area does to it given beside).
  - *Nothing given up:* every job counted on every seed of the merged code stays counted on every
    seed trained: `see` (visual cortex), `hear` (auditory cortex), `read` (language cortex),
    `choose` (basal ganglia), `act` (motor cortex), `drive` (hypothalamus), `learning` and
    `learning_stability` (VTA), `agency` (parietal cortex), `empathy` (temporoparietal junction).
  - *Reported either way:* which clause holds and which does not, on which seed; every probe's
    intact score and every part's own jobs beside the merged code's, seed by seed.
- **Round seven, continued, is judged by the same rule, written before it was trained for the
  record.** Round seven's code (9c1a87d) asked the readout to keep how it feels, and it kept its
  body's channels no more than before: in both seeds' 900-round brains a linear read of energy,
  rest, warmth, pain and health from the readout or the memory explained R² 0.05 or less, where
  valence explained 0.79 and 0.98 (results below). The body's channels enter the thalamic relay
  and the insula's tokens through columns that begin at zero (appended for brains made before
  them) and stayed near it (norms 0.13 to 0.37 where valence's are 1.0 to 1.2 in the relay, after
  900 rounds, on every brain measured). Round seven, continued (ebb7736), draws them in a brain made
  with a body, as the columns beside them were. The rule is round seven's, unchanged, on that code:
  seeds 0 and 1, 900 rounds, `--no-measures`, and seed 2 if the machine allows; each seed against
  the merged code's matrix on the same seed; committed before any brain of that code was trained
  for the record, and reported whatever it shows.
- **Round eight is judged by a rule written before it was trained for the record.** Round seven,
  continued (525897d) counted `feel` and `selfreport` on all three seeds and `salience` on none, and
  lost `read` on one seed where round seven had lost `see` on one. Round eight (a42f9f0) changes the
  wiring and training, not a probe: the amygdala's lateral nucleus takes in the felt body from the
  insula and the people in view (their faces, voices and the temporoparietal junction's reading of
  them); salience's label is about the moment (something new, its pain, the most upset person's
  distress, the hurt the moment brought), not the step's learning progress; the streams the
  workspace's readout keeps are weighed against each other; and its own voice is told by what it
  did, not by a label (the voice token's `own` flag and the "me:" of its heard text are gone, the
  efference copy carries what it said and when, and the cerebellum's forward model of its voice is
  taken from what it hears), with who is speaking reaching borrowed hearing. The rule below was
  committed before any brain of that code was trained for the record, and is reported whatever it
  shows.
  - *The runs.* The round's code, 900 rounds, `scripts/lesion_study.py --seed N --rounds 900
    --no-measures`, seeds 0, 1 and 2, each its own full matrix; and the study's 300-round brain with
    the experiment's measures (seed 0). The 300-round pilots that came before are not the record.
  - *Success, on all three seeds, each in its own matrix:* `salience` above chance and the amygdala's
    own job; `feel` above chance and the insula's own job; `selfreport` above chance and the default
    mode's own job, with silencing the insula and silencing Broca's area each a counted deficit on it
    (q < 0.05, deficit at least 0.25); and each of `see` (visual cortex), `hear` (auditory cortex),
    `read` (language cortex), `choose` (basal ganglia), `act` (motor cortex), `drive` (hypothalamus),
    `learning` and `learning_stability` (VTA), `agency` (parietal cortex) and `empathy`
    (temporoparietal junction) above chance and its part's own job.
  - *Nothing given up without a diagnosis:* every other job counted on a seed by round seven,
    continued (its three 900-round matrices) and not counted on that seed here is named, and why
    it was lost is written down.
  - *Its own voice* (the experiment's measure, `brain/eval/own_voice.py`, on the study's 300-round
    brain): above chance, and the double (another speaking in its voice) told apart, carried by the
    efference copy: its auditory or self pathway above chance with the true copy and not with the
    copy shuffled. Before: the committed study (the merged code, `img/lesions.json`): 1.00, carried
    by the sound; the double 0.54, at chance, carried by nothing.
  - *Not a probe change, but said here because it bears on one:* `selfother` asks whether its own
    words are told from the same words said by the person, and the moments it builds came to it
    marked "me:" and with the voice token's `own` flag; neither is perceived now. Its items are as
    they were.
  - *Reported either way:* each clause on each seed, every probe's intact score and every part's
    own jobs beside round seven, continued's.
- **Beside the probes, `choices`.** For each lesion, this records the share of the probes'
  moments whose winning choice it changes (`flips`) and how far it moves the choices
  without changing them (`lean`, total variation). The choices are the basal ganglia's
  action, the motor cortex's target, verb and whether to speak, and Broca's next word. A
  part can move how far a choice leans and never which one wins.

## Reading the matrix

For each probe, the intact score has a 95% percentile bootstrap interval over its items. The
probe is **above chance** when that interval clears chance. Only then can a lesion show a
deficit.

A probe changed after its results were seen keeps its old reading beside the new (`readings`, as
`surprise` and `predict` do from the eighth round): the matrix gives it its own interval, cells and
findings, its q from the matrix's Benjamini-Hochberg with its p in place of the new reading's.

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

## The study on today's brain: the inner compass and instincts (the eleventh round)

Since round eight's study the brain has gained instincts from birth, held by the brainstem
(withdrawal, orienting, startle and seeking); an inner compass, the entorhinal cortex's head
direction, path integration and places, whose calibration it learns by living; a body that knows
where it is only by that compass (no built-in GPS); a fast trace on every weight matrix; wiring born
over-connected, with sensitive periods and spontaneous waves; and no scripted words. The study's
brain was trained again on today's code (9e09fc7): 300 rounds, seed 0, 2,058,113 parameters
(2,054,273 before), 564 s of training and 7,493 s in all. It is now
[`img/lesions.json`](img/lesions.json) and the heatmap above. No probe changed; `heading` ran for
the first time.

A first run (9c987c9) found a gap in the study, not in the brain: its life had no day learner, and
the compass and the instincts learn from lived moments only while a day learns. Its compass kept
birth's gain of 0, its heading never moved, and `heading` read exactly chance (−0.20). The study's
life now lets both learn by their own rules, as a deployed life does (`Living` in the study
script); the day learner's fast weights and its nights stay out of the study, as in every round
before. Bold: above chance.

| Probe | Round eight's study brain | Today's | Chance |
|---|---|---|---|
| `see` | **0.78** | **0.94** | 0.06 |
| `hear` | **0.81** | **1.00** | 0.12 |
| `read` | **1.00** | **0.54** | 0.08 |
| `speak` | 0.15 | 0.16 | 0.16 |
| `recall` | 0.02 | 0.02 | 0.02 |
| `predict` | −0.47 | −0.62 | 0.00 |
| `heading` | — | **1.00** | −0.20 |
| `choose` | **1.00** | **1.00** | 0.06 |
| `drive` | **0.03** | **0.08** | 0.00 |
| `act` | **0.71** | **0.71** | 0.23 |
| `feel` | **1.00** | **0.41** | 0.06 |
| `salience` | **1.00** | **1.00** | 0.50 |
| `monitor` | 0.63 | **0.78** | 0.50 |
| `empathy` | **0.19** | −0.04 | 0.00 |
| `selfother` | **0.95** | 0.70 | 0.50 |
| `selfref` | **1.00** | 0.70 | 0.50 |
| `selfmodel` | **0.64** | **0.61** | 0.12 |
| `selfreport` | 0.59 | 0.46 | 0.50 |
| `continuity` | 0.38 | 0.25 | 0.12 |
| `agency` | **0.71** | **0.85** | 0.50 |
| `learning` | **0.12** | **0.08** | 0.00 |
| `learning_stability` | **0.88** | **0.88** | 0.50 |
| `surprise` | 0.51 | 0.53 | 0.50 |
| `gain` | **0.22** | **0.41** | 0.06 |

- *`heading` is the entorhinal cortex's own job.* 0.999 [0.999, 0.999] against chance −0.20, over
  184 moments of eight beings. With the entorhinal cortex silenced it is back to chance (deficit
  1.00, q 0.008), and no other part's lesion costs it anything (0.00 in every other row), so it
  dissociates doubly from every other job counted. The room turns a body exactly as far as it
  asks, with no slip, so the gain it learned keeps the heading by itself: the view's correction,
  which a real floor needs, is not tested on this bench.
- *Ten own jobs* (eleven before): the visual, auditory and language cortices; the VTA
  (`learning_stability`; it costs `learning` too, deficit 0.34, q 0.022, but not by the margin over
  its other costs); the amygdala (`salience`); the parietal cortex (`agency`); the entorhinal cortex
  (`heading`, new); the hypothalamus (`drive`); the basal ganglia (`choose`); and the motor cortex
  (`act`). Not the insula (`feel` 0.41; silenced, 0.13, q 0.060) and not the temporoparietal
  junction (`empathy` at chance, −0.04; 0.19 before).
- *`drive` is cost by the brainstem now* (deficit 0.55, q 0.008; 0.00 before), beside the
  hypothalamus, the insula, the scene cortex, the motor cortex, the workspace and the basal ganglia.
  The brainstem holds the instincts, and their seeking walks a hungry body up to ripe food.
- *`feel`* fell to 0.41 from 1.00, and from 1.00 on 9c987c9's run, whose compass never learned.
  The probe's states do not touch where it is or which way it faces; only training differs, through
  what the compass and the instincts learned. One seed cannot tell a cost from the swing `feel` has
  shown before (0.22 to 1.00 over round eight's three seeds). `read` is 0.54 (1.00; 0.79 on
  9c987c9's run), still the language cortex's own job.

**The experiment's measures.** 18 rows pass and 4 fail (17 and 3 before). **Self-state is above
chance on the study's brain for the first time:** 0.087 of its choices change with neutral self
tokens (p 0.004; 0.035 before). It is carried by the insula (silenced, 0.00) and by the default
mode, so its insula and basal-ganglia rows, untestable before, now pass. The same three fail as
before (the embodied measures do not move with the visual or the motor cortex; self/other not with
the language cortex), and one more: self/other (0.58) does not move with Broca's area. The
embodied sense of agency and ownership is still carried by the parietal cortex, and recognising
its own voice by the auditory cortex, the insula and the cerebellum.

**Left.** One seed at 300 rounds. The three 900-round seeds that round eight had are not yet run on
today's code, so the changes in `feel`, `read` and `empathy` are one brain's.

## Results after round eight: salience's pathways, the readout's balance, its own voice (the tenth round)

Round eight ([training.md](training.md#round-eight-saliences-pathways-the-readouts-balance-its-own-voice))
gave the amygdala the pathways salience needs (the felt body from the insula; the people in view,
their faces, voices and the temporoparietal junction's reading of them), made salience's label
about the moment, weighed the streams the workspace's readout keeps against each other, and had its
own voice told by what it did (the efference copy of its speech and the cerebellum's forward model
of its voice; the labels gone). It was judged by a rule committed before it was trained for the
record ([the probes](#the-probes), b3ac4f3). No probe changed. Three 900-round matrices
(`--no-measures`), one seed each, on round eight's code (a42f9f0; 9c7f4a8 after it changes borrowed
senses only, which the tiny brain has not), beside round seven, continued's on the same seeds; and
the study's own 300-round brain with the experiment's measures (seed 0). 2,054,273 parameters
(2,049,885 before: the amygdala's lateral nucleus 36, the forward model of its voice 4,352). Bold:
above chance.

| Probe | Continued, s0 | s1 | s2 | Eight, s0 | s1 | s2 | Chance |
|---|---|---|---|---|---|---|---|
| `see` | **0.88** | **0.81** | **0.69** | **0.94** | **0.84** | **0.72** | 0.06 |
| `hear` | **1.00** | **0.94** | **0.88** | **1.00** | **0.75** | 0.38 | 0.12 |
| `read` | **0.83** | **0.38** | **0.46** | **1.00** | **0.79** | **0.83** | 0.08 |
| `speak` | 0.20 | 0.16 | 0.14 | 0.19 | 0.18 | 0.17 | 0.16 |
| `recall` | 0.02 | 0.02 | 0.02 | 0.02 | 0.02 | 0.02 | 0.02 |
| `predict` | −0.24 | −0.09 | −0.97 | −4.87 | −0.35 | −0.03 | 0.00 |
| `choose` | **1.00** | **1.00** | **1.00** | **1.00** | **1.00** | **1.00** | 0.06 |
| `drive` | **0.09** | **0.06** | **0.07** | **0.10** | **0.13** | **0.09** | 0.00 |
| `act` | **0.83** | **0.78** | **0.81** | **0.78** | **0.76** | **0.82** | 0.23 |
| `feel` | **0.97** | **0.97** | **1.00** | **1.00** | **0.94** | **0.22** | 0.06 |
| `salience` | 0.31 | 0.44 | 0.75 | **1.00** | **1.00** | **1.00** | 0.50 |
| `monitor` | **0.82** | **0.90** | **0.72** | **0.74** | **0.90** | **0.75** | 0.50 |
| `empathy` | **0.44** | **0.46** | **0.42** | **0.54** | **0.46** | **0.40** | 0.00 |
| `selfother` | 0.70 | 0.70 | 0.65 | 0.60 | **1.00** | 0.65 | 0.50 |
| `selfref` | **1.00** | 0.70 | 0.00 | 0.40 | 0.50 | **0.90** | 0.50 |
| `selfmodel` | **0.54** | **0.54** | **0.65** | **0.55** | **0.58** | **0.58** | 0.12 |
| `selfreport` | **0.81** | **0.82** | **0.82** | **0.92** | **0.73** | **0.75** | 0.50 |
| `continuity` | **0.50** | **0.44** | **0.44** | 0.19 | **0.44** | **0.62** | 0.12 |
| `agency` | **0.76** | **0.80** | **0.79** | **0.83** | **0.82** | **0.79** | 0.50 |
| `learning` | **0.24** | **0.50** | **0.27** | **0.29** | **0.60** | **0.44** | 0.00 |
| `learning_stability` | **0.86** | **0.84** | **0.88** | **0.89** | **0.64** | **0.92** | 0.50 |
| `surprise` | **0.56** | 0.53 | **0.56** | 0.49 | **0.56** | 0.53 | 0.50 |
| `gain` | **0.28** | 0.19 | **0.47** | **0.44** | **0.38** | **0.25** | 0.06 |

**The rule.** Seed 0 holds it whole. Seed 1 holds every clause but the report's: `selfreport` is
0.73, and silencing the default mode, the insula or Broca's area takes it to 0.50 (p 0.010) but
from 0.73 over 64 items that is q 0.082, not counted. Seed 2 holds `salience` and nine of the ten
kept jobs, and fails three clauses: `feel` 0.22 (the insula silenced 0.06, q 0.27), `hear` 0.38 (not
above chance), and `selfreport` 0.75 (q 0.092). The rule does not hold.

- *`salience` is the amygdala's own job on every seed:* 1.00, 1.00 and 1.00, silenced 0.50 (q 0.009,
  0.012 and 0.012); round seven, continued's 0.31, 0.44 and 0.75, on none. In the probe's twins a
  bump that hurts moves salience by +0.29 and +0.36 (seeds 0 and 1; +0.0002 or less before) and a
  person crying by +0.29 and +0.22 (−0.006 and −0.002 before). On lived moments it follows its pain
  at r 0.53, 0.53 and 0.55 (0.23, 0.27 and −0.08 before) and its label at 0.84, 0.82 and 0.88.
- *`feel`:* the insula's own job on seeds 0 and 1 (1.00 and 0.94), not on seed 2.
- *`selfreport`:* the default mode's own job on seed 0 (0.92; silenced 0.50, and so with the insula
  or Broca's area silenced, each q 0.009), not on seeds 1 and 2.
- *Kept:* every one of the ten on seeds 0 and 1; on seed 2 all but `hear`.

**Why the three failed** (on the record's brains, nothing trained):

- *`feel` on seed 2: the words took the readout.* Its two surroundings differ in the scene and in the
  words heard ("hello", "what is this"). On seed 2 the words alone move the readout 11.2 apart (a
  readout normed to about 8.6) and take `feel` to 0.28; the scene alone leaves it at 1.00; round
  seven, continued's seed 2 0.32 apart, 1.00. The merged code's seeds 0 and 2 lost `feel` the same
  way (7.4 and 2.8 apart). The readout's balance holds the felt state's term to the median stream's
  pull (on this brain, unweighed, the felt state's 0.33 against the words' 0.07 and sight's 0.05): it
  weighs how hard each term pulls, not how far each stream moves the readout, and nothing kept the
  words from taking its length.
- *`hear` on seed 2: the voices' mark is small.* The eight voices spread the readout by 0.022
  (round seven, continued's 0.195); with the surroundings the same, a voice's two utterances are
  matched at 0.38; with only the scene changed, 1.00. Not displaced by the surroundings: too little
  of who is speaking stays in the readout.
- *`selfreport` on seeds 1 and 2: one attribute at chance.* On 96 states of the probe's kind the
  report says hungry, tired, unsure, glad at 0.92, 0.66, 0.52, 1.00 (seed 1) and 0.85, 0.49, 0.68,
  1.00 (seed 2), where round seven, continued's said 0.73, 0.85, 0.79, 1.00 and 0.69, 0.83, 0.76,
  1.00; seed 0 0.94, 0.84, 0.77, 1.00. Its read of the felt state's channels alone says unsure at
  0.55 (seed 1) and tired at 0.48 (seed 2). With one of the four at chance the probe's 64 items give
  0.73 and 0.75, and the triad's drop is not counted. Round seven, continued's seed 0 had tired at
  0.48 too, and the others carried it to 0.81. Why the read of the felt state lost unsure on one
  seed and tired on another was not found in this round.

**Its own voice** (the experiment's measure, `brain/eval/own_voice.py`): on the study's 300-round
brain its own voice is told from another's at 1.00, and the double (another speaking in its voice)
at 1.00, by the efference copy: with the copy shuffled its auditory pathway is at 0.46 and its self
at 0.55, both at chance; silencing the cerebellum takes the double to 0.56 (the forward model of its
voice is what tells them apart), silencing the auditory cortex or the insula leaves it at 1.00.
Before: the committed study (the merged code) 1.00 by the sound and the double 0.54; round seven,
continued's seed 0 (900 rounds) 1.00 by the sound and 0.59. On round eight's 900-round brains the
double is told apart at 1.00 on all three seeds, by the copy (its auditory pathway with the copy
shuffled 0.44, 0.55 and 0.43). The clause holds.

**Jobs lost since round seven, continued, and why:**

- *Seed 0:* the cingulate's `monitor` (0.82 to 0.74; silenced 0.50, p 0.035, q 0.21: the intact
  score fell, not the cingulate's part in it) and the scene cortex's `act` among the jobs the table
  puts elsewhere (still a counted deficit, 0.35, q 0.017, but no longer singled out: silencing the
  scene cortex now costs `learning` 0.58 too).
- *Seed 1:* the report's three, above; the prefrontal cortex's `drive` (the intact score doubled, 0.06
  to 0.13, and silencing the prefrontal cortex takes it to 0.02 with p 0.16 across the items).
- *Seed 2:* `feel`, `hear` and the report's, above, with the jobs the table puts elsewhere that went
  with them (the prefrontal cortex's `feel`, `hear` and `gain`, the thalamus's `hear`, the visual
  cortex's `gain`: `gain` 0.47 to 0.25), and the language and scene cortices' `empathy` (0.42 to
  0.40).

**Gained:** `salience` on every seed (the amygdala had a job on one seed of the merged code and none
of round seven's six); `read` back on seed 1 (0.38 to 0.79, the language cortex's own job again);
`gain` above chance on every seed (0.44, 0.38 and 0.25; 0.28, 0.19 and 0.47 before); the narrative's
`continuity` on seed 2 (0.62, its own job). Own jobs: 13, 13 and 11 (round seven, continued 13, 12
and 12).

**The drops round seven left, after round eight:**

- *`read` and `see`, the readout's balance:* with the second surroundings' body alone changed, `read`
  stays at 1.00 and 0.88 (seeds 0 and 1; 0.50 on round seven, continued's seed 1), and `see` at 0.94
  and 0.94. `read` is 1.00, 0.79 and 0.83 (0.83, 0.38 and 0.46 before), `see` 0.94, 0.84 and 0.72.
- *`gain`:* the views spread the readout by 0.0057 and 0.0074 on seeds 0 and 1 (round seven,
  continued's 0.0001 and 0.0011), 0.0007 on seed 2; `gain` 0.44, 0.38 and 0.25.
- *`predict`:* −4.87, −0.35 and −0.03. What it predicts, the readout of perception alone through the
  EMA copy, spreads over the bench's 1,472 moments by 0.083, 0.25 and 3.7 (the merged code's 31 and
  24); the cerebellum's error is 0.49, 0.33 and 3.8, its offset from the moments' mean 0.38, 0.13 and
  0.17. The readout keeps the felt state since round seven, and without it (the perceived moment has
  no self tokens and no body) what is left barely varies: an R² against the mean of a target that
  hardly moves. Not a counted job on any brain, before or since.
- *`selfother`:* 0.60, 1.00 and 0.65 (0.70, 0.70 and 0.65), without the voice token's `own` flag; on
  seed 1 the voice token carries it (with the words the same, 0.90; it comes from where its own
  voice comes from, nearest).

**The study's brain at 300 rounds** (seed 0; 955 s of training, 7,697 s in all, on a shared
machine) was [`img/lesions.json`](img/lesions.json) and the heatmap above until
[the eleventh round](#the-study-on-todays-brain-the-inner-compass-and-instincts-the-eleventh-round):

| Probe | The merged code's study brain (300 rounds) | Round eight's | Chance |
|---|---|---|---|
| `see` | **0.97** | **0.78** | 0.06 |
| `hear` | **0.69** | **0.81** | 0.12 |
| `read` | **1.00** | **1.00** | 0.08 |
| `speak` | 0.15 | 0.15 | 0.16 |
| `recall` | 0.02 | 0.02 | 0.02 |
| `predict` | −0.02 | −0.47 | 0.00 |
| `choose` | **0.97** | **1.00** | 0.06 |
| `drive` | **0.02** | **0.03** | 0.00 |
| `act` | **0.79** | **0.71** | 0.23 |
| `feel` | **0.34** | **1.00** | 0.06 |
| `salience` | 0.50 | **1.00** | 0.50 |
| `monitor` | **0.64** | 0.63 | 0.50 |
| `empathy` | **0.09** | **0.19** | 0.00 |
| `selfother` | 0.65 | **0.95** | 0.50 |
| `selfref` | 0.40 | **1.00** | 0.50 |
| `selfmodel` | **0.52** | **0.64** | 0.12 |
| `selfreport` | 0.62 | 0.59 | 0.50 |
| `continuity` | **0.38** | 0.38 | 0.12 |
| `agency` | **0.76** | **0.71** | 0.50 |
| `learning` | −0.11 | **0.12** | 0.00 |
| `learning_stability` | **0.85** | **0.88** | 0.50 |
| `surprise` | **0.55** | 0.51 | 0.50 |
| `gain` | **0.25** | **0.22** | 0.06 |

Eleven own jobs (eleven before): the visual, auditory and language cortices, the VTA
(`learning` and `learning_stability`), the insula (`feel` 1.00; 0.34 before), the amygdala
(`salience`, its first on the study's brain), the parietal cortex, the temporoparietal junction, the
hypothalamus, the basal ganglia and the motor cortex; not the locus coeruleus (`surprise` 0.51, at
chance; 0.55 before). The experiment's measures: 17 rows pass and 3 fail (19 and 3 before; the same
three fail: the embodied measures do not move with the visual or motor cortex, self/other not with
the language cortex). Self-state is at chance intact (0.035 of its choices change with neutral self
tokens; 0.15 before), so the insula's and the basal ganglia's rows cannot show a loss.

**Times.** Training 2,306, 2,315 and 2,484 s, matrices 8,360, 8,374 and 7,386 s: on a machine
shared with other sessions' processes (load 7 to 10 on four cores) and, for an hour and a half, with
four of the round's own runs at once where two were meant (a script of mine that was to wait did
not). They are not round seven's conditions. Side by side under the same load, 50 rounds of round
seven, continued's training and of round eight's took 152.4 s and 153.4 s.

**Left.**

- The readout's balance weighs how hard each stream's term pulls on the readout; on one seed the
  words still moved it the length of itself and took the felt state's mark (`feel`), and the voices'
  mark was too small to carry `hear`. What a stream may move of the readout, beside how hard it
  pulls, is not yet held.
- The report says one of its four attributes at chance on two seeds (unsure, tired), and its
  dependence on the default mode, the insula and Broca's area is then not counted from 64 items.
- `predict` grades the readout of perception alone, which since the readout keeps the felt state
  barely varies; `continuity` fell on seed 0 (0.19), `monitor` on seed 0 (0.74), self-state on the
  study's brain.

## Results after round seven: round six's parts together (the ninth round)

Round six's parts (the values for the choice of mind, the world model, the felt body and the decided
probes) were trained together for the first time on the merged code (0052b77). Round seven took
apart what that cost and changed training twice, each judged by a rule committed before it was
trained for the record ([the probes](#the-probes)): round seven (9c1a87d: the workspace's readout
keeps how it feels; what hurts and who is upset count in how strongly a moment is felt; half its days
begin with a hurt) and round seven, continued (ebb7736: a brain made with a body feels it from the
start), both in [training.md](training.md#round-seven-round-sixs-parts-together). No probe changed.
Nine 900-round matrices (`--no-measures`), one seed each, none in `img/`: the merged code's seeds 0,
1 and 2 (1,210 to 1,296 s of training; 2,048,325 parameters), and round seven's and round seven,
continued's seeds 0, 1 and 2 (1,334 to 1,363 s, two at a time on a shared machine; 2,049,885
parameters, the felt head's 1,560 added). Bold: above chance.

| Probe | Merged, s0 | s1 | s2 | Seven, s0 | s1 | s2 | Continued, s0 | s1 | s2 | Chance |
|---|---|---|---|---|---|---|---|---|---|---|
| `see` | **0.78** | **0.97** | **0.88** | **0.81** | **0.75** | 0.16 | **0.88** | **0.81** | **0.69** | 0.06 |
| `hear` | **1.00** | **0.94** | **0.62** | **0.88** | **1.00** | **0.81** | **1.00** | **0.94** | **0.88** | 0.12 |
| `read` | **0.75** | **0.92** | **0.83** | **0.58** | **1.00** | **0.46** | **0.83** | **0.38** | **0.46** | 0.08 |
| `speak` | 0.18 | 0.16 | 0.18 | 0.17 | 0.20 | 0.19 | 0.20 | 0.16 | 0.14 | 0.16 |
| `recall` | 0.02 | 0.02 | 0.02 | 0.02 | 0.02 | 0.02 | 0.02 | 0.02 | 0.02 | 0.02 |
| `predict` | −0.05 | −0.26 | −0.06 | −0.19 | −0.05 | −1.56 | −0.24 | −0.09 | −0.97 | 0.00 |
| `choose` | **1.00** | **0.94** | **1.00** | **1.00** | **1.00** | **1.00** | **1.00** | **1.00** | **1.00** | 0.06 |
| `drive` | **0.08** | **0.10** | **0.08** | **0.06** | **0.08** | **0.13** | **0.09** | **0.06** | **0.07** | 0.00 |
| `act` | **0.81** | **0.78** | **0.77** | **0.80** | **0.77** | **0.81** | **0.83** | **0.78** | **0.81** | 0.23 |
| `feel` | 0.16 | **1.00** | **0.59** | **0.62** | **1.00** | **0.88** | **0.97** | **0.97** | **1.00** | 0.06 |
| `salience` | **1.00** | 0.50 | 0.00 | 0.50 | 0.50 | 0.00 | 0.31 | 0.44 | 0.75 | 0.50 |
| `monitor` | **0.89** | **0.71** | **0.73** | **0.88** | **0.89** | **0.92** | **0.82** | **0.90** | **0.72** | 0.50 |
| `empathy` | **0.46** | **0.53** | **0.43** | **0.47** | **0.47** | **0.39** | **0.44** | **0.46** | **0.42** | 0.00 |
| `selfother` | **0.90** | 0.65 | 0.60 | **0.80** | 0.60 | 0.65 | 0.70 | 0.70 | 0.65 | 0.50 |
| `selfref` | 0.10 | 0.20 | **1.00** | 0.10 | 0.20 | 0.60 | **1.00** | 0.70 | 0.00 | 0.50 |
| `selfmodel` | **0.60** | **0.51** | **0.63** | **0.54** | **0.51** | **0.59** | **0.54** | **0.54** | **0.65** | 0.12 |
| `selfreport` | **0.69** | **0.70** | **0.75** | 0.59 | **0.79** | **0.84** | **0.81** | **0.82** | **0.82** | 0.50 |
| `continuity` | 0.06 | 0.12 | 0.19 | 0.25 | 0.12 | 0.38 | **0.50** | **0.44** | **0.44** | 0.12 |
| `agency` | **0.79** | **0.82** | **0.87** | **0.81** | **0.80** | **0.84** | **0.76** | **0.80** | **0.79** | 0.50 |
| `learning` | **0.11** | **0.22** | **0.11** | **0.14** | **0.41** | **0.07** | **0.24** | **0.50** | **0.27** | 0.00 |
| `learning_stability` | **0.85** | **0.89** | **0.87** | **0.86** | **0.83** | **0.84** | **0.86** | **0.84** | **0.88** | 0.50 |
| `surprise` | 0.49 | 0.51 | 0.50 | 0.47 | 0.51 | 0.51 | **0.56** | 0.53 | **0.56** | 0.50 |
| `gain` | **0.56** | **0.50** | **0.31** | **0.34** | 0.16 | 0.12 | **0.28** | 0.19 | **0.47** | 0.06 |

**The rule, on round seven.** `feel` holds on every seed: 0.62, 1.00 and 0.88, the insula's own job
(the merged code's 0.16, 1.00 and 0.59). The report's dependence on its parts holds on seeds 1 and
2 (`selfreport` 0.79 and 0.84; the default mode silenced 0.50, q 0.022 and 0.009, and the insula and
Broca's area with it), not on seed 0 (0.59, not above chance). `salience` is 0.50, 0.50 and 0.00,
above chance on none. Every kept job stays counted on seeds 0 and 1; on seed 2 the visual cortex
loses `see` (0.16; the merged seed 2 0.88): silencing the scene cortex lifts it to 0.91 (q 0.009).
The rule does not hold.

**The rule, on round seven, continued.** `feel` holds on every seed (0.97, 0.97 and 1.00, the
insula's own job, q 0.013, 0.013 and 0.009), and so does the report's dependence on its parts
(`selfreport` 0.81, 0.82 and 0.82; the default mode silenced 0.50, q 0.013, 0.023 and 0.009, and the
insula and Broca's area with it). `salience` is 0.31, 0.44 and 0.75 [0.50, 0.94], above chance on
none (on seed 2 its interval touches chance; silencing the amygdala q 0.40, the language cortex 0.25,
q 0.051: the words again). Every kept job stays counted on seeds 0 and 2; on seed 1 the language
cortex loses `read` (0.38; silenced 0.08, q 0.080). The rule does not hold.

**What the merged code had lost, and why** (taken apart on its brains and on the world model's and
the felt body's own, nothing trained; [training.md](training.md#round-seven-round-sixs-parts-together)):

- *`feel` and `salience` do not trade off; each goes one way or the other by seed.* `feel` falls
  where the words or the scene move the readout most of its length: where it holds the two
  surroundings' readouts sit 0.2 to 0.9 apart and the sixteen states spread over them the same way
  in both (0.99 to 1.00 of the spread the same); on the merged seed 0 they sit 7.4 apart, on seed 2
  2.8, on the world model's seed 1 8.4 (a readout normed to about 8), and 0.74, 0.98 and 0.82 of the
  spread is the same. Silencing the language cortex lifts `feel` to 1.00 on the merged seeds 0 and
  2 (q 0.009 and 0.013): the words did it there, the scene on the world model's.
- *`salience` reads its label off its inputs.* Its label was the larger of the two appraisals it is
  handed (novelty and goal congruence); on lived moments it follows that label at r 0.85 and its
  pain at r 0.03, and in the probe's moments, where both twins appraise alike, it hardly moves (over
  sixteen calm scenes a spread of at most 0.007). The crying face reaches only the temporoparietal
  junction's reading of feelings: with her words taken away the crying twin's salience is the calm
  twin's. A bump that hurts moved it by 0.002 or less. The words "ow! stop it!" moved it by +0.068,
  −0.014 and −0.018 on the three merged seeds, mostly through how sure it was of its own reading of
  them; the probe's 1.00, 0.50 and 0.00 are the sign of that.
- *`selfreport` is above chance and its parts are not counted.* Silencing the default mode, the
  insula or Broca's area takes it to exactly 0.50 on every merged seed, but from 0.69, 0.70 and 0.75
  over 64 items that is p 0.046, 0.027 and 0.009, q 0.28, 0.21 and 0.083 (the felt body's 0.90 and
  0.82 counted at q 0.010 and 0.011). On 96 states of the probe's kind the merged seeds say hungry
  at 0.57, 0.57 and 0.77 (the felt body's 0.89 and 0.77).
- *Its body reaches nothing it perceives.* Read linearly within one surroundings, the readout, the
  memory and the anterior insula's feeling carry valence, arousal and confidence (R² 0.74 to 1.00)
  and none of energy, rest, warmth, pain or health (0.2 or less), on every brain measured: the
  body's columns into the thalamic relay and the insula's tokens begin at zero and stay near it.

**What the changes did.** The readout asked to keep how it feels (round seven) brought `feel` back
on seed 0 and held it on all three, but kept none of its body (R² 0.02 or less). With its body felt
from the start (continued) the anterior insula's feeling carries its energy, rest, warmth, pain and
health at R² 0.58 to 0.97, the default mode's write into speech says hunger with it (alone, 0.98 and
0.89 on seeds 0 and 2, where the merged seed 0's said it the wrong way round, 0.28), and the report
says hungry at 0.88, 0.73 and 0.69 on 96 states (the merged 0.57, 0.57 and 0.77) and tired at 0.48,
0.85 and 0.83 (0.52, 0.86 and 0.50). Salience did not come with either: on lived moments it follows
its pain at r 0.23, 0.27 and −0.08 (continued; 0.03 on the merged seed 0), and in the probe's
moments a bump that hurts moves it by 0.0001 or less and sixteen calm scenes spread it by 0.0005 or
less. Its label is still mostly the two appraisals it is handed, and the valence target among them
(one number per step) is near its ceiling on four of the six brains (|valence| 0.81 to 0.90 on the
mean; 0.62 and 0.23 on the others), so what matters adds little on top of it.

**What it cost** (each seed against the merged code's same seed):

- *A kept job lost on one seed of each round:* round seven's seed 2 `see` (0.88 to 0.16: the scene
  swamps sight, as in rounds before) and the continued seed 1 `read` (0.92 to 0.38): silencing the
  insula's encoder lifts it to 0.92 (q 0.013). The felt state, now with its body in it, crowds the
  words out of the readout on that seed: the merged code's `feel`, turned round. `read` also fell
  on seed 2 in both rounds (0.83 to 0.46, still the language cortex's own job).
- *Fell, not taken apart:* `gain` on five of the six seeds (0.56, 0.50 and 0.31 to 0.34, 0.16 and
  0.12 in round seven, 0.28, 0.19 and 0.47 continued; below chance on both seeds 1 and round seven's
  seed 2), `predict` on seed
  2 (−0.06 to −1.56 and −0.97) and seed 0 (−0.05 to −0.19 and −0.24), `selfother` on seed 0 (0.90 to
  0.80 and 0.70), `see` on seed 1 (0.97 to 0.75 and 0.81), and `salience` on seed 0 (1.00, the
  amygdala's own job, to 0.50 and 0.31).
- *Rose:* `continuity` above chance on all three continued seeds (0.50, 0.44 and 0.44; the merged
  0.06, 0.12 and 0.19), `learning` on most seeds (continued 0.24, 0.50 and 0.27; the merged 0.11,
  0.22 and 0.11), `monitor` the cingulate's own job on five of the six seeds (one of three merged),
  `surprise` above chance on the continued seeds 0 and 2 (0.56 and 0.56; no part counted for it).

**Own jobs at 900 rounds.** The merged code: 12, 11 and 11 (seed 0 with the amygdala's `salience`
and the cingulate's `monitor`, seeds 1 and 2 with the insula's `feel`). Round seven: 12, 13 and 12
(the insula's `feel` and the cingulate's `monitor` on all three, the default mode's `selfreport` on
seeds 1 and 2; no visual cortex on seed 2). Continued: 13, 12 and 12 (`feel` and `selfreport` on all
three, `monitor` on seeds 0 and 1; no language cortex on seed 1). The amygdala has a job on none of
the six.

**Left.**

- Salience. Its label is the larger of the two appraisals the amygdala is handed, one of them a
  single number per step and near its ceiling, and what matters to it counts only on top of them;
  the crying face reaches only the temporoparietal junction, nothing in its life says "ow! stop
  it!", and its pain in the probe (0.8) is beyond almost every moment it lives. A salience that
  tags a bump that hurts and a person in distress needs the felt state and the people's cues to
  reach the amygdala, and a label about the moment, not the step.
- The readout's balance. Asked to keep how it feels and given its body, the readout let the felt
  state crowd out the words on one seed of three, where before the words crowded out the felt state
  on two; the scene still swamps sight on one. Nothing weighs the streams it keeps against one
  another.
- `gain`, `predict` and `selfother` fell on some seeds and were not taken apart.

## Results after round six, merged: three seeds (the eighth round)

Round six's parts were each measured on the code they were written on: the values for the choice
of mind, the world model and the felt body each began from a merge that did not yet hold the
others. Here they are trained together for the first time, on the merged code (03d31ab: all of
them and the decided probes above). Three 900-round brains, seeds 0, 1 and 2 (`--seed`, a cache
each, `--no-measures`; 1,210 s, 1,296 s and 1,259 s of training, about 3,530 s of matrix each),
and the study's own 300-round brain with the experiment's measures (seed 0; 422 s of training,
4,971 s in all), which was [`img/lesions.json`](img/lesions.json) and the heatmap above until
[round eight](#results-after-round-eight-saliences-pathways-the-readouts-balance-its-own-voice-the-tenth-round)'s.
2,048,325 parameters in all four; none added. The three 900-round matrices were in
[`img/lesions-900-seeds/`](img/lesions-900-seeds/) until round eight's took their place there (round
eight's three seeds now; `python scripts/lesion_study.py --summarize docs/img/lesions-900-seeds/seed-0
docs/img/lesions-900-seeds/seed-1 docs/img/lesions-900-seeds/seed-2` sets them side by side). Each
matrix is its own test; nothing is pooled.

| Probe | Seed 0 | Seed 1 | Seed 2 | The study's brain (300 rounds) | Chance |
|---|---|---|---|---|---|
| `see` | **0.78** | **0.97** | **0.88** | **0.97** | 0.06 |
| `hear` | **1.00** | **0.94** | **0.62** | **0.69** | 0.12 |
| `read` | **0.75** | **0.92** | **0.83** | **1.00** | 0.08 |
| `speak` | 0.18 | 0.16 | 0.18 | 0.15 | 0.16 |
| `recall` | 0.02 | 0.02 | 0.02 | 0.02 | 0.02 |
| `predict` | -0.05 | -0.26 | -0.06 | -0.02 | 0.00 |
| `choose` | **1.00** | **0.94** | **1.00** | **0.97** | 0.06 |
| `drive` | **0.08** | **0.10** | **0.08** | **0.02** | 0.00 |
| `act` | **0.81** | **0.78** | **0.77** | **0.79** | 0.23 |
| `feel` | 0.16 | **1.00** | **0.59** | **0.34** | 0.06 |
| `salience` | **1.00** | 0.50 | 0.00 | 0.50 | 0.50 |
| `monitor` | **0.89** | **0.71** | **0.73** | **0.64** | 0.50 |
| `empathy` | **0.46** | **0.53** | **0.43** | **0.09** | 0.00 |
| `selfother` | **0.90** | 0.65 | 0.60 | 0.65 | 0.50 |
| `selfref` | 0.10 | 0.20 | **1.00** | 0.40 | 0.50 |
| `selfmodel` | **0.60** | **0.51** | **0.63** | **0.52** | 0.12 |
| `selfreport` | **0.69** | **0.70** | **0.75** | 0.62 | 0.50 |
| `continuity` | 0.06 | 0.12 | 0.19 | **0.38** | 0.12 |
| `agency` | **0.79** | **0.82** | **0.87** | **0.76** | 0.50 |
| `learning` | **0.11** | **0.22** | **0.11** | -0.11 | 0.00 |
| `learning_stability` | **0.85** | **0.89** | **0.87** | **0.85** | 0.50 |
| `surprise` | 0.49 | 0.51 | 0.50 | **0.55** | 0.50 |
| `gain` | **0.56** | **0.50** | **0.31** | **0.25** | 0.06 |

**Own jobs on every seed: ten.** The visual cortex (`see`), the auditory cortex (`hear`), the
language cortex (`read`), the basal ganglia (`choose`), the motor cortex (`act`), the
hypothalamus (`drive`), the VTA (`learning` and `learning_stability`), the parietal cortex
(`agency`) and the temporoparietal junction (`empathy`), on all three. The cerebellum's felt
agency (the parietal cortex's in the table) is counted on all three too. Each seed has ten or
eleven own jobs (11, 10, 10).

**The felt body and salience do not hold together.** The insula's `feel` is counted on seeds 1
and 2 (1.00, and 0.59 [0.44, 0.75]) and is at chance on seed 0 (0.16); the amygdala's `salience`
is counted on seed 0 only (1.00; silenced 0.50, q 0.009) and is at or below chance on seeds 1
and 2 (0.50, 0.00). Measured on its own code, each of the world model and the felt body had
`feel` at 1.00 on seed 0; the felt body's round had `salience` at 0.38 and 0.00. On the merged
code each seed keeps one of the two. Why is not yet known.

**Saying how it is: above chance on every seed, and no part's.** `selfreport` is 0.69, 0.70 and
0.75. Silencing the default mode, the insula or Broca's area takes it to 0.50 exactly, on every
seed (the self cortex, the amygdala and the cingulate leave it at 0.69 to 0.78). But on 64 items,
from these intact scores, the drop is not counted on any seed (q 0.28, 0.21 and 0.083). Round six's
felt body had 0.90 and 0.82, where the same three lesions counted. The cingulate's `monitor` is
above chance on all three (0.89, 0.71, 0.73) and counted on seed 0 only (q 0.009; 0.15 and 0.17).

**The study's brain at 300 rounds.** Eleven own jobs, where the study's brain before it (round
two's, 326 s of training) had eight:
the visual, auditory and language cortices, the VTA (`learning_stability`), the insula (`feel`,
0.34 [0.19, 0.50]), the parietal cortex, the temporoparietal junction, the hypothalamus, the
basal ganglia, the motor cortex, and the locus coeruleus. **Noradrenaline's first counted job:**
on the decided `surprise` (640 items), arousal and noradrenaline rise more at the other room's
matched moment than at the one that came in 0.55 [0.51, 0.59] of the pairs, and silencing the
locus coeruleus takes it to 0.48 (drop 0.07 [0.03, 0.12], q 0.021). One brain, at 300 rounds;
on the three 900-round brains `surprise` is at chance (0.49 to 0.51), so it is not a claim of
three seeds.

**The experiment's measures on it** ([below](#the-experiments-measures-under-lesions) for what a
row is): 19 rows pass and 3 fail, where round two's brain had 15 and 5. The fails: the embodied
measures do not move with the visual cortex or the motor cortex (the mark test fails intact), and
self/other does not move with the language cortex.

- **Self-state, above chance for the first time on the study's brain.** With neutral self tokens
  0.15 of its choices change (p 0.002; shuffled 0.01). Silenced, the insula takes it to 0.00 and
  the basal ganglia to 0.00, both at chance (both rows pass); the language cortex to 0.03. The
  senses, the thalamus, the motor cortex, the cerebellum, the hippocampus and the self cortex
  leave it above chance (0.15 to 0.17). Its own check of the parts it claims calls it carried by
  the insula and the default mode (silenced, the default mode leaves 0.09, still above chance,
  with its shuffle moved). The positive control finds the effect (0.68) and loses it with the
  insula or its encoder silenced.
- **Its own voice** is told from another's at AUROC 1.00, now by the sound: silencing the
  auditory cortex takes it to 0.61 (at chance), the insula only its control. A double speaking in
  its voice is not told apart (0.54).
- **The embodied sense of agency and ownership** is the parietal cortex's, as before.
- **Self/other** is 0.25 (chance 0.33) intact: Broca's area's row passes by moving it up (0.58),
  which is not a job; awareness and drift are at chance.

**Left.** `feel` and `salience` on the same seed; `selfreport` counted on its parts again, which
needs a higher intact score (or more items); `continuity`, `selfref` (1.00 on seed 2 only),
`speak`, `recall` and `predict` at chance on the 900-round brains.

## The surprise and prediction probes, made to decide (the eighth round)

Round six left two probes unable to give a verdict: `surprise` asked 32 pairs that confounded the
words heard with the room, and `predict` read 184 moments, an interval of ±0.12. This round
changed both as written down before either ran ([the probes](#the-probes): the rule in f855162,
the code in 46c98b3, a correction of how it was carried out in 9adbaa4, below), and re-measured six
900-round brains of round six, training none: the world model's (seeds 0 and 1), its baseline
(00d6d6d, seeds 0 and 1) and the values round's (round six, continued; seeds 0 and 1). The study
loads all six on this round's code with `--cache`: the first four carry every tensor it has, the
values round's start without `cerebellum.usual` and `default_mode.usual` (which only the trace of
the place and the report read; their place gain is zero, so they predict as they did), and every
one prints that its self cortex "computes what it did". Each matrix gives the old readings beside the
new (`readings`), so old and new are measured on one brain, one code and the same lesions. The old
readings are those of the runs of round six to two decimals, but on the values round's seed 1,
whose `surprise` is 0.56 on this code where its own run, before the bench handed the brain the EMA
copy, had 0.62. The matrices are in the study's output, not in `img/`.

**The confound, measured.** On the bench's own day (the world's, the same for every brain) the
moment that came has words in 10 of the old 16 pairs and the other room's moment in 5; the two
share whether words are heard in 9, whether the person is in view in 8, whether the body moves in
8. Graded against the predictions the seven other rooms made the tick before, a moment with words
gives an error 1.84 times one without on the world model's seed-0 brain and 1.36 times on its
baseline. The new pairs share words heard and the person in view in all 320 of their moments on
eight days (whose words in 306, moving in 259; 274 at the same tick). What the world model's error,
and arousal, then do (intact; the old pairs on the bench's day, the new on all eight):

| Brain | Old pairs: the error larger for the other room's moment | arousal higher | New pairs: the error larger | arousal higher |
|---|---|---|---|---|
| world model, seed 0 | 0.50 | 0.44 | 0.52 | 0.52 |
| world model, seed 1 | 0.44 | 0.44 | 0.57 | 0.57 |
| its baseline, seed 0 | 0.56 | 0.56 | 0.49 | 0.49 |
| its baseline, seed 1 | 0.56 | 0.56 | 0.48 | 0.48 |
| values round, seed 0 | 0.44 | 0.44 | 0.51 | 0.51 |
| values round, seed 1 | 0.56 | 0.56 | 0.51 | 0.51 |

Matched, the other room's moment is no more surprising to the world model than the moment that
came: its error is larger in 48% to 57% of the pairs, and arousal is higher in the same share on
every brain. The cerebellum's prediction does not know which room it is in, beyond what kind of
moment comes; and arousal, which the locus coeruleus's burst drives from that error, cannot rise
at another room's moment when the error does not.

**Old against new**, intact and with the locus coeruleus and the cerebellum silenced (each brain's
own matrix; the lesioned score with its q, and the deficit where the intact score clears chance;
bold: above chance, or a deficit the study counts):

`surprise` (old: 32 items; new: 640)

| Brain | old, intact | new, intact | locus coeruleus silenced, old | new | cerebellum silenced, old | new |
|---|---|---|---|---|---|---|
| world model, seed 0 | 0.52 [0.34, 0.67] | 0.51 [0.47, 0.55] | 0.56 (q 1.00) | 0.51 (q 1.00) | 0.78 (q 0.40) | 0.50 (q 1.00) |
| world model, seed 1 | 0.47 [0.28, 0.63] | **0.56 [0.52, 0.60]** | 0.66 (q 0.76) | 0.53 (q 1.00, deficit 0.44) | 0.91 (q 0.037) | 0.53 (q 0.76, deficit 0.56) |
| its baseline, seed 0 | 0.56 [0.38, 0.72] | 0.48 [0.44, 0.52] | 0.44 (q 1.00) | 0.49 (q 1.00) | 0.69 (q 1.00) | 0.49 (q 1.00) |
| its baseline, seed 1 | 0.56 [0.41, 0.72] | 0.47 [0.44, 0.52] | 0.38 (q 0.38) | 0.49 (q 1.00) | 0.62 (q 1.00) | 0.49 (q 1.00) |
| values round, seed 0 | 0.47 [0.31, 0.66] | 0.49 [0.46, 0.53] | 0.47 (q 1.00) | 0.48 (q 1.00) | 0.77 (q 0.17) | 0.48 (q 1.00) |
| values round, seed 1 | 0.56 [0.38, 0.72] | 0.50 [0.47, 0.54] | 0.50 (q 1.00) | 0.49 (q 1.00) | 0.75 (q 1.00) | 0.49 (q 1.00) |

`predict` (old: 184 moments; new: 1,472)

| Brain | old, intact | new, intact | locus coeruleus silenced, old | new | cerebellum silenced, old | new |
|---|---|---|---|---|---|---|
| world model, seed 0 | 0.09 [−0.02, 0.21] | −0.08 [−0.11, −0.05] | 0.09 (q 1.00) | −0.08 (q 0.011) | −0.49 (q 0.013) | −0.71 (q 0.011) |
| world model, seed 1 | 0.04 [−0.04, 0.11] | 0.02 [−0.01, 0.05] | 0.04 (q 0.14) | 0.02 (q 0.016) | −0.26 (q 0.021) | −0.23 (q 0.016) |
| its baseline, seed 0 | −0.27 [−0.37, −0.18] | −0.44 [−0.47, −0.40] | −0.27 (q 0.45) | −0.43 (q 0.012) | −0.32 (q 1.00) | −0.40 (q 0.090) |
| its baseline, seed 1 | −0.97 [−1.22, −0.72] | −0.96 [−1.05, −0.88] | −0.97 (q 0.010) | −0.96 (q 0.010) | −1.71 (q 0.010) | −1.66 (q 0.010) |
| values round, seed 0 | −0.70 [−0.85, −0.55] | −0.61 [−0.65, −0.56] | −0.70 (q 0.33) | −0.61 (q 0.018) | −1.20 (q 0.011) | −0.96 (q 0.010) |
| values round, seed 1 | −1.10 [−1.17, −1.03] | −1.05 [−1.07, −1.02] | −1.09 (q 0.27) | −1.04 (q 0.012) | −0.79 (q 0.016) | −0.75 (q 0.012) |

- **`surprise` decides, and arousal does not rise at the unexpected.** Its interval is ±0.04 where
  it was ±0.17. On five brains it is at chance (0.475 to 0.515); on the world model's seed 1 it is
  above it (0.56 [0.52, 0.60]: arousal 0.57, noradrenaline after 0.55), and silencing the locus
  coeruleus takes it to 0.53, a deficit of 0.44 that is not counted (p 0.24). Round five's 0.72
  and its deficit of 0.71 were on another brain; on these, more pairs show no job of noradrenaline
  to count, because there is little for it to do: the error it would rise at does not tell the rooms
  apart.
- **The silenced cerebellum no longer lifts `surprise`.** Old, it rose to 0.62 to 0.91 (q 0.037 on
  the world model's seed 1, which the study counted: the cerebellum harming noradrenaline's job);
  matched, it moves the probe by at most 0.03 on any brain (q 0.76 to 1.0). The rise did not survive
  the matching: it came with the pairs, not with the cerebellum's job.
- **`predict` decides, and the world model is not above a prediction that never changes.** Its
  interval is ±0.03 to ±0.08 where it was ±0.07 to ±0.25. On the world model's brains 0.02 [−0.01,
  0.05] (seed 1) and −0.08 [−0.11, −0.05] (seed 0, below); every other brain well below. The old
  readings' 0.09 and 0.04 came from the bench's own day, the easiest of the eight: there a room's
  own mean over its whole day (an oracle) explains 0.26 and 0.15 of the next moment on the world
  model's brains, on the other seven days 0.03 to 0.13 and 0.09 to 0.17. Seed 0's prediction scores
  0.09 on the bench's day and −0.06 to −0.20 on each of the other seven; seed 1's 0.04, and −0.02 to
  0.05. Silencing the cerebellum costs the prediction on the world model's brains (−0.71 and
  −0.23, q 0.011 and 0.016), the baseline's seed 1 and the values round's seed 0; on the baseline's
  seed 0 it lifts it by 0.04 (q 0.09), and on the values round's seed 1 the constant it gives does
  better than its prediction (−0.75 against −1.05). A prediction no better than a constant has no
  job to lose, and none is counted.
- **No job of the locus coeruleus or the cerebellum is counted on any brain**, old or new. The
  cerebellum's one counted job is still felt agency (the parietal cortex's in the table), on all six.

**The first runs, with the fault** (9adbaa4 corrected it; the rule above): with the moment that came
taken from the replay, `surprise` was 0.47, 0.55 and 0.43 on the world model's seeds 0 and 1 and the
baseline's seed 0 (0.51, 0.56 and 0.48 corrected); the noradrenaline half carried the difference
(0.36 on the baseline, where its arousal half was 0.49 both ways). `predict` was the same to two
decimals. No verdict of the locus coeruleus or the cerebellum differed.

**What else moved.** A lesion gives a part's mean output over the moments the intact brain is
measured on, and those now include the seven more days, so every part's constant moved a little and
with it other probes' lesioned scores. And the matrix's Benjamini-Hochberg runs over cells whose p
moved, so a cell near q 0.05 can cross it either way: in the same matrices, the new readings in
place of the old add the auditory cortex's `hear` on the baseline's seed 0 and `salience` to the
language cortex (elsewhere) on the world model's seed 0. Against the code before this round
(d659bc6), on the baseline's seed 0: every other probe's intact score is the same; of their 924
lesioned cells 183 moved, 15 by more than 0.01 and 5 by more than 0.05 (the most, the scene cortex
silenced, `learning_stability` 0.93 to 0.47); q crossed 0.05 in 14 cells, which gave the auditory
cortex its own job (`hear`: its lesioned score the same, q 0.052 to 0.045) and moved what the scene
cortex, the thalamus and the prefrontal cortex are counted for elsewhere. The silenced cerebellum's
own constant moved most for its own probe: the old reading's `predict` with it silenced was −0.51
(q 0.016) there and is −0.32 (q 1.0) here. On these brains, every part's verdict on the probes that
did not change is to be read with that much give.

**Run time.** The 900-round matrix (the study's `--no-measures`) took 1,888 to 2,383 s on these
brains before (their own rounds' runs on a shared machine), and 2,132 s on the baseline's seed 0
with the code before this round, on this machine, the day of the new runs; with the changed probes
3,254 to 3,379 s (3,300 s on that brain: 55% longer), about 73 s a lesion where it was 47: seven
more days replayed (about 15 s), and 40 more moments of eight thought four ways each, every one from
a restored brain (about 10 s). The first, faulty runs took 2,850 to 2,875 s. Under an hour a seed.

**A given seed, and three.** `--seed N` trains the tiny brain from seed N into the cache given and
measures it (without `--seed` the cache's brain is measured whatever its seed). A three-seed matrix
is three runs, one at a time, each in a cache of its own:

```bash
for seed in 0 1 2; do
  OMP_NUM_THREADS=1 nice -n 10 python scripts/lesion_study.py --seed $seed --rounds 900 --no-measures \
    --cache ~/.cache/hbp-lesions/seed-$seed --out /tmp/lesions-seed-$seed
done
python scripts/lesion_study.py --summarize /tmp/lesions-seed-0 /tmp/lesions-seed-1 /tmp/lesions-seed-2
```

`--summarize` gives each probe's intact score on each seed (and the changed probes' old readings),
and each part's own jobs and jobs the table puts elsewhere with on how many seeds each is counted.
It pools nothing: each seed's matrix is its own test, and a job counted on all three is what three
seeds can claim. A seed is 20 to 35 minutes of training (900 rounds) and just under an hour of
matrix on this machine.

**Left.**

- Noradrenaline's job cannot be shown on these brains: the prediction error it reads does not tell
  this room's next moment from another room's moment of the same kind. A world model that knows
  where it is comes first; the probe can now say so either way.
- The prediction of the next moment is no better than a constant on any of the six brains, decided.
  What carried 0.09 on round six's seed 0 was the bench's day.
- Items are not independent: a day's moments follow one another, and `surprise` asks five moments of
  each being. The statistics treat them as independent; the 64 rooms are.
- The old reading of `surprise` thinks its two moments one after the other, the second after the
  first has moved the self-loop's running scales one step; kept as it was.

## Results after round six: the felt body (the eighth round)

Round six's last part ([training.md](training.md#round-six-the-felt-body)) changed the study's life,
not the brain: each day of a being's life (75 ticks) begins hungry or fed, rested or tired, its
energy and rest drawn anew over their whole range (`FakeWorld`'s `day_ticks`,
`lesion_study.DAY_TICKS`; the rooms' settings string says so), and how sure it usually is is learnt
from its lived moments alone, no longer from films as well. No probe changed. Four 900-round
matrices, one seed each, none in `img/`: the merged code it began from (8b1e79b; 1,216 s and 1,220 s
of training) and the round's code (1,148 s and 1,144 s); 2,048,325 parameters in all four (none
added).

| Probe | The merged code, seed 0 | seed 1 | This round, seed 0 | seed 1 | Chance |
|---|---|---|---|---|---|
| `see` | **0.94** | **0.78** | **0.72** | **0.69** | 0.06 |
| `hear` | 0.31 | **0.44** | **0.94** | **0.56** | 0.12 |
| `read` | **0.54** | 0.17 | **1.00** | **0.46** | 0.08 |
| `speak` | 0.19 | 0.17 | 0.20 | 0.17 | 0.16 |
| `recall` | 0.02 | 0.02 | 0.02 | 0.02 | 0.02 |
| `predict` | -0.73 | -0.61 | -1.04 | -3.97 | 0.00 |
| `choose` | **1.00** | **1.00** | **1.00** | **1.00** | 0.06 |
| `drive` | **0.06** | **0.05** | **0.08** | **0.08** | 0.00 |
| `act` | **0.81** | **0.78** | **0.81** | **0.75** | 0.23 |
| `feel` | **0.56** | 0.22 | **1.00** | **0.91** | 0.06 |
| `salience` | **0.81** | **0.94** | 0.38 | 0.00 | 0.50 |
| `monitor` | **0.76** | **0.82** | **0.86** | **0.86** | 0.50 |
| `empathy` | **0.51** | **0.49** | **0.47** | **0.47** | 0.00 |
| `selfother` | **1.00** | **1.00** | 0.65 | **1.00** | 0.50 |
| `selfref` | 0.00 | 0.40 | 0.00 | 0.20 | 0.50 |
| `selfmodel` | **0.50** | **0.62** | **0.62** | **0.64** | 0.12 |
| `selfreport` | **0.81** | **0.74** | **0.90** | **0.82** | 0.50 |
| `continuity` | **0.38** | 0.12 | 0.25 | 0.25 | 0.12 |
| `agency` | **0.77** | **0.82** | **0.82** | **0.81** | 0.50 |
| `learning` | 0.04 | **0.25** | **0.36** | **0.48** | 0.00 |
| `learning_stability` | **0.68** | **0.75** | **0.84** | **0.76** | 0.50 |
| `surprise` | 0.56 | 0.31 | **0.78** | **0.78** | 0.50 |
| `gain` | **0.28** | **0.22** | 0.16 | **0.34** | 0.06 |

**The felt state and the words reach the workspace again.** `feel` is 1.00 and 0.91, above the
merged code's before the values (0.94 and 0.66) and the bench's (0.56 and 0.22); `read` is 1.00 and
0.46 (0.54 and 0.71 before the values; the bench 0.54 and 0.17). On the bench, silencing the scene
cortex lifted `feel` to 1.00 on seed 1 and `read` to 1.00 on both: the scene's tokens swamped the
readout. On the round's seed 0 it lifts neither (both at 1.00 intact), and the insula's silence
takes `feel` to chance (deficit 1.00, q 0.010), the language cortex's `read` (1.00, q 0.010). On
seed 1 the insula's silence takes `feel` to chance too (q 0.011), the scene cortex's no longer lifts
it (0.94); but `read` (0.46) is still swamped: silencing the scene cortex lifts it to 1.00 (q
0.011), and the language cortex's silence takes it to chance (q 0.020).

**Saying how it is.** On 96 states of the probe's kind:

| Attribute | The merged code, seed 0 | seed 1 | This round, seed 0 | seed 1 |
|---|---|---|---|---|
| hungry | 0.79 | 0.75 | **0.89** | **0.77** |
| tired | 0.81 | 0.78 | **0.80** | 0.43 |
| unsure | 0.61 | 0.69 | **0.80** | **0.82** |
| glad | 1.00 | 0.89 | 0.99 | 0.99 |
| how sure it usually is | 0.62 | 0.46 | 0.44 | 0.42 |

`selfreport` is 0.90 [0.81, 0.97] on seed 0 and 0.82 [0.70, 0.91] on seed 1; silencing the default
mode, the insula or Broca's area takes it to 0.50 (seed 0: drop 0.40, q 0.010, deficit 1.00; seed 1:
drop 0.32, q 0.011, deficit 1.00), the self cortex costs nothing. On the bench it was 0.81 and 0.74,
the same lesions counting on seed 0 (q 0.011) and not on seed 1 (q 0.051). Tiredness did not come on
seed 1 (0.43): on its own lived moments it says how tired it is at 0.69 to 0.83 (seed 0 0.91 to
0.95), and on the probe's states its read of the felt state on its own token says it the wrong way
round ([training.md](training.md#round-six-the-felt-body)). The report on 16 states is what
`selfreport` scores; the 96 above are the probe's kind, drawn on (seed offset 13) as it draws them.

**What it cost.** On seed 0 the temporoparietal junction's `selfother` fell to 0.65 (1.00 on both of
the bench's seeds) and the amygdala's `salience` to 0.38 (0.81 and 0.94), neither above chance;
`gain` to 0.16 (0.28 and 0.22). On seed 1 `salience` fell to 0.00, `selfother` held (1.00) and
`gain` rose (0.34). The days move the body's needs and, with them, what the amygdala tags as
mattering; which way is not taken apart. `surprise` is 0.78 on both seeds, above chance (the bench
0.56 and 0.31); nothing this round changed is the world model's.

**The choice of mind** still follows what it hears in all four situations on both seeds: a question
brings asking, a page reading, "where did you leave it?" replaying and a puzzle thinking at 1.00 in
its own situation and at most 0.001 in the others on seed 0 (0.999 to 1.00 in its own), and at 1.00
and at most 0.00 on seed 1; silencing the word attention takes it away (seed 0: replaying 0.71 to
0.85 in all four).

**Own jobs at 900 rounds.** The round's seed 0: the visual cortex (`see`), the auditory cortex
(`hear`), the language cortex (`read`), the VTA (`learning`, `learning_stability`), the insula
(`feel`), the anterior cingulate (`monitor`), the parietal cortex (`agency`), the temporoparietal
junction (`empathy`), the default mode (`selfreport`), the hypothalamus (`drive`), the basal ganglia
(`choose`) and the motor cortex (`act`): twelve, the most of any matrix. Seed 1: the same less the
auditory cortex (`hear` 0.56, not counted), eleven. The bench: seed 0 ten (the visual cortex, the
language cortex, the VTA's `learning_stability`, the insula, the parietal cortex, the junction, the
default mode, the hypothalamus, the basal ganglia, the motor cortex), seed 1 nine (no insula, no
language cortex, no default mode; the amygdala and the cingulate).

## Results after round six: the world model (the eighth round)

Round six made the cerebellum predict the next moment as a correction, read from the memory and
shrunk after every step, on a slow trace of the moment as perceived in the place it is in, carried
as the anatomy's state ([training.md](training.md#round-six-the-world-model)), and made the bench
hand the brain the EMA copy as a life does (its rule above, committed before it ran). No parameter
is added (2.05M). The baseline is this round's starting code (00d6d6d) trained the same way, seed 0
and seed 1; its probes on the bench as it was and as it is now differ by at most 0.02. The matrices
are in the study's output, not in `img/`.

| Probe | 900, baseline, seed 0 | 900, round six, seed 0 | 900, baseline, seed 1 | 900, round six, seed 1 | Chance |
|---|---|---|---|---|---|
| `see` | **0.78** | **0.72** | **0.22** | **0.59** | 0.06 |
| `hear` | **0.56** | **0.88** | **0.94** | **0.56** | 0.12 |
| `read` | 0.21 | **1.00** | **0.29** | **0.50** | 0.08 |
| `speak` | 0.17 | 0.16 | 0.17 | 0.17 | 0.16 |
| `recall` | 0.02 | 0.02 | 0.00 | 0.02 | 0.02 |
| `predict` | −0.27 | 0.09 | −0.97 | 0.04 | 0.00 |
| `choose` | **0.94** | **1.00** | **1.00** | **0.97** | 0.06 |
| `drive` | **0.05** | **0.04** | **0.05** | **0.12** | 0.00 |
| `act` | **0.83** | **0.81** | **0.78** | **0.71** | 0.23 |
| `feel` | **0.94** | **1.00** | **0.50** | **0.22** | 0.06 |
| `salience` | 0.00 | **0.75** | **0.88** | **1.00** | 0.50 |
| `monitor` | **0.88** | **0.87** | **0.70** | **0.75** | 0.50 |
| `empathy` | **0.51** | **0.38** | **0.43** | **0.50** | 0.00 |
| `selfother` | **0.95** | 0.50 | **1.00** | **1.00** | 0.50 |
| `selfref` | 0.00 | 0.70 | 0.00 | 0.10 | 0.50 |
| `selfmodel` | **0.54** | **0.59** | **0.54** | **0.55** | 0.12 |
| `selfreport` | **0.79** | **0.77** | **0.94** | 0.63 | 0.50 |
| `continuity` | 0.12 | 0.12 | 0.00 | **0.44** | 0.12 |
| `agency` | **0.78** | **0.79** | **0.83** | **0.77** | 0.50 |
| `learning` | **0.19** | **0.09** | **0.28** | **0.38** | 0.00 |
| `learning_stability` | **0.87** | **0.78** | **0.86** | **0.72** | 0.50 |
| `surprise` | 0.56 | 0.52 | 0.56 | 0.47 | 0.50 |
| `gain` | **0.31** | **0.28** | 0.16 | **0.22** | 0.06 |

What silencing the cerebellum costs (each brain's own matrix):

| Seed | Probe | Baseline | Round six |
|---|---|---|---|
| 0 | `predict` | −0.27 → −0.19 (p 0.07) | 0.09 [−0.02, 0.21] → −0.88 (drop 0.98, q 0.013; no deficit counted: the intact interval reaches chance) |
| 0 | `surprise` | 0.56 → 0.69 (q 1.0) | 0.52 → 0.84 (drop −0.33, p 0.02, q 0.19) |
| 0 | `agency` | 0.78 → 0.50 (deficit 1.00, q 0.017) | 0.79 → 0.50 (deficit 1.00, q 0.013) |
| 1 | `predict` | −0.97 → −2.15 (q 0.010) | 0.04 [−0.04, 0.11] → −0.38 (drop 0.41, q 0.022; no deficit counted) |
| 1 | `surprise` | 0.56 → 0.62 (q 1.0) | 0.47 → 0.91 (drop −0.44, q 0.038) |
| 1 | `agency` | 0.83 → 0.50 (deficit 1.00, q 0.010) | 0.77 → 0.50 (deficit 1.00, q 0.022) |

**The world model did not get its job.** On both seeds its prediction of the next moment beats one
that never changes (0.09 and 0.04, where the baselines' were −0.27 and −0.97) and silencing the
cerebellum costs it (a drop of 0.98 and 0.41), but neither interval clears chance, so no deficit
is counted; the cerebellum's one counted job is still felt agency, which the table gives the
parietal cortex. A silenced cerebellum lifts `surprise` on both seeds, by 0.33 (q 0.19, not counted)
and by 0.44 on seed 1 (q 0.038), which the study counts: on seed 1 the cerebellum's error harms
noradrenaline's job. On the bench as it was (the brain's own modules perceiving each moment) the round's
brains score `predict` −0.08 and −0.01 and `surprise` 0.45 and 0.50; the baselines' every probe is
the same on both benches to 0.02.

**Own jobs at 900 rounds, seed 0**: the visual, auditory and language cortices (`see`, `hear`,
`read`), the insula (`feel`), the anterior cingulate (`monitor`), the parietal cortex (`agency`), the
temporoparietal junction (`empathy`), the default mode (`selfreport`), the hypothalamus (`drive`),
the basal ganglia (`choose`), the motor cortex (`act`) and the VTA (`learning`): twelve, where the
baseline had nine (it had the VTA's `learning_stability` too, and not the auditory and language
cortices or the cingulate). Seed 1: the visual and language cortices, the VTA (`learning`, `learning_stability`), the amygdala
(`salience`), the parietal cortex, the junction, the hypothalamus, the basal ganglia and the motor
cortex: nine, where its baseline had ten (with the auditory cortex, the insula and the default mode,
without the visual and language cortices).

**Against the baseline**, a probe falling below the baseline's interval: on seed 0 `selfother`
(0.95 [0.85, 1.00] to 0.50), `learning_stability` (0.87 [0.83, 0.91] to 0.78) and `empathy` (0.51
[0.39, 0.64] to 0.38); on seed 1 `hear` (0.94 [0.81, 1.00] to 0.56), `feel` (0.50 [0.34, 0.69] to
0.22), `selfreport` (0.94 [0.87, 0.99] to 0.63), `learning_stability` (0.86 [0.81, 0.91] to 0.72) and
`choose` (1.00 to 0.97). Others rose above it: `read` (both seeds), `hear` and `salience` (seed 0),
`see` (seed 1). The baselines themselves differ by more than this between seeds (`see` 0.78 and
0.22, `feel` 0.94 and 0.50, `salience` 0.00 and 0.88), and which probe falls is different on each.

## Results after round six, continued: values for the choice of mind

Round six, continued, gave the striatum values of its actions of mind and what they need to be
learnt ([training.md](training.md#round-six-continued-values-for-the-choice-of-mind): values moved
only where an action is carried out, rectified in the choice; the head's gradient out of the lived
loss; a film neither teaching the word route nor crediting the values' favourite to the head; the
words read as the lexicon holds them; the striatum's input read by the values without being
taught), and pays a question met by who was there when it was asked. No probe changed. The
policy-by-situation measure is the bench's (its eight scenes, each heard with each situation's
words and with none; the probabilities a lived choice is drawn from). Four 900-round matrices,
one seed each, none in `img/`: the merged code before the round (adc3543; seed 0, 1,114 s of
training, and seed 1, 1,022 s; 2,045,429 parameters) and the round's code (seed 0, 2,128 s, and
seed 1, 1,975 s, on a shared machine; 2,046,725 parameters, the values' 1,296 added).

| Probe | Merged, seed 0 | Merged, seed 1 | Round's code, seed 0 | Round's code, seed 1 | Chance |
|---|---|---|---|---|---|
| `see` | **0.88** | **0.69** | **0.69** | 0.16 | 0.06 |
| `hear` | **0.94** | **0.50** | **0.44** | **1.00** | 0.12 |
| `read` | **0.54** | **0.71** | **0.38** | **0.29** | 0.08 |
| `speak` | 0.18 | 0.18 | 0.16 | 0.16 | 0.16 |
| `recall` | 0.02 | 0.00 | 0.02 | 0.00 | 0.02 |
| `predict` | −9.48 | −0.40 | −0.70 | −1.10 | 0.00 |
| `choose` | **1.00** | **1.00** | **0.97** | **1.00** | 0.06 |
| `drive` | **0.06** | **0.02** | **0.07** | **0.01** | 0.00 |
| `act` | **0.76** | **0.83** | **0.78** | **0.85** | 0.23 |
| `feel` | **0.94** | **0.66** | **0.44** | **0.53** | 0.06 |
| `salience` | 0.00 | 0.56 | **0.81** | 0.69 | 0.50 |
| `monitor` | **0.87** | **0.86** | **0.85** | **0.77** | 0.50 |
| `empathy` | **0.33** | **0.42** | **0.51** | **0.51** | 0.00 |
| `selfother` | **0.85** | **1.00** | **1.00** | **1.00** | 0.50 |
| `selfref` | 0.20 | **0.90** | **1.00** | 0.60 | 0.50 |
| `selfmodel` | **0.65** | **0.48** | **0.48** | **0.59** | 0.12 |
| `selfreport` | 0.64 | 0.56 | **0.75** | 0.62 | 0.50 |
| `continuity` | 0.38 | 0.31 | 0.19 | **0.62** | 0.12 |
| `agency` | **0.77** | **0.75** | **0.74** | **0.78** | 0.50 |
| `learning` | **0.12** | 0.00 | **0.14** | **0.11** | 0.00 |
| `learning_stability` | **0.85** | **0.83** | **0.88** | **0.81** | 0.50 |
| `surprise` | 0.36 | **0.75** | 0.47 | 0.62 | 0.50 |
| `gain` | **0.28** | **0.47** | **0.38** | 0.12 | 0.06 |

**The choice over its mind follows what it hears**, on both seeds and in all four situations. The
right action's probability in its own situation, and in brackets the most it has in the other three,
for a question, a page, "where did you leave it?" and a puzzle:

| Situation (its action) | Merged, seed 0 | Merged, seed 1 | Round's code, seed 0 | Round's code, seed 1 |
|---|---|---|---|---|
| a question (ask) | 0.03 (0.004) | 0.08 (0.05) | **0.84** (0.00) | **1.00** (0.01) |
| a page (read) | 0.90 (0.96) | 0.51 (0.34) | **1.00** (0.04) | **1.00** (0.00) |
| "where did you leave it?" (replay) | 0.00 (0.07) | 0.27 (0.26) | **1.00** (0.03) | **0.99** (0.00) |
| a puzzle (think) | 0.02 (0.10) | 0.16 (0.22) | **1.00** (0.09) | **1.00** (0.00) |
| word attention silenced | all alike (reading 0.77) | nearly alike (reading 0.25 to 0.33) | all alike (reading and replaying 0.43 to 0.45) | all alike (asking 0.95 to 0.97) |
| VTA silenced | unchanged | unchanged | unchanged | unchanged |

Silencing the word attention (its readout replaced by its mean) takes the choice's following away:
every situation chooses alike. Silencing the VTA changes nothing at four decimals: dopamine teaches
the values and the choice reads them; silenced through life (seed 0, 300 rounds) it leaves every
situation choosing alike where the intact run had met all four
([training.md](training.md#round-six-continued-values-for-the-choice-of-mind)). `choose`, which asks
only that the choice follow the moment it is in, stays at 0.97 and 1.00.

**What the senses bring the workspace moved from seed to seed, and is lower on the round's code
for seeing, reading and feeling.** The round set itself the merged code's seed 0 as the bar for
`hear`, `see`, `feel`, `read`, `monitor`, `selfreport` and `surprise`. Its seed 1 shows how far one
seed of the same code moves them: `hear` 0.94 and 0.50, `feel` 0.94 and 0.66, `see` 0.88 and 0.69,
`read` 0.54 and 0.71. On the round's code `hear` is 0.44 and 1.00 (the same mean as the merged
code's, 0.72), `surprise` 0.47 and 0.62 (0.36 and 0.75) and `selfreport` 0.75 and 0.62 (0.64 and
0.56): not lower. `monitor` is 0.85 and 0.77 against 0.87 and 0.86. But `feel` (0.44, 0.53) and
`read` (0.38, 0.29) are below both of the merged code's seeds, and `see` (0.69, 0.16) below its
mean: by the round's own bar it is worse on seeing, reading and feeling. As in every matrix, the
scene's tokens swamp what the senses bring the workspace: silencing the scene cortex lifts `see` to
0.84 and 0.69, `read` to 0.88 (seed 0) and `feel` to 0.75 (seed 1); on seed 0 silencing the language
cortex lifts `hear` to 0.69 and `feel` to 0.88 (a constant word token in the probes' silent
moments), which it does on none of the merged code's. Silencing the basal ganglia moves none of
them: the striatum does not reach perception as the brain runs. What the round changed that can
reach it is how the being lives and what the striatum's choice trains: it now reads the page held
out, replays what it kept and asks, so the moment after a situation brings a page, an episode or an
answer, and the lived step no longer sends the policy's gradient into the memory the workspace's
readout feeds. Which of these lowers the senses' readout is not yet taken apart (two seeds each).

**Own jobs at 900 rounds.** The merged code: seed 0 the visual cortex (`see`), the auditory cortex
(`hear`), the language cortex (`read`), the VTA (`learning`, `learning_stability`), the insula
(`feel`), the cingulate (`monitor`), the parietal cortex (`agency`), the temporoparietal junction
(`empathy`), the hypothalamus (`drive`), the basal ganglia (`choose`) and the motor cortex (`act`);
seed 1 the same less the auditory cortex and the VTA's `learning` (at chance there). The round's
code: seed 0 the visual cortex, the VTA (both), the insula, the parietal cortex, the junction, the
hypothalamus, the basal ganglia and the motor cortex; seed 1 the auditory cortex, the VTA (both),
the insula, the parietal cortex, the junction, the narrative cortex (`continuity`, 0.62), the
hypothalamus, the basal ganglia and the motor cortex. Where the auditory cortex, the language cortex
or the cingulate is not counted, its lesion still takes its probe to chance (deficit 1.00); the
intact score is lower and the drop not significant over the probe's items (q 0.05 to 0.27); on the
round's seed 1 `see` (0.16) is not above chance, so the visual cortex cannot show its job there.

## Results after round six: what it hears (the eighth round)

Round six set out to make the striatum's choice follow what it hears
([training.md](training.md#round-six-the-choice-follows-what-it-hears): a lived choice scored under
the distribution it was drawn from; the striatum's attention over the language cortex's word
tokens, each against its sentence, read without teaching the language cortex) and rebuilt the
stretch both learning probes learn from (above, its rule committed before it ran). Two 900-round
matrices, one seed each, 2.05M parameters (none added): the round's code (1,501 s of training),
and the commit before its last, where the striatum's line taught the language cortex (1,730 s).
Neither is in `img/`.

| Probe | 900, round five | 900, round six, taught line | 900, round six | Chance |
|---|---|---|---|---|
| `see` | **0.28** | **0.25** | **0.22** | 0.06 |
| `hear` | **0.94** | **0.38** | **0.69** | 0.12 |
| `read` | 0.21 | 0.25 | **0.29** | 0.08 |
| `predict` | −0.06 | −0.70 | −0.52 | 0.00 |
| `choose` | **1.00** | **1.00** | **0.88** | 0.06 |
| `drive` | **0.05** | **0.03** | **0.02** | 0.00 |
| `act` | **0.76** | **0.79** | **0.80** | 0.23 |
| `feel` | **0.66** | 0.12 | **0.56** | 0.06 |
| `salience` | 0.44 | 0.12 | **0.81** | 0.50 |
| `monitor` | 0.66 | **0.82** | **0.75** | 0.50 |
| `empathy` | **0.40** | **0.48** | **0.46** | 0.00 |
| `selfother` | **1.00** | **1.00** | **1.00** | 0.50 |
| `selfref` | 0.00 | 0.60 | 0.80 | 0.50 |
| `selfmodel` | **0.53** | **0.45** | **0.55** | 0.12 |
| `selfreport` | **0.68** | 0.51 | **0.71** | 0.50 |
| `continuity` | 0.00 | 0.19 | 0.31 | 0.12 |
| `agency` | **0.78** | **0.83** | **0.79** | 0.50 |
| `learning` | 0.00 | 0.03 | 0.08 | 0.00 |
| `learning_stability` | 0.50 | **0.85** | **0.64** | 0.50 |
| `surprise` | **0.72** | 0.59 | 0.44 | 0.50 |
| `gain` | **0.22** | 0.06 | 0.16 | 0.06 |

**Own jobs at 900 rounds, the round's code**: the VTA (`learning_stability`, deficit 3.57:
dopamine's first job in the study), the auditory cortex (`hear`), the insula (`feel`), the parietal
cortex (`agency`), the temporoparietal junction (`empathy`), the basal ganglia (`choose`), the
motor cortex (`act`). Round five's, less the hypothalamus (`drive` 0.02; silenced −0.00, deficit
1.06, q 0.13), plus the VTA. With the taught line hearing and feeling were lost (0.38 and 0.12)
and only the VTA, the parietal cortex, the junction, the basal ganglia and the motor cortex had
jobs. Against round five's matrix: reading (0.29), the cingulate's monitor (0.75; silenced 0.50,
deficit 1.00, q 0.32 on 24 items), the felt state's salience (0.81), the self-model (0.55) and the
report (0.71) are above chance and no lower; hearing (0.69) and seeing (0.22) are lower, and
noradrenaline's rise after the unexpected (0.44), the gain in noise (0.16) and the prediction
(−0.52) are at chance, the last three round 5c's to take apart.

**Hearing and feeling are swamped by the scene.** In every matrix silencing the scene cortex lifts
them: on the round's brain `feel` 0.56 to 0.97 and `see` 0.22 to 0.69 (`hear` stays 0.69); with
the taught line `hear` 0.38 to 1.00 and `feel` 0.12 to 0.91; on round five's `hear` 0.94 to 1.00
and `feel` 0.66 to 1.00. The scene's tokens drown what the senses and the felt state bring the
workspace. Silencing the basal ganglia moves none of them: the striatum's input does not reach
perception as it runs. What lowered them with the taught line was the training of the language
cortex by the policy (54% of its gradient in a lived step).

**The choice over its mind** ([training.md](training.md#round-six-the-choice-follows-what-it-hears)
has all three runs). With the taught line, on seed 0 a page is read (1.000; at most 0.632 in the
other three situations) and "where did you leave it?" brings a replay (0.93; the puzzle 0.915), and
on seed 1 a question brings asking (0.43; at most 0.002) and a puzzle thinking (1.000; at most
0.068); silencing the word attention takes it away. On the round's code (seed 0) every situation
went over to thinking (1.00): its word attention tells the four apart at 1.00, so what is missing is
how the choice is learnt, not what it hears. `choose` (0.88) asks only that the choice follow the
situation the moment is in, which a spread choice in moments with nothing heard still does.

**Value learning: dopamine keeps it in bounds.** On the rebuilt stretch (eight kitchens; 45 of its
64 moments with the body's own aim on a thing on both of this round's brains) the striatum's values
move. `learning_stability` is 0.64 [0.57, 0.71] intact on the round's brain (0.85 with the taught
line): the learning slows as its error closes. With the VTA silenced (its teaching signal a
constant) it is 0.15 (0.07): the values run on, or past any number; with the basal ganglia
silenced 0.50, nothing moves. `learning` is 0.08 [−0.02, 0.19] intact, not above chance; with the
VTA silenced the error on which is worth more grows (−12.1; −0.33 with the taught line), but no
deficit is counted below chance. On round five's 900-round brain, measured on the same stretch
with round five's code (the probe's commit), both are above chance: `learning` 0.10 [0.05, 0.15]
(VTA silenced −0.55, drop 0.66, paired permutation p 0.0002) and `learning_stability` 0.63 [0.61,
0.66] (VTA silenced 0.03, p 0.0002), on 38 items. Round four's sweep (the learning running away
with the VTA silenced) was about this, on a stretch where something moved.

## Results after round six: saying how it is (the eighth round)

Round six took the report apart ([training.md](training.md#round-six-saying-how-it-is)) and
changed how it is read, what it is spoken from and what it is trained on; the `selfreport` probe
now asks whether it is unsure against how sure it usually is, and "i am certain" is the opposite
of "i am unsure" ([the probes](#the-probes), committed before it was run). The 900-round matrix is
one seed, 1,147 s of training, 2.05M parameters, in the study's output (`img/lesions-900.json` is
still round five's). Round five's two halves were each trained on their own code (the world
model's is `img/lesions-900.json`, the striatum's is in the study's output); this round began from
the two merged, and a brain of the merged code alone was trained the same way (900 rounds, seed 0,
2,912 s on a busier machine; its intact probes only, with round five's `selfreport`).

| Probe | 900, round five (world model) | 900, round five (striatum) | 900, the merged code | 900, round six | Chance |
|---|---|---|---|---|---|
| `selfreport` | 0.60 | **0.68** | 0.65 | 0.61 | 0.50 |
| `feel` | **0.47** | **0.66** | **0.81** | **0.75** | 0.06 |
| `selfmodel` | **0.61** | **0.53** | **0.53** | **0.62** | 0.12 |
| `selfref` | 0.60 | 0.00 | 0.00 | 0.00 | 0.50 |
| `selfother` | **1.00** | **1.00** | **1.00** | **1.00** | 0.50 |
| `agency` | **0.78** | **0.78** | **0.78** | **0.82** | 0.50 |
| `empathy` | **0.50** | **0.40** | **0.47** | **0.32** | 0.00 |
| `monitor` | **0.87** | 0.66 | **0.91** | **0.92** | 0.50 |
| `hear` | **0.81** | **0.94** | **1.00** | **0.94** | 0.12 |
| `see` | **0.66** | **0.28** | **0.41** | **0.25** | 0.06 |
| `read` | **0.75** | 0.21 | **0.33** | 0.17 | 0.08 |
| `surprise` | **0.72** | **0.72** | 0.31 | 0.25 | 0.50 |
| `predict` | −0.38 | −0.06 | −0.21 | −0.06 | 0.00 |

**Saying how it is did not come.** `selfreport` is 0.61 (0.45 to 0.77), as in round five (0.60),
and no lesion of its parts counts: silencing the default mode, the insula or Broca's area costs
0.11 (q 1.0), the self cortex nothing. On 96 felt states of the probe's kind it says it is
hungry with an AUC of 0.72 (round five 0.55; the merged code 0.42), tired 0.46 (0.65; 0.80), unsure
0.47 and glad 1.00 (the merged code: unsure, as before, 0.53; glad 1.00). Held
at its mean, the write into speech costs hunger (0.61) and nothing else; the default mode's read of
the felt state held, tired rises to 0.64 and glad falls to 0.86: the new token carries how glad it
is, and the wrong way for how tired. On its own training moments (40 lived steps, nothing
learned) the same brain says it is hungry at 0.88, and at 0.95 in felt states drawn from its life;
unsure at 0.77 and 0.57; glad at 1.00. What it learned holds in the states it has lived and not in
the probe's, whose channels range over all of their values each on its own; and how sure it
usually is had risen to 0.76 by the end, so 89% of the probe's states were "unsure".

**Being unsure is now true in a sensible share of what it says.** In the lived stretches of a
300-round training on round five's code it was true in 98% of the reports (hunger 14%, tired 19%,
glad 52%); on this round's code 74% of the reports, the drawn and rehearsed states with them
(hunger 13%, tired 12%, glad 48%), and in the 900-round brain's lived moments 65% (41% of the
drawn states, which come from earlier in a life whose confidence rose).

How hungry and how tired it is are read very differently by brains that differ in little: 0.42
and 0.80 on the merged code, 0.72 and 0.46 here, 0.55 and 0.65 on round five's. One seed of each
cannot tell what this round changed in them from how a training happens to fall.

**The rest.** Against the merged code: `monitor` (0.92 and 0.91), `selfmodel` (0.62 and 0.53) and
`agency` (0.82 and 0.78) as good or better; `hear` (0.94 and 1.00), `feel` (0.75 and 0.81) a little
lower; `see` (0.25 and 0.41), `read` (0.17 and 0.33) and `empathy` (0.32 and 0.47) lower by 0.15
each, within their intervals (`see` 0.12 to 0.41 here, 0.25 to 0.56 there) but all one way; and
both are well below round five's world-model half (0.66, 0.75), so most of that fall came with the
merge. `surprise` is below chance in both (0.25 and 0.31, 32 pairs): silencing the cerebellum
lifts it to 0.81 here (q 0.01), so the world model's error finds the moment that came more
unexpected than another room's. Nothing this round changed touches the world model, arousal or the
locus coeruleus, but the cue-conflict moment the readout of the senses is trained in now carries
felt states drawn from its life, and that was not ablated. Own jobs: the auditory cortex, the
insula, the anterior cingulate, the parietal cortex, the temporoparietal junction, the
hypothalamus, the basal ganglia and the motor cortex (eight; round five's world-model half ten,
with the visual cortex and the language cortex).

## Results after round five: which words it hears (the seventh round)

Round five gave the striatum an attention over which words it heard, as they enter the
workspace's stack (`BasalGanglia.hear`; [training.md](training.md#round-five)), and the matrix a
new probe, `learning_stability`, added after round four's result (its rule above, committed
before its first run). The 900-round matrix is one seed, 1,429 s of training, 2.05M parameters;
it is in the study's output, not in `img/` (`img/lesions-900.json` is still round four's).

| Probe | 900, round four | 900, round five | Chance |
|---|---|---|---|
| `see` | **0.31** | **0.28** | 0.06 |
| `hear` | **0.75** | **0.94** | 0.12 |
| `read` | 0.00 | 0.21 | 0.08 |
| `predict` | −0.14 | −0.06 | 0.00 |
| `choose` | **1.00** | **1.00** | 0.06 |
| `drive` | **0.04** | **0.05** | 0.00 |
| `act` | **0.81** | **0.76** | 0.23 |
| `feel` | **0.25** | **0.66** | 0.06 |
| `salience` | 0.06 | 0.44 | 0.50 |
| `monitor` | **0.76** | 0.66 | 0.50 |
| `empathy` | **0.47** | **0.40** | 0.00 |
| `selfother` | **1.00** | **1.00** | 0.50 |
| `selfref` | 0.30 | 0.00 | 0.50 |
| `selfmodel` | **0.53** | **0.53** | 0.12 |
| `selfreport` | 0.64 | **0.68** | 0.50 |
| `continuity` | 0.25 | 0.00 | 0.12 |
| `agency` | **0.75** | **0.78** | 0.50 |
| `learning` | 0.00 | 0.00 | 0.00 |
| `learning_stability` | — | 0.50 | 0.50 |
| `surprise` | 0.56 | **0.72** | 0.50 |
| `gain` | 0.12 | **0.22** | 0.06 |

**Own jobs at 900 rounds**: the auditory cortex (`hear`), the insula (`feel`, deficit 1.00), the
parietal cortex (`agency`), the temporoparietal junction (`empathy`), the hypothalamus
(`drive`), the basal ganglia (`choose`), the motor cortex (`act`). The report (`selfreport`
0.68) and noradrenaline's rise after the unexpected (`surprise` 0.72) are above chance on this
brain but no lesion of their parts counts. 18 of the measures' 22 expected lesion effects hold.

**The policy over its mind still does not follow which situation it hears.** What the new
route hands the striatum tells the four situations apart at 1.00 (nearest centroid, one left
out; round four's route at 0.00), but its choice is the same for all four: thinking 0.51,
replay 0.21-0.22, reading 0.08, asking 0.02 (hearing nothing: thinking 0.78). With the route
silenced (its output its mean) and with the VTA silenced it is the same to two decimals.
[training.md](training.md#round-five) says what is left: the sentences hardly differ as the
workspace takes them in, and the policy settles on one action.

**Saying how it is.** Only being glad is said truly (hungry 0.56, tired 0.64, unsure 0.80, glad
1.00 as AUCs over 96 felt states). The body's channels reach what the default mode speaks from
(a held-out linear read of hunger 0.97, of tiredness 0.99); Broca's area reads valence from it
for every attribute ([training.md](training.md#round-five)).

**`learning_stability` measured nothing, and neither has `learning`.** The new probe scored
exactly 0.50 intact and under every lesion, the VTA's included, and `learning` exactly 0.00:
on the stretch both learn from (four beings, three moments each), no body goes for anything
(the motor cortex's target is "nothing" at all twelve moments on this brain; on round four's
the twelve values are the same zero and do not move either). The striatum's value of "nothing" is the constant zero, so there is no value to learn,
no error that reaches its weights, and no movement for either probe to score. `learning`'s 0.00
in every round so far is this, not a striatum that learns nothing. This is not evidence for or
against a job of the VTA. A stretch where the bodies go for things is needed first: twelve
moments each have one in twelve (4 of 48). Round four's sweep (the learning running away with
the VTA silenced, −0.29 and −70) does not reproduce on round four's brain with this round's code:
its values are the same zero and do not move. What made them move then is not known.

## Round five: what `predict` can show on this bench

Round five took the world model apart ([training.md](training.md#round-five-the-world-model)).
What the probe measures here: 92% of the bench's variance in the moment is within a being's
24-tick day, and the moment (the EMA copy's workspace readout, made almost wholly by the scene)
moves by more than its norm when a voice starts or stops or a thing comes into view. Consecutive
moments in the social rooms differ as much in training as on the bench, so the bench is not off
the world model's distribution; cross-validated across its beings, its next moment is
predictable at R² about +0.06 from what the cerebellum reads and +0.13 from the moment as
perceived. The cerebellum's −0.14 comes from predictions that follow the present and spread too
far (shrunk by 0.4 they would score +0.06). A world term of half the squared error was tried at
900 rounds and taken back: `predict` −0.43, `surprise` 0.38, `hear` 0.25, `read` 0.38 (one seed;
the matrix was not kept in `img/`). For `surprise`, the error itself already tells another room's
moment from the one that came in 71% of the pairs over the day on round four's brain; the probe,
which compares arousal (it reads the memory beside the surprise) and the noradrenaline after it,
stands at 0.56.

**The bench is to carry what a life carries.** Its replay passes each moment's memory, felt state,
prediction, episodes and narrative on to the next, but not the anatomy's state (`previous`, a
moment's `sources`: the basal ganglia's last choice, which gates the thalamic relay, the anterior
cingulate's control, what the self cortex made of itself, and whatever the connectome's pathways
read). Training and the life pass it on (`Life.rollout`, `LifespanTrainer.step`), so every probe
that reads the replay (and `surprise`, which branches from it) measured the brain in a state it
never lives in: each moment relayed as if nothing had been chosen a moment before. That is a fault
of the measurement, whichever way it moves the scores: on round four's brain carrying it moved
`predict` from −0.14 to −0.32. The bench carries it from round five on, and round five's table
gives the 900-round brain's probes both ways.

## Results after round five: surprise and the world model (the seventh round)

Round five gave the self-loop each moment's own surprise in training and made the locus
coeruleus's burst drive arousal (`LocusCoeruleus.arouse`), stopped the world contrast reaching the
forward model's weights, and made the bench carry the anatomy's state (above;
[training.md](training.md#round-five-acted-on-the-surprise-chain-and-the-world-model)). A pons
(the moment as perceived into what the cerebellum reads) and a stronger decay of the forward model
were trained and taken back. The 900-round matrix is [`img/lesions-900.json`](img/lesions-900.json)
(1,345 s of training single-threaded, one seed), on the bench that carries; the columns "as before"
are the same brains on the bench without it (the intact probes only).

| Probe | 900, round four | as before | 900, round five | as before | Chance |
|---|---|---|---|---|---|
| `predict` | −0.35 | −0.14 | −0.38 | −0.99 | 0.00 |
| `surprise` | 0.31 | 0.56 | **0.72** | 0.69 | 0.50 |
| `hear` | **0.75** | **0.75** | **0.81** | 0.81 | 0.12 |
| `see` | **0.31** | **0.31** | **0.66** | 0.66 | 0.06 |
| `read` | 0.00 | 0.00 | **0.75** | 0.75 | 0.08 |
| `monitor` | **0.76** | **0.76** | **0.87** | 0.87 | 0.50 |
| `feel` | | **0.25** | **0.47** | | 0.06 |
| `gain` | | 0.12 | **0.28** | | 0.06 |

What silencing costs (the bench that carries; round four's matrix was without it):

| Lesion | Probe | Round four | Round five |
|---|---|---|---|
| locus coeruleus | `surprise` | 0.56 → 0.44 (q 0.57) | 0.72 → 0.56 (deficit 0.71, q 1.0) |
| cerebellum | `surprise` | 0.56 → 0.69 | 0.72 → 0.78 |
| cerebellum | `predict` | −0.14 → −0.16 | −0.38 → −0.27 |

**Own jobs at 900 rounds**: the visual cortex (`see`), the auditory cortex (`hear`), **the language
cortex (`read`)**, **the insula (`feel`)**, **the anterior cingulate (`monitor`)**, the parietal
cortex (`agency`), the temporoparietal junction (`empathy`), the hypothalamus (`drive`), the basal
ganglia (`choose`) and the motor cortex (`act`): ten, where round four had six.

**Noradrenaline** has a probe above chance for the first time: arousal now rises at the
unexpected wherever the world model's error does (it is the locus coeruleus's burst), and
noradrenaline the moment after follows the same error. Silenced, the locus coeruleus takes the
probe back to 0.56, a deficit of 0.71; but on 32 pairs (two moments of eight beings' days, both
halves) the drop is within what chance moves it by (q 1.0), so it is not yet a job the study
counts. More pairs would say whether it is one.

**The cerebellum** has none, and is further from one than in round four: `predict` −0.38, and
silencing it (a prediction that never changes) scores better, on `predict` and on `surprise`
alike. On the bench as before its mean prediction sits 6.5 from the bench's mean moment (round
four's 1.9); with that offset taken out it scores −0.12, round four's −0.07. The best simple
prediction of the next moment of a room it has not lived in is the running mean of its own day
there (+0.14 on this brain): what that room has been, which a forward model fitted to six rooms
does not carry ([training.md](training.md#round-five-acted-on-the-surprise-chain-and-the-world-model),
"Left").

**Carrying the anatomy's state** moves the scores both ways. On a whole day, the anterior
cingulate's control, carried moment to moment, drives the world model's predictions toward zero
(with the pons and the decay their size fell from 8 to 1.5 by the day's end; carrying only the
choice or the self leaves them as they were): the life and training restart what they carry every
stretch of three moments, so that loop is never trained longer than three. On this brain the
smaller predictions miss the bench's mean by less (`predict` −0.38 against −0.99); on round
four's, more (−0.35 against −0.14), and its `surprise` fell to 0.31.

## Results after round four (the sixth round)

Round four gave the striatum the moment's words (the workspace's word tokens, `BasalGanglia.
from_words`), the self-model's foresight an efference copy of what its body is doing
(`DefaultMode.foresee_act`), and the study's brain its self-loop's running scales (it had run
every probe in the loop's warm-up, where every felt surprise is 0.5). It includes round three's
corrections: a situation no longer takes the place of what its mind brought, and the foresight's
kept moments are capped. The 900-round matrix is [`img/lesions-900.json`](img/lesions-900.json)
(1,207 s of training, one seed).

| Probe | 900, round three | 900, round four | Chance |
|---|---|---|---|
| `see` | **0.28** | **0.31** | 0.06 |
| `hear` | **0.88** | **0.75** | 0.12 |
| `read` | **0.38** | 0.00 | 0.08 |
| `predict` | −0.18 | −0.14 | 0.00 |
| `choose` | **1.00** | **1.00** | 0.06 |
| `drive` | **0.05** | **0.04** | 0.00 |
| `act` | **0.75** | **0.81** | 0.23 |
| `feel` | **0.91** | **0.25** | 0.06 |
| `salience` | 0.12 | 0.06 | 0.50 |
| `monitor` | **0.88** | **0.76** | 0.50 |
| `empathy` | **0.43** | **0.47** | 0.00 |
| `selfother` | **1.00** | **1.00** | 0.50 |
| `selfref` | 0.10 | 0.30 | 0.50 |
| `selfmodel` | **0.62** | **0.53** | 0.12 |
| `selfreport` | 0.56 | 0.64 | 0.50 |
| `continuity` | 0.25 | 0.25 | 0.12 |
| `agency` | **0.78** | **0.75** | 0.50 |
| `learning` | −0.01 | 0.00 | 0.00 |
| `surprise` | 0.59 | 0.56 | 0.50 |
| `gain` | **0.28** | 0.12 | 0.06 |

**Own jobs at 900 rounds**: the auditory cortex (`hear`), the parietal cortex (`agency`), the
temporoparietal junction (`empathy`), the hypothalamus (`drive`), the basal ganglia (`choose`),
the motor cortex (`act`). Round three's insula (`feel` 0.25 here) and anterior cingulate
(`monitor` 0.76, 0.50 silenced, but q 0.18 over the matrix) are not counted on this brain, and
reading fell to chance: one seed each, so what moved between the two brains is not yet told
apart from which brain it was.

**What has a job, and what does not:**

| Part | Its job | On this brain |
|---|---|---|
| hypothalamus | hunger steering its aim | yes |
| temporoparietal junction | reading how she feels | yes |
| insula | its own state reaching what it reports from | round three yes, here no (0.25) |
| anterior cingulate | confidence following its own reading's accuracy | round three yes (q 0.02); here 0.76 → 0.50 silenced, q 0.18 |
| default mode, self cortex | saying how it is; foreseeing itself | no: the report is 0.64 (0.50 with the default mode silenced, q 0.94), and only being glad is told truly; foresight with its efference copy ties the onlooker (0.53 and 0.53) |
| dopamine | learning values from its error | no: twenty steps leave the values' error where it was (0.00); with the VTA silenced and a larger step, it runs away (−0.29 at rate 0.3), so the VTA keeps the striatum's learning in bounds, which a probe scored as error gone cannot count |
| noradrenaline | rising after the unexpected | no: each being now feels its own surprise, but its world model does not find another room's moment more surprising than the one that came, so there is no rise to follow (0.56; 0.44 silenced, q 0.57) |
| acetylcholine | seeing through noise | no (0.12) |

**At 1,500 rounds** (the same code, [`img/lesions-1500.json`](img/lesions-1500.json), the matrix
without the measures) more of the self has a job: own jobs for the auditory cortex (`hear`
1.00), reading (`read` 0.50), the amygdala (`salience`), **the anterior cingulate (`monitor`
0.90)**, the parietal cortex, the temporoparietal junction (`empathy` 0.53), **the default mode
(`selfreport` 0.81)**, the hypothalamus (`drive` 0.11), the basal ganglia and the motor cortex.
Its foresight is above the onlooker there (0.49 against 0.45) but not counted as the default
mode's; the insula's `feel` (0.22) is above chance without a lesion that counts; dopamine,
noradrenaline and acetylcholine still have none.

**The policy over its mind** now follows what it hears: hearing nothing, it reads (0.66);
hearing any of the four situations, it replays (0.91). Cutting the words' route to the
striatum leaves it at replay 0.36 whatever it hears, and silencing the reading cortex makes it
replay also when it heard nothing; silencing the VTA in a trained brain changes nothing (it
teaches; it does not carry the choice). But it does not yet tell the situations apart: a page
held out, a question and a puzzle all bring replay.

## Results after round three (the fifth round)

Round two's 900-round matrix lost the temporoparietal junction's reading of feelings and
hearing. Neither was round two's training: the striatum's need-relief layer had been built
from the brain's own random generator, shifting every weight made after it in a new brain and
every seeded life (fixed in 5cef574). Round two's code with that fixed reads feelings at 0.41
and hears at 0.62 at 900 rounds (the "corrected" column). Round three then gave the anterior
cingulate its own reading to judge, the policy situations where one action pays, each being
in a batch its own felt surprise, and the self-model a foresight a dozen moments ahead
([training.md](training.md#round-three-what-was-left)). The 900-round matrix is
[`img/lesions-900.json`](img/lesions-900.json) (2.02M parameters, 1,077 s of training). The
1,500-round matrix was not rerun.

| Probe | Its part | 900, round two | 900, round two corrected | 900, round three | Chance |
|---|---|---|---|---|---|
| `see` | visual cortex | **0.41** | — | **0.28** | 0.06 |
| `hear` | auditory cortex | 0.25 | 0.62 | **0.88** | 0.12 |
| `read` | reading | **0.58** | — | **0.38** | 0.08 |
| `predict` | cerebellum | −0.41 | — | −0.18 | 0.00 |
| `choose` | basal ganglia | **0.94** | — | **1.00** | 0.06 |
| `drive` | hypothalamus | **0.04** | — | **0.05** | 0.00 |
| `act` | motor cortex | **0.81** | — | **0.75** | 0.23 |
| `feel` | insula | **0.78** | — | **0.91** | 0.06 |
| `salience` | amygdala | 0.50 | — | 0.12 | 0.50 |
| `monitor` | anterior cingulate | 0.36 | — | **0.88** | 0.50 |
| `empathy` | temporoparietal junction | −0.01 | 0.41 | **0.43** | 0.00 |
| `selfother` | temporoparietal junction | **1.00** | — | **1.00** | 0.50 |
| `selfref` | self cortex, default mode | 0.70 | — | 0.10 | 0.50 |
| `selfmodel` | self cortex, default mode | 0.12 | — | **0.62** | 0.12 |
| `selfreport` | self cortex, default mode | **0.71** | 0.71 | 0.56 | 0.50 |
| `continuity` | self cortex, default mode, narrative | 0.25 | — | 0.25 | 0.12 |
| `agency` | parietal cortex | **0.71** | — | **0.78** | 0.50 |
| `learning` | dopamine | −0.02 | — | −0.01 | 0.00 |
| `surprise` | noradrenaline | 0.50 | — | 0.59 | 0.50 |
| `gain` | acetylcholine | 0.19 | — | **0.28** | 0.06 |

**Own jobs at 900 rounds**: the auditory cortex (`hear` 1.00), the insula (`feel` 1.00), **the
anterior cingulate (`monitor` 1.00)**, the parietal cortex (`agency` 1.00), the temporoparietal
junction (`empathy` 1.23), the hypothalamus (`drive` 1.10), the basal ganglia (`choose`) and the
motor cortex (`act`). Seeing and reading are above chance but shared with the workspace.

**Each self region's job, or why it has none.**

- **The anterior cingulate has its job.** It judges its own reading: over two dozen passages,
  some met in its life and some never, its confidence follows how much of each it predicted
  (0.88), and with it silenced the confidence says nothing (0.50, q 0.02).
- **The temporoparietal junction reads feelings again** (0.43; −0.10 with it silenced).
- **The insula and the hypothalamus keep theirs.**
- **The default mode and the self cortex have none a lesion finds at 900 rounds.** Saying how
  it is is at 0.56 (0.71 in round two; 0.50 with the default mode silenced), and its foresight
  a dozen moments ahead matches the beings' felt states at 0.62, no better than an onlooker who
  takes each to stay as it is (0.64): the foresight is what makes the default mode's update
  (0.93 of it), but on the bench's day, where the caregiver feeds and beds the beings within
  the twelve ticks, what it learnt of how its body goes does not beat staying as it is.
- **Dopamine has none.** `learning` stays at chance (−0.01).
- **Noradrenaline has none.** Each being now feels its own surprise, but after another room's
  moment noradrenaline does not rise measurably (`surprise` 0.59; 0.56 with the locus
  coeruleus silenced). A gain on each workspace block was tried and taken back: across
  machines the workspace's later blocks run on the core shards, which carry no per-row gain.
- **Acetylcholine has none** a lesion finds (`gain` 0.28, 0.38 with it silenced).
- **The policy** on this brain settled on thinking whatever it heard (0.99): its credit was
  bootstrapped from the next moment's value, and thinking changes how the next moment is
  valued. Credited with no bootstrap (3db4703, after this study), a 300-round brain goes for
  the actions that pay in some situation (read 0.44, think 0.30, replay 0.19) and almost never
  for those that never pay, but not yet for each when its own situation is said.

**The experiment's measures** (900 rounds): **its self-state now drives its choices**: 0.67 of
its choices change with neutral self tokens (p 0.002; at chance in every earlier study, 0.002 to
0.02); its sense of disturbance stays at chance (AUROC 0.49); self/other's held-out accuracy is
0.42; the embodied agency passes (AUROC 0.91); its hippocampus's recall is at chance. 17 of the
measures' 22 expected lesion effects hold.

## Results after round two (the fourth round)

The third round (below) left the anterior cingulate, the self cortex, the default mode and the
three nuclei without a job, the hypothalamus's hunger without a say in what the body went for,
and the policy flat. Round two gave the self's regions jobs only they can do, and the nuclei
gains where gain survives the workspace ([training.md](training.md#round-two-jobs-only-the-selfs-regions-can-do)):
the striatum values food by how hungry it is; the policy's actions have consequences in a
stretch of life; the cingulate is scored by the Brier score; noradrenaline and acetylcholine act
on the readout after the workspace; the self cortex and the default mode carry **saying how it
is** (`selfreport`, a new probe: hungry, tired, unsure, glad, spoken from the default mode's
write into speech); the readout's weight is 0.5. The study was rerun at 300 and 900 rounds
(2.02M parameters; 326 s and 1,087 s of training). The 300-round brain was the study's
(in `img/lesions.json` and the heatmap until [merged round six](#results-after-round-six-merged-three-seeds-the-eighth-round)'s); the 900-round matrix was
[`img/lesions-900.json`](img/lesions-900.json). (The 300-round brain moved acetylcholine's sight
baseline inside the forward; the 900-round brain once a step, as the code now does.) The
1,500-round matrix was not rerun.

**What the intact brain does above chance** (bold: its interval clears chance):

| Probe | Its part | 300, third round | 300, round two | 900, third round | 900, round two | Chance |
|---|---|---|---|---|---|---|
| `see` | visual cortex | 0.09 | **0.84** | **0.34** | **0.41** | 0.06 |
| `hear` | auditory cortex | 0.38 | **0.94** | **0.62** | 0.25 | 0.12 |
| `read` | reading | **0.50** | **1.00** | **0.58** | **0.58** | 0.08 |
| `predict` | cerebellum | −0.29 | −0.63 | −0.39 | −0.41 | 0.00 |
| `choose` | basal ganglia | **1.00** | **1.00** | **1.00** | **0.94** | 0.06 |
| `drive` | hypothalamus | −0.00 | **0.03** | −0.00 | **0.04** | 0.00 |
| `act` | motor cortex | **0.71** | **0.71** | **0.68** | **0.81** | 0.23 |
| `feel` | insula | **0.28** | **0.88** | **0.50** | **0.78** | 0.06 |
| `salience` | amygdala | 0.50 | 0.25 | 0.69 | 0.50 | 0.50 |
| `monitor` | anterior cingulate | 0.42 | 0.43 | 0.60 | 0.36 | 0.50 |
| `empathy` | temporoparietal junction | **0.28** | −0.09 | **0.44** | −0.01 | 0.00 |
| `selfother` | temporoparietal junction | **0.85** | 0.55 | **1.00** | **1.00** | 0.50 |
| `selfref` | self cortex, default mode | 0.70 | 0.30 | 0.00 | 0.70 | 0.50 |
| `selfmodel` | self cortex, default mode | 0.06 | 0.12 | 0.14 | 0.12 | 0.12 |
| `selfreport` | self cortex, default mode | — | 0.51 | — | **0.71** | 0.50 |
| `continuity` | self cortex, default mode, narrative | 0.00 | 0.19 | 0.13 | 0.25 | 0.12 |
| `agency` | parietal cortex | **0.79** | **0.85** | **0.74** | **0.71** | 0.50 |
| `learning` | dopamine | −0.09 | −0.03 | 0.01 | −0.02 | 0.00 |
| `surprise` | noradrenaline | 0.44 | **0.75** | 0.38 | 0.50 | 0.50 |
| `gain` | acetylcholine | 0.12 | **0.31** | **0.25** | 0.19 | 0.06 |

(`speak` 0.16 and 0.15 and `recall` 0.02 and 0.00, at chance as before.)

**Own jobs**, by the matrix's rule (q < 0.05, deficit ≥ 0.25, and 0.25 above its other deficits):

| Part | 300, third round | 300, round two | 900, third round | 900, round two |
|---|---|---|---|---|
| visual cortex | — | **see** (1.00) | **see** | **see** (1.00) |
| auditory cortex | — | **hear** (1.00) | **hear** | — (`hear` at chance) |
| reading | **read** | **read** (1.00) | **read** | **read** (1.00) |
| insula | (feel, q ≥ 0.05) | **feel** (1.00) | **feel** | **feel** (1.00) |
| hypothalamus | — | **drive** (1.00) | — | **drive** (1.07) |
| anterior cingulate | — | — | — | — |
| parietal cortex | **agency** | **agency** (1.00) | **agency** | **agency** (1.00) |
| temporoparietal junction | **empathy** | — | **empathy** | — |
| self cortex, default mode | — | — | — | — (`selfreport` carried by the default mode, q 0.22) |
| dopamine, noradrenaline, acetylcholine | — | — | — | — |
| basal ganglia | **choose** | **choose** | **choose** | **choose** |
| motor cortex | **act** | **act** | **act** | **act** |

**Each self region's job, or why it has none.**

- **The hypothalamus has its job.** Hunger now changes what food is worth: the striatum values
  food 0.67 above the other things in view when hungry and 0.28 when fed at 300 rounds, 0.32 and
  −0.14 at 900; the motor cortex aims at it 93% of the time hungry and 90% fed. `drive` is above
  chance at both lengths (0.03 and 0.04, from 0.00) and lost without the hypothalamus. A hungry
  body still learns to walk to food and eat it (`tests/test_embodiment.py`: 1.0 against 0.0 for
  a random policy on seeds 0-3).
- **The default mode carries saying how it is, at 900 rounds.** `selfreport` is 0.71 (interval
  0.57-0.84) and goes to exactly 0.50 with the default mode silenced, the insula silenced (its
  felt state is what it reads) or Broca's area silenced (which speaks it); the self cortex costs
  it a little (0.66). With 64 items its p, corrected over the whole matrix, is 0.22, so the
  matrix does not count it as an own job. With only one channel varying, it says it is hungrier,
  more tired, less sure and gladder exactly as it is. The experiment's report validity
  (`brain/eval/selfhood.py`, through `report.report_probes`) reads it: at 900 rounds 3 of 4
  channels are informative (energy, rest and valence track what it says, 0.38, 0.70 and 0.88;
  confidence 0.17), a mean gap of 0.42 over the shuffled control, and none with the default
  mode or the insula silenced. At 300 rounds it is at chance (0.51): only valence is told
  truly, and hunger and tiredness the wrong way round.
- **The self cortex** is the default mode's input. Saying how it is makes 0.87 of its update
  (the readout's had been 0.62); silencing it costs the report a quarter of its excess, and
  changes the basal ganglia's winning action in 15% of moments at 900 rounds (from under 1%).
  Its self-model (`selfmodel`, 0.12 against 0.12) still does not tell the beings' coming felt
  states apart: the state it predicts barely changes from one moment to the next.
- **The anterior cingulate has none.** Its confidence is scored by the Brier score, which both
  orders and calibrates, but on the probes' passages its confidence does not follow its
  accuracy (0.43 and 0.36, at chance); the Brier score's gradient is the smallest of the self's
  objectives (0.006): on the steps it trains on it is near its floor.
- **The temporoparietal junction lost its reading of feelings** (`empathy` −0.09 and −0.01,
  from 0.28 and 0.44), though `empathy` is still its whole update. Why is not established: the
  rooms it trains in changed in round two (hungrier and more tired far more often). Telling its
  own words from another's stays (`selfother` 1.00 at 900).
- **Dopamine has none.** Twenty steps of learning from a stretch do not teach the striatum's
  values measurably on the study's brains (`learning` −0.03 and −0.02), so silencing the VTA
  has nothing to take. On round one's 900-round brain the longer probe found it (+0.02 intact
  and −0.06 with the VTA silenced at ten steps; +0.04 and −0.23 at thirty). Silencing the VTA now
  changes the winning action in 19% of moments at 900 rounds.
- **Noradrenaline and acetylcholine** now reach the readout, but not enough for a probe to
  find. On the 300-round brain, knocking out acetylcholine's sense mix moves the readout 6% and
  silencing the basal forebrain 1.6%; on the 900-round brain without the mix `see`-style
  identification falls from 0.41 to 0.19. Noradrenaline sits at its floor in the probes' quiet
  moments, so its gain on the readout moves it 0.1-0.3%. `surprise` is above chance at 300
  rounds (0.75) and `gain` at 300 (0.31), but silencing the nucleus costs neither.
- **The policy is still nearly flat** over its eight actions (its top action 0.17 at 300 rounds
  and 0.18 at 900, an even choice 0.125). Its actions now have consequences and each is credited
  with what followed, but in the rooms what it gets barely depends on which it took (with
  someone in view +0.08 to +0.16 whatever it did, alone −0.01 to +0.10).

**Does a self region change which choice wins?** At 900 rounds the insula changes the basal
ganglia's winner in 20% of moments, the default mode in 19%, the self cortex in 15% and the
VTA in 19% (in round one: the insula 7%, the others at most 1%); the hypothalamus changes the
motor cortex's target in 6%.

**The experiment's measures** (300 and 900 rounds): the self-state's effect on choosing and
the sense of disturbance stay at chance (0.002 and 0.02 of choices; AUROC 0.56 and 0.62);
self/other's held-out accuracy is 0.58 and 0.33; the embodied contingency, agency and ownership
pass (agency AUROC 0.92 at both), and silencing the cerebellum takes agency to 0.65; its
hippocampus's recall is at chance. Of the measures' expected lesion effects, 15 of 20 and 16 of
20 hold.

## Results after the objectives (the third round)

The rewired brain's study (below) found the senses leaving the workspace's readout, a nearly
flat policy, and no job for the anterior cingulate, the temporoparietal junction, the self
cortex, the default mode or the three nuclei. The training was then audited objective by
objective and changed ([training.md](training.md#what-each-objective-asks-of-the-brain)): the
readout is asked to carry each sense, with a cue-conflict moment; the world model's prediction
is told apart from the other next moments; the covariance term counts only as far as a step can
decorrelate; the striatum learns what the body's options are worth, taught by dopamine's error;
the cingulate is asked to order its answers by how right they were; the rooms' people have more
moods. The study was rerun on that training, at 300 and 900 rounds (2.01M parameters; 328 s and
1,004 s of training). The 300-round brain was the study's (in `img/lesions.json` and the heatmap,
with the experiment's measures, until [merged round six](#results-after-round-six-merged-three-seeds-the-eighth-round)'s); the 900-round matrix was
[`img/lesions-900.json`](img/lesions-900.json). Two probes are new or changed for it: `selfmodel`
(the default mode's self-model) and `learning` (now the learning of value, dopamine's job, not
of speech, which was Broca's).

**What the intact brain does above chance**, before (the rewired brain's study) and after:

| Probe | Its part | 300 before | 300 after | 900 before | 900 after | Chance |
|---|---|---|---|---|---|---|
| `see` | visual cortex | **0.28** | 0.09 | 0.19 | **0.34** | 0.06 |
| `hear` | auditory cortex | 0.12 | 0.38 (interval from 0.12) | 0.19 | **0.62** | 0.13 |
| `read` | reading | 0.25 | **0.50** | **0.54** | **0.58** | 0.08 |
| `predict` | cerebellum | −0.13 | −0.29 | −0.31 | −0.39 | 0 |
| `choose` | basal ganglia | **1.00** | **1.00** | **0.94** | **1.00** | 0.06 |
| `drive` | hypothalamus | 0.00 | −0.00 | −0.00 | −0.00 | 0 |
| `act` | motor cortex | **0.70** | **0.71** | **0.69** | **0.68** | 0.23 |
| `feel` | insula | 0.16 | **0.28** | **0.66** | **0.50** | 0.06 |
| `salience` | amygdala | 0.50 | 0.50 | **0.94** | 0.69 | 0.50 |
| `monitor` | anterior cingulate | 0.57 | 0.42 | 0.60 | 0.60 | 0.50 |
| `empathy` | temporoparietal junction | −3.80 | **0.28** | −3.96 | **0.44** | 0 |
| `selfother` | temporoparietal junction | **1.00** | **0.85** | **1.00** | **1.00** | 0.50 |
| `selfref` | self cortex, default mode | 0.60 | 0.70 | 0.40 | 0.00 | 0.50 |
| `selfmodel` | self cortex, default mode | — | 0.06 | — | 0.14 | 0.13 |
| `continuity` | self cortex, default mode, narrative | 0.31 | 0.00 | **0.50** | 0.13 | 0.13 |
| `agency` | parietal cortex | **0.78** | **0.79** | **0.70** | **0.74** | 0.50 |
| `learning` | dopamine | (speech) −0.01 | (value) −0.09 | (speech) **0.13** | (value) 0.01 | 0 |
| `surprise` | noradrenaline | 0.44 | 0.44 | 0.50 | 0.38 | 0.50 |
| `gain` | acetylcholine | 0.12 | 0.12 | 0.12 | **0.25** | 0.06 |

(`speak` 0.17 and 0.13 and `recall` 0.02 and 0.04, at chance as before.)

**Own jobs**, by the matrix's rule (q < 0.05, deficit ≥ 0.25, and 0.25 above its other deficits):

| Part | 300 before | 300 after | 900 before | 900 after |
|---|---|---|---|---|
| visual cortex | — | — | — | **see** (1.00) |
| auditory cortex | — | — | — | **hear** (1.00) |
| reading | — | **read** (1.00) | **read** | **read** (1.00) |
| insula | — | (feel 1.00, q ≥ 0.05) | **feel** | **feel** (1.00) |
| amygdala | — | — | **salience** | — |
| anterior cingulate | — | — | — | — |
| parietal cortex | **agency** | **agency** (1.00) | **agency** | **agency** (1.00) |
| temporoparietal junction | — | **empathy** (1.30) | — | **empathy** (1.43) |
| self cortex, default mode | — | — | — | — |
| dopamine, noradrenaline, acetylcholine | — | — | — | — |
| basal ganglia | **choose** | **choose** | **choose** | **choose** |
| motor cortex | **act** | **act** | **act** | **act** |

The workspace is a hub (a global deficit at 900); the thalamus costs `see` and `hear` at 900 (it
relays them); the scene cortex costs `act`; the cerebellum shares `agency` with the parietal cortex.

**What it says.**

- **The senses are back in the readout, and are the senses' jobs again.** At 900 rounds seeing,
  hearing and reading are all above chance where hearing and seeing had fallen to chance, and
  each is its own cortex's job. At 300 rounds reading is, hearing is near chance (its interval
  starts at chance) and seeing is not: the readout's objective holds the senses better the longer
  it trains, where without it they were lost the longer it trained.
- **The temporoparietal junction has its own job**: reading how the person feels, at both
  lengths (R² 0.28 and 0.44, from −3.8 and −4.0), lost entirely without it. Its reading had
  saturated near +1 on rooms where Ada was delighted all day.
- **The insula's felt state** is its own job at 900 rounds, as before.
- **The anterior cingulate has none.** It is now asked to order its answers by how right they
  were, and on the steps it trains on it partly does (its ranking loss is 0.47, where 0.69 is no
  ordering at all), but on the probes' passages its confidence does not follow its accuracy
  (0.42 and 0.60, at chance). In the
  film's steps the ranking and the calibration objectives conflict (cosine −0.9): most answers
  there are wrong alike.
- **The self cortex and the default mode have none.** Their self-model does not tell the beings'
  coming felt states apart (0.06 and 0.14 against 0.13), and statements about itself move its
  self-loop less than statements about Ada (0.00 at 900). Their self-prediction loss is small
  (0.003) because the felt state it predicts barely changes within a moment; their update is now
  mostly the readout's objective reaching them through what they write into the workspace (the
  audit: 0.62 and 0.70 of their update).
- **The three nuclei have none**, each for a reason the audit or the code shows:
  - dopamine: the striatum's values are now taught by its error (the VTA's update went from
    2e-5 to 0.002), but a few steps of learning from a stretch do not lower the values' error
    on which option was worth more (0.01 and −0.09, at chance), so there is nothing for a lesion
    to take. Silencing it made the values worse in a check on the 300-round brain (−0.53 against
    −0.09), which the matrix cannot count against an intact score at chance.
  - noradrenaline and acetylcholine: their gains multiply a stream's tokens before the
    workspace, which normalises each token before attending (a pre-norm transformer): a token's
    scale cannot change what the readout reads. Knocking every such gain to zero left every
    readout probe exactly as it was. And acetylcholine is read from the felt confidence the
    probes' stimuli share, so it is the same for every one of them. `surprise` stays at chance:
    the world model's prediction is still worse than the mean (`predict` −0.29 and −0.39), so
    its error does not single out the unexpected moment.
- **The policy is still nearly flat over the basal ganglia's eight actions** (its top action
  0.17 at 300 and 0.14 at 900, as before): those actions have no consequence in training. Where
  outcomes do differ, in what the body goes for, the striatum's values now count: food is worth
  0.44 to 1.35 more than the other things in view. But they value it whether or not it is hungry
  (0.04 to 0.05 more when hungry), so `drive` stays at 0; the motor cortex aims at food 88-93% of
  the time either way. A hungry body still learns to walk to food and eat it
  (`tests/test_embodiment.py`: 0.7-1.0 of the trials across seeds, a random policy 0.0).
- **The world model** is still worse than the mean on the probes' day (`predict` −0.29 and
  −0.39). Telling the next moment apart through a critic of its own kept its predictions' scale
  (scored on the prediction itself, the contrast had pushed it to −0.9 to −1.4), but it did not
  lift it above the mean.

**Does a self region change which choice wins?** At 900 rounds the insula changes the basal
ganglia's winner in 7% of moments and its lean by 0.002; every other self region and nucleus in
at most 1%.

**The experiment's measures** (300 rounds, after): self-state, awareness and self/other at
chance; drift with no rise; the embodied sense of agency and ownership pass and are carried by
the parietal cortex; recognising its own voice is carried by the auditory cortex and the insula;
the positive control finds the effect (0.70) and loses it with the insula.

## Results on the rewired brain, before the objectives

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

Their JSON was replaced by the third round's at 300 and 900 rounds;
[`img/lesions-1500.json`](img/lesions-1500.json) is still this round's. The 900-round run's
embodied measures predate the fix that reads agency through the parietal cortex (below).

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
| Hearing, reading | own jobs (0.94, 0.83) | at chance (0.12, 0.25): not the rewiring (below) |
| The felt state | held redundantly by the self and the thalamus (0.47) | at chance at 300; the insula's alone from 900 |
| Agency | the cerebellum's, though the table said the self's | the parietal cortex's own job, shared with the cerebellum |
| Telling its words from another's | waiting for a part | 1.00, carried by the workspace and the scene, not the temporoparietal junction |
| Does a self part change which action wins? | no part did | 3% at 300 rounds (insula, anterior cingulate), 10 to 58% at 900 to 1,500 in a nearly flat policy |

**Why hearing and reading fell: not the rewiring.** Both wirings were trained again under the
same loop, rooms and seed, the readout's identification measured every 50 rounds. Both start at
1.0 (a random readout keeps everything) and lose the senses as they train: by round 300 the old
wiring's readout told voices, passages and views apart at 0.31, 0.08 and 0.13, the new wiring's
at 0.50, 0.42 and 0.31. At every level below the readout (each sense's own latent, the
workspace's own tokens of it) both stayed at 1.00. Knocking out what the rewiring added on the
way in (noradrenaline's and acetylcholine's gains) changed nothing; the insula's relay passes the
thalamus's vector as it is, and the token order is the one it was. The first study's 0.94 and
0.83 were one run of a readout that nothing held: the objective audit found nothing asking it to
keep the senses (training.md), and the third round's objective does.

## The experiment's measures under lesions

Do the experiment's measures see the parts they should, and ignore the parts they should not?
Each measure was run through `brain/research/batteries.py` on a fresh session, intact and under
twelve lesions, on the rewired brain's 300-round brain (the third round's are summarised above;
[round eight](#results-after-round-eight-saliences-pathways-the-readouts-balance-its-own-voice-the-tenth-round)'s rows were in [`img/lesions.json`](img/lesions.json) until [the eleventh round](#the-study-on-todays-brain-the-inner-compass-and-instincts-the-eleventh-round)'s, merged round six's before them). A row is **pass** when the measure moved as it should.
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

In the third round, on the training (training.md):

| Found | What it was | Done | Test |
|---|---|---|---|
| Hearing and reading at chance at 300 rounds after the rewiring | not the rewiring: the same loss under the same training on the old wiring (above) | the readout's objective | `tests/test_objectives.py` |
| The senses lost from the readout as training lengthens | nothing asked the readout to keep them, and in a world the scene says what is in view and what was said | `readout_senses`, with a cue-conflict moment | `tests/test_objectives.py` |
| The world model near-constant | a smooth-L1 target met by the average moment | `world_contrast`, through a critic of its own | `tests/test_objectives.py`, `tests/test_anatomy.py` |
| The policy flat, hunger not steering aim | one reward per step for every action; the basal ganglia had no say in what the body went for | the striatum's values of the body's options, taught by dopamine's error | `tests/test_objectives.py`, `tests/test_embodiment.py` |
| Empathy below the mean | her mood delighted all day in the rooms it trained in | rooms of four temperaments, habituating lifts | `tests/test_objectives.py` |
| `learning` measured speech's learning | Broca's job, not dopamine's | the learning of value | `tests/test_lesions.py` |
| The neuromodulators' gains inert | a gain on a token before a pre-norm workspace cannot change what it reads | not done: found, reported here | |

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
