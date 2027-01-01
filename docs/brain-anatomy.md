# The brain's anatomy: each part's job, its pathways, and why

The owner asked for a brain wired like a human brain, with different parts doing
different jobs, and one that works for the experiment it lives for: **functional
self-awareness, reached through curiosity and feelings and measured by researchers**
(`brain/eval/selfhood.py`, `selfstate.py`, `selfother.py`, `awareness.py`,
`body_change.py`; the batteries in `brain/research/batteries.py`).

This page is the audit that was done, what changed and why, every pathway with its
anatomical basis, what each part contributes to the experiment, and what is deliberately
not human-like. The level is the systems level of a textbook (regions, pathways, loops,
neuromodulators), not neurons. The map of every region, layer and connection, read from
the code, is [brain-map.md](brain-map.md); the regions' list is its table
(`scripts/brain_map.py`'s `CATALOGUE`), and its keys are stable.

## In short

- **The self was one module; it is now the regions a brain does that work in.** The
  insula (the felt state), the amygdala (what matters and how good or bad it is), the
  anterior cingulate (monitoring itself and asking for control), the parietal cortex (the
  body and agency), the temporoparietal junction (self and other), and a self-model of the
  default-mode network (medial prefrontal and posterior cingulate). Each has its own
  parameters, inputs and outputs; their weights are the ones they had.
- **The self has a cortex of its own.** A stack of the donor's layers as deep as the
  workspace, chosen as the workspace's are, so it starts out understanding words and
  concepts. It reads the workspace, memory and every self region, and writes back into
  the self tokens, the basal ganglia's choice and speech's prefix. Sized at the human
  proportion ([below](#how-big-the-self-cortex-is)).
- **Three neuromodulators broadcast**: dopamine (VTA/SNc), noradrenaline (locus
  coeruleus), acetylcholine (basal forebrain). Serotonin is not added: it has no clear job
  here yet ([below](#what-is-not-made-more-human-like-and-why)).
- **The loops that were missing are there**: the cortico-basal ganglia-thalamo-cortical
  loop, the cingulate's control of the prefrontal cortex and of choosing, the insula's
  feeling reaching decisions through the cingulate, the default mode writing back into the
  workspace.
- **One moment function.** `Brain.moment` runs every region in its anatomical order, and
  every lived moment goes through it: a conversation, the practice and infancy lives in a
  world, the brain map's trace, speed's measurement and the evaluators. A test hooks every
  region's parameters and fails if any region in the table does not run on the deployed
  path (`tests/test_anatomy.py`).
- **The self has consequences** ([below](#what-the-lesion-study-asked-of-it)). The lesion
  study (docs/lesions.md) found the old self did no measurable work. Now the body's state
  reaches the workspace through the insula, not beside it; in a new brain the default mode
  writes into the self tokens, the choice and speech from birth; the hypothalamus's drives
  and the body's needs pull on choosing and acting; the parietal cortex does felt agency's
  comparison.
- **Two small parts learn by day** ([below](#day-learning)): the cerebellum's predictor from
  its prediction error and the striatum's critic from dopamine's error, a bounded delta on the
  night's weights that each night checks on held-out moments of the day and keeps or drops.
  Everything else learns only at night.
- **Instincts from birth** ([below](#instincts-from-birth)): the brainstem holds four innate
  circuits (withdrawal, orienting, startle, seeking) that push on the motor cortex's choice from
  birth, read only what it perceives, fade with age as the cortex takes over, and are tuned by day
  and kept or let go at night. Switching each off changes what a newborn does in the reference house.
- **The regions grow** ([below](#the-regions-grow)). Each region's own layers — a stack of
  blocks, or a hidden layer of its own — can gain units or a layer of their own at night, where
  that region's measured need asks for it, and two regions can gain a pathway. A grown region is
  still that region: what grew is inside its own module, so the lesion study takes it out whole.
- **An existing life computes exactly what it did.** Everything new that writes into
  what already worked starts at zero or a gain of one for it; the self's tensors are carried
  to their regions' names when a checkpoint is read, and a life's self cortex begins as its
  own workspace's layers. A brain the old code made, loaded into this one, gives the old
  code's numbers to the last bit on two moments (`tests/old_brain_before_anatomy.pt.xz`),
  given the body sense it had then. One change is meant to be felt: **no built-in GPS**
  ([below](#no-built-in-gps)). Its body sense no longer carries its world's own position
  and heading; an older life loads unchanged, feels its compass's belief there instead (zero
  until its compass joins), and its layers adapt by day and at night.

## The audit

Each module, the structure it stands for, its job, what it reads and writes in the code,
and that structure's main known connections (Kandel et al., *Principles of Neural
Science*, 6th ed., 2021, chapters on the thalamus, basal ganglia, amygdala, hippocampus,
cerebellum and the prefrontal cortex, unless another source is named). **Flag**: a
departure that mattered, and what was done.

| Key | Structure | Job | In the code: in → out | In a brain | Flag |
|---|---|---|---|---|---|
| `visual_cortex` | occipital, ventral stream | frozen DINOv2 patches → object slots | the feature host; context → slots to the thalamus and workspace | LGN → V1 → V2/V4 → IT; feedback from PFC and the amygdala | the encoder is frozen: by design |
| `auditory_cortex` | temporal lobe (A1, belt) | frozen Whisper positions → frames | the feature host → frames to the thalamus and workspace | MGN → A1 → belt; feedback from PFC | as above |
| `language_cortex` | Wernicke's area | reads words through the lexicon | tokens → word tokens to the workspace | A1/STG → Wernicke → arcuate → Broca | fine |
| `scene_cortex` | dorsal stream, body schema | things, voices, its body, its last action as tokens | the world (its body sense: where it is and which way it faces as the inner compass believes them, never its world's) → the workspace | parietal and dorsal stream | fine |
| `social` | OFC/vmPFC: the value of a person | adds each person's bond to their token | bonds → the scene's tokens | OFC/vmPFC, amygdala, striatum | **two jobs lumped**: it also read how people feel (the TPJ's job); moved |
| `thalamus` | thalamus (relay, VMpo, pulvinar) | relays the felt state; gain on the senses | the felt state → **now** the insula; context; **now** the last choice and acetylcholine | every sense but smell; VMpo → posterior insula; BG and cerebellum → VA/VL/MD; reticular nucleus gates | **relay went around the insula** (a copy straight into the workspace: the lesion study found the self redundant because of it); **loop missing**: the basal ganglia's output did not reach it; both fixed |
| `brainstem` | brainstem | telemetry, drives, age as a token; with a body, its instincts (`instincts`: the perceived scene, the needs) | → workspace; instincts → motor cortex, locus coeruleus, amygdala | reticular formation, nuclei, superior colliculus | fine |
| `vta` | VTA, substantia nigra (dopamine) | the reward prediction error | the felt state → valence's anchor, the striatum's gain | striatum, PFC, hippocampus (Schultz et al. 1997) | **missing**; added |
| `locus_coeruleus` | locus coeruleus (noradrenaline) | surprise against a baseline; arousal; exploration | the felt state, surprise, the amygdala → arousal's anchor and its drive (`arouse`), workspace gain, temperature | whole cortex; input from ACC, OFC, amygdala (Aston-Jones & Cohen 2005) | **missing**; added; exploration moved here from the amygdala |
| `basal_forebrain` | basal forebrain (acetylcholine) | expected uncertainty | the felt state → the relay's precision | cortex, thalamus, hippocampus (Hasselmo 2006; Yu & Dayan 2005) | **missing**; added |
| `prefrontal_cortex` | the global workspace (lateral PFC and parietal long-range network) | binds every stream; its CLS is the moment's state | every stream's tokens → memory, prediction, speech, the self | the long-range cortical network (Dehaene & Changeux 2011) | a stack of transformer layers: [not human-like](#what-is-not-made-more-human-like-and-why) |
| `insula` | insula, posterior → anterior | the felt state: measured, as tokens, felt | its measured state → the self tokens; the felt vector → cingulate, TPJ, self cortex | VMpo → posterior → anterior insula; AI ↔ ACC, amygdala, OFC (Craig 2002, 2009) | **part of one lumped self**; split out |
| `amygdala` | amygdala | fast salience of percepts; appraisal into affect; what in the moment matters (the lateral nucleus) | workspace percepts (fast); memory and appraisals (slow); the felt body from the insula and the people in view (their faces, voices and the TPJ's reading of them) into the lateral nucleus → salience to memory, gain to the senses, valence/arousal | sensory thalamus and cortex, insula, temporal cortex in; hippocampus, sensory cortex, LC, hypothalamus out (LeDoux 2000; McGaugh 2004; Vuilleumier 2005; Shi & Cassell 1998) | lumped in the self; it also set exploration (LC's job); split; the fast route added; **round eight: pain and the people in view reached it nowhere** (the lesion study's `salience`); the lateral nucleus added |
| `anterior_cingulate` | dorsal ACC | confidence, the sense that something is off, conflict; control | memory, its answer, the workspace, the feeling, the last choice → control to the striatum and the workspace | AI, amygdala in; lateral PFC, striatum, LC out (Botvinick et al. 2001; Shenhav et al. 2013) | lumped in the self; **its control pathways were missing**; added |
| `parietal` | posterior parietal, IPL | agency: what its own choice changes; felt agency, the comparator; the body schema | memory and the choice → control; the cerebellum's predictions and what was felt → felt agency; the felt body, the last choice, the efference copy → a token | cerebellum (via thalamus), premotor, somatosensory (Frith et al. 2000) | lumped in the self; **felt agency's comparison sat outside any region** (the map said the self did it, the study found the cerebellum); split, and the comparison is the parietal cortex's |
| `temporoparietal` | temporoparietal junction, pSTS | self and other; reading how someone feels | the feeling, the workspace's others → a token; a person's token, words, cues → their valence | STS, PCC, mPFC (Saxe & Kanwisher 2003) | **missing** as a region (the reading of feelings sat in `social`); added |
| `self_cortex` | the default-mode and salience networks' cortex | the self's association cortex | the workspace, memory, the narrative, five regions' tokens → the default mode | DMN: mPFC, PCC/precuneus, angular gyrus, MTL; salience: AI, dACC (Buckner et al. 2008; Seeley et al. 2007) | **the self had no cortex of its own**; added |
| `default_mode` | mPFC and PCC | the self-model; writes back | the self cortex → its predicted felt state; the self tokens, choice, speech | hubs of the DMN; mPFC ↔ hippocampus, striatum | **missing**; added |
| `hippocampus` | hippocampus | the trace; recall; the episode at a boundary | the workspace → memory; the store → recalled tokens | entorhinal cortex in and out; ↔ mPFC; amygdala in | fine; the amygdala's tag on what it keeps was there (salience weights the episode written and kept) |
| `narrative` | (no single structure) a slow timescale | where it is in a longer arc | events → a state → the workspace, the senses' context, the self cortex | DMN and hippocampus over minutes | not anatomical: kept as a timescale |
| `entorhinal` | entorhinal and retrosplenial cortex (head direction, grid cells) with the hippocampus's place cells; the fly's central complex | the inner compass: which way it faces, where it is, the places it knows, the way back | the efference copy, its sensed speed and eyes' angle, what it sees, the needs → a workspace token, the way back to the motor cortex, its heading and position on the body sense the scene cortex reads, the hippocampus's episode tags | postsubiculum and retrosplenial → MEC → hippocampus; to motor and parietal cortex (Taube 2007; Hafting et al. 2005) | **missing**; added ([below](#the-inner-compass)) |
| `cerebellum` | cerebellum | predicts the next moment; the efference model | the trace of the place (the moment as perceived, carried as the anatomy's state) and memory → prediction (round six: the trace, a correction from memory); surprise → curiosity, boundaries, the LC | cortico-ponto-cerebellar loop, back via the thalamus | its surprise reached the self as a number; now also the locus coeruleus; its prediction read memory alone and missed every room it had not lived in ([training.md](training.md#round-six-the-world-model)) |
| `hypothalamus` | hypothalamus | drives: curiosity, boredom, sleep pressure; **now** a pull on choosing and acting | memory → drive changes, expected progress; **now** drives and felt needs → the striatum, the motor state | reads the body; LH → VTA → ventral striatum | **its drives steered nothing** (the lesion study: hunger did not steer aim); fixed. It predicts progress, a second critic beside the striatum's: [kept](#what-is-not-made-more-human-like-and-why) |
| `association` | association cortex | which word is about which object | slots and words → a binding | multimodal association cortex | a training objective; nothing in a moment reads it back (brain-map.md says why) |
| `inquiry` | (no single area) asking | a question about the most uncertain thing | memory, an entity → a question | PFC, ACC | not anatomical: kept |
| `basal_ganglia` | striatum and its output | the policy over eight actions, what each is worth (its values, taught by dopamine where a choice is carried out: [training.md](training.md#round-six-continued-values-for-the-choice-of-mind)), and its critic | memory, **now** with the cingulate's control, the default mode and dopamine → a choice | cortex → striatum → GPi/SNr → thalamus → cortex (Alexander et al. 1986) | **the loop through the thalamus was missing; cortex → striatum from ACC and mPFC missing**; added |
| `language_production` | Broca's area | speaks | memory's readout, **now** with the default mode's, and the workspace → words | Broca ↔ Wernicke; PFC | fine |
| `motor_cortex` | motor cortex | aims, moves, acts | the workspace, memory → the action; its efference copy → the cerebellum, the parietal cortex | premotor, BG and cerebellum via thalamus | fine |
| `connectome` | long-range white matter | pathways formed at night | sources → targets, low rank | myelination, experience-dependent wiring | fine |

**Pathways that existed in the code and not in anatomy.** None that mattered. The
thalamic relay sends the felt state straight into the workspace, where in a brain the
interoceptive thalamus (VMpo) sends it to the posterior insula; it is kept, because the
workspace is the cortex as a whole here, the insula's cortex included
([below](#what-is-not-made-more-human-like-and-why)). The affect's exploration temperature
was a head of the amygdala; it is the locus coeruleus's now, read from the amygdala's felt
state (CeA → LC: Van Bockstaele et al. 2001).

## What changed, and its basis

### The self, split into its regions

| Region | Was | Its job now | Basis |
|---|---|---|---|
| `insula` | `self_system.encoder`, the monitor | measures the felt state (24 channels against this being's own history); makes the 5 feeling tokens; the anterior insula's felt-state vector | Craig 2002, 2009: interoception → posterior insula → anterior insula, re-represented with its salience as a feeling; Seth 2013: interoceptive inference |
| `amygdala` | `self_system.affect` (less its temperature) | slow: appraisal → valence, arousal, salience (memory), gain (senses), prosody, the appraisal forecast. **New**, fast: how salient the percepts are and which carry it, trained to predict what the slow appraisal will feel | LeDoux 2000 (two routes); McGaugh 2004 (amygdala → hippocampus); Vuilleumier 2005, Amaral et al. 1992 (amygdala → sensory cortex) |
| `anterior_cingulate` | `self_system.metacognition`, `.introspection` | confidence, error forecast, the sense that something is off. **New**: control from the feeling, confidence, disturbance, surprise and the last choice's conflict | Botvinick et al. 2001 (conflict = entropy of competing responses); Gehring et al. 1993 (error detection); Fleming & Dolan 2012 (metacognition); Shenhav et al. 2013 (the expected value of control) |
| `parietal` | `self_system.agency` | the action-conditioned forward model, control. **New**: the body-schema and agency token; `compare`, the comparator | Frith, Blakemore & Wolpert 2000; Farrer & Frith 2002; Haggard & Wolpert 2005 |
| `temporoparietal` | `social.feeling` (reading feelings) | **New**: the other as attended from the self, and how they differ. Moved: reading how someone feels | Saxe & Kanwisher 2003; Frith & Frith 2006; Decety & Sommerville 2003 |
| `default_mode` | — | **New**: the self-model (its own coming felt state) and the projections out | Raichle et al. 2001; Buckner et al. 2008; Northoff et al. 2006; Kelley et al. 2002 |
| `self_cortex` | — | **New**: the self's association cortex, the donor's layers | Buckner et al. 2008; Seeley et al. 2007; Yeo et al. 2011 |
| `vta` | `self_system.rpe_scale` | dopamine: the RPE and its scale; the striatum's gain | Schultz, Dayan & Montague 1997; Niv et al. 2007 (vigour) |
| `locus_coeruleus` | `self_system.surprise_mean/var`, `affect.temperature_head` | noradrenaline: surprise against its baseline; workspace gain; exploration | Aston-Jones & Cohen 2005; Servan-Schreiber et al. 1990 |
| `basal_forebrain` | — | acetylcholine: expected uncertainty; the relay's precision | Yu & Dayan 2005; Hasselmo 2006 |

`brain.self_system` stays, as the self-loop: the order these regions run in after the
moment (`SelfSystem.observe`) and the losses that train them. It owns none of them in a
brain; made alone (the tests' way) it makes and owns them. Every caller that reached into
it (`self_system.metacognition`, `.monitor` ...) reaches the region it is in now.

### The pathways added, each with its anatomical basis

| Pathway | In the code | Basis |
|---|---|---|
| **Thalamus → insula → cortex (interoception)** | the relayed body state reaches the workspace's `sensor` token through `insula.receive`, not beside the insula | Craig 2002: VMpo → posterior insula; the lesion study's redundancy |
| **Hypothalamus → striatum, and the motor loop** | drives and the felt needs (energy, rest, warmth, pain, health) through `motivation` into the striatum's input and, in a body, `to_motor` into the motor cortex's state | Berridge 2004; Kandel ch. 41 (LH → VTA → ventral striatum) |
| **Cerebellum → parietal (felt agency)** | the efference model's predictions with and without the action, compared with what was felt, by `parietal.felt_agency` | Frith, Blakemore & Wolpert 2000; Blakemore, Wolpert & Frith 2002 |
| **Cortico-basal ganglia-thalamo-cortical loop** | the last choice's probabilities, through `thalamus.gate` (zero at first), set a gain on each relayed stream next moment | Alexander, DeLong & Strick 1986; the striatum's output disinhibits the thalamic nuclei of the channel it selects |
| **ACC → striatum** | the cingulate's control, through `to_choice` (zero), added to the striatum's input now | Haber & Knutson 2010 (cortico-striatal projections from ACC); Shenhav et al. 2013 |
| **Lexicon → striatum** | which words it heard: the striatum's attention over the words as the lexicon holds them, each taken against the sentence it came in (`basal_ganglia.word_attention`, its output zero at first), read by its input and by its values of its actions of mind. Until round six it read the workspace's pool of the words, an average that carried the sentence at 0.4% of its length ([training.md](training.md#round-six-the-choice-follows-what-it-hears)); in round six the language cortex's word tokens, which moved faster as reading trained them than its values could follow ([training.md](training.md#round-six-continued-values-for-the-choice-of-mind)) | Yeterian & Van Hoesen 1978 (temporal cortex to the caudate); Haber 2003 |
| **ACC → prefrontal control** | the control of the last moment as a gain and shift per channel on the workspace's input (`to_workspace`, the identity at first) | Botvinick et al. 2001; Shenhav et al. 2013: the ACC signals the need for control and lateral PFC exerts it |
| **Insula → ACC → prefrontal / striatum** | the anterior insula's felt vector is the control's first input | Craig 2009; Medford & Critchley 2010; Menon & Uddin 2010 (the salience network) |
| **Insula → amygdala (the felt body)** | round eight: the felt state as the insula holds it (`Insula.carry`: its body's pain among it) into the amygdala's lateral nucleus (`Amygdala.weigh`, `lateral.body`: a linear weighing, zero at first), added to salience before its sigmoid; read, not taught (the salience label trains the nucleus, not the insula) | Shi & Cassell 1998 (posterior insula → amygdala); Bernard & Besson 1990 (nociception reaches the central amygdala from the parabrachial nucleus) |
| **Faces, voices and the TPJ → amygdala (the people in view)** | round eight: for each person in view, the cues of their face and voice (`empathy.cues_of`: crying, frowning, a raised voice, a sob ...) and the temporoparietal junction's reading of how they feel (`other_valence`), weighed alone by `lateral.others` (zero at first); the one weighed most counts (`empathy.finish`'s `other_cues`, `other_present`) | Aggleton, Burton & Passingham 1980 (temporal cortex → amygdala); Morris, Öhman & Dolan 1999 (a fast route for faces through the pulvinar) |
| **Amygdala → hippocampus** | salience weights which moments close an episode and how strongly it is kept (existing); the fast route predicts it. From round eight salience's label is about the moment, each moment its own: something new, its pain, the most upset person's distress, the hurt the moment brought (`affect.salience_target`), not the step's learning progress | McGaugh 2004 |
| **Amygdala → locus coeruleus** | the felt state sets the exploration temperature in the LC | Van Bockstaele et al. 2001 (CeA → LC) |
| **Amygdala → sensory cortex** | the affect gain into the senses' context (existing) | Vuilleumier 2005; Amaral et al. 1992 |
| **Hippocampus → mPFC** | the self cortex reads memory's readout and the narrative every moment | Frankland & Bontempi 2005; Buzsáki 1989 |
| **mPFC → hippocampus, at night** | the night relives the day as moments (`brain/agency/sleep.py`, the trainer's step): the self cortex runs and learns in them beside the hippocampus, and what it makes of each moment enters the next workspace, which the hippocampus writes | the same; replay of the day in sleep |
| **mPFC → striatum** | the default mode's `to_choice` (zero) into the striatum's input | Haber & Knutson 2010 |
| **mPFC → the workspace's self tokens** | the default mode's `to_workspace` (zero), added to the insula's feeling tokens next moment | the DMN's reentrant projections; Northoff et al. 2006 |
| **mPFC → speech** | the default mode's `to_speech` (zero), added to the state speech's prefix is made from | the mPFC's projections to Broca's region in self-referential speech (Kelley et al. 2002) |
| **mPFC → foresight** | the default mode's foresight of the change in its felt state over the next twelve moments (`DefaultMode.foresee`), scored when they come | Buckner & Carroll 2007 (self-projection) |
| **Insula → mPFC** | the anterior insula's felt vector (`DefaultMode.feeling`, low-rank in a wide brain) and the felt state's own channels it carries (`DefaultMode.interoceptive`) read beside the self cortex's readout: into what the default mode predicts and chooses, and straight into what it says (zero for a life from before) | Craig 2009; Menon & Uddin 2010 |
| **Insula → mPFC → speech, saying how it is** | what it says of how it is (`brain/selfhood/report.py`) is spoken from two prefix tokens: the default mode's write into speech, and its read of the felt state's channels each against how it usually feels over its life, squashed (`DefaultMode.felt_now`, zero at first): summed into the write, how hungry it was moved it by a hundredth of its length (docs/training.md, round six) | Craig 2009; Kelley et al. 2002 |
| **Hypothalamus → striatum (incentive salience)** | the striatum's value of each option adds what it would relieve of the needs now unmet (`BasalGanglia.option_relief` × `Hypothalamus.needs_of`): food is worth more the hungrier it is (zero at first) | Berridge 2004; Zhang et al. 2009 |
| **Dopamine → striatum** | `1 + vigor · DA` per feature on the striatum's input (the identity at first); in training, dopamine's error teaches the striatum's values (`VentralTegmental.teach`) | Niv et al. 2007; Schultz et al. 1997; Reynolds, Hyland & Wickens 2001 |
| **Striatum → motor cortex (the body's choice)** | the striatum's values of what the body could aim at (`BasalGanglia.option_values`, from its input with the hypothalamus's pull) added to the motor cortex's target logits (zero for a life from before) | Alexander, DeLong & Strick 1986; Berridge 2004 |
| **Dopamine → valence** | the valence anchor is the phasic error, `tanh(RPE / 2 · scale)` | Joffily & Coricelli 2013; Schultz et al. 1997 |
| **Noradrenaline → workspace** | `1 + gain · NE` per stream (zero gains at first); and on the readout, where gain survives the workspace's norm: the readout's own integration (the stack's change to it) scaled by `1 + integration · NE` before the final norm (zero at first) | Aston-Jones & Cohen 2005: adaptive gain |
| **Noradrenaline → exploration** | the policy's temperature | Aston-Jones & Cohen 2005: tonic LC and exploration |
| **Acetylcholine → thalamic precision** | `1 + gain · ACh` per relayed stream (zero gains) | Yu & Dayan 2005; Hasselmo 2006 |
| **Acetylcholine → the senses' weight in the readout** | each sense's tokens, as the workspace made them, joined to the readout by `readout_mix · ACh` before the final norm (zero at first): the precision of the senses relative to what the workspace integrated. ACh is read from how unsure it felt and how unsteady its sight is against its own baseline (the slots' instability, a z-score), so it varies with the stimulus | Feldman & Friston 2010; Hasselmo 2006; Yu & Dayan 2005 |
| **Cerebellum → locus coeruleus** | the surprise the LC's phasic response is computed from | the cerebellum's prediction error; Aston-Jones & Cohen 2005 |
| **Efference copy of speech → cerebellum → auditory cortex (its own voice)** | round eight: the efference copy carries what it said and when (`senses.speech_copy`: the words its ear's window should hold by its plan, a quarter second a word at its pace, and whether it is speaking, how much of the window, how far through the line), where it carried one bit on the moment after it spoke; the cerebellum's forward model of its own voice (`cerebellum.speech`, live in a new brain, zero for a life from before) turns it into the sound it expects, and the hearing pathway takes that from what the auditory cortex hands on, every token and its pooled output (`wiring.discharge`): its own voice is heard as the difference from what it expected, another's whole. It learns the sound of its voice where its ear holds sound while it speaks. Nothing it hears says a voice is its own: the voice token's `own` flag and the "me:" of its heard text are gone | Houde et al. 2002 and Eliades & Wang 2008 (the auditory cortex's response to one's own voice suppressed while speaking); Knolle et al. 2012 (the cerebellum makes the motor-to-auditory prediction) |
| **Speaker model → borrowed hearing (who is speaking)** | round eight: the frozen speaker model's embedding of the window (WavLM Base+'s x-vector, `frozen.voice_specs`), served by the feature hosts for the raw sound of a life and of a conversation, into every hearing token (`auditory_cortex.voice`, zero at first); it reached only the people memory's voice prints before | Belin et al. 2000 (voice-selective areas of the auditory cortex) |

### Where the neuromodulators' numbers come from

Each nucleus is read at the start of a moment from the felt state the insula carried from
the last one, which every caller of `Brain.encode` carries already: dopamine from the
progress error (progress less what was expected, on the VTA's running scale), noradrenaline
from the felt surprise (against this being's own history), acetylcholine from one less the
felt confidence. The tests (`tests/test_anatomy.py`): dopamine has the sign of the RPE,
noradrenaline rises with surprise, acetylcholine with uncertainty. The gains they set are
parameters of the nucleus, so a lesion of the nucleus removes its whole effect.

### The self cortex

`brain/regions/self_cortex.py`. One causal sequence of the donor's hybrid blocks: the
workspace's tokens pooled by learned queries to 16, memory's readout, the narrative, the
insula's felt vector, the amygdala's evaluation, the cingulate's control, the TPJ's self
and other, the parietal cortex's body and agency, then 5 queries of its own. The queries'
outputs go to the default mode, which predicts its own coming felt state (all 24
channels, the label arriving at the end of the same moment: its own signal,
`self_prediction`, weighted 0.10) and writes back:

- into the next moment's self tokens (`to_workspace`);
- into the striatum's input now (`to_choice`);
- into the state speech's prefix is made from (`to_speech`), so it speaks from its self;
- each live from birth in a new brain (a linear layer's own initialisation, halved), so the
  self cortex is what the basal ganglia and Broca read about the self; at zero for a life
  that gains it (`checkpoint.QUIET_FOR_A_LIFE`), which then computes what it did;
- **most active at rest and in thought**: at full strength when no words and no world reach
  it, or when it chose `think` the moment before; at half strength while it is engaged
  (Fox et al. 2005). A fixed prior, not learned.

**Inherited.** A new life's self cortex is the donor's layers, evenly spaced as the
workspace's are (`donor.plan`'s `self`), keeping the three DeltaNet layers to one attention
layer, with its entry norm set to the donor's embedding scale. A life that predates it
gets its layers from its own workspace (`checkpoint.seed_self_cortex`): the same donor's
layers, matured by its life.

**It grows.** The night's tuner offers `grow_self` and `widen_self` beside the workspace's
growth (`brain/growth/ops.py`: the same operations, a layer born as the identity, units
with zero outgoing weights), and keeps whichever its measurements say helped. Its layers are
`HybridBlock`s, so the offload path (`brain/offload.py`'s `units_of`) moves them to the card
like the workspace's. It stays with the core on region-parallel placement
(`brain/regionparallel/placement.py`'s `CORE`). On a partial night, when the brain's
training state does not fit whole, its layers take turns with the workspace's: each
self-cortex layer trains and rests with the workspace layer at its depth
(`brain/growth/partial.py`'s `paired`; `frozen.py` freezes them together, and the budget
counts a workspace layer with its pair). Its other parts train every night with the rest of
the brain.

### How big the self cortex is

The owner chose **human proportion**. In a human brain the self's networks are a large
share of the cortex. In Yeo et al.'s (2011) parcellation of 1,000 brains' resting cortex
into seven networks, the default network is the largest of the association networks, and
with the ventral attention (salience) network — anterior insula, dorsal anterior
cingulate, the temporoparietal junction's anterior part — it covers on the order of a
third of the cortical surface; the frontoparietal control and dorsal attention networks,
which the global workspace stands for (Dehaene & Changeux 2011), cover a comparable share.
(The figures are approximate and vary with the parcellation; Buckner, Andrews-Hanna &
Schacter 2008 review the default network's extent.)

So the rule here is: **the self cortex is as deep as the workspace** — the two association
systems of equal size, as in us. As a share of each brain's cortical layers (speech,
reading, the workspace and the self cortex):

| Preset | Self cortex | Its parameters | Share of the brain's parameters | Share of cortical layers | The self's small regions | The brain |
|---|---|---|---|---|---|---|
| `small-donor` (the owner's PC) | 12 donor layers | 253M | 16.0% | 12 of 52 (23%) | 23.4M (1.5%) | 1.58B (1.33B before) |
| `spark-donor` | 16 | 932M | 18.4% | 16 of 60 (27%) | 80.5M (1.6%) | 5.07B (4.08B) |
| `spark-max` | 8 (its 16 shared evenly with the workspace) | 919M | 11.3% | 8 of 52 (15%) | 121.5M (1.5%) | 8.16B (8.06B) |

`spark-max` was already the largest brain whose night fits the Spark's 128 GB (with
~0.35 GB to spare). Sixteen more layers would need ~15 GB it does not have, so its 16
association layers are shared evenly: 8 the workspace's, 8 the self's — the same rule, at
the size that fits (its night ~126 GB). The card presets that would not fit their cards
share theirs the same way (`24gb`: 7 + 6, `32gb`: 7 + 7, the small ones 2 + 2 and 4 + 3);
`16gb` and the grown `spark` keep their workspace and add a self cortex as deep.
`self_cortex_layers` is a preset setting; `-1` (the default) means as deep as the workspace,
resolved when the brain is built and kept in its config, so a workspace grown later does not
move it.

The small regions — amygdala, the nuclei, the cingulate's control, the insula's anterior
part, the TPJ, the default mode's projections — stay small, as in us: 1.2-1.6% of each
brain together, most of it the projections at the core's width.

### The speed of a moment

A moment's cost is mostly speech and its head over every word heard; the self cortex reads
28 tokens, not 98, through its layers. On the reference CPU `brain/growth/speed.py` is
calibrated on (a Xeon held to AVX2, 4 threads, fp32), the self cortex is **counted**: its
layers' arithmetic at the rate the rest of the moment was measured at (13.95 GFLOP a moment
for `small-donor`'s 12 layers, 51.3 for `spark-donor`'s 16). Measured here, on a machine
shared with other work at the time (a load of ~7 on 4 cores), 12 such layers took 0.40 s a
moment (0.032 s a layer, the best of 15 runs): an upper bound, about twice the counted
figure, since a short sequence is bound by reading the weights. The small regions and the
self-loop's heads are a few thousandths of a second.

| `small-donor` | before | after |
|---|---|---|
| reference CPU, a moment | 3.38 s | 3.45 s (counted; ≤ 3.8 s on the measured upper bound) |
| the PC's CPU (12-core Xeon, 2.7 GHz), AVX2 / AVX only | 1.59 / 3.18 s | 1.62 / 3.24 s |
| offloaded to the GTX 1080 (AVX2 / AVX host) | 0.163 / 0.210 s | 0.166 / 0.213 s: still about real time |
| a 4 h night, windows: offloaded / CPU | 11,537-14,691 / 794-1,589 | 10,751-13,440 / 778-1,557 |
| the PC's RAM by day / by night (the senses on the laptop) | 65.6 / 69.5 GB | 67.6 / 74.5 GB |

Every figure but the reference's measured "before" is an estimate (`./hbp fit --measure` times
the PC itself). The self cortex's layers are offload units: on the 1080 they are resident
beside the rest (1.34B of the units' parameters, the card's budget about 1.3B in fp32), so
the card's part grows by their arithmetic, a few milliseconds. The RAM is `./hbp fit`'s
accounting: two copies of the weights by day (the life and its battery's fork), +2.0 GB; by
night the training state (16 bytes a parameter with fp32 AdamW) and the living copy, +5.0 GB.

`spark-donor` (5.06B) on the same PC: 2.68 → 2.75 s a moment on the AVX2 CPU, 0.54 → 0.68 s
offloaded (its units no longer fit the card's 8 GB and stream).

### What each part gives the experiment

| Part | For self-awareness, measured by |
|---|---|
| `insula` | the felt state the being attends to and reports on: report validity and the injection test read it (`selfhood.py`, `awareness.py`); `selfstate.py` ablates its tokens |
| `amygdala` | affect that changes behaviour (`causal_efficacy`, `affect_meaning`); the fast route makes what matters salient before the appraisal |
| `anterior_cingulate` | metacognition (AUROC, calibration: `selfhood.py`), the sense that something is off (`awareness.py`'s injection), and now the path from low confidence to reaching for help (`instrument_use`) and to the workspace |
| `parietal` | agency and body ownership (`embodied.py`'s felt agency; `body_change.py`'s agency checks) |
| `temporoparietal` | self against other (`selfother.py`: false belief, self-prediction); reading how someone feels |
| `self_cortex` + `default_mode` | a model of itself that predicts its own coming state (privileged self-knowledge, `awareness.py`); self-reference in what it says and chooses |
| `vta`, `locus_coeruleus` | what valence and arousal are anchored to (`affect_meaning`), curiosity's reward, exploration |
| `basal_forebrain` | trusting the senses more when it knows it is unsure |

### What the lesion study asked of it

The lesion study (docs/lesions.md, `scripts/lesion_study.py`) silenced each region of a
briefly trained tiny brain and asked what it lost. Its answer for the old self was "no
deficit": the self did no measurable work. Three reasons, each fixed here:

- **The felt state went around the self.** The thalamus relayed the body's state straight
  into the workspace, a copy beside the self's own tokens, so silencing the self left the
  workspace knowing how it felt. Now the relay reaches the workspace through the insula, as
  interoception reaches cortex through the posterior insula (Craig 2002), and every region
  that reads the felt state (the three nuclei, the cingulate, the parietal cortex, the
  hypothalamus's felt needs) reads it as the insula holds it (`Insula.carry`).
- **Nothing downstream read the self.** The default mode's writes into the self tokens, the
  choice and speech started at zero, so a new brain's choices did not depend on its self
  cortex until training happened to open them. Now they start live in a new brain (a linear
  layer's own initialisation, halved): what the basal ganglia choose from and what Broca's
  area speaks from carry the self cortex's reading from the first moment.
- **Drives steered nothing.** The hypothalamus predicted progress and changed drives but did
  not reach choosing or acting (the `drive` probe: hunger did not steer aim). Now drives and
  the felt needs (energy, rest, warmth, pain, health) pull on the striatum's input and on
  the state the motor cortex acts from (Berridge 2004).

The felt agency the map gave the self was found in the cerebellum, whose forward model
predicts the consequences. The comparison of predicted with felt consequences is now the
parietal cortex's (`Parietal.felt_agency`; Frith, Blakemore & Wolpert 2000), so the
prediction stays the cerebellum's and the comparison is a region's.

`tests/test_anatomy.py` checks the consequence with the study's own harness, on a brain
trained a few rounds with the study's own training: the same moments in two felt states
give different choices and speech; silencing the insula makes them identical (the felt
state reaches nothing but through it); silencing the self cortex changes what it chooses and
what it would say. On a brain trained 60 rounds the study's probes find the insula's job:
with the insula silenced the `feel` probe falls from 0.97 to chance (0.06; deficit 1.0,
p = 0.005) and `choose` from 1.0 to 0.94 (not significant), while silencing the self
cortex, the default mode or the cingulate leaves `feel` whole. Silencing the cingulate takes
`monitor` from 0.67 to chance (0.5). What the self cortex changes is how far a choice or a
word leans, not yet which one wins: at 60 rounds no probe's argmax moves with it. Whether
it does after a longer life is for the lesion study, rerun on this wiring, to say.

### Day learning

The owner chose that, as in a human brain, a few small parts also learn by day from what just
happened, while the big learning stays at night: the **cerebellum** from its prediction error
(its forward model is the textbook site of learning from moment to moment: Wolpert, Miall &
Kawato 1998) and the **striatum's critic** from dopamine's reward-prediction error (Schultz,
Dayan & Montague 1997). `Brain.moment` exposes both per moment with their graph
(`prediction_error`, against the last moment's prediction, graded as training predicts it:
`perceived_target` through the EMA copy; and `dopamine_rpe`, learning progress less the critic's
value), and `Brain.day_learning_groups()` gives the two parameter groups alone: the
cerebellum's predictor (its forward-model blocks and world-model head; not the slot dynamics nor
a body's efference model) and the basal ganglia's value head. Nothing else changes by day
(`tests/test_day_learning.py` checks every other parameter).

| Preset | Cerebellum's predictor | Striatum's critic | A day step on the PC's CPU (AVX2 / AVX only) |
|---|---|---|---|
| `small-donor` | 19.3M | 0.5M | 29 / 58 ms, every 8 moments: 3.6 / 7.3 ms a moment |
| `spark-donor` | 140.6M | 2.0M | 209 / 418 ms: 26 / 52 ms a moment |
| `spark-max` | 211.9M | 3.0M | (counted as `spark-donor`'s, by size) |

**The day step** (`brain/day_learning.py`, `DayLearner`). The live session
(`InteractionSession.perceive`, every tick of the life in its world and every turn of a
conversation) and the practice and infancy lives (`Life.rollout`) hand it each moment's outputs.
It keeps what produced the two errors, detached, in a short buffer of the newest 32 rows: the
cerebellum's input a moment ago (its memory and the trace of the place) with the moment it was
graded against, and the striatum's input
with the progress dopamine's error was against. Every 8 moments it computes the two errors again
for those rows with the weights as they are now (the cerebellum's mean `surprise`, which is the
moment's `prediction_error`; the critic's smooth L1, as the night's `policy_loss` regresses its
value), clips each group's gradient to norm 1, and takes an Adam step of its own (1e-5, a tenth of
the night's rate) that never touches the night's optimizer. The step is two stages, the
gradients and the update, and in the life each runs only where it fits what the tick has to
spare (`speed.tick_allowance`: a tick of the world, or the life's usual tick and one stage where
that is longer); a stage that does not fit waits for a tick with room. Measured here on
`small-donor`'s groups (2 threads): 32 ms for the gradients and 29 ms for the update; on the PC's
AVX2 Xeon that is ~15 ms each, which fits the 34 ms a 0.166 s moment on the 1080 leaves of a
tick: **it stays real time**. On the CPU alone a tick with a stage takes 1.64 s instead of 1.62.
`./hbp fit` shows it for each brain and path.

**Guarded**, so a bad day cannot damage what the nights learned:

* the day's change is a **separate delta** on top of the night's weights, in float32: the
  weights are always the night's plus it (where the night's are bf16, a float32 copy is stepped
  and written back);
* **bounded**: its norm is at most 2% of the norm of each group's night weights; a step that
  would take it further is projected back. A night that does not come leaves it within the same
  bound of the same weights;
* **clipped**, a **small learning rate**, and **no step on NaN or Inf**: a loss, gradient or
  update that is not finite is never applied (`reverted`); should the delta itself go non-finite,
  the night's weights come back and the day stops learning until the night;
* **checked every night, first** ([night.md](night.md#first-what-the-day-learned)): each group's
  error on held-out moments of the day (every 8th moment, never learned from; 512 kept from across
  the day), with the delta and without it, against the target the night trains on (the moment as
  the EMA copy perceived it; the cerebellum's scored both as its prediction error and as the
  night's smooth-L1 world loss). Kept (folded into the weights the night trains) where it lowered
  that error (both, for the cerebellum) on at least 16 moments, dropped (the night's weights back, exactly) otherwise,
  and a `night` row (`phase: "day"`) either way;
* **it survives a restart**: the delta, the held-out moments and fingerprints of the weights it
  was made on are kept beside the checkpoint (`<checkpoint>.day.pt`) whenever the life saves,
  read back with `brain.checkpoint.load_payload` (weights only, nothing run) and taken back only
  onto the weights it was made on (or ones that already carry it: the Mind's policy file holds
  the critic as it was); a fold that no checkpoint has saved yet is kept there too.

**On the offload** (`brain/offload.py`) the two groups are not units: they compute on the CPU
beside the rest of the moment, so their updates are used at once. Every write to them is in
place, so their version moves; were a layer of them on the card, its copy would be made again
before it is used (`_stamp`), and the day's gradient through it comes home as the offload ties
every gradient (the test puts them on the CPU stand-in card and finds what the plain brain
computes).

**Controls**: `--day-learning on|frozen|off` (the owner's); a research session that asked not to
be learned from freezes it, as does a protocol with `day_learning = false` (live, while its
session is open); a fork's is frozen unless its protocol says `day_learning = true`, so a
protocol run on a fork is the same each time. Rows: `day` every 100 steps (steps, losses, the
delta's size), and the night's check ([research/capture.md](research/capture.md)).

**Continuity of self.** Day learning moves the brain between nights, a little: at most 2% of the
norm of 1.25% of `small-donor`'s parameters (`DayLearner.drift_allowance()` says how much, per
group, and how far it has gone today). The continuity battery (`brain/eval/continuity_of_self.py`)
judges a change against what an ordinary night changes. Its evening measurement belongs before
the night's check of the day (`live_in_world.py`'s `_phases` runs `_day_at_night` first thing),
so that whatever the night does to the day's delta, keeping or dropping it, is part of the night
it measures; a comparison that spans a day of day learning (a snapshot by day, a check after a
move) should allow the day's drift on top. When this was written the battery was not yet in this
branch: that is where it hooks in.

**Does it help?** Measured on a tiny brain in the practice house (`scripts/day_learning_study.py`,
the numbers in `docs/img/day-learning.json`): six seeds, each a tiny brain (the lesion study's
sizes, a forward-model block in its cerebellum) grown 30 steps in the accelerated life, then three
days lived three ways from that same brain: no day learning, day learning as the life has it, and
at ten times its rate. A day is 240 ticks in a room of its own through the live session (30 day
steps), its night the day's check and then the day relived; every arm meets the same rooms. Paired
by seed and day (18 pairs; the three days of a seed are not independent, so the first day, where
every arm starts from the same brain, is given apart):

| Arm, less no day learning | prediction error by day | the critic's error by day | `predict` probe after the night (R²) |
|---|---|---|---|
| as the life has it (1e-5) | −1.8% (12 of 18 lower; on the first day 6 of 6) | −8.6% (16 of 18; first day 6 of 6) | −0.08 (10 of 18 lower; sd 0.30): no difference |
| ten times the rate (1e-4) | −18.8% (17 of 18; first day 6 of 6) | −44.8% (16 of 18; first day 6 of 6) | −0.002 (9 of 18; sd 0.24): no difference |

So on this brain the day learning does what it is for **within the day**: the critic's error falls
at the life's rate, and both errors fall clearly at ten times it; at the life's rate the prediction
error's fall is small and not reliable beyond the first day (across days the arms' lives diverge:
what it does changes what it meets). **After the night, nothing measurable remains**: the lesion
study's `predict` probe is the same with and without it (a null result; the night's relive moves it
far more, and it is noisy on a brain this small). Every night kept both groups' deltas (the held-out
moments' errors were lower with them, both as the moment and as the night's world loss scores
them). A day here is 30 steps; a day of the life is some 45,000 (five moments a second, a step every
eight), so the life's rate over a real day moves the groups far more than 30 steps at ten times it
do, until the 2% bound holds them: whether the life's day then shows the larger arm's effect is for
the life's own `day` and `night` rows to say. The critic is worth the watching: at night the
policy's gradient is small beside imitation's, and dopamine's error by day may be among the few
signals its value head gets.

### Fast connections by day, kept by sleep

The owner's requirement: connections must form between its neurons at once, even when it is not
training at night, and what stays is decided when it sleeps. Day learning (above) moves two small
groups of weights by gradient. This is the brain's synaptic plasticity: by day, on its main
pathways, each moment writes a **fast weight**, a trace of what happened together, which is
**added to** the night's weights while it lasts and changes what it thinks, says and does the same
day; at night each trace is judged, and what helped is **consolidated** into the slow weights while
the rest is let go. Code: `brain/plasticity.py`; tests: `tests/test_plasticity.py`.

**Its basis.** Fast weights are the classic model of a short-term memory held in synapses rather
than in activity (Hinton & Plaut 1987; Ba, Hinton, Mnih, Leibo & Ionescu 2016, "Using fast weights
to attend to the recent past"; the delta-rule fast-weight programmers of Schmidhuber 1992 and
Schlag, Irie & Schmidhuber 2021). In the brain, short-term potentiation lasts minutes to hours and
decays unless consolidated; the synaptic tagging and capture hypothesis (Frey & Morris 1997;
Redondo & Morris 2011) has activity set a *tag* at a synapse and a later, separate process decide
whether the tag is *captured* into a lasting change; plasticity is gated by neuromodulators (the
three-factor rules reviewed by Frémaux & Gerstner 2016); and in sleep the day's potentiation is
renormalised, keeping what is strong and useful and letting the rest fade (the synaptic
homeostasis hypothesis, Tononi & Cirelli 2003, 2014), while the hippocampus's quick bindings are
replayed and consolidated into slower cortex (complementary learning systems: McClelland,
McNaughton & O'Reilly 1995). Differentiable plasticity (Miconi, Clune & Stanley 2018) learns each
connection's plasticity by gradient; here the rate and gate are fixed, and the night learning them
is future work.

**Where.** A trace is a fast, delayed connection from one region's activity a moment ago to
another region's input now: exactly the frame the connectome forms its pathways in (`Wiring`, the
same sources and targets). The main pathways, those the brain has (`plasticity.PATHWAYS`):

| Fast connection | What it carries |
|---|---|
| `memory->self` | what it holds in mind, into the self's tokens the self cortex reads |
| `self->hippocampus` | how it feels, bound into what memory takes in |
| `reading->hippocampus` | the words it read or heard, bound into memory: the hippocampus's binding |
| `scene->hippocampus` (a body) | where it is and what is around it, bound into memory |
| `vision->hippocampus` (sight) | what it sees, bound into memory |
| `workspace->thalamus` | the workspace back to the relay it attends through |
| `self->production` | how it feels, into what it says |
| `reading->basal_ganglia` | the words it heard, into choosing |
| `self->motor` (a body) | how it feels, into how it acts |

The anatomy already wires the workspace into memory, the self and choosing within a moment, so
none of these is an anatomical pair: each is a connectome candidate, and so each can become a
pathway. **Tentative pathways** open by day on any other candidate whose co-activity crosses the
connectome's own threshold: the sketched co-variation of a source a moment ago with a target's input
now, three times above its chance (the same co-variation against the source 64 moments earlier),
over at least 200 moments; up to eight open at once (`--fast-tentative`; below zero, no limit),
gated at 0.1 (the main ones at 0.25), active at once. They **close by day** when they stop mattering
(after 64 moments open: their evidence fell below half the threshold, or their trace faded below 5%
of the largest it was), leaving room for another, each with its row. A **thought re-perceived** is a
moment like any other: it forms connections too.

**The rule.** The key is the source's activity a moment ago as a pathway reads it at birth (its
layer norm at unit gain), at unit length, with the direction every moment shares projected out (so
it tells moments apart); the value is the target's input now, less its running mean. Each moment,
the delta rule: `F <- lambda F + eta m (v - F k) k^T / |k|^2`, and `0.25 F k` is added to the target's
input the next moment the source is active. `eta` is 0.5: one moment writes half an association
(instant). `m` is how much the moment mattered, as its neuromodulators say at its end (the third
factor: see *Every layer* below; the importance-weighted writing a trace took is its **tag**, and its
writing under better- and worse-than-expected moments is counted apart, `good` and `bad`); a moment
below the floor (0.05) writes nothing. `lambda` decays it with a half-life of
**three hours** of wall time. One moment in eight, at random, is held out and never written: the
night's test set.

**Small, bounded, guarded.** A trace is rank 8, `F = U diag(S) V^T`, kept by an incremental
truncated SVD after each rank-one write (Brand 2006): its best rank-8 approximation, O((d_s + d_t)
x 64) a write. No singular value exceeds the target input's typical variation (`bound` 1), so the
added `0.25 F k` is at most a quarter of it. Everything is plain tensors beside the brain: not a
parameter, not a registered buffer, not in any checkpoint or optimizer; the slow weights are never
written by day (a test holds every parameter and buffer to the bit), and with the feature off
(`--fast-connections off`, or any trainer or evaluator: only the living session passes it to a
moment) the brain computes exactly what it did at commit `69151eb` (a test holds a tiny brain's
numbers to that commit's). A write whose key, value or result is not finite is not taken; three in
a day stop the day's writing (the traces still act and are judged). A research session that asked
not to be learned from freezes it, as it freezes day learning. A day's traces are kept beside the
checkpoint (`<checkpoint>.fast.pt`) when the life saves, so a restart does not lose them.

What it costs, measured on this machine (`python -m brain.plasticity cost`, one thread, the CPU
shared with other work, so an upper figure), with a body, sight and hearing (nine traces):

| Preset | A moment (median) | Memory now / at its fullest |
|---|---|---|
| `cpu` (256 wide) | 5.5 ms | 1.5 / 3.2 MiB |
| `6gb` (768) | 8 to 11 ms | 3.2 / 7.9 MiB |
| `small-donor` (1024) | 7 to 13 ms | 4.0 / 10.4 MiB |
| `spark-donor` (2048) | 14 ms | 7.5 / 20.2 MiB |

A tick is 200 ms, and a `small-donor` moment on a PC's CPU is far longer than these: the fast
connections add a few per cent to it. `plasticity.planned_bytes(cfg)` gives the fullest figure for
a plan.

**Sleep decides what stays** ([night.md](night.md#then-what-the-day-connected)). As the night
begins, after day learning's check and before its trainer takes the living brain's weights, each
trace (decayed to the night's hour) is scored on its held-out moments **with it and without it**:
the target's input against what the trace reads from the moment before (`with`), against nothing
added (`without`), and against the trace read from an unrelated held-out moment (`chance`). It is
**kept** where it lowered that error by at least 2% and beat chance, on at least 16 moments: an
association that held across the day, not a coincidence. Kept traces are **consolidated** into the
connectome: where no pathway joins the pair yet, one forms whose weights reproduce the trace exactly
(`down = V^T P / sqrt(d_s)`, `up = 0.25 U diag(S)`, its norm the trace's own at birth), so the slow
weights then do what the trace did, without it, and the night trains it with everything else; where
a pathway formed before, its output weights are fitted to add the trace's effect on the day's
held-out moments (ridge least squares: distilled on a replay of the day; the share it could not
reproduce is reported). Everything not kept is **let go**: renormalised to nothing, as sleep
downscales what the day potentiated. The consolidation is taken under the continuity-of-self battery
as a growth step is (`guarded`, `kind: consolidation`): past its thresholds it is undone. Until the
battery has thresholds (its first ordinary nights) it is taken unjudged, and said so. A tentative
pathway becomes permanent the same way, or closes. The decision, every number with it, is in the
night's log line and its `night` row (`phase: "fast"`).

**Not yet measured:** whether what a life keeps this way improves what it does over days. The
criterion asks whether an association held across the day; that it then helps the night's
objectives is for the night's training and the connectome's own pruning (a pathway that never comes
to matter goes) to show, and for the life's `fast` rows to tell.

### Every layer, by day

The owner's rule: *everything must be adjustable in real time*; it learns many times a day, and
sleep only reinforces. So beside the pathways between regions, **every weight matrix of every part**
carries a fast trace by day: the layers inside each region and those that carry one region into the
next, the inherited language layers (speech, reading, the workspace and the self cortex) included.
Code: `brain/plasticity_layers.py`; tests: `tests/test_plasticity.py`.

* **The effective weight** is `W + F`: `W` the night's weight, never written by day; `F = U diag(S) V^T`
  the day's trace, rank 8 where memory allows, a plain tensor on the layer's own device (not a
  parameter or a buffer: checkpoints and the optimizer are unchanged), added by a forward hook so
  every path that runs the layer (a moment, speech, a thought, a game) computes with it.
* **The rule**, once a moment, from what the layer saw (the mean of its inputs and of its slow
  outputs over every call since the last moment): the key is the input less its running mean, the
  shared direction projected out, at unit length; the post-activity is the slow output less its
  running mean, at unit length. The trace learns the Hebbian association `k -> s c sigma y` (`sigma`
  the layer's typical gain, `||W||_F / sqrt(min(d_in, d_out))`; `c` 0.1; `s` the reward error's sign)
  by the delta rule `F <- F + eta g (t - F k) k^T`: the Hebbian term with an Oja-style normalisation
  (what the trace already reads along `k` subtracted, Oja 1982), so a repeated moment converges.
  Singular values are bounded at a quarter of `sigma`; the trace decays with the same three-hour
  half-life, every moment. Strengthening and weakening are the same rule: a worse-than-expected
  moment writes against what was active together.
* **Importance decides** (`importance`): `g = (1 - (1-reward)(1-surprise)(1-salience)) x (0.5 +
  attention)`, from the **VTA**'s reward prediction error (`VentralTegmental.plasticity`, against the
  day's running level of it: a lived day's error sits near one value, and only a change from it
  matters), the **locus coeruleus**'s surprise (its phasic response above baseline), the
  **amygdala**'s salience (above neutral) and the **basal forebrain**'s attention
  (`BasalForebrain.plasticity`: acetylcholine's encoding mode, Hasselmo 2006). Below 0.05 nothing is
  written. The sign of the reward error keeps **good and bad apart**: better than expected
  potentiates what was active together, worse depresses it (the three-factor rule's signed
  dopamine), and each layer counts both kinds of writing apart.
* **Within the budget** (`plan_layers`): every trace's bytes are counted first; over the budget
  (2% of the life's memory share, `brain/memory_budget.py`, or of the machine's), the held-out moments
  are fewer, then the rank lower (to 2), then a prioritised subset is traced (the parts' own layers
  before the language layers, the smallest first), each said in the log; never a crash. Layers of
  nearby widths are padded (with zeros: exact) into a few groups so a moment's writes are batched,
  and once a moment's 25 ms for them is spent (`layer_ms`) the groups left are written first the next
  moment.
* **Fused layers and tables carry traces too** (`Layer.kind`): a GRU cell's two weights (the
  hippocampus's memory cell, the slot attention's cell) and an attention's query, key and value
  projections compute in fused kernels with no point where `F x` can be added. A GRU cell's output is
  computed again by its own equations with `F x` added at its gates (no weight is made). An
  attention's weight is replaced for the call by `W + F`, made out of place from the slow parameter
  (which is never written) once each time its traces or its weight change and kept for the calls until
  then, so a reply's many tokens share one (at most `fused_ms`, 10 ms, of a moment goes to making them:
  past it the one made the moment before is read; a call that needs a gradient makes it with one); the
  parameter is its own again after the call.
  What they saw is noted from the call's inputs: the input's mean, and the slow output's mean from it
  (`W x + b` is linear, so it is exact). An embedding table's key is which rows were read (the ids as
  a mean one-hot over the table) and its trace's rows for them are added to what it reads; at night
  its consolidation is added in the table's own orientation. An embedding tied to a traced head (the
  speech's) reads the head's trace: one trace for one weight, read by both.
* **Left out, with a reason in the log**: the connectome's own pathway layers (their fast connection
  is the pathway trace), an attention's output projection (its input, the heads' mixed values, exists
  only inside the fused kernel), convolutions (filter banks), a layer sharing its weight with one
  already traced, and parts that run on another machine (`brain/regionparallel`'s `Elsewhere`). A
  layer on another card keeps its trace on that card; one computed on another device than its weight
  (the offload path) is not read or written there. A region grown at night is planned anew each
  morning; a part attached to the living brain later (a voice's bridge, `regions/voice_bridge.py`) is
  traced at once (`plasticity_layers.adopt`), within what is left of the budget.
* **Speech is guarded** (`SpeechGuard`): the speech's own next-token loss on a few plain held-out
  sentences is measured at the start of the day (no trace read) and every 300 moments. Past 5% worse,
  the language layers write at a quarter of the rate; past 10%, they stop for the day and are no
  longer read; each with its row.
* **The night** judges each layer's trace on held-out moments (one in eight, never written): the
  importance-weighted error between what it would have been taught there and what it reads, against
  nothing and against an unrelated moment, kept where it took away more than 2% beyond its rank's
  share of its input width (what a trace of its rank gives any moment). What helped is **made
  permanent** in the layer's own weight, `W <- W + lambda F` (exact in float32; the residual reported
  in bf16), what did not is **removed**, and the night **turns down** what grew: `lambda = 0.9 x
  min(1, 0.05 ||W|| / ||F||)`, so no weight grows by more than 5% in a night and every consolidation
  is a tenth weaker than the day made it (the synaptic homeostasis hypothesis); the pathways' are
  turned down the same tenth. A language layer's consolidation that raised the speech's held-out
  loss past 5% is taken back; the whole is under the continuity battery. A consolidation no
  checkpoint saved is added again after a restart where the weight is as it was before it (its
  fingerprint), never twice.

What it costs (`python -m brain.plasticity cost`, this machine's CPU, one thread, with a body, sight
and hearing; the GPU figure is an estimate from its kernels, synchronisations and arithmetic):

| Preset | Layers traced (left out) | Rank, held-out | Memory | A moment's write here | Reads a token here | GPU, estimated |
|---|---|---|---|---|---|---|
| tiny (test brain, 64 wide) | 159 (13) | 8, 32 | 3.8 MiB | 16 ms (whole moment 18 ms -> 53 ms) | (in the moment) | |
| `cpu` (256) | 239 (14) | 8, 32 | 17.7 MiB | 12 ms | 2.7 ms | 18 ms |
| `6gb` (768) | 285 (16) | 8, 32 | 58.7 MiB | 29 ms | 4.5 ms | 24 ms |
| `small-donor` (1024) | 603 (48) | 8, 32 | 205 MiB | 95 ms (in 25 ms turns) | 12.6 ms | 47 ms |
| `spark-donor` (2048) | 667 (54) | 8, 16 | 250 MiB | 196 ms (in 25 ms turns) | 19.7 ms | 54 ms |
| `spark-max` (2560) | 605 (48) | 4, 16 | 264 MiB | 169 ms (in 25 ms turns) | 18.2 ms | 53 ms |

(The budget here is 2% of this machine's 15 GiB.) The reads add 0.2% to 5.5% to the layers' own
arithmetic; their cost here is the hooks' per-call overhead (some 20 microseconds a layer a call on
the CPU), not arithmetic. On the larger presets a moment's writing is spread over several moments by
its 25 ms limit, so every group is written every few moments; on the Spark's card the estimate is a
quarter of the 200 ms tick. **Not yet done:** fusing the hooks' reads (one kernel for a block's
layers) and the reads of a GPU measured rather than estimated.

### How its wiring forms

The owner's model: a brain wired like a human brain forms its wiring as one does. Code:
`brain/plasticity.py` (born over-connected), `brain/sensitive_periods.py`, `brain/spontaneous.py`;
tests: `tests/test_born_wiring.py`.

**Born over-connected.** An infant brain has far more connections than an adult's; through childhood
the ones that are never used are pruned (Huttenlocher 1979; Huttenlocher & Dabholkar 1997; long-range
exuberant projections pruned by activity: Innocenti & Price 2005). So a life with an age opens
**every connectome candidate pathway at once**, weakly, at birth: a fast trace on each pair the anatomy
does not already wire (64 besides the nine main ones on a body with sight and hearing), at a gate of
0.05 (a main pathway's is 0.25), so early signals spread widely; each writes by the same rule as the
others. The nights prune them by the same keep or let-go test ([night.md](night.md#then-what-the-day-connected)):
what helped becomes a pathway; of the rest, the share its age allows stays open (`born_share`: all at
birth, half at six years, none from twelve), those closest to helping first, and the others are
pruned. **The memory budget holds**: their traces may take a quarter of the layers' budget
(`born_share` of `FastSettings`); past it a prioritised subset opens (the main pathways' targets
first, binding into memory first, the narrowest first) and the log says how many were left closed and
why. Their writes are batched by shape (one batched rank-one update a shape) and kept within 10 ms of
a moment (`born_ms`: the shapes past it written first the next moment). What stays open is kept
beside the checkpoint. A brain with no age (a trainer, a test) opens none.

**Sensitive periods.** Each kind of part is fully plastic until its peak age, then its plasticity
halves every `half` years down to its floor (`Period`), in the curriculum's years (`Curriculum.age_years`,
the life's age):

| Kind | Parts | Peak | Half | Floor | Basis |
|---|---|---|---|---|---|
| senses | visual, auditory, scene cortex | 0.5 | 1.5 | 0.15 | critical periods close early (Hubel & Wiesel 1970; Hensch 2005) |
| body | motor cortex, cerebellum, brainstem | 1 | 3 | 0.25 | motor development in early childhood |
| language | reading, speech, the lexicon, a voice's bridge | 2 | 5 | 0.25 | phonetic narrowing in year one, grammar to adolescence (Kuhl 2004; Newport 1990) |
| regulation | thalamus, basal ganglia, hypothalamus, amygdala, VTA, locus coeruleus, basal forebrain | 4 | 8 | 0.35 | subcortical maturation in childhood |
| association | parietal, temporoparietal, association, social, inquiry | 8 | 10 | 0.4 | association cortex later (Gogtay et al. 2004) |
| front | workspace (prefrontal), self cortex, insula, anterior cingulate, default mode | 16 | 15 | 0.5 | matures last, plastic longest (Huttenlocher & Dabholkar 1997; Larsen & Luna 2018) |
| memory | hippocampus, narrative | never | | 1 | adult hippocampal plasticity |

A connectome pathway's plasticity is its target's. It applies to the **day's traces** (a pathway's
`eta` and every layer's rate times it), the **day's steps** (`DayLearner.at_age`: the cerebellum's as
the body's, the critic's as the basal ganglia's) and the **night's training** (`install_night`: each
part's parameters stepped at the night's rate times its plasticity). Configurable at birth:
`--born-with sensitive_periods=off` (every part fully plastic at every age) or
`human,front=25/20/0.6` (any kind's peak/half/floor); a living brain keeps what it was born with.

**Spontaneous waves.** Before the senses carry anything of the world, the retina and cochlea fire in
structured waves of their own (Meister, Wong, Baylor & Shatz 1991; Tritsch et al. 2007), and the
wiring forms on them first (Katz & Shatz 1996). In its first year (`spontaneous.INFANCY`), at a life's
start and each morning, a short phase of 64 moments (`--spontaneous-moments`) of **retinal waves**
(a grey front travelling across a patch of the field in a random direction, a new one every six
moments) and **cochlear bursts** (a band of neighbouring frequencies sounding together, its centre
drifting) is perceived as any other moment, with no words and no world. They write its fast
connections and every layer's trace at the waves' gate (0.5) by co-activity alone, never held out
(the night judges what they formed on the moments it lived); its working state is put back as it was,
nothing goes into its memories and the day learning does not see them. `--spontaneous-waves
infancy+night` adds a phase in the night's quiet moments before it wakes, at every age; `off`, none.

**What it costs** (`python -m brain.plasticity cost --age 0`: a newborn, every candidate open; this
machine's CPU, one thread, **shared with test runs**, so both figures are inflated alike):

| Preset | Pathway traces | A moment, newborn / adult | Memory, newborn / at most |
|---|---|---|---|
| `cpu` (256) | 73 / 9 | 40 to 45 ms / 20 ms | 2.6 / 7.0 MiB |
| `small-donor` (1024) | 73 / 9 | 41 to 58 ms / 26 ms | 8.3 / 25.3 MiB |
| `spark-donor` (2048) | 73 / 9 | 49 ms / 22 ms | 15.5 / 50.0 MiB |

The fused layers and tables add 24 layers' traces on `cpu` (263 traced, from 239) and 18 on
`small-donor` (621, from 603); a fused call adds the making of `W + F` (its `d_out x d_in x rank`
products) to the call.

## Its neurons and synapses, counted

```
python scripts/synapse_map.py                                     # spark-max -> docs/img/synapse-map.json
python scripts/synapse_map.py --preset tiny --out /tmp/syn.json   # the tests' brain, in seconds
```

`scripts/synapse_map.py` builds the preset's brain at full size on the meta device (no memory),
traces one lived moment twice with the brain map's own tracer, and notes which weight matrix read
which activity. Nothing is estimated by hand.

- **A neuron** is one output unit of a weight matrix. A recurrent cell's hidden units are counted
  once. The shared word table is read two ways, so it has both kinds of neuron: one per word, one
  per meaning dimension.
- **A synapse** is one weight of such a matrix. **1-D values** (biases, norm gains, gates) are
  neuron settings, counted apart.
- **Inside or between.** A matrix's synapses are *inside* its part when it reads what that part's
  own layers made, and *between* when it reads another part, or an input from outside the brain
  (the senses' encoders, the words, the world's state).
- **The stream.** A part's residual stream counts as its own neurons once its own layers have added
  to it.
- **Several sources.** A matrix that reads several parts splits evenly: first by part, then by the
  layers of that part.
- **The word table** counts half for words read in and half for words chosen out by the tied head.
- **Weights used only in training** (on no lived moment's path) count inside their part.

Every share is a whole number of synapses, so inside plus between is exactly every synapse
(`tests/test_synapse_map.py`).

**`spark-max`** (`docs/img/synapse-map.json`):

| | Count |
|---|---|
| neurons | 3,027,806 |
| synapses | 8,175.0 million: 6,975.8 M inside parts, 731.0 M between parts, 468.2 M from inputs |
| settings (1-D) | 1.1 million |
| used only in training (inside) | 123.6 million |
| links between parts | 79, and 37 from inputs |

Speech has the most neurons (1,333,760), then the workspace (360,785) and the
self cortex (342,430). The word table has 250,880: 248,320 words and 2,560 meanings. Dopamine and
acetylcholine have none of their own: they act through other parts' settings. The largest link is
speech's stream choosing words from the table (317.8 M). The next are the scene into the workspace
(62.6 M) and memory into prediction (56.6 M).

**What can still connect** (`connect` in the file):

| Kind | How many | Synapses |
|---|---|---|
| Night: candidate pathways | 73 | 20.9 M if all formed. Each is `64 × (source + target)`, at most 0.39 M |
| Day: fast pathways | 9 | can reshape 61.3 M between their parts' summaries, through 8 patterns each |
| Day: layer traces | 622 matrices | can reshape 7,803.6 M, nearly every synapse inside the parts |

The layer traces leave out 39 convolutions, 4 attention output projections and the embedding tied
to the head ([every layer, by day](#every-layer-by-day)).

### Instincts from birth

Wiring alone produces sensible behaviour: the fruit fly's connectome, simulated with no learning at
all, turns a taste into feeding and a touch into grooming (Shiu et al., Nature 2024). A human newborn
acts with a few such circuits too, the primitive reflexes and the subcortical orienting system, and
they fade as the cortex matures. Before them its body moved at random and got hurt
([local-test-report.md](local-test-report.md), issue 20). Code: `brain/regions/instincts.py`
(`Instincts`, held by the brainstem: `brain.brainstem.instincts`), `brain/embodiment/reflex.py`;
tests: `tests/test_instincts.py`, `tests/test_reflex.py`.

| Instinct | Where in a human brain | What sets it off (perceived only) | What it does |
|---|---|---|---|
| withdrawal | spinal cord and brainstem: the withdrawal reflex | a knock it is told of, where what it touched is in view or else the way its own last move went, its felt speed, the turning it sent, pain; never its world's position or heading | steps back from where it was stopped, is held back from walking on into it for 30 s or until it has turned away, slows in pain (`reflex.py`, on the motor output) |
| orienting | superior colliculus (newborns orient to faces subcortically: Johnson & Morton 1991) | a voice, a sudden sound, a face turned to it, a thing that moves | turns eyes and body towards it; the motor cortex's aim leans to it |
| startle | pontine reticular formation, to the locus coeruleus and the amygdala (Davis 1984; LeDoux 1996) | a sound that begins loud (a crash, its own fall, a shout close by), a thing coming at it faster than its own walk brings it | flinches back; noradrenaline's level and the amygdala's salience rise at once |
| seeking | the hypothalamus's need, through the colliculus's approach | hunger and a small, ripe-coloured thing in view; cold and a glowing thing in view, the larger the warmer | turns and walks towards it, up to it and not into it (food until a hand reaches it, a fire to a metre off); the aim leans to it |

**Asleep, they rest**, as a sleeping baby's do: nothing it sees or hears turns it or draws it, and hunger
and cold do not move it; only a sound as loud as wakes a sleeper (the world's waking loudness) startles
it. Its pain wakes it as its world says (a body in pain does not stay asleep), and awake, the
withdrawal reflex acts again (it leaves a body that is not standing alone). A thing coming at it is
judged against its own walk towards it (the optic flow of its own movement, from its felt speed), and
a body its world moved somewhere else (farther in a tick than a body goes: `senses.MOVED`) sees a new
place, every thing in it new, so neither walking up to a table nor being put in another room is a
looming thing. A test puts a newborn to bed at one in the morning in the reference house as the Godot
life's test does: it falls asleep, sleeps on with its instincts quiet, and a crash beside it wakes and
startles it.

**What they read.** The scene's tensors (`senses.stack`): each token's bearing, nearness, size, colour,
state flags and motion, whether it is a voice, a sound or a thing, a face turned to it (`faces`: the
view's face box, or without a view a body facing it), and the body's needs. A voice or sound that began
this moment is `new`, as a thing first seen is. Never a word: the kind and name of a thing are its
words, which nothing here reads (a test renames every thing and scrambles every word and the pushes do
not change), so nothing it says or understands is given to it. Never a place: where the food and the
fire are is what it sees. The seeking circuit's notion of food is a prior on what it sees, not a
label: small, saturated and warm in hue, as the primate eye's bias to ripe fruit (Regan et al. 2001);
a red ball looks like food to it too, and learning tunes how much that pull is worth.

**Biases, not overrides.** Each circuit's push is added to the motor cortex's distribution: the
locomotion's mean (`MotorCortex._heads`) and the aim's logits (`_pointer`). What it samples, and what
its actor-critic and imitation learn from, is the policy with the instinct in it; a learned mean the
other way outvotes it (a test). The withdrawal reflex adds its step back to what the body was about to
do and takes away that share of a walk towards where it was knocked.

**They fade with age** (`sensitive_periods.INSTINCTS`, the same rule as the sensitive periods; the
curriculum's years):

| Instinct | Full until | Halves every | Floor | Basis |
|---|---|---|---|---|
| withdrawal | 0.5 | 1 | 0.3 | an adult still withdraws from pain |
| orienting | 0.15 | 0.25 | 0.1 | the subcortical orienting to faces gives way to the cortex's by about two months |
| startle | 0.3 | 0.5 | 0.25 | the Moro reflex goes by six months; an adult's startle remains, weaker |
| seeking | 0.3 | 0.5 | 0.1 | rooting goes by four months (Zafeiriou 2004) |

**Learning tunes them.** Each has a gain: what the nights kept (`gain`, a buffer saved with the brain)
plus the day's change (`trace`). While the day learns (`--day-learning on`; frozen or off, nothing),
each lived moment writes the trace by a three-factor rule: how far the body went the instinct's way
(its push against the raw action sent; for the reflex, whether it acted), times how much better than
usual the moment turned out for its body (the reward less its running mean), at the brainstem's
plasticity at its age (`ETA` x the body's sensitive period), bounded at +-0.5. It counts at once: a
gain raised at ten is stronger at five past. One moment in four is held out. At the day learning's
night check (`DayLearner.night`) each trace is **kept**, folded into the gain, where at least eight
held-out moments the circuit acted in agree with its direction, and **let go** otherwise; the decision
and its numbers go into the night's `day` row (`report["instincts"]`).

**Configurable at birth**: `--born-with instincts=all` (the default), `off`, or the ones it is born
with (`--born-with instincts=orienting,startle`); only a brain with a body has them. They have no
weights, so a brain is made, parameter for parameter and random draw for random draw, as before, and
the brain map's parameter counts are unchanged; a life from before them gains them at a gain of one,
at the strength its age leaves.

**The lesion check** (`tests/test_instincts.py`): in the reference house (`world.World`), a newborn
(an untrained motor cortex's spread of random choices, its instincts' pushes added, the reflex at its
strength) against the same newborn with one instinct switched off, same seed:

| Measure (reference world) | All on | Withdrawal off | Orienting off | Startle off | Seeking off |
|---|---|---|---|---|---|
| knocks into walls, 600 ticks | 7 | **25** | 7 | 7 | 4 |
| looking towards someone talking to it (within 45 degrees), 600 ticks | 0.43 | 0.43 | **0.20** | 0.43 | 0.47 |
| moving forward the tick after a crash beside it | -0.77 | -0.82 | -0.77 | **+0.05** | -0.82 |
| hungry in the kitchen, within 1 m of the apple at an episode's end | 0.50 | 0.58 | 0.50 | 0.50 | **0.17** |
| cold across the room from the lit hearth, within 2 m of it at an episode's end | 0.50 | 0.67 | 0.42 | 0.50 | **0.17** |

(Measured with the withdrawal reflex working from what its body feels: [below](#no-built-in-gps). With it
reading its world's position and heading, all on was 6, 0.49, -0.77, 0.50, 0.58, and each lesion 25, 0.18,
+0.03, 0.08, 0.33.) Each lesion changes its own measure, and switching off any other leaves it near where it
was. Seeking costs some knocks (7 with it, 4 without): walking up to what it seeks, its random steps take it into the
furniture that thing stands on now and then, though it stops short of it (within reach of food, a metre
from a fire); the withdrawal reflex keeps it from the same place again. In the
brain itself, a tiny newborn's motor cortex's mean and aim shift by exactly the pushes, a silenced
circuit takes its push away, and a startle raises noradrenaline and the amygdala's salience.

**Not yet**: rooting and sucking (feeding is the world's `eat`, chosen by the cortex); habituation of
the startle beyond a sound that goes on; a learned template of what food and warmth look like (only
the gains are tuned; the priors are fixed).

## The inner compass

A body that lives in a large house has to know which way it faces and where it is, and find its way
back to where it ate or slept, with no map given and no words. Insects and mammals do it with the
same plan (``brain/regions/compass.py``, held by the brain as ``entorhinal``, only in a brain with a body):

| Part | In a brain | In the code |
|---|---|---|
| **Head-direction ring** | the fly's ellipsoid-body E-PG ring (Seelig & Jayaraman 2015); the mammal's anterior thalamus, postsubiculum and retrosplenial cortex (Taube 2007) | 36 units, a bump at the heading it believes and its height the certainty; turned each moment by its own last turn (the efference copy) times a gain it learned; pinned by what it sees from a place it knows, at the heading where the far things in view fit what it saw from there (Fisher et al. 2019; Kim et al. 2019: the visual map onto the ring is learned) |
| **Path integration, grid cells** | medial entorhinal cortex (Hafting et al. 2005; McNaughton et al. 2006) | where it is from where its life began: its sensed speed (proprioception) along the way its last move went, times a stride it learned, turned into its own frame by the ring; read out as three grid modules of three axes 60 degrees apart |
| **Place memories, goals** | hippocampal place cells (O'Keefe & Nadel 1978) | a place laid where it knows none nearby, holding what it saw from there in its own frame; where a need was relieved (it ate, rested, got warm), one-shot |
| **The way back** | entorhinal and retrosplenial to motor: vector navigation (Bush et al. 2015) | while a need presses and it remembers where it was relieved, a push on the motor cortex's locomotion towards it, added as the instincts' pushes are |

**Its pathways.** In: the efference copy of its last action (the motor cortex's), the body's sensed speed
and the angle of its eyes (the scene's proprioception), the things it sees (bearing, nearness, colour,
size, whether they glow: never a word, a kind or a name), the hypothalamus's needs. Never the world's own
position or heading: no sense carries them ([below](#no-built-in-gps)). Out: a token in the workspace (the
scene's span's last: the ring, the grid, its certainty, how much it is at a known place); the way back to
the motor cortex (``compass_move``); its heading and position, as it believes them, on the body sense the
scene cortex reads (``wiring.believed``); and to the hippocampus, every episode written tagged with the
heading it believed and where it was (``place_tag``: the conversation's store and the lived stretches').
Its state (the ring, the position) is carried from moment to moment in the anatomy's state and, in the
practice life, from stretch to stretch.

**How it learns: by predicting what it will see after moving.** A newborn's turning gain and stride are
zero: nothing of how far its body turns or steps is given. Each lived moment, from each thing it tracked
(its bearing and nearness a moment ago), its own turn and step at its gain and stride, where that thing
should be seen now; the error against where it is seen teaches the two numbers (a recursive Gauss-Newton
step; a lamp overhead stays as high). The places' views learn what is seen from them at the heading it
believes. One moment in four is held out; at night the day's calibration, and the day's places and views,
are each kept where they predict the held-out moments better than the nights' did, and let go otherwise
(``DayLearner.night``). The goals are kept as laid. Body changes (a body that turns faster) are relearned
the same way.

**What it does, measured** (``tests/test_compass.py``, the reference world's large house, its doors open):

| | heading error (rad), walking on room to room |
|---|---|
| its first day learned, then its night | **0.27** |
| the same, without its own moves (the ring and grid neither turned nor stepped) | 1.55 |
| a newborn's compass on the same walk | 1.56 |
| the same, without what it sees | 0.20 |
| chance (a quarter turn) | 1.57 |

Its learned gain and stride come within 1% and 1% of the world's (0.40 rad a tick at full turn, 0.60 m a
tick per unit of sensed speed). **The lesion check:** a body that ate at the kitchen table, walked away
(into the hall, the dining room), and is hungry again, acting as a newborn does with its compass's way back
added: back within 1.5 m of the apple in 150 moments on 3 of 6 trips with its compass, 0 of 6 with it
switched off; the nearest it came, 1.7 m on average against 3.1 m. In the lesion study, a probe
(``heading``, homed on ``entorhinal`` by the table) scores the heading it keeps over the lived day against
the truth: a compass that knows its body's turning scores 1.0 (cosine), a silenced one is at chance. On
the study's own brain (300 rounds, [the eleventh round](lesions.md#the-study-on-todays-brain-the-inner-compass-and-instincts-the-eleventh-round))
it is the entorhinal cortex's own job: 0.999 against chance −0.20, back to chance with it silenced
(q 0.008), and untouched by every other part's lesion.

**Not yet.** What it sees does not yet make its heading better in the large house: its doors and lamps
look alike all round, and a sighting of the door opposite would turn it half round, so only sightings
near what it believes pin it (the gate), weakly, from far things only; on a long walk they cost it a
little (0.27 against 0.20 rad). Places are recognised by where path integration says it is, not yet by
what it sees, so it does not re-find its position after a restart or correct its drift by sight; the
place memories and goals are one life's (the first being of a practice batch). Its cost: 2.1 ms a moment
on the CPU and 1.8 ms to learn from one (the tick is 200 ms); 110 KiB of memories and calibration, and the
token's 360 KiB of weights in the tiny map's width (``test_what_a_moment_of_it_costs``).

**A life that gains it** computes what it did: its token joins the workspace only once a night keeps what
it learned (``joined``, zero for a life that gains it: ``checkpoint.QUIET_FOR_A_LIFE``), and until then its
body sense's heading and position channels stay zero, as they are in a brain without one; everything else
it adds is read by nothing that was there before but the motor cortex's push.

**On the mind page** (``/mind``, the console's mind section) it is the region "Inner compass", beside
memory, with its pathways: its own moves (the motor cortex's efference copy, next moment) and the needs in;
its token to the workspace, its way back to the motor cortex, its belief to the scene cortex out. A card
reads each of its parts at the last moment (``Compass.readings``: the ring's heading and certainty, path
integration's position, the places and goals it knows and whether it is at one, the way back's push, the
gain and stride it learned, the parts silenced), and the research record's ``state`` rows carry the same
readings as ``compass`` beside its activity in ``regions`` (``capture.RegionSampler``, ``PARTS_READ``).

### No built-in GPS

Its body sense used to hand it its world's own position (``x``, ``y``, ``z``) and heading (``sin_heading``,
``cos_heading``) on five channels of proprioception: a map coordinate and a true north no child has. They
are gone from everything the brain is given:

| Where it reached the brain | Now |
|---|---|
| proprioception (``senses.proprioception``: the scene cortex's body token; the world tensors, ``objective.INPUTS``'s ``body``) | the five channels (``senses.ALLOCENTRIC``) are zero from the senses; the brain fills them with its compass's heading (cosine, sine) and position (in tens of metres, as before) in its own frame where its compass has joined, zero where it has none or has not joined (``wiring.believed``), before any region but the compass and the instincts reads the body; whatever a world put there is overwritten |
| the world model's target (the scene as the EMA copy perceives it: ``Brain._perceived``, ``LifespanTrainer._world_moment``) | the same body sense as the online brain had: its compass's belief |
| the cerebellum's efference model's target (``senses.body_change``: the body's change, with and without the action) | zero on those channels: no objective grades the brain against its world's position or heading |
| the efference copy, the instincts, the motor cortex, the things it sees | never carried them: egocentric only (the action as sent; bearing, distance, elevation, size and colour from its eyes; its own felt speed and turning) |

**What stays, and why.** Egocentric values: the bearing and distance of things from its body, its own felt
speed, the eyes' angle in its head, its own last move. ``Perceiver._moved`` reads how far its world moved
it in a tick (more than a body walks: it was put elsewhere, so everything it sees is new), a distance, never
where it is, which no rigid move of its world changes. Its world's true position and heading stay in the
observation as ground truth for measuring: the tests, the lesion study's ``heading`` probe, the research
record's world snapshots. Outside the brain, the scripted helpers read them as the world's bookkeeping: the
caregiver's guiding hand and the night's walk to bed by feel (``embodiment/night.py``), a person's hand and
a routine, not the being.

**The withdrawal reflex is egocentric too** (``embodiment/reflex.py``). Its step back is shown to the brain
as guidance and what it sends is the brain's efference copy, so it had been a way in: it remembered where it
was stopped by its world's position and heading. Now the knock's direction, in its body's frame, is the
bearing of what it touched where it sees it (the touch's ``Contact.other``, within 2 m), else the way its
own last move went; where it was stopped moves back from its body by its own felt speed along each move it
sent; it is free of the place once it has walked away, once the turning it sent since adds to four full-turn
ticks (``TURNED_AWAY``: it does not know how far a turn turns it, so it does not turn the place with its
body), once its world has put it elsewhere (its perceiver felt it carried off), or after 30 s. ``tests/test_reflex.py`` gives it the same knocks and moves with its
world's position and heading anything at all, tick by tick, and it does the same. It keeps a walker from
knocks a little less well than when it knew where it stood: a random walker in the reference house is
knocked 17 times in 1,500 ticks with it (15 before), 109 without.

**Measured** (``tests/test_compass.py``): its body sense is the same wherever its world says it is; a
five-moment life with its whole world turned and moved under it (everything it senses from its body the
same, a knock on the door in it), and again with its world writing nonsense on those channels, computes
every output of every moment bit for bit as it did (the workspace, memory, the compass, the motor cortex's
choice, what its withdrawal reflex sent), while the same life without its compass computes otherwise. Its
compass finds its way exactly as before, number for number: the heading error and the way back to the food
above, the ``heading`` probe (1.0 against chance -0.15); neither the compass nor the instincts' circuits ever
read those channels. The instincts' lesion numbers in the reference house, with the reflex now egocentric
(all on, then the one switched off; before the change in brackets): knocks 7 against 25 (6, 25); facing a
voice 0.43 against 0.20 (0.49, 0.18); the flinch from a crash -0.77 against 0.05 (-0.77, 0.03); near the
food 0.50 against 0.17 (0.50, 0.08); near a fire 0.50 against 0.17 (0.58, 0.33): the table above. Every lesion still costs
its measure; the reflex moves the body a little differently, so every walk is a different walk. Only the
scene cortex's body token read the channels, and what an older life's layers made of it they relearn by day
and at night.

## The regions grow

Every region was born at its size and kept it; only the workspace and the self cortex grew. Now
each region's own layers grow too ([brain/growth/regions.py](../brain/growth/regions.py)), where
its need says ([brain/growth/need.py](../brain/growth/need.py), [night.md](night.md#growing-inside-the-budget)):

| Where a region can grow | Found in | Grows |
|---|---|---|
| **a stack of blocks** (attention and a gated feed-forward) | the visual cortex's frame and temporal encoders, the auditory cortex's encoder, the language cortex's reader | a block appended as a copy of its last with both output projections at zero; units in every block's feed-forward, their outgoing weights at zero |
| **a hidden layer of its own** (linear, an element-wise activation, linear) | the cerebellum's world model and slot dynamics, the hippocampus' encoders, the amygdala's appraisal, the cingulate's heads, the parietal cortex's forward model, the motor cortex's state, the scene cortex's, the insula's projections, ... | new hidden units, each an existing unit's inputs with a little noise and outgoing weights of zero (tried as a feed-forward of their own, folded in once kept); a residual layer of its own appended at its end, its output at zero (only after an output 16 wide or more) |

Each is function-preserving at the moment it grows (`tests/test_growth_regions.py` grows four
kinds of place and checks the whole brain's self-predictions against the brain before), kept
only if held-out moments are better with it (a lesion), judged by the continuity battery and
undone past the budget, like every growth. The slow copy grows with what it mirrors. The shape
every site grew to is kept in the config (`grown_regions`), so a grown brain rebuilds from its
checkpoint and the living brain takes the shape in the morning.

**A grown region is still that region.** The lesion study names a part by the brain's
top-level module (`brain/eval/lesions.py`'s `parts_of`) and silences every way into it; what a
region grew is inside that module, so `scripts/lesion_study.py` finds and lesions the grown
region whole, its new layers and units with it (the test checks every grown module is owned by
its region on the brain map's rule).

**What does not grow at night.** The senses: the night's moments are read with eyes and ears
closed, so a growth there could neither be trained nor judged; their need is recorded and waits,
as a pathway from a sense does. Heads narrower than 16 hidden units are a readout's, not a
region's own layers, and are not grown.

## One moment of the brain

`Brain.moment` (formerly `think`, which still calls it) is the moment, in anatomical order:
the nuclei read the felt state; the senses, reading and a body's scene; the thalamus relays
them under the basal ganglia's last choice and acetylcholine; the brainstem; the
hippocampus recalls; the insula's feeling tokens with what the self cortex made of itself;
the workspace under noradrenaline and the cingulate's control; the hippocampus's trace; the
anterior insula, the amygdala's fast route, the TPJ, the parietal cortex, the cingulate's
control, the self cortex and the default mode; the basal ganglia choose; the hypothalamus
regulates; the cerebellum predicts and is scored against this moment as the world model is
trained to predict it (perception alone, through the EMA copy the caller gives as
`target_regions`, a body's scene included: `continuity.perceived_target`; the online
workspace only with borrowed senses); the association cortex binds; Broca's
area speaks or judges its own attempt at the words; the self-loop (parietal agency,
cingulate metacognition and introspection, the nuclei's errors, the amygdala's appraisal,
the LC's exploration, the insula's felt state for the next moment); the inquiry cortex asks.

It is the one function every lived moment goes through: `InteractionSession.perceive` (a
conversation, and every tick of the life in its world, `live_in_world.py`), the practice and
infancy lives (`brain/embodiment/life.py`'s `live_moment`), the brain map's trace, speed's
measurement (`brain/growth/speed.py`) and the evaluators. A caller that measures something
only it can (curiosity's progress, its drives, the body) gives it through `appraise`; the
surprise is the moment's own (`prediction_error`), graded as above, so a conversation and a
practice life feel the error their world model learns from. A trainer that scores the output cortex itself may turn a step
off; the default is the whole brain. `tests/test_anatomy.py` hooks every parameter and
buffer of every region in the map's table and fails if one of them does not run in the live
session or in the practice life; the connectome alone may stay silent there (no pathway
forms before a night).

## Old checkpoints

- **The names** (`checkpoint.ANATOMY_RENAMES`, applied by `load_payload` and
  `load_compatible`): `self_system.encoder` → `insula.encoder`, `.affect` →
  `amygdala.affect` (its `temperature_head` → `locus_coeruleus.temperature`),
  `.metacognition` and `.introspection` → `anterior_cingulate`, `.agency` →
  `parietal.agency`, `.rpe_scale` → `vta`, `.surprise_mean/var` → `locus_coeruleus`,
  `social.feeling`/`.norm` → `temporoparietal.feeling`/`.feeling_norm`. The optimizer's
  names follow, so every moment is carried by name; a checkpoint whose optimizer was laid
  out by position (no `optimizer_names`) has its moments restart rather than be handed to
  the wrong parameter.
- **The self cortex** of a life from before it is as deep as its workspace
  (`config_from_stored`) and begins as its own workspace's layers (`seed_self_cortex`). What
  a new brain starts live — the default mode's projections, the hypothalamus's pull — a life
  that gains them gets at zero (`QUIET_FOR_A_LIFE`).
- **Its first moment is the same.** Every projection from the new parts into what worked
  starts at zero, every gain at one, so the life computes exactly what it did: the fixture
  test loads a brain the old code made and compares two moments' outputs bit for bit.
- A life on a card that was already full (an old `24gb` or `32gb` life) gains a self cortex
  as deep as its workspace too; where that no longer fits, `--set self_cortex_layers=N` at
  its next start gives it fewer (any depth loads: its layers come from the workspace).

## What is not made more human-like, and why

- **The workspace is a stack of transformer layers**, the donor's, attending over token
  streams, not a sheet of prefrontal and parietal cortex. It is what a global workspace
  needs functionally (every stream broadcast to every reader) and what a pretrained model
  gives. The thalamic relay reaches it through the insula (`insula.receive`), which passes
  the relayed vector on as it is: the insula's own work on it is its feeling tokens and felt
  vector, beside it, not a transformation of the relay.
- **The self cortex is a separate stack**, not areas inside the workspace's sheet, and it
  runs after the workspace each moment, so what it makes of the moment reaches the
  workspace one moment later. Running the workspace twice a moment to close the loop within
  it would double the moment's cost on the owner's PC.
- **Neuromodulators are three numbers a moment**, read from the felt state, with their
  receptors' gains kept in the nucleus so a lesion removes the whole effect. There are no
  separate mesolimbic, mesocortical and nigrostriatal pathways (one `vta` stands for the
  VTA and the SNc), and no tonic/phasic dynamics beyond the running scales. Dopamine's error is
  the teaching signal of the striatum's values (`VentralTegmental.teach`: the values of what the
  body could aim at, and the epistemic policy's advantage; [training.md](training.md#what-each-objective-asks-of-the-brain));
  no other learning is gated by a nucleus. Noradrenaline's and acetylcholine's gains on a
  stream's tokens before the workspace cannot change what its readout reads: the workspace
  normalises each token before it attends (pre-norm), and the lesion study's third round found
  them inert there ([lesions.md](lesions.md#results-after-the-objectives-the-third-round)). So
  each also acts after the workspace, before its final norm, where a gain survives:
  noradrenaline on how much the readout takes from what the workspace integrated, acetylcholine
  on how much of the senses' own tokens join it. A gain on what each workspace block adds to the
  stream (attention's sharpness, from outside the donor's blocks) was tried and taken back:
  across machines the later blocks run on the core shards, which carry no per-row gain.
  Noradrenaline is read from the felt surprise, which each being in a batch now feels for itself
  (it had been the batch's mean).
- **Serotonin is not added.** Its best-supported computational roles — patience and the
  discounting of delayed reward, aversive prediction (Doya 2002; Dayan & Huys 2009) — have
  nothing to act on here: the policy has no discount factor and the being no punishment
  signal beside pain. A region without a clear job would be one more parameter nothing
  trains for a reason.
- **Two critics.** Expected progress is predicted by the hypothalamus (valence's
  anchor) and the action's value by the striatum (the policy gradient's baseline). In a
  brain both are striatal value. Merging them would retrain what valence means for an
  existing life; they are kept, and the dopamine region names both errors.
- **The default mode's gain is a fixed prior** (full at rest and in thought, half while
  engaged), not learned: learning it from losses would not make it anticorrelated, and the
  anticorrelation is the anatomical fact being copied.
- **The senses are frozen encoders** (DINOv2, Whisper) on other machines. Learning to see
  and hear from scratch costs more than the owner's machines have.
- **Learning is backpropagation**, mostly at night; there are no spikes, oscillations,
  hemispheres or local plasticity rules. The anatomy here is the wiring diagram, not the
  tissue.
- **The narrative and the inquiry cortex are not anatomical** structures: the first is a
  timescale (the default network and hippocampus carry it in us), the second a function.
  They are kept as they were.

## Sources

- Kandel ER, Koester JD, Mack SH, Siegelbaum SA (eds) (2021) *Principles of Neural Science*,
  6th ed. McGraw Hill.
- Berridge KC (2004) Motivation concepts in behavioral neuroscience. *Physiol Behav*
  81:179-209.
- Belin P, Zatorre RJ, Lafaille P, Ahad P, Pike B (2000) Voice-selective areas in human auditory
  cortex. *Nature* 403:309-312.
- Bernard JF, Besson JM (1990) The spino(trigemino)pontoamygdaloid pathway:
  electrophysiological evidence for an involvement in pain processes. *J Neurophysiol* 63:473-490.
- Blakemore S-J, Wolpert DM, Frith CD (2002) Abnormalities in the awareness of action.
  *Trends Cogn Sci* 6:237-242.
- Alexander GE, DeLong MR, Strick PL (1986) Parallel organization of functionally
  segregated circuits linking basal ganglia and cortex. *Annu Rev Neurosci* 9:357-381.
- Aggleton JP, Burton MJ, Passingham RE (1980) Cortical and subcortical afferents to the
  amygdala of the rhesus monkey (*Macaca mulatta*). *Brain Res* 190:347-368.
- Amaral DG, Price JL, Pitkänen A, Carmichael ST (1992) Anatomical organization of the
  primate amygdaloid complex. In Aggleton JP (ed) *The Amygdala*. Wiley-Liss.
- Aston-Jones G, Cohen JD (2005) An integrative theory of locus coeruleus-norepinephrine
  function: adaptive gain and optimal performance. *Annu Rev Neurosci* 28:403-450.
- Botvinick MM, Braver TS, Barch DM, Carter CS, Cohen JD (2001) Conflict monitoring and
  cognitive control. *Psychol Rev* 108:624-652.
- Buckner RL, Andrews-Hanna JR, Schacter DL (2008) The brain's default network. *Ann N Y
  Acad Sci* 1124:1-38.
- Buckner RL, Carroll DC (2007) Self-projection and the brain. *Trends Cogn Sci* 11:49-57.
- Buzsáki G (1989) Two-stage model of memory trace formation. *Neuroscience* 31:551-570.
- Craig AD (2002) How do you feel? Interoception: the sense of the physiological condition
  of the body. *Nat Rev Neurosci* 3:655-666.
- Craig AD (2009) How do you feel — now? The anterior insula and human awareness. *Nat Rev
  Neurosci* 10:59-70.
- Damasio A, Carvalho GB (2013) The nature of feelings: evolutionary and neurobiological
  origins. *Nat Rev Neurosci* 14:143-152.
- Dayan P, Huys QJM (2009) Serotonin in affective control. *Annu Rev Neurosci* 32:95-126.
- Decety J, Sommerville JA (2003) Shared representations between self and other. *Trends
  Cogn Sci* 7:527-533.
- Dehaene S, Changeux J-P (2011) Experimental and theoretical approaches to conscious
  processing. *Neuron* 70:200-227.
- Doya K (2002) Metalearning and neuromodulation. *Neural Netw* 15:495-506.
- Eliades SJ, Wang X (2008) Neural substrates of vocalization feedback monitoring in primate
  auditory cortex. *Nature* 453:1102-1106.
- Farrer C, Frith CD (2002) Experiencing oneself vs another person as being the cause of an
  action. *NeuroImage* 15:596-603.
- Fleming SM, Dolan RJ (2012) The neural basis of metacognitive ability. *Phil Trans R Soc
  B* 367:1338-1349.
- Feldman H, Friston KJ (2010) Attention, uncertainty, and free-energy. *Front Hum Neurosci*
  4:215.
- Fox MD, Snyder AZ, Vincent JL, Corbetta M, Van Essen DC, Raichle ME (2005) The human brain
  is intrinsically organized into dynamic, anticorrelated functional networks. *PNAS*
  102:9673-9678.
- Frankland PW, Bontempi B (2005) The organization of recent and remote memories. *Nat Rev
  Neurosci* 6:119-130.
- Frith CD, Blakemore S-J, Wolpert DM (2000) Abnormalities in the awareness and control of
  action. *Phil Trans R Soc B* 355:1771-1788.
- Frith CD, Frith U (2006) The neural basis of mentalizing. *Neuron* 50:531-534.
- Gehring WJ, Goss B, Coles MGH, Meyer DE, Donchin E (1993) A neural system for error
  detection and compensation. *Psychol Sci* 4:385-390.
- Haber SN (2003) The primate basal ganglia: parallel and integrative networks. *J Chem
  Neuroanat* 26:317-330.
- Haber SN, Knutson B (2010) The reward circuit: linking primate anatomy and human imaging.
  *Neuropsychopharmacology* 35:4-26.
- Haggard P, Wolpert DM (2005) Disorders of body scheme. In Freund H-J et al. (eds) *Higher-
  Order Motor Disorders*. Oxford University Press.
- Hasselmo ME (2006) The role of acetylcholine in learning and memory. *Curr Opin
  Neurobiol* 16:710-715.
- Houde JF, Nagarajan SS, Sekihara K, Merzenich MM (2002) Modulation of the auditory cortex
  during speech: an MEG study. *J Cogn Neurosci* 14:1125-1138.
- Joffily M, Coricelli G (2013) Emotional valence and the free-energy principle. *PLoS
  Comput Biol* 9:e1003094.
- Kelley WM, Macrae CN, Wyland CL, Caglar S, Inati S, Heatherton TF (2002) Finding the self?
  An event-related fMRI study. *J Cogn Neurosci* 14:785-794.
- Knolle F, Schröger E, Baess P, Kotz SA (2012) The cerebellum generates motor-to-auditory
  predictions: ERP lesion evidence. *J Cogn Neurosci* 24:698-706.
- LeDoux JE (2000) Emotion circuits in the brain. *Annu Rev Neurosci* 23:155-184.
- McGaugh JL (2004) The amygdala modulates the consolidation of memories of emotionally
  arousing experiences. *Annu Rev Neurosci* 27:1-28.
- Medford N, Critchley HD (2010) Conjoint activity of anterior insular and anterior
  cingulate cortex: awareness and response. *Brain Struct Funct* 214:535-549.
- Menon V, Uddin LQ (2010) Saliency, switching, attention and control: a network model of
  insula function. *Brain Struct Funct* 214:655-667.
- Morris JS, Öhman A, Dolan RJ (1999) A subcortical pathway to the right amygdala mediating
  "unseen" fear. *Proc Natl Acad Sci USA* 96:1680-1685.
- Niv Y, Daw ND, Joel D, Dayan P (2007) Tonic dopamine: opportunity costs and the control of
  response vigor. *Psychopharmacology* 191:507-520.
- Northoff G, Heinzel A, de Greck M, Bermpohl F, Dobrowolny H, Panksepp J (2006) Self-
  referential processing in our brain: a meta-analysis of imaging studies on the self.
  *NeuroImage* 31:440-457.
- Raichle ME, MacLeod AM, Snyder AZ, Powers WJ, Gusnard DA, Shulman GL (2001) A default mode
  of brain function. *PNAS* 98:676-682.
- Reynolds JNJ, Hyland BI, Wickens JR (2001) A cellular mechanism of reward-related learning.
  *Nature* 413:67-70.
- Saxe R, Kanwisher N (2003) People thinking about thinking people: the role of the
  temporo-parietal junction in "theory of mind". *NeuroImage* 19:1835-1842.
- Schultz W, Dayan P, Montague PR (1997) A neural substrate of prediction and reward.
  *Science* 275:1593-1599.
- Seeley WW, Menon V, Schatzberg AF, et al. (2007) Dissociable intrinsic connectivity
  networks for salience processing and executive control. *J Neurosci* 27:2349-2356.
- Servan-Schreiber D, Printz H, Cohen JD (1990) A network model of catecholamine effects:
  gain, signal-to-noise ratio, and behavior. *Science* 249:892-895.
- Seth AK (2013) Interoceptive inference, emotion, and the embodied self. *Trends Cogn Sci*
  17:565-573.
- Shi CJ, Cassell MD (1998) Cortical, thalamic, and amygdaloid connections of the anterior and
  posterior insular cortices. *J Comp Neurol* 399:440-468.
- Van Bockstaele EJ, Bajic D, Proudfit H, Valentino RJ (2001) Topographic architecture of
  stress-related pathways targeting the noradrenergic locus coeruleus. *Physiol Behav*
  73:273-283.
- Vuilleumier P (2005) How brains beware: neural mechanisms of emotional attention. *Trends
  Cogn Sci* 9:585-594.
- Wolpert DM, Miall RC, Kawato M (1998) Internal models in the cerebellum. *Trends Cogn Sci*
  2:338-347.
- Yeterian EH, Van Hoesen GW (1978) Cortico-striate projections in the rhesus monkey: the
  organization of certain cortico-caudate connections. *Brain Res* 139:43-63.
- Yeo BTT, Krienen FM, Sepulcre J, et al. (2011) The organization of the human cerebral
  cortex estimated by intrinsic functional connectivity. *J Neurophysiol* 106:1125-1165.
- Yu AJ, Dayan P (2005) Uncertainty, neuromodulation, and attention. *Neuron* 46:681-692.
- Zhang J, Berridge KC, Tindell AJ, Smith KS, Aldridge JW (2009) A neural computational model of
  incentive salience. *PLoS Comput Biol* 5:e1000437.
