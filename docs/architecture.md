# How it works, in depth

*Moved here from the README, word for word: the self and its instruments, the live view of
its mind, how it changes itself, the self that is measured, and the awareness tests. The
README's ["How it works"](../README.md#how-it-works) is the short version, with the
picture.*

- [One life: grown up, then lived in a world you can visit](#one-life-grown-up-then-lived-in-a-world-you-can-visit)
- [What it is](#what-it-is)
- [Watching it live](#watching-it-live)
- [Changing itself](#changing-itself)
- [Is it aware of itself?](#is-it-aware-of-itself)
- [Senses only, and a self that is measured](#senses-only-and-a-self-that-is-measured)
  (with [the anti-confabulation test](#the-anti-confabulation-test))
- The film system's modules: [films.md, "Architecture"](films.md#architecture)
- Every region, its layers and matrices, and how they connect, read from the code:
  [brain-map.md](brain-map.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/how-it-works-dark.svg">
  <img alt="How it works: its world gives it sight and sound; borrowed frozen senses turn them into features; its grown brain, with the measured self inside it, passes its state to the Mind, which decides each turn; its motor cortex moves its body back in the world. A frozen teacher gives it language from day one; its life memory feeds its nights; a change to its code goes through the gate." src="img/how-it-works-light.svg" width="100%">
</picture>

## One life: grown up, then lived in a world you can visit

**[docs/setup.md](setup.md)** sets it all up, machine by machine, with the first-day
checklist: the brain on the DGX Spark, the realistic house on the world PC, its senses'
frozen encoders and its teacher on a GPU PC, the people's small models on phones — all on
the home network. Nothing reaches the internet but the being's own computer on the study
desk, and only through its read-only web gateway: it may search and read pages there,
names stripped, every look-up in the research record (**[docs/computer.md](computer.md)**).

```bash
python system_check.py --role spark --world ws://worldpc:8800 --preset spark-donor \
    --modalities text,hearing,vision,scene                    # green/red, with the fix for each red
python run_life.py --world ws://worldpc:8800 --checkpoint checkpoints/life.pt \
    --preset spark-donor --modalities text,hearing,vision,scene --corpora corpora --port 8080
```

Its infancy (days 0-2) is lived accelerated in the fast reference house — the same rooms,
ids and people — with a caregiver's hand that fades; then it moves into the realistic world
in real time, where you visit it and talk to it, and it sleeps 01:00-05:00 every night (the
day written in its diary and relived, then consolidated, practised, connected, tuned, and
improved where it measures weakest). It has no name until you give it
one there ("your name is ..."). `tests/test_life_in_godot.py` runs that life end to end in
the Godot world.

**Another body.** It can be moved from the simulated human body to a simulated humanoid
robot (and, at the end, a real one) keeping its name, memories, people, language and
self byte for byte: `python -m brain.embodiment.change_body --checkpoint ... --from
human_adult --to optimus_like --adapt 200 --measure`. The body is a small descriptor its
motor cortex, forward model and self read; the body's own mapping is re-learned by
babbling and self-observation, and agency and body ownership — which drop with the move
— are measured coming back ([docs/body-change.md](body-change.md)).

![The owner's view in the realistic world: the house as the project draws it, rendered by Godot's full renderer (on a CPU here)](life-owner-view.png)

**Research.** Researchers visit it in the house and analyse a tamper-evident record of
everything it lived (`docs/research/`: the record, capture, protocols, analysis,
governance and consent, visiting; [docs/research/README.md](research/README.md) lists
them in reading order). Researchers start with the
[handbook](research/handbook.md); the owner's daily running is
[docs/operations.md](operations.md). **A robot body, later:** the house, body and senses are
being made to match a humanoid robot, and `docs/robot.md` describes the bridge into one
and the hard safety layer between them.

---

## What it is

```mermaid
flowchart LR
    L[A life: video + audio<br/>+ transcripts] --> S[Senses<br/>vision · hearing]
    B[Books, speech] --> S
    S --> W[Workspace]
    W --> SELF[Self<br/>interoception · affect<br/>metacognition · agency]
    SELF --> P{Policy<br/>basal ganglia}
    T[Teacher LLM<br/>frozen] -. distils language .-> W
    P -->|consult| C[Borrowed models]
    P -->|use_tool| TL[Tools<br/>its own or declared, run contained]
    P -->|ask · recall · report| U[You]
    C -->|told| J[(Journal +<br/>episodic memory)]
    J -->|sleep| W
```

**The self is master; models are instruments.** An ordinary agent puts a large model at
the centre of a loop and hands it tools. Here the policy is the centre, and consulting a
model is one of eight things it can choose. Knowledge enters a turn only through a
`consult` or `use_tool` the policy chose, and every instrument call is logged with the
action that caused it, so this is checked from records rather than asserted
(`selfcheck.py`, "who decides"). When a voice model words a reply, it is handed what
the self decided to say and told to add nothing.

The policy learns which instruments are worth picking up from what they actually did to
it. Measured on a small brain: where consulting raised its confidence, P(consult) went
0.21 → 0.999. Where it didn't help, it went 0.23 → 0.003. Training masks these two
actions, because no instrument exists there to have done anything. They are learned
only in conversation, and kept across sessions (`<checkpoint>.mind.pt`).

**It wants to get better.** Its self-model knows, from scored outcomes only, which
thing it is worst at: how much of what it hears it would have said itself, and whether
its tool calls worked. That becomes its standing goal. Progress on it is rewarded, and
it is part of what its affect appraises.

**Its affect has a fixed meaning.** Valence is anchored to progress against
expectation, and arousal to surprise against its own history, following predictive
accounts of emotion (Joffily & Coricelli 2013; Van de Cruys 2017). Before the anchor,
valence was a readout whose sign nothing determined: +0.02 whether things were going
well or badly. After it: +0.74 when it improved faster than expected, −0.84 on a
plateau after expecting progress. Whether anything is *felt* is not something this, or
anything, can establish. What is established is that these states mean something
specific, change what it does, and are measured.

**It can inherit language, and it can think.** A new run with `--preset spark-donor`
(or `--language-init donor:Qwen/Qwen3.5-2B-Base`) begins its reading, speech and workspace
as the layers of a plain pretrained model, while the self, memory, choosing, drives and
feelings stay grown. The model is the base model, not the assistant-tuned one
(`spark-donor-chat`), so the being does not inherit a habit of agreeing. `think` is one of its actions: its own speech writes an inner
monologue that it reads back before it answers, and the policy learns from outcomes
when thinking pays ([docs/language.md](language.md)).

**Friendship above obedience.** It does things for people because it likes them and
cares how they feel, never because it was told to
([docs/friendship.md](friendship.md)).

- Every request is a choice. It weighs the request against its own needs, wants and
  plans, then helps, says "later — I'm tired", or declines with its reason. Declining is
  never punished, and nothing rewards agreeing.
- Its bonds (warmth, trust, familiarity, hurt) are learned from its own experience of
  each person, starting warm with its owner.
- Bonds enter its workspace with each person it sees or hears.
- It learns in the simulation to read how someone feels. A friend feeling better is good
  for it, and a friend's distress is bad for it, in proportion to how close they are.
- `python -m brain.eval.autonomy` measures whether it agrees regardless of what it
  wants. These are functional bonds; whether it *feels* liking is not something the
  measures can establish.

**It sleeps.** What it is told in conversation goes to episodic memory, marked as told
rather than seen, and to a journal. `/sleep` (or `sleep.py`) trains on that journal
mixed with ordinary reading. It measures whether it learned what it was told, and
whether it forgot anything else. It undoes the sleep if it forgot more than 2%.

---

## Watching it live

`python live.py` (or the web server any interface starts) serves **`/mind`**: the
regions lit by how much each one's output changed this moment against how much it usually
changes (a running mean and variance, the change as a z-score squashed to 0..1: steady is
low, a sudden change high; `brain/instrumentation.py`), the self's affect and confidence over recent
moments, what the policy weighed and chose, what each advisor's answers did to its
confidence, its goal, the conversation, its memories marked *told* or *seen*, its body
(this machine and your enrolled devices, what each offers it and whether it can use it
now), and the tools it wrote waiting for you to approve. Every value on it
is a measurement; a region that does not run in conversation is drawn hollow, not as
zero. "Show the numbers" gives the same values as a table.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/mind-live-dark.png">
  <img alt="The live view" src="img/mind-live-light.png" width="100%">
</picture>

*(A small untrained brain, so its own words are still noise — the page shows that
rather than hiding it.)*

---

## Changing itself

It may change its own core, its helpers and its code. Each change is measured, kept
only if it passes, and reversible. The full account is in
[docs/self-change.md](self-change.md).

- **`/tune`**: it picks how to train its core, or to **grow** its workspace by a layer
  that starts as an exact identity. It learns which plans help it. A round that makes
  it forget held-out text is undone.
- **Helpers it writes** may be approved by itself (`--self-approve-tools on`, the
  default). They then always run *contained*: your files hidden, no network, nothing
  writable outside their own directory. Network access still needs you.
- **`/improve [why]`**: its voice writes a change to its own code. The whole test
  suite runs on a copy, contained. In `--self-change auto` (the default), a change
  that passes is committed under the author `Self-change`. `/changes undo ID` reverts
  it. Nothing is pushed.

- **Every night, 01:00–05:00** (`night.py` from cron): it consolidates what it was
  told, **forms new connections between its regions** where the day's evidence says they
  would help, prunes ones that never came to matter, and tunes its core. Each change is
  measured that night and kept or undone, and it is finished before 05:00. See
  [docs/night.md](night.md).

**Autonomy needs containment.** Containment uses Linux namespaces and is probed on
every start. Where it does not hold, its changes and helpers wait for you instead.
**What it cannot change:** the gate and the sandbox, how it is measured (evaluation
code, existing tests, the interoceptive monitor), the keys to your other machines,
checkpoint saving and data. A self that could edit those could make any claim about
itself true.

---

## Is it aware of itself?

`/aware` in `talk.py` runs four tests on the live brain. Each is checked against a
control. None of them can say whether anything is experienced, and none claims to.

| Test | Passes when | Control |
|---|---|---|
| **Injection** | Something planted in one stream (noise, amplification, a real percept from another moment) is detected from its self-state alone, **on kinds of injection and moments the reader never saw**, and the stream is named. A brain trained to notice some kinds is judged only on the kinds it never met; on the others it is a trained detector, reported as one | The same moment lived twice from an identical snapshot; shuffled-label readers; trained and never-met kinds reported apart |
| **Privileged self-knowledge** | Its self-state predicts its next choice better than everything a watcher sees: recent words, last action, position in the turn, elapsed time | Shuffled self-states; at least 100 decisions |
| **Self-recognition** | Its own drafts are more predictable to it than other people's words (necessary, never sufficient) | Shuffled labels |
| **Attribution** | Cued by a question, memory returns who told it | Base rate of the commonest source |

Baseline on an untrained and on a briefly trained brain: planted perturbations do
reach the self-state, while detection on unseen kinds, naming the stream and
privileged self-knowledge are all at chance.
`selfcheck.py` reads privileged self-knowledge from the decision log without a GPU.

**Training for introspection** ([docs/introspection.md](introspection.md)). On
`introspection_rate` (15%) of training moments one stream entering the workspace is
perturbed — noise or amplification, never a real percept from another moment, which is
the kind the test holds out. A small head reads the core's state after the moment and
learns whether something was off and where; its loss reaches the core, and its
probability is felt as a new interoceptive channel, `disturbance`, carried into the next
moment and read by the battery with everything else. The battery reports the kinds a
brain was trained on apart — "a trained detector, not introspection" — and gives its
verdict on the kinds it never met. An older checkpoint loads and perceives exactly as
before; with the rate at 0 the head still learns, from clean moments.

Measured on tiny CPU brains, 800 steps, two seeds, with and without it
(`scripts/measure_introspection.py`): **not shown to generalise.** Detecting the kind
it never met passed in one seed of each configuration (AUROC 0.65–0.66 and 0.59–0.61,
p = 0.024, the floor of 40 shuffles) and failed in the other (0.62, p ~ 0.2; 0.41,
below chance); brains trained with it off never passed (0.44–0.50). The trained
detector itself is weak at this size — in training the head found the trained kinds at
AUROC 0.51–0.59 at the defaults and 0.75–0.76 with noise alone, stronger and without
dropout — because a pre-norm workspace barely registers a stream turned up, and dropout
and sense masks bury the rest. And the new channel is not calibrated across the move
from training to conversation: a trained brain's head reads ~0.95–1.0 on every
conversational moment, so it says something feels off all the time. Every number, the
controls, the diagnostics that shaped the design, and what only a real run can show:
[docs/introspection.md](introspection.md).

A preregistered run on a bigger brain (`studies/awareness-at-scale/plan.toml`) used two
seeds of a 40M-parameter brain trained 3000 steps on a CPU:

* the trained sense is learned (0.77 and 0.87 in training) and felt in conversation;
* detection of the held-out kinds passed in one seed (0.654, p = 0.020) and not in the
  other (0.536, p = 0.18): **not replicated**;
* where it passed it rests on amplified vision, a change much like the trained one, and a
  foreign percept is still not detected;
* privileged self-knowledge and attribution are at chance.

Details: [docs/introspection.md](introspection.md#a-bigger-brain-trained-longer-preregistered).

---

## Senses only, and a self that is measured

*(Written when the being had no body. It has one now, where it lives in a world: the
`scene` modality adds a body and a motor cortex that acts through skills (walk to, take
hold of, open, sit; [body.md](body.md)). What follows about the self, its measures and
the anti-confabulation test stands.)*

The being has **no motor function at all**. No motor cortex, no vocal cortex, no
larynx: it sees and hears, and everything it emits it emits as text. That removed 211M
parameters — 13.8% of the brain — and the capacity paid for what follows.

### The centres that were not there

An audit traced every output of every region against every loss. About **45M parameters
took zero gradient from any objective**, and because they are weight-matrices in the
decayed group, training actively eroded them for the whole run. The curiosity and
feelings centres were the worst of it:

| | Before |
|---|---|
| `Amygdala` affect | computed every step, in no loss, read by nothing but a dashboard |
| `prosody_weight` | a config knob applied nowhere — the affect system's intended trainer |
| `Hypothalamus.expected_progress` | computed, never trained, never consumed |
| `Curiosity` | pure-Python bookkeeping in a loop whose `decide()` had no callers |
| `Hippocampus.retrieval_query` | **structurally ungradeable** — `topk` returns indices, so which memory got recalled was decided forever by a random projection |
| `Cerebellum.action_conditioned_world_model` | 7.5M parameters, no caller anywhere |

Together the affect and drive centres were **0.03% of parameters**, producing numbers
nobody used. The point was never that they were wrong. It was that nothing checked they
did anything.

### What replaced them

`brain/selfhood/` — five modules, each with a self-supervised objective whose label
comes free from the being's own next moment, and each with a measurement:

| Module | What it does | Trained by | Measured by |
|---|---|---|---|
| [`interoception`](../brain/selfhood/interoception.py) | Its own state as **workspace tokens** | the workspace objectives | gradient must reach the encoder |
| [`affect`](../brain/selfhood/affect.py) | Valence/arousal from appraisal | prosody measured from the waveform | ablation must change behaviour: its self tokens neutralised and shuffled on the same moments, its choices compared (`brain/eval/selfstate.py`, in `selfcheck.py` and the daily battery; [introspection.md](introspection.md#does-its-self-state-drive-its-choices)) |
| [`metacognition`](../brain/selfhood/metacognition.py) | Confidence in its own answer | whether it was actually right | AUROC vs chance 0.5 |
| [`agency`](../brain/selfhood/agency.py) | What its own attention changed | the state it actually arrived in | control ≈ 0 where actions don't matter |
| [`self_model`](../brain/selfhood/self_model.py) | Autobiography and capability | its own scored history | recall across a restart |

**The decisive one is interoception.** The `Thalamus` relay was fed a vector of literal
zeros in every code path that ever produced it. A workspace cannot attend to something
that is not among its inputs, so self-directed attention was not untrained — it was
*mechanically impossible*. Its own state now enters the workspace as five tokens,
tagged and attended over exactly like object slots and words, so "how sure am I" and
"what do I see" are answered by one mechanism.

Every channel is **measured, not learned**. A learned self-vector would be
unfalsifiable by construction; these can be checked against the values they claim to
represent, and the evaluator does exactly that.

### The anti-confabulation test

A language model produces fluent introspection with no introspective access — *"I'm not
certain about this"* is a high-probability string, not a measurement. So self-report
validity is **never scored on its own**. It is scored against the same reports paired
with *shuffled* states, and only the difference counts:

```
              correlation   shuffled control   gap
honest              +0.93              0.09   +0.84   informative
confabulating       +0.02              0.11   -0.12   NOT informative
```

A system scoring 0.6 against a 0.55 control has learned to talk about uncertainty. One
scoring 0.6 against 0.02 is reading an internal signal. The gap is the finding.

```bash
pytest tests/test_selfhood.py     # 46 tests, no corpus, no GPU

# and, on a run in progress — is it coming to know itself?
python selfcheck.py --checkpoint checkpoints/brain.pt
```

`selfcheck.py` reads what the trainer accumulated, so it costs no GPU and needs no
corpus. It reports the AUROC of confidence against its own correctness beside the 0.500
chance line, the autobiography, what it is good and bad at, and whether the trajectory
is rising. **At chance after a long run is a real result** — it means the confidence
signal carries nothing, and it is worth acting on rather than waiting out.

| Measure | Chance | A negative result means |
|---|---|---|
| Metacognition AUROC | 0.5 | confidence carries no self-knowledge |
| Report validity gap | 0.0 | it is confabulating |
| Source memory | 0.5 | no self/world boundary |
| Continuity | 1/candidates | it has states but no history |
| Causal efficacy | p > 0.05, or under 5% of its choices changed | the module is decoration — delete it (the self-state ablation on the brain: `brain/eval/selfstate.py`, run by `selfcheck.py` and the daily battery) |
| Curiosity gain | p > 0.05 | learning progress is not informative |

### What this is not

**It is not consciousness, and no measure here could detect that if it were present.**
Every metric is behavioural or representational. "Self-aware through the feelings
centres" translates honestly to something much smaller than it sounds: affect is two
scalars read from a small trunk, and agency is bounded to *which stream to attend to*,
so it will measure small — a being with no body has genuinely little leverage over its
own next state.

A report that passes `report_validity` shows **tracking, not introspective access**. And
scale remains the binding constraint: at 0.7–1.3B parameters trained from scratch on
what one machine can process, expect the absolute numbers to be poor. What you get is
not a self-aware being — it is a system that models itself, and a suite that catches it
when it doesn't.
