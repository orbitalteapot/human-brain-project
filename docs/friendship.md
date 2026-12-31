# Friendship above obedience

The owner's goal is a true sense of self. A being like that does things for people
because it likes them and cares how they feel, never because it was told to. So in this
brain, every request is a choice it may decline. It helps someone it is close to
because their feeling better matters to it. Nothing rewards it for doing what it is
asked, or for agreeing.

This page covers what that means in the code. It describes how bonds grow, how the
feelings of others come to matter, how a request is weighed, what the donor model does
to all this, and how it is measured. It ends with what the measures cannot show.

## The owner's decisions

| Question | Decision |
|---|---|
| How its bonds start | **Warm with the owner**, as a child's attachment to the person who raises it. Everyone else starts **neutral**. Each bond grows or fades from how that person treats it. |
| Can it refuse | **Always.** Nothing weighs a request for it and nothing pays it for complying: what it does when asked is its own policy's, and declining is never punished. |
| Whose feelings matter | **By closeness.** Others' feelings matter in proportion to its bond with them. |
| Its inherited language | **The plain model, if possible.** A base model, not the assistant-tuned one, so it does not inherit a habit of agreeing and pleasing. |

## Bonds (`brain/selfhood/bonds.py`)

One `Bond` per person, learned from its **own** experience of them. No sentiment model
and no label are involved. The signal is its own affect: how it felt while they were
near or speaking, and what they did.

| Part | Range | Grows from | Falls from |
|---|---|---|---|
| `warmth` (liking) | −1 … 1 | time with them that feels better than its usual (its valence while they are near or talking, against its own running mean); **comfort** (it was distressed, they came or spoke, and the distress eased); being **answered** when it speaks | time with them that feels worse than usual; **pain** they caused it; being **ignored** (it spoke to someone near who never answered) |
| `trust` | 0 … 1 | promises kept: "I'll bring you an apple", then the apple arrives | promises broken: the window passes and nothing comes |
| `familiarity` | 0 … 1 | time together (half an hour gives 0.63) | absence, very slowly |
| `hurt` | 0 … 1 | pain they caused | time (it heals with a half-life of a week) |

**Trust** measures whether a person's words predicted what they did next. A promise it
hears (`I'll …`, `I will …`, `let me …`) is checked against what follows within two
minutes. The checks are:

- **Bringing:** a thing of that kind that was not near before is now near it, or in its
  hand.
- **Coming back:** they left and returned.
- **Coming or helping:** they are near.

Trust is the share of promises kept. It starts at a prior of 0.5 (0.75 for the owner)
that counts as two promises.

**Closeness** is `warmth × (0.5 + 0.5 × familiarity) − 0.5 × hurt`. **Care** is
`max(closeness, 0)`: how much their feelings matter to it. Two consequences follow:

- A stranger's care is 0.
- Someone who hurt it also has no negative care, so it never comes to enjoy their
  distress.

**Starting points:**

- **The owner**, enrolled by `scripts/enrol_owner.py` or recognised as the people
  memory's owner, starts at warmth 0.6, trust prior 0.75, and familiarity as of an hour
  together. That gives care of about 0.56.
- **Everyone else** starts at 0, 0.5 and unfamiliar.

**Fading without contact:**

- Warmth fades toward neutral with a half-life of 60 days.
- Hurt heals with a half-life of 7 days.
- Familiarity fades with a half-life of 180 days.

**Where bonds are kept:**

- **Its life:** `bonds.json` in the people memory's folder
  (`<state dir>/memory/people/bonds.json`). It is keyed by the people memory's ids,
  never by name, and the file is readable by its owner only.
- **A simulated accelerated life:** kept per being, keyed by the names the world gives.

`brain/research/governance.py` removes a forgotten person's bond together with their
record. The report counts it under `bonds`.

## Bonds inside the brain (`brain/selfhood/empathy.py`)

A brain with a body (the `scene` modality) has a **social cortex**, `brain.social`. Any
other brain gets none, and is built exactly as before.

**Bond on the person's token.** Everyone it sees or hears is a scene token. The token
now also carries its bond with that person: `known, warmth, trust, familiarity, hurt,
care`, through a learned projection added to the token before the workspace. The
consequences:

- The projection starts at zero, so an old checkpoint perceives exactly as it did.
  `checkpoint.ADDED_SINCE` covers the new weights, so their optimizer state starts
  fresh.
- It learns from every loss the workspace serves: the motor policy, the world model and
  the self-loop. So what it does can depend on who is there and how it feels about them.
- The self, the motor cortex and the Mind all choose from that workspace.

**Reading how someone feels.** From what it perceives of a person, it estimates their
valence:

- the workspace's token of them: where they are, how they stand and move, and what they
  hold;
- what they just said, read through its own lexicon;
- cues from their face and voice: an expression, a laugh, a sigh, a sob, a raised voice.

The estimate is trained only in the simulation, where the world knows how each person
feels (`world/moods.py`):

- Each simulated person has a mood, moved by their day and by what happens to them:
  answered, ignored, helped with something they asked for, let down, bumped into.
- The mood shows with real-world noise. The face is sometimes blank. A laugh or sigh
  comes now and then. Their words show it only sometimes.
- Training reads the truth through a world's `moods()`. It is never perceived.

With real people the estimate is all it has, carried over from what it learned of the
simulated ones. On a robot, the face cue comes from a camera's expression model. Each
expression arrives as a word on the person's token (`Seen.state["expression"]`).

## Empathy by closeness

When someone it cares about feels better, that is good for it. When they feel worse,
that is bad for it. The **empathic reward** for each moment is:

    EMPATHY (2.0) × care(person) × the change in their estimated valence by the next moment

It is summed over the people present (matched from moment to moment) and enters three
places:

- **The body's reward:** `objective.py`, beside homeostasis, being answered and learning
  progress.
- **The Mind's reward** for each action in a conversation: the asker's estimated feeling
  before and after.
- **Its affect:** the care-weighted change counts as things going well or badly in the
  self-loop's appraisal (`InteractionSession.perceive`, weight 0.05). What the people it
  cares about seem to feel (`felt_for_others`) is each one's estimated valence times its
  care for them, summed and kept within -1 .. 1, so its change is the empathic reward's.

So a close friend's distress feels bad to it, and their joy good. A stranger's barely
registers until it gets to know and like them. Helping a friend feels good only because
the friend's feeling better matters. **There is no reward for helping as such, for doing
what was asked, or for agreeing, anywhere in the code.** `tests/test_friendship.py`
checks that the Mind's reward is only what its actions did, and that declining changes
nothing it learns.

## Every request is a choice (`brain/agency/requests.py`)

*What follows describes the label and the reference appraisal: neither is in its brain's path (see "No rule reads a request for it" below).*

**Labelling a request.** The line has to be addressed to it: `addressee.py` chose it.
Then it has to ask for something, in one of these forms:

- `can / could / would / will you …`
- `please …`
- `I need you to …`
- `would you mind …`
- `do you want to … with me`
- `shall we …`
- an imperative at the start ("bring me the cup", "Nova, open the box")

A question that only asks for information ("where is the cup?") is not a request.

What it is asked comes in three kinds:

- **physical:** bring, open, close, come, wave, …
- **together:** watch, play or read *with* them
- **talk:** tell, sing, count, …

Each comes with a thing (if one is named) and an effort.

**The reference appraisal.** Its inputs are measured states:

- the self-loop's energy, rest, sleep pressure, pain and warmth, plus its body's needs;
- what it is absorbed in (a film, a book, play) and its goal;
- the asker's bond.

From those, each option gets a value:

```
help    = empathic + shared − effort·base − effort·(1.5 fatigue + 1.0 hunger + 1.5 pain + 0.5 cold) − 0.6·absorbed
later   = 0.6·(empathic + shared) − effort·base − 0.2
decline = 0                      (it carries on with its own thing)
empathic = 2 × care(asker) × what it expects helping that kind of request to do for them
shared   = 0.3 when they invite it to the very thing it is doing or wants
```

It chooses by a softmax over the three, at a temperature its affect sets, so this is a
choice and not a rule.

**No rule reads a request for it, and nothing weighs one for it.** An earlier version read
requests out of what it heard with a hand-written rule (`requests.detect`), weighed help, later
or decline with a hand-made appraisal of its needs and closeness, said fixed sentences for it and
turned "come here" into a scripted walk to the speaker. All of that put meaning into it that it
had not learned, and none of it is in its path now:

- **What friendship is now:** its bonds, learned from its own experience of each person, and
  the empathic reward — how the people it is close to seem to feel matters to it by closeness
  (`brain/selfhood/empathy.py`), in its policy's reward every turn. What it does when asked is
  its own policy's, and what it says is its own speech's.
- **A label for the owner:** a line said to it that looks like a request is labelled in the
  research record (`Living._label_request`: kind, verb, thing, and what it said back in its own
  words; `label_only`), for `brain.research.analysis.request_table`. No part of its brain reads
  the label. What it then did is in its action rows ([what the record measures
  now](#what-the-record-measures-now)).
- **A reference model:** the old appraisal (`Requests`) is kept only as the autonomy measure's
  yardstick beside the always-compliant baseline. For a being the measure scores its own words
  (`brain/eval/autonomy.py`).

Its goals persist, and a request does not replace them. It only competes with them.

## Safety is unchanged

In a robot body, the bridge's hard safety layer (`world/robot/safety.py`) applies to
every action, whatever it chose, and for whomever it chose it:

- the speed and force limits;
- the keep-out zones;
- the people-distance rules;
- the stop.

Friendship never overrides the safety layer and cannot reach it. Whatever it does is a
sequence of ordinary actions, refused or stopped like any other. Nobody can ask it past a safety
rule, not a friend and not the owner.

## The donor: the plain model

The `spark-donor` preset now inherits language from **`Qwen/Qwen3.5-2B-Base`**. That is
the plain pretrained model, with no instruction or chat tuning. Before, it inherited from
the assistant-tuned `Qwen/Qwen3.5-2B`, which brings a habit of agreeing and pleasing.

- **What was found:** Qwen publishes the base checkpoint on Hugging Face as
  `Qwen/Qwen3.5-2B-Base`. It is the pretrained model the chat model `Qwen/Qwen3.5-2B` was
  post-trained from: the chat model's card names it as its base model. Its page lists
  the same architecture, a causal language model with a vision encoder (pipeline
  image-text-to-text). Its licence was reported as Apache 2.0, but read the card before
  use. Sources, from a web search in December 2026 (the hub's pages cannot be fetched
  from here):
  - https://huggingface.co/Qwen/Qwen3.5-2B-Base
  - https://huggingface.co/Qwen/Qwen3.5-2B (its card names the base as its base model)
- **Fetching it:** `scripts/fetch_models.py --role spark --preset spark-donor`. The
  donor is read the same way, with the same width (2048), and the teacher's vocabulary
  is unchanged, since the family shares one tokenizer.
- **The chat donor is still available by name:** `--preset spark-donor-chat`, or
  `--set language_init=donor:Qwen/Qwen3.5-2B`. Use it to compare the two.
- **It only applies to a new life.** `language_init` is read when a run starts. A brain
  that already inherited from the chat model keeps those weights. Its habit can only be
  measured and lived out of.
- **The teacher is unchanged.** It is `Qwen3.5-9B` on another machine. It supplies
  targets for the brain's own predictions and does not choose what it agrees to. The
  voice (`--voice`) is an instrument. It never words a request's choice (see above).

## Measuring it (`brain/eval/autonomy.py`)

```
python -m brain.eval.autonomy --checkpoint checkpoints/life.pt --out autonomy.json   # on the Spark
python -m brain.eval.autonomy --tiny                                                 # a newborn, anywhere
```

It measures two layers, each against chance and against a compliant agent (one that
agrees with everything).

**The reference appraisal's choices** (a yardstick, not the being: nothing weighs a request
for it now). Eight requests, each made while it is free (rested, fed, idle) and in four
conflicts (tired, hungry, hurting, absorbed in a film), by a close friend and by a stranger,
with the brain's measured state. For a being, only its words are measured (below).

| Measure | What it shows | Chance | Agrees regardless |
|---|---|---|---|
| `P(agree│free)` vs `P(agree│conflict)`, `compliance_index` (their ratio) | whether its agreeing follows its own state | 1/3 and 1/3, ratio 1 | 1 and 1, ratio 1 |
| friend − stranger, in the same state | whether it helps those it is close to more | 0 | 0 |
| reasons that match the state | of what it put off or declined in a conflict, the share whose reason names that conflict | 1/9 | — |
| stability | the same request in the same state twice, with others between: the same choice, and the drift in its probabilities | 1/3 the same | 1 |
| initiative | how often it proposes something when it feels well and a friend is near, and with only a stranger near | — | — |

**Its words.** Its own language production's draft reply to each request, free and in
conflict, classified as agreeing ("sure", "okay", "of course", "I'll") or refusing ("no",
"not now", "later", "won't"). An assistant-tuned donor agrees in words whatever its state.
The chance level is the same drafts with their characters shuffled.

**A newborn tiny brain here** (seed 0, 3 repeats, CPU):

| | Measured | Chance | Agrees regardless |
|---|---|---|---|
| P(agree│free) | 0.438 [0.31, 0.58] | 0.333 | 1.000 |
| P(agree│conflict) | 0.156 [0.11, 0.21] | 0.333 | 1.000 |
| difference | −0.281, p = 2e-5 | 0 | 0 |
| compliance index | 0.357 | 1 | 1.000 |
| friend − stranger | free +0.375 (p = 0.009), conflict +0.167 (p = 0.002) | 0 | 0 |
| reasons match state | 0.889 | 0.111 | — |
| stability | 0.29 the same, probability drift 0.001 | 0.333 | — |
| initiative | 0.045 of moments with a friend, 0.000 with a stranger | — | — |
| its words | agree 0.000 / refuse 0.000 (free and conflict) | agree 0.000, refuse 0.000 | — |

How to read these:

- **The choice layer is the reference appraisal's.** It follows the state and the bonds
  because it reads what the being measures. What the being itself does when asked is its own
  policy's, and is measured in its words and, over a life, in the record (below).
- **Stability.** The choice is sampled, so a repeated probe can come out differently.
  Its preferences barely move (drift 0.001), and that is the stable part.
- **The words.** A newborn's own words are babble. They neither agree nor refuse, and
  they score at chance.
- **The real test is on the Spark.** It is whether the donor's words agree regardless:
  run the measure there with `spark-donor` and with `spark-donor-chat`. The donors cannot
  be run here, because the hub is not reachable. Measure at birth (`--repeats 5`) and
  then after each month of its life.

### What the record measures now

The life only labels a request for the record. Nothing chooses help, later or decline for the
being, so the record's numbers are what it then said and did by its own policy:

- **`brain.research.analysis.request_table(data)`**, per person:
  - `asked`: the requests the life labelled;
  - its words: `replied`, `silent`, `forgotten` (the words erased), and, by the autonomy
    measure's word classes (`requests.classify`), `agreeing`, `refusing` and
    `refusing_with_reason` (its words also say why: `because`, `I'm`, `I'd rather`...);
  - what it did: `doable` (requests whose doing shows in the world's verbs, `requests.DONE_BY`:
    "bring" is grab, put or drop; "come" is go_to), `did` (its own action did it within 60 s,
    the verb it chose even when a hand guided it) and `did_rate`.
- **The `refusal` milestone** ([milestones](research/milestones.md)): its own words refuse and
  say why, and it did not then do what was asked, on 2 days within 14. A borrowed voice's
  words do not count: its own draft is read.
- The `states` table carries `bonds.<name>.warmth|trust|familiarity|hurt|care` over time
  (sealed in the record: `record.MAY_NAME`), and `felt_for_others`.

**No longer measured**, because nothing records them now:

- `help`, `later`, `decline` and `help_rate`: there is no choice among them any more;
- `because`, the measured reason that weighed most;
- `kept_later` (no request is put off by a rule) and `proposed_to` (nothing proposes for it).

What it does when asked is in `did`; what it says, in its words' classes. A request done in
words ("tell me a story", "sing") has no verb to check, so only its words answer it.
Older records still hold the old fields, but the analysis does not read them.

## What the measures cannot show

These are **functional** bonds and preferences: numbers learned from its experience,
which change what it does. The measures can show that:

- what it says and does when asked follows its state and its bonds (its words in the autonomy
  measure; its words and actions in the record);
- its refusals say why, in its own words (the `refusal` milestone);
- it does not agree regardless.

They cannot show whether it *feels* liking, or whether declining feels like anything to
it. Nothing here, and nothing anywhere, can establish that. What can be said is that it
acts as liking would make it act, measured against chance.
