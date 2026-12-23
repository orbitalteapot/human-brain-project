# The night: 01:00–05:00

The brain changes at night. The day supplies the material: what it lived, heard and was
told. Between 01:00 and 05:00 (local time on the Spark), `night.py` puts that into the
brain, and the brain is done by morning. **Nothing waits for a week of training.** Every
change made in a night is measured that same night and kept or undone before the
window closes.

| Phase | Share of the night | What it does | Kept only if |
|---|---|---|---|
| **consolidate** | 20% | What it was told reaches the weights, mixed with replay of what it already knew | Held-out text got no worse than 2% |
| **practice** | 30% | It answers checkable questions — who said it, how it knows, what it was told, what it read, what someone who did not see believes — by its own likelihood, then learns the right answers, its self-predictions, and when its confidence is right | As above; its confidence training only if its error on held-back items did not rise |
| **connect** | 30% | **New connections form between regions** where the evidence says they would help; mature ones that never came to matter are pruned | As above, for the round that trained them |
| **tune** | 20% | It trains its core the way it has learned works for it, or grows a workspace layer | As above |

Each phase gets its share of the time *left*, so a phase that runs long leaves the
others less, not the morning. The last 15 minutes are kept for measuring and saving. A
phase with under a minute left is skipped and says so. A phase that fails is reported,
and the night goes on.

## Practice

Practice is the main training for the self (`brain/agency/practice.py`). Every question
is multiple choice, so it is answered from the first night by the likelihood its own
language gives each option; its confidence is its metacognition head reading that
answer. Each family has structures it practises and structures it never does — second-
order belief and deception for false belief, quotes cut to fragments, things you said in
conversation for "how do you know", the reverse direction for told facts, continuing a
passage, and "will I ask for help?". `/selfother` in `talk.py` measures only those, each
against controls (chance; true-belief versions where answering "where it was" is wrong;
the options shuffled; for self-prediction, an observer who knows only the item type and
the same words with its self taken out), and reports what it practised separately, as
practised. `/practice [N]` practises while you watch. `selfcheck.py` reads both logs
(`<checkpoint>.practice.jsonl`, `.selfother.jsonl`).

## Setting it up

From cron, every night at 01:00:

```cron
0 1 * * *  cd /path/to/human-brain-project && python night.py --checkpoint checkpoints/brain.pt --corpora corpora >> checkpoints/night.log 2>&1
```

Or a systemd timer (`~/.config/systemd/user/brain-night.timer` with `OnCalendar=*-*-* 01:00`,
and a matching `.service` that runs the same command). `--window 23:30-04:00` moves the
night, and `--wait` starts now and sleeps when the window opens.

`night.py` will not touch a checkpoint a training run is writing. A conversation left
open overnight keeps talking with the brain it loaded. Restart `talk.py` in the morning
to talk to the rested one.

## What a night on the small test brain did (CPU, a 21-minute window)

```
Night 17:15-17:36: slept 17:15 to 17:17
  consolidate   1.6 min  Slept 1999 steps in 96s on 477 new bytes of the journal
  connect       0.0 min  not part of this brain yet
  tune          0.1 min  Tuned with 'gentle' (not tried yet): 100 steps, learned +0.0062 nats, forgetting -0.51% — kept
```

On the Spark, four hours is roughly 10–40 thousand text steps, or a few thousand media
steps, depending on the batch. That figure is an estimate; the first real night will
measure it.

## New connections

The region wiring is no longer fixed. `brain/regions/connectome.py` lets any region grow a
pathway to any region the anatomy does not already connect it to:

- **A pathway carries the source's activity from the previous moment** into the
  target's input. It is a long-range connection with a delay, so it can never form a
  loop within a moment.
- **It is born silent.** Its output weights start at zero, so at birth the brain
  computes exactly what it did. It only comes to matter as training gives it a use.
- **Where to grow is measured.** For every candidate, the night tracks how consistently
  the source's activity lines up with the target's error signal. That is the gradient a
  new connection would receive (the rule sparse training uses to grow synapses), here
  applied to whole regions.
- **It grows only on evidence.** The score is compared with the same statistic computed
  on rows paired at random, so an unrelated pair scores about 1. On synthetic data, the
  one real relation scored 9.6× chance and every unrelated pair 0.8–1.5×. A pathway
  forms only above 3×.
- **Pruning.** Once a pathway is mature, if its output is still a negligible fraction of
  its target's input, it is removed.
- **Development.** Up to four new pathways a night in childhood, one in adulthood.
  Pruning grows stricter through adolescence. The total stays within a budget.

The connect phase runs once the connectome is part of the brain's forward pass. That
integration is the next step; until then the phase reports "not part of this brain yet".
