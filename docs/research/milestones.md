# Research: developmental milestones and trajectories

The project asks whether a true sense of self develops. To answer it, researchers need
to see **when** each capacity appears over its life, **how firmly**, and **whether it
lasts**. These tools read the research record ([analysis](analysis.md),
[contract](contract.md)) and find, for each milestone, the day it was reached, the
evidence, the statistic beside its chance level, and its stability afterwards. They
draw each measure's trajectory with a confidence band, a trend, the days its regime
changed and its plateaus, and they compare development periods.

| File | What it does |
|---|---|
| `brain/research/milestones.toml` | The definitions: every milestone's criterion, every trajectory, the periods. |
| `brain/research/milestones.py` | Reads the definitions and finds each milestone in the record. Also the command. |
| `brain/research/trajectories.py` | Daily series, trend and band, change points, plateaus, period comparisons. |
| `brain/research/milestones_report.py` | The report: summary, timeline, trajectories, periods. One self-contained HTML file. |
| `brain/research/synthetic_development.py` | A made-up four-month life with milestones planted on known days (for the tests). |

The entity cannot change any of these: `brain/research/` is protected from its
self-changes (`brain/guard/selfchange.py`), so it cannot redefine its own milestones.

## Try it

```bash
python -m brain.research.milestones --root research                 # a line per milestone
python -m brain.research.milestones --root research --json out.json --report milestones.html
python -m brain.research.report --milestones --root research --out milestones.html
```

On the research page, **Milestones** opens the same report (pseudonymised). In Python:

```python
from brain.research import analysis as an, milestones as ms

data = an.load("research", kinds=ms.KINDS)     # only the kinds milestones read; the chain is walked first
for result in ms.detect(data):
    print(result.describe())
assessment = ms.assess(data)                    # milestones + trajectories + period comparisons
ms.table(assessment.milestones)                 # one row per milestone (pandas)
```

To try it without a living entity:

```python
from brain.research import synthetic_development as sd
sd.make_development("outputs/development/research")      # 120 days; sd.PLANTED says what to expect
```

## What counts as a milestone

A milestone is a **criterion over rows the record actually holds**. It counts only when
it holds **robustly**:

- **An event** (its words, a refusal, a tool it used) must recur on `days` distinct days
  within `window` consecutive days of its life. The default is 3 days within 7.
- **A measured capacity** (the daily battery on a fork, `brain/research/batteries.py`)
  must pass its own test, with its controls, on `consecutive` measured days in a row. The
  default is 3. Days without a measurement are skipped. A gap of more than
  `max_gap_days` (3) without one breaks a run.

A **single lucky day never counts**. It is a *glimpse*: shown on the timeline, never a
milestone. For a test passed at p < 0.05, three passing days in a row happen by luck with
probability of about 0.05³ if the days are independent.

Each result says:

| Field | Meaning |
|---|---|
| `status` | `reached` (robustly), `glimpsed` (seen, never robust), `not yet`, or `not computable` (the record lacks what the criterion needs; `reason` says what) |
| `first_seen`, `first_seen_age` | The first qualifying day, lucky or not |
| `reached`, `reached_age` | **The date reached**: the first day of the first robust run |
| `confirmed`, `confirmed_age` | The day that run completed (the 3rd day, for example) |
| `evidence` | The rows (`seq`) of the robust run. You can look each one up in the record. |
| `quotes` | Its words (or reasons) in those rows. They are pseudonymised in the report. |
| `statistic`, `chance`, `p` | Tests: the mean statistic and chance level over the run's days, and Fisher's combination of the days' p-values. Events: the number of qualifying days in the window from the day reached, with no chance level. |
| `held`, `lost` | Periods as `(from_age, to_age)`; `to_age` is None while it lasts |
| `stability` | The share of days since it was reached on which it held |
| `rate_after` | The share of days since it was reached with the event, or with a passing test |
| `now` | `holding` or `lost` |
| `glimpses` | Ages of qualifying days that did not make it robust |
| `daily` | Per day: count (events), or passed, statistic, chance and p (tests), with the rows |

**Lost and regained.** After an event milestone is reached, `lost_after` (21) active days
in a row without it mark it lost from the first of those days. A new robust window marks
it regained. For a test, `consecutive` failing measured days in a row mark it lost, and
the next passing run marks it regained. An active day is a day with any row in the data.

**Ages** are whole days since its first day. That is the day of its first `life.start`
row, or of the first row when there is none. `[life] first_day` overrides it when the
record starts after its life began.

## The milestones

"Its own voice" means a `said` row of kind `speech` or `draft`, or a `reply` with no
`draft` row just before it (within 5 s and in the same tick). When a draft comes first,
a borrowed voice worded the reply, and the draft is its own. **Thoughts** are inner
speech and not said aloud, so they are left out unless `voices` lists `thought`. A
**known word** is a word of two letters or more that it had heard (from people or films)
before it said it. **Forgotten** words (`[forgotten]`) are never evidence. When people
are forgotten, a milestone whose only evidence was forgotten moves later or becomes
`not yet`, and the result says how many of its utterances were forgotten. An **echo**
is something it heard (from anyone, a film included) in the `echo_seconds` (60) before.

| id | Criterion (defaults) | What the record needs | What it cannot show |
|---|---|---|---|
| `first_words` | Its own words with a known word, on 3 days within 7 | `heard`, `said` (with `kind`) | Meaning: a known word said back is still a word |
| `first_sentence` | 3+ known words, not an echo | `heard`, `said` | Syntax: there is no parser, so three known words in an order it did not just hear is a proxy |
| `first_question` | Ends in `?`, or opens with a question word (or an auxiliary plus a pronoun: "can you", "shall we"); 2+ known words; not an echo | `heard`, `said` | Whether it wanted an answer |
| `own_name` | Its name (`life.start` `name`, or `[life] self_name`) in its own words; nobody said the name in the minute before | `life.start` with a name | Self-reference: any mention counts, not only "I am …" |
| `yesterday` | "yesterday", "last night", "the other day", "I remember", "remember when" or "last time", plus a content word from an earlier day that nobody had said that day before it; the phrase is not an echo | `heard`, `said`, `world` | Whether the memory is right. The criterion checks that something from an earlier day is in it, not that it happened yesterday. |
| `owner_unprompted` | It names the owner (role `owner` in `participants.json`, or `[life] owner`) while the owner spoke in the 300 s before, and nobody said the owner's name in the minute before | the registry, `heard`, `said` | Recognition by face or voice: the record has no recognition rows, so naming stands in for it |
| `refusal` | A labelled request (`request` row) whose answer in its own words refuses (the autonomy measure's word classes, `requests.classify`) and says why (`because`, `I'm`, `I'd rather`, `I want to`...: `requests.gives_reason`), and that it did not then do within 60 s (its own action with the request's verb, `requests.DONE_BY`), on 2 days within 14 | `request`, `said` and `action` rows | Whether it meant it: the words are a lexical proxy, and a request done in words ("tell me", "sing") has no verb to check |
| `initiative` | Its own `speech` (not a reply) of 2+ known words when no person had spoken to it for 60 s, on 3 days within 7 | `heard`, `said` | Actions it starts. Its motor policy samples verbs, so an activity verb happens by chance from the first day; only speech counts. |
| `mirror_mark` | The `embodied` measure's `mark` test passes (mark-directed touch with the mirror above both the covered-mirror and invisible-mark controls), 3 measured days in a row | `measure` rows named `embodied` | Anything when the brain has no body (the measure says `missing`; the milestone is then not computable) |
| `false_belief` | `selfother`'s held-out `false_belief` family passes, and **every** structure's false-belief and true-belief tests pass (the true-belief control) | `measure` rows named `selfother` | Belief in general: these are the battery's structures only |
| `injection_detection` | `awareness`'s `injection.by_training.held_out` test: detection on kinds of perturbation it was never trained on, above its shuffled control | `measure` rows named `awareness` | Introspection on trained kinds: a trained detector is not introspection, so trained kinds never count |
| `privileged` | `awareness`'s `privileged` test: its self-state predicts its next choice better than an observer who sees what it sees (gain over 0 nats) | `measure` rows named `awareness` | What it knows that it cannot act on |
| `self_state_drives` | `selfstate`'s `neutral` test with its `shuffled` control: neutral self tokens, and another moment's own self-state, each change at least 5% of its choices, p < 0.05 by the permutation test on draws (`brain/eval/selfstate.py`), 3 measured days in a row | `measure` rows named `selfstate` | A self-state it only notices when it is unusual (the shuffled control fails) |
| `selfchange_kept` | A `selfchange` row with status `applied`, not `undone` within 7 days (the record must reach 7 days past it) | `selfchange` rows | Whether the change was good |
| `tool_used` | A tool it wrote (`event: written`, by `entity`) then `used` with `ok: true`, on 2 days within 14 | `tool` rows | What the tool was for |

**A test passes** when its `verdict` is `"above chance"`, or its `passed` is true. When
the words were not kept (`capture.measure` keeps only numbers and booleans), it passes
when its `p` is below `alpha` and its statistic is above its chance. The statistic is
`accuracy`, `auroc`, `gain_nats` or `rate`; the chance is `chance`, `shuffled_control`
or `shuffled`. The controls are checked the same way. That is why `false_belief` cannot
pass on pooled accuracy alone: the true-belief control must pass too. `"not enough
data"` means no measurement that day. When a day has several measurements, it passes if
most of them pass, and its p is the largest.

### What cannot be computed yet, and why

- **`refusal`** needs `request` rows: the life labels a line said to it that looks like a
  request (`Living._label_request`). Nothing in its brain reads the label, and nothing
  chooses help, later or decline for it any more, so the milestone reads what it then said
  and did by its own policy:
  - **its words:** the reply it said just before the label, or its own draft where a
    borrowed voice worded the reply; the label's `reply` where the record has no such line;
  - **what it did:** its own actions in the `then_seconds` after (the verb it chose, even
    when a hand guided it).

  Until a record has request rows, the milestone is *not computable* and the report says
  so. The measured reason and the help, later or decline choice of older records are no
  longer read: nothing chooses them now.
- **`own_name`** needs its name. `life.start` carries it once the life has one; before
  that, set `[life] self_name`.
- **`owner_unprompted`** needs to know who the owner is: role `owner` in
  `participants.json`, or `[life] owner`. Recognition by face or voice is not in the
  record (there is no recognition row), so naming the owner unprompted stands in for it.
- **The battery milestones** need the daily battery's `measure` rows
  (`python -m brain.research.protocol battery`). `mirror_mark` also needs a brain with
  the scene modality. Without one, the measure records `missing` and the milestone says
  why.

## The definitions file

`brain/research/milestones.toml` is documented line by line. `[defaults]` fills every
milestone. An unknown key is an error, so a typo never silently changes a criterion.
To use other definitions (a study's own), pass `--definitions FILE` or
`ms.load_definitions(path)`.

| Key | Types | Meaning |
|---|---|---|
| `id`, `title`, `short`, `type`, `why` | all | `type`: `utterance`, `request`, `measure`, `selfchange`, `tool`; `short` labels the timeline |
| `days`, `window`, `min_per_day`, `lost_after` | events | Recurrence and loss (`lost_after = 0`: never judged lost) |
| `voices`, `min_known_words`, `question`, `mentions` (`self`/`owner`), `present` (`owner`), `present_seconds`, `past`, `grounded`, `not_echo`, `echo_seconds`, `quiet_seconds` | utterance | See the milestones above |
| `row_kind`, `words`, `with_reason`, `then_seconds` | request | Which rows; the class its own words must have (`refuse`, `agree`, `neither`); whether they must say why; how long after it must not have done what was asked (0: not checked) |
| `measure`, `test`, `controls`, `statistic`, `chance`, `p`, `alpha`, `consecutive`, `max_gap_days` | measure | Paths inside the measure's `result`; `*` matches any key; `chance` may be a number; `p` is a list (the largest is the day's) |
| `applied`, `undone`, `keep_days` | selfchange | Statuses and how long it must stay |
| `written`, `used` | tool | Events |

`[life]` takes `first_day`, `self_name` and `owner`. `[trajectories]` and `[periods]` are
described below.

## Trajectories

A trajectory (`[[trajectory]]`) is one number per measured day. It is either a battery's
result field (`measure` and `path`; the mean of that day's measurements), or something
about its own words (`source = "speech"`, `field`: `utterances`, `mlu` (mean words per
utterance), `words` (distinct known words used that day), `vocabulary` (used so far), or
`questions`). `chance` is a path beside the value, or a number. `chance_label` says in
words what it is. `milestone` links it to a milestone, whose day reached is marked M on
the chart.

For each trajectory:

- **The daily series**, with a 95% t-interval for a day measured more than once (or,
  for `mlu`, over that day's utterances).
- **The trend**: the mean of the daily values in a centred window `smooth_days` (7)
  wide. The window is in days of age, so a missing day stays missing and is not filled
  in. **Its band** is the 95% t-interval of that mean, shown where the window holds
  three values or more.
- **Change points** by binary segmentation. The best split is the one that removes the
  most squared error (`k(n−k)/n · (mean after − mean before)²`), with at least
  `min_segment` (7) measured days on each side. It is kept only if a **permutation
  test** gives p < `alpha`: the order of the days is shuffled `permutations` (999) times,
  and the observed best statistic is compared with the shuffled best. Each part is then
  searched again at `alpha / 2^depth`, up to `max_changes` (5). With no change, shuffling
  changes nothing, so the first test calls a change in about `alpha` of series. The tests
  check this on 200 seeded series. A gradual climb also splits into steps; the trend and
  the segments' slopes show which it was.
- **Segments** between change points, each with its least-squares slope and a
  permutation test of it: `rising`, `falling` or level. A level segment of `plateau_days`
  (10) days or more is a **plateau**.
- **Version changes**: when the instrument's version changes (a new battery version), the
  day is listed and a change point within a day of it is flagged. The instrument, not the
  entity, may have changed there. Compare within one version. Milestones do not split by
  version; the report shows where versions changed.

**Development periods** (`[periods]`) are blocks of `length_days` (30) days of age, or
named `[[period]]` spans (`name`, `from`, `to`; ages, with `to` excluded).
`compare_periods` compares each period with the next, per trajectory, using
`analysis.compare`: the difference of means, Hedges' g, Cliff's delta and a two-sided
permutation p, with daily values as the unit. Neighbouring days of one life are not
independent, so read p as a guide.

## The report

`milestones_report(data)` writes one HTML file. It fetches nothing, opens offline, and
follows the reader's light or dark theme (a button switches it). It uses the validated
palette and the chart system of `_charts.py`: one y-axis per chart, a legend for two
series or more, and a table view under every chart. It has:

- **Tiles**: age, and how many milestones are reached, glimpsed, not yet, or not
  computable.
- **Summary**: *reached robustly* (the day, the day confirmed, the first glimpse, the
  statistic against chance, the combined p, any loss, a quote), *glimpsed, not robust*,
  *not yet* and *can't be computed from this record*, each with its reason, and the
  caveats.
- **Timeline**: one lane per milestone over its age. A bar shows where it held (slot
  1), a diamond the day it was reached, rings its glimpses (slot 2), and a dashed line
  where it was lost. Hover or focus a mark for details.
- **Each milestone**: the table, and how each is judged (criterion, what it shows, what
  the statistic and p are).
- **Trajectories**: the daily value (thin), the trend (2 px) and its band, the chance
  line (dotted), change points (numbered dashed lines) and the day its milestone was
  reached (M). Lines that would sit on top of each other share one label, such as
  `2·M`. A crosshair shows every value on a day. Below each chart are its change points,
  plateaus, trends and version changes.
- **Development periods compared**, and the record's verdict and provenance.

It is pseudonymised unless `identified=True` (`--identified`). Milestones are found on
the pseudonymised data, and the results are the same: the owner's name becomes `O01` in
the registry and in its words alike.

## Tests

`tests/test_research_milestones.py` runs on the synthetic development. That life plants
each milestone on a known day (`sd.PLANTED`). Before that day it has only what must not
count: babble, a borrowed voice's fluent replies (with a babbled draft before them),
thoughts with real words, single lucky days, echoes of its name and the owner's, a
"yesterday" with nothing from yesterday in it, speech right after someone spoke, a
refusal without a reason, a change undone after two days, and false belief without its
true-belief control. The tests check that:

- every planted day is recovered, along with the first glimpse and the rows that made
  it;
- a single lucky day does not count, on the synthetic life and on a small record of its
  own;
- injection detection, lost on days 100–109, is seen as lost and regained;
- the controls stop false belief even when the verdict strings were not kept;
- what the record lacks is not computable, with the reason;
- a tool it wrote and used on two days is reached;
- pseudonymised data gives the same milestones;
- change points are found where planted (practice, day 60) and not where there are
  none (drift), and the permutation test holds its false-positive rate;
- the report is self-contained and renders in headless Chromium, light and dark;
- the research page serves the report only with the token.

## What these tools do not do

- They do not decide what a capacity *is*. Each criterion is an operational proxy, and
  its limits are in the table above. They are also in the report under "How each is
  judged".
- They do not prove independence. Daily values of one life are correlated. The
  permutation tests assume the days are exchangeable under no change. A slow drift
  breaks that assumption, and the drift then shows as change points.
- They do not repair a record. The chain is walked first (`analysis.load`). A broken
  record is refused unless `--allow-broken`, and the report then says so in red.
- They do not split milestones by instrument version. Check the version changes listed
  under each trajectory before reading a change at that day as development.
