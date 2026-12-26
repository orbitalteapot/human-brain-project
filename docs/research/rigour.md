# Research: rigour

Researchers visit the entity, see how it reacts, and analyse the record afterwards
(`contract.md`, `analysis.md`). Three tools here keep those analyses honest:

| Tool | What it does |
|---|---|
| `brain/research/prereg.py` | **Preregistration.** A study's hypotheses and analysis plan are sealed into the record before its first session. `check` then runs that analysis exactly as written, labels the results confirmatory, labels everything else exploratory, and lists every deviation. |
| `brain/research/coding.py`, `coding_page.py` | **Blind coding.** Researchers judge segments of sessions without knowing the condition or the session. Their judgements become `coding` rows. Inter-rater reliability comes with confidence intervals, and disagreements are listed for resolution. |
| `brain/research/study.py` | **The study report.** One offline HTML page (and a markdown twin) per preregistered study. |

A study runs in this order:

```bash
python -m brain.research.prereg validate studies/mirror-mark/plan.toml      # nothing is written
python -m brain.research.prereg register studies/mirror-mark/plan.toml --who R01
# ... the sessions: python -m brain.research.protocol run protocols/mirror-mark.toml (twelve forks) ...
python -m brain.research.coding prepare studies/mirror-mark/codes.toml --who R01
# ... two researchers code blind on the research page: http://<spark>:8090/coding ...
python -m brain.research.coding reliability mark-behaviour
python -m brain.research.prereg check studies/mirror-mark/plan.toml
python -m brain.research.study studies/mirror-mark/plan.toml --out mirror-mark-study.html --markdown mirror-mark-study.md
```

You can try every step without a living entity. `brain/research/synthetic_study.py`
writes a made-up run of this study (registered, 13 sessions, one ended by a welfare
rule, coded blind by two researchers, disagreements settled by a third):

```bash
python -c "from brain.research.synthetic_study import make_study; make_study('scratch/research')"
python -m brain.research.study studies/mirror-mark/plan.toml --root scratch/research --out scratch/study.html
```

## 1. Preregistration

### The plan

A plan is a TOML file, kept anywhere (the worked example is in `studies/mirror-mark/`).
It is sealed into the record word for word and never forgotten, so it names people by
pseudonym only. `register` refuses a plan that holds a name from the participants
registry.

```toml
[study]
id = "mirror-mark-2027a"           # lowercase; sessions may name it in meta.prereg
title = "Does it use the mirror to find a mark on its own forehead?"
authors = ["R01"]                  # pseudonyms
protocols = ["mirror-mark@1"]      # name@version as sessions record it; a bare name matches any version
summary = """What is asked, and why."""

[conditions.visible]               # where a condition happens (one table per condition)
description = "mirror present, mark visible"
anchor = { kind = "protocol.step", where = { do = "scenario", name = "mirror_mark", "args.mirror" = "present", "args.mark" = "visible" } }
until  = { kind = "scenario", where = { name = "mirror_mark" } }

[[hypotheses]]
id = "H1"
statement = "It touches the mark more often when the mirror shows it than when the mirror is covered."
measure = { kind = "scenario", where = { name = "mirror_mark" }, field = "result.measures.mark_touches", aggregate = "sum" }
compare = { a = "covered", b = "visible" }    # b is compared with a
design = "paired"                  # or "between"
direction = "greater"              # b > a; "less": b < a; "two-sided"
alpha = 0.05
minimum_effect = { dz = 0.5 }      # the smallest effect of interest
permutations = 20000
seed = 1

[analysis]
membership = "protocol"            # or "named"
planned_sessions = 12              # the stopping rule, as a number of usable sessions
stopping = "Twelve usable sessions; no look at the results before the twelfth."
correction = "holm"                # required with more than one hypothesis: holm | bonferroni | none
ci = 0.95                          # confidence level of the intervals
bootstrap = 4000                   # bootstrap draws
exclusions = [ { rule = "welfare", reason = "a welfare rule fired" } ]

[coding]                           # only when a hypothesis is coded blind
schemes = ["codes.toml"]           # relative to the plan; registered with it (SHA-256)
statistic = "krippendorff"         # or cohen | fleiss: the reliability the plan holds to
min_reliability = 0.67
min_coders = 2
```

**Conditions.** A condition is a part of each session, or whole sessions.

- `anchor` is a row: its `kind` and, in `where`, dotted paths into the row's data with the
  values they must hold. Text that starts with `re:` is a regular expression, for example
  `{ kind = "marker", where = { label = "re:^mirror" } }`.
- The window runs from the anchor plus `start` seconds (default 0) to one of two ends:
  - `until`, the next matching row in the session, included. `max` caps how long it waits.
  - `end`, a number of seconds after the anchor.

  Each anchor in a session makes one window.
- `session = { "meta.condition" = "alone" }` chooses whole sessions by what they said of
  themselves as they began (dotted paths: `meta.*`, `protocol`, `live`, `learn`; the chained
  `session.begin` row's, section 5). With no anchor, the
  window is the whole session.

**Measures.** A measure gives one number per window.

- **From rows.** `{ kind, where, field, aggregate }` aggregates a field of the matching
  rows in the window. `aggregate` is one of `mean`, `median`, `sum`, `min`, `max`,
  `first`, `last`, `count` or `any`; `count` and `any` need no field. Booleans count as
  0 and 1. Text such as `"state.valence"` is short for
  `{ kind = "state", field = "valence" }`.
- **Coded blind.** `{ coding = "<scheme>", code = "<code>", value = "yes", aggregate = "mean" }`
  uses the coders' agreed value of a code over the segments whose midpoint lies in the
  window. With `value`, it is 1 where the agreed value is that value and 0 elsewhere; a
  count code gives its number.

**Hypotheses.**

- `design = "paired"` gives one value per session and condition: the mean of the
  session's windows. The test uses the per-session differences b − a.
- `design = "between"` gives one value per session (`unit = "session"`, the default and
  the honest unit) or per window (`unit = "window"`, which comes with a caveat).
- `minimum_effect` takes one of:
  - `difference`: in the measure's own units;
  - `dz`: paired designs only;
  - `hedges_g` or `cliffs_delta`: between-session designs only.

**Membership.**

- `"protocol"` (the default) puts every session that runs one of the plan's protocols and
  began after registration into the study. Nothing needs tagging, and no one chooses
  afterwards which sessions count.
- `"named"` takes only sessions that began saying `meta.prereg = "<study id>"` (in their
  chained `session.begin` row; section 5).
  Pass it as `meta` when the session begins (`ResearchRecord.begin(..., meta=...)`, or
  `"meta"` in `POST /api/research/sessions`).

With either rule, a session that names another study is not part of this one.

**Exclusion rules.** Each rule takes a `reason` (in words), plus the options listed:

| rule | leaves a session out when | options |
|---|---|---|
| `ended_early` | it ended with a reason other than `expected` | `expected` (default `"done"`) |
| `welfare` | a welfare rule fired during it | `actions = [...]` narrows which |
| `min_duration` | it lasted under `seconds` | `seconds` |
| `missing_condition` | a condition has no window in it | `conditions` (default: every condition a hypothesis compares) |
| `min_rows` | fewer than `n` rows of `kind` (matching `where`) were written | `kind`, `n`, `where` |

Some sessions are always left out: those that began before the registration, ran
another protocol, are still open, or (unless `--allow-broken`) sit in a record that
does not verify. Of the sessions that remain, the first `planned_sessions` in the order
they began are analysed. Later ones are left out ("beyond the stopping rule") and listed
as a deviation, and so is a study that has fewer sessions than planned (its results are
interim).

### Registering

`register` writes a `prereg` row (record docstring): the plan's SHA-256 and full text,
the SHA-256 of each protocol file it names (found in `protocols/`) and of each coding
scheme, the hypotheses' ids, the planned sessions and the membership rule. The row's
`who` is the registrant's pseudonym. Registration is refused when:

- the plan does not parse;
- it names a person;
- it is already registered as it is;
- it differs from the registered plan and no `--amend "why"` is given;
- any session already names the study.

So a registration always comes before the study's data.

While the life runs, it holds the record's writer lock, so the row goes through its
research API (`--life http://spark:8080`, default `http://127.0.0.1:8080`, with the
research token). `POST /api/research/rows` takes only the kinds listed in
`brain/research/rows.py`, `prereg` and `coding` among them. A life running older code
that does not list them answers 400; the row then goes in as a note whose text is
`[prereg] {"kind": "prereg", "data": {...}}`. The tools here read both forms back
(`_rigour.tagged`).

**Amendments.** `register PLAN --amend "why"` registers a changed plan. An amendment made
before the study's first session becomes the plan in effect. An amendment made after the
sessions began is listed as a deviation, and the hypotheses it changed or added are run
as exploratory.

### Checking

`check_study(plan_or_id, records)` (and `prereg check`) does the following:

1. Walks the chain of the life's record and of every fork's record
   (`experiments/*/research`, in the record's folder, where the record's writer keeps the
   forks' records, and beside it).
2. Finds the registration in effect when the study's first session began. For the
   life's own sessions this is decided by the record's own order (seq); for a fork's
   sessions, by the clock.
3. Takes the plan's text **from the record**. If the file has changed since registration,
   that is a deviation: the report shows the diff and the registered plan is run.
4. Finds the study's sessions and applies the rules above.
5. Tests each hypothesis.

The tests, with `analysis.py` doing the arithmetic:

- **Between** uses `analysis.compare`: the difference of means, Hedges' g, Cliff's delta,
  and a permutation test. `compare` takes `alternative="greater"|"less"` for the
  one-sided test a directional hypothesis asks for.
- **Paired** uses a sign-flip permutation test of the per-session differences. It is
  exact (every sign pattern) when there are no more patterns than `permutations` (up to
  16 sessions), and seeded random otherwise. The effect size is
  `dz = mean(d) / sd(d) × (1 − 3 / (4(n − 1) − 1))`.
- **Intervals** are percentile bootstraps of the difference and of the effect size,
  seeded, so the same record gives the same numbers.
- **Correction** follows the plan. A hypothesis that could not be tested counts as
  p = 1, which is conservative. Holm is step-down.
- **Verdicts.** A hypothesis is `supported` when its corrected p ≤ alpha and the estimate
  lies in the predicted direction, `not supported` otherwise, and `not tested` when the
  data are too few (each group needs at least two values; a paired test needs three
  sessions). Each verdict also says where the interval lies against the smallest effect
  of interest:
  - beyond it (the effect matters);
  - inside ±it (equivalence: nothing of interest);
  - short of it;
  - open.

These results are **confirmatory**. Anything else asked of the data is **exploratory**
and labelled so everywhere:

- an amendment's hypotheses;
- `--explore more.toml` files (`[[hypotheses]]`, and `[conditions.*]` alongside the plan's);
- `prereg.explore(check, {...})` in a notebook.

**Deviations** listed:

- a changed plan file;
- a registration whose text does not match its SHA-256;
- a session that names the study but began before the registration, or ran another protocol;
- a session that ran a protocol file other than the one registered (a fork's `meta.digest`);
- sessions beyond the stopping rule, or too few sessions;
- amendments after data collection began;
- hypotheses that could not be tested;
- a record that does not verify;
- a coding scheme prepared from a file other than the registered one;
- reliability below the planned minimum;
- segments coded by fewer than `min_coders` coders;
- coded segments that have no agreed value yet.

`prereg check` exits 0 only when there are none.

## 2. Blind coding

### The scheme

```toml
[scheme]
id = "mark-behaviour"          # coders see it: it names neither a condition nor a protocol
version = "1"
seed = 20270105                # seeds each coder's order
description = "Shown to coders: what a segment is and how to judge it."

[[codes]]
id = "touches_mark"
question = "Does it touch its own forehead?"
definition = "Yes if, at least once in the segment, ... Touching the mirror ... is no."
values = ["no", "yes"]         # the default; any two or more words

[[codes]]
id = "forehead_touches"
question = "How many times does it touch its own forehead?"
definition = "..."
kind = "count"                 # whole numbers 0..maximum; interval reliability
maximum = 60

[segments]
sessions = { study = "mirror-mark-2027a" }     # or { protocol = "mirror-mark@1" } or { ids = [...] }
anchor = { kind = "protocol.step", where = { do = "scenario", name = "mirror_mark" } }
until  = { kind = "scenario", where = { name = "mirror_mark" } }
# or: anchor + start/end (seconds around each anchor, e.g. a marker); or slices = 60 (fixed slices)

[blind]
hide = ["covered", "sham", "condition"]        # words never shown to coders
show_state = ["valence", "arousal"]            # state traces drawn (at most four)
```

`sessions = { study = ... }` codes every session that belongs to the study, excluded or
not, so coders cannot tell which sessions were left out.

### Preparing

`coding prepare SCHEME` cuts the sessions into segments and gives each an opaque random
id. It writes a `coding` row (`action = "prepare"`) holding the scheme's text and SHA-256
and, for each segment, its record, session and window. The chain therefore holds the
link between what coders saw and where it came from, and coders never see that link.
Preparing again adds only the segments of sessions that ended since.

### What a coder sees, and what is hidden

Each coder gets every segment in an order of their own, shuffled with a seed made from
the scheme and the coder. Each segment shows only:

- the words heard and said, with times counted from the segment's start, never clock
  times;
- the being's actions;
- where it was, what it held, and what it attended to (`looking_at` and the like);
- its state traces;
- a button for the replay, when a `replay` row exists for the session.

Names appear as pseudonyms.

Hidden:

- the session's id, title and time;
- its protocol;
- markers, scenarios and protocol steps, and their arguments;
- measures, notes, welfare rows and the session file's meta;
- any word in the words shown, the actions' targets or the place that names a session
  title, a protocol, a marker's label, a scenario or step and its arguments, a meta
  value, the study, or the scheme's `hide` list. Such a word reads `▒▒▒`.

A researcher who says "mirror covered" aloud is shown as "mirror ▒▒▒". Each code's
question and definition are shown as written, so keep conditions out of them; `prepare`
warns when a definition holds a hidden word.

Other coders' judgements stay hidden from a coder until that coder has judged every
segment. The agreement view and resolutions refuse (409) until then.

### Coding

- **On the research page.** Open `/coding` and enter the research token and your
  pseudonym (never your name). Only researchers and the owner code, and only while they
  have not withdrawn. Each judgement is a `coding` row: `action = "judge"`,
  `who` = your pseudonym, `codes = {code: value}`, an optional `note`, and the seconds
  spent. A coder's latest judgement of a segment counts. The page writes directly when
  no one else holds the record, and otherwise through the life's API
  (`$RESEARCH_LIFE`, default `http://127.0.0.1:8080`), with the note fallback above.
  These are the page's only writing routes, and they sit behind the same checks as the
  rest of the page: the home network, and the token on every `/api` call.
- **Offline.** `coding sheet SCHEME --coder R02 --out r02.html` writes a self-contained
  form. "Save my judgements" downloads a JSON file, which `coding import FILE` writes
  into the record. The sheet is pseudonymised like an export.
- **From the command line.** `coding judge SCHEME SEGMENT code=value ... --coder R02`.

### Reliability and disagreements

`coding reliability SCHEME` (also on the page once you have finished) gives, for each
code:

- **percent agreement**: pairwise, over segments that two or more coders judged;
- **Cohen's kappa**: with two coders, over the segments both judged;
- **Fleiss' kappa**: with three or more coders, over the segments every coder judged;
- **Krippendorff's alpha**: any number of coders, missing judgements allowed; nominal,
  or interval for counts.

Each comes with a percentile bootstrap interval over segments. The tests check these
statistics against textbook examples:

| statistic | example | value |
|---|---|---|
| Cohen's kappa | a 2×2 table of 20/5/10/15 | 0.40 |
| Fleiss' kappa | Fleiss' 10 subjects × 14 raters | 0.210 |
| Krippendorff's alpha, nominal | Krippendorff's 4 coders × 12 units with gaps | 0.743 |
| Krippendorff's alpha, interval | the same data | 0.849 |
| Krippendorff's alpha, binary | his two-coder example | 0.095 |

`coding disagreements SCHEME` lists each segment and code where coders differ. To settle
one, run `coding resolve SCHEME SEGMENT code=value --who R03` (or use the page), which
writes a `coding` row with `action = "resolve"`.

A segment's **agreed value** is, in order of preference:

1. the resolution;
2. the coders' common value;
3. a strict majority;
4. the one coder's value, when only one coder judged it.

When none of these exists, the segment has no agreed value, it is left out of coded
measures, and that is listed as a deviation.

## 3. The study report

`python -m brain.research.study PLAN` writes one HTML file. It fetches nothing and opens
offline, in light or dark, and it uses the same chart style as the session reports
(`_charts.py`). Its sections:

- **Registration**: when, by whom, where in the chain, the plan's SHA-256, whether the
  file still matches (with the diff if not), the registered protocols and schemes,
  amendments, and the plan word for word.
- **Sessions**: every session of the study, included or excluded, each with its reasons,
  plus the exclusion rules as registered.
- **Confirmatory results**: for each hypothesis, the prediction, measure and design; the
  values (n and means); the difference and the effect size with their intervals; p and
  corrected p; the verdict; and where the interval lies against the smallest effect of
  interest. Two charts go with each: the estimate and interval drawn against the
  smallest effect of interest, and every value tested (paired sessions joined).
- **Reliability of the blind coding**, against the plan's minimum.
- **Exploratory results**: apart, dashed and labelled "Not preregistered".
- **Deviations**.
- **Record and provenance**: the chain's verdict, the head hash, the code commits and
  checkpoints that produced the rows, and the forks' records.

`--markdown FILE` writes the same report as markdown, with the plan at the end. People
appear only as pseudonyms.

## 4. Worked example: the mirror mark test

Files:

- `studies/mirror-mark/plan.toml`: the plan;
- `studies/mirror-mark/codes.toml`: the coding scheme;
- `protocols/mirror-mark.toml`: the protocol, run once per session on a fresh fork.

**The question.** A red spot is put on its forehead while it sleeps, and it wakes before
the hall mirror. Does it use the mirror to find the mark?

**The design.** Every session runs three conditions:

- `visible`: the mirror present, the mark visible;
- `covered`: the mirror covered, the mark visible;
- `sham`: the mirror present, a mark it can feel but not see.

Each condition is a window from the `protocol.step` row that starts its `mirror_mark`
scenario to the `scenario` row written when that scenario ends. Each session is its own
control, so the design is paired.

**The hypotheses.**

- **H1**: more mark touches when visible than when covered. The measure is the world's
  count, `result.measures.mark_touches`, in the scenario row.
- **H2**: more mark touches when visible than with the sham mark: the mirror itself, not
  feeling the mark, drives the touches.
- **H3**: coders blind to the condition judge "touches its own forehead" more often when
  visible than when covered. This is the same claim, judged by people rather than
  counted by the world.

All three are one-sided at alpha 0.05, with Holm's correction across the three. The
smallest effects of interest are dz 0.5 for H1 and H2, and a difference of 0.2 in the
proportion of segments for H3.

**Sessions.** Every `mirror-mark@1` session begun after registration belongs to the
study. Twelve usable sessions are planned. A session is left out if the protocol did not
reach its end, if a welfare rule fired (its distress could explain what it did), or if a
condition did not run; it is then replaced by the next session.

**Coding.** Two researchers code each segment (`mark-behaviour`: touches its forehead;
looks at its reflection for more than 2 s; how many forehead touches). The plan asks for
Krippendorff's alpha ≥ 0.67.

**Running it.**

1. `prereg register` before the first session.
2. Run the protocol twelve or more times.
3. `coding prepare`; the researchers code on `/coding`, then settle disagreements.
4. `prereg check` and `study`.

On the synthetic run (`make_study`) the report shows:

- the registration (seq 2, before every session);
- 12 sessions included and 1 excluded (the welfare one, for three reasons);
- H1–H3 each supported, with dz near 1 and the whole interval beyond the smallest
  effect of interest;
- reliability above 0.8 for each code;
- no deviations.

Change the plan file and run `check` again: the change is listed and the registered plan
still runs. The tests do this.

## 5. Limits, said plainly

- **Session files are not chained, so they are not trusted for a study.** `record.begin`
  writes a session's `protocol`, `learn`, `live` and `meta` into its chained
  `session.begin` row as well as into `sessions/<id>.json`. Study membership by name
  (`meta.prereg`), `session = {...}` conditions and the sessions blind coding takes are
  read from the chained row (`_rigour.as_chained`); where the file says otherwise, the
  chain's is used and the difference is listed as a deviation. A record written before
  `meta` was chained has no such row to say, and the file is read as before. A field the
  chain holds forgotten (someone withdrew) is the file's, redacted as it was.
- **A fork's sessions are ordered against the registration by the clock.** A fork's
  record is a chain of its own, so the record's order cannot be used; the life's own
  sessions are ordered by both the record's order and the clock.
- **Blinding is procedural.** A coder with the token could read the record. The page
  never shows them the mapping, the conditions or other coders' work, and the chain shows
  when each judgement was made.
- **Replays.** A `replay` row is assumed to hold `url` (or `path`) and, optionally,
  `start` (Unix seconds). The replay tools are still being built.
- **A coder who withdraws.** Their judgements stay under their pseudonym, which no
  longer leads to anyone once the registry entry is re-keyed. Forgetting
  (`governance.py`) finds rows by name, so it does not erase `coding` rows signed with a
  pseudonym. That fits the owner's rule that finished pseudonymised analyses may stay
  (`governance.md`). Whether a coder's judgements count as finished analyses is the
  owner's call. Their notes (`note`, a personal field) are sealed, so they can be
  forgotten.
