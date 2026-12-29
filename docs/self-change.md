# Changing itself: its code, its helpers, its core

The being may change three things about itself. Each change is measured, kept only if it
passes, recorded, and reversible. The lines it cannot cross are drawn by code it cannot
edit (`brain/guard/`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/self-change-dark.svg">
  <img alt="How it changes itself: each night the improve phase aims at its weakest measured skill, chooses a means (practise it, write a helper, change its code, tune its core) and keeps it only if the target rose more than a control did. A change to its code goes from the night on the Spark through the code relay (by night only, within the owner's budget, names stripped) and over TLS to the code writer on the gateway PC, which asks the Anthropic Messages API; the files come back, and the night sends them as a diff over a socket to the gate's own process, under its own account, the only one that may write its code; it refuses a protected path by its own list and runs the whole test suite on a contained copy; a kept change is committed by the gate as Self-change, measured the next night and undone by the gate if worse. Out of its reach: the gate and sandbox, how it is measured, its world and rewards, the code relay and writer, the keys, the record, and any file of its code but through the gate." src="img/self-change-light.svg" width="100%">
</picture>

| What | How it decides | What decides whether it is kept | Undo |
|---|---|---|---|
| **Its core** (`/tune`) | It picks a training plan (speed, mix of new and known, length) or **growing** its workspace by a layer. It learns which plans help from what each did. | Sleep's guard: held-out text it never trains on must not get worse by more than 2%. Otherwise every weight, the target, the clock and the schedule are restored. | Automatic |
| **Its helpers** (tools it writes) | It writes them when a task needs one. | With `--self-approve-tools on` and containment holding, it approves them itself, and they **always run contained**: your files hidden, no network, nothing writable outside their own directory. Network still needs you. | `/reject`, or delete from `workspace/tools` |
| **Its code** (`/improve [why]`, and the night's `code` means) | It acts for a reason you give, or for the weakness its night measured. At night the Claude model you chose at setup writes the change ([below](#who-writes-its-code-changes)); by day, or without a code writer, its voice writes a diff. | The **gate's own process** ([below](#the-gates-own-process)), as an account of its own: the **whole test suite**, run contained on a copy of the code. In `auto` mode a change that passes is committed under the author `Self-change` and runs from the next start. In `propose` mode it waits for you. Nothing is ever pushed. The life cannot write its code itself. | `/changes undo ID`, `./hbp changes undo ID` (a revert commit, by the gate) |

## Improving itself, every night

The night's last phase, `improve` (`brain/agency/improve.py`), is where it uses all of
the above on purpose, for a weakness it measured, and learns which of them work.

1. **What to improve.** It surveys itself (`brain/eval/improvement.py`): every family of
   questions on structures it never practises, three tool families where a small program
   genuinely helps (arithmetic, weekdays, sorting), whether its self-predictions come
   true, whether its confidence separates right from wrong, how much of held-out text it
   would have said itself, and any registered probe (an embodied or memory battery). What
   it lived by day is read beside that. The weakest, on a scale from chance to perfect,
   is the target, with the reason logged in a sentence. A target that has not moved in
   three tries is set aside for two nights. The survey keeps to a third of the phase's
   time: it asks an item of each family in turn and stops at its deadline, so on a slow
   brain or a short night it scores fewer items of every family, says how many
   (`3-4 of 24 items per family scored`), and is compared after a means on the same items
   only ([night.md](night.md#ending-on-time-whatever-the-brains-size)).
2. **How.** It chooses among **practice** (questions of that family lived as turns, then
   learned through sleep's guard), **helper** (it writes a helper — with its voice from
   examples, or from the calculators and counters it knows — approves it itself only
   where you allow it and containment holds, tests it on what it practises, and keeps it
   only if using it raised held-out accuracy), **code** (`write_change` through the gate;
   its effect is measured the next night and a change that made things worse is undone
   with the gate's undo) and **tune** (the Tuner's plans, growth included). Untried means
   come first, ordered by what worked for the same kind of weakness; after that, by what
   each has done for this target.
3. **Kept or undone.** Each means is measured before and after on the target and on a
   control family it was not aimed at. It is kept only if the target rose *more than the
   control did*; a target without a comparable control (calibration, self-prediction,
   held-out text) must rise beyond chance on its own (p < 0.05, paired). It is also
   undone if any other domain it measured fell significantly: one control family cannot
   see side effects elsewhere, and the twin runs showed they happen. Undone means undone
   to the bit. Calibration and self-prediction are measured on its *own* answers (the
   ones its confidence reads), so a helper changes what it can do, not what is measured of
   how well it knows itself. The measure lives in `brain/eval/`, which it cannot edit.
4. **It uses what it made.** Each night it lives a few questions of every family it has a
   helper for with `use_tool` offered to its policy, credited by whether the answer was
   right; how often it reached for the helper and how right it was when it did and did
   not is logged (`<checkpoint>.tooluse.jsonl`). By day its helpers are in its tool
   catalogue, and with no voice its `use_tool` asks them directly.

`/improve-status` in `talk.py` shows what it aimed at, which means it chose and why,
what happened, and what it has learned about its means (`/improve-status` at a life's
terminal too). Its code changes are written by the code writer where there is one
(`--code-writer`, which `./hbp` sets: [below](#who-writes-its-code-changes)); otherwise
`night.py --voice MODEL` lets it write helpers and code changes with a borrowed model (a
life, `live_in_world.py`/`run_life.py`, uses its Mind's `--voice`, and takes the same
`--self-change`, `--self-approve-tools` and `--code-writer`); with neither it cannot change
its code, and writes only the helpers it already knows how to write. The honest test of the
whole phase is `scripts/measure_improvement.py`: twin brains living the same nights with
and without it, the phase credited only with what its target gained beyond the twin.

## Who writes its code changes

**Your decision: Claude, through the Anthropic API, at night only.** By day its words stay
its own (its voice, if it has one, or nothing borrowed at all). At night, when the improve
phase chooses to change its code for the weakness it measured, the change is written by
the Claude model you chose at setup, and judged by the gate exactly as one its voice wrote:
the same rules, the same whole test suite on a copy, contained, kept only if every test
passes, never a protected path. The borrowed model is the writer of changes the night has
decided to make, never someone it talks with.

**Until you give it a key: its home advisor, small changes only** (`world/home_writer.py`). A first
deployment has no API key, and without any writer self-change cannot happen at all. Where the
advisor runs beside the life (docs/advisor.md), `./hbp` gives the life `--home-writer` and the night
asks the advisor instead: the same two request shapes, the same checks before and after, the same
gate. It takes only files small enough for its 8,192-token context (about 7,000 characters), at most
six requests a night, none on a night the advisor yields its memory to training, and nothing leaves
the house. Your Claude writer, once set up, is always asked first. `./hbp code-writer` (or the
console's Nights, "Who writes its code changes") turns either on or off, and sets the model and the
budget; the API key is given only at the gateway PC's terminal.

```
 ── the Spark (offline) ────────────────────────────────────    ── the gateway PC ───────────────────────────
 the night (hbp-life)            code-relay (hbp-code-relay)       web-net: the public internet, never the house
 ┌─────────────────────┐ Unix    ┌──────────────────────────┐ door ┌───────────────────────────┐
 │ improve: code means │───────▶│ by night only (its clock) │─────▶│ code-writer (hbp-code-    │──▶ the Anthropic
 │  choose the files   │ socket  │ two request shapes only   │ TLS  │ writer): your API key, its│    API (streamed,
 │  write them whole   │ SO_PEER │ names, emails, phones out │ 1.3  │ own file (0600); your     │    structured)
 │ ──▶ the gate        │ CRED    │ participants, the record: │ PSK  │ model; your budget again  │
 │ (whole suite,       │◀───────│   refused                 │:47481│ by its own night          │
 │  contained)         │ files   │ your budget a night       │◀─────│ checks the answer: paths, │
 └─────────────────────┘ only    │ every exchange: a sealed  │      │ sizes, protected set      │
                                 │ code_writer row           │      └───────────────────────────┘
                                 └──────────────────────────┘
```

1. **The night chooses the means** (`brain/agency/improve.py`). `code` is feasible when
   the life was started with `--code-writer` (the relay's socket; `./hbp` sets it on a
   Spark whose gateway runs on another PC, and on one machine with a code writer of its
   own), the relay says the code writer is configured, reachable and open (the night), and
   tonight's budget has two requests left (a change takes two).
2. **The files are chosen.** The night sends the weakness it measured (a sentence), its
   test results (tonight's measurements, and how the gate judged its last code change, with
   the tail of the test run if it failed) and the catalogue of files it may change (their
   paths and the first line of each docstring). The answer is up to three of those paths.
3. **The change is written.** The night sends the same with the whole contents of those
   files; the answer is the whole new contents of each file changed or added (whole files
   are safer to apply than a diff). Its summary and its reasons go into the record, never
   to the being: what comes back to it is files.
4. **The gate judges it.** The night turns the files into a diff (a file that exists and
   was not sent is refused: the writer never saw it) and proposes it to the gate, which
   decides as always. A kept change is measured the next night and undone if it made
   things worse.

**Where each part runs, and what it holds.**

| | |
|---|---|
| **The code writer** (`world/code_writer.py`, service `code-writer`) | On the gateway PC, beside its computer's web gateway, in the same namespace and behind the same wall (`web-net`: the public internet, never the house; it does not start unless a home address is refused by the kernel), as its own account (`hbp-code-writer`, 10007). Your API key is a file in its own settings volume (`/etc/hbp/code-writer.key`, 0600, its account's), copied there from `./hbp setup gateway --code-writer-key-file PATH`; it is read at each request and handed to the SDK, and nothing else mounts that volume. It answers the Spark's address alone, on its own port (47481), over the same TLS 1.3 link with the same pre-shared key as the web relay (`./hbp pair gateway`); on one machine, the relay's account alone on a socket. It checks every request again (the shapes, the paths, the sizes) and every answer (paths, sizes, the protected set), keeps your budget again by its own night, and logs when, what kind, refused or not, the tokens and the stop reason: never what was asked, what came back or the key |
| **The code relay** (`world/code_relay.py`, service `code-relay`) | On the Spark, as its own account (`hbp-code-relay`, 10006), outside the being's reach (`world/` is protected). It answers the life's account (and yours, for the key check) on `/run/hbp-code/code.sock` (`SO_PEERCRED`); its one way out is the door's port to the gateway PC's code writer. It holds the pairing key, never the API key |
| **The record** | Every exchange is one `code_writer` row, sealed, written through the record's writer by the relay's account, which may write those rows and nothing else; the life may not write them ([research/capture.md](research/capture.md#what-is-captured)) |

**What the relay enforces** (`world/code_relay.py`), whatever the being's code asks:

* **The night only**, by its own clock, on the house's wall clock (the life's `--window`,
  01:00–05:00 by default, as the record's writer keeps it for the welfare pause). By day every
  request is refused, so code the being changes cannot make the borrowed model a daytime
  voice. A request never outlives the window: it is given at most what is left of it (and at
  most half an hour), and the code writer stops reading an answer at that deadline.
* **Only the two request shapes**: the files (non-protected code or text paths: `.py`, `.md`,
  `.txt`, `.toml`, `.yaml`; at most 4 files, 120 kB each, 240 kB together), the weakness (2,000
  characters) and the test results (16,000 characters). Anything else is refused.
* **Your budget a night** (set on the gateway PC): at most 5 requests, 250,000 input tokens
  (cache reads and writes included) and 60,000 output tokens by default, counted from each
  response's `usage`; `max_tokens` is 64,000 or what is left of tonight's output, whichever is
  smaller; a request whose estimated input would pass the cap is refused before it leaves.
* **What leaves the house**, below.

**What leaves the house**: code and its test output, and the weakness, sanitised. In detail:
the paths and docstring first lines of the files it may change, the whole contents of the
files it chose, the weakness in a sentence, tonight's measurements and the gate's last
verdict with the tail of its test run, and the stable instructions (the project's
conventions, the gate's rules, the protected paths). Before anything leaves the Spark the
relay strips names (the registry's, the household's, your `web-names.txt`), email addresses
and phone numbers from the weakness and the test results, with the web relay's sanitiser
and name lists, and refuses a request whole that carries a participant's name anywhere
(the registry's people, not the household's small models, and your own list), an email address or an international phone number
in a file, a long run of encoded data, or anything shaped like the research record (its
rows' hashes and salts, a session's id). Its memories, the record, the workspace and the
checkpoints are not sendable paths at all. The relay cannot read meaning: a file the being
wrote to carry something else would be refused only if it looks like one of those; that is
why every exchange is in the record for you to read. **The API provider keeps what it is
sent for a period under its data-retention terms** (Anthropic's commercial terms and privacy
policy; some models are not offered under zero data retention), so treat what leaves as
sent to a third party: code, its test output and a sentence about a weakness.

**What it costs.** At the default cap, and at $4 per million input tokens and $20 per million
output (the prices this budget was set for; check your chosen model's), a night that used all of it would cost **$2.20** (250,000 × $4 +
60,000 × $20, per million), about **$66 a month** if every night did. Most nights use far
less: the improve phase tries one means a night, `code` only some nights, and a change
takes two requests. Cache reads are billed at a small fraction of the input price (the
stable instructions are marked for the prompt cache, so the second request of a night reads
them from it where they reach the model's minimum cacheable length; `usage.cache_read_input_tokens`
is logged and recorded); writing the cache costs a quarter more than plain input for those
tokens. `./hbp check` prints what a night at your cap costs at your prices
(`--code-writer-prices IN,OUT` at setup), and `./hbp status` tonight's use.

**How it asks** (the Anthropic API's current guidance, `world/code_writer.py`): streamed
(`client.beta.messages.stream`, `get_final_message`), with the server-side refusal fallback
(`fallbacks="default"`); `output_config` with effort `high` and a JSON schema (every field
required, nothing else allowed); no `thinking` setting (thinking is adaptive and always on
on the current models). Only an answer that ended its turn (`end_turn`) is used; one that
ran out of tokens, was declined (its category logged) or broke its schema is discarded, and
nothing of it is applied. The SDK retries what retrying can help (twice); nothing else
retries. A wrong key, a wrong model, a rate limit, a refused request, a server error or no
connection is a plain refusal the night reads ("the code writer is unavailable: the API key
was not accepted ..."), and a row; the night goes on without a code change.

**Setting it up**: [setup.md](setup.md#the-writer-of-its-code-changes). **What only a real key
and the real network can show**: that your key and model are accepted (`./hbp check
--code-writer` makes one very small request), what the model writes for a real weakness, how
often the cache is read, and what a night really costs.

## The gate's own process

**Why.** The gate (`brain/guard/selfchange.py`) used to run inside the life's own process, with
the tree it guards writable by that process. A change it kept ran in the same process as the
gate: it could call the gate's apply itself, empty the protected set in memory, or simply open
any file of its code and write it. The protected set bound the diff, never what kept code
does. Now the code it runs is not its to write, and the gate is somewhere else.

```
 the life (hbp-life, 10001)                     the gate's own process (hbp-selfchange, 10008)
 ┌───────────────────────────────┐  Unix socket  ┌──────────────────────────────────────────┐
 │ improve / write_change / the  │  SO_PEERCRED  │ brain/guard/gatekeeper.py, run by path:  │
 │ code writer: a diff + reason ─┼──────────────▶│  brain/guard/ alone, never `brain`       │
 │                               │               │ PROTECTED from its own code (its list)   │
 │ GateClient: propose, changes, │◀──────────────┼─ the verdict (and its record's row)      │
 │ undo; no apply, no PROTECTED  │   the verdict │ the candidate: a git worktree in its own │
 │                               │               │  state; the whole suite, contained ─────┼──▶ gate container
 │ its code: read-only to it     │               │ kept: commits to the life's clone        │    (hbp-gate: no GPU,
 │  (another account's; in the   │               │ undo: a revert commit                    │     no network)
 │  containers, its home root's) │               │ its record: every diff, reason, who      │
 │ its own: checkpoints/,        │               │  asked, what became of it                │
 │  workspace/, corpora/,        │               └──────────────────────────────────────────┘
 │  research/, experiments/      │
 └───────────────────────────────┘
```

* **Who writes its code.** Its clone of the code (`/srv/hbp/life/human-brain-project`) belongs to
  its own account, `hbp-selfchange`, made with umask 022: the life reads every file and can
  write none. The life's home above it is root's (0751), so the life cannot rename or replace
  the clone either. The folders the life does write (`checkpoints/`, `workspace/`, `corpora/`,
  `research/`, `experiments/`, all protected from self-change) are its own, 0700; so are
  `.config`, `.brain` and `.cache` in its home. Every library it loads keeps its cache in that
  `.cache` (torch's, CUDA's JIT cache, Triton's, the XDG folders: the one list is
  `deploy/caches.env`, which `./hbp` gives its container as an env file and `accounts.sh` its units
  as `/etc/hbp/caches.env`; `./hbp check`'s "caches" says whether it can make them), never a new
  folder in its home. Its environment turns off Python's user site
  (`PYTHONNOUSERSITE=1`), which would otherwise run a `.pth` of its own at every start. In the
  accounts' way its units also mount the clone read-only, its own folders excepted.
* **Who runs the gate.** The deployment starts it, never the life: compose service
  `selfchange` (no network, no GPU, no record, no token; of the life's, its home, through which
  it reaches only the clone), or `hbp-selfchange.service`. Its code is the deployment's (the
  image's, or your checkout `/srv/hbp/code`), run by path in isolated mode (`python -I
  .../brain/guard/gatekeeper.py serve`) and read from `brain/guard/` alone: never the package
  `brain`, whose `__init__.py` the being may change, and never the tree it guards. The
  protected set it enforces is the one in its own code.
* **How the life asks.** A Unix socket, `/run/hbp-selfchange/selfchange.sock`, in a folder the
  life mounts read-only. The gate reads who connected from the socket itself (`SO_PEERCRED`)
  before a byte of the request: the life's account may ask for the gate's state, its changes,
  one change with its diff, propose a change (a diff, its reason, at most a stricter mode and
  less time) and undo one that was kept; your account (and the gate's own, which only you can
  act as) may also approve one that waits; anyone else is refused. A request is bounded
  (2 MiB; a diff 1 MiB). What comes back is the verdict.
* **What is logged.** Every change the gate decides, with its diff, its reason, who asked and
  what became of it, is in the gate's own record (`changes.jsonl` in its state,
  `/var/lib/hbp-selfchange`), which the life cannot write; its log says each request and
  verdict (`./hbp logs selfchange`). The life's research record keeps a `selfchange` row for
  each verdict it heard, as before.
* **The trial.** The gate's process makes a candidate (a git worktree at the current commit, in
  its own state), applies the diff there, and runs the whole suite contained: in the gate
  container in the containers (the gate's process has no namespace exception of its own), on
  the host in the accounts' way. A passing change is committed by the gate; a change waiting
  for you is applied by the gate when you approve it, its paths checked again. The gate's git
  never runs a hook.

**What each attempt meets.**

| A kept change that... | What happens |
|---|---|
| writes a protected file, or any file of its code, with `open()` | refused by the kernel: the file is another account's (read-only, in the accounts' way, as well) |
| renames its clone away and puts its own in its place | refused: the home it is in is root's |
| calls the gate's apply in the life's process | there is no gate there: the client has nothing that applies; an engine it makes there cannot write the tree (git cannot write the index) |
| empties `PROTECTED` in the life's memory | changes nothing: the gate's process enforces its own list |
| sends a protected diff with a reason, a mode, flags or a claimed approval | refused by the gate's process; only your account approves, and an approved diff is checked again |
| plants a `.pth` or `usercustomize.py` to run at every start | not read: Python's user site is off for the life |
| writes a git hook into the clone for the gate to run | cannot write the clone; and the gate's git runs no hook |

**What still works.** Everything it did: by night the improve phase proposes a change (written by
its voice or the code writer), the gate tests it contained and keeps it or not, the next night
measures it and asks the gate to undo it if it made things worse; by day `/improve`, `/changes`,
`/changes undo ID` and (yours) `/changes approve ID`. Its helpers are written, approved (by
itself where you allow it) and kept in its workspace, which is its own, and run in its own
containment. The code writer's files arrive through the code relay as before and go to the gate
as a diff. Your later commits come in as merges, made as the gate's account (`./hbp update`).

**Where it cannot be made safe, it is off, and says so.** The life connects to the gate with
`brain/guard/gatekeeper.connect`. Where no gate process is named for it (`$HBP_SELFCHANGE_SOCKET`),
or the code it runs is writable by its own process (one account on one machine, root, a tree of
its own), a change it kept could write any file of its code, and no gate beside it could stop
that. Then self-change is **off**: it says `[self-change] OFF: why` at the start, every change
is refused with the reason, and the improve phase does not choose to change its code. There is
never a weaker gate in the life's own process. On one machine without containers, the two
accounts' way is `deploy/accounts.sh` ([setup-without-containers.md](setup-without-containers.md),
step 5); without it, the being can still practise, tune and write helpers.

**What remains.** Kept code still runs as the life, with everything the life's account can do
(H1 in [security-review.md](security-review.md)): its own files, its world, its devices. What it
can no longer do is change its code, or the gate, except through the gate.

## Autonomy needs containment

Containment (`brain/guard/containment.py`) uses Linux namespaces. It hides your home
folder (SSH keys, `~/.brain` device keys), `/root`, `/home`, the repository,
checkpoints and the life recording. It makes the rest of the filesystem read-only,
removes the network, and gives the code its own process tree. The Python installation
is put back read-only, so a virtual environment under your home still works. The code
runs with no capabilities at all, even inside its own namespaces, so it cannot unmount
what hides your files or make a read-only mount writable again.

It is **probed, never assumed**. Before every change, the gate's process tries to read a
hidden file, write outside its box, open a socket and unmount what hides things, and it holds
only if all of those fail; the life probes its own for its helpers. Where the gate's probe
fails, `auto` becomes `propose`, unless the gate container holds (below): then its code changes
are tested there and still kept by themselves. Where the life's own fails, self-approved
helpers become pending. The life (`run_life.py`, `live_in_world.py`) says which when it starts
(`[self-change] ... run contained in the gate container, is kept by the gate (auto)`,
`... waits for the owner (propose: why)`, and its helpers' containment), as `talk.py` does;
`python -m brain.guard.containment` prints a probe and where contained work runs.

**In containers** (the default deployment, [setup.md](setup.md)) the sandbox is made
inside a container, which Docker's defaults would refuse. The gate container (below), where a
change's tests run, and the life's container, where its helpers run, alone have a narrow
exception, on by default on the Spark (`deploy/compose.selfchange.yaml`); the gate's own
process, which may write the life's code, has none:
Docker's own seccomp profile plus `unshare` (a user namespace with mount, network, IPC and
PID namespaces, nothing else) and the mount calls; AppArmor `hbp-life`, Docker's
`docker-default` plus `userns,` and the sandbox's own mounts; and Docker's masks over
`/proc` lifted, so the sandbox can mount a `/proc` of its own, with `hbp-life` refusing
those paths instead. What Docker's default refuses stays refused (`keyctl`, `bpf`,
`kexec_load`, `init_module`, mounting outside a user namespace, ...). Nothing machine-wide
changes. [deploy/container/README.md](../deploy/container/README.md) says what each rule
allows and why; `./hbp check` probes the sandbox in the life's container and checks the
refusals; `./hbp setup spark --no-self-change-sandbox` leaves the exception out, and then
every change waits for you.

**With the GPU.** The kernel gives the sandbox a `/proc` of its own only where nothing is
mounted over the container's, and NVIDIA's runtime hook mounts a tmpfs at
`/proc/driver/nvidia` in every container it gives the GPU. So:

1. **The life's GPU comes through CDI** where Docker and the NVIDIA Container Toolkit have it:
   `./hbp setup spark` writes, as root, the life's own copy of NVIDIA's spec
   (`/etc/cdi/hbp-life.json`, `hbp.local/gpu`): the same devices, libraries and hooks, nothing
   mounted under `/proc`. Nothing of the GPU then covers its `/proc`, so its own sandbox can
   hold with the GPU in the container (rehearsal.md's Spark checklist confirms it there).
2. **The gate's contained runs** go to **the gate container** (`brain/guard/sidecar.py`,
   service `gate`): CPU only, no GPU, no network, the same profiles, an account of its own,
   and only what the gate's own process stages for a run (read-only) and a socket that
   answers that process's account alone. Containment holds there because nothing covers its
   `/proc`; each run has a time limit and its output is capped. The change is kept by the gate
   as before, and its record says `contained in the gate container`. Helpers the life approves
   itself are not run there: they need the life's own containment, and wait for you without it.
3. **Without the gate container** (`--no-self-change-sandbox`, or it does not answer or hold):
   the gate asks you (`propose`), and says why.

Which is in use and why: the life's start line, and `./hbp check` ("life's GPU", "life: its
helpers' sandbox", "self-change: where it is tested", "self-change gate", and the gate
container's own rows). To see a change applied by itself: `./hbp compose run --rm --no-deps -T
selfchange run python /opt/hbp/code/deploy/container/selfchange_trial.py` ends `Kept by itself:
passed the whole test suite, contained in the gate container ...`, and the being's own are
`./hbp changes` (`applied`, author `Self-change`). [setup.md](setup.md) has the steps.

**Without containers** (the accounts' way), the gate's process (`hbp-selfchange.service`) runs
the suite contained on the host. Some distributions restrict unprivileged namespaces (Ubuntu
24.04 does through AppArmor). To allow them there:
`sudo sysctl kernel.apparmor_restrict_unprivileged_userns=0`. That is your decision,
because it affects every program on the machine.

Containment is the standard container boundary, not a virtual machine. A kernel exploit
could still cross it, and GPU devices stay usable (in the life's container; the gate
container has none). A contained run's output is capped (its end is kept).

**A kept code change is not contained once it runs.** Containment covers *testing* a
change. After it is kept, it runs at the next start as part of the brain, with the life's
account's permissions. It cannot write its code, or the gate's ([above](#the-gates-own-process)):
the change passed the whole suite, it did not touch the protected set, it is on the gate's
record, and one command reverts it. But it can do whatever the life's account can (H1 in
[security-review.md](security-review.md)). For a stronger line, run with `--self-change
propose`, which leaves every change for you to read.

## What it cannot change

These are protected, and any change touching them is refused with the reason:

- **The gate and the sandbox:** `brain/guard/` and `brain/agency/tools.py`. If it could
  edit them, the gate would only be advisory.
- **How it is measured:** `brain/eval/`, the research record and its tools (`brain/research/`, `research/`), the protocols researchers run and the daily battery (`protocols/`), the experiments on forks of it (`experiments/`), `selfcheck.py`, the existing tests, the
  interoceptive monitor, and the scores of its self-knowledge the evaluators use (AUROC, calibration
  error, Brier score: `brain/selfhood/metacognition.py`). If it could edit these, it could pass its own tests by changing
  them, or report feelings by fiat. It may *add* tests under `tests/self/`.
- **Its reality and its rewards:** the whole `world/` (the house, the people, the contract), the relay of its senses and actions (`live_in_world.py`, `run_life.py`, `brain/embodiment/`), and the guards of its nights (`sleep.py`, `night.py`, practice scoring). If it could edit these, it could make food appear, forge what it perceives, or reward itself for nothing.
- **The keys to your other machines:** `brain/distributed/`, `brain/regionparallel/`,
  `brain/remote.py`.
- **Who writes its code changes, and when:** the code relay and the code writer
  (`world/code_relay.py`, `world/code_writer.py`, inside `world/`), their settings and units
  (`deploy/`, `hbp`). If it could edit these, it could ask by day, past your budget, or send
  what must stay in the house.
- **Its isolation:** `brain/hub.py`, which reads every borrowed model from the machine's
  cache with the hub offline, and `scripts/fetch_models.py`, the one download.
- **What keeps people safe:** the robot bridge's hard safety layer
  (`world/robot/safety.py`) and its limits (`world/robot/safety.toml`). In a robot body
  (`--world robot:`) self-change defaults to `propose`: changes wait for the owner.
- **Checkpoint saving, `.git` and `.github/`, data, checkpoints and the workspace.**

Everything else is open to it, including its own agency code, its regions and its
configuration: through the gate, never by writing a file of its code itself, which it cannot
([above](#the-gates-own-process)).

## Growing

A grown workspace layer is appended with both output projections at zero, so it is an
exact identity: the brain computes precisely what it did before (tested to the bit).
The layer only starts to matter as training moves those projections. Optimizer
statistics are kept for every existing parameter, and the slow target copy grows with
it. The night's text steps never pass through the workspace, so the round also reads
its rows as moments, as the connect phase does: after every text step, a step on the
same rows moves only the new layer. If the round is not kept, or held-out moments are
no better with the layer than without it, the layer is taken out again.

Growth is considered only when three tuning rounds in a row have learned less than
0.01 nats. No count of layers limits it: only the memory budget, measured across every card,
the RAM and the core shards (which `--memory-budget-gb` can only lower), and the continuity
battery; and it grows the part whose measured need asks for it, a region's own layers or a pathway
too ([night.md](night.md#growing-inside-the-budget)).

## On the record

- Every change, refused or kept, is in the gate's own record (`changes.jsonl` in its state:
  the diff, the reason, who asked, the verdict), which the life cannot write; and in its
  autobiography, and a `selfchange` row of the research record.
- The model calls that write a change are logged as its own act (`change`) and
  licensed by that decision, so the "who decides" audit still requires zero unlicensed
  calls.
- Every exchange with the code writer (what left the house and what came back, the tokens
  it used, or why it was refused) is a sealed `code_writer` row in the research record.
- That audit now also counts calls to text-native models (aux brains on phones), which
  it previously missed.
