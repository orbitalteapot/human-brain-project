# Changing itself: its code, its helpers, its core

The being may change three things about itself. Each change is measured, kept only if it
passes, recorded, and reversible. The lines it cannot cross are drawn by code it cannot
edit (`brain/guard/`).

| What | How it decides | What decides whether it is kept | Undo |
|---|---|---|---|
| **Its core** (`/tune`) | It picks a training plan (speed, mix of new and known, length) or **growing** its workspace by a layer. It learns which plans help from what each did. | Sleep's guard: held-out text it never trains on must not get worse by more than 2%. Otherwise every weight, the target, the clock and the schedule are restored. | Automatic |
| **Its helpers** (tools it writes) | It writes them when a task needs one. | With `--self-approve-tools on` and containment holding, it approves them itself, and they **always run contained**: your files hidden, no network, nothing writable outside their own directory. Network still needs you. | `/reject`, or delete from `workspace/tools` |
| **Its code** (`/improve [why]`) | It acts for a reason you give, or for the goal it is failing at. Its voice writes a diff. | The **whole test suite**, run contained on a copy of the code. In `auto` mode a change that passes is committed under the author `Self-change` and runs from the next start. In `propose` mode it waits for you. Nothing is ever pushed. | `/changes undo ID` or `python -m brain.guard.selfchange undo ID` (a revert commit) |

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
terminal too). `night.py --voice MODEL` lets it write helpers and code changes with a
borrowed model (a life, `live_in_world.py`/`run_life.py`, uses its Mind's `--voice`, and
takes the same `--self-change` and `--self-approve-tools`); without one it cannot change its
code, and writes only the helpers it already knows how to write. The honest test of the
whole phase is `scripts/measure_improvement.py`: twin brains living the same nights with
and without it, the phase credited only with what its target gained beyond the twin.

## Autonomy needs containment

Containment (`brain/guard/containment.py`) uses Linux namespaces. It hides your home
folder (SSH keys, `~/.brain` device keys), `/root`, `/home`, the repository,
checkpoints and the life recording. It makes the rest of the filesystem read-only,
removes the network, and gives the code its own process tree. The Python installation
is put back read-only, so a virtual environment under your home still works. The code
runs with no capabilities at all, even inside its own namespaces, so it cannot unmount
what hides your files or make a read-only mount writable again.

It is **probed, never assumed**. On every start it tries to read a hidden file, write
outside its box, open a socket and unmount what hides things, and it holds only if all of
those fail. Where the probe fails, `auto` becomes `propose` and self-approved helpers
become pending, unless the gate container holds (below): then its code changes are tested
there and still kept by themselves. The life (`run_life.py`, `live_in_world.py`) says which
when it starts (`[self-change] containment holds ...`, `... holds in the gate container, not
here (why)` or `... does NOT hold here (why)`), as `talk.py` does;
`python -m brain.guard.containment` prints both probes and where the work runs.

**In containers** (the default deployment, [setup.md](setup.md)) the sandbox is made
inside the life's container, which Docker's defaults would refuse. The life's container
(and the gate container beside it, below) alone have a narrow exception, on by default on
the Spark (`deploy/compose.selfchange.yaml`):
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
2. **Where it still does not hold** (no CDI, or anything else over its `/proc`), the gate's
   contained runs go to **the gate container** beside the life (`brain/guard/sidecar.py`,
   service `gate`): CPU only, no GPU, no network, the same profiles, an account of its own,
   and of the life's only what the life stages for a run (read-only) and a socket that
   answers the life's account alone. It runs exactly the work the life would, in the same
   containment, which holds there because nothing covers its `/proc`; each run has a time
   limit and its output is capped. The change is kept by itself as before, and its record
   says `contained in the gate container`. Helpers it approves itself are not run there:
   they need the life's own containment, and wait for you without it.
3. **Neither:** the gate asks you (`propose`), as before, and says why.

The gate chooses each time, in that order. Which is in use and why: the life's start line,
and `./hbp check` ("life's GPU", "life: the gate's sandbox", "self-change: where it is tested",
and the gate container's own rows). To see a change applied by itself:
`./hbp as-life --cwd /opt/hbp/code python deploy/container/selfchange_trial.py` ends `Kept by
itself: passed the whole test suite, contained ...`, and the being's own are
`./hbp as-life python -m brain.guard.selfchange list` (`applied`, author `Self-change`).
[setup.md](setup.md) has the steps.

**Without containers** (the accounts' way), some distributions restrict unprivileged
namespaces (Ubuntu 24.04 does through AppArmor). To allow them there:
`sudo sysctl kernel.apparmor_restrict_unprivileged_userns=0`. That is your decision,
because it affects every program on the machine.

Containment is the standard container boundary, not a virtual machine. A kernel exploit
could still cross it, and GPU devices stay usable (in the life's container; the gate
container has none). A contained run's output is capped (its end is kept).

**A kept code change is not contained once it runs.** Containment covers *testing* a
change. After it is kept, it runs at the next start as part of the brain, with the
brain's permissions. The gate guards that point: the change passed the whole suite,
it cannot touch the protected set, it is on the record, and one command reverts it.
For a stronger line, run with `--self-change propose`, which leaves every change for
you to read. Or run `talk.py` as a user that owns nothing you would miss.

## What it cannot change

These are protected, and any change touching them is refused with the reason:

- **The gate and the sandbox:** `brain/guard/` and `brain/agency/tools.py`. If it could
  edit them, the gate would only be advisory.
- **How it is measured:** `brain/eval/`, the research record and its tools (`brain/research/`, `research/`), the protocols researchers run and the daily battery (`protocols/`), the experiments on forks of it (`experiments/`), `selfcheck.py`, the existing tests, and the
  interoceptive monitor. If it could edit these, it could pass its own tests by changing
  them, or report feelings by fiat. It may *add* tests under `tests/self/`.
- **Its reality and its rewards:** the whole `world/` (the house, the people, the contract), the relay of its senses and actions (`live_in_world.py`, `run_life.py`, `brain/embodiment/`), and the guards of its nights (`sleep.py`, `night.py`, practice scoring). If it could edit these, it could make food appear, forge what it perceives, or reward itself for nothing.
- **The keys to your other machines:** `brain/distributed/`, `brain/regionparallel/`,
  `brain/remote.py`.
- **Its isolation:** `brain/hub.py`, which reads every borrowed model from the machine's
  cache with the hub offline, and `scripts/fetch_models.py`, the one download.
- **What keeps people safe:** the robot bridge's hard safety layer
  (`world/robot/safety.py`) and its limits (`world/robot/safety.toml`). In a robot body
  (`--world robot:`) self-change defaults to `propose`: changes wait for the owner.
- **Checkpoint saving, `.git`, CI, data, checkpoints and the workspace.**

Everything else is open to it, including its own agency code, its regions and its
configuration.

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
0.01 nats. It never goes past 48 layers or the memory budget you set with
`--memory-budget-gb`.

## On the record

- Every change, refused or kept, is in `workspace/self/changes.jsonl` and in its
  autobiography.
- The model calls that write a change are logged as its own act (`change`) and
  licensed by that decision, so the "who decides" audit still requires zero unlicensed
  calls.
- That audit now also counts calls to text-native models (aux brains on phones), which
  it previously missed.
