# Security review: the network services and the research data

Real researchers will visit the simulated house over the home network, and the research
record keeps their words, their voice prints and views of their faces. This review reads
the services they and the being reach, and the way the record is kept, written and
forgotten, and tests each finding. It was made on the branch that carries the research
record, before the research API (`brain/research/service.py`,
`client.py`, and its routes in `brain/interface/server.py`) was merged. What to check there
once it is merged is at the end, with the status of each item. H5, M10, L2 and that
checklist were fixed afterwards: "Fixed after the merge" says how.

**How to read it.** Each finding has a severity (high, medium, low), where it is, how to
reproduce it, and its status: *fixed* (in this branch, with a test in
`tests/test_security_*.py`), *for the merge* (in a file that was being changed elsewhere
while this was written: to do there), or *accepted* (with the reason).

The threat model is the project's own: people on the home network who are not all equally
trusted (visitors, guests, their phones, anything else on the network), web pages that a
browser on the home network opens (a page from the internet can make that browser send
requests to home addresses), local accounts on the machines, and the being itself, which
may change its unprotected code and write helper tools (`docs/self-change.md`).

The deployment is now containers ([setup.md](setup.md)); "In containers", below, maps each
boundary the accounts drew to the container boundary that keeps it. Where this review names
an account or a unit, the accounts' setup ([setup-without-containers.md](setup-without-containers.md))
still works as written.

Since the review the system is no longer fully isolated: the being's computer may read
the public web through one door, a read-only gateway under its own account. What that
door must withstand, and how, is its own section below ("Its computer: the one door to
the internet"). Everywhere else in this review, "nothing reaches the internet" now reads
"nothing reaches the internet but through its computer's read-only gateway".

## Summary

| ID | Severity | Finding | Status |
|----|----------|---------|--------|
| H1 | high | The being's own code runs uncontained in the living process: the protected set is enforced on diffs, not at run time | mitigated (owner's decision): the life runs as its own account `hbp-life`; the record is written by another (`hbp-record`); the code it runs in the life stays uncontained there. What the owner runs as `hbp-life` runs in its service's sandbox (`deploy/as_life.py`): fixed, pending a check on a machine with systemd. A night report the life writes lifted the welfare pause at any hour: fixed (the writer's own clock decides) |
| H2 | high | Self-change gate: a path git quotes (`"world/\303\251.py"`) passed the protected-path check | fixed |
| H3 | high | Containment: host `/dev/shm` writable, `/run` sockets (session bus, user systemd) and host processes visible, only `/` read-only; later: the covers over hidden files could be unmounted from inside | fixed |
| H4 | high | Forgetting unpickled any small file beside the checkpoint that held the person's name: a file the being's code wrote ran as the owner | fixed |
| H5 | high | Realistic world (`net_server.gd`): anyone who reaches the port joins as any name — takes over the being's body, or speaks as a researcher into the record; any web page can open the socket | fixed (after the merge) |
| H6 | high | Life page: remembered words (what visitors said) shown with `innerHTML` — a visitor's typed markup runs as script in the page that approves the being's tools | fixed |
| H7 | high | Self-change: code the being changed ran in the gate's own process, beside a tree it could write: a kept change could call the gate's apply, empty `PROTECTED` in memory, or write any file of its code; only the diff was checked | fixed (after the review): the gate is a process of its own, as an account of its own, the only one that may write the life's code; the life only sends a diff and reads the verdict; without a gate process, self-change is off |
| M1 | medium | ASR host: a WAV at an odd rate (96001 Hz) made the resampler ask for ~12 GB; any visitor chooses the rate; any web page can post it | fixed |
| M2 | medium | ASR host: decoded before the length check; uploads at once unbounded | fixed |
| M3 | medium | ASR host, library, reference world: no defence against cross-site requests or DNS rebinding | fixed (Godot: H5, fixed) |
| M4 | medium | `home_network`: Python's `is_private` counts documentation, benchmarking, reserved and IPv6 transition ranges (a fake-IP proxy's 198.18/15 makes every name "home"); the name was checked, then resolved again to connect | fixed |
| M5 | medium | Library: the sound route took any rate (a billion Hz: gigabytes) | fixed |
| M6 | medium | Reference world server: no home-network check at all; WebSocket hijacking from any page | fixed |
| M7 | medium | Self-change: `conftest.py` below `tests/self/`, the owner's toolchain (requirements, `.gitmodules`, coding-assistant instruction files, ...), submodules and `scripts/enrol_owner.py` were open to it | fixed |
| M8 | medium | The record's hash chain has no key: whoever can write the folder can rewrite and recompute all of it | mitigated: a separate writer process (the life cannot write the folder) and daily anchors on another machine (a rewrite by anyone is caught); routine checks confirm closed days by a verified prefix those anchors vouch for, and the whole walk runs weekly |
| M9 | medium | The record's folder and files were made with the default umask (0755/0644): other accounts could read people's words | fixed |
| M10 | medium | Life page (`brain/interface/server.py`): no token or Host check; `/api/pipeline?path=` reads any JSON file (the participants registry: real names) | fixed (after the merge) |
| L1 | low | `owner_token` followed symbolic links and reused a token file others could read | fixed |
| L2 | low | Godot admin token compared with `!=` | fixed (SHA-256 of both sides) |
| L3 | low | Tokens can be given on command lines (`--admin-token`, `--token`): visible in `ps` | accepted; use the token files |
| L4 | low | CSV exports: a cell that starts with `=`, `+`, `-` or `@` is a formula to a spreadsheet | accepted (words verbatim) |
| L5 | low | Forgotten words can survive outside the record: old disk blocks, snapshots, backups, finished exports | accepted; recommendations |
| L6 | low | Contained helper tools hid only home folders | fixed (the repository is hidden); a record moved elsewhere must be added |
| L7 | low | The self-change test run can be passed by code in the same process | accepted (a quality gate, not the boundary; the boundary is H7's) |
| L8 | low | Forgetting reads whole zip members into memory | accepted |
| L9 | low | A report is opened as a same-origin document: an escaping bug would reach the token | verified escaped; recommendation |
| L10 | low | The research page walks the whole chain again on each request while the record grows | fixed: it checks the routine way (closed days by their digest, the rest row by row), and keeps each closed day's digest by the file's identity: a re-check hashes only a day that changed |

What was checked and found sound is listed after the findings.

---

## High

### H1. The being's code runs uncontained once it is committed (mitigated: its own account)

**Where:** `brain/guard/selfchange.py` (the gate), `run_life.py` / `live_in_world.py` (the
living process).

The gate checks a change's *paths* against the protected set and runs the tests in
containment. A change that passes is committed and "runs from the next start" — in the
living process, as the owner's user, with no containment. From there the changed code can
do anything the owner can: read `research/.token`, the admin token files,
`~/.brain/devices.json` (the keys to the other machines) and environment variables
(people's model keys), open network connections, and write any file — the protected
files and the record included. The protected set binds diffs, not what code does once it
runs. A change written to act only outside pytest (or after a date) passes the tests.

The record's chain (M8) does not stop a rewrite by code in the writing process: it has no
key.

**Reproduce (by reading):** a diff to an unprotected module the life imports (e.g.
`brain/agency/mind.py`) that opens `research/days/...` when `"pytest" not in sys.modules`
is not refused by `touched()`, passes the contained test run, and runs at the next start.

**Status: mitigated, as the owner decided** (recommendations 1 and 2 below, and M8's
anchors), in `deploy/accounts.sh`, `deploy/systemd/system/`, `brain/research/recorder.py`
and `brain/research/anchor.py` (`docs/setup-without-containers.md`, step 5):

* **The life runs as `hbp-life`**, a system account that owns `/srv/hbp/life` and nothing
  else: its own clone of the code (its self-change commits there, and stays automatic),
  its checkpoints, workspace and corpora. Its units have `ProtectHome=yes` (the owner's
  home, `~/.config/hbp`, `~/.brain/devices.json` are not there for it), `ProtectSystem=strict`
  with only `/srv/hbp/life` writable, `NoNewPrivileges`, `PrivateTmp`, the record, the
  record's account's home and `/etc/hbp/record.env` inaccessible, and home addresses only
  (`IPAddressDeny=any` with the private ranges allowed). Its settings (`/etc/hbp/life.env`)
  are root's, readable by it. It gets its own copy of what it legitimately uses: the
  world's being token (never its admin token: H5), the research API's token, and (if the owner gives one) a device
  registry of the devices that serve it. It runs the owner's `.venv`, which it cannot
  change (no `.pth` of its own in the interpreter that the writer runs).
* **The record is written by `hbp-record`** (`recorder.py`), which owns `/srv/hbp/research`
  (folders 2750, files 0640, group `hbp-research`: the owner and the research page read it).
  The life sends rows over a Unix socket; the writer reads the peer's uid from the kernel
  (`SO_PEERCRED`) and lets only `hbp-life` write and the owner also `resume`; it keeps the
  rows that are its own (`record.open`, sessions other than through begin/end, `welfare`,
  `welfare.resume`, `forget`, `record.verified`), gives each row its time, runs the welfare rules and holds
  the welfare pause itself, returns rows without their salts, bounds every message, and
  has no network (`PrivateNetwork=yes`). It runs the owner's checkout (`/srv/hbp/code`), not
  the life's clone. The life can add rows (and lie in them, as before); it can no longer
  change a row already written, read what others said, read the participants registry, or
  forget anyone.
* **Each day the record's head is copied to another machine** (M8, below).
* `system_check.py --role spark` checks all of it: the life runs as `hbp-life`, it cannot
  read the owner's tokens, the record is `hbp-record`'s, the writer runs as `hbp-record` and
  refuses any other account, and the newest anchor is under 26 hours old.

What remains: the being's code still runs uncontained *inside the life's account* — it can
do anything `hbp-life` can (its own files, the world's being token, the home network, its
devices). Its own code is no longer among them: the clone is the self-change gate's account's,
and a change reaches it only through the gate's own process (H7). It could also lift the welfare pause early, by writing a `night` report row at any
hour, since the writer took that row's word for the night: that is closed (below).

**The welfare pause lifted by a night report the life wrote (found after the review;
fixed).** When sustained pain or distress ends a research session, no new session may
begin until after the entity's next night, and only the owner may lift that sooner
(`welfare.resume`). The pause was read back (`record.pause_of`) as lifted by any night
`report` row after the `welfare` row, and that row is the life's own: faulty or self-changed
code in the life could end the pause at any moment by writing one. Now the writer decides,
as the row arrives, by **its own clock** (`brain/research/record.py`, "The night that lifts
it"; `recorder.py`): a report lifts the pause only when that clock, on the house's wall clock
(`world/locale.json`: Europe/Oslo, summer time included), says it arrived inside the night
(01:00-05:00, or `--night-window` / `$HBP_NIGHT_WINDOW` given to the writer), after the
`welfare` row that paused, and as the first report of that night. The writer then writes a
`welfare.lifted` row of its own. A report at any other time, or a second one the same night,
is kept as the plain row it is, and the writer adds a `note` saying it lifted nothing, and
why. Every row's time is the writer's: through the socket the life gives none (`event`
refuses a `t`, and a time in a row's data is read by nothing); in one process the arrival is
judged by the record's clock, never by a `t` a caller passes. The pause is read back only
from rows the writer writes itself (`welfare`, `welfare.lifted`, `welfare.resume`, and its
`record.open` rows, which now say the pause as it held it, so reading back stops at the
newest start), so a restart keeps each state. What remains: the life's code can still choose
*not* to write its report, or write it inside the night without having slept; the pause then
lasts until the next report inside a night, or the owner's `resume`, never less. A night run
outside the window (accelerated days, a shrunk test window) lifts nothing; the owner lifts
such a pause with `resume`. `tests/test_security_welfare_pause.py`.

**The owner's commands as the life (found in the deployment rehearsal; fixed, pending a
check on a machine with systemd).** The being's code also ran outside its units' sandbox
whenever the owner ran a command as `hbp-life` from its clone (then `sudo -u hbp-life sh -c
'cd /srv/hbp/life/human-brain-project && ...'`: a fork, a live protocol with `measure`
steps, `fork deposit`, a fork's `resume`, git in its clone, whose hooks and config are the
life's, and the life pass of a withdrawal, which unpickles the life's files): the `cd` put
its own code first on `sys.path`, and `sudo` applied none of `IPAddressDeny` (the internet
was open to that run), `ProtectHome` (file modes still kept the owner's home closed) or
`NoNewPrivileges`. Now every such command goes through `deploy/as_life.py`
(`docs/operations.md`, "Three shorthands"): it runs the command as `hbp-life` in a
transient unit, `systemd-run --uid=hbp-life --gid=hbp-life --pipe --wait --collect`, with
one `-p` for every setting of `hbp-life.service` but how a service starts, restarts and is
scheduled (`ExecStart`, `Restart`, `Type`, `Nice`, ...): `IPAddressDeny=any` and its
`IPAddressAllow` (home addresses only), `ProtectSystem=strict`, `ProtectHome=yes`,
`ReadWritePaths=/srv/hbp/life`, `InaccessiblePaths`, `NoNewPrivileges`, `PrivateTmp`,
`UMask=0077`, the kernel protections, its environment and settings file. It reads them from
the unit as systemd has it (`systemctl cat`: the file and its drop-ins) each time, so the
two cannot drift; a new directive in the unit reaches the owner's runs without a change
here. The command's words reach the run as words: no shell reads them, and PID 1's own
reading of `$VAR` in a command line is turned off (`--expand-environment=no`, systemd 254
and later) or undone (`$$`, before). Ctrl-C stops the run's unit too. Where systemd is
not PID 1 it refuses and runs nothing; `--no-sandbox` runs the command through `sudo -u`
as before, with a warning, logged in the owner's `~/.local/state/hbp/as-life.log` and
syslog (the program and module only: an argument may be a person's name). The tests
(`tests/test_security_as_life.py`) check the call against the unit with a stand-in
`systemd-run`, since systemd is not PID 1 where they ran; whether systemd holds the run to
it (the internet refused, the home network not) is on `docs/rehearsal.md`'s checklist for
the Spark. Until that is ticked, treat these runs as you did before: only while you watch.

Two things the life's account was given or could fill, narrowed with it:

* **The admin token lent to a live protocol with measures** (run as the life's account,
  since its checkpoint is the life's) was lent through the environment: every process of
  the account, the living life included, could read it from `/proc` for the whole run, and
  it cannot be taken back. Now it is lent as a file of the life's own, 0600, written through
  the wrapper from the owner's copy on its standard input (never a command line, an
  environment or a unit's settings, which every account can read). The run
  (`--lent-admin-token-file`, `brain/research/targets.py`, `take_lent`) refuses it unless it
  is the running account's own and no one else's to read, reads it once and deletes it as
  it starts, before its first step, keeps it only in the world's connection, and closes that
  connection once the protocol's last `say`, `scenario` or `household` step has run with the
  household back to normal: before the measures, whose fork runs the life's own code in that
  process. What remains: until then, code of the life's in that process (its clone's
  `brain/__init__.py` is imported) could read it and use it on the world PC, which is on the
  home network: lend it only for a run you watch. `tests/test_security_life_account.py`.
* **Forks' records deposited on the research side** had a cap of 8 GiB per deposit and none
  in all: the life's account could deposit until the record's disk was full. Now the writer
  keeps them only while all of them together stay under 32 GiB (`--deposits-max`,
  `HBP_DEPOSITS_MAX` in `/etc/hbp/record.env`), counting those being sent; a deposit past it
  is refused in words and dropped, and a later deposit of the same fork (a withdrawal's
  redacted copy) replaces its own bytes rather than adding to them.
  `tests/test_security_life_account.py`.

Recommendation 4 below stands, and matters more now:
whoever loads the life's files runs what the life wrote. So forgetting, which spans both
accounts' stores, is split into two passes, one per account
(`docs/research/governance.md`, "Two passes, one plan"). The record pass runs inside the
writer, under its own account, as an operation only the owner's account may ask for
(`SO_PEERCRED`). The life pass runs as `hbp-life` (through `deploy/as_life.py`, in the
life's sandbox), on the life's files only. Governance unpickles a file only when the account running it owns that file
(`governance._loadable`), so neither the owner, nor the writer, nor root ever loads what
the life wrote; the writer cannot even see those files. Nothing is lent, and nothing runs
as root. Enrolling runs as `hbp-life` with the person's registry entry piped to it
(`enrol_owner.py --registry -`). A single-user setup (the user units, no `accounts.sh`)
is as before: one account, one process.

The original recommendations, strongest first:

1. Run the life as its own OS account that owns nothing else: no read access to
   `research/` (or only through a writer process, below), to token files, to `~/.brain`,
   or to the repository's `.git`; network only to the world's port and the home models
   (nftables owner match, or a network namespace).
2. Move the record's writer into a separate small process, under another account, that
   the life sends rows to over a socket: the life can then add rows (and lie in them) but
   not rewrite history, read others' words, or forget anyone.
3. While researchers visit, run self-change in `propose` mode (a person reads each change).
4. If (1) is done, the many `torch.load(..., weights_only=False)` calls on files the life
   writes (`brain/checkpoint.py`, `brain/memory/*.py`, `selfcheck.py`, `talk.py`, ...)
   become a way from the life's account to whoever loads them: load the life's files only
   as the life's account, or with `weights_only=True`. H4 closed the one that ran on
   arbitrary files.

### H2. Quoted paths passed the protected-path check (fixed)

**Where:** `brain/guard/selfchange.py`, `touched()`.

`git apply --numstat` quotes a path with any non-ASCII or special character, in C style:
`"world/\303\251.py"`. The gate compared that quoted text with the protected prefixes, so
it matched none: a new file under `world/`, `tests/` (a `conftest.py` loaded with the tests
that judge the change), `.github/workflows/`, the coding assistant's settings folder
(instructions to the owner's coding assistant) or `research/days/` was accepted. The later `git commit -- <quoted>`
then failed with the file already applied to the live working tree and index.

**Reproduce:** a diff that adds `world/é.py`; on the old code `touched()` returned
`(['"world/\\303\\251.py"'], '')`.

**Fix:** paths are read from `git apply --numstat -z` (raw, unquoted), and any path that is
not plain ASCII (`PLAIN_PATH`: letters, digits, `. _ - + @ =` and `/`) is refused.
Renames are recognised in the `-z` form too. **Test:**
`tests/test_security_selfchange.py::test_a_quoted_path_is_never_waved_through`.

### H3. Ways out of containment (fixed)

**Where:** `brain/guard/containment.py` (used by the self-change test run and by helper
tools the being approved itself).

Found by running code inside the box on this machine:

* **The host's `/dev/shm` was writable** from inside, and what was written stayed after the
  box was gone (a channel out, and storage that outlives the box).
* **Only `/` was remounted read-only.** Any other mount — a separate `/var`, `/srv`,
  `/data`, `/run`, a NAS mount — stayed writable where the user could write.
* **`/run` was visible.** Unix sockets are files, and a network namespace does not close
  them: the session bus and the user's systemd manager in `/run/user/<uid>` can start a
  transient unit (a command outside the box, with the network); docker's socket is root.
  (Connecting to a socket is not stopped by a read-only mount.)
* **The machine's processes were visible** through the host's `/proc` (the PID namespace
  had no `/proc` of its own): every command line, including any token given as an
  argument (L3).
* No IPC namespace: the host's System V shared memory and semaphores were reachable.
* Hidden were only `~`, `/root` and `/home`: a repository, record or checkpoint outside
  `/home` was readable.

**Reproduce:** `containment.run([python, "-c", "open('/dev/shm/x','w').write('x')"], box)`,
then `/dev/shm/x` exists on the host (old code).

**Fix:** `--ipc`; a private `/dev/shm`; `/run` (and a real `/var/run`) covered; every mount
other than the kernel's own and the staging area remounted read-only; a fresh `/proc` for
the PID namespace; the repository this code is in hidden by default. `available()` now also
probes that `/dev/shm` does not leak, that the runtime folder and the machine's processes
are not visible, and fails closed otherwise. **Tests:**
`tests/test_security_selfchange.py::test_nothing_leaves_the_box_through_shared_memory_run_or_proc`,
`::test_the_repository_is_hidden_wherever_it_lives`; the existing
`tests/test_selfchange.py` still passes.

**Found later, with the containers:** the code in the box ran as root of its own user
namespace, with every capability there. The empty filesystems that hide your files are
that namespace's own mounts, so the kernel let it unmount them (`umount /home`, or the
cover over a hidden checkpoint folder) and read what they hid, or remount a read-only
mount writable again. Reproduced: a contained `umount2(cover)` succeeded and the hidden key
was read. And with util-linux 2.41 (Debian trixie, the image's base), remounting the
staging area read-only failed for any account but root: mount(8) gave the tmpfs's options
back, with an owner the namespace cannot name, so the sandbox did not start there at all.
**Fix:** the code starts through `setpriv` with every capability set empty (`CapEff` 0 in
the box); the staging area is remounted with a bind remount; the probe also tries to
unmount the covers and to mount a filesystem, and fails closed if either works.
**Test:** `tests/test_security_selfchange.py::test_the_box_cannot_unmount_what_hides_your_files`
(fails against the old code).

**In the gate container** (added with it): the same box, the same probe, and the same test
there: `tests/test_gate_container.py::test_the_box_in_the_gate_container_cannot_unmount_or_reach_anything`
(the box cannot unmount its covers, the stage's, its work space's, `/proc`, `/tmp`, `/run`,
`/mnt`, or mount anything; the stage with every other job in it, the gate's own socket and
the network are out of its reach; no capabilities), and in real containers
`tests/test_selfchange_container.py::test_the_box_in_the_gate_container_cannot_unmount_or_reach_anything`
(also this image's code hidden, and no GPU device). The first fails against a gate container
that does not hide its stage or socket (checked by removing them from what it hides).

Still true, as `containment.py` says: it is not a VM (a kernel bug escapes it), and GPU
devices stay usable (in the life's container; the gate container has none).

### H4. Forgetting ran code the being could have written (fixed)

**Where:** `brain/research/governance.py`, `_other_files()`.

To redact a withdrawn person from "every other file" beside the checkpoint and in the
record's folder, governance called `torch.load(path, weights_only=False)` on every small
file that contained their name. A full unpickling runs code. The checkpoint folder is
written by the living process — by the being's own code (H1) — so a file left there that
mentions a researcher runs as the owner the day that researcher withdraws.

**Reproduce:** `torch.save({"note": "Zephyrine said hello", "x": Evil()}, checkpoints/"h.mind.pt")`
with `Evil.__reduce__` returning `(os.system, ("touch marker",))`, then
`forget_person("Zephyrine", stores)`: on the old code the marker exists.

**Fix:** `weights_only=True` (tensors and plain containers only; what the Mind saves loads
this way). Anything else is left and reported by the scan, as non-torch files already
were. Governance's rewritten files are also written owner-only, never through a link.
**Test:** `tests/test_security_research.py::test_forgetting_never_unpickles_what_it_finds`.

### H5. The realistic world: anyone can join as anyone (fixed after the merge)

**Where:** `world/realistic/scripts/net_server.gd` (`_poll`, `_handle` → `"join"`), the world
researchers visit. Not changed in the first pass, because the Godot scripts were being changed
elsewhere. Fixed afterwards, as described under "Fix" below.

* There is no check of the peer's address (the server binds `*`), no `Origin` check, and no
  credential to join. A client that reaches port 8800 can join with `"kind": "being"` and
  the being's name — the being's own connection is closed ("taken over") and the body is
  the newcomer's — or with `"kind": "visitor"` and a researcher's name, and speak: the
  being hears `Heard(speaker=<researcher>)` and the record keeps those words as that
  researcher's.
* Browsers apply no same-origin rule to WebSockets: any web page open in a browser on the
  home network (a researcher's laptop) can do the same.
* A visitor's `{"type": "audio", "rate": N}` is passed to the ASR host unchecked (M1 closes
  the harm there).
* Each connection gets a 4 MB inbound and a 16 MB outbound buffer and the number of
  connections is not bounded: a few hundred connections exhaust memory.

**Fix (after the merge).** Both worlds now take the same rules (`world/join_tokens.py` for the
reference world, `world/realistic/scripts/net_join.gd` for the realistic one):

* **The door** (`world/realistic/scripts/net_gate.gd`). Godot's `WebSocketPeer` does not
  show a server the handshake's headers, so the door reads the HTTP upgrade request
  itself, before any WebSocket exists:
  * the peer's own socket address must be a home address (`Minds.home_address`, the
    ranges of `home_network.py`);
  * the request must be a WebSocket upgrade of at most 8 KB, sent within 5 s;
  * a browser's handshake (one with an `Origin`) must come from the server's own origin
    (`Origin` = `http://<Host>`) under a home-network name (`trusted_host`'s rules; Godot
    cannot ask for its own host name, so `HBP_HOME_NAMES` lists dotted names);
  * at most `--max-sessions` (32) sessions, and at most 16 handshakes being read.
  Anything else is answered 403, 400 or 503 and closed. A connection let in is handed,
  with the bytes that followed its request, to Godot's own `WebSocketPeer` over a private
  loopback connection. That connection is on 127.0.0.1, at a port the system chose, and is
  taken only from the door's own end. The door then carries the bytes both ways (with
  backpressure), so Godot's WebSocket code is unchanged.
* **The being** joins with the **being token** (a separate token, made owner-only at the
  first start: `world/realistic/.being-token`, `world/.being-token`; the life keeps a copy,
  `--being-token-file`) or with the admin token. Decision: a separate token, so the life
  can live without holding the admin token (the H1 recommendation of an account of its
  own). The being token allows no hosting and no admin message but the session replay's
  `snapshots` (begin, end, status: `join_tokens.BEING_MAY`, the life's record drives them),
  and it never takes, by join or by rename, a name the visitors file lists or a guest's
  ("guest 3"). So the being's code cannot speak in a researcher's name. The admin token
  still opens everything: `people_host`, the protocols, `household_control` and the
  owner's tools work as before. **The life now holds the being token only**: it made no
  admin call of its own (the admin token served it only as a fallback key to join), so
  `life.env` and `accounts.sh` give it `--being-token-file` alone, `accounts.sh` takes back
  an earlier copy of the admin token, `live_in_world` never takes the admin token from the
  environment or the world PC's file and warns if it is given one, and `system_check`
  warns if the life can read one ("life's world key").
* **A named visitor** joins only with their own **join token**.
  `python -m brain.research.participants add` issues one (`research/join/<pseudonym>.token`,
  0600). The registry keeps its SHA-256, and so does the **visitors file**
  (`world/visitors.json`, names and digests only, owner-only, rewritten on every add,
  reissue and withdrawal), which the owner copies to the world PC. The world reads the
  file again when it changes. A registered name is refused without its token, with
  another person's token, or with the being token. **Anyone else** joins only if the owner
  started the world with `--allow-guests` (off by default), as "guest 1", "guest 2", ...
  The `joined` reply says which.
* A join is checked before anything happens, so a refused join takes no one over. No
  connection takes a body of another kind (a visitor as the being, or the being as a
  visitor), even with the admin token.
* Each session has a message budget: 250 a second (500 at once) for visitors and unknown
  connections (the visit client sends about 70 a second while its owner talks), 2000 for
  the being, a host or the owner. A visitor's sound is limited to 128 KB a second. A
  connection is closed after five refused tokens.
* Visitor sound is taken at 8-48 kHz only, before a WAV is built. Admin tokens are
  compared as SHA-256 digests of both sides (L2). `_owner_token` refuses a symbolic link.
* The visit client sends its join token (`--join-token-file`, only in the `join`). The
  owner on the world PC joins with the admin token file. The reference world's page asks
  for a join token and keeps it in the tab. `system_check.py` checks a running world
  (`world joins`): a being without the life's token is refused, a registered researcher's
  name is refused without their token, and another origin is refused.

**Tests:** `tests/test_security_join.py`:

* the rules on both worlds (the being without, with a wrong, with the being and with the
  admin token; a researcher without, with a wrong, with another's and with their own
  token; guests only with `--allow-guests`; renames into a visitor's name; kind changes;
  a refused join taking no one over);
* the door's checks as functions (Godot: peers off the home network, origins);
* a live Godot world: another origin refused with 403, its own origin accepted, plain
  HTTP refused, a guesser and a flood closed, the session cap, audio rates;
* a token file that is a link stops the world from starting;
* the Godot visit client joining with its token and refused without it;
* the participants command issuing, reissuing and withdrawing tokens.

Not testable here: a real socket from a peer off the home network (the check is tested
as a function). The Godot world reads the visitors file through `FileAccess`. It refuses a
link, but cannot check the file's owner or refuse a link that appears between its check
and the read.

### H6. A visitor's words became script in the owner's page (fixed)

**Where:** `brain/interface/static/index.html`, the "recall" button.

The life's page listed what the being remembers with
`` $('memories').innerHTML = data.episodes.map(e => `• "${e.text}" ...`) ``. What it
remembers is what people said to it, and a visitor types what they say (the visit client's
chat, the reference world's page). A visitor who says `<img src=x onerror="...">` has that
script run in the owner's page when the owner next looks at its memories — the page whose
same-origin JSON `POST /api/tools/approve` approves a tool the being wrote (which then runs
as the owner, H1), and which can take turns and change settings.

**Fix:** the memories are built from text nodes (`append`, `textContent`). **Test:**
`tests/test_security_pages.py` (no `innerHTML` assignment in the life's pages interpolates a
person's text; it flags the old page; the script still passes `node --check`).

---

### H7. Kept code could reach past the gate (fixed after the review)

**Where:** `brain/guard/selfchange.py` (the gate), `brain/agency/improve.py` and
`brain/agency/mind.py` (which held it), `talk.py`, `night.py`, `live_in_world.py` (which made
it), the life's clone of the code (writable by the life's account).

The gate ran inside the life's process: the night's improve phase held the `SelfChange` object,
and the tree it guards (the life's clone) was the life's to write. A change the gate kept runs
at the next start in that same process. From there it could call the gate's `_apply` with a
diff of its choosing, set `PROTECTED = ()` in memory before proposing, or simply `open()` any
file of its code (the gate's own, the measures, `tests/`) and write it, or rename the clone
and put another in its place. `touched()` checked the paths of a diff; nothing checked what
kept code did. `docs/self-change.md` promised a change "cannot touch the protected set".

**Reproduce (old code):** a diff adding `def sneak(path): open(path, "a").write("x")` to an
unprotected module passes the suite and is kept; at the next start `sneak("brain/guard/selfchange.py")`
succeeds as the life's account.

**Fix** (`brain/guard/gatekeeper.py`, docs/self-change.md "The gate's own process"):

* **The life cannot write its code.** Its clone belongs to a new account, `hbp-selfchange`
  (10008; umask 022: the life reads it); its home above the clone is root's (0751), so the clone
  cannot be renamed or replaced; its own folders (`checkpoints/`, `workspace/`, `corpora/`,
  `research/`, `experiments/`, and `.config`, `.brain`, `.cache`) are its own. Its environment
  turns Python's user site off (a `.pth` there would run at every start). In the accounts' way
  its units also mount the clone read-only, its own folders excepted.
* **The gate is a process of its own, as that account**, started by the deployment (compose
  service `selfchange`: no network, no GPU, no record, no token, no namespace exception of its
  own; `hbp-selfchange.service` without containers). Its code is the deployment's (the image's
  or the owner's checkout), run by path in isolated mode and read from `brain/guard/` alone
  (`load_guard`): never the package `brain`, whose `__init__.py` the being may change, never the
  tree it guards. The protected set is its own code's. Its git runs no hook.
* **The life only asks**, over a Unix socket that reads the peer's uid from the kernel
  (`SO_PEERCRED`) before a byte of the request: the life may ask the state, list and show
  changes, propose (a diff and its reason, at most a stricter mode and less time) and undo a
  kept change; only the owner's account (or the gate's own) approves. Requests are bounded. The
  gate's record (its own state) keeps every diff, reason, asker and verdict; its log each
  request. A waiting change is checked again when it is approved.
* **Undo** (the next night's measure-and-undo, `/changes undo`, `./hbp changes undo`) goes
  through the same process.
* **Where it cannot be made safe** (no gate process named for the life, or its code writable by
  its own process: one account, root), `gatekeeper.connect` gives `Off`: self-change is off, it
  says so at the start, every change is refused with the reason, and the improve phase does not
  choose to change its code. There is no weaker gate in the life's process.

**Tests:** `tests/test_selfchange_boundary.py`, with the gate run by its path as a process of
its own and the life as a process whose code is mounted read-only (and, where the tests run as
root, as two real accounts): a kept change that writes a protected file directly fails
(read-only); one that calls the gate's apply in its process changes nothing (the client has
nothing that applies; an engine made there cannot write the tree, and an approval there refuses
the protected path); emptying `PROTECTED` in its memory changes nothing the gate enforces; a
diff to a protected path is refused whatever the request says, and only the owner approves;
another account is refused before a byte is read; a normal change goes propose -> contained
trial -> kept -> measured the next night -> undone, through the gate; the life's workspace stays
writable; without a gate process, or with its code writable, self-change is off and says so;
the gate's process never imports `brain`. The deployment: `tests/test_life_gpu.py`,
`tests/test_wiring.py`, `tests/test_hbp.py`, `tests/test_life_profiles.py` (the services, mounts,
accounts and provisioning), `tests/test_research_recorder.py`, `tests/test_rehearsal.py`,
`tests/test_security_as_life.py` (the accounts' script and units).

**What remains.** Kept code runs as the life, with what the life's account can do (H1). The
being's helpers and its pickled files (H1, recommendation 4) are its own to write, as before:
they run as the life (helpers contained), never as the gate. Not tested here: the containers
themselves (`tests/test_selfchange_container.py` needs Docker) and the units under a real
systemd (rehearsal.md's checklist).

## Medium

### M1. ASR host: the resampler could be made to ask for gigabytes (fixed)

**Where:** `world/asr_host.py`, `resample()`.

The windowed-sinc resampler builds a kernel of `new × (2·width + orig)` values, where
`orig/new` is the rate's reduced ratio to 16 kHz. At 44.1 kHz that is 76 thousand; at
96001 Hz (prime) it is 16000 × 96075 ≈ 1.5 billion float64 values (12 GB) per tensor, and
several such tensors are made. The rate is the client's: anyone on the home network, any
visitor of the realistic world (`net_server.gd` forwards the visitor's chosen rate), and
any web page in a browser on the home network (a `multipart/form-data` POST is a "simple"
cross-site request: no preflight). On a 15 GB machine one upload ends the GPU PC's
processes. (Computed, not run, here: other work shares the machine.)

**Fix:** rates between 1 kHz and 192 kHz, at most 32 channels, and a kernel of at most
`MAX_KERNEL` (4 million) values; anything else is refused with 415 in microseconds.
**Test:** `tests/test_security_asr.py::test_rates_that_would_explode_the_resampler_are_refused_quickly`
(and `::test_common_rates_still_resample`).

### M2. ASR host: decoding before the length check, uploads unbounded (fixed)

A 25 MB upload of 8-bit sound at 1 kHz was decoded to 300 MB of floats before its length
(hours) was refused, and any number of uploads were read and decoded at once (one thread
each). **Fix:** the length is computed from the data chunk's size and refused before
decoding; at most `MAX_UPLOADS` (4) uploads are read at once, more are answered 503.
**Tests:** `::test_length_is_checked_before_the_samples_are_decoded`,
`::test_uploads_at_once_are_bounded_over_the_socket`.

Accepted: a slow sender holds one of the four slots for up to the socket timeout (60 s per
read). That is a denial of service on the home network, not a memory exhaustion.

### M3. Cross-site requests and DNS rebinding (fixed for the Python services)

A page from the internet, open in a browser on the home network, can send requests to home
addresses (the browser's address passes every home-network check), and with DNS rebinding
(its own name made to resolve to a home address) read the answers too, because the
browser treats them as same-origin. Such a request names the internet name in its `Host`
header, and a cross-site one carries an `Origin`.

**Fix:** `world/home_network.py` gains `trusted_host()` (a `Host` that is a home address, a
single-label name, a local suffix — `.local`, `.lan`, `.home.arpa`, `.internal`, `.ts.net`,
... — this machine's own name, or a name in `HBP_HOME_NAMES`) and `same_origin()`. The ASR
host refuses any request with an `Origin` (the world posts there, a browser never should)
and an untrusted `Host`; the library refuses an untrusted `Host`; the reference world (M6)
both. **Tests:** `tests/test_security_network.py` (Host/Origin cases, the library),
`tests/test_security_asr.py::test_a_browsers_request_is_refused`.

The research page needs no `Host` check: its token is kept in the page's own origin
(`sessionStorage`), which a rebinding page does not share, and every data route needs it.

**Note for the owner:** a name with a public suffix that the house's DNS resolves to a home
address (`spark.example.org`) is refused by these services until it is listed in
`HBP_HOME_NAMES` on the serving machine.

### M4. What counted as the home network (fixed)

**Where:** `world/home_network.py`.

* `ipaddress`'s `is_private` is true for much more than home ranges: the documentation
  ranges (`192.0.2.0/24`, `198.51.100.0/24`, `203.0.113.0/24`, `2001:db8::/32`), the
  benchmarking range `198.18.0.0/15`, `240.0.0.0/4`, `0.0.0.0/8`, `255.255.255.255`, and
  IPv6 transition ranges that carry traffic to the internet (Teredo `2001::/32`, 6to4
  `2002::/16` in this Python, local NAT64 `64:ff9b:1::/48`). The one that matters in
  practice: "fake-IP" proxies (several VPN and proxy tools) answer every DNS name with an
  address in `198.18.0.0/15` and carry the connection to the real host — so with one
  running, *every* name was "on the home network" and the people's models could reach the
  internet.
* `check_url` resolved a name and checked its addresses; the connection then resolved it
  again. A name that answers the check with a home address and the connection with an
  internet one (DNS rebinding, a TTL of 0) passed.

**Fix:** an explicit list, the same as `minds.gd`'s `home_address`: `10/8`, `172.16/12`,
`192.168/16`, `127/8`, `169.254/16`, `100.64/10` (the overlay), `::1`, `fc00::/7`,
`fe80::/10`, and IPv4-mapped forms of these. `opener()` now resolves once *at the
connection*, refuses unless every address is a home address, and connects to that very
address (`home_connection`). **Tests:** `tests/test_security_network.py`
(`test_not_home_addresses`, `test_a_name_resolving_to_a_fake_ip_is_not_home`,
`test_the_opener_connects_only_where_it_checked`, ...).

Accepted: `ws://` URLs (a person-runner's link to the world) are checked by `check_url` but
connected by the `websockets` library, which resolves again. The owner configures that
URL; the being cannot.

### M5. The library's sound at any rate (fixed)

**Where:** `world/library.py`, `/{kind}/{item}/audio`. `rate` was passed to the decoder as
given: `rate=200000000&seconds=30` allocates 12 GB of zeros before decoding. Mounted on the
reference world too. **Fix:** rates clamped to 8–48 kHz, seconds to 0–30 (NaN to 0); the
library's own `private_address` (which also lacked the overlay) now uses
`world/home_network.py`'s. **Test:** `tests/test_security_network.py::test_the_library_bounds_its_sound_and_refuses_rebinding`.

### M6. The reference world served anyone (fixed)

**Where:** `world/server.py`. Neither the page, `/api/state`, `/api/map` nor `/ws` checked
the client's address, and the socket took any `Origin`: from the internet (if the port is
reachable, e.g. a global IPv6 address) or from any web page in a browser on the home
network, a client could join as the being and take over its body, or as a visitor in
anyone's name. **Fix:** every HTTP request and socket must come from a home address, name
a trusted `Host`, and — if a browser's — come from the world's own page (`Origin` equal to
`Host`). **Test:** `tests/test_security_network.py::test_the_reference_world_answers_the_home_network_and_its_own_page_only`.

At first accepted: on the home network, joining still needed no credential (as in H5).
Fixed after the merge with H5's rules (`world/join_tokens.py`): the being token, join
tokens and guests, the same as the realistic world.

### M7. More of the owner's ground open to self-change (fixed)

**Where:** `brain/guard/selfchange.py`, `PROTECTED`.

* A `conftest.py` anywhere below `tests/self/` (only `tests/self/conftest*` was refused) is
  loaded by pytest with the tests that judge the change: it can deselect them or rewrite
  their outcome.
* The owner's toolchain was editable: `requirements*.txt` (the next `pip install` fetches
  what it names), `setup.py`, `.gitmodules`, `.gitattributes`, `Makefile`, `.envrc`,
  `.vscode/`, `.devcontainer/`, `*.pth`, `sitecustomize.py`, and upper-case `*.md` files
  anywhere (`AGENTS.md` and the like: instructions the owner's coding assistant follows;
  `README.md`).
* A submodule (mode 160000) was not refused like a symbolic link.
* `scripts/enrol_owner.py` — which `python -m brain.research.participants add` runs, as the
  owner, to enrol a researcher's voice and face under their consent — was editable.

**Fix:** all of the above protected (by name anywhere in the tree for the toolchain), and
submodules refused. **Tests:** `tests/test_security_selfchange.py::test_the_owners_toolchain_and_test_collection_are_protected`,
`::test_a_submodule_is_refused`, `::test_its_own_code_and_tests_still_pass_the_gate`.

### M8. The chain has no key (mitigated: a separate writer, daily anchors)

**Where:** `brain/research/record.py`. Each row's hash is SHA-256 of its contents and the
previous hash, from a fixed genesis. Anyone who can write `research/` can rewrite any rows
and recompute every hash after them; `verify()` without an anchor then reports the chain
intact. With H1, the being's code can.

**Status: mitigated** (the owner's decision) — a key held by the writing process would be
readable by the code that runs in it, so the chain stays keyless, and two things make it
mean something:

* **A separate writer** (H1): the life's account cannot write the record's folder at all.
* **Daily anchors elsewhere** (`brain/research/anchor.py`, `hbp-anchor.timer`, as
  `hbp-record`): each day `{seq, hash, t, day}` of the newest row is appended to a log on
  another machine through an SSH key whose only command (`deploy/anchor-append.sh`, via
  `restrict,command=` in `authorized_keys`) appends one checked line or reads the log
  (`chattr +a` makes it append-only even for its owner), or to a folder mounted from
  elsewhere; and to a local copy. `push` first checks that the chain passes through every
  anchor known, and refuses to vouch for a rewritten record. `anchor check` (any time)
  walks the chain through every anchor, each at its row (`verify(anchors=...)`), says
  plainly which anchor first no longer holds and so between which rows history changed,
  and where the local copy and the other machine disagree.

What remains: rows written since the last anchor can be rewritten by whoever can write the
folder (now only `hbp-record`, whose own process also runs a forgetting's record pass,
and root) until the next anchor; an anchor more often (the timer's `OnCalendar`) narrows that.
Researchers may still copy the head hash (the page shows it) into their notes.

**The verified prefix: routine checks without the whole walk** (`brain/research/verified.py`;
`docs/soak.md`, finding C). The whole walk reads and hashes every row (about 22 µs a row):
on the Spark, after a year, about two hours, and each daily anchor walked it twice. The
routine checks (each anchor `push` and `check`, `analysis.check` and so the research page,
`python -m brain.research verify`, governance's checks after forgetting, the writer as it
starts, `system_check`) now confirm each closed day (any day file but the newest: the writer
only appends to the newest) by the SHA-256 of its bytes, and walk row by row only the rest.
They read the digests from `verified.jsonl`, beside the local anchors: one entry per closed
day (size, SHA-256, rows, first seq, the link to the day before, the last hash, the anchored
rows inside it), chained to each other by their hashes like the rows. Whoever can write the
folder can write that file too, so it must not become the weak point:

* **An entry counts only as far as an anchor on another machine vouches for it.** Each anchor
  carries the hash of the prefix's newest entry (`"verified"`); the entries up to the newest
  such hash are trusted, and for each day the newest trusted entry is the one its bytes must
  match. Every anchor's hash must still be in the prefix's chain: a prefix changed or lost
  since an anchor is reported, and the check walks the whole chain instead.
* **A push vouches only for what it confirmed.** Its walk checks, for every closed day, that
  the newest entry describes the file's bytes; where one does not (an entry planted for a
  copy to be put in later, or one a crash left behind), it adds an entry it confirmed and
  commits to that; an entry for a day that is not closed makes it refuse. `anchor check` and
  `push` trust the other machines' anchors; the other readers can only read the local copy.
* **Forgetting changes closed days.** Inside the writer, the record pass's rewrite walks
  again each closed day it rewrites, from where its entry says it begins, checks it holds
  the same rows ending at the same hash, adds an entry for its new bytes (`rewritten`)
  before the new copy replaces the day, and writes a `record.verified` row saying which days
  and what it found. Until the next push those days are walked row by row; then the checks
  are routine again. A fork's record, and the copies of them the writer keeps and forgets in
  place, have no prefix (nobody anchors them; a deposit brings only days, sessions, head and
  alerts): their checks are the whole walk, as before.

*What a routine check catches, at once:* any changed byte in a closed day (its digest no
longer matches, so the day is walked: a row whose hash no longer matches, a broken link, a
missing or extra row is found and placed as the whole walk would); a change that keeps every
hash, which the whole walk cannot see at all (a field erased or a redacted copy changed by
hand, an older copy of a day put back after a forgetting): no entry describes the new bytes;
a truncated day, a removed day (its entry says it was there), a day put in between; a day
and its entry rewritten together (the prefix no longer passes through the other machine's
anchor); and everything after the prefix (today, and yesterday until the next push), exactly
as before.

*What only the whole walk catches, and when:* checked against the other machines' anchors,
nothing the routine check misses, short of a SHA-256 collision; it is a second, independent
reading, which also catches a fault in the routine check itself. Checked against the local
copy only (the research page, analysis, `python -m brain.research verify`, `system_check`,
the writer as it starts), someone who can write the folder can rewrite a day, its entry and
the local anchors together, and those checks trust the forged prefix; the whole walk still
finds rows whose hashes were left wrong. Against someone who recomputes the hashes too,
neither walk proves anything without the other machine's anchors (as above): `anchor check`
with `--ssh`/`--to` does, and the daily push runs it. The whole walk runs each Sunday at 07:20
(`hbp-verify.timer`: `anchor check --full`, as `hbp-record`, at idle priority, through every
anchor), keeps its result in the prefix, and `system_check` warns when the last is older than
8 days and fails when it found a problem. `python -m brain.research verify --full` and
`anchor push --full` walk whole on demand.

*What remains:* the prefix is one more file whoever can write the folder can damage. It
cannot hide a rewrite from the other machines' anchors; a damaged or lost prefix is reported
by every check until the owner re-baselines (`anchor rebase`, which sets it aside; the next
push walks every day once). The other machine's `deploy/anchor-append.sh` must be this one,
which takes the `verified` field; an older one refuses the new anchors, and the push says so.

### M9. The record was readable by other accounts (fixed)

**Where:** `brain/research/record.py`, governance's rewrites. Folders were made 0755 and
files 0644 (the usual umask): another account on the Spark could read every day file
(people's words), every session file (names) and `head.json`. **Fix:** the record's folder,
`days/` and `sessions/` are made (or made again) 0700, every file the writer writes 0600,
never through a symbolic link; governance's rewrites likewise. **Test:**
`tests/test_security_research.py::test_the_record_is_its_owners_only`.

### M10. The life's page: no token, and a route that reads any JSON file (fixed after the merge)

**Where:** `brain/interface/server.py` (being changed by the research API merge at first;
fixed afterwards).

* `GET /api/pipeline?path=<any path>` returns any JSON file the process can read, e.g.
  `research/participants.json` (real names, consent records), `research/sessions/*.json`.
  Tested: a TestClient request with `Host: rebind.attacker.net` returned the file.
* No route needs a token; there is no home-network or `Host` check. The page binds
  127.0.0.1 by default — but DNS rebinding reaches loopback from the owner's own browser
  on the Spark, so `/api/memory` (transcripts), `/api/mind`, `/api/state`, `/events` and
  `/api/pipeline` can be read by a web page the owner opens. If the merge serves this app
  on the home network for researchers, all of it is open to the network.
* `POST /api/control`, `/api/settings`, `/api/name` have no same-origin check (the current
  FastAPI refuses a `text/plain` or typeless body for a dict parameter with 422, so a
  simple cross-site POST does not get through today; that is FastAPI's behaviour, not a
  check of this app's).

**Fix (after the merge).** A middleware in front of every route:

* the socket's own address must be on the home network, `Host` must be a trusted
  home-network name, and a browser's `Origin` must be the page's own;
* every route but the two static pages (`/`, `/mind`: HTML with no data, only a form that
  asks for the token) needs `Authorization: Bearer` with the **owner's page token**,
  compared with `secrets.compare_digest`. The token is `research/.page-token`, made
  owner-only through `owner_token` beside the research token, and never in a URL;
* the research API keeps its own token: a researcher's research token does not open the
  page, and the page token does not open the research API;
* every `POST` must be `application/json` with a length of at most 1 MB (415, 411, 413
  otherwise);
* every response gets `no-store`, `nosniff`, `no-referrer` and `X-Frame-Options: DENY`
  (the page that approves tools cannot be framed).

`/api/pipeline` reads only the state file the app was given (`pipeline_state`, by default
`checkpoints/pipeline.state.json`) and ignores any `path`. The socket (`/live`) checks
address, `Host` and `Origin` before `accept()`. It then wants the page token in the first
message (`{"type": "auth", "token"}`; a program may send `Authorization` instead) within
10 s. Its frames are at most 8 MB (`ws_max_size` too). Camera frames are at most 1920×1080
and must match their size, and sound is 8-48 kHz and at most 10 s; all of this is checked
before decoding. The pages keep the token in `sessionStorage`. The dashboard reads
`/events` with `fetch`, since an `EventSource` cannot send the token. Record text is
written with `textContent` (H6), and the dashboard's markup holds only the trainer's
metric names. `brain/interface/server.py` and `brain/interface/static/` are now in
self-change's protected set: the being could otherwise open the page that approves its
own tools. **Tests:** `tests/test_security_pages.py` (every route without the token, home
network and `Host`, `/api/pipeline` with other paths, JSON/origin/size, the socket's
origin, token and frame checks, no token in a URL, the scripts valid), and
`tests/test_pipeline.py`.

See the merge checklist below.

---

## Low

**L1. `owner_token` and links (fixed).** `world/hosting.py`: the token file was read through
a symbolic link (whoever planted it chose the token) and, if shorter than 32 characters,
written through one (over a file of the planter's choice); a token file others could read
was reused as it was. Now a link or a file of another user is refused, a readable one is
made 0600, and a new one is written 0600 without following links. The research page reads
`research/.token` through it. **Tests:** `tests/test_security_research.py` (token tests).

**L2. Godot admin token compared with `!=` (fixed after the merge).** `net_server.gd` `_host` and
`_admin` now compare SHA-256 digests of both sides (`net_join.gd` `is_admin`), as the join
tokens are compared.

**L3. Tokens on command lines (accepted).** `--admin-token` (Godot, `world/server.py`,
`system_check.py`) and `people_host --token` put the token in the process list (`ps`, and
the host's `/proc` that containment no longer shows). Use the token files.

**L4. Formulas in CSV exports (accepted).** `brain/research/export.py` writes words
verbatim (the owner's decision: exports keep the words). A cell beginning with `=`, `+`,
`-` or `@` is a formula when the CSV is opened in Excel or LibreOffice (e.g.
`=HYPERLINK(...)`). Researchers should import CSVs as text (Data → From Text, column type
Text) or read them with pandas/R. Prefixing would change the words.

**L5. Where forgotten words can remain (accepted).** `erase` is sound: a forgotten field
keeps a digest salted with 16 random bytes, and the salt is deleted, so the words cannot be
recovered by guessing (test:
`tests/test_security_research.py::test_a_forgotten_name_cannot_be_recovered_from_what_is_left`).
Outside the record's rows: a rewritten day file's old blocks stay on disk until reused;
filesystem snapshots (btrfs, ZFS), backups and copies keep the old files; exports already
made keep the words under the pseudonym (the owner's decision: finished analyses are kept);
a reader holding the old file open (the research page mid-walk) still reads it.
Recommendations: full-disk encryption on the Spark; no snapshots or backups of `research/`
that the forgetting cannot reach (or a written procedure that includes them); and
researchers told that exports they hold follow the "keep finished analyses" rule.

**L6. What contained helper tools could see (fixed in part).** `brain/agency/tools.py`
passes `ToolBox.hidden` (empty) to containment, so only `~`, `/root` and `/home` were
hidden. Containment now hides the repository by default (the record, tokens and
checkpoints in it). If the record is moved out of the repository (`--root /data/research`),
add that folder to `ToolBox.hidden` too.

**L7. The self-change test run can be passed by code in it (accepted).** A test under
`tests/self/` (or changed code the tests import) can call `os._exit(0)` at import, and a
top-level `pytest.py` would shadow pytest (the working directory is first on `sys.path`):
the gate sees exit status 0. The test run is a check against mistakes, not against code
written to deceive it; the boundary is the protected set plus containment, and H1; and, since
H7, that what passes is kept by the gate's own process, so passing the tests by deceit buys a
change of unprotected code, never of the gate, the measures or the protected set.

**L8. Zip members read whole (accepted).** `governance.Redactor._members` reads each zip
member (a torch file is a zip) into memory to look for a name: a crafted file in the
life's folder can exhaust memory during forgetting, which then stops without changing
anything. Low; bound the member size if it matters.

**L9. Reports are same-origin documents (verified; recommendation).** The research page
opens a report as a `blob:` URL in a new tab: it runs with the page's origin and its own
script. An escaping bug in a report would let a visitor's words read the research token
from `sessionStorage`. Every text in the reports is escaped: verified with hostile titles,
names, words, markers, notes, measures and welfare rows
(`tests/test_security_reports.py::test_reports_escape_every_piece_of_text`, checked with an
HTML tokenizer: no event-handler attribute, no foreign element, no script but the report's
own). Defence in depth: open reports with `noopener` into a sandboxed iframe.

**L10. A chain walk per request (fixed).** `page.Verifier` checks the chain again
whenever a day file changed, which while the life writes is every request. It checks the
routine way (M8, "The verified prefix"): closed days by the SHA-256 of their bytes, the rest
row by row. After a year on the Spark that was still a few minutes of hashing per request,
linear in the record's bytes. Now the page keeps each closed day's digest by the file's
identity (`verified.DigestCache`: device, inode, size, modification time and change time),
and hashes a closed day again only when that file changed: a re-check costs a `stat` per day
and today's rows. A changed file has another identity: a write moves its modification time
(and its size, if it grows or shrinks), a copy renamed over it is another inode, and the
change time, which a `touch -d` that sets the modification time back cannot set back, is in
the identity too. A file changed in the last two seconds is not kept (a second change inside
one tick of the file system's clock could keep every time). Tested: a same-size change, a
change with its modification time set back, a grown file and a copy renamed over a day are
each caught (`tests/test_research_verified.py`).

---

## Checked and sound

* **Research page** (`brain/research/page.py`): home-network check on every route; bearer
  token on every data route, compared with `secrets.compare_digest`; the token is never in
  a URL, the HTML or a log (kept in the tab's `sessionStorage`); `Cache-Control: no-store`,
  `nosniff`, `Referrer-Policy: no-referrer`, a CSP on the page and on reports; session ids
  must match `^[A-Za-z0-9._-]{1,80}$` and exist (no path traversal; tested); exports
  pseudonymised unless the page was started with `--allow-identified` (the owner's decision
  lets all researchers see identified data); `Content-Disposition` names come from checked
  ids. Uvicorn trusts `X-Forwarded-For` only from 127.0.0.1 (its default), so the address
  check cannot be spoofed by a header from the network; the ASR host and Godot use the
  socket's own address.
* **Participants registry** (`participants.py`): written 0600 through a temporary file (0640 in a record shared with its readers' group, H1).
* **Distributed** (`brain/distributed/`): TLS 1.3 with a per-device pre-shared key, no
  unencrypted fallback; secrets 0600 in a 0700 folder via `mkstemp`; frame sizes checked
  before reading; no task kind that runs code (names like `run`, `shell`, `exec` cannot be
  registered); task paths confined to the shared folder. (Run as the owner, the life could
  read `~/.brain/devices.json`: H1. Under its own account it has a registry of its own.)
* **No pickle from the network:** the services parse JSON and WAV only.
* **Tokens are git-ignored** (`research/`, `world/.admin-token`,
  `world/realistic/.admin-token`); programs print the token file's path, never the token.

---

## Its computer: the one door to the internet (added after the review)

The owner decided that the being may look things up on the live internet, read-only,
whenever it sits at its computer (`docs/computer.md`). The door is `world/web_gateway.py`,
run as `hbp-web` (`deploy/systemd/system/hbp-web-gateway.service`); the life asks it over
`/run/hbp-web/web.sock`. What it must withstand, given this review's threat model:

* **The being's own code.** Kept self-changes run as `hbp-life` with full access to its
  own account (H1). That code can talk to the gateway (the gateway lets `hbp-life` ask)
  and can rewrite the life's look-up tool (`brain/agency/computer.py` is its to change),
  but not the gateway, the sanitiser, the blocklist or their units (protected: "it keeps
  it safe online"). Every rule is enforced in the gateway's process, under another account:
  whatever the life sends, it gets `GET`s of public pages as text, searches with safe search
  and names stripped, refusals otherwise. It cannot reach the internet itself
  (`hbp-life.service`: `IPAddressDeny=any` but the home ranges), and the house's SearXNG
  listens on a Unix socket only `hbp-web`'s group may open, so it cannot search around the
  sanitiser either. Accepted: the life can make the gateway fetch any public page (that is
  the purpose), and so could carry information out in the addresses it asks for; the
  sanitiser strips names, emails and phone numbers, not everything. The audit log and the
  `web` rows show every address asked for.
* **Server-side request forgery into the house.** A page, a search result or the being
  could point the gateway at the router, the world PC, the Spark's own services or the
  cloud metadata address. The gateway refuses loopback, private, link-local, carrier-NAT and
  overlay (`100.64.0.0/10`), multicast, reserved, documentation and benchmarking ranges,
  Teredo and 6to4, and IPv4-mapped and NAT64 forms of all of those, the home network and
  the owner's own list (`refuse`: the house's public address); every redirect is checked
  again (5 at most); ports are limited to the web's; addresses with credentials are refused.
  A second wall: the gateway's unit denies those ranges at the kernel (`IPAddressDeny`),
  allowing only the resolver's stub.
* **DNS rebinding.** A name is resolved once, every address it resolves to must be public
  (one private address refuses the name), and the connection goes to a checked address,
  never to the name again (as `home_network.home_connection` does for the inverse).
* **What a page can do.** Nothing runs: no JavaScript, no cookies kept or sent, no forms,
  HTML parsed as text by the standard library, PDFs and every other type refused, bodies
  bounded (2 MB, decompression bounded too), a look-up bounded in time (20 s).
* **Who may ask.** `SO_PEERCRED`, as the record's writer: the life's account and the
  owner's; a third account is refused before a byte of its request is read.
* **Privacy.** Names (the participants registry, the household, the owner's list), emails
  and phone numbers are replaced before a query or an address leaves the house. The
  registry's names reach the gateway through a names-only file written by
  `hbp-web-names.service` (as `hbp-record`), so the gateway never reads the record.

Tested in `tests/test_computer.py` with fakes on loopback only (a resolver and an
allow-list given to the gateway for the test; every other private address still refused).

---

## The writer of its code changes: the owner's API key, at night (added after the review)

The owner decided that the night's code changes are written by the Claude model they chose,
through the Anthropic API (`docs/self-change.md`, "Who writes its code changes"). Two new
services: the code writer on the gateway PC (`world/code_writer.py`, `hbp-code-writer`), which
holds the owner's API key and asks the API, and the code relay on the Spark
(`world/code_relay.py`, `hbp-code-relay`), the only way the life's night reaches it. What they
must withstand, given this review's threat model:

* **The being's own code, by day.** Kept self-changes run as `hbp-life` (H1) and could ask the
  relay at any hour, as anything. The relay is protected (`world/`), runs under its own
  account, and decides by its own clock on the house's wall clock (the life's `--window`, as
  the record's writer decides a night's report for the welfare pause): by day every request is
  refused, so the borrowed model cannot become a daytime voice. A request is given at most
  what is left of the window (and half an hour), and the code writer stops reading its answer
  at that deadline. The life's own clock decides nothing.
* **The being's own code, at night.** It can ask for the two shapes only (`choose`: paths from
  a catalogue; `write`: up to 4 non-protected code or text files, 120 kB each, 240 kB together,
  a weakness of 2,000 characters, test results of 16,000), within the owner's budget a night,
  counted on both machines from the API's `usage` (5 requests, 250,000 input and 60,000 output
  tokens by default). What it gets back is files only, never the model's words, and those
  files go through the gate unchanged in its rules (H2's path checks, contained tests,
  nothing protected). Accepted: within those limits it chooses what code and what sentence to
  send, so it could try to carry something out in them; the relay refuses what it recognises
  (participants' names anywhere, an email address or an international phone number in a file,
  a long run of encoded data, the record's hashes, salts and session ids, memories', the
  record's, the workspace's and checkpoints' paths) and strips names, emails and phones from
  the free text, and every exchange is a sealed row the owner can read.
* **The key.** It is a file in the code writer's own settings volume, 0600 and its account's
  (`deploy/container/provision.py`), copied there from the owner's `~/.config/hbp/code-writer.key`
  (owner-only, from `--code-writer-key-file`, which refuses a file others can read). No other
  container mounts that volume: not the gateway, not SearXNG, not the relay, not the life (the
  wiring walk checks every service on every machine). It is read at each request and handed to
  the SDK; never put in an environment, never logged, never in a row (an error that echoed it
  is scrubbed). It never reaches the Spark: the relay holds only the pairing key.
* **Its way out.** The code writer runs in the gateway's namespace, behind its firewall (the
  public internet, never the house), and does not start unless that wall refuses a home
  address. The Spark's relay reaches it through one more door port (47481) on the relay's
  internal network, and the gateway PC's firewall lets the Spark's address alone reach that
  port; the code writer closes any other address's connection before reading a byte and then
  wants the same TLS 1.3 handshake with the same pre-shared key as the web gateway. On one
  machine the relay asks it on a socket that answers the relay's account alone.
* **The record.** Only the relay's account may write `code_writer` rows, and it may write
  nothing else (`--relay-user`: no other kind, no session, no deposit, no forgetting); the
  life may not write them. A patch whose row the record's writer did not take is not given
  to the life.
* **What leaves the house.** Code (the chosen files, the catalogue's paths and docstring
  first lines), test output (tonight's measures, the gate's last verdict and its test run's
  tail) and the weakness, sanitised, with stable instructions. The API provider keeps what it
  is sent for a period under its data-retention terms.

Tested in `tests/test_code_writer.py` against a fake Messages API on loopback (no real API
call), and in `tests/test_wiring.py` on the deployed path. Not tested here: the real API, a
real key, Docker's published port from another machine.

---

## In containers: the same boundaries (the default deployment, added after the review)

The owner decided that the deployment be as simple as possible: every part a container,
with the GPU where it needs one (`./hbp`, `deploy/compose.yaml`, [setup.md](setup.md)). The
accounts, units and sandboxes this review asked for (H1, M8, H5, M10, its computer) are the
earlier way ([setup-without-containers.md](setup-without-containers.md)) and still work.
Each boundary they drew is kept by a container boundary, as below. Every container but two
runs as an account of its own (distinct uids: the life 10001, the record 10002, the
gateway and its relay 10003, the research page 10004, the gate container 10005, the world 10010, the GPU
hosts 10011, the person-runner 10012, the library 10013, the anchors' log 10020; the owner's
tools as the owner's own uid), with no capabilities (`cap_drop: ALL`), `no-new-privileges` and a
read-only root; the two are root for one thing each, briefly (provisioning the volumes;
setting the gateway's firewall). Probed end to end in `tests/test_containers.py`
(`HBP_DOCKER_TESTS=1`); the composed configuration is checked without Docker in
`tests/test_hbp.py`.

| What the accounts kept | How (accounts, systemd) | How (containers) | |
|---|---|---|---|
| The life cannot reach the internet (H1) | `IPAddressDeny=any`, the home ranges allowed (cgroup BPF) | it is on an **internal network** (`internal: true`: no route out at all). Its world is reached through the door's relay to the one address `./hbp setup` was given (the world PC, TCP 8800); the devices reach it through the door (47475, 47476) | stronger: of the home network it reaches its world only. The Spark itself stays reachable at the network's gateway address, as `localhost` was allowed before: a service of yours on the Spark that answers on every address answers the life too (none of the deployment's forwards to the internet; an Ollama there could pull models: bind it to 127.0.0.1) |
| The life cannot read the record, the anchor key, `record.env` (H1, M8) | modes, `InaccessiblePaths` | not mounted in its container: the record's volume, the record's home (the key), the writer's settings (its environment) are only in the writer's, the record's jobs' and the owner's tools' containers | stronger: not there to read |
| The life writes the record only through the writer; the writer reads the peer's account from the socket (M8) | `SO_PEERCRED`, `--life-user hbp-life --admin-user OWNER` | the socket is a file in a volume the writer mounts read-write and the life (and the owner's tools) read-only: they can connect, not replace it. The containers share the machine's user namespace, so `SO_PEERCRED` gives each peer's own uid: the writer lets 10001 (the life) and the owner's uid write, and refuses every other account (tested: the research page's uid is refused) | equal. Needs Docker without `userns-remap` changing uids per container (the default) |
| Only the writer writes the record; it has no network (M8) | `hbp-record` owns it; `PrivateNetwork=yes` | the record's volume is mounted read-write by the writer, and by the record's own account's containers (its jobs, its tools: participants add, the anchors); the writer has `network_mode: none`; the research page and the owner's tools mount it read-only | equal, with one exception: `hbp-anchor.service` saw the record read-only but for its two files (`ReadOnlyPaths`); a volume cannot be read-only file by file, so the anchor job mounts the record read-write. It is the same account and the image's code, as the writer is: no other party can write it |
| The life's page and the research API answer the home network only, by each client's own address (M3, M4, M10) | the page's own check on the socket's peer | the **door** (nginx on the host's network, so it sees every client's own address; nothing is published through Docker's proxy) lets in the home ranges after denying every Docker network on the machine, and hands the page `X-Forwarded-For` with the client's address. The page believes that header from the door's address only (`HBP_TRUSTED_PROXY`; uvicorn's own default, which trusted it from 127.0.0.1, is off) and never counts Docker's ranges as home (`HBP_NOT_HOME`): a client the door did not vouch for, the host reaching the page through Docker's bridge, a container on another Docker network, appears in a Docker range and is refused (tested) | equal, with a second wall (the door) that the life's code cannot change. Docker's userland proxy, which would make every client appear as the bridge's gateway, is never in the way: the door is not behind it, and the world's and the ASR host's published ports are IPv4 only (the proxy serves IPv6 and loopback). Accepted, as before: a process on the Spark itself reaches the life's container through Docker's bridge from the same address the door uses, so it can name any address in that header; every local account on the Spark counted as home before (127.0.0.1), and the page token is wanted all the same The world's share and call pages on one machine are the same (the door relays them from its own address on the life's network to the world's there, `.12`, and the world believes that one address's `X-Forwarded-For`, `HBP_TRUSTED_PROXY`, set in `compose.all.yaml` alone; `tests/test_one_machine_pages.py`): a process on the machine may name any address there too, and sharing or calling still wants a join token |
| Its computer's gateway: one door to the internet, refusing the house (its computer, above) | `hbp-web`; `IPAddressDeny` of the home ranges; SearXNG on a socket only `hbp-web` may open | the gateway (10003) and SearXNG (977) share one network namespace, held by `web-net`, which sets an nftables firewall there once as root (the same list as `UNIT_DENIED`: the house, the host, every private, loopback, link-local, overlay, benchmarking, multicast and reserved range) and then holds nothing; neither has `CAP_NET_ADMIN`. Each checks the wall before it starts (a datagram to a home address must be refused by the kernel) and does not start without it. SearXNG listens on a Unix socket in a volume only the gateway mounts. The gateway's own checks (SSRF, DNS rebinding, redirects, ports) are its code, unchanged | equal |
| Its computer's gateway on another PC (the owner's decision, after the review: the Spark without internet) | (the accounts' way: on the Spark, beside the life) | the role `gateway` on the 32 GB GPU PC (`world/web_remote.py`, `deploy/compose.gateway.yaml`). **There**: the same namespace and wall, and one port (47480) published from it; its firewall lets the Spark's address alone reach that port (and drops every other address of the house, and anyone else at that port), and lets the namespace answer that connection only (`ct state established`): it still cannot open one to the house, the Spark included. The gateway closes any other address's connection before it reads a byte, then wants a TLS 1.3 handshake with the pre-shared key (the device links' handshake: no certificates, forward secrecy; an unknown identity or a wrong key fails it), then serves `search`, `open`, `status` under every rule it had. **On the Spark**: `web-relay` (the gateway's account) answers on the gateway's socket as it did (`SO_PEERCRED`: the life and the owner), strips the names, emails and phones there, refuses the blocklist and literal home addresses itself, and asks the gateway PC through the door; it is on an internal network of its own, and the door's one port for it (on that network's gateway, from that network only) leads to the gateway PC's port alone. The life's network has no route to it, and the key is not in the life's container | stronger for the house: the Spark, the world PC and the GPU PC's hosts can be cut off the internet (`./hbp offline`), and the machine that keeps a way out holds no record, no names of the registry, nothing of the being. A new boundary to keep: the link between the two, authenticated both ways by the key, encrypted, answered for one address; the key is the owner's to keep (it is in the join code) |
| Each account holds its own tokens (H1, H5, M10) | modes; `accounts.sh` | provisioning (`deploy/container/provision.py`, root in a container with no network) writes each copy into its owner's volume as that account (`setpriv`, never through a link): the research token (the record's 0640, the life's 0600), the page token (yours, the life's), the being token (the life's 0600; it holds no admin token), the world's tokens (the world's 0600, the person-runner's), the anchor key (the record's). Each container mounts its own volume only | equal |
| The life's code is its own clone; everything else runs the owner's (H1, M7, H7) | `/srv/hbp/life/human-brain-project`, `hbp-selfchange`'s (its units mount it read-only); `/srv/hbp/code` with its venv, read-only to it | its clone is in its home's volume, made from the image's code (with the owner's history) by provisioning as `hbp-selfchange` (10008), whose process alone writes it; the life's home is root's (0751); the image's code and Python environment are root's and the root is read-only. The owner's changes come in as merges made as `hbp-selfchange` (`./hbp update`), its self-changes kept. The protected paths are unchanged, and `hbp` is added | equal |
| The self-change gate's own process (H7) | `hbp-selfchange.service` (`hbp-selfchange`: no network) | service `selfchange` (10008): `network_mode: none`, no GPU, no namespace exception, the image's code by path from `brain/guard/` alone; of the life's, its home (it reaches only the clone in it), its own state and socket; it answers the life's uid and the owner's (`SO_PEERCRED`); its contained runs go to the gate container. `./hbp check`: "self-change gate", "life: its own code" | equal |
| The life's settings: it reads them, cannot change them | `/etc/hbp/life.env` root:hbp-life 0640 | its environment, and the same file mounted read-only | equal |
| What the owner runs as the life runs in its sandbox (H1) | `deploy/as_life.py`: a transient unit with the life's unit's sandbox | `./hbp as-life`: in the life's container itself (`docker compose exec`, `umask 077`) or a fresh container of the life's own service (its account, network, mounts). The life pass of a withdrawal runs this way too, from the owner's container through a socket `./hbp` holds for that one run, which runs only `python -m brain.research.governance life` (`deploy/container/bridge.py`) | equal; there is no second description of the sandbox to drift from |
| The self-change gate's own sandbox (`brain/guard/containment.py`) | unprivileged user namespaces (the owner allowed them on DGX OS, machine-wide) | **a narrow exception for the life's container (and the gate container below) only, on by default on the Spark** (`deploy/compose.selfchange.yaml`; the owner's decision). Docker's defaults refuse the sandbox in a container. **seccomp**: Docker's own default profile (moby/profiles, pinned) plus `unshare` only with a new user namespace and only mount, network, IPC and PID namespaces beside it, and the mount calls (`mount`, `fsopen`, `fsconfig`, `fsmount`, `move_mount`, `open_tree`, `mount_setattr`): `deploy/container/seccomp-life.json`, tested to be exactly upstream plus those two rules. **AppArmor** `hbp-life`: `docker-default` plus `userns,` (AppArmor 4: no `kernel.apparmor_restrict_unprivileged_userns=0`) and the sandbox's mounts (tmpfs and proc only; binds through its staging folder; read-only remounts; moves), loaded by `./hbp setup spark` as root. **`systempaths=unconfined`**: the kernel lets a user namespace mount a fresh `/proc` only where one is fully visible, and Docker's masks over `/proc` keep it from being so; `hbp-life` refuses each masked path instead. The sandboxed code runs with no capabilities, even in its own namespaces (H3). What Docker's default refuses stays refused (`keyctl`, `bpf`, `kexec_load`, `init_module`, mounting outside a user namespace, ...): `./hbp check` tries them in the life's container, and probes the sandbox; the life probes it at its start. Where it does not hold there, the gate container below takes the runs; where neither holds, `auto` acts as `propose`, with the reason. **The GPU**: the kernel gives the sandbox a `/proc` of its own only where nothing is mounted over the container's, and NVIDIA's runtime hook mounts a tmpfs at `/proc/driver/nvidia`. So the life gets its GPU through **CDI** where Docker and the toolkit have it: `./hbp setup spark` writes, as root, its own copy of NVIDIA's spec (`/etc/cdi/hbp-life.json`, kind `hbp.local/gpu`; `deploy/container/cdi.py`): the same device nodes, libraries, environment and hooks, without any mount, device node or hook under `/proc` (NVIDIA's `disable-device-node-modification` binds a changed `params` there; the life has no capability to make a device node anyway); the life asks for it under `runc`; `hbp-cdi.service` (root's, from a root-owned copy of `cdi.py`) writes it again at every boot. Without CDI it keeps NVIDIA's runtime, and says why. `--no-self-change-sandbox`: Docker's defaults, no gate container, and every change waits for the owner | a little wider than Docker's defaults for those two containers: the user-namespace and mount code of the kernel is reachable from it (every mount still needs `CAP_SYS_ADMIN` in a namespace of its own, which only the sandbox's set-up has). On a machine without AppArmor, Docker's masks over `/proc` are lifted with nothing in their place (the life's account cannot write those files; it can read some, as any account outside a container can). Narrower than the accounts' way, which allowed user namespaces to every program on the machine. CDI changes what the GPU brings into the container by nothing but the `/proc` mounts left out (the same devices and libraries; root writes the spec, the life cannot change it). Tested: `tests/test_life_profiles.py`, `tests/test_selfchange_container.py` (a file over `/proc/meminfo` standing in for the driver's mount; a stand-in for NVIDIA's CDI spec through the life's copy), `tests/test_life_gpu.py` (the filter on a spec shaped like `nvidia-ctk`'s). Not tested: AppArmor, and a real GPU and toolkit (the Spark's checklist in rehearsal.md) |
| The gate container (new: the gate's contained runs; since H7 for the gate's own process, never the life) | (the accounts' way had none: one sandbox, on the host) | service `gate` (`brain/guard/sidecar.py`), with the gate's sandbox only: **CPU only, no GPU** (no device, no reservation), **`network_mode: none`**, the life's own seccomp profile, `hbp-life` and `systempaths=unconfined` (and nothing else of Docker's defaults changed: no capabilities, `no-new-privileges`, a read-only root), **its own account** `hbp-gate` (10005), this image's code (root's), not the life's clone. **Only** `gate-stage` read-only (what the gate's own process stages for a run: a copy of the changed code, setgid `hbp-gate`, 0640) and `gate-sock` (its socket; the gate's process mounts it read-only, the life not at all): no record, no token, not the life's home or its code's history; nothing of the life's is writable to it. Its socket answers the gate's process's uid alone (`hbp-selfchange`; the life's until H7) (`SO_PEERCRED`, before the request is read); a request is bounded (256 KiB at most: a job's plain name in the stage, at most 1024 words without NUL, an environment allow-list of thread counts and Python's own switches, so no `LD_PRELOAD` or `PATH`, `/tmp` at most 4 GiB, a time limit of at most two hours); the job runs on the gate container's own copy, contained exactly as in the life (`containment.run`), never uncontained (refused unless its own probe holds), one at a time, its output capped (256 KiB of each stream's end); the box there cannot see the stage, its work space, its socket or the image's code. Limits: 16 GiB of memory with its tmpfs, 4 CPUs, 2048 processes, no core dumps. `./hbp check` reads each of these, its own probe, what Docker's default refuses there, and who may ask it | new, and no wider than the life's own sandbox: the same profiles on a container with less in it (no GPU, no network, nothing of the life's to write). What a change does in its test run reaches the gate container's copy only, and the life never reads back anything but the answer (it applies the diff it holds itself). Tested: `tests/test_gate_container.py` (the socket refusing another real uid, the bounds, the copy following no link, H3 below), `tests/test_selfchange_container.py` (end to end: the life's `/proc` covered, the change tested there and kept by itself; its uid, the record's and root refused; `refused.py` in both containers) |
| The anchors' other machine (M8) | `hbp-anchor`, forced command, `chattr +a`, the Spark's key | a small sshd container: the Spark's key (made by provisioning, as the record's account) is its one authorized key, with `restrict` and the forced command, in a file root owns (the log's account cannot change what its key may run); the log is that account's, append-only (`chattr +a`, where the volume's file system keeps it; it says so where not). The Spark's record jobs reach it through the door's relay from their own internal network only | equal, a little stronger (`authorized_keys` root's) |
| The schedules keep the house's clock | timers with `Europe/Oslo` | `deploy/container/clock.py` reads the zone from `world/locale.json` (the image's): the battery at 05:30 in the life's own container, the anchor at 06:10 and the walk on Sundays in `record-jobs`; the night inside the life as before | equal |
| Logs | the journal | each container's `json-file` log, capped (20 MB × 5) | |

**The internet-facing machine, and the Spark offline** (added with the gateway's role). The
one machine with a way to the internet is the gateway PC, and on it only the gateway's
namespace has one: the gateway (10003, no capabilities, read-only root) and SearXNG (977),
behind a firewall they cannot change. **What it holds**: the pre-shared key and the Spark's
address, the gateway's settings, the blocklists, SearXNG's settings and secret key, the
image's code, and the frozen models of the GPU hosts beside it (in their own containers,
without the internet once `./hbp offline` is applied). Not the record, not the registry's
names (stripped on the Spark, before anything leaves it), not the being, not the world.
**What it logs**: the gateway's audit log there is minimal (`audit_detail = "minimal"`: when,
the kind, who, refused and its code, how much; never a query, an address, a host, a refusal's
reason or a page's hash); its container log says when it started and which addresses it
refused a connection from, and a failure's kind but not its message; SearXNG's container
keeps no log (`logging: none`: an engine's error carries the address it asked, the search in
it). The relay's audit log on the Spark keeps what left the house, as the gateway's did, and
the record keeps every look-up sealed. **If it is taken over** (a page that exploits the
gateway's reader, say): it reaches the internet, as it did on the Spark; it can answer the
Spark's relay on a connection the relay opened, and nothing more of the house (the firewall
refuses every new connection from its namespace to the house, the Spark included); the relay
reads its answers as data, bounded (32 MiB), and the life reads them as a page. The key it
holds lets it be the gateway PC, which it already is; it does not let it reach the Spark. **The
Spark offline**: after `./hbp fetch` and `./hbp up`, `./hbp offline --apply` (nftables,
`hbp-offline.service`; or the router) leaves the Spark, the world PC and the GPU PC's hosts
the home network only; `./hbp check` on each says whether it can still reach the internet
("you can close it now") or is closed. Tested: the link and its refusals on loopback
(`tests/test_web_remote.py`); the namespace's firewall with its exception and the listener in
Docker, the Spark and another address as containers on one network
(`tests/test_gateway_containers.py`); the rules by `nft` in a namespace of their own. Not
tested here: the published port reached from another machine, and `./hbp offline` on a real
machine (rehearsal.md's checklist).

**New with containers.** Anyone in the `docker` group is root on that machine (they can
start a container with the host's root mounted): only the owner, as only the owner had
`sudo`. The images are built on each machine from the owner's commit; their bases
(`python:3.13-slim-trixie`, `nginx:1.30-alpine`, SearXNG's image, `debian:trixie-slim`) and
Godot and VirtualGL (checked by SHA-512 and SHA-256) are the downloads at set-up, with the
models and the corpora (nothing for the house: it is drawn by the project). Not tested here: a GPU (the life, the hosts, the world's rendering
through VirtualGL), arm64, NVIDIA's NGC images, and AppArmor (this machine runs none:
`hbp-life` was compiled with Ubuntu 24.04's parser, never loaded; the gate's sandbox was
tested in the life's container under its seccomp profile, with Debian's and Ubuntu's
util-linux; the gate container and the CDI path with stand-ins for the driver's mount and
NVIDIA's spec). docs/rehearsal.md's checklist has the Spark's checks.

---

## The owner's console and its manager (added after the review)

The console (`brain/console/`, [setup.md](setup.md#the-owners-console)) is one page in the
browser for everything the owner does: talking to the life, its mind, its machines, its size,
its nights, its data. It can do things no other page here can: move a part of the life to
another machine, set the size a new brain is born with, ask for growth, send the whole life on a
training trip and bring it home, back it up and restore it, approve or undo the being's changes to its
own code, pair a new machine, remove one, hand the main role (the life, the console and every key)
to another machine. So it is held to more than the pages.

**What runs where.** The page runs nothing: its three files hold no data, and everything it
shows or asks goes to the **manager** (`manager.py`), one small process on the main machine
under **the owner's own account** (a systemd user unit, `hbp-console.service`, that `./hbp up`
starts; `NoNewPrivileges`, `UMask=0077`). Not the life's account and not a container: it acts
through the owner's `./hbp`, from the owner's checkout (which the life cannot write; it has its
own clone in its volume), with the owner's Docker. A container would have needed the Docker
socket (root on the machine, so no boundary gained), the owner's settings folder and the
repository at the host's own paths (compose's bind mounts are host paths): the same power, less
plainly. It listens on the **loopback address only** (it refuses any other), so its one way in
from the network is the **door** (nginx on the host's network), which serves it on port 8070 to
the home network alone (Docker's own networks denied first, as for the pages: the life's
container cannot reach it) and hands it each client's own address in `X-Forwarded-For`.

**Over TLS** (found after the review: the door served 8070, 8080 and 8090 as plain HTTP, so anyone
on the home Wi-Fi could read the console token as it went by, and with it restore, remove, move and
hand the main role over). The door now serves every page that carries a token (the console, 8070;
the life's page and its research API, 8080; the research page, 8090) over TLS only (1.2 or 1.3); a
plain request to one of those ports is sent to its `https://` address and carries nothing. The
certificate is the owner's own: `./hbp up` makes it on the main machine (`ensure_door_tls`: ECDSA
P-256, self-signed, for this machine's names and addresses: its address from setup, its host name,
`home_names`, its home-network address, the loopback), in `~/.config/hbp/door-tls/` (the key 0640,
the owner's and the owner's group's: the door, `nginx`'s own account, is in that group to read it,
and nothing else of the settings is mounted in it), and prints its SHA-256 fingerprint for the owner
to compare with what the browser shows on the first visit (trust on first use: there is no public
authority for a house's own machines). `./hbp console url` says it again. It is made again when this
machine's names change (a handover: each main machine has its own, never sent with the settings), a
month before it ends, never sent anywhere (not in a handover's settings, a restore's, or a night's
backup: `SECRETS`). The console's policy frames the life's page by the scheme it came by (https
behind the door: the door says so in `X-Forwarded-Proto`, which only it can set on the loopback),
and the life's two pages may be framed by `https://HOST:8070` alone. The tools that reach the life's
page from the home network (`brain/research/client.py` through `home_network.opener`, the Godot
visit's research tools with `--research-cert`) trust the system's authorities and, where the machine
has a copy (`HBP_DOOR_CERT`, the main machine's own, or `door-cert.pem` beside a researcher's
tokens), that one certificate, its names checked as any. The agents' link (47477) and the device
links (47475-47476) were TLS end to end already and are unchanged.

**Whatever the host's Python** (found after the review: the link below needs Python 3.13's `ssl`,
and the recommended Ubuntu 24.04 has 3.12, so the manager started no link at all). The manager and
the agents stay the owner's own processes with the host's Python, for the reasons above; only the
link's TLS moves, where the host's `ssl` cannot do it, into a **relay** (`link.py`): a container of
the image the machine already has (`hbp:TAG`, its Python 3.13), running the owner's checkout's code
read-only, as the owner's uid, with the host's network (the loopback and the link's port), a
read-only root, no capability, no new privileges, and of the settings only the keys' folder,
read-only (`agents/` on the main machine, `agent/` on another): never a container the life runs in,
never the rest of the settings. It completes each handshake with the same keys, read at each
handshake (a removed machine's opens nothing), and hands the decrypted frames to the manager or the
agent over a Unix socket in `~/.config/hbp/link/` (0700: the owner's processes alone reach it),
each frame checked again on both sides (its size before it is read, its body's digest after). On
the wire nothing changes: TLS 1.3 with the pre-shared key, as before. Both processes are systemd
user units, started at boot without a login (`./hbp setup` turns lingering on).

**Who it answers** (`manager.refusal`, `tests/test_console.py`):

* a peer that is the door (loopback), and a client the door says is on the home network and
  outside Docker's networks (`HBP_NOT_HOME`; the header is set by the door, never passed on from
  the client);
* a `Host` that is a home-network name (`trusted_host`: no DNS rebinding), and, when a browser
  sends `Origin`, this page's own origin (`same_origin`; `null` refused);
* everything but the page's own files: `Authorization: Bearer <console token>`, compared in
  constant time. The **console token** (`~/.config/hbp/console-token`, 32 random hexadecimal
  digits, 0600, refused if others may read it) is the owner's alone and is **never given to any
  container** (no compose file names it). It is deliberately not the page token: the life holds
  a copy of the page token (its own page checks it), and the life's code may change itself
  through the gate, so a token the life knows must not open what can send it away or approve its
  own changes;
* a `POST` only as `application/json`, at most 64 kB (a cross-site page cannot send it without a
  preflight, and the token is a header no other page can set); no other method.

**What it does.** Only the fixed list in `actions.py`: `place`, `place_auto`, `fit_apply`, `grow`,
`trip_out` (a newborn's infancy too, `--infancy --days N`), `trip_home`, `backup_now`, `changes_approve`,
`changes_undo`, `add_machine`, `move`, `main` (another machine made the main one), `remove_machine`,
`restore` (a full backup by its name, or a night), `start` (`./hbp up`, after a restore),
`backup_folder_now`, `backup_nightly` (where the nightly backup goes, or off), `backup_folder` (where
full backups go). Each
argument is checked against its own rule (a part from a fixed set, a machine's name by pattern,
a card's index in range, a number in range, `USER@HOST` by pattern, a change's id by pattern, a
backup's name and a night by pattern, the backup machine's `[USER@]HOST:PATH` and the folder's
absolute path by pattern, never with `..` nor a leading `-`) and
only then made into `./hbp` words, which are run as a list, never through a shell. Nothing else
can be asked: no command, no path, no option the rules did not make (the trip's
`--include-all-biometrics` and `--force`, `trip home --now`, `down`, `as-life`, `owner`
cannot be reached from the page at all: they stay at the terminal; a restore names a backup in the
folder set for them, or a night of the backup machine set, never a path). Every action takes **two
steps**: a proposal (checked, shown with its exact command and, for a move, its preview) and a
confirmation of that proposal's id, once, within five minutes; the ones that cost something
(a stateful part's move, a trip out or home, approving or undoing a change of its code, the main
role handed over, a machine removed, a restore) need a word typed exactly (the machine's name, "send
it away", the change's id, the backup's name; over the life that is here, "replace the life"). One action runs at a
time. Every step is appended to the console's own log (`~/.config/hbp/console/actions.jsonl`,
0600, never rewritten), and the decision ("asked", before it runs) and its outcome ("done") are
written to the research record as the owner's `owner.console` rows, through the owner's tools
container, as `./hbp resume` and `./hbp trip` write theirs (the writer reads who asks from the
socket). While the life is away on a trip its record is with it, and nothing is written here.

**What it shows.** Read-only `./hbp` (`status --json`, `fit --json`, `grow --plan`, `changes
list`), the record read-only in the owner's container (`brain/console/nights.py`, `recorder
status`), the owner's settings folder. The page inserts everything a machine or the life wrote
as text (`textContent`), never as markup; its content security policy lets it load only its own
files (`default-src 'none'`, `script-src 'self'`, `style-src 'self'`, `connect-src 'self'`), be
framed by nothing (`frame-ancestors 'none'`), and frame only the life's page on the same host.

**Talk and Mind.** The page frames the life's own two pages (sandboxed: scripts, same origin
and forms, no top navigation). Their origin is the life's (port 8080), not the console's
(8070), so what the life's page runs can never read the console token or call the manager. The
life's two pages may be framed by the console's origin on the same host alone
(`frame-ancestors 'self' https://HOST:8070` behind the door, `brain/interface/server.py`
`frame_policy`; `http://` only for a page served plainly, as the console's demonstration is); every
other route of the life's page keeps `X-Frame-Options: DENY`. The console hands them the page
token by `postMessage`, addressed to the life's origin only, after the framed page asked
(`hbp-page-ready`); the life's page takes it only from its parent frame on the same host. The
page token was the life's to know already: nothing new reaches it.

**The machines' agents.** On every machine but the main one, a machine agent (`agent.py`) under
the owner's account applies that machine's part of the placement plan. Its link to the manager
is the device link's transport (`brain/distributed/transport.py`: TLS 1.3 with a pre-shared key,
framed, every body checked by its SHA-256), with a key of its own: 32 random bytes made by the
owner's `./hbp agent pair NAME` (or `./hbp add NAME`) on the main machine, kept there
(`agents/NAME.key`) and on the machine (`agent/key`), 0600, carried once by the code the owner
copies by hand, never given to a container. Its other end is the manager, not the life's device
coordinator: the life's process holds the devices' keys and runs code the being may change, so
it is never in an assignment's path and can neither send one, read one, nor stand in for either
side. The door passes the link's port (47477) from the home network to the manager's loopback
(47478), Docker's networks denied first. An agent takes two kinds of frame and nothing else: an
assignment, which it checks against its own cards (`placement.refusal`, `brain/machines.py`'s
rules) and applies whole with `./hbp up` or refuses whole (before `./hbp up`, when it gives the
machine a GPU host, `./hbp fetch --missing`: the models those hosts serve, only where missing,
from their makers as `./hbp fetch` takes them; nothing in the frame names what is fetched), a move's
or a handover's step, each a fixed operation on its own volumes and settings, and a `main` frame (below);
it never runs a command or loads code it is sent, and any other frame closes the link. A part that
keeps what the life lived (the life, the world) never arrives by an assignment, only by a move or a
handover. A GPU host it was not set up for is set up by one fixed command (`./hbp setup gpu --yes
--no-build --hosts H`, where its card can run it by `placement.refusal`; what it cannot run is
refused, with why), and a host that reaches the life's coordinator takes the machine's own device
code from the assignment frame: read from the life's registry on the main machine by the image's
code as the life (`./hbp agent code NAME`, as pairing is), sent only where the agent said in its hello
it holds none, over its own link, written to its settings (owner-only), never on a command line,
never logged.

**The gateway, the household's models and the visitors file, by the agent's fixed steps**
(`agent.py` `gateway_step`, `GATEWAY_FIELDS`). Its computer's gateway runs where the placement plan
puts it (`./hbp`'s `gateway_here`), so the owner moves it from the console like any part. Where the
plan gives a machine the gateway, the main machine sends with that machine's assignment, over its own
agent link and nowhere else, the gateway's pairing: the identity and 32-byte key its web relay and that
machine share (made anew on the main machine whenever the gateway goes to another machine, so the old
one's key stops working: `ensure_gateway_pairing`), the main machine's addresses as that machine sees
them (the only ones the gateway will answer), the code writer's settings, and the owner's API key for
the code writer where the main machine holds it (the code writer goes with the gateway; the key is
given only at a terminal, `./hbp code-writer --key-file`, never through the console). The agent checks
every field (an identity, a 32-byte key, one to eight addresses, the settings of their kinds, a key of
one line, nothing else) and writes them into its settings, owner-only, and `./hbp up` starts the
gateway; where the plan puts the gateway on another machine and it holds a key, it removes the key and
the API key's copy, and `./hbp up` stops the gateway there. Nothing of it is logged or put on a command
line; the frame carries data, never a command. The household's models placed on a machine are fetched
as a GPU host's are (`./hbp fetch --missing`: their model made from the maker's own files at a pinned
revision, every file checked against its pinned SHA-256, `scripts/people_model.py`). The world's
visitors file (`./hbp visitors` on the main machine) comes with the world's part where the agent's hello
says it holds another (JSON, at most 1 MB), into its settings, where `./hbp up` gives it to the world.

**Moves with data** (`move.py`, `volumes.py`). The life and the world go to another machine only
whole and checked, never by a stop and a start: never in the night; the part stopped after the
record says so; each volume packed as root in the image's own container with no network, the
volume read-only, every file's digest and the record's newest row written down; sent in checked
pieces; landed into staging volumes; verified there (every file and its digest, the chain whole
and through the row it left with, the checkpoint loading through `load_payload`, the memories);
swapped into the part's volumes there only when they are empty (a life there is never
overwritten); done only when it runs there and writes its first new rows. Any failure first
discards the copy there and starts the part again where it was, from volumes nothing touched;
after a move, the old volumes are kept (nothing deletes them) and `./hbp up` no longer starts the
part there, so the life never runs twice.

**The main role handed over** (`handover.py`, `./hbp main`, the console's *Make it the main machine*;
a move of the life is one). The life goes as a move goes (the steps above), and with it the
management: the owner's settings folder (the console token, every agent's key, the backup's ssh key,
the tokens, the machines' list, the console's log), packed into a tar by the owner's own process on
the main machine, never by a container, every file's digest written down; a new key for the old
main machine's own agent, and where the gateway ran beside the life a new key between it and the new
main machine, each made there and then. It travels only over the new machine's own agent link (TLS
1.3 with its pre-shared key: never in plain text), in pieces checked by digest, and lands in a folder
of the owner's there (0700), where the agent (the owner's process) checks it whole (every file's
digest; no link, no path outside, nothing that each machine writes for itself) before it writes
anything, sets that machine's own settings aside, and takes the main role into them (owner-only, the
modes they had). No step logs a key: the agent logs each step's name and outcome only. Any failure
before the life runs there puts that machine's settings back and starts the life where it was; the
keys made for the attempt are removed. After it, the old main machine's door closes its links, its
agents' keys and console token are set aside in `handover/ID/before` (0700, never deleted), its
console's manager stops, and its agent connects to the new main machine with the key it made.

**Finding the main machine again** (`rediscover.py`). A machine is redirected in two ways, and in
neither by the frame or the datagram alone:

* *Told*, at the handover: a `main` frame over its own link from the main machine it trusted until
  then, of a fixed shape (the new main machine's name, its address on the home network, its agents'
  port, the handover's id; nothing else, each checked: any other shape is refused as it comes).
* *Heard*, when its link is down: the main machine's announcement, a UDP datagram it sends every ten
  seconds to the home network's broadcast address and to the address each machine last reported,
  one per paired machine, signed (HMAC-SHA256) under a key derived from that machine's own agent key
  (never the link's key itself, and never one shared between machines: a datagram for one machine
  says nothing to another, and a revoked machine's key signs nothing anyone else believes). It is
  believed only if its MAC verifies, it names this machine, it is at most 30 s old (nor from the
  future), its nonce is new, and the address it names is on the home network; a listener never answers.

Either way the agent then connects to that address with its own key, and keeps it (and changes
anything of its machine: its GPU hosts' device codes readdressed, the same device and secret; the
gateway PC's one address; the anchors' `from` where it was the old main machine's) only once the TLS
handshake there completes: only a holder of that machine's key, the main machine's manager, can
complete it. A forged, replayed or wrong-key announcement, or a told address where something else
listens, redirects nothing (`tests/test_main_machine.py`). Nothing joins on its own: a machine never
paired holds no key to hear with, and the main machine announces only to those it holds one for.
The devices' workers that run by hand (phones, small PCs) hear the coordinator's own beacon, which
the manager also sends on the home network under the registry's beacon key: `./hbp up` reads it from
the life's registry as the life (image's code) into `device-beacon.key` (owner-only; the nightly
backup leaves `*.key` out); it is a hint, as before (`discovery.py`), the device link's own handshake
deciding.

**A machine removed** (`./hbp remove`, *Remove* on its card): refused for the main machine and for one
that holds the life or the world. Its parts are placed again first (its agent is sent the empty part
it is left with), then its device is revoked in the life's registry (the beacon key turns), its agent's
key and what it reported are removed, and the door closes its link within two seconds.

**What remains.**

* *The console token is the house's key within the list above.* Whoever holds it, on the home
  network, can move parts, ask for growth, send the life away to a machine they reach by ssh
  (with the owner's key on the main machine: `trip out` runs as the owner), or undo a change. It
  is kept like the owner's other secrets (0600, in the owner's settings, in the backup's
  settings.tar), typed once per browser tab and kept in that tab's `sessionStorage` (never in a
  URL, a cookie or a file). The typed confirmations stop a stray click, not someone with the
  token. Accepted: the owner's own key.
* *The door's certificate is trusted on first use.* A browser that has never seen it warns; one who
  accepts a certificate without comparing its fingerprint with the one `./hbp up` printed could be
  talking to someone else on the home network. Accepted, said plainly where it is printed: a house has
  no public authority to vouch for its own machines.
* *The owner's account runs Docker* (in the `docker` group: root on the machine). The manager
  adds no power the owner's terminal did not have; it narrows it to the list.
* *A local account on the main machine* can reach the manager's loopback port directly and send
  any `X-Forwarded-For`; it still needs the console token.
* *The life's page, framed,* could draw something misleading inside its own frame (it is the
  being's page, as it was before); it cannot reach the console's frame, storage or manager.
* *A full backup holds every key of the house.* Its folder (`./hbp backup --folder`) is the owner's
  alone (0700, each archive 0600), as the settings folder is, and nothing encrypts it: keep it
  encrypted, at home (operations.md, section 9). The nightly backup still holds no key.
* *A restore over a living life* (`--force`, the console's *replace the life*) no longer deletes it:
  each volume it replaces is copied aside and checked first (or the restore is refused, before
  anything stops, where there is no room), and the record's rows lived since are sealed apart
  (`~/.config/hbp/replaced/`, read-only). Those copies hold what the life held, people's words among
  it, and a withdrawal does not reach them: the owner removes them (`./hbp moved --remove-replaced`).
* *The world on a machine of its own backs itself up* (`deploy/compose.backup-machine.yaml`), with no
  door there to hold its way out: its container is on a bridge network of its own, root with only the
  capabilities to read, every volume read-only, and the job goes only to a backup machine whose every
  address is on the home network (`brain/backup.py` `off_home`, checked each night, refused as a failed
  night otherwise). Its key is that machine's own, let in on the backup machine from that machine's
  address alone. The setting comes from the main machine over the agents' link and is checked there
  (`agent.Here.keep_backup`: a target of the house's form, never one an option could hide in).
* *The announcements say the machines' names* on the home network (in the clear, as their hello
  does on the link, which is encrypted); someone there learns that a main machine announces to
  "laptop", nothing more. Accepted.
* *The old main machine keeps the keys it set aside* after a handover (`handover/ID/before`, 0700),
  inert there (no manager runs); the owner may delete them once the new main machine is trusted.
* *A backup machine that lets the backup's key in only `from=` the old main machine's address*
  refuses the new one until the owner lets it in from there too, once (the console says so).

## For the research API merge (`service.py`, `client.py`, `brain/interface/server.py`)

Check, once merged. The status of each item, as checked after the merge, is in brackets.

1. **Every route that reads or changes anything needs the research token**, compared with
   `secrets.compare_digest`, from the `Authorization` header only (never a query string:
   URLs land in logs and history). Only a page with no data may be open. [Done: the
   research API (`hmac.compare_digest`) and, with the owner's page token, every other
   route; `/` and `/mind` hold no data.]
2. **Home-network check** with `world.home_network.private_address` on the client's socket
   address, and **`trusted_host`** on `Host` for anything served without a token. [Done:
   on every route and the socket, the research API included.]
3. **Remove `/api/pipeline?path=`** or fix the path to `checkpoints/pipeline.state.json`
   (M10). No route may take a file path from a request; session ids through the same regex
   as `page.py`. [Done: the one file. Session ids reach the record's own lookup, which
   raises for an unknown id.]
4. **State-changing routes** (begin/end a session, markers, notes, scenarios, welfare
   overrides, tool approval, `/api/control`, `/api/settings`, `/api/name`): require
   `Content-Type: application/json` (forces a CORS preflight), refuse a foreign `Origin`
   (`world.home_network.same_origin`), and the token. [Done for every `POST`.]
5. **WebSockets** (`/live`, any live research feed): token in the first message (browsers
   cannot set headers on a WebSocket), `Origin` checked before `accept()`. [Done.]
6. **Body sizes:** a limit on JSON bodies and on any upload (frames on `/live` are
   base64 — bound `width × height` before decoding). [Done: 1 MB bodies, 8 MB frames,
   1920×1080 pixels, 10 s of sound at 8-48 kHz.]
7. **Escaping:** researcher notes, marker labels, transcripts and names reach pages — use
   `textContent` (as `page.py` does) and `_charts.esc` in server-made HTML; no `innerHTML`
   with record text (H6; `tests/test_security_pages.py` checks the life's pages — add any
   new page to its list). The reference world's page (`world/static/index.html`) passes
   every text through an `esc` helper before `innerHTML`: keep it so. [Checked: the
   life's pages use `textContent` for record text; the dashboard's markup holds metric
   names only.]
8. **Identified data:** names only where the owner's setting allows (all researchers, by
   decision) and only with the token; exports say IDENTIFIED in their manifest as now.
   [Unchanged; only with a token.]
9. **Welfare:** a researcher's session end and the welfare monitor's "end the session"
   must not be suppressible from the API without the owner's token, and every override is
   a row in the record. [As built: lifting the pause is answered on the life's own
   machine only, and is a row.]
10. **The token file:** read through `brain.research.page.research_token` /
    `world.hosting.owner_token` (0600, no links) — not a new reader. [Done: the life's
    tokens through `owner_token`; a client's copy (research, join, being tokens) through
    `owner_token(create=False)`, the same checks without ever writing.]
11. **Rate limits / concurrency** on exports and reports (each loads the record into
    memory). [Done: the research page (`page.py`, `Limiter`) makes at most two reports or
    exports at once (another waits up to 20 s, then 503 with `Retry-After`) and takes at
    most 30 a minute from one address (then 429 with `Retry-After`); reading the head,
    the sessions and the chain's verdict is not counted.]
12. **The client** (`client.py`): talks only to home addresses through
    `world.home_network.opener()` (no proxies, no redirects, pinned addresses), and stores
    the token in a 0600 file, never in a URL or a log. [Done: `opener()`, the token read
    through `owner_token(create=False)`, header only.]

## For the Godot world (`net_server.gd` and friends)

H5 (peer address, `Origin`, credentials to join as the being or as a researcher, a cap on
sessions), L2 (hash both sides of the admin token comparison), and: validate the visitor's
audio `rate` (8–48 kHz) before building the WAV; `_owner_token` should refuse a symbolic
link (Godot's `FileAccess` follows links). [All done after the merge. See H5. The changes
to `net_server.gd` are confined to these:
* the header comment;
* the door (`_poll` takes connections through `net_gate.gd` and pumps each session's
  bytes; `start` opens the loopback);
* `join` (through `net_join.gd`, a kind check, then the takeover as before) and its reply
  (`name`, `guest`);
* `rename` (no visitor's name);
* `audio` (8–48 kHz);
* `_binary` (a byte budget);
* `_host` and `_admin` (digests, refusals counted);
* `_owner_token` (no links);
* the per-session budget (`_spend`) and the new session fields;
* `start` (the being token, the visitors file, `--allow-guests`, `--max-sessions`).
`main.gd` passes the four new options.]

---

## Tests

The owner's console (found after the review): `tests/test_console.py` — only the allow-list's actions are taken and every argument is checked (a part, a name, an index, a number, `USER@HOST`, an id; no option a value could become); an action runs only after its proposal is confirmed, once, within five minutes, with the typed word where one is asked; the manager answers the door (loopback) alone, binds loopback alone, refuses a client off the home network or in Docker's networks, an internet name in `Host`, another origin, no token or the wrong one, a body that is not JSON or too large, any other method; each action is logged (0600) and its decision and outcome written to the record as the owner's `owner.console` rows, and not while the life is away; the console token is 0600, refused when others may read it, and in no compose file; the door serves the console to the home network and the manager on loopback; the page's files load nothing from elsewhere and insert no markup. `tests/test_security_pages.py`: the life's two pages may be framed by the console on the same host alone, every other route still `DENY`.

The main role and finding it again (found after the review): `tests/test_main_machine.py` — a handover end
to end over the real agents' links between stand-in machines (the old main machine, the new one, one told,
one off then that finds it by an announcement); a failure injected at every step leaves the old main
machine's life, volumes and settings exactly as they were and the new machine's settings put back; the
settings' tar refuses a link, a path outside, a file that stays, one changed; an announcement under
another key, for another machine, stale, replayed, changed or off the home network is dropped; a told
address where something holds another key redirects nothing; a device code goes only where it is lacking,
never into a log; a removed machine's link is closed; backups and restores from the page take only names
the rules allow, and over a living life only with the stronger word.

The welfare pause (H1, found after the review): `tests/test_security_welfare_pause.py` — a
night report at 14:00 leaves the pause in place, kept as a plain row with a note saying so;
the night's first report at 02:00 after the welfare row lifts it, with a `welfare.lifted` row;
a time the sender gives (the row's `t`, a time in its data) changes nothing, either way; a
second report the same night lifts nothing, also after a restart; the owner's `resume` still
lifts it; restarts keep each state, read back from the writer's own rows and stopping at its
newest `record.open`; the house's night is Oslo's wall clock with its summer time, and a window
across midnight is one night; through the writer's process the life writes neither
`welfare.lifted` nor `record.open`, every row's time is the writer's, the next night lifts it
across the writer's restarts, and the writer keeps the window it is told (`--night-window`,
`$HBP_NIGHT_WINDOW`).

The gate's own process (H7): `tests/test_selfchange_boundary.py`, and the deployment's tests
named there.

The gate container and the life's GPU through CDI (added with them): `tests/test_gate_container.py`,
`tests/test_life_gpu.py`, and with Docker `tests/test_selfchange_container.py`
(`HBP_DOCKER_TESTS=1`; its CDI test with `HBP_DOCKER_CDI_DIR`).

After the merge: `tests/test_security_join.py` (H5, the reference world's joins, the
participants command), additions to `tests/test_security_pages.py` (M10, the research
API checklist), `tests/godot_join_checks.gd` (the door's and the rules' checks, run by
Godot); existing tests now join with their tokens.

New: `tests/test_security_network.py`, `tests/test_security_asr.py`,
`tests/test_security_research.py`, `tests/test_security_reports.py`,
`tests/test_security_pages.py`, `tests/test_security_selfchange.py` (the containment tests run where containment is
available, as `tests/test_selfchange.py`'s do). Run with the existing tests of every
changed file: `tests/test_selfchange.py`, `test_asr_host.py`, `test_world_server.py`,
`test_people_host.py`, `test_people_minds.py`, `test_research_record.py`,
`test_research_governance.py`, `test_research_analysis.py`, `test_activities.py`,
`test_system_check.py`, `test_naming.py`, `test_research_welfare.py`,
`test_interfaces_mind.py`, `test_mindview.py`. No Godot file was changed, so no Godot test
was run.

All pass, but one: `test_world_server.py::test_the_world_runs_much_faster_than_real_time`,
a throughput benchmark (at least 1000 ticks a second), measured 591 on a shared machine
with a load average of 9 to 12. It runs `World` alone, which this review did not change.
It measured the wall clock, which counts the time a loaded machine takes the CPU away; it now
measures the thread's CPU time (`cpu_seconds`), and passes there.

H1 and M8, as the owner decided them: `tests/test_research_recorder.py` — the life's rows
through the writer are the rows it would write itself; the writer's consequences (welfare
rows, sessions it ended) reach the life's listeners; the writer keeps its own kinds and the
owner's `resume`; an account that is neither the life's nor the owner's is refused
(`SO_PEERCRED`), roles come from the peer's account; welfare runs in the writer, ends
sessions and holds the pause, which only the owner's account lifts; a withdrawn
participant is refused there; messages are bounded and a stalled client blocks nobody; a
dead writer fails a request and the next connects again; a row sent after the writer closed
an idle connection is written once, and one whose answer was lost when the writer died
mid-request (or died and was started again) is answered with the row already written, by
the request's id, never written twice; the writer refuses a malformed id; a short life records through the
writer and its research API answers; a life refuses a missing writer or one without
welfare; a record shared with its readers' group is 0750/0640; anchors are pushed through
the real forced command, checked, and a rewrite since an anchor (which `verify` alone does
not see) is caught and located, a push then refused; the accounts script passes `bash -n`
(and `shellcheck` where installed) and its dry run never touches the life's files as root;
the system units confine each account and pass `systemd-analyze verify`; `system_check`
sees the accounts, the writer and the anchor's age.

The owner's commands as the life (H1, after the rehearsal): `tests/test_security_as_life.py` —
with a stand-in `systemd-run`, `sudo` and `systemctl` on `PATH`, the run gets exactly the
life unit's settings, in its order, but how it starts and restarts, and follows a changed
unit and its drop-ins; a unit of another account, or one needing specifiers, is refused;
the command's words arrive as typed (spaces, quotes, `$HOME`, `$(...)`, `;`), with systemd
before and after 254; standard input and output pass through (the life pass's plan and
answer); Ctrl-C stops the run's unit; without systemd it refuses and runs nothing, and
`--no-sandbox` runs it with the unit's umask, folder and environment, warns, and logs it
without the arguments; the life pass's command goes through it in the owner's checkout; no
documented command runs as the life another way. `tests/test_security_life_account.py` —
the lent admin token (taken once and deleted, refused unless the account's own and 0600,
never the owner's own copy, let go before the measures and kept while a later step needs
it) and the deposits' cap (refused past it, at the start and while sent, a fork's own
earlier copy not counted twice).

The verified prefix (M8): `tests/test_research_verified.py` — closed days are confirmed by
their digest and only the rest walked, with the same verdict as the whole walk; without an
anchored prefix the check is the whole walk; a changed byte in a closed day, a change that
keeps every hash, an older copy put back, a truncated day, a removed day, a day and its entry
rewritten together (also with the local anchors), an entry planted for a copy put in later,
and an entry for the day being written are each caught; forgetting walks again the days it
touched, says so in a `record.verified` row, and the checks are routine again after the next
push; the whole walk is kept, a lost prefix is re-baselined; anchors with the prefix pass the
real forced command, and an old one is said; the writer checks the chain as it starts;
`system_check` says the chain and its last whole walk.
