# The owner's operations manual

What the owner does once the life runs: the daily and weekly checks, what to do when
something fails, enrolling and withdrawing people, updating the code, backups, and the
day it moves into a robot. Setting it all up the first time is [setup.md](setup.md).
Researchers have their own [handbook](research/handbook.md). Written on 24 December 2026.

## 0. In containers: your commands

The life runs as containers ([setup.md](setup.md)), and everything below is done with
`./hbp` from your checkout on each machine. Inside the containers the paths are the ones
the accounts' setup used: the record at `/srv/hbp/research`, the life's clone at
`/srv/hbp/life/human-brain-project`, the writer's socket at `/run/hbp-record/record.sock`,
the gateway's at `/run/hbp-web/web.sock`, the anchor key at `/srv/hbp/record/.ssh/hbp-anchor`.
So every command in sections 1–11, written for the accounts, works in the containers with
its prefix changed:

| Written below (accounts) | In containers |
|---|---|
| `$IN_LIFE COMMAND`, `$AS_LIFE -m ...` (as the life, in its sandbox) | `./hbp as-life COMMAND` (in the life's container, or a fresh one of its own when it is stopped); `./hbp as-life --cwd /opt/hbp/code python -m ...` runs the image's code, which the life cannot change |
| `.venv/bin/python -m ...` or `python -m ...` as you (the record read-only, the writer's socket, your tokens) | `./hbp owner python -m ...` (as your own uid in the record's readers' group; your current folder is `/work`, your `~/.config/hbp` is `/srv/hbp/owner/.config/hbp`); `./hbp owner --live ...` in the life's network (its page on `http://127.0.0.1:8080`, its world as `ws://world:8800`; of `~/.config/hbp` only the page token and the world's tokens) |
| `sudo -u hbp-record /srv/hbp/code/.venv/bin/python -m ...` | `./hbp record python -m ...` (`./hbp record --net ...` with the record's network: the anchors' machine is `hbp-anchor@anchors`) |
| `sudo systemctl stop/start/restart hbp-life` (and the other units) | `./hbp compose stop life`, `./hbp up` (starts what is stopped), `./hbp compose restart writer` |
| `journalctl -u hbp-life -f` (`hbp-battery`, `hbp-anchor`, ...) | `./hbp logs life -f` (the battery's lines are in the life's log; the anchor's and the walk's in `record-jobs`'s) |
| `sudoedit /etc/hbp/life.env`, `record.env` | `./hbp setup spark --life-args "..."`, `--anchors HOST`; then `./hbp up` |
| `/etc/hbp/welfare.toml` | `~/.config/hbp/welfare.toml`, then `./hbp compose restart writer` |
| `sudo deploy/accounts.sh --owner $USER` | `./hbp up` (it provisions every time: owners, modes, tokens) |

The everyday ones:

```bash
./hbp status                                  # every container, its health
./hbp check                                   # the boundaries from the host, then system_check.py inside
./hbp logs life | grep -E "\[night\]|Night [0-9]"   # last night
./hbp logs life | grep "\[battery\]" | tail -n 3     # the daily battery
./hbp logs record-jobs | tail -n 5             # the daily anchor and the weekly walk
./hbp owner python -m brain.research.recorder status
./hbp resume --reason "visited at 16:10; calm for an hour; the cause was the cold room, now warm"
./hbp owner python -m brain.research.welfare --root /srv/hbp/research alerts -n 20
./hbp changes                                 # its changes to its code; ./hbp changes show|approve|undo ID
./hbp as-life git -C /srv/hbp/life/human-brain-project --no-pager log --oneline -10
./hbp participants add Anna --role researcher --consent-version 2 --date 2027-01-05 --recorded words,voice,face,movement
./hbp participants handover R01 ~/hbp-handover   # their join token and the research token, owner-only
./hbp visitors                                # the visitors file, out to ~/.config/hbp/visitors.json
./hbp visit worldpc                           # on your PC: the visit client, with your own join token
./hbp enrol --name Anna --role researcher --voice anna.wav
./hbp participants withdraw R01 --dry-run     # the life stopped first: ./hbp compose stop life
./hbp update                                  # your new commit: the images, and a merge into the life's clone
./hbp backup /mnt/backup                       # a stopped life's volumes and your settings
./hbp backup --schedule nightly --to me@nas.lan:/volume1/hbp   # every night, to another machine (data.md)
./hbp restore --from me@nas.lan:/volume1/hbp --night 2027-01-14   # a night of it back
./hbp trip out --host me@rented --hours 72     # by day: the whole life to a rented machine for a while
./hbp trip status                              # where it is; ./hbp trip home brings it back (trips.md)
```

**Visiting it.** `./hbp up` on the Spark registers you, once, as the owner under your visitor
name (role `owner`, `O01`) and writes your own join token to `~/.config/hbp/owner.token`
(0600), with the visitors file for the world PC (on one machine it goes there by itself).
Copy the token to the PC you visit from, once (`mkdir -p ~/.config/hbp && scp
spark:.config/hbp/owner.token ~/.config/hbp/`), then `./hbp visit worldpc` there (the
repository cloned; no setup and no Docker): the Godot visit client, fetched the first time,
with your microphone and this PC's voices (`--no-mic`, `--vr`, `--name`; after `--`, the
client's own options). On one machine or on the world PC, `./hbp visit`. It joins with your
join token, never the world's admin token. Lost it, or deleted it? `./hbp up` on the Spark
issues a new one (the old one stops once the world has the new visitors file). A researcher
visits with the files you handed over: `./hbp visit worldpc --name Anna --token DIR/R01.token
--research https://spark:8080` ([research/visiting.md](research/visiting.md)).

A withdrawal (section 6) runs its record pass in the writer, as before, and its life pass
in a fresh life container, as the life, started by `./hbp` through a socket it holds for
that one run (`deploy/container/bridge.py`): the owner's container itself cannot start
containers. A live protocol with `measure` steps (section 7) runs as the life with
`./hbp as-life`, the admin token lent to it as a file of its own as below.

## Without containers

Commands are for the Spark set up with its own accounts ([setup-without-containers.md](setup-without-containers.md), step 5):
the life runs as `hbp-life`, the record is written by `hbp-record`, and you are in the
group `hbp-research`, which reads the record. Run them from your services' checkout,
`/srv/hbp/code`, unless a step says otherwise. Three shorthands are used throughout:

```bash
cd /srv/hbp/code
L=/srv/hbp/life/human-brain-project          # the life's own clone: its checkpoints, workspace, corpora
IN_LIFE=/srv/hbp/code/deploy/as_life.py      # a command as hbp-life, in its service's sandbox, in its clone
AS_LIFE="$IN_LIFE --cwd /srv/hbp/code /srv/hbp/code/.venv/bin/python"   # your checkout's Python, the same way
GATE="/srv/hbp/code/.venv/bin/python -I /srv/hbp/code/brain/guard/gatekeeper.py"   # ask the self-change gate
```

`$GATE list | show ID | approve ID | undo ID` asks the self-change gate's own process
(`hbp-selfchange.service`) as you, its owner: the one account that writes the life's clone of
the code ([self-change.md](self-change.md#the-gates-own-process)). The life reads its clone and
cannot write it; git in it, when you need it, runs as that account (`sudo -u hbp-selfchange git
-C $L ...`), whose `.git` it is.

**Every command you run as the life's account goes through `$IN_LIFE`**, never `sudo -u
hbp-life`. What you run as the life loads what the life wrote: its own code in its clone,
its git hooks, its pickles. `$IN_LIFE COMMAND` runs COMMAND as `hbp-life` the way its
service runs, in a transient systemd unit with `hbp-life.service`'s own sandbox (home
addresses only, no home folders, nothing writable but `/srv/hbp/life`, `umask 077`), in its
clone, with its environment (`HOME`, `HBP_RECORD_SOCKET`, `/etc/hbp/life.env`). Its input
and output are your terminal's, and it ends with the command's exit code. It reads the
sandbox from the unit each time (`systemctl cat`), so the two cannot drift
([security-review.md](security-review.md), H1). `$AS_LIFE -m ...` runs your checkout's
code that way, which the life cannot change. sudo asks for your password, as before.
You cannot `cd` into the life's folders yourself (they are its own), so give its files by
absolute path.

Where systemd does not run the machine, both refuse and run nothing. `$IN_LIFE --no-sandbox
COMMAND` then runs it through `sudo -u hbp-life` as before, without the sandbox: the
internet is open to it. It says so, and logs it in `~/.local/state/hbp/as-life.log` (and
syslog). Use it only while you watch.

| | Two accounts (step 5) | Single user (step 4 only) |
|---|---|---|
| the record | `/srv/hbp/research` | `~/human-brain-project/research` |
| the life's files | `/srv/hbp/life/human-brain-project/` | `~/human-brain-project/` |
| units | `sudo systemctl ...`, `journalctl -u hbp-life` | `systemctl --user ...`, `journalctl --user -u hbp-life` |
| lift the welfare pause | `python -m brain.research.recorder resume --reason TEXT` | `python -m brain.research resume --life http://127.0.0.1:8080 --reason TEXT` |
| forgetting someone | `participants withdraw R01` as you, with the life stopped and the writer running: two passes (section 6) | `python -m brain.research.participants withdraw R01` with the life stopped |

## 1. What runs, and when

| When (the house's time, Oslo's) | What | Container | Unit (without containers) |
|---|---|---|---|
| always | the record's writer | `writer` | `hbp-record.service` |
| always | the life (`run_life.py`) | `life` | `hbp-life.service` |
| always | the device coordinator: the life's own process (its teacher, aux brains, the devices of its body) | `life` | (`hbp-life`; `hbp-coordinator.service` only while no brain runs) |
| always | the research page, port 8090 | `page` (behind `door`) | `hbp-research-page.service` |
| always | its computer's gateway and the house's SearXNG, on the gateway PC (the 32 GB GPU PC); on the Spark, the web relay that asks it ([computer.md](computer.md), "Where it runs") | `gateway`, `searxng` (`web-net`); `web-relay` | `hbp-web-gateway.service`, `hbp-searxng.service` |
| 01:00-05:00 | its night, inside the life (diary, relive, consolidate, practice, connect, tune, improve) | `life` | (`hbp-life`) |
| 05:30 | the daily battery on a fork of the newest checkpoint, on the CPU | `life` (beside it, in its container) | `hbp-battery.timer` |
| 05:20 | the nightly backup, once the night has ended: everything to another machine of the house, checked; the last 30 nights kept there ([data.md](data.md), "The nightly backup") | `backup` (when set: `./hbp backup --schedule nightly --to USER@HOST:PATH`) | by hand (section 9) |
| 06:10 (up to 10 min later) | the daily anchor: the record's newest hash and its verified prefix's to another machine, after a routine check of the chain | `record-jobs` | `hbp-anchor.timer` |
| Sunday 07:20 (up to 10 min later) | the record's whole walk: every row, through every anchor | `record-jobs` | `hbp-verify.timer` |

On the world PC: the `world` container (`people` and `library` too, if set up), or
`hbp-world.service` (user unit) and the person-runner (`python -m world.people_host`, started
by hand) without containers. On the GPU PC: `features`, `teacher`, `asr`, or the user units
`hbp-features`, `hbp-teacher` and `hbp-asr`.

## 2. Every morning

After 06:30, so the night, the battery and the anchor have all run.

**1. Every machine is green.** On each, a green/red list with the fix under each red:

```bash
# the Spark
.venv/bin/python system_check.py --role spark --world ws://worldpc:8800 --preset spark-donor \
    --modalities text,hearing,vision,scene --admin-token-file ~/.config/hbp/world-admin-token \
    --being-token-file ~/.config/hbp/world-being-token \
    --life http://127.0.0.1:8080 --page-token-file ~/.config/hbp/page-token
# the world PC
python system_check.py --role world --world ws://127.0.0.1:8800 --admin-token-file world/realistic/.admin-token \
    --being-token-file world/realistic/.being-token --asr http://gpu-pc:8300/v1
# the GPU PC
python system_check.py --role gpu
# each phone or small PC serving a person's model
python system_check.py --role phone
```

On the Spark it also checks that the life runs as `hbp-life` and cannot read your
tokens, that it holds the world's being token only (`life's world key`: a warning if its
command line names an admin token or it could read one), that the writer runs as
`hbp-record` and refuses other accounts, and that the newest anchor is under 26 hours old.

**2. The night.** It should have run and finished by 05:00:

```bash
journalctl -u hbp-life --since "today 00:50" | grep -E "\[night\]|Night [0-9]"
```

Look for `[night] bedtime`, the report (`Night 01:00-05:00: slept ... to ...`, then one
line per phase with its minutes and summary), and `[night] awake`. `[night] failed:`
means the night stopped with an error; the morning still comes (section 4). The life's
page (`https://spark:8080/mind`, with your page token) shows whether it is awake.

**3. The battery.**

```bash
journalctl -u hbp-battery --since today | tail -n 20
```

The last line says `[battery] delivered: ...` (the measures written into the record) or
`[battery] stopped: ...` and why. The development report on the research page draws
each measure across days.

**4. The anchor.**

```bash
journalctl -u hbp-anchor --since today | tail -n 5
systemctl list-timers 'hbp-*'
```

A refused push means the chain no longer passes through an earlier anchor: the record
was rewritten. Treat that as an incident: stop and read section 4, "The anchor push
refused".

**5. Welfare.**

```bash
.venv/bin/python -m brain.research.recorder status                  # "paused": null, or the pause
.venv/bin/python -m brain.research.welfare --root /srv/hbp/research alerts -n 20
```

Read every alert. A pause from a welfare rule lifts by itself after its next night: when
the night's first report reaches the record's writer between 01:00 and 05:00 by the writer's
own clock (a `welfare.lifted` row says so). Section 5 says when and how to lift one sooner.

**6. What it changed in itself.**

```bash
$GATE list
$IN_LIFE git -C $L --no-pager log --oneline -10
$IN_LIFE git -C $L status --short
```

Each change is listed with its status (`applied`, `undone`, `refused`, `failed`, `new`:
waiting for you). Read the diff of anything new (`$GATE show ID`). A commit that is neither yours (brought in by an update, section 8) nor in
the list, or a file changed without a commit (`status`), did not go through the gate:
investigate it ([security-review.md](security-review.md), H1).

## 3. Every week

**Disk.** `./hbp status` says the free space, how fast it fills and the days left, and warns
under 30 days; `system_check.py` turns red under 60 GiB free beside the checkpoints. Nothing
is deleted to make room ([data.md](data.md), "When the disk fills"): add disk, or move what is
old off it. Watch the growth:

```bash
df -h /srv/hbp
sudo du -sh /srv/hbp/research $L/checkpoints $L/experiments $L/workspace $L/corpora
```

| What | Grows by |
|---|---|
| the record (`/srv/hbp/research/days`) | 0.43-0.58 GB a day at one state sample a second ([research/capture.md](research/capture.md), "Cost"): about 160-210 GB a year. Never delete or compress day files: the chain is read from `.jsonl` |
| the checkpoints | rewritten each night (the brain with its optimizer state, about 40 GB for `spark-donor`), plus its logs and memory. Nothing it remembers is rewritten whole: the logs beside the checkpoint hold a day each, their earlier days kept in `<checkpoint>.logs/`; its conversation is appended to `memory/episodes/transcripts/`; its decisions to `<checkpoint>.mind.decisions.log` (the newest 20,000) |
| battery experiments (`$L/experiments/battery-*`) | records only, every one kept (`--keep N` keeps the newest N) |
| the brain's history (`$L/checkpoints/history/`) | a checkpoint a night for 7 nights, a week for 52 weeks, a month for good: ~2.7 TB after a year for `spark-donor` ([data.md](data.md), "The brain's history": choose a lighter policy if the disk is smaller) |
| what it saw (`/srv/hbp/life/day-frames/`) | ~1.2 GB a day, kept for good ([data.md](data.md), "What it saw") |
| its own output (`/srv/hbp/life/logs/`) | a few MB a day, gzipped, kept |
| research forks (`$L/experiments/<id>`) | the record of each run; a fork's copy of the life (the weights without optimizer state, its memory) only while it runs, or for a kept fork (`--keep`: the newest two), section 7 |

**The anchors against the other machine.** The morning check reads the local copy. Once
a week walk the chain through the other machine's log too (the key is the record
account's):

```bash
sudo -u hbp-record env HOME=/srv/hbp/record /srv/hbp/code/.venv/bin/python -m brain.research.anchor check \
    --root /srv/hbp/research --key /srv/hbp/record/.ssh/hbp-anchor --ssh hbp-anchor@<anchor machine>
```

It says which anchors hold and, if one does not, between which rows history changed, and
where the two logs disagree.

**The whole chain.** `.venv/bin/python -m brain.research --root /srv/hbp/research verify`
checks it the routine way: closed days the anchored verified prefix vouches for by their
digest, the rest row by row (minutes, even on a long life). `verify --full` reads every
row (hours on a long life); `hbp-verify.timer` does that each Sunday through the other
machine's anchors, and `system_check` says when it last did (`docs/research/capture.md`,
"Checking the chain").

**The welfare rules against the week.** `... welfare --root /srv/hbp/research replay`
says what the rules would have raised. Use it before you change a threshold (section 5).

**People.** `... participants --root /srv/hbp/research list`: who is registered, with
what consent. Anyone who has stopped coming may be asked whether they want to withdraw.

## 4. When something fails

### The night overran, or failed

The night runs inside the life. Each phase gets its share of the time left, and the last
15 minutes are kept for saving, so a slow phase shortens the others, not the morning. The
body stays asleep until the night's work is done.

- **It is still asleep long after 05:00.** Look at the log for the phase it is in. If
  the log has not moved for an hour, restart the life: `sudo systemctl restart
  hbp-life`. The brain's weights are saved only at the end of a night, so a restart
  mid-night loses that night's changes; the checkpoint saved the morning before stays.
- **A restart inside the night window** (`./hbp update`, `./hbp backup`, `./hbp restore`, a
  crash) **does not sleep that night again**: one night a night ([night.md](night.md), "One
  night a night"). After a night that ended, the life goes back to bed and rests until the
  window closes (`[night] bedtime: the night of ... ran 01:00-04:45 ... it rests in bed until
  05:00`): no phase, no growth step, no second report. After one it stopped in the middle
  (`[night] the night of ... was interrupted in consolidate ...`), it says so once, writes that
  night's one `report` row (`interrupted`, nothing saved), and rests too; the next night takes
  up what it did not keep (the journal, your growth step). Only a night stopped before any
  phase began starts again. `./hbp logs life | grep "\[night\]"` shows which it was;
  `<checkpoint>.night.json` beside the checkpoint is what it reads.
- **`... was lost during relive: it stopped answering (...)`.** A core shard went away in
  the middle of a night: the night is abandoned and nothing of it is saved; the error in full
  is on the line before the report, once. `./hbp check` on both machines; the next night
  decides again (the Spark alone if the brain fits it).
- **`[night] consolidate: failed: ValueError: no ordinary text under ...`.** Its nights have
  no books. `./hbp check` on the Spark says so (`its nights' books`, red) with the fix:
  `./hbp fetch` once Project Gutenberg answers, or plain-text books of your own into its
  `corpora/text` (`./hbp as-life sh -c 'mkdir -p corpora/text/own && cat >
  corpora/text/own/BOOK.txt' < BOOK.txt`).
- **`[night] failed: ...`.** The error is on that line. A failed night writes a `report`
  row saying so. Its changes were not saved. If it fails again the next night with the
  same error, it is a bug: undo the latest self-change if one touched that phase (next
  item), or update the code.
- The battery never starts inside the night window or while a training run writes the
  checkpoint, so a late night can make it skip a day. That is a missing point in the
  development report, not a fault.

### A self-change broke the start

The unit restarts the life every 30 s, so stop it first:

```bash
sudo systemctl stop hbp-life
journalctl -u hbp-life -n 80                          # the error, and the file it is in
$GATE list                                            # the newest applied change
$GATE show <ID>
$GATE undo <ID>                                       # a revert commit in its clone, by the gate
sudo systemctl start hbp-life
journalctl -u hbp-life -f
```

`undo` takes only an `applied` change. If the breaking change is not in the list (not
made through the gate), look with `$IN_LIFE git -C $L log -p -3 | less` and revert it
as the gate's account (`sudo -u hbp-selfchange git -C $L revert --no-edit <commit>`). Never run
git in its clone as yourself. (The gate's process runs none of the life's code, so it answers
even when the life does not start.)

### The writer is down

Signs: `hbp-life` refuses to start ("the record's writer did not answer"), or its log
counts rows not written, or `recorder status` gets no answer.

```bash
systemctl status hbp-record
journalctl -u hbp-record -n 50
```

- **A mistake in `/etc/hbp/welfare.toml`**: the writer refuses to start and names the
  file and the key. Fix it (`sudoedit /etc/hbp/welfare.toml`), or move it aside to use
  the defaults.
- **Files of the record not owned by `hbp-record`** (an older procedure lent it to the
  life's account; a restore as another user): the writer cannot write them. `sudo
  deploy/accounts.sh --owner $USER` gives them back.
- **A forgetting stopped while the writer was down**: start the writer, then run the
  same `withdraw` again (section 6). Until then the writer refused rows naming the
  person for at most six hours, and a restart lifts that.
- **A full disk**: free space (section 3).

Then `sudo systemctl restart hbp-record`. A running life connects again at its next row;
no restart is needed. Rows the life tried to write while the writer was down are lost
(the life counts them, by kind, and says so in its log; a row is sent again only once,
right away, and the writer knows it by its id, so none is written twice). Write a note
saying when it was down:

```bash
HBP_RECORD_SOCKET=/run/hbp-record/record.sock .venv/bin/python -m brain.research \
    --root /srv/hbp/research note "the record's writer was down from 14:02 to 14:40 UTC; rows from then are missing" --who Owner
```

### A host is missing

`system_check.py` names it. By machine:

- **GPU PC** (feature host, teacher host, ASR host): `systemctl --user status
  hbp-features hbp-teacher hbp-asr` and `journalctl --user -u hbp-features -n 50` there.
  Without the feature host the entity's borrowed senses are dark; without the ASR host a
  visitor's speech reaches it as sound only (typed lines still work: tell the
  researchers).
- **A device the coordinator no longer knows** (`... distributed status` shows it
  missing):

  ```bash
  $AS_LIFE -m brain.distributed status
  $AS_LIFE -m brain.distributed pair --name gpu-pc --address spark:47475   # prints a join code
  ```

  Then on the GPU PC put the new code in `~/.config/hbp/host.env` or `teacher.env` and
  restart that unit. In containers, `./hbp pair NAME` on the Spark. A join code carries the
  address the device reaches the life at: on one machine, the GPU role's hosts (`gpu-pc`)
  get the life's own address beside them, and a phone or any other device this machine's
  address on the home network (setup's, else the one its default route leaves from: `./hbp
  pair phone` says which); where none is found it refuses and asks for `--address`. A core
  shard: `./hbp add NAME --roles core ...` prints the one line to run on it, with the core
  link's options.
- **The world PC**: `systemctl --user status hbp-world` there. When the world is back,
  check the life's log; restart the life if it does not live again. The house comes back as
  it was left (its start says `house state: ... restored from it`; `./hbp world` says when it
  was last kept; [realistic-world.md](realistic-world.md), "The house kept across restarts").
- **A person's model** (a phone): the world talks for that person with templates and
  tries the model again every five minutes. Charge the phone, check it is on the home
  Wi-Fi.

### The world refuses the life, or a researcher

- **The life cannot join** ("refused"): the world's being token changed (a token file
  deleted on the world PC makes a new one). Copy the new `world/realistic/.being-token` to
  `~/.config/hbp/world-being-token` (`chmod 600`), then `sudo deploy/accounts.sh --owner
  $USER` gives the life its copy, and restart `hbp-life`. The life joins with the being
  token alone: it holds no admin token, and `system_check` warns ("life's world key") if
  it can read one.
- **A researcher is refused**: the visitors file on the world PC is older than their
  token, or they use another name than the one registered. Copy the visitors file again
  (section 6). If their token is lost or seen by others, issue a new one (section 6). A
  refusal that says they withdrew is meant: they come back only by consenting again
  (section 6, "Coming back").
- **You are refused** ("Owner joins only with their own join token", or "this world takes
  known visitors only"): the world PC has no visitors file with you in it yet (copy
  `~/.config/hbp/visitors.json` from the Spark, `./hbp visitors --install` there), or your
  PC's `~/.config/hbp/owner.token` is older than the Spark's (copy it again), or your visitor
  name is not `Owner` (`./hbp visit --name NAME`, the name `./hbp up` registered).

### The anchor push refused

`push` refuses when the chain no longer passes through an anchor it already holds: rows
before that anchor changed, or were removed. Do not delete the anchors to make it pass.
Run `anchor check` (section 3) to see where, keep the life running, and find out who
could have written the record: only `hbp-record` (the writer, and the record pass of a
forgetting it runs itself) and root. A forgetting keeps every hash, so it never breaks an
anchor. A record
restored from a backup does ("rows were removed"); see section 9.

### The life's page answers 403

It answers only under an address, a single-label name (`spark`) or a `.local` name. A
longer name has to be listed in `HBP_HOME_NAMES` in `/etc/hbp/life.env`.

## 5. Welfare pauses

When a welfare rule ends sessions (sustained pain: 0.6 or more for 30 s; distress:
valence -0.6 or lower with arousal 0.7 or higher for 60 s), any protocol in progress
stops, researchers see the alert, and **no research session may begin until after the
entity's next night**. The pause is kept in the record and survives restarts. Its next
night is judged by the record's writer, by its own clock: the night's first report arriving
between 01:00 and 05:00 in the house's time lifts it (a `welfare.lifted` row); a report at
any other hour lifts nothing, and the writer notes so. If you run the life with another
`--window`, give the writer the same one (`HBP_NIGHT_WINDOW` in its settings, or
`--night-window`); a night that runs outside it (a shrunk window for a test, accelerated
days) leaves the pause for you to lift. Other
rules (falling health, high disturbance, a session getting steadily worse) only alert.
Whether an alert should also wake you, or stop the life, is still your open decision
([research/governance.md](research/governance.md), decision 4).

**What to do when one fires.**

1. Read the alert: which rule, which value, which session.
2. Look at it: visit it in the house, and open `/mind`. Read the session's report on the
   research page (the state traces and the timeline around the alert).
3. Find the cause. A protocol step, a person, a need left unmet (hunger, cold), a body
   that is hurt.
4. Leave the pause in place unless you have a reason to lift it. Its night is part of how
   it recovers.

**Lifting it sooner.** Only your account can, only on the Spark, and the reason is kept in
the record:

```bash
.venv/bin/python -m brain.research.recorder status
.venv/bin/python -m brain.research.recorder resume --reason "visited at 16:10; calm for an hour; the cause was the cold room, now warm" --who Owner
```

Never lift it so that a study can continue.

**A fork's pause.** A fork has no night, so a welfare stop there holds until you lift it
in that experiment's own record, as the account that owns it. A new experiment starts
clear.

```bash
$IN_LIFE /srv/hbp/code/.venv/bin/python -m brain.research --root experiments/<id>/research \
    resume --reason "checked the fork run; the perturbation was too strong" --who Owner
```

**Changing a rule** is a decision about its welfare. Write the defaults with every option
explained, change them, try them against the record, then install:

```bash
mkdir -p ~/hbp-welfare
.venv/bin/python -m brain.research.welfare --root ~/hbp-welfare defaults
$EDITOR ~/hbp-welfare/welfare.toml
.venv/bin/python -m brain.research.welfare --root /srv/hbp/research replay --config ~/hbp-welfare/welfare.toml
sudo install -o root -g root -m 0644 ~/hbp-welfare/welfare.toml /etc/hbp/welfare.toml
sudo systemctl restart hbp-record
```

## 6. People: enrolling and withdrawing

Every researcher and guest reads [research/consent.md](research/consent.md) and signs its
last page first. Keep the signed page. Registration records the date, the version of the
text and what they agreed may be recorded.

### Registering someone (while everything runs)

```bash
sudo -u hbp-record /srv/hbp/code/.venv/bin/python -m brain.research.participants --root /srv/hbp/research \
    add Anna --role researcher --consent-version 2 --date 2027-01-05 --recorded words,voice,face,movement
```

- The name is the name they will visit under (`--name` in the visit client). It is
  their key in the registry.
- They get a pseudonym (`R01`), a join token (`/srv/hbp/research/join/R01.token`, the
  record account's alone: its folder 0700, the file 0600) and a line in the visitors file,
  `/srv/hbp/research/visitors.json` (beside the registry, readable by your group). The
  registry, the token and the visitors file are written together: if one cannot be
  written, nothing changes and the command says why.

Then hand over what they need, and send the visitors file to the world PC:

```bash
mkdir -p ~/hbp-handover && chmod 700 ~/hbp-handover
sudo install -o $USER -m 0600 /srv/hbp/research/join/R01.token ~/hbp-handover/R01.token
install -m 0600 /srv/hbp/research/.token ~/hbp-handover/research.token
scp /srv/hbp/research/visitors.json worldpc:human-brain-project/world/visitors.json
```

Give `R01.token` and `research.token` to the researcher (a USB stick, or `scp` to their
own account), then delete `~/hbp-handover`. The world reads the visitors file again when
it changes; no restart. Check on the world PC: `python system_check.py --role world ...
--visitors-file world/visitors.json`.

- **A new token** (lost, or seen by others): `sudo -u hbp-record ... participants --root
  /srv/hbp/research token R01`, then hand it over and copy the visitors file again. The
  old token stops working once the new file is on the world PC.
- **Yourself from another PC**: register `Owner` with `--role owner` once and use your
  own join token. On the world PC itself the visit client uses the admin token.
- **Never pass `--relation`** at enrolment: your decision is that it is told nothing
  about who researchers are.
- Keep the world's `--allow-guests` off: an unregistered visitor has given no consent.

### Enrolling a voice and look (with the life stopped)

If they agreed that their voice may be recorded and want it to know them by voice from
the first visit, register them first (above, while everything runs). Then enrol them into
the life's people memory as the life's account, with the life stopped. The life's account
cannot read the registry, so you pipe it the person's entry alone:

```bash
sudo systemctl stop hbp-life
sudo install -o hbp-life -m 0600 anna.wav /srv/hbp/life/anna.wav     # 10-30 s of them speaking
.venv/bin/python -m brain.research.participants --root /srv/hbp/research show Anna --as-registry \
  | $IN_LIFE /srv/hbp/code/.venv/bin/python /srv/hbp/code/scripts/enrol_owner.py --role researcher \
      --name Anna --registry - --voice /srv/hbp/life/anna.wav --state checkpoints/world.state
sudo rm /srv/hbp/life/anna.wav
sudo systemctl start hbp-life
```

The voice print needs the GPU PC's feature host, as at your own enrolment
([setup.md](setup.md), first-day checklist, item 7). Without it the voice is enrolled by
its signature alone, and the script says so. The script refuses a voice sample from
someone who did not agree that their voice may be recorded. The registry's `enrolled`
mark is not set this way (the life's account cannot write the registry). It is only a
note: the people memory is what counts.

### Withdrawing someone: the forget procedure

Forgetting runs in two passes, each by the account that owns what it changes
([research/governance.md](research/governance.md), "Two passes, one plan"). The record pass
runs inside the record's writer, which lets only your account ask. The life pass runs as
`hbp-life` through `deploy/as_life.py`, in the life's service's sandbox (it loads the
life's pickles), and sudo may ask for your password. Where systemd does not run, add
`--no-sandbox` to `withdraw` (said and logged). Nothing runs as root, and the record is
never lent. Use a quiet time away from 01:00-06:30.

What forgetting removes and what it cannot reach is in
[research/governance.md](research/governance.md); tell the person before you start.

1. **The household's memories, on the world PC.** Stop the household's runner
   (`Ctrl-C` in its terminal), then, in its checkout there, count and forget. Use the
   person's name as the household knew them; you still have it:

   ```bash
   python -m brain.research.governance household Anna --pseudonym R01 --household-memory world/.people --dry-run
   python -m brain.research.governance household Anna --pseudonym R01 --household-memory world/.people
   ```

   It refuses while the household's memories were saved less than 90 s ago. It ends with
   "No file of the household's memories holds their name or their words" (or, if the
   runner never ran there, `no household memories at world/.people`, exit 3: nothing of
   theirs is on the world PC). Leave the
   runner stopped until step 4.
2. **Stop the life on the Spark** (the writer keeps running; it does the record's part):

   ```bash
   sudo systemctl stop hbp-life hbp-battery.service hbp-battery.timer hbp-night.timer
   sudo systemctl start hbp-anchor.service           # an anchor just before
   ```

3. **Count, then forget**, as yourself:

   ```bash
   F="--root /srv/hbp/research --visitors-file /srv/hbp/research/visitors.json"
   W="--socket /run/hbp-record/record.sock"         # through the writer: the two passes
   .venv/bin/python -m brain.research.participants $F withdraw R01 $W --dry-run   # store by store, both passes
   .venv/bin/python -m brain.research.participants $F withdraw R01 $W             # type R01 to go on
   ```

   It prints where the life pass found the life's stores (read from `/etc/hbp/life.env` in
   `$L`: the checkpoint's folder, the journal, `workspace/`, and its forks in
   `HBP_EXPERIMENTS`, else `experiments/`; the `forks` check names the folder); give
   `--checkpoint`, `--journal`, `--experiments` or `--sweep` to change one. Add `--also
   NAME` for any other name they went by. The report gives numbers per store, the
   `forks` among them, and never their name; keep it. "Not reached from here" names the
   household's memories, done in step 1.

   **If it stops part-way** (the report says "PARTLY forgotten", and which pass), run the
   same command again: each pass finds done what is done and does the rest, and the
   registry, which alone still knows their name, changes last. `python system_check.py
   --role spark --record-root /srv/hbp/research` shows a withdrawal left unfinished (red
   "withdrawals"). If it refuses with "Nothing was changed", it says what still runs: the
   life or a battery connected to the writer, a night, a protocol on a fork.
4. **Start again, and check.**

   ```bash
   sudo systemctl start hbp-life hbp-battery.timer hbp-night.timer
   .venv/bin/python -m brain.research --root /srv/hbp/research verify
   sudo -u hbp-record env HOME=/srv/hbp/record /srv/hbp/code/.venv/bin/python -m brain.research.anchor check \
       --root /srv/hbp/research --key /srv/hbp/record/.ssh/hbp-anchor --ssh hbp-anchor@<anchor machine>
   ```

   Forgetting keeps every hash, so every anchor still holds. The closed days it rewrote are
   walked row by row (the writer gave them new entries in the verified prefix and said so in
   a `record.verified` row) until the next anchor vouches for them. Then write the visitors file
   again, which no longer lists them (it is the record account's to write: the withdrawal
   says so if it could not), copy it to the world PC and start the household's runner there:

   ```bash
   sudo -u hbp-record /srv/hbp/code/.venv/bin/python -m brain.research.participants --root /srv/hbp/research visitors
   scp /srv/hbp/research/visitors.json worldpc:human-brain-project/world/visitors.json
   ```

5. **Outside the stores.**
   - **Researchers** delete raw exports and notes that carry the person's name or
     pseudonym. Finished pseudonymised analyses may stay (your decision).
   - **Forks' records on the research side** (`/srv/hbp/research/experiments/<id>/`,
     section 7) are copies the record's writer keeps of the life's experiments' records.
     The record pass forgot the person in them in place, by erasure (no row added, every
     hash kept: `deposited_forks` in the report); the life pass forgot them in the life's
     own (every copy and every record, with a `forget` row and redacted copies). Send those
     again, and the writer replaces its copies with them, redacted copies included:

     ```bash
     $IN_LIFE /srv/hbp/code/.venv/bin/python -m brain.research.fork deposit
     ```

     It sends every experiment whose record changed since it was sent. A copy on the
     research side whose experiment the life no longer has (deleted by hand) is not
     reached: delete it, or keep it out of use, and note it in the main record.
   - **Backups** made before the withdrawal still hold them (section 9).
   - **Never** go back to a checkpoint from before they came: your decision is that its
     life only moves forward. What its weights learned from them stays.

On a single-user Spark: forget the household's memories on the world PC as in step 1.
Stop the life (`systemctl --user stop hbp-life`), and from the checkout run `python -m
brain.research.participants withdraw R01 --dry-run`, then the same without `--dry-run`:
both passes run in that one process. The defaults are the checkout's
`checkpoints/life.pt`, journal, `$HBP_EXPERIMENTS` (else `experiments/`) and
`world/.people`. Then start the life
again and copy `research/visitors.json` to the world PC's `world/visitors.json`.

### Coming back

Someone who withdrew is refused by name from then on, for sessions and for visits: the
registry and the visitors file keep a salted digest of the name, never the name
(`research/governance.md`, "Someone who withdrew"). If they want to take part again,
they read and sign the consent text again, and you register them as anyone new
(`participants add NAME --role researcher --consent-version N`). They get a new pseudonym
and a new join token; the old pseudonym stays with what was forgotten and is never given
back. Copy the visitors file to the world PC again.

### When the consent text changes

The consent text is version 1 (`CONSENT_VERSION` in `brain/research/participants.py`). When
`docs/research/consent.md` gets a new version, change `CONSENT_VERSION` and `AGREEABLE` with it
(a test keeps the text and the code in step). Everyone who agreed to an older one then reads it
and agrees again before their next session; until then a session that names them is refused,
saying why, and `participants list` marks their consent `(old)`. Record it, as the record's
account, keeping their pseudonym and token (`N` is the new version):

```bash
sudo -u hbp-record /srv/hbp/code/.venv/bin/python -m brain.research.participants --root /srv/hbp/research \
    consent R01 --consent-version N
```

## 7. Protocols for researchers: forks and live runs on the Spark

A fork needs the life's checkpoint and memory, which only the life's account can read,
and so does a `measure` step in a live protocol. So on this setup you run forks for
researchers, as the life's account, in its clone, through `$IN_LIFE` (live protocols:
below). A fork runs the life's own code, its self-changes included, so it runs in the
life's sandbox: no internet, no home folders. The protocol file must be in the life's
clone (`protocols/` there): bring a researcher's new protocol in as any code change
(section 8).

### A fork

```bash
$IN_LIFE /srv/hbp/code/.venv/bin/python -m brain.research.protocol run protocols/mirror-mark.toml \
    --checkpoint checkpoints/life.pt
```

It prints the experiment's id; the fork is made under `$L/experiments/<id>/`
(`--experiments DIR`, or `HBP_EXPERIMENTS`, elsewhere). When the run ends, by itself:

- **The life saves first.** The run asks the running life to save itself through its
  research API (`--life`, default `http://127.0.0.1:8080`, with the research token; on the
  life's own machine only), so the fork knows its day so far; it waits `--save-timeout`
  seconds (60), else copies its last save, and the experiment's rows say which.
- **Only what a fork needs is copied, once.** The checkpoint without its optimizer state
  and EMA target (unless the protocol says `trains = true`), not its logs nor the night's
  episodic ring; the run lives in that one copy.
- **Its record reaches the research side.** The record alone (never the copy of its
  memory) is sent through the record's writer (`HBP_RECORD_SOCKET`), which checks its
  chain and keeps it in `/srv/hbp/research/experiments/<id>/`, readable by your group:
  `prereg check`, `study`, blind coding and the research page find it there. The life's
  record gets an `experiment.deposit` row with its head hash, so the daily anchors vouch
  for it too. A second run on the same fork (`--experiment <id>`) is deposited again; the
  writer keeps it only if it continues what it kept.
- **Then its copy goes.** Once the writer has kept its record with the head the run
  verified, the copy of the life the run lived in is deleted; `summary.json` in the
  experiment says what ran (protocol, seed, rows, head hash) and how many bytes were freed.
  If the record did not get there, the copy stays until it does (below).
- **Kept only when asked.** `--keep` (or `keep = true` in the protocol) keeps `fork/` to run
  on again with `--experiment <id>`; only the two newest kept forks keep it (about 10-30 GB
  each without the optimizer state), older ones lose `fork/` and keep their record and
  summary (`--keep-forks N` to keep more or fewer). An experiment with a run still going is
  never freed.

If the writer was down when a run ended (the run says `did not reach the research side`),
send what is missing later, as the life's account:

```bash
$IN_LIFE /srv/hbp/code/.venv/bin/python -m brain.research.fork deposit
$AS_LIFE -m brain.research.fork --experiments $L/experiments list         # what is kept, what went where
$AS_LIFE -m brain.research.fork --experiments $L/experiments prune --keep 0   # free every kept copy now
$AS_LIFE -m brain.research.fork --experiments $L/experiments prune --unsent   # and those not sent yet
```

The daily battery is different: its measures go into the life's record as they are made,
and its fork is deleted at once, as before (the newest seven battery records stay in the
life's folder).

`deposit` deletes a copy that was kept only because its record had not been sent.

The writer keeps the forks' records only up to a total size (32 GiB by default): the life's
account may deposit as often as it likes, onto the record's disk. Past it, a deposit is
refused in words ("the forks' records on the research side would hold ..."), and the fork's
copy stays until it is sent. Free room (experiments no longer needed in
`/srv/hbp/research/experiments`), or raise the cap: `HBP_DEPOSITS_MAX=64G` in
`/etc/hbp/record.env` (`sudoedit`), then `sudo systemctl restart hbp-record`.

After a withdrawal (section 6) the life's experiments are forgotten in place by the life
pass, and their records on the research side by the record pass (by erasure: their heads
stay); `fork deposit` sends the life's forgotten copies again, which the writer takes in
their place, so the research side gets the redacted copies ("hello [forgotten]") back.

### A live protocol

Its prompts appear in your terminal while the researcher visits. Its `say`, `scenario` and
`household` steps are admin messages to the world, which want the world's admin token:
yours. The life holds no admin token (it joins its world with its being token alone), so a
live protocol runs from your own account, with the record's research token, which your
group reads:

```bash
cd /srv/hbp/code
.venv/bin/python -m brain.research.protocol run protocols/owner-returns.toml --live \
    --life http://127.0.0.1:8080 --token-file /srv/hbp/research/.token \
    --live-world ws://worldpc:8800 --admin-token-file ~/.config/hbp/world-admin-token
```

A live protocol with `measure` steps (`stranger.toml` has two) also needs the life's
checkpoint for the fork its measures run on, which only the life's account can read. Run
that one as the life's account, through `$IN_LIFE`, and lend it your admin token for the
run as a file of the life's own:

```bash
LENT=/srv/hbp/life/.config/hbp/lent-admin-token
$IN_LIFE sh -c 'cat > "$1"' sh $LENT < ~/.config/hbp/world-admin-token     # 0600, the life's account's
$IN_LIFE /srv/hbp/code/.venv/bin/python -m brain.research.protocol run protocols/stranger.toml --live \
    --life http://127.0.0.1:8080 --live-world ws://worldpc:8800 --checkpoint checkpoints/life.pt \
    --lent-admin-token-file $LENT
$IN_LIFE rm -f $LENT                         # in case the run never started; it deletes it itself
```

The token reaches the run on the wrapper's standard input, so it is never on a command
line, in an environment or in the transient unit's settings (which every account can
read). The run takes the file as it starts, before its first step: it must be the life's
account's own and 0600, else the run is refused. It reads it once and deletes it at once.
It keeps the token only in its connection to the world, and closes that connection once
the protocol's last `say`, `scenario` or `household` step has run and the household is back
to normal. So the measures that follow, a fork of the life running the life's own code in
that process, run without it. Until then, code of the life's in that process could read it,
and it could reach the world PC (the home network is open to the life): lend it only for a
run you are watching. Its rows go into the life's record through the research API, as any
live session's do; the measures' fork is deposited and freed as any fork's.

## 8. Updating the code

**In containers**: commit your change in your checkout, then on each machine

```bash
./hbp update      # the images from your commit; on the Spark the life stopped, its own newest
                  # commits shown, your commit merged into its clone (its self-changes kept), all started
```

Between 01:00 and 05:00 an update (like a backup or a restore) restarts the life inside its
night: it does not sleep that night again, but rests until the window closes, and a night it
stopped in the middle is not slept again either (section 4; [night.md](night.md), "One night
a night"). Update by day if tonight's night should run whole.

If the merge conflicts with one of its own changes, nothing is merged and the life goes on
living on its clone as it was (the rest runs your new images); the message names the life's changes
that conflict, by their ids: undo them with the gate (section 4, `./hbp changes undo ID`), then `./hbp
update` again. Changes to `deploy/` or `./hbp` itself come in the same way. `./hbp update` merges
commits: commit your change first. `--dirty` builds take the working tree as it is, for trying
something; each follows from the last (`refs/hbp/dirty` in your checkout), so two of them that change
the same lines merge cleanly, and where only your own earlier dirty builds stand in the way your new
working tree is taken (and said). A
`git pull` of the project's own changes is the same: `./hbp update` after it (`./hbp up`,
`fetch` and `status` say when the images hold an older commit than your checkout). The images
are built all or none: if one does not build (the network, the disk), nothing changes and
what runs keeps running; only your commit is rebuilt (the world's X, VirtualGL and Godot are
not fetched again).

**Without containers:**

Three checkouts: yours (`~/human-brain-project`, where you work), the services'
(`/srv/hbp/code`: the writer, the page, the anchors, and the Python environment the life
runs in), and
the life's own clone (`$L`, which only the self-change gate's process commits to, as `hbp-selfchange`).

```bash
# 1. the services' checkout, from yours
cd /srv/hbp/code && git pull && .venv/bin/pip install -r requirements.txt
# 2. the life's clone: stop it and its gate, read what it changed itself, then bring yours in,
#    as the gate's account (the one that writes the clone)
sudo systemctl stop hbp-life hbp-selfchange
$IN_LIFE git -C $L --no-pager log --oneline -10
sudo -u hbp-selfchange git -C $L -c user.name=Owner -c user.email=owner@localhost pull --no-rebase --no-edit
# 3. start everything on the new code, and check
sudo systemctl restart hbp-record hbp-research-page hbp-coordinator hbp-web-names hbp-web-gateway
sudo systemctl start hbp-selfchange hbp-life
.venv/bin/python system_check.py --role spark ...
```

`--no-rebase` and the name are needed once the life has commits of its own: git then
makes a merge commit and needs to know who makes it. If the merge conflicts with a
self-change, abort it (`$IN_LIFE git -C $L merge --abort`), undo that change with
the gate (section 4), and pull again. Never run git in its clone as yourself, nor through
`sudo -u hbp-life`: its `.git` (hooks, config) is the life's to write. The pull reads
`/srv/hbp/code`, which the sandbox leaves readable.

Changes to the units or to `accounts.sh`: `sudo deploy/accounts.sh --owner $USER
--install-units` (idempotent; it reloads systemd), then restart the units. The world PC
and the GPU PC update with `git pull` in their checkouts and a restart of their units.

## 9. Backups, and what they mean for forgetting

What makes up the life, should the Spark's disk fail:

| Where | What |
|---|---|
| `$L/checkpoints/` | the brain and its optimizer state, its memories (people, lifelog, episodes, diary), its autobiography, identity and logs |
| `$L/workspace/`, `$L/corpora/text/learned/journal.txt` | the tools it wrote and its self-change log; what it was told |
| `/srv/hbp/research/` | the record, sessions, the registry with real names, the tokens, the local anchors |
| `/etc/hbp/`, `/srv/hbp/record/.ssh/` | its settings, the welfare rules, the anchor key |
| the world PC | `world/realistic/.admin-token`, `.being-token`, `world/household.json`, `world/visitors.json`, `world/.people` |

**In containers**, `./hbp backup /mnt/backup` stops the containers, writes each of this
machine's volumes (the life's home with its clone, checkpoints and memories; the record; the
record's home with the anchor key; the gateway's state and settings; the world's) as a tar
archive, and your `~/.config/hbp` (settings and tokens), into `/mnt/backup/hbp-YYYY-MM-DD/`
(0700, each archive yours and 0600; a second backup the same day goes beside it), and starts
them again. `./hbp restore DIR` puts them back (it refuses a volume that is not empty without
`--force`); then re-baseline the anchors (below, with `./hbp record --net python -m
brain.research.anchor ...`) before the life starts. Both stop the life: inside its night
window, the night it was in is not slept again (section 4). On a new machine (the disk was lost):
clone the repository, `./hbp restore DIR` (it brings your whole settings folder back first,
when there are none: your settings and tokens, the console token, every machine's agent key, the
backup's key, the console's log; and this machine's own address), `./hbp build` (it says so),
`./hbp restore DIR` again, then `./hbp up`. No machine is paired again: each finds the new main
machine by itself, with the key it holds (setup.md, "When the main machine is gone"). Everything
below about forgetting and restoring holds the same.

**From the console** (Data): set the folder full backups go to (`./hbp backup --set-folder
/mnt/backup/hbp`: a disk of yours, or a NAS mounted on the main machine), and *Full backup now*
(`./hbp backup --folder`: as above, at a quiet moment, never in the life's night; the door stays up,
so the page follows it). Every full backup and every night is listed with *Restore…*: it says
plainly that the life goes back to that backup, asks you to type the backup's name, and over
the life that is here it is refused unless you tick *replace it* and type `replace the life`
(`./hbp restore --backup hbp-2027-01-10 [--force]`, `./hbp restore --night 2027-01-14 [--force]`).
What it replaces is never lost: each volume is copied aside first and the copy checked (a Docker
volume `hbp_<volume>_replaced-<when>`, or `hbp-replaced-<when>/` in the folder for full backups
where Docker's disk has no room; refused, before anything stops, where neither has), and the
record's rows lived since the backup are sealed in `~/.config/hbp/replaced/<when>/`. The Data
section and `./hbp moved` list each copy; `./hbp moved --remove-replaced <when>` removes one, and
nothing else does ([data.md](data.md), "Restored").
A restore stops the containers but the door (the page's way in) and leaves the life stopped: the
page then says what is still to do (every withdrawal made since that backup, again, and the
anchors re-baselined) and offers *Start it* (`./hbp up`). Where the nightly backup goes is set there
too (`./hbp backup --schedule nightly --to USER@HOST:PATH`; it shows the one line to let its key in
on that machine).

**Every night, by itself** ([data.md](data.md), "The nightly backup"): `./hbp backup
--schedule nightly --to me@nas.lan:/volume1/hbp` (another machine of the house, on the home
network only: the 32 GB PC, a NAS), then `./hbp up`. At 05:20, once the night has ended, the
Spark's `backup` container copies all of the above (the life's home with the brain's history
and the day's frames, the record and its home, the gateway's state, your settings) to
`<PATH>/<night>/` with rsync over ssh through the door's relay, unchanged files hard-linked to
the night before, checks it (the files sent, the whole record by checksum, the record's chain
on the backup's own copy), and keeps the last 30 nights. `./hbp status` says when the last good
one was, and warns when one failed or it is older than 36 hours; the record gets a note too.
Any night comes back with `./hbp restore --from me@nas.lan:/volume1/hbp --night 2027-01-14`
(`--from` is the one set here when left out; on a new disk, your settings first), with everything
below about forgetting and restoring. A night restored on the machine it came from keeps the keys
and tokens that machine has (the devices' registry, the record's tokens, the anchor key, which a
night never holds), so nothing is paired again; restored on a new machine, they are made or paired
again, as `./hbp restore` says: keep full backups for that. It does not stop the life: files it
writes during the copy are sent again. A world on a machine of its own (a world PC, or the world
moved there) is backed up by that machine itself, every night, to the same backup machine
(`<PATH>/machine-<NAME>/`), once its key is let in there: the console's Data shows the line, and how
each night went ([data.md](data.md), "The world on a machine of its own").

Back up a stopped life, so its stores agree with each other: in a maintenance window,
`sudo systemctl stop hbp-life hbp-record`, copy (for example `sudo rsync -aHAX /srv/hbp/
/mnt/backup/hbp-2027-01-05/` to an encrypted disk you keep at home), start again.

**A backup is outside the forgetting.** Everyone forgotten after a backup was made is
still in it, words, name, voice prints and all. So:

- Keep backups at home, on a disk only you hold (encrypted where you can: the nightly
  backup's machine holds people's words, voices and faces in the clear). Never in a cloud
  service.
- Keep a short rotation, so a withdrawn person is gone from every backup within a month:
  the nightly backup keeps 30 nights; keep backups made by hand on a rotation as short (for
  example four weekly ones). Tell participants how long that is.
- Keep a list of withdrawals outside the backups: pseudonym and date only (the
  registry's `[forgotten] R01` entries). Never their name.
- **Restoring** brings the forgotten back. Before the life runs on a restored copy, run
  every withdrawal made since that backup again, by pseudonym (the restored registry
  still knows the name). No filesystem snapshots of `/srv/hbp`, for the same reason.
- **Restoring is going back in its life.** It loses everything it lived and learned since
  the backup. Your decision for withdrawals is that its life only moves forward; a
  restore after losing the disk is a separate decision, and yours to make.
- **A restored record is shorter than its newest anchors.** `anchor check` then reports
  "rows were removed" and `push` refuses every day, until you re-baseline (below).

### Anchoring again after a restore

The daily anchors stop after a restore, on purpose: from the anchors' side a restore looks
exactly like someone deleting history. Re-baselining is your explicit statement, in every
anchor log, that history was restored to a given row and why. Do it before the writer and
the life start on the restored copy, so the record's newest row is the backup's last:

```bash
sudo systemctl stop hbp-life hbp-record                  # if they are running
# restore /srv/hbp/ from the backup, then: sudo deploy/accounts.sh --owner $USER
sudo -u hbp-record env HOME=/srv/hbp/record /srv/hbp/code/.venv/bin/python -m brain.research.anchor check \
    --root /srv/hbp/research --key /srv/hbp/record/.ssh/hbp-anchor --ssh hbp-anchor@<anchor machine>
sudo -u hbp-record env HOME=/srv/hbp/record /srv/hbp/code/.venv/bin/python -m brain.research.anchor rebase \
    --root /srv/hbp/research --key /srv/hbp/record/.ssh/hbp-anchor --ssh hbp-anchor@<anchor machine> \
    --reason "the Spark's disk failed on 2 March; restored the backup of 1 March"
sudo systemctl start hbp-record hbp-life
```

Use the same `--ssh`/`--to` places as `ANCHOR_TARGETS` in `/etc/hbp/record.env`. It asks
you to type the row number; `--yes` skips that. Before it writes anything it checks that:

- every place that keeps the anchors answers (the line must be in every log);
- the restored chain is whole, and passes through every anchor up to that row: it vouches
  only for history the anchors already saw (a backup that was changed is refused);
- no anchor after that row still holds (the backup is not newer than the row it names).

Then it appends one re-baseline line to the other machine's log and the local copy:
`{"day", "hash" (row N's), "rebase" (your reason), "seq": N, "t"}`. The reason is kept in
plain ASCII, at most 200 characters, quotes turned into apostrophes. From then on `check`
says `re-baselined on <day>: history was restored to row N (<reason>)`, the anchors of the
lost rows are retired (they stay in the logs, as the history), every earlier anchor must
still hold, and the next day's `push` goes on as usual. If a place did not take the line
(`NOT on ...`), run the same command again: it finishes what is missing.

- **The life wrote before you re-baselined**: give the backup's last row with `--seq N`
  (`check` says which anchors still hold; the newest of them is at or before N).
- **The other machine's `anchor-append.sh`** must be the current one (it takes the
  re-baseline line): copy `deploy/anchor-append.sh` there again (setup-without-containers.md, step 5).
- Write what happened in the record too, as a note, once the writer runs:
  `HBP_RECORD_SOCKET=/run/hbp-record/record.sock .venv/bin/python -m brain.research note "restored
  from the backup of 1 March; re-baselined the anchors"`.

## 10. The robot day

Before it ever lives in a robot body, read [robot.md](robot.md) and [body.md](body.md).
In short:

1. It grows up in a realistic house that is a faithful copy of the real home, in a body
   file that matches the robot (camera height, reach, speed, hands).
2. The real home is drawn in the safety file: copy `world/robot/safety.toml` outside the
   repository, owner-only, with the boundary, every stair, the hob, the fireplace and
   every other keep-out zone, in the robot's map frame. Lower the limits if in doubt.
3. The driver configuration (also outside the repository, for example
   `/etc/hbp/robot.toml`) names the robot's driver, its perception and that safety file.
4. Measure the gap with no brain attached: `python -m world.robot.sim2real run --config
   /etc/hbp/robot.toml --out recordings/real --runs 3`, then `python -m
   world.robot.sim2real compare --config world/robot/sim.toml --real recordings/real`.
5. It lives there, supervised: `python live_in_world.py --world robot:/etc/hbp/robot.toml
   --checkpoint checkpoints/life.pt`.

**The checklist, from [robot.md](robot.md).** Every item true, checked by a person, and
written down, before it is powered on near people:

- [ ] The e-stop is tested: the hardware button cuts motion with this code not running;
      the bridge sees it and latches; a resume needs a person at the robot.
- [ ] The deadman is tested: kill the brain process mid-walk, and unplug the network; the
      robot stops within the deadline on its own both times.
- [ ] Every limit is verified on the real body: speed, acceleration, turn rate, grip
      force (with a gauge), the contact stop, the payload stop, every keep-out zone and
      the boundary, slowing and stopping near a person approaching from every side.
- [ ] A person supervises at all times, within reach of the e-stop. The first sessions are
      with adults only who know what it is and have consented.
- [ ] Self-change: robot.md asks for `propose` while it has a body (the default with
      `--world robot:`). Your standing decision allows `--self-change auto` in the robot
      body, with the warning it prints. Decide which holds for its first days in the body,
      and write it down here.
- [ ] The safety file is the real home's, outside the repository, owner-only, and named by
      a driver configuration that is also outside it.
- [ ] The sim-to-real comparison has been read, and no flagged gap is about safety
      (speed, contacts, stopping).
- [ ] The manufacturer's own safety functions are on and documented.
- [ ] Applicable standards have been checked by someone qualified (for example ISO 13482
      and ISO/TS 15066). The defaults here are conservative starting values, not
      certified ones.
- [ ] The research rules hold: sessions recorded, welfare rules on, consent for anyone
      whose face or voice is enrolled.

In the body, every refusal and stop of the safety layer is told to it as an event and
written to the record as a `safety` row.

## 11. Where things are

**In containers** the paths below are the same inside the containers (the record at
`/srv/hbp/research` in the writer's, the page's, the record's jobs' and your tools'; the
life's clone in the life's). On the machine they are Docker volumes, `hbp_<name>` (`docker
volume ls`): `life-home` (the life's clone, checkpoints and their history, workspace, corpora,
its tokens; `day-frames/`, what it saw; `logs/`, its own output a file a day),
`record` (the record), `record-home` (the anchor key), `web-state` (the gateway's audit
log; on the Spark the web relay's, with every look-up as it left the house; on the gateway PC
the gateway's, with none), `models`, `world-home` (the world's tokens, visitors file, household). Your own:
`~/.config/hbp` (`hbp.json`, what compose reads, your page token, the world's tokens and
your join token, `owner.token`; `backup/`, the nightly backup's key and outcome). What each
holds, how fast it grows and what may delete it: [data.md](data.md).
The anchors' log is append-only even for root: `docker volume rm` refuses it until the
attribute is lifted (`docker run --rm --cap-add LINUX_IMMUTABLE -v hbp_anchor-home:/v
--entrypoint chattr hbp-anchors:local -a /v/anchors.jsonl`).


| What | Where (two accounts) |
|---|---|
| your services' checkout and its Python | `/srv/hbp/code`, `/srv/hbp/code/.venv` |
| the life's clone, checkpoints, workspace, corpora | `/srv/hbp/life/human-brain-project/` |
| the record | `/srv/hbp/research/` (`days/`, `sessions/`, `participants.json`, `visitors.json`, `join/`, `.token`, `alerts.jsonl`, `anchors.jsonl`, `experiments/`: the forks' records) |
| the writer's socket | `/run/hbp-record/record.sock` |
| settings | `/etc/hbp/life.env` (the life's), `/etc/hbp/record.env` (`HBP_OWNER`, `ANCHOR_TARGETS`), `/etc/hbp/welfare.toml` |
| the anchor key | `/srv/hbp/record/.ssh/hbp-anchor` |
| your tokens | `~/.config/hbp/page-token` (the life's page), `world-admin-token`, `world-being-token` |
| the research token | `/srv/hbp/research/.token` (researchers get a copy) |
| ports on the Spark | 8080 the life's page and research API, 8090 the research page, 47475/47476 the devices |
| ports elsewhere | 8800 the world (world PC), 8300 the ASR host (GPU PC) |
