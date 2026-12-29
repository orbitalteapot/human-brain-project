# The deployment rehearsal: every guide followed, every role on one machine

Nobody had followed [setup.md](setup.md), [operations.md](operations.md),
[deploy/README.md](../deploy/README.md), the [research pages](research/README.md), the
[handbook](research/handbook.md), the [security review](security-review.md) and
[computer.md](computer.md) end to end. On 24 December 2026 they were, literally, as the
owner would, on one 4-core Linux box (Ubuntu 24.04, no GPU, shared with other work): each
machine's role under its own account, a researcher's day through the documented commands,
then the security review's boundaries probed against what had been started. This page says
each step, the command, what happened, what was changed, and what could only be simulated.
It ends with a checklist for the real machines.

## In containers (25 December 2026)

The deployment then became containers ([setup.md](setup.md)), and the containers were
rehearsed the same way on the same kind of box (4 cores, no GPU, Docker 29 with the overlay2
store; NVIDIA's registry and PyTorch's own index not reachable, so the CPU images took
PyTorch from PyPI). `./hbp setup all` on one machine with the anchors' role beside it, the
CPU images, the tiny brain (`--preset cpu`) and the reference world;
`tests/test_containers.py` (`HBP_DOCKER_TESTS=1`) is that run, repeatable. What it showed,
and what it found on the way:

| Found | What happened | Now |
|---|---|---|
| A socket's folder lost its owner | Docker copies a mount point's owner and mode from the image into a volume that is still empty, and a socket's folder is empty until its server starts: the writer could not make its socket in the folder provisioning had given it | the image's mount points carry the owners and modes provisioning gives (`deploy/container/Dockerfile`) |
| The firewall's own check | a TCP connection to a dropped address does not fail at once (the kernel retries), so the gateway's check could not tell "walled" from "slow" | the firewall rejects (no route to host, at once), and the check sends a datagram, which the kernel's firewall alone refuses with EPERM |
| The anchors' sshd refused the key | Debian's `useradd` leaves the password locked, and sshd without PAM refuses a locked account even with a key | the account has no password and is not locked |
| The door and the anchors' sshd on one machine | both wanted port 2222 | the door's relay for the record's jobs is 47422 on the record network's gateway only |
| A whole volume could not be removed | the anchors' log is append-only even for root, as it should be | the procedure says how to lift it first (operations.md, section 11) |
| Every rebuild reinstalled PyTorch | a build argument declared at the top is part of every step's cache key; the commit's id was one | each argument is declared where it is first used |
| Two `--dirty` builds did not merge | `./hbp update` from a working tree that changed since the last `--dirty` build made a sibling of the life's commit, and the merge conflicted (it stopped as it should, nothing merged) | `update` merges commits (operations.md, section 8); after a conflict the life goes on living on its clone as it was |
| The person-runner had no token | provisioning gave it a copy of the world's admin token that nothing read | its container reads it into its environment |

The boundaries were probed against what was started: the life could not reach the internet
(no route), did not have the record's volume, could not change the image's code or the
writer's socket, held its being token only; the writer told the life's and the owner's
uids from the research page's across containers (`SO_PEERCRED`); the gateway refused a
private address, and its firewall refused the house; the life's page answered a stand-in
for a home PC (a network made after `up`, 192.168.77.0/24) through the door, with and
without the page token, refused this box's documentation address, docker0's range, and the
host past the door, whatever `X-Forwarded-For` said; the daily anchor went through the
door to the anchors' sshd, whose forced command refused anything else. The owner was
enrolled as the life in its own container; a researcher was registered, handed their two
files, let in with her join token and refused with another, then forgotten with the life
stopped (the record pass in the writer, the life pass in a fresh life container through
the socket `./hbp` held for it); `./hbp update` merged the owner's commit into the life's
clone beside a commit of its own. The Godot world ran in its container under Xvfb on the
CPU and a being saw through it, and the `gpu` mode's whole path (Xvfb, VirtualGL's EGL back
end, Godot's OpenGL through it, the view read back) ran with Mesa's software EGL device in
place of the GPU's: on the world PC only the device differs.

**The self-change gate's sandbox in the life's container** (the owner's narrow exception,
[deploy/container/README.md](../deploy/container/README.md)) was rehearsed on its own daemon,
the image's other layers built on a base with a stand-in for PyTorch (the gate needs none):
`tests/test_selfchange_container.py`, with `tests/test_selfchange.py` and
`tests/test_security_selfchange.py` run inside the life's container too (46 passed, none
skipped). Docker's default seccomp profile refused `unshare` (the gate fell back to
`propose` and said so); with `seccomp-life.json` the probe held, a one-line change was tested
contained and kept by itself, and every call `refused.py` tries was refused as under the
default. The way there found three things:

| Found | What happened | Now |
|---|---|---|
| The box could unmount what hides your files | the code ran as root of its own user namespace with every capability there; the covers are that namespace's own mounts, so `umount` revealed what they hid (on any machine, not only in containers) | it runs through `setpriv` with no capabilities; the probe tries it and fails closed (security-review.md, H3) |
| The sandbox did not start under util-linux 2.41 for the life's account | remounting the staging area read-only gave the tmpfs's options back, with an owner the namespace cannot name | a bind remount |
| A fresh `/proc` was refused ("mount too revealing") | the kernel lets a user namespace mount proc only where a `/proc` is fully visible; Docker's masks over `/proc` keep it from being so | `systempaths=unconfined` for the life's container, and `hbp-life` refuses each masked path instead |

AppArmor could not be rehearsed (this kernel has none): `hbp-life` compiles with Ubuntu
24.04's parser (4.0.1); the checklist below has what to check on the Spark.

**The GPU's mount over the life's `/proc`, and the gate container**
([deploy/container/README.md](../deploy/container/README.md), "The GPU") were rehearsed on a
daemon of their own the same way (a stand-in for PyTorch; no GPU, no NVIDIA toolkit), with
`tests/test_selfchange_container.py` (10 passed), and `tests/test_gate_container.py`,
`tests/test_selfchange.py` and `tests/test_security_selfchange.py` inside a life container
(59 passed) and `tests/test_gate_container.py` and `tests/test_security_selfchange.py` inside
a gate container as its own account (45 passed), none skipped (the stand-in for PyTorch
without `tests/conftest.py`, which sets PyTorch's threads). A file over the life's
`/proc/meminfo` stood in for NVIDIA's tmpfs over `/proc/driver/nvidia`: the life's own probe
said "... /proc/meminfo is mounted over it", the gate container's held, and the trial change
was tested there and kept by itself (`contained in the gate container`); `refused.py` refused
everything in both containers; the box in the gate container could not unmount or mount
anything, saw neither the stage, nor the image's code, nor its socket, and had no network, no
GPU device and no capabilities; the gate container's socket answered the life and refused its
own uid, the record's and root; stopped, the change waited for the owner. For CDI the daemon
read specs from a folder of its own (`--cdi-spec-dir`): a stand-in for `nvidia-ctk` wrote a
spec shaped like its output (device nodes from `/dev/null`, the driver's libraries as files,
its hooks `/bin/true`, a bind over `/proc/meminfo` for its `/proc/driver/nvidia` mounts, and
its `disable-device-node-modification` hook); with that spec as it was, the sandbox could not
mount its own `/proc`; with `./hbp`'s copy the life had the device and the libraries under
`runc`, its own sandbox held, and the change was kept, tested in its own container. The filter
was checked on a spec shaped like `nvidia-ctk cdi generate --format=json` on an arm64 machine
(`tests/cdi_nvidia_sample.json`, `tests/test_life_gpu.py`). Building it found four things:

| Found | What happened | Now |
|---|---|---|
| The stage could not be the gate's to read | the life writes with umask 077, and the kernel drops the setgid bit when an account that is not in a folder's group changes its mode, so a folder the life made readable to the gate's group stopped giving that group to what was made in it | the life stages in a child of its own with umask 027: folders are made 2750 under the setgid stage, files 0640, nothing's mode changed afterwards |
| Provisioning took the stage's setgid bit off | provisioning is root without `CAP_FSETID`, and the kernel drops the bit from a chmod by anyone outside the folder's group: the stage came out 0750 (a fresh volume had 2750 from the image, and the tests that skip provisioning did not see it) | the life, its owner, sets 2750 with the gate's group (`setpriv`); `./hbp check`'s "gate container" reads the stage's mode |
| A refusal read as "no answer" | the gate container refuses another account before reading anything and closes; a request sent after that met a broken pipe, and the client said no one answered (once, in the Docker test of who may ask) | the client reads the answer whatever sending did (a test delays the request) |
| A contained run's output had no end | `subprocess.run` kept all of it in memory, in the life (and would have in the gate container): a change whose tests print without end could fill it | each stream's last 1 MiB is kept (the gate container sends 256 KiB of each) |

**Joining the world as the owner.** The documented visit gave the client no token, so it
fell back to the admin token file in the checkout (`world/realistic/.admin-token`). In
containers the world's admin token is in the world PC's `~/.config/hbp/world-admin-token`,
and on the owner's own PC there is none: the world refused the join ("this world takes
known visitors only"). Now `./hbp up` on the Spark registers the owner once (role `owner`,
as the record's account) and writes their own join token to `~/.config/hbp/owner.token`
(0600), and `./hbp visit` runs the visit client with it, never with the admin token. Run
here without Docker: the registration with the participants command itself on a record
folder of the test's (`tests/test_hbp.py`: registered once, a missing token issued anew and
the old one refused), and `./hbp visit`'s own command line, headless with a short
`--quit-after`, against the Godot world (`tests/test_hbp_visit.py`: the owner let in under
their name, another token refused, the world with "Owner" in it). The same in the
containers is `tests/test_containers.py` (`test_up_registers_the_owner_once_...`), which
was not run here: the images were not built in this round.

## A fresh owner's first day, in containers (25 December 2026)

The rehearsals above were run by those who wrote the steps. This time a new owner went through
the first day exactly as README's "Start here" and [setup.md](setup.md)'s first-day
checklist say, on one machine (`./hbp setup all`), from `git clone` to `./hbp restore`, and
everything that failed, confused or was slow was fixed on the way. The machine: 4 cores and
15 GB shared with five other jobs (a training run among them, a load of 13 to 19 all day), no
GPU, Docker 29 on a daemon of its own (overlay2), Docker Hub reachable; PyTorch's own index,
NVIDIA's registry and Hugging Face not; PyPI only through a proxy that inspects TLS. It
restarted once in the middle of the day, and after that Debian's mirror did not resolve.
The owner was an ordinary account in the `docker` group (uid 1000), `./hbp` run as that
account, the settings in its own `~/.config/hbp`.

What a fresh owner saw at each step, and what changed (the commits on this branch):

| Step (as written) | What happened | Fixed |
|---|---|---|
| `git clone`, then `./hbp setup all` (first as root, the machine's own account) | It asked your name, "the anchors' other machine (name or address; Enter for none yet)" and "This Spark's name or address, as the GPU PC and phones reach it [vm]" (on one machine there is no GPU PC), then built. On a CPU machine the build takes PyTorch from PyTorch's own index; unreachable here, pip retried five times and docker's last words were `failed (1): docker build -f .../Dockerfile --build-arg BASE=python:3.13-slim-trixie ...`, nothing about what to do | a failed build says the usual causes and their options (`--torch-index pypi`, `--ca-file`, the network, the disk) and that the answers are kept; the questions say what the anchors' machine is (a NAS or another PC keeping the record's daily fingerprint) and, on one machine, ask for this machine's name on the home network |
| `./hbp setup all --torch-index pypi` (again) | it asked the anchors' machine again (an empty answer was taken for no answer), then `CERTIFICATE_VERIFY_FAILED` from the proxy | a question answered once, Enter included, is not asked again (an option changes it); `--ca-file` (in `./hbp setup --help`) was the way through the proxy |
| root, continued | `NOTE: the owner's tools would run as root` at the top, then the whole build, then provisioning stopped with `HBP_OWNER_UID is not set (./hbp setup)`, which it was (0). Under `sudo` from a checkout the owner cloned, git's refusal of another account's checkout came out as a Python traceback | a root owner is refused before the build, with what to do (`usermod -aG docker`, or `--owner-uid`); git's own words and what to do when it will not read the checkout |
| as the owner's own account: `./hbp setup all --torch-index pypi --ca-file ~/proxy-ca.pem` | three questions, six minutes (PyTorch from PyPI in 70 s), images of 6.6 and 7.0 GB, provisioning, then the pages' addresses, the anchors' key and `Next: ./hbp fetch, ./hbp up`. Clear | `Next` now names the enrolment between them (below), and the anchors' key comes with what to do with it when there is no anchors' machine yet |
| `./hbp fetch` | each model `FAILED: LocalEntryNotFoundError ... Name or service not known` and `2 of 2 could not be fetched; run this again to retry` (Hugging Face is not reachable here): clear. The world's asset download (third-party CC0 sites, then) tried every material for ten minutes and was stopped: the owner has since decided on no third-party assets, and `./hbp fetch` on the world role only registers the owner's own files (redone below on that code) | |
| `./hbp up` with the defaults (`spark-donor`, nothing fetched) | up in 38 s. The life stopped at its start (`Qwen/Qwen3.5-2B-Base is not in the local Hugging Face cache; fetch it once with python scripts/fetch_models.py ...`) and started again every few seconds, while `./hbp status` said `Up 10 seconds (healthy)`: the health check counted a life that had not begun as healthy | `./hbp status` ends with what keeps starting again, is unhealthy or stopped with an error, with its last lines (a service stopped on purpose is listed apart); the life is "starting", then "unhealthy", until it has begun; in the containers a missing model names `./hbp fetch` on the host; `./hbp up` says to look at `./hbp status` in a minute |
| the CPU's way: `./hbp setup all --preset cpu --modalities text,scene --asr-args=--stand-in --life-args "..."` | nothing in the docs said how to run the first day without a GPU (the earlier rehearsal's flags were in a test). Setting up again to change a setting rebuilt every image, the world's whole image too, which could no longer reach Debian's mirror: the change could not be made | setup.md, "Without a GPU: the first day rehearsed on one machine"; setup again builds only what is missing (or when `--dirty`, `--base`, `--torch-index` say to), and says `Next: ./hbp up` |
| `./hbp up`, then `./hbp check` | 21 s; the check took a minute. The host's part ended `All green.` just above system_check's `3 red: fix them before the life starts`; in a pipe the two parts came out in the wrong order; `life's page: Connection refused` was red with no fix, because the life was growing up and its page opens only in real time; the disk was red with the accounts' fix (`--checkpoint`); the daily anchor red with the right fix (there is no anchors' machine) | one verdict at the end; ./hbp's lines flushed before a command's own; while the life grows up the check says so (a skip, with its accelerated day) and does not ask for its page; in the containers a full disk names Docker's disk |
| enrol (step 7) | the checklist started the life on the Spark at step 3 and enrolled its owner at step 7 "before its first day": by then it was living its infancy. Enrolling before the first `./hbp up` works (setup's provisioning made the life's clone), as a separate project showed: `Enrolled Kari Nordmann as its person ...`, then a voice print hint naming `python -m brain.regionparallel host`, which the owner cannot run in the containers, and `Start it again: ./hbp up` for a life that had not run | README and the checklist enrol before the first `./hbp up` (and say what happens later); in the life's container the hint names `./hbp pair gpu-pc` and `./hbp setup gpu --join`; enrol says `Then: ./hbp up` when nothing ran |
| `./hbp participants add Anna --role researcher --consent-version 1 ...` | registered as R01, but the record's own words for the accounts' setup followed: `Their join token: /srv/hbp/research/join/R01.token ... give them the file ... copy that to the world PC`, a path inside a volume, beside ./hbp's `The world's visitors file is up to date` | in a container the registry names `./hbp participants handover` (and `./hbp visitors` after a withdrawal) |
| `./hbp participants consent R01 ...`, `handover R01 ~/hbp-handover` | both clear; the handover's folder 0700, its two files 0600. It said to give them, not how the researcher then visits | it prints the researcher's `./hbp visit` line, with their name, this world and the research API |
| `./hbp visit --headless -- --quit-after 20` | Godot fetched the first time (checksum verified), joined as Owner with the owner's join token, quit: 23 s. It also printed get_godot.py's `Run the world: ... -- --server` (not the visitor's business) and, headless, `microphone ready: hold V to speak` | the fetch prints Godot's lines without the world's command; `--headless` asks for no microphone and no voices |
| its infancy: `./hbp logs life -f` | two accelerated days of 2 steps of one being (setup.md's 200 of four would not end on this CPU): 162 and 141 s a step, the day's two steps in five minutes. Then its compressed night, given 0.2 minutes: consolidate, practice, connect and tune in seconds, and **improve for 69 minutes**: the improve phase measures every domain first (eight families of 24 questions, `brain/eval/improvement.py`'s survey) and only then looks at its budget, which the night had long spent. `day 1 done in 4423 s`. With a second night as long ahead, the infancy was shrunk to the day it had lived (`--accelerated-days 1`, set up again, `./hbp up`) | not fixed here (the brain's own night): reported. Also seen: the night's row in the record was lost, `RecorderUnavailable: the record's writer ... stopped answering (BrokenPipeError)`, because the writer closes a connection idle for an hour (`IDLE_SECONDS`) and the life's client drops the request whose send found it closed instead of connecting again and sending it once more (`brain/research/recorder.py`, `_exchange`): reported to the record's owner, whose file it is |
| `./hbp enrol --voice me.wav` (a synthetic 20 s voice) | the life stopped (it saves itself), `Enrolled Kari Nordmann as its person ... its bond with you starts warm`, 8 views of the voice, recognised by its signature (+4.0), no voice print (no feature host), `Start it again: ./hbp up`, in 25 s | (the hint's wording, above) |
| in the world: `talk` (the owner's own join token, standing beside it, as walking up does), then `./hbp visit` | "hello": it answered, in the tiny brain's noise. "your name is Nova" said while it was still answering was not heard; said again 90 s later it was: `[name] Owner named it Nova.`, kept in `life.pt.identity.json` and in the world. Typed on its page (`POST /api/say` with the page token, what `/mind` sends): a reply; without the token, 401 | |
| `./hbp visit vm --name Anna --token DIR/R01.token --research http://vm:8080 --headless -- --research-begin ...` (a PC with only the repository: no settings) | joined as Anna, `session ... begun`; its lines carried `[color=#56b4e9]` markup | the visit client's terminal lines without the talk log's markup |
| the welfare pause: pain held at 0.9 for 50 s with the admin `needs` message | `[welfare] pain at or above 0.60 for 31 s (now 0.79); ended s-...`; her next begin refused with the reason, which named `python -m brain.research.recorder resume` "on the Spark", not the owner's command | in the containers the pause names `./hbp resume --reason TEXT` |
| `./hbp resume --reason "..."` | `resumed: research sessions may begin again`; her next begin worked | |
| `./hbp participants withdraw R01` (life running) | refused: stop it first, with the command | |
| `./hbp compose stop life coordinator`, `withdraw R01 --dry-run`, then `withdraw R01` (type R01) | the dry run counted 2 record rows and 2 sessions; the withdrawal did both passes, then printed `The visitors file was not written ([Errno 30] Read-only file system ...)` with the accounts' commands, then `Then: ./hbp visitors ...` | ./hbp writes the visitors file again itself, as the record's account, and sends it on; the registry no longer prints the error or asks to copy files in the containers |
| `./hbp visitors`, `./hbp up`, `./hbp as-life python -m brain.research.fork deposit`; Anna visits again | her join refused: `Anna withdrew from the research and was forgotten ...` | |
| `./hbp update` with a small owner commit (`notes/first-day.md`), after a `git pull` | twice blocked by the machine: once by its default bridge, removed by another job's daemon (`adding interface ... to bridge docker0 failed`), then by Debian's mirror, which no longer resolved, at the world image's packages. The first had already given the new hbp image its name: the next `./hbp up` would have moved the writer and the pages onto it with the life's clone not merged. Every update rebuilt the whole world image (packages, VirtualGL, Godot) for a commit | builds are all or none (`-next` tags, named only when every image built; the second blocked update changed nothing); the world's image is built on the hbp image's code-free stage, so a commit rebuilds only the code; `./hbp up`, `fetch` and `status` say when the images hold an older commit than the checkout |
| the life's part of the update, by hand, as `./hbp update` runs it (`./hbp build --role spark`, stop, `as-life git log`, `as-life git pull --no-rebase /opt/hbp/code main`, `./hbp up`) | the owner's commit merged into the life's clone; the life started again on it, its name kept | |
| `./hbp fetch` again, on the merged code (no third-party assets) | the world's part: `Your own files in /srv/hbp/world-assets: None: the house is drawn as the project draws it`, nothing downloaded. The Spark's part with the tiny brain stops with a usage error (`fetch_models.py: error: give --role, model names, or --tokenizer NAME`, though `--role spark` was given: the cpu preset has no teacher and no donor, so nothing is to be fetched); the GPU PC's part on one machine asked for the teacher too (Qwen3.5-9B) though no teacher host was set up. Again on the newest merge (a growable brain, the gateway on its own PC; the hbp image built again, `./hbp build --role spark`): the same usage error, the teacher no longer asked for, the gateway's images pulled | the usage error reported to the owner of `fetch_models.py` |
| `./hbp check` in real time, piped | in order; the page refuses without its token and opens with it; one verdict at the end; red: the stopped ASR host (stopped here to save memory), the disk (14 GB free: Docker's to free), the daily anchor (no anchors' machine) | |
| `./hbp backup ~/backups` | 31 s: every container stopped, ten archives (174 MB, the life's home most of it), the running ones started again | (a second backup the same day, the archives the owner's: above) |
| `./hbp restore ~/backups/hbp-2026-12-25` | stopped everything, then refused (`hbp_life-home is not empty: --force replaces it`), leaving it all stopped | restore looks first and refuses before it stops anything; volumes it makes carry compose's labels (made without them, every `up` warns that they were "not created by Docker Compose") |
| `./hbp restore ... --force`, `./hbp up` | restored in 19 s; the life came back as Nova, the chain intact (1573 rows), the registry with R01 forgotten | |

**The way through, on a machine without a GPU, as it stands now** (setup.md, "Without a GPU"):
`./hbp setup all --preset cpu --modalities text,scene --asr-args=--stand-in --life-args "..."`
(three questions), `./hbp fetch --books small --only-books` (a few books for its nights: without them
they stop with "no ordinary text under corpora"), `./hbp enrol --voice me.wav`, `./hbp up`, `./hbp check`,
`./hbp visit`.
The owner's account needs nothing but the `docker` group; `./hbp` refuses to run the owner's
tools as root, and says how not to.

**What only the real machines can show.** A GPU, and with it the images' CUDA path, CDI and
NVIDIA's runtime; the NGC base; arm64 (the Spark builds its own image); AppArmor's `hbp-life`
loaded (this kernel has none); the models: `./hbp fetch` from Hugging Face (not reachable
here), the donor's inherited language, the teacher, DINOv2 and Whisper on the GPU PC, the
owner's voice print (WavLM on a feature host: here the voice was enrolled by its signature,
as the script says it does without one); the real infancy (two days of 200 steps of four
beings, an hour or two on the Spark by the estimate) and how long its accelerated nights take
there; the Godot world rendering the being's eyes on a GPU through VirtualGL; a visit with a
window, a microphone and voices, and the ASR host turning speech into words; the people's
models on phones; an anchors' machine on the home network; a home network itself (here the
door saw `vm`, 127.0.0.1); the disk a life needs (the check's ~60 GB: this machine had 18
free); and a build on a network that reaches Debian's mirrors throughout (here they stopped
resolving after the machine restarted, so the world's image could not be rebuilt).

**Tests.** The logic of each fix is in `tests/test_hbp.py` (a fake Docker: what setup asks once,
the build's hint and its all-or-none tags, the root owner, git's refusal, status's unwell and
stopped services, the life's health before it begins, check's growing-up row and its one
verdict, enrolment's next step, the handover's visit line, backup beside backup, restore's
settings and its refusal before it stops anything, the images' commit, the withdrawal's
visitors file, the registry's words in a container), with `tests/test_hub.py`,
`tests/test_voiceprint.py`, `tests/test_system_check.py`, `tests/test_rehearsal.py` and
`tests/test_hbp_visit.py` (Godot 4.4.1). The run itself is this page: it was a person's first
day, not a test, and `tests/test_containers.py` was not run again.

## Two machines and a core shard, in containers (25–26 December 2026)

Two changes had landed since the first day above and neither had run as a whole stack: the
wiring audit ([wiring.md](wiring.md): no coordinator container, sight on by default, the
feature port opened once, books fetched for the nights, consultants embodied, enrolment
starting the door) and core shards (the life's nights across extra machines: `./hbp add
--roles core`, a macvlan core link, `./hbp grow` across machines). Both were run here as an
owner would, on one 4-core box with 15 GB and no GPU, with two machines simulated:

* **"spark"**: `./hbp setup all` (the life, the record, its pages, the world, a feature host,
  the gateway) in a network namespace of its own on a "home network" (a bridge with a router
  address, 192.168.77.0/24, NAT out), with its own Docker daemon (its own data root,
  `--iptables=false`, the machine's own NAT rule), its own clone and its own `~/.config/hbp`;
* **"shard1"**: the same again, set up only by `./hbp add --join ... --roles core`, joined to
  the Spark by a direct cable: a veth pair between the two namespaces (the Spark's
  `enP2p1s0f1np1`, the shard's `cable0`, 192.168.100.0/24, the machines at .1 and .2);
* **a phone** on the home network with an aux brain (a stand-in for `llama-server` and
  the worker `./hbp pair phone` names).

The owner was an ordinary account (uid 1000) in the group of each daemon's socket, as before.

**What stood in for what.**

| The real thing | Here | Why |
|---|---|---|
| `python:3.13-slim-trixie` and Debian's mirrors | `--base` an image of Ubuntu 25.10 with its Python 3.13 and apt (`./hbp setup` takes `--base`) | Debian's mirrors are refused by this box's network; Ubuntu's archive is not |
| PyTorch's index, Hugging Face, Gutenberg | `--torch-index pypi`; the models fail cleanly; the nights' books: the project's own docs copied into the life's `corpora/text` (`./hbp as-life`) | not reachable from here |
| a GPU, DINOv2, Whisper, WavLM | CPU images; the tiny brain (`--preset cpu`) with borrowed senses and stand-in encoders (`--life-args "--set senses=pretrained --set vision_encoder=stand-in:32 --set hearing_encoder=stand-in:32 --set speaker_encoder=stand-in:32"`), so the feature port and a feature host (`./hbp pair gpu-pc`, `./hbp setup all --join CODE --hosts features,asr`) are the real path | no GPU, no weights |
| the shard's card | a stand-in `nvidia-smi` saying 32 GB (so `./hbp add --join` offers `core`), and CPU images (`./hbp setup gpu --cpu`) | no GPU |
| the Spark's 128 GB | a 128 GB `/proc/meminfo` over the life's (a compose file of the rehearsal's, applied after each `./hbp up`) | on 15 GB the Spark's plan (its system, containers, runtime and page cache, 21 GB, and the gate container's 16 GB) leaves no room to grow: `./hbp grow --plan` says "nothing to grow", as it should on such a machine. With it the life's own sandbox no longer holds (its `/proc` is not fully visible) and the gate container takes the gate's runs, as with NVIDIA's mount |
| the direct cable | a veth pair; the life's and the shard's macvlan networks on its two ends | one box |
| a night at 01:00 | `--window` a few minutes ahead, `--night-minutes 4` (and `--core-wait 30` once) | |
| a visit with a window and a voice | `./hbp visit --headless` with Godot 4.4.1, and a scripted visitor with the owner's join token standing beside the being (the being was across the house from the door) | no display, no microphone |

**Step by step, as written** (each time is the command's own):

| Step | What happened | Fixed |
|---|---|---|
| `./hbp setup all --torch-index pypi --ca-file ... --base ... --preset cpu --asr-args=--stand-in --life-args "..."` | three questions, 146 s, images of 6.6 and 7.0 GB; `Next:` named fetch, enrol, up | |
| `./hbp fetch` | 148 s: "Nothing to fetch for --role spark --preset cpu" (the usage error of the first day is gone); the books: three Gutenberg mirrors, five tries each, two minutes, "Failed: text"; the GPU PC's part on one machine fetched the encoders the tiny brain does not use, and failed cleanly; nginx and SearXNG pulled. It does not say that without books its nights cannot consolidate | `./hbp fetch` ends with whether its nights have books (`fetch_corpora.py --books`, as the life, on its corpora): none is a `WARNING` saying the nights cannot consolidate without them and how to fix it (`./hbp fetch` again, or books of your own through `./hbp as-life`); `./hbp check` on the Spark has the same red line, `its nights' books` (`test_hbp`) |
| `./hbp pair gpu-pc` | it printed `python -m brain.distributed worker --join CODE` and a bare `revoke gpu-pc`: not how a containers owner joins a GPU PC | in a container it names `./hbp setup gpu --join CODE` (or `./hbp add --join`), the worker line for a phone, and `./hbp as-life ... revoke` |
| `./hbp enrol --voice me.wav` (a synthetic 20 s voice) | 64 s; the door started first; "Enrolled Kari Nordmann ... its bond with you starts warm"; no voice print: on one machine the feature host is the GPU role's and starts only with `./hbp up` (it says so, and to enrol again) | not fixed (on separate machines the GPU PC is up first) |
| `./hbp up` | 12 s. The infancy **paused for ever**: "Training paused: no connected host serves vision, hearing". A feature host started without `--media` (as `./hbp` starts the GPU PC's unless the owner gives one) served the speaker model alone and refused vision and hearing ("no media corpus"), though the life sends its world's frames and sound itself | a raw-only pool (the life, `talk.py`, `live.py`) says so, and the host serves it every sense; corpus windows are still refused per shard (`tests/test_feature_servers.py`) |
| its infancy (`--accelerated-days 1 --day-steps 2 --beings 1 --accelerated-night-minutes 0.2`) | after the fix: `gpu-pc serves hearing, speaker, vision`; two steps (5 s a step) and the compressed night in 18 s; improve stopped at its survey's deadline (0.1 min, against 69 minutes on the first day). Then real time, without the line README and setup.md say to wait for (`living in real time (...)`): it came only after a restart | said when the infancy ends in the same run (`tests/test_growing_up.py`) |
| `./hbp check` | 32 s (about 100 s with a core shard: the core door waits for its knock and measures the link). The life's device rows said "senses are grown here" of a life with borrowed senses: they took the preset, not the life's own `--set` | they take the life's `--set` too (`test_wiring`) |
| `./hbp status` | the feature host serving every sense was "gpu-pc  not connected  nothing yet": it connects to the feature port, not the coordinator | the life's feature pool writes which hosts serve it (`features.json`), and `./hbp status` shows "connected ... feature host: serves hearing, speaker, vision" |
| `./hbp visit --headless` | 25 s: Godot joined as Owner with the owner's join token. `--say "hello"` from the door was not heard (the being was across the house); standing beside it, it answered (the tiny brain's noise); "your name is Nova" was taken at once: `[name] Owner named it Nova.` | |
| a phone: `./hbp pair phone --address 192.168.77.10`, the worker with `--aux phone=llamacpp:...` on the home network | on one machine the join code otherwise carries the life's internal address, which a phone cannot reach. Connected through the door; at the life's next turn its Mind took it up ("remote:phone:aux:phone: as phone/phone"), P(consult) 0.17, and three consults reached the phone's server | on one machine without `--address` a phone (any device but the GPU role's `gpu-pc` beside the life) gets this machine's address on the home network (setup's, else its default route's) and is told which; none found, it refuses and asks for `--address`, saying why; `./hbp add` on one machine likewise (`test_hbp_machines`) |
| on the Spark: `./hbp add shard1 --roles core --core-link 192.168.100.0/24 --core-iface enP2p1s0f1np1 --core-address 192.168.100.11`, then `./hbp up` | 1 s and 7 s: the line for the shard, with an address for it (.12); the life on the core link (`hbp_core`, macvlan on the cable) with `--core-shard shard1 --core-link ... --core-address ...` on its command line. It printed two `./hbp add --join` lines, the first without the core options (which fails as it should) | one line, with the core link's options and every role asked (`test_hbp_machines`) |
| on the shard: `./hbp add --join CODE --roles core --core-spark ... --core-link ... --core-address 192.168.100.12 --core-iface cable0` | 13 s: Debian's mirror refused, and the build's advice was `--ca-file`, which `./hbp add` did not take; the owner had to know to run `./hbp setup gpu` instead (here `--cpu --torch-index pypi --ca-file ... --base ...`, 111 s) | `./hbp add` takes `--ca-file`, `--torch-index`, `--base` and passes them on |
| `./hbp up` on the shard | "could not select device driver nvidia": the core shard asked for a GPU whatever the images | its GPU is `compose.core-shard-gpu.yaml`, added with GPU images only (`test_wiring`, `test_compose_files`) |
| `./hbp check` on both | the shard first: FAIL "not authenticated" (it waits at the Spark's door until the Spark's check or a night admits it); the Spark: "life's network: hbp_core, hbp_life: NOT internal" (the macvlan had a gateway, the link's first address); then `core link to shard1: reachable / authenticated / speed 15.35 Gb/s`; the shard after it: green | the shard notes "not admitted yet" and names the Spark's check; both core networks are internal (no gateway; still on the cable, checked with a macvlan on the veth), and the check counts the core link as the life's own |
| `./hbp grow --plan`, `./hbp grow` | 32–50 s each. With the 128 GB stand-in: 2 → 48 workspace layers × 3,072 units, 52 steps over 52 nights, cut "layers 0-40 on this Spark; layers 41-47 on shard1"; asked | |
| a night across the shard | `[core] admitted shard1 on the core link`, `across this Spark and shard1: layers 0-0 on this Spark; layers 1-1 on shard1`; every phase ran (relive through the pipeline); tune: `[growth] I grew, as my owner asked: its workspace grew from 2 to 3 layers`, `[core] cut again: layers 0-1 on this machine; layers 2-2 on shard1`; saved; `the living brain grew: 3 workspace layers`. The record: a `core` row (`decision: pipeline`, the stages), a `growth` row (`deepen`, `where: the last core shard`, `by: the owner`), the `report` with `saved: true`. The checkpoint: its sidecar `transformer_layers: 3`, workspace layers 0–2, layer 2's output projections zero (the deepening keeps what it computes) | |
| the shard killed mid-night (its process, in relive) | `relive: core shard shard1 (rank 1) stopped answering: ... Connection closed by peer ... — the night is abandoned`; every later phase skipped; nothing saved (the checkpoint's time unchanged); the record's `report`: `saved: false`, `abandoned: relive`, `lost: ...`. Each skipped phase's line repeats gloo's whole message | said once, plainly, in the report and the record (`shard1 was lost during relive: it stopped answering (Connection closed by peer ...)`); the later phases say only `skipped: the night was abandoned in relive`; the error in full is in the log once (`test_night`, `test_core_night`) |
| the next night, the shard down | `[core] shard1 did not come: tonight it trains on this Spark alone, which holds it`; the owner's next step taken on the Spark alone (3 → 4 layers); saved | |
| the code writer's merge: `./hbp setup all --no-code-writer`, `./hbp update` on both | 3 s, 92 s and 36 s; the shard's `./hbp up` and `update` spoke of "the life's clone", which a shard has not; `./hbp check` said nothing of the code writer | the clone named only where the life is; `./hbp check` notes "code writer: off: its nights change no code ..." with the line that turns it on |
| `./hbp check` on the Spark during a night across the shard | FAIL "core link to shard1: not reachable / not authenticated; it did not knock within 20 s (is its core-shard service up, and the cable?)": the night closes the core door once its shards are in, and they knock again when it ends | a night across machines says when it ended; until then the check notes "it is training tonight's night with this Spark ...: it knocks again when the night ends" (seen again on the running stack) |
| a night across the shard on the merged stack | 5 → 6 layers, cut again, saved. Restarting the life inside its night window (`./hbp update`, `./hbp backup`, `./hbp restore`) put it to bed again: another night, and another of the owner's steps | one night a night ([night.md](night.md)): each night writes `<checkpoint>.night.json` as it begins, as each phase starts and when it ends, and the record's writer keeps the newest real night that reported; started again inside the window after a night that ended, or one stopped in the middle, the life rests in bed until the window closes (no phase, no growth step, no second report, the welfare pause not lifted again); an interrupted night is reported once; only a night stopped before any phase began starts again; `night.py` the same. Found with it: the owner's step was not saved on a night that kept nothing else (it counts as a change now) (`test_night`, `test_research_capture`, `test_security_welfare_pause`, `test_growth_owner`) |
| `./hbp backup ~/backups`, `./hbp restore` (refused), `--force`, `./hbp up` | 21 s, 1.1 GB; the refusal before anything stopped; 24 s: Nova, six workspace layers, the record's chain intact | |

**The wiring audit's claims, on the running stack.**

* *The life's own process holds the coordinator's port and the feature port*: in the life's
  network namespace, `ss -ltnp` showed `0.0.0.0:47475`, `0.0.0.0:47476` and `0.0.0.0:8080`,
  all `python` pid 5748, which was `python run_life.py --world ws://world:8800 ... --preset
  cpu --modalities text,hearing,vision,scene ...`; no coordinator container
  (`docker ps`: asr, door, features, gate, gateway, life, page, record-jobs, searxng,
  web-names, web-net, world, writer). Its log: `Coordinator for remote models on
  0.0.0.0:47475 · 3 device(s) enrolled`. Its teacher: none (`Teacher: no teacher`, the tiny
  preset has none), so "uses its teacher" was not testable here.
* *Consultants are reached*: `/api/mind` `choosing.consultants: ["phone/phone"]`, the log
  `remote:phone:aux:phone: as phone/phone, its device is connected`, and the phone's server
  logged `POST /completion {"prompt": "You are being consulted by a developing mind ..."}`
  three times while the owner asked questions.
* *The feature port is open after the infancy*: the same pid held 47476 in real time, the
  feature host's log said `serving hearing, speaker, vision` and never reconnected, and
  `/api/mind` showed `visual_cortex` active (0.46). (Before the fix above, the port was open
  and nothing served it.)
* *`./hbp check`'s device rows are real*: they run in the life's container
  (`[ OK ] aux brains phone/phone`, `[WARN] feature hosts the feature port 47476 is held`);
  they said "senses are grown here" of a life with borrowed senses until they took its `--set`.
* *The record's writer follows the life's night window*: with `--window 00:32-02:32`,
  `compose.env` and the writer's environment both had `HBP_NIGHT_WINDOW=00:32-02:32`.
* *Sight is on*: `--modalities text,hearing,vision,scene` on the life's command line, set by
  `./hbp setup` with no `--modalities`.
* *Enrolment starts the door*: `./hbp enrol` before the first `./hbp up` started it (and
  then waited for a feature host on the feature port).

**What only the real machines can show.** NCCL between two Sparks and on a 200 Gb/s cable
(here gloo on a veth pair, 11–15 Gb/s); a macvlan on a real NIC and a switchless cable; the
real memory a night takes against the plan (here a 128 GB `/proc/meminfo` over a 15 GB box,
and a 17M brain); the GPU images, CDI and NVIDIA's runtime on the shard
(`compose.core-shard-gpu.yaml` was rendered, not run); the models: DINOv2, Whisper and the
speaker model on a GPU PC, a teacher, the books; how long a night across machines takes with
a real brain; Debian's mirrors and PyTorch's index in the build; a visit with a window and a
microphone. Everything else here was the deployed path: `./hbp` from each machine's clone,
the images built there, the containers, the record, the door, the core link.

**Tests.** `tests/test_feature_servers.py` (a host without a corpus serves a life, and says
so in `features.json`), `tests/test_hbp_machines.py` (`./hbp add`'s build options, CPU
shards, the life's networks with a core link, a shard not admitted yet, `./hbp status` for a
feature host and a core shard, the pair hint, the code writer off, update's words, the GPU
plan of a shard alone), `tests/test_wiring.py` (the core link internal, CPU shards, the
device checks' `--set`), `tests/test_growing_up.py` (the real-time line),
`tests/test_core_pipeline.py` (a check during a night across the shards). The run itself is
this section; `tests/test_containers.py` was not run.

**Fixed after it** (the five "not fixed" above): a restart inside the night window sleeps no
second night (`tests/test_night.py`, `tests/test_research_capture.py`: a life restarted after
its night rests until morning with no growth step or report, one stopped mid-night is
reported once and rests, the next night trains; `tests/test_security_welfare_pause.py`: the
writer's `lived_night`); `./hbp fetch` and `./hbp check` say when the nights have no books
(`tests/test_hbp.py`); a phone paired on one machine gets an address it can reach
(`tests/test_hbp_machines.py`); one `--join` line for a core shard (the same); a lost shard
said once (`tests/test_night.py`, `tests/test_core_night.py`). These were not run again on the
two-machine stack.

## What stood in for what

The rest of this page is the accounts' rehearsal of 24 December 2026.


| The real thing | Here | Why |
|---|---|---|
| systemd starting the units | `runuser -u <account> --` on each installed unit's `ExecStart`, through a small runner that reads `/etc/systemd/system/<unit>` as `accounts.sh` installed it: `User`, `Group`, `SupplementaryGroups`, `UMask`, `Environment`, `EnvironmentFile`, `WorkingDirectory`, `ExecCondition`, the runtime, state and cache folders, `${VAR}` as one word and `$VAR` split; `DynamicUser` as an unnamed uid (61990) in `hbp-research` (`setpriv`) | systemd is not PID 1 in this container. **Not applied**: `ProtectSystem`, `ProtectHome`, `InaccessiblePaths`, `ReadWritePaths`, `PrivateTmp`, `PrivateNetwork`, `IPAddressDeny/Allow`, `NoNewPrivileges`, capability and syscall filters, `Restart`. Every boundary below therefore held by file modes and the services' own checks alone; the sandbox is a second wall not tested here |
| the DGX Spark, the world PC, the GPU PC, the researcher's PC, the anchors' other machine | one box: the owner `rehearsal-owner` (sudo, as an owner has), the researcher `rehearsal-anna` (no group, only her two files), the anchor log's account `hbp-anchor`; the world PC and the GPU PC were the owner's account with a second checkout (`~/worldpc/human-brain-project`) | one machine |
| `/srv/hbp` | a bind mount of a scratch folder | the scratch folder's parents are 0700 root: no service account could reach a path under it |
| a GPU, the models | `--preset cpu` (17M), no downloads: `fetch_models.py` and `fetch_corpora.py` not run; the test suite's synthetic books (`tests/synthetic.py`, `write_books`) as `corpora/text` | no GPU, no network for weights |
| the ASR host on the GPU PC | `python -m world.asr_host --port 8300 --device cpu --stand-in` | no Whisper weights |
| the Godot world with a display | `godot --headless ... -- --server ...` (Godot 4.4.1), the house as the project draws it | no display; no vision modality, so no frames were needed |
| the house's SearXNG (`deploy/searxng/install.sh`) | a stand-in answering `/search?format=json` on `/run/hbp-searxng/searxng.sock` (0660, group `hbp-web`, folder 0750) that logs what it is asked | `install.sh` clones SearXNG and installs compilers from the internet |
| sshd on the anchors' machine | an `ssh` stand-in on the record account's `PATH` that runs exactly the forced command (`sudo -n -u hbp-anchor SSH_ORIGINAL_COMMAND=<verb> /home/hbp-anchor/anchor-append.sh`, standard input passed through), allowed by one sudoers line | no sshd and no ssh client in the container. The script itself, its refusals and the append-only log were real |
| `ssh-keygen` (openssh-client) | an ed25519 key in OpenSSH format made as `hbp-record` with Python's `cryptography` | not installed here |
| a researcher's visit with a microphone | the scripted Godot visit (`--research-begin ... --research-end-after`, headless) and `world.visitor.Visitor` with her join token for typed lines | no window, no microphone |
| a night at 01:00 | `--window 19:48-21:48 --night-minutes 3` in `LIFE_ARGS` for one restart | the rehearsal ran in the evening |

## Step by step

Commands are the guides', with `spark`/`worldpc`/`gpu-pc` replaced by `127.0.0.1` (or the
single-label name of this box). "Fixed" names the commit on this branch.

### 1. Every machine: clone, venv

`git clone <this repository> ~/human-brain-project`, `python3.13 -m venv .venv`, `pip install -r requirements.txt`.
The venvs were made `--system-site-packages` (no downloads). The owner's clone of a
repository another account owns needed `safe.directory` in the owner's `~/.gitconfig`: an
artefact of cloning from this box, not from the project's remote.

### 2. The world PC (setup-without-containers.md, step 1)

| Command | Result |
|---|---|
| `python -m world.library serve --root ~/library --port 8810 &` | serves; its start line was not in its log until it stopped (stdout not a terminal). Harmless by hand; in units the same buffering hid every service's log, fixed below |
| `python -m world.asr_host --port 8300 --device cpu --stand-in` | "Speech to words at http://0.0.0.0:8300/v1/audio/transcriptions (home network only ...)" |
| `$GODOT --headless --path world/realistic -- --server --port 8800 --quality high --library http://127.0.0.1:8810 --asr http://127.0.0.1:8300/v1` | prints where the admin and being tokens are (0600), the visitors file, the ASR address, "ready" |
| `system_check.py --role world --world ws://127.0.0.1:8800 --admin-token-file ... --being-token-file ... --asr ...` | all green but `godot` (`GODOT_BIN` unset: `get_godot.py` was not run) and `assets` (then a warning for a house without downloaded files; the house's own look is green now). It said **"the life's token opens it"** of the admin token: wrong since the life holds only its being token (H5). **Fixed** (a0dd363), and setup.md's sentence too |
| copy `.admin-token`, `.being-token` to `~/.config/hbp/world-*-token`, `chmod 600` | done |

### 3. The Spark, single-user part (setup-without-containers.md, step 4)

`scripts/preflight.py --preset cpu --modalities text,hearing,vision,scene --corpora corpora`: CUDA,
disk (29 GiB free) and the corpora red, as expected here. The single-user life was not
started: step 5 replaces it.

### 4. The life's own account (setup-without-containers.md, step 5)

`sudo mkdir -p /srv/hbp && sudo chown $USER: /srv/hbp`, `git clone ~/human-brain-project /srv/hbp/code`, the venv, then
`sudo deploy/accounts.sh --owner $USER --from ~/human-brain-project --install-units`
(after `--dry-run`, which read well but for one joined line).

| Try | What happened | Fixed |
|---|---|---|
| 1 | `useradd: invalid comment 'Human Brain Project: the life'`, exit 3: `useradd` refuses `:` in a comment, so the script stopped at its first account **on every machine** | c292a6e: "Human Brain Project (the life)", and the same in `searxng/install.sh` |
| 2 | `fatal: detected dubious ownership in repository at '/srv/hbp/code/.git'`: the life's clone of the owner's checkout. Ubuntu 24.04's git (2.43.0-1ubuntu7.5, with the 2.45.1 fixes) refuses a local clone of another account's repository, and `-c safe.directory=...` on the command line does not reach the side that reads it. The documented `sudo -u hbp-life git ... -c safe.directory=/srv/hbp/code pull` failed the same way | af95577: `accounts.sh` lists `/srv/hbp/code/.git` as trusted in `hbp-life`'s own `~/.gitconfig`; setup.md and operations.md drop the `-c` |
| 3 | no `ssh-keygen` here: under `set -e` the script died at the anchor key; and `systemctl daemon-reload` fails where systemd is not running | c292a6e: both said in a NOTE, the rest done. Its closing advice had lost a line break (a `\` at a line's end in its here-document) |
| 3 | exit 0 | |

Modes after it, all as promised: `/srv/hbp/research` `hbp-record:hbp-research` 2750, its
files 0640, `join/` 0700 and its tokens 0600; `/srv/hbp/record` 0750, `.ssh` 0700;
`/srv/hbp/life` 0750 `hbp-life`, its clone's `research/`, `checkpoints/`, `workspace/` 0700,
`research/.token` and `.page-token` 0600; its `~/.config/hbp` 0700 holding
`world-being-token` (0600) and no admin token; `/etc/hbp/life.env` `root:hbp-life` 0640;
`web-gateway.toml`, `web-blocklist.txt`, `web-names.txt` `root:hbp-web` 0640; the owner's
`~/.config/hbp` 0700 with `page-token` 0600; the owner in `hbp-research`, `hbp-life` not.
`/etc/hbp/record.env` was 0644, readable by the life's account outside its units: **fixed**
(6380488), `root:hbp-research` 0640.

`sudoedit /etc/hbp/life.env`: `WORLD=ws://127.0.0.1:8800`, `LIFE_ARGS=--preset cpu ...
--accelerated-days 1 --day-steps 2 --accelerated-night-minutes 0.2` (its infancy shrunk).
`sudoedit /etc/hbp/record.env`: `ANCHOR_TARGETS=--ssh hbp-anchor@anchors`.

### 5. The units

Started in the order `accounts.sh` prints: `hbp-record` (as `hbp-record`, `/run/hbp-record/record.sock`
0666 in a 0755 folder: "writing /srv/hbp/research (shared with its readers' group) for
uid(s) [996] (the life) and [30033] (the owner)"), `hbp-coordinator`, `hbp-life`,
`hbp-research-page` (unnamed uid in `hbp-research`), `hbp-web-names` (oneshot), and
`hbp-web-gateway` (as `hbp-web`).

* **Empty logs.** The research page's "Research page on port 8090" and the coordinator's
  lines never reached their logs while they ran: stdout to a file or to the journal is not
  a terminal, and Python holds lines back by the 8 KB. `journalctl -u hbp-life -f` would
  have shown the life in bursts. **Fixed** (a0dd363): every Python unit, user and system,
  and the cron entries set `PYTHONUNBUFFERED=1`.
* **The life's page answered on 127.0.0.1 only** ("Interface: http://127.0.0.1:8080"):
  `live_in_world`'s `--host` defaults to loopback and no `life.env` gave another. Researchers'
  PCs, the visit client's `--research http://spark:8080` and the owner's browser could not
  have reached it. **Fixed** (a0dd363): `--host 0.0.0.0` in both `life.env` examples and in
  setup.md; the page itself still refuses every peer off the home network (probed below).
* The life grew up (one accelerated day, 54 s), moved into the Godot world over the
  network ("living in real time"), recorded through the writer, and its computer reached
  the gateway's socket.

### 6. Its computer (setup-without-containers.md, step 6; computer.md)

`python -m world.web_gateway search "how do clouds form"` as the owner: results from the
stand-in, `safesearch=2` sent, the blocklisted result dropped. `system_check` later: "web
gateway", "web: private", "searxng" green. Probes below.

### 7. Updating the code (operations.md, section 8), five times

`git pull` in `/srv/hbp/code`, `sudo deploy/accounts.sh --owner $USER --install-units`, the
life stopped (SIGINT: it saved its mind and state in 4-5 s), `sudo -u hbp-life git -C $L log`,
the pull as `hbp-life` (works after af95577; `git status` clean), the services restarted.
The restart list missed the web gateway and its names: **fixed** in operations.md.

### 8. A researcher's day

| Step | Command | Result |
|---|---|---|
| consent, register | `sudo -u hbp-record /srv/hbp/code/.venv/bin/python -m brain.research.participants --root /srv/hbp/research add Anna --role researcher --consent-version 1 ...`, and `add Ben --role guest ...` | R01 and G01, join tokens 0600 in `join/` 0700, `visitors.json` 0640 |
| the gateway's names | `hbp-web-names.service` (its `.path` unit's work, by hand) | 6 names; the gateway read them again by itself |
| hand-over | operations.md, section 6: `~/hbp-handover`, `sudo install -o $USER -m 0600 .../join/R01.token`, `install -m 0600 /srv/hbp/research/.token ...`; the visitors file to the world PC | as written |
| her PC | `python -m brain.research alerts --life http://<spark>:8080 --token-file ~/hbp/research.token` | "No welfare alerts" although a pain alert of minutes before was in `alerts.jsonl`: the writer answers from memory, empty after its restart. **Fixed** (8cc25d7): the monitor starts with the kept alerts |
| begin | `python -m brain.research begin $LIFE --title "first visit" --protocol greeting-v1 --participant Anna:researcher --participant Ben:guest` | a session id |
| talk | `Visitor(..., name="Anna", token_file="~/hbp/R01.token")` stood before the being and spoke; Ben with his own token | the being answered both (the tiny brain babbles); their lines are `heard` rows, `source: typed` |
| mark, note, state, end | as the handbook | rows 1985, 1986; `session.end` "done" |
| a scripted visit | handbook, "A scripted visit", headless | with `--research http://vm:8080`: "the call could not be made (error 25)": Godot's web client takes no host name under four letters. **Fixed**: the visit client (`world/realistic/scripts/address.gd`) sends a call for a short name to the address it resolves to, resolved once and checked, with the name in its Host header; the library's calls and `--visit pc:8800` too (`tests/test_visit_address.py`). With the address: begun, two markers, ended |
| re-consent | a guest whose consent was to an older text than the code's; a session naming her | refused (403) "G02 consented to version ... of the consent text ...: python -m brain.research.participants consent NAME ...". As written, from `/srv/hbp/code`, that command finds nobody (it looks in `research/`). **Fixed** (abfddb5): the line says it is the record's account's, with the two-account form. Then operations.md's `sudo -u hbp-record ... consent Cleo --consent-version N` worked and her session began |

### 9. The daily battery, by hand

`hbp-battery.service` as `hbp-life`: six measures on a fork, each "via the life's API", the
fork's copy deleted (62 MB), its record kept. **31 minutes** on this loaded box (the
awareness measure's permutation readers, LBFGS, take most of it); the soak's tiny brain took
2-3. Its `--until 00:30` leaves the Spark the day for it.

### 10. A welfare pause, triggered and lifted

With a session open, the owner held the being's pain at 0.9 through the admin `needs`
message for 50 s. The writer: "pain at or above 0.60 for 33 s (now 0.89); ended
s-...". Her next `begin`: 423 with the reason in words. Its last sentence told the owner to
run `python -m brain.research resume --reason TEXT`. Run as written from `/srv/hbp/code`,
that **began a new, empty record in `/srv/hbp/code/research`** and said "not paused".
**Fixed** (8cc25d7): the message, protocols.md and governance.md name
`python -m brain.research.recorder resume` (the record's own writer) and `resume --life`
(single user); the research CLI refuses to begin a record at the default `research/` where
this machine's record has its own writer and no `HBP_RECORD_SOCKET` is set. Then
`python -m brain.research.recorder resume --reason "..." --who Owner`: "resumed"; her begin
worked again.

### 11. A short night

A window of 12 minutes skipped every phase ("less than a minute left before morning"): the
night keeps its last 15 minutes for saving, so a shrunk window must be well over that.
`--window 19:48-21:48 --night-minutes 3`: bedtime, diary (13 sentences), relive, practice
(kept), improve (a tune tried and undone), "saved: True", awake, and "the night ended
session s-... (open into the night)". A restart inside the window starts the night again.

### 12. The anchors (setup-without-containers.md, step 5; operations.md, section 3)

* The other machine, as written: `sudo -u hbp-anchor sh -c 'touch ~/anchors.jsonl; mkdir -p ~/.ssh'`
  made `~/.ssh` **0775** and the log 0664 (`sudo` takes the account's umask, 0002 on Ubuntu
  for an account with its own group); sshd refuses a group-writable `~/.ssh` ("bad ownership
  or modes"). **Fixed** (8cc25d7): `umask 077`, and the key's line written with a command.
  `chattr +a` held.
* The forced command: anything but `append` or `read` refused, a line that is not an anchor
  refused.
* `hbp-anchor.service`: "anchored row 4673 ... on ssh hbp-anchor@anchors"; the second, after
  the weekly walk, carried the verified prefix's hash.
* setup.md's "any time: `python -m brain.research.anchor check ... --key ...`" as the owner:
  the owner cannot read the key (`/srv/hbp/record/.ssh` is the record account's).
  **Fixed**: the `sudo -u hbp-record` form, as operations.md has it.
* `hbp-verify.service` (the weekly whole walk): intact, kept in `verified.jsonl`.

### 13. Reports and exports

The owner (in `hbp-research`) on the Spark: `verify`, `head`, `sessions`,
`brain.research.report SESSION --out ~/session.html`, `--development`,
`brain.research.export ~/exports/visit-1 --session ...`: all as written, pseudonymised.
The researcher on the research page: `export.zip?identified=1&session=...` 200,
`.../report?identified=1` 200, without the token 401.

### 14. A withdrawal across the accounts (operations.md, section 6)

1. The household's memories on the world PC: `governance household Anna --pseudonym R01 ...`
   said "no household memories at world/.people" (exit 3: the runner never ran). Noted in
   operations.md.
2. The life stopped, an anchor pushed.
3. `participants $F withdraw R01 --dry-run` as written (no socket): it counted the record as
   a reader and **looked for the life's stores in `/srv/hbp/code`**: "lifelog: nothing",
   "people_memory: people 0". Numbers that looked like an answer. **Fixed** (be3b805): the
   guides give `--socket /run/hbp-record/record.sock`; `withdraw` and `show --holdings` refuse,
   changing nothing, when another account holds the record and no socket is given. With it:
   the life pass as `hbp-life` through sudo ("the life's stores: checkpoint folder ...") and
   the record pass in the writer; lifelog 3 rows, people 1, diary 1, transcripts 1, record
   15 rows, 6 sessions; both passes done; "No file it reached ... holds their name or their
   words".
4. Started again; `verify` intact; `anchor check` through both anchors; the visitors file
   written as `hbp-record` and copied (the withdrawal's own attempt said to run it as the
   owner, which cannot: **fixed** to name the record's account); `fork deposit` as `hbp-life`;
   the gateway's names written again.
5. **What was left**: `checkpoints/world.state.learnable` (the night's copy of the mind state
   without no-learn sessions' turns) still held "Anna" and her turn. The scan missed it: in a
   pickle a string is followed by its opcode ("Anna" then "r"), and the byte search wanted no
   letter after a name; and the life pass forgot `*.state` only. **Fixed** (f3cb346): pickles
   are read string by string with `pickletools` (nothing unpickled), `*.state.learnable` is
   forgotten as a mind state, and a night that holds nothing back removes an earlier night's
   copy. Here the next night had already replaced it; with the fix the scan of every store of
   both accounts, the gateway's names, its audit log and the world PC's visitors file found
   nothing. The researcher's and the owner's exports were deleted by hand (step 5 of the
   procedure).
6. Then: her join "withdrew from the research and was forgotten", a session naming her 403.
7. The life pass, run through `sudo`, had rewritten the lifelog and transcripts 0664 (the
   owner's umask). **Fixed** (e4dbe09): the life pass sets umask 077, and every documented
   `sudo -u hbp-life sh -c` starts with `umask 077`.

### 15. `system_check.py --role spark ... --record-root /srv/hbp/research`, as the owner

After the withdrawal it was red: "withdrawals: PermissionError ... join/R01.token" (`join/`
is the record account's alone). **Fixed** (2dd470d): it asks the registry. Without systemd
it said "hbp-life.service runs as 'root'": **fixed** (abfddb5) to say systemd did not answer.
Final: green but `containment` (no user namespaces in this container), `night schedule`
(no systemd), `disk` (28 GiB), and the account check's warning.

## The boundaries, probed

Against what was started here only.

| Claim | Probe | Held |
|---|---|---|
| the life cannot write or read the record | as `hbp-life`: touch in `/srv/hbp/research`, read a day file, the registry, a join token | denied (modes) |
| the life cannot read the admin token, the anchor key or the owner's tokens | read `~owner/.config/hbp/world-admin-token`, the world PC's `.admin-token`, the page token, `/srv/hbp/record/.ssh/hbp-anchor` | denied; its own `.config/hbp` holds the being token only |
| the life cannot change its settings, the services' code or the venv | write `/etc/hbp/life.env`, `/srv/hbp/code/brain/x.py`, a `.pth` in the venv | denied |
| the life cannot read `record.env` or the gateway's settings | read them | gateway's denied; `record.env` was readable (0644) until 6380488 |
| the life cannot reach SearXNG around the gateway | connect to `/run/hbp-searxng/searxng.sock` | denied (0750 folder of `hbp-web`'s group) |
| only the owner lifts the pause; other accounts cannot write | `recorder resume` as `hbp-life`; `status`, `note` as the researcher | refused by `SO_PEERCRED` |
| the research API refuses off the home network | this box's own address is 192.0.2.2 (TEST-NET-1, documentation): from it, to `:8080` and `:8090` | 403; the ASR host and the library too |
| only home names | `Host: spark.example.com` | 403; `Host: spark` 200 |
| tokens are not interchangeable | research token on `/api/state`, page token on the research API and the research page, none, in a query string | 401 each |
| no cross-site writes | `POST` with `Origin: http://evil.example` | 403 |
| M10 | `/api/pipeline?path=/srv/hbp/research/participants.json` | `{"running": false}`: the path is not read |
| the gateway refuses the house | 192.168.1.1, 127.0.0.1, 10/8, 169.254.169.254, ::1, 100.100.100.100, `vm` (resolving to loopback), `::ffff:127.0.0.1`, credentials, port 22, a blocklisted site | refused, each with its reason |
| the gateway asks only for the life and the owner | the researcher's account | refused, but she saw "stopped answering (BrokenPipeError)": **fixed** (6380488), she reads the refusal |
| names stripped before they leave | the owner searched "what does Anna think ..., mail anna@example.org or call +44 20 7946 0958" | SearXNG was asked "what does someone think ..., mail an email address or call a phone number" |
| the world's joins | a being without the being token; a researcher's name without its join token; a page from another origin | refused (`system_check`) |

**Flagged here, fixed after the rehearsal, still to be checked on a machine with systemd**
(the security review's H1): a command the owner ran as `hbp-life` from its clone (`sudo -u
hbp-life sh -c 'cd /srv/hbp/life/... && python -m ...'`: forks, live protocols with
`measure`, `fork deposit`, a fork's `resume`, git in its clone, the life pass of a
withdrawal) imported the life's own code, `brain/__init__.py` from its clone, without its
units' sandbox: no `IPAddressDeny`, `ProtectHome` or `NoNewPrivileges` for that run. Every
such command now goes through `deploy/as_life.py`: a transient unit (`systemd-run
--uid=hbp-life --gid=hbp-life --pipe --wait --collect`) with every setting of
`hbp-life.service` but how it starts and restarts, read from the unit each time. Here,
without systemd, it refuses, and `--no-sandbox` runs it as before, said and logged; the
tests (`tests/test_security_as_life.py`) check the call against the unit with a stand-in
`systemd-run`. Whether systemd then holds the run to it is the checklist's to see, below.

## What could not be rehearsed here

* Anything systemd does: the sandboxing directives, timers firing (`hbp-battery.timer`,
  `hbp-anchor.timer`, `hbp-verify.timer` were run as their services by hand), `.path`
  units, restarts, `journalctl`, `loginctl enable-linger`, the user units on the world PC
  and the GPU PC.
* A second machine: the network between them, firewalls, sshd with the forced command
  (`restrict`, `from=`), `ssh`'s first connection writing `known_hosts` under
  `ProtectSystem=strict`, an anchor log on a NAS.
* A GPU, the real models (DINOv2, Whisper, the teacher, the donor), the feature and teacher
  hosts and their enrolment, `spark-donor`'s memory and speed, real speech through the ASR
  host, the people's models on phones.
* SearXNG itself (`deploy/searxng/install.sh`) and real web pages through the gateway.
* Godot with a display, the being's eyes (no vision modality here), a visit
  with a window, a microphone or a headset.
* A night at 01:00 in real time, closed days and the verified prefix's routine confirmation
  of them (the record held one day), a record restored from a backup (`anchor rebase`).

## Checklist for the real machines

Tick each on the machines themselves. The life is set up as containers now
([setup.md](setup.md)); the second list is for the accounts' setup
([setup-without-containers.md](setup-without-containers.md)), if you use it.

### In containers

**Every machine**
- [ ] `docker compose version` answers (Compose v2); your account is in the `docker` group and no one else's is (`getent group docker`).
- [ ] With a GPU: `docker info` lists the `nvidia` runtime, and `docker run --rm --gpus all nvidia/cuda:13.0.3-base-ubuntu24.04 nvidia-smi` shows the card.
- [ ] On the Spark, CDI: `docker info --format '{{json .CDISpecDirs}}'` lists `/etc/cdi` (else `"features": {"cdi": true}` in `/etc/docker/daemon.json`, restart Docker, `./hbp up`), `nvidia-ctk --version` and `nvidia-ctk cdi list` (after `./hbp setup spark`) list `nvidia.com/gpu=all` and `hbp.local/gpu=all`, and `docker run --rm --device nvidia.com/gpu=all ubuntu:24.04 nvidia-smi` shows the card.
- [ ] `./hbp setup ROLE` built the images here (`docker images`: `hbp:gpu`, on the world PC `hbp-world:gpu`), with no download refused.
- [ ] `./hbp up` ends without an error; `./hbp status`: every container running, `(healthy)` where it has a check.
- [ ] `./hbp check` green, or each red understood (`disk` is red under 60 GiB free beside the life).
- [ ] `sudo ss -ltnp`: on the home network only the ports [setup.md](setup.md) names listen (the Spark: 8080, 8090, 47475, 47476 by nginx; the world PC: 8800; the GPU PC: 8300, and 47480 as the gateway PC; the anchors' machine: 2222).
- [ ] Once `./hbp fetch` and `./hbp up` have run: `./hbp check` says "...: the internet: ... can still reach the internet ...: you can close it now"; `./hbp offline` prints this machine's rules; `./hbp offline --apply` (sudo), then `./hbp check` says "closed", `curl -sS --max-time 5 https://example.org` from the host fails at once, `systemctl is-enabled hbp-offline` prints `enabled`, and after a reboot it is still closed and every container came back. The world PC: `./hbp compose exec -T world python -c "import socket; socket.create_connection(('1.1.1.1', 443), 5)"` fails too. On the Spark, the door still reaches the world PC, the anchors' machine and the gateway PC (the life lives on; "gateway PC: authenticated" stays green). `./hbp offline --undo` opens it again.

**Spark**
- [ ] PyTorch sees the GB10: `./hbp as-life python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_arch_list())"` prints `True` and an architecture the GB10 runs (`sm_120` or `sm_121`); `./hbp logs life` names the CUDA device.
- [ ] `./hbp check`: "life's network" internal, "life: the internet" refused, "life: the record" not in its container, "life's world key" its being token only, "writer: who may ask", "web relay" (its account and internal network), "gateway PC: reachable", "gateway PC: authenticated" (a wrong key refused), "life: the gateway PC" (no way of its own), "page: Docker's gateway" 403, "page: through the door" 401.
- [ ] The door's upstreams are the world PC, the anchors' machine and the gateway PC and nothing else: `grep proxy_pass ~/.config/hbp/door.conf`; from the Spark's host, `nc -zv gpupc 47480` connects (the Spark's address) and from another PC of the house it does not (no answer: the gateway PC's firewall drops it).
- [ ] The life's sandbox: `./hbp as-life sh -c 'id; umask; grep CapEff /proc/self/status; grep -o " /srv/hbp[^ ]*" /proc/self/mounts'` prints uid 10001, `0077`, `CapEff: 0000000000000000`, and of `/srv/hbp` only its own `/srv/hbp/life` and the read-only `/srv/hbp/models` mounted.
- [ ] From another PC on the home network: `http://spark:8080/mind` asks for the page token and opens with it; `http://spark:8090` with the research token; `python -m brain.research alerts --life http://spark:8080 --token-file ...` answers; `curl -H 'Host: spark.example.com' http://spark:8080/api/research/alerts` is 403.
- [ ] From off the home network (a phone on mobile data, if the Spark has a public IPv6 address or a forwarded port): nothing answers on 8080 or 8090.
- [ ] Its computer: `./hbp owner python -m world.web_gateway search "how do clouds form" --socket /run/hbp-web/web.sock` answers from the house's SearXNG on the gateway PC; `... open http://192.168.1.1/` is refused; `... search "what does <your name> think"` comes back with "someone" in its query, and the gateway PC's `./hbp compose exec -T gateway tail -2 /var/lib/hbp-web/web.jsonl` has no query and no address in it (only `op`, `who`, `count`, `sanitised`, `removed`).
- [ ] The life's GPU, and where the self-change gate tests its changes (deploy/container/README.md, "The GPU"):
  - `./hbp setup spark` printed `The life's GPU: CDI (hbp.local/gpu=all, /etc/cdi/hbp-life.json): NVIDIA's spec without ...` (or "(it mounts nothing under /proc)"); keep that line: it says what NVIDIA's spec mounts under `/proc` on this machine. `ls -l /etc/cdi/hbp-life.json /usr/local/lib/hbp/cdi.py` (root's), `systemctl is-enabled hbp-cdi` prints `enabled`, `grep -c '"containerPath": "/proc' /etc/cdi/hbp-life.json` prints `0`;
  - `./hbp check` has "life's GPU" green (`CDI (...)`); `docker inspect --format '{{.HostConfig.Runtime}} {{json .HostConfig.DeviceRequests}}' $(./hbp compose ps -q life)` prints `runc` and `hbp.local/gpu=all`; `./hbp as-life grep ' /proc/' /proc/self/mountinfo` prints nothing of `/proc/driver/nvidia` (nothing at all with `hbp-life` loaded, or only what the kernel shows); `./hbp as-life nvidia-smi` and the PyTorch line above show the card;
  - if "life's GPU" says NVIDIA's runtime instead, it says why (no `nvidia-ctk cdi`, Docker's CDI off, `sudo` refused, the toolkit failing): fix that and `./hbp up` (or keep it: the gate container takes the runs, as below);
  - after a driver update and a reboot, the life starts by itself and "life's GPU" is still green (`hbp-cdi.service` wrote the spec again before Docker: `journalctl -b -u hbp-cdi`).
- [ ] The self-change gate finds its sandbox and keeps a passing change by itself (the narrow exception: [deploy/container/README.md](../deploy/container/README.md)):
  - `sudo aa-status | grep hbp-life` lists it in enforce mode, `docker inspect --format '{{.AppArmorProfile}}' $(./hbp compose ps -q life) $(./hbp compose ps -q gate)` prints `hbp-life` twice, and `sysctl kernel.apparmor_restrict_unprivileged_userns` still prints `1` (nothing machine-wide changed);
  - **which path is in use**: `./hbp logs life | grep self-change` says `the gate's own process decides its changes (auto)` and `... run contained in the gate container, is kept by the gate (auto)`, and `its helpers: containment holds here` (through CDI, the life's own sandbox: the expected path for its helpers); never `OFF`; `./hbp check`'s "self-change: where it is tested" says "in the gate container, decided by the gate's own process", and "life's seccomp", "life's AppArmor", "life's /proc", "life: its own code", "life: its helpers' sandbox", "self-change gate", "gate container", "gate: its sandbox", "gate: what Docker's default refuses" and "gate: who may ask" are green;
  - **the life cannot write its code** (docs/self-change.md, "The gate's own process"): `./hbp as-life sh -c 'touch brain/x; touch workspace/x && rm workspace/x && echo workspace'` says `Permission denied` for `brain/x` and prints `workspace`; `./hbp compose exec -T selfchange stat -c '%u %a %n' /srv/hbp/life /srv/hbp/life/human-brain-project` prints `0 751` and `10008 755`; `./hbp logs selfchange` says `answering the life (uid 10001) and the owner (...)`;
  - **a self-change is applied automatically**: `./hbp compose run --rm --no-deps -T selfchange run python /opt/hbp/code/deploy/container/selfchange_trial.py` ends `Kept by itself: passed the whole test suite, contained in the gate container ...` (a throwaway repository in `/tmp`; the contained test also checks the gate's own home is hidden from it). Once the being has made one of its own: `./hbp changes` shows it `applied`, and `./hbp as-life git -C /srv/hbp/life/human-brain-project --no-pager log --author=Self-change --oneline -3` its commit; `./hbp changes undo ID` reverts it (a commit by the gate);
  - with the gate container stopped (`./hbp compose stop gate`), the same trial waits for you ("the gate container does not answer"); `./hbp up` brings it back;
  - the containers still refuse what Docker's default refuses: `./hbp as-life python /opt/hbp/code/deploy/container/refused.py` and `./hbp compose exec -T gate python /opt/hbp/code/deploy/container/refused.py` list `keyctl`, `add_key`, `bpf`, `kexec_load`, `init_module`, `finit_module`, `delete_module`, `setns`, `umount2`, `clone (a new user namespace)`, `unshare (a UTS namespace in a user namespace)`, `mount (outside a user namespace)`, `fsopen (outside a user namespace)` and the rest as `refused` and end `all refused`;
  - the gate container answers the gate's own process alone: `./hbp compose exec -T gate python -m brain.guard.sidecar probe` prints `uid 10005 may not ask the gate container`, `./hbp compose exec -T selfchange python -m brain.guard.sidecar probe` prints `"held": true`, and `./hbp as-life python -m brain.guard.sidecar probe` says it does not answer (the life has no way to it); `docker inspect --format '{{.HostConfig.NetworkMode}} {{json .HostConfig.DeviceRequests}} {{.HostConfig.Memory}}' $(./hbp compose ps -q gate)` prints `none null 17179869184`;
  - `sudo journalctl -k -b | grep 'apparmor="DENIED"' | grep hbp-life` prints nothing. If the sandbox does not hold, that line names the mount `hbp-life` refused (its `operation`, `flags`, `name`): add that one rule to `deploy/container/apparmor-hbp-life`, as narrow as the line shows (deploy/container/README.md), and `./hbp up` installs and loads it again. Until then the gate asks you (`propose`), as `./hbp logs life` says;
  - if, through CDI, the life's own probe still says "cannot mount a /proc of its own here: ... is mounted over it", something besides NVIDIA's spec covers its `/proc` (`./hbp as-life grep ' /proc/' /proc/self/mountinfo` names it): its helpers wait for you meanwhile (its code changes are tested in the gate container either way); send that line, it is a rule for `deploy/container/cdi.py`.
- [ ] The first night in the log (`Night 01:00-05:00`), the first battery (`./hbp logs life | grep '\[battery\]'`: `delivered`), the first anchor after it (`./hbp logs record-jobs`).
- [ ] If you choose to: `./hbp compose restart life` after that night's report and before 05:00. The log says `[night] bedtime: the night of ... ran ...` and `it rests in bed until 05:00`; no second `Night 01:00-05:00`, no second `[growth]` line, one `report` row for the night (`./hbp owner sh -c 'grep -h "\"phase\":\"report\"" /srv/hbp/research/days/*.jsonl | tail -n 2'`).
- [ ] `./hbp update` once with a small commit of yours: `./hbp as-life git -C /srv/hbp/life/human-brain-project --no-pager log --oneline -3` shows it merged beside its own.
- [ ] `./hbp backup /mnt/backup` once: the folder is 0700 and holds a `.tar` per volume and `settings.tar`.
- [ ] A reboot: everything comes back by itself (`./hbp status`), the life in real time again.

**World PC**
- [ ] `./hbp logs world` says `rendering: gpu` and `ready`; the being's eyes are not black (`python system_check.py --role world --world ws://127.0.0.1:8800 --admin-token-file ~/.config/hbp/world-admin-token` from a checkout with its venv: "the rendered view arrives"). If VirtualGL's EGL back end does not take Godot's context: `./hbp setup world --display :0` (docs/realistic-world.md, "In a container").
- [ ] Its tokens copied to the Spark's `~/.config/hbp/` (0600); the visitors file installed (`./hbp visitors --install`).

**GPU PC**
- [ ] `./hbp logs features teacher asr`: each started on `cuda`; on the Spark, `./hbp check`'s system_check has "feature hosts" and "teacher host" green.

**The gateway PC** (the 32 GB GPU PC: `./hbp setup gpu gateway --join ...`)
- [ ] `./hbp logs web-net gateway`: "the Spark (192.168.1.x) alone may reach port 47480", "answering the Spark (...) on 0.0.0.0:47480, TLS 1.3 with a pre-shared key"; `./hbp logs searxng` prints nothing (Docker keeps no log of it).
- [ ] `./hbp check`: "gateway's wall", "searxng" (its socket answers), "gateway: the house" (the Spark's address among those refused), "gateway: the internet" (reached), "gateway: its port" (47480/tcp), "gateway: who it answers" (the Spark alone; a try from this PC dropped), "gateway: what it keeps", "searxng's log" (none).
- [ ] `./hbp compose exec -T web-net nft list table inet hbp_fence` has the Spark's address alone before `tcp dport 47480`, and its drop counter grows when another PC of the house tries `nc -zv gpupc 47480`.
- [ ] On the Spark, `./hbp pair gateway --new`, then `./hbp setup gateway --join <NEW CODE>` and `./hbp up` here and `./hbp up` on the Spark: "gateway PC: authenticated" green again, and with only one of the two changed it is red ("did not let this house in").
- [ ] Stop the gateway PC (`./hbp down` there): on the Spark the being's next look-up reads "its computer's connection is down: the gateway PC (...) did not answer", and its `web` row says so; `./hbp up` there and the next look-up answers.

**Anchors' other machine**
- [ ] `./hbp logs anchors`: "append-only" (else its volume's file system does not keep the attribute: put Docker's data on ext4 or xfs).
- [ ] From the Spark: `./hbp record --net -- python -m brain.research.anchor check --root /srv/hbp/research --key /srv/hbp/record/.ssh/hbp-anchor --ssh hbp-anchor@anchors` through every anchor; `ssh ... hbp-anchor@anchors rm anchors.jsonl` refused.

**Your visit** (from your own PC: the repository cloned there, no `./hbp setup`, no Docker)
- [ ] The Spark's first `./hbp up` said `You are registered as the owner, Owner (O01), with a join token of your own: ~/.config/hbp/owner.token`; `stat -c %a ~/.config/hbp/owner.token` prints `600`; `./hbp participants list` has `O01 owner ... Owner` once, and another `./hbp up` adds no one.
- [ ] The visitors file it wrote is on the world PC (`./hbp visitors --install` there; on one machine it went there by itself).
- [ ] From your PC: `mkdir -p ~/.config/hbp && scp spark:.config/hbp/owner.token ~/.config/hbp/`, then `./hbp visit worldpc` fetches Godot the first time and joins: the window's log says `you are in the world as Owner`. Walk into its view and say hello: the being has "Owner" before it, and hears you by that name (`./hbp owner sh -c 'grep -h heard /srv/hbp/research/days/*.jsonl | grep -c Owner'` on the Spark counts your lines). With a headset: `./hbp visit worldpc --vr`. On the world PC itself: `./hbp visit`.
- [ ] Never the admin token: on the world PC, `./hbp visit --token ~/.config/hbp/world-admin-token` refuses ("the world's admin token"). Delete the Spark's `~/.config/hbp/owner.token` and `./hbp up`: it says `a new one is issued`, and once the new visitors file is on the world PC your PC's old copy is refused until you copy the new one.

**Research**
- [ ] Register a test researcher (`./hbp participants add ...`), `./hbp participants handover R01 DIR`, the visitors file to the world PC; their join with their token works, with another's is refused; from their PC, `./hbp visit worldpc --name Anna --token DIR/R01.token --research http://spark:8080` joins and begins a session (F3).
- [ ] Withdraw them with the life stopped (`./hbp compose stop life coordinator`), `--dry-run` first: the life pass runs in a fresh life container (its lines in your terminal), the record pass in the writer; then `./hbp up`.

### Without containers

**Every machine**
- [ ] Python 3.13 venv; `pip install -r requirements.txt` finished without errors.
- [ ] `system_check.py --role ...` green, or each red understood.

**World PC**
- [ ] `get_godot.py` run (and `own_assets.py`, if you have files of your own); the world started with `--asr` and `--library`; it printed both token files (0600).
- [ ] The admin and being tokens copied to the Spark's `~/.config/hbp/` (`chmod 600`).
- [ ] `system_check.py --role world ... --visitors-file world/visitors.json` green, "world joins" refusing all three.
- [ ] The people's models answer (`--role phone` on each); `world.people_host` running if people act on their own.

**GPU PC**
- [ ] `fetch_models.py --role gpu-pc`; the feature host and teacher host enrolled and running; `world.asr_host --device cuda` answering; `system_check.py --role gpu` green.

**Spark**
- [ ] `openssh-client` installed before `accounts.sh` (it makes the anchor key with `ssh-keygen`).
- [ ] `sudo deploy/accounts.sh --owner $USER --from ~/human-brain-project --install-units` ends "Done", no NOTE you have not read.
- [ ] `ls -la /srv/hbp/research /srv/hbp/research/join /srv/hbp/life /etc/hbp`: the modes in section 4 above; `/etc/hbp/record.env` `root:hbp-research` 0640.
- [ ] `/srv/hbp/code/deploy/as_life.py git -C /srv/hbp/life/human-brain-project --no-pager log -1` works (the clone exists, the life reads it), a test `pull` from `/srv/hbp/code` as `sudo -u hbp-selfchange` works, and `/srv/hbp/code/deploy/as_life.py touch /srv/hbp/life/human-brain-project/brain/x` is refused (read-only to the life).
- [ ] `systemctl status hbp-selfchange` runs as `hbp-selfchange`; `/srv/hbp/code/.venv/bin/python -I /srv/hbp/code/brain/guard/gatekeeper.py status` (as you) answers, `tests run: here`; `journalctl -u hbp-life | grep self-change` never says `OFF`.
- [ ] `/etc/hbp/life.env`: `WORLD`, `LIFE_ARGS` with `--host 0.0.0.0` and `--being-token-file`, no `--admin-token`.
- [ ] `/etc/hbp/record.env`: `ANCHOR_TARGETS`.
- [ ] `sudo systemctl enable --now` the units; `systemctl status` each: running as the account its unit names.
- [ ] `journalctl -u hbp-life -f` shows lines as they are printed.
- [ ] From another PC: `http://spark:8080/mind` asks for the page token and opens with it; `python -m brain.research alerts --life http://spark:8080 --token-file ...` answers.
- [ ] A request to the page with a `Host:` the page does not accept (`curl -H 'Host: spark.example.com' http://spark:8080/api/research/alerts`): 403. No port of the Spark is open beyond the home network.
- [ ] `sudo -u hbp-life cat /etc/hbp/record.env /home/$USER/.config/hbp/world-admin-token`: both refused.
- [ ] The sandbox the rehearsal could not test: `systemctl show hbp-life -p User -p ProtectHome -p NoNewPrivileges -p IPAddressDeny -p InaccessiblePaths` gives the unit's values, and `sudo systemd-analyze security hbp-life.service hbp-record.service hbp-web-gateway.service` reads as expected.
- [ ] **The owner's commands as the life are held to its sandbox** (`deploy/as_life.py`, H1). With `IN_LIFE=/srv/hbp/code/deploy/as_life.py`:
  - the internet is refused: `$IN_LIFE /srv/hbp/code/.venv/bin/python -c "import urllib.request; urllib.request.urlopen('https://example.org', timeout=10)"` fails (`Operation not permitted`, or no connection), and `$IN_LIFE curl -sS --max-time 10 https://example.org` too, where `sudo -u hbp-life curl -sS --max-time 10 https://example.org` (no sandbox: this one probe only) gets the page. If the wrapper's run gets it too, look for `Proceeding WITHOUT firewalling` in `journalctl -b`: a kernel without cgroup BPF leaves `IPAddressDeny` unenforced, for the life's own unit as well;
  - the home network is not: `$IN_LIFE curl -sS --max-time 10 -o /dev/null -w '%{http_code}\n' http://gpu-pc:8300/` prints an HTTP status (any but `000`: the ASR host answered);
  - the rest of the sandbox: `$IN_LIFE ls /home` shows nothing of yours, `$IN_LIFE cat /etc/hbp/record.env` is refused, `$IN_LIFE touch /srv/hbp/code/x` is refused (read-only), `$IN_LIFE sh -c umask` prints `0077`, `$IN_LIFE sh -c 'echo $HOME $HBP_RECORD_SOCKET; pwd'` prints `/srv/hbp/life /run/hbp-record/record.sock` and the life's clone;
  - words arrive as typed: `$IN_LIFE /bin/echo '$HOME' '${PATH}' '%h' 'a b'` prints `$HOME ${PATH} %h a b`;
  - Ctrl-C during `$IN_LIFE sleep 600` ends it, and `systemctl list-units 'hbp-as-life-*'` lists nothing afterwards;
  - without systemd (another machine, or a container) it refuses, and `--no-sandbox` says so and writes `~/.local/state/hbp/as-life.log`.
- [ ] The gateway: `python -m world.web_gateway search "how do clouds form"` as yourself answers; `open http://192.168.1.1/` refused; `system_check` "web gateway", "web: private", "searxng" green.

**Anchors' other machine**
- [ ] `hbp-anchor` made as setup.md says, with `umask 077`; `ls -la ~hbp-anchor/.ssh` 0700, `authorized_keys` 0600; `lsattr anchors.jsonl` shows `a`.
- [ ] From the Spark: `sudo systemctl start hbp-anchor.service` anchors; `journalctl -u hbp-anchor` says on which machine; the line is in the other machine's log.
- [ ] `sudo -u hbp-record ... anchor check --ssh ...` through every anchor; `hbp-verify.service` run once by hand.

**Research**
- [ ] Register a test researcher; hand over the two files; from their PC: alerts, a session begun, a marker, a note, ended; the visit client joins under their name with their token and is refused with someone else's.
- [ ] A welfare pause, if you choose to test one: lifted only with `python -m brain.research.recorder resume` as you.
- [ ] The first night in the log (`Night 01:00-05:00`), the first battery (`[battery] delivered`), the first anchor after it.
- [ ] Withdraw the test researcher with `--socket /run/hbp-record/record.sock` (dry run first): its life pass runs through `deploy/as_life.py` (systemd-run says `Running as unit: hbp-as-life-...`) and answers; `system_check ... --record-root /srv/hbp/research` "withdrawals" green; the visitors file copied to the world PC; their join refused.
- [ ] A fork for a researcher and a live protocol with measures as operations.md section 7 has them, through `$IN_LIFE`; the lent admin token is gone after the run (`$IN_LIFE ls -la /srv/hbp/life/.config/hbp` shows no `lent-admin-token`), and the run's log says the token was let go before the first measure.
- [ ] `sudo du -sh /srv/hbp/research $L/checkpoints` after a week, against operations.md's table.
