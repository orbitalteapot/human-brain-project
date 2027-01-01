# Deploying the life

**Containers are the way** ([docs/setup.md](../docs/setup.md)): `./hbp` at the top of the
repository sets a machine up, builds its images there, gives each container its own
folders, tokens and keys, and starts them. Three commands a machine: `./hbp setup ROLE`,
`./hbp fetch`, `./hbp up`.

| File | What it is |
|---|---|
| `../hbp` | the owner's one command: `setup`, `build`, `fetch`, `up`, `down`, `status`, `logs`, `check`, `offline`, `enrol`, `participants`, `visitors`, `pair`, `resume`, `as-life`, `owner`, `record`, `update`, `backup`, `restore`, `config`, `compose` (`./hbp COMMAND --help`). Standard library only; its settings are `~/.config/hbp` (`HBP_HOME`) |
| `compose.yaml` | every service, by profile: `spark` (`life`, which is also the device coordinator, `writer`, `page`, `door`, `web-names`, `record-jobs`), `gate` (the gate container, with the gate's sandbox), `gateway` (`web-net`, `gateway`, `searxng`: its computer's gateway, on the gateway PC or beside the life on one machine), `web-relay` (on the Spark when the gateway runs on another PC), `code-writer` (the writer of its code changes beside the gateway, with the owner's API key: `world/code_writer.py`), `code-relay` (on the Spark: the night's narrow way to it, `world/code_relay.py`), `world` (`world`; `people`, `library`), `gpu` (`asr`; `features`, `teacher`), `anchors`, the owner's `tools` and the `provision-*` services `./hbp up` runs first. The networks: `life`, `page`, `record`, `relay` internal (no route out), `web` and `world` ordinary |
| `compose.gateway.yaml` | the gateway PC (the role `gateway` without the life): its one port, 47480, published from the gateway's namespace, whose firewall lets the Spark's address alone reach it (`world/web_remote.py`; docs/computer.md, "Where it runs") |
| `compose.code-writer.yaml` | the gateway PC's code writer (with a key and a model given at setup): its port, 47481, published from the same namespace, whose firewall lets the Spark's address alone reach it (docs/self-change.md, "Who writes its code changes") |
| `compose.gpu.yaml` | the GPU for `world` (with the driver's graphics), `features`, `teacher`, `asr` (NVIDIA device reservations) |
| `compose.life-cdi.yaml`, `compose.life-gpu.yaml` | the life's GPU: through CDI with its own copy of NVIDIA's spec, nothing under its `/proc` (where Docker and the toolkit have CDI), or NVIDIA's reservation (`./hbp setup` chooses and says why; container/README.md, "The GPU") |
| `compose.core-life.yaml`, `compose.core-shard.yaml`, `compose.core-shard-gpu.yaml` | the core across machines: the life on the core link (the Spark, once a core shard is enrolled); a core shard's service on the cable (`./hbp add --join CODE --roles core`), and its GPU where the images are GPU images |
| `compose.all.yaml` | one machine for every role: the world and the GPU hosts on the life's network |
| `compose.display.yaml` | the world PC's own desktop as the world server's display (Vulkan, Forward+) |
| `compose.selfchange.yaml` | the self-change gate's own sandbox inside the life's container, on by default on the Spark: a narrow seccomp and AppArmor exception for that container and the gate container beside it only (the gate's contained runs where the life's own sandbox does not hold: `brain/guard/sidecar.py`) (`container/seccomp-life.json`, `container/apparmor-hbp-life`; container/README.md says what each allows and why; docs/security-review.md, "In containers") |
| `container/Dockerfile` | the one image of every Python part: `BASE` (default `python:3.13-slim-trixie`; NGC PyTorch where its Python is 3.13+), PyTorch (PyPI's CUDA build, or PyTorch's CPU index for `--cpu`; `hbp:pascal`, for a GPU PC whose card is older than Turing, PyPI's torch 2.7.1, CUDA 12.6: docs/hardware.md, "Cards older than Turing"), `requirements.txt`, the accounts (distinct uids), the owner's commit with its history (a git bundle) at `/opt/hbp/code`, read-only to every role |
| `container/Dockerfile.world` | the world PC's image: Godot 4.4.1 (fetched by `world/realistic/get_godot.py`, SHA-512 checked), Xvfb, Mesa, VirtualGL 3.1.5 (SHA-256 checked), on the hbp image's code-free stage (`hbp-deps:VARIANT`), the code copied last: a new commit fetches none of them again |
| `container/Dockerfile.anchors` | the anchors' sshd (`debian:trixie-slim`, `openssh-server`), with `anchor-append.sh` as the one command |
| `container/entry.sh` | what each container runs, by role (`life`, `gate`, `writer`, `page`, `gateway`, `web-relay`, `code-writer`, `code-relay`, `clock`, `provision`, ...) |
| `container/cdi.py`, `hbp-cdi.service` | the life's GPU spec for CDI: NVIDIA's (`nvidia-ctk cdi generate`) without what it mounts under `/proc`; written as root by `./hbp setup spark`, again at every boot by the unit |
| `container/provision.py` | folders, owners, modes, tokens and keys in the volumes, as each account (what `accounts.sh` did) |
| `container/clock.py` | the schedules by the house's clock (`world/locale.json`): the 05:30 battery, the 06:10 anchor, the Sunday walk, the gateway's names when the registry changes |
| `container/fence.py` | the firewall of its computer's gateway and SearXNG (the public internet only; on the gateway PC, the Spark's address alone at port 47480, and 47481 for the code writer), and the check they make before they start |
| `container/bridge.py` | the life pass of a withdrawal, from the owner's container to a life container, through a socket `./hbp` holds for that one run |
| `container/world.sh` | the Godot world server in its container: `gpu` (Xvfb + VirtualGL EGL), `cpu` (llvmpipe), `host` (the desktop's display), `headless`; the house kept across restarts in its volume (`/srv/hbp/world/house-state.json`), and a stop asks the world to keep it first |
| `container/health.py` | the containers' health checks |
| `container/seccomp-life.json`, `seccomp_life.py`, `seccomp-default.json` | the life's seccomp profile: Docker's own default (moby/profiles, pinned, unchanged in `seccomp-default.json`) plus what the gate's sandbox needs; `seccomp_life.py` writes, checks and refreshes it |
| `container/apparmor-hbp-life` | the life's AppArmor profile `hbp-life`: Docker's `docker-default` plus `userns,` and the sandbox's mounts (`./hbp setup spark` loads it) |
| `container/refused.py`, `selfchange_trial.py` | in the life's container (and the gate container): what Docker's default refuses, still refused; in the self-change gate's own service: a change to its code tested contained in the gate container and kept by itself (`./hbp check`, docs/rehearsal.md) |
| `container/README.md`, `LICENSE.moby-profiles` | what the profiles allow and why, how they were traced and how to refresh them; moby/profiles' licence (Apache 2.0) |
| `container/anchors-entry.sh`, `anchors-sshd.conf` | the anchors' sshd: its host key, the one authorized key with the forced command, the log append-only |

## Without containers: accounts, systemd units and cron

[docs/setup-without-containers.md](../docs/setup-without-containers.md) (the documented
alternative). Installed per machine as that page says, step by step. Paths assume the repository
at `~/human-brain-project` with a virtual environment in `.venv`; edit `life.env` (copied
to `~/.config/hbp/life.env`) rather than the units.

| File | Machine | What it runs |
|---|---|---|
| `systemd/hbp-life.service` | DGX Spark | `run_life.py`: its infancy (days 0-2, accelerated), then real time in the realistic world, asleep 01:00-05:00 (the night runs inside it) |
| `systemd/hbp-coordinator.service` | DGX Spark | the device coordinator (enrolled devices: teacher host, aux brains), only while no brain runs: the life, night.py and talk.py are their own (`Conflicts=`) |
| `systemd/hbp-battery.service` + `.timer` | DGX Spark | the daily battery at 05:30: the standard measures on a fork of the newest checkpoint, on the CPU at the lowest priority, its measure rows into the life's record (`docs/research/protocols.md`) |
| `systemd/hbp-research-page.service` | DGX Spark | the read-only research page on port 8090 (sessions, reports, exports, the chain's verdict), with `--allow-identified` as the owner decided: names only when a request asks (`docs/research/analysis.md`) |
| `systemd/hbp-night.service` + `.timer` | DGX Spark | `night.py` at 00:55 for a brain that talks but does not live in a world; it does nothing while `hbp-life` runs |
| `systemd/hbp-world.service` | world PC (Linux) | the Godot world server, with a display for the being's eyes; `WORLD_ARGS` in `~/.config/hbp/world.env` adds options (`--asr http://<gpu-pc>:8300/v1`) |
| `systemd/hbp-features.service` | GPU PC | a feature host (DINOv2, Whisper) |
| `systemd/hbp-teacher.service` | GPU PC | the teacher host (Qwen3.5-9B in 4-bit) |
| `systemd/hbp-asr.service` | GPU PC | the ASR host (Whisper large-v3-turbo): visitors' microphone speech into words for the world (`--asr`) |
| `cron/hbp.cron` | DGX Spark | the same as cron entries, for a machine without systemd user units |
| `life.env.example` | DGX Spark | every setting the units read |

**The life under its own account** (`docs/setup-without-containers.md`, step 5; `docs/security-review.md`, H1
and M8): system units instead of the user units above, everything under `/srv/hbp`.

| File | Machine | What it does |
|---|---|---|
| `accounts.sh` | DGX Spark (`sudo`, once; idempotent; `--dry-run`) | makes `hbp-life` (the life), `hbp-record` (the record's writer), `hbp-web` (its computer's web gateway), `hbp-selfchange` (the self-change gate's own process, the one account that writes the life's code) and the group `hbp-research` (the record's readers: you, the page); the folders and who owns them (the life's home root's); the life's own clone of the code, as `hbp-selfchange`; one research token, two copies; the life's copy of the world's being token (never the admin token); the record's modes (`record-modes.sh`); the anchor key; `/etc/hbp/life.env` and `record.env`; `--install-units` |
| `record-modes.sh` | DGX Spark (`accounts.sh` runs it as `hbp-record`) | the record's folders 2750 and files 0640, but `join/` 0700 and the visitors' join tokens 0600 |
| `as_life.py` | DGX Spark (as you; it asks sudo) | runs a command as `hbp-life` inside its service's sandbox: a transient unit (`systemd-run --uid --pipe --wait`) with every setting of `hbp-life.service` but how it starts, read from the unit each time. Every command you run as the life goes through it (forks, live protocols with measures, `fork deposit`, git in its clone, the life pass of a withdrawal). Without systemd it refuses; `--no-sandbox` runs it through `sudo -u` as before, said and logged (`docs/operations.md`, "Three shorthands") |
| `systemd/system/hbp-record.service` | DGX Spark | `python -m brain.research.recorder`: the only writer of `/srv/hbp/research`, as `hbp-record`, no network; lets `hbp-life` write and you `resume`; the welfare rules |
| `systemd/system/hbp-life.service` | DGX Spark | the life as `hbp-life`: its own clone (read-only to it), writes the record through the writer's socket, asks the self-change gate's socket for a change to its code, cannot see `/home`, the record or the anchor key; home addresses only |
| `systemd/system/hbp-selfchange.service` | DGX Spark | the self-change gate's own process as `hbp-selfchange` (`brain/guard/gatekeeper.py`, your checkout's code by path): it alone writes the life's clone; no network; it answers the life and you on `/run/hbp-selfchange/selfchange.sock` |
| `systemd/system/hbp-night.service` + `.timer`, `hbp-battery.service` + `.timer`, `hbp-coordinator.service` | DGX Spark | as the user units, as `hbp-life` (the coordinator with the life's own device registry) |
| `systemd/system/hbp-research-page.service` | DGX Spark | the research page as an account of its own (`DynamicUser`) in `hbp-research`: reads the record and its token, writes nothing |
| `systemd/system/hbp-anchor.service` + `.timer` | DGX Spark | each day at 06:10, as `hbp-record`: `python -m brain.research.anchor push` (`ANCHOR_TARGETS` in `/etc/hbp/record.env`): closed days the anchored verified prefix vouches for are confirmed by their digest, the rest walked; the days it walked join the prefix (`verified.jsonl`), and the anchor carries its hash |
| `systemd/system/hbp-verify.service` + `.timer` | DGX Spark | each Sunday at 07:20, as `hbp-record`, at idle priority: `python -m brain.research.anchor check --full`, the whole walk, through every anchor; its result is kept in `verified.jsonl` (`system_check.py` wants one under 8 days old) |
| `systemd/system/life.env.example`, `record.env.example` | DGX Spark | `/etc/hbp/life.env` (root:hbp-life 0640) and `/etc/hbp/record.env` |
| `systemd/system/hbp-web-gateway.service`, `web-gateway.toml.example` | DGX Spark | its computer's read-only web gateway as `hbp-web` (`python -m world.web_gateway`, `docs/computer.md`): the one door to the internet; lets `hbp-life` and you ask; refuses the house; `/etc/hbp/web-gateway.toml` |
| `systemd/system/hbp-web-names.service` + `.path` | DGX Spark | as `hbp-record`, whenever the participants registry changes: the names-only file the gateway strips from every look-up |
| `searxng/` (`install.sh`, `settings.yml`, `uwsgi.ini`, `hbp-searxng.service`) | DGX Spark (`sudo`, once) | the house's own SearXNG, no Docker: its own account and venv, safe search strict, JSON on, no request log, a Unix socket only the gateway can open |
| `anchor-append.sh`, `anchor-authorized_keys.example` | the anchors' other machine | the one command the Spark's anchor key may run: append one anchor line (it may carry the verified prefix's hash, `"verified"`: install this copy again on the other machine when upgrading, or it refuses those lines), or a re-baseline (after the owner restored the record: `python -m brain.research.anchor rebase`), or read the log |

**Forgetting someone between the two accounts** (`docs/research/governance.md`, "Two
passes, one plan"; `docs/operations.md`, section 6) needs no change here. You run `python -m
brain.research.participants --root /srv/hbp/research withdraw R01 --socket
/run/hbp-record/record.sock` as yourself, with `hbp-life` stopped and `hbp-record.service`
running (without the socket it refuses: it would count the record as a reader and look for
the life's stores in the wrong place). The record's part runs inside the writer (its `forget`
operation, which only `HBP_OWNER` may ask for). The life's part runs as `hbp-life` through
`deploy/as_life.py`, inside the life's service's sandbox (it loads the life's pickles), so
your account needs sudo for that one command; where systemd does not run, add
`--no-sandbox`. The life pass reads
`/etc/hbp/life.env` (it is `root:hbp-life 0640`, so only the life's account and root can)
to find the checkpoint and the corpora, in `/srv/hbp/life/human-brain-project`. Nothing is
lent, and `accounts.sh` need not run afterwards.
