# Setting up the life: containers on every machine, and the first day

One life: a developmental brain on the **DGX Spark** that lives, with a body, in a
realistic house served by the **world PC**, sees through frozen encoders on a **GPU PC**,
learns language from a teacher on that GPU PC, sleeps 01:00–05:00 every night, and that
you visit as a person in its world. With a **32 GB and a 16 GB GPU PC** the Spark holds the
largest brain that fits it (`--preset spark-max`): the 32 GB PC serves the teacher and the
senses, the 16 GB PC is the world PC and recognises visitors' speech
([hardware.md](hardware.md) has every part's memory). The people of the house (Marit,
Tobias, Ingrid and Nora, the housemate who lives there) talk through small models on
**phones or small PCs**.
Everything stays on your home network: **the being's world never reaches the internet**
(only you, at set-up, download software, weights and corpora). The one door is the being's
own computer on the study desk: it may search and read pages through a **read-only web
gateway** on one of your PCs, the 32 GB GPU PC by default (names stripped on the Spark first,
every look-up in the research record; [computer.md](computer.md)). That PC's gateway is the
one part with a way out: once set up, the Spark and every other machine can be cut off the
internet (below, "Cutting the machines off"). Only on a training trip, when you send it, does
the life leave the house, whole, for a rented machine (below, "Training trips").

**Every part runs as a container, with the GPU where it needs one.** One command, `./hbp`
at the top of the repository, sets a machine up, builds its images there (no registry: the
Spark builds arm64 itself, a PC amd64), gives every container its own folders, tokens and
keys, and starts them. A machine goes from a fresh clone to running in three commands:

```bash
git clone <this repository> ~/human-brain-project && cd ~/human-brain-project
./hbp setup spark        # (or world, gpu, gateway, anchors, all) asks only what it must; builds the images
./hbp fetch              # once, with the internet: the models
./hbp up                 # folders, owners, tokens and keys, then everything starts
```

Which brain your machines hold, and where each part runs, is one command on the Spark:
`./hbp fit` (with `--with` and `--without` for machines you are thinking of; `--apply` sets the
size it recommends for a new brain, saying what first: [hardware.md](hardware.md#fit-it-to-your-machines)).

The earlier way, a virtual environment and systemd units with the life, its record and its
computer's gateway under accounts of their own, is [setup-without-containers.md](setup-without-containers.md):
kept, and every boundary it drew is kept here by the containers
([security-review.md](security-review.md), "In containers").

![What you see when you visit: the being in the hall, before the mirror](life-owner-view.png)

*The owner's view (the Godot visit client, 1280×720), and below the being's own eyes at
the same moment (512×512, what goes to DINOv2): it stands before the hall mirror, a red
spot on its forehead, fair-skinned, blond and blue-eyed as the owner chose
(`world/being.json`). The house as the project draws it, rendered by Godot's full
renderer (Forward+ on Vulkan; on a CPU here, Mesa's lavapipe under Xvfb).*

![What the being sees: itself in the mirror, the mark on its forehead](life-eye-mirror.png)

## What runs where

| Machine (`./hbp setup ROLE`) | Its containers | Not containers |
|---|---|---|
| **DGX Spark** (`spark`; arm64, DGX OS: Docker and the NVIDIA Container Toolkit are there) | `life` (the brain, on the GPU: its infancy, then real time; its night 01:00–05:00 inside it; the daily battery at 05:30 beside it; the device coordinator for the enrolled devices, in its own process), `writer` (the research record's only writer, no network), `page` (the research page), `door` (the way in from the home network, and the life's one way out, to its world), `web-relay` (its computer's way to the gateway PC: the names stripped here, on its own internal network), `code-relay` (its night's way to the writer of its code changes: by night only, within your budget, names stripped, every exchange in the record), `web-names` (the names the relays strip), `record-jobs` (the daily anchor at 06:10, the record's whole walk on Sundays) | |
| **World PC** (`world`; amd64, an NVIDIA GPU) | `world` (the Godot world server; it renders the being's eyes on the GPU), `people` (the person-runner, `--people`), `library` (your films, books and music, `--library DIR`) | the **visit client** you visit with (Godot's window, microphone, a VR headset): a desktop program, as before, started by `./hbp visit` on whichever PC you visit from |
| **GPU PC** (`gpu`; amd64, a 12 GB card; may be the world PC) | `features` (DINOv2-B, Whisper turbo's encoder), `teacher` (Qwen3.5-9B in 4-bit), `asr` (visitors' speech into words) | |
| **The 32 GB GPU PC** (`gpu --card 32gb`; with `spark-max`) | `features` (DINOv2-L, Whisper turbo's encoder, the speaker model), `teacher` (Qwen3.5-27B in 4-bit): ~27 GB of its card, estimated; and the gateway PC by default (below) | |
| **The 16 GB GPU PC** as the world PC (`world gpu --card 16gb`) | `world` (Godot, the being's eyes), `asr` (Whisper large-v3, the full model), `people`, `library`: ~11 GB of 16, estimated | the visit client, as on any world PC |
| **A GTX 1080 PC** (`gpu --card 8gb-pascal`, which `./hbp` gives a card older than Turing by itself; inference only, from the Pascal helpers' image `hbp:pascal`) | one helper role: `features` (the senses, ~6.0 GB of 8), or `asr` (Whisper turbo, ~5.7 GB) | or the household's models: llama.cpp's own server image, ~4.0 GB ("Adding a machine", below) |
| **Where the plan puts the household's models** (any machine: `./hbp fit` chooses, the console moves them) | `people-models` (llama.cpp's own server, pinned: Qwen3-1.7B in Q4_K_M for the four people, ~3.4 GB on a card or in RAM; its model made by `./hbp fetch`, checked) | |
| **The gateway PC** (`gateway`; the 32 GB GPU PC by default: `./hbp setup gpu gateway --card 32gb`; any machine can take it, the world PC's best not) | `web-net` + `gateway` + `searxng` (its computer's read-only web gateway and the house's own search, behind their own firewall: the public internet, and the Spark's address alone on port 47480; ~1-2 GB of the PC's memory, no GPU); `code-writer` (the writer of its code changes, with your Anthropic API key, behind the same firewall: the Spark's address alone on port 47481), when you give it a key and a model | |
| **The anchors' other machine** (`anchors`; anything with Docker: a NAS, the GPU PC) | `anchors` (an sshd whose one key, the Spark's, may only append an anchor line or read the log) | |
| **One GPU machine for everything** (`all`) | everything of the Spark, the world PC, the GPU PC and the gateway, wired together on the machine (the gateway beside the life, on its socket) | |
| **Phones / small PCs** | | the people's small models, where you serve them yourself instead of the house's `people-models` service: **apps**, not containers (Termux's `llama-server` on Android). A PC may run Ollama, natively or as its own container (`docker run -d -p 11434:11434 ollama/ollama`) |

```
   home network only (no route to the internet for any of this, but the gateway PC's web-net)
 ┌──────────────────────────────── DGX Spark ──────────────────────────────────┐
 │ door (nginx, the host's network): :8080 → life, :8090 → page, :47475/6 →    │
 │   life; the life's way out: its world on the world PC; the relays': :47480/1 │
 │ ┌ internal network (no route out) ┐  ┌ no network ┐  ┌ its own internal net │
 │ │ life (+ coordinator, battery)   │──│ writer     │  │ web-relay, code-relay│
 │ │   record-sock ───────────────────▶│  record    │  │ (names stripped here)│
 │ │   web-sock, code-sock ──────────────────────────▶│  (their sockets)      │
 │ └─────────────────────────────────┘  └────────────┘  └──────────────────────┘
 └──────┬──────────────────────────────┬────────────────────┬──────────┬───────┘
        │ ws :8800                     │ TLS-PSK :47476      │ :47475   │ TLS-PSK :47480/1
 ┌──────┴───────── world PC ──────┐ ┌──┴──────── GPU PC (32 GB) ───────┴──────────┴───┐
 │ world (Godot; Xvfb + VirtualGL │ │ features, teacher (+ asr :8300 on one 12 GB PC; │
 │ on the GPU): :8800             │ │ with spark-max on the 16 GB world PC)           │
 │ people, library (+ asr :8300   │ │ ┌ web-net (firewall: the internet, and the Spark ┐│
 │ on spark-max's 16 GB world PC) │◀┤ │ alone, :47480/1) gateway, searxng, code-writer─┼┼──▶ the internet
 └──────┬─────────────────────────┘ │ └────────────────────────────────────────────────┘│
        │                           └──────────────────────────────────────────────────┘
        │ HTTP :8080 / :11434 (OpenAI-compatible)
 ┌──────┴──────── phones / small PCs ───────────────────────────────────────────┐
 │ llama-server (or Ollama): the people's models (each person's "mind")         │
 └───────────────────────────────────────────────────────────────────────────────┘
```

## What every machine needs

- **Docker Engine with Compose v2**, rootful (Docker's own install, or your
  distribution's `docker.io` and `docker-compose-v2`). DGX OS has it.
- **The NVIDIA Container Toolkit** on a machine with a GPU (DGX OS has it; on a PC: install
  `nvidia-container-toolkit`, then `sudo nvidia-ctk runtime configure --runtime=docker &&
  sudo systemctl restart docker`). `./hbp setup` builds GPU images where Docker has the NVIDIA
  runtime, CPU images elsewhere (`--cpu`, `--gpu` to choose). On the Spark the life gets its
  GPU through the toolkit's **CDI** (Container Device Interface: `nvidia-ctk cdi`, toolkit
  1.12 or newer, and Docker 25 or newer with CDI on, as newer Docker releases have it by
  default; `docker info --format '{{json .CDISpecDirs}}'` lists its folders). Without it the
  life keeps NVIDIA's runtime, and the gate container below takes the gate's contained runs.
- **On a GTX 1080 PC**, NVIDIA's 580 driver branch: the Pascal helpers' image needs 525.60.13
  or newer (CUDA 12.6), llama.cpp's server image 570 or newer, and NVIDIA has said 580 is the
  last branch to support Pascal ([hardware.md](hardware.md#cards-older-than-turing-the-gtx-1080s-as-helpers)).
- **Linux, or Windows with WSL2.** Every machine runs Linux containers on its own Linux: a Linux
  install (Ubuntu 24.04 LTS is what this guide uses), or on a Windows PC (a gaming PC that stays on
  Windows) WSL2 with an Ubuntu inside it, Docker Engine and NVIDIA's Container Toolkit installed in
  that Ubuntu, and WSL's systemd and mirrored networking on (below, "A Windows PC").
- **Your own account in the `docker` group** (`sudo usermod -aG docker $USER`, then log in
  again), and `git` and any Python 3.9 or newer for `./hbp` itself (DGX OS's will do).
  Being in the `docker` group is being root on that machine: it is for you, the owner, alone.
- Disk: the Spark's image is about 7 GB (the CUDA libraries come with PyTorch), and building
  it wants about 20 GB free for a while (Docker keeps its build cache to make the next
  build quick); its
  record grows by half a gigabyte a day ([operations.md](operations.md), section 3).

**What `./hbp setup` builds.** One image for every Python part (`deploy/container/Dockerfile`),
from your last commit with its history (`./hbp build --dirty` takes uncommitted changes too),
on `python:3.13-slim-trixie` (Python 3.13: the device links use TLS-PSK) with PyTorch from
PyPI, whose Linux wheels are CUDA builds for both amd64 and arm64 and bring CUDA's own
libraries; the driver comes from the machine through the NVIDIA Container Toolkit. The world
PC's image adds Godot 4.4.1 (fetched at build time from its release, checked against its
SHA-512), Xvfb and VirtualGL. Another base by `--base IMAGE`: **NVIDIA's NGC PyTorch for the
Spark** (`nvcr.io/nvidia/pytorch:YY.MM-py3`, built for Grace Blackwell) is used with its own
PyTorch as soon as its tag carries Python 3.13 or newer; the 25.xx tags carry 3.12, and the
build stops and says so. The tags could not be checked from where this was written (the
registry was not reachable): look at the NGC catalogue for the newest arm64 tag and its
Python. The version names here that were checked: `python:3.13-slim-trixie` (amd64, arm64),
PyPI's torch 2.16 (CUDA 13.2 wheels for x86_64 and aarch64), Godot 4.4.1 (x86_64 and arm64),
VirtualGL 3.1.5 (amd64, arm64), `nginx:1.30-alpine` and SearXNG's image (amd64, arm64).
Whether PyPI's wheels hold kernels for GB10 (sm_121; they carry sm_120, which it runs) was
not seen on the machine: `./hbp as-life python -c "import torch; print(torch.cuda.get_arch_list())"`.

**A card older than Turing** (a GTX 1080: Pascal, compute capability 6.1) cannot run that
image: its CUDA 13.2 torch has code for sm_75 to sm_120 only. On such a PC `./hbp` builds the
**Pascal helpers' image** (`hbp:pascal`) from the same Dockerfile with `torch==2.7.1` from
PyPI, PyTorch's CUDA 12.6 build, whose code runs from sm_50 to sm_90 (the wheel's own
`CUDAConfig.h` says so); no bitsandbytes, and its build checks its torch has Pascal code.
It runs the senses and the speech recogniser in fp32, never the teacher, a core shard or the
life ([hardware.md](hardware.md#cards-older-than-turing-the-gtx-1080s-as-helpers)).

## What each machine must reach

| From | To | Port | For |
|---|---|---|---|
| Spark (its door) | world PC | TCP 8800 | the life in its world (WebSocket) |
| GPU PC | Spark | TCP 47475, 47476 | teacher host, feature host (TLS-PSK, enrolled) |
| phones running aux brains | Spark | TCP 47475 | aux brains (TLS-PSK, enrolled) |
| world PC | phones / small PCs | TCP 8080 / 11434 | the people's models |
| world PC | GPU PC | TCP 8300 | visitors' spoken words (the ASR host) |
| Spark (its door) | anchors' machine | TCP 2222 | the daily anchor (ssh, one forced command) |
| Spark (its door) | gateway PC | TCP 47480 | its computer's look-ups (TLS 1.3, a pre-shared key; the Spark's address alone) |
| gateway PC (`gateway`, `searxng`) | the internet | TCP 80, 443, 8080, 8443; DNS | search and pages, read-only |
| your PC / headset | world PC | TCP 8800 | visiting |
| your browser, researchers' PCs | Spark | TCP 8080, 8090 | the life's page and research API; the research page |
| your browser | the main machine | TCP 8070 | the console |
| every other machine (its agent) | the main machine | TCP 47477 | the machines' agents' link (TLS 1.3, each its own key) |
| the main machine | every machine, broadcast | UDP 47483 | where the main machine is now (signed under each machine's key; listened for, never answered) |
| the main machine | phones / small PCs, broadcast | UDP 47474 | the coordinator's beacon (signed under the devices' beacon key) |

Ports are published on IPv4 only, and the Spark's door answers home-network addresses
only. After set-up you can cut every machine off the internet but the gateway PC's
gateway (`gateway`, `searxng`: outbound HTTP, HTTPS and DNS, from their own namespace):
`./hbp offline` says how on each machine (below, "Cutting the machines off").

## The DGX Spark

```bash
./hbp setup spark     # your name; the world PC; the anchors' machine (or later); the gateway PC (gpupc)
./hbp fetch           # the teacher's tokenizer and the donor (Qwen3.5-2B) into the models volume, and the
                      # books its nights replay (Gutenberg, ~15 GB; --corpora: speech too)
cp world-being-token world-admin-token ~/.config/hbp/    # from the world PC (below); chmod 600
./hbp up              # then ./hbp status, ./hbp logs life -f, ./hbp check
```

`setup` asks five things: **your name** (as you will tell it to the life), **the world
PC** (its name or address on the home network), **the anchors' other machine** (a NAS or
another PC that keeps the record's daily fingerprint; Enter for later, then `./hbp setup spark
--anchors HOST`), **the gateway PC** (`--gateway`: the PC that runs its computer's gateway, the
32 GB GPU PC; Enter for later, and its computer has no connection until then) and **this
Spark's name or address** (Enter for its host name); on one machine, `all`, only your name,
the anchors' machine and this machine's name. Set up again, it asks none of them again: an
option changes one. Everything else has a default you can give on its command line
(`./hbp setup --help`): the preset (`--preset spark-donor`), its senses (`--modalities
text,hearing,vision,scene`; without `vision` it does not see), more options for `run_life.py`
(`--life-args`),
your visitor name in the world (`--avatar Owner`, the name it listens to for being named).

`setup`, and `up` every time before anything starts, provisions
(`deploy/container/provision.py`, run as root in a container with no network and only the
capabilities to give files their owners; it is what `deploy/accounts.sh` did): the life's own clone of the code (from the image's, the first
time, as the self-change gate's account: below), the record's folder and modes, one research token in two copies (the record's, the
life's), the owner's page token (`~/.config/hbp/page-token`, yours, and the life's copy),
the life's copy of the world's **being token** (never the admin token), the anchor key (the
record's own, made by `setup`) and its settings for the gateway and SearXNG. It prints the
anchor key's line for the anchors' machine (also in `~/.config/hbp/anchor-key.pub`), and
where the pages are:

- `https://spark:8080/mind`: the life's page; it asks for the page token once per tab
  (`~/.config/hbp/page-token`). The research API is on the same port with its own token.
- `https://spark:8090`: the research page, with the research token.
- `https://spark:8070`: the owner's console, with the console token (below, "The owner's console").

**The pages' ports.** These are the defaults. Where another program on the machine has one of them,
choose others: `./hbp setup spark --console-port 18070 --life-port 18080 --research-port 18090`
(any of the three; kept in `hbp.json` as `ports`), then `./hbp up`. The door listens there, its
plain-HTTP answer sends a browser to the https address on the port it came to, and every link
follows: the console's (to the life's and the research page), `./hbp console url`, what `./hbp up`
says, `./hbp check`, a researcher's handover line, and `./hbp visit --research NAME`, which takes the
life's page's port from these settings. While the life grows up (its accelerated days), the door
shows a progress page in place of its "502 Bad Gateway" (the service `progress`).

All three are served over TLS with a certificate `./hbp up` makes on this machine (yours, in
`~/.config/hbp/door-tls`, never sent anywhere): the browser warns on the first visit, and you
accept it only once it shows the SHA-256 fingerprint `./hbp up` printed (`./hbp console url` says
it again). A tool on another PC trusts it from a copy: `HBP_DOOR_CERT=door-cert.pem`.

Both answer the home network only, under a home-network name (an address, a single-label
name, `.local`, or a name in `--home-names`), through the door, which hands the page each
client's own address; Docker's own networks never count as home
([security-review.md](security-review.md), "In containers").

**You, as a visitor.** `./hbp up` also registers you in the research registry, once, under
your visitor name (`--avatar`, the name the life listens for, `Owner` by default) with the
role `owner` (pseudonym `O01`; the owner's role needs no consent record), as the record's
account, the way `./hbp participants add` does. Your join token goes to
`~/.config/hbp/owner.token` (yours alone, 0600), and the world's visitors file is written
with you in it: on one machine it goes straight to the world; otherwise `./hbp up` says to
copy `~/.config/hbp/visitors.json` to the world PC's `~/.config/hbp/` and run `./hbp visitors
--install` there. Each later `up` only looks; if `owner.token` is missing it issues you a new
one (`participants token`, which stops the old one) and says so. `./hbp visit` joins with
that token, never with the world's admin token: a visit needs no more than to be let in
under your name.

The life's settings are `~/.config/hbp/life.env`, written from `hbp.json` by `./hbp`
(`./hbp setup spark --life-args ...` to change them; `./hbp up` to apply). It runs its
infancy first (two accelerated days in the reference house, an hour or two), then lives in
the world in real time. Its night runs inside it, its daily battery at 05:30 beside it in
its own container, the daily anchor at 06:10 and the weekly walk on Sundays in
`record-jobs`, all by the house's clock (below).

**Its computer's gateway** runs on the gateway PC (below); here the web relay starts with
the rest and asks it, once the two are paired: `./hbp pair gateway` prints a join code for
the gateway PC (the key, and this Spark's address, the one it will answer). Your own names to
strip and sites to block: `~/.config/hbp/web-names.txt`, `web-blocklist.txt` (then `./hbp
up`); the names never leave the Spark. On one machine, or with `./hbp setup spark gateway`,
the gateway runs here instead ([computer.md](computer.md), "Where it runs").

**Commands as the life** go through `./hbp as-life COMMAND`: in the life's running container
(its account, its network, its mounts, `umask 077`), or a fresh container of its own when it
is stopped. That is what `deploy/as_life.py` was for the accounts (a transient unit with the
life's sandbox); here the sandbox is the container itself, so the two cannot drift.

**Its code is not its own to write** ([self-change.md](self-change.md#the-gates-own-process)).
Every account, and what it may write of the life's:

| Account | Runs | Of the life's code |
|---|---|---|
| `hbp-life` (10001) | the life (`life`), its battery | reads its clone; writes only its own folders in it (`checkpoints/`, `workspace/`, `corpora/`, `research/`, `experiments/`) and `.config`, `.brain`, `.cache` in its home, which is root's (0751). Every library's cache (torch, CUDA, Triton, the XDG folders) goes in that `.cache`: `deploy/caches.env`, given to its container as an env file (the GPU hosts keep theirs in their home's volume, the speech recogniser in a volume of its own) |
| `hbp-selfchange` (10008) | the self-change gate's own process (`selfchange`) | owns the clone (umask 022): the one account that writes it, by a change that passed the gate, an undo, or your merge (`./hbp update`) |
| `hbp-gate` (10005) | the gate container (`gate`) | a copy of a candidate, staged by the gate's process, in its own sandbox |

The life sends a change (a diff and its reason) to the gate's process over a socket
(`/run/hbp-selfchange/selfchange.sock`, read-only to it; the gate reads who asks from the socket)
and reads back the verdict; it can neither apply one itself nor approve one. Yours: `./hbp changes`
(the list), `./hbp changes show ID`, `./hbp changes approve ID` (a change that waits for you),
`./hbp changes undo ID`. The gate's own mode follows `--self-change` in `--life-args` (`propose`
in a robot body); the life can only ask for a stricter one.

**The self-change gate's own sandbox.** The gate tests a change to the being's own code in
a sandbox of namespaces (`brain/guard/containment.py`), which Docker's default seccomp and
AppArmor profiles refuse inside a container. The gate's own process, which may write the life's
code, is given no exception for it: its tests run in the gate container (below), which has one.
The life's container has the same profiles for its helpers (a helper it approves itself runs
contained there), on by default on the Spark (`deploy/compose.selfchange.yaml`): Docker's own default
seccomp profile plus what the sandbox needs (`deploy/container/seccomp-life.json`), and
the AppArmor profile `hbp-life`, Docker's `docker-default` plus the same
(`deploy/container/apparmor-hbp-life`; [deploy/container/README.md](../deploy/container/README.md)
says what each allows and why). Nothing machine-wide changes:
`kernel.apparmor_restrict_unprivileged_userns` stays as DGX OS has it.

`./hbp setup spark` puts `hbp-life` in `/etc/apparmor.d/` (AppArmor loads it at every boot,
before Docker starts the life again) and loads it with `apparmor_parser -r`. That needs
root: it asks for your password through `sudo`, or prints the two commands to run (with
`--yes`). `./hbp up` and `./hbp update` load it again when it changed, and do not start the
life without it. On a machine without AppArmor it is skipped (Docker ignores the option
there), and the seccomp profile is what holds.

**The GPU and the sandbox.** The kernel lets the sandbox mount a `/proc` of its own only where
nothing is mounted over the container's, and NVIDIA's runtime hook mounts a tmpfs at
`/proc/driver/nvidia` in every container it gives the GPU. So the life gets its GPU another
way (for its helpers' sandbox), and the gate runs its contained work where there is no GPU:

1. **CDI first.** `./hbp setup spark` (as root, through `sudo`) writes NVIDIA's spec
   (`nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml`) and the life's own copy,
   `/etc/cdi/hbp-life.json` (vendor and class `hbp.local/gpu`): the same device nodes, driver
   libraries, environment and hooks, without anything it would mount under `/proc`
   (`deploy/container/cdi.py` says what it leaves out and why; `./hbp setup` prints it). The
   life asks for `hbp.local/gpu=all` under `runc` (`deploy/compose.life-cdi.yaml`), so neither
   NVIDIA's hook nor its runtime touches its `/proc`. It also installs `hbp-cdi.service`,
   which writes both specs again at every boot before Docker starts the life (a driver update
   renames the libraries a spec names). Where Docker or the toolkit has no CDI, or the spec
   cannot be written, the life keeps NVIDIA's runtime reservation
   (`deploy/compose.life-gpu.yaml`) and `./hbp setup`, `./hbp up` and `./hbp check` say why.
   `--no-gpu-cdi` chooses the runtime yourself. The other machines' GPU containers (the
   world, the feature, teacher and ASR hosts) keep NVIDIA's runtime: nothing in them makes
   namespaces of its own, and the runtime needs no spec kept current.
2. **The gate container.** Beside the life runs `gate` (`brain/guard/sidecar.py`): CPU only,
   no GPU, no network, the life's own seccomp and AppArmor profiles, an account of its own
   (`hbp-gate`, 10005), memory, CPU and process limits (`./hbp setup` keeps them in
   `hbp.json`: `gate_memory`, 16g, and `gate_cpus`, 4). It has only what the gate's own process
   stages for a run (read-only) and its socket, which answers that process's account alone
   (`hbp-selfchange`; the life does not even mount it). The gate's process stages a copy of the
   changed code there, and the gate container runs the whole suite on its own copy in its own
   sandbox and answers with the result. A helper the life approves itself needs the life's own
   sandbox: where that does not hold, the helper waits for you.

**Which is in use, and why**: the life's start says it (`./hbp logs life | grep self-change`):
`[self-change] the gate's own process decides its changes (auto)` and `... run contained in the
gate container, is kept by the gate (auto)`, or `... waits for the owner (propose: why)`; and,
for its helpers, whether its own containment holds. Without the gate's process it says
`[self-change] OFF: why`, and every change is refused. `./hbp check` has the same in rows of its
own: "life's GPU" (`CDI (...)`, or NVIDIA's runtime and why), "life: its own code" (read-only
to it, its workspace its own), "life: its helpers' sandbox", **"self-change: where it is
tested"** (asked of the gate's process as the life: "in the gate container"; red when nowhere,
or when the gate does not answer), "self-change gate" (its account, no network, its mounts, the
life's home root's and its code the gate's), and the gate container's: "gate container" (its
account, no network, no GPU, its mounts, its limits, the life's profiles), "gate: its
sandbox", "gate: what Docker's default refuses", "gate: who may ask" (the gate's process is
answered, another account refused).

**A self-change applied automatically**, to see it once: `./hbp compose run --rm --no-deps -T
selfchange run python /opt/hbp/code/deploy/container/selfchange_trial.py` ends `Kept by itself:
passed the whole test suite, contained in the gate container ...` (a throwaway repository in
`/tmp`, nothing of the life's). The being's own: `./hbp changes` lists them, `applied` with the
author `Self-change` in its clone's history. Where the gate asks instead, the log and `./hbp
check` say why. To leave the profiles (and the gate container) out: `./hbp setup spark
--no-self-change-sandbox`; then every change waits for you.

## The owner's console

One page in your browser for everything you do with the life: `https://spark:8070/` (your main
machine's name), from the home network. It asks once per tab for **your console token**,
`~/.config/hbp/console-token` on the main machine (yours alone; `./hbp console token` makes it, and
`./hbp up` does too). It is not the page token: no container is ever given it.

| Section | What it shows | What it does (each asks you first, then is written to the record) |
|---|---|---|
| **Talk** | the life's own conversation page (camera, microphone, what it says) | |
| **Mind** | the live mind page (its regions, the self, its choices, its tools) | approve or reject its tools, as on `/mind` |
| **Machines** | every machine as a card: its GPUs (name, memory, compute capability), RAM, CPU, load, health, last report (an absent one greyed, with when it last reported); every part (the life and its brain, the teacher, the senses, the world, the speech recogniser, the household's models, its advisor, the web gateway, core shards) as a block on the card that runs it | drag a block to another card or machine (or tap it, or press Enter on it, and choose): a preview says what it needs of the memory there, what is free, the brain's seconds a moment against a tick of the world, 0.2 s (real time; slower, the world waits for it), on each way it can be held (resident on a large card, then offload, then the CPU, in that order of preference), how fast it learns there, and what restarts, before you confirm (`./hbp place`); pair a new machine (`./hbp add`: its join code, and what to run on it once); make another machine the main one (`./hbp main`), and see each machine find it again; remove a machine (`./hbp remove`); below the machines: the world's library and its person-runner (`./hbp setup world`), the visitors file again (`./hbp visitors`, given to the world here or on the world PC through its agent), the anchors' machine (`./hbp setup spark --anchors`, with the line to let its key in there), and Start, Stop and Update for everything here (`./hbp up`, `down`, `update`). The card of the machine that holds the life shows its name, how it is, and its tick: the brain's and the world's share of it, against a tick of real time (`./hbp life latency`). A part that cannot be moved now (the life and the world while it is away on a trip, a teacher by night on the senses' card) is not draggable, and says why when pressed |
| **Scale** | `./hbp fit`'s sizes as a chart: each brain's day and night need against what the machine has, whether it fits, its seconds a moment against a tick of the world (0.2 s), how its nights train; the recommended and the largest marked; how fast it learns on each path (world hours an hour by day and in its infancy, night windows an hour: `brain/growth/speed.py`'s figures, estimated or measured) | what-ifs (twice the RAM, another card in a machine, another PC, a Spark, a rented GPU, a machine taken away: `./hbp fit --with/--without`); set the size a new brain is born with (`./hbp fit --apply`); time the brain here on each path (`./hbp fit --measure`, the life stopped first); grow the living brain (`./hbp grow`, after its `--plan`) |
| **Nights** | last night's phases (what each did, kept or undone, cut short), what of the brain trained on a partial night, its changes to its own code; the rotation of layers over the next nights; its teacher by night; who writes its code changes (the code writer, its home advisor, or no one: then self-change is off, and the page says why) | approve or undo a change of its code (`./hbp changes`); place its teacher by night beside the advisor, or off (`./hbp place night-teacher`); the code writer on or off, its model and its budget a night, its home advisor on or off (`./hbp code-writer`: your API key stays a terminal step) |
| **Data** | the last good backup and the nights you can go back to, the full backups (the keys included) in your folder for them, where backups go, the disk and the days it lasts, where the life is (home, a newborn, or away on a trip) | back up now (the nightly backup, or a full one into the folder), restore a night or a full backup (`./hbp restore`; then start it, once the withdrawals since are run again), change where backups go, send it on a training trip, a newborn to grow up on a rented GPU (`./hbp trip out --infancy`), bring it home |
| **Research** | the record as its writer says it (and a welfare pause); researchers and guests registered; what the console did (its log) | lift a welfare pause, with your reason (`./hbp resume`); register a researcher or a guest under the consent they signed, their files, their consent again, forget them (`./hbp participants`); your voice and face into its people memory, from a recording and a photo you upload (`./hbp enrol`: each checked as what it says it is, size-limited, kept owner-only for the hour it is used); the embodied measures (`./hbp life embodied`); links to the research page and blind coding (the research token) |

**How it runs.** The page runs nothing. A small manager (`brain/console/manager.py`) on the main
machine answers it, as you (a systemd user unit, `hbp-console.service`, that `./hbp up` starts;
`journalctl --user -u hbp-console` is its log), on the loopback address only: the door serves it
on port 8070 to the home network. It runs nothing but a fixed list of `./hbp` commands, each
argument checked; every action is a proposal you confirm (typing a word for those that cost
something), logged in `~/.config/hbp/console/actions.jsonl` and written to the record as yours
([security-review.md](security-review.md#the-owners-console-and-its-manager-added-after-the-review)).
To keep it running when you are logged out: `loginctl enable-linger $USER` (`./hbp up` says so
when it is needed). Without a systemd user manager, `./hbp console serve` runs it in a terminal.

**Where each part runs** is the placement plan ([below](#the-placement-plan): one file, read and
written through `brain/placement.py` alone). `./hbp place` shows it, `./hbp place --auto` takes what
`./hbp fit` places, `./hbp place senses xeon:1` moves one part (`./hbp place people xeon:cpu`: on no
card, `./hbp place brain xeon:0 --mode offload`: how the brain is held); each is checked against the
cards (a teacher never on a card older than Turing, a gateway never on a card), saved with who wrote it,
and applied here with `./hbp up`, each GPU container on its card. The brain (the life itself) and the
world keep what they lived: they move to another machine with their data, never by a stop and a start.

**Other machines, and moving parts between them.** In the console, Machines, *Add a machine*: its
name, and optionally its card and what it may run; *Pair it* runs `./hbp add NAME` and shows one line
for the new machine, with a Copy button, and then waits for it. That line,
`./hbp add --join CODE --agent AGENTCODE --yes`, is all that is typed there (after Docker, its
driver and this repository, once: the dialog lists them): it joins, sets up the roles its card can
run (the ones named, else its suggestions, never the gateway or a core shard unless named), keeps
its machine agent (which `./hbp up` there keeps running as you, and through which the console moves
parts onto it: [security-review.md](security-review.md#the-owners-console-and-its-manager-added-after-the-review)),
fetches the models those roles serve and starts. When its agent connects the console says so and
offers to place every part as `./hbp fit` would; from then on everything about that machine is done
from the page. A machine cannot be added from the page alone: nothing joins a house its owner did
not run that line on.
A part that keeps nothing of the life (the senses, the speech recogniser, the teacher, the
household's models, the web gateway) moves by the plan: each machine's agent stops or starts its
part. The household's models are their own service (`people-models`, below), their model fetched
where it is missing; the world's household file then names them for each person by itself. The web
gateway runs where the plan puts it: the main machine makes a new key for the machine it goes to and
sends it, with the code writer's settings (and your API key, where the main machine holds it), over
that machine's agent link; the old one's key is removed and its gateway stops
([security-review.md](security-review.md#the-owners-console-and-its-manager-added-after-the-review)). The world moves with everything it keeps, `./hbp move world xeon:1` (or from the console):
never in the night; paused, packed with every file's digest, sent over the home network, landed and
checked on the new machine (nothing missing, the household's memories loading), then started there;
if anything fails it runs where it was, as it was, and the old machine keeps its volumes either way.
The new machine must be set up for it first, with its volumes left empty for it (`./hbp setup world
--no-build` there, then `./hbp build`: not `./hbp up`, nor setup without `--no-build`, which fill
them, and a move never lands over anything). The brain (the life) goes to another machine with the
main role (below): dragging it there, or `./hbp move brain laptop:0`, is `./hbp main laptop:0`, and
that machine needs nothing set up for the life first: before anything stops here, it builds the life's
image where it has none and fetches the models the life needs where they are missing (the teacher's
tokenizer and the donor of the life's preset, the advisor's model where the advisor follows the life,
the household's voices where the world runs there: `./hbp fetch --missing`), each checked as `./hbp
fetch` takes it. So it needs the internet once for them (a machine cut off with `./hbp offline`:
`--undo` there first); without them the handover is refused, nothing stopped, saying what is missing.
A world moved there fetches its voices the same way, at its check.
The agents' link uses TLS with a pre-shared key, which Python's `ssl` does from 3.13 on. Nothing
needs installing for it: where the machine's own Python is older (Ubuntu 24.04's 3.12), the console's
manager and the agent still run as your own processes with it, and only the link's TLS runs in a
small container of the image the machine already has (its Python 3.13: `brain/console/link.py`),
started and stopped with them. Both are your systemd user units; `./hbp setup` turns lingering on
(`loginctl enable-linger`, or it says the one `sudo` line to run) so they start at boot, before
anyone logs in, and keep running after you log out.

**Making another machine the main one.** The main machine is the one with the life, its record and
its device coordinator, the console's manager and its door, the placement plan, the machines' list
and every machine's key. Any machine whose agent is connected can become it: in Machines, *Make it
the main machine* on its card (choose where the brain is held there; type its name to confirm), or
`./hbp main gamer:0 --yes`. At a quiet moment (never in the life's night) the life pauses here, and
a full backup goes to that machine over its own agent link, encrypted (TLS with its key), every
piece checked by digest: the life's volumes and your settings folder (the console token, the
agents' keys, the backup's key, the tokens, the machines' list, the console's log), never through a
container. There it is checked as a move is (every file's digest, the record's chain, the checkpoint
and the memories loading), the life's volumes are put in place, its own settings take the main role
(its own set aside first), and `./hbp up` starts the life and the console, with the same console
token. Then every other machine is told the new address, and this machine becomes an ordinary one
of the house: its agent paired with the new main machine, its other parts still running (the world,
its GPU hosts, the gateway, which now answers the new main machine alone, with a new key), its copy
of the life kept, stopped, never started again (`./hbp moved` shows it). The page says where the
console is now; the record gets your rows. **If anything fails before the life runs there,
everything stays here exactly as it was**, and the new machine puts its own settings back. A core
shard (its cable) or a robot body ties the main role to this machine: remove the shard, or bring the
life home from the robot, first. If the nightly backup's key was let in on the backup machine only
from this machine's address (`from="..."`), let it in from the new one's too, once.

**Every machine finds the main machine by itself.** Nothing is paired again. A machine whose agent
is connected at the handover is told over its link; one that was off, asleep or away (or every
machine, after a restore on a new disk) hears the main machine's announcement, signed under its
own agent key, and goes there with that key: it keeps the new address only once the handshake
there completes. It then points its GPU hosts' device codes at the new main machine (the same
device, its address replaced), and on the gateway PC its gateway at it, and `./hbp up`s. Machines
shows each one as it comes back. Phones and small PCs that run a worker by hand hear the
coordinator's own beacon, which the console's manager sends on the home network
([distributed.md](distributed.md)); where Wi-Fi drops broadcasts, start them with `--coordinator
NEWMAIN:47475`.

**When the main machine is gone** (its disk, or the machine): on the new machine, once, as you:
clone this repository, `./hbp restore /mnt/backup/hbp-2027-01-10` (a full backup: it brings your
settings back with every machine's key, and this machine's address), `./hbp build`, `./hbp restore
/mnt/backup/hbp-2027-01-10` again (the volumes), then `./hbp up`. Every other machine finds it by
itself, as above. A night of the nightly backup holds no keys: restored on a new machine, every
machine and device is paired again ([operations.md](operations.md#9-backups-and-what-they-mean-for-forgetting)).
So keep full backups: Data, *Full backup now*, into a folder of yours (a disk, a NAS mounted on the
main machine; `./hbp backup --set-folder PATH`, then `./hbp backup --folder`).

**Removing a machine.** Its card's *Remove*, or `./hbp remove laptop --yes`. Refused for the main
machine, and for one that holds the life or the world (move them first). Its other parts are placed
again as `./hbp fit` places them on the machines that stay (or nowhere, for you to place: `--parts
none`); its device is revoked in the life's registry, its agent's key removed (its link closes),
and it leaves the machines' list. Its own data there is not touched (`./hbp down` there stops what
it still runs). It can be added again later, paired anew.

**What a machine runs can change.** A part moves onto any machine whose card can run it, whatever it
was set up for when it joined: its agent sets the host up there (`./hbp setup gpu`, as you), and a
host that reaches the life's coordinator (the senses, the teacher) gets that machine's device code
from the main machine over the same link, never typed. What its card cannot run is refused, with why
(a teacher on a card older than Turing, a borrowed model on a Spark).

**To see it without the machines:** `python -m brain.console.demo --set owner` (stand-in machines:
a 12-core Xeon with 128 GB, a GTX 1080 and a GTX 1070, a laptop with an RTX 2060, and a gaming PC
with an RTX 4090 and 128 GB the main role can be handed to; `--set spark`: the Spark set), then
`http://127.0.0.1:18070/` with the token it prints. It runs nothing: what you ask for is told as a
story (a handover step by step, then each machine finding the new main machine, the last one later).

## The world PC

```bash
./hbp setup world     # the GPU PC's name or address (visitors' speech), your library folder;
                      # its tokens: ~/.config/hbp/world-admin-token, world-being-token
./hbp fetch           # your own files in world/realistic/assets/, if any, into the world's volume
./hbp up
```

Copy `world-being-token` (and `world-admin-token`, for your tools there) to the Spark's
`~/.config/hbp/` (`chmod 600`), then `./hbp up` on the Spark gives the life its copy.

Nothing is downloaded for the house: it is drawn as the project draws it. Textures, models
or figures of your own go in `world/realistic/assets/` ([realistic-world.md](realistic-world.md),
"Your own files"); `./hbp fetch` copies them into the world's volume, and `./hbp compose
restart world` shows them.

**How it renders the being's eyes.** The world server renders on the GPU without a monitor:
Xvfb gives Godot an X display and VirtualGL's EGL back end sends its OpenGL to the NVIDIA
GPU (`NVIDIA_DRIVER_CAPABILITIES` with `graphics`; nothing privileged, no X server on the
GPU). That is Godot's OpenGL renderer (the compatibility one). For its Vulkan renderer
(Forward+: global illumination, every `--quality`) on a world PC with a desktop, `./hbp setup
world --display :0` uses your desktop's own X server (allow it once: `xhost
+SI:localuser:#10010`; anything that talks to that X server can see your desktop). Without
a GPU it renders on the CPU (`--render cpu`: Mesa's llvmpipe, which is how the tests here
run it). [realistic-world.md](realistic-world.md), "In a container", has the details.

**The household's models** run as a service of the deployment: `people-models`, llama.cpp's own
server (pinned by digest, as the advisor's: `deploy/compose.people-models.yaml`), one slot of 4,096
tokens for each of the four people, on the card or the CPU the placement plan gives them (`./hbp
fit` places them; Machines, or `./hbp place people xeon:cpu`, moves them). `./hbp fetch` makes its
model where it runs, as it makes the advisor's: Qwen3-1.7B from Qwen's own repository at a pinned
revision, every file checked against its pinned SHA-256, converted and quantized (Q4_K_M) by
llama.cpp's own tools with no network, its header read and a sample asked of it, then kept with a
manifest of its digest (`scripts/people_model.py`; no one else's re-upload). `./hbp` writes each
person's "mind" into the world's household file (`~/.config/hbp/household.json`, from
`world/household.json`) where the world runs: `http://people-models:8081/v1` beside it, else the
models' machine's address on port 8081. A mind of your own (a phone's: "Phones and small PCs" below)
is never changed. The person-runner (the people acting on their own, with the world's admin token)
is on by default where the world runs beside the life (`./hbp setup world --no-people` turns it off,
`--people` on elsewhere). `./hbp check` shows the model and the server. An endpoint off the home
network is refused.

**The library** (`--library /mnt/nas/library`): your films, books and music, read-only;
the television, the study shelf and the radio hold them.

**Who may join, and as whom** (`docs/research/visiting.md`, "Join tokens"). The world
lets in only peers on the home network; it refuses anyone joining as the being without the
life's token, and anyone joining under a researcher's name without that person's join token.
The visitors file (names and their tokens' SHA-256) is written on the Spark by `./hbp up`
(you, the owner) and `./hbp participants ...`, and copied to `~/.config/hbp/visitors.json`
there; where this PC's agent is connected (it was added with `./hbp add`), the main machine sends
it with the world's part and `./hbp up` here installs it, so the console's *Visitors file again*
is all; otherwise copy it here and run `./hbp visitors --install` (the world reads it again by
itself). Guests only with `--world-args --allow-guests`.

## The GPU PC

```bash
./hbp pair gpu-pc                                 # on the Spark: prints a join code
./hbp pair gateway                                # on the Spark: and one for its computer's gateway
./hbp setup gpu gateway --join <CODE> --gateway-join <GATEWAY CODE>   # here: the hosts, and the gateway
./hbp fetch                                       # DINOv2-B, Whisper turbo, the speaker model, Qwen3.5-9B;
                                                  # SearXNG's image
./hbp up
```

**The gateway** (the role `gateway`, on the 32 GB GPU PC by default): `web-net`, `gateway`
and `searxng`, behind their own firewall, which lets them reach the public internet and
never the house, and lets the Spark's address alone reach port 47480; the gateway wants the
key from the join code there (TLS 1.3), and its log keeps no query and no address
([computer.md](computer.md), "Where it runs"). One code at a time works too: `./hbp setup gpu
--join <CODE>`, then `./hbp setup gateway --join <GATEWAY CODE>` (the roles add up). `./hbp
check` here shows its firewall, SearXNG, and that it refuses the house.

### The writer of its code changes

Its nights may change its own code; the change is written by the Claude model you choose,
through the Anthropic API, at night only ([self-change.md](self-change.md#who-writes-its-code-changes):
what leaves the house, what it costs). It runs beside the gateway, on the gateway PC: the key
and the internet stay there, and the Spark stays offline.

1. **An API key.** In the Claude Console (<https://platform.claude.com>), create an API key
   for this (a workspace of its own, with a spend limit, is a good idea), and save it in a
   file only you can read, on the gateway PC: `umask 077; cat > ~/anthropic.key` (paste the
   key, Enter, Ctrl-D), or `chmod 600` the file you saved it in.
2. **Give it to setup, with your model**, on the gateway PC (there is no default model: name
   the Claude model you chose):

   ```bash
   ./hbp setup gpu gateway --code-writer-key-file ~/anthropic.key --code-writer-model MODEL
   ./hbp up
   rm ~/anthropic.key          # setup copied it into ~/.config/hbp/code-writer.key (owner-only)
   ```

   Setup refuses without both a key and a model, and refuses a key file others can read.
   The budget a night is yours too: `--code-writer-requests 5 --code-writer-input-tokens
   250000 --code-writer-output-tokens 60000` (the defaults), and `--code-writer-prices 4,20`
   (dollars per million input and output tokens of your model) for what `./hbp check` says a
   night at the cap costs: $2.20 at those defaults. `--no-code-writer` turns it off and removes
   the key.
3. **On the Spark there is nothing to set**: its code relay asks the gateway PC over the
   paired link (`./hbp pair gateway`) whether it has a code writer, and its nights use it if
   it does. `./hbp up` on the Spark starts the relay.
4. **Check it**: `./hbp check` on both machines shows "code writer: configured" and
   "reachable"; `./hbp check --code-writer` also makes one very small request to see "the key
   accepted" (a few tokens). `./hbp status` shows tonight's use against the budget. The
   exchanges are `code_writer` rows in the record ([research/capture.md](research/capture.md#what-is-captured)).

On one machine (`./hbp setup all`, or `./hbp setup spark gateway`) the same flags put the
code writer beside the gateway there, and its relay asks it on a socket. Without containers
there is no code writer: its voice (`--voice`) writes its code changes, if it has one.

**From the main machine, or the console.** `./hbp code-writer` says who writes its code changes;
`./hbp code-writer --on --model MODEL --key-file ~/anthropic.key` turns it on from the main machine
whichever machine runs the gateway (the key is copied there owner-only, and goes with the gateway, over
its machine's agent link, to the machine the plan puts it on); `--off`, `--requests N`,
`--input-tokens N`, `--output-tokens N` and `--prices IN,OUT` change it. The console's Nights sets the
same (on or off, its model, its budget) as a proposal you confirm, typing the model's name to turn it
on; it never takes the key: that stays a terminal step. Where the code writer is not there (no key
yet, or off), **its home advisor writes its code changes**, where the advisor runs beside the life
([advisor.md](advisor.md)): the same two requests, the same checks of what may be changed, the same
gate, but only small files (its server holds one conversation of 8,192 tokens), at most six requests
a night, never on a night it yields its memory (`world/home_writer.py`). `./hbp code-writer --no-home`
turns that off. `./hbp check` is red where a gateway runs without the code writer and nothing writes
in its place: then self-change is off, and the console's Nights says so.

**Two GPU PCs, a 32 GB and a 16 GB card** (`--preset spark-max` on the Spark, the largest
brain that fits it: [hardware.md](hardware.md)). `--card` says which plan a PC follows
(`brain/machines.py`), and so which hosts it runs and which models it fetches:

```bash
# the 32 GB PC: the teacher (Qwen3.5-27B in 4-bit), the frozen senses (DINOv2-L, Whisper's
# encoder, the speaker model) and its computer's gateway (in the PC's memory, no GPU)
./hbp setup gpu gateway --card 32gb --join <CODE> --gateway-join <GATEWAY CODE>
./hbp fetch && ./hbp up
# the 16 GB PC: the world PC, and the speech recogniser beside it (Whisper large-v3)
./hbp setup world gpu --card 16gb
./hbp fetch && ./hbp up
```

`--hosts features,teacher,asr` overrides a card's hosts, `--serves PRESET` the Spark preset
whose senses and teacher it fetches. `--card 8gb-pascal` is a GTX 1080's (below, "Adding a
machine"): `./hbp setup gpu` gives it by itself where `nvidia-smi` says the card is older than
Turing, and stops, saving nothing, where a card cannot run what it is set up for ("the
teacher needs Turing or newer: this card is Pascal (6.1); ..."). `./hbp check` on each says whether what it runs fits
its card (by the plan's estimates against the card `nvidia-smi` reports), and on the Spark
whether the preset fits it day and night. The 27B teacher, DINOv2-L, Whisper large-v3 and
Qwen3.5-4B-Base could not be confirmed on Hugging Face from where this was written: `./hbp
fetch` says so plainly if a name is not there.

The ASR host answers the home network on port 8300 (Whisper large-v3-turbo, fp16; it
never writes audio or words to disk). No host downloads a model: `./hbp fetch` is the one
download, into the models volume, which every container that uses it mounts read-only.
On one machine with the world PC: `./hbp setup world gpu`.

## The anchors' other machine

```bash
./hbp setup anchors --key 'ssh-ed25519 AAAA... hbp-record@spark anchors'   # the line ./hbp up printed on the Spark
./hbp up
```

Its log is append-only even for its own account (`chattr +a`, where its volume's file
system keeps the attribute; it says so if not), and the key may only run
`deploy/anchor-append.sh`. On the Spark, give the machine (`./hbp setup spark --anchors
nas.lan`) if you did not before, and `./hbp up`; `./hbp record --net -- python -m
brain.research.anchor push --root /srv/hbp/research --key /srv/hbp/record/.ssh/hbp-anchor
--ssh hbp-anchor@anchors` anchors at once (the first walks every row).

## One machine for everything

`./hbp setup all` on one GPU machine with enough memory for the brain, the world and the
hosts: the world and the GPU hosts join the life's internal network, so it reaches them
there; nothing else changes. It asks your name, the anchors' machine and this machine's name
on the home network (no world PC: the world is here).

**With cards that cannot train the brain** (older than Ampere: two GTX cards, say) and the RAM
to hold it, the brain lives in the machine's RAM: on the CPU, or with its heaviest layers
computed on a card (`brain/compute.py`, `brain/offload.py`), and each part on its own card.
`./hbp setup all` writes that placement plan by itself; [first-deployment.md](first-deployment.md)
is the whole first day on such a machine.

### A new life

A new life on the same settings (its home, the `life-home` volume, made anew: a fresh start, or a
life restored from a backup) keeps a registry of its own devices, and the feature and teacher hosts
still hold the join code of the life before it. The life refuses that code at every handshake:
its training waits for its senses, "no connected host serves vision, hearing", for ever. Pair
them again, then start them with the new code:

```bash
./hbp pair hosts      # one machine: the hosts beside the life, paired anew (their old device revoked)
./hbp up
```

On a Spark whose hosts are on a GPU PC: `./hbp pair NAME` there prints the line to run on that
PC (`./hbp setup gpu --join CODE`), then `./hbp up` on it. The host's own log says so when the
life refuses it ("does not know this device's join code ... pair it again"), the life's log names
the device it refused, and `./hbp check` is red with the command ("feature hosts: paired").

## The placement plan

Where each part runs is kept in one file on the main machine, `~/.config/hbp/placement.json`:
`./hbp setup` writes a first one where no card here trains the brain, `./hbp fit --apply`
writes the one fit chose (`--path cpu` or `offload` for how a brain in RAM computes; `--measure`
takes the fastest it timed), and `./hbp setup`, `up` and `fit` read it. Without the file each
machine's own settings decide, as before. Its form (version 1):

```json
{
 "version": 1,
 "brain": {"machine": "owner", "mode": "offload", "card": "0", "image": "pascal"},
 "roles": {
  "world":   {"machine": "owner", "card": "1", "image": "pascal"},
  "senses":  {"machine": "laptop", "card": "0", "image": "gpu"},
  "asr":     {"machine": "owner", "card": "cpu"},
  "people":  {"machine": "owner", "card": "cpu"},
  "advisor": {"machine": "owner", "card": "cpu", "threads": 6},
  "gateway": {"machine": "owner"},
  "teacher": null
 },
 "shards": [],
 "pace": "lockstep",
 "preset": "small-donor",
 "written": "2026-12-27T10:00:00",
 "by": "./hbp fit --apply"
}
```

* `brain`: the machine the life and its core run on and its **mode**: `resident` (a Spark, or a
  card that trains it: Ampere or newer), `offload` (the machine's RAM, its heaviest layers on
  `card`) or `cpu` (RAM and the CPU alone).
* `roles`: each part (`world`, `senses`, `asr`, `teacher`, `people`, `advisor`, `gateway`) and
  where: a machine (by its host name, as `./hbp fit` names it) and a `card` (its index as
  `nvidia-smi` numbers them) or `cpu`; `null` where nothing here runs it. `image` is the image a
  part on a card runs (`gpu`, or `pascal` for a card older than Turing). The `advisor` (the being's
  advisor, a large open model under llama.cpp's server: [advisor.md](advisor.md)) runs where the
  brain is held, with `threads` of its CPU; on a card, its layers there and its experts in RAM.
* `shards`: core shards (as `./hbp add NAME --roles core` enrols them); `pace`: `lockstep` where
  the brain thinks a moment slower than a tick (the world waits for it), else `realtime`.
* `written` and `by`: when it last changed and what changed it (`./hbp setup`, `./hbp fit --apply`,
  `./hbp place`, `./hbp move`, the console, a machine's agent).

Everything that reads or writes it goes through `brain/placement.py`: `./hbp setup`, `up`, `fit`,
`place` and `move`, the owner's console and each machine's agent, which receives its own machine's
part of it (and nothing else) and applies it there with `./hbp up`.

On the machine it names, `./hbp` follows it: `compose.cards.yaml` beside the settings gives each
service its one card (a device reservation by index; inside, it is that service's only GPU) or
none (`HBP_DEVICE=cpu`), in place of every card for all (`compose.gpu.yaml`); the images are the
ones the parts need (both the main one and the Pascal one where a part runs on an older card);
the life starts with `--compute` and `--lockstep`, the world with `--pace lockstep`. Changing a
part's place by hand: edit the file, then `./hbp up` (and `./hbp build` where an image changes).

**Without a GPU: the first day rehearsed on one machine.** Before the real machines (or to
learn the commands on any Linux box with Docker), the whole first day runs on the CPU, with
the tiny brain and stand-ins for what needs a GPU or the models. As a fresh owner did it
([rehearsal.md](rehearsal.md), "A fresh owner's first day, in containers"):

```bash
./hbp setup all --preset cpu --modalities text,scene --asr-args=--stand-in \
    --life-args "--accelerated-days 2 --day-steps 2 --beings 1 --accelerated-night-minutes 0.2 --self-change propose"
./hbp fetch --books small --only-books   # a few public-domain books (~4 MB): what its nights read
./hbp enrol --voice me.wav
./hbp up
```

What differs from the real machines: CPU images (chosen where Docker has no NVIDIA runtime)
take PyTorch from PyTorch's CPU index (`--torch-index pypi` where that cannot be reached: a
larger image); the tiny brain (`--preset cpu`, 17M: the plumbing, not learning) needs no
donor and no teacher, so `./hbp fetch` takes the books alone (`--only-books`: on `all` it
would otherwise download the GPU PC's models that nothing here uses), and few of them
(`--books small`: nine of Project Gutenberg's, one file each from its own site, in place of
its whole collection's ~15 GB). Its nights need them: consolidation, practice and tuning
replay ordinary text and stop without any ("no ordinary text under corpora"); the ASR host is a stand-in (typed words reach
the life, spoken ones are not understood); an accelerated day is two steps of one being,
not 200 of four; the self-change gate proposes rather than testing a change itself (its
whole test suite in the sandbox would hold the CPU for long). Everything else, the record,
the boundaries, `./hbp check`, the visit, the people's registry, the welfare pause, `./hbp
update`, `backup` and `restore`, is the real thing.

## Phones and small PCs: the people's models

These are apps, not containers. On an Android phone (Termux): `pkg install llama-cpp`, a
small instruct model in GGUF (Qwen3-1.7B Q4_K_M, ~1.1 GB), `llama-server -m
qwen3-1.7b-q4_k_m.gguf --host 0.0.0.0 --port 8080 -c 4096 -t 4`. On a small PC, Ollama
(`ollama pull qwen3:1.7b`, `OLLAMA_HOST=0.0.0.0 ollama serve`, or its container). Put each
address on that person's card in `~/.config/hbp/household.json` on the machine the world runs on
(`"mind": {"url": "http://192.168.1.31:8080/v1", "model": "qwen3-1.7b"}`) and `./hbp up`: a mind of
your own is never changed by `./hbp`, which writes only its own (the household's models' service,
above) into the cards that have none. Where `./hbp fit` puts them on the phones (no card or CPU here
with room for them), the plan places them nowhere and every mind is yours. An **aux brain** the being
may consult: `./hbp pair phone` on the Spark, then `python -m brain.distributed worker
--join <CODE> --aux phone=llamacpp:http://127.0.0.1:8080` on the phone.

## Cutting the machines off the internet

Once `./hbp fetch` and `./hbp up` have run on a machine, nothing on it needs the internet
again but its computer's gateway on the gateway PC (and `./hbp update` or `./hbp build`, for a
while, when you bring in a new commit). `./hbp check` says, on every machine, whether it can
still reach it: **"the Spark: the internet: the Spark can still reach the internet (1.1.1.1:443):
you can close it now"**, or "closed: no route out". `./hbp offline` says how, for that
machine:

```bash
./hbp offline             # the rules for this machine, and what they keep (written to ~/.config/hbp/offline.nft)
./hbp offline --apply     # as root (sudo): load them now and at every boot (hbp-offline.service)
./hbp check               # "...: the internet: closed"
./hbp offline --undo      # open again (before ./hbp update), then --apply again
```

The rules (nftables, a table of their own, `hbp_offline`) keep the home network (10/8,
172.16/12, 192.168/16, 100.64/10, link-local, multicast), the machine itself and Docker's own
networks, and refuse everything else, from the machine and from its containers alike. On the
gateway PC they keep the gateway's namespace's way out (the `web` network, behind its own
wall) and the names it asks the machine's resolver for (its upstream DNS servers, if they
are public); its feature, teacher and ASR hosts lose the internet with the rest. The clock:
give each machine the router's time server (most routers serve NTP: `NTP=192.168.1.1` in
`/etc/systemd/timesyncd.conf`), or `./hbp offline --ntp` keeps NTP to the internet open.

**Or at the router**, which also covers what a machine's own firewall cannot see: give the
Spark, the world PC (and the anchors' machine) a fixed address (a DHCP reservation) and block
each from the internet ("parental controls", "access control", or a firewall rule for its
address or MAC). Not the gateway PC: it runs the gateway; use `./hbp offline` there. Names of
the house may still be resolved by the router for a closed machine; nothing it sends
leaves.

## The house's clock

The house is in Oslo (`world/locale.json`), and everything that keeps time for the life
keeps Oslo's: the worlds' real clocks, the life's night window (01:00–05:00), the battery
(05:30), the daily anchor (06:10), the weekly walk (Sundays 07:20). Each takes the time from
the zone in `locale.json` (Europe/Oslo, summer time included), not from the machine's, so a
Spark set to UTC still puts the being to bed at 01:00 in Oslo; the containers' own clocks
are set to Europe/Oslo too. The night the clocks go forward has three hours between 01:00
and 05:00, the night they go back five; each phase's budget is cut from what is really
left. Moving the house is `locale.json`.

## Adding a machine

One command for any machine you add later — a GPU PC, a CPU PC, a second Spark — from the
console's *Add a machine* (above) or here:

```bash
./hbp add pc32                    # on the Spark: enrols it and prints the one line to run on it
./hbp add --join brain1.… --agent hbpagent1.… --yes   # on pc32, in its clone of this repository
```

On the new machine `./hbp add --join` reads what it has (cores, memory, NVIDIA GPUs),
suggests what it can run — the senses' encoders, the teacher, an aux brain, its computer's
internet gateway, a core shard — says why, and sets up the ones you confirm (`./hbp setup gpu`
for the encoders, the teacher and a core shard, for its own card; the gateway's own role) and
prints the exact command for an aux brain. `--yes` takes the suggestions but never the gateway
or a core shard unless named; `--roles encoders,teacher` names them; without either it asks you
about each; `--detect` only shows. With `--agent` (the line `./hbp add` prints) it also keeps the
console's agent, fetches the models its hosts serve where missing (`./hbp fetch --missing`) and
runs `./hbp up`, so it shows in the console; `--no-build` only writes the settings. What it runs can change later
from the console, whatever it joined with (above, *What a machine runs can change*); it can be removed
from there too, or made the main machine. On the Spark `./hbp status` lists
every machine, its roles and what it gives the brain (its GPU, cores and memory, its aux
brains, its measured link). `./hbp fit` then says which brain the machines hold with it, where each
part runs and how its nights train (`./hbp fit --with gpu:32gb` asks it before you buy one).

**A Windows PC (WSL2).** A machine that stays on Windows joins the house from an Ubuntu in WSL2,
with the same one line, once these are so (`./hbp add --join` checks each in WSL and says the fix
for what is not):

1. *WSL2 with Ubuntu* (`wsl --install -d Ubuntu-24.04` in an administrator's PowerShell), and
   NVIDIA's Windows driver (Game Ready or Studio, 580 or newer for the main image): it gives WSL its
   GPU, and `nvidia-smi` works in WSL. Install no Linux NVIDIA driver in WSL.
2. *systemd in WSL* (Ubuntu's WSL images have it on; else `/etc/wsl.conf`: `[boot]` `systemd=true`,
   then `wsl --shutdown`): the agent (and, on the main machine, the console's manager) are systemd
   user units, with lingering on (`./hbp setup` turns it on).
3. *Mirrored networking* (Windows 11 22H2 or newer; `%UserProfile%\.wslconfig`: `[wsl2]`
   `networkingMode=mirrored`, then `wsl --shutdown`), and WSL's firewall letting the house in, once,
   in an administrator's PowerShell: `Set-NetFirewallHyperVVMSetting -Name
   '{40E0AC32-46A5-438A-A0B2-2B479E8F2E90}' -DefaultInboundAction Allow`. With WSL's default NAT the
   machine has no address of its own on the home network: its agent's link and the GPU hosts work
   (they connect out), but nothing the house must reach there does (the speech recogniser, a world,
   the main role) and it cannot hear the main machine's announcements after a handover.
4. *Docker Engine inside WSL* (`curl -fsSL https://get.docker.com | sh` there, your account in
   `docker`) and *NVIDIA's Container Toolkit* in WSL (as on Linux, above), not Docker Desktop: Docker
   Desktop runs containers in a VM of its own, so the door's host network and the link relay's socket
   in your settings would not be this machine's.
5. *WSL started with Windows*: WSL starts when something opens it. For the machine to rejoin the house
   after a reboot by itself, a Task Scheduler task at startup, run whether you are logged on or not:
   `wsl.exe -d Ubuntu-24.04 --exec sleep infinity`; its agent then starts with WSL (lingering).

Then, in that Ubuntu, clone the repository and run the line the console showed (`./hbp add --join
… --agent … --yes`). Not rehearsed here (no Windows machine): every step above is from WSL's and
NVIDIA's own documentation, and `./hbp add` says what it finds missing.

**The Spark's preset follows the GPU PC's card.** The 32 GB card serves the 27B teacher and
DINOv2-L, which `spark-max` expects; the default `spark-donor` asks for the 9B, which nothing
would then host, and the life would learn without its teacher. Tell the Spark the card when
you enrol the PC — `./hbp add pc32 --card 32gb` (or `./hbp pair pc32 --card 32gb`) — and it
offers the matching preset and sets it when you say yes (`--yes` takes it without asking;
asked nowhere, it only says so). A life already born keeps the brain it has; the preset is
what a new life is made as and what `./hbp fetch` brings. `./hbp check` flags a mismatch.

**A GTX 1080 (or any card older than Turing) as a helper.** Its card cannot run the main
image or train, so it serves one helper role, inference only, in fp32: the senses' frozen
encoders, or the speech recogniser, or the household's small models
([hardware.md](hardware.md#cards-older-than-turing-the-gtx-1080s-as-helpers): what fits on
8 GB, and what each takes off the other PCs). With two of them, one command each after
pairing:

```bash
# the first 1080: the senses (DINOv2-L, Whisper's encoder, the speaker model: ~6.0 GB)
./hbp add gtx1 --roles encoders            # on the Spark: enrols it, prints the line below
./hbp add --join brain1.… --roles encoders # on gtx1: reads its card (GTX 1080, Pascal 6.1),
./hbp fetch && ./hbp up                    #   sets up --card 8gb-pascal, builds hbp:pascal
# the second 1080: the speech recogniser (Whisper turbo, ~5.7 GB)
./hbp add gtx2 --roles asr                 # on the Spark
./hbp add --join brain1.… --roles asr      # on gtx2
./hbp fetch && ./hbp up
# then free the cards they took the work from (each only if you want its room):
./hbp setup gpu --hosts teacher && ./hbp up                  # the 32 GB PC: its senses now on gtx1
./hbp setup world gpu --hosts none --asr gtx2 && ./hbp up    # the 16 GB world PC: its recogniser on gtx2
```

`./hbp add --join` on a 1080 takes the senses with `--yes` and asks before the other helper
roles; two that do not fit one 8 GB card are refused with the numbers, and the teacher or a
core shard with why ("the teacher needs Turing or newer: this card is Pascal (6.1); ...").
On the Spark, `./hbp add gtx1 --card 8gb-pascal --roles teacher` is refused the same way,
before it pairs. `--roles people` readies a 1080 for the household's models: drag them onto its
card in the console (or `./hbp place people gtx1:0`), and its agent fetches their model and starts
llama.cpp's own CUDA 12 server there (Qwen3-1.7B in Q4_K_M, one 4,096-token slot for each of the
four people); the world's household file names it for each person by itself. If both the 32 GB PC and a 1080 serve the senses, the Spark
takes shards from each by the rate it measured (a 1080 is several times slower). `./hbp
status` on the Spark shows each machine's card plan, GPU, architecture and capability; on a
1080, its card, plan, image and what it runs; `./hbp check` there, whether the card runs them.

**Its body** is the robot's in the house too (`optimus_like`: [body.md](body.md), "Its body in
the house is the robot's"), drawn with its own face, hair and eyes. A life born in the human
body before this is moved into it by its next `./hbp up`, the change recorded on its checkpoint
and checked first; `--body human_adult` in its life arguments keeps the human body.

**Into a real robot**, when the time comes ([robot.md](robot.md), "The robot role"): `./hbp
setup spark --world robot` (the simulated humanoid; `--robot-config FILE` for a real one, which
must name its emergency stop) or `./hbp body robot`, then `./hbp up`: the robot's bridge and its
safety layer start beside the life; where the robot's body file is the house's, its brain has no
change of body to make, and a real robot's own body file is recorded as the change it is. `./hbp
body house` brings it home.

After adding memory or a machine, `./hbp grow --plan` shows the largest brain the machines
now allow and `./hbp grow` asks for it: the next nights grow it in steps
([hardware.md](hardware.md#growing-the-main-brain)).

## Adding a core shard

A core shard holds part of the main brain's workspace at night, so the brain can grow past
what the Spark alone can train ([hardware.md](hardware.md#adding-machines-raises-the-ceiling)).
By day the brain still lives whole on the Spark. It needs a **direct cable** between the
Spark and the shard on a subnet of its own — the core's tensors are not encrypted, so never
the home network — with room for the containers' own addresses beside the two machines (a
/29 or larger; `192.168.100.0/24` below). A second Spark on the Spark's 200 Gb/s port is
the case it is built for; a GPU PC works over 10 Gb/s or faster, and on 1 GbE it does not
pay (`./hbp check` says so).

```bash
# 1. The cable up on both machines (their own addresses on it, e.g. .1 and .2).
# 2. On the Spark: enrol it as a core shard, and say which link (its interface on the cable,
#    the life's own address there):
./hbp add spark2 --roles core --core-link 192.168.100.0/24 --core-iface enP2p1s0f1np1 \
    --core-address 192.168.100.11
#    It prints the line to run on spark2, with an address suggested for its container.
# 3. On spark2, in its clone of this repository:
./hbp add --join brain1.… --roles core --core-spark 192.168.100.11 \
    --core-link 192.168.100.0/24 --core-address 192.168.100.12 --core-iface ITS_INTERFACE
# 4. ./hbp up on both (the life joins the core link; the core-shard service starts), then:
./hbp check            # both sides: core link: reachable / authenticated / speed N Gb/s
./hbp grow --plan      # on the Spark: the larger brain the machines now allow, and its cut
./hbp grow             # asked: the next nights grow it, cutting the stages again after each step
./hbp status           # on the Spark: each shard's stage and memory after a night
```

Run `./hbp check` on the Spark first: it admits each shard and measures the link; until then
the shard's own check notes "not admitted yet". `./hbp add --join` takes `--ca-file`,
`--torch-index` and `--base` for the build it runs, as `./hbp setup` does.

On a GPU PC that also hosts the teacher and the senses, add `core` to its roles: its shard
holds what the card has free beside them when a night starts (about 5 GB on the 32 GB card).
On a machine that is only a shard (a second Spark), the shard is all that runs there. The
shard waits at the Spark's door all day; each night the Spark decides at its start whether
to train across the shards that came, on itself alone, or to wait, and says which
([night.md](night.md#across-machines)). A shard lost in the middle of a night ends that
night: nothing of it is saved, and the next night decides again.

Nothing joins on its own: a machine takes part only because you ran `./hbp add` on the Spark
and on it ([distributed.md](distributed.md#boundary-first)).

## Training trips: the life on a rented machine for a while

For a big stretch of training you can send the whole life (its brain, every memory, the
research record) to a machine you rent with more GPUs, and bring it home after
([trips.md](trips.md)). By day, on the Spark:

```bash
./hbp trip out --host me@gpu.rented.example --hours 72   # paused here, packed, sent, training there
./hbp trip status                                        # where it is, since when, who stayed home
./hbp trip home                                          # fetched back, checked, living here again
```

It goes through the gateway PC (ssh's ProxyJump), so the Spark never gets a way to the
internet; it is encrypted on its way and, as you decided, not at rest there, and the copy there
is deleted when it comes home (`--keep-remote` keeps it). The consent text researchers and
guests agree to covers trips; the voice prints and face views of people it met who never
consented (strangers, guests who are not registered) stay at home unless you pass
`--include-all-biometrics`; their words go with it. Research is paused while it
is away, and the record says why, and when it returned. There it trains as its nights do, at
that machine's size, by day in rounds and by night under the house's clock; a brain that grew
there beyond the Spark comes home all the same.

## The first-day checklist

In this order:

1. **World PC**: `./hbp setup world`, `./hbp fetch`, `./hbp up`. Copy its
   `~/.config/hbp/world-being-token` and `world-admin-token` to the Spark's `~/.config/hbp/`
   (`chmod 600`). Fill each person's `mind` in `~/.config/hbp/household.json` and `./hbp up`
   again; `./hbp logs world` says who talks through which model.
2. **Phones / small PCs**: `llama-server --host 0.0.0.0` (or Ollama).
3. **Spark**: `./hbp setup spark` (with `--gateway gpupc`), `./hbp fetch`, then enrol yourself
   (step 7: its first `./hbp up` is its first moment), then `./hbp up`. It prints the anchor key's
   line, and registers you as the owner with a join token of your own
   (`~/.config/hbp/owner.token`, for step 10). Copy the visitors file it wrote
   (`~/.config/hbp/visitors.json`) to the world PC's `~/.config/hbp/` and run `./hbp visitors
   --install` there.
4. **GPU PC** (the 32 GB one): `./hbp pair gpu-pc` and `./hbp pair gateway` on the Spark,
   then `./hbp setup gpu gateway --join <CODE> --gateway-join <GATEWAY CODE>` (with
   `spark-max`: `--card 32gb` too), `./hbp fetch`, `./hbp up` there. On the Spark, `./hbp
   check` shows "gateway PC: reachable" and "gateway PC: authenticated". With two GPU PCs
   the 16 GB one is the world PC, set up in step 1 as `./hbp setup world gpu --card 16gb`.
5. **Anchors' machine**: `./hbp setup anchors --key '...'`, `./hbp up`; on the Spark
   `./hbp setup spark --anchors <that machine>` (if not given), `./hbp up`.
6. **Every machine**: `./hbp check` until it is green (the boundaries from the host, then
   `system_check.py` inside the containers, a fix under each red). Then cut each off the
   internet, the gateway PC's gateway excepted: `./hbp offline --apply` (or at the router);
   `./hbp check` says "closed".
7. **Enrol the owner** on the Spark, before its first day (before its first `./hbp up`, step
   3), so it knows you from its first moment: record 10–30 s of yourself speaking on your PC
   (`arecord -d 20 -f S16_LE -r 16000 me.wav`), copy it to the Spark, then `./hbp enrol --voice
   me.wav` (`scripts/enrol_owner.py` as the life, in its container, with the life stopped: your
   name, your visitor name, your voice's print). Then `./hbp up`. Enrolled later, it knows you
   from then on: `./hbp enrol` stops the life first and says to start it again. Your voice's
   print needs the GPU PC's feature host (step 4); until then it knows your voice by its
   signature, and says so: enrol again once the GPU PC is up. Your face too, for a robot's
   camera: `./hbp enrol --face me.jpg` (a photo cropped to your face, or `--face-box
   L,T,R,B`; repeatable), through the GPU PC's DINOv2 like what its eyes see. In the house it
   learns your avatar's face the first time it meets you.
8. **Its infancy**: `./hbp logs life -f` prints each accelerated step;
   `living in real time (2 accelerated day(s) behind it)` when it moves into the world.
9. Open `https://spark:8080/mind`: its body, needs, regions and thoughts, live (the page
   token: `~/.config/hbp/page-token`). Researchers: `./hbp participants add NAME --role
   researcher --consent-version 2`, then `./hbp participants handover R01 ~/hbp-handover`
   (their join token and the research token, to give them), and the visitors file to the
   world PC ([operations.md](operations.md), section 6).
10. **Visit it**: from your PC, with the repository cloned there (no `./hbp setup` and no
    Docker needed on it), and your join token from the Spark (step 3):

    ```bash
    mkdir -p ~/.config/hbp && scp spark:.config/hbp/owner.token ~/.config/hbp/   # once
    ./hbp visit worldpc
    ```

    It runs the Godot visit client here (fetched the first time,
    `world/realistic/get_godot.py`, the world's own version) as your visitor name, with your
    join token, your microphone (hold V to speak) and this PC's voices: `--no-mic`, `--vr` for
    a headset, `--name` for another visitor name; anything after `--` goes to the client. On
    one machine, or on the world PC, `./hbp visit` alone. Walk up to it and say hello. Give it
    a name: "your name is …". Without `./hbp`: `$GODOT --path world/realistic -- --visit
    worldpc:8800 --name Owner --join-token-file ~/.config/hbp/owner.token --mic --tts`.
11. The next morning, read its night: `./hbp logs life | grep -E "\[night\]|Night [0-9]"`;
    `/embodied` and `/aware` at its terminal measure it.

## What to expect

These are predictions; the figures from this repository's machine are on a tiny brain on
a CPU, and the first real days on the Spark will replace them.

**Days 0–2: infancy, accelerated** (`run_life.py`, `brain/embodiment/growing.py`). Four
beings at once in copies of the reference house, one in a kitchen that resets so it can
learn to eat; a caregiver's hand guides it at first and fades by the end of day 2; each
day ends with a compressed night. On the Spark an accelerated step is estimated at
5–10 s, so the two days (400 steps and two 10-minute nights) take about an hour to an hour
and a half. That is an estimate scaled from this repository's machine: there the fast
reference house now ticks 1.6–1.9 times as fast, but a step is mostly the brain's own
training, so the tiny brain's accelerated step got only about 3% faster (0.144 to 0.140 s,
paired measurements on a shared 4-core CPU), and with a brain thousands of times larger on
the Spark's GPU the house's share is smaller still. Measure the Spark itself with
`python scripts/bench.py --preset spark-donor --device cuda accelerated` (or run everything
on the tiny brain with `python scripts/bench.py`). With `spark-max` a step is about 2.1
times the arithmetic (counted from its regions' parameters and tokens: ~0.70 PFLOP for its
4 beings x 16 windows with the backward pass and the recompute, against ~0.33 for
`spark-donor`), so an estimated 15–30 s with the beings' moments at the 30–60 TFLOP/s the
Spark may sustain in bf16, and the two days about **two to three and a half hours**; its
undo snapshots go to disk, a few seconds each. Nothing has run on the Spark: its first
day's log prints the real seconds per step.

**What the speed-ups gave, measured** (`scripts/bench.py`, the tiny brain on this
repository's 4-core CPU, shared with other work: process time, the best of many runs, the
old code and the new run alternately so both saw the same load; the Godot rows are wall
time, across a socket):

| | before | now |
|---|---|---|
| the reference world, one being and the household (07:00 / 16:30 / a winter afternoon) | 2,200 / 1,850 / 1,700 ticks/s | 4,100 / 3,000 / 2,700 ticks/s |
| the reference world with a 224×224 view | 7.4–9.3 ms a tick | 3.8–3.9 ms a tick |
| a life's tick end to end (senses, brain, Mind, research record; in-process house) | 12.3 ms | 11.0 ms |
| an accelerated step (four beings, three ticks each) | 0.144 s | 0.140 s |
| a night's text step (consolidate, tune, the connect round's steps) | 6.1 ms | 5.5 ms |
| a night's step on a lived stretch (relive) | 115 ms | 113 ms |
| the Godot world under `--pace lockstep`, headless, a being acting at once | 30 ticks/s (33 ms an act) | 180 ticks/s (5.5 ms an act) |
| a tiny life over the network in Godot (lockstep, headless, no Mind) | 19–20 ticks/s | 35–43 ticks/s |

A night's phases have budgets, so a faster step is more steps in a phase, not a shorter
night. A night compressed into 3 minutes after 600 lived ticks (`python scripts/bench.py
night`), the old and the new code side by side on this machine: diary 0.1–0.3 s, relive (49
stretches) 15–17 s, consolidate and practice their budgets (27 and 34 s; about 1,400 text
steps in consolidate's), connect 8–9 s, tune (100 steps) 2–3 s, improve 28–29 s against a
20-second budget. With other work on the machine the phases' times moved more between runs
than between the two versions; the steps above, measured in pairs, are the comparison.

**Day 2: it moves into the realistic world, and you can talk to it.** It sleeps every
night; it walks, looks, touches and picks things up (expect wandering more than errands);
it eats when hungry, sometimes (`--life-args "--live-guidance 0.2"` gives it a light hand);
it hears the household by name; your words (typed, or spoken through the ASR host) reach it
with your name and it answers aloud in the world; it has no name until you give it one; it
watches, reads, listens and plays with you from your library. With the inherited language
(`spark-donor`) its speech is fluent words loosely about what is in front of it, not yet a
coherent self.

**After day 2**, every night consolidates what it was told, practises checkable questions,
forms connections where the day's evidence says they help, and tunes itself, each change
measured and kept or undone before 05:00. The window is fixed, so a larger brain takes
fewer steps in it: `spark-max` about 2.1 times fewer than `spark-donor`, each on twice the
parameters. The embodied measures (`/embodied`) and the
awareness battery (`/aware`) say, against their controls, whether self-awareness is
appearing; expect them to fail early on.

## What was run here

On this repository's 4-core CPU machine, with Docker 29 (no GPU; NVIDIA's registry and
PyTorch's own index not reachable): the CPU images were built with `./hbp build --cpu`
(PyTorch from PyPI), and `tests/test_containers.py` (`HBP_DOCKER_TESTS=1`) ran the Spark's
containers, the reference world and the anchors' sshd as `./hbp setup all` on one machine.
The tiny brain (`--preset cpu`) lived in its world and answered its owner under the name the
owner gave it; the writer recorded what it lived and the chain verified; the life's page
answered a client on a home-network address through the door and refused one off it, one
in Docker's ranges and the host past the door; the life could not reach the internet, did
not have the record, could not change the image's code; the writer told the accounts apart
across containers; the gateway refused private addresses behind its firewall; the daily
anchor reached the anchors' sshd through the door, whose forced command refused anything
else; the owner was enrolled as the life in its own container; a researcher was registered,
handed their files, let in with their join token and forgotten (the record pass in the
writer, the life pass in a fresh life container); `./hbp update` merged the owner's commit
into the life's clone beside a change of its own; `./hbp check` was green. The Godot world
ran in its own container under Xvfb on the CPU and a being saw through it; the `gpu`
mode's path (Xvfb, VirtualGL's EGL back end, Godot) ran with Mesa's software EGL device in
place of the GPU's. The gate's sandbox held in the life's container with its seccomp
profile, kept a passing change by itself, and refused what Docker's default refuses
(`tests/test_selfchange_container.py`). With a file over the life's `/proc/meminfo` standing
in for NVIDIA's mount, the life's own sandbox did not hold, the gate container's did, and the
change was tested there and kept by itself; with a stand-in for NVIDIA's CDI spec the life got
its device and libraries through its own copy of the spec and its own sandbox held. The
owner's registration in `./hbp up` ran with the
participants command itself on a record folder (no Docker), and `./hbp visit`'s own command
line, headless, joined the Godot world with the join token it wrote; another token was
refused (`tests/test_hbp_visit.py`); its run in the containers
(`tests/test_containers.py`) was not. Not run here: a GPU, arm64, NGC images, the real
models, AppArmor (`hbp-life` compiles with Ubuntu 24.04's parser; this machine's kernel
has no AppArmor to load it into). The rehearsal of the accounts' setup, and what
the containers' run found, is [rehearsal.md](rehearsal.md). There too: a new owner's first
day as this page writes it, on one CPU machine as an ordinary account in the `docker` group,
from `git clone` to `./hbp restore` (the tiny brain named in the world, a researcher let in,
paused by the welfare rule, forgotten, the owner's commit merged into the life's clone, a
backup restored), with what it found and what changed.

**Running the tests.** `OMP_NUM_THREADS=1 python -m pytest -q` runs the whole suite on one
machine. The tests that run the realistic world need Godot 4.4.1 (`GODOT_BIN`, or
`python world/realistic/get_godot.py`, which fetches it from Godot's own release and checks
its SHA-512) and, on a machine without a screen, a display from `xvfb-run -a`; without
Godot they are skipped. The containers' tests run only with `HBP_DOCKER_TESTS=1`. There is
no CI service: the suite is run before a change is pushed.
