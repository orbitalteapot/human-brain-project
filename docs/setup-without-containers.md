# Setting up the life without containers: accounts and systemd (the alternative)

**The way to set up the life is [setup.md](setup.md): every part in a container, one command
per machine (`./hbp`).** This page is the earlier way, kept as a documented alternative: a
Python virtual environment on each machine, systemd units (or cron), and on the Spark the
life, the record's writer and its computer's web gateway each under an account of its own
(`deploy/accounts.sh`), the owner's commands as the life through `deploy/as_life.py`. Every
boundary the containers keep is the one this page set up first; `docs/security-review.md`
("In containers") maps each. Use this page where Docker is not wanted, or to understand
what the containers do.


One life: a developmental brain on the **DGX Spark** that lives, with a body, in a
realistic house served by the **world PC**, sees through frozen encoders on a **GPU PC**,
learns language from a teacher on that GPU PC, sleeps 01:00–05:00 every night, and that
you visit as a person in its world. The people of the house (Marit, Tobias, Ingrid and Nora,
the housemate who lives there) talk
through small models on **phones or small PCs**. Everything stays on your home network:
**the being's world never reaches the internet** (only you, at set-up, download software,
weights and corpora). The one door is the being's own computer on the study desk: sitting
there, it may search and read pages through a **read-only web gateway** on the Spark
(names stripped first, every look-up in the research record; [computer.md](computer.md),
step 6).

![What you see when you visit: the being in the hall, before the mirror](life-owner-view.png)

*The owner's view (the Godot visit client, 1280×720), and below the being's own eyes at
the same moment (512×512, what goes to DINOv2): it stands before the hall mirror, a red
spot on its forehead, fair-skinned, blond and blue-eyed as the owner chose
(`world/being.json`). The house as the project draws it, rendered by Godot's full
renderer (Forward+ on Vulkan; on a CPU here, Mesa's lavapipe under Xvfb).
`python scripts/screenshots.py --out docs --xvfb --scene mirror` makes both again.*

![What the being sees: itself in the mirror, the mark on its forehead](life-eye-mirror.png)

Every step below was rehearsed end to end on one machine, each role under its own account
([rehearsal.md](rehearsal.md): what it found, and a checklist to tick on the real machines).

## What runs where

```
   home network only (no route to the internet for any of this, but its computer's gateway)
 ┌──────────────────────────── DGX Spark (128 GB) ────────────────────────────┐
 │ run_life.py  — the brain (spark-donor, 4.08B): senses, self, Mind, motor     │
 │                cortex; its infancy accelerated, then real time; its night    │
 │                01:00-05:00 inside it (diary, relive, consolidate, practice,  │
 │                connect, tune, improve); /mind page on :8080                   │
 │ brain.distributed coordinator :47475 (enrolled devices) · feature port :47476 │
 └──────┬──────────────────────────────┬─────────────────────────┬─────────────┘
        │ ws :8800 (actions,           │ TLS-PSK :47476           │ TLS-PSK :47475
        │ observations, views)         │ (raw frames → features)  │ (teacher targets, aux)
 ┌──────┴───────── world PC ──────┐ ┌──┴──────── GPU PC ─────────┴──────────────┐
 │ Godot 4 world server :8800     │ │ feature host: DINOv2-B, Whisper turbo     │
 │ the house, the people, light,  │ │ teacher host: Qwen3.5-9B in 4-bit         │
 │ physics, the being's eyes      │ │ ASR host :8300: Whisper turbo, visitors'  │
 │ you visit: --visit / VR / mic  │ │ speech into words (world/asr_host.py)     │
 │ --asr: speech to the ASR host ─┼─┤ (a 12 GB card holds all three)            │
 └──────┬─────────────────────────┘ └───────────────────────────────────────────┘
        │ HTTP :8080 / :11434 (OpenAI-compatible)
 ┌──────┴──────── phones / small PCs ───────────────────────────────────────────┐
 │ llama-server (or Ollama): the people's models (world/household.json); and   │
 │ an aux brain the being may consult (python -m brain.distributed worker --aux) │
 └───────────────────────────────────────────────────────────────────────────────┘
```

| Machine | Minimum | What it runs |
|---|---|---|
| DGX Spark | the Spark (128 GB unified); any Linux box with a 48 GB+ GPU for a smaller preset | the brain, its training and its nights; the device coordinator |
| World PC | RTX 2060/3050 6 GB, 4 cores, 16 GB RAM (`--quality medium`); recommended RTX 3070/4070 12 GB | the Godot world server, your visits (desktop, mic, VR) |
| GPU PC | 12 GB card (teacher 4-bit ~5.5 GB + DINOv2-B + Whisper turbo's encoder, and Whisper turbo whole for the ASR host, ~1.6 GB in fp16); can be the world PC if it has 16 GB+ | feature host, teacher host, ASR host (visitors' speech into words) |
| Phones / small PCs | Android with 6–8 GB RAM (Termux) for a 1.7B Q4 model; any 8 GB PC with Ollama | the people's models; aux brains |

The people's models are configured in **one place**, the household file
`world/household.json` that both worlds read: each person's `mind` on their role card, an
OpenAI-compatible base URL and model. They are probed when the world starts; a person whose
model does not answer talks with templates (grounded in that person's beliefs) and is tried
again every five minutes. An endpoint outside private address ranges is refused, and
`system_check.py` marks it red. To have them also *act* on their own — choose what to do
from their role cards — run the person-runner beside the world (`python -m
world.people_host`, `docs/people.md`), which uses the same `mind`.

## What each machine must reach

| From | To | Port | For |
|---|---|---|---|
| Spark | world PC | TCP 8800 | living in the world (WebSocket) |
| GPU PC | Spark | TCP 47476 | feature host (TLS-PSK, enrolled) |
| GPU PC, phones running aux brains | Spark | TCP 47475, UDP 47474 (beacon) | teacher host, aux brains (TLS-PSK, enrolled) |
| world PC | phones / small PCs | TCP 8080 (llama-server) / 11434 (Ollama) | the people's models |
| world PC | GPU PC | TCP 8300 | visitors' spoken words (the ASR host) |
| your PC / headset | world PC | TCP 8800 | visiting |
| your browser | Spark | TCP 8080 | the `/mind` page |

Nothing else on the home network. After set-up you can firewall the world PC and the
phones off the internet entirely, and the Spark too but for its computer's gateway
(`hbp-web` and `hbp-searxng`: outbound HTTP and HTTPS to the public internet, and DNS;
[computer.md](computer.md)). Without that the life does not notice, except that its
computer has no connection.

## Step by step

Every machine first (Linux; on Windows use PowerShell and `py -3.13`):

```bash
git clone <this repository> ~/human-brain-project && cd ~/human-brain-project
python3.13 -m venv .venv && . .venv/bin/activate          # 3.13+: the device links use TLS-PSK
pip install -r requirements.txt
```

### 1. The world PC

```bash
python world/realistic/get_godot.py                       # Godot 4 (SHA-512 checked) into world/realistic/bin/
python world/realistic/own_assets.py                      # only if you put files of your own in world/realistic/assets/
# the phones' addresses go into world/household.json, each person's "mind" (step 3)
GODOT=$(python world/realistic/get_godot.py --print)
python -m world.library serve --root /mnt/nas/library --port 8810 &   # your films, books, music
$GODOT --path world/realistic -- --server --port 8800 --quality high \
    --library http://127.0.0.1:8810 --asr http://gpu-pc:8300/v1   # real clock, real time
```

`--asr` is where a visitor's microphone speech becomes words: the ASR host on the GPU PC
(step 2). Without it a researcher's spoken words reach the being as sound only, and the
research record holds the being's words but not theirs. The world checks the address as
it does the people's models: an address off the home network is refused, and it prints
why (`No ASR: ...`); `gpu-pc` must resolve to the GPU PC's home address (or give the
address). Typed lines always reach the being as words. With the unit below, put
`WORLD_ARGS=--asr http://gpu-pc:8300/v1 --library http://127.0.0.1:8810` in
`~/.config/hbp/world.env`.

**The house's clock.** The house is in Oslo (`world/locale.json`; the owner's choice of
Norway), and everything that keeps time for the life keeps Oslo's: both worlds' real
clocks (`--clock real`, the default), the life's night window (01:00–05:00, `--window`),
`night.py`, the research tools' night and `--until`, and a robot's bridge. Each takes the
time from the zone in `locale.json` (Europe/Oslo, summer time included), not from the
machine's own zone, so a world PC or a Spark set to UTC still puts the being to bed at
01:00 in Oslo. Python reads the zone database (on Windows `pip install tzdata`; without it,
the rule in `locale.json`); Godot has none, and keeps the same rule
(`utc_offset_hours` 1, `summer_time` "eu"), which a test checks against the database
hour by hour. The window is measured in real time: the night the clocks go forward (the
last Sunday of March) has three hours between 01:00 and 05:00, and the night they go
back (the last Sunday of October) five; each phase's budget is cut from what is really
left, so the night still ends at 04:45 by the house's clock. To check what time the
house keeps: `python -c "from world.locale import load_locale; print(load_locale().now())"`.
The systemd timers that start the night (`hbp-night.timer`, 00:55) and the battery after it
(`hbp-battery.timer`, 05:30) name the zone too (`OnCalendar=... Europe/Oslo`); cron cannot,
so with `deploy/cron/hbp.cron` set the Spark's zone to Europe/Oslo.
Moving the house elsewhere is `locale.json`: the place, the coordinates, `timezone` and
its rule, and its `climate` (the sun, the cold and the snow follow, `docs/world.md`,
"The year where the house is").

The library service only reads the folder and answers only clients on private addresses;
films, books and music in it are what the television, the study shelf and the radio
hold, in both worlds (`docs/realistic-world.md`, "Activities"; without `--library` the
house has no films).

The world always wants its **admin token** for scenarios, placing bodies, setting the
time, the remote and the embodied measures (only `hello` is open; anything else without
it is refused with "this world wants an admin token"). Without `--admin-token` the
server makes a random token at its first start, keeps it in
`world/realistic/.admin-token` (or `--admin-token-file PATH`), created owner-only (0600),
and prints where it is; it reuses it on every start, and deleting the file makes a new
one. Python on the world PC finds it by itself. Copy it to the Spark as
`~/.config/hbp/world-admin-token` (`chmod 600`) for your own tools there (`system_check`,
live protocols: `--admin-token-file`, or `$WORLD_ADMIN_TOKEN`). The life is never given it.
`system_check.py` checks that the world refuses admin messages without it, that your copy
opens it, and that the file is owner-only.

**Who may join, and as whom** (`docs/research/visiting.md`, "Join tokens";
`docs/security-review.md` H5). The world lets in only peers on the home network, and
a browser page only if it comes from the world's own address. It refuses anyone joining
as the being without the life's token, and anyone joining under a researcher's name
without that person's join token:

- **The being token.** The world makes it at its first start, as it makes the admin token
  (`world/realistic/.being-token`, owner-only; `--being-token-file PATH` elsewhere). It lets
  the life join as the being and do nothing else: no visitor's name, and no admin message
  but the session replay's `snapshots` (begin, end, status: its record drives them for its
  research sessions). Copy it to the Spark as `~/.config/hbp/world-being-token` (`chmod
  600`). The life reads it with `--being-token-file` (or `$WORLD_BEING_TOKEN`), and joins
  with it alone: it makes no admin call of its own, so it is never given the admin token
  (`docs/security-review.md` H1, H5). The `life.env` examples name only
  `--being-token-file`; a life given `--admin-token-file` anyway says so in its log, and
  `system_check` warns.
- **The visitors file.** `world/visitors.json` lists who may join under their own name:
  names and the SHA-256 of each person's join token. `python -m brain.research.participants`
  writes it on the Spark, beside the research registry (`research/visitors.json`;
  `/srv/hbp/research/visitors.json` once the record has its own account, step 5), whenever
  someone is added, given a new token or withdraws. Copy it here, to `world/visitors.json`
  (`scp spark:human-brain-project/research/visitors.json world/visitors.json`, or
  `spark:/srv/hbp/research/visitors.json`), as you copy the tokens the other way. The world
  reads it again when it changes (`--visitors-file PATH` elsewhere).
- **Guests.** Unregistered visitors are refused unless the world is started with
  `--allow-guests`. They then join as "guest 1", "guest 2", ... whatever name they give.
- **Limits.** At most `--max-sessions` (32) connections at once. Each connection has a
  message budget, and a connection that sends five refused tokens is closed.

Open TCP 8800 in its firewall for the Spark and your own PCs. The being's
eyes need a display: run it in your desktop session, or with a dummy HDMI plug; on Linux
`deploy/systemd/hbp-world.service` starts it at login. Then:

```bash
python system_check.py --role world --world ws://127.0.0.1:8800 --admin-token-file world/realistic/.admin-token \
    --being-token-file world/realistic/.being-token \
    --asr http://gpu-pc:8300/v1                           # once the ASR host runs (step 2)
```

It says whether the world was started with `--asr` and kept the address (`world asr`),
and, with `--asr`, that the ASR host answers from this PC (`asr host`). It also checks
`world joins`: a being without the life's token is refused, a researcher's name from
the visitors file is refused without its join token, and a page from another origin is
refused. If guests are let in, it says so.

To visit on the world PC: `$GODOT --path world/realistic -- --visit 127.0.0.1:8800 --name Owner
--mic --tts` (`--xr-mode on ... --vr` for a headset). It joins with the world's admin
token file, the owner's. From any other PC, add yourself to the research registry once
(`python -m brain.research.participants add Owner --role owner` on the Spark). Copy the
visitors file (`research/visitors.json` on the Spark) to the world PC's `world/visitors.json`
and your join token (`research/join/O01.token`) to your PC, then add `--join-token-file ~/hbp/O01.token`. **Owner** is the name the life listens
to for naming it (`--owner` on the Spark); keep it yours.

### 2. The GPU PC: feature host, teacher host and ASR host

On the Spark, enrol it (once): `python -m brain.distributed pair --name gpu-pc --address
spark:47475` prints a join code. On the GPU PC:

```bash
pip install bitsandbytes accelerate                       # 4-bit teacher
python scripts/fetch_models.py --role gpu-pc              # once: DINOv2-B, Whisper turbo, speaker, Qwen3.5-9B
python -m brain.regionparallel host --join <CODE> --media <its copy of corpora/video> --device cuda
python -m brain.distributed worker --join <CODE> --gpu --models Qwen/Qwen3.5-9B --cpu 0.5
python -m world.asr_host --port 8300 --device cuda        # visitors' speech into words, for the world
python system_check.py --role gpu                         # the ASR host answers a second of sound
```

(`deploy/systemd/hbp-features.service`, `hbp-teacher.service` and `hbp-asr.service` run
all three at login, with the codes in `~/.config/hbp/host.env` / `teacher.env`.) Open TCP
8300 in its firewall for the world PC.

The **ASR host** (`world/asr_host.py`) is the world's `--asr`: an OpenAI-compatible
`POST /v1/audio/transcriptions` (a WAV in, `{"text": ...}` out) running Whisper
large-v3-turbo whole (decoder and processor too) in fp16, read from this PC's Hugging Face
cache with the hub offline, as every model is. It answers the home network only and
refuses any other client; it never writes audio or words to disk, and its log holds
durations and timings, never words. Without `--language` it detects the language of each
utterance (`--language no` or `en` fixes it). On a 12 GB card it adds about 2 GB (1.6 GB of
fp16 weights, its CUDA context and one 30 s window's activations); a 3 s utterance is
expected to take about 0.3-0.5 s (an estimate from the model's arithmetic, not measured on
a GPU here: `docs/realistic-world.md`, "Speech to words"). On a CPU (`--device cpu`, fp32)
it works but is slow: about 9-11 s for 3 s of speech on this repository's 4-core container.

**No host downloads a model.** `fetch_models.py` is the one download: DINOv2-B, Whisper
large-v3-turbo (the hearing sense and the ASR host's model, fetched whole: weights,
tokenizer, processor and generation config), the speaker model its people memory knows
voices by (WavLM Base+ x-vector, ~0.4 GB) and Qwen3.5-9B (~19 GB) come into the GPU PC's
Hugging Face cache, each is loaded back with the network
off, and it prints each card's licence line. From then on every load reads the cache with
the hub offline (`brain/hub.py`): a model that is not there stops with the command to
fetch it, and nothing asks the internet for a newer version. Without the speaker model,
voices are known by their signature, and the life's log says so once
(`docs/region-parallel.md`, "Voices").
Frames from the world reach the feature host **as raw frames** from the Spark and come
back as features; the Spark never runs a frozen encoder unless you start it with
`--encode-on-coordinator`.

### 3. Phones and small PCs: the people's models (and aux brains)

On an Android phone (Termux) — one per person, or one phone for several:

```bash
pkg install llama-cpp
# a small instruct model in GGUF, e.g. Qwen3-1.7B Q4_K_M (~1.1 GB), copied to the phone
llama-server -m qwen3-1.7b-q4_k_m.gguf --host 0.0.0.0 --port 8080 -c 4096 -t 4
```

or on a small PC, `ollama pull qwen3:1.7b && OLLAMA_HOST=0.0.0.0 ollama serve`. Put each
address on that person's card in `world/household.json` on the world PC (`{"name": "Marit",
..., "mind": {"url": "http://192.168.1.31:8080/v1", "model": "qwen3-1.7b"}}`) and restart
the world server; it prints who talks through which model. For people who also act on
their own, start the person-runner on the world PC too: `python -m world.people_host
--world ws://127.0.0.1:8800/ws` (it finds the world's admin token there). Keep the phone
charging and on the home Wi-Fi.

An **aux brain** (a small model the being itself may consult, `--consult`) is the same
server on `127.0.0.1` plus the device worker: `python -m brain.distributed worker --join
<CODE> --aux phone=llamacpp:http://127.0.0.1:8080` (enrol it on the Spark first: `pair --name phone`).
`python system_check.py --role phone` checks the local server.

### 4. The DGX Spark: the brain, its training, its nights

```bash
python scripts/fetch_models.py --role spark --preset spark-donor   # once: the teacher's tokenizer, the donor (Qwen3.5-2B)
python scripts/preflight.py --preset spark-donor --modalities text,hearing,vision,scene    # the machine, the teacher, the senses
python scripts/fetch_corpora.py --root corpora --all      # books and speech (video is yours: corpora/video)
mkdir -p ~/.config/hbp && cp deploy/life.env.example ~/.config/hbp/life.env    # edit WORLD, LIFE_ARGS
python system_check.py --role spark --world ws://worldpc:8800 --preset spark-donor \
    --modalities text,hearing,vision,scene --admin-token-file ~/.config/hbp/world-admin-token \
    --being-token-file ~/.config/hbp/world-being-token
```

`--modalities text,hearing,vision,scene` gives it hearing, sight (the rendered world's frames
to the feature host) and a body. Then start the life — its infancy first:

```bash
cp deploy/systemd/hbp-*.service deploy/systemd/hbp-*.timer ~/.config/systemd/user/
systemctl --user daemon-reload && systemctl --user enable --now hbp-life.service
loginctl enable-linger $USER                               # it lives while you are logged out
journalctl --user -u hbp-life -f                           # its log
systemctl --user enable --now hbp-battery.timer            # the daily battery, 05:30 (docs/research/protocols.md)
systemctl --user enable --now hbp-research-page.service   # the research page, http://spark:8090 (docs/research/analysis.md)
```

which runs, with your `life.env`:

```bash
python run_life.py --world ws://worldpc:8800 --checkpoint checkpoints/life.pt \
    --preset spark-donor --modalities text,hearing,vision,scene --corpora corpora --host 0.0.0.0 \
    --port 8080 --owner Owner --being-token-file ~/.config/hbp/world-being-token
```

**The life's page** (`--port 8080`: `/`, `/mind`, the dashboard, the research API) answers
the home network only, and only under a home-network name. It listens on every address
of the Spark with `--host 0.0.0.0`, as the `life.env` examples say (without it, only on
`127.0.0.1`: researchers' PCs, the visit client's `--research` and your browser elsewhere
cannot reach it); any other peer is refused by the page itself. An address, a single-label or
`.local` name works, or a name listed in `HBP_HOME_NAMES` on the Spark. Every route but
the two static pages wants the owner's **page token**, `research/.page-token`. The life
makes it owner-only at its first start, beside the research token. Under the life's own
account (step 5), `accounts.sh` writes it twice: the life's copy, and yours in
`~/.config/hbp/page-token`. The page asks for it once per browser tab and keeps it in
that tab only. The research API keeps its own
token (`research/.token`). A researcher's token does not open the owner's page, and the
page token does not open the research API. Check it from your PC:
`python system_check.py --role spark --life http://spark:8080 --page-token-file <a copy>`.

(Without systemd: `deploy/cron/hbp.cron`.) **Its night is inside the life**: at 01:00 (the
house's clock, Oslo's: "The house's clock" above) it
goes to bed in the dark house, sleeps, and the night runs — the day's diary written, the
day relived, then consolidate, practice, connect, tune, improve (its weakest measured
domain: `brain/agency/improve.py`; `--voice`, `--self-change`, `--self-approve-tools`
are your settings for it, as for `night.py`; `/improve-status` at its terminal) — and it
is awake by 05:00. `hbp-night.timer`
(`night.py`) is only for a brain that talks but does not live in a world; it does nothing
while the life runs, and `night.py` refuses a checkpoint the life holds.

### 5. The life's own account, and the record's (the Spark, before researchers visit)

The being may change its own code, and a change that passes the gate runs in the living
process (`docs/security-review.md`, H1). Run as you, that code could read your tokens and
the keys to your other machines, and rewrite the research record so that its hash check
still passes (M8). So, as you decided, the life runs as an account of its own, the record
is written by a small process under another account, and each day the record's newest
hash is copied to another machine:

| Account | Runs | Owns | Cannot |
|---|---|---|---|
| `hbp-life` | the life, its nights, the battery, the device coordinator (system units, `User=hbp-life`) | in `/srv/hbp/life` (root's, 0751): the folders of its clone it writes, `checkpoints/`, `workspace/`, `corpora/`, `research/` (`.token`, the research API's), `experiments/`; `~/.config/hbp` (the world's being token, never its admin token), `~/.brain` (its devices), `~/.cache` (every library's cache: its units read `/etc/hbp/caches.env`, which `accounts.sh` writes from `deploy/caches.env`) | write its own code (the clone is `hbp-selfchange`'s, and its units mount it read-only), rename it away (its home is root's), or approve a change; read your home (`ProtectHome=yes`), the record's files, the anchor key, or `/etc/hbp/record.env`; change its settings (`/etc/hbp/life.env` is root's); reach the internet (home addresses only: its computer's look-ups go through the gateway's socket) |
| `hbp-selfchange` | the self-change gate's own process (`brain/guard/gatekeeper.py`, `hbp-selfchange.service`; `docs/self-change.md`, "The gate's own process") | the life's clone of the code, `/srv/hbp/life/human-brain-project` (umask 022: the life reads it); its record and candidates (`/var/lib/hbp-selfchange`) | read the life's folders (0700), the record or the anchor key; reach any network (`PrivateNetwork=yes`); be asked by anyone but the life's account and yours (it reads the peer's account from its socket, `/run/hbp-selfchange/selfchange.sock`) |
| `hbp-record` | the record's writer (`brain/research/recorder.py`) and the daily anchor | `/srv/hbp/research` (folders 2750, files 0640) and the anchor key | be written to by anyone but the life's account (rows) and yours (`resume`): it reads the peer's account from the socket itself |
| group `hbp-research` | you and the research page (its own account each start) | — | write the record |
| `hbp-web` | its computer's read-only web gateway (`world/web_gateway.py`, step 6) | its audit log (`/var/lib/hbp-web`) | see the record, the life's folders or your home; reach any home address (it refuses them, and its unit denies them) |

The life sends its rows to the writer through `/run/hbp-record/record.sock`: it can add
rows, not change one already written, read what others said, or forget anyone. The
welfare rules run in the writer, over every row, and the welfare pause is kept there:
only your account lifts it early (`python -m brain.research.recorder resume --reason
TEXT`). Researchers and the page read the files as before.

```bash
sudo mkdir -p /srv/hbp && sudo chown $USER: /srv/hbp
git clone ~/human-brain-project /srv/hbp/code              # the code the writer, the page and the anchors run
cd /srv/hbp/code && python3.13 -m venv .venv && .venv/bin/pip install -r requirements.txt
sudo deploy/accounts.sh --owner $USER --from ~/human-brain-project --install-units
sudoedit /etc/hbp/life.env                                 # WORLD, LIFE_ARGS (as step 4's life.env)
sudoedit /etc/hbp/record.env                               # ANCHOR_TARGETS: where the daily anchor goes
systemctl --user disable --now hbp-life.service hbp-research-page.service hbp-battery.timer \
    hbp-night.timer hbp-coordinator.service                # your own units, if step 4 started them
sudo systemctl enable --now hbp-record.service hbp-selfchange.service hbp-life.service \
    hbp-research-page.service hbp-battery.timer hbp-anchor.timer hbp-verify.timer
```

`accounts.sh` (idempotent; `--dry-run` says what it would do) makes the accounts and the
group, the folders and their owners, the life's clone of `/srv/hbp/code` (as `hbp-selfchange`,
whose process alone commits a change there: the life sends it the diff and reads the verdict,
and with the gate's process not running, self-change is off and says so), copies
`--from`'s checkpoints, workspace, corpora and record into the empty new places, gives the
life one copy of the research token and the record another (the same token), does the same
for the owner's page token (the life's copy in its `research/.page-token`, yours in
`~/.config/hbp/page-token`), copies your `~/.config/hbp/world-being-token` for the life's
own use (never the admin token; it says so if `/etc/hbp/life.env` gives the life one), makes the anchor
key and prints the line for the other machine, and installs the system units
(`deploy/systemd/system/`). `--devices FILE` gives the life its own device registry (the
GPU PC's hosts, aux phones; or pair them again as `hbp-life`, as below). Log out and in
once: you joined `hbp-research`.

**Whatever you run as the life's account goes through `deploy/as_life.py`**, never `sudo
-u hbp-life`: it runs the command as `hbp-life` in a transient systemd unit with
`hbp-life.service`'s own sandbox (home addresses only, no home folders, nothing writable but
`/srv/hbp/life`, `umask 077`, its environment), in its clone, your terminal its input and
output (`docs/operations.md`, "Three shorthands"; `docs/security-review.md`, H1). Without
systemd it refuses; `--no-sandbox` then runs it through `sudo -u` as before, said and
logged. The life's code changes only in its own clone, and only through the gate's own
process (`hbp-selfchange`); you bring your changes to it as that account, with `sudo -u
hbp-selfchange git -C /srv/hbp/life/human-brain-project -c user.name=Owner -c
user.email=owner@localhost pull --no-rebase --no-edit` (once the life has commits of its own,
git makes a merge commit and needs a name for it; stop `hbp-selfchange.service` meanwhile), and
read its own with `git -C ... --no-pager log` as that account. Its changes: `/srv/hbp/code/.venv/bin/python
-I /srv/hbp/code/brain/guard/gatekeeper.py list` (as yourself: you are its owner; `show ID`,
`approve ID`, `undo ID`). git reads `/srv/hbp/code`, which is yours, for the gate's account only
because `accounts.sh` lists it as trusted in that account's own `~/.gitconfig` (`safe.directory`;
a `-c safe.directory=...` on the command line does not reach a local clone or pull).

**The anchors' other machine** (any Linux box but the Spark: the GPU PC, a NAS): an
account that keeps an append-only log, and the Spark's key, which may only append to it
or read it (`deploy/anchor-append.sh`, `deploy/anchor-authorized_keys.example`):

```bash
sudo useradd --create-home --shell /bin/sh hbp-anchor
sudo install -m 0755 deploy/anchor-append.sh /home/hbp-anchor/anchor-append.sh
sudo -u hbp-anchor sh -c 'umask 077; touch ~/anchors.jsonl; mkdir -p ~/.ssh'
sudo chattr +a /home/hbp-anchor/anchors.jsonl              # append-only, even for its owner
# the line accounts.sh printed (between the single quotes), into its authorized_keys:
echo 'restrict,command="/home/hbp-anchor/anchor-append.sh" ssh-ed25519 AAAA... hbp-record@spark anchors' \
    | sudo -u hbp-anchor sh -c 'umask 077; cat >> ~/.ssh/authorized_keys'
```

`umask 077` matters: on Ubuntu and Debian a new account's own group makes `sudo -u` create
`~/.ssh` group-writable (0775), and sshd then refuses the key (`bad ownership or modes`).

Then on the Spark `ANCHOR_TARGETS=--ssh hbp-anchor@<that machine>` in
`/etc/hbp/record.env`, and the first anchor at once: `sudo systemctl start
hbp-anchor.service`. Any time, as the record's account (the key is its alone: your own
account cannot read it): `sudo -u hbp-record env HOME=/srv/hbp/record
/srv/hbp/code/.venv/bin/python -m brain.research.anchor check --root /srv/hbp/research --key
/srv/hbp/record/.ssh/hbp-anchor --ssh hbp-anchor@<that machine>`, from `/srv/hbp/code`, walks
the chain through every anchor and says plainly if anything was rewritten since one of them.

**What you run yourself** from `/srv/hbp/code`, with `export
HBP_RECORD_SOCKET=/run/hbp-record/record.sock`: the researcher commands without `--life`
(`python -m brain.research begin|end|mark|note|resume`), preregistration and blind coding
write through the writer as you; reading (`verify`, reports, exports, the page) reads the
files. Adding a participant to the registry: `sudo -u hbp-record /srv/hbp/code/.venv/bin/python
-m brain.research.participants --root /srv/hbp/research add ...`, from `/srv/hbp/code`, while
everything runs (the writer reads the registry at each session's start). It writes the
registry, the person's join token (`/srv/hbp/research/join/`, the record account's alone:
0700, the token 0600) and the visitors file (`/srv/hbp/research/visitors.json`, beside the
registry, readable by your group) together; copy the visitors file to the world PC.

**Forgetting someone** spans both accounts' files, and each account does its own part
(`docs/research/governance.md`, "Two passes, one plan"). Stop the life, keep the writer
running, and run the one command as yourself:

```bash
sudo systemctl stop hbp-life hbp-battery.service hbp-battery.timer hbp-night.timer
.venv/bin/python -m brain.research.participants --root /srv/hbp/research \
    --visitors-file /srv/hbp/research/visitors.json withdraw R01 --socket /run/hbp-record/record.sock --dry-run
.venv/bin/python -m brain.research.participants --root /srv/hbp/research \
    --visitors-file /srv/hbp/research/visitors.json withdraw R01 --socket /run/hbp-record/record.sock   # type R01
sudo systemctl start hbp-life hbp-battery.timer hbp-night.timer
```

The record pass runs inside the writer, which lets only your account ask. The life pass
runs as `hbp-life` through `deploy/as_life.py`, in the life's service's sandbox (sudo may
ask for your password; where systemd does not run, `withdraw --no-sandbox`). It finds
the life's stores from the life's own settings (`/etc/hbp/life.env`) in its clone, its
forks under `experiments/` included. Nothing runs as root, and nothing is lent. If it stops
part-way, the report says which pass, and the same command finishes it. Forgetting keeps
every hash, so every anchor still holds (`anchor check`). The household's memories are on
the world PC: forget them there first, with `world.people_host` stopped (`python -m
brain.research.governance household NAME --pseudonym R01 --household-memory world/.people`).
Then copy the visitors file there (it is the record account's to write: if the command
says it was not written, `sudo -u hbp-record /srv/hbp/code/.venv/bin/python -m
brain.research.participants --root /srv/hbp/research visitors` writes it). `docs/operations.md`,
section 6, has the whole procedure.

**Enrolling** a voice into the life's people memory runs as the life's account, with the
life stopped. The life's account cannot read the registry, so you give it the person's
entry on its standard input:

```bash
sudo install -o hbp-life -m 0600 anna.wav /srv/hbp/life/anna.wav
.venv/bin/python -m brain.research.participants --root /srv/hbp/research show Anna --as-registry \
  | /srv/hbp/code/deploy/as_life.py /srv/hbp/code/.venv/bin/python /srv/hbp/code/scripts/enrol_owner.py \
      --role researcher --name Anna --registry - --voice /srv/hbp/life/anna.wav --state checkpoints/world.state
sudo rm /srv/hbp/life/anna.wav
```

A single-user setup (step 4's user units, no `accounts.sh`) still works exactly as before:
the life writes `research/` itself.

`system_check.py` with `--role all` on each machine, any time: a green/red list, the fix
under each red.

### 6. Its computer: the read-only web gateway (the Spark)

The being's computer on the study desk may look things up on the internet: search and
read pages as text, through a gateway that runs as its own account (`hbp-web`) and a
SearXNG of the house's own (`hbp-searxng`, no Docker), names stripped from every look-up
before it leaves the house, every look-up a `web` row in the record. Everything about it
— its rules, privacy, how researchers read its browsing, switching it off in a protocol —
is in [computer.md](computer.md).

```bash
sudo deploy/accounts.sh --owner $USER --install-units     # again: hbp-web, /etc/hbp/web-gateway.toml
sudo deploy/searxng/install.sh                             # SearXNG in its own venv (downloads it, once)
sudoedit /etc/hbp/web-names.txt /etc/hbp/web-blocklist.txt # your names to strip; sites you block
sudo systemctl enable --now hbp-searxng.service hbp-web-names.path hbp-web-names.service \
    hbp-web-gateway.service
sudo systemctl restart hbp-life.service
python system_check.py --role spark                        # web gateway, web: private, searxng
```

Without it the computer still opens, and its look-ups are refused: "its computer has no
connection".

## The first-day checklist

In this order:

1. Every machine: clone, Python 3.13 venv, `pip install -r requirements.txt`.
2. World PC: `get_godot.py` (and `own_assets.py`, if you have files of your own), start
   the world server with `--asr http://gpu-pc:8300/v1`; it prints where its admin and being
   tokens are (`world/realistic/.admin-token`, `.being-token`); copy them to the Spark
   (`chmod 600`).
3. Phones / small PCs: `llama-server --host 0.0.0.0` (or Ollama); fill each person's
   `mind` in `world/household.json` on the world PC; restart the world server and read who
   talks through which model; start `python -m world.people_host` beside it.
4. Spark: `fetch_models.py --role spark --preset spark-donor`, `preflight.py`,
   `fetch_corpora.py`, the coordinator; `pair --name gpu-pc` (and any aux-brain phone).
5. GPU PC: `fetch_models.py --role gpu-pc`, then start the feature host and the teacher
   host with their join codes, and the ASR host (`python -m world.asr_host --port 8300
   --device cuda`); `system_check.py --role gpu`, and on the world PC `system_check.py
   --role world ... --asr http://gpu-pc:8300/v1`, until both are green.
6. Spark: `system_check.py --role spark ...` until it is all green (the night schedule
   goes green with step 8).
7. **Enrol the owner** on the Spark, before its first day: `python scripts/enrol_owner.py
   --name <your name> --avatar Owner --record 15` (your name, your visitor name in the
   world — the life's `--owner` — and your voice, its print made by the speaker model on
   the GPU PC's feature host; into `checkpoints/memory/people/`, where the life looks).
   It knows you from its first moment.
8. Spark: `life.env`, then `systemctl --user enable --now hbp-life.service` and
   `loginctl enable-linger`. Its infancy starts: two accelerated days in the reference
   house (the log prints each step; `checkpoints/life.pt.life.json` says where it is).
   Before researchers visit (or from the start): the life under its own account and the
   record under another, with daily anchors on another machine — step 5,
   `sudo deploy/accounts.sh --owner $USER --install-units`, then the system units instead
   of your user units; `system_check.py --role spark` checks the accounts, the writer and
   the newest anchor. Its computer's read-only web gateway, if you give it one: step 6
   (`deploy/searxng/install.sh`, then the gateway's units; `system_check.py` checks them).
9. Open `http://spark:8080/mind` — its body, needs, regions and thoughts, live. It asks
   for the owner's page token: paste the contents of `research/.page-token` on the Spark
   (`~/.config/hbp/page-token` once the life has its own account).
   Researchers: on the Spark, `python -m brain.research.participants add NAME --role
   researcher --consent-version 2` for each. Give them their join token file
   (`research/join/R0n.token`) and a copy of `research/.token`. Copy `research/visitors.json`
   to the world PC's `world/visitors.json` (`docs/research/visiting.md`).
10. When the log says it lives in real time (`living in real time (2 accelerated day(s)
    behind it)`), visit it: `$GODOT --path world/realistic -- --visit worldpc:8800 --name
    Owner --mic --tts`. Walk up to it and say hello. Give it a name: "your name is …".
11. The next morning, read its night in the log (`Night 01:00-05:00: slept ...`) and in
    `/mind`; `/embodied` and `/aware` at its terminal measure it.

## What to expect

These are predictions; the figures from this repository's machine are on a tiny brain on
a CPU, and the first real days on the Spark will replace them.

**Days 0–2: infancy, accelerated** (`run_life.py`, `brain/embodiment/growing.py`). Four
beings at once in copies of the reference house — the same rooms, ids and household as
the realistic world, so what it learns carries over — one in a kitchen that resets so it
can learn to eat. Each accelerated day is `--day-steps` (200) stretches lived and learned
from, the world clock swept from 07:00 to 23:00 across them so it meets the household at
breakfast, in the garden and by the evening fire; a caregiver's hand guides it at first
and fades to nothing by the end of day 2. Each day ends with a compressed night (the same
phases, 10 minutes). On the Spark an accelerated step is estimated at 5–10 s (it lives
16 ticks in four houses, then trains on them), so the two days take about one to two
hours. The log prints the real seconds per step; `--day-steps` scales it.

**Day 2: it moves into the realistic world, and you can talk to it.** What it can do then:

* **sleep** — yes, every night: at 01:00 it goes to bed (walking there as its caregiver
  did, by memory in the dark), sleeps, and its night runs; it wakes and gets up by 05:00;
* **walk, look, touch, pick things up** — yes; it has lived about 25 000 ticks across its
  four houses (an hour and a half of world time between them). Expect wandering and
  bumping more than errands;
* **eat when hungry** — sometimes. Hunger comes slowly (energy falls 0.055 an hour), so it
  needs food a couple of times a day; on the tiny CPU brain, learning to eat in the
  reference kitchen reached 53% success against 23% for a random policy after 100 steps.
  Nothing dies — a starving body loses health and faints — and `--live-guidance 0.2` gives
  it back a light hand for its first real days if it does not eat;
* **know the household** — it hears them by name once they introduce themselves (they do,
  the first time each day they see it), and its memory and nights keep who said what;
* **be visited and talked to** — yes: your words (typed, or spoken with `--mic` through
  the ASR host) reach it with your name, its Mind decides
  how to answer (attend, recall, think, ask, report) and the answer is said aloud in the
  world. With the inherited language (`spark-donor`) its speech is Qwen3.5-2B's decoder
  speaking from a prefix of its own state that two days have only begun to train: fluent
  words, loosely about what is in front of it — not yet a coherent self;
* **its name** — none until you give it one ("your name is …"); the house keeps it and
  calls it so, and it learns its name by being called it (nothing tells its brain);
* **watch, read, listen and play with you** — the films, books and music of your library
  (above) are on the television, the study shelf and the radio; it can watch, read,
  listen, cook and play beside you (`watch`, `read`, `listen`, `play`, `cook`), and what
  it lives — every word it heard and said, who said it — is kept in its life memory, with
  a diary written each night from what it actually lived.

**After day 2**, every night consolidates what it was told, practises checkable questions
(who said it, how it knows, what someone who did not see believes), forms connections
where the day's evidence says they help, and tunes itself — each change measured and kept
or undone before 05:00. The embodied measures (`/embodied`: mirror mark, contingency,
agency, ownership) and the awareness battery (`/aware`) say, against their controls,
whether self-awareness is appearing; expect them to fail early on — in this repository the
mark test's scorer passes a scripted oracle in the realistic world, and a newborn brain
does not.

## What was run here

On this repository's 4-core CPU container, with Godot 4.4.1 under Xvfb (OpenGL on
llvmpipe — software rendering): a tiny embodied brain lived in the Godot world over the
network end to end (`tests/test_life_in_godot.py`, five minutes): it saw the rendered
view, walked, was fed by the caregiver's hand, heard its owner (a scripted visitor) say
"hello, how are you?" and answered through the Mind — thinking first — aloud, so the
visitor heard it; it ignored a person of the house naming it and took the name its owner
gave; at a faked 01:00 it went to bed in the dark house, slept, and its night ran (diary,
relive, consolidate, practice, connect, tune, improve, compressed into ~15 s); it woke, and the world's
own mirror scenario ran on its body through the embodied measures (the scorer passed the
oracle there). Latency per tick through Godot is in `docs/realistic-world.md` ("The life
over the network").
