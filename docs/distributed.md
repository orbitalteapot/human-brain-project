# Distributed compute — design

The owner's request: *find and discover available compute, whatever the device — phone,
router, PC with or without a GPU.* This is the design the implementation follows.

## Boundary first

The being is built to improve itself and to write its own tools. A system like that must
not be able to acquire machines. So:

- **A device takes part only if its owner enrolls it.** The owner runs `pair` on the
  coordinator, which prints a one-time join code, and starts a worker on the device with
  that code. Nothing scans the network, logs into a device, or installs itself anywhere.
- **The being cannot reach this layer.** Nothing under `brain/agency/` imports
  `brain.distributed`; a test enforces it. Scheduling is ordinary code in the owner's
  processes, not something the policy chooses. The same holds for the core across machines
  (`brain/regionparallel/pipeline.py`, `corelink.py`) and for growing the core
  (`brain/growth/`, protected from its own changes): nothing under `brain/agency/` imports
  the pipeline, and only protected code reaches the owner's growth plan (tested).
- **Workers run only registered task kinds**, with validated parameters: no shell, no
  arbitrary code, no paths outside the worker's declared shared folder.
- **Everything on the wire is authenticated and encrypted.** The data is someone's whole
  life.
- **The owner sees and controls everything.** `status` lists every device and what it
  is doing, `revoke NAME` cuts a device off, and a worker's own owner sets CPU and GPU
  limits, hours, and charging-only.

## What each device can actually contribute

Measured or computed for this workload (`python3` arithmetic in the commit that added
this file). The archive is 175,320 h of life: ~350 TB at 1080p and ~14 TB after
transcoding.

| Device | Contributes | Cannot |
|---|---|---|
| DGX Spark | trains the brain; coordinates | — |
| 32 GB GPU PC | **hosts the teacher** (Qwen3.5-9B bf16, ~20 GB; with `spark-max` Qwen3.5-27B in 4-bit, ~19 GB) and the frozen senses (`./hbp setup gpu --card 32gb`: [hardware.md](hardware.md)). Top-64 targets are 15.7 MB per text step (0.13 s on 1 GbE). Run alongside training, text steps go ~42 s → ~24 s (1.77×) and ~20 GB is freed on the Spark. Also voice and consult models, and transcription | hold a full-size brain replica: training state alone is ~29 GB before activations |
| 16 GB GPU PC | the world PC with `spark-max` (Godot and the speech recogniser: `./hbp setup world gpu --card 16gb`); transcription, a small consult model, evaluation | the same |
| CPU-only PC | transcoding and decoding, vocabulary counting, indexing; **an aux brain**: a 1–8B model in Q4 under Ollama or llama.cpp (~1–5 GB RAM; a few to ~15 tokens/s on 4–8 cores) | GPU work |
| Android phone (Termux) | light CPU tasks, while charging only (vocabulary counting, short transcodes); **an aux brain**: a 0.5–3B model in Q4 under llama.cpp (~0.4–2 GB RAM; a few to ~10 tokens/s), charging-only by default | sustained work: it throttles and drains; PyTorch, so no `teacher_targets` / `generate` |
| iPhone | nothing: iOS does not allow a background Python worker | — |
| Router | the network itself | compute: weak CPU, little RAM, usually no Python |

**Phones and CPU-only PCs as aux brains.** A phone cannot run the brain's model code,
but it can run a small quantized model: llama.cpp builds under Termux, and a 0.5–3B
model in Q4 fits in 0.4–2 GB. Ollama does the same on a PC without a GPU. Such a
model is far weaker than the 9B teacher and hallucinates more — confidently, about
facts it does not have. Nothing here grades it by size: the self consults it like any
other consultant and keeps, per aux brain and per domain, the mean change its answers
made to its own confidence (`Advisors`), so one that does not help stops being asked.
On a phone the worker is charging-only by default, so an aux brain there answers while
the phone is plugged in and is quietly silent otherwise. Section *Aux brains* below.

**Transcoding is limited by storage, not by cores.** Decoding the archive is 51 days on
the Spark's 20 cores, or 19.6 days with 32 more cores. But moving the archive once takes
32 days over 1 GbE, 3.2 days at 10 GbE, and 101 days over Wi-Fi. Distribute it when the
archive sits on shared storage with a fast link; otherwise the network is the
bottleneck.

**Training the brain across these devices does not pay at full size.** A replica does
not fit on a 16 or 32 GB card, and one bf16 gradient sync is 7.9 GB, which takes 63 s
on 1 GbE every step. It is not built. What is built instead, for a core larger than the
Spark, is the workspace *pipelined* over core shards: only activations and their gradients
cross, ~187 MB each way a step at the Spark preset, on a dedicated link
([region-parallel.md](region-parallel.md#the-core-across-machines)).

## Adding a machine, and what each gives

One command, two halves (`./hbp add`, [setup.md](setup.md#adding-a-machine)):

```bash
./hbp add pc32                    # on the Spark: enrols it (pair, as the life) and prints its code
./hbp add --join brain1.…         # on pc32: what it has, what it can run, you confirm each
./hbp status                      # on the Spark: every machine, its roles, what it gives
```

On the machine it reads its cores, memory and NVIDIA GPUs (a unified pool counts the
machine's memory), suggests the roles it can run and why, and sets up only what its owner
confirms:

| role | needs (estimates) | set up as |
|---|---|---|
| `encoders` — the frozen encoders' feature host | a GPU of 6 GB or more | `./hbp setup gpu --features-join` |
| `teacher` — the 9B language teacher | a GPU of 20 GB or more | `./hbp setup gpu --teacher-join` |
| `aux` — a small model the self may consult | no GPU, 8 GB of memory | the worker command with `--aux` (llama.cpp or Ollama there) |
| `gateway` — its computer's one way to the internet | the internet | the gateway role (`./hbp setup gateway` where this hbp has it) |
| `core` — part of the main brain's workspace | 48 GB of GPU or unified memory, a direct link | `python -m brain.regionparallel shard` |

The gateway and a core shard are never assumed (only one machine is the house's way online;
a core shard needs a dedicated cable): `--yes` takes neither unless `--roles` names it.
`./hbp add --detect` only shows. The boundary is this document's first section: a machine
takes part only because its owner ran `./hbp add` on the Spark *and* on it; nothing scans,
logs in or installs itself (tests/test_hbp_machines.py reads the source for it).

What is modular, then: devices join by pairing; frozen encoders are served by any number of
hosts, sharded by measured throughput; aux brains run on phones and PCs; a trainable sense
can train elsewhere (`train.py --split`); the core's workspace can be pipelined over core
shards (`train.py --core-shard`); the body schema knows each device; and the core grows
into whatever memory the Spark has, measured every night (`./hbp grow`,
[hardware.md](hardware.md#growing-the-main-brain)).

**The brain across cards and machines, in order of nearness** ([brain/growth/stages.py](../brain/growth/stages.py)).
One device map for the whole brain: every large stack (the donor's reading and speech, the self
cortex, the workspace, the senses' encoders) cut into layers, every region placed whole on a card.
A machine's own cards first: with more than one card that trains it, the whole brain spans them all
in the life's own process, its modules on their cards and their tensors moved at the boundaries over
the machine's PCIe or NVLink, with no setting
([brain/regionparallel/devicemap.py](../brain/regionparallel/devicemap.py); `--brain-cards off` keeps
one, `stages` the older workspace-only processes). Then its RAM (the offload path,
[compute](hardware.md)). Then other machines as core shards, over a link that is the core's own:
the workspace's stages as before, or, where the rest of the brain does not fit the Spark, other
stacks' layers as parts of the brain on the shards ([brain/regionparallel/remote.py](../brain/regionparallel/remote.py)).
Each card's share is cut by its speed within what its memory holds, a machine's cards contiguous
before the cut crosses a network, the regions on the life's machine; growth has no ceiling but what
all of them hold (and each region against the largest card), and when they are full the night says
what would let it grow ([region-parallel.md](region-parallel.md#the-whole-brain-across-cards-and-machines)).

**Eight gaming PCs on the home network** (one RTX 5090 each): each could be a core shard
(`./hbp add pcN --roles core`), the brain's workspace cut over them, and `./hbp fit --link 1gbe`
(or `10gbe`) counts it. What is supported and what is not, plainly:

* **Supported:** core shards over a link the owner declares as the core's own
  (`--core-link CIDR`): a direct cable, or a switch of their own on their own subnet. Over a 10 Gb
  link each night window's crossings cost ~0.5 ms a boundary at the Spark's width (fit: 3.4 ms a
  window over eight PCs), which a night barely notices.
* **Not supported:** the ordinary home network. `corelink.py` refuses to bind the core anywhere
  but a declared link: `torch.distributed` has no authentication or encryption of its own, so the
  core's tensors never travel on a LAN that the phones and guests share. Declared anyway on 1 GbE,
  each window would spend ~32 ms crossing eight PCs (fit's estimate), a step at the Spark preset
  ~1.5 s a boundary (`lifecore.link_cost`): it works, slowly, and `./hbp check` says it is too slow
  to pay. Wi-Fi and the internet are refused.
* **What they buy:** room, not speed. The whole brain is cut: the first PC keeps the regions (and
  the stacks that grow, while they fit), and every other stack's layers — the donor's speech and
  reading, the senses' encoders — go to the other PCs as parts of the brain, so nothing caps the brain
  but the eight cards together and each region against one card. Those layers do not grow while they
  are on another machine (the workspace's own stages do). By day the living brain stays on the first
  PC while it fits there; a day across machines is counted (each boundary a round trip against the
  0.2 s tick and the senses' 100 ms) and held equal in the tests, not yet run by the life.
  ([hardware.md](hardware.md#a-machines-cards-one-brain) has the numbers.)

## Pairing and transport

- `python -m brain.distributed pair --name pc-32gb` adds a device to
  `~/.brain/devices.json` with its own random 32-byte secret, and prints a join code:
  the device id, the secret, the coordinator's address, and the beacon key.
- **Transport is TLS with a pre-shared key, from the Python standard library**
  (`ssl.SSLContext.set_psk_client_callback` / `set_psk_server_callback`, Python 3.13+).
  The identity is the device id and the key is the device's secret. That gives mutual
  authentication and encryption with no certificates and no third-party packages, which
  is what makes a phone with only the standard library possible. If
  `ssl.HAS_PSK` is false, the worker refuses to run. There is never an unencrypted
  fallback.
- **Revocation** marks the device revoked; the coordinator's PSK callback then refuses
  it. It also rotates the beacon key every join code carries, so a revoked or leaked code
  cannot sign beacons the other workers believe. The coordinator signs its beacon with
  the new key and gives it to every remaining connected device over its own session; a
  device that was off gets it when it next connects (by its code's address or
  `--coordinator`, neither of which needs the beacon).

## Discovery

Workers connect **out** to the coordinator, so a phone behind NAT or a firewall works.
They find it, including after its address changes, by listening for the coordinator's
UDP broadcast beacon (port 47474, every 5 s). A beacon carries the address, a
timestamp and a nonce, and is authenticated with an HMAC under the beacon key from the
join code (or the newer one the coordinator gave the device after a revocation). Beacons that are stale, replayed, or unauthenticated are ignored.
`--coordinator host:port` skips discovery where broadcast is blocked, as it often is on
Wi-Fi. The coordinator learns of a worker when it connects, and never probes addresses.

## Protocol

Over the TLS connection, each message is a length-prefixed JSON header followed by an
optional binary body. The header carries `type`, `id` and `sha256` of the body.

| Message | Sent by | Contents |
|---|---|---|
| `hello` | worker | capabilities, limits |
| `task` | coordinator | id, kind, params, body |
| `result` | worker | id, ok, error, meta, body, sha256 |
| `heartbeat` | both | — |
| `cancel` | coordinator | id |

Bodies have a size cap. Every result's sha256 is checked.

**Capabilities:** CPU cores, RAM, GPU (via torch if present: name, memory, compute
capability), ffmpeg present, free disk, platform and architecture, Python version,
battery and charging state (Android), and link bandwidth measured by the coordinator.

**Limits (set by the worker's owner):** maximum CPU fraction, GPU allowed, active hours,
charging-only, maximum disk, a shared folder, model hosting allowed, and the aux brains
declared (`--aux`; their names are the allow-list for `complete`). Capabilities then
also list each aux brain: name, backend, the model its server says it serves, and
whether it answered (checked at `hello`, and updated by each request in heartbeats).

## Tasks

A registry maps a kind to a handler: `handler(params, body, workdir, limits) -> (meta,
body)`. Handlers validate every parameter. ffmpeg arguments are built from a fixed
template with validated numbers. Paths are relative to the shared folder and checked not
to escape it.

- **`transcode`**: one file to 128p / 16 kHz mono, from shipped bytes or the shared
  folder.
- **`vocab_count`**: token counts over shipped text, with a shipped `tokenizer.json`.
  Deterministic, so a sample of tasks is run twice on different devices and compared.
- **`teacher_targets`**: student ids in, top-k indices and probabilities out. Params:
  `model`, `quantize`, `device` (`auto` | `cpu` | `gpu`), `k`, `temperature`,
  `tokenizer` (the vocabulary fingerprint the caller reads ids in), `rows`, `length`,
  and for a brain that speaks a cut vocabulary `subvocab_bytes` / `subvocab_sha256`.
  Body: the cut's kept ids and fingerprint as JSON (if any), then the ids as int32
  `[rows, length]`. Result: indices int32 then probabilities float16, each
  `[rows, length, k]`, with `dropped_mass`, the fingerprint and what the model loaded
  as in `meta`. Refused (permanently: retrying elsewhere would not help) when the
  fingerprint is not the one the worker's model has, or the cut was not taken from it.
- **`generate`**: a voice or consult model, for `Instruments`. Prompt ids in (same
  `tokenizer` check), `{"texts": [...]}` out; `max_new_tokens`, `greedy`,
  `temperature`, `top_p` range-checked.
- **`complete`**: an aux brain's continuation of a text prompt. Params: `aux` (the
  name its owner declared), `max_new_tokens`, `temperature`, `top_p`, `stop` (up to 4
  strings); body: the prompt as UTF-8; result: the text as UTF-8, with the backend, the
  model and whether `max_new_tokens` was cut in `meta`. No tokenizer at either end.
  Runs only for an aux brain its owner declared on that worker (*Aux brains*, below).

`teacher_targets` and `generate` run only where the worker's owner named the model
(`--models`, exact string), on a device that can host one (torch and the brain package
importable — a phone running the folder alone never offers them), and on the GPU only if
the owner also gave `--gpu` (`device: gpu` is declined otherwise; `auto` falls back to
the CPU). The worker derives these needs from the parameters itself
(`TaskKind.needs_for`) rather than trusting the coordinator's copy. The model is built
through the same `brain.teacher.build_named_core` a local teacher uses and kept in a
per-worker cache (name, quantization, placement; the last two) for the life of the
worker process — across reconnects, because loading a 9B model costs minutes.
`scratch:<preset>:<seed>[:<tokenizer.json>]` names a seeded scratch core, which is how
the tests run a teacher with no download.

## Scheduling

- Tasks are matched to devices by capability and limits.
- A task is a lease kept alive by heartbeats. It is retried on another device when a
  device disappears.
- Stragglers (beyond twice the 90th-percentile time) are run again elsewhere, and the
  first good result wins.
- Results carry checksums, and deterministic tasks are cross-checked.
- `status` shows each device, its capabilities, its current task, its throughput, and
  its failures.
- **A device hosting a model is kept for it.** A model task (`teacher_targets`,
  `generate`, and `complete` — the self waits for an aux brain's answer) is waited on — a training step stands still for its targets, up to 120 s —
  while `transcode` and `vocab_count` are bulk work that can go anywhere. A device that
  can host models is *reserved* while it is running a model task, while a model task it
  could run is waiting, and for `model_reserve` seconds (default 300) after it was last
  leased or returned one. A reserved device is leased model tasks only; bulk work goes
  to other devices or waits. Five minutes is longer than the gap between a run's text
  steps, so a teacher in use stays reserved for the whole run, while a host nobody has
  asked for a model in five minutes transcodes like any other device. When a model task
  arrives for a host whose slots are all taken by bulk work, one bulk task there is
  cancelled and queued again (`preempt` in the coordinator's events; not a failure), and
  the model task takes the slot as soon as the worker says the bulk task stopped. Model
  tasks are also scheduled before bulk tasks. `status` shows a reserved device as "kept
  for models" with the reason; `coordinator --model-reserve SECONDS` changes the window.

## Integration

### The teacher on the 32 GB card

`cfg.teacher = "remote:<device|auto>:<model>"` — one string, not a separate
`teacher_device` field, so the checkpoint's config sidecar, `--teacher` and `--set` carry
it unchanged and there is one place that says where the teacher runs. `<device>` is the
name it was paired under (`auto`: any device that hosts the model). `LanguageTeacher`
then holds a `RemoteTeacherCore` (`brain/remote.py`): the model's tokenizer is loaded on
the training machine (no weights), so `vocab_size()` and `agrees_with()` compare the
brain's tokenizer by identity exactly as for a local teacher, and every request carries
that vocabulary's fingerprint, which the worker checks against the tokenizer it loaded.
A refusal for a mismatch turns distillation off for the run and says so.

    # on the 32 GB PC, as its owner
    python -m brain.distributed worker --join CODE --gpu --models Qwen/Qwen3.5-9B --cpu 0.5
    # on the Spark: the training process is the coordinator for the run
    python train.py corpora/ --preset spark \
        --set teacher=remote:pc-32gb:Qwen/Qwen3.5-9B --set teacher_quantize=none \
        --set tokenizer=sub:checkpoints/vocabulary.json

(`--teacher remote:...` works too and picks the tokenizer the same way as for a local
teacher, but asks for 4-bit; the `--set` form chooses bf16.) The training process starts
the coordinator itself, from `~/.brain/devices.json`, on `BRAIN_COORDINATOR_PORT`
(default 47475): do not also run `python -m brain.distributed coordinator` on that port.
`status` from another terminal shows the devices as usual. The teacher's device is kept
for the teacher (Scheduling, above): with `--tasks 1` a transcode leased to it would
otherwise sit in front of the next batch's targets.

**Prefetch.** `LifespanTrainer.lookahead(sampler)` draws one batch ahead. When the
teacher is remote and the next batch is text, its targets are requested the moment it
is drawn — before the current batch trains — and the future rides in the batch
(`teacher_targets`); `text_step` collects it, waiting if needed, and otherwise computes
targets itself. The teacher's pass for batch N+1 overlaps the brain's step on batch N:
a step costs max(step, teacher) rather than their sum (measured in
`tests/test_distributed_models.py` with a deliberately slow worker: 5 steps of 0.6 s
with a 0.4 s teacher take ~3.5 s ahead against ~5.1 s serially). With a local teacher
the sampler passes through untouched. `teacher_wait` in the step metrics is the time a
step stood waiting.

**Failure.** No capable device connected, the device vanishing mid-request (given up
`grace`, 2 s, after the coordinator stops seeing any capable device: at once for a
dropped connection, after `lease_timeout` for a silent one), or no answer in `timeout`
(120 s): that step trains on the corpus alone (`teacher_missing = 1`), said once per
outage. When a capable worker is back the next request goes through, distillation
resumes, and that is said once. The run never waits for a device.

### Instruments

`--voice remote:<device|auto>:<model>` / `--consult remote:...` in `talk.py`, `chat.py`,
`live.py`: `brain.agency.build.load_instrument` returns a `RemoteModel` with the
`Instruments` duck type (`tokenizer`, `device`, `generate_text`) backed by `generate`.
No device yet is not a failure: it answers once one is there, and answers nothing
(the self hears an empty consultant) while none is.

**The boundary.** Nothing under `brain/agency/` imports this layer or names it. The
adapter is `brain/remote.py` — outside `brain/agency`, and outside `brain/distributed`
too because it needs the brain's tokenizers, which the layer must not import. It is the
only module outside the layer that imports it (a test checks); the agency imports it
lazily inside `load_instrument`, only for a `remote:` spec the owner typed; importing
the agency loads neither (a test checks); and the object the self holds can generate
text with the owner's model on the owner's device and nothing else — no `submit`, no
device choice, no enrollment. Code the being writes never runs in that process at all.

### Aux brains

On the phone or PC, as its owner, with llama.cpp or Ollama already serving a small
model on that device:

    # Termux on a phone: llama.cpp's server on loopback, then the worker
    llama-server -m qwen2.5-1.5b-instruct-q4_k_m.gguf --host 127.0.0.1 --port 8080 -t 4 &
    python -m distributed worker --join CODE --aux qwen=llamacpp:http://127.0.0.1:8080
    # a CPU-only PC with Ollama (default address http://127.0.0.1:11434)
    python -m brain.distributed worker --join CODE --aux small=ollama:qwen2.5:1.5b

`--aux NAME=llamacpp:http://127.0.0.1:PORT` or `--aux NAME=ollama:MODEL[@URL]`,
repeatable (at most 8). The worker relays `complete` tasks to that server with the
standard library's `urllib` — nothing else is installed on the phone.

- **Loopback only.** The URL must be plain `http://` to `127.0.0.1`, `::1` or
  `localhost`, with no path, user or query; the host is resolved when the worker starts,
  every address it resolves to must be loopback, and requests go to that address. A
  URL that is anything else stops the worker from starting (exit status 2). Requests
  ignore `http_proxy` and refuse redirects. A worker can never become a relay to
  another machine or to the internet.
- **The name is the allow-list.** A `complete` task names an aux brain, never a URL:
  the coordinator cannot point a worker anywhere its owner did not. A name the owner did
  not declare is declined by the worker (and never scheduled there). The registry's
  rule against kinds named for code execution stands.
- **Bounded.** `--aux-timeout` (default 120 s) per answer, at most 32 KiB of prompt,
  `--aux-max-tokens` (default 512; a larger request is cut to it and says so), and at
  most 1 MiB of server response (a larger one is refused, not truncated). A server
  that is down, slow, or answers nonsense fails the task at once and for good — no
  other device has that aux brain — and the self hears an empty answer.
- **The owner's limits hold** as for every kind: charging-only (the default on
  Android), active hours, and the CPU share — sent to Ollama as `num_thread`; for
  llama.cpp the thread count is the `-t` the owner starts `llama-server` with. A device
  that consults an aux brain is kept for it like a model host (*Scheduling*).
- **The shapes** are llama.cpp's `POST /completion` `{"prompt", "n_predict",
  "temperature", "top_p", "stop"}` → `{"content"}`, `GET /health`, `GET /props`
  (`model_path`), and Ollama's `POST /api/generate` `{"model", "prompt", "stream":
  false, "options": {"num_predict", "temperature", "top_p", "stop", "num_thread"}}` →
  `{"response"}`, `GET /api/tags`. They follow the servers' documentation and are
  tested against fakes on 127.0.0.1, not against the real servers. llama.cpp's
  `/completion` takes the prompt raw (no chat template); Ollama applies the model's
  template.

**For the self.** `remote:<device>:aux:<NAME>` names one aux brain (`--consult` or
`--voice` in `talk.py`, `chat.py`, `live.py`; there is no `auto`, since an aux brain
belongs to its device). `--aux` offers every aux brain on a connected device: the
entry point starts the coordinator, waits up to `--aux-wait` seconds (default 10) for
the enrolled devices to connect, and adds each aux brain they advertise as a
consultant. Each is known to the self as `<device>/<NAME>` — however it was named on
the command line — so `Advisors` keeps one standing per brain, `Decision.instrument`
records which was asked, and `/advisors` shows what each one's answers did. What the
self holds is a `RemoteAuxBrain` (`brain/remote.py`): `complete(prompt,
max_new_tokens=, temperature=, top_p=)`, text in and text out, on that one aux brain of
that one device — no other work, no tokenizer, no choice of device. While its device is
away (switched off, out of its hours, unplugged where it works only while charging)
it answers `""` at once, or within `grace` (2 s) of the device vanishing mid-answer,
and says so once; the self learns that asking it did not help. When the device is back
it answers again, and that is said once.

### The body

The owner's requirement: *a new device added becomes part of the main brain, and it
instinctively must know its capabilities.* So the self has a body schema
(`brain/selfhood/body.py`): this machine, and every enrolled device that has connected
to this process's coordinator, each with what it can do.

- **Measured, never named.** A part's kind comes from what its worker measured: a
  device that runs Android is a phone, one with a GPU a GPU PC, any other a CPU PC —
  the name it was paired under plays no part. Compute is its cores (times the share its
  owner lends), memory and GPUs; what it offers the self is what its owner allowed and
  its worker can run — a hosted model (as teacher, voice or consultant), its aux
  brains by name, model and size where the server reports one, transcoding and
  vocabulary counting; its state is connected, available, or why not ("unavailable:
  on battery", "outside its hours (22:00-07:00)"). Heartbeats keep the battery and aux
  brain state in `status()` current. `Body.describe()` renders these fields as
  first-person sentences, and leaves out what was not measured (`/body` in `talk.py`,
  `body` in `chat.py`; `/how` includes it).
- **One way.** `brain.remote.Nerves` — the owner's code — reads `status()` every half
  second and updates the `Body`. The self is given `Body.view()`, whose every member
  reads; it holds no coordinator, and cannot enroll, revoke, start or command a part
  (`tests/test_distributed_boundary.py`). `talk.py`, `chat.py` and `live.py` build one
  with `brain.remote.embody()`: it uses the coordinator already running, or starts one
  when devices are enrolled — no `--aux` needed. With none enrolled (or the port held by
  a training run) the body is this machine alone.
- **Instinct.** When a part carrying an aux brain or a hosted model joins, the Mind
  takes it up as a consultant at its next moment, through the same `load_instrument`
  the command line uses (named `<device>/<NAME>` or `remote:<device>:<model>`); when the
  part leaves it is let go, and what asking it taught the self is kept for when it
  returns. Consultants the owner named stay. A part that is connected but unavailable
  (on battery, out of hours) keeps its consultants, but they are not asked: the self
  knows it cannot reach them, rather than learning that they "did not help".
- **Innate prior, then learning.** `Body.prior` scores an advisor from what is measured
  about it — model size where its server reports it (0.3B → 70B parameters), the
  memory it sits in (a GPU's, or a quarter of the RAM for a CPU; 1 → 128 GiB), and once
  it has answered, how long that took (120 s → 1 s) — on log scales, averaged over the
  terms that exist. `Advisors` holds it as one pseudo-answer worth at most +0.01
  confidence: among advisors nobody has asked yet the higher prior is asked first, and
  the estimate afterwards is the mean of that pseudo-answer and the real ones. One real
  answer counts as much as the prior; three that do not help outweigh it
  (`tests/test_body.py`). Priors are re-derived each session and never saved.
- **Felt.** Two interoceptive channels are appended (never inserted):
  `parts_available` (usable parts over known parts) and `compute_available` (usable
  over known CPU cores and GPU memory, averaged over the pools it has). Each moment of a
  conversation reads them from the body; training feeds 1.0 — a training run is one
  body that does not change under it — so trained checkpoints load and run unchanged.
  They join the "condition" token beside tiredness and age, so the workspace keeps its
  shape; that projection's first layer gains two input columns, which start at zero in
  a new brain (built with the same random draws as before, so no other weight changes)
  and in an old checkpoint (`brain.checkpoint.migrate_interoception`, run by
  `load_compatible`): an old brain perceives exactly what it did, and the columns learn
  from the first training step. A mind state or training state saved with 16 channels
  is widened with the neutral values (`interoception.widen`). The thalamic relay reads
  every channel (`sensor_dim` 24; it used to read the first 16). Its columns past the
  first 16 start at zero, in a new brain and in an old checkpoint alike, so it relays
  what it did and learns the rest.
- **Remembered.** A part joining, leaving, becoming unavailable, returning or being
  revoked is an event; the Mind writes each into the self-model's autobiography as
  `kind="body"`. The live view (`/mind`) draws the body as its own panel: each part's
  state with the page's status icon and label, its compute, and what it offers with the
  prior the self holds for each advisor.

### Corpus scripts

Both start a coordinator in the script's own process, from `~/.brain/devices.json` on
`BRAIN_COORDINATOR_PORT` (`--devices`, `--port`), wait up to `--wait-for-devices`
seconds (default 15) for the enrolled workers to find it, and stop it when done. A
training run with a remote teacher holds that port, so they run before or after it (the
script says so if the port is taken); the pipeline runs them as separate stages anyway.
The work is handed out by `brain.distributed.fanout.Fanout`: an item goes to a device
only while devices have a free slot for it (`Coordinator.capacity`, which leaves out a
device kept for models), the rest is done by this machine's own threads, and when those
run out of work they take back tasks no device has started (`Coordinator.withdraw`).

**`scripts/transcode_life.py --distributed`.** The same per-file transcode (128p short
side, 16 kHz mono AAC, `veryfast`, CRF 28) as `transcode` tasks, alongside the local
`--workers` (0: only on the devices). Two modes:

- `--shared-root PATH`: the archive is on storage every worker mounts, each started
  with `--shared` at its own mount point; PATH is that folder on this machine, and a
  task names the file relative to it. Workers read the footage themselves. The fast
  path — and given the numbers above, the only one that scales to the archive.
- otherwise the file's bytes are shipped in the task (up to 512 MiB a file; larger ones
  are done locally; at most 2 GiB in flight). The script first prints that the network
  will bound the run, with the archive's figures (32 days at 1 GbE, 3.2 at 10 GbE, 101
  over Wi-Fi) and this corpus's own.

Each result's sha256 is checked by the transport and again before writing; the bytes
go to `NAME.part.mp4`, are decoded (first video and audio frame, PyAV, else
ffprobe/ffmpeg) and checked for the asked-for short side and sample rate, mono, and
audio if the source had any, then renamed into place — so anything in `--out` is
finished, and a re-run skips it (resumable). Local transcodes are checked the same way.
Transcript sidecars are copied as before. A device that fails or vanishes mid-file has
the file retried on another device, `max_attempts` (5) times in all; a file that fails
every attempt is listed at the end with each device's error, and the exit status is 1.
Progress lines give files done and left, and files/min and MB/s per device (`local` is
this machine), with a per-device table at the end. `--dry-run` starts nothing.

**`scripts/build_vocabulary.py --distributed`.** The corpus is read here, in the same
order and with the same `--max-bytes` sample; blocks are packed into shards
(`--shard-bytes`, default 16 M characters, at most 1,024 blocks) and each shard is
counted by this machine (`--local-workers`, default 1 — one already uses every core) or
by a device as a `vocab_count` task with the teacher's `tokenizer.json`. The task's
`segments` keep the shard's blocks apart, so each is cut and encoded exactly as a local
count cuts it, and the counts are summed here into each root's array: the vocabulary
file is byte-identical to a local one (tested, apart from its build time). Before
sending anything the script checks, on a sample, that the shipped tokenizer gives this
machine's ids — a `transformers` tokenizer is shipped as its Rust backend with
truncation and padding off, encoded with `add_special_tokens=False`, which is how it is
called here — and counts everything locally if it does not. A shard a device fails,
answers inconsistently (wrong tokenizer digest, ids out of range, a total that does not
add up, a cross-check disagreement), is counted here instead.

**`run_pipeline.py --distributed`** passes `--distributed` to the vocabulary stage.
Transcoding is not a pipeline stage: the owner runs `transcode_life.py` on the
originals first, and the pipeline reads `corpora/video` (said in `--help` and `--plan`).

### Not yet verified on the real machines

Aux brains: the llama.cpp and Ollama request and response shapes were written from
their documentation and tested only against fakes; not run against a real
`llama-server` or Ollama, not on a phone under Termux, and the model sizes and speeds in
the device table are typical figures, not measured here.

The body: llama.cpp's `/v1/models` `meta.n_params` and Ollama's `parameter_size` were
taken from their documentation and tested against fakes; a phone is recognised as one by
the worker's Android check (Termux's environment), which has not been run on a phone;
the prior's scales (0.3B–70B, 1–128 GiB, 1–120 s, a CPU's memory counted at a quarter)
are judgements, not measurements, and are small by design so that answers decide. The
tests run real workers on 127.0.0.1 joining and leaving mid-conversation.

Everything above runs in the tests on 127.0.0.1 with scratch cores. Not measured: the
9B teacher's forward time on the 32 GB card (the 1.77x assumes it is under the Spark's
step time), the 15.7 MB result over the real link, bf16 Qwen3.5-9B fitting beside a
desktop on that card, and the `hf:` tokenizer fingerprint agreeing between the Spark's
and the PC's `transformers` versions (a mismatch is refused, not silent). For the
corpus scripts: transcode throughput per device and the shipped-bytes mode over a real
1 GbE or Wi-Fi link, a real NAS mounted under different paths on different workers,
files over 512 MiB, `vocab_count` with the real Qwen `tokenizer.json` (~11 MB per
shard) on a phone, and whether five minutes is the right `model_reserve` for a real
run's mix of text and video steps.
