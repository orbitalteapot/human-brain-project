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
  processes, not something the policy chooses.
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
| 32 GB GPU PC | **hosts the teacher** (Qwen3.5-9B bf16, ~20 GB). Top-64 targets are 15.7 MB per text step (0.13 s on 1 GbE). Run alongside training, text steps go ~42 s → ~24 s (1.77×) and ~20 GB is freed on the Spark. Also voice and consult models, and transcription | hold a full-size brain replica: training state alone is ~29 GB before activations |
| 16 GB GPU PC | transcription, a small consult model, evaluation | the same |
| CPU-only PC | transcoding and decoding, vocabulary counting, indexing | GPU work |
| Android phone (Termux) | light CPU tasks, while charging only (vocabulary counting, short transcodes) | sustained work: it throttles and drains |
| iPhone | nothing: iOS does not allow a background Python worker | — |
| Router | the network itself | compute: weak CPU, little RAM, usually no Python |

**Transcoding is limited by storage, not by cores.** Decoding the archive is 51 days on
the Spark's 20 cores, or 19.6 days with 32 more cores. But moving the archive once takes
32 days over 1 GbE, 3.2 days at 10 GbE, and 101 days over Wi-Fi. Distribute it when the
archive sits on shared storage with a fast link; otherwise the network is the
bottleneck.

**Training the brain across these devices does not pay at full size.** A replica does
not fit on a 16 or 32 GB card, and one bf16 gradient sync is 7.9 GB, which takes 63 s
on 1 GbE every step. It is not built.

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
  it.

## Discovery

Workers connect **out** to the coordinator, so a phone behind NAT or a firewall works.
They find it, including after its address changes, by listening for the coordinator's
UDP broadcast beacon (port 47474, every 5 s). A beacon carries the address, a
timestamp and a nonce, and is authenticated with an HMAC under the beacon key from the
join code. Beacons that are stale, replayed, or unauthenticated are ignored.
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
charging-only, maximum disk, a shared folder, and model hosting allowed.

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

Both run only where the worker's owner named the model (`--models`, exact string), on a
device that can host one (torch and the brain package importable — a phone running the
folder alone never offers them), and on the GPU only if the owner also gave `--gpu`
(`device: gpu` is declined otherwise; `auto` falls back to the CPU). The worker derives
these needs from the parameters itself (`TaskKind.needs_for`) rather than trusting the
coordinator's copy. The model is built through the same `brain.teacher.build_named_core`
a local teacher uses and kept in a per-worker cache (name, quantization, placement;
the last two) for the life of the worker process — across reconnects, because loading
a 9B model costs minutes. `scratch:<preset>:<seed>[:<tokenizer.json>]` names a seeded
scratch core, which is how the tests run a teacher with no download.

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
  `generate`) is waited on — a training step stands still for its targets, up to 120 s —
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
