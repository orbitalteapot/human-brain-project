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
- **`teacher_targets`**: student ids in, top-k indices and probabilities out. Only on a
  worker whose owner allowed model hosting. The model is loaded once per session.
- **`generate`**: a voice or consult model, for `Instruments`.

## Scheduling

- Tasks are matched to devices by capability and limits.
- A task is a lease kept alive by heartbeats. It is retried on another device when a
  device disappears.
- Stragglers (beyond twice the 90th-percentile time) are run again elsewhere, and the
  first good result wins.
- Results carry checksums, and deterministic tasks are cross-checked.
- `status` shows each device, its capabilities, its current task, its throughput, and
  its failures.

## Integration (after the layer exists)

- **Teacher:** `cfg.teacher = "remote:<device|auto>"` gives `LanguageTeacher` a remote
  core whose `targets()` runs on the worker. The trainer requests the next batch's
  targets while the current batch trains.
- **Instruments:** `--voice remote:<device>` / `--consult remote:<device>`.
- **Corpus scripts:** `transcode_life.py --distributed` and `build_vocabulary.py
  --distributed`.
