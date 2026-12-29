# One brain across several machines

The owner's proposal: give the core — workspace, memory, self, choosing — the whole
DGX Spark, and run the other regions on other machines. It was measured first, because
whether it pays depends on where the weight and the work actually are, and then built
twice over:

1. **Frozen sense encoders on many small GPUs — the primary path.** The owner's decision:
   vision becomes DINOv2 ViT-B/14 and hearing the encoder of Whisper large-v3-turbo,
   frozen; everything trainable stays on the Spark. A frozen encoder is a pure function
   of a window, so any number of hosts serve it, sharded by window id, ahead of time,
   with no gradient crossing the network (`brain/regionparallel/features.py`,
   `encoders.py`). Below: *Frozen encoders served by many hosts*.
2. **Trainable senses on another machine** (`train.py --split`): a sense with its own
   optimizer on a host, gradients exchanged per window, held equal to the one-machine
   step by tests. Still the path for any region that trains away from the coordinator.
   Below from *Where the brain is heavy*.
3. **The core itself across machines** (`train.py --core-shard`): the workspace's layer
   stack pipelined over the Spark and one or more core shards, so the main brain can be
   larger than one machine. Below: *The core across machines*.

## Frozen encoders served by many hosts

A host is a forward-only, stateless feature server. Its owner starts it once
(`python -m brain.regionparallel host --join CODE --media <its copy of the corpus>`,
GPU or CPU); it connects out to the coordinator's TLS-PSK region port as that enrolled
device and measures its own throughput. The coordinator's `FeaturePool`:

* tells it which encoders to serve — each built from a small spec on the host (the
  pretrained weights from its own Hugging Face cache and only from there, with the hub
  offline for the load: fetched once by the owner with `scripts/fetch_models.py --role
  gpu-pc`; in tests, small randomly initialised `transformers` Dinov2/Whisper models
  built from configs). Every host reports its weights' fingerprint, taken in fp32 before
  the weights are cast for the device, so a GPU host in fp16 and a CPU host in fp32 serve
  one function side by side; a host whose encoder is a different function is not used
  for it;
* only gives an encoder to a host that can hold it (its GPU in fp16, else half its RAM
  in fp32 on the CPU — slower, still useful);
* cuts each batch into **shards** — one batch row's consecutive windows of one file,
  per encoder — and keeps shards in flight on each host **in proportion to its measured
  throughput** (the TFLOPS it measured at start, then the windows per second it actually
  delivered), sending each shard to the host that would finish it soonest;
* **prefetches**: `stream(batches, depth)` keeps `depth` batches submitted ahead of
  the one being trained on. A frozen encoder has no staleness, so features can be made
  well ahead and the trainer waits only when the hosts together are slower than a step;
* **re-shards**: a host that vanishes has its shards handed to the others; one that
  joins mid-run is told to serve and starts taking shards; a shard running far longer
  than usual is also sent to an idle host and the first answer wins; a host whose copy
  lacks a file (or holds a different one, by size) is refused that shard and another
  takes it. Only throughput changes. With no host serving an encoder the pool says so
  once and waits — or, with `local_device`, encodes on the coordinator — never a step
  without the sense.

The host reads frames from its own copy of the corpus (decoding the next shard while
encoding the current one) and returns fp16 features. Per window:

| encoder | features | bytes per window |
|---|---|---|
| DINOv2 ViT-B/14 at 448 px | 8 frames × (32×32 patches pooled 4×4 = 64, + CLS) × 768 | 798,720 |
| Whisper large-v3-turbo encoder | 2 s → 100 positions (the 1,500-position table cut to the window, not 30 s of padding) pooled 4× = 25 × 1280 | 64,000 |

At the `spark` batch (160 windows a step) that is **~138 MB of features into the
coordinator per step** (128 MB of it vision), from however many hosts — ~1.2 s on 1 GbE,
hidden by prefetch whenever the step takes longer. The bytes do not depend on the size
DINOv2 reads frames at: **the pool follows the image size to the brain's scene grid**
(`Config.vision_grid`, 8: `frozen.vision_pool_for` = image_size / 14 / grid), so the
presets' 448 px (32×32 patches) pooled 4×4 hands the brain the same 64 tokens a frame as
224 px pooled 2×2. A brain that grew a 16×16 grid (`brain/growth/ops.py`, `sharpen`) gets
257 tokens a frame, four times the bytes. If the link is the limit, keep fewer frames.

**One function per encoder, size included.** A vision encoder's fingerprint is its
weights' with the size it reads frames at and its pool (`frozen.geometry_digest`), and a
host says how it reads them (`geometry` in its `serving` answer): a host reading 224 px
beside one reading 448, or pooling otherwise than asked, is refused, as a host with other
weights is. DINOv2's checkpoints have a 37×37 position table; the installed
`transformers` (5.27.1) interpolates it to any frame's grid on every forward, with no flag,
and `VisionEncoder` checks the tokens it gets back are the frame's grid. The host runs a
shard's frames through DINOv2 in passes sized to the image (64 frames at 224 px, 16 at
448: `FRAMES_PER_PASS`), so its working memory does not grow with the size; and it pools
in steps of 2, each rounded to fp16, so a 4×4 pool is exactly the 2×2 pool of the 2×2
pool's features (what lets a grown grid begin exactly where the coarse one was).

Measured on localhost (CPU, small stand-in encoders at the real geometry: 8 frames of
112 px resized to 224 px for 14-px patches, 2 s of 16 kHz audio; 2 rows × 3 windows a
step; 1.0 s of "training" per step):

| hosts | prefetch | trainer waited per step (median) | features' latency | bytes in per step |
|---|---|---|---|---|
| 1 | none | 0.388 s | 0.39 s | 418,560 |
| 1 | 4 ahead | **0.000 s** | 1.18 s | 418,560 |
| 3 | none | 0.239 s | 0.24 s | 418,560 |
| 3 | 4 ahead | **0.000 s** | 0.56 s | 418,560 |

(418,560 B = 6 windows × (66,560 + 3,200) at the stand-ins' width of 64: exactly the
accounting above. The three hosts delivered 11.3, 15.1 and 14.8 windows/s each.)

`tests/test_feature_servers.py` holds it, with hosts as second processes on 127.0.0.1:
every feature from three hosts is bit-identical to encoding the window here; a host
killed with shards in flight costs only throughput (its shards re-sharded, every
feature still exact) and a host that joins takes shards; prefetch removes the wait;
a host without the file hands its shard on; a host with other weights is refused and
the coordinator fills in; and shards in flight split 6:2 between hosts measuring 3:1.

**The interface** the brain's borrowed senses read (below, *Borrowed senses*):
`FeaturePool.encode(window_ids) -> {encoder: {name: tensor}}`, or
`FeaturePool.stream(loader, depth)` yielding `(batch, features, report)` where
`features["vision"]["patches"]` is `[B, L, frames, 64, 768]`,
`features["vision"]["cls"]` `[B, L, frames, 768]` and `features["hearing"]["frames"]`
`[B, L, 25, 1280]` (fp16), and `report` gives the wait, latency, bytes and which
host served what. `pool.describe()` is the placement: who serves what, at what
measured throughput, with what share — and why a host is not used.

## Borrowed senses: the Spark holds only what is trained

`cfg.senses = "pretrained"` (every preset from 16 GB up; `"grown"` is unchanged and
is what every older checkpoint and test was). The owner's rule: **nothing that is not
trained runs on the coordinator.** DINOv2 ViT-B/14 and Whisper large-v3-turbo's encoder
run on the feature hosts; the Spark trains the self and everything coupled to it every
moment, plus the trainable cortex above the frozen features.

| Sense | Frozen, on the hosts | Trainable, on the Spark |
|---|---|---|
| vision | DINOv2 patch tokens pooled 2×2 (64 a frame) + CLS, fp16 | projection, **slot attention** over the patch features (slots carried frame to frame), a **DINOSAUR** decoder that rebuilds the frozen features from the slots (no pixels), temporal integration of the frames' scenes with the CLS, the identity head |
| hearing | Whisper positions, 2 s → 25, fp16 | projector, a small transformer (rotary), a character **CTC** head (4 characters a position: 12.5 positions a second is too few for CTC), and a light acoustic objective: rebuild the frozen features of masked positions |
| reading | — | the shared lexicon, **initialised from the teacher's input embeddings** (hf: same ids; sub: row selection through the cut; mapped to the brain's width by the table's principal axes) and **trainable** — the being's own from the first step. No teacher table is kept. Bytes, or a teacher that cannot be read from the local cache: said, and random rows |

Both senses hand the core the same token sets as grown ones (`brain/regions/senses.py`),
so the workspace, memory, the self and the awareness battery's streams are unchanged.
Grown and borrowed senses share no tensor name.

**Attention moved to the thalamus.** A frozen encoder cannot be modulated, so the
top-down context (the memory a moment ago, the narrative, and the affect gain) sets a
gain and shift on each sense's tokens at the thalamic relay, before the workspace
(`Thalamus.attend`; slots for vision, frames for hearing). The affect gain head keeps
its outlet — trained by whether attending that way helped — and since the trainable
senses always run on the Spark, it keeps it even though the encoders are elsewhere
(unlike `--split`, where it loses it: `tests/test_region_parallel.py`).

**Where the features come from** (`brain/regions/sources.py`):

* `HostFeatures` — the `FeaturePool`: media windows by id from each host's own corpus
  copy, asked for `--feature-depth` batches ahead; raw input (a speech-corpus
  utterance, a camera, a microphone) sent as it is (`encode_raw` on the host). With **no
  host serving an encoder, training pauses** and says so once (`!! Training paused: no
  connected host serves vision …`), and resumes when one joins (`Training resumed …`).
  The coordinator's media loader decodes no pixels in this mode (`frames=False`).
* `LocalFeatures` — this machine runs the encoders. **Only** with the owner's
  `--encode-on-coordinator` (a single-machine setup; also as the pool's fallback when
  hosts are configured). It is the only place a frozen encoder is ever built on the
  coordinator, and every construction is counted (`frozen.constructed()`), which is how
  `tests/test_borrowed_senses.py` holds "never without the flag".
* In conversation (`live.py`) camera frames and sound go to a host's encoder; with none
  serving one, that moment is perceived without the sense (blank tokens) and the body
  schema says so — `My sight is unavailable: no machine serves its frozen encoder now` as
  an `unavailable` event (then `returned`), which the Mind writes to the autobiography.

**A live moment's time.** A moment is 0.2 s, and a sense served by another machine is inside
it, so the live path is held to the moment, not to the network (`HostFeatures.encode`,
`FeaturePool.live`):

* **Frames go as 8-bit pixels where that is exact.** A world's render and a camera's frame are
  8-bit pixels divided by 255; `eight_bit` sends them as they were (a quarter of float32's bytes,
  half of the fp16 they went as) to a host whose `serving` says it takes `uint8-frames`, and the
  host's `/ 255` gives back the very float32 values, so its features are the ones this machine's
  `LocalFeatures` would make. Anything not exactly 8-bit, and any older host, gets fp16 as before.
  Only frames the memo has not seen go at all (about one a tick).
* **A deadline** (`$HBP_LIVE_SENSE_DEADLINE_MS`, 100 ms by default; 0 turns it off). The request
  goes first in line to the host with the shortest measured round trip; if no answer has come by
  half the deadline it is also sent to the next host that serves the sense, and the first answer
  wins. Past the deadline the moment is perceived with what it had just before: the newest frame
  it remembers for a frame that came late, the sound of the moment before for sound. It is never a
  being frozen on a slow or busy host (a gaming PC with a game running, a weak Wi-Fi link), and it
  is not a sense lost either: the late answer still lands within 10 s, a frame's in the memo, so
  the next windows see it, and the lag is about the host's round trip. The late moments are
  counted by sense and said at most once a minute.
* **Round trips are measured** for every host (`FeaturePool.latency`: median and 95th
  percentile in ms, how many measured, how many answers came late, whether it takes 8-bit
  frames). The pool writes them beside the coordinator's status (`features.json`), `./hbp
  status` keeps them for each machine (`machines.json`'s `latency`), and the console shows them
  on each machine's card: well within a moment (95th percentile within half the deadline),
  with little to spare (within it), or past it.
* **The senses are placed by them.** `./hbp fit` (and the console's *Place every part as fit
  would*) moves the senses off a machine measured past the deadline to the quickest one
  that can run them and was measured within half of it, and says so; a machine never
  measured is placed by its cards as before. Moving the senses by hand onto a machine
  measured too slow is allowed, with a warning in the preview: it is the owner's choice.

Wired gigabit adds about 15-20 ms to a moment whose sense is on another machine; good Wi-Fi
80-150 ms with spikes, which the deadline bounds. Put the world PC and the PCs that serve live
senses on wires, and give Wi-Fi machines the night's and the helpers' work.

**Checkpoints.** The encoders' weights are never in `brain.pt`; `payload["senses"]`
holds each encoder's spec and its weights' fingerprint, and on resume the pool refuses
a host whose fingerprint differs. A grown checkpoint loaded with `senses=pretrained`
keeps the whole core — workspace, memory, the self, choosing, prediction, drives,
reading and writing, and their Adam moments, matched by name — and says plainly that
the senses are REPLACED and START UNTRAINED above the frozen encoders.

`--split` (trainable senses on other machines) is for grown senses; with borrowed ones
it is refused and `--feature-hosts` is the switch.

### The Spark preset, grown into what the senses gave back

Counted on the meta device (`brain.hardware.training_memory`), byte vocabulary:

| Region | Trainable | Frozen (on the hosts) | was (grown spark, width 2816) |
|---|---|---|---|
| workspace (prefrontal, **24 layers**) | 1.72B | — | 0.66B (7 layers) |
| speaking (Broca) | 0.64B | — | 0.78B |
| reading (language cortex) | 0.42B | — | 0.51B |
| narrative (**4 layers**) | 0.34B | — | 0.25B |
| vision (slots 85M, decoder 30M, temporal 139M, identity 7M, projections 4M) | 0.27B | DINOv2 ViT-B/14 0.087B | 1.10B |
| cerebellum (**2 residual blocks** 191M + predictors) | 0.26B | — | 0.09B |
| hearing (transformer 208M, summary 26M, heads 9M) | 0.24B | Whisper-turbo encoder 0.635B | 0.67B |
| hippocampus | 0.15B | — | 0.18B |
| self, thalamus (the two gains 39M), association, inquiry, choosing, drives, brainstem | 0.15B | — | 0.14B |
| **total** | **4.20B** | **0.72B** | 4.36B |

Width 2560 (from 2816) is what keeps the whole at ~4.2B with a 24-layer workspace; a
teacher's vocabulary adds V × 2560 to the shared lexicon (a 248k vocabulary 0.64B, a
`sub:` cut of it proportionally less).

Memory on the Spark at batch 10 × 16 windows: training state 30.5 GB (8-bit Adam, bf16
weights and gradients, the EMA copy), activations ≤ 41.6 GB (the per-window figure
measured on *grown* senses, scaled to the width — an upper bound, since borrowed vision
has no frame encoder), the full episodic bank 5.4 GB, features in flight 0.7 GB (fp16,
the current batch and four ahead): **≤ 78 GB of 128**, and no encoder. With
`--encode-on-coordinator` +1.4 GB of fp16 encoder weights (79.7 GB). With the fp32
AdamW fallback the state is 55.7 GB (103 GB — over the 80% line). A local bf16 9B
teacher would add ~20 GB; the owner's rule puts it on another machine too
(`remote:<device>:<model>`). `scripts/preflight.py` prints this for the configured run
and says where the encoders run; `scripts/vram_probe.py` measures it, with synthetic
host features and no encoder (or the encoders here with `--encode-on-coordinator`).

The 16/24/32 GB presets are borrowed too, the core scaled to fit: 0.64B / 0.98B / 1.43B
trainable (workspace 12 / 13 / 14 layers), ≤ 13 / 20 / 28 GB by the same estimate.

**Corpus.** DINOv2 reads 448 px at the presets: `scripts/transcode_life.py --resolution
448` keeps a 512-pixel short side (`--resolution 224`, 256p, for a brain set to 224 px). At
a fixed CRF H.264 spends roughly pixels^0.75, so the 175,000-hour life is ~94 TB at 512p
(~540 MB an hour, audio included), ~35 TB at 256p and ~14 TB at 128p — on every host that
serves vision, since each reads its own copy; and each host decodes four times the pixels
it did at 224.

### Gradient paths that changed (borrowed senses only)

* the affect gain head → the thalamic gains (was: each grown sense's top-down
  modulation); the hippocampal projection and narrative state likewise feed the gains;
* borrowed vision is trained by feature reconstruction (DINOSAUR), mask entropy, slot
  usage, identity invariance, and through its tokens by everything downstream — never by
  pixels;
* borrowed hearing's CTC head reads the trainable transformer; its masked-feature
  objective replaces masked-mel; prosody is still measured from the waveform's mel;
* the EMA target copies the trainable parts and reads the same frozen features;
* the cerebellum's new residual blocks sit before its world model (zero-initialised).

### Only on the real machines

* the real DINOv2-B and Whisper-turbo weights (the stand-ins share the code path and
  geometry) and their fingerprints across hosts;
* whether the hosts keep up with a step at the Spark's batch (138 MB of features a
  step) — the pool's `feature_wait` says;
* the activation figure for borrowed senses at width 2560 (`scripts/vram_probe.py`);
* DINOSAUR slots on a life's footage (object discovery from frozen features is
  established on images and video; on this corpus it is untested);
* CTC through 4× upsampled 12.5 Hz positions on real speech;
* initialising the lexicon from Qwen3.5's table (the cache layout of that model).

<!-- >>> speaker -->
## Voices: a borrowed speaker model for the people memory

Knowing a returning person **by voice alone** was the weak spot of the people memory:
the classic signature (`brain/memory/voice.py`, pitch and spectral statistics) hits
25% of returning people in the battery and takes 25% of strangers and 31% of
sound-alikes for someone it knows. The fix is borrowed like the senses: a frozen,
pretrained **speaker-verification model** on the feature hosts, never trained, never on
the Spark unless `--encode-on-coordinator` (`frozen.SpeakerEncoder`,
`brain/memory/voiceprint.py`).

| | |
|---|---|
| model | `microsoft/wavlm-base-plus-sv` — WavLM Base+ with an x-vector head fine-tuned for speaker verification on VoxCeleb1 (`WavLMForXVector`; loads through the installed `transformers`, no new dependency) |
| size | ~101M parameters (94.4M WavLM Base+ + ~6.7M head), ~0.4 GB fp32; 16 kHz raw audio in, one 512-d embedding (2 KB, fp32) out |
| published accuracy | **4.26% EER** on VoxCeleb1 test (SUPERB speaker verification, frozen WavLM Base+ with an x-vector head; WavLM paper Table 3, read from the microsoft/unilm `wavlm/README.md`). Same table: WavLM Base 4.69%, HuBERT Base 5.11%, wav2vec 2.0 Base 6.02%, WavLM Large 4.04% at 3× the size. *Published, not measured here.* The `-sv` checkpoint publishes no rate of its own that could be read here |
| licence | as published: the model card's licence section (read on Hugging Face, December 2026) points to microsoft/UniSpeech's LICENSE, which **was** read on GitHub — Creative Commons Attribution-ShareAlike 3.0 Unported. WavLM's code (microsoft/unilm) is MIT. `scripts/measure_voices.py --fetch` prints the card's licence line when it fetches |
| considered | UniSpeech-SAT Base+ `-sv` (same loader, a spec change away); wav2vec2 `-sv` checkpoints (worse published error); SpeechBrain ECAPA-TDNN (0.87% on Vox1-O published — far better, but a new dependency) |

**Served like the senses.** A conversation (`talk.py`, `live.py`, `start_features(...,
raw_only=True)`) asks the hosts for `speaker` beside vision and hearing
(`frozen.voice_specs(cfg)`, from `cfg.speaker_encoder`; `""` turns it off). It is a
*raw-only* encoder: utterances, never corpus windows — a media batch asks it for
nothing, training never asks for it, and a host started **without** `--media` serves
it (a laptop with no corpus copy can). When someone speaks — the owner's microphone,
or a world voice whose `Heard` carries `audio` (the world sends text only today) — the
life memory's `VoiceListener` sends the utterance (trimmed to its sound) to a serving
host and gets back the embedding, keyed `speaker:<fingerprint>` so a different model's
prints are never compared with these. Its fingerprint is taken from the fp32 weights
before any cast, so a GPU host's fp16 copy and a CPU host's agree. With no host serving
it, the voice is known by its signature, and the log says so **once**
(`[memory] Voices: no machine serves the speaker model now; ...`), and once more when
it is back. The signature is always kept beside the print.

**The people memory.** A person's **voice print** is their embeddings averaged over
meetings (each meeting's utterances averaged into one view, meetings weighted alike;
32 kept). An utterance is scored by cosine against every print, and the threshold is
**per person and per number of people known**: the tail of the impostor scores (every
confirmed recognition records its score against everyone else's print, overall and per
person; a newcomer who gives a new name does too) at the per-comparison rate that keeps
a stranger's chance of passing for *anyone* known at 2% — the bar rises as it knows
more people, and rises for a person others come close to. A person's own spread sets
how much a point of cosine is worth. Before calibration, a prior: the card's example
threshold 0.86 taken as the equal-error point of the published rate. **Not sure →
unknown** stays: below the bar, or another print nearly as close (`MARGIN`), and it is
someone it does not know yet. For anyone with a print, the print decides instead of the
signature.

**Enrolment** (`scripts/enrol_owner.py`) records the owner's print from their sample
through the same model — from the hosts, or here with `--encode-on-coordinator` — as
one sitting, and scores a dozen made-up voices (`brain/eval/voices.py`) against it: a
one-sided **floor** under the owner's threshold, so a model that cannot tell its person
from a synthetic buzz (a random stand-in, wrong weights) is "not sure" of everyone
rather than sure of everyone.

**Isolated.** The weights are fetched once by the owner on each machine that serves
them (`python scripts/fetch_models.py --role gpu-pc`, or `python scripts/measure_voices.py
--fetch` for this model alone); hosts load them from the local cache only, like every
other borrowed model (`brain/hub.py`, `tests/test_hub.py`). `local_files_only=True` alone is not enough with the installed `huggingface_hub`,
which asks the Hub for an "agent harnesses" registry while building request headers;
the speaker model is loaded with `HF_HUB_OFFLINE` set for the load, and a test with
sockets forbidden holds that (`tests/test_voiceprint.py`).

**Measured here** (`python -m brain.eval.memory`, synthetic voices, seed 3/4):

| by voice alone | hit | wrongly merged | strangers accepted | sound-alikes accepted |
|---|---|---|---|---|
| old signature, 16 people met with 2 utterances, named once more | 25% | 0% | 25% | 31% |
| speaker model, **tiny random stand-in** (plumbing only: a random model recognises no one, and the memory stays "not sure") | 0% | 0% | 0% | 0% |
| owner on day 0, old signature | 88% | — | 21% | — |
| owner on day 0, random stand-in (the floor at work) | 0% | — | 0% | — |

**Expected from the published error rate — simulated, not measured**: embeddings drawn
so that single utterances from two sittings have the published 4.26% EER around 0.86
(`voices.PublishedEmbeddings`; half the noise per sitting, so it does not average away
within a meeting), through the same memory:

| at the published 4.26% EER (simulated) | hit | wrongly merged | strangers accepted |
|---|---|---|---|
| 16 people, 2 utterances, named once more | 56% | 0% | 0% |
| a household of 4 | 75% | 0% | 0% |
| owner on day 0 (12 s enrolment) | 94% | — | 0% |
| 16 people, threshold frozen at the prior (control) | 13% | 0% | 0% |

The misses are "not sure", never a wrong name, and fall as prints gather meetings. It is
optimistic where real voices are not Gaussian (a cold, a whisper, another room).

**Only real voices can show**: the rates in a home — its rooms and microphones, colds,
whispers, children's voices changing — and above all **how close family members come
to one another**, for which nothing is published (the battery simulates no
sound-alikes for the model for that reason). `scripts/measure_voices.py voices/` reads
one folder of recordings per person (the owner's own, and family's with their
consent), keeps nothing, and reports hit / wrong / not sure / stranger accepted and the
pair EER for the old signature and the real model side by side, with the closest pair
of voices.
<!-- <<< speaker -->

## Faces: the borrowed vision encoder on a face crop

The people memory took a `face:` cue that nothing gave it; in the world it knew people
by name, look and voice. Now it knows a face it sees, **through the vision encoder the
life already borrows** (DINOv2, frozen, on the GPU PC): no new model, no new download
(`brain/memory/faces.py`).

* **Where the face is.** The world says, for each person it sees: `Seen.face`, the box of
  a face turned towards its eye in its view (API 3, additive; empty from behind, in a
  mirror, lying down, or with no view). The reference world projects the head exactly as
  its eyes draw it (`world.world.face_box`); the realistic world through its pinhole
  camera (`world.gd` `face_box`); a robot from its detector's face box, mapped into the
  view's crop and checked against the aligned depth (a face whose depth is half a metre
  nearer than the person is hidden: `world/robot/perception.py` `face_in_view`). The
  reference world draws everyone's face as Godot does: the household in their own looks
  (`world/household.json`), anyone else by their name, by Godot's own hash, mixed
  (`world/being.py` `Looks`; `tests/looks.json`), so a face is the same in both.
* **The crop and its features.** The life memory (`LifeMemory.observe`) crops the eye's
  own frame there — the view at its full resolution (448 px at the presets that borrow
  vision), or, on a robot whose camera is sharper than the view, the camera's own square
  (`Observation.full_view`, set by the bridge in its process, never sent) — grown 15% a
  side, square (a face under 8 pixels across is not made out), resizes the crop to the
  encoder's input size as the encoder itself resizes (`frozen.fit`), and asks the brain's
  feature source for its `vision` features — the same raw-input path a frame takes, so
  the hosts' DINOv2 sees it (this machine only with `--encode-on-coordinator`). The class
  token, unit length, keyed `face:<fingerprint>` (the encoder's: its weights, the size it
  reads at and its pool, as voice prints are keyed by theirs), joins the person's
  other cues; a person is looked at once every 2 s at most, and following someone by
  their body's id adds their new views as confirmed. With no host serving vision it says
  so once (`[memory] Faces: ...`) and knows people without their face.
* **Enrolment.** `scripts/enrol_owner.py --face PHOTO` (or `--face-camera N`;
  `./hbp enrol --face PHOTO`) puts the owner's face through the same encoder — the
  preset's, so it is in the space the life's eyes use — one view per picture.
* **What it is worth** is the people memory's to judge, by its calibrated threshold, as
  for every cue: faces that look alike to the encoder soon count for little.

**Measured here, at 224 pixels, before the eyes were made sharper** (`python
scripts/measure_faces.py --encoder pixels --encoder stand-in --view 224 --image-size 224`,
seed 0: the household, the owner's avatar and three visitors, through the being's eyes at
224 pixels, 1-2.5 m, turned up to 57 degrees, left, centre and right, two rooms' light;
each household member met once by name with two views, then every other view by face
alone). DINOv2 itself could not be run here (Hugging Face is not reachable from the build
machine):

| encoder | hit (faces drawn differently) | wrong | not sure | strangers accepted | pair EER |
|---|---|---|---|---|---|
| the crop's mean colours, 4x4 (the floor any encoder should beat) | 57% | 6% | 37% | 79% | 0.37 |
| tiny random stand-in (plumbing only) | 2% | 0% | 98% | 0% | 0.45 |

What that shows: at a 224-pixel view and 90-degree eye a face is small (about 25 pixels
across at 1 m, 10 at 2.5 m; at the presets' 448 now 49 and 20, and 12 at 4 m where 224
gave 6, too small to look at), and the room's light and what is behind the head weigh as
much as the face. Each person of the house has a look of their own now
(`world/household.json`; before, Marit and Ingrid's names gave them the same face and the
measure left them out), so all four count. The mean colours still take Ingrid, whose skin
is Marit's and whose hair is grey, for Marit at times (15 of her views), and accept most
visitors as someone they met: the floor, not a face encoder. A random encoder names
almost no one: the memory stays "not sure".

**The choice, and what decides it.** DINOv2 stays the face encoder: the owner's rule
prefers it (no new model), and nothing here shows it failing — it could not be measured.
The verdict is fixed in the script before any run: kept if, over the faces the world
draws differently, it names the right person at least 90% of the time, the wrong one at
most 2%, and accepts at most 2% of strangers; below that it "clearly fails", and only then
a dedicated face model from its makers' official repository, with a licence that allows
this use. Run it on the GPU PC, where DINOv2 is cached: `python scripts/measure_faces.py`
(DINOv2-B through a 448-pixel eye, the presets' now; `--encoder facebook/dinov2-large` for
`spark-max`'s; `--view 224 --image-size 224` for the eye it had before).

## Where the brain is heavy (measured)

At the `spark` preset (model_dim 2816, 4.11B parameters):

| Region | Parameters | Share | Training state | Forward compute* |
|---|---|---|---|---|
| Vision | 1.10B | 27% | 8.1 GB | **~72%** |
| Speaking (Broca) | 0.78B | 19% | 5.8 GB | ~14% |
| Hearing | 0.67B | 16% | 5.0 GB | ~1.4% |
| Workspace | 0.66B | 16% | 4.9 GB | ~3% |
| Reading | 0.51B | 12% | 3.8 GB | ~8% |
| Memory, prediction, self, association, curiosity, choosing, drives, thalamus, brainstem | 0.40B together | 10% | 3.0 GB | a few % |

\* FLOPs of one forward pass per window with the run's real token counts (8 frames of
112 px, 2 s of audio, 256 text tokens), counted by PyTorch's FLOP counter at widths 128
and 256 and extrapolated to 2816 (`placement.region_costs`, which `--split` runs every
time): vision 71.5%, the core 27.1%, hearing 1.4%. The first version of this document
said ~74% from one width; the two agree.

**Vision is where the Spark's time and memory go.** The core the owner wants to grow is
about a tenth of the parameters and a little over a quarter of the compute.

## Trainable senses on another machine: what was built

| Piece | Where | What it does |
|---|---|---|
| The token sets | `brain/regions/senses.py` | exactly what each sense hands the core, and its local objectives — one definition for one machine and for a host |
| `Brain.encode(seen=, heard=)` | `brain/brain.py` | the rest of the brain runs on a sense's tokens computed elsewhere; `top_down_context` is the context a sense perceives in |
| `RegionRunner` | `regionparallel/runner.py` | a sense trained where it runs: module, EMA copy, optimizer, schedule, local objectives, optional per-window recompute |
| wire format | `regionparallel/wire.py` | named tensors to bytes and back; blobs for whole states (sha256-checked, loaded `weights_only`) |
| handles | `regionparallel/handles.py` | `LocalRegion` (in-process harness) and `RemoteRegion` (a host), one interface; `RegionLost` |
| `RegionSet` | `regionparallel/regionset.py` | what `LifespanTrainer` drives: begin, contexts out, tokens in as leaves, gradients streamed back during the core's backward, global clip, pause / fall back |
| region port | `regionparallel/server.py` | TLS-PSK on 47476 (enrolled, unrevoked devices only; `region_hello` as that device) — the device layer's transport and framing, nothing new on the wire |
| region host | `regionparallel/host.py` | `python -m brain.regionparallel host --join CODE --media … [--speech …]`: connects out, measures itself, reads its own corpus copy, trains its sense |
| placement | `regionparallel/placement.py` | `plan_placement(body, cfg)` from measured capabilities only |
| checkpoints | `regionparallel/assemble.py` | one `brain.pt` in the single-machine layout, assembled by parameter name, and split back |
| entry points | `train.py --split`, `scripts/preflight.py --split` | `--place sense=device\|local`, `--fallback-local`, `--micro-batches`, `--region-port`, `--wait-hosts` |

## What crosses the network (measured)

Regions meet in the workspace through token sets, not by sharing layers, and frames
never cross: each host reads the windows a step names from its own copy of the corpus
(path relative to the corpus root, the file's size — a different file under the same
name is refused, not trained on — and the chunk). What crosses, per window and row:

* **vision → core**: the scene latent, the last frame's 12 slots (the workspace, slot
  dynamics) and the 12 slots averaged over the window (word-to-object grounding and the
  question inquiry asks — they need the window, not one frame), plus two readings without
  gradient (each slot's instability, the identity summary episodic memory keys on);
  the EMA copy's last-frame slots for the world model's target; the four local
  objectives' values.
* **core → vision**: the context (one vector), and the gradient for the three token sets.
* **hearing**: the latent and its 41 encoded frames each way (the workspace pools them
  with its own learned queries, so all 41 are needed), the EMA copy's frames, and the
  measured prosody target (4 numbers) instead of the 161×80 mel.

Counted byte for byte by the tests at a tiny width, then measured with real decoded
frames at the real frame geometry (8×112 px, 12 slots, 2 s of audio; width 256, fp32,
batch 2 × 3 windows): vision 159,744 B out / 206,160 B in per step, hearing 264,192 B
out / 426,092 B in — exactly the accounting. Since round six the world model takes in the first
window's target as well (its trace of the place, [training.md](training.md#round-six-the-world-model)),
so by the same accounting a step now brings in 230,736 B (vision) and 510,060 B (hearing). The same frames as float32 would have been
7.2 MB (video) and 0.8 MB (audio) per step. At the `spark` preset (bf16, 160 windows):

| | per window, out / in | per step, out / in | on 1 GbE |
|---|---|---|---|
| vision | 146 KB / 205 KB | 23 MB / 33 MB | ~0.3 s |
| hearing | 242 KB / 453 KB | 39 MB / 73 MB | ~0.6 s |

That is about 2.5× the first estimate here (68 KB per window), for the window-mean slots
and the EMA target the core also needs, and hearing is heavier on the wire than vision.
Against a step of roughly 24 s it is still small, and most of it overlaps compute:
tokens stream per micro-batch while the core runs the previous one, and gradients stream
during the core's backward (below).

## Placement — computed, not configured

`plan_placement(body, cfg)` reads only what each part of the body measured about itself
(`brain/selfhood/body.py`): its GPUs' memory, whether its owner lends the GPU, whether it
is usable now, and the matmul throughput a region host measures on its own device when it
starts (a new `throughput` field of a part). A name is never read; a test renames every
part and gets the same assignment by measurement. The rule:

* the core always stays here: workspace, memory, self, choosing, prediction, drives,
  thalamus, brainstem, association, curiosity, reading, speaking (`--place` refuses them);
* the heaviest sense first, to the strongest part that can hold it (strongest by
  measured throughput when every candidate has one, else by GPU memory), one sense per
  part, never a part without a lent GPU or not usable now — so CPU PCs and phones never
  train a sense;
* "holds it" is training state plus activations under 80% of its largest GPU. A host
  keeps every window's activations until the core's backward reaches it; if that does
  not fit but one window does, the sense is placed with **per-window recompute** (each
  window's forward runs again, from the same random state, when its gradient arrives:
  +1/3 of that sense's compute, one window's activations);
* where both this machine and the part measured their throughput, the sense moves only
  if the step gets faster.

With the owner's machines as the body would measure them (Spark 128 GB; a 32 GB and a
16 GB GPU PC; CPU PCs; phones) the plan is the one this document proposed:

```
core     → this machine: workspace, memory, self, choosing, prediction, drives, thalamus, …
vision   → <the 32 GB PC>: 1.10B parameters, 72% of forward compute, needs ~37.5 GiB
           (8.2 state + 29.3 activations at 160 windows/step); its GPU has 32 GiB —
           enough with one window's activations at a time (~11.9 GiB; …+1/3 of this
           sense's compute); measured 200.0 TFLOPS against this machine's 100.0:
           step ~48% of its time here
hearing  → <the 16 GB PC>: 0.67B parameters, 1% of forward compute, needs ~5.6 GiB …
```

(The TFLOPS there are illustrative inputs to the rule; the real ones are measured when
each host starts.) `python scripts/preflight.py --preset spark --split --wait-hosts 30`
prints the plan for the machines actually connected; `train.py --split` prints it before
training. The owner overrides with `--place vision=<device>` / `--place hearing=local`.

## How a step works

1. The coordinator's loader draws batches one ahead; a host is told the next batch's
   window ids at once and decodes them from its own disk while the current step trains.
2. Per window: the core computes the top-down context and sends it, **detached**, per
   micro-batch (2–4). The host runs the sense on micro-batch `m` and sends its tokens;
   the core encodes `m` while the host computes `m + 1`. With the window's last
   micro-batch the host computes its local objectives over the whole batch (pixels,
   decoder masks, slot usage, identity; masked mel) and sends their values. The core's
   per-window self-loop needs the whole batch, so the window ends there; while the core
   finishes it the host computes the EMA copy's target tokens.
3. Every token the core received is a leaf tied into the loss by an exact zero, so each
   gets a gradient and a hook ships it to its host **during** the core's backward; the
   host runs each window's backward (its tokens' gradients plus its local objectives) as
   soon as the window's gradients are in.
4. Each host sends its squared gradient norm; the core clips by the norm over all of
   them and its own — the single-machine global clip — and sends the coefficient with
   the step. Each side steps AdamW, the schedule and its EMA copy. Text steps tick the
   hosts' schedule and EMA copy (as one machine's optimizer does for a parameter without
   gradient); speech steps run on hearing's host from its own speech corpus copy.
5. At a save, every host writes its sense at that step to `<workdir>/region-<sense>.pt`
   and sends it; the coordinator assembles one `brain.pt` in the single-machine layout
   (model, EMA copy, optimizer state by parameter name). It loads on one machine with
   nothing converted, and a split run loads it and hands each host its part.

## The equivalence, and where it is not exact

`tests/test_region_parallel.py` runs one media step three ways — on one machine, on one
machine with the split senses' context detached, and with the senses split off
in-process behind the wire format — with every random mask, slot noise and dropout in
play, for vision, hearing and both:

* the loss and every reported objective: **identical** (bit for bit);
* every parameter not upstream of the split sense's context (found by walking the
  one-machine step's autograd graph): the one-machine gradient;
* every parameter upstream of it: the gradient of the one-machine step with that
  context detached; the context's producers (`hippocampus.memory_to_latent`) differ from
  the one-machine step, so the path is real and is what was cut;
* per-window recompute and 2–3 micro-batches change nothing (micro-batches with random
  draws off, since they are drawn per micro-batch);
* the clip, AdamW, schedule and EMA pull move every weight as one optimizer would;
* over the network (`tests/test_region_hosts.py`, hosts in a second process on
  127.0.0.1): the same losses, gradient norms and Adam moments as that reference, two
  steps running, both senses on two hosts and a speech step on hearing's.

Not exact, and why:

1. **The top-down context's gradient.** The trade-off chosen in the design: a split-off
   sense still learns to use the context, but nothing upstream of the context learns
   from how it helped that sense — the hippocampal projection, the narrative state, the
   previous windows' workspace, *and through them the earlier windows' senses
   themselves*. In the test's tiny brain that is 126–137 of ~296 parameters whose
   gradient differs (by the share of their gradient that came that way).
2. **The affect gain head learns nothing from media steps when both senses are split.**
   Its only outlet is that context. A test holds this, so it cannot change unnoticed;
   with one sense split it still learns through the other.
3. **Floating-point summation order.** A host accumulates its sense's gradient window
   by window, the single step in one backward; gradients agree to ~1e-7 relative in
   fp32, and the clip norm is summed per side (each tensor's norm in fp32).
4. **Random draws** are the host's own, not the coordinator's stream, and micro-batches
   draw per micro-batch: the same distribution, not the same numbers.
5. **bf16 autocast on the GPUs** was not run here (no GPU); a GPU without bf16 refuses
   `--split` rather than need a loss scale shared across machines.

## If a region host disappears

Training **pauses**: the step is abandoned everywhere (the self-system's running
statistics, calibration record and competence are restored to before it), the pause is
said once, and the trainer waits for that device. A host whose process outlived the
connection says in its hello that it still holds the sense at the core's step, and
training carries on with nothing re-sent; a host that lost it is sent the sense's last
saved state (aligned to the core's step, which is said, with how many steps of the
sense's learning were lost). `--fallback-local` instead moves the sense back here from
that state — module, EMA copy, and its Adam moments merged into a rebuilt optimizer —
and media steps shrink to the rows this machine can hold with it (from the plan's
estimate; half the batch without one). There is no path on which a step runs without a
sense it was given; tests kill a host process mid-run for both.

## Measured on localhost

CPU only, one thread per process, the coordinator and two hosts sharing four cores;
width 256 with the real frame geometry; batch 2 × 3 windows:

| | step | core waited | host idle | host busy |
|---|---|---|---|---|
| one machine | 3.6–4.4 s | — | — | — |
| vision on a host, 1 micro-batch | 3.8 s | 3.3 s on vision | 0.14 s | 3.6 s |
| vision on a host, 2 micro-batches | 4.0 s | 3.5 s on vision | 0.14 s | 3.8 s |
| vision and hearing on two hosts, 2 micro-batches | 3.7 s | 3.3 s on vision, 0.002 s on hearing | vision 0.11 s, hearing 3.4 s | vision 3.5 s, hearing 0.3 s |

So the step is the slower side, as designed: the vision host is never idle, the core
waits for it, and hearing's host waits for both. On this machine vision is ~80% of the
step, the hosts' compute and decoders contend for four cores, and the one-machine
timing varies ±10% between runs, so this shows *who waits for whom*, not the speed-up:
that depends on the real GPUs (the plan estimates it from their measured throughput).
At batch 2, two micro-batches are single rows and run less efficiently on a CPU; their
gain is on a GPU at batch 10. `train.py --split` logs `split_<sense>_core_wait`,
`split_<sense>_host_wait` and the bytes each way every step.

## The core across machines

Everything above moves the senses off the Spark. The core — workspace, memory, self,
choosing, drives — stayed on one machine, so the main brain could never be larger than
it. `brain/regionparallel/pipeline.py` pipelines its growing part, the global workspace's
stack of layers, over 2+ processes with `torch.distributed` (NCCL between GPUs, gloo on
CPUs).

**How a step works.** The stack is cut into contiguous stages: the Spark keeps the first
(and all the rest of the brain), each core shard one more. Wherever the workspace runs —
every window of a media step, and the slow target's copy — the Spark splits the rows into
micro-batches (2 by default), runs its layers on the first and sends the result on while
it runs the second; the last stage sends the workspace's output back, and the Spark
carries on. Gradients of that output go back the same way, stage by stage. At the step
each shard sends its squared gradient norm, the Spark clips by the norm over all of them
(the one-machine global clip) and sends the coefficient, the schedule's learning rates and
the slow copy's momentum; each side steps AdamW and its part of the slow copy.

**Growth where the layers are.** A night grows the split workspace without gathering it
(`brain/growth/ops.py` across machines): a layer is appended on the last stage as a copy of
the last layer, its outputs at zero; new feed-forward units are drawn on every stage from
the same seeded generator in the same order (`ops.Widening`, the one implementation, used on
the Spark and on a shard: a shard first draws, and drops, what the layers before its own
drew), so the weights are the one machine's. What grew is tried as one machine tries it —
the moments steps move only it, on every stage (`CorePipeline.trial_step`, one clip over
everything trained), a lesion silences it everywhere, settling folds the units in with their
Adam moments, undoing takes it out — and then **the stages are cut again** (`recut`): whole
layers, with their slow copy and moments, move one at a time between neighbouring stages
(through the Spark when both are shards) until each machine holds its share of its room;
nothing about what the brain computes changes. `train.py` still has `CorePipeline.grow`,
which gathers the stack back to the Spark, grows it there and cuts it again — for a
workspace the Spark can hold whole. The cut follows each machine's room as the budget
measures it (`brain/growth/budget.py`, `CoreBudget`), or `--core-bounds 0,8,24` for
`train.py`.

**The life's nights on it** (`brain/regionparallel/lifecore.py`). By day the living brain
runs whole on the Spark, inference only, its weights in bf16: a tick never waits on the
network. At night its training is spread over the Spark and its shards, every phase
through the pipeline ([night.md](night.md#across-machines)). Each night decides at its
start and never starts one it cannot finish: the core door opens, the shards that come
are admitted (they wait at it all day), and the budget is measured from them — across them
if the brain fits; on the Spark alone if no shard came and it fits there; if even the shards
that came cannot hold it, the workspace layers the Spark can train beside the rest of the brain,
the others frozen and their turn on the next nights (`brain/growth/partial.py`: the owner's
"keep it whole, train less", [night.md](night.md#a-brain-larger-than-its-machines-it-trains-less));
otherwise the night waits, and each training phase and the research record's `core` row say
why. (Training part of the workspace across the shards, rather than on the Spark alone, is not
built: the shards that came are let go.) Across
machines the night's brain is built with only the Spark's stage (`cut_workspace`), each
shard builds its own (`attach`), and the checkpoint, mapped rather than read, gives each
stage its part by name (`load_stages`): nothing of a shard's stage is ever on the Spark,
which is what lets the workspace be larger than the Spark could train. Undo points are
taken on every stage, each on its own machine (`hold`/`restore`: in memory, or on disk where
the GPU's memory is the machine's). After the night the brain is saved whole, the shards'
parts coming through files on disk (`spool`), and the living brain takes its shape and
weights from that checkpoint. A shard that stops answering raises `ShardLost`, which
abandons the night: nothing of it is saved, and the report says why.

**Saved whole.** A checkpoint is the one-machine checkpoint: the shards' layers, their slow
copies and their Adam moments gathered by parameter name, the optimizer's groups saved by
name. It loads on one machine with nothing converted; a split run loads it and hands each
shard its part.

**The link, and who may join.** `torch.distributed` has neither authentication nor
encryption and cannot sit behind the device layer's TLS-PSK (NCCL and gloo open their own
sockets). So (`corelink.py`):

* a core shard is an enrolled device (`./hbp add NAME --roles core`) the owner names
  (`--core-shard NAME`); it is admitted at the Spark's core port (47478) over TLS-PSK as
  that device — unknown, revoked or unnamed devices fail the handshake — and is given its
  rank, the rendezvous address and a one-time session token inside that channel;
* the rendezvous (47479) and every tensor bind only to the core link the owner declared
  (`--core-link 192.168.100.0/24`): an IP literal of this machine, private or link-local,
  inside that network — never a wildcard, a hostname or a public address — and
  `GLOO_SOCKET_IFNAME`/`NCCL_SOCKET_IFNAME` pin both backends to its interface;
* every process proves the token (an HMAC of its rank) before a weight moves.

What that does not give is secrecy on the link itself: anyone on the core's cable could
read or alter activations. It must be a link nobody else is on — the direct cable between
two Sparks (their 200 Gb/s ports), or a GPU PC on its own subnet — which is also why a home
LAN is refused unless declared as the core link.

**In containers** ([setup.md](setup.md#adding-a-core-shard)). On a shard, `./hbp add --join
CODE --roles core` sets up the `core-shard` service (`deploy/compose.core-shard.yaml`): the
GPU reserved, and one network — a macvlan on the cable's interface, on the cable's subnet,
at its own address there; no other network and no published port. It waits at the Spark's
door, serves each night, and waits again. On the Spark the life joins the same kind of
network on its side of the cable (`deploy/compose.core-life.yaml`) and nothing else about
its networks changes. Because each container has its own address on the cable, the core
link's subnet needs room for them beside the two machines: a /29 or larger, not a /30.
`./hbp check` on either side prints `core link: reachable / authenticated / speed N Gb/s`
(the Spark opens its door for a moment, each shard that knocks is admitted and sent 64 MB
over a plain TCP stream on the link — the kind of socket the tensors use, so a single
stream's speed, a floor on what NCCL with several gets), and warns when the link is too
slow to pay (below).

```bash
# by hand, outside the containers — on the shard (enrolled with ./hbp add core2 --roles core):
python -m brain.regionparallel shard --join - --spark 192.168.100.11 --link 192.168.100.12 \
    --core-link 192.168.100.0/24 --forever < code.txt
# on the Spark, the life's nights (live_in_world.py / run_life.py / night.py take the same):
python night.py --core-shard core2 --core-link 192.168.100.0/24 --core-address 192.168.100.11 ...
# or an owner's training run:
python train.py corpora/ --preset spark --core-shard core2 --core-link 192.168.100.0/24 \
    --core-address 192.168.100.11
```

**When it pays.** It is for a workspace larger than one machine, not for speed: windows
follow one another (each carries memory to the next), so within a window the stages take
turns and micro-batches overlap only part of it. Across one stage boundary a step moves
each window's workspace activations there and back, their gradients back, and the slow
copy's activations — at the `spark` preset (width 2560, 76 workspace tokens, 10 × 16
windows, bf16) about **187 MB each way a step**:

| link | each way, a step | of a ~24 s step (both ways) |
|---|---|---|
| 1 GbE | 1.5 s | ~12% |
| 10 GbE | 0.15 s | ~1% |
| 200 Gb/s (two Sparks' direct ports) | 7 ms | — |

Replicating the core instead (data-parallel, the other way to use two machines) would move
every gradient every step — 7.9 GB, 63 s on 1 GbE ([distributed.md](distributed.md)) —
which is why the core is pipelined, not replicated. Over 1 GbE the pipeline would cost an
eighth of every step, and the home network is shared, not the core's own link: use 10 GbE
or better on a dedicated link; the direct cable between two Sparks is the case it is built
for. `./hbp check` computes the same from the speed it measures and warns when a stage
boundary would take more than a tenth of a step (`lifecore.link_verdict`): it does at
1 GbE (~3.0 s a step both ways, 12%), not at 10 GbE (~0.3 s, 1%).

**Held equal to one machine** (`tests/test_core_pipeline.py`): two gloo processes on this
CPU, the shard admitted over TLS-PSK on loopback (loopback is allowed only in tests), a
media step of a tiny brain with workspace layers 1–2 on the shard, both processes in float64
with plain AdamW (in float32 the comparison was the CPU's: with AVX2 kernels the weights
after the growth step came out 1.8% of a step apart, past the 1% it allowed): the loss
equal, every gradient on both sides within 10⁻¹² of the largest gradient, the weights after
the step (slow copy and Adam included) within 10⁻⁷ of one learning-rate step and the slow
copy within 10⁻¹⁰; the same after growing one layer deeper and 64 units wider and cutting
the four layers again (0–1 here, 2–3 there); the whole checkpoint loaded on one process
with identical weights and moments, and training on. A fault made on purpose on the shard
for one step (its gradients dropped before its step, a micro-batch dropped, its slow copy
left where it was) is caught by 10⁷ times its margin or more.

**A whole night held equal to one machine** (`tests/test_core_night.py`): a shard service
and the Spark, two gloo processes; the same night lived twice from one checkpoint — relive,
consolidate, connect, and tune with the owner's growth plan (one layer deeper on the last
stage, 64 units wider on both) trained as moments and settled, then the stages cut again
so a layer moves from the shard to the Spark. Both nights train in float64 throughout, with
plain AdamW: micro-batches change the order of sums and nothing else differs, but in float32
which last bits a sum gets is the CPU's, and a night of Adam carries them on (the nights
ended 4.8×10⁻⁷ of the largest weight apart here, 1.3×10⁻⁵ on one of GitHub's runners, which
also trains with bitsandbytes' 8-bit moments). Every phase measures the same losses; the
saved checkpoint's weights, slow copy and optimizer moments are within 10⁻¹⁰ of the largest
(1.4×10⁻¹⁴ at worst, measured under every CPU capability torch and MKL can be held to and
1 to 4 threads); the living brain takes it, grows its shape and lives the same next moment
(10⁻⁹); the same night lived again with one fault made on purpose on the shard (no
gradient for one step, a micro-batch dropped, its slow copy left still, a widening's new
units not copies of their parents, a layer re-cut without its moments) is caught every
time, the weakest of them about 15,000 times past its margin; an undo point
holds on the shard (a step taken and undone leaves every layer exactly as it was), and a
practice night — answering through the pipeline, then learning — that forgot is undone on
both machines exactly; a shard
killed in the middle of the next night abandons it (nothing saved, the report naming the
shard), and the night after trains on the Spark alone (the brain fits there) or waits and
says so (the owner's limit says not one workspace layer fits); where the owner's limit leaves
the Spark room for some of the layers, the night trains those instead of waiting
(`tests/test_night_partial.py`: three of four, the fourth and its Adam moments untouched). Writing it found one real fault: the
Spark's own workspace layers run inside the pipeline's autograd node, so a pass that asks
only for some gradients (`torch.autograd.grad`, the moments steps) got none for them, and
the Spark's share of a growth was never trained; `moments_step` now reads them where the
node leaves them.

Not run: NCCL, two real GPUs or Sparks, the core link inside containers (macvlan), bf16
autocast across the link, the 8-bit optimizer's state moved between machines (the moments
are adopted by `brain.optim.adopt_moments`, tested on its own), real link speeds, the
throughput and the overlap the micro-batches buy, real memory against the budget's
estimates, and how a brain larger than one Spark learns.

## The whole brain across cards and machines

The workspace's stages left the rest of the brain — the donor's language layers (reading's and
speech's), every region, the senses' trainable encoders, memory and the living copy — whole on the
first card, and that card capped the brain (`spark-max`'s rest is 7.3B: no 32 GB card holds it).
Now every part of the brain is placed, by **one device map**
([brain/growth/stages.py](../brain/growth/stages.py)).

**The map.** The brain as units: every layer of every large stack (each `CorticalEncoder` or
`HybridStack` inside a region: the workspace, the self cortex, reading, speech, the senses'
encoders) and every region **whole** (a region is never split; regions that share a parameter —
reading's lexicon is speech's — are one part). The cut is `balanced_bounds`' rules, generalised:

* the cards in cut order, the life's machine's own first and contiguous, then each other machine's;
* the regions on the life's card first (glue runs there, and a region off it costs two crossings a
  call), the largest moved off first, each to the first card with room for the whole of it — of the
  life's machine for a region the life reaches directly or that holds a stack (below), any machine's
  for the others;
* the stacks' layers in one contiguous run, the stacks that grow (workspace, self cortex) first and
  on the life's machine, then reading's, speech's and the senses', each card's share by its speed
  within its memory (the least time for the slowest card that still holds every layer);
* by day the living copy the same way at its own bytes, card by card (fewer cards, fewer crossings).

What still bounds the brain is the sum of the cards, and each region against the largest card (of
the life's machine, for those that stay there). `./hbp fit` says both.

**Within one machine: model parallel in one process**
([brain/regionparallel/devicemap.py](../brain/regionparallel/devicemap.py)). Each module gets its
card's label and its parameters and buffers go there (the same tensors: an optimizer keeps them);
every module off the life's card, and every module called from a card other than its own, gets a
*placed class* — a subclass of its own whose methods move what they are given to its card, run, and
move what they return to the caller's card. A stack whose layers span cards passes each layer's
output on where it is (one crossing at each card boundary), and its caches stay with their layers.
`model.to(...)` changes the dtype and keeps every module on its card, and a copy (the slow copy) is
placed as its original, so a trainer made of a placed brain never holds it whole on one card; the
optimizer's moments are created and kept where each parameter is, the global clip is one norm over
every card, and the slow copy's parts live where the weights they copy are. After every growth the
placement follows (`ops._offload_follows` → `refresh`): a grown layer is on the card of the layer
before it until the map is made again (`ops.recut` → `Placement.replan`), which moves whole layers
and regions with their slow copy and moments. A checkpoint is the one-card checkpoint, by name; a
placed trainer loads it mapped (`map_location="cpu"`, `mmap`), so no card ever holds all of it.
The night on a machine's cards places the brain before its trainer exists
(`cards.map_night`, `--brain-cards auto`); `--brain-cards stages` keeps the older processes that cut
the workspace alone.

**Across machines: parts on core shards**
([brain/regionparallel/remote.py](../brain/regionparallel/remote.py)). A layer the map puts on a core
shard goes there through the same door, the same token proof and the same refusal of a link that is
not the core's own: on the Spark the module stays, hollow (its tensors' shapes on the meta device, out
of the optimizer), and its calls go over the link — what it is given is sent as tensors and plain
values (never code), the shard runs the method and sends back what it returns; with a gradient
wanted, an autograd node sends back the gradient of what came back, and the shard returns the
gradient of what it was given and keeps its own parameters'. The shard's loop is `pipeline.serve`'s:
its squared norm joins the global clip, its step comes with the coefficient, the rates and the slow
copy's momentum, undo points, gathering and loading by name cover it as the workspace stage. A
weight the Spark holds for a call (`torch.func.functional_call` with it detached) is held on the
shard too. By day, the same calls without a gradient, one moment at a time, each boundary's
latency counted against the 0.2 s tick and the live senses' 100 ms deadline (`stages.day_across`:
refused over Wi-Fi or the internet). A night decides it at its start
(`lifecore.open_night`): the workspace's stages as before when they hold the brain; otherwise the
whole brain's map when it fits the Spark and the shards that came (`decision: map`).

Some regions stay on the life's machine (`stages.HOME_ONLY`), because the life reaches their weights
or buffers directly rather than through a call, which a card of the life's process holds and a
shard's does not: the cerebellum (its correction shrinks after each step, its predictor learns by
day), the striatum (its critic learns by day), the self-system's parts and the default mode (their
running statistics, which an abandoned step puts back), the connectome (it forms pathways at night);
and a region that holds a stack (the glue between its layers: reading's and speech's lexicon,
the workspace's and the self cortex's own parts). Every other region may go to a shard when the
life's machine is full (the test puts the hippocampus there). A region or a stack with a part on a
shard does not grow there (`ops.deepen`/`widen` and `regions.grow` refuse and say so, and the map
keeps the growing stacks on the life's machine for any shape it grows to); the workspace's own
pipeline still grows where its layers are.

**Held equal to one card.** `tests/test_devicemap.py` (no GPU: every card is this CPU, each move
counted and every tensor followed to its card by a torch function mode, which fails any operation
given tensors of two cards, as a GPU would): a tiny donor brain with a body on five stand-in cards
lives a stretch in two worlds and steps, in float64 — the same loss, the same weights, slow copy and
moments, exactly, and not one operation mixing cards; growth (a workspace layer, 64 units, a self
cortex layer) lands on a card and the re-cut moves three layers with their slow copy and moments,
the next step the same; a checkpoint saved across the cards loads on one, and one card's loads
across them; by day the living brain across four cards says the same words; the night on a
machine's cards places the whole brain before its trainer exists. `tests/test_remote_parts.py`
(two gloo processes on loopback, the shard admitted over TLS-PSK): the workspace's later layers on
the shard as before and beside them a region (the hippocampus), three of speech's donor layers, one
of reading's with its slow copy's and one of the self cortex's, two regions and a speech layer on a
second stand-in card here: one step within 3×10⁻¹⁸ of the largest gradient and 3×10⁻¹⁷ of the
weights, saved as one brain and loaded on one process exactly, loaded back by name; by day the same
moment and words; in the morning the living copy's share comes home whole, from the shard or (the
shard lost) from the checkpoint and the buffers kept when it went.

**The living copy is split the same way.** On one machine the living brain is placed by the night's
map at the night's start (each card its share) and stays placed by day. Across machines its parts the
map puts on a shard go there for the night, as parts of a living brain (no gradient, no optimizer),
and come home in the morning (`RemoteParts.bring_home`; `restore_home` when the shard was lost), so
"the living copy and the rest" no longer has to fit the first card.

Each call to a part on a shard is a round trip: a run of a stack's layers on one shard is one round
trip a layer (sending the run as one call, as the workspace's pipeline does, is not built), which
`./hbp fit` counts in a moment's and a night window's crossings.

Not proven here: real GPUs (the moves are `.to(device)`; the placed classes and the checker say
the glue never mixes cards in the paths the tests run, not in every path), NCCL, real link
latencies, the speed of a moment or a night across cards (`./hbp fit` estimates them), a shard
serving a living brain all day (the shards serve nights; the day across machines is counted and
held equal in the test, not run by the life), and 8-bit weights by day (counted, not built).

## Only on the real machines

* the step-time gain: the measured matmul TFLOPS is a proxy, and the Spark is
  bandwidth-bound; the logged waits will say which side is the bottleneck;
* the activation estimate behind "fits" (161 MB/window at width 1152, scaled) — the
  authority is a real step on the 32 GB card, with and without per-window recompute;
* bf16 autocast on both sides and the 8-bit optimizer state assembled across machines
  (assembly is by parameter name and was tested with fp32 AdamW);
* throughput over the real LAN or Wi-Fi, and that streaming gradients during the
  core's backward overlaps on CUDA as it does on CPU;
* decoding on the hosts keeping up (each host decodes the whole window to stay aligned
  with the coordinator's loader, so hearing's host decodes video too).

* for the feature servers: the real DINOv2/Whisper weights (not downloadable here; the
  stand-ins share their code path and shapes), fp16 on the hosts' GPUs, decode rates on
  the hosts, and whether ~138 MB a step fits the coordinator's link at the real step time.

Nothing here lets the being place, move or start regions; placement is the owner's
training run, and nothing under `brain/agency` imports `brain.regionparallel` (tested).
