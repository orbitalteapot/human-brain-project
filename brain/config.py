"""Every setting a brain is made and trained with, in one place.

``Config`` holds the architecture (what it takes in, the size of each region), the
developmental clock and the training knobs. ``PRESETS`` resize it to fill a given machine
(``--preset``), ``apply_overrides`` takes ``--set field=value`` from the command line, and the
sidecar functions keep the exact configuration beside a checkpoint so that a resumed run
rebuilds the same brain (``config_from_stored``: a field the stored config lacks takes its default).
The module imports nothing from the rest of ``brain``, so anything can import it.
"""

from __future__ import annotations

import dataclasses
import json
import typing
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import torch

# Weight/gradient storage precision. bf16 has the same exponent range as fp32, so it
# is stable for from-scratch training while costing 6 bytes/param of state instead of
# 10 (with an 8-bit optimizer). Genuine 8-bit *weights* are not offered: post-training
# quantization is a different problem from training, and int8 training diverges.
PARAM_DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}


SENSES = ("grown", "pretrained")
#: What a brain can be built to take in. Text is always there; the senses are optional
#: (``brain/modalities.py``).
MODALITIES = ("text", "hearing", "vision")
# >>> embodiment (brain/embodiment/): a body in a world, never part of the default.
#: ``scene`` is what a body in a world perceives of it as things (``world/api.py``'s
#: ``Seen``/``Heard``/``Sound``/``Body``) — the default for world life. A brain made
#: with it also has a body: a motor cortex that acts. Never in ``MODALITIES``, so the
#: default brain, and every checkpoint, is made exactly as before.
#: ``depth`` (API 3, ``world/sensors.py``): a depth image aligned with its view, as a
#: robot's depth camera or stereo pair gives it — a small depth encoder whose tokens join
#: the scene, and things' distances read from the depth instead of the world's. Needs
#: ``scene``.
EMBODIED = ("scene", "depth")
KNOWN_MODALITIES = MODALITIES + EMBODIED
# <<< embodiment

# The kinds of perturbation ``brain/eval/perturbation.py`` defines (its ``KINDS``), named
# here to keep this module free of brain.eval; a test asserts the two are equal.
PERTURBATION_KINDS = ("noise", "foreign", "amplify")
# The kinds no brain is ever trained on (its ``NEVER_TRAINED``): the battery holds them out
# to ask whether a trained sense generalises to a disturbance the workspace can see
# (``studies/introspection-settings/plan.toml``). ``introspection_kinds`` refuses them.
NEVER_TRAINED_KINDS = ("flip", "offset")

#: The workspace's token sequence, stream by stream, in the order the streams enter it
#: (``PrefrontalCortex``). With an inherited language the stack is causal (Gated DeltaNet
#: cannot read the future, and its attention layers were trained causal), so a token
#: reads only those before it and the order is what each stream can see:
#:
#: * ``percepts-first`` — what it perceives, then what it reads and hears said, then what
#:   it recalls, then itself, then the readout. The object slots, sounds, the scene's
#:   things, the relay and the brainstem come first: perception is not conditioned on
#:   the words. The words come next, so each can attend to the objects and things it
#:   names. Memory then reads both. The self comes after all of them — how it is,
#:   read against what it perceives, is told and recalls — and the CLS last, reading
#:   everything. Measured on the tiny brain (docs/brain-map.md): the self's tokens now
#:   depend on the scene, the relay and the brainstem, which they could not before.
#: * ``legacy`` — the order before (slots, audio, words, memory, self, scene, relay,
#:   brainstem, CLS): in a causal workspace the self saw none of the scene, relay or
#:   brainstem, and the words none of the scene's things.
#:
#: ``auto`` (``Config.workspace_order``'s default) is ``percepts-first`` for a causal
#: workspace and ``legacy`` for a grown one. A grown workspace is bidirectional, so every
#: token sees every other in any order; there the order moves only rotary distances, and
#: it stays as it was. ``scene`` is a body's stream (``brain/embodiment/scene.py``): absent
#: without one.
WORKSPACE_ORDERS = {
    "percepts-first": ("slots", "audio", "scene", "sensor", "brainstem",
                       "text", "memory", "self", "cls"),
    "legacy": ("slots", "audio", "text", "memory", "self", "scene",
               "sensor", "brainstem", "cls"),
}


@dataclass
class Config:
    """Everything a brain is made and trained with: what it takes in, the size of each region, the
    curriculum's clock and the training knobs. Every field can be set from the command line with
    ``--set field=value`` (``apply_overrides``); ``__post_init__`` normalizes and checks the values."""

    # What the brain is made to take in: text always, hearing and vision by choice. A
    # modality left out is not built at all — no region, no parameter, no loader for it
    # (``brain/modalities.py``). The default is all three.
    modalities: Tuple[str, ...] = MODALITIES

    # Where seeing and hearing come from.
    #
    #   grown        the senses are grown from the life like everything else: vision
    #                from RGB pixels, hearing from the waveform, every weight trained.
    #   pretrained   the senses are borrowed instruments: frozen DINOv2 (vision) and
    #                Whisper's encoder (hearing) run on the feature hosts — never on
    #                the coordinator — and only what sits above them is trained here:
    #                slot attention over the patch features, temporal integration and
    #                identity; a projector, a small transformer and the character CTC
    #                head over Whisper's positions. The core grows into what that frees.
    #
    # The self, and everything coupled to it every moment, is grown from the life in
    # both. See docs/region-parallel.md, "Borrowed senses".
    senses: str = "grown"
    # The frozen encoders (``senses="pretrained"``): a model name, ``stand-in[:width
    # [:seed]]`` for a small randomly initialised one (tests, dry runs), or a JSON spec.
    vision_encoder: str = "facebook/dinov2-base"
    hearing_encoder: str = "openai/whisper-large-v3-turbo"
    # >>> speaker: who is speaking, for the people memory (brain/memory/voiceprint.py) —
    # a frozen speaker-verification model on the feature hosts, never trained, asked for
    # by a conversation when someone speaks; "" for the classic voice signature alone.
    # A model name, ``stand-in[:width[:seed]]``, or a JSON spec, like the encoders above.
    speaker_encoder: str = "microsoft/wavlm-base-plus-sv"
    # <<< speaker
    # The scene grid the brain sees: DINOv2's patch grid average-pooled to ``vision_grid``
    # patches a side (8: 64 tokens a frame). The pool follows the image size — at 224 px
    # DINOv2's 16x16 patches are pooled 2x2, at 448 px its 32x32 pooled 4x4 — so sharper
    # sight is the same brain (``brain/regions/frozen.py``: ``vision_pool_for``). 16 is the
    # finer grid a brain may grow into (``brain/growth/ops.py``: ``sharpen``, at 448 px
    # pooled 2x2), never a preset's default. ``vision_pool`` > 0 fixes the pool instead,
    # whatever the image size (2, at 224 px, is the default grid's), and the grid cannot grow.
    vision_grid: int = 8
    vision_pool: int = 0
    # A brain whose eyes' encoder was upgraded (``./hbp grow --senses``, brain/growth/senses.py):
    # the widths "NEW>OLD" of the frozen bridge that carries the new encoder's features to the
    # space its visual pathway was trained in; "" when it sees through the encoder it was made with.
    vision_bridge: str = ""
    # A brain whose scene grid grew (``sharpen``): the grid it grew from, whose tokens its
    # finer ones begin as (a learned gate opens them to the finer detail); 0 when it was
    # made at ``vision_grid``.
    vision_grid_from: int = 0
    # Whisper's 50 positions a second, pooled 4x: 12.5 a second, 25 per window.
    hearing_pool: int = 4
    # Depth of the trainable transformer over Whisper's positions.
    borrowed_hearing_layers: int = 4
    # Character distributions per hearing position for CTC: 12.5 positions a second is
    # fewer than the ~15 characters a second of speech, which CTC cannot align, so each
    # position spells ``ctc_upsample`` characters (50 a second at 4).
    ctc_upsample: int = 4
    # Borrowed vision is trained by rebuilding the frozen features from its slots
    # (DINOSAUR): this weights that objective, as pixel_reconstruction_weight weights
    # the pixels of grown vision.
    feature_reconstruction_weight: float = 1.0
    # Reading: initialise the shared lexicon from the teacher's input embeddings (when
    # its vocabulary is the brain's). The rows stay trainable — the being's own from
    # then on — and nothing of the teacher is kept on the coordinator.
    lexicon_from_teacher: bool = True
    # >>> donor (brain/regions/donor.py, docs/language.md)
    # Language inherited from a pretrained open model: "donor:<model>" begins reading,
    # speech and the workspace from that model's layers (the core's width follows its
    # hidden size); "" grows them from the life. The self, memory, choosing, drives and
    # feelings are grown either way. ``donor_shape`` is the donor's architecture and
    # where its layers went, recorded when the run starts (JSON; filled in, not set).
    language_init: str = ""
    donor_shape: str = ""
    # <<< donor

    # Raw visual stream. No pretrained detector, classifier, or visual backbone is used
    # by grown senses; borrowed senses read frames at this size through DINOv2.
    image_size: int = 112
    patch_size: int = 8
    video_frames: int = 8
    visual_mask_ratio: float = 0.25
    num_object_slots: int = 12
    slot_iterations: int = 3
    # Width of the identity embedding an object is recognized by, and how strongly the
    # invariance objective pulls the same object's views together.
    identity_dim: int = 128
    identity_weight: float = 0.3
    # Pixel reconstruction is decoded for a subset of frames only. The slot decoder
    # materializes B*S*frames*slots*patches rows and is the single largest activation
    # in the model; reconstruction does not need every frame to supply its gradient.
    decode_frames: int = 2

    # Decode video on the GPU's NVDEC engine rather than on CPU cores. NVDEC is separate
    # silicon from the SMs so it does not compete with training for compute, but every
    # decoding worker holds its own CUDA context (~200-300 MB). Pair it with *few*
    # workers: each one becomes much faster, and sixteen contexts would cost several GB
    # of the training budget.
    gpu_decode: bool = False

    # Audio and transcript streams.
    sample_rate: int = 16_000
    window_seconds: float = 2.0
    text_tokens: int = 256
    # Which token space the language path works in.
    #
    #   byte              256 byte values. Nothing borrowed, and about 57 words of
    #                     context at text_tokens=256, which is the ceiling on language.
    #   bpe:<path>        a BPE vocabulary trained on your own corpus
    #   hf:<model name>   the tokenizer belonging to a teacher model
    #   sub:<path.json>   a teacher's vocabulary cut to the tokens the corpus uses
    #                     (scripts/build_vocabulary.py); the teacher translates ids
    #
    # The last three multiply the context by roughly 4.5 for the same token budget, and
    # — the reason they exist — put the brain and a teacher in the same token space.
    # Token-level distillation is a KL divergence between two distributions, and that
    # is undefined across different vocabularies.
    tokenizer: str = "byte"

    # Language borrowed from another model, in the loop from the first step. A life
    # recording teaches perception magnificently and language barely at all, so the
    # shape of language is taken from a frozen open-weights teacher rather than
    # discovered from 6.4B tokens of pre-1928 fiction. Empty disables it entirely.
    #
    # Token-level distillation needs a shared token space, so set `tokenizer` to
    # `hf:<the same name>` (or a `sub:` vocabulary cut from it) when this is on.
    teacher: str = ""
    teacher_quantize: str = "4bit"
    # The most memory the teacher may occupy, in GB; 0 = no cap. A quantization that
    # cannot be had falls back toward bf16, which is always bigger: a 7B teacher planned
    # at 5 GB becomes 14 GB, harmless beside the brain on 128 GB and fatal on 16 GB. A
    # cap turns the second case into a refusal with a reason (training continues on the
    # corpus alone) instead of a teacher that takes the memory the brain needs.
    teacher_max_gb: float = 0.0
    distillation_weight: float = 0.5
    distillation_temperature: float = 2.0
    # The teacher sends its top-k tokens per position, not its whole vocabulary: full
    # logits over 152k tokens are 12 GB per text step at full size. The top 64 of a
    # capable model carry nearly all of its probability on prose.
    distillation_top_k: int = 64

    # Cochlea. hop 200 @ 16 kHz gives 80 frames/second, so a 2 s window becomes a
    # 161-frame sequence — enough time resolution for phonemes to survive.
    mel_bins: int = 80
    mel_hop: int = 200
    mel_n_fft: int = 512
    mel_win_length: int = 400
    mel_fmin: float = 0.0
    mel_fmax: float = 8_000.0
    # Fraction of mel frames masked for the reconstruction objective that teaches the
    # auditory cortex acoustic structure.
    audio_mask_ratio: float = 0.15

    # The thalamic relay's width: every interoceptive channel
    # (``brain/selfhood/interoception.py`` CHANNELS, 24). It was 16, the length of the
    # channel list when the relay was wired, so once channels were appended the relay
    # dropped the last 8 — parts and compute available, the sense of disturbance, and
    # the five body channels the world writes. The thalamus refuses fewer than there are
    # channels; a checkpoint made at 16 is widened when its config is read
    # (``config_from_stored``) and its relay carried with zero columns
    # (``checkpoint.migrate_interoception``), so it computes exactly what it did.
    sensor_dim: int = 24
    telemetry_dim: int = 8
    drive_dim: int = 3

    # Brain scale. Sized so state fits alongside the activations that truncated BPTT
    # needs — sequence length buys more language than extra parameters do.
    model_dim: int = 1536
    # The residual width it was born at, when it has grown wider since (``./hbp grow --width``,
    # brain/growth/width.py); 0 when it is the width it was made with. What depended on the width
    # when it was born keeps depending on that width (``born_width``): its norms' statistics and
    # epsilon, attention scales, position tables, means over the channels; so a widened brain
    # rebuilt from its config computes what the widened one did.
    model_dim_born: int = 0
    # The norms that grew with it, by path (JSON, written by the widening: ``nn.born_norms``), so a
    # brain made again from its config normalises as the grown one did.
    width_norms: str = ""
    memory_dim: int = 2048
    transformer_heads: int = 16
    dropout: float = 0.1

    # Cortical block. The modern one is RMSNorm + grouped-query attention + SwiGLU +
    # rotary positions; the legacy one is nn.TransformerEncoderLayer, which is what the
    # project was built on. Turn it off only to finish a run that started on the old
    # architecture — the parameter names differ and a checkpoint does not transfer.
    modern_blocks: bool = True
    # Key/value heads for grouped-query attention. None means transformer_heads // 4.
    # Fewer KV heads means less attention weight to stream per step, which is what
    # matters on a machine whose memory bandwidth is the limit rather than its compute.
    kv_heads: Optional[int] = None
    rope_theta: float = 10_000.0

    # Depth of each cortical area (number of transformer blocks).
    transformer_layers: int = 7          # prefrontal / global workspace
    # The workspace's feed-forward width (its SwiGLU's hidden units). 0: the block's own
    # default (8/3 of model_dim, rounded up to 256). Set only by growth (brain/growth/ops.py),
    # which widens it without changing what the brain computes, so a grown brain rebuilds.
    workspace_ffn_hidden: int = 0
    # The self's own cortex (``brain/regions/self_cortex.py``, docs/brain-anatomy.md): a deep
    # stack of its own beside the workspace — the association cortex the default-mode and
    # salience networks sit in — that reads the self-relevant streams and writes back into
    # the workspace's self tokens, the basal ganglia's choice and speech's prefix. Its depth
    # is sized at a human proportion of the brain's cortex: as deep as the workspace (-1,
    # resolved when the brain is built and kept, so a workspace grown later leaves it be).
    self_cortex_layers: int = -1
    # Its feed-forward width (0: the block's own), set only by growth, as the workspace's.
    self_cortex_ffn_hidden: int = 0
    # What the anatomical regions' own layers grew to (brain/growth/regions.py), as JSON: each
    # grown site's path and its blocks, units and layers of its own. Set only by growth, so a
    # grown brain rebuilds as it is ("" for a brain whose regions are as they were born).
    grown_regions: str = ""
    # The workspace's tokens it reads, pooled by learned queries to this many.
    self_cortex_pool: int = 16
    frame_encoder_layers: int = 8        # per-frame visual cortex
    temporal_encoder_layers: int = 3     # visual temporal integration
    auditory_layers: int = 7             # auditory cortex (hearing)
    text_encoder_layers: int = 6         # language cortex (comprehension)
    language_production_layers: int = 8  # Broca's area (text generation)
    narrative_layers: int = 2            # slow timescale over events
    # The cerebellum's world model: residual blocks over the memory state before the
    # prediction of the next workspace (0 keeps the single two-layer predictor), and
    # their hidden width as a multiple of memory_dim.
    cerebellum_layers: int = 0
    cerebellum_expansion: int = 4

    # Global workspace token budget. The workspace attends over real structure —
    # individual objects, audio frames, words — rather than one pooled vector per
    # modality, which is what makes word-to-object binding mechanically possible.
    workspace_audio_tokens: int = 16
    workspace_text_tokens: int = 32
    workspace_memory_tokens: int = 8     # episodes retrieved from the store

    # Epistemic action space. With no body, choosing is about where to look, what to
    # read, what to ask, what to consolidate — and which instrument to pick up. Two of
    # the eight are `consult` (ask a borrowed language model) and `use_tool`; they are
    # actions the policy selects, not a framework the policy lives inside. The eighth,
    # `think`, is its own inner speech (brain/agency/thinking.py).
    action_dim: int = 8

    # Truncated BPTT: consecutive windows carried with real backprop before detaching.
    sequence_length: int = 8

    # Memory-saving levers that let the brain scale on a fixed-VRAM GPU.
    gradient_checkpointing: bool = True
    use_8bit_optimizer: bool = True
    param_dtype: str = "bf16"

    learning_rate: float = 1.5e-4
    weight_decay: float = 0.05
    warmup_steps: int = 2_000
    min_learning_rate_ratio: float = 0.05
    grad_clip: float = 1.0
    contrastive_temperature: float = 0.07
    # Momentum of the EMA target encoder. The world model needs a target that is not
    # the online network, or its optimum is a constant workspace.
    ema_momentum: float = 0.996
    # In-batch negatives at these batch sizes number in the single digits, which is
    # far too few for InfoNCE; a queue supplies the rest.
    negative_queue_size: int = 8_192

    world_loss_weight: float = 1.0
    pixel_reconstruction_weight: float = 1.0
    audio_reconstruction_weight: float = 1.0
    slot_dynamics_weight: float = 0.5
    variance_weight: float = 0.5
    covariance_weight: float = 0.05
    audiovisual_alignment_weight: float = 0.15
    speech_grounding_weight: float = 0.20
    speech_production_weight: float = 0.20
    text_language_weight: float = 1.0
    hearing_weight: float = 1.0
    memory_reconstruction_weight: float = 0.10
    narrative_weight: float = 0.25
    mask_entropy_weight: float = 0.01
    slot_usage_weight: float = 0.005
    prosody_weight: float = 0.05
    # Intrinsically motivated action selection, and knowing what is worth asking about.
    # Both are small: they shape where attention goes, and should not be competing with
    # the objectives that build the representation attention is spent on.
    policy_weight: float = 0.05
    # In a lived stretch, where its actions have consequences and each is credited with its own
    # (``brain/embodiment/epistemic.py``): at 0.05 three hundred rounds left it as flat as it
    # began. Elsewhere (a film, a night) the step's one learning-progress number stays at
    # ``policy_weight``.
    lived_policy_weight: float = 0.5
    # How much the policy is kept from settling on one action before what pays has shown itself.
    policy_entropy_weight: float = 0.01
    inquiry_weight: float = 0.05
    # The hypothalamus's forecast of how much progress a situation affords, against the
    # progress then measured (``LifespanTrainer.media_step``'s ``drive`` objective). It was
    # a literal 0.05 in the step; now a setting like the others.
    drive_forecast_weight: float = 0.05
    # What the workspace's readout must carry of each sense (``LifespanTrainer._readout_senses``):
    # the readout tells its moments apart by what each sense brought, contrastively. Without it
    # the readout kept the slow scene and lost the senses (docs/lesions.md). 0.5 from the curve
    # (docs/training.md): at 0.25 reading fell near chance, at 0.5 and 1.0 the senses held.
    readout_senses_weight: float = 0.5
    # The world model's prediction told apart from the other next moments (contrastive predictive
    # coding): a world model that predicts the average moment pays for it.
    world_contrast_weight: float = 0.25
    # The anterior cingulate's confidence scored by the Brier score (``LifespanTrainer.
    # _confidence_brier``): calibrated and resolved at once, so higher for its better answers.
    confidence_brier_weight: float = 0.10
    # The cingulate's confidence in its own reading, scored per passage against how many of its
    # next words it got right (``LifespanTrainer._reading_confidence``): answers whose
    # correctness varies with what it knows, where the film's are wrong alike.
    reading_confidence_weight: float = 0.5
    # Its foresight: the change in its felt state over the next dozen moments, scored when they
    # come (``LifespanTrainer._foresight``).
    foresight_weight: float = 0.5

    # Introspection (``brain/selfhood/introspection.py``, ``docs/introspection.md``).
    # On this fraction of training moments, row by row, one stream entering the
    # workspace is perturbed by a kind from ``introspection_kinds`` at a strength drawn
    # uniformly between the two bounds (``brain/eval/perturbation.py``), and a small
    # head learns from the core's state after the moment whether something was off and
    # where. 0 plants nothing; the head is still trained, on clean moments.
    #
    # ``foreign`` — real content of the stream from another moment — is left out on
    # purpose: it is the kind the awareness battery holds out, and detecting a kind it
    # was never trained on is the only evidence of introspection the battery accepts.
    # Add it here and the battery reports it as a trained kind.
    introspection_rate: float = 0.15
    introspection_kinds: Tuple[str, ...] = ("noise", "amplify")
    introspection_strength_min: float = 0.25
    introspection_strength_max: float = 1.5
    introspection_weight: float = 0.10
    # The share of media steps run with every dropout off (``LifespanTrainer.step``), so
    # the introspective head learns partly from passes like a conversation's, which has
    # none. Introspection's rows are only on media steps; every objective of such a step
    # shares its pass, and text and speech steps keep their dropout. 0: as before.
    introspection_dropout_free: float = 0.0

    # Slot dynamics predicts this many windows ahead. One step is nearly the identity
    # once slot identity is carried across frames, so the objective needs a horizon.
    slot_prediction_horizon: int = 2

    # >>> connectome (brain/regions/connectome.py, brain/connectome_training.py)
    # New connections between regions: delayed low-rank pathways, born silent, formed
    # where the gradient evidence says they would help and pruned when they never
    # come to matter. Off, the brain is wired as it always was.
    connectome: bool = True
    connectome_rank: int = 64
    # A cap on how many pathways may be formed in all: 0, no cap (the evidence and the memory budget
    # decide: brain/growth/need.py). A number caps it, for an experiment that wants one.
    connectome_max_pathways: int = 0
    # Evidence is gathered on every Nth training step (0 = never in life training;
    # the night still gathers its own). Cheap: a few dozen numbers per region.
    connectome_evidence_every: int = 4
    # Life training forms and prunes every N steps on the developmental clock;
    # 0 = only at night (01:00-05:00, night.py).
    connect_every: int = 0
    # <<< connectome

    # Sensitive periods (brain/sensitive_periods.py): how plastic each part is by its age, as in
    # people (the senses settle first, the front of the brain last). ``human``, ``off`` (every part
    # fully plastic at every age), or ``human,kind=peak/half/floor,...``. A life is born with it
    # (``--born-with sensitive_periods=...``).
    sensitive_periods: str = "human"
    # Instincts (brain/regions/instincts.py): the brainstem's innate circuits a body acts with from
    # birth, biases on the motor cortex that fade with age and are tuned by day: ``all``, ``off``, or
    # the ones it is born with (``withdrawal,orienting,startle,seeking``). A life is born with them
    # (``--born-with instincts=...``); only a brain with a body has them.
    instincts: str = "all"

    # >>> embodiment (brain/embodiment/, brain/regions/motor_cortex.py): only read by a
    # brain made with the ``scene`` modality.
    scene_objects: int = 16          # things, voices, sounds and events per moment
    scene_word_tokens: int = 8       # lexicon tokens per kind/name word
    depth_size: int = 32             # API 3: the depth image's side as the depth encoder reads it
    # API 3: the sensors of the body it lives in, in the worlds this process makes or joins
    # (``world/sensors.py``: ideal, current, optimus_like); "" for the ideal senses.
    body_sensors: str = ""
    motor_weight: float = 0.10       # the actor-critic objective over its own actions
    # The striatum's values of what the body could aim at, taught by dopamine's error
    # (``brain/embodiment/objective.py``'s ``_striatum``).
    striatum_weight: float = 0.5
    efference_weight: float = 0.10   # the cerebellum's prediction from its efference copy
    imitation_weight: float = 0.50   # copying the caregiver, while one guides it
    motor_entropy: float = 0.01
    motor_discount: float = 0.95
    # <<< embodiment

    # Episodic memory.
    # Episodes the store holds at once. The bank grows as it fills (doubling, up to this),
    # so a full one is real memory: at model_dim 2816 in fp16 a million episodes is
    # 5.6 GiB, which a 128 GB machine can hold and a 16 GB card cannot. The presets set it
    # per machine.
    #
    # A life produces far more events than any bank can keep — an event every thirty
    # seconds over thirty years is twenty-one million — and that is not a flaw to
    # engineer around. Episodic memory is a staging area; sleep replays it into
    # cortical weights and ``prune`` drops what has been consolidated. Hoarding every
    # episode forever would be the unbiological choice, and the expensive one.
    episodic_capacity: int = 250_000
    event_boundary_percentile: float = 0.85  # surprise above this closes an episode
    event_min_windows: int = 2

    # Developmental clock, driven by experience actually consumed rather than by step
    # count, so the curriculum fires at the same point on any batch size or GPU.
    #
    # ``years`` is the span the curriculum maps experience onto — 30 for a recording
    # that runs from birth to thirty. ``lifetime_experience_hours`` is how much
    # experience that span is worth; it is the denominator that turns hours consumed
    # into an age, so it must match the corpus you actually have or the being arrives
    # at adulthood in its first week.
    #
    # The default is a placeholder for a corpus nobody has measured yet.
    # ``scripts/index_corpus.py`` measures a real one and writes the true figure into
    # the config sidecar, which is the only way this number is ever right: a life
    # recorded for sixteen waking hours a day over thirty years is about 175,000 hours,
    # fifty-eight times this default.
    years: float = 30.0
    lifetime_experience_hours: float = 3_000.0

    def __post_init__(self) -> None:
        if self.image_size % self.patch_size != 0:
            raise ValueError("image_size must be divisible by patch_size")
        if self.model_dim % self.transformer_heads != 0:
            raise ValueError("model_dim must be divisible by transformer_heads")
        if self.model_dim % 4 != 0:
            raise ValueError("model_dim must be divisible by 4 for 2-D sine/cosine positions")
        if self.mel_win_length > self.mel_n_fft:
            raise ValueError("mel_win_length cannot exceed mel_n_fft")
        if self.mel_fmax > self.sample_rate / 2:
            raise ValueError("mel_fmax cannot exceed the Nyquist frequency")
        if self.param_dtype not in PARAM_DTYPES:
            raise ValueError(f"param_dtype must be one of {sorted(PARAM_DTYPES)}")
        if not 1 <= self.decode_frames <= self.video_frames:
            raise ValueError("decode_frames must be between 1 and video_frames")
        if self.sequence_length < 1:
            raise ValueError("sequence_length must be positive")
        if self.senses not in SENSES:
            raise ValueError(f"senses must be one of {SENSES}, not {self.senses!r}")
        if self.ctc_upsample < 1 or self.hearing_pool < 1:
            raise ValueError("ctc_upsample and hearing_pool must be positive")
        if self.vision_grid < 1 or self.vision_pool < 0 or self.vision_grid_from < 0:
            raise ValueError("vision_grid must be positive; vision_pool and vision_grid_from "
                             "0 (follow the image size; made at this grid) or positive")
        if self.vision_grid_from and self.vision_grid != 2 * self.vision_grid_from:
            raise ValueError("a grown scene grid is twice the grid it grew from "
                             f"({self.vision_grid} from {self.vision_grid_from})")
        if self.teacher_max_gb < 0:
            # Caught here rather than at load time, which is after the brain is built:
            # a typo should not cost the minutes it takes to get there.
            raise ValueError("teacher_max_gb must be 0 (no cap) or positive")
        self.modalities = parse_modalities(self.modalities)
        # A sidecar gives a list and an override a comma-separated string; both mean
        # the same tuple, so a config read back equals the one written.
        kinds = self.introspection_kinds
        if isinstance(kinds, str):
            kinds = [k.strip() for k in kinds.split(",") if k.strip()]
        self.introspection_kinds = tuple(kinds)
        if not 0.0 <= self.introspection_rate <= 1.0:
            raise ValueError("introspection_rate must be between 0 and 1")
        if self.introspection_rate > 0 and not self.introspection_kinds:
            raise ValueError("introspection_kinds must name at least one kind when the rate is above 0")
        never = sorted(set(self.introspection_kinds) & set(NEVER_TRAINED_KINDS))
        if never:
            raise ValueError(f"introspection_kinds may not name {never}: no brain is ever trained "
                             f"on them, so the battery can ask whether its sense generalises")
        unknown = set(self.introspection_kinds) - set(PERTURBATION_KINDS)
        if unknown:
            raise ValueError(f"introspection_kinds must be among {PERTURBATION_KINDS}, "
                             f"not {sorted(unknown)}")
        if not 0.0 <= self.introspection_strength_min <= self.introspection_strength_max:
            raise ValueError("introspection strengths must satisfy 0 <= min <= max")
        if not 0.0 <= self.introspection_dropout_free <= 1.0:
            raise ValueError("introspection_dropout_free must be between 0 and 1")
        if self.workspace_order != "auto" and self.workspace_order not in WORKSPACE_ORDERS:
            raise ValueError(f"workspace_order must be auto or one of {sorted(WORKSPACE_ORDERS)}, "
                             f"not {self.workspace_order!r}")

    @property
    def has_vision(self) -> bool:
        """Whether it is made to see."""
        return "vision" in self.modalities

    @property
    def has_hearing(self) -> bool:
        """Whether it is made to hear."""
        return "hearing" in self.modalities

    @property
    def borrowed_senses(self) -> bool:
        """Whether seeing and hearing are frozen pretrained encoders (on feature hosts)."""
        return self.senses == "pretrained"

    @property
    def torch_dtype(self) -> torch.dtype:
        """The torch dtype its weights are stored in (``param_dtype``)."""
        return PARAM_DTYPES[self.param_dtype]

    @property
    def audio_samples(self) -> int:
        """Waveform samples in one audio window."""
        return int(self.sample_rate * self.window_seconds)

    @property
    def mel_frames(self) -> int:
        """Log-mel frames per audio window (``torch.stft`` with ``center=True``)."""
        return self.audio_samples // self.mel_hop + 1

    @property
    def patches_per_side(self) -> int:
        """Image patches along each side of a frame."""
        return self.image_size // self.patch_size

    @property
    def patch_count(self) -> int:
        """Image patches in one frame."""
        return self.patches_per_side**2

    @property
    def patch_pixels(self) -> int:
        """Values in one RGB patch, flattened."""
        return 3 * self.patch_size * self.patch_size

    # Interoceptive tokens: one per group in InteroceptiveEncoder.GROUPS. Named here
    # rather than imported to keep brain.config free of a dependency on brain.selfhood,
    # which imports torch modules; asserted equal by a test so the two cannot drift.
    workspace_self_tokens: int = 5

    # The order the streams enter the workspace's sequence (``WORKSPACE_ORDERS`` above,
    # ``PrefrontalCortex``; docs/developmental-brain.md, "The workspace's order"). With an
    # inherited language the workspace is causal — each token reads only those before
    # it — so the order decides what each stream can see. ``auto``: ``percepts-first``
    # for a causal workspace, the order as it was (``legacy``) for a bidirectional one.
    # ``--set workspace_order=...`` moves one (its workspace then relearns).
    workspace_order: str = "auto"

    @property
    def workspace_tokens(self) -> int:
        """Slots + audio + text + retrieved memory + self + sensor + brainstem + CLS."""
        return (
            (self.num_object_slots if self.has_vision else 0)
            + (self.workspace_audio_tokens if self.has_hearing else 0)
            + self.workspace_text_tokens
            + self.workspace_memory_tokens
            + self.workspace_self_tokens
            + 3
        )

    @property
    def target_experience_seconds(self) -> float:
        """The experience its whole lifespan is worth, in seconds: the denominator of its age."""
        return self.lifetime_experience_hours * 3600.0


# Scales that fill a given machine.
#
# Training state costs 7.45 bytes per parameter: bf16 weights and gradients, 8-bit Adam
# moments (2.03 bytes, measured) and a bf16 EMA target over the share of the brain it
# mirrors (71% of a grown brain, about half of one that inherits language). The rest of
# the machine is activations, which scale with batch x sequence_length.
#
# The per-window activation figure is MEASURED, not assumed: real training steps at two
# widths put the modern cortical block at 161 MB/window at dim 1152 in bf16, scaling as
# dim**0.6. That is 61% of what the legacy nn.TransformerEncoderLayer stack cost, which
# is why every entry below grew when the cortices were ported — grouped-query attention
# and SDPA simply store less. A brain that inherits language is sized from its own
# measurement (``brain.hardware.ACTIVATION_FITS``).
#
# Sequence length is 16 wherever it fits and batch is what varies. Under truncated BPTT
# the sequence is what hearing, reading and dialogue depend on, and the negative queue
# already supplies the negatives a small batch cannot.
#
# Each entry leaves 20-30% of the machine alone. That is not timidity: a run that dies
# of fragmentation on day nine of a fortnight has cost far more than the memory it was
# reaching for. The figures are a model; scripts/vram_probe.py measures YOUR machine
# and writes a sidecar, and it is the authority.
#
# THE FALLBACK. build_optimizer falls back silently from bitsandbytes to torchao to plain
# AdamW, and plain AdamW keeps its moments in the weights' dtype: 9.4 bytes per parameter
# on bf16 weights instead of 7.45 (measured; an earlier revision assumed fp32 moments,
# 13.4). bitsandbytes publishes aarch64 wheels (0.51.0's carries CUDA 13 kernels for the
# GB10's sm_121, read from the wheel), so the Spark is expected to get the 8-bit path; the
# trainer says which backend it got and what it costs, and ``brain.hardware.life_plan``
# sizes the Spark presets both ways.
#
# THE SPARK'S PRESETS are sized for the life, not for one training run: by day the living
# brain, a fork for the daily battery and the gate container; by night the living brain
# kept for the page beside the night's trainer, a relived day's activations and both
# episodic stores (``brain.hardware.life_plan``, docs/hardware.md has the table).

#: What the presets from 16 GB up share: borrowed senses — frozen DINOv2 ViT-B/14 and
#: Whisper large-v3-turbo's encoder on the feature hosts, DINOv2 reading each frame at
#: 448 px (32x32 patches, pooled 4x4 to the brain's 8x8 scene grid: the brain and its
#: tokens are what they were at 224 px, its sight twice as sharp — docs/senses.md). Their
#: notes' memory (``brain.hardware.training_memory``: state, activations, the full
#: episodic bank, features in flight) is an upper bound: the per-window activation figure
#: was measured on grown senses, whose frame encoder borrowed vision does not have.
BORROWED = {"senses": "pretrained", "image_size": 448}

PRESETS = {
    # Small cards. Shallower as well as narrower: at a few hundred million parameters
    # the depth of the full stack buys less than the experience per step it costs.
    "6gb": {
        "config": {
            "model_dim": 768, "memory_dim": 1024, "sequence_length": 12,
            "transformer_layers": 2, "self_cortex_layers": 2, "frame_encoder_layers": 4,
            "temporal_encoder_layers": 2, "auditory_layers": 4,
            "text_encoder_layers": 3, "language_production_layers": 4,
            "narrative_layers": 1, "episodic_capacity": 100000},
        "batch_size": 2,
        "note": "213M (its 4 cortical layers shared: 2 workspace, 2 self cortex) · ~4.7 GB of 6 · "
                "24 windows/step · the floor that still learns",
    },
    "8gb": {
        "config": {
            "model_dim": 896, "memory_dim": 1216, "sequence_length": 12,
            "transformer_layers": 2, "self_cortex_layers": 2, "frame_encoder_layers": 4,
            "temporal_encoder_layers": 2, "auditory_layers": 4,
            "text_encoder_layers": 3, "language_production_layers": 4,
            "narrative_layers": 1, "episodic_capacity": 100000},
        "batch_size": 3,
        "note": "298M (2 workspace layers, 2 self cortex) · ~7.3 GB of 8 · 36 windows/step",
    },
    "12gb": {
        "config": {"model_dim": 1024, "memory_dim": 1408, "sequence_length": 16, "episodic_capacity": 250000,
                   "transformer_layers": 4, "self_cortex_layers": 3},
        "batch_size": 2,
        "note": "602M (4 workspace layers, 3 self cortex) · ~9.7 GB of 12 · 32 windows/step",
    },
    # Borrowed senses from here up (BORROWED, above): the frozen encoders run on the
    # feature hosts, the card holds only what is trained, and the depth the senses
    # gave back goes to the workspace.
    "16gb": {
        "config": {"model_dim": 1152, "memory_dim": 1536, "sequence_length": 16,
                   "episodic_capacity": 250000, **BORROWED, "transformer_layers": 12,
                   "temporal_encoder_layers": 2, "borrowed_hearing_layers": 3,
                   "cerebellum_layers": 1, "self_cortex_layers": 12},
        "batch_size": 3,
        "note": "0.83B trainable (DINOv2-B + Whisper-turbo frozen, on feature hosts; 12 workspace "
                "layers and a self cortex as deep) · <=14.3 GB of 16 · 48 windows/step",
    },
    "24gb": {
        "config": {"model_dim": 1408, "memory_dim": 1920, "sequence_length": 16,
                   "episodic_capacity": 400000, **BORROWED, "transformer_layers": 7, "self_cortex_layers": 6,
                   "temporal_encoder_layers": 2, "borrowed_hearing_layers": 3,
                   "cerebellum_layers": 1},
        "batch_size": 4,
        "note": "1.01B trainable (DINOv2-B + Whisper-turbo frozen, on feature hosts; 7 workspace "
                "layers, 6 self cortex) · <=20.2 GB of 24 · 64 windows/step",
    },
    "32gb": {
        "config": {"model_dim": 1664, "memory_dim": 2176, "sequence_length": 16,
                   "episodic_capacity": 400000, **BORROWED, "transformer_layers": 7, "self_cortex_layers": 7,
                   "temporal_encoder_layers": 2, "borrowed_hearing_layers": 3,
                   "cerebellum_layers": 1, "narrative_layers": 3},
        "batch_size": 5,
        "note": "1.47B trainable (DINOv2-B + Whisper-turbo frozen, on feature hosts; 7 workspace "
                "layers, 7 self cortex) · <=28 GB of 32 · 80 windows/step · the discrete-card default",
    },
    # A big-memory, modest-bandwidth machine: Grace Blackwell desktops (DGX Spark and
    # relatives) with 128 GB of coherent LPDDR5X. Four times a 32 GB card's memory at
    # roughly a quarter of its bandwidth, and the bandwidth is what decides how to use
    # it. Every optimizer step streams the whole training state twice, so the sensible
    # shape is a LARGER brain taking FEWER, BIGGER steps — not the same brain faster.
    #
    # Gradient checkpointing stays on despite the headroom, which is the opposite of
    # what "use the memory" suggests. Measured against each other: the same 2.8B brain
    # without recompute fits 64 windows a step, with recompute it fits 160. Recompute
    # costs ~30% more arithmetic, and arithmetic is the cheaper resource here.
    #
    # A fifth of the machine is left alone. The pool is shared with the operating
    # system, the page cache and twenty cores of video decoding, so this is nothing
    # like the one gigabyte of allocator slack a discrete card needs. It is also the
    # only entry in this table where the fp32 optimizer fallback still fits (92 GB).
    #
    # With borrowed senses (the owner's decision) the Spark holds only what is trained:
    # DINOv2 and Whisper run on the feature hosts, and vision's 1.1B trainable
    # parameters and 72% of the forward compute leave this machine. What they gave
    # back is spent on the core: a 24-layer workspace (from 7), a cerebellum with two
    # residual blocks before its prediction (264M, from 88M) and a four-layer
    # narrative. The width drops to 2560 so the whole stays ~4.2B trainable
    # parameters: per-region table and memory in docs/region-parallel.md.
    "spark": {
        "config": {"model_dim": 2560, "memory_dim": 3456, "sequence_length": 16,
                   "episodic_capacity": 1000000, **BORROWED, "transformer_layers": 24,
                   "temporal_encoder_layers": 2, "borrowed_hearing_layers": 3,
                   "cerebellum_layers": 2, "narrative_layers": 4, "self_cortex_layers": 24},
        "batch_size": 10,
        "note": "5.98B trainable, all of it core but ~0.5B of sense above frozen DINOv2-B "
                "and Whisper-turbo (on feature hosts); a 24-layer workspace and a self cortex as deep "
                "· <=116 GB of 128 · 160 windows/step (320s of continuous experience)",
    },
    # >>> donor: the Spark with inherited language (docs/language.md). Reading, speech
    # and the workspace begin as Qwen3.5-2B's layers — a hybrid reasoning model of the
    # teacher's family — so the core's width is its hidden size, 2048. The PLAIN model
    # (Qwen/Qwen3.5-2B-Base: pretrained, not instruction- or chat-tuned), so it does not
    # inherit an assistant's habit of agreeing and pleasing (friendship above obedience,
    # docs/friendship.md); the chat model is ``spark-donor-chat``. Speech takes its
    # whole 24-layer decoder and head, reading its first 4 layers, the workspace 16 of
    # them evenly spaced, and the self cortex 16 more chosen the same way (as deep as the
    # workspace: the share of cortex the self's networks take in a human brain,
    # docs/brain-anatomy.md); the rest of the brain is grown at that width. Counted on the
    # meta device: 5.07B trainable with the full 248k vocabulary and the body a life
    # gives it, 3.94B of it inherited (4.08B and 3.03B before the self had a cortex);
    # the life's peak ~95 GB of 128. The donor's config is read when the run starts (the
    # width follows it) and the real figures printed.
    "spark-donor": {
        "config": {"model_dim": 2048, "memory_dim": 2816, "sequence_length": 16,
                   "episodic_capacity": 1000000, **BORROWED, "transformer_layers": 16,
                   "text_encoder_layers": 4, "temporal_encoder_layers": 2,
                   "borrowed_hearing_layers": 3, "cerebellum_layers": 2,
                   "narrative_layers": 4, "self_cortex_layers": 16,
                   "language_init": "donor:Qwen/Qwen3.5-2B-Base"},
        "batch_size": 10,
        "note": "5.07B trainable with its body (3.94B inherited from Qwen3.5-2B-Base, the plain model: "
                "speech its 24 layers, reading 4, the workspace 16, the self cortex 16; the self's "
                "regions around it grown) · senses above frozen DINOv2-B and Whisper-turbo (on "
                "feature hosts) · <=96 GB of 128 · 160 windows/step",
    },
    # The same with the assistant-tuned (chat) donor, kept by name: its language comes
    # with a habit of agreeing (brain/eval/autonomy.py measures it).
    "spark-donor-chat": {
        "config": {"model_dim": 2048, "memory_dim": 2816, "sequence_length": 16,
                   "episodic_capacity": 1000000, **BORROWED, "transformer_layers": 16,
                   "text_encoder_layers": 4, "temporal_encoder_layers": 2,
                   "borrowed_hearing_layers": 3, "cerebellum_layers": 2,
                   "narrative_layers": 4, "self_cortex_layers": 16,
                   "language_init": "donor:Qwen/Qwen3.5-2B"},
        "batch_size": 10,
        "note": "as spark-donor, inheriting from the chat model Qwen3.5-2B (assistant-tuned)",
    },
    # The largest that fits (docs/hardware.md): the Spark holds only the brain, at the most
    # its 128 GB carries day and night (brain.hardware.life_plan), and everything
    # borrowed goes to the two GPU PCs (brain/machines.py): the teacher, Qwen3.5-27B in
    # 4-bit, and the senses, DINOv2 ViT-L/14 and Whisper's encoder, on the 32 GB PC; the
    # world and the speech recogniser on the 16 GB PC. The donor is the family's 4B plain
    # model, so the core's width is its 2,560: speech takes its 32 layers, reading 4, the
    # workspace 16 of them evenly spaced; the rest is grown at that width, the memory at
    # 3,456 as on the grown Spark. Counted on the meta device with the donor's shape as
    # recalled (brain.hardware.DONOR_SHAPES; the run reads its real config). With the self
    # cortex (docs/brain-anatomy.md) its 16 association layers are shared evenly, 8 the
    # workspace's and 8 the self's: as deep as each other, the human proportion, and the
    # same 16 the night could already hold (16 more would need ~15 GB the Spark does not
    # have). 8.16B trainable with the full 248k vocabulary. The night is what binds:
    # the living brain beside the night's trainer, a relived day's activations (measured,
    # ACTIVATION_FITS) and both episodic stores; half a million episodes a store (not a
    # million) is what lets this brain fit, ~1 GB to spare beyond the headroom. Its plan needs the
    # 8-bit optimizer, and undo snapshots on disk (brain/agency/sleep.py does that where
    # memory is unified). The 9B donor does not fit: 15B before a workspace layer.
    "spark-max": {
        "config": {"model_dim": 2560, "memory_dim": 3456, "sequence_length": 16,
                   "episodic_capacity": 500000, **BORROWED,
                   "vision_encoder": "facebook/dinov2-large", "transformer_layers": 8,
                   "text_encoder_layers": 4, "temporal_encoder_layers": 2,
                   "borrowed_hearing_layers": 3, "cerebellum_layers": 2,
                   "narrative_layers": 4, "self_cortex_layers": 8,
                   "language_init": "donor:Qwen/Qwen3.5-4B-Base"},
        "batch_size": 6,
        "note": "8.16B trainable (6.44B inherited from Qwen3.5-4B-Base, the plain model: speech its "
                "32 layers, reading 4, and 16 shared evenly: the workspace 8, the self cortex 8) · "
                "senses above frozen DINOv2-L and Whisper-turbo, the teacher Qwen3.5-27B (on the "
                "32 GB GPU PC) · 500k episodes · the life's night ~126 GB of 128 with its headroom "
                "inside (docs/hardware.md) · 96 windows/step",
    },
    "spark-max-chat": {
        "config": {"model_dim": 2560, "memory_dim": 3456, "sequence_length": 16,
                   "episodic_capacity": 500000, **BORROWED,
                   "vision_encoder": "facebook/dinov2-large", "transformer_layers": 8,
                   "text_encoder_layers": 4, "temporal_encoder_layers": 2,
                   "borrowed_hearing_layers": 3, "cerebellum_layers": 2,
                   "narrative_layers": 4, "self_cortex_layers": 8,
                   "language_init": "donor:Qwen/Qwen3.5-4B"},
        "batch_size": 6,
        "note": "as spark-max, inheriting from the chat model Qwen3.5-4B (assistant-tuned)",
    },
    # The family's smallest donor, for a life without a Spark (docs/first-deployment.md):
    # the brain on a CPU, or on a CPU with an old card computing its heaviest layers
    # (``brain/offload.py``). Reading, speech and the workspace begin as Qwen3.5-0.8B's
    # layers, so the core's width is its hidden size, 1,024: speech its 24 layers, reading
    # its first 4, the workspace 12 of them evenly spaced (half spark-donor's 16: the
    # moment is what binds on such a machine, brain/growth/speed.py), and the self cortex
    # 12 more (docs/brain-anatomy.md: ~250M, a few hundredths of a second a moment). The plain model, as
    # spark-donor's; ``small-donor-chat`` is the assistant-tuned one, which
    # brain/teachers.py names. It understands language less than spark-donor (a 0.8B
    # model against a 2B one) and thinks a moment about three times faster (measured:
    # docs/first-deployment.md); ./hbp grow can widen it later where memory allows.
    "small-donor": {
        "config": {"model_dim": 1024, "memory_dim": 1408, "sequence_length": 16,
                   "episodic_capacity": 250000, **BORROWED, "transformer_layers": 12,
                   "text_encoder_layers": 4, "temporal_encoder_layers": 2,
                   "borrowed_hearing_layers": 3, "cerebellum_layers": 1,
                   "narrative_layers": 2, "self_cortex_layers": 12,
                   "language_init": "donor:Qwen/Qwen3.5-0.8B-Base"},
        "batch_size": 4,
        "note": "~1.58B trainable with its body (1.33B inherited from Qwen3.5-0.8B-Base, the plain model: "
                "speech its 24 layers, reading 4, the workspace 12, the self cortex 12; the self's "
                "regions around it grown) · senses above frozen DINOv2-B and Whisper-turbo (on a "
                "feature host) · for a CPU, or a CPU and an old card",
    },
    "small-donor-chat": {
        "config": {"model_dim": 1024, "memory_dim": 1408, "sequence_length": 16,
                   "episodic_capacity": 250000, **BORROWED, "transformer_layers": 12,
                   "text_encoder_layers": 4, "temporal_encoder_layers": 2,
                   "borrowed_hearing_layers": 3, "cerebellum_layers": 1,
                   "narrative_layers": 2, "self_cortex_layers": 12,
                   "language_init": "donor:Qwen/Qwen3.5-0.8B"},
        "batch_size": 4,
        "note": "as small-donor, inheriting from the chat model Qwen3.5-0.8B (assistant-tuned)",
    },
    # <<< donor
    "cpu": {
        "config": {
            "model_dim": 256, "memory_dim": 384, "transformer_layers": 2,
            "frame_encoder_layers": 2, "temporal_encoder_layers": 1, "auditory_layers": 2,
            "text_encoder_layers": 2, "language_production_layers": 2,
            "narrative_layers": 1, "sequence_length": 2, "param_dtype": "fp32",
        },
        "batch_size": 1,
        "note": "17M · for checking the plumbing works, not for learning anything",
    },
}


def born_width(cfg) -> int:
    """The residual width a brain was born at (``model_dim_born``), or its ``model_dim`` when it
    never grew wider: what width-dependent scales, positions and means are computed at."""
    return int(getattr(cfg, "model_dim_born", 0) or cfg.model_dim)


def parse_modalities(value) -> Tuple[str, ...]:
    """``"text,hearing"``, a list, or a tuple to the canonical tuple (in ``MODALITIES``
    order). Text is always among them: the language path is the core's, not a sense."""
    if isinstance(value, str):
        items = [part.strip().lower() for part in value.replace("+", ",").split(",")]
    else:
        items = [str(part).strip().lower() for part in (value or ())]
    items = [item for item in items if item]
    unknown = sorted(set(items) - set(KNOWN_MODALITIES))        # embodiment: + scene
    if unknown:
        raise ValueError(f"unknown modalities {unknown}; choose from {KNOWN_MODALITIES} "
                         f"(text always, hearing, vision and scene optional)")
    if "text" not in items:
        raise ValueError("modalities must include text: reading and writing are the "
                         "core's, and every brain has them (e.g. text,hearing)")
    if "depth" in items and "scene" not in items:
        raise ValueError("depth is a body's sense: it needs the scene modality too "
                         "(e.g. text,scene,depth)")
    return tuple(m for m in KNOWN_MODALITIES if m in items)       # embodiment: + scene, depth


def apply_preset(cfg: "Config", name: str) -> "Config":
    """Resize a config to fit a named card."""
    if name not in PRESETS:
        raise SystemExit(f"Unknown preset {name!r}; expected one of {sorted(PRESETS)}")
    return dataclasses.replace(cfg, **PRESETS[name]["config"])


def _coerce(field_type: type, value: str):
    if field_type is bool:
        return str(value).strip().lower() in {"1", "true", "yes", "on"}
    if field_type is int:
        return int(value)
    if field_type is float:
        return float(value)
    return value


def apply_overrides(cfg: Config, pairs: Optional[Sequence[str]]) -> Config:
    """Return a copy of ``cfg`` with ``key=value`` overrides applied (typed by field)."""
    if not pairs:
        return cfg
    hints = typing.get_type_hints(Config)
    changes = {}
    for item in pairs:
        key, sep, raw = item.partition("=")
        key = key.strip()
        if not sep or key not in hints:
            raise SystemExit(f"Unknown or malformed config override: {item!r}")
        changes[key] = _coerce(hints[key], raw)
    return dataclasses.replace(cfg, **changes)


def _sidecar(checkpoint: Union[str, Path]) -> Path:
    return Path(str(checkpoint) + ".config.json")


def write_config_sidecar(cfg: Config, checkpoint: Union[str, Path]) -> None:
    """Persist the exact architecture next to a checkpoint for reproducible resumes."""
    _sidecar(checkpoint).write_text(json.dumps(dataclasses.asdict(cfg), indent=2))


def config_from_stored(data: dict, notes: Optional[list] = None) -> Config:
    """The Config a stored one (a sidecar, a checkpoint's ``config``) describes, as this
    code builds it; unknown fields are ignored. ``notes`` collects, in words, what was
    carried forward:

    * the thalamic relay is widened to every interoceptive channel (``sensor_dim``): the
      checkpoint's relay weight is carried with zero columns for the channels it did
      not read (``checkpoint.migrate_interoception``), so it computes what it did and
      learns to read the rest;
    * a life from before the self cortex gains one as deep as its workspace
      (``self_cortex_layers``), at its identity start.
    """
    fields = {f.name for f in dataclasses.fields(Config)}
    data = {k: v for k, v in dict(data).items() if k in fields}
    from .selfhood.interoception import CHANNELS

    if "self_cortex_layers" not in data:
        # A life from before the self had a cortex of its own gains one as deep as its
        # workspace, at its identity start: everything it adds starts at zero, so the life
        # computes what it did until it learns (docs/brain-anatomy.md).
        data["self_cortex_layers"] = int(data.get("transformer_layers", Config.transformer_layers))
        if notes is not None:
            notes.append(
                f"Self cortex: a cortex of its own for the self, {data['self_cortex_layers']} layers "
                f"(as deep as its workspace), added at its identity start: what it adds to the "
                f"workspace, choosing and speech starts at zero and is learned.")
    width = int(data.get("sensor_dim", len(CHANNELS)))
    if width < len(CHANNELS):
        data["sensor_dim"] = len(CHANNELS)
        if notes is not None:
            notes.append(
                f"Thalamic relay: widened from {width} to all {len(CHANNELS)} interoceptive "
                f"channels; the ones it did not read start with no effect and are learned.")
    return Config(**data)


def read_config_sidecar(checkpoint: Union[str, Path], notes: Optional[list] = None) -> Optional[Config]:
    """Load a Config saved beside a checkpoint (``config_from_stored``); None if absent."""
    path = _sidecar(checkpoint)
    if not path.exists():
        return None
    return config_from_stored(json.loads(path.read_text()), notes)
