"""Lifespan trainer: drives the brain through a developmental curriculum.

The important change from the earlier version is that a training sample is a *sequence*
of consecutive windows rather than a pair. Memory is carried across the sequence with
real backpropagation and detached only at the boundary, which is what turns the
hippocampus from a projection of the present into a memory of anything. It also means
window ``s+1`` is the prediction target for window ``s`` — no duplicated ``next_*``
tensors, and the world model is trained against an EMA copy of the encoder rather than
against itself.

The trainer dispatches on corpus. Video teaches seeing, objects, and grounding; speech
teaches hearing; text teaches reading and writing. Which of them arrives, and in what
proportion, is the curriculum's business. Nothing here trains an output that is not
text: the being has no motor system to supervise.
"""

from __future__ import annotations

import functools
import math
import os
import time
from contextlib import ExitStack, nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from . import connectome_training as connectomics      # connectome
from .embodiment import objective as embodied           # embodiment
from .brain import TARGET_MODULES, Brain
from .checkpoint import (
    drop_mismatched_moments,
    generations,
    history,
    layout_before,
    load_compatible,
    load_newest_valid,
    safe_save,
)
from .config import Config, write_config_sidecar
from .curriculum import Curriculum
from .hardware import optimizer_state_bytes
from .data.tokenizer import ByteTokenizer, tokenizer_for
from .ema import EmaTarget
from .losses import (
    NegativeQueue,
    PairedQueue,
    bits_per_byte,
    contrastive_loss,
    decorrelatable_share,
    effective_rank,
    masked_contrastive_loss,
    masked_reconstruction_loss,
    variance_covariance,
)
from .curiosity import Curiosity
from . import modalities
from .eval.perturbation import Planting, streams_of
from .regions import senses as sense_tokens
from .regions import sources
from .regions.basal_ganglia import mask_actions
from .regions.cerebellum import PLACE_PRIOR
from .regions.inquiry import worth_loss
from .regions.senses import HEARING, VISION
from .memory.episodic import familiarity
from .teacher import LanguageTeacher, TeacherSpec, reading_losses
from .memory import EpisodicStore, NarrativeCortex, batch_boundaries
from .selfhood import CorrectnessLog, SelfModel, SelfNarrator
from .selfhood.affect import salience_weight
from .selfhood.introspection import dropout_free, dropout_free_step
from .optim import build_optimizer, parameter_groups
from .schedule import warmup_cosine


def out_of_memory(error: BaseException) -> bool:
    """Whether ``error`` is memory running out (a card's, ``torch.OutOfMemoryError``, or the
    machine's), by what torch says."""
    text = str(error).lower()
    return "out of memory" in text or "can't allocate memory" in text or "not enough memory" in text


def _all_training(model: torch.nn.Module) -> bool:
    """Whether every module of ``model`` is in training mode (what ``model.train()`` would
    leave it in): a plain walk of the module tree, without ``modules()``' names and memo."""
    stack = [model]
    while stack:
        module = stack.pop()
        if not module.training:
            return False
        stack.extend(child for child in module._modules.values() if child is not None)
    return True


def experience_seconds(source: str, batch: Dict[str, object], cfg: Config) -> float:
    """How much lived time one batch represents, whatever corpus it came from.

    The developmental clock is meant to run on experience rather than on optimizer
    steps, so that the curriculum fires at the same point on any batch size or GPU.
    That only worked for film, which carried an explicit duration; reading and
    listening advanced it by nothing.

    Film reports its own duration. Speech is measured from its sample count. Text has
    no duration of its own, so it is converted at a reading speed — 250 words per
    minute, at roughly five bytes a word — which is what makes an hour spent reading
    comparable to an hour spent watching.

    The bytes are the ``text_bytes`` the loader measured when the batch carries them.
    Counting tokens instead is right only for the byte vocabulary: a subword token is
    about four bytes, so a teacher's vocabulary aged the being about four times too
    slowly. Batches without ``text_bytes`` (built by hand, or by older code) still
    count one byte a token.
    """
    explicit = batch.get("experience_seconds")
    if explicit is not None:
        return float(explicit.sum())

    if source == "speech":
        lengths = batch.get("audio_length")
        if lengths is not None:
            return float(lengths.sum()) / max(cfg.sample_rate, 1)
        audio = batch.get("audio")
        if audio is not None:
            return float(audio.shape[0] * audio.shape[-1]) / max(cfg.sample_rate, 1)
        return 0.0

    if source == "text":
        covered = batch.get("text_bytes")
        if covered is not None:
            bytes_read = float(torch.as_tensor(covered).sum())
        else:
            tokens = batch.get("text")
            if tokens is None:
                return 0.0
            bytes_read = float(tokens.numel())
        return bytes_read / (BYTES_PER_WORD * WORDS_PER_MINUTE / 60.0)

    return 0.0


def _without(present: torch.Tensor, rows: Optional[torch.Tensor]) -> torch.Tensor:
    """A per-row mask with ``rows`` taken out (unchanged when there are none)."""
    return present if rows is None else present & ~rows


# Reading speed used to convert bytes of prose into lived seconds.
WORDS_PER_MINUTE = 250.0
#: A teacher on this machine for this stretch, never saved in the config (``brain/trip.py``:
#: a trip's teacher on the rented GPU), and the most memory it may take, in GB.
TEACHER_HERE = "HBP_TEACHER_HERE"
TEACHER_HERE_GB = "HBP_TEACHER_HERE_GB"
BYTES_PER_WORD = 5.0


def _with_pathways(names, checkpoint: dict):
    """Optimizer groups by name (a fresh brain's layout, ``names``) with the pathways the
    checkpoint's brain formed appended where forming put them (``connectome_training``:
    matrices last in the first group, the rest last in the second), in its order — so a
    brain that formed connections keeps every moment through a change of senses."""
    model = checkpoint.get("model") or {}
    prefix = "connectome.pathways."
    record = checkpoint.get("connectome") or {}
    order = list(record.get("pathways") or [])
    for key in model:
        if key.startswith(prefix):
            name = key[len(prefix):].split(".", 1)[0]
            if name not in order:
                order.append(name)
    if not order:
        return names
    out = [list(group) for group in names]
    present = {n for group in out for n in group}
    for name in order:
        for key, value in model.items():
            if key.startswith(f"{prefix}{name}.") and key not in present and torch.is_tensor(value) \
                    and value.is_floating_point():                     # parameters, not ``born``
                out[0 if value.ndim > 1 or len(out) < 2 else 1].append(key)
    return out


def executed_verbs(world: Dict[str, torch.Tensor], length: int) -> List[torch.Tensor]:
    """Per window of a lived stretch, ``[B]``: the verb its body carried out (``world.api.VERBS``),
    the caregiver's where that was the one sent and its own elsewhere: its efference copy.

    ``world["own"]`` is 0 exactly where the caregiver's action was sent (``life.live_tick``);
    ``world["guided"]`` only says a lead was offered, which it may not have followed."""
    chosen, shown, own = world["verb"], world.get("guide_verb"), world.get("own")
    out = []
    for index in range(length):
        verb = chosen[:, index].long()
        if shown is not None and own is not None:
            verb = torch.where(own[:, index].bool(), verb, shown[:, index].long())
        out.append(verb)
    return out


class _Predicting(torch.nn.Module):
    """``Cerebellum.predict_next_passive`` as a module's forward, so ``torch.func.functional_call``
    can run it with the predictor's weights held (``LifespanTrainer._held_prediction``)."""

    def __init__(self, cerebellum: torch.nn.Module):
        super().__init__()
        self.cerebellum = cerebellum

    def forward(self, read: torch.Tensor) -> torch.Tensor:
        """The prediction from what it read."""
        return self.cerebellum.predict_next_passive(read)


class LifespanTrainer:
    """Trains one brain across every corpus the curriculum draws from."""

    def __init__(
        self,
        model: Brain,
        cfg: Config,
        device: torch.device,
        total_steps: int = 200_000,
        curriculum: Optional[Curriculum] = None,
        episodic: Optional[EpisodicStore] = None,
        regions=None,
        features=None,
    ):
        """``regions``: a ``brain.regionparallel.RegionSet`` — the senses it names are
        trained elsewhere (another machine, or the in-process harness) and this trainer
        holds the core. None trains the whole brain here, as always.

        ``features`` (borrowed senses, ``cfg.senses == "pretrained"``): where the frozen
        encoders' features come from — ``brain.regions.sources.HostFeatures`` (the
        feature hosts; training pauses while none serves an encoder) or, only when the
        owner asked, ``LocalFeatures`` (this machine)."""
        self.cfg = cfg
        self.device = device
        self.borrowed = getattr(cfg, "senses", "grown") == "pretrained"
        if self.borrowed and regions is not None:
            raise ValueError(
                "--split trains grown senses on other machines. Borrowed senses are "
                "frozen encoders served by the feature hosts (--feature-hosts), and their "
                "trainable parts stay here with the core.")
        self.sense_features = features
        # What it is made to take in (``brain/modalities.py``): a sense it was made
        # without has no loader, no objective and no step here.
        self.sees, self.hears = modalities.sees(cfg), modalities.hears(cfg)
        if features is not None:
            # A brain shared with a conversation keeps the source it was given there.
            model.feature_source = features
        # The frozen encoders' fingerprints this brain's senses were trained with (from
        # its checkpoint, or the hosts once they report): saved, never their weights.
        self._sense_digests: Dict[str, str] = {}
        self.model = model.to(device=device, dtype=cfg.torch_dtype)
        # Hippocampus.forward deliberately runs the recurrence in fp32, but the blanket
        # cast above takes the cell's weights to bf16 with everything else, and fp32
        # activations then meet bf16 weights inside the GRU kernel. Keep it in fp32 so
        # the intent there actually holds.
        self.model.hippocampus.memory_cell.float()

        # Senses trained elsewhere leave the core's Brain before the optimizer and the
        # EMA copy are built, so neither holds a parameter of theirs.
        self.regions = regions
        self.total_steps = total_steps
        self.media_rows: Optional[int] = None    # media rows per step, when a sense
        initial_regions: Dict[str, dict] = {}    # came back to this machine
        if regions is not None:
            from .regionparallel.regionset import Elsewhere, initial_state

            for name in regions.order:
                initial_regions[name] = initial_state(name, getattr(self.model, name))
                setattr(self.model, name, Elsewhere(name, regions.where(name)))
        self.narrative = None   # set below; the cell is floated once it exists
        self.curriculum = curriculum or Curriculum(cfg)

        self.narrative = NarrativeCortex(cfg).to(device=device, dtype=cfg.torch_dtype)
        # Same exception as the hippocampal cell, for the same reason, and it was
        # missing: a GRU recurrence in bf16 loses the small updates that carry a slow
        # timescale, which is the one thing this module exists to hold.
        self.narrative.cell.float()
        self.episodic = episodic if episodic is not None else EpisodicStore(
            cfg.model_dim, cfg.episodic_capacity, identity_dim=cfg.identity_dim
        )

        # A target that is not the online network. Without it the world-model objective
        # is minimized by making the workspace constant.
        self.target = EmaTarget(self.model, self._target_modules(), cfg.ema_momentum).to(
            device=device, dtype=cfg.torch_dtype
        )

        # Each bank of negatives serves one objective, and exists only where it does:
        # audio-visual alignment needs both senses, word-to-object grounding needs sight.
        # (At full width each bank is negative_queue_size x model_dim floats that a brain
        # made without those senses would hold and never read.)
        # Two banks each (``PairedQueue``): each direction contrasts against the other side.
        self.audiovisual_queue = (
            PairedQueue(cfg.model_dim, cfg.negative_queue_size).to(device)
            if self.sees and self.hears else None)
        self.grounding_queue = (
            PairedQueue(cfg.model_dim, cfg.negative_queue_size).to(device)
            if self.sees else None)
        # Past moments' senses, the readout's negatives (``_readout_senses``), and past next
        # moments, the world model's (``_world_contrast``): one bank each, filled on a generator
        # of their own, so the trainer's random draws are what they were.
        with torch.random.fork_rng(devices=[]):
            self.readout_queues = {stream: NegativeQueue(cfg.model_dim, cfg.negative_queue_size).to(device)
                                   for stream in ("slots", "audio", "text")}
            self.world_queue = NegativeQueue(cfg.model_dim, cfg.negative_queue_size).to(device)

        groups = parameter_groups(self.model, cfg.weight_decay)
        groups[0]["params"] += [
            p for p in self.narrative.parameters() if p.requires_grad and p.ndim > 1
        ]
        groups[1]["params"] += [
            p for p in self.narrative.parameters() if p.requires_grad and p.ndim <= 1
        ]
        trainable = groups[0]["params"] + groups[1]["params"]
        self._group_names = self._name_groups(groups)
        self.optimizer, optimizer_name = build_optimizer(
            groups, cfg.learning_rate, cfg.weight_decay, cfg.use_8bit_optimizer
        )
        # What its state costs per parameter follows this, not the presets' assumption
        # (``brain/growth/budget.py``: the room it has to grow).
        self.optimizer_name = optimizer_name
        self.scheduler = warmup_cosine(
            self.optimizer, cfg.warmup_steps, total_steps, cfg.min_learning_rate_ratio
        )
        self._trainable = trainable

        # fp16 needs loss scaling or gradients underflow to zero and training silently
        # does nothing. bf16 has fp32's exponent range and does not.
        self.amp_dtype = self._pick_amp_dtype()
        self.scaler = torch.amp.GradScaler(
            device.type, enabled=(self.amp_dtype == torch.float16)
        )
        if regions is not None:
            if self.amp_dtype == torch.float16:
                raise RuntimeError(
                    "This GPU has no bf16. A sense trained on another machine would need "
                    "one loss scale shared across machines, which is not built; train "
                    "without --split here.")
            regions.attach(initial_regions, total_steps, steps=0)
        # Say what the state actually costs. build_optimizer falls back silently from
        # bitsandbytes to torchao to plain AdamW, and plain AdamW keeps its moments in the
        # weights' dtype — 9.4 bytes per parameter on bf16 weights against 7.45. The
        # presets are sized for the 8-bit path, so on a machine where no 8-bit backend
        # loads a configuration that fits on paper can overflow in practice.
        # Reporting it is the difference between a puzzling OOM and an obvious one.
        count = sum(p.numel() for p in trainable)
        eight_bit = "8bit" in optimizer_name.lower()
        bytes_each = optimizer_state_bytes(eight_bit, cfg.param_dtype)
        print(
            f"Optimizer: {optimizer_name} · params {count/1e6:.0f}M "
            f"· weights {cfg.param_dtype} · autocast {self.amp_dtype}"
        )
        print(
            f"Training state: {bytes_each:.1f} bytes/param -> "
            f"{count*bytes_each/2**30:.1f} GiB"
            + ("" if eight_bit else
               f"  !! no 8-bit optimizer backend loaded; the presets are sized for "
               f"{optimizer_state_bytes(True, cfg.param_dtype):.1f} bytes/param, so expect "
               f"~{bytes_each / optimizer_state_bytes(True, cfg.param_dtype) - 1:.0%} more state "
               f"than the preset note claims")
        )

        self.steps = 0
        self.drives: Optional[torch.Tensor] = None
        self.metrics: Dict[str, float] = {}
        # Each objective's scale by name (``objective_total``): empty, every one counts as
        # weighted. The step's named objectives, while it optimizes (``_optimize_terms``).
        self.objective_scale: Dict[str, float] = {}
        self.objective_terms: Optional[Dict[str, torch.Tensor]] = None

        # Where each film has got to: stream id -> (next expected chunk, memory,
        # narrative state). This is what lets the being watch a film *as a film* rather
        # than as a bag of sixteen-second clips — the recurrent trace continues across
        # chunks while backpropagation still stops at the chunk boundary.
        self.streams: Dict[str, tuple] = {}
        self.stream_limit = 512
        # >>> continuity: the most chunks a narrative state had been folded over when a
        # window perceived it — how far a conversation may carry one and stay inside what
        # this brain has lived (brain/interface/continuity.py). Bookkeeping only.
        self.narrative_horizon = 0
        self._stream_depths: Dict[str, int] = {}
        self._perceived_depths: list = []
        # <<< continuity

        # What counts as worth remembering, per modality. Running means rather than
        # constants, so the bar rises as the model gets better at each and the store
        # does not fill with material it already understood.
        self._reading_threshold = 0.0
        self._hearing_threshold = 0.0

        # The self-loop's carried state. The interoceptive reading is fed back into the
        # next window's perception, so it persists exactly as the memory trace does.
        self._last_self_state: Optional[torch.Tensor] = None
        self._last_surprise = 0.0
        # The curiosity centre, finally connected to something. It was a pure-Python
        # bookkeeper used only by an autonomy loop whose decide() had no callers; the
        # learning-progress channel it computes now feeds the appraisal that produces
        # affect, which is what the owner meant by "curiosity and feelings centres".
        self.curiosity = Curiosity()
        self.tokenizer = tokenizer_for(cfg)

        # Language borrowed from another model, from the first step. Held outside the
        # Brain: it takes no gradient, is not in the checkpoint, and nothing in the
        # forward pass needs it to exist — so a run can start with a teacher and
        # finish without one.
        # A teacher on this machine for this stretch (a trip's, ``brain/trip.py``): its name in
        # ``HBP_TEACHER_HERE``, never written into the config, so the brain comes home with the
        # teacher it has at home; ``HBP_TEACHER_HERE_GB`` holds it to its share of the machine.
        here = os.environ.get(TEACHER_HERE, "").strip()
        self.teacher = LanguageTeacher.load(
            TeacherSpec(name=here or cfg.teacher, quantize="4bit" if here else cfg.teacher_quantize,
                        temperature=cfg.distillation_temperature,
                        max_resident_gb=float(os.environ.get(TEACHER_HERE_GB) or 0.0) if here
                        else cfg.teacher_max_gb)
        )
        if self.teacher.ready:
            # Identity, not size: two tokenizers of the same size can assign every id to
            # a different token, and distillation would then pull each id toward some
            # other token's probability with nothing to show for it.
            if not self.teacher.agrees_with(self.tokenizer):
                print(
                    f"!! The teacher's vocabulary is not the brain's ({cfg.tokenizer!r}). "
                    f"Token-level distillation is undefined across vocabularies and is "
                    f"DISABLED.\n   Use tokenizer='hf:{cfg.teacher}', or a sub: "
                    f"vocabulary cut from it by scripts/build_vocabulary.py."
                )
            else:
                # What actually loaded, which after a fallback is not what was asked for.
                print(f"Teacher: {self.teacher.describe()} · distilling from step 0")

        self._learning_progress = 0.0
        self.correctness = CorrectnessLog()
        # How often each thing it says of itself has been true, and the felt states it said it
        # in (``_self_report``, ``_crossed``).
        from .selfhood.report import LivedStates, ReportShares

        self.report_shares = ReportShares()
        self.lived_states = LivedStates(seed=int(torch.initial_seed()) % 2**31)
        self.self_model = SelfModel()
        self.narrator = SelfNarrator()
        connectomics.canonical(self)     # connectome: pathways it arrived with go last

    # ------------------------------------------------------------------- self
    def _self_state(self, batch_size: int, dtype) -> torch.Tensor:
        """The interoceptive state to perceive this step, carried from the last one."""
        if self._last_self_state is None or self._last_self_state.shape[0] != batch_size:
            from .selfhood import InteroceptiveState

            return InteroceptiveState().to_tensor(batch_size, self.device, dtype)
        from .selfhood import widen

        # A state carried from before channels were appended gets their neutral values.
        return widen(self._last_self_state).to(self.device, dtype)

    def _recent_surprise(self, batch_size: int) -> torch.Tensor:
        """Last window's world-model error, which is this window's novelty appraisal."""
        return torch.full(
            (batch_size,), self._last_surprise, device=self.device, dtype=torch.float32
        )

    @torch.no_grad()
    def _familiarity(self, current: Dict[str, torch.Tensor]) -> float:
        """See ``brain.memory.episodic.familiarity`` — one definition for life and talk."""
        return familiarity(self.model, current["memory_latent"], self.episodic)

    def _target_modules(self):
        """The modules the EMA copy here mirrors: every one on the path to a workspace
        state, less the senses trained elsewhere (their copy is kept where they are)."""
        split = set(self.regions.order) if self.regions is not None else set()
        return tuple(name for name in TARGET_MODULES if name not in split
                     and getattr(self.model, name, None) is not None)

    def _name_groups(self, groups):
        """Each optimizer group's parameters by name — how a checkpoint is assembled
        from, and split between, a core and the senses trained elsewhere."""
        names = {id(p): n for n, p in self.model.named_parameters()}
        names.update({id(p): f"narrative.{n}" for n, p in self.narrative.named_parameters()})
        return [[names[id(p)] for p in group["params"]] for group in groups]

    def _remote(self) -> tuple:
        return self.regions.names() if self.regions is not None else ()

    def _pick_amp_dtype(self) -> torch.dtype:
        if self.device.type != "cuda":
            return torch.float32
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16

    # ------------------------------------------------------------ housekeeping
    def _telemetry(self, batch_size: int) -> torch.Tensor:
        """Interoceptive channels.

        Derived from simulated age, not wall-clock or GPU allocator state: feeding real
        time and VRAM usage into the brainstem made runs unreproducible and made a
        checkpoint behave differently on different hardware.
        """
        telemetry = torch.zeros(batch_size, self.cfg.telemetry_dim, device=self.device)
        phase = self.curriculum.age_years * 365.2425
        telemetry[:, 0] = math.sin(2 * math.pi * phase)  # circadian, in simulated time
        telemetry[:, 1] = math.cos(2 * math.pi * phase)
        telemetry[:, 2] = self.curriculum.age_fraction
        return telemetry

    def _drives_for(self, batch_size: int) -> torch.Tensor:
        if self.drives is None or self.drives.shape[0] != batch_size:
            self.drives = torch.zeros(batch_size, self.cfg.drive_dim, device=self.device)
            self.drives[:, 1] = 0.5
        return self.drives

    def _context(self, batch_size: int):
        age = torch.full((batch_size, 1), self.curriculum.age_fraction, device=self.device)
        return self._telemetry(batch_size), self._drives_for(batch_size), age

    @torch.no_grad()
    def _target_workspace(self, window: Optional[int] = None, **kwargs) -> torch.Tensor:
        """Workspace latent from the EMA copy — the world model's prediction target.

        A sense trained elsewhere keeps its EMA copy there and sends its target tokens
        for ``window``; they are asked for in the order the senses run here.
        """
        remote = self._remote()
        regions = self.target
        features = kwargs.get("features")
        slots = acoustic = None      # a sense it was made without has no target tokens
        if not self.sees:
            pass
        elif self.borrowed:
            # The EMA copy of the trainable parts, on the same frozen features.
            seen = features["vision"]
            bridge = getattr(self.model, "vision_bridge", None)       # senses: as the brain sees it
            slots = sense_tokens.vision_target_tokens(regions["visual_cortex"](
                features=bridge.bridge(seen) if bridge is not None else seen, decode=False))["slots_last"]
        elif VISION in remote:
            slots = self.regions.target(window, VISION)["slots_last"]
        else:
            slots = sense_tokens.vision_target_tokens(
                regions["visual_cortex"](kwargs["video"], decode=False))["slots_last"]
        if not self.hears:
            pass
        elif self.borrowed:
            acoustic = sense_tokens.hearing_target_tokens(regions["auditory_cortex"](
                None, mask_input=False, features=features["hearing"]))
        elif HEARING in remote:
            acoustic = self.regions.target(window, HEARING)
        else:
            acoustic = sense_tokens.hearing_target_tokens(
                regions["auditory_cortex"](kwargs["audio"], mask_input=False))
        gate = kwargs["language_gate"]
        if float(gate.reshape(-1)[0]) > 0.0:
            language = regions["language_cortex"](kwargs["text"])
            text_tokens = language["tokens"] * gate.reshape(-1, 1, 1)
            text_padding = language["padding_mask"]
        else:
            shape = (kwargs["text"].shape[0], kwargs["text"].shape[1], self.cfg.model_dim)
            like = slots if slots is not None else (
                acoustic["frames"] if acoustic is not None else None)
            text_tokens = torch.zeros(shape, device=self.device,
                                      dtype=self.cfg.torch_dtype if like is None else like.dtype)
            text_padding = torch.zeros(shape[:2], dtype=torch.bool, device=self.device)
        return regions["prefrontal_cortex"](
            slots=slots,
            audio_frames=None if acoustic is None else acoustic["frames"],
            text_tokens=text_tokens,
            sensor=regions["thalamus"](kwargs["sensors"]),
            brainstem=regions["brainstem"](
                kwargs["telemetry"], kwargs["drives"], kwargs["age_fraction"]
            ),
            memory_tokens=None,
            audio_padding=None if acoustic is None else acoustic["padding_mask"],
            text_padding=text_padding,
            **embodied.target_tokens(regions, kwargs.get("world")),   # embodiment
        )["latent"]

    def _world_moment(self, window: int, video, audio, text, sensors, telemetry, age, window_drives,
                      perceive_text: float, features, batch, dtype) -> torch.Tensor:
        """The moment ``window`` as the world model is trained to predict it: as the EMA copy
        perceives it under the drives it was perceived under (no graph). Every window's: the one
        before is what the trace of the place takes in and the next is predicted from
        (``Cerebellum.place``)."""
        batch_size = text.shape[0]
        return self._target_workspace(
            window=window,
            video=None if video is None else video[:, window].to(dtype),
            audio=None if audio is None else audio[:, window].to(dtype),
            text=text[:, window],
            sensors=sensors[:, window].to(dtype),
            telemetry=telemetry.to(dtype),
            drives=window_drives[window].to(dtype),
            age_fraction=age.to(dtype),
            language_gate=torch.full((batch_size, 1), perceive_text, device=self.device, dtype=dtype),
            features=sources.window(features, window),
            **embodied.window(batch, window, self.device),    # embodiment
        )

    def objective_total(self, terms: Dict[str, torch.Tensor]) -> torch.Tensor:
        """The loss a step optimizes: its named, weighted objectives summed, each times its
        ``objective_scale`` (1 unless set: the objective audit's fork-run ablation sets one to 0,
        ``brain/eval/objectives.py``). ``"*"`` in it scales every objective it does not name."""
        scale = self.objective_scale
        default = scale.get("*")
        total = None
        for name, value in terms.items():
            factor = scale[name] if name in scale else default
            weighted = value * float(factor) if factor is not None else value
            total = weighted if total is None else total + weighted
        if total is None:
            return torch.zeros((), device=self.device)
        return total

    def _optimize_terms(self, loss: torch.Tensor, terms: Dict[str, torch.Tensor]) -> float:
        """``_optimize``, with the step's named objectives (``objective_terms``) held while it
        runs, for whatever watches the step (the objective audit wraps ``_optimize``)."""
        self.objective_terms = terms
        try:
            return self._optimize(loss)
        finally:
            self.objective_terms = None

    def _optimize(self, loss: torch.Tensor) -> float:
        """Backpropagate ``loss`` and take one optimizer step: the gradients unscaled, clipped to
        ``grad_clip``, stepped, the learning rate scheduled, the slow target moved toward the brain and
        the step counted. Returns the gradient norm before clipping. Senses on other machines and a
        pipelined workspace have their own versions."""
        if self.regions is not None:
            return self._optimize_split(loss)
        if getattr(self, "core_pipeline", None) is not None:
            return self._optimize_pipelined(loss)
        if not loss.requires_grad and getattr(self, "frozen", None) is not None:
            # Only the smallest useful part trains tonight (brain/growth/frozen.py) and nothing of it
            # is in this step: nothing to learn here, and nothing counted (the night says so).
            return 0.0
        self.optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        # Unscale before clipping, or the clip threshold is applied to scaled gradients
        # and means nothing.
        self.scaler.unscale_(self.optimizer)
        norm = torch.nn.utils.clip_grad_norm_(self._trainable, self.cfg.grad_clip)
        scale = self.scaler.get_scale() if self.scaler.is_enabled() else None
        self.scaler.step(self.optimizer)
        self.scaler.update()
        if scale is not None and self.scaler.get_scale() < scale:
            # fp16 loss scaling found the gradients overflowed and skipped the step (and
            # lowered its scale): nothing was learned, so the schedule, the slow copy and
            # the count of steps stay where they are.
            return float(norm)
        self._shrink_correction()
        self.scheduler.step()
        self.target.update(self.model)
        self.steps += 1
        return float(norm)

    @torch.no_grad()
    def _shrink_correction(self) -> None:
        """The cerebellum's correction on the trace of the place (its forward model's residual blocks
        and head, weights and biases) shrinks toward nothing after each step, ``Cerebellum.DECAY``
        times this step's learning rate beyond the optimizer's own decay (decoupled, as AdamW's):
        ridge's shrinkage (Hoerl & Kennard 1970), so it keeps what the error asks of it step after
        step and not what fitted the rooms it lived in (docs/training.md, round six)."""
        cerebellum = getattr(self.model, "cerebellum", None)
        if cerebellum is None or not float(getattr(cerebellum, "DECAY", 0.0)):
            return
        rate = min(float(self.optimizer.param_groups[0]["lr"]) * float(cerebellum.DECAY), 1.0)
        resting = getattr(self, "frozen", None) is not None     # a partial night: frozen ones stay as they are
        for parameter in cerebellum.correction_parameters():
            if resting and not parameter.requires_grad:
                continue
            parameter.mul_(1.0 - rate)

    def _optimize_split(self, loss: Optional[torch.Tensor],
                        elsewhere: Optional[Dict[str, float]] = None) -> float:
        """``_optimize`` with senses trained elsewhere: the same global clip — the norm
        over the core's gradients and every sense's together — and one step everywhere.

        The core's backward streams each token gradient to its sense as it is computed
        (``RegionSet.tie``/hooks); ``finish_backward`` waits for the senses' own
        backward and their squared norms. ``elsewhere`` is those norms when the sense
        did the whole step itself (a speech step on hearing).
        """
        from .regionparallel.runner import squared_norm

        self.optimizer.zero_grad(set_to_none=True)
        if loss is not None:
            self.regions.tie(loss).backward()
        norms = dict(elsewhere or {})
        if loss is not None:
            norms.update(self.regions.finish_backward())
        total = math.sqrt(squared_norm(self._trainable) + sum(norms.values()))
        coefficient = self.cfg.grad_clip / (total + 1e-6)
        if coefficient < 1.0:
            for param in self._trainable:
                if param.grad is not None:
                    param.grad.mul_(coefficient)
        self.optimizer.step()
        self._shrink_correction()
        self.scheduler.step()
        self.target.update(self.model)
        self.steps += 1
        self.regions.step(min(coefficient, 1.0), self.steps)
        return total

    def _optimize_pipelined(self, loss: torch.Tensor) -> float:
        """``_optimize`` with the workspace's later layers on core shards
        (``brain/regionparallel/pipeline.py``): the same global clip — the norm over this
        machine's gradients and every shard's — and one step everywhere, with this
        step's learning rates and the slow copy's momentum."""
        from .regionparallel.pipeline import clip_coefficient, squared_norm

        pipeline = self.core_pipeline
        self.optimizer.zero_grad(set_to_none=True)
        if pipeline.dirty:
            # A pass since the last step asked for some gradients only (a moments step,
            # a probe) and reached the shards: theirs are not this step's.
            pipeline.zero_grad()
        loss.backward()
        total = math.sqrt(squared_norm(self._trainable) + pipeline.squared_norm())
        coefficient = clip_coefficient(self.cfg.grad_clip, total)
        if coefficient < 1.0:
            for param in self._trainable:
                if param.grad is not None:
                    param.grad.mul_(coefficient)
        rates = [group["lr"] for group in self.optimizer.param_groups]
        self.optimizer.step()
        self._shrink_correction()
        self.scheduler.step()
        self.target.update(self.model)
        self.steps += 1
        pipeline.step(coefficient, rates, self.target.momentum)
        return total

    # -------------------------------------------------------------- parts held elsewhere
    def hold_elsewhere(self):
        """An undo point for what this trainer holds on other machines (the workspace's
        later layers on core shards, ``brain/regionparallel/pipeline.py``): None when
        everything is here. The night's undo points (``brain/agency/sleep.py``) take one
        beside their own, so a round that is undone is undone there too."""
        pipeline = getattr(self, "core_pipeline", None)
        return pipeline.hold() if pipeline is not None and (pipeline.installed or getattr(pipeline, "parts", None)) \
            else None

    def restore_elsewhere(self, point) -> None:
        """Put back what is held on other machines to an undo point from ``hold_elsewhere`` (None:
        nothing)."""
        pipeline = getattr(self, "core_pipeline", None)
        if point is not None and pipeline is not None and (pipeline.installed or getattr(pipeline, "parts", None)):
            pipeline.restore(point)

    def _autocast(self):
        return torch.autocast(
            device_type=self.device.type,
            dtype=self.amp_dtype,
            enabled=self.device.type == "cuda",
        )

    # -------------------------------------------------------------- dispatch
    def step(self, source: str, batch: Dict[str, object]) -> Dict[str, float]:
        """One training step on a batch from corpus ``source`` (media, text, speech, or a world's lived
        moments). Afterwards the being ages by the experience the batch holds and the connectome may
        form or prune pathways. Returns the step's metrics with its source, age, stage, learning rate
        and step count."""
        handler = {
            "media": self.media_step,
            "text": self.text_step,
            "speech": self.speech_step,
            "world": self.media_step,   # embodiment: lived moments in a world, plus acting
        }.get(source)
        if handler is None:
            raise ValueError(f"no training step for corpus {source!r}")
        # Into training mode, where any part is not in it already (nearly always every part
        # is, step after step: setting it again walked the whole brain for nothing).
        if not _all_training(self.model):
            self.model.train()
        began, self._taught = time.monotonic(), False
        # A share of media steps with every dropout off, so the introspective head learns
        # partly from passes like a conversation's (``Config.introspection_dropout_free``).
        quiet = (dropout_free(self.model) if handler == self.media_step
                 and dropout_free_step(self.cfg, self.steps) else nullcontext())
        with quiet:
            if source == "media" and self.media_rows is not None:
                metrics = self._in_parts(handler, batch)
            else:
                metrics = self._attempt(handler, batch)
        observe = getattr(getattr(self.teacher, "core", None), "observe_step", None)
        if observe is not None:        # the night teacher's governor (brain/night_teacher.py): this step's time
            observe(source, time.monotonic() - began, self._taught)
        # Age advances on everything experienced, not on film alone. Only media_step
        # used to report, so a reading-stage diet — where film is 15-25% of steps —
        # aged the being four to six times slower than intended, and the hours it
        # spent reading and listening counted as no experience at all.
        self.curriculum.observe(experience_seconds(source, batch, self.cfg))
        connectomics.tick(self)          # connectome: forms and prunes every connect_every
        metrics.update(
            {
                "source": source,
                "age_years": self.curriculum.age_years,
                "stage": self.curriculum.stage.name,
                "lr": self.scheduler.get_last_lr()[0],
                "steps": self.steps,
            }
        )
        self.metrics = metrics
        return metrics

    def _attempt(self, handler, batch) -> Dict[str, float]:
        """One step; with senses trained elsewhere, a sense that vanishes mid-step
        abandons the step everywhere and it is taken again once the sense is back (or
        once it trains here, with ``--fallback-local``) — never without it."""
        if self.regions is None:
            return self._halving(handler, batch) if handler == self.media_step else handler(batch)
        from .regionparallel.handles import RegionLost

        while True:
            saved = self._life_snapshot()
            try:
                return handler(batch)
            except RegionLost as lost:
                self.optimizer.zero_grad(set_to_none=True)
                self._restore_life(saved)
                state = self.regions.recover(lost)
                if state is not None:
                    self._adopt_local(lost.region, state)
                    if self.media_rows is not None and handler == self.media_step:
                        return self._in_parts(handler, batch)

    def _halving(self, handler, batch) -> Dict[str, float]:
        """One media (or lived) step; where it runs out of memory (an old card's, by night: its
        rows were tuned at the start, and a night's activations vary), the same rows trained as
        two steps of half as many, and those halved again down to one row, with the being's state
        as it was before the failed attempt (``_life_snapshot``): a step's training is never lost
        to a size the machine could not hold. One row that does not fit fails as before, and so
        does every size where ``halve_when_full`` is False (a measurement of what fits:
        ``brain/growth/speed.py``)."""
        rows = int(batch["text"].shape[0]) if torch.is_tensor(batch.get("text")) else 1
        halving = rows > 1 and getattr(self, "halve_when_full", True)
        saved = self._life_snapshot() if halving else None
        if saved is not None:                            # its draws too: the halves draw as it did
            saved["random"] = (torch.get_rng_state(),
                               torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
        try:
            return handler(batch)
        except RuntimeError as error:                    # torch.OutOfMemoryError is one
            if saved is None or not out_of_memory(error):
                raise
            print(f"[train] a step of {rows} rows ran out of memory; it trains as {rows // 2} rows "
                  f"then {rows - rows // 2}")
        self.optimizer.zero_grad(set_to_none=True)
        self._restore_life(saved)
        cpu, cards = saved["random"]
        torch.set_rng_state(cpu)
        if cards is not None:
            torch.cuda.set_rng_state_all(cards)
            torch.cuda.empty_cache()
        from .regionparallel.corpus import rows_of

        half = rows // 2
        first = self._halving(handler, rows_of(batch, 0, half))
        second = self._halving(handler, rows_of(batch, half, rows))
        return {key: (first[key] * half + value * (rows - half)) / rows
                if isinstance(value, (int, float)) and not isinstance(value, bool)
                and isinstance(first.get(key), (int, float)) and not isinstance(first.get(key), bool)
                else value for key, value in second.items()}

    def _in_parts(self, handler, batch) -> Dict[str, float]:
        """A media batch in steps of ``media_rows`` rows: a sense moved back to this
        machine costs it the memory it took elsewhere, so the step is smaller."""
        from .regionparallel.corpus import rows_of

        rows = int(batch["text"].shape[0])
        metrics: Dict[str, float] = {}
        for start in range(0, rows, self.media_rows):
            metrics = self._attempt(handler, rows_of(batch, start, start + self.media_rows))
        return metrics

    def _life_snapshot(self) -> dict:
        """What a media step changes before its optimizer step, so an abandoned step
        leaves the being as it was."""
        import copy

        system = self.model.self_system
        return {
            "buffers": {k: v.detach().clone() for k, v in system.named_buffers()},
            # and the running scales a forward pass moves while training (``RunningStandardiser``:
            # the striatum's of the words it hears, the introspection's)
            "scales": {name: {k: v.detach().clone() for k, v in module.named_buffers()}
                       for name, module in self._running_scales()},
            "self_system": copy.deepcopy(system.state()),
            "last_appraisal": getattr(system, "_last_appraisal", None),
            "correctness": copy.deepcopy(self.correctness.state()),
            "competence": copy.deepcopy(self.self_model.competence),
        }

    def _running_scales(self):
        """``(name, module)`` for every ``RunningStandardiser`` in the brain: its running mean and
        spread move in every forward pass while training."""
        from .selfhood.introspection import RunningStandardiser

        return [(name, module) for name, module in self.model.named_modules()
                if isinstance(module, RunningStandardiser)]

    def _restore_life(self, saved: dict) -> None:
        """Put back what ``_life_snapshot`` saved: the being as it was before an abandoned step."""
        system = self.model.self_system
        for name, value in system.named_buffers():
            if name in saved["buffers"]:
                value.copy_(saved["buffers"][name])
        system.load_state(saved["self_system"])
        system._last_appraisal = saved["last_appraisal"]
        scales = saved.get("scales", {})
        for name, module in self._running_scales():
            for key, value in module.named_buffers():
                if key in scales.get(name, {}):
                    value.copy_(scales[name][key])
        self.correctness.load_state(saved["correctness"])
        self.self_model.competence = saved["competence"]

    def _adopt_local(self, region: str, state: dict) -> None:
        """``--fallback-local``: train ``region`` on this machine again, from ``state``.

        Its module returns to the Brain, its EMA copy to the target, and the optimizer
        is rebuilt over the whole brain with every parameter's moments carried over —
        the core's from the running optimizer, the sense's from ``state``. Media steps
        shrink to ``fallback_rows`` (the regions set says how many) so the memory the
        sense used elsewhere fits here.
        """
        from .regionparallel import assemble
        from .regionparallel.runner import build_region

        module = build_region(region, self.cfg).to(device=self.device, dtype=self.cfg.torch_dtype)
        module.load_state_dict(state["module"])
        setattr(self.model, region, module)
        replica = build_region(region, self.cfg).to(device=self.device, dtype=self.cfg.torch_dtype)
        prefix = f"modules_.{region}."
        replica.load_state_dict({k[len(prefix):]: v for k, v in state["target"].items()
                                 if k.startswith(prefix)})
        for param in replica.parameters():
            param.requires_grad_(False)
        self.target.modules_[region] = replica
        self.target.module_names = tuple(sorted(set(self.target.module_names) | {region},
                                                key=TARGET_MODULES.index))

        core_state = self.optimizer.state_dict()
        scheduler_state = self.scheduler.state_dict()
        groups = parameter_groups(self.model, self.cfg.weight_decay)
        groups[0]["params"] += [p for p in self.narrative.parameters() if p.requires_grad and p.ndim > 1]
        groups[1]["params"] += [p for p in self.narrative.parameters() if p.requires_grad and p.ndim <= 1]
        names = self._name_groups(groups)
        self.optimizer, _ = build_optimizer(
            groups, self.cfg.learning_rate, self.cfg.weight_decay, self.cfg.use_8bit_optimizer)
        merged = assemble.merge_optimizer_states(
            [(self._group_names, core_state)]
            + ([(state["optimizer_names"], state["optimizer"])] if state.get("optimizer") else []),
            names)
        self.optimizer.load_state_dict(merged)
        drop_mismatched_moments(self.optimizer)          # the host's backend may not be this one's
        self._group_names = names
        self._trainable = groups[0]["params"] + groups[1]["params"]
        self.scheduler = warmup_cosine(
            self.optimizer, self.cfg.warmup_steps, self.total_steps, self.cfg.min_learning_rate_ratio)
        self.scheduler.load_state_dict(scheduler_state)
        if not self.regions.names():
            self.regions = None
        self.media_rows = self._fallback_rows(region)

    #: Media rows per step once a sense has come back to this machine: an int, a
    #: callable of the sense, or None for half the batch (``train.py`` sets it from
    #: the placement's estimate of what the sense costs here).
    fallback_rows = None

    def _fallback_rows(self, region: str) -> int:
        rows = self.fallback_rows(region) if callable(self.fallback_rows) else self.fallback_rows
        if not rows:
            rows = max(1, int(getattr(self, "_last_media_rows", 2)) // 2)
        if self.media_rows is not None:
            rows = min(rows, self.media_rows)
        return max(1, int(rows))

    # --------------------------------------------------------- film continuity
    def _resume_streams(self, batch: Dict[str, object], batch_size: int, dtype):
        """Pick up each film where this batch's samples left off.

        A batch mixes chunks from several films, and workers interleave, so continuity
        is keyed by stream id rather than by batch position. A sample whose chunk is the
        one we expect next inherits the stored trace; anything else starts fresh, which
        covers a new film, a re-watch, and chunks arriving out of order.
        """
        memory = self.model.initial_memory(batch_size, self.device).to(dtype)
        narrative = self.narrative.initial_state(batch_size, self.device).to(dtype)
        resumed = 0
        self._perceived_depths = [0] * batch_size                     # continuity

        streams, chunks = batch.get("stream"), batch.get("chunk")
        if streams is None or chunks is None:
            return memory, narrative, resumed

        for row in range(batch_size):
            key = streams[row] if isinstance(streams, (list, tuple)) else str(streams)
            stored = self.streams.get(key)
            if stored is None:
                continue
            expected, saved_memory, saved_narrative = stored[:3]
            if int(chunks[row]) != expected:
                continue
            memory[row] = saved_memory.to(self.device, dtype)
            narrative[row] = saved_narrative.to(self.device, dtype)
            resumed += 1
            # >>> continuity
            self._perceived_depths[row] = self._stream_depths.get(key, 1)
            self.narrative_horizon = max(self.narrative_horizon, self._perceived_depths[row])
            # <<< continuity
        return memory, narrative, resumed

    def _resumed_places(self, batch: Dict[str, object], batch_size: int
                        ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """The trace of the place each row's stream left off with (``Cerebellum.place``: the trace
        and how many moments it has seen), where it continues as ``_resume_streams`` has it; a row
        that starts fresh starts a new place. ``(None, None)`` when no row continues."""
        streams, chunks = batch.get("stream"), batch.get("chunk")
        if streams is None or chunks is None:
            return None, None
        cerebellum = self.model.cerebellum
        dim = int(cerebellum.usual.shape[0])
        trace = cerebellum.usual.detach().float().to(self.device).unsqueeze(0).repeat(batch_size, 1)
        seen = torch.full((batch_size, 1), PLACE_PRIOR, device=self.device)
        found = False
        for row in range(batch_size):
            key = streams[row] if isinstance(streams, (list, tuple)) else str(streams)
            stored = self.streams.get(key)
            if stored is None or len(stored) < 4 or stored[3] is None or int(chunks[row]) != stored[0]:
                continue
            kept, count = stored[3]
            if kept.shape[-1] != dim:
                continue
            trace[row] = kept.to(self.device, torch.float32)
            seen[row] = count.to(self.device, torch.float32).reshape(1)
            found = True
        return (trace, seen) if found else (None, None)

    @torch.no_grad()
    def _remember_streams(self, batch, memory, narrative, length: int,
                          place: Optional[Tuple[torch.Tensor, torch.Tensor]] = None) -> None:
        """Store the detached trace so the next chunk of each film continues from it (and the trace
        of the place, ``place``: ``Cerebellum.place``'s)."""
        streams, chunks = batch.get("stream"), batch.get("chunk")
        if streams is None or chunks is None:
            return
        for row in range(memory.shape[0]):
            key = streams[row] if isinstance(streams, (list, tuple)) else str(streams)
            # Taken out and put back, so the dict's order is the order films were last
            # watched in, and the eviction below drops the ones the loader moved on from
            # (an update in place would keep a film where it was first seen).
            self.streams.pop(key, None)
            here = None
            if place is not None and place[0] is not None and row < place[0].shape[0]:
                here = (place[0][row].detach().float().cpu(), place[1][row].detach().float().cpu())
            self.streams[key] = (
                int(chunks[row]) + 1,
                memory[row].detach().cpu(),
                narrative[row].detach().cpu(),
                here,
            )
            perceived = self._perceived_depths                          # continuity
            self._stream_depths[key] = (perceived[row] if row < len(perceived) else 0) + 1
        # Films the loader has moved on from would otherwise accumulate forever.
        if len(self.streams) > self.stream_limit:
            for key in list(self.streams)[: len(self.streams) - self.stream_limit]:
                del self.streams[key]
                self._stream_depths.pop(key, None)                     # continuity

    # ------------------------------------------------ senses trained elsewhere
    def _encode_split(self, window: int, **inputs) -> Dict[str, torch.Tensor]:
        """``Brain.encode`` for one window when senses are trained elsewhere.

        The context goes to them detached; a sense still trained here runs on the whole
        batch with the context as it is (its gradient path intact), in the order the
        single-machine encode runs them. Then the batch is encoded a micro-batch at a
        time as each one's tokens arrive — while the sense computes the next.
        """
        regions = self.regions
        remote = regions.names()
        context = self.model.top_down_context(
            inputs["memory"], inputs["narrative"], inputs["affect_gain"])
        # >>> connectome: pathways into the senses' context reach them here too
        if getattr(self.model, "connectome", None) is not None and context is not None \
                and inputs.get("previous"):
            added = self.model.connectome.afferent(inputs["previous"]).get("senses")
            context = context if added is None else context + added.to(context.dtype)
        # <<< connectome
        regions.send_contexts(window, context)
        batch_size = inputs["text"].shape[0]
        here: Dict[str, dict] = {}
        here_tokens: Dict[str, dict] = {}
        parts = []
        # Every running scale (``RunningStandardiser``) scales each micro-batch by what it knew
        # before the step and takes the whole batch in once, after the last: as on one machine.
        with ExitStack() as held:
            for _, module in self._running_scales():
                held.enter_context(module.held())
            for micro, (start, end) in enumerate(regions.partition):
                given: Dict[str, dict] = {}
                for region in sense_tokens.SENSES:
                    if getattr(self.model, region, None) is None:
                        given[region] = None           # made without it: no tokens at all
                        continue
                    if region in remote:
                        given[region] = regions.tokens(window, micro, region)
                        continue
                    if micro == 0:
                        if region == VISION:
                            output = self.model.visual_cortex(
                                inputs["video"], decode=inputs.get("decode_visual", True),
                                modulation=context)
                        else:
                            output = self.model.auditory_cortex(
                                inputs["audio"], lengths=inputs.get("audio_lengths"),
                                mask_input=inputs.get("mask_audio", True), modulation=context)
                        here[region] = output
                        here_tokens[region] = sense_tokens.tokens(region, output)
                    whole = (start, end) == (0, batch_size)
                    given[region] = {k: (v if whole or v is None else v[start:end])
                                     for k, v in here_tokens[region].items()}
                whole = (start, end) == (0, batch_size)
                sliced = {
                    key: (value if whole or key == "episodic_store" or not torch.is_tensor(value)
                          else value[start:end])
                    for key, value in inputs.items() if key not in ("video", "audio")
                }
                if not whole and sliced.get("previous"):                     # connectome
                    sliced["previous"] = {k: v[start:end] for k, v in sliced["previous"].items()}
                parts.append(self.model.encode(video=None, audio=None, **sliced,
                                               seen=given[VISION], heard=given[HEARING]))
        from .regionparallel.runner import merge_rows

        current = merge_rows(parts)
        if len(parts) > 1 and parts[0].get("sources"):                   # connectome
            current["sources"] = {k: torch.cat([part["sources"][k] for part in parts])
                                  for k in parts[0]["sources"]}
        if VISION in here:
            visual = here[VISION]
            current.update(object_slots=visual["slots"], identity=visual["identity"],
                           patch_attention=visual["patch_attention"])
            if "reconstruction" in visual:
                current.update(visual_reconstruction=visual["reconstruction"],
                               decoder_masks=visual["decoder_masks"],
                               decoded_frames=visual["decoded_frames"])
        if HEARING in here:
            acoustic = here[HEARING]
            current["mel"] = acoustic["mel"]
            if "mel_reconstruction" in acoustic:
                current.update(mel_reconstruction=acoustic["mel_reconstruction"],
                               mel_mask=acoustic["mel_mask"])
        return current

    def _sense_objectives(self, index: int, current: Dict[str, torch.Tensor],
                          video: Optional[torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Each sense's own objectives for window ``index`` — computed here for a sense
        that runs here, received as values from one that runs elsewhere."""
        remote = self._remote()
        out: Dict[str, torch.Tensor] = {}
        if self.borrowed:
            from .regions.borrowed import masked_feature_loss

            if self.sees:
                out.update(sense_tokens.borrowed_vision_objectives(
                    current["visual_reconstruction"], current["visual_target"],
                    current["decoder_masks"], current["identity"]))
            if self.hears:
                out["audio_recon"] = masked_feature_loss(
                    current["audio_reconstruction"], current["audio_target"],
                    current["audio_mask"], current.get("audio_padding"))
            return out
        if not self.sees:
            pass
        elif VISION in remote:
            out.update(self.regions.objectives(index, VISION))
        else:
            out.update(sense_tokens.vision_objectives(
                current["visual_reconstruction"], current["decoded_frames"],
                current["decoder_masks"], current["identity"],
                video[:, index].to(self.cfg.torch_dtype)))
        if not self.hears:
            pass
        elif HEARING in remote:
            out.update(self.regions.objectives(index, HEARING))
        else:
            out.update(sense_tokens.hearing_objectives(
                current["mel_reconstruction"], current["mel"], current["mel_mask"]))
        return out

    # ------------------------------------------------------- borrowed senses
    def begin_life(self) -> Optional[int]:
        """A NEW brain's first moment (no checkpoint to continue): with borrowed senses,
        reading begins from the teacher's lexicon where the vocabularies agree. The rows
        stay trainable — the being's own from here on — and the EMA copy starts from
        the same rows; nothing of the teacher's table is kept. Never called on a brain
        that has lived: its lexicon is what it learned."""
        # >>> donor: a brain that inherits language takes its donor's layers now — the
        # lexicon with them — and the EMA copy starts from the same weights.
        from .regions import donor

        if donor.enabled(self.cfg):
            inherited = donor.graft(self.model, self.cfg)
            with torch.no_grad():
                for name in ("language_cortex", "prefrontal_cortex"):
                    if name in self.target:
                        self.target[name].load_state_dict(getattr(self.model, name).state_dict())
            return inherited.get("lexicon_rows")
        # <<< donor
        if not (self.borrowed and getattr(self.cfg, "lexicon_from_teacher", True)):
            return None
        from .regions.lexicon import borrow_lexicon

        count = borrow_lexicon(self.model, self.cfg, self.teacher)
        if count and "language_cortex" in self.target:
            with torch.no_grad():
                self.target["language_cortex"].embedding.weight.copy_(
                    self.model.language_cortex.embedding.weight)
        return count

    def _require_features(self):
        if self.sense_features is None:
            raise RuntimeError(
                "This brain's senses are borrowed (senses='pretrained'): their frozen "
                "encoders run on the feature hosts. Start them and pass --feature-hosts, "
                "or --encode-on-coordinator to run DINOv2 and Whisper on this machine.")
        return self.sense_features

    def _media_features(self, batch: Dict[str, object]):
        """A media batch's frozen features on this device: already collected (the
        batch carries them), asked for ahead (``lookahead``'s ticket), or asked for
        now. A borrowed sense is never trained without its features: with no host
        serving an encoder this waits, and says it is paused."""
        given = batch.get("features") if isinstance(batch, dict) else None
        ticket = batch.pop("feature_ticket", None) if isinstance(batch, dict) else None
        source = self._require_features()
        if given is None and isinstance(batch, dict) and batch.get("world") is not None:
            given = self._world_features(source, batch)                  # embodiment
        if given is None:
            given = source.collect(ticket) if ticket is not None else source.media(batch)
        record = getattr(source, "digests", None)
        if record is not None:
            for name, digest in record().items():
                self._sense_digests.setdefault(name, digest)
        return sources.to_device(given, self.device, self.cfg.torch_dtype)

    def _world_features(self, source, batch: Dict[str, object], chunk: int = 64):
        """>>> embodiment: a stretch lived in a world (a day relived at night) names no
        corpus window a host could read: its frames — and its sound — go to the feature
        hosts as raw input, as a camera's do, and come back as features ``[B, L, ...]``.
        Never encoded here unless the owner's ``--encode-on-coordinator`` made the
        source this machine. (A stretch lived accelerated carries its features already:
        ``Life`` keeps those it perceived with.)"""
        out: Dict[str, Dict[str, torch.Tensor]] = {}
        for modality, key, wanted in (("vision", "video", self.sees), ("hearing", "audio", self.hears)):
            raw = batch.get(key) if wanted else None
            if raw is None or not torch.is_tensor(raw) or raw.numel() == 0:
                continue
            rows, length = raw.shape[:2]
            flat = raw.reshape(rows * length, *raw.shape[2:])
            parts = [source.encode(modality, flat[i:i + chunk], wait=True)
                     for i in range(0, flat.shape[0], chunk)]
            out[modality] = {name: torch.cat([p[name] for p in parts]).reshape(
                rows, length, *parts[0][name].shape[1:]) for name in parts[0]}
        speaker = self._world_speaker(source, batch, chunk)
        if speaker is not None:
            out["speaker"] = speaker
        return out

    def _world_speaker(self, source, batch: Dict[str, object], chunk: int = 64):
        """Who is speaking in each window of a stretch lived in a world (round eight): the frozen
        speaker model's embedding of its sound, ``{"embedding": [B, L, W]}``, where the feature
        source serves the speaker model and the brain hears through a ``voice`` pathway
        (``BorrowedAuditoryCortex.voice``); None otherwise (it then hears as before)."""
        from .regions.frozen import SPEAKER

        raw = batch.get("audio") if self.hears else None
        available = getattr(source, "available", None)
        if raw is None or not torch.is_tensor(raw) or raw.numel() == 0 \
                or getattr(getattr(self.model, "auditory_cortex", None), "voice", None) is None \
                or available is None or not available(SPEAKER):
            return None
        rows, length = raw.shape[:2]
        flat = raw.reshape(rows * length, -1)
        parts = [source.encode(SPEAKER, flat[i:i + chunk], wait=True) for i in range(0, flat.shape[0], chunk)]
        if any(p is None for p in parts):
            return None
        embedding = torch.cat([p["embedding"] for p in parts])
        return {"embedding": embedding.reshape(rows, length, *embedding.shape[1:])}
    # <<< embodiment

    def senses_record(self) -> dict:
        """What a checkpoint keeps of the senses: which kind, and for borrowed ones the
        frozen encoders' specs and fingerprints — never their weights."""
        if not self.borrowed:
            return {"mode": "grown"}
        from .regions.frozen import specs_for

        digests = dict(self._sense_digests)
        if self.sense_features is not None:
            digests.update({k: v for k, v in self.sense_features.digests().items() if v})
        return {"mode": "pretrained",
                "encoders": {name: {"spec": spec, "digest": digests.get(name)}
                             for name, spec in specs_for(self.cfg).items()}}

    # ---------------------------------------------------------- introspection
    def _planting(self, batch_size: int, window: int) -> Optional[Planting]:
        """This window's perturbations, row by row — None when the rate is 0.

        Drawn from a generator of their own, seeded by the step and the window, so they
        consume nothing of the global stream that dropout and the senses' masks draw
        from (a brain trained with introspection off sees exactly the same randomness
        otherwise), and a resumed run does not repeat the last run's pattern.
        """
        rate = float(getattr(self.cfg, "introspection_rate", 0.0))
        if rate <= 0.0:
            return None
        generator = torch.Generator().manual_seed(
            (1_000_003 * (self.steps + 1) + 7_919 * window) % 2**63)
        # Only into the streams this brain has: the label is an index into them, and
        # the head has one output for each.
        return Planting.draw(
            batch_size, rate, self.cfg.introspection_kinds,
            (self.cfg.introspection_strength_min, self.cfg.introspection_strength_max),
            generator, streams=streams_of(self.cfg))

    # ------------------------------------------------------- media (sequences)
    def media_step(self, batch: Dict[str, object]) -> Dict[str, float]:
        """Truncated BPTT over consecutive windows of lived experience.

        With senses trained elsewhere (``self.regions``) the computation is the same:
        their frames stay where they are read, each window's context goes to them
        detached, their tokens come back and the rest of the brain runs on them, and
        their local objectives arrive as values (their gradient is taken where they
        are). Only the context's gradient into the core is lost — the one documented
        difference, held exact by ``tests/test_region_parallel.py``.
        """
        remote = self._remote()
        # Borrowed senses: the frozen encoders' features for every window of the batch,
        # from the feature hosts (waiting — paused — while none serves an encoder). The
        # frames are not needed here at all; the sound only for the measured mel.
        features = (self._media_features(batch)
                    if self.borrowed and (self.sees or self.hears) else None)
        video = None if (VISION in remote or self.borrowed or not self.sees) else \
            batch["video"].to(self.device, non_blocking=True)
        audio = None if (HEARING in remote or not self.hears) else \
            batch["audio"].to(self.device, non_blocking=True)
        text = batch["text"].to(self.device, non_blocking=True)
        sensors = batch["sensors"].to(self.device, non_blocking=True)
        audio_present = (batch["audio_present"].to(self.device, dtype=torch.bool)
                         if self.hears else None)
        text_present = batch["text_present"].to(self.device, dtype=torch.bool)

        batch_size, length = text.shape[0], text.shape[1]
        self._last_media_rows = batch_size
        telemetry, drives, age = self._context(batch_size)
        gates = self.curriculum.gates()
        grounding_gate = gates["grounding"]
        # What it reads is perceived under the grounding gate — except by a brain made
        # without any sense, for which reading is the whole of what it perceives.
        perceive_text = grounding_gate if (self.sees or self.hears) else 1.0
        dtype = self.cfg.torch_dtype

        totals: Dict[str, torch.Tensor] = {}
        states = []
        unseens = []           # per window: rows shown another row's content (None: none)
        felt_in = []           # per window: the felt state it was perceived under
        crossed = None         # the readout's cue-conflict moment (``_crossed``)
        self_observations = []
        # Carried across windows and across steps, like the memory trace: how the being
        # was a moment ago is part of how it perceives the next moment.
        self_state = self._self_state(batch_size, dtype)
        # Affect's perceptual outlet. Carried from window to window *inside* the
        # sequence's single graph, so the gain head is trained by whether modulating
        # perception that way actually helped.
        affect_gain = None
        memory, narrative, resumed = self._resume_streams(batch, batch_size, dtype)
        store = self.episodic.active() if len(self.episodic) else None
        # >>> connectome: last moment's sources for the pathways it formed (none at the
        # first window), and on a sampled step the evidence for new ones.
        previous = None
        probe = connectomics.begin(self, remote)
        # <<< connectome
        # Which (row, window) had a stream disturbed on its way into the workspace.
        disturbed = torch.zeros(batch_size, length, dtype=torch.bool)
        # The drives each window is perceived under (regulated window by window below): the
        # world model's target for a window is computed under that window's own.
        window_drives = []

        def accumulate(name: str, value: torch.Tensor) -> None:
            totals[name] = totals.get(name, 0.0) + value

        # The world model's error on each window (``surprise[:, i]``: window i's prediction of
        # window i + 1), and its predictions with the moments they were for: filled as the
        # windows are perceived.
        surprise = torch.zeros(batch_size, length, device=self.device)
        predictions, contexts, nexts = [], [], []
        # The trace of the moment as perceived where each row is (``Cerebellum.place``), carried
        # from the stream's last step as its memory is; and each window's moment as perceived.
        place, place_seen = self._resumed_places(batch, batch_size)
        perceived, read = [], None

        if remote:
            self.regions.begin(batch, length)
        with self._autocast():
            for index in range(length):
                gate = torch.full((batch_size, 1), perceive_text, device=self.device, dtype=dtype)
                perceive = (functools.partial(self._encode_split, index) if remote
                            else self.model.encode)
                # Introspection's training signal: on a fraction of rows one stream is
                # perturbed as it enters the workspace (``brain/eval/perturbation.py``).
                # Only the workspace's view is disturbed — what the senses produced,
                # and so every target scored against them, stays clean.
                planting = self._planting(batch_size, index)
                planted_in = (planting.planted_in(self.model.prefrontal_cortex)
                              if planting is not None else nullcontext())
                window_drives.append(drives.detach())
                window_inputs = dict(
                    video=None if video is None else video[:, index].to(dtype),
                    audio=None if audio is None else audio[:, index].to(dtype),
                    text=text[:, index],
                    sensors=sensors[:, index].to(dtype),
                    telemetry=telemetry.to(dtype),
                    drives=drives.to(dtype),
                    age_fraction=age.to(dtype),
                    language_gate=gate,
                    memory=memory,
                    episodic_store=store,
                    narrative=narrative,
                    # The self-state measured at the *previous* window. It has to be the
                    # previous one: the current window's surprise is not knowable until
                    # after it has been perceived, and feeding a state derived from this
                    # step's own output would close a loop with no time in it.
                    interoception=self_state,
                    affect_gain=affect_gain,
                    decode_visual=True,
                    **({"features": sources.window(features, index)} if self.borrowed else {}),
                    previous=previous,                                   # connectome
                    **embodied.window(batch, index, self.device),        # embodiment
                )
                with planted_in:
                    current = perceive(**window_inputs)
                if index == length - 1 and not remote and "world" in window_inputs:
                    # The readout's cue-conflict moment (``_crossed``): this window again with
                    # each sense from another row, the world's scene its own.
                    crossed = self._crossed(window_inputs, current, index)
                perturbed = torch.zeros(batch_size, dtype=torch.bool)
                stream = torch.zeros(batch_size, dtype=torch.long)
                # Rows shown another row's content (``foreign``, only when it is among
                # the training kinds): what the senses delivered never reached the
                # workspace, so asking memory to recall it, or the words to be described
                # from it, would score the core against a target it was never given.
                # Those rows leave both objectives. Noise and amplification leave what
                # was delivered largely recoverable from what was shown — for those rows
                # the objectives act as denoising augmentation — and they stay in.
                unseen = None
                if planting is not None:
                    perturbed, stream = planting.perturbed, planting.stream.clamp_min(0)
                    disturbed[:, index] = perturbed
                    if bool(planting.foreign.any()):
                        unseen = planting.foreign.to(self.device)
                states.append(current)
                unseens.append(unseen)
                felt_in.append(window_inputs["interoception"])
                # World model: the last window's prediction of this one, graded as soon as this
                # window is perceived (``_world_moment``), so the self-loop below feels this
                # moment's surprise row by row, as a lived moment does (``Brain.moment``). It read
                # the memory after the last window and the trace of the place with that window
                # taken in (``read``, made below as the window was perceived).
                target = self._world_moment(index, video, audio, text, sensors, telemetry, age,
                                            window_drives, perceive_text, features, batch, dtype)
                perceived.append(target)
                if read is not None:
                    predicted = self.model.cerebellum.predict_next_passive(read)
                    accumulate("world", F.smooth_l1_loss(predicted, target))
                    surprise[:, index - 1] = self.model.cerebellum.surprise(predicted, target).detach()
                    predictions.append(predicted)
                    contexts.append(read)
                    nexts.append(target)
                place, place_seen = self.model.cerebellum.place(place, place_seen, target)
                read = self.model.cerebellum.reads(current.get("cerebellum_input", current["memory"]), place)
                memory = current["memory"]
                previous = current.get("sources")                        # connectome
                lived = batch.get("world") if isinstance(batch, dict) else None
                if lived is not None and "epistemic" in lived:
                    # What it did with its mind in the stretch reaches the next moment as it did
                    # when it lived it (``brain/embodiment/epistemic.py``).
                    from .embodiment.epistemic import carry
                    previous = carry(previous, lived["epistemic"][:, index])

                # The self-loop. Runs every window so affect and confidence track the
                # sequence rather than being sampled once per batch.
                # Its own answer, so metacognition has something to be confident
                # *about*. Without this the head sees only the cognitive state and
                # takes no gradient at all — measured.
                #
                # Computed once and used three ways — the production loss below, whether
                # the answer was right, and the evidence metacognition reads — with the
                # vocabulary projected a chunk at a time. It used to be computed twice
                # and kept whole for every window of the sequence, which under a
                # teacher's vocabulary at full size is ~25 GB of logits per step.
                described = None
                own_correct = own_evidence = labelled = None
                if grounding_gate > 0.0:
                    described = self.model.language_production.describe_terms(
                        current.get("production_state", current["memory_latent"]),  # connectome
                        text[:, index], _without(text_present[:, index], unseen),
                        context=current["workspace_tokens"],
                    )
                    # Whether that answer was actually right — the label that turns a
                    # confidence number into self-knowledge. Only where there were words
                    # to describe: a silent window (or one shown another row's words) is
                    # not a wrong answer, and labelling it so would teach confidence "no
                    # words, so wrong" — difficulty, not self-knowledge.
                    labelled = described["checkable"]
                    if bool(labelled.any()):
                        own_correct = described["correct"]
                    own_evidence = described["evidence"]

                observation = self.model.self_system.observe(
                    # The hippocampal memory, not its projection: the self-system is
                    # sized on memory_dim, and memory_latent is model_dim.
                    current["memory"].detach(),
                    # This moment's surprise, each row its own: the world model's error on
                    # this window. It was the last step's mean, one number for every row and
                    # window (another corpus's, as often as not), which the memory could
                    # foretell: arousal learned to read the memory and not its surprise
                    # (docs/training.md, round five). The first window has no prediction of
                    # it in this step; it keeps the last step's mean.
                    surprise=(surprise[:, index - 1].clone() if index > 0
                              else self._recent_surprise(batch_size)),
                    learning_progress=self._learning_progress,
                    expected_progress=float(current["expected_progress"].detach().float().mean()),
                    familiarity=self._familiarity(current),
                    action=mask_actions(current["action_logits"]).argmax(dim=-1).detach(),
                    evidence=own_evidence,
                    drives=drives,
                    age_fraction=self.curriculum.age_fraction,
                    # Introspection reads the workspace's summary and the same memory
                    # with their graph: its loss is meant to teach the core to hold that
                    # this moment was disturbed.
                    workspace=current["workspace"],
                    introspect_from=current["memory"],
                    # The moment's own regions (docs/brain-anatomy.md): the amygdala's fast
                    # route and the default mode's self-model are scored against what this
                    # pass measures — the self cortex's own signal.
                    moment=current,
                    # What mattered to it in this lived moment: part of salience's label only.
                    matters=self._what_matters(batch, index),
                )
                observation["perturbed"] = perturbed.to(self.device)
                observation["perturbed_stream"] = stream.to(self.device)
                self_state = observation["tensor"].detach()
                affect_gain = observation["gain"]
                # The hypothalamus actually regulates. Its delta moves the drive vector
                # the *next* window is perceived under, inside this sequence's graph, so
                # the head is trained by whether that regulation helped rather than
                # being a number nudged onto a detached buffer.
                drives = (drives + 0.01 * current["drive_delta"]).clamp(0.0, 1.0)
                observation["correct"] = own_correct
                observation["labelled"] = labelled
                # Keep the running record the calibration measures are read from.
                # Computing correctness for the loss and never storing it left the
                # headline self-modelling number — does confidence predict its own
                # errors — with nothing to be computed from. The labelled rows only.
                if own_correct is not None and observation["metacognition"] is not None:
                    confidence = observation["metacognition"]["confidence"].detach()[labelled]
                    self.correctness.record(confidence, own_correct[labelled])
                    self.self_model.observe_outcome(
                        "grounded_production",
                        correct=float(own_correct[labelled].mean()),
                        confidence=float(confidence.float().mean()),
                    )
                # How wrong, not merely whether. A model that can forecast the size of
                # its error knows more about itself than one that can only forecast
                # the fact of it.
                observation["error"] = None if own_correct is None else 1.0 - own_correct
                self_observations.append(observation)

                # The senses' own objectives: pixels, decoder masks, slot usage and
                # identity for vision, masked mel for hearing. A sense trained elsewhere
                # scored them there and sends their values; their gradient is its own.
                for name, value in self._sense_objectives(index, current, video).items():
                    accumulate(name, value)

                if self.sees and self.hears:
                    accumulate(
                        "audio_visual",
                        masked_contrastive_loss(
                            self.model.association.video_projector(current["video"]),
                            self.model.association.audio_projector(current["audio"]),
                            audio_present[:, index],
                            self.cfg.contrastive_temperature,
                            self.audiovisual_queue.b.negatives(),       # past sounds
                            self.audiovisual_queue.a.negatives(),       # past sights
                        ),
                    )

                # Memory is asked what it saw, what it heard, and what was said. The
                # third was built and never scored — 5.5M parameters that could not
                # learn, on the one modality a question is most likely to be about.
                # Only of the senses it has: nothing is recalled of one it lacks. Rows shown
                # another row's content (``foreign``) leave the targets they never received.
                recalled = []
                if self.sees:
                    seen_video = self.model.hippocampus.reconstruct_video_latent(current["memory"])
                    recalled.append(
                        F.smooth_l1_loss(seen_video, current["video"].detach()) if unseen is None
                        else masked_reconstruction_loss(seen_video, current["video"], ~unseen))
                if self.hears:
                    recalled.append(masked_reconstruction_loss(
                        self.model.hippocampus.reconstruct_audio(current["memory"]),
                        current["audio"],
                        _without(audio_present[:, index], unseen),
                    ))
                recalled.append(masked_reconstruction_loss(
                    self.model.hippocampus.reconstruct_text(current["memory"]),
                    current["text"],
                    _without(text_present[:, index], unseen),
                ))
                # Affect's memory outlet: what it felt strongly about, it should be able to
                # recall, so this window's recall counts as strongly as it was felt (neutral
                # salience: as configured). A weight, not a path: salience is trained by its
                # own label, since a weight on a positive loss would only learn to shrink.
                felt = salience_weight(observation["salience"]).mean().clamp(0.5, 2.0)
                accumulate("memory_recall", felt * sum(recalled) / float(len(recalled)))

                if grounding_gate > 0.0 and self.sees:   # words to objects: needs sight
                    grounded = self.model.association.ground_words_to_objects(
                        current["slots_mean"], current["text_tokens"], current["text_padding"]
                    )
                    accumulate(
                        "grounding",
                        masked_contrastive_loss(
                            self.model.association.object_projector(grounded["grounded_utterance"]),
                            self.model.association.text_projector(current["text"]),
                            text_present[:, index],
                            self.cfg.contrastive_temperature,
                            self.grounding_queue.b.negatives(),         # past utterances
                            self.grounding_queue.a.negatives(),         # past groundings
                        ),
                    )
                if grounding_gate > 0.0:
                    # Conditioned on the whole workspace, so describing a scene can
                    # attend to the object being described rather than working from one
                    # pooled summary of everything at once. Computed in the self-loop
                    # above, once.
                    accumulate("production", described["loss"])

            # The world model was scored window by window as each was perceived (``_world_moment``):
            # the loss, the surprise that segments episodes and the surprise the self-loop felt
            # all come from the same prediction, which is why they are always consistent.

            # Slot dynamics across *windows*, not frames. Within a window slot identity
            # is chained, so a one-step objective would be solved by the identity map;
            # across windows the slots are recomputed and prediction is real work.
            horizon = (min(self.cfg.slot_prediction_horizon, max(length - 1, 1))
                       if self.sees else 0)   # objects to predict exist only with sight
            for step in range(1, horizon + 1):
                if length - step < 1:
                    break
                predicted = torch.stack(
                    [
                        self.model.cerebellum.predict_slots(
                            states[i]["slots_last"], steps=step
                        )
                        for i in range(length - step)
                    ]
                )
                actual = torch.stack(
                    [states[i + step]["slots_last"].detach() for i in range(length - step)]
                )
                accumulate("slots", F.smooth_l1_loss(predicted, actual))

            # Narrative: one step per *event*, not per window, so its horizon is the
            # film rather than the clip. Trained to predict the next event, which is the
            # world model applied a level up — the nearest a self-supervised objective
            # gets to "what happens next in the story".
            events = torch.stack(
                [self.model.hippocampus.summarize(state["memory"]) for state in states], dim=1
            )
            narrative_result = self.narrative(events, narrative)
            narrative = narrative_result["state"]
            accumulate(
                "narrative",
                self.narrative.next_event_loss(events, result=narrative_result),
            )

            # How unsteady its sight was this step moves its baseline once, after every moment of
            # the step was read against the same one (``BasalForebrain.observe``).
            if self.model.training and getattr(self.model, "basal_forebrain", None) is not None:
                self.model.basal_forebrain.observe([state.get("slot_instability") for state in states])
            workspaces = torch.stack([state["workspace"] for state in states], dim=1)
            variance, covariance = variance_covariance(workspaces.reshape(-1, self.cfg.model_dim))

            count = float(length)
            # Every objective by name, weighted (``objective_terms``): what the step sums, and
            # what the objective audit (``brain/eval/objectives.py``) takes apart. A term with
            # nothing to score this step (a sense it was made without, no words) is absent.
            terms: Dict[str, torch.Tensor] = {}

            def term(name: str, value) -> None:
                if torch.is_tensor(value):
                    terms[name] = value

            # Grown vision rebuilds pixels; borrowed vision rebuilds the frozen features.
            # A sense it was made without contributes no term (``.get``: none ran).
            seeing = (self.cfg.feature_reconstruction_weight * totals.get("features", 0.0)
                      if self.borrowed else
                      self.cfg.pixel_reconstruction_weight * totals.get("pixels", 0.0))
            term("seeing", seeing / count)
            term("hearing_reconstruction",
                 self.cfg.audio_reconstruction_weight * totals.get("audio_recon", 0.0) / count)
            term("world", self.cfg.world_loss_weight * totals.get("world", 0.0) / max(count - 1, 1))
            if predictions:
                term("world_contrast", self.cfg.world_contrast_weight
                     * self._world_contrast(torch.cat(predictions), torch.cat(nexts),
                                            torch.cat(contexts)))
            readout = self._readout_senses(states, unseens, audio_present, text_present,
                                           words=grounding_gate > 0.0, crossed=crossed,
                                           felt=self._felt_lived(felt_in, batch))
            if readout is not None:
                term("readout_senses", self.cfg.readout_senses_weight * readout)
            foresight = self._foresight(states, felt_in, batch)
            if foresight is not None:
                term("self.foresight", self.cfg.foresight_weight * foresight)
            report = self._self_report(states, felt_in, batch, crossed)
            if report is not None:
                term("self_report", self.cfg.self_report_weight * report)
            term("slots", self.cfg.slot_dynamics_weight * totals.get("slots", 0.0))
            term("audio_visual",
                 self.cfg.audiovisual_alignment_weight * totals.get("audio_visual", 0.0) / count)
            term("memory_recall", self.cfg.memory_reconstruction_weight * totals["memory_recall"] / count)
            term("mask_entropy", self.cfg.mask_entropy_weight * totals.get("mask_entropy", 0.0) / count)
            term("slot_usage", self.cfg.slot_usage_weight * totals.get("slot_usage", 0.0) / count)
            term("workspace_variance", self.cfg.variance_weight * variance)
            # A step's moments can decorrelate at most as many of the workspace's dimensions as
            # there are moments less one: with fewer, the covariance term cannot reach zero and
            # pulls against the variance term (the objective audit: cosine -0.7 to -1.0 between
            # the two). It counts for the share of the dimensions the step can decorrelate.
            term("workspace_covariance", self.cfg.covariance_weight * covariance
                 * decorrelatable_share(workspaces.shape[0] * workspaces.shape[1], self.cfg.model_dim))
            term("narrative", self.cfg.narrative_weight * totals.get("narrative", 0.0))
            term("identity", self.cfg.identity_weight * totals.get("identity", 0.0) / count)

            # The self-objectives. Each is skipped when its label is absent rather than
            # faked, so a silent window trains no prosody head and an unscoreable step
            # trains no confidence head.
            _, self_metrics = self._self_losses(self_observations, states, terms=terms)

            # Curiosity chooses. The policy over epistemic actions is trained by the
            # learning progress its choices produced, with the value head as baseline —
            # which is what closes the loop the self-system turns on: curiosity scores
            # progress, the policy picks where to attend, agency measures what that
            # changed, and appraisal turns it into affect that biases the next choice.
            policy = self._policy_loss(states, self_observations, batch)
            lived_choices = isinstance(batch, dict) and isinstance(batch.get("world"), dict) \
                and "epistemic" in batch["world"]
            term("policy", (self.cfg.lived_policy_weight if lived_choices else self.cfg.policy_weight)
                 * policy["total"])
            self_metrics["policy"] = float(policy["policy"].detach())
            self_metrics["value_baseline"] = float(policy["value"].detach())
            self_metrics["policy_entropy"] = float(policy["entropy"].detach())
            if "worth" in policy:
                self_metrics["action_worth"] = float(policy["worth"].detach())
            self_metrics["curiosity_reward"] = self._learning_progress

            # Inquiry: how worth asking about is the thing it cannot resolve? Scored
            # against how much that slot's instability actually fell by the next
            # window, so the being learns not to ask about noise.
            # The hypothalamus forecasts how much this situation affords. Its label is
            # the learning progress actually measured on the step, which is what makes
            # curiosity anticipatory rather than a running commentary.
            progress_target = torch.full(
                (len(states),), float(self._learning_progress), device=self.device
            )
            expected = torch.stack([s_["expected_progress"].mean() for s_ in states])
            accumulate("drive", F.smooth_l1_loss(expected.float(), progress_target))
            term("drive", self.cfg.drive_forecast_weight * totals["drive"])
            self_metrics["drive_forecast"] = float(totals["drive"].detach())

            inquiry = self._inquiry_loss(states, surprise)
            term("inquiry", self.cfg.inquiry_weight * inquiry)
            self_metrics["inquiry"] = float(inquiry.detach())
            if grounding_gate > 0.0:
                term("grounding", grounding_gate * self.cfg.speech_grounding_weight
                     * totals.get("grounding", 0.0) / count)
                term("production", grounding_gate * self.cfg.speech_production_weight
                     * totals["production"] / count)
            # embodiment: acting, imitating and the efference copy's predictions, for
            # moments lived in a world (nothing for any other batch).
            embodied.objective(self, states, batch, self_metrics, terms=terms)
            loss = self.objective_total(terms)

        grad_norm = self._optimize_terms(loss, terms)
        connectomics.end(self, probe)    # connectome: the step's evidence

        with torch.no_grad():
            # Both sides of the last window's pairs, those that were there to pair (a
            # silent row's sound, or an empty line, would only fill a bank with copies).
            association = getattr(self.model, "association", None)
            if self.sees and self.hears:
                heard = audio_present[:, -1]
                self.audiovisual_queue.enqueue(
                    association.video_projector(states[-1]["video"][heard]),
                    association.audio_projector(states[-1]["audio"][heard]))
            if grounding_gate > 0.0 and self.sees:
                said = text_present[:, -1]
                last = states[-1]
                grounded = association.ground_words_to_objects(
                    last["slots_mean"], last["text_tokens"], last["text_padding"])
                self.grounding_queue.enqueue(
                    association.object_projector(grounded["grounded_utterance"][said]),
                    association.text_projector(last["text"][said]))
            self._write_episodes(states, surprise, batch, self_observations, disturbed)
            # Learning progress on this stream: how fast the world model's error is
            # falling here. Rewarding the derivative rather than the error is what
            # stops a noisy stream capturing attention forever.
            streams = batch.get("stream")
            key = (streams[0] if isinstance(streams, (list, tuple)) else "media") or "media"
            world_error = float(totals.get("world", torch.zeros(())).detach()) / max(count - 1, 1)
            self._learning_progress = self.curiosity.observe(str(key), world_error)
            self._last_self_state = self_state.detach().cpu()
            self._last_surprise = float(surprise[:, :-1].mean()) if surprise.shape[1] > 1 else 0.0
            self._remember_streams(batch, memory, narrative, length, place=(place, place_seen))
            # The usual moment of the places it has lived in, a new place's trace begins from: a
            # lived stretch's moments (a film is not a place it lives in); a brain without a body
            # lives in none, and its usual moment is of everything it perceives.
            lived = isinstance(batch, dict) and isinstance(batch.get("world"), dict)
            if lived or not modalities.embodied(self.cfg):
                self.model.cerebellum.observe(torch.cat(perceived))
            # Where the last window's regulation left them: every window's change, as the
            # windows of this step were perceived (not only the last one's).
            self.drives = drives.detach().float()
            # Flatten batch and sequence together before measuring spread. Taking the
            # standard deviation across the batch axis alone yields NaN at batch size 1
            # (Bessel's correction divides by n-1), which would silently blind the one
            # monitor that catches collapse.
            flat = workspaces.reshape(-1, self.cfg.model_dim).float()
            rank = effective_rank(flat)
            spread = (
                flat.std(dim=0).mean() if flat.shape[0] > 1 else torch.zeros((), device=flat.device)
            )

        seen_name = "features" if self.borrowed else "pixels"
        zero = torch.zeros(())
        return {
            "loss": float(loss.detach()),
            **({seen_name: float(totals[seen_name].detach()) / count} if self.sees else {}),
            **({"audio_recon": float(totals["audio_recon"].detach()) / count}
               if self.hears else {}),
            "world": float(totals.get("world", torch.zeros(())).detach()) / max(count - 1, 1),
            "slots": float(totals.get("slots", torch.zeros(())).detach()),
            "audio_visual": float(totals.get("audio_visual", zero).detach()) / count,
            "grounding": float(totals.get("grounding", torch.zeros(())).detach()) / count,
            "production": float(totals.get("production", torch.zeros(())).detach()) / count,
            "memory_recall": float(totals["memory_recall"].detach()) / count,
            "narrative": float(totals.get("narrative", torch.zeros(())).detach()),
            "identity": float(totals.get("identity", zero).detach()) / count,
            "resumed": resumed,
            "introspection_planted": float(disturbed.float().mean()),
            **self_metrics,
            "workspace_std": float(spread),
            "workspace_rank": float(rank),
            "grad_norm": grad_norm,
            **(self.regions.metrics() if remote and self.regions is not None else {}),
        }

    def _world_contrast(self, predicted: torch.Tensor, target: torch.Tensor,
                        context: Optional[torch.Tensor] = None) -> torch.Tensor:
        """The world model's prediction against the next moment it was for, among the other next
        moments of the step and past ones (``world_queue``): contrastive predictive coding (van den
        Oord, Li & Vinyals 2018), on unit vectors, so predicting the average moment wins nothing.
        The prediction is scored through the cerebellum's critic (``Cerebellum.contrast``, CPC's
        ``W_k``). How far its gradient reaches is ``WORLD_CONTRAST_REACH``: into the critic and what
        the cerebellum read (``context``, through the predictor with its weights held,
        ``_held_prediction``), not the predictor's own weights. Reaching them (three times the
        world term's gradient on its head), it rewarded predictions that tell moments apart, and
        they spread too far; the prediction is shaped by the error it is graded by alone
        (docs/training.md, round five). The target takes no gradient. (A variance term on the predictions, VICReg's, was tried
        beside it and left out: spread that does not follow the moment only adds to the error.)"""
        target = target.detach()
        reach = self.WORLD_CONTRAST_REACH
        if reach == "critic":
            predicted = predicted.detach()
        elif reach == "context" and context is not None:
            predicted = self._held_prediction(context)
        critic = getattr(self.model.cerebellum, "contrast", None)
        scored = critic(predicted) if critic is not None else predicted
        contrast = contrastive_loss(scored, target, self.WORLD_TEMPERATURE, self.world_queue.negatives())
        self.world_queue.enqueue(target)
        return contrast

    #: The world model's and the readout's contrastive temperature.
    WORLD_TEMPERATURE = 0.1
    #: How far the world contrast's gradient reaches: ``"prediction"`` (through the critic into the
    #: predictor and on to what it read), ``"context"`` (into what the cerebellum read, through
    #: the predictor with its weights held), ``"critic"`` (the critic alone).
    WORLD_CONTRAST_REACH = "context"

    def _held_prediction(self, context: torch.Tensor) -> torch.Tensor:
        """The world model's prediction from ``context`` (what it read: ``Cerebellum.reads``) with
        the predictor's weights held: the gradient passes through it to what it read, and none
        reaches the weights (``Cerebellum.predict_next_passive``)."""
        cerebellum = self.model.cerebellum
        held = _Predicting(cerebellum)
        weights = {f"cerebellum.{name}": p.detach() for name, p in cerebellum.named_parameters()}
        return torch.func.functional_call(held, weights, (context,))

    def _foresight(self, states, felt_in, batch) -> Optional[torch.Tensor]:
        """Its foresight (``DefaultMode.foresee``): from what the default mode knew of itself at a
        moment of a lived stretch, the change in each channel of its felt state (its body's channels
        as the world gave them) over the next ``FORESIGHT`` moments. What it knew is kept, per life,
        until that moment comes in a later stretch, and scored then (only the foresight learns from
        a kept one: what it knew is kept detached). Until any has come due — a life's first dozen
        moments — the change it is on course for at the rate it went to the stretch's end stands in
        (from what it knew, kept detached the same).
        Over minutes its hunger rises and its tiredness builds from what it did, which it knows and
        an onlooker seeing it now does not (the lesion study's ``selfmodel``). None without a world
        or a foresight."""
        from collections import deque

        world = batch.get("world") if isinstance(batch, dict) else None
        foresee = getattr(getattr(self.model, "default_mode", None), "foresee", None)
        if (foresee is None or world is None or "interoception" not in world or len(states) < 2
                or any(f is None for f in felt_in) or states[0].get("self_foresight") is None):
            return None
        from .eval.lesion_probes import _felt_with_body
        from .regions.default_mode import DefaultMode

        horizon, last = DefaultMode.FORESIGHT, len(states) - 1
        truths = [_felt_with_body(felt_in[i], world["interoception"][:, i]) for i in range(len(states))]
        mode = self.model.default_mode
        verbs = executed_verbs(world, len(states))                     # its efference copy
        streams, chunks = batch.get("stream"), batch.get("chunk")
        kept = self.__dict__.setdefault("_foreseen", {})
        guesses, changes = [], []
        if streams is not None and chunks is not None:
            # Taken out and put back, so the oldest are the lives it has moved on from, and those
            # past ``stream_limit`` are let go as ``_remember_streams`` lets films go (a new life
            # each time a being is born again would otherwise keep its queue forever).
            for stream in streams:
                kept[stream] = kept.pop(stream, None) or deque()
            for stale in list(kept)[: max(0, len(kept) - self.stream_limit)]:
                del kept[stale]
            for index, state in enumerate(states):
                known = state["self_known"].detach()
                for row, stream in enumerate(streams):
                    tick = int(chunks[row]) * len(states) + index
                    queue = kept.setdefault(stream, deque())
                    while queue and queue[0][0] < tick - horizon:
                        queue.popleft()                               # a gap: it never came due
                    if queue and queue[0][0] == tick - horizon:
                        _, then_known, then_felt, then_verb = queue.popleft()
                        guess = foresee(then_known.to(known.device, foresee.weight.dtype).unsqueeze(0))
                        guesses.append(mode.acted(guess, then_verb.reshape(1)).squeeze(0))
                        changes.append(truths[index][row] - then_felt.to(truths[index].device))
                    queue.append((tick, known[row].cpu(), truths[index][row].cpu(),
                                  verbs[index][row].cpu()))
        if guesses:
            return F.mse_loss(torch.stack(guesses).float(), torch.stack(changes).float())
        losses = []
        for index in range(last):
            change = (truths[last] - truths[index]) * (horizon / float(last - index))
            guess = mode.acted(foresee(states[index]["self_known"].detach().to(foresee.weight.dtype)),
                               verbs[index].to(foresee.weight.device)).float()
            losses.append(F.mse_loss(guess, change.to(guess.device)))
        return torch.stack(losses).mean()

    def _self_report(self, states, felt_in, batch, crossed=None) -> Optional[torch.Tensor]:
        """Saying how it is (``brain/selfhood/report.py``): at the last window each row says each
        thing about itself — hungry or not, tired or rested, unsure or certain, glad or sad, with
        someone or alone — spoken by Broca's area from the default mode's write into speech alone,
        scored against its true state: the felt state that window was perceived under, with its
        body's channels as the world gave them, and who was in view. Without a world only what it
        felt (unsure, glad) is said. And in the cue-conflict moment (``crossed``), where each row
        was given another row's felt state and body with its own scene and words, it says how that
        felt state is (not who is in view): the mean of the two. None when the brain has no
        default mode. Being unsure is told against how sure it usually is (the monitor's running
        median of its felt confidence here), and each answer counts by how rare it has been
        (``report.ReportShares``)."""
        from .selfhood.interoception import CHANNEL_INDEX, widen
        from .selfhood.report import ATTRIBUTES, report_loss, truths

        state = states[-1].get("self_report") if states else None
        if state is None or not felt_in or felt_in[-1] is None:
            return None
        felt = felt_in[-1].detach().float().clone()
        world = batch.get("world") if isinstance(batch, dict) else None
        company, available = None, ("unsure", "glad")
        felt = widen(felt)
        if world is not None and "interoception" in world:
            from .embodiment.senses import INTEROCEPTION

            body = world["interoception"][:, -1].to(felt.device, felt.dtype)
            for column, name in enumerate(INTEROCEPTION):
                felt[:, CHANNEL_INDEX[name]] = body[:, column]
            who = world.get("who")
            company = None if who is None else (who[:, -1] != 0).reshape(who.shape[0], -1).any(-1)
            available = None
        # How sure it usually is when it says how it is in its life: its felt confidence is the
        # self-loop's, one value for the step's rows. Only a lived step tells it: a film's step says
        # how it is too, and there its felt confidence was 1.00 where in the rooms it was 0.30 to
        # 0.45, so half of what the running median took in was a film's, and it wandered between
        # the two (0.46 and 0.62 at the end of two 900-round lives): unsure was true in 84-100% of
        # the lived reports of a stretch, and the probe asked about a usual that was neither
        # (docs/training.md, round six: the felt body).
        monitor = self.model.self_system.monitor
        usual = monitor.usual("confidence")
        if world is not None and "interoception" in world:
            monitor.track("confidence", float(felt[:, CHANNEL_INDEX["confidence"]].mean()))
        truth = truths(felt, company, usual=usual)
        shares = self.report_shares.update(truth, available)
        if world is not None and "interoception" in world:
            self.lived_states.add(felt)
        said = report_loss(self.model.language_production, state, truth, self.tokenizer,
                           available=available, shares=shares)
        felt_given = [a for a in ATTRIBUTES if a != "company"]
        told = [said]
        if crossed is not None and len(crossed) > 4 and crossed[4] is not None and world is not None \
                and crossed[3].get("self_report") is not None:
            told.append(report_loss(self.model.language_production, crossed[3]["self_report"],
                                    truths(crossed[4], usual=usual), self.tokenizer,
                                    available=felt_given, shares=shares))
        rehearsed = None if world is None else self._rehearsed(states[-1], usual, shares, felt_given)
        if rehearsed is not None:
            told.append(rehearsed)
        return torch.stack(told).mean()

    #: How many felt states of its life each row rehearses saying, a lived step (``_rehearsed``).
    REHEARSED = 8

    def _rehearsed(self, moment: Dict[str, torch.Tensor], usual: Optional[float],
                   shares: Dict[str, float], attributes: Sequence[str]) -> Optional[torch.Tensor]:
        """Saying how it felt at other moments of its life (``lived_states``, each channel drawn on
        its own): each row's write into speech this moment, held, beside the default mode's read of
        a drawn felt state (``DefaultMode.felt_token``), ``REHEARSED`` of them a row; the report of
        that state, as ``report_loss`` scores it. A step's two moments give its report twelve
        states, most of them alike (six beings, one valence and one confidence among them); here
        it hears dozens, in every combination its life has felt each channel in, and where the
        write and the read disagree only the read can answer. Only the read and Broca's area learn
        from it. None until enough states are kept, or with no read of the felt state."""
        from .selfhood.report import report_loss, truths

        written = moment.get("self_report")
        mode = self.model.default_mode
        if written is None or written.dim() != 3 or written.shape[1] < 2 or self.REHEARSED < 1 or \
                getattr(mode, "felt_now", None) is None:
            return None
        rows = written.shape[0]
        drawn = self.lived_states.draw(rows * self.REHEARSED)
        if drawn is None:
            return None
        gain = moment.get("default_mode_gain")
        gain = (torch.ones(rows, device=written.device) if gain is None else gain.detach().float())
        gain = gain.repeat_interleave(self.REHEARSED).to(written.device)
        width = mode.felt_now.in_features
        read = mode.felt_token(drawn[:, :width].to(written.device)) * gain[:, None].to(written.dtype)
        said = torch.stack([written[:, 0].detach().repeat_interleave(self.REHEARSED, dim=0),
                            read.to(written.dtype)], dim=1)
        return report_loss(self.model.language_production, said, truths(drawn, usual=usual),
                           self.tokenizer, available=attributes, shares=shares)

    #: The senses' token sets ``Brain.encode`` takes when they were computed elsewhere (``seen`` and
    #: ``heard``), by the names a moment's outputs give them.
    SEEN = (("latent", "video"), ("slots_last", "slots_last"), ("slots_mean", "slots_mean"),
            ("slot_instability", "slot_instability"), ("identity_summary", "identity_summary"))
    HEARD = (("latent", "audio"), ("frames", "audio_frames"), ("padding_mask", "audio_padding"),
             ("prosody", "prosody"))

    def _crossed(self, inputs: Dict[str, object], current: Dict[str, torch.Tensor], index: int):
        """A cue-conflict moment for the readout (Geirhos et al. 2020, "Shortcut learning in deep
        neural networks"): window ``index`` of a lived stretch perceived again by the brain after the
        senses (the workspace and everything after it), each row with its own body, memory, felt
        state and scene but its sight, its sound and its words each from another row (three
        different shifts, so each sense has to be read from itself). In a world the scene names
        what is in view and what was said, so a readout that kept the scene could tell its moments
        apart without the senses; here only the senses can. Its felt state, and its body's channels
        with it, are each channel from a moment of its life drawn on its own (``lived_states``;
        from yet another row until it has said how it is in enough of them): what it says of how
        it is (``_self_report``) then has only the felt state to go by, where in the rooms the
        kitchen in view, or a word said, would do, and no channel of it can answer for another
        (``felt``). ``(window, readout, {stream: rows}, outputs, felt)``: the readout ``[B, D]``,
        per sense which row it came from, the moment's outputs and the felt state ``[B, channels]``
        it was given, its body's channels in it; None for fewer than three rows or a sense
        computed elsewhere."""
        rows = int(current["workspace"].shape[0])
        if rows < 3 or self.borrowed:
            return None
        order = torch.arange(rows, device=current["workspace"].device)
        source = {"slots": order.roll(1), "audio": order.roll(2), "text": order.roll(3 if rows > 3 else 1),
                  "felt": order.roll(4 if rows > 4 else 1)}
        def taken(names, rows_from):
            return {key: None if current.get(name) is None else current[name][rows_from].detach()
                    for key, name in names}

        seen = taken(self.SEEN, source["slots"]) if "video" in current else None
        heard = taken(self.HEARD, source["audio"]) if "audio" in current else None
        moment = dict(inputs, video=None, audio=None, seen=seen, heard=heard, decode_visual=False,
                      text=inputs["text"][source["text"]])
        if (seen is None) != (self.model.visual_cortex is None) or \
                (heard is None) != (self.model.auditory_cortex is None):
            return None
        felt = inputs.get("interoception")
        world = inputs.get("world")
        drawn = (self.lived_states.draw(rows) if felt is not None and isinstance(world, dict)
                 and "interoception" in world else None)
        if drawn is not None:
            felt, moment["interoception"], moment["world"] = self._drawn_felt(drawn, felt, world)
        elif felt is not None:
            felt = felt[source["felt"]]
            moment["interoception"] = felt
            if isinstance(world, dict):
                moment["world"] = dict(world, **{key: world[key][source["felt"]]
                                                 for key in ("interoception", "needs") if key in world})
                if "interoception" in world:
                    from .embodiment.senses import INTEROCEPTION
                    from .selfhood.interoception import CHANNEL_INDEX, widen

                    felt = widen(felt.detach().float()).clone()
                    for column, name in enumerate(INTEROCEPTION):
                        felt[:, CHANNEL_INDEX[name]] = moment["world"]["interoception"][:, column].float()
        out = self.model.encode(**moment)
        return index, out["workspace"], source, out, felt

    @staticmethod
    def _drawn_felt(drawn: torch.Tensor, felt: torch.Tensor, world: Dict[str, torch.Tensor]):
        """A drawn felt state ``[B, channels]`` (``LivedStates.draw``) as the cue-conflict moment is
        given it: ``(felt, interoception, world)``, the felt state widened in float, as the moment's
        felt state (``felt``'s width and kind) and its world with the body's channels and needs read
        from it (``embodiment.senses.needs``)."""
        from .embodiment.senses import INTEROCEPTION, NEEDS
        from .selfhood.interoception import CHANNEL_INDEX

        drawn = drawn.to(felt.device)
        given = drawn[:, : felt.shape[1]].to(felt.dtype)
        body = drawn[:, [CHANNEL_INDEX[name] for name in INTEROCEPTION]]
        energy, rest, warmth, pain, health = body.unbind(-1)
        unmet = {"hunger": 1.0 - energy, "fatigue": 1.0 - rest, "cold": (0.5 - warmth) * 2.0,
                 "heat": (warmth - 0.5) * 2.0, "pain": pain, "injury": 1.0 - health}
        changed = dict(world, interoception=body.to(world["interoception"].device, world["interoception"].dtype))
        if "needs" in world:
            needs = torch.stack([unmet[name] for name in NEEDS], dim=-1).clamp(0.0, 1.0)
            changed["needs"] = needs.to(world["needs"].device, world["needs"].dtype)
        return drawn, given, changed

    def _readout_senses(self, states, unseen, audio_present, text_present, words: bool,
                        crossed=None, felt=None):
        """What the workspace's readout must carry of each sense: the readout of each moment,
        through the workspace's head for that sense (``readout_heads``), told apart from the step's
        other moments and past ones (``readout_queues``) by what that sense brought this moment
        (its latent, which takes no gradient here): InfoNCE (van den Oord et al. 2018; Chen et al.
        2020's projection heads). The readout is what memory, the world model and choosing read;
        without this nothing asked it to keep the senses, and the slow, predictable scene took its
        place (docs/lesions.md). Each sense where it was present: sight every moment it sees,
        hearing where there was sound, words where words were perceived; a row shown another
        row's content (introspection's ``foreign``) leaves. And, in a lived step (``felt``: each
        window's felt state, its body's channels in it), how it feels (``_readout_felt``), as one
        stream more. The streams weighed against each other (``_balanced``): none pulls on the
        readout harder than the median stream. Their mean, or None."""
        heads = getattr(self.model.prefrontal_cortex, "readout_heads", None)
        if not heads or not states:
            return None
        rows = states[0]["workspace"].shape[0]
        device = states[0]["workspace"].device
        readout = torch.cat([state["workspace"] for state in states])            # window-major
        clean = torch.cat([torch.ones(rows, dtype=torch.bool, device=device) if u is None
                           else ~u.to(device) for u in unseen])

        def present(mask):
            return torch.cat([mask[:, t].to(device, torch.bool) for t in range(len(states))]) & clean

        streams = []
        if "slots" in heads and "video" in states[0]:
            streams.append(("slots", "video", clean))
        if "audio" in heads and "audio" in states[0] and audio_present is not None:
            streams.append(("audio", "audio", present(audio_present)))
        if "text" in heads and words:
            streams.append(("text", "text", present(text_present)))
        losses = []
        for stream, key, mask in streams:
            target = torch.cat([state[key] for state in states]).detach()
            anchors = heads[stream](readout)
            if crossed is not None:
                # The cue-conflict moment: its readout against the sense of the row it was given.
                window, conflicted, source = crossed[:3]
                rows_of = slice(window * rows, (window + 1) * rows)
                anchors = torch.cat([anchors, heads[stream](conflicted)])
                target = torch.cat([target, target[rows_of][source[stream]]])
                mask = torch.cat([mask, mask[rows_of][source[stream]]])
            queue = self.readout_queues[stream]
            losses.append(masked_contrastive_loss(anchors, target, mask,
                                                  self.WORLD_TEMPERATURE, queue.negatives()))
            if bool(mask.any()):
                queue.enqueue(target[: len(states) * rows][mask[: len(states) * rows]])
        kept = self._readout_felt(heads, readout, clean, felt, crossed)
        if kept is not None:
            losses.append(kept)
        if not losses:
            return None
        return self._balanced(losses, [readout] + ([crossed[1]] if crossed is not None else []))

    @staticmethod
    def _balanced(losses: Sequence[torch.Tensor], readouts: Sequence[torch.Tensor]) -> torch.Tensor:
        """The readout's streams weighed against each other: each stream's term (``losses``) scaled so
        that its gradient on the readout (``readouts``: the windows' and the cue-conflict moment's)
        is no larger than the median stream's (of an even number, the lower of the middle two), the
        scales taken from this step and carrying no gradient: the louder scaled down, none raised;
        the mean over the streams that pull at all (a sense absent this step pulls on nothing and is
        left as it is). Gradient normalization across tasks at the layer they share (Chen et al.
        2018, GradNorm), held to a ceiling. Nothing weighed them before: the felt state's squared
        error pulled on the readout four to ten times as hard as a sense's InfoNCE did, and where it
        could it took the readout from the words (``read``) and the views (``see``, ``gain``), and
        where its body could not reach it, recruited the scene in its place (docs/lesions.md, round
        eight). On 300-round pilots (seeds 0 and 1) `read` was 1.00 and 0.75 held to the median,
        0.67 and 0.62 with nothing weighed, and 0.17 and 1.00 with every stream raised or lowered to
        the mean instead; `hear` 1.00 and 1.00, 0.38 and 0.69, 1.00 and 1.00. Without a graph (no
        gradient taken): their mean, as it was."""
        inputs = [r for r in readouts if torch.is_tensor(r) and r.requires_grad]
        if not inputs or not torch.is_grad_enabled():
            return sum(losses) / len(losses)
        norms: List[Optional[torch.Tensor]] = []
        for loss in losses:
            if not loss.requires_grad:
                norms.append(None)
                continue
            grads = torch.autograd.grad(loss, inputs, retain_graph=True, allow_unused=True)
            norm = torch.sqrt(sum(g.detach().float().pow(2).sum() for g in grads if g is not None)
                              + torch.zeros((), device=loss.device))
            norms.append(norm if float(norm) > 0.0 else None)
        pulling = [n for n in norms if n is not None]
        if not pulling:
            return sum(losses) / len(losses)
        ceiling = torch.stack(pulling).median()
        weighted = [loss * torch.clamp(ceiling / n, max=1.0).to(loss.dtype)
                    for loss, n in zip(losses, norms) if n is not None]
        return sum(weighted) / len(weighted)

    def _readout_felt(self, heads, readout, clean, felt, crossed=None) -> Optional[torch.Tensor]:
        """What the workspace's readout must keep of how it feels: each lived moment's felt state
        (``felt``: per window ``[B, channels]``, its body's channels in it), read from the readout
        through the workspace's head for it (``readout_heads["felt"]``), against the felt state's
        channels as the default mode reads them (``DefaultMode.against_usual``: against how it
        usually feels, squashed, so every channel shares a range); and in the cue-conflict moment
        (``crossed``), where the felt state was drawn apart from the senses, the one it was given.
        The squared error summed over the channels, the mean over the moments. Nothing asked the
        readout to keep it: where the words or the scene of a moment moved the readout the length
        of itself, the felt state's mark on it turned with them, and its body's channels never
        reached it (docs/lesions.md, round seven). None without a lived felt state, the head, or
        a default mode."""
        head = heads["felt"] if "felt" in heads else None
        mode = getattr(self.model, "default_mode", None)
        if head is None or mode is None or not felt:
            return None
        from .selfhood.interoception import widen

        anchors = [head(readout)]
        targets = [mode.against_usual(widen(torch.cat(felt).float()))]
        masks = [clean]
        if crossed is not None and len(crossed) > 4 and crossed[4] is not None:
            anchors.append(head(crossed[1]))
            targets.append(mode.against_usual(widen(crossed[4].detach().float())))
            masks.append(torch.ones(crossed[1].shape[0], dtype=torch.bool, device=clean.device))
        anchors, target = torch.cat(anchors).float(), torch.cat(targets).to(readout.device)
        mask = torch.cat(masks).to(anchors.device).float()
        error = (anchors - target).pow(2).sum(-1)
        return (error * mask).sum() / mask.sum().clamp_min(1.0)

    #: What in a lived moment matters to it, the columns of ``_what_matters``.
    MATTERS = ("pain", "distress", "threat")

    @staticmethod
    def _what_matters(batch, index: int) -> Optional[torch.Tensor]:
        """``[B, len(MATTERS)]`` in [0, 1]: what in window ``index`` of a lived stretch mattered to
        it, each its own column (``MATTERS``): how much its body hurt (its pain, as the world gave
        it), how upset the most upset person in view was (how far below neutral the world knows
        their mood to be), and the hurt the moment brought it (``life.hurt_of``: a bump, what a
        threat came to; 0 where the stretch does not say). Part of the amygdala's label of what in
        the moment mattered (``affect.salience_target``), beside something new; none of it is an
        appraisal it is handed: it reaches the amygdala through its lateral nucleus, from the
        insula and from the people in view (docs/lesions.md, round eight). None outside a world."""
        world = batch.get("world") if isinstance(batch, dict) else None
        if not isinstance(world, dict) or "interoception" not in world:
            return None
        from .embodiment.senses import INTEROCEPTION

        pain = world["interoception"][:, index, INTEROCEPTION.index("pain")].float().clamp(0.0, 1.0)
        distress = torch.zeros_like(pain)
        if "mood" in world and "mood_mask" in world:
            upset = (-world["mood"][:, index].float()).clamp(0.0, 1.0) * world["mood_mask"][:, index].float()
            distress = upset.reshape(upset.shape[0], -1).amax(-1).to(pain.device)
        threat = torch.zeros_like(pain)
        if "hurt" in world:
            threat = world["hurt"][:, index].float().reshape(-1).clamp(0.0, 1.0).to(pain.device)
        return torch.stack([pain, distress, threat], dim=-1)

    @staticmethod
    def _felt_lived(felt_in, batch) -> Optional[List[torch.Tensor]]:
        """Each window's felt state ``[B, channels]`` as a lived step perceived it: the self-loop's
        (``felt_in``) with its body's channels as the world gave them; None outside a world."""
        world = batch.get("world") if isinstance(batch, dict) else None
        if not isinstance(world, dict) or "interoception" not in world or not felt_in \
                or any(f is None for f in felt_in):
            return None
        from .embodiment.senses import INTEROCEPTION
        from .selfhood.interoception import CHANNEL_INDEX, widen

        out = []
        for index, given in enumerate(felt_in):
            felt = widen(given.detach().float()).clone()
            body = world["interoception"][:, index].to(felt.device, felt.dtype)
            for column, name in enumerate(INTEROCEPTION):
                felt[:, CHANNEL_INDEX[name]] = body[:, column]
            out.append(felt)
        return out

    def _policy_loss(self, states, observations=None, batch=None):
        """Advantage-weighted policy gradient, its advantage dopamine's error.

        In a stretch of life (``batch``'s ``world`` carries ``epistemic``: what it did with its
        mind each moment, drawn from its policy, and with the consequence that has in life,
        ``brain/embodiment/epistemic.py``), the action credited is the one it took and the reward
        what that choice earned in the moment's situation (``epistemic.paid``), against the
        striatum's value of the moment (temporal difference at a discount of zero: the choice pays
        in that moment or not at all): an actor-critic over what it does with its mind, its error
        the VTA's.

        Elsewhere (a film) the reward is a scalar for the whole step: with one intrinsic signal
        and no consequence there is nothing finer to attribute, and it moves the policy toward
        whatever it was doing when understanding improved.
        """
        from .regions.basal_ganglia import LIVE_ONLY, policy_loss

        logits = torch.stack([s["action_logits"] for s in states], dim=1)
        value = torch.stack([s["value"] for s in states], dim=1)
        reward = torch.full_like(value, float(self._learning_progress))
        lived = batch.get("world") if isinstance(batch, dict) else None
        taken = None
        if lived is not None and "epistemic" in lived and "reward" in lived:
            from .embodiment.epistemic import UNAVAILABLE

            taken = lived["epistemic"].to(logits.device).long()
            # What its choices of mind earned (``epistemic.paid``): the body's reward is the body's
            # aim's to learn from, and beside eating's (up to 3) a met question's 0.5 was noise.
            rewards = lived.get("epistemic_reward", lived["reward"]).to(value.device).float()
            # Dopamine's error with no bootstrap (temporal difference at a discount of zero): what
            # this choice earned against what the striatum expected of the moment. A choice of mind
            # pays in the moment it meets its situation, or not at all. Bootstrapped from the next
            # moment's value, a choice that changed how the next moment is valued (thinking runs
            # the default mode at full strength) was credited with that, and over 900 rounds the
            # policy settled on thinking whatever it heard (0.99); a whole stretch's return had
            # credited each choice with the situations after it.
            reward = rewards.to(value.dtype)

        if taken is None and all(s.get("action_values") is not None for s in states):
            # A film's argmax is the head's own: what each action is worth is in the logits
            # (``BasalGanglia.forward``) but learnt only where actions are carried out. With it in, a
            # film credited the values' favourite, not the head's, with the film's learning progress,
            # and taught the head about it: the head's margin against reading a page went from -1.6
            # to -6.8 in a hundred rounds while the values chose reading (docs/training.md, round six
            # continued).
            from .regions.basal_ganglia import VALUE_GAIN

            worth = torch.stack([s["action_values"] for s in states], dim=1)
            logits = logits - VALUE_GAIN * worth.detach().clamp_min(0.0).to(logits.dtype)

        # Affect's third outlet: how widely to explore. A frightened or bored being
        # should not weigh its options the same way an engaged one does, and scaling
        # the logits is the whole of what that means here. It is also what puts the
        # temperature head on the loss path — an outlet nothing consumes is decoration.
        # Not in a stretch of life: there the choice was drawn from the policy as it is
        # (``epistemic.choose``, at a temperature of one), and a policy gradient is the gradient
        # of the choices drawn only under the distribution they were drawn from. Scored at the
        # felt temperature, it trained one they were not drawn from: the temperature fell from
        # 1.0 to its floor (0.31) within a hundred rounds, the distribution trained put 0.99 on
        # thinking while the one drawn from put 0.85, every unrewarded moment pushed the top
        # choice up, and after round 50 asking and reading were never drawn (docs/training.md,
        # round six).
        if observations and taken is None:
            temperature = torch.stack(
                [o["temperature"] for o in observations], dim=1
            ).clamp(0.25, 4.0)
            logits = logits / temperature.unsqueeze(-1)

        # No instruments exist in training. Without this mask, whenever consult or
        # use_tool happened to be the argmax it was credited with the step's learning
        # progress — reinforced for something it did not do — and the self would
        # arrive at its first conversation already preferring to consult, learned from
        # coincidence. Masked, those rows take exactly no gradient here and are learned
        # only where using an instrument has consequences.
        values = None
        if taken is not None:
            # In a stretch of life every action but an instrument has its consequence.
            logits = mask_actions(logits, UNAVAILABLE)
            action = taken
            # And what each action is worth is learnt there, from what the one carried out earned
            # (``BasalGanglia.worth``): a film's argmax was never carried out and earns nothing.
            if all(s.get("action_values") is not None for s in states):
                values = torch.stack([s["action_values"] for s in states], dim=1)
                values = values.reshape(-1, values.shape[-1])
        else:
            logits = mask_actions(logits, LIVE_ONLY)
            action = logits.detach().argmax(dim=-1)

        return policy_loss(
            logits.reshape(-1, logits.shape[-1]),
            value.reshape(-1),
            action.reshape(-1),
            reward.reshape(-1),
            entropy_weight=self.cfg.policy_entropy_weight,
            teach=self.model.vta.teach if getattr(self.model, "vta", None) is not None else None,
            values=values,
        )

    def _inquiry_loss(self, states, surprise: Optional[torch.Tensor] = None):
        """Train ``worth`` against the uncertainty reduction that actually followed.

        The module's docstring always claimed it was "trained by whether the answer
        actually reduced uncertainty"; no such objective existed and its 10M parameters
        never moved. The honest passive version of that label is available here: take
        the instability of the slot it wanted to ask about, and see how much lower that
        slot's instability is one window later. A being that learns this stops asking
        about noise, because noise never resolves.
        """
        if len(states) < 2:
            return torch.zeros((), device=self.device)
        if not self.sees:
            # No objects: what it asks about is what it heard or read, and the label is
            # how much of the world model's error about it the next window resolved.
            return modalities.inquiry_without_sight(
                self.model, states, surprise, self._recent_surprise(surprise.shape[0]))

        total = torch.zeros((), device=self.device)
        for index in range(len(states) - 1):
            # Each slot's instability across the window, as vision measured it, and its
            # mean over the window: the question is about the least stable one.
            before = states[index]["slot_instability"]
            entity, chosen = self.model.inquiry.most_uncertain_of(
                before, states[index]["slots_mean"])
            question = self.model.inquiry(states[index]["memory_latent"], entity)

            with torch.no_grad():
                after = states[index + 1]["slot_instability"]
                rows = torch.arange(before.shape[0], device=before.device)
                # How much the uncertainty about *that* slot fell. Normalized, so the
                # target is "what fraction of the confusion resolved" rather than a
                # quantity that shrinks with the model over a lifetime.
                resolved = (
                    (before[rows, chosen] - after[rows, chosen])
                    / before[rows, chosen].clamp_min(1e-6)
                ).clamp(0.0, 1.0)

            total = total + worth_loss(question, resolved)
        return total / max(len(states) - 1, 1)

    def _self_losses(self, observations, states, terms: Optional[Dict[str, torch.Tensor]] = None):
        """Score every self-objective that has a label available this step.

        The labels all come from the being's own next moment: the agency model is
        scored against the memory state it actually arrived in, the appraisal forecast
        against the appraisal that actually followed, and the prosody head against the
        mel the ear actually heard. Nothing here needs an annotation.

        ``terms``: each self-objective's weighted mean over the windows is put in it by name
        (``self.confidence`` ...), as ``objective_total`` sums them.
        """
        total = torch.zeros((), device=self.device)
        merged: Dict[str, float] = {}
        if not observations:
            return total, merged

        collected: Dict[str, torch.Tensor] = {}
        for index, observation in enumerate(observations):
            following = states[index + 1] if index + 1 < len(states) else None
            value, metrics = self.model.self_system.losses(
                observation,
                correct=observation.get("correct"),
                actual_error=observation.get("error"),
                actual_next_memory=(
                    following["memory"].detach() if following is not None else None
                ),
                prosody=states[index].get("prosody"),
                perturbed=observation.get("perturbed"),
                perturbed_stream=observation.get("perturbed_stream"),
                labelled=observation.get("labelled"),
                terms=collected,
            )
            total = total + value
            merged = metrics
        if terms is not None:
            for name, value in collected.items():
                terms[name] = value / max(len(observations), 1)
            brier = self._confidence_brier(observations)
            if brier is not None:
                terms["self.brier"] = self.cfg.confidence_brier_weight * brier
        return total / max(len(observations), 1), merged

    def _confidence_brier(self, observations) -> Optional[torch.Tensor]:
        """The anterior cingulate's confidence scored by the Brier score over the step's labelled
        answers (every window, every row): the squared difference between its confidence and the
        share of the answer's tokens it got right (Brier 1950). A proper scoring rule, like the
        confidence loss beside it: it is lowest for a confidence that is both calibrated (right as
        often as it says) and resolved (higher for its better answers than its worse ones: the
        Murphy 1973 decomposition), so the two never pull apart. (A pairwise ranking loss tried
        before it asked for the second alone and pulled against calibration, cosine -0.9 in the
        film's steps, where most answers are wrong alike.) None without a labelled answer."""
        logits, correct = [], []
        for observation in observations:
            meta, right, labelled = (observation.get("metacognition"), observation.get("correct"),
                                     observation.get("labelled"))
            if meta is None or right is None or labelled is None or not bool(labelled.any()):
                continue
            keep = labelled.reshape(-1).to(meta["logit"].device, torch.bool)
            logits.append(meta["logit"].reshape(-1)[keep].float())
            correct.append(right.reshape(-1).to(meta["logit"].device)[keep].float())
        if not logits:
            return None
        return (torch.sigmoid(torch.cat(logits)) - torch.cat(correct).detach()).pow(2).mean()

    @torch.no_grad()
    def _remember_self(self, observations) -> None:
        """Write the moments when something about the being changed."""
        for observation in observations:
            event = self.narrator.observe(
                observation["state"], domain="media", age_years=self.curriculum.age_years
            )
            if event is not None:
                self.self_model.remember_self(
                    kind=event["kind"], text=event["text"], state=event["state"],
                    age_years=event["age_years"], salience=event.get("salience", 0.0),
                )

    @torch.no_grad()
    def _write_episodes(
        self, states, surprise: torch.Tensor, batch: Dict[str, object], observations=None,
        disturbed: Optional[torch.Tensor] = None,
    ) -> None:
        """Close an episode wherever the world model was most surprised.

        Not at a moment introspection disturbed (``disturbed``, ``[B, S]``): its trace
        was written from a perturbed workspace, and a planted disturbance should train
        the being, not become something it remembers having lived.
        """
        if surprise.numel() == 0 or len(self.episodic) >= self.episodic.capacity:
            return
        if observations:
            self._remember_self(observations)
        # Affect's memory outlet: how strongly each moment was felt raises or lowers the
        # chance it closes an episode, and how strongly the episode is kept (``prune``
        # keeps the most salient). Neutral salience leaves surprise alone to decide.
        felt = torch.ones_like(surprise, dtype=torch.float32)
        if observations and len(observations) == surprise.shape[1] \
                and all(o.get("salience") is not None for o in observations):
            felt = torch.stack([salience_weight(o["salience"]).reshape(-1).to(surprise.device)
                                for o in observations], dim=1)
        weighted = surprise.float() * felt
        boundaries = batch_boundaries(weighted, self.cfg.event_boundary_percentile)
        paths = batch.get("path")
        for row, column in boundaries.nonzero(as_tuple=False).tolist():
            if disturbed is not None and bool(disturbed[row, column]):
                continue
            summary = self.model.hippocampus.summarize(states[column]["memory"][row])
            text = self.tokenizer.decode(batch["text"][row, column].tolist())
            self.episodic.write(
                summary,
                text=text,
                salience=float(weighted[row, column]),
                age_years=self.curriculum.age_years,
                source=paths[row] if isinstance(paths, (list, tuple)) else "media",
                # Keyed separately so "have I seen this before" is answerable from
                # appearance alone, not from the whole multimodal mixture.
                visual=(states[column]["identity_summary"][row]
                        if "identity_summary" in states[column] else None),
            )

    def _trace(self, latent: torch.Tensor) -> torch.Tensor:
        """One hippocampal step from a blank memory — a trace of a single passage.

        Goes through Hippocampus.forward rather than poking memory_cell directly, so the
        fp32 recurrence and the cast back to the model dtype stay in one place; the
        summarizer downstream is model-dtype and mismatches otherwise.
        """
        memory = self.model.initial_memory(1, self.device).to(self.cfg.torch_dtype)
        return self.model.hippocampus(latent.to(self.cfg.torch_dtype), memory)

    @torch.no_grad()
    def _remember_reading(self, tokens: torch.Tensor, surprise: float) -> None:
        """Keep a trace of a passage that was hard to predict.

        A brain that reads a library and retains nothing of it episodically is not one.
        Surprisal decides what is worth keeping: prose the model already predicts well
        taught it nothing and is not worth a slot.
        """
        if surprise < self._reading_threshold or len(self.episodic) >= self.episodic.capacity:
            return
        row = 0
        latent = self.model.language_cortex(tokens[row : row + 1, : self.cfg.text_tokens])
        self.episodic.write(
            self.model.hippocampus.summarize(self._trace(latent["latent"]))[0],
            text=self.tokenizer.decode(tokens[row, : self.cfg.text_tokens].tolist()),
            salience=surprise,
            age_years=self.curriculum.age_years,
            source="reading",
        )

    @torch.no_grad()
    def _remember_heard(self, batch, encoded, surprise: float) -> None:
        """Keep a trace of an utterance it struggled to transcribe."""
        if surprise < self._hearing_threshold or len(self.episodic) >= self.episodic.capacity:
            return
        row = 0
        self.episodic.write(
            self.model.hippocampus.summarize(self._trace(encoded["latent"][row : row + 1]))[0],
            text=self.tokenizer.decode(batch["text"][row].tolist()),
            salience=surprise,
            age_years=self.curriculum.age_years,
            source="heard",
        )

    # ------------------------------------------------------- text (read/write)
    @staticmethod
    def _text_tokens(batch: Dict[str, object]) -> torch.Tensor:
        tokens = batch["text"]
        if tokens.dim() == 3:  # [B, S, L] -> one unbroken stretch per sample
            tokens = tokens.reshape(tokens.shape[0], -1)
        return tokens

    def _teaching(self) -> bool:
        return (self.curriculum.gate("teacher") > 0.0 and self.teacher.ready
                and self.teacher.agrees_with(self.tokenizer))

    def lookahead(self, batches: Iterable[Tuple[str, Dict[str, object]]]
                  ) -> Iterator[Tuple[str, Dict[str, object]]]:
        """``batches``, drawn one ahead so a remote teacher works while the brain does.

        When the teacher runs on another machine, the next text batch's targets are
        requested the moment that batch is drawn — before the current batch trains — and
        the request rides along in the batch (``teacher_targets``) for ``text_step`` to
        collect. The teacher's forward pass for batch N+1 then overlaps the brain's step
        on batch N, and a step costs about max(step, teacher) instead of their sum. With
        a local teacher, or none, ``batches`` pass through untouched and nothing is
        drawn early.

        Senses trained on other machines are told the next media batch's windows the
        same way (``RegionSet.prefetch``), so each host decodes them from its own copy
        while this step trains instead of at the start of the next.
        """
        remote_senses = self.regions is not None and self.regions.prefetching()
        hosts = self.borrowed and isinstance(self.sense_features, sources.HostFeatures)
        if not ((self.teacher.ready and self.teacher.remote) or remote_senses or hosts):
            yield from batches
            return
        # Feature hosts have no staleness to fear: their features are asked for
        # ``feature_depth`` batches ahead, so the hosts encode while this trains.
        ahead = max(1, int(self.feature_depth)) if hosts else 1
        import collections

        queue: "collections.deque" = collections.deque()
        for item in batches:
            queue.append(self._request_ahead(item))
            if len(queue) > ahead:
                yield queue.popleft()
        while queue:
            yield queue.popleft()

    #: Media batches whose features are asked of the hosts ahead of the one training.
    feature_depth = 4

    def _request_ahead(self, item):
        """Ask for what a batch will need before it trains, so it is computed meanwhile: remote senses'
        features (prefetched by the region hosts or the feature hosts) for a media batch, and the
        teacher's targets for a text batch. Returns the item, with any tickets in its batch."""
        source, batch = item
        if source == "media" and isinstance(batch, dict) and self.regions is not None:
            self.regions.prefetch(batch)
        if source == "media" and isinstance(batch, dict) and self.borrowed \
                and isinstance(self.sense_features, sources.HostFeatures) \
                and "features" not in batch and "feature_ticket" not in batch:
            batch["feature_ticket"] = self.sense_features.submit(batch)
        if source == "text" and isinstance(batch, dict) and "teacher_targets" not in batch \
                and self._teaching():
            batch["teacher_targets"] = self.teacher.request_targets(
                self._text_tokens(batch), k=self.cfg.distillation_top_k,
                temperature=self.cfg.distillation_temperature)
        return item

    def _text_step(self, batch: Dict[str, object]) -> Dict[str, float]:
        """Next-token modelling over contiguous prose (next-byte under the byte tokenizer) —
        reading for its own sake."""
        tokens = self._text_tokens(batch).to(self.device, non_blocking=True)
        requested = batch.pop("teacher_targets", None) if isinstance(batch, dict) else None

        broca = self.model.language_production
        gate = self.curriculum.gate("teacher")
        teaching = (
            gate > 0.0 and self.teacher.ready and self.teacher.agrees_with(self.tokenizer)
        )
        # The teacher's top-k distribution over the same tokens. A soft distribution
        # carries far more per example than the one correct token does, which is the
        # whole reason this is worth a forward pass. Computed before the brain's own
        # pass and outside autocast: it takes no gradient and owns its own precision.
        # Asked for ahead of time when the teacher is remote (``lookahead``): then this
        # only collects it, waiting if it is not here yet. None if it cannot be had.
        waited = time.monotonic()
        if not teaching:
            self.teacher.discard(requested)
            targets = None
        elif requested is not None:
            targets = self.teacher.collect(requested, device=tokens.device)
        else:
            targets = self.teacher.targets(tokens, k=self.cfg.distillation_top_k,
                                           temperature=self.cfg.distillation_temperature)
        waited = time.monotonic() - waited

        with self._autocast():
            # Hidden states once; logits a chunk at a time. With a teacher's
            # vocabulary the whole step's logits would be tens of gigabytes.
            hidden = broca.language_hidden(tokens)
            terms = reading_losses(hidden, broca.head, tokens, teacher=targets)
            loss = terms["language_model"]
            distilled = terms.get("distillation")
            named = {"reading": self.cfg.text_language_weight * loss}
            if distilled is not None:
                named["distillation"] = gate * self.cfg.distillation_weight * distilled
            sure = self._reading_confidence(hidden, broca.head, tokens)
            if sure is not None:
                named["self.reading_confidence"] = self.cfg.reading_confidence_weight * sure
            scaled = self.objective_total(named)

        grad_norm = self._optimize_terms(scaled, named)
        self._taught = targets is not None             # for the night teacher's governor (step)
        surprisal = float(loss.detach())
        self._remember_reading(tokens, surprisal)
        self._reading_threshold = 0.99 * self._reading_threshold + 0.01 * surprisal
        bits = float(bits_per_byte(loss.detach()))
        report = {
            "loss": float(scaled.detach()),
            "language_model": float(loss.detach()),
            "distillation": float(distilled.detach()) if distilled is not None else 0.0,
            "grad_norm": grad_norm,
        }
        # Per token is per byte only when a token is a byte. Under a teacher's
        # vocabulary a token is ~4 bytes, and calling it bits/byte would flatter the
        # brain fourfold against every earlier run.
        report["bits_per_byte" if broca.vocab_size == ByteTokenizer.VOCAB_SIZE
               else "bits_per_token"] = bits
        if targets is not None and "dropped_mass" in targets:
            # How much of the teacher's belief fell on tokens the brain's cut vocabulary
            # does not have. A few percent: the cut is sound. Tens: rebuild it with a
            # lower --min-count.
            report["teacher_dropped_mass"] = targets["dropped_mass"]
        if teaching and self.teacher.remote:
            # Seconds this step stood waiting for a remote teacher: near zero when its
            # work overlapped the previous step, as it should.
            report["teacher_wait"] = waited
            report["teacher_missing"] = 0.0 if targets is not None else 1.0
        return report

    # ------------------------------------------------------------ speech (ear)
    def speech_step(self, batch: Dict[str, object]) -> Dict[str, float]:
        """CTC over transcribed speech: the objective that turns sound into words."""
        if not self.hears:
            raise ValueError("this brain was made without hearing: it has no speech step "
                             "(there is no ear to train)")
        if self.regions is not None and HEARING in self.regions.names():
            return self._speech_elsewhere(batch)
        audio = batch["audio"].to(self.device, non_blocking=True)
        # Characters for CTC (see AuditoryCortex.ctc_head). Batches from before the
        # split carry only "text", which was characters then.
        text = batch.get("ctc_text", batch["text"]).to(self.device, non_blocking=True)
        audio_lengths = batch["audio_length"].to(self.device)
        text_lengths = batch.get("ctc_length", batch["text_length"]).to(self.device)

        heard = None
        if self.borrowed:
            # The utterance goes to a host's Whisper as it is (pausing while none
            # serves it); what comes back is heard by the trainable ear here.
            heard = self._require_features().encode("hearing", audio, long=True, wait=True)
            heard = sources.to_device(
                {"hearing": heard}, self.device, self.cfg.torch_dtype)["hearing"]
        with self._autocast():
            if self.borrowed:
                encoded = self.model.auditory_cortex(
                    audio.to(self.cfg.torch_dtype), lengths=audio_lengths, mask_input=True,
                    features=heard)
                terms = sense_tokens.borrowed_speech_objectives(
                    self.model.auditory_cortex, encoded, text, audio_lengths, text_lengths)
            else:
                encoded = self.model.auditory_cortex(
                    audio.to(self.cfg.torch_dtype), lengths=audio_lengths, mask_input=True
                )
                terms = sense_tokens.speech_objectives(
                    self.model.auditory_cortex, encoded, text, audio_lengths, text_lengths)
            hearing, reconstruction = terms["ctc"], terms["audio_recon"]
            named = {"speech_ctc": self.cfg.hearing_weight * hearing,
                     "hearing_reconstruction": self.cfg.audio_reconstruction_weight * reconstruction}
            loss = self.objective_total(named)

        grad_norm = self._optimize_terms(loss, named)
        heard_surprisal = float(hearing.detach())
        self._remember_heard(batch, encoded, heard_surprisal)
        self._hearing_threshold = 0.99 * self._hearing_threshold + 0.01 * heard_surprisal
        return {
            "loss": float(loss.detach()),
            "ctc": float(hearing.detach()),
            "audio_recon": float(reconstruction.detach()),
            "grad_norm": grad_norm,
        }

    def text_step(self, batch: Dict[str, object]) -> Dict[str, float]:
        """A text step: next-token reading of prose (``_text_step``). With senses on other machines, a
        sense lost at the last step pauses this one first."""
        if self.regions is not None:
            self.regions.check()        # a sense lost at the last step pauses this one
        return self._text_step(batch)

    #: How many of a passage's last positions the cingulate's reading confidence is scored on.
    READING_CONFIDENCE_SPAN = 32

    def _reading_confidence(self, hidden: torch.Tensor, head, tokens: torch.Tensor) -> Optional[torch.Tensor]:
        """The anterior cingulate's confidence in its own reading, scored by the Brier score against
        how much of it was right (Brier 1950): for each passage its confidence, from the evidence of
        its own next-word predictions (``prediction_evidence``: how peaked they were) and of the
        errors it made reading them (``reading_errors``: what the cingulate monitors, Gehring et al.
        1993; Carter et al. 1998) over the passage's last ``READING_CONFIDENCE_SPAN`` positions,
        against the share of those words it predicted. A familiar passage it gets right, a new one not: answers whose correctness
        varies with what it knows, so confidence has something to be right about. Only the
        cingulate learns from it (the reading is detached). None without a cingulate."""
        cingulate = getattr(self.model, "anterior_cingulate", None)
        meta = getattr(cingulate, "metacognition", None)
        if meta is None or tokens.shape[1] < 2:
            return None
        from .selfhood.metacognition import prediction_evidence, reading_errors

        span = min(self.READING_CONFIDENCE_SPAN, tokens.shape[1] - 1)
        with torch.no_grad():
            logits = head(hidden[:, -span - 1:-1].detach()).float()
            target = tokens[:, -span:]
            pad = int(getattr(self.tokenizer, "pad_id", 0))
            real = target.ne(pad)
            right = (logits.argmax(-1).eq(target) & real).sum(1).float() / real.sum(1).clamp_min(1)
            evidence = prediction_evidence(logits)
            errors = reading_errors(logits, target, real)
        keep = real.any(1)
        if not bool(keep.any()):
            return None
        dtype = next(meta.parameters()).dtype
        memory = torch.zeros(tokens.shape[0], meta.head[0].in_features - evidence.shape[-1] - meta.extra_evidence,
                             device=tokens.device, dtype=dtype)
        sure = meta(memory, evidence=evidence.to(dtype), extra=errors.to(dtype))["confidence"].float()
        return ((sure - right) ** 2)[keep].mean()

    def _speech_elsewhere(self, batch: Dict[str, object]) -> Dict[str, float]:
        """A speech step on hearing trained elsewhere: it reads the utterances from its
        own corpus copy, scores CTC and masked mel, and runs its backward; this side
        clips by the global norm (hearing's is the only gradient), steps the schedule
        and the EMA copy, and keeps the episode."""
        result = self.regions.speech(batch)
        grad_norm = self._optimize_split(None, elsewhere={HEARING: result["squared_norm"]})
        heard_surprisal = float(result["ctc"])
        self._remember_heard(
            batch, {"latent": result["latent"].to(self.device, self.cfg.torch_dtype)},
            heard_surprisal)
        self._hearing_threshold = 0.99 * self._hearing_threshold + 0.01 * heard_surprisal
        return {
            "loss": float(result["loss"]),
            "ctc": float(result["ctc"]),
            "audio_recon": float(result["audio_recon"]),
            "grad_norm": grad_norm,
            **self.regions.metrics(),
        }

    # >>> connectome
    def connection_round(self, journal, corpus, minutes: float, **options):
        """The night's connect phase: new connections between its regions, formed on
        evidence, trained, measured and kept or undone (brain/connectome_training.py)."""
        return connectomics.connection_round(self, journal, corpus, minutes, **options)
    # <<< connectome

    # --------------------------------------------------------------- persistence
    def _load_regions(self, checkpoint: dict) -> dict:
        """Take each sense's part out of a whole-brain checkpoint (to be handed to it
        once the core's part has loaded) and return the core's part."""
        from .regionparallel import assemble

        names = self.regions.names()
        steps = int(checkpoint.get("steps", 0))
        core_model, region_models = assemble.model_parts(checkpoint["model"], names)
        core_target, region_targets = assemble.target_parts(checkpoint.get("target") or {}, names)
        optimizer = checkpoint.get("optimizer")
        full = layout_before(assemble.layout(self.cfg), checkpoint["model"]) if optimizer else None
        self._region_parts = {}
        for region in names:
            if not region_models[region]:
                continue                       # a checkpoint from before this sense
            part = {"region": region, "steps": steps, "module": region_models[region],
                    "target": region_targets[region] or None,
                    "scheduler": checkpoint.get("scheduler")}
            if optimizer:
                own = assemble.region_layout(region, self.cfg)
                try:
                    part["optimizer"] = assemble.merge_optimizer_states([(full, optimizer)], own)
                    part["optimizer_names"] = own
                except ValueError as error:
                    print(f"{region}: optimizer state not carried ({error}); it starts fresh.")
            self._region_parts[region] = part
        out = dict(checkpoint)
        out["model"] = core_model
        if "target" in checkpoint:
            out["target"] = core_target
        if optimizer:
            try:
                out["optimizer"] = assemble.merge_optimizer_states(
                    [(full, optimizer)], self._group_names)
            except ValueError as error:
                print(f"Optimizer state not carried ({error}); starting fresh.")
                out.pop("optimizer")
        return out

    def save(self, path: Path, keep: int = 3, milestone: Optional[Path] = None) -> dict:
        """Validated, rotated, atomic.

        Returns the result rather than assuming success: over a run measured in weeks
        the caller needs to know when a save was *refused*, because a refusal means the
        model has gone non-finite and every further step is wasted.
        """
        path = Path(path)
        write_config_sidecar(self.cfg, path)
        whole_names = self._group_names
        if getattr(self, "core_pipeline", None) is not None:
            # The workspace's layers on core shards, gathered by name: saved whole.
            model_state, target_state, optimizer_state, whole_names = self.core_pipeline.whole_state(self)
        else:
            model_state, target_state, optimizer_state = self._whole_state()
        frozen = getattr(self, "frozen", None)
        if frozen is not None:
            # Tonight trained only some workspace layers: the others' moments, kept on disk,
            # go back in by name (brain/growth/frozen.py), never reset by having been frozen.
            optimizer_state, whole_names = frozen.merged(optimizer_state, whole_names)
        payload = {
            "config": asdict(self.cfg),
            "model": model_state,
            "narrative": self.narrative.state_dict(),
            "target": target_state,
            "optimizer": optimizer_state,
            # The optimizer's groups by parameter name, so its moments load by name: a
            # brain that grew (brain/growth/ops.py) has its new parameters at the end of
            # the groups, where a fresh trainer of the grown shape has them in place.
            **({"optimizer_names": [list(g) for g in whole_names]}
               if self.regions is None or not self.regions.names() else {}),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "curriculum": self.curriculum.state(),
            "steps": self.steps,
            "drives": None if self.drives is None else self.drives.cpu(),
            # The being's life, as distinct from its weights. Without these a restart
            # keeps everything it learned and loses everything it *was*: its
            # calibration history, which streams it had found worth attending to, the
            # running scales that make "surprising" mean anything, and how it was a
            # moment ago. "Over time" is exactly this surviving.
            "self_model": self.self_model.state(),
            "correctness": self.correctness.state(),
            "curiosity": self.curiosity.state(),
            "narrator": self.narrator.state(),
            "self_system": self.model.self_system.state(),
            "self_state": (
                None if self._last_self_state is None else self._last_self_state.cpu()
            ),
            "last_surprise": self._last_surprise,
            "learning_progress": self._learning_progress,
            # The bars a passage and an utterance must clear to be kept as an episode:
            # without them each restart keeps everything it reads until they climb back.
            "remembering": {"reading": self._reading_threshold,
                            "hearing": self._hearing_threshold},
            "narrative_horizon": self.narrative_horizon,             # continuity
            # Which senses, and for borrowed ones the frozen encoders' specs and
            # fingerprints: the hosts are checked against them on resume. The
            # encoders' weights are never in this file.
            "senses": self.senses_record(),
            # The connections it formed (which, in what order, how much each matters,
            # the history); their weights are in "model".
            "connectome": connectomics.state(self.model),
            # >>> body change: the body it is in and every change of body it has lived
            # (brain/embodiment/change_body.py); absent for a brain that never changed.
            **({"body": self.body_record} if getattr(self, "body_record", None) else {}),
            **({"body_history": self.body_history} if getattr(self, "body_history", None)
               else {}),
            # <<< body change
        }
        result = safe_save(payload, path, keep=keep, milestone=milestone)
        if not result["saved"]:
            print(
                f"\n!! CHECKPOINT REFUSED: {result['reason']}. "
                f"The previous good checkpoint is intact at {path}.\n"
                f"   Training is producing unusable weights — stop and investigate "
                f"rather than letting it run.\n"
            )
            return result
        if frozen is not None:
            frozen.saved()                   # the rotation moves on past tonight's layers

        if len(self.episodic):
            self.episodic.save(path.with_suffix(path.suffix + ".episodes"))
        # Also written beside the checkpoint as readable JSON. The checkpoint is
        # disposable — it is rewritten every consolidation and its tensors change shape
        # whenever the architecture does — and the autobiography must outlive both.
        self.self_model.save(path.with_suffix(path.suffix + ".self.json"))
        return result

    def _whole_keys(self):
        """The state-dict keys of the whole brain this trainer holds (with the senses
        trained elsewhere, by their usual names)."""
        keys = set(self.model.state_dict())
        if self.regions is not None:
            from .regionparallel.runner import build_region

            for region in self.regions.names():
                with torch.device("meta"):
                    keys |= {f"{region}.{k}" for k in build_region(region, self.cfg).state_dict()}
        return keys

    def _moments_by_name(self, checkpoint: dict) -> Optional[dict]:
        """The checkpoint's optimizer state re-laid for this trainer's groups by
        parameter name — every core parameter keeps its moments when the senses
        around it were replaced. None when the old layout cannot be rebuilt."""
        from .config import config_from_stored
        from .regionparallel import assemble

        stored = checkpoint.get("config") or {}
        try:
            # The names it saved its moments under, where it saved them and they fit: a layout
            # rebuilt from its config is read against its model, and a change of senses has
            # already dropped the lost senses' tensors from that (their parameters added since
            # an older brain, ``ADDED_SINCE``, then looked never made, and the groups came up
            # short).
            saved = checkpoint.get("optimizer_names")
            groups = checkpoint["optimizer"].get("param_groups") or []
            if saved and [len(g) for g in saved] == [len(g.get("params") or []) for g in groups]:
                names = [list(g) for g in saved]
            else:
                old = config_from_stored(stored)
                names = _with_pathways(layout_before(assemble.layout(old), checkpoint["model"]), checkpoint)
            return assemble.merge_optimizer_states([(names, checkpoint["optimizer"])], self._group_names)
        except Exception as error:      # never crash a load over moments
            print(f"Optimizer moments not carried across the change of senses ({error}); "
                  f"they start fresh.")
            return None

    def _moments_without_added(self, checkpoint: dict) -> Optional[dict]:
        """The checkpoint's optimizer state re-laid by name for a brain that has grown
        parameters since (``checkpoint.ADDED_SINCE``); None when nothing was added or
        the old layout still does not fit."""
        from .regionparallel import assemble

        old = layout_before(self._group_names, checkpoint.get("model") or {})
        if old == self._group_names or not checkpoint.get("optimizer"):
            return None
        try:
            return assemble.merge_optimizer_states([(old, checkpoint["optimizer"])],
                                                   self._group_names)
        except ValueError:
            return None

    def _whole_state(self):
        """The model, EMA copy and optimizer state of the whole brain, in the
        single-machine layout — assembled from the senses trained elsewhere, at this
        step, when there are any (``brain/regionparallel/assemble.py``)."""
        if self.regions is None or not self.regions.names():
            return (self.model.state_dict(), self.target.state_dict(),
                    self.optimizer.state_dict())
        from .regionparallel import assemble
        from .regionparallel.handles import RegionLost

        while True:
            try:
                gathered = self.regions.gather(self.steps)
                break
            except RegionLost as lost:
                # A save waits for the sense like a step does — or, with
                # --fallback-local, takes it back here — and is never written without it.
                state = self.regions.recover(lost)
                if state is not None:
                    self._adopt_local(lost.region, state)
                if self.regions is None or not self.regions.names():
                    return self._whole_state()
        model_state = self.model.state_dict()
        target_state = self.target.state_dict()
        optimizer_state = self.optimizer.state_dict()
        parts = [(self._group_names, optimizer_state)]
        if gathered:
            for region, state in gathered.items():
                model_state.update({f"{region}.{k}": v for k, v in state["module"].items()})
                target_state.update(state["target"])
                if state.get("optimizer"):
                    parts.append((state["optimizer_names"], state["optimizer"]))
        return model_state, target_state, assemble.merge_optimizer_states(
            parts, assemble.layout(self.cfg))

    def _rates_from_schedule(self) -> None:
        """Each optimizer group's learning rate as this trainer's schedule gives it at the step
        the schedule has reached. A checkpoint keeps the rates its own schedule had set, and the
        schedule sets them again only after the next step: a life whose warm-up was planned
        anew (``run_life.planned_warmup``) would take its first step at the old rate (1% of the
        full one, 20 steps into a warm-up of 2,000). Nothing for a schedule that is not a
        ``LambdaLR``'s."""
        scheduler = self.scheduler
        lambdas = getattr(scheduler, "lr_lambdas", None)
        if not lambdas or len(lambdas) != len(self.optimizer.param_groups):
            return
        step = int(getattr(scheduler, "last_epoch", 0))
        rates = [float(base) * float(rule(step)) for base, rule in zip(scheduler.base_lrs, lambdas)]
        for group, rate in zip(self.optimizer.param_groups, rates):
            group["lr"] = rate
        scheduler._last_lr = list(rates)

    def load(self, path: Path) -> None:
        """Resume the life saved at ``path`` (or the newest generation of it that loads, then the
        newest of its history; a fresh life only when there is no save of it at all: where there are
        saves and none loads, ``RuntimeError``, never a new life whose saves would rotate the old
        one's away): the brain's weights through every change of senses, modalities, formed
        pathways and growth since it was saved, the slow target, the optimizer, scheduler and scaler
        where they still fit, the curriculum's age and every part of the self (its self-model from the
        JSON copy beside the checkpoint when there is one), and the episodic store."""
        path = Path(path)
        pipeline = getattr(self, "core_pipeline", None)
        frozen = getattr(self, "frozen", None)
        if (pipeline is not None and (pipeline.installed or getattr(pipeline, "parts", None))) or frozen is not None \
                or getattr(self, "device_map", None) is not None:      # the brain across cards
            # Mapped from the file, not read into memory: the shards' parts go to them from
            # the page cache, and only this machine's are copied into its tensors (the
            # moments of layers frozen tonight stay in the file: brain/growth/frozen.py).
            checkpoint, source = load_newest_valid(path, map_location="cpu", mmap=True)
        else:
            checkpoint, source = load_newest_valid(path, map_location=self.device)
        if checkpoint is None:
            saves = generations(path) + history(path)
            if saves:
                # A life is there and does not load (a bad disk, a version that cannot read it):
                # starting a new one here would save over it, and its saves would leave the
                # rotation for the history, whose policy drops them in a week.
                raise RuntimeError(f"{len(saves)} save(s) of this life are at {path} and none of them loads "
                                   f"(each said why above): not starting a new life over them. They are kept "
                                   f"as they are (docs/data.md).")
            print(f"No loadable checkpoint at {path}; starting fresh.")
            self.begin_life()
            return
        if source != path:
            print(f"Recovered from {source.name} — the newest generation was unusable.")
        from .checkpoint import replace_senses

        checkpoint = replace_senses(checkpoint, getattr(self.cfg, "senses", "grown"))
        checkpoint = modalities.change_modalities(checkpoint, self.cfg, self._whole_keys())
        record = checkpoint.get("senses") or {}
        if self.borrowed and record.get("mode") == "pretrained":
            digests = {name: (entry or {}).get("digest")
                       for name, entry in (record.get("encoders") or {}).items()}
            for name, note in sight_changes(record, self.cfg).items():
                # Its sight was changed by its owner (sharper, or a grid it grew into): the
                # encoder it grew up with is another function now; the new one is used.
                digests.pop(name, None)
                print(note)
            self._sense_digests.update({k: v for k, v in digests.items() if v})
            if self.sense_features is not None:
                self.sense_features.expect(self._sense_digests)
        # >>> connectome: the pathways it formed exist (model and optimizer, in the
        # checkpoint's order) before their weights and moments load
        connectomics.adopt(self, checkpoint)
        # <<< connectome
        if pipeline is not None and (pipeline.installed or getattr(pipeline, "parts", None)):
            # The workspace's later layers are on core shards: each gets its part (weights,
            # slow copy, moments by name), and the rest loads here as one machine's.
            pipeline.load_stages(self, checkpoint)
        if frozen is not None:
            # Tonight's frozen layers keep their moments on disk, by name; the rest load here.
            frozen.take(checkpoint)
        # >>> growth: moments by name when the saved groups were laid out otherwise (a
        # brain that grew appended its new parameters; this trainer has them in place)
        saved_names = checkpoint.get("optimizer_names")
        if (saved_names and checkpoint.get("optimizer") and saved_names != self._group_names
                and (self.regions is None or not self.regions.names())
                and "senses_replaced" not in checkpoint and "modalities_changed" not in checkpoint):
            from .regionparallel import assemble

            try:
                checkpoint["optimizer"] = assemble.merge_optimizer_states(
                    [(saved_names, checkpoint["optimizer"])], self._group_names)
            except ValueError as error:
                print(f"Optimizer moments not re-laid by name ({error}).")
        # <<< growth
        if ("senses_replaced" in checkpoint or "modalities_changed" in checkpoint) \
                and checkpoint.get("optimizer"):
            # The core keeps its Adam moments: matched by parameter name against the
            # layout of the brain that wrote them, not by position (after the pathways it
            # formed are back, so theirs are kept too).
            checkpoint["optimizer"] = self._moments_by_name(checkpoint)
            if checkpoint["optimizer"] is None:
                checkpoint.pop("optimizer")
        if self.regions is not None and self.regions.names():
            checkpoint = self._load_regions(checkpoint)
        loaded, skipped, missing = load_compatible(self.model, checkpoint["model"])
        if skipped or missing:
            print(
                f"Loaded {loaded} tensors; {len(skipped)} incompatible, "
                f"{len(missing)} newly initialized (architecture changed)."
            )
        if "narrative" in checkpoint:
            load_compatible(self.narrative, checkpoint["narrative"])
        if "target" in checkpoint:
            load_compatible(self.target, checkpoint["target"])
        else:
            self.target = EmaTarget(self.model, self._target_modules(), self.cfg.ema_momentum).to(
                device=self.device, dtype=self.cfg.torch_dtype
            )

        for name, holder in (("optimizer", self.optimizer), ("scheduler", self.scheduler), ("scaler", self.scaler)):
            if name in checkpoint:
                try:
                    holder.load_state_dict(checkpoint[name])
                except (ValueError, KeyError):
                    relaid = self._moments_without_added(checkpoint) if name == "optimizer" else None
                    try:
                        if relaid is None:
                            raise ValueError
                        holder.load_state_dict(relaid)
                        print("Optimizer moments carried by name; parameters added since "
                              "this checkpoint (its introspective sense) start fresh.")
                    except (ValueError, KeyError):
                        print(f"{name.capitalize()} state incompatible; starting fresh.")
                        continue
                if name == "optimizer":
                    dropped = drop_mismatched_moments(holder)
                    if dropped:
                        print(f"Restarted optimizer statistics for {dropped} reshaped "
                              f"parameter(s); every other parameter keeps its own.")
        self._rates_from_schedule()

        self.curriculum.load_state(checkpoint.get("curriculum", {}))
        self.steps = int(checkpoint.get("steps", 0))
        if self.regions is not None and self.regions.names():
            self.regions.load(self._region_parts, self.steps)
            self._region_parts = {}
        drives = checkpoint.get("drives")
        self.drives = None if drives is None else drives.to(self.device)

        # Continue being the same entity, not merely reload what it knew.
        self.self_model.load_state(checkpoint.get("self_model", {}))
        self.correctness.load_state(checkpoint.get("correctness", {}))
        self.curiosity.load_state(checkpoint.get("curiosity", {}))
        self.narrator.load_state(checkpoint.get("narrator", {}))
        self.model.self_system.load_state(checkpoint.get("self_system", {}))
        carried = checkpoint.get("self_state")
        self._last_self_state = None if carried is None else carried
        self._last_surprise = float(checkpoint.get("last_surprise", 0.0))
        self._learning_progress = float(checkpoint.get("learning_progress", 0.0))
        remembering = checkpoint.get("remembering") or {}
        self._reading_threshold = float(remembering.get("reading", 0.0))
        self._hearing_threshold = float(remembering.get("hearing", 0.0))
        self.narrative_horizon = int(checkpoint.get("narrative_horizon", 0))   # continuity
        # >>> body change: carried through every later save
        self.body_record = checkpoint.get("body")
        self.body_history = list(checkpoint.get("body_history") or [])
        # <<< body change

        # The JSON copy is authoritative when it is newer or the checkpoint predates
        # the self-system: it is the one file written to survive an architecture change.
        life = path.with_suffix(path.suffix + ".self.json")
        if life.exists():
            try:
                self.self_model = SelfModel.load(life)
            except (ValueError, OSError) as error:
                print(f"Could not read {life.name}: {error}. Keeping the checkpoint's copy.")
        self.self_model.sessions += 1

        store_path = source.with_suffix(source.suffix + ".episodes")
        if not store_path.exists():
            store_path = path.with_suffix(path.suffix + ".episodes")
        if store_path.exists():
            self.episodic = EpisodicStore.load(store_path, capacity=self.cfg.episodic_capacity)
            print(f"Recalled {len(self.episodic)} episodes.")


def sight_changes(record: dict, cfg) -> Dict[str, str]:
    """``{encoder: note}`` for each borrowed encoder a checkpoint recorded at another size or
    pool than ``cfg`` asks for now: the owner made its sight sharper (448 px, the same
    scene grid) or its scene grid grew (``brain/growth/ops.py``: ``sharpen``). The weights
    are the same; the function is not, so the fingerprint it grew up with is not held
    against the hosts."""
    from .regions.frozen import grid_side, specs_for

    now = specs_for(cfg)
    out: Dict[str, str] = {}
    for name, entry in (record.get("encoders") or {}).items():
        was, spec = (entry or {}).get("spec") or {}, now.get(name)
        if not spec or spec.get("kind") != "dinov2" or was.get("kind") != "dinov2":
            continue
        if (was.get("image_size"), was.get("pool")) == (spec.get("image_size"), spec.get("pool")):
            continue
        before, after = grid_side(was), grid_side(spec)
        out[name] = (f"Sight: {name} read frames at {was.get('image_size')} px pooled "
                     f"{was.get('pool')}x{was.get('pool')} ({before}x{before} scene tokens); now "
                     f"{spec.get('image_size')} px pooled {spec.get('pool')}x{spec.get('pool')} "
                     f"({after}x{after})"
                     + (". The brain is the same; its sight is sharper." if before == after else
                        ". Its scene grid grew."))
    return out
