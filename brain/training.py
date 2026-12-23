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

import math
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Iterable, Iterator, Optional, Tuple

import torch
import torch.nn.functional as F

from .brain import TARGET_MODULES, Brain
from .checkpoint import drop_mismatched_moments, load_compatible, load_newest_valid, safe_save
from .config import Config, write_config_sidecar
from .curriculum import Curriculum
from .hardware import optimizer_state_bytes
from .data.tokenizer import ByteTokenizer, tokenizer_for
from .ema import EmaTarget
from .losses import (
    NegativeQueue,
    bits_per_byte,
    ctc_loss,
    effective_rank,
    masked_contrastive_loss,
    masked_mel_loss,
    masked_reconstruction_loss,
    identity_invariance_loss,
    object_mask_regularization,
    variance_covariance,
)
from .curiosity import Curiosity
from .regions.basal_ganglia import mask_actions
from .memory.episodic import familiarity
from .teacher import LanguageTeacher, TeacherSpec, reading_losses
from .memory import EpisodicStore, NarrativeCortex, batch_boundaries
from .selfhood import CorrectnessLog, SelfModel, SelfNarrator
from .optim import build_optimizer, parameter_groups
from .schedule import warmup_cosine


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


# Reading speed used to convert bytes of prose into lived seconds.
WORDS_PER_MINUTE = 250.0
BYTES_PER_WORD = 5.0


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
    ):
        self.cfg = cfg
        self.device = device
        self.model = model.to(device=device, dtype=cfg.torch_dtype)
        # Hippocampus.forward deliberately runs the recurrence in fp32, but the blanket
        # cast above takes the cell's weights to bf16 with everything else, and fp32
        # activations then meet bf16 weights inside the GRU kernel. Keep it in fp32 so
        # the intent there actually holds.
        self.model.hippocampus.memory_cell.float()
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
        self.target = EmaTarget(self.model, TARGET_MODULES, cfg.ema_momentum).to(
            device=device, dtype=cfg.torch_dtype
        )

        self.audiovisual_queue = NegativeQueue(cfg.model_dim, cfg.negative_queue_size).to(device)
        self.grounding_queue = NegativeQueue(cfg.model_dim, cfg.negative_queue_size).to(device)

        groups = parameter_groups(self.model, cfg.weight_decay)
        groups[0]["params"] += [
            p for p in self.narrative.parameters() if p.requires_grad and p.ndim > 1
        ]
        groups[1]["params"] += [
            p for p in self.narrative.parameters() if p.requires_grad and p.ndim <= 1
        ]
        trainable = groups[0]["params"] + groups[1]["params"]
        self.optimizer, optimizer_name = build_optimizer(
            groups, cfg.learning_rate, cfg.weight_decay, cfg.use_8bit_optimizer
        )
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
        # Say what the state actually costs. build_optimizer falls back silently from
        # bitsandbytes to torchao to plain AdamW, and plain AdamW keeps fp32 moments —
        # 13.4 bytes per parameter against 7.4. The presets are sized for the 8-bit
        # path, so on a machine where no 8-bit backend loads (aarch64 often has no
        # bitsandbytes wheel) a configuration that fits on paper overflows in practice.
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
               "  !! no 8-bit optimizer backend loaded; the presets are sized for 7.4 "
               "bytes/param, so expect ~80% more state than the preset note claims")
        )

        self.steps = 0
        self.drives: Optional[torch.Tensor] = None
        self.metrics: Dict[str, float] = {}

        # Where each film has got to: stream id -> (next expected chunk, memory,
        # narrative state). This is what lets the being watch a film *as a film* rather
        # than as a bag of sixteen-second clips — the recurrent trace continues across
        # chunks while backpropagation still stops at the chunk boundary.
        self.streams: Dict[str, tuple] = {}
        self.stream_limit = 512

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
        self.teacher = LanguageTeacher.load(
            TeacherSpec(name=cfg.teacher, quantize=cfg.teacher_quantize,
                        temperature=cfg.distillation_temperature,
                        max_resident_gb=cfg.teacher_max_gb)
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
        self.self_model = SelfModel()
        self.narrator = SelfNarrator()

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
    def _target_workspace(self, **kwargs) -> torch.Tensor:
        """Workspace latent from the EMA copy — the world model's prediction target."""
        regions = self.target
        visual = regions["visual_cortex"](kwargs["video"], decode=False)
        acoustic = regions["auditory_cortex"](kwargs["audio"], mask_input=False)
        gate = kwargs["language_gate"]
        if float(gate.reshape(-1)[0]) > 0.0:
            language = regions["language_cortex"](kwargs["text"])
            text_tokens = language["tokens"] * gate.reshape(-1, 1, 1)
            text_padding = language["padding_mask"]
        else:
            shape = (kwargs["text"].shape[0], kwargs["text"].shape[1], self.cfg.model_dim)
            text_tokens = torch.zeros(shape, device=self.device, dtype=visual["latent"].dtype)
            text_padding = torch.zeros(shape[:2], dtype=torch.bool, device=self.device)
        return regions["prefrontal_cortex"](
            slots=visual["slots"][:, -1],
            audio_frames=acoustic["frames"],
            text_tokens=text_tokens,
            sensor=regions["thalamus"](kwargs["sensors"]),
            brainstem=regions["brainstem"](
                kwargs["telemetry"], kwargs["drives"], kwargs["age_fraction"]
            ),
            memory_tokens=None,
            audio_padding=acoustic["padding_mask"],
            text_padding=text_padding,
        )["latent"]

    def _optimize(self, loss: torch.Tensor) -> float:
        self.optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        # Unscale before clipping, or the clip threshold is applied to scaled gradients
        # and means nothing.
        self.scaler.unscale_(self.optimizer)
        norm = torch.nn.utils.clip_grad_norm_(self._trainable, self.cfg.grad_clip)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.scheduler.step()
        self.target.update(self.model)
        self.steps += 1
        return float(norm)

    def _autocast(self):
        return torch.autocast(
            device_type=self.device.type,
            dtype=self.amp_dtype,
            enabled=self.device.type == "cuda",
        )

    # -------------------------------------------------------------- dispatch
    def step(self, source: str, batch: Dict[str, object]) -> Dict[str, float]:
        handler = {
            "media": self.media_step,
            "text": self.text_step,
            "speech": self.speech_step,
        }.get(source)
        if handler is None:
            raise ValueError(f"no training step for corpus {source!r}")
        self.model.train()
        metrics = handler(batch)
        # Age advances on everything experienced, not on film alone. Only media_step
        # used to report, so a reading-stage diet — where film is 15-25% of steps —
        # aged the being four to six times slower than intended, and the hours it
        # spent reading and listening counted as no experience at all.
        self.curriculum.observe(experience_seconds(source, batch, self.cfg))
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

        streams, chunks = batch.get("stream"), batch.get("chunk")
        if streams is None or chunks is None:
            return memory, narrative, resumed

        for row in range(batch_size):
            key = streams[row] if isinstance(streams, (list, tuple)) else str(streams)
            stored = self.streams.get(key)
            if stored is None:
                continue
            expected, saved_memory, saved_narrative = stored
            if int(chunks[row]) != expected:
                continue
            memory[row] = saved_memory.to(self.device, dtype)
            narrative[row] = saved_narrative.to(self.device, dtype)
            resumed += 1
        return memory, narrative, resumed

    @torch.no_grad()
    def _remember_streams(self, batch, memory, narrative, length: int) -> None:
        """Store the detached trace so the next chunk of each film continues from it."""
        streams, chunks = batch.get("stream"), batch.get("chunk")
        if streams is None or chunks is None:
            return
        for row in range(memory.shape[0]):
            key = streams[row] if isinstance(streams, (list, tuple)) else str(streams)
            self.streams[key] = (
                int(chunks[row]) + 1,
                memory[row].detach().cpu(),
                narrative[row].detach().cpu(),
            )
        # Films the loader has moved on from would otherwise accumulate forever.
        if len(self.streams) > self.stream_limit:
            for key in list(self.streams)[: len(self.streams) - self.stream_limit]:
                del self.streams[key]

    # ------------------------------------------------------- media (sequences)
    def media_step(self, batch: Dict[str, object]) -> Dict[str, float]:
        """Truncated BPTT over consecutive windows of lived experience."""
        video = batch["video"].to(self.device, non_blocking=True)
        audio = batch["audio"].to(self.device, non_blocking=True)
        text = batch["text"].to(self.device, non_blocking=True)
        sensors = batch["sensors"].to(self.device, non_blocking=True)
        audio_present = batch["audio_present"].to(self.device, dtype=torch.bool)
        text_present = batch["text_present"].to(self.device, dtype=torch.bool)

        batch_size, length = video.shape[0], video.shape[1]
        telemetry, drives, age = self._context(batch_size)
        gates = self.curriculum.gates()
        grounding_gate = gates["grounding"]
        dtype = self.cfg.torch_dtype

        totals: Dict[str, torch.Tensor] = {}
        states = []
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

        def accumulate(name: str, value: torch.Tensor) -> None:
            totals[name] = totals.get(name, 0.0) + value

        with self._autocast():
            for index in range(length):
                gate = torch.full((batch_size, 1), grounding_gate, device=self.device, dtype=dtype)
                current = self.model.encode(
                    video=video[:, index].to(dtype),
                    audio=audio[:, index].to(dtype),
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
                )
                states.append(current)
                memory = current["memory"]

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
                own_correct = own_evidence = None
                if grounding_gate > 0.0:
                    described = self.model.language_production.describe_terms(
                        current["memory_latent"], text[:, index], text_present[:, index],
                        context=current["workspace_tokens"],
                    )
                    # Whether that answer was actually right — the label that turns a
                    # confidence number into self-knowledge.
                    own_correct = described["correct"]
                    own_evidence = described["evidence"]

                observation = self.model.self_system.observe(
                    # The hippocampal memory, not its projection: the self-system is
                    # sized on memory_dim, and memory_latent is model_dim.
                    current["memory"].detach(),
                    surprise=self._recent_surprise(batch_size),
                    learning_progress=self._learning_progress,
                    expected_progress=float(current["expected_progress"].detach().float().mean()),
                    familiarity=self._familiarity(current),
                    action=mask_actions(current["action_logits"]).argmax(dim=-1).detach(),
                    evidence=own_evidence,
                    drives=drives,
                    age_fraction=self.curriculum.age_fraction,
                )
                self_state = observation["tensor"].detach()
                affect_gain = observation["gain"]
                # The hypothalamus actually regulates. Its delta moves the drive vector
                # the *next* window is perceived under, inside this sequence's graph, so
                # the head is trained by whether that regulation helped rather than
                # being a number nudged onto a detached buffer.
                drives = (drives + 0.01 * current["drive_delta"]).clamp(0.0, 1.0)
                observation["correct"] = own_correct
                # Keep the running record the calibration measures are read from.
                # Computing correctness for the loss and never storing it left the
                # headline self-modelling number — does confidence predict its own
                # errors — with nothing to be computed from.
                if own_correct is not None and observation["metacognition"] is not None:
                    self.correctness.record(
                        observation["metacognition"]["confidence"].detach(), own_correct
                    )
                    self.self_model.observe_outcome(
                        "grounded_production",
                        correct=float(own_correct.mean()),
                        confidence=float(
                            observation["metacognition"]["confidence"].detach().float().mean()
                        ),
                    )
                # How wrong, not merely whether. A model that can forecast the size of
                # its error knows more about itself than one that can only forecast
                # the fact of it.
                observation["error"] = None if own_correct is None else 1.0 - own_correct
                self_observations.append(observation)

                decoded = current["decoded_frames"]
                accumulate(
                    "pixels",
                    F.smooth_l1_loss(current["visual_reconstruction"], video[:, index, decoded].to(dtype)),
                )
                accumulate(
                    "audio_recon",
                    masked_mel_loss(
                        current["mel_reconstruction"], current["mel"], current["mel_mask"]
                    ),
                )

                entropy, usage = object_mask_regularization(current["decoder_masks"])
                accumulate("mask_entropy", entropy)
                accumulate("slot_usage", usage)
                # The same object at two moments of the window is a free positive pair —
                # different pose, different light, same thing. This is what makes the
                # identity embedding invariant rather than a pixel-similarity check.
                accumulate("identity", identity_invariance_loss(current["identity"]))

                accumulate(
                    "audio_visual",
                    masked_contrastive_loss(
                        self.model.association.video_projector(current["video"]),
                        self.model.association.audio_projector(current["audio"]),
                        audio_present[:, index],
                        self.cfg.contrastive_temperature,
                        self.audiovisual_queue.negatives(),
                    ),
                )

                # Memory is asked what it saw, what it heard, and what was said. The
                # third was built and never scored — 5.5M parameters that could not
                # learn, on the one modality a question is most likely to be about.
                accumulate(
                    "memory_recall",
                    (
                        F.smooth_l1_loss(
                            self.model.hippocampus.reconstruct_video_latent(current["memory"]),
                            current["video"].detach(),
                        )
                        + masked_reconstruction_loss(
                            self.model.hippocampus.reconstruct_audio(current["memory"]),
                            current["audio"],
                            audio_present[:, index],
                        )
                        + masked_reconstruction_loss(
                            self.model.hippocampus.reconstruct_text(current["memory"]),
                            current["text"],
                            text_present[:, index],
                        )
                    )
                    / 3.0,
                )

                if grounding_gate > 0.0:
                    grounded = self.model.association.ground_words_to_objects(
                        current["object_slots"], current["text_tokens"], current["text_padding"]
                    )
                    accumulate(
                        "grounding",
                        masked_contrastive_loss(
                            self.model.association.object_projector(grounded["grounded_utterance"]),
                            self.model.association.text_projector(current["text"]),
                            text_present[:, index],
                            self.cfg.contrastive_temperature,
                            self.grounding_queue.negatives(),
                        ),
                    )
                    # Conditioned on the whole workspace, so describing a scene can
                    # attend to the object being described rather than working from one
                    # pooled summary of everything at once. Computed in the self-loop
                    # above, once.
                    accumulate("production", described["loss"])

            # World model: predict the next window's workspace, as seen by the EMA
            # target. Both the loss and the surprise that segments episodes come from
            # here, which is why the two are always consistent.
            surprise = torch.zeros(batch_size, length, device=self.device)
            for index in range(length - 1):
                target = self._target_workspace(
                    video=video[:, index + 1].to(dtype),
                    audio=audio[:, index + 1].to(dtype),
                    text=text[:, index + 1],
                    sensors=sensors[:, index + 1].to(dtype),
                    telemetry=telemetry.to(dtype),
                    drives=drives.to(dtype),
                    age_fraction=age.to(dtype),
                    language_gate=torch.full((batch_size, 1), grounding_gate, device=self.device, dtype=dtype),
                )
                predicted = self.model.cerebellum.predict_next_passive(states[index]["memory"])
                accumulate("world", F.smooth_l1_loss(predicted, target))
                surprise[:, index] = self.model.cerebellum.surprise(predicted, target).detach()

            # Slot dynamics across *windows*, not frames. Within a window slot identity
            # is chained, so a one-step objective would be solved by the identity map;
            # across windows the slots are recomputed and prediction is real work.
            horizon = min(self.cfg.slot_prediction_horizon, max(length - 1, 1))
            for step in range(1, horizon + 1):
                if length - step < 1:
                    break
                predicted = torch.stack(
                    [
                        self.model.cerebellum.predict_slots(
                            states[i]["object_slots"][:, -1], steps=step
                        )
                        for i in range(length - step)
                    ]
                )
                actual = torch.stack(
                    [states[i + step]["object_slots"][:, -1].detach() for i in range(length - step)]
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

            # Affect's memory outlet, applied before the objective is summed. What it
            # felt strongly about, it should be able to recall — so salience weights the
            # recall objective rather than merely deciding what gets written, which is a
            # no_grad decision and could never train the head.
            if self_observations:
                salience = torch.stack(
                    [o["salience"].mean() for o in self_observations]
                ).mean().clamp(0.25, 2.0)
                totals["memory_recall"] = totals["memory_recall"] * salience

            workspaces = torch.stack([state["workspace"] for state in states], dim=1)
            variance, covariance = variance_covariance(workspaces.reshape(-1, self.cfg.model_dim))

            count = float(length)
            loss = (
                self.cfg.pixel_reconstruction_weight * totals["pixels"] / count
                + self.cfg.audio_reconstruction_weight * totals["audio_recon"] / count
                + self.cfg.world_loss_weight * totals.get("world", 0.0) / max(count - 1, 1)
                + self.cfg.slot_dynamics_weight * totals.get("slots", 0.0)
                + self.cfg.audiovisual_alignment_weight * totals["audio_visual"] / count
                + self.cfg.memory_reconstruction_weight * totals["memory_recall"] / count
                + self.cfg.mask_entropy_weight * totals["mask_entropy"] / count
                + self.cfg.slot_usage_weight * totals["slot_usage"] / count
                + self.cfg.variance_weight * variance
                + self.cfg.covariance_weight * covariance
                + self.cfg.narrative_weight * totals.get("narrative", 0.0)
                + self.cfg.identity_weight * totals["identity"] / count
            )

            # The self-objectives. Each is skipped when its label is absent rather than
            # faked, so a silent window trains no prosody head and an unscoreable step
            # trains no confidence head.
            self_loss, self_metrics = self._self_losses(self_observations, states)
            loss = loss + self_loss

            # Curiosity chooses. The policy over epistemic actions is trained by the
            # learning progress its choices produced, with the value head as baseline —
            # which is what closes the loop the self-system turns on: curiosity scores
            # progress, the policy picks where to attend, agency measures what that
            # changed, and appraisal turns it into affect that biases the next choice.
            policy = self._policy_loss(states, self_observations)
            loss = loss + self.cfg.policy_weight * policy["total"]
            self_metrics["policy"] = float(policy["policy"].detach())
            self_metrics["value_baseline"] = float(policy["value"].detach())
            self_metrics["policy_entropy"] = float(policy["entropy"].detach())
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
            loss = loss + 0.05 * totals["drive"]
            self_metrics["drive_forecast"] = float(totals["drive"].detach())

            inquiry = self._inquiry_loss(states)
            loss = loss + self.cfg.inquiry_weight * inquiry
            self_metrics["inquiry"] = float(inquiry.detach())
            if grounding_gate > 0.0:
                loss = loss + grounding_gate * (
                    self.cfg.speech_grounding_weight * totals["grounding"] / count
                    + self.cfg.speech_production_weight * totals["production"] / count
                )

        grad_norm = self._optimize(loss)

        with torch.no_grad():
            self.audiovisual_queue.enqueue(
                self.model.association.audio_projector(states[-1]["audio"])
            )
            if grounding_gate > 0.0:
                self.grounding_queue.enqueue(
                    self.model.association.text_projector(states[-1]["text"])
                )
            self._write_episodes(states, surprise, batch, self_observations)
            # Learning progress on this stream: how fast the world model's error is
            # falling here. Rewarding the derivative rather than the error is what
            # stops a noisy stream capturing attention forever.
            streams = batch.get("stream")
            key = (streams[0] if isinstance(streams, (list, tuple)) else "media") or "media"
            world_error = float(totals.get("world", torch.zeros(())).detach()) / max(count - 1, 1)
            self._learning_progress = self.curiosity.observe(str(key), world_error)
            self._last_self_state = self_state.detach().cpu()
            self._last_surprise = float(surprise[:, :-1].mean()) if surprise.shape[1] > 1 else 0.0
            self._remember_streams(batch, memory, narrative, length)
            self.drives = (
                self.drives + 0.01 * states[-1]["drive_delta"].detach().float()
            ).clamp(0.0, 1.0)
            # Flatten batch and sequence together before measuring spread. Taking the
            # standard deviation across the batch axis alone yields NaN at batch size 1
            # (Bessel's correction divides by n-1), which would silently blind the one
            # monitor that catches collapse.
            flat = workspaces.reshape(-1, self.cfg.model_dim).float()
            rank = effective_rank(flat)
            spread = (
                flat.std(dim=0).mean() if flat.shape[0] > 1 else torch.zeros((), device=flat.device)
            )

        return {
            "loss": float(loss.detach()),
            "pixels": float(totals["pixels"].detach()) / count,
            "audio_recon": float(totals["audio_recon"].detach()) / count,
            "world": float(totals.get("world", torch.zeros(())).detach()) / max(count - 1, 1),
            "slots": float(totals.get("slots", torch.zeros(())).detach()),
            "audio_visual": float(totals["audio_visual"].detach()) / count,
            "grounding": float(totals.get("grounding", torch.zeros(())).detach()) / count,
            "production": float(totals.get("production", torch.zeros(())).detach()) / count,
            "memory_recall": float(totals["memory_recall"].detach()) / count,
            "narrative": float(totals.get("narrative", torch.zeros(())).detach()),
            "identity": float(totals["identity"].detach()) / count,
            "resumed": resumed,
            **self_metrics,
            "workspace_std": float(spread),
            "workspace_rank": float(rank),
            "grad_norm": grad_norm,
        }

    def _policy_loss(self, states, observations=None):
        """Advantage-weighted policy gradient rewarded by learning progress.

        The reward is a scalar for the whole step rather than per-action credit: with
        one intrinsic signal and no environment there is nothing finer to attribute
        with, and pretending otherwise would be inventing structure. It is enough to
        move the policy toward whatever it was doing when understanding improved.
        """
        from .regions.basal_ganglia import policy_loss

        logits = torch.stack([s["action_logits"] for s in states], dim=1)
        value = torch.stack([s["value"] for s in states], dim=1)
        reward = torch.full_like(value, float(self._learning_progress))

        # Affect's third outlet: how widely to explore. A frightened or bored being
        # should not weigh its options the same way an engaged one does, and scaling
        # the logits is the whole of what that means here. It is also what puts the
        # temperature head on the loss path — an outlet nothing consumes is decoration.
        if observations:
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
        logits = mask_actions(logits)
        action = logits.detach().argmax(dim=-1)

        return policy_loss(
            logits.reshape(-1, logits.shape[-1]),
            value.reshape(-1),
            action.reshape(-1),
            reward.reshape(-1),
        )

    def _inquiry_loss(self, states):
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

        total = torch.zeros((), device=self.device)
        for index in range(len(states) - 1):
            slots = states[index]["object_slots"]
            entity, chosen = self.model.inquiry.most_uncertain_slot(slots)
            question = self.model.inquiry(states[index]["memory_latent"], entity)

            with torch.no_grad():
                before = slots.float().var(dim=1).mean(dim=-1)
                after = states[index + 1]["object_slots"].float().var(dim=1).mean(dim=-1)
                rows = torch.arange(slots.shape[0], device=slots.device)
                # How much the uncertainty about *that* slot fell. Normalized, so the
                # target is "what fraction of the confusion resolved" rather than a
                # quantity that shrinks with the model over a lifetime.
                resolved = (
                    (before[rows, chosen] - after[rows, chosen])
                    / before[rows, chosen].clamp_min(1e-6)
                ).clamp(0.0, 1.0)

            total = total + F.binary_cross_entropy(
                question["worth"].float().clamp(1e-6, 1 - 1e-6), resolved
            )
        return total / max(len(states) - 1, 1)

    def _self_losses(self, observations, states):
        """Score every self-objective that has a label available this step.

        The labels all come from the being's own next moment: the agency model is
        scored against the memory state it actually arrived in, the appraisal forecast
        against the appraisal that actually followed, and the prosody head against the
        mel the ear actually heard. Nothing here needs an annotation.
        """
        total = torch.zeros((), device=self.device)
        merged: Dict[str, float] = {}
        if not observations:
            return total, merged

        for index, observation in enumerate(observations):
            following = states[index + 1] if index + 1 < len(states) else None
            value, metrics = self.model.self_system.losses(
                observation,
                correct=observation.get("correct"),
                actual_error=observation.get("error"),
                actual_next_memory=(
                    following["memory"].detach() if following is not None else None
                ),
                mel=states[index].get("mel"),
                mel_mask=states[index].get("mel_mask"),
            )
            total = total + value
            merged = metrics
        return total / max(len(observations), 1), merged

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
        self, states, surprise: torch.Tensor, batch: Dict[str, object], observations=None
    ) -> None:
        """Close an episode wherever the world model was most surprised."""
        if surprise.numel() == 0 or len(self.episodic) >= self.episodic.capacity:
            return
        if observations:
            self._remember_self(observations)
        boundaries = batch_boundaries(surprise, self.cfg.event_boundary_percentile)
        paths = batch.get("path")
        for row, column in boundaries.nonzero(as_tuple=False).tolist():
            summary = self.model.hippocampus.summarize(states[column]["memory"][row])
            text = self.tokenizer.decode(batch["text"][row, column].tolist())
            self.episodic.write(
                summary,
                text=text,
                salience=float(surprise[row, column]),
                age_years=self.curriculum.age_years,
                source=paths[row] if isinstance(paths, (list, tuple)) else "media",
                # Keyed separately so "have I seen this before" is answerable from
                # appearance alone, not from the whole multimodal mixture.
                visual=states[column]["identity"][row, -1].mean(dim=0),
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
        """
        if not (self.teacher.ready and self.teacher.remote):
            yield from batches
            return
        iterator = iter(batches)
        try:
            pending = self._request_ahead(next(iterator))
        except StopIteration:
            return
        for item in iterator:
            upcoming = self._request_ahead(item)
            yield pending
            pending = upcoming
        yield pending

    def _request_ahead(self, item):
        source, batch = item
        if source == "text" and isinstance(batch, dict) and "teacher_targets" not in batch \
                and self._teaching():
            batch["teacher_targets"] = self.teacher.request_targets(
                self._text_tokens(batch), k=self.cfg.distillation_top_k,
                temperature=self.cfg.distillation_temperature)
        return item

    def text_step(self, batch: Dict[str, object]) -> Dict[str, float]:
        """Next-byte modelling over contiguous prose — reading for its own sake."""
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
            scaled = self.cfg.text_language_weight * loss
            distilled = terms.get("distillation")
            if distilled is not None:
                scaled = scaled + gate * self.cfg.distillation_weight * distilled

        grad_norm = self._optimize(scaled)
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
        audio = batch["audio"].to(self.device, non_blocking=True)
        # Characters for CTC (see AuditoryCortex.ctc_head). Batches from before the
        # split carry only "text", which was characters then.
        text = batch.get("ctc_text", batch["text"]).to(self.device, non_blocking=True)
        audio_lengths = batch["audio_length"].to(self.device)
        text_lengths = batch.get("ctc_length", batch["text_length"]).to(self.device)

        with self._autocast():
            encoded = self.model.auditory_cortex(
                audio.to(self.cfg.torch_dtype), lengths=audio_lengths, mask_input=True
            )
            frames = encoded["frames"]
            input_lengths = torch.tensor(
                [self.model.auditory_cortex.frames_for(int(n)) for n in audio_lengths],
                device=self.device,
            ).clamp(max=frames.shape[1])

            hearing = ctc_loss(
                self.model.auditory_cortex.log_probs(frames),
                text,
                input_lengths,
                text_lengths,
            )
            reconstruction = masked_mel_loss(
                encoded["mel_reconstruction"], encoded["mel"], encoded["mel_mask"]
            )
            loss = (
                self.cfg.hearing_weight * hearing
                + self.cfg.audio_reconstruction_weight * reconstruction
            )

        grad_norm = self._optimize(loss)
        heard_surprisal = float(hearing.detach())
        self._remember_heard(batch, encoded, heard_surprisal)
        self._hearing_threshold = 0.99 * self._hearing_threshold + 0.01 * heard_surprisal
        return {
            "loss": float(loss.detach()),
            "ctc": float(hearing.detach()),
            "audio_recon": float(reconstruction.detach()),
            "grad_norm": grad_norm,
        }

    # --------------------------------------------------------------- persistence
    def save(self, path: Path, keep: int = 3, milestone: Optional[Path] = None) -> dict:
        """Validated, rotated, atomic.

        Returns the result rather than assuming success: over a run measured in weeks
        the caller needs to know when a save was *refused*, because a refusal means the
        model has gone non-finite and every further step is wasted.
        """
        path = Path(path)
        write_config_sidecar(self.cfg, path)
        payload = {
            "config": asdict(self.cfg),
            "model": self.model.state_dict(),
            "narrative": self.narrative.state_dict(),
            "target": self.target.state_dict(),
            "optimizer": self.optimizer.state_dict(),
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

        if len(self.episodic):
            self.episodic.save(path.with_suffix(path.suffix + ".episodes"))
        # Also written beside the checkpoint as readable JSON. The checkpoint is
        # disposable — it is rewritten every consolidation and its tensors change shape
        # whenever the architecture does — and the autobiography must outlive both.
        self.self_model.save(path.with_suffix(path.suffix + ".self.json"))
        return result

    def load(self, path: Path) -> None:
        path = Path(path)
        checkpoint, source = load_newest_valid(path, map_location=self.device)
        if checkpoint is None:
            print(f"No loadable checkpoint at {path}; starting fresh.")
            return
        if source != path:
            print(f"Recovered from {source.name} — the newest generation was unusable.")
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
            self.target = EmaTarget(self.model, TARGET_MODULES, self.cfg.ema_momentum).to(
                device=self.device, dtype=self.cfg.torch_dtype
            )

        for name, holder in (("optimizer", self.optimizer), ("scheduler", self.scheduler), ("scaler", self.scaler)):
            if name in checkpoint:
                try:
                    holder.load_state_dict(checkpoint[name])
                except (ValueError, KeyError):
                    print(f"{name.capitalize()} state incompatible; starting fresh.")
                    continue
                if name == "optimizer":
                    dropped = drop_mismatched_moments(holder)
                    if dropped:
                        print(f"Restarted optimizer statistics for {dropped} reshaped "
                              f"parameter(s); every other parameter keeps its own.")

        self.curriculum.load_state(checkpoint.get("curriculum", {}))
        self.steps = int(checkpoint.get("steps", 0))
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
            self.episodic = EpisodicStore.load(store_path)
            print(f"Recalled {len(self.episodic)} episodes.")
