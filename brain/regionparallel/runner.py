"""A sense trained where it runs: its module, its EMA copy, its optimizer and schedule,
its own objectives.

``RegionRunner`` is the same object on a region host and inside the in-process
harness; only the way messages reach it differs. Per training step:

1. ``begin``     the step's inputs (its own modality, read from its own corpus copy),
                 the micro-batch partition, the sequence length
2. ``forward``   per window and micro-batch, with the core's top-down context
                 (detached): returns the token set (``brain/regions/senses.py``) and,
                 with the window's last micro-batch, the values of its local objectives
3. ``target``    per window, the EMA copy's contribution to the world model's target
4. ``backward``  per window and micro-batch, d(loss)/d(tokens) from the core; once a
                 window's micro-batches are all in, one backward through the window's
                 graph and its local objectives together
5. ``finish``    the squared gradient norm, for the global clip
6. ``apply``     scale by the global clip coefficient, step the optimizer and the
                 schedule, pull the EMA copy, count the step

A step that is not a media step for this region (text, or speech when this is vision)
is ``apply`` with no gradient: the optimizer leaves every parameter alone exactly as
the single-machine trainer's does for a parameter without gradient, and the schedule
and the EMA copy advance, as they do there.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from ..config import Config
from ..ema import EmaTarget
from ..optim import build_optimizer, parameter_groups
from ..regions import senses
from ..schedule import warmup_cosine


def build_region(region: str, cfg: Config) -> nn.Module:
    """A fresh trainable sense module for ``region`` (vision or hearing); ``ValueError``
    for any other."""
    if region == senses.VISION:
        from ..regions import VisualCortex

        return VisualCortex(cfg)
    if region == senses.HEARING:
        from ..regions import AuditoryCortex

        return AuditoryCortex(cfg)
    raise ValueError(f"{region} is not a region that trains on its own")


def merge_rows(parts: Sequence[Dict[str, object]]) -> Dict[str, object]:
    """Per-micro-batch outputs back into one batch, along the batch axis."""
    if len(parts) == 1:
        return dict(parts[0])
    merged: Dict[str, object] = {}
    for key, first in parts[0].items():
        if first is None or not torch.is_tensor(first):
            merged[key] = first
        elif key == "decoded_frames":          # an index into frames, the same for all
            merged[key] = first
        else:
            merged[key] = torch.cat([part[key] for part in parts], dim=0)
    return merged


def squared_norm(parameters) -> float:
    """Sum of squared per-tensor gradient norms, each taken in float32."""
    total = 0.0
    for param in parameters:
        if param.grad is not None:
            total += float(torch.linalg.vector_norm(param.grad.float())) ** 2
    return total


def partition_rows(batch: int, micro_batches: int) -> List[Tuple[int, int]]:
    """``micro_batches`` contiguous row ranges covering ``batch`` rows, sizes within 1."""
    count = max(1, min(int(micro_batches), batch))
    edges = [round(i * batch / count) for i in range(count + 1)]
    return [(edges[i], edges[i + 1]) for i in range(count)]


class RegionError(RuntimeError):
    """The region cannot do what it was asked (a missing window, a broken message)."""


class RegionRunner:
    """One sense's training, wherever it runs: its module, EMA copy, optimizer and
    schedule, driven step by step through ``begin``, ``forward``, ``target``,
    ``backward``, ``finish`` and ``apply`` (the module docstring). ``state`` restores
    one handed over or saved; ``RegionError`` on a CUDA device without bf16, since a
    float16 loss scale would have to be shared across machines."""

    def __init__(self, region: str, cfg: Config, device: torch.device, total_steps: int,
                 state: Optional[dict] = None, recompute: bool = False):
        """``recompute``: keep no window's activations between its forward and its
        backward — run the forward without a graph, and again, with one, from the same
        random state, when the window's gradient arrives. One more forward pass of
        this region per step; its activation memory becomes one window's instead of
        the whole sequence's (``placement`` turns it on when only that fits)."""
        self.region = senses.canonical(region)
        self.recompute = bool(recompute)
        self.cfg = cfg
        self.device = torch.device(device)
        # Built without touching this process's random stream: its weights arrive in
        # ``state`` from the core, and a harness in the core's own process must leave
        # the random draws of the step it is compared with exactly where they were.
        with torch.random.fork_rng(devices=[]):
            module = build_region(self.region, cfg)
        self.module = module.to(device=self.device, dtype=cfg.torch_dtype)
        self.module.train()
        # Held under its own name so the EMA copy's keys are the single-machine
        # trainer's own (``modules_.<region>.*``): a checkpoint assembles by name.
        self.holder = nn.Module()
        setattr(self.holder, self.region, self.module)
        self.ema = EmaTarget(self.holder, (self.region,), cfg.ema_momentum).to(
            device=self.device, dtype=cfg.torch_dtype)

        groups = parameter_groups(self.module, cfg.weight_decay)
        named = {id(p): f"{self.region}.{n}" for n, p in self.module.named_parameters()}
        self.names = [[named[id(p)] for p in group["params"]] for group in groups]
        self.optimizer, self.optimizer_name = build_optimizer(
            groups, cfg.learning_rate, cfg.weight_decay, cfg.use_8bit_optimizer)
        self.scheduler = warmup_cosine(self.optimizer, cfg.warmup_steps, total_steps,
                                       cfg.min_learning_rate_ratio)
        self.amp_dtype = (torch.float32 if self.device.type != "cuda" else
                          torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
        if self.amp_dtype == torch.float16:
            raise RegionError(
                "this GPU has no bf16: a region trained apart from the core would need a "
                "loss scale shared across machines, which is not built — train it on the "
                "coordinator (--place hearing=local / vision=local)")
        self.steps = 0
        self._reset()
        if state is not None:
            self.load_state(state)

    # ----------------------------------------------------------------- helpers
    def _reset(self) -> None:
        self.inputs: Optional[torch.Tensor] = None
        self.partition: List[Tuple[int, int]] = []
        self.length = 0
        self.windows: Dict[int, dict] = {}
        self.pending_targets: List[int] = []
        self.had_gradient = False

    def _autocast(self):
        return torch.autocast(device_type=self.device.type, dtype=self.amp_dtype,
                              enabled=self.device.type == "cuda")

    def _window(self, window: int, rows: Optional[Tuple[int, int]] = None) -> torch.Tensor:
        if self.inputs is None or not 0 <= window < self.length:
            raise RegionError(f"window {window} is not in this step")
        data = self.inputs[:, window] if rows is None else self.inputs[rows[0]:rows[1], window]
        return data.to(self.device, non_blocking=True).to(self.cfg.torch_dtype)

    # -------------------------------------------------------------------- step
    def begin(self, inputs: torch.Tensor, partition: Sequence[Sequence[int]],
              length: int) -> None:
        """A media step: ``inputs`` ``[B, L, ...]`` is this region's modality."""
        self._reset()
        self.optimizer.zero_grad(set_to_none=True)
        if inputs.shape[1] != length:
            raise RegionError(f"inputs hold {inputs.shape[1]} windows, the step {length}")
        self.inputs = inputs
        self.partition = [(int(a), int(b)) for a, b in partition]
        if not self.partition or self.partition[0][0] != 0 or \
                self.partition[-1][1] != inputs.shape[0]:
            raise RegionError("micro-batches do not cover the batch")
        self.length = int(length)
        # Every window's target, the first's too: the world model's trace of the place takes in
        # each window as the EMA copy perceives it, the first included (docs/training.md, round
        # six: the world model), where before only windows 1.. were predicted and needed one.
        self.pending_targets = list(range(self.length))

    def forward(self, window: int, micro: int, context: Optional[torch.Tensor]
                ) -> Tuple[Dict[str, Optional[torch.Tensor]], Optional[Dict[str, torch.Tensor]]]:
        """This micro-batch's tokens for ``window``; with the window's last micro-batch,
        the values of the region's own objectives (computed over the whole batch)."""
        if not 0 <= micro < len(self.partition):
            raise RegionError(f"micro-batch {micro} is not in this step")
        record = self.windows.setdefault(window, {"outputs": {}, "tokens": {}, "grads": {}})
        if micro in record["outputs"]:
            raise RegionError(f"window {window} micro-batch {micro} was already run")
        modulation = None if context is None else context.to(self.device, self.cfg.torch_dtype)
        if self.recompute:
            record.setdefault("replay", {})[micro] = (self._rng_state(), modulation)
        with torch.set_grad_enabled(not self.recompute):
            output, tokens = self._run(window, micro, modulation)
        record["outputs"][micro] = output
        record["tokens"][micro] = tokens

        values = None
        if len(record["outputs"]) == len(self.partition):
            with torch.set_grad_enabled(not self.recompute):
                terms, objective = self._objective(window, record["outputs"])
            record["objective"] = objective
            values = {name: value.detach() for name, value in terms.items()}
            record["outputs"] = {m: None for m in record["outputs"]}   # graph lives on
            if self.recompute:
                record["tokens"] = {m: None for m in record["tokens"]}
        return {k: (None if v is None else v.detach()) for k, v in tokens.items()}, values

    def _run(self, window: int, micro: int, modulation):
        with self._autocast():
            data = self._window(window, self.partition[micro])
            if self.region == senses.VISION:
                output = self.module(data, decode=True, modulation=modulation)
            else:
                output = self.module(data, mask_input=True, modulation=modulation)
            tokens = senses.tokens(self.region, output)
        return output, tokens

    def _objective(self, window: int, outputs: Dict[int, dict]):
        merged = merge_rows([outputs[m] for m in range(len(self.partition))])
        with self._autocast():
            video = self._window(window) if self.region == senses.VISION else None
            terms = senses.objectives(self.region, merged, video=video)
            objective = senses.local_objective(self.region, terms, self.cfg,
                                               float(self.length))
        return terms, objective

    def _rng_state(self):
        cuda = (torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None)
        return torch.get_rng_state(), cuda

    def _replay(self, window: int, record: dict) -> None:
        """Run the window's forward again, with its graph, from the random state its
        first forward started in — the same masks, the same slot noise — and leave
        this process's random stream where it was."""
        devices = [self.device] if self.device.type == "cuda" else []
        outputs, tokens = {}, {}
        with torch.random.fork_rng(devices=devices):
            for micro in range(len(self.partition)):
                (cpu, cuda), modulation = record["replay"][micro]
                torch.set_rng_state(cpu)
                if cuda is not None:
                    torch.cuda.set_rng_state(cuda, self.device)
                outputs[micro], tokens[micro] = self._run(window, micro, modulation)
            _, record["objective"] = self._objective(window, outputs)
        record["tokens"] = tokens

    @torch.no_grad()
    def target(self, window: int) -> Dict[str, Optional[torch.Tensor]]:
        """The EMA copy's tokens for ``window``: the world model's target."""
        with self._autocast():
            data = self._window(window)
            if self.region == senses.VISION:
                output = self.ema[self.region](data, decode=False)
            else:
                output = self.ema[self.region](data, mask_input=False)
            out = senses.target_tokens(self.region, output)
        if window in self.pending_targets:
            self.pending_targets.remove(window)
        return out

    def backward(self, window: int, micro: int,
                 grads: Dict[str, Optional[torch.Tensor]]) -> bool:
        """Take d(loss)/d(tokens) for one micro-batch; True once the window's backward
        (its micro-batches and its local objectives) has run."""
        record = self.windows.get(window)
        if record is None or micro not in record["tokens"]:
            raise RegionError(f"gradient for window {window} micro-batch {micro}, "
                              f"which did not run")
        record["grads"][micro] = grads
        if len(record["grads"]) < len(self.partition) or "objective" not in record:
            return False
        if self.recompute:
            self._replay(window, record)
        outputs, gradients = [], []
        for m in range(len(self.partition)):
            tokens, incoming = record["tokens"][m], record["grads"][m]
            for key in senses.GRADIENT_KEYS[self.region]:
                grad = incoming.get(key)
                if grad is not None:
                    outputs.append(tokens[key])
                    gradients.append(grad.to(self.device, tokens[key].dtype))
        outputs.append(record["objective"])
        gradients.append(None)
        torch.autograd.backward(outputs, gradients)
        del self.windows[window]
        self.had_gradient = True
        return True

    def finish(self) -> float:
        """Every window's backward is done: the squared gradient norm, for the clip."""
        if self.windows:
            missing = sorted(self.windows)
            raise RegionError(f"no gradient arrived for window(s) {missing}")
        return squared_norm(self.module.parameters())

    def apply(self, coefficient: float = 1.0) -> None:
        """The global clip coefficient, then one optimizer step, schedule step and EMA
        pull — also when this region had no gradient this step (see the docstring)."""
        if coefficient < 1.0:
            for param in self.module.parameters():
                if param.grad is not None:
                    param.grad.mul_(coefficient)
        self.optimizer.step()
        self.scheduler.step()
        self.ema.update(self.holder)
        self.steps += 1
        self.optimizer.zero_grad(set_to_none=True)
        self._reset()

    def abort(self) -> None:
        """Drop an unfinished step: its graphs and any gradient it left."""
        self.optimizer.zero_grad(set_to_none=True)
        self._reset()

    # ------------------------------------------------------------------ speech
    def speech(self, audio: torch.Tensor, audio_lengths: torch.Tensor,
               text: torch.Tensor, text_lengths: torch.Tensor) -> dict:
        """A whole speech step's forward and backward (hearing only): CTC and masked-mel
        reconstruction, exactly as ``LifespanTrainer.speech_step`` scores them."""
        if self.region != senses.HEARING:
            raise RegionError("only hearing trains on the speech corpus")
        self._reset()
        self.optimizer.zero_grad(set_to_none=True)
        audio_lengths = audio_lengths.to(self.device)
        with self._autocast():
            encoded = self.module(audio.to(self.device).to(self.cfg.torch_dtype),
                                  lengths=audio_lengths, mask_input=True)
            terms = senses.speech_objectives(self.module, encoded, text.to(self.device),
                                             audio_lengths, text_lengths.to(self.device))
            loss = (self.cfg.hearing_weight * terms["ctc"]
                    + self.cfg.audio_reconstruction_weight * terms["audio_recon"])
        loss.backward()
        self.had_gradient = True
        return {"loss": loss.detach(), "ctc": terms["ctc"].detach(),
                "audio_recon": terms["audio_recon"].detach(),
                "latent": encoded["latent"][0:1].detach(),
                "squared_norm": squared_norm(self.module.parameters())}

    # ------------------------------------------------------------------- state
    def state(self) -> dict:
        """Everything this region is, for a checkpoint or a hand-over."""
        return {
            "region": self.region,
            "steps": self.steps,
            "module": {k: v.detach().cpu() for k, v in self.module.state_dict().items()},
            "target": {k: v.detach().cpu() for k, v in self.ema.state_dict().items()},
            "optimizer": self.optimizer.state_dict(),
            "optimizer_names": self.names,
            "scheduler": self.scheduler.state_dict(),
        }

    def load_state(self, state: dict) -> None:
        """Restore what ``state`` holds. A missing EMA copy starts as the weights;
        optimizer moments that do not load (another layout) start fresh, and mismatched
        ones are dropped. When the core's step count differs (``align_steps``), the
        schedule is moved to it."""
        if state.get("region", self.region) != self.region:
            raise RegionError(f"state is for {state.get('region')}, not {self.region}")
        from ..checkpoint import drop_mismatched_moments, load_compatible

        load_compatible(self.module, state["module"])
        if state.get("target"):
            load_compatible(self.ema, state["target"])
        else:
            self.ema.update(self.holder, momentum=0.0)      # a fresh copy
        if state.get("optimizer"):
            try:
                self.optimizer.load_state_dict(state["optimizer"])
                drop_mismatched_moments(self.optimizer)
            except (ValueError, KeyError):
                pass                                            # starts fresh
        if state.get("scheduler"):
            self.scheduler.load_state_dict(state["scheduler"])
        self.steps = int(state.get("steps", 0))
        align = state.get("align_steps")
        if align is not None and int(align) != self.steps:
            self.align(int(align))
        self._reset()

    def align(self, steps: int) -> None:
        """Put the schedule and the step count at the core's ``steps`` — after this
        region was restored from an older state than the core's (a host that lost what
        it held). Its Adam moments stay those of the state it was restored from."""
        import warnings

        self.scheduler.last_epoch = steps - 1
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.scheduler.step()
        self.steps = steps

    def digest(self) -> str:
        """A short fingerprint of the weights, to tell two copies apart."""
        import hashlib

        hasher = hashlib.sha256()
        for name, value in sorted(self.module.state_dict().items()):
            hasher.update(name.encode())
            hasher.update(value.detach().float().sum().cpu().numpy().tobytes())
        return hasher.hexdigest()[:16]


def timed(fn, *args, **kwargs):
    """``fn(*args, **kwargs)`` and the seconds it took."""
    started = time.perf_counter()
    result = fn(*args, **kwargs)
    return result, time.perf_counter() - started
