"""Closed-loop embodied trainer.

The being perceives the world, the motor cortex proposes limb + voice commands, the
world reacts, and the brain learns from the consequences. Movement and vocalization
are learned by reinforcement (advantage actor-critic) while vision keeps refining
itself through pixel reconstruction. Curiosity from the cerebellum's world model
provides intrinsic motivation.
"""

from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn.functional as F

from .config import WorldConfig
from .world import World
from ..brain import Brain
from ..checkpoint import load_compatible
from ..config import Config, write_config_sidecar
from ..data import ByteTokenizer
from ..instrumentation import BrainProbe
from ..optim import build_optimizer
from ..losses import object_mask_regularization

# The only regions trained during embodied RL (motor_only): the sensorimotor loop.
# Everything else stays frozen so walking is fast and video-learned vision/language persist.
MOTOR_TRAINABLE = ("thalamus", "brainstem", "hippocampus", "basal_ganglia", "motor_cortex")


class EmbodiedTrainer:
    def __init__(
        self,
        model: Brain,
        cfg: Config,
        device: torch.device,
        world: Optional[World] = None,
        viz: Optional["object"] = None,
        gamma: float = 0.99,
        update_every: int = 8,
        entropy_coef: float = 1e-2,
        value_coef: float = 0.5,
        pixel_coef: float = 1.0,
        narrate_every: int = 150,
        motor_only: bool = True,
        lr: Optional[float] = None,
    ):
        self.model = model.to(device)
        self.cfg = cfg
        self.device = device
        self.world = world or World(cfg, WorldConfig())
        self.viz = viz
        self.motor_only = motor_only
        self.probe = BrainProbe(self.model)

        if motor_only:
            for name, param in self.model.named_parameters():
                param.requires_grad = name.split(".", 1)[0] in MOTOR_TRAINABLE
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        motor_lr = lr if lr is not None else (3e-4 if motor_only else cfg.learning_rate)
        self.optimizer, optimizer_name = build_optimizer(
            trainable, motor_lr, cfg.weight_decay, cfg.use_8bit_optimizer
        )
        print(
            f"Optimizer: {optimizer_name} · lr {motor_lr:g} · "
            f"{sum(p.numel() for p in trainable) / 1e6:.1f}M trainable"
            + (" (sensorimotor only)" if motor_only else "")
        )
        self.gamma = gamma
        self.update_every = update_every
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.pixel_coef = pixel_coef
        self.narrate_every = narrate_every

        self.memory: Optional[torch.Tensor] = None
        self.drives = torch.zeros(1, cfg.drive_dim, device=device)
        self.drives[:, 1] = 0.5
        self.developmental_seconds = 0.0
        self.steps = 0
        self.episodes = 0

        self._pred_workspace: Optional[torch.Tensor] = None
        self._ema_reward = 0.0
        self._ema_loss = 0.0
        self._tokenizer = ByteTokenizer(cfg.text_tokens)
        self._pending_chat: Optional[dict] = None
        self._chat_id = 0

    # --------------------------------------------------------- developmental
    def _telemetry(self) -> torch.Tensor:
        telemetry = torch.zeros(1, self.cfg.telemetry_dim, device=self.device)
        telemetry[:, 0] = time.time() % 86_400 / 86_400
        return telemetry

    def _age_years(self) -> float:
        return self.developmental_seconds / (365.2425 * 24 * 3600)

    def _age_fraction(self) -> torch.Tensor:
        fraction = min(self.developmental_seconds / self.cfg.target_experience_seconds, 1.0)
        return torch.full((1, 1), fraction, device=self.device)

    def _speech_gate(self) -> torch.Tensor:
        gate = (self._age_years() - self.cfg.speech_grounding_start_years) / max(
            self.cfg.speech_grounding_ramp_years, 1e-8
        )
        return torch.full((1, 1), min(max(gate, 0.0), 1.0), device=self.device)

    def _obs_tensors(self, obs: Dict[str, "object"]):
        video = torch.from_numpy(obs["video"]).unsqueeze(0).to(self.device)
        audio = torch.from_numpy(obs["audio"]).unsqueeze(0).to(self.device)
        sensors = torch.from_numpy(obs["sensors"]).unsqueeze(0).to(self.device)
        text = torch.zeros(1, self.cfg.text_tokens, dtype=torch.long, device=self.device)
        return video, audio, text, sensors

    # ------------------------------------------------------------------- run
    def run(self, max_steps: int = 0, save_path: Optional[Path] = None, save_every: int = 2_000) -> None:
        self.model.train()
        obs = self.world.reset()
        self.memory = None
        self._pred_workspace = None
        while True:
            done, info, reward = self._act(obs)
            obs = self._last_obs
            if done:
                self.episodes += 1
                obs = self.world.reset()
                self.memory = None
                self._pred_workspace = None
            if self.viz is not None:
                self._publish(info, reward)
            if save_path is not None and self.steps % save_every == 0 and self.steps > 0:
                self.save(save_path)
            if max_steps and self.steps >= max_steps:
                break
        if save_path is not None:
            self.save(save_path)

    def _act(self, obs: Dict[str, "object"]):
        video, audio, text, sensors = self._obs_tensors(obs)
        telemetry = self._telemetry()
        age = self._age_fraction()
        gate = self._speech_gate()

        # Hear anything the user typed/spoke from the dashboard.
        heard = self.viz.messages() if self.viz is not None else []
        user_text = " ".join(heard).strip()
        if user_text:
            text = self._tokenizer.encode(user_text).unsqueeze(0).to(self.device)
            gate = torch.ones(1, 1, device=self.device)  # attend when spoken to

        outputs = self.model.encode(
            video, audio, text, sensors, telemetry, self.drives, age, gate,
            self.memory, decode_visual=not self.motor_only,
        )
        memory = outputs["memory"]
        workspace = outputs["workspace"]

        # Reply when addressed, otherwise periodically describe the current scene
        # (both grounded in the being's live vision via memory_latent).
        utterance = None
        if user_text:
            with torch.no_grad():
                reply_ids = self.model.speak(outputs["memory_latent"], max_len=60, greedy=True)
            utterance = {"you": user_text, "being": ByteTokenizer.decode(reply_ids[0].tolist()).strip()}
        elif self.narrate_every and self.steps % self.narrate_every == 0:
            with torch.no_grad():
                narration_ids = self.model.speak(outputs["memory_latent"], max_len=40, greedy=False)
            utterance = {"being": ByteTokenizer.decode(narration_ids[0].tolist()).strip()}
        if utterance is not None:
            self._chat_id += 1
            utterance["id"] = self._chat_id
            self._pending_chat = utterance  # persists in every frame until replaced

        distribution = self.model.motor_cortex.distribution(memory)
        action = distribution.sample()
        log_prob = distribution.log_prob(action).sum(-1)
        entropy = distribution.entropy().sum(-1)
        value = outputs["value"]

        motor = action.clamp(-1.0, 1.0).squeeze(0).detach().cpu().numpy()
        next_obs, env_reward, done, info = self.world.step(motor)

        # Curiosity: prediction error of the pretrained world model, as intrinsic reward.
        curiosity = 0.0
        if self._pred_workspace is not None:
            curiosity = F.smooth_l1_loss(self._pred_workspace, workspace.detach()).item()
        self._pred_workspace = self.model.cerebellum.predict_next_passive(memory.detach())
        reward = env_reward + self.world.wc.curiosity_weight * curiosity

        next_memory = memory.detach()
        # One-step TD bootstrap from the next state's value: a cheap no-grad forward
        # (no vision decode, no checkpoint recompute) so we never hold two graphs.
        with torch.no_grad():
            if done:
                bootstrap = 0.0
            else:
                nv, na, nt, ns = self._obs_tensors(next_obs)
                nxt = self.model.encode(
                    nv, na, nt, ns, telemetry, self.drives, age, gate,
                    next_memory, decode_visual=False,
                )
                bootstrap = float(nxt["value"].reshape(-1)[0])

        returns = torch.tensor([reward + self.gamma * bootstrap], device=self.device)
        advantage = returns - value.detach()

        policy_loss = -(log_prob * advantage).mean() - self.entropy_coef * entropy.mean()
        value_loss = F.smooth_l1_loss(value, returns)
        loss = policy_loss + self.value_coef * value_loss
        if not self.motor_only:
            # Keep refining vision only when the full brain is unfrozen.
            pixel_loss = F.smooth_l1_loss(outputs["visual_reconstruction"], video)
            mask_entropy, slot_usage = object_mask_regularization(outputs["decoder_masks"])
            loss = (
                loss
                + self.pixel_coef * pixel_loss
                + self.cfg.mask_entropy_weight * mask_entropy
                + self.cfg.slot_usage_weight * slot_usage
            )

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()

        # Truncated recurrence: carry memory forward but stop gradients at each step.
        self.memory = next_memory
        self.drives = (self.drives + 0.01 * outputs["drive_delta"].detach()).clamp(0.0, 1.0)
        self.developmental_seconds += self.cfg.developmental_seconds_per_step
        self.steps += 1
        self._last_obs = next_obs
        self._ema_reward = 0.99 * self._ema_reward + 0.01 * reward
        self._ema_loss = 0.99 * self._ema_loss + 0.01 * float(loss.detach())
        return done, info, reward

    # ------------------------------------------------------------------ viz
    def _publish(self, info: Dict[str, float], reward: float) -> None:
        frame = {
            "t": self.steps,
            "world": self.world.state(),
            "chat": self._pending_chat,
            "brain": {
                "activations": self.probe.snapshot(),
                "cause": self.probe.cause(),
            },
            "metrics": {
                "reward": round(reward, 4),
                "reward_ema": round(self._ema_reward, 4),
                "loss": round(self._ema_loss, 4),
                "age_years": round(self._age_years(), 5),
                "vx": round(info.get("vx", 0.0), 3),
                "upright": round(info.get("upright", 0.0), 3),
                "voice_vol": round(info.get("voice_vol", 0.0), 3),
                "voice_freq": round(info.get("voice_freq", 0.0), 1),
                "teacher": info.get("teacher", 0.0),
                "episodes": self.episodes,
                "drives": [round(float(v), 3) for v in self.drives.squeeze(0).tolist()],
            },
        }
        self.viz.publish(frame)

    # --------------------------------------------------------------- persist
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_config_sidecar(self.cfg, path)
        torch.save(
            {
                "config": asdict(self.cfg),
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "developmental_seconds": self.developmental_seconds,
                "steps": self.steps,
                "episodes": self.episodes,
                "drives": self.drives.cpu(),
                "cpu_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            },
            path,
        )

    def load(self, path: Path) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        loaded, skipped, missing = load_compatible(self.model, checkpoint["model"])
        if skipped or missing:
            print(
                f"Loaded {loaded} tensors; {len(skipped)} incompatible, "
                f"{len(missing)} newly initialized (architecture changed)."
            )
        if "optimizer" in checkpoint:
            try:
                self.optimizer.load_state_dict(checkpoint["optimizer"])
            except (ValueError, KeyError):
                pass  # optimizer state from a differently-configured run; keep fresh.
        self.developmental_seconds = float(checkpoint.get("developmental_seconds", 0.0))
        self.steps = int(checkpoint.get("steps", 0))
        self.episodes = int(checkpoint.get("episodes", 0))
        drives = checkpoint.get("drives")
        if drives is not None:
            # The being is a single agent; collapse any per-batch drives from media training.
            drives = drives.to(self.device)
            self.drives = drives.mean(dim=0, keepdim=True) if drives.dim() == 2 else self.drives
