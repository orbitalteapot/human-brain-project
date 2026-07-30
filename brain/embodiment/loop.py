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
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F

from .config import WorldConfig
from .world import World
from ..brain import Brain
from ..checkpoint import load_compatible
from ..config import Config, write_config_sidecar
from ..instrumentation import BrainProbe
from ..optim import build_optimizer
from ..losses import object_mask_regularization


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
        entropy_coef: float = 5e-3,
        value_coef: float = 0.5,
        pixel_coef: float = 1.0,
    ):
        self.model = model.to(device)
        self.cfg = cfg
        self.device = device
        self.world = world or World(cfg, WorldConfig())
        self.viz = viz
        self.probe = BrainProbe(self.model)
        self.optimizer, optimizer_name = build_optimizer(
            model.parameters(), cfg.learning_rate, cfg.weight_decay, cfg.use_8bit_optimizer
        )
        print(f"Optimizer: {optimizer_name}")
        self.gamma = gamma
        self.update_every = update_every
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.pixel_coef = pixel_coef

        self.memory: Optional[torch.Tensor] = None
        self.drives = torch.zeros(1, cfg.drive_dim, device=device)
        self.drives[:, 1] = 0.5
        self.developmental_seconds = 0.0
        self.steps = 0
        self.episodes = 0

        self._buffer: List[Dict[str, torch.Tensor]] = []
        self._pred_workspace: Optional[torch.Tensor] = None
        self._ema_reward = 0.0
        self._ema_loss = 0.0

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
            if len(self._buffer) >= self.update_every or done:
                self._update(bootstrap=not done)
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

        outputs = self.model.encode(
            video, audio, text, sensors, telemetry, self.drives, age, gate,
            self.memory, decode_visual=True,
        )
        memory = outputs["memory"]
        workspace = outputs["workspace"]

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
            curiosity = F.smooth_l1_loss(
                self._pred_workspace, workspace.detach()
            ).item()
        self._pred_workspace = self.model.cerebellum.predict_next_passive(memory.detach())

        reward = env_reward + self.world.wc.curiosity_weight * curiosity

        pixel_loss = F.smooth_l1_loss(outputs["visual_reconstruction"], video)
        mask_entropy, slot_usage = object_mask_regularization(outputs["decoder_masks"])

        self._buffer.append({
            "log_prob": log_prob,
            "entropy": entropy,
            "value": value,
            "reward": float(reward),
            "pixel": pixel_loss,
            "mask_entropy": mask_entropy,
            "slot_usage": slot_usage,
            "done": bool(done),
        })

        # Truncated recurrence: carry memory forward but stop gradients at each step.
        self.memory = memory.detach()
        self.drives = (self.drives + 0.01 * outputs["drive_delta"].detach()).clamp(0.0, 1.0)
        self.developmental_seconds += self.cfg.developmental_seconds_per_step
        self.steps += 1
        self._last_obs = next_obs
        self._ema_reward = 0.99 * self._ema_reward + 0.01 * reward
        return done, info, reward

    def _update(self, bootstrap: bool) -> None:
        if not self._buffer:
            return
        rewards = [record["reward"] for record in self._buffer]
        values = torch.cat([record["value"] for record in self._buffer])

        returns: List[float] = []
        running = values[-1].item() if bootstrap else 0.0
        for step in reversed(range(len(rewards))):
            running = rewards[step] + self.gamma * running * (0.0 if self._buffer[step]["done"] else 1.0)
            returns.insert(0, running)
        return_tensor = torch.tensor(returns, device=self.device)
        advantage = return_tensor - values.detach()
        if advantage.numel() > 1:
            advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-6)

        log_probs = torch.cat([record["log_prob"] for record in self._buffer])
        entropies = torch.cat([record["entropy"] for record in self._buffer])
        policy_loss = -(log_probs * advantage).mean() - self.entropy_coef * entropies.mean()
        value_loss = F.smooth_l1_loss(values, return_tensor)
        pixel_loss = torch.stack([record["pixel"] for record in self._buffer]).mean()
        mask_entropy = torch.stack([record["mask_entropy"] for record in self._buffer]).mean()
        slot_usage = torch.stack([record["slot_usage"] for record in self._buffer]).mean()

        loss = (
            policy_loss
            + self.value_coef * value_loss
            + self.pixel_coef * pixel_loss
            + self.cfg.mask_entropy_weight * mask_entropy
            + self.cfg.slot_usage_weight * slot_usage
        )

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()

        self._ema_loss = 0.99 * self._ema_loss + 0.01 * float(loss.detach())
        self._buffer.clear()

    # ------------------------------------------------------------------ viz
    def _publish(self, info: Dict[str, float], reward: float) -> None:
        frame = {
            "t": self.steps,
            "world": self.world.state(),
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
