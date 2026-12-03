"""Locomotion command sampling and reserved jump command buffer."""

from __future__ import annotations

import torch

from ..tasks.base_cfg import CommandCfg


class CommandManager:
    """Independent uniform command sampler for `(vx, yaw_rate, base_height)`."""

    def __init__(self, num_envs: int, cfg: CommandCfg, device: torch.device | str) -> None:
        self.num_envs = num_envs
        self.cfg = cfg
        self.device = torch.device(device)
        self.commands = torch.zeros((num_envs, 3), device=self.device, dtype=torch.float32)
        self.commands[:, 2] = cfg.default_height
        # Reserved `[jump_flag, jump_phase, target_jump_height]`, 0 in v1 plane.
        self.jump_commands = torch.zeros((num_envs, 3), device=self.device, dtype=torch.float32)
        self.override: torch.Tensor | None = None

    def set_override(self, vx: float, yaw: float, height: float) -> None:
        self.override = torch.tensor([vx, yaw, height], device=self.device, dtype=torch.float32)
        self.commands[:] = self.override

    def clear_override(self) -> None:
        self.override = None

    def sample(self, env_ids: torch.Tensor, *, evaluation: bool = False) -> None:
        """Resample commands independently for `env_ids`."""
        count = len(env_ids)
        if count == 0:
            return
        if self.override is not None:
            self.commands[env_ids] = self.override.expand(count, -1)
            self.jump_commands[env_ids] = 0.0
            return
        if evaluation:
            self.commands[env_ids, 0] = 0.0
            self.commands[env_ids, 1] = 0.0
            self.commands[env_ids, 2] = self.cfg.default_height
            self.jump_commands[env_ids] = 0.0
            return

        sampled = torch.empty((count, 3), device=self.device, dtype=torch.float32)
        sampled[:, 0].uniform_(*self.cfg.vx_range)
        sampled[:, 1].uniform_(*self.cfg.yaw_range)
        sampled[:, 2].uniform_(*self.cfg.height_range)
        if self.cfg.standing_command_probability > 0.0:
            stand = torch.rand(count, device=self.device) < self.cfg.standing_command_probability
            sampled[stand, :2] = 0.0
        self.commands[env_ids] = sampled
        self.jump_commands[env_ids] = 0.0
