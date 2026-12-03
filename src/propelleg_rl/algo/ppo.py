"""VelocityPPO extending RSL-RL PPO with supervised history-velocity estimation."""

from __future__ import annotations

import torch
from rsl_rl.algorithms import PPO
from torch import nn


class VelocityPPO(PPO):
    """PPO policy optimization paired with supervised encoder velocity estimation."""

    def __init__(self, *args, encoder_learning_rate: float = 1e-3, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.encoder_optimizer = torch.optim.Adam(
            self.actor.encoder.parameters(), lr=float(encoder_learning_rate)
        )

    def update(self) -> dict[str, float]:
        history = self.storage.observations["history"].flatten(0, 1).detach()
        vel_dim = self.actor.vel_dim
        target_velocity = self.storage.observations["critic"][..., :vel_dim].flatten(0, 1).detach()

        losses = super().update()

        total_loss = 0.0
        updates = 0
        for _ in range(self.num_learning_epochs):
            order = torch.randperm(history.shape[0], device=history.device)
            for idx in order.chunk(self.num_mini_batches):
                pred = self.actor.encode_history(history[idx])[..., :vel_dim]
                loss = (pred - target_velocity[idx]).square().mean()
                self.encoder_optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor.encoder.parameters(), 0.1)
                self.encoder_optimizer.step()
                total_loss += float(loss.detach())
                updates += 1
        losses["velocity_estimation"] = total_loss / max(1, updates)
        return losses
