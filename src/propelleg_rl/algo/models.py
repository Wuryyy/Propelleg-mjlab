"""Asymmetric VelocityActor, Critic, ActionDistribution, and ONNX ExportPolicy."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING

import torch
from rsl_rl.models import MLPModel
from rsl_rl.modules import MLP
from rsl_rl.modules.distribution import GaussianDistribution
from tensordict import TensorDict
from torch import nn

from .normalizer import FrozenAffineNorm, SafeRunningNormalizer

if TYPE_CHECKING:
    from ..tasks.base_cfg import BaseTaskCfg


class ActionDistribution(GaussianDistribution):
    """Gaussian action distribution masking disabled rotor channels `[6:8]`."""

    def __init__(self, output_dim: int, rotors_enabled: bool = False, **kwargs) -> None:
        super().__init__(output_dim, **kwargs)
        mask = [1.0] * 6 + [float(rotors_enabled)] * 2
        self.register_buffer("mask", torch.tensor(mask, dtype=torch.float32), persistent=False)

    def sample(self) -> torch.Tensor:
        return super().sample() * self.mask

    def deterministic_output(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.mask

    @property
    def entropy(self) -> torch.Tensor:
        return (self._distribution.entropy() * self.mask).sum(dim=-1)

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        return (self._distribution.log_prob(x) * self.mask).sum(dim=-1)

    def kl_divergence(self, old_params, new_params) -> torch.Tensor:
        active = self.mask.bool()
        return super().kl_divergence(
            tuple(p[..., active] for p in old_params),
            tuple(p[..., active] for p in new_params),
        )


class VelocityActor(MLPModel):
    """Compact actor (`~42k params`) with supervised history velocity/latent encoder."""

    def __init__(
        self,
        obs: TensorDict,
        *,
        actor_hidden: tuple[int, ...] = (128, 64, 32),
        encoder_hidden: tuple[int, ...] = (128, 64),
        vel_dim: int = 3,
        latent_dim: int = 0,
        initial_std: float = 0.6,
        obs_normalization: bool = True,
        rotors_enabled: bool = False,
        action_dim: int = 8,
    ) -> None:
        self.frame_dim = int(obs["policy"].shape[-1])
        self.history_dim = int(obs["history"].shape[-1])
        self.vel_dim = int(vel_dim)
        self.latent_dim = int(latent_dim)
        self.encoder_out_dim = self.vel_dim + self.latent_dim

        super().__init__(
            obs,
            {"actor": ["policy"]},
            "actor",
            action_dim,
            hidden_dims=list(actor_hidden),
            activation="elu",
            obs_normalization=False,
            distribution_cfg={
                "class_name": ActionDistribution,
                "init_std": float(initial_std),
                "rotors_enabled": bool(rotors_enabled),
            },
        )
        self.obs_norm = SafeRunningNormalizer(self.frame_dim, enabled=obs_normalization)
        self.history_norm = SafeRunningNormalizer(self.history_dim, enabled=obs_normalization)
        self.encoder = MLP(self.history_dim, self.encoder_out_dim, list(encoder_hidden), "elu")

    def _get_latent_dim(self) -> int:
        return self.frame_dim + self.encoder_out_dim

    def encode_history(self, history: torch.Tensor) -> torch.Tensor:
        """Normalize history and run the velocity/latent encoder."""
        return self.encoder(self.history_norm(history))

    def get_latent(self, obs: TensorDict, masks=None, hidden_state=None) -> torch.Tensor:
        norm_obs = self.obs_norm(obs["policy"])
        latent = self.encode_history(obs["history"]).detach()
        return torch.cat((norm_obs, latent), dim=-1)

    @torch.no_grad()
    def update_normalizers(self, raw_obs: dict[str, torch.Tensor]) -> None:
        self.obs_norm.update(raw_obs["policy"])
        self.history_norm.update(raw_obs["history"])


class VelocityCritic(MLPModel):
    """Asymmetric privileged critic (`[512, 256, 128]`), GPU-training only."""

    def __init__(
        self,
        obs: TensorDict,
        *,
        critic_hidden: tuple[int, ...] = (512, 256, 128),
        obs_normalization: bool = True,
    ) -> None:
        self.critic_dim = int(obs["critic"].shape[-1])
        super().__init__(
            obs,
            {"critic": ["critic"]},
            "critic",
            1,
            hidden_dims=list(critic_hidden),
            activation="elu",
            obs_normalization=False,
        )
        self.critic_norm = SafeRunningNormalizer(self.critic_dim, enabled=obs_normalization)

    def _get_latent_dim(self) -> int:
        return self.critic_dim

    def get_latent(self, obs: TensorDict, masks=None, hidden_state=None) -> torch.Tensor:
        return self.critic_norm(obs["critic"])

    @torch.no_grad()
    def update_normalizers(self, obs: TensorDict) -> None:
        self.critic_norm.update(obs["critic"])


class ExportPolicy(nn.Module):
    """Self-contained inference module with running normalizers baked into weights."""

    def __init__(self, actor: VelocityActor) -> None:
        super().__init__()
        self.obs_norm = FrozenAffineNorm(actor.obs_norm)
        self.history_norm = FrozenAffineNorm(actor.history_norm)
        self.encoder = copy.deepcopy(actor.encoder)
        self.actor_mlp = copy.deepcopy(actor.mlp)
        self.register_buffer("mask", actor.distribution.mask.detach().clone())

    def forward(self, observation: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
        norm_obs = self.obs_norm(observation)
        latent = self.encoder(self.history_norm(history))
        return self.actor_mlp(torch.cat((norm_obs, latent), dim=-1)) * self.mask


def tensor_observations(raw: dict[str, torch.Tensor], actor: VelocityActor | None = None) -> TensorDict:
    """Wrap raw env dictionary into `TensorDict` and append encoded velocity to critic."""
    data = {k: v for k, v in raw.items()}
    if actor is not None:
        with torch.no_grad():
            velocity = actor.encode_history(data["history"])
        data["critic"] = torch.cat((data["critic"], velocity), dim=-1)
    return TensorDict(data, batch_size=[data["policy"].shape[0]])


def make_algorithm(raw: dict[str, torch.Tensor], task: BaseTaskCfg, device: torch.device | str):
    """Construct `VelocityActor`, `VelocityCritic`, `RolloutStorage`, and `VelocityPPO`."""
    from rsl_rl.storage import RolloutStorage
    from .ppo import VelocityPPO

    tr = task.training
    obs = tensor_observations(raw)
    actor = VelocityActor(
        obs,
        actor_hidden=tr.actor_hidden,
        encoder_hidden=tr.encoder_hidden,
        vel_dim=tr.vel_dim,
        latent_dim=tr.latent_dim,
        initial_std=tr.initial_std,
        obs_normalization=tr.obs_normalization,
        rotors_enabled=task.actuator.rotors_enabled,
        action_dim=task.obs.action_dim,
    ).to(device)
    obs = tensor_observations(raw, actor)
    critic = VelocityCritic(
        obs,
        critic_hidden=tr.critic_hidden,
        obs_normalization=tr.obs_normalization,
    ).to(device)
    storage = RolloutStorage(
        "rl",
        obs.batch_size[0],
        tr.horizon,
        obs,
        [task.obs.action_dim],
        device=device,
    )
    algorithm = VelocityPPO(
        actor,
        critic,
        storage,
        device=device,
        learning_rate=tr.learning_rate,
        encoder_learning_rate=tr.encoder_learning_rate,
        num_learning_epochs=tr.learning_epochs,
        num_mini_batches=tr.mini_batches,
        entropy_coef=tr.entropy_coef,
        desired_kl=tr.desired_kl,
        gamma=tr.gamma,
        lam=tr.gae_lambda,
        clip_param=tr.clip_param,
        max_grad_norm=tr.max_grad_norm,
        schedule="adaptive",
        use_clipped_value_loss=True,
        value_loss_coef=1.0,
    )
    return algorithm, obs
