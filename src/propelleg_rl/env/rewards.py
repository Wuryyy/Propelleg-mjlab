"""V4 post-clip weighted tracking, orientation, and regularization rewards."""

from __future__ import annotations

import torch

from ..assets import HIPS
from ..tasks.base_cfg import RewardCfg

POST_CLIP_TRACKING_POSITIVE = ("tracking_lin_vel", "tracking_ang_vel", "base_height")
POST_CLIP_TRACKING_NEGATIVE = ("tracking_lin_vel_enhance",)


def compute_reward_rates(
    cfg: RewardCfg,
    *,
    commands: torch.Tensor,
    velocity_b: torch.Tensor,
    angular_b: torch.Tensor,
    height: torch.Tensor,
    gravity_b: torch.Tensor,
    leg_angle: torch.Tensor,
    hip_q: torch.Tensor,
    hip_qd: torch.Tensor,
    joint_qdd: torch.Tensor,
    applied_effort: torch.Tensor,
    actions: torch.Tensor,
    last_actions: torch.Tensor,
    older_actions: torch.Tensor,
    penalized_contact_forces: torch.Tensor,
    hip_limits: torch.Tensor,
    extra_rates: dict[str, torch.Tensor] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Compute raw and clipped-weighted reward rates (per second)."""
    ev = (commands[:, 0] - velocity_b[:, 0]).square()
    ew = (commands[:, 1] - angular_b[:, 2]).square()

    center = hip_limits.mean(dim=-1)
    half = (hip_limits[..., 1] - hip_limits[..., 0]) * 0.5 * 0.97

    raw: dict[str, torch.Tensor] = {
        "tracking_lin_vel": torch.exp(-ev / (cfg.linear_tracking_sigma ** 2)),
        "tracking_lin_vel_enhance": torch.exp(-ev / cfg.linear_tracking_enhance_denominator) - 1.0,
        "tracking_ang_vel": torch.exp(-ew / (cfg.angular_tracking_sigma ** 2)),
        "base_height": torch.exp(-(height - commands[:, 2]).square() / cfg.base_height_sigma_sq),
        "nominal_state": (leg_angle[:, 0] - leg_angle[:, 1]).square(),
        "lin_vel_z": velocity_b[:, 2].square(),
        "ang_vel_xy": angular_b[:, :2].square().sum(dim=-1),
        "orientation": gravity_b[:, :2].square().sum(dim=-1),
        "dof_vel": hip_qd.square().sum(dim=-1),
        "dof_acc": joint_qdd.square().sum(dim=-1),
        "torques": applied_effort.square().sum(dim=-1),
        "action_rate": (actions[:, :6] - last_actions[:, :6]).square().sum(dim=-1),
        "action_smooth": (actions[:, HIPS] - 2.0 * last_actions[:, HIPS] + older_actions[:, HIPS]).square().sum(dim=-1),
        "collision": (
            torch.linalg.vector_norm(penalized_contact_forces, dim=-1) > cfg.penalized_contact_threshold
        ).float().sum(dim=-1),
        "dof_pos_limits": (
            (center - half - hip_q).clamp_min(0.0) + (hip_q - center - half).clamp_min(0.0)
        ).sum(dim=-1),
    }

    if extra_rates:
        raw.update(extra_rates)

    rates: dict[str, torch.Tensor] = {}
    for name, value in raw.items():
        weight = cfg.scales.get(name, 0.0)
        if not weight:
            continue
        if name in POST_CLIP_TRACKING_POSITIVE:
            rates[name] = value.clamp(0.0, 1.0) * weight
        elif name in POST_CLIP_TRACKING_NEGATIVE:
            rates[name] = value.clamp(-1.0, 0.0) * weight
        else:
            rate = (value * weight).clamp(-1.0, 1.0)
            if name == "orientation":
                rate = rate * cfg.orientation_post_clip_weight
            rates[name] = rate

    return raw, rates
