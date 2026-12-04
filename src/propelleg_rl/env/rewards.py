"""V4 direct-weighted (`raw * weight`) tracking, orientation, and regularization rewards."""

from __future__ import annotations

import torch

from ..assets import HIPS
from ..tasks.base_cfg import RewardCfg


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
    """Compute raw and direct-weighted (`raw * weight`) reward rates (per second)."""
    ev = (commands[:, 0] - velocity_b[:, 0]).square()
    ew = (commands[:, 1] - angular_b[:, 2]).square()

    center = hip_limits.mean(dim=-1)
    half = (hip_limits[..., 1] - hip_limits[..., 0]) * 0.5 * 0.97

    raw: dict[str, torch.Tensor] = {
        "tracking_lin_vel": torch.exp(-ev / (cfg.linear_tracking_sigma ** 2)),
        "tracking_lin_vel_sharp": torch.exp(-ev / (cfg.linear_tracking_sharp_sigma ** 2)),
        "tracking_lin_vel_enhance": torch.exp(-ev / cfg.linear_tracking_enhance_denominator) - 1.0,
        "tracking_ang_vel": torch.exp(-ew / (cfg.angular_tracking_sigma ** 2)),
        "base_height": torch.exp(-(height - commands[:, 2]).square() / cfg.base_height_sigma_sq),
        "nominal_state": (leg_angle[:, 0] - leg_angle[:, 1]).square(),
        "lin_vel_z": velocity_b[:, 2].square().clamp_max(cfg.lin_vel_z_clip),
        "ang_vel_xy": angular_b[:, :2].square().sum(dim=-1).clamp_max(cfg.ang_vel_xy_clip),
        # Continuous monotonic tilt angle in radians [0, pi], upright -> inverted.
        "orientation": torch.atan2(torch.linalg.vector_norm(gravity_b[:, :2], dim=-1), -gravity_b[:, 2]),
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
        rates[name] = value * weight

    return raw, rates
