"""Domain randomization helpers for PropelLeg V4."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import warp as wp

from ..assets import HIPS

if TYPE_CHECKING:
    from ..tasks.base_cfg import RandomizationCfg
    from .actuators import PropellegActuators
    from .physics import Physics


def apply_startup_randomization(
    cfg: RandomizationCfg,
    physics: Physics,
    actuators: PropellegActuators,
    default_q: torch.Tensor,
    base_mass: torch.Tensor,
    base_com: torch.Tensor,
    base_id: int,
    friction_out: torch.Tensor,
    restitution_out: torch.Tensor,
    action_delay_out: torch.Tensor,
    wheel_delay_out: torch.Tensor,
    motor_dt: float,
    max_delay_steps: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply V4 domain randomization across all parallel environments.

    Returns updated `(mass, com)` tensors.
    """
    n = physics.num_envs

    def sample(bounds: tuple[float, float], shape: tuple[int, ...]) -> torch.Tensor:
        return torch.empty(shape, device=device, dtype=torch.float32).uniform_(*bounds)

    actuators.kp *= sample(cfg.gain_scale, (n, 6))
    actuators.kd *= sample(cfg.gain_scale, (n, 6))
    actuators.torque_scale *= sample(cfg.torque_scale, (n, 6))
    if cfg.default_angle_range > 0.0:
        default_q[:, HIPS] += sample((-cfg.default_angle_range, cfg.default_angle_range), (n, 4))
    actuators.wheel_velocity_gain[:] = sample(cfg.wheel_velocity_scale, (n, 2))

    ids = torch.arange(n, device=device, dtype=torch.int32)
    mass = base_mass.clone()
    mass[:, base_id] *= sample(cfg.base_mass_scale, (n,))
    mass[:, base_id] += sample(cfg.base_mass_offset_kg, (n,))
    if (mass <= 0.0).any():
        raise ValueError("Domain randomization produced non-positive body mass")

    factors = sample(cfg.inertia_scale, (n, physics.num_bodies, 1))
    inertia = physics.data.body_inertia.torch.clone() * factors
    if cfg.inertia_scales_mass:
        mass *= factors.squeeze(-1)
    else:
        inertia[:, base_id] *= (mass[:, base_id] / base_mass[:, base_id])[:, None]

    physics.set_masses_index(masses=mass.contiguous(), env_ids=ids)
    physics.set_inertias_index(inertias=inertia.contiguous(), env_ids=ids)

    com = base_com.clone()
    com[:, base_id, :3] += sample((-cfg.com_range, cfg.com_range), (n, 3))
    physics.set_coms_index(coms=com.contiguous(), env_ids=ids)

    materials = wp.to_torch(physics.get_material_properties()).clone()
    buckets = torch.empty(64, device=materials.device).uniform_(*cfg.friction_range)
    friction_vals = buckets[torch.randint(64, (n,), device=materials.device)]
    restitution_vals = torch.empty(n, device=materials.device).uniform_(*cfg.restitution_range)
    materials[:, :, :2] = friction_vals[:, None, None]
    materials[:, :, 2] = restitution_vals[:, None]
    cpu_ids = torch.arange(n, dtype=torch.int32, device=materials.device)
    physics.set_material_properties(
        wp.from_torch(materials.contiguous(), dtype=wp.float32),
        wp.from_torch(cpu_ids, dtype=wp.int32),
    )
    friction_out[:] = friction_vals.to(device)
    restitution_out[:] = restitution_vals.to(device)

    lo_w, hi_w = cfg.wheel_extra_delay_ms
    wheel_delay_out[:] = torch.round(
        torch.randint(round(lo_w), round(hi_w) + 1, (n, 2), device=device).float() / (motor_dt * 1000.0)
    ).long()

    if cfg.random_action_delay:
        lo_a, hi_a = cfg.action_delay_ms
        if not 0.0 <= lo_a <= hi_a <= 10.0:
            raise ValueError("action_delay_ms must lie within [0, 10]")
        ms = torch.randint(round(lo_a), round(hi_a) + 1, (n,), device=device).float()
        action_delay_out[:] = torch.round(ms / (motor_dt * 1000.0)).long().clamp_max(max_delay_steps)

    return mass, com
