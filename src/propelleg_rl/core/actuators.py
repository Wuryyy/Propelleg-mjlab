"""Actuator PD control, torque-speed envelopes, and clean extension hooks.

Extension hooks (disabled in plane v1, ready without refactoring):
- `enable_sysid_model`: enables hip/wheel transport delay queues & first-order lag.
- `velocity_lpf_alpha`: discrete EMA on measured joint velocity (`1.0` bypasses).
- `rotors_enabled`: enables F90 first-order rotor spin-up, thrust, and reaction torque.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from ..assets import ACTIVE, HIPS, WHEELS, active_joint_limits, load_motors


class PropellegActuators:
    """Batched PyTorch actuator model shared across training and verification."""

    def __init__(
        self,
        num_envs: int,
        dt: float,
        device: torch.device | str,
        *,
        hip_kp: float = 8.0,
        hip_kd: float = 0.1,
        wheel_kd: float = 0.15,
        position_scale: float = 0.5,
        velocity_scale: float = 10.0,
        enable_sysid_model: bool = False,
        velocity_lpf_alpha: float = 1.0,
        rotors_enabled: bool = False,
        motors_cfg: dict[str, Any] | None = None,
    ) -> None:
        if not 0.0 < velocity_lpf_alpha <= 1.0:
            raise ValueError("velocity_lpf_alpha must be in (0, 1]")
        self.num_envs = num_envs
        self.dt = float(dt)
        self.device = torch.device(device)
        self.position_scale = float(position_scale)
        self.velocity_scale = float(velocity_scale)
        self.enable_sysid_model = bool(enable_sysid_model)
        self.velocity_lpf_alpha = float(velocity_lpf_alpha)
        self.rotors_enabled = bool(rotors_enabled)

        self.motors = motors_cfg if motors_cfg is not None else load_motors()
        lo, hi = active_joint_limits()
        self.lower_q = torch.tensor(lo, device=self.device, dtype=torch.float32)
        self.upper_q = torch.tensor(hi, device=self.device, dtype=torch.float32)

        self.kp = torch.zeros((num_envs, 6), device=self.device, dtype=torch.float32)
        self.kp[:, HIPS] = float(hip_kp)
        self.kd = torch.zeros((num_envs, 6), device=self.device, dtype=torch.float32)
        self.kd[:, HIPS] = float(hip_kd)
        self.kd[:, WHEELS] = float(wheel_kd)
        self.torque_scale = torch.ones((num_envs, 6), device=self.device, dtype=torch.float32)
        self.wheel_velocity_gain = torch.ones((num_envs, 2), device=self.device, dtype=torch.float32)

        self.torque = torch.zeros((num_envs, 6), device=self.device, dtype=torch.float32)
        self.peak_time = torch.zeros((num_envs, 4), device=self.device, dtype=torch.float32)
        self.omega = torch.zeros((num_envs, 2), device=self.device, dtype=torch.float32)
        self.filtered_qd = torch.zeros((num_envs, 6), device=self.device, dtype=torch.float32)
        self.lpf_initialized = torch.zeros(num_envs, device=self.device, dtype=torch.bool)

        hip_delay_steps = self.motors["joint"]["transport_delay_s"] / self.dt
        self.hip_delay_whole = int(hip_delay_steps)
        self.hip_delay_frac = hip_delay_steps % 1.0
        self.hip_queue = torch.zeros(
            (num_envs, self.hip_delay_whole + 2, 4), device=self.device, dtype=torch.float32
        )

        wheel_delay_s = float(self.motors.get("wheel_transport_delay_s", 0.0))
        wheel_delay_steps = wheel_delay_s / self.dt
        self.wheel_delay_whole = int(wheel_delay_steps)
        self.wheel_delay_frac = wheel_delay_steps % 1.0
        self.wheel_queue = torch.zeros(
            (num_envs, self.wheel_delay_whole + 2, 2), device=self.device, dtype=torch.float32
        )

        rotor_delay_steps = max(1, round(self.motors["rotor"]["command_delay_s"] / self.dt) + 1)
        self.rotor_queue = torch.zeros(
            (num_envs, rotor_delay_steps, 2), device=self.device, dtype=torch.float32
        )

        hip_speed = float(self.motors["hip_speed_rad_s"])
        wheel_speed = float(self.motors["wheel_speed_rad_s"])
        self.speed_limits = torch.tensor(
            [hip_speed, hip_speed, wheel_speed, hip_speed, hip_speed, wheel_speed],
            device=self.device,
            dtype=torch.float32,
        )
        self.rotor_spin = torch.tensor(
            self.motors["rotor_spin"], device=self.device, dtype=torch.float32
        )

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        """Clear actuator queues and states for selected environments."""
        ids = slice(None) if env_ids is None else env_ids
        for buf in (self.torque, self.peak_time, self.omega, self.filtered_qd, self.hip_queue, self.wheel_queue, self.rotor_queue):
            buf[ids] = 0.0
        self.lpf_initialized[ids] = False

    def filter_velocity(self, raw_qd: torch.Tensor) -> torch.Tensor:
        """Apply optional discrete EMA velocity filter (`alpha == 1.0` bypasses)."""
        if self.velocity_lpf_alpha >= 1.0:
            return raw_qd
        alpha = self.velocity_lpf_alpha
        next_qd = torch.where(
            self.lpf_initialized[:, None],
            alpha * raw_qd + (1.0 - alpha) * self.filtered_qd,
            raw_qd,
        )
        self.filtered_qd.copy_(next_qd)
        self.lpf_initialized.fill_(True)
        return self.filtered_qd

    def compute_pd_targets(
        self,
        actions: torch.Tensor,
        q: torch.Tensor,
        qd: torch.Tensor,
        default_q: torch.Tensor,
    ) -> torch.Tensor:
        """Compute requested joint efforts (Nm) in `ACTIVE` order before actuator saturation."""
        feedback_qd = self.filter_velocity(qd)
        target_q = torch.clamp(
            default_q + actions[:, :6] * self.position_scale,
            self.lower_q,
            self.upper_q,
        )
        effort = self.kp * (target_q - q) - self.kd * feedback_qd
        wheel_qd = feedback_qd[:, WHEELS] * self.wheel_velocity_gain
        effort[:, WHEELS] = self.kd[:, WHEELS] * (actions[:, WHEELS] * self.velocity_scale - wheel_qd)
        return effort * self.torque_scale

    def step(
        self,
        requested_effort: torch.Tensor,
        rotor_fraction: torch.Tensor,
        true_joint_vel: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Advance actuator dynamics and apply physical torque-speed limits."""
        hip_cfg = self.motors["joint"]

        # 1. Hip torque dynamics (delayed & lagged only when enable_sysid_model=True)
        self.hip_queue[:, :-1] = self.hip_queue[:, 1:].clone()
        self.hip_queue[:, -1] = requested_effort[:, HIPS]
        if self.enable_sysid_model:
            delayed_hip = (1.0 - self.hip_delay_frac) * self.hip_queue[:, 1] + self.hip_delay_frac * self.hip_queue[:, 0]
            alpha_hip = -math.expm1(-self.dt / float(hip_cfg["tau_s"]))
            hip_cmd = delayed_hip.clamp(-float(hip_cfg["peak_nm"]), float(hip_cfg["peak_nm"]))
            self.torque[:, HIPS] += alpha_hip * (hip_cmd - self.torque[:, HIPS])
        else:
            delayed_hip = requested_effort[:, HIPS]
            self.torque[:, HIPS] = delayed_hip.clamp(-float(hip_cfg["peak_nm"]), float(hip_cfg["peak_nm"]))

        self.peak_time += (delayed_hip.abs() > float(hip_cfg["continuous_nm"])) * self.dt
        hip_limits = torch.where(
            self.peak_time >= float(hip_cfg["peak_seconds"]),
            float(hip_cfg["continuous_nm"]),
            float(hip_cfg["peak_nm"]),
        )
        self.torque[:, HIPS] = torch.clamp(self.torque[:, HIPS], -hip_limits, hip_limits)

        # 2. Wheel torque dynamics
        wheel_max = float(self.motors["wheel_torque_nm"])
        self.wheel_queue[:, :-1] = self.wheel_queue[:, 1:].clone()
        self.wheel_queue[:, -1] = requested_effort[:, WHEELS]
        if self.enable_sysid_model:
            delayed_wheel = (1.0 - self.wheel_delay_frac) * self.wheel_queue[:, 1] + self.wheel_delay_frac * self.wheel_queue[:, 0]
            alpha_wheel = -math.expm1(-self.dt / float(self.motors["wheel_tau_s"]))
            self.torque[:, WHEELS] += alpha_wheel * (delayed_wheel.clamp(-wheel_max, wheel_max) - self.torque[:, WHEELS])
        else:
            self.torque[:, WHEELS] = requested_effort[:, WHEELS].clamp(-wheel_max, wheel_max)

        # 3. Rotor thrust & reaction torque (disabled when rotors_enabled=False)
        self.rotor_queue[:, :-1] = self.rotor_queue[:, 1:].clone()
        if self.rotors_enabled:
            self.rotor_queue[:, -1] = rotor_fraction.clamp(0.0, 1.0)
            rotor_cfg = self.motors["rotor"]
            target_omega = self.rotor_queue[:, 0] * float(rotor_cfg["omega_max"])
            tau = torch.where(
                target_omega >= self.omega,
                float(rotor_cfg["tau_up_s"]),
                float(rotor_cfg["tau_down_s"]),
            )
            prev_omega = self.omega.clone()
            self.omega += (1.0 - torch.exp(-self.dt / tau)) * (target_omega - self.omega)
            force = float(rotor_cfg["kf"]) * self.omega.square()
            reaction = self.rotor_spin * (
                float(rotor_cfg["km"]) * self.omega.square()
                + float(rotor_cfg["inertia_kg_m2"]) * (self.omega - prev_omega) / self.dt
            )
        else:
            self.rotor_queue[:, -1] = 0.0
            self.omega.zero_()
            force = torch.zeros((self.num_envs, 2), device=self.device, dtype=torch.float32)
            reaction = torch.zeros((self.num_envs, 2), device=self.device, dtype=torch.float32)

        # 4. Physical torque-speed motoring envelopes
        effort = self.torque.clone()
        full_speed = float(self.motors["wheel_full_torque_rad_s"])
        max_wheel_speed = float(self.motors["wheel_speed_rad_s"])
        wheel_vel = true_joint_vel[:, WHEELS]
        available = (
            ((max_wheel_speed - wheel_vel.abs()) / (max_wheel_speed - full_speed)).clamp(0.0, 1.0)
            * wheel_max
        )
        wheel_eff = effort[:, WHEELS]
        limited_wheel = torch.clamp(wheel_eff, -available, available)
        effort[:, WHEELS] = torch.where(wheel_eff * wheel_vel > 0.0, limited_wheel, wheel_eff)
        effort[(true_joint_vel.abs() >= self.speed_limits) & (effort * true_joint_vel > 0.0)] = 0.0
        return effort, force, reaction
