"""Episode termination checks for PropelLeg V4."""

from __future__ import annotations

import torch

from ..tasks.base_cfg import TerminationCfg


class TerminationTracker:
    """Tracks tilt/contact dwell timers and computes failure termination masks."""

    def __init__(self, num_envs: int, cfg: TerminationCfg, device: torch.device | str) -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        self.tilt_age = torch.zeros(num_envs, device=self.device, dtype=torch.float32)
        self.selected_contact_age = torch.zeros(num_envs, device=self.device, dtype=torch.float32)
        self.last_reasons: dict[str, torch.Tensor] = {}

    def reset(self, env_ids: torch.Tensor) -> None:
        self.tilt_age[env_ids] = 0.0
        self.selected_contact_age[env_ids] = 0.0

    def update(
        self,
        *,
        dt: float,
        root_pose_w: torch.Tensor,
        joint_vel: torch.Tensor,
        upright: torch.Tensor,
        selected_contact_max: torch.Tensor,
        rotor_collision_force: torch.Tensor,
        closure_error: torch.Tensor,
        contact_invalid: torch.Tensor,
        extra_reasons: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Update timers and return `(failure_mask, per_reason_masks)`."""
        self.tilt_age.copy_(
            torch.where(
                upright < self.cfg.tilt_upright_threshold,
                self.tilt_age + dt,
                torch.zeros_like(self.tilt_age),
            )
        )
        self.selected_contact_age.copy_(
            torch.where(
                selected_contact_max > self.cfg.selected_contact_threshold,
                self.selected_contact_age + dt,
                torch.zeros_like(self.selected_contact_age),
            )
        )

        finite = torch.isfinite(root_pose_w).all(dim=-1) & torch.isfinite(joint_vel).all(dim=-1)
        reasons: dict[str, torch.Tensor] = {
            "nonfinite": ~finite,
            "invalid_contact": contact_invalid.clone(),
            "tilt": self.tilt_age > self.cfg.tilt_termination_seconds,
            "selected_contact": self.selected_contact_age > self.cfg.selected_contact_seconds,
            "rotor_collision": rotor_collision_force > self.cfg.rotor_collision_threshold,
            "closure": closure_error > self.cfg.closure_termination_m,
        }
        if extra_reasons:
            reasons.update(extra_reasons)

        self.last_reasons = reasons
        failure = torch.stack(list(reasons.values())).any(dim=0)
        return failure, reasons
