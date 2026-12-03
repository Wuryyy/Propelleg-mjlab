"""32-dim actor frame construction, 5-frame history FIFO, and observation noise.

Observation layout (`OBS_DIM = 32`, `HISTORY_FRAMES = 5` -> `HISTORY_DIM = 160`):
- `[0:3]`   base_ang_vel * 0.25       (rad/s in training frame)
- `[3:6]`   projected_gravity         (unit vector, [0, 0, -1] when upright)
- `[6:9]`   locomotion commands       [vx * 2.0, yaw * 0.25, height * 5.0]
- `[9:12]`  reserved jump commands    [jump_flag, jump_phase, target_jump_height] (0 in plane)
- `[12:16]` hip_pos_rel               q[HIPS] - default_q[HIPS] (rad)
- `[16:22]` joint_vel * 0.05          5 ms encoder-diff speeds in ACTIVE order (rad/s)
- `[22:30]` prev_action               clipped 8-dim previous action
- `[30:32]` rotor_omega_norm          rotor_omega / omega_max (0 when rotors disabled)
"""

from __future__ import annotations

import torch

from ..assets import OBS_DIM

OBS_LAYOUT: dict[str, slice] = {
    "base_ang_vel": slice(0, 3),
    "projected_gravity": slice(3, 6),
    "commands": slice(6, 9),
    "jump_commands": slice(9, 12),
    "hip_pos_rel": slice(12, 16),
    "joint_vel": slice(16, 22),
    "prev_action": slice(22, 30),
    "rotor_omega_norm": slice(30, 32),
}


def build_obs_frame(
    angular_vel: torch.Tensor,
    gravity: torch.Tensor,
    commands: torch.Tensor,
    jump_commands: torch.Tensor,
    hip_pos_rel: torch.Tensor,
    joint_vel: torch.Tensor,
    prev_action: torch.Tensor,
    rotor_omega_norm: torch.Tensor,
    clip_observations: float = 100.0,
) -> torch.Tensor:
    """Assemble the clean 32-dim observation vector."""
    cmd_scale = commands.new_tensor([2.0, 0.25, 5.0])
    frame = torch.cat(
        (
            angular_vel * 0.25,
            gravity,
            commands * cmd_scale,
            jump_commands,
            hip_pos_rel,
            joint_vel * 0.05,
            prev_action,
            rotor_omega_norm,
        ),
        dim=-1,
    )
    if frame.shape[-1] != OBS_DIM:
        raise ValueError(f"Expected {OBS_DIM}-dim frame, got {frame.shape[-1]}")
    return frame.clamp(-clip_observations, clip_observations)


def make_noise_vector(device: torch.device | str, noise_scale: float = 1.0) -> torch.Tensor:
    """Return per-dimension uniform noise amplitudes for the 32-dim observation."""
    noise = torch.zeros(OBS_DIM, device=device, dtype=torch.float32)
    noise[0:3] = 0.2 * 0.25
    noise[3:6] = 0.05
    noise[12:16] = 0.02
    noise[16:22] = 1.5 * 0.05
    return noise * float(noise_scale)


def push_history(history: torch.Tensor, current: torch.Tensor) -> torch.Tensor:
    """Shift `(N, F, D)` history left by 1 frame and write `current` at `-1`."""
    history[:, :-1, :] = history[:, 1:, :].clone()
    history[:, -1, :] = current
    return history
