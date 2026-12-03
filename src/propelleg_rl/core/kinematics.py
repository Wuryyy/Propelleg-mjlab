"""Quaternion (native wxyz), encoder differentiation, and five-bar kinematics."""

from __future__ import annotations

import math
from typing import Sequence

import torch


def quat_rotate(q_wxyz: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate vector(s) `v` by unit quaternion(s) `q_wxyz` ([w, x, y, z])."""
    w = q_wxyz[..., :1]
    xyz = q_wxyz[..., 1:4]
    uv = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + w * uv + torch.cross(xyz, uv, dim=-1)


def quat_rotate_inv(q_wxyz: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate vector(s) `v` by the conjugate of unit quaternion(s) `q_wxyz`."""
    w = q_wxyz[..., :1]
    xyz = -q_wxyz[..., 1:4]
    uv = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + w * uv + torch.cross(xyz, uv, dim=-1)


def quat_mul(a_wxyz: torch.Tensor, b_wxyz: torch.Tensor) -> torch.Tensor:
    """Hamilton product of two `wxyz` quaternions."""
    aw, ax, ay, az = a_wxyz.unbind(-1)
    bw, bx, by, bz = b_wxyz.unbind(-1)
    return torch.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        dim=-1,
    )


def encoder_velocity(position: torch.Tensor, previous: torch.Tensor, dt: float) -> torch.Tensor:
    """Finite-difference joint velocity wrapped smoothly across +/- pi."""
    return ((position - previous + math.pi) % (2.0 * math.pi) - math.pi) / dt


def five_bar_closure_error(
    body_pose_w: torch.Tensor,
    loop_constraints: Sequence[tuple[int, int, torch.Tensor, torch.Tensor]],
) -> torch.Tensor:
    """Maximum Euclidean separation (m) across all five-bar point constraints."""
    num_envs = body_pose_w.shape[0]
    closure = torch.zeros(num_envs, device=body_pose_w.device, dtype=body_pose_w.dtype)
    for body_a, body_b, anchor_a, anchor_b in loop_constraints:
        pos_a = body_pose_w[:, body_a, :3] + quat_rotate(
            body_pose_w[:, body_a, 3:7], anchor_a.expand(num_envs, -1)
        )
        pos_b = body_pose_w[:, body_b, :3] + quat_rotate(
            body_pose_w[:, body_b, 3:7], anchor_b.expand(num_envs, -1)
        )
        closure = torch.maximum(closure, torch.linalg.vector_norm(pos_a - pos_b, dim=-1))
    return closure


def wheel_ground_motion(
    link_velocity: torch.Tensor,
    center_offset: torch.Tensor,
    axis: torch.Tensor,
    radius: float,
    width: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute wheel center velocity and lowest contact-point XY slip velocity."""
    omega = link_velocity[..., 3:]
    center_velocity = link_velocity[..., :3] + torch.cross(omega, center_offset, dim=-1)
    normal = torch.zeros_like(axis)
    normal[..., 2] = 1.0
    radial = normal - axis * axis[..., 2:3]
    radial = radial / torch.linalg.vector_norm(radial, dim=-1, keepdim=True).clamp_min(1e-6)
    bottom = -radius * radial - 0.5 * width * axis * torch.sign(axis[..., 2:3])
    surface_velocity = center_velocity + torch.cross(omega, bottom, dim=-1)
    return center_velocity, surface_velocity[..., :2]


def wheel_clearance(
    centers_w: torch.Tensor,
    axis_w: torch.Tensor,
    env_origin_z: torch.Tensor,
    radius: float,
    width: float,
) -> torch.Tensor:
    """Compute wheel bottom clearance (m) above flat ground at `env_origin_z`."""
    support = radius * (1.0 - axis_w[..., 2].square()).clamp_min(0.0).sqrt() + 0.5 * width * axis_w[..., 2].abs()
    return centers_w[..., 2] - env_origin_z[:, None] - support


def leg_kinematics(
    root_pose_w: torch.Tensor,
    wheel_centers_w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `(leg_angle [rad], leg_length [m])` from base origin to wheel centers."""
    delta = wheel_centers_w - root_pose_w[:, None, :3]
    local = quat_rotate_inv(root_pose_w[:, None, 3:7].expand(-1, 2, -1), delta)
    leg_angle = torch.atan2(local[..., 0], local[..., 2])
    leg_length = torch.linalg.vector_norm(local[..., [0, 2]], dim=-1)
    return leg_angle, leg_length
