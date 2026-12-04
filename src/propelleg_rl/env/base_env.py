"""Clean batched GPU environment built on mjlab.sim.Simulation + mujoco_warp."""

from __future__ import annotations

import math
import random
from typing import Any

import numpy as np
import torch

from ..assets import (
    ACTIVE,
    HIPS,
    JOINTS,
    SIGN,
    UPRIGHT_BASE_QUAT_WXYZ,
    WHEELS,
    load_geometry,
    load_loops,
    load_motors,
    nominal_full_pose,
)
from ..core.actuators import PropellegActuators
from ..core.kinematics import (
    encoder_velocity,
    five_bar_closure_error,
    leg_kinematics,
    quat_mul,
    quat_rotate,
    quat_rotate_inv,
    wheel_clearance,
    wheel_ground_motion,
)
from ..core.observations import build_obs_frame, make_noise_vector, push_history
from ..core.physics import Physics
from ..core.randomization import apply_startup_randomization
from ..state_machines import NullStateMachine, StateMachineBase
from ..tasks.base_cfg import BaseTaskCfg
from .commands import CommandManager
from .rewards import compute_reward_rates
from .terminations import TerminationTracker


class BaseEnv:
    """Vectorized mjlab simulation environment for PropelLeg V4."""

    def __init__(
        self,
        task: BaseTaskCfg,
        device: str = "cuda:0",
        *,
        evaluation: bool = False,
        state_machine: StateMachineBase | None = None,
    ) -> None:
        self.task = task
        self.device = torch.device(device)
        self.evaluation = bool(evaluation)
        self.state_machine = state_machine if state_machine is not None else NullStateMachine()

        self.num_envs = task.physics.num_envs
        self.step_dt = task.physics.policy_dt
        self.max_episode_length = math.ceil(task.physics.episode_seconds / self.step_dt)
        self.frame_dim = task.obs.obs_dim
        self.history_frames = task.obs.history_frames
        self.action_dim = task.obs.action_dim

        self.physics = Physics(
            num_envs=self.num_envs,
            motor_dt=task.physics.motor_dt,
            integrator_dt=task.physics.integrator_dt,
            solver_iterations=task.physics.solver_position_iterations,
            solver_ls_iterations=task.physics.solver_velocity_iterations,
            device=str(self.device),
            self_collisions=task.physics.self_collisions,
            rotors_enabled=task.actuator.rotors_enabled,
            hip_armature=task.physics.hip_armature,
            wheel_armature=task.physics.wheel_armature,
        )
        self.active_ids = list(self.physics.active_ids)
        if tuple(self.physics.joint_names) != JOINTS:
            raise ValueError("MJCF joint ordering does not match V4 JOINTS")

        self.body_names = list(self.physics.body_names)
        self.base_id = self.body_names.index("base_link")
        self.wheel_ids = [self.body_names.index(f"{s}_wheel") for s in ("left", "right")]
        self.carrier_ids = [self.body_names.index(f"{s}_upper_a") for s in ("left", "right")]
        self.rotor_sensor_ids = [i for i, n in enumerate(self.physics.sensor.body_names) if n.endswith("_propeller")]
        self.penalized_contact_indices = [
            self.physics.sensor.body_names.index(name) for name in task.terminations.penalized_contact_bodies
        ]

        self.geometry = load_geometry()
        self.motors_cfg = load_motors()
        self.omega_max = float(self.motors_cfg["rotor"]["omega_max"])
        self.frame_sign = torch.tensor(SIGN, device=self.device, dtype=torch.float32)
        self.wheel_centers = torch.tensor(
            [self.geometry["wheel_centers"][s] for s in ("left", "right")],
            device=self.device,
            dtype=torch.float32,
        )
        self.hub_axes = torch.tensor(
            [self.geometry["rotors"][s]["axis_carrier"] for s in ("left", "right")],
            device=self.device,
            dtype=torch.float32,
        )
        self.hub_positions = torch.tensor(
            [self.geometry["rotors"][s]["origin_m"] for s in ("left", "right")],
            device=self.device,
            dtype=torch.float32,
        )
        self.loops: list[tuple[int, int, torch.Tensor, torch.Tensor]] = []
        for loop in load_loops()["closures"]:
            for pt in loop["point_constraints"]:
                self.loops.append(
                    (
                        self.body_names.index(loop["body_a"]),
                        self.body_names.index(loop["body_b"]),
                        torch.tensor(pt["anchor_body_a_m"], device=self.device, dtype=torch.float32),
                        torch.tensor(pt["anchor_body_b_m"], device=self.device, dtype=torch.float32),
                    )
                )

        n, dev = self.num_envs, self.device
        self.nominal_full_q = torch.tensor(nominal_full_pose(), device=dev, dtype=torch.float32)
        self.default_q = self.nominal_full_q[self.active_ids].unsqueeze(0).expand(n, -1).clone()
        self.logical_limits = self.physics.data.joint_pos_limits.torch[:, self.active_ids].clone()

        self.actuators = PropellegActuators(
            n,
            task.physics.motor_dt,
            dev,
            hip_kp=task.actuator.hip_kp,
            hip_kd=task.actuator.hip_kd,
            wheel_kd=task.actuator.wheel_kd,
            position_scale=task.actuator.position_scale,
            velocity_scale=task.actuator.velocity_scale,
            enable_sysid_model=task.actuator.enable_sysid_model,
            velocity_lpf_alpha=task.actuator.velocity_lpf_alpha,
            rotors_enabled=task.actuator.rotors_enabled,
            motors_cfg=self.motors_cfg,
        )
        self.command_manager = CommandManager(n, task.commands, dev)
        self.terminations = TerminationTracker(n, task.terminations, dev)

        self.noise_vector = make_noise_vector(dev, task.obs.noise_scale)
        self.episode_length_buf = torch.zeros(n, device=dev, dtype=torch.long)
        self.common_step_counter = 0
        self.age = torch.zeros(n, device=dev, dtype=torch.float32)

        self.actions = torch.zeros((n, self.action_dim), device=dev, dtype=torch.float32)
        self.last_actions = torch.zeros_like(self.actions)
        self.older_actions = torch.zeros_like(self.actions)
        self.history = torch.zeros((n, self.history_frames, self.frame_dim), device=dev, dtype=torch.float32)
        self.current_obs = torch.zeros((n, self.frame_dim), device=dev, dtype=torch.float32)
        self._history_fresh = torch.ones(n, device=dev, dtype=torch.bool)

        self.previous_q = self.physics.data.joint_pos.torch[:, self.active_ids].clone()
        self.measured_qd = torch.zeros((n, 6), device=dev, dtype=torch.float32)
        self.last_qd = torch.zeros((n, 6), device=dev, dtype=torch.float32)
        self.joint_acceleration = torch.zeros((n, 6), device=dev, dtype=torch.float32)
        self._joint_stamp = self.physics.data._sim_timestamp

        self.previous_base_pos = self.physics.data.root_pose_w.torch[:, :3].clone()
        self.measured_velocity = torch.zeros((n, 3), device=dev, dtype=torch.float32)
        self._velocity_tick = -1

        self.applied_effort = torch.zeros((n, 6), device=dev, dtype=torch.float32)
        self.selected_contact_max = torch.zeros(n, device=dev, dtype=torch.float32)
        self.contact_invalid = torch.zeros(n, device=dev, dtype=torch.bool)
        self.step_closure_error = torch.zeros(n, device=dev, dtype=torch.float32)

        self.base_mass = self.physics.data.body_mass.torch.clone()
        self.base_com = self.physics.data.body_com_pose_b.torch.clone()
        self.mass = self.base_mass.clone()
        self.com = self.base_com.clone()
        self.friction = torch.full((n,), 0.5, device=dev, dtype=torch.float32)
        self.restitution = torch.zeros(n, device=dev, dtype=torch.float32)

        max_delay_steps = round(0.010 / task.physics.motor_dt)
        self.action_fifo = torch.zeros((n, max_delay_steps + 1, self.action_dim), device=dev, dtype=torch.float32)
        self.action_delay = torch.zeros(n, device=dev, dtype=torch.long)
        self.wheel_delay = torch.zeros((n, 2), device=dev, dtype=torch.long)

        self.episode_sums: dict[str, torch.Tensor] = {}
        self.extras: dict[str, Any] = {}
        self._metrics: dict[str, torch.Tensor] | None = None
        self._tick = 0
        self._obs_tick = -1

        self._configure_joints()
        if not self.evaluation and task.randomization.enabled:
            self.mass, self.com = apply_startup_randomization(
                task.randomization,
                self.physics,
                self.actuators,
                self.default_q,
                self.base_mass,
                self.base_com,
                self.base_id,
                self.friction,
                self.restitution,
                self.action_delay,
                self.wheel_delay,
                task.physics.motor_dt,
                max_delay_steps,
                dev,
            )

    def _configure_joints(self) -> None:
        damping = torch.tensor(
            [self.geometry["passive_damping"][j] for j in JOINTS],
            device=self.device,
            dtype=torch.float32,
        )
        armature = torch.tensor(
            [
                self.task.physics.hip_armature
                if "hip" in j
                else (self.task.physics.wheel_armature if "wheel" in j else 0.0)
                for j in JOINTS
            ],
            device=self.device,
            dtype=torch.float32,
        )
        self.physics.set_joint_dynamics(
            viscous_damping=damping.unsqueeze(0).expand(self.num_envs, -1).contiguous(),
            armature=armature.unsqueeze(0).expand(self.num_envs, -1).contiguous(),
        )

    def reset(self, *, seed: int | None = None) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
        self.extras = {}
        env_ids = torch.arange(self.num_envs, device=self.device)
        self._reset_idx(env_ids)
        self.physics.forward()
        return self._get_observations(), self.extras

    def step(self, actions: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Advance one 100 Hz policy step (2 x 5 ms motor steps)."""
        self.extras = {}
        self._pre_physics_step(actions.to(self.device))
        for _ in range(self.task.physics.decimation):
            self._apply_action()
            self.physics.step()
        self.episode_length_buf += 1
        self.common_step_counter += 1
        self.age += self.step_dt

        if not self.evaluation:
            resample = (
                (self.age / self.task.commands.resampling_seconds).floor()
                > ((self.age - self.step_dt) / self.task.commands.resampling_seconds).floor()
            )
            if resample.any():
                self.command_manager.sample(resample.nonzero(as_tuple=True)[0], evaluation=False)

        metrics = self._compute_metrics()
        self.state_machine.post_step(self, metrics)

        failure, reasons = self.terminations.update(
            dt=self.step_dt,
            root_pose_w=self.physics.data.root_pose_w.torch,
            joint_vel=self.physics.data.joint_vel.torch,
            upright=metrics["upright"],
            selected_contact_max=self.selected_contact_max,
            rotor_collision_force=metrics["rotor_collision"],
            closure_error=metrics["closure"],
            contact_invalid=self.contact_invalid,
            extra_reasons=self.state_machine.termination_reasons(self, metrics),
        )
        self.step_closure_error.copy_(metrics["closure"])

        reward = self._get_rewards(metrics)
        terminated = failure
        truncated = (self.episode_length_buf >= self.max_episode_length) & ~terminated
        reset_ids = (terminated | truncated).nonzero(as_tuple=True)[0]
        if len(reset_ids):
            self.extras["final_obs"] = self._get_observations()
            self._log_episode_summary(reset_ids, reasons)
            self._reset_idx(reset_ids)
            self.physics.forward()

        return self._get_observations(), reward, terminated, truncated, self.extras

    def close(self) -> None:
        self.physics.close()

    def joint_velocity(self) -> torch.Tensor:
        """5 ms finite-difference joint velocities in `ACTIVE` order."""
        stamp = self.physics.data._sim_timestamp
        if stamp != self._joint_stamp:
            q = self.physics.data.joint_pos.torch[:, self.active_ids]
            self.measured_qd.copy_(encoder_velocity(q, self.previous_q, self.task.physics.motor_dt))
            self.previous_q.copy_(q)
            self._joint_stamp = stamp
        return self.measured_qd

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        if not torch.isfinite(actions).all():
            raise FloatingPointError("Policy produced non-finite actions")
        self.older_actions.copy_(self.last_actions)
        self.last_actions.copy_(self.actions)
        self.actions.copy_(actions.clamp(-self.task.actuator.clip_actions, self.task.actuator.clip_actions))
        self.actions[:, 6:] = self.actions[:, 6:].clamp(0.0, 1.0) if self.task.actuator.rotors_enabled else 0.0

        self.selected_contact_max.zero_()
        self.contact_invalid.zero_()
        self._metrics = None
        self._tick += 1
        self.state_machine.pre_step(self, self.actions)

        rand = self.task.randomization
        if not self.evaluation and rand.pushes and self._tick % round(rand.push_interval / self.step_dt) == 0:
            velocity = self.physics.data.root_vel_w.torch.clone()
            velocity[:, :2].uniform_(-rand.push_velocity, rand.push_velocity)
            self.physics.write_root_velocity_to_sim_index(root_velocity=velocity.contiguous())

    def _apply_action(self) -> None:
        net_forces = self.physics.sensor.net_normal_forces_w
        if self.penalized_contact_indices:
            selected = torch.linalg.vector_norm(net_forces[:, self.penalized_contact_indices], dim=-1).amax(dim=-1)
            self.selected_contact_max.copy_(torch.maximum(self.selected_contact_max, selected))
        self.contact_invalid |= self.physics.sensor.invalid_torch.bool()

        self.action_fifo[:, :-1] = self.action_fifo[:, 1:].clone()
        self.action_fifo[:, -1] = self.actions
        env_idx = torch.arange(self.num_envs, device=self.device)
        delayed = self.action_fifo[env_idx, self.action_fifo.shape[1] - 1 - self.action_delay].clone()
        for k, j in enumerate(WHEELS):
            delay = (self.action_delay + self.wheel_delay[:, k]).clamp_max(self.action_fifo.shape[1] - 1)
            delayed[:, j] = self.action_fifo[env_idx, self.action_fifo.shape[1] - 1 - delay, j]

        q = self.physics.data.joint_pos.torch[:, self.active_ids]
        qd = self.joint_velocity()
        requested = self.actuators.compute_pd_targets(delayed, q, qd, self.default_q)
        effort, force, reaction = self.actuators.step(
            requested, delayed[:, 6:], self.physics.data.joint_vel.torch[:, self.active_ids]
        )
        self.applied_effort.copy_(effort)
        self.physics.set_effort(effort)

        self.physics.clear_external_wrenches()
        if self.task.actuator.rotors_enabled:
            pose = self.physics.data.body_pose_w.torch[:, self.carrier_ids]
            axis = quat_rotate(pose[..., 3:7], self.hub_axes.expand(self.num_envs, -1, -1))
            position = pose[..., :3] + quat_rotate(pose[..., 3:7], self.hub_positions.expand(self.num_envs, -1, -1))
            self.physics.apply_rotor_wrenches(
                (axis * force[..., None]).contiguous(),
                (axis * reaction[..., None]).contiguous(),
                position.contiguous(),
                self.carrier_ids,
            )

    def _compute_metrics(self) -> dict[str, torch.Tensor]:
        if self._metrics is not None:
            return self._metrics
        root = self.physics.data.root_pose_w.torch
        if self._velocity_tick != self._tick:
            vel_world = (root[:, :3] - self.previous_base_pos) / self.step_dt
            self.measured_velocity.copy_(quat_rotate_inv(root[:, 3:7], vel_world) * self.frame_sign)
            self.previous_base_pos.copy_(root[:, :3])
            self._velocity_tick = self._tick

        bodies = self.physics.data.body_pose_w.torch
        wheel_pose = bodies[:, self.wheel_ids]
        centers = wheel_pose[..., :3] + quat_rotate(
            wheel_pose[..., 3:7], self.wheel_centers.expand(self.num_envs, -1, -1)
        )
        axis = quat_rotate(
            wheel_pose[..., 3:7],
            wheel_pose.new_tensor([0.0, 1.0, 0.0]).expand(self.num_envs, 2, -1),
        )
        clearance = wheel_clearance(
            centers,
            axis,
            torch.zeros(self.num_envs, device=self.device, dtype=torch.float32),
            float(self.geometry["wheel_radius_m"]),
            float(self.geometry["wheel_width_m"]),
        )
        leg_angle, leg_length = leg_kinematics(root, centers)
        wheel_vel, ground_slip = wheel_ground_motion(
            self.physics.data.body_link_vel_w.torch[:, self.wheel_ids],
            centers - wheel_pose[..., :3],
            axis,
            float(self.geometry["wheel_radius_m"]),
            float(self.geometry["wheel_width_m"]),
        )
        closure = five_bar_closure_error(bodies, self.loops)
        gravity = self.physics.data.projected_gravity_b.torch * self.frame_sign
        angular = self.physics.data.root_ang_vel_b.torch * self.frame_sign

        net_forces = self.physics.sensor.net_normal_forces_w
        wheel_forces = net_forces[:, self.wheel_ids]
        rotor_collision = (
            torch.linalg.vector_norm(net_forces[:, self.rotor_sensor_ids], dim=-1).amax(dim=-1)
            if self.rotor_sensor_ids
            else torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        )

        self._metrics = {
            "height": root[:, 2],
            "velocity": self.measured_velocity,
            "angular": angular,
            "gravity": gravity,
            "upright": -gravity[:, 2],
            "wheel_forces": wheel_forces,
            "clearance": clearance,
            "leg_angle": leg_angle,
            "leg_length": leg_length,
            "wheel_center_velocity": wheel_vel,
            "wheel_ground_slip": ground_slip,
            "closure": closure,
            "rotor_collision": rotor_collision,
        }
        return self._metrics

    def _get_rewards(self, metrics: dict[str, torch.Tensor]) -> torch.Tensor:
        qd = self.joint_velocity()
        qdd = (self.last_qd - qd) / self.step_dt
        self.last_qd.copy_(qd)
        self.joint_acceleration.copy_(qdd)

        q_hip = self.physics.data.joint_pos.torch[:, self.active_ids][:, HIPS]
        penalized_forces = self.physics.sensor.net_normal_forces_w[:, self.penalized_contact_indices]
        extra_rates = self.state_machine.reward_terms(self, metrics)

        _, rates = compute_reward_rates(
            self.task.rewards,
            commands=self.command_manager.commands,
            velocity_b=metrics["velocity"],
            angular_b=metrics["angular"],
            height=metrics["height"],
            gravity_b=metrics["gravity"],
            leg_angle=metrics["leg_angle"],
            hip_q=q_hip,
            hip_qd=qd[:, HIPS],
            joint_qdd=qdd,
            applied_effort=self.applied_effort,
            actions=self.actions,
            last_actions=self.last_actions,
            older_actions=self.older_actions,
            penalized_contact_forces=penalized_forces,
            hip_limits=self.logical_limits[:, HIPS],
            extra_rates=extra_rates,
        )

        reward = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        for name, rate in rates.items():
            step_val = rate * self.step_dt
            reward += step_val
            if name not in self.episode_sums:
                self.episode_sums[name] = torch.zeros_like(reward)
            self.episode_sums[name] += step_val

        if not torch.isfinite(reward).all():
            raise FloatingPointError("Reward contains non-finite values")
        return reward

    def _get_observations(self) -> dict[str, torch.Tensor]:
        m = self._compute_metrics()
        commands, jump_commands = self.state_machine.command_override(
            self, self.command_manager.commands, self.command_manager.jump_commands
        )
        q = self.physics.data.joint_pos.torch[:, self.active_ids]
        qd = self.joint_velocity()
        rotor_norm = (
            self.actuators.omega / self.omega_max
            if self.task.actuator.rotors_enabled
            else torch.zeros((self.num_envs, 2), device=self.device, dtype=torch.float32)
        )
        clean = build_obs_frame(
            angular_vel=m["angular"],
            gravity=m["gravity"],
            commands=commands,
            jump_commands=jump_commands,
            hip_pos_rel=q[:, HIPS] - self.default_q[:, HIPS],
            joint_vel=qd,
            prev_action=self.actions,
            rotor_omega_norm=rotor_norm,
            clip_observations=self.task.obs.clip_observations,
        )
        current = clean.clone()
        if not self.evaluation and self.task.obs.observation_noise:
            current = (current + (2.0 * torch.rand_like(current) - 1.0) * self.noise_vector).clamp(
                -self.task.obs.clip_observations, self.task.obs.clip_observations
            )

        if self._obs_tick != self._tick:
            push_history(self.history, current)
            self._obs_tick = self._tick
        else:
            current[~self._history_fresh] = self.current_obs[~self._history_fresh]

        if self._history_fresh.any():
            self.history[self._history_fresh] = current[self._history_fresh, None, :].expand(
                -1, self.history_frames, -1
            )
            self._history_fresh.fill_(False)
        self.current_obs.copy_(current)

        # Privileged critic observations: first 3 dims are true body linear velocity * 2.0
        # (used by VelocityPPO to supervise the actor's history encoder).
        true_lin_vel_b = quat_rotate_inv(
            self.physics.data.root_pose_w.torch[:, 3:7],
            self.physics.data.root_vel_w.torch[:, :3],
        ) * self.frame_sign
        mass_offset = (self.mass[:, self.base_id] - self.base_mass[:, self.base_id])[:, None]
        com_offset = self.com[:, self.base_id, :3] - self.base_com[:, self.base_id, :3]
        critic = torch.cat(
            (
                true_lin_vel_b * 2.0,
                clean,
                self.last_actions,
                self.older_actions,
                self.joint_acceleration * 0.0025,
                m["wheel_forces"].reshape(self.num_envs, 6) * 0.02,
                self.applied_effort * 0.05,
                mass_offset,
                com_offset,
                self.friction[:, None],
                self.restitution[:, None],
            ),
            dim=-1,
        ).clamp(-self.task.obs.clip_observations, self.task.obs.clip_observations)

        return {
            "policy": current.clone(),
            "history": self.history.flatten(1).clone(),
            "critic": critic.clone(),
        }

    def _log_episode_summary(self, env_ids: torch.Tensor, reasons: dict[str, torch.Tensor]) -> None:
        log = self.extras.setdefault("log", {})
        duration = (self.episode_length_buf[env_ids].float() * self.step_dt).clamp_min(self.step_dt)
        for name, total in self.episode_sums.items():
            log[f"reward/{name}"] = float((total[env_ids] / duration).mean())
        for name, mask in reasons.items():
            log[f"termination/{name}"] = float(mask[env_ids].float().mean())
        log.update(self.state_machine.extra_logs(self, env_ids))

    def _reset_idx(self, env_ids: torch.Tensor) -> None:
        if len(env_ids) == 0:
            return
        self.physics.reset(env_ids)
        self.episode_length_buf[env_ids] = 0
        self.age[env_ids] = 0.0
        self.command_manager.sample(env_ids, evaluation=self.evaluation)

        count = len(env_ids)
        root = torch.zeros((count, 7), device=self.device, dtype=torch.float32)
        root[:, 2] = self.task.physics.initial_root_z
        upright_q = root.new_tensor(UPRIGHT_BASE_QUAT_WXYZ).expand(count, -1)

        pitch_deg = self.task.physics.initial_pitch_range_deg
        if pitch_deg > 0.0 and not self.evaluation:
            pitch = torch.empty(count, device=self.device, dtype=torch.float32).uniform_(
                -math.radians(pitch_deg), math.radians(pitch_deg)
            )
            half = 0.5 * pitch
            delta_q = torch.stack(
                (torch.cos(half), torch.zeros_like(half), torch.sin(half), torch.zeros_like(half)),
                dim=-1,
            )
            root[:, 3:7] = quat_mul(upright_q, delta_q)
        else:
            root[:, 3:7] = upright_q

        vel = torch.zeros((count, 6), device=self.device, dtype=torch.float32)
        if not self.evaluation:
            if self.task.physics.initial_velocity_range > 0.0:
                vel[:, :3].uniform_(
                    -self.task.physics.initial_velocity_range,
                    self.task.physics.initial_velocity_range,
                )
            if self.task.physics.initial_angular_velocity_range > 0.0:
                vel[:, 3:].uniform_(
                    -self.task.physics.initial_angular_velocity_range,
                    self.task.physics.initial_angular_velocity_range,
                )

        q = self.nominal_full_q.unsqueeze(0).expand(count, -1).clone()
        self.physics.write_root_pose_to_sim_index(root_pose_wxyz=root.contiguous(), env_ids=env_ids)
        self.physics.write_root_velocity_to_sim_index(root_velocity=vel.contiguous(), env_ids=env_ids)
        self.physics.write_joint_state_to_sim_index(
            position=q.contiguous(), velocity=torch.zeros_like(q), env_ids=env_ids
        )

        self.previous_base_pos[env_ids] = root[:, :3]
        self.measured_velocity[env_ids] = 0.0
        self.previous_q[env_ids] = q[:, self.active_ids]
        self.measured_qd[env_ids] = 0.0
        self.last_qd[env_ids] = 0.0
        self.joint_acceleration[env_ids] = 0.0
        self.applied_effort[env_ids] = 0.0
        self.selected_contact_max[env_ids] = 0.0
        self.contact_invalid[env_ids] = False

        self.actions[env_ids] = 0.0
        self.last_actions[env_ids] = 0.0
        self.older_actions[env_ids] = 0.0
        self.action_fifo[env_ids] = 0.0
        self._history_fresh[env_ids] = True

        self.actuators.reset(env_ids)
        self.terminations.reset(env_ids)
        self.state_machine.reset(self, env_ids)
        for total in self.episode_sums.values():
            total[env_ids] = 0.0
        self._metrics = None
