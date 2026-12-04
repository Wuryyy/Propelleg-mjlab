"""Batched V4 rigid-body physics, substep limits, ground contacts, and rotor wrenches."""

from __future__ import annotations

from types import SimpleNamespace

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp
from mjlab.entity.data import compute_velocity_from_cvel
from mjlab.managers.event_manager import RecomputeLevel
from mjlab.sim import MujocoCfg, Simulation, SimulationCfg
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

from ..assets import ACTIVE, ASSET_DIR, JOINTS, joint_speed_limits, load_calibration, load_geometry


@wp.func
def _step_fraction(q: float, v: float, limit: wp.vec2, speed: float, dt: float) -> float:
    fraction = float(1.0)
    if wp.abs(v) > speed:
        fraction = speed / wp.abs(v)
    if q < limit[0] - 1.0e-5 and v < 0.0:
        fraction = wp.min(fraction, 1.0 + (limit[0] - 1.0e-5 - q) / (v * dt))
    if q > limit[1] + 1.0e-5 and v > 0.0:
        fraction = wp.min(fraction, 1.0 + (limit[1] + 1.0e-5 - q) / (v * dt))
    return wp.max(0.0, fraction)


@wp.kernel
def _enforce_joint_limits(
    qpos: wp.array2d[float],
    qvel: wp.array2d[float],
    groups: wp.array2d[int],
    qids: wp.array[int],
    vids: wp.array[int],
    speeds: wp.array[float],
    ranges: wp.array[wp.vec2],
    dt: float,
):
    env, group = wp.tid()
    fraction = float(1.0)
    for k in range(4):
        j = groups[group, k]
        if j >= 0:
            q = qpos[env, qids[j]]
            v = qvel[env, vids[j]]
            fraction = wp.min(fraction, _step_fraction(q, v, ranges[j], speeds[j], dt))
    if fraction >= 1.0:
        return
    for k in range(4):
        j = groups[group, k]
        if j >= 0:
            v = qvel[env, vids[j]]
            qpos[env, qids[j]] += (fraction - 1.0) * dt * v
            qvel[env, vids[j]] = fraction * v


@wp.kernel
def _measure_ground_contacts(
    nacon: wp.array[int],
    nefc: wp.array[int],
    njmax: int,
    world: wp.array[int],
    geoms: wp.array[wp.vec2i],
    geom_body: wp.array[int],
    frames: wp.array[wp.mat33],
    forces: wp.array[wp.spatial_vector],
    body_index: wp.array[int],
    net: wp.array2d[wp.vec3],
    invalid: wp.array[int],
):
    i = wp.tid()
    if i >= nacon[0]:
        return
    env = world[i]
    if nacon[0] > world.shape[0] or nefc[env] > njmax:
        wp.atomic_max(invalid, env, 1)
        return
    a = geom_body[geoms[i][0]]
    b = geom_body[geoms[i][1]]
    if a != 0 and b != 0:
        return
    body = wp.max(a, b)
    j = body_index[body]
    if j < 0:
        return
    f = wp.max(forces[i][0], 0.0)
    sign = wp.where(a == 0, 1.0, -1.0)
    wp.atomic_add(net, env, j, frames[i][0] * (sign * f))


class GroundContactSensor:
    """Body-level net ground normal force accumulator across physics substeps."""

    def __init__(self, sim: Simulation, body_ids: np.ndarray, body_names: list[str]) -> None:
        self.sim = sim
        self.body_names = body_names
        net = torch.zeros((sim.num_envs, len(body_names), 3), device=sim.device, dtype=torch.float32)
        invalid = torch.zeros(sim.num_envs, device=sim.device, dtype=torch.int32)
        self.net_normal_forces_w = net
        self.invalid_torch = invalid
        self.net_wp = wp.from_torch(net, dtype=wp.vec3)
        self.invalid_wp = wp.from_torch(invalid)

        ids = np.full(sim.mj_model.nbody, -1, dtype=np.int32)
        ids[body_ids] = np.arange(len(body_ids), dtype=np.int32)
        self.body_index = wp.array(ids, dtype=int, device=sim.device)
        count = sim.wp_data.naconmax
        self.indices = wp.from_torch(torch.arange(count, dtype=torch.int32, device=sim.device))
        self.forces = wp.empty(count, dtype=wp.spatial_vector, device=sim.device)

    def begin_step(self) -> None:
        self.net_wp.zero_()
        self.invalid_wp.zero_()

    def accumulate(self) -> None:
        sim = self.sim
        d = sim.wp_data
        mjw.contact_force(sim.wp_model, d, self.indices, False, self.forces)
        wp.launch(
            _measure_ground_contacts,
            dim=d.naconmax,
            inputs=[
                d.nacon,
                d.nefc,
                d.njmax,
                d.contact.worldid,
                d.contact.geom,
                sim.wp_model.geom_bodyid,
                d.contact.frame,
                self.forces,
                self.body_index,
                self.net_wp,
                self.invalid_wp,
            ],
            device=sim.device,
        )

    def reset(self, env_ids: torch.Tensor) -> None:
        self.net_normal_forces_w[env_ids] = 0.0
        self.invalid_torch[env_ids] = 0


def _field(tensor: torch.Tensor) -> SimpleNamespace:
    return SimpleNamespace(torch=tensor)


def configure_v4_model(
    host: mujoco.MjModel,
    *,
    self_collisions: bool = False,
    wheel_solref: tuple[float, float] = (0.005, 1.0),
    hip_armature: float = 5e-4,
    wheel_armature: float = 1e-3,
) -> None:
    """Configure contact cone, wheel contact stiffness, joint dynamics, and calibrated limits."""
    host.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    robot_geoms = (host.geom_bodyid != 0) & (host.geom_contype != 0)
    if self_collisions:
        host.geom_conaffinity[robot_geoms] = 3
    else:
        host.geom_contype[robot_geoms] = 2
        host.geom_conaffinity[robot_geoms] = 1
    host.geom_priority[robot_geoms] = 1
    host.geom_friction[robot_geoms, 0] = 0.5

    wheel_ids = [host.body(f"{side}_wheel").id for side in ("left", "right")]
    collision = (host.geom_contype != 0) | (host.geom_conaffinity != 0)
    wheel_geoms = np.isin(host.geom_bodyid, wheel_ids) & collision
    host.geom_solref[wheel_geoms] = wheel_solref
    host.geom_priority[wheel_geoms] = 1

    passive_damping = load_geometry().get("passive_damping", {})
    for name in JOINTS:
        dof = int(host.joint(name).dofadr[0])
        if name in passive_damping:
            host.dof_damping[dof] = float(passive_damping[name])
        if "hip" in name:
            host.dof_armature[dof] = float(hip_armature)
        elif "wheel" in name:
            host.dof_armature[dof] = float(wheel_armature)

    calibrated_limits = load_calibration().get("limits_rad", {})
    for name, limits in calibrated_limits.items():
        j = host.joint(name).id
        if not np.allclose(host.jnt_range[j], limits):
            raise ValueError(f"MJCF range and staged_calibration.json differ for {name}")
        host.jnt_solref[j] = (0.0002, 1.0)
        host.jnt_solimp[j] = (0.9999, 0.9999, 0.001, 0.5, 2.0)


class Physics:
    """Batched MuJoCo Warp simulation for PropelLeg V4 (native wxyz quaternions)."""

    def __init__(
        self,
        num_envs: int,
        motor_dt: float,
        integrator_dt: float,
        solver_iterations: int,
        solver_ls_iterations: int,
        device: str,
        *,
        self_collisions: bool = False,
        rotors_enabled: bool = False,
        hip_armature: float = 5e-4,
        wheel_armature: float = 1e-3,
    ) -> None:
        host = mujoco.MjModel.from_xml_path(str(ASSET_DIR / "model.xml"))
        configure_v4_model(
            host,
            self_collisions=self_collisions,
            hip_armature=hip_armature,
            wheel_armature=wheel_armature,
        )

        self.substeps = round(motor_dt / integrator_dt)
        if self.substeps < 1 or not np.isclose(motor_dt, self.substeps * integrator_dt):
            raise ValueError("motor_dt must be an integer multiple of integrator_dt")

        cfg = SimulationCfg(
            nconmax=48,
            njmax=256,
            broadphase="nxn",
            mujoco=MujocoCfg(
                timestep=float(integrator_dt),
                iterations=int(solver_iterations),
                ls_iterations=int(solver_ls_iterations),
                cone="elliptic",
            ),
        )
        if device == "cuda":
            device = "cuda:0"
        self.sim = Simulation(num_envs, cfg, model=host, device=device)
        self.device = device
        self.num_envs = num_envs
        self.dt = float(host.opt.timestep)
        self.rotors_enabled = bool(rotors_enabled)

        robot_geoms = (host.geom_bodyid != 0) & (host.geom_contype != 0)
        physical = np.flatnonzero(host.body_mass > 0.0)
        self.body_names = [host.body(int(i)).name for i in physical]
        self.num_bodies = len(physical)
        self.root_id = host.body("base_link").id
        self.body_ids = torch.as_tensor(physical, device=device)
        self.geom_ids = torch.as_tensor(np.flatnonzero(robot_geoms), device=device)

        nominal_ref = host.geom_solref[robot_geoms]
        critical_time = np.maximum(nominal_ref[:, 0], 2.0 * self.dt) * nominal_ref[:, 1]
        self.critical_contact_time = torch.as_tensor(critical_time, device=device, dtype=torch.float32)

        self.joint_names = JOINTS
        joint_ids = [host.joint(name).id for name in JOINTS]
        self.q_ids = torch.as_tensor(host.jnt_qposadr[joint_ids], device=device, dtype=torch.long)
        self.v_ids = torch.as_tensor(host.jnt_dofadr[joint_ids], device=device, dtype=torch.long)
        self.active_ids = [JOINTS.index(name) for name in ACTIVE]
        self.motor_ids = [host.actuator(name.replace("_joint", "_motor")).id for name in ACTIVE]
        self.joint_q = wp.from_torch(self.q_ids.int())
        self.joint_v = wp.from_torch(self.v_ids.int())

        groups = []
        for side in ("left", "right"):
            for names in (("hip_a", "knee_a", "hip_b", "knee_b"), ("wheel",), ("propeller",)):
                indices = [JOINTS.index(f"{side}_{name}_joint") for name in names]
                groups.append(indices + [-1] * (4 - len(indices)))
        self.limit_groups = wp.array(groups, dtype=int, device=device)
        self.speed_limits = wp.array(joint_speed_limits(), dtype=float, device=device)

        limits = host.jnt_range[joint_ids].copy()
        limits[~host.jnt_limited[joint_ids].astype(bool)] = [-float("inf"), float("inf")]
        self.ranges = wp.array(limits, dtype=wp.vec2, device=device)

        self.sim.expand_model_fields(
            (
                "body_mass",
                "body_inertia",
                "body_ipos",
                "body_subtreemass",
                "body_invweight0",
                "dof_invweight0",
                "dof_damping",
                "dof_armature",
                "dof_frictionloss",
                "actuator_acc0",
                "geom_friction",
                "geom_solref",
            )
        )
        self.model = self.sim.wp_model
        self.state = self.sim.wp_data
        self.qpos = wp.to_torch(self.state.qpos)
        self.qvel = wp.to_torch(self.state.qvel)
        self.ctrl = wp.to_torch(self.state.ctrl)
        self.external = wp.to_torch(self.state.xfrc_applied)
        self.com = wp.to_torch(self.model.body_ipos)
        self.sensor = GroundContactSensor(self.sim, physical, self.body_names)

        self.data = SimpleNamespace(_sim_timestamp=0)
        self.data.joint_pos_limits = _field(
            torch.as_tensor(limits, dtype=torch.float32, device=device).expand(num_envs, -1, -1)
        )
        self.data.body_mass = _field(wp.to_torch(self.model.body_mass)[:, self.body_ids])
        self.data.body_inertia = _field(wp.to_torch(self.model.body_inertia)[:, self.body_ids])
        iquat = torch.as_tensor(host.body_iquat[physical], dtype=torch.float32, device=device)
        self.data.body_com_pose_b = _field(
            torch.cat((self.com[:, self.body_ids], iquat.expand(num_envs, -1, -1)), dim=-1)
        )
        self.forward()

    def step(self) -> None:
        """Integrate one 5 ms motor step using 0.5 ms substeps."""
        with wp.ScopedDevice(self.sim.wp_device):
            self.sensor.begin_step()
            for _ in range(self.substeps):
                self.sim.step()
                self.sensor.accumulate()
                wp.launch(
                    _enforce_joint_limits,
                    dim=(self.num_envs, self.limit_groups.shape[0]),
                    inputs=[
                        self.state.qpos,
                        self.state.qvel,
                        self.limit_groups,
                        self.joint_q,
                        self.joint_v,
                        self.speed_limits,
                        self.ranges,
                        self.dt,
                    ],
                    device=self.device,
                )
            self.sensor.net_normal_forces_w.div_(self.substeps)
        self.data._sim_timestamp += 1
        self.forward()

    def forward(self) -> None:
        """Refresh forward kinematics and body velocities (native wxyz)."""
        with wp.ScopedDevice(self.sim.wp_device):
            mjw.forward(self.model, self.state)
        d = self.state
        ids = self.body_ids
        root = self.root_id
        pos = wp.to_torch(d.xpos)[:, ids]
        quat_wxyz = wp.to_torch(d.xquat)[:, ids]
        subtree = wp.to_torch(d.subtree_com)[:, root]
        cvel = wp.to_torch(d.cvel)
        self.data.body_pose_w = _field(torch.cat((pos, quat_wxyz), dim=-1))
        self.data.body_link_vel_w = _field(compute_velocity_from_cvel(pos, subtree[:, None], cvel[:, ids]))
        self.data.root_vel_w = _field(
            compute_velocity_from_cvel(wp.to_torch(d.xipos)[:, root], subtree, cvel[:, root])
        )
        self.data.root_pose_w = _field(self.qpos[:, :7].clone())
        self.data.root_ang_vel_b = _field(self.qvel[:, 3:6])
        self.data.projected_gravity_b = _field(-wp.to_torch(d.xmat)[:, root, 2, :])
        self.data.joint_pos = _field(self.qpos[:, self.q_ids])
        self.data.joint_vel = _field(self.qvel[:, self.v_ids])

    def reset(self, env_ids: torch.Tensor) -> None:
        self.sim.reset(env_ids)
        self.sensor.reset(env_ids)

    def close(self) -> None:
        wp.synchronize_device(self.sim.wp_device)

    def write_root_pose_to_sim_index(self, root_pose_wxyz: torch.Tensor, env_ids: torch.Tensor) -> None:
        self.qpos[env_ids, :7] = root_pose_wxyz

    def write_root_velocity_to_sim_index(
        self, root_velocity: torch.Tensor, env_ids: torch.Tensor | None = None
    ) -> None:
        ids = slice(None) if env_ids is None else env_ids
        q_wxyz = self.qpos[ids, 3:7]
        omega = root_velocity[:, 3:]
        offset = quat_apply(q_wxyz, self.com[ids, self.root_id])
        self.qvel[ids, :3] = root_velocity[:, :3] - torch.cross(omega, offset, dim=-1)
        self.qvel[ids, 3:6] = quat_apply_inverse(q_wxyz, omega)

    def write_joint_state_to_sim_index(
        self, position: torch.Tensor, velocity: torch.Tensor, env_ids: torch.Tensor
    ) -> None:
        self.qpos[env_ids[:, None], self.q_ids] = position
        self.qvel[env_ids[:, None], self.v_ids] = velocity

    def set_effort(self, value: torch.Tensor) -> None:
        self.ctrl[:, self.motor_ids] = value

    def clear_external_wrenches(self) -> None:
        if self.rotors_enabled:
            self.external.zero_()

    def apply_rotor_wrenches(
        self,
        forces_w: torch.Tensor,
        torques_w: torch.Tensor,
        positions_w: torch.Tensor,
        carrier_body_indices: list[int],
    ) -> None:
        if not self.rotors_enabled:
            return
        ids = self.body_ids[carrier_body_indices]
        offset = positions_w - wp.to_torch(self.state.xipos)[:, ids]
        self.external[:, ids, :3] = forces_w
        self.external[:, ids, 3:] = torques_w + torch.cross(offset, forces_w, dim=-1)

    def set_joint_dynamics(
        self,
        *,
        viscous_damping: torch.Tensor | None = None,
        armature: torch.Tensor | None = None,
        frictionloss: torch.Tensor | None = None,
    ) -> None:
        """Configure per-joint MuJoCo Warp damping, reflected inertia, and Coulomb loss."""
        if viscous_damping is not None:
            wp.to_torch(self.model.dof_damping)[:, self.v_ids] = viscous_damping
        if armature is not None:
            wp.to_torch(self.model.dof_armature)[:, self.v_ids] = armature
        if frictionloss is not None:
            wp.to_torch(self.model.dof_frictionloss)[:, self.v_ids] = frictionloss

    def set_masses_index(self, masses: torch.Tensor, env_ids: torch.Tensor) -> None:
        wp.to_torch(self.model.body_mass)[env_ids[:, None], self.body_ids] = masses
        self.data.body_mass.torch[env_ids.long()] = masses

    def set_inertias_index(self, inertias: torch.Tensor, env_ids: torch.Tensor) -> None:
        wp.to_torch(self.model.body_inertia)[env_ids[:, None], self.body_ids] = inertias
        self.data.body_inertia.torch[env_ids.long()] = inertias

    def set_coms_index(self, coms: torch.Tensor, env_ids: torch.Tensor) -> None:
        self.com[env_ids[:, None], self.body_ids] = coms[..., :3]
        self.data.body_com_pose_b.torch[env_ids.long()] = coms
        self.sim.recompute_constants(RecomputeLevel.set_const)

    def get_material_properties(self):
        value = torch.tensor([0.5, 0.5, 0.0], device=self.device, dtype=torch.float32)
        return wp.from_torch(value.expand(self.num_envs, 1, -1).contiguous())

    def set_material_properties(self, material_properties, indices) -> None:
        values = wp.to_torch(material_properties)[:, 0]
        ids = wp.to_torch(indices).long()[:, None]
        wp.to_torch(self.model.geom_friction)[ids, self.geom_ids, 0] = values[:, 1:2]
        log_e = -values[:, 2].clamp_min(1e-12).log()
        ratio = (log_e / (np.pi**2 + log_e.square()).sqrt()).clamp_min(1e-4)
        ratio = torch.where(values[:, 2] == 0.0, 1.0, ratio)
        ref = wp.to_torch(self.model.geom_solref)
        ref[ids, self.geom_ids, 0] = self.critical_contact_time / ratio[:, None]
        ref[ids, self.geom_ids, 1] = ratio[:, None]
