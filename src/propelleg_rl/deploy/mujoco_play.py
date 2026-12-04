"""Standalone CPU MuJoCo + ONNXRuntime closed-loop evaluator (no GPU/mjlab needed)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import time

import mujoco
import numpy as np
import onnxruntime as ort
import torch

from ..assets import ACTIVE_IDS, ASSET_DIR, HIPS, JOINTS, SIGN, UPRIGHT_BASE_QUAT_WXYZ, load_geometry, load_loops, load_motors, nominal_full_pose
from ..core.actuators import PropellegActuators
from ..core.kinematics import encoder_velocity, five_bar_closure_error
from ..core.observations import build_obs_frame, push_history
from ..core.physics import configure_v4_model
from .viewer import RolloutViewer


def run_mujoco_onnx(
    bundle_dir: Path,
    *,
    seconds: float = 5.0,
    vx: float = 0.0,
    yaw: float = 0.0,
    height: float = 0.12,
    viewer_mode: str = "none",
    viser_port: int = 8080,
) -> dict[str, float | int]:
    """Run exported `policy_fixed.onnx` inside CPU MuJoCo and return rollout metrics."""
    bundle = bundle_dir.resolve()
    manifest = json.loads((bundle / "policy_manifest.json").read_text(encoding="utf-8"))
    task = manifest["task"]
    phy = task["physics"]
    act_cfg = task["actuator"]
    obs_cfg = task["obs"]

    host = mujoco.MjModel.from_xml_path(str(ASSET_DIR / "model.xml"))
    configure_v4_model(
        host,
        self_collisions=bool(phy["self_collisions"]),
        hip_armature=float(phy.get("hip_armature", 5e-4)),
        wheel_armature=float(phy.get("wheel_armature", 1e-3)),
    )
    host.opt.timestep = float(phy["integrator_dt"])
    data = mujoco.MjData(host)

    geometry = load_geometry()
    motors = load_motors()
    substeps = round(float(phy["motor_dt"]) / float(phy["integrator_dt"]))
    decimation = int(phy["decimation"])
    policy_dt = float(phy["motor_dt"]) * decimation
    total_steps = max(1, round(seconds / policy_dt))

    q_ids = np.array([host.joint(name).qposadr[0] for name in JOINTS], dtype=np.int64)
    v_ids = np.array([host.joint(name).dofadr[0] for name in JOINTS], dtype=np.int64)
    active_ids = list(ACTIVE_IDS)
    motor_ids = np.array([host.actuator(name.replace("_joint", "_motor")).id for name in [JOINTS[i] for i in active_ids]], dtype=np.int64)

    body_names = [host.body(i).name for i in range(host.nbody)]
    loops = [
        (
            body_names.index(loop["body_a"]),
            body_names.index(loop["body_b"]),
            torch.tensor(pt["anchor_body_a_m"], dtype=torch.float32),
            torch.tensor(pt["anchor_body_b_m"], dtype=torch.float32),
        )
        for loop in load_loops()["closures"]
        for pt in loop["point_constraints"]
    ]

    actuators = PropellegActuators(
        1,
        float(phy["motor_dt"]),
        "cpu",
        hip_kp=float(act_cfg["hip_kp"]),
        hip_kd=float(act_cfg["hip_kd"]),
        wheel_kd=float(act_cfg["wheel_kd"]),
        position_scale=float(act_cfg["position_scale"]),
        velocity_scale=float(act_cfg["velocity_scale"]),
        enable_sysid_model=bool(act_cfg["enable_sysid_model"]),
        velocity_lpf_alpha=float(act_cfg["velocity_lpf_alpha"]),
        rotors_enabled=bool(act_cfg["rotors_enabled"]),
        motors_cfg=motors,
    )
    nominal_full = np.array(nominal_full_pose(), dtype=np.float64)
    default_q = torch.tensor(nominal_full[active_ids], dtype=torch.float32).unsqueeze(0)

    def reset_sim() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mujoco.mj_resetData(host, data)
        data.qpos[:3] = [0.0, 0.0, float(phy["initial_root_z"])]
        data.qpos[3:7] = UPRIGHT_BASE_QUAT_WXYZ
        data.qpos[q_ids] = nominal_full
        data.qvel[:] = 0.0
        mujoco.mj_forward(host, data)
        actuators.reset()
        prev_q = torch.tensor(data.qpos[q_ids[active_ids]], dtype=torch.float32).unsqueeze(0)
        prev_act = torch.zeros((1, int(obs_cfg["action_dim"])), dtype=torch.float32)
        hist = torch.zeros((1, int(obs_cfg["history_frames"]), int(obs_cfg["obs_dim"])), dtype=torch.float32)
        qd = torch.zeros((1, 6), dtype=torch.float32)
        return prev_q, prev_act, hist, qd

    prev_q, prev_action, history, qd = reset_sim()
    session = ort.InferenceSession(str(bundle / "policy_fixed.onnx"), providers=["CPUExecutionProvider"])
    sign_np = np.array(SIGN, dtype=np.float32)
    root_id = host.body("base_link").id

    viewer = RolloutViewer(
        host,
        mode=viewer_mode,
        port=viser_port,
        default_vx=vx,
        default_yaw=yaw,
        default_height=height,
    )
    max_closure = 0.0
    terminations = 0
    steps = 0
    first_frame = True

    try:
        for _ in range(total_steps):
            t0 = time.monotonic()
            if not viewer.is_running():
                break
            if viewer.consume_reset():
                prev_q, prev_action, history, qd = reset_sim()
                first_frame = True

            cur_vx, cur_yaw, cur_h = viewer.command_values() if viewer_mode == "viser" else (vx, yaw, height)
            xmat = data.xmat[root_id].reshape(3, 3)
            proj_grav = torch.tensor((-xmat[2, :] * sign_np), dtype=torch.float32).unsqueeze(0)
            ang_vel = torch.tensor((data.qvel[3:6] * sign_np), dtype=torch.float32).unsqueeze(0)
            q_active = torch.tensor(data.qpos[q_ids[active_ids]], dtype=torch.float32).unsqueeze(0)
            cmd = torch.tensor([[cur_vx, cur_yaw, cur_h]], dtype=torch.float32)
            jump_cmd = torch.zeros((1, 3), dtype=torch.float32)
            rotor_norm = actuators.omega / float(motors["rotor"]["omega_max"])

            obs = build_obs_frame(
                angular_vel=ang_vel,
                gravity=proj_grav,
                commands=cmd,
                jump_commands=jump_cmd,
                hip_pos_rel=q_active[:, HIPS] - default_q[:, HIPS],
                joint_vel=qd,
                prev_action=prev_action,
                rotor_omega_norm=rotor_norm,
                clip_observations=float(obs_cfg["clip_observations"]),
            )
            if first_frame:
                history[:] = obs.unsqueeze(1).expand(-1, int(obs_cfg["history_frames"]), -1)
                first_frame = False
            else:
                push_history(history, obs)

            raw_action = session.run(
                ["actions"],
                {"observation": obs.numpy(), "history": history.reshape(1, -1).numpy()},
            )[0]
            action = torch.from_numpy(raw_action).clamp(-float(act_cfg["clip_actions"]), float(act_cfg["clip_actions"]))
            if not act_cfg["rotors_enabled"]:
                action[:, 6:] = 0.0
            prev_action.copy_(action)

            for _ in range(decimation):
                q_t = torch.tensor(data.qpos[q_ids[active_ids]], dtype=torch.float32).unsqueeze(0)
                qd = encoder_velocity(q_t, prev_q, float(phy["motor_dt"]))
                prev_q.copy_(q_t)
                true_qd = torch.tensor(data.qvel[v_ids[active_ids]], dtype=torch.float32).unsqueeze(0)
                req = actuators.compute_pd_targets(action, q_t, qd, default_q)
                effort, _, _ = actuators.step(req, action[:, 6:], true_qd)
                data.ctrl[motor_ids] = effort.squeeze(0).numpy()
                for _ in range(substeps):
                    mujoco.mj_step(host, data)

            body_poses = torch.tensor(
                np.concatenate([data.xpos, data.xquat], axis=-1), dtype=torch.float32
            ).unsqueeze(0)
            closure = float(five_bar_closure_error(body_poses, loops)[0])
            max_closure = max(max_closure, closure)
            upright = float(-proj_grav[0, 2])
            if upright < 0.5 or closure > float(task["terminations"]["closure_termination_m"]):
                terminations += 1
            steps += 1
            viewer.sync(data.qpos, data.qvel)
            if viewer_mode != "none":
                time.sleep(max(0.0, policy_dt - (time.monotonic() - t0)))
    finally:
        viewer.close()

    return {
        "steps": steps,
        "terminations": terminations,
        "max_closure_m": max_closure,
        "final_height_m": float(data.qpos[2]),
        "final_vx_m_s": float(data.qvel[0]),
    }
