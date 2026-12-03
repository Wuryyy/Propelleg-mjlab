"""Self-contained ONNX, manifest, and H723 C++ header exporter."""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
from tensordict import TensorDict

from ..algo.models import ExportPolicy, VelocityActor
from ..assets import (
    CONTRACT,
    active_joint_limits,
    asset_hashes,
    load_calibration,
    load_motor_zero,
    load_motors,
    nominal_active_pose,
)
from ..core.observations import OBS_LAYOUT
from ..tasks import task_from_dict


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _c_float(value: float) -> str:
    if not math.isfinite(value):
        raise ValueError(f"Non-finite policy parameter: {value}")
    return f"{float(value):.9e}f"


def _write_policy_config_hpp(
    path: Path,
    task_dict: dict[str, Any],
    motors: dict[str, Any],
    default_q: list[float],
    lower_q: list[float],
    upper_q: list[float],
) -> None:
    obs = task_dict["obs"]
    act = task_dict["actuator"]
    phy = task_dict["physics"]
    cmd = task_dict["commands"]
    policy_us = round(float(phy["motor_dt"]) * int(phy["decimation"]) * 1e6)
    lines = [
        "#pragma once",
        '#include "propelleg/core.hpp"',
        "namespace propelleg {",
        f"inline constexpr unsigned kExportedObsSize = {int(obs['obs_dim'])};",
        f"inline constexpr unsigned kExportedHistoryFrames = {int(obs['history_frames'])};",
        f"inline constexpr unsigned kExportedActionSize = {int(obs['action_dim'])};",
        "inline PolicyConfig exported_policy_config() {",
        "  PolicyConfig c;",
        "  c.task = Task::Plane;",
        "  c.default_q = {" + ", ".join(_c_float(x) for x in default_q) + "};",
        "  c.lower_q = {" + ", ".join(_c_float(x) for x in lower_q) + "};",
        "  c.upper_q = {" + ", ".join(_c_float(x) for x in upper_q) + "};",
        f"  c.policy_us = {policy_us};",
        f"  c.rotors_enabled = {'true' if act['rotors_enabled'] else 'false'};",
        "  c.front_electric = false;",
        "  c.clip_joint_targets = true;",
        f"  c.command_height = {_c_float(cmd['default_height'])};",
        f"  c.hip_output_nm = {_c_float(motors['joint']['peak_nm'])};",
        f"  c.wheel_output_nm = {_c_float(motors['wheel_torque_nm'])};",
        f"  c.wheel_full_torque_speed = {_c_float(motors['wheel_full_torque_rad_s'])};",
        f"  c.wheel_speed_limit = {_c_float(motors['wheel_speed_rad_s'])};",
        f"  c.hip_peak_budget_us = {round(float(motors['joint']['peak_seconds']) * 1e6)}u;",
        f"  c.omega_max = {_c_float(motors['rotor']['omega_max'])};",
        f"  c.hip_kp = {_c_float(act['hip_kp'])};",
        f"  c.hip_kd = {_c_float(act['hip_kd'])};",
        f"  c.wheel_kd = {_c_float(act['wheel_kd'])};",
        f"  c.position_scale = {_c_float(act['position_scale'])};",
        f"  c.velocity_scale = {_c_float(act['velocity_scale'])};",
        f"  c.clip_actions = {_c_float(act['clip_actions'])};",
        f"  c.clip_observations = {_c_float(obs['clip_observations'])};",
        "  return c;",
        "}",
        "}  // namespace propelleg",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_boot_check_hpp(path: Path, obs: np.ndarray, expected: np.ndarray) -> None:
    lines = [
        "#pragma once",
        '#include "propelleg/core.hpp"',
        "namespace boot_check {",
        "constexpr propelleg::Obs obs = {" + ", ".join(_c_float(x) for x in obs) + "};",
        "constexpr propelleg::Action expected = {" + ", ".join(_c_float(x) for x in expected) + "};",
        "}  // namespace boot_check",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def export_onnx_from_actor(
    actor: VelocityActor,
    out_onnx: Path,
    *,
    obs_dim: int,
    history_dim: int,
) -> float:
    """Export static batch=1 `policy_fixed.onnx` with baked normalizers and verify ORT parity."""
    module = ExportPolicy(actor).cpu().eval()
    dummy_obs = torch.zeros(1, obs_dim, dtype=torch.float32)
    dummy_hist = torch.zeros(1, history_dim, dtype=torch.float32)

    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        module,
        (dummy_obs, dummy_hist),
        str(out_onnx),
        input_names=["observation", "history"],
        output_names=["actions"],
        opset_version=17,
        dynamo=False,
    )
    model = onnx.load(str(out_onnx))
    onnx.checker.check_model(model)

    session = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    test_obs = rng.standard_normal((1, obs_dim), dtype=np.float32)
    test_hist = rng.standard_normal((1, history_dim), dtype=np.float32)
    with torch.no_grad():
        pt_out = module(torch.from_numpy(test_obs), torch.from_numpy(test_hist)).numpy()
    ort_out = session.run(["actions"], {"observation": test_obs, "history": test_hist})[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    if max_diff > 1e-5:
        raise ValueError(f"ONNX parity check failed: max_diff={max_diff:.3e} > 1e-5")
    return max_diff


def export_checkpoint(checkpoint_path: Path, out_dir: Path) -> Path:
    """Export a `.pt` training checkpoint into a self-contained deployment directory."""
    ckpt = checkpoint_path.resolve()
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    task = task_from_dict(state["task"])
    obs_dim = task.obs.obs_dim
    history_frames = task.obs.history_frames
    history_dim = obs_dim * history_frames
    action_dim = task.obs.action_dim

    dummy = TensorDict(
        {
            "policy": torch.zeros(1, obs_dim, dtype=torch.float32),
            "history": torch.zeros(1, history_dim, dtype=torch.float32),
        },
        batch_size=[1],
    )
    actor = VelocityActor(
        dummy,
        actor_hidden=task.training.actor_hidden,
        encoder_hidden=task.training.encoder_hidden,
        vel_dim=task.training.vel_dim,
        latent_dim=task.training.latent_dim,
        initial_std=task.training.initial_std,
        obs_normalization=task.training.obs_normalization,
        rotors_enabled=task.actuator.rotors_enabled,
        action_dim=action_dim,
    )
    actor.load_state_dict(state["actor"], strict=True)
    actor.eval()

    out = out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    onnx_path = out / "policy_fixed.onnx"
    max_diff = export_onnx_from_actor(actor, onnx_path, obs_dim=obs_dim, history_dim=history_dim)

    # Golden vector for H723 Cube.AI boot check (upright standing at default height).
    golden_obs = np.zeros((1, obs_dim), dtype=np.float32)
    golden_obs[0, 5] = -1.0
    golden_obs[0, 8] = np.float32(task.commands.default_height) * np.float32(5.0)
    golden_hist = np.tile(golden_obs, (1, history_frames))
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    golden_action = session.run(["actions"], {"observation": golden_obs, "history": golden_hist})[0][0]

    motors = load_motors()
    calibration = load_calibration()
    motor_zero = load_motor_zero()
    default_q = nominal_active_pose()
    lower_q, upper_q = active_joint_limits()

    hpp_path = out / "policy_config.hpp"
    boot_path = out / "boot_check.hpp"
    _write_policy_config_hpp(hpp_path, asdict(task), motors, default_q, lower_q, upper_q)
    _write_boot_check_hpp(boot_path, golden_obs[0], golden_action)

    manifest = {
        "contract": CONTRACT,
        "iteration": int(state["iteration"]),
        "checkpoint": str(ckpt),
        "checkpoint_sha256": _sha256(ckpt),
        "fixed_onnx_sha256": _sha256(onnx_path),
        "policy_config_sha256": _sha256(hpp_path),
        "boot_check_sha256": _sha256(boot_path),
        "onnx_max_parity_error": max_diff,
        "observation_dimension": obs_dim,
        "history_frames": history_frames,
        "history_dimension": history_dim,
        "action_dimension": action_dim,
        "obs_layout": {k: [v.start, v.stop] for k, v in OBS_LAYOUT.items()},
        "default_q_active": default_q,
        "lower_q_active": lower_q,
        "upper_q_active": upper_q,
        "task": asdict(task),
        "motors": motors,
        "calibration": calibration,
        "deployment_motor_zero_v40": motor_zero,
        "assets_sha256": asset_hashes(),
    }
    (out / "policy_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return out
