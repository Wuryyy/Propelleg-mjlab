"""CPU contract and offline verification tests for PropelLeg mjlab RL."""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from propelleg_rl.assets import (
    ACTION_DIM,
    ASSET_DIR,
    CONTRACT,
    HISTORY_DIM,
    HISTORY_FRAMES,
    OBS_DIM,
    REQUIRED_ASSET_FILES,
    SIGN,
    UPRIGHT_BASE_QUAT_WXYZ,
    asset_hashes,
    load_geometry,
    load_motor_zero,
    load_motors,
    nominal_active_pose,
)
from propelleg_rl.tasks import get_task_cfg


def test_constants_and_v4_assets_present() -> None:
    assert CONTRACT == "propelleg_mjlab_32x5_v1"
    assert OBS_DIM == 32
    assert HISTORY_FRAMES == 5
    assert HISTORY_DIM == 160
    assert ACTION_DIM == 8
    assert SIGN == (1.0, -1.0, -1.0)
    assert UPRIGHT_BASE_QUAT_WXYZ == (0.0, 1.0, 0.0, 0.0)

    for rel in REQUIRED_ASSET_FILES:
        path = ASSET_DIR / rel
        assert path.is_file(), f"Missing required asset file: {path}"

    hashes = asset_hashes()
    for rel in REQUIRED_ASSET_FILES:
        assert rel in hashes

    meshes = sorted((ASSET_DIR / "meshes").glob("*.STL")) + sorted((ASSET_DIR / "meshes").glob("*.stl"))
    # Avoid case-insensitive Windows double counting
    unique_meshes = {p.name.lower(): p for p in meshes}
    assert len(unique_meshes) == 515
    assert len(hashes) == len(REQUIRED_ASSET_FILES) + len(unique_meshes)
    for mesh_path in unique_meshes.values():
        assert mesh_path.stat().st_size > 200, f"Unexpectedly small/LFS pointer STL: {mesh_path}"

    root = ET.parse(ASSET_DIR / "model.xml").getroot()
    keyframes = [k.attrib.get("name") for k in root.findall(".//keyframe/key")]
    assert "v40_cad_default" in keyframes

    geom = load_geometry()
    motors = load_motors()
    motor_zero = load_motor_zero()
    assert pytest.approx(geom["mass_kg"], rel=1e-4) == 2.214944
    assert motors["wheel_torque_nm"] == pytest.approx(1.0)
    assert motor_zero["joint_order"] == [
        "left_hip_a_joint",
        "left_hip_b_joint",
        "right_hip_a_joint",
        "right_hip_b_joint",
    ]
    assert len(nominal_active_pose()) == 6


def test_plane_task_defaults_match_spec() -> None:
    cfg = get_task_cfg("plane")
    assert cfg.physics.integrator_dt == pytest.approx(0.0005)
    assert cfg.physics.motor_dt == pytest.approx(0.005)
    assert cfg.physics.decimation == 2
    assert cfg.physics.policy_dt == pytest.approx(0.010)
    assert cfg.physics.initial_pitch_range_deg == pytest.approx(0.0)

    assert cfg.actuator.hip_kp == pytest.approx(8.0)
    assert cfg.actuator.hip_kd == pytest.approx(0.1)
    assert cfg.actuator.wheel_kd == pytest.approx(0.15)
    assert cfg.actuator.position_scale == pytest.approx(0.5)
    assert cfg.actuator.velocity_scale == pytest.approx(10.0)
    assert cfg.actuator.enable_sysid_model is False
    assert cfg.actuator.velocity_lpf_alpha == pytest.approx(1.0)
    assert cfg.actuator.rotors_enabled is False

    assert cfg.commands.vx_range == (-1.5, 1.5)
    assert cfg.commands.yaw_range == (-2.0, 2.0)
    assert cfg.commands.height_range == (0.09, 0.15)
    assert cfg.commands.default_height == pytest.approx(0.12)
    assert cfg.commands.standing_command_probability == pytest.approx(0.0)

    assert cfg.randomization.restitution_range == (0.0, 0.5)
    assert cfg.training.actor_hidden == (128, 64, 32)
    assert cfg.training.encoder_hidden == (128, 64)
    assert cfg.training.critic_hidden == (512, 256, 128)
    assert cfg.training.obs_normalization is True


def test_observation_layout_and_history_fifo() -> None:
    torch = pytest.importorskip("torch")
    from propelleg_rl.core.observations import OBS_LAYOUT, build_obs_frame, make_noise_vector, push_history

    n = 4
    frame = build_obs_frame(
        angular_vel=torch.ones(n, 3) * 1.0,
        gravity=torch.ones(n, 3) * 2.0,
        commands=torch.ones(n, 3) * 3.0,
        jump_commands=torch.ones(n, 3) * 4.0,
        hip_pos_rel=torch.ones(n, 4) * 5.0,
        joint_vel=torch.ones(n, 6) * 6.0,
        prev_action=torch.ones(n, 8) * 7.0,
        rotor_omega_norm=torch.ones(n, 2) * 8.0,
    )
    assert frame.shape == (n, OBS_DIM)
    assert torch.allclose(frame[:, OBS_LAYOUT["base_ang_vel"]], torch.full((n, 3), 1.0 * 0.25))
    assert torch.allclose(frame[:, OBS_LAYOUT["projected_gravity"]], torch.full((n, 3), 2.0))
    assert torch.allclose(
        frame[:, OBS_LAYOUT["commands"]],
        torch.tensor([3.0 * 2.0, 3.0 * 0.25, 3.0 * 5.0]).expand(n, -1),
    )
    assert torch.allclose(frame[:, OBS_LAYOUT["jump_commands"]], torch.full((n, 3), 4.0))
    assert torch.allclose(frame[:, OBS_LAYOUT["hip_pos_rel"]], torch.full((n, 4), 5.0))
    assert torch.allclose(frame[:, OBS_LAYOUT["joint_vel"]], torch.full((n, 6), 6.0 * 0.05))
    assert torch.allclose(frame[:, OBS_LAYOUT["prev_action"]], torch.full((n, 8), 7.0))
    assert torch.allclose(frame[:, OBS_LAYOUT["rotor_omega_norm"]], torch.full((n, 2), 8.0))

    noise = make_noise_vector(torch.device("cpu"))
    assert noise.shape == (OBS_DIM,)
    assert torch.all(noise[OBS_LAYOUT["commands"]] == 0.0)
    assert torch.all(noise[OBS_LAYOUT["jump_commands"]] == 0.0)
    assert torch.all(noise[OBS_LAYOUT["prev_action"]] == 0.0)
    assert torch.all(noise[OBS_LAYOUT["rotor_omega_norm"]] == 0.0)

    hist = torch.zeros(n, HISTORY_FRAMES, OBS_DIM)
    for step_idx in range(1, HISTORY_FRAMES + 2):
        hist = push_history(hist, torch.full((n, OBS_DIM), float(step_idx)))
    # Oldest frame at index 0 is step 2; newest at index -1 is step 6
    assert torch.allclose(hist[:, 0, 0], torch.full((n,), 2.0))
    assert torch.allclose(hist[:, -1, 0], torch.full((n,), 6.0))


def test_safe_normalizer_handles_zero_variance_channels() -> None:
    torch = pytest.importorskip("torch")
    from propelleg_rl.algo.normalizer import SafeRunningNormalizer

    norm = SafeRunningNormalizer(OBS_DIM, var_threshold=1e-8)
    x = torch.randn(32, OBS_DIM)
    # Zero out reserved jump_commands [9:12] and rotor_omega_norm [30:32]
    x[:, 9:12] = 0.0
    x[:, 30:32] = 0.0
    norm.update(x)

    mean, std = norm.effective_stats()
    assert torch.isfinite(mean).all()
    assert torch.isfinite(std).all()
    assert torch.all(mean[9:12] == 0.0)
    assert torch.all(std[9:12] == 1.0)
    assert torch.all(mean[30:32] == 0.0)
    assert torch.all(std[30:32] == 1.0)
    y = norm(x)
    assert torch.isfinite(y).all()


def test_actuator_hooks_and_wheel_envelope() -> None:
    torch = pytest.importorskip("torch")
    from propelleg_rl.core.actuators import PropellegActuators

    act = PropellegActuators(
        num_envs=2,
        dt=0.005,
        device=torch.device("cpu"),
        hip_kp=8.0,
        hip_kd=0.1,
        wheel_kd=0.15,
        position_scale=0.5,
        velocity_scale=10.0,
        enable_sysid_model=False,
        velocity_lpf_alpha=0.5,
        rotors_enabled=False,
    )
    qd_filtered_1 = act.filter_velocity(torch.ones(2, 6) * 4.0)
    assert torch.allclose(qd_filtered_1, torch.ones(2, 6) * 4.0)
    qd_filtered_2 = act.filter_velocity(torch.zeros(2, 6))
    assert torch.allclose(qd_filtered_2, torch.ones(2, 6) * 2.0)

    act.reset()
    actions = torch.zeros(2, 8)
    actions[:, 0] = 1.0  # +0.5 rad hip offset
    actions[:, 2] = 1.0  # +10.0 rad/s wheel target
    actions[:, 6:] = 0.8  # rotor command, should be ignored when rotors_enabled=False
    default_q = torch.zeros(2, 6)
    requested = act.compute_pd_targets(actions, torch.zeros(2, 6), torch.zeros(2, 6), default_q)
    assert requested[0, 0] == pytest.approx(8.0 * 0.5)
    assert requested[0, 2] == pytest.approx(0.15 * 10.0)

    # Check M2006 torque attenuation near top speed
    true_qd = torch.zeros(2, 6)
    true_qd[1, 2] = 50.0  # near max speed (52.36 rad/s)
    effort, force, reaction = act.step(torch.ones(2, 6) * 1.0, actions[:, 6:], true_qd)
    assert torch.all(force == 0.0)
    assert torch.all(reaction == 0.0)
    assert effort[0, 2] == pytest.approx(1.0)
    assert 0.0 < effort[1, 2] < 0.5


def test_direct_weighted_rewards() -> None:
    torch = pytest.importorskip("torch")
    from propelleg_rl.env.rewards import compute_reward_rates

    cfg = get_task_cfg("plane").rewards
    n = 3
    commands = torch.tensor([[1.0, 0.0, 0.12], [1.0, 0.0, 0.12], [1.0, 0.0, 0.12]])
    velocity_b = torch.tensor([[1.0, 0.0, 0.0], [0.9, 0.0, 5.0], [-2.0, 0.0, 0.0]])
    angular_b = torch.tensor([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    height = torch.full((n,), 0.12)
    # upright (0 rad), 90 deg tilt (pi/2 rad), inverted (pi rad)
    gravity_b = torch.tensor([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    leg_angle = torch.zeros(n, 2)
    hip_q = torch.zeros(n, 4)
    hip_qd = torch.zeros(n, 4)
    joint_qdd = torch.zeros(n, 6)
    effort = torch.zeros(n, 6)
    actions = torch.zeros(n, 8)
    forces = torch.zeros(n, 2, 3)
    limits = torch.tensor([[-0.4, 2.2], [-2.2, 2.2], [-0.4, 2.2], [-2.2, 2.2]])

    _, rates = compute_reward_rates(
        cfg,
        commands=commands,
        velocity_b=velocity_b,
        angular_b=angular_b,
        height=height,
        gravity_b=gravity_b,
        leg_angle=leg_angle,
        hip_q=hip_q,
        hip_qd=hip_qd,
        joint_qdd=joint_qdd,
        applied_effort=effort,
        actions=actions,
        last_actions=actions,
        older_actions=actions,
        penalized_contact_forces=forces,
        hip_limits=limits,
    )
    # Exact tracking gets full linear weight without +/-1 clipping
    assert rates["tracking_lin_vel"][0] == pytest.approx(cfg.scales["tracking_lin_vel"])
    assert rates["tracking_lin_vel_sharp"][0] == pytest.approx(cfg.scales["tracking_lin_vel_sharp"])
    assert rates["tracking_lin_vel_enhance"][0] == pytest.approx(0.0)
    # Small 0.1 m/s error drops sharp kernel much more than wide kernel
    assert rates["tracking_lin_vel_sharp"][1] / cfg.scales["tracking_lin_vel_sharp"] < (
        rates["tracking_lin_vel"][1] / cfg.scales["tracking_lin_vel"]
    )
    assert rates["tracking_lin_vel_enhance"][2] < 0.0
    # Radian tilt penalty is continuous and strictly monotonic from 0 -> pi/2 -> pi
    assert rates["orientation"][0] == pytest.approx(0.0)
    assert rates["orientation"][1] == pytest.approx(cfg.scales["orientation"] * (math.pi / 2.0), rel=1e-5)
    assert rates["orientation"][2] == pytest.approx(cfg.scales["orientation"] * math.pi, rel=1e-5)
    # Local raw caps bound extreme vertical and roll/pitch velocity spikes
    assert rates["lin_vel_z"][1] == pytest.approx(cfg.lin_vel_z_clip * cfg.scales["lin_vel_z"])
    assert rates["ang_vel_xy"][1] == pytest.approx(cfg.ang_vel_xy_clip * cfg.scales["ang_vel_xy"])


def test_onnx_export_parity(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("tensordict")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from dataclasses import asdict
    from tensordict import TensorDict
    from propelleg_rl.algo.models import VelocityActor
    from propelleg_rl.deploy.export import export_checkpoint, export_onnx_from_actor

    obs_td = TensorDict(
        {
            "policy": torch.randn(8, OBS_DIM),
            "history": torch.randn(8, HISTORY_DIM),
            "critic": torch.randn(8, 69),
        },
        batch_size=[8],
    )
    actor = VelocityActor(obs_td, obs_normalization=True, rotors_enabled=False, action_dim=ACTION_DIM)
    actor.update_normalizers(obs_td)
    actor.eval()

    out_onnx = tmp_path / "policy.onnx"
    max_diff = export_onnx_from_actor(actor, out_onnx, obs_dim=OBS_DIM, history_dim=HISTORY_DIM)
    assert out_onnx.is_file()
    assert max_diff < 1e-5

    ckpt = tmp_path / "model_0.pt"
    torch.save({"iteration": 0, "task": asdict(get_task_cfg("plane")), "actor": actor.state_dict()}, ckpt)
    bundle = export_checkpoint(ckpt, tmp_path / "bundle")
    assert (bundle / "policy_fixed.onnx").is_file()
    assert (bundle / "policy_manifest.json").is_file()
    assert (bundle / "policy_config.hpp").is_file()
    assert (bundle / "boot_check.hpp").is_file()
    data = json.loads((bundle / "policy_manifest.json").read_text(encoding="utf-8"))
    assert data["contract"] == CONTRACT
    assert data["onnx_max_parity_error"] < 1e-5
