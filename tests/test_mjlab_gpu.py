"""GPU integration tests for mjlab + mujoco_warp simulation and VelocityPPO."""

from __future__ import annotations

from pathlib import Path

import pytest

pytestmark = pytest.mark.gpu


def _require_gpu_stack():
    torch = pytest.importorskip("torch")
    pytest.importorskip("mjlab")
    pytest.importorskip("mujoco_warp")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device is required for mjlab GPU tests")
    return torch


def test_plane_env_closure_and_partial_reset() -> None:
    torch = _require_gpu_stack()
    from propelleg_rl.env.base_env import BaseEnv
    from propelleg_rl.tasks import get_task_cfg

    task = get_task_cfg("plane")
    task.physics.num_envs = 8
    task.randomization.enabled = False
    env = BaseEnv(task, device="cuda:0", evaluation=True)
    try:
        obs, _ = env.reset(seed=0)
        assert obs["policy"].shape == (8, 32)
        assert obs["history"].shape == (8, 160)

        for _ in range(50):
            actions = torch.zeros(8, 8, device="cuda:0")
            actions[:, 7] = 1.0  # must remain clamped to 0 when rotors_enabled=False
            obs, rew, terminated, truncated, _ = env.step(actions)
            assert torch.isfinite(obs["policy"]).all()
            assert torch.isfinite(obs["critic"]).all()
            assert torch.isfinite(rew).all()
            assert terminated.shape == (8,)
            assert truncated.shape == (8,)
            assert env.step_closure_error.max().item() < 1e-4

        # Verify partial reset of env 0 does not overwrite env 1 buffers
        env1_actions_before = env.actions[1].clone()
        env._reset_idx(torch.tensor([0], device="cuda:0", dtype=torch.long))
        assert torch.allclose(env.actions[0], torch.zeros_like(env.actions[0]))
        assert torch.allclose(env.actions[1], env1_actions_before)
    finally:
        env.close()


def test_train_smoke_resume_and_export(tmp_path: Path) -> None:
    torch = _require_gpu_stack()
    pytest.importorskip("rsl_rl")
    from propelleg_rl.algo.runner import train
    from propelleg_rl.deploy.export import export_checkpoint
    from propelleg_rl.env.base_env import BaseEnv
    from propelleg_rl.tasks import get_task_cfg

    task = get_task_cfg("plane")
    task.physics.num_envs = 16
    task.training.horizon = 8
    task.training.mini_batches = 2
    task.training.max_iterations = 2
    task.training.save_interval = 2

    run_dir = tmp_path / "run_smoke"
    env = BaseEnv(task, device="cuda:0")
    try:
        train(env, task, out_dir=run_dir)
    finally:
        env.close()

    ckpt = run_dir / "model_1.pt"
    assert ckpt.is_file()
    assert (run_dir / "config.json").is_file()
    assert (run_dir / "progress.json").is_file()
    assert (run_dir / "latest.json").is_file()

    # Resume for +1 iteration into a fresh run directory
    resume_dir = tmp_path / "run_resume"
    task.training.max_iterations = 3
    env2 = BaseEnv(task, device="cuda:0")
    try:
        train(env2, task, out_dir=resume_dir, resume_checkpoint=ckpt)
    finally:
        env2.close()
    assert (resume_dir / "model_2.pt").is_file()

    # Export ONNX if onnxruntime is installed
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        pytest.skip("onnxruntime not installed")
    out_dir = export_checkpoint(resume_dir / "model_2.pt", tmp_path / "exported")
    assert (out_dir / "policy_fixed.onnx").is_file()
    assert (out_dir / "policy_manifest.json").is_file()
    assert (out_dir / "policy_config.hpp").is_file()
    assert (out_dir / "boot_check.hpp").is_file()
