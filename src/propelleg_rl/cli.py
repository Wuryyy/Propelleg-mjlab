"""Unified CLI for PropelLeg mjlab training, playback, export, and checks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import time

from .tasks import get_task_cfg, list_tasks, task_from_dict


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="propelleg-rl", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Train a policy in mjlab + MuJoCo Warp")
    p_train.add_argument("--task", choices=list_tasks(), default="plane")
    p_train.add_argument("--num-envs", type=int, default=None)
    p_train.add_argument("--iterations", type=int, default=None)
    p_train.add_argument("--max-iterations", type=int, default=None)
    p_train.add_argument("--save-interval", type=int, default=None)
    p_train.add_argument("--horizon", type=int, default=None)
    p_train.add_argument("--seed", type=int, default=None)
    p_train.add_argument("--device", default="cuda:0")
    p_train.add_argument("--resume", type=Path, default=None)
    p_train.add_argument("--out", type=Path, default=None)

    p_play = sub.add_parser("play", help="Play a trained .pt checkpoint in mjlab")
    p_play.add_argument("--checkpoint", type=Path, required=True)
    p_play.add_argument("--num-envs", type=int, default=4)
    p_play.add_argument("--steps", type=int, default=500)
    p_play.add_argument("--device", default="cuda:0")
    p_play.add_argument("--viewer", choices=("viser", "mujoco", "none"), default="viser")
    p_play.add_argument("--port", type=int, default=8080)
    p_play.add_argument("--vx", type=float, default=0.0)
    p_play.add_argument("--yaw", type=float, default=0.0)
    p_play.add_argument("--height", type=float, default=0.12)

    p_export = sub.add_parser("export", help="Export .pt checkpoint to ONNX + manifest + C++ headers")
    p_export.add_argument("--checkpoint", type=Path, required=True)
    p_export.add_argument("--out", type=Path, required=True)

    p_eval = sub.add_parser("eval-mujoco", help="Play exported ONNX bundle in standalone CPU MuJoCo")
    p_eval.add_argument("--bundle", type=Path, required=True)
    p_eval.add_argument("--seconds", type=float, default=5.0)
    p_eval.add_argument("--viewer", choices=("viser", "mujoco", "none"), default="none")
    p_eval.add_argument("--port", type=int, default=8080)
    p_eval.add_argument("--vx", type=float, default=0.0)
    p_eval.add_argument("--yaw", type=float, default=0.0)
    p_eval.add_argument("--height", type=float, default=0.12)

    p_check = sub.add_parser("check", help="Run quick GPU physics & rollout sanity check")
    p_check.add_argument("--task", choices=list_tasks(), default="plane")
    p_check.add_argument("--num-envs", type=int, default=16)
    p_check.add_argument("--steps", type=int, default=100)
    p_check.add_argument("--device", default="cuda:0")
    return parser


def _cmd_train(args: argparse.Namespace) -> int:
    import numpy as np
    import torch
    from .algo.runner import train
    from .env.base_env import BaseEnv

    if args.iterations is not None and args.max_iterations is not None:
        raise ValueError("--iterations and --max-iterations are mutually exclusive")

    if args.resume is not None:
        state = torch.load(args.resume, map_location="cpu", weights_only=False)
        task = task_from_dict(state["task"])
        start_iter = int(state["iteration"]) + 1
    else:
        task = get_task_cfg(args.task)
        start_iter = 0

    if args.num_envs is not None:
        task.physics.num_envs = args.num_envs
    if args.save_interval is not None:
        task.training.save_interval = args.save_interval
    if args.horizon is not None:
        task.training.horizon = args.horizon
    if args.seed is not None:
        task.training.seed = args.seed
    if args.iterations is not None:
        task.training.max_iterations = start_iter + args.iterations
    elif args.max_iterations is not None:
        task.training.max_iterations = args.max_iterations

    random.seed(task.training.seed)
    np.random.seed(task.training.seed)
    torch.manual_seed(task.training.seed)

    env = BaseEnv(task, device=args.device, evaluation=False)
    try:
        train(env, task, out_dir=args.out, resume_checkpoint=args.resume)
    finally:
        env.close()
    return 0


def _cmd_play(args: argparse.Namespace) -> int:
    import torch
    import warp as wp
    from .algo.models import VelocityActor, tensor_observations
    from .deploy.viewer import RolloutViewer
    from .env.base_env import BaseEnv

    state = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    task = task_from_dict(state["task"])
    task.physics.num_envs = args.num_envs

    env = BaseEnv(task, device=args.device, evaluation=True)
    try:
        raw, _ = env.reset(seed=task.training.seed)
        obs_td = tensor_observations(raw)
        actor = VelocityActor(
            obs_td,
            actor_hidden=task.training.actor_hidden,
            encoder_hidden=task.training.encoder_hidden,
            vel_dim=task.training.vel_dim,
            latent_dim=task.training.latent_dim,
            initial_std=task.training.initial_std,
            obs_normalization=task.training.obs_normalization,
            rotors_enabled=task.actuator.rotors_enabled,
            action_dim=task.obs.action_dim,
        ).to(env.device)
        actor.load_state_dict(state["actor"], strict=True)
        actor.eval()

        env.command_manager.set_override(args.vx, args.yaw, args.height)
        viewer = RolloutViewer(
            env.physics.sim.mj_model,
            mode=args.viewer,
            port=args.port,
            default_vx=args.vx,
            default_yaw=args.yaw,
            default_height=args.height,
        )
        terminations = 0
        max_closure = 0.0
        steps = 0
        try:
            with torch.inference_mode():
                for _ in range(args.steps):
                    t0 = time.monotonic()
                    if not viewer.is_running():
                        break
                    if viewer.consume_reset():
                        raw, _ = env.reset()
                    if args.viewer == "viser":
                        env.command_manager.set_override(*viewer.command_values())
                    actions = actor(tensor_observations(raw))
                    raw, _, terminated, _, _ = env.step(actions)
                    terminations += int(terminated.sum())
                    max_closure = max(max_closure, float(env.step_closure_error.max()))
                    steps += 1
                    qpos = wp.to_torch(env.physics.state.qpos)[0].cpu().numpy()
                    qvel = wp.to_torch(env.physics.state.qvel)[0].cpu().numpy()
                    viewer.sync(qpos, qvel)
                    if args.viewer != "none":
                        time.sleep(max(0.0, env.step_dt - (time.monotonic() - t0)))
        finally:
            viewer.close()
        print(json.dumps({"steps": steps, "terminations": terminations, "max_closure_m": max_closure}))
    finally:
        env.close()
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    from .deploy.export import export_checkpoint

    out = export_checkpoint(args.checkpoint, args.out)
    print(f"Exported deployment bundle to: {out}")
    return 0


def _cmd_eval_mujoco(args: argparse.Namespace) -> int:
    from .deploy.mujoco_play import run_mujoco_onnx

    report = run_mujoco_onnx(
        args.bundle,
        seconds=args.seconds,
        vx=args.vx,
        yaw=args.yaw,
        height=args.height,
        viewer_mode=args.viewer,
        viser_port=args.port,
    )
    print(json.dumps(report, indent=2))
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    import torch
    from .env.base_env import BaseEnv

    task = get_task_cfg(args.task)
    task.physics.num_envs = args.num_envs
    env = BaseEnv(task, device=args.device, evaluation=True)
    try:
        raw, _ = env.reset(seed=1)
        assert raw["policy"].shape == (args.num_envs, task.obs.obs_dim)
        assert raw["history"].shape == (args.num_envs, task.obs.obs_dim * task.obs.history_frames)
        max_closure = 0.0
        zero_act = torch.zeros((args.num_envs, task.obs.action_dim), device=env.device)
        for _ in range(args.steps):
            raw, reward, terminated, truncated, _ = env.step(zero_act)
            assert torch.isfinite(reward).all()
            max_closure = max(max_closure, float(env.step_closure_error.max()))
        print(json.dumps({"status": "ok", "steps": args.steps, "max_closure_m": max_closure}))
    finally:
        env.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "train":
        return _cmd_train(args)
    if args.command == "play":
        return _cmd_play(args)
    if args.command == "export":
        return _cmd_export(args)
    if args.command == "eval-mujoco":
        return _cmd_eval_mujoco(args)
    if args.command == "check":
        return _cmd_check(args)
    raise ValueError(f"Unknown command: {args.command}")
