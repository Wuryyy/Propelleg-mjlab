"""Training loop, checkpointing, and resume management."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
import json
import math
from pathlib import Path
import random
import signal
import time
from typing import Any

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from ..assets import CONTRACT, PACKAGE_ROOT, asset_hashes
from ..tasks.base_cfg import BaseTaskCfg
from .models import make_algorithm, tensor_observations


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _package_versions() -> dict[str, str]:
    pkgs = ("mjlab", "mujoco", "mujoco-warp", "warp-lang", "torch", "rsl-rl-lib")
    out: dict[str, str] = {}
    for name in pkgs:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = "unknown"
    return out


def default_run_dir(task_name: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return PACKAGE_ROOT / "runs" / task_name / stamp


def train(
    env,
    task: BaseTaskCfg,
    *,
    out_dir: Path | None = None,
    resume_checkpoint: Path | None = None,
) -> Path:
    """Run VelocityPPO training on `env` and write checkpoints/logs into `runs/`."""
    out = (out_dir if out_dir is not None else default_run_dir(task.name)).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"输出目录非空，请指定新目录: {out}")

    tr = task.training
    raw, _ = env.reset(seed=tr.seed)
    alg, obs = make_algorithm(raw, task, env.device)

    start_iter = 0
    if resume_checkpoint is not None:
        state = torch.load(resume_checkpoint, map_location=env.device, weights_only=False)
        alg.actor.load_state_dict(state["actor"], strict=True)
        alg.critic.load_state_dict(state["critic"], strict=True)
        alg.optimizer.load_state_dict(state["optimizer"])
        alg.encoder_optimizer.load_state_dict(state["encoder_optimizer"])
        alg.learning_rate = float(state["learning_rate"])
        if "torch_rng" in state:
            torch.set_rng_state(state["torch_rng"].cpu())
        if "cuda_rng" in state and state["cuda_rng"] and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda_rng"]])
        if "numpy_rng" in state:
            np.random.set_state(state["numpy_rng"])
        if "python_rng" in state:
            random.setstate(state["python_rng"])
        start_iter = int(state["iteration"]) + 1
        obs = tensor_observations(raw, alg.actor)

    config_snapshot = {
        "contract": CONTRACT,
        "task": asdict(task),
        "packages": _package_versions(),
        "assets_sha256": asset_hashes(),
    }
    _write_json(out / "config.json", config_snapshot)

    def save(iteration: int) -> None:
        ckpt_path = out / f"model_{iteration}.pt"
        tmp = ckpt_path.with_suffix(".tmp")
        state = {
            "contract": CONTRACT,
            "iteration": iteration,
            "task": asdict(task),
            "actor": alg.actor.state_dict(),
            "critic": alg.critic.state_dict(),
            "optimizer": alg.optimizer.state_dict(),
            "encoder_optimizer": alg.encoder_optimizer.state_dict(),
            "learning_rate": alg.learning_rate,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "numpy_rng": np.random.get_state(),
            "python_rng": random.getstate(),
        }
        torch.save(state, tmp)
        tmp.replace(ckpt_path)
        _write_json(out / "latest.json", {"checkpoint": str(ckpt_path), "iteration": iteration})

    stop = False

    def request_stop(signum, frame) -> None:
        nonlocal stop
        stop = True
        print("收到中断信号，将在当前 PPO 更新完成后保存检查点并退出。", flush=True)

    previous_sig = signal.signal(signal.SIGINT, request_stop)
    try:
        with SummaryWriter(str(out)) as writer:
            print(f"开始训练 task={task.name}, num_envs={env.num_envs}, start_iter={start_iter}, out={out}", flush=True)
            for iteration in range(start_iter, tr.max_iterations):
                t0 = time.perf_counter()
                reward_sum = torch.zeros((), device=env.device)
                failures = torch.zeros((), dtype=torch.long, device=env.device)
                timeouts = torch.zeros_like(failures)
                episodes: list[dict[str, float]] = []

                with torch.inference_mode():
                    for _ in range(tr.horizon):
                        alg.actor.update_normalizers(raw)
                        alg.critic.update_normalizers(obs)
                        actions = alg.act(obs)
                        raw, reward, terminated, truncated, extras = env.step(actions)
                        obs = tensor_observations(raw, alg.actor)
                        done = terminated | truncated
                        info = dict(extras, time_outs=truncated & ~terminated)
                        if info["time_outs"].any():
                            final_obs = tensor_observations(extras["final_obs"], alg.actor)
                            correction = alg.gamma * (
                                alg.critic(final_obs).squeeze(-1) - alg.transition.values.squeeze(-1)
                            )
                            reward = reward + correction * info["time_outs"]
                        alg.process_env_step(obs, reward, done, info)
                        reward_sum += reward.mean()
                        failures += terminated.sum()
                        timeouts += info["time_outs"].sum()
                        if "log" in extras and done.any():
                            episodes.append(dict(extras["log"]))
                    alg.compute_returns(obs)

                losses = alg.update()
                if not all(math.isfinite(float(v)) for v in losses.values()):
                    raise FloatingPointError(f"PPO iteration {iteration} produced non-finite loss: {losses}")

                elapsed = time.perf_counter() - t0
                sps = env.num_envs * tr.horizon / max(elapsed, 1e-6)
                record: dict[str, Any] = {
                    "iteration": iteration,
                    "reward_per_step": reward_sum.item() / tr.horizon,
                    "terminations": int(failures.item()),
                    "timeouts": int(timeouts.item()),
                    "learning_rate": float(alg.learning_rate),
                    "seconds": elapsed,
                    "samples_per_second": sps,
                    "loss": losses,
                }
                for key, value in losses.items():
                    writer.add_scalar(f"Loss/{key}", value, iteration)
                writer.add_scalar("Train/reward_per_step", record["reward_per_step"], iteration)
                writer.add_scalar("Train/learning_rate", record["learning_rate"], iteration)
                writer.add_scalar("Train/terminations", record["terminations"], iteration)
                writer.add_scalar("Train/timeouts", record["timeouts"], iteration)
                writer.add_scalar("Perf/samples_per_second", sps, iteration)

                if episodes:
                    all_keys = {k for ep in episodes for k in ep}
                    for key in sorted(all_keys):
                        vals = [float(ep[key]) for ep in episodes if key in ep]
                        mean_val = sum(vals) / len(vals)
                        writer.add_scalar(f"Episode/{key}", mean_val, iteration)
                        record[f"episode/{key}"] = mean_val

                _write_json(out / "progress.json", record)
                print(
                    f"[{iteration:05d}] rew={record['reward_per_step']:.4f} "
                    f"term={record['terminations']} tout={record['timeouts']} "
                    f"sps={sps:.0f} vf={losses.get('value', losses.get('value_function', 0.0)):.4f}",
                    flush=True,
                )
                if iteration % tr.save_interval == 0 or iteration + 1 == tr.max_iterations or stop:
                    save(iteration)
                if stop:
                    break
    finally:
        signal.signal(signal.SIGINT, previous_sig)
    return out
