"""Training entrypoint.

Usage::

    # Single run from a YAML config:
    python -m src.train --config configs/experiments/01_cartpole_ppo.yaml

    # Resume from a checkpoint (path, run dir, or bare experiment name):
    python -m src.train --config <path> --resume <run_dir_or_name> --resume-mode warm

    # Multi-seed sweep (one process, runs sequentially):
    python -m src.train --config <path> --seeds 42 123 999

    # Override config fields from the CLI (dotted keys, repeat as needed):
    python -m src.train --config <path> -o ppo.learning_rate=1e-4 -o seed=7
"""

from __future__ import annotations

import argparse
import gc
import os
import time
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import yaml
from loguru import logger

from src.agents import PPOAgent, RandomAgent  # noqa: F401 (re-exported convenience)
from src.env import build_env, build_eval_env
from src.experiment import ExperimentConfig, ExperimentRun
from src.networks import build_actor_critic
from src.plotting import plot_training_metrics, plot_update_metrics
from src.ppo import CheckpointCallback, PPOConfig, PPOTrainer, UpdateMetricsCallback
from src.tracking import create_tracker
from src.utils import (
    install_graceful_shutdown,
    resolve_resume_path,
    set_seed,
)


# ---------------------------------------------------------------------------
# CLI override helpers
# ---------------------------------------------------------------------------
def _coerce(value: str) -> Any:
    """Best-effort YAML scalar parse of a CLI override value."""
    try:
        return yaml.safe_load(value)
    except Exception:
        return value


def _apply_overrides(raw: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Apply ``key.subkey=value`` overrides onto a (possibly nested) dict."""
    for entry in overrides:
        if "=" not in entry:
            raise ValueError(f"--override must be key=value, got {entry!r}")
        key, value = entry.split("=", 1)
        path = key.split(".")
        cursor: dict[str, Any] = raw
        for k in path[:-1]:
            nxt = cursor.get(k)
            if not isinstance(nxt, dict):
                nxt = {}
                cursor[k] = nxt
            cursor = nxt
        cursor[path[-1]] = _coerce(value)
    return raw


def _load_config(path: str, overrides: list[str] | None = None) -> ExperimentConfig:
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    if overrides:
        raw = _apply_overrides(raw, overrides)
    return ExperimentConfig._from_dict(raw, source_path=path)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _obs_dim(env: gym.Env) -> int:
    obs_space = env.observation_space
    if not isinstance(obs_space, gym.spaces.Box):
        raise TypeError(
            f"PPO expects Box observations (use FlattenObservation). Got {type(obs_space)}"
        )
    return int(np.prod(obs_space.shape))


def build_policy(cfg: ExperimentConfig, obs_dim: int, n_actions: int):
    return build_actor_critic(
        obs_dim=obs_dim,
        n_actions=n_actions,
        hidden_sizes=cfg.hidden_sizes,
    )


# ---------------------------------------------------------------------------
# Random-agent rollout (smoke test)
# ---------------------------------------------------------------------------
def run_random(run: ExperimentRun, env: gym.Env, n_steps: int) -> dict[str, Any]:
    """Fixed-length random rollout. EpisodeLogger handles all CSV writes."""
    seed = run.config.seed
    rng = np.random.default_rng(seed)
    obs, _info = env.reset(seed=seed)
    episodes = 0
    start = time.time()
    log_every = max(1, n_steps // 20)
    for t in range(n_steps):
        action = env.action_space.sample() if not _is_discrete(env) else int(
            rng.integers(env.action_space.n)
        )
        obs, _r, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            ep = (info or {}).get("episode", {}) or {}
            logger.info(
                f"ep={episodes} step={t + 1}/{n_steps} "
                f"ep_ret={float(ep.get('r', float('nan'))):.2f} "
                f"ep_len={int(ep.get('l', 0))}"
            )
            obs, _ = env.reset()
            episodes += 1
        elif (t + 1) % log_every == 0:
            logger.debug(f"step={t + 1}/{n_steps} episodes={episodes}")
    return {
        "steps": n_steps,
        "episodes": episodes,
        "wall_time_s": time.time() - start,
    }


def _is_discrete(env: gym.Env) -> bool:
    return isinstance(env.action_space, gym.spaces.Discrete)


# ---------------------------------------------------------------------------
# Single training run
# ---------------------------------------------------------------------------
def train_one(cfg: ExperimentConfig, source_config_path: str, root: str) -> dict[str, Any]:
    set_seed(cfg.seed)
    run = ExperimentRun(cfg, root=root)
    run.create(source_config_path=source_config_path)

    logger.info(
        f"Experiment '{cfg.experiment_name}' env={cfg.env_id} "
        f"agent={cfg.agent} seed={cfg.seed} -> {run.dir}"
    )

    env = build_env(cfg, run)

    if cfg.agent == "random":
        n_steps = int((cfg.ppo or {}).get("total_timesteps", 5000))
        try:
            result = run_random(run, env, n_steps=n_steps)
        finally:
            env.close()
        run.append_result(result)
        plot_training_metrics(run.train_metrics_path, run.plot_dir)
        return result

    if cfg.agent != "ppo":
        raise ValueError(f"Unknown agent: {cfg.agent!r}")

    if not _is_discrete(env):
        raise RuntimeError(f"PPO requires Discrete actions; got {env.action_space}")

    n_actions = int(env.action_space.n)
    obs_dim = _obs_dim(env)
    policy = build_policy(cfg, obs_dim, n_actions)
    ppo_cfg = PPOConfig(seed=cfg.seed, **(cfg.ppo or {}))

    writer = create_tracker(
        cfg.tracking,
        run_name=run.name,
        log_dir=str(run.tb_dir),
        hparams=cfg.to_dict(),
    )
    trainer = PPOTrainer(env=env, policy=policy, config=ppo_cfg, writer=writer)

    if cfg.resume_from:
        ckpt_path = cfg.resume_from
        if os.path.isdir(ckpt_path):
            ck_dir = ckpt_path
            last_pt = os.path.join(ck_dir, "checkpoints", "last.pt")
            pol_pt = os.path.join(ck_dir, "checkpoints", "policy_only.pt")
            ckpt_path = pol_pt if cfg.resume_mode == "warm" and os.path.isfile(pol_pt) else last_pt
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"Cannot resume from {ckpt_path}")
        logger.info(f"Resuming from {ckpt_path} (mode={cfg.resume_mode})")
        state = torch.load(ckpt_path, map_location=trainer.device, weights_only=False)
        trainer.load_state_dict(state, warm_start=(cfg.resume_mode == "warm"))

    trainer.callbacks.append(
        CheckpointCallback(
            trainer=trainer,
            output_dir=str(run.checkpoint_dir),
            interval_updates=ppo_cfg.checkpoint_interval_updates,
            step_interval=ppo_cfg.checkpoint_interval_steps,
            metric=cfg.checkpoint_metric,
            higher_is_better=cfg.checkpoint_higher_is_better,
        )
    )
    trainer.callbacks.append(UpdateMetricsCallback(output_path=str(run.update_metrics_path)))

    eval_cfg = cfg.eval_during_training or {}
    if eval_cfg and int(eval_cfg.get("interval_updates", 0)) > 0:
        from src.eval_callback import EvalCallback

        trainer.callbacks.append(
            EvalCallback(
                build_eval_env=lambda: build_eval_env(cfg),
                output_dir=run.eval_dir,
                writer=writer,
                episodes=int(eval_cfg.get("episodes", 5)),
                max_steps=int(eval_cfg.get("max_steps", 1000)),
                interval_updates=int(eval_cfg.get("interval_updates", 0)),
                deterministic=bool(eval_cfg.get("deterministic", True)),
                device=trainer.device,
            )
        )

    install_graceful_shutdown(trainer, run.checkpoint_dir, writer=writer, env=env)

    try:
        summary = trainer.learn()
    finally:
        writer.close()
        env.close()

    torch.save(trainer.state_dict(), run.checkpoint_dir / "last.pt")
    torch.save(policy.state_dict(), run.checkpoint_dir / "policy_only.pt")

    result = {
        "global_step": summary["global_step"],
        "wall_time_s": f"{summary['wall_time_s']:.1f}",
        "final_lr": f"{trainer.optimizer.param_groups[0]['lr']:.2e}",
    }
    run.append_result(result)

    plot_training_metrics(run.train_metrics_path, run.plot_dir, n_steps_per_update=ppo_cfg.n_steps)
    plot_update_metrics(
        run.update_metrics_path,
        run.train_metrics_path,
        run.plot_dir,
        n_steps_per_update=ppo_cfg.n_steps,
    )

    del trainer, policy, env
    gc.collect()
    return result


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="RL experiment training.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--root", type=str, default="experiments")
    parser.add_argument("--resume-mode", choices=("warm", "full"), default=None)
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="If provided, runs sequentially once per seed (overrides config seed).",
    )
    parser.add_argument(
        "-o",
        "--override",
        action="append",
        default=[],
        metavar="key.path=value",
        help="Override a config field. Repeat for multiple. Values are YAML-parsed.",
    )
    args = parser.parse_args()

    base_cfg = _load_config(args.config, overrides=args.override)
    if args.resume:
        base_cfg.resume_from = args.resume
    if args.resume_mode:
        base_cfg.resume_mode = args.resume_mode
    # Resolve resume path ONCE (before the seed loop) so multi-seed sweeps
    # always read from the same parent checkpoint instead of latching onto
    # the previous seed's in-progress run dir.
    resolved_resume = (
        resolve_resume_path(base_cfg.resume_from, root=args.root)
        if base_cfg.resume_from else None
    )

    seeds = args.seeds if args.seeds else [base_cfg.seed]
    for i, seed in enumerate(seeds, 1):
        cfg = _load_config(args.config, overrides=args.override)
        cfg.resume_from = resolved_resume
        if args.resume_mode:
            cfg.resume_mode = args.resume_mode
        cfg.seed = int(seed)
        if len(seeds) > 1:
            logger.info(f"[{i}/{len(seeds)}] seed={seed}")
        train_one(cfg, source_config_path=args.config, root=args.root)


if __name__ == "__main__":
    main()
