"""Evaluation entrypoint.

Usage::

    # Evaluate the best checkpoint of a finished run:
    python -m src.evaluate --checkpoint experiments/<run>/checkpoints/best.pt

    # Resolve a bare experiment name to the most recent matching run:
    python -m src.evaluate --checkpoint 01_cartpole_ppo --episodes 20

    # Sample stochastically instead of taking argmax:
    python -m src.evaluate --checkpoint <path> --no-deterministic
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from loguru import logger

from src.agents import PPOAgent
from src.env import build_eval_env
from src.experiment import ExperimentConfig
from src.utils import resolve_device, resolve_resume_path, set_seed


def _find_run_dir(checkpoint: str | Path) -> Path | None:
    p = Path(checkpoint)
    cur = p.parent if p.is_file() else p
    while cur != cur.parent:
        if (cur / "config.yaml").is_file():
            return cur
        cur = cur.parent
    return None


def _resolve_checkpoint(arg: str) -> str:
    """Accept .pt file, run dir, or bare experiment name."""
    p = Path(arg)
    if p.is_file():
        return str(p)
    if p.is_dir():
        for name in ("checkpoints/best.pt", "checkpoints/last.pt", "checkpoints/policy_only.pt"):
            candidate = p / name
            if candidate.is_file():
                return str(candidate)
        raise FileNotFoundError(f"No checkpoint file under {p}")
    resolved = Path(resolve_resume_path(arg))
    if resolved.is_file():
        return str(resolved)
    for name in ("checkpoints/best.pt", "checkpoints/last.pt", "checkpoints/policy_only.pt"):
        candidate = resolved / name
        if candidate.is_file():
            return str(candidate)
    raise FileNotFoundError(f"No checkpoint file under {resolved}")


def evaluate_agent(
    agent: PPOAgent,
    env,
    *,
    episodes: int,
    max_steps: int,
    device: torch.device,
) -> dict[str, Any]:
    returns: list[float] = []
    lengths: list[int] = []
    agent.eval().to(device)

    for ep in range(episodes):
        obs, _ = env.reset()
        ep_return = 0.0
        ep_len = 0
        for _ in range(max_steps):
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            action = agent.get_action(obs_t)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_return += float(reward)
            ep_len += 1
            if terminated or truncated:
                ep_stats = (info or {}).get("episode", {}) or {}
                if ep_stats:
                    ep_return = float(ep_stats.get("r", ep_return))
                    ep_len = int(ep_stats.get("l", ep_len))
                break
        returns.append(ep_return)
        lengths.append(ep_len)
        logger.info(f"Episode {ep}: return={ep_return:.2f} length={ep_len}")

    arr = np.asarray(returns, dtype=float)
    return {
        "episodes": episodes,
        "returns": returns,
        "lengths": lengths,
        "summary": {
            "mean_return": float(arr.mean()) if arr.size else None,
            "std_return": float(arr.std()) if arr.size else None,
            "min_return": float(arr.min()) if arr.size else None,
            "max_return": float(arr.max()) if arr.size else None,
            "mean_length": float(np.mean(lengths)) if lengths else None,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained policies.")
    parser.add_argument("--checkpoint", type=str, nargs="+", required=True)
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Experiment YAML if the checkpoint isn't inside a run directory.",
    )
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pick argmax action (default). Use --no-deterministic to sample.",
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="Override the config seed for eval episodes."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Defaults to <run_dir>/evaluations/ when the checkpoint is inside a run.",
    )
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    device = resolve_device(args.device)

    for ckpt_arg in args.checkpoint:
        ckpt_path = _resolve_checkpoint(ckpt_arg)

        if args.config:
            cfg = ExperimentConfig.from_yaml(args.config)
            run_dir = (
                Path(args.output_dir)
                if args.output_dir
                else Path("evaluations") / cfg.experiment_name
            )
        else:
            run_dir = _find_run_dir(ckpt_path)
            if run_dir is None:
                raise FileNotFoundError(
                    f"No config.yaml near {ckpt_path}. Pass --config to supply settings."
                )
            cfg = ExperimentConfig.from_yaml(run_dir / "config.yaml")
            if args.output_dir:
                run_dir = Path(args.output_dir)

        seed = args.seed if args.seed is not None else cfg.seed
        set_seed(seed)
        env = build_eval_env(cfg, seed=seed)
        obs_dim = int(np.prod(env.observation_space.shape))
        n_actions = int(env.action_space.n)

        agent = PPOAgent.load(
            ckpt_path,
            obs_dim=obs_dim,
            n_actions=n_actions,
            hidden_sizes=cfg.hidden_sizes,
            name=cfg.experiment_name,
            map_location=device,
            deterministic=args.deterministic,
        )

        logger.info(
            f"Evaluating {ckpt_path} on {cfg.env_id} "
            f"({args.episodes} episodes, deterministic={args.deterministic})"
        )
        metrics = evaluate_agent(
            agent, env, episodes=args.episodes, max_steps=args.max_steps, device=device
        )
        env.close()

        out_dir = run_dir / "evaluations" if run_dir.name != "evaluations" else run_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"eval_{Path(ckpt_path).stem}.json"
        payload = {
            "checkpoint": ckpt_path,
            "env_id": cfg.env_id,
            "episodes": args.episodes,
            "deterministic": args.deterministic,
            "seed": seed,
            **metrics,
        }
        with out_path.open("w") as f:
            json.dump(payload, f, indent=2)
        logger.info(
            f"Saved eval metrics to {out_path} | "
            f"mean_return={metrics['summary']['mean_return']}"
        )


if __name__ == "__main__":
    main()
