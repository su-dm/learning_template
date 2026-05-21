"""Periodic deterministic evaluation during training.

Plug into ``PPOTrainer.callbacks`` to run N episodes of off-policy
evaluation every ``interval_updates`` updates. Writes one row per
evaluation to ``<run_dir>/evaluations/eval_metrics.csv`` and (when a
tracker is provided) mirrors the headline numbers as ``eval/*`` scalars.
"""

from __future__ import annotations

import csv
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from loguru import logger


@dataclass
class EvalCallback:
    """Run a deterministic evaluation every ``interval_updates`` updates."""

    build_eval_env: Callable[[], gym.Env]
    output_dir: Path
    writer: Any = None
    episodes: int = 5
    max_steps: int = 1000
    interval_updates: int = 10
    deterministic: bool = True
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))

    _path: Path = field(init=False)
    _COLUMNS: tuple[str, ...] = field(
        init=False,
        default=(
            "update",
            "global_step",
            "wall_time_s",
            "episodes",
            "mean_return",
            "std_return",
            "min_return",
            "max_return",
            "mean_length",
        ),
    )

    def __post_init__(self) -> None:
        self.output_dir = Path(self.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._path = self.output_dir / "eval_metrics.csv"
        if not self._path.exists():
            with self._path.open("w", newline="") as f:
                csv.writer(f).writerow(self._COLUMNS)

    def __call__(self, phase: str, payload: dict[str, Any]) -> None:
        if phase != "post_update":
            return
        update = int(payload.get("update", 0))
        if self.interval_updates <= 0 or update % self.interval_updates != 0:
            return

        # Lazy import to avoid a circular dependency with PPOTrainer.
        trainer = payload.get("_trainer")
        if trainer is None:
            # Fall back to scanning the caller stack one level up via the
            # standard payload contract (we expect callers to pass the
            # trainer in `_trainer`). If they don't, we can't eval.
            return

        start = time.time()
        env = self.build_eval_env()
        returns: list[float] = []
        lengths: list[int] = []
        policy = trainer.policy
        policy.eval()
        try:
            for _ in range(self.episodes):
                obs, _ = env.reset()
                ep_ret = 0.0
                ep_len = 0
                for _ in range(self.max_steps):
                    obs_t = torch.as_tensor(
                        obs, dtype=torch.float32, device=self.device
                    ).unsqueeze(0)
                    action, _logp, _v = policy.act(obs_t, deterministic=self.deterministic)
                    obs, reward, terminated, truncated, info = env.step(int(action.item()))
                    ep_ret += float(reward)
                    ep_len += 1
                    if terminated or truncated:
                        ep_stats = (info or {}).get("episode", {}) or {}
                        if ep_stats:
                            ep_ret = float(ep_stats.get("r", ep_ret))
                            ep_len = int(ep_stats.get("l", ep_len))
                        break
                returns.append(ep_ret)
                lengths.append(ep_len)
        finally:
            env.close()
            policy.train()

        arr = np.asarray(returns, dtype=float)
        row = {
            "update": update,
            "global_step": int(payload.get("global_step", 0)),
            "wall_time_s": time.time() - start,
            "episodes": len(returns),
            "mean_return": float(arr.mean()) if arr.size else float("nan"),
            "std_return": float(arr.std()) if arr.size else float("nan"),
            "min_return": float(arr.min()) if arr.size else float("nan"),
            "max_return": float(arr.max()) if arr.size else float("nan"),
            "mean_length": float(np.mean(lengths)) if lengths else float("nan"),
        }
        with self._path.open("a", newline="") as f:
            csv.writer(f).writerow([row[c] for c in self._COLUMNS])

        if self.writer is not None:
            step = row["global_step"]
            for k in ("mean_return", "std_return", "min_return", "max_return", "mean_length"):
                v = row[k]
                if v == v:  # not NaN
                    self.writer.add_scalar(f"eval/{k}", v, step)

        logger.info(
            f"[eval u={update}] mean_return={row['mean_return']:.2f} "
            f"std={row['std_return']:.2f} (n={row['episodes']}, "
            f"wall={row['wall_time_s']:.1f}s)"
        )
