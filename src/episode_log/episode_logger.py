"""Per-episode summary CSV and optional per-step trajectory logging.

The wrapper:
  * Buffers transitions in memory during an episode.
  * On episode end, appends one row to ``<run_dir>/train_metrics.csv``.
  * Optionally writes a full per-step CSV under ``<run_dir>/trajectories/``.

Designed to sit on the OUTSIDE of ``RecordEpisodeStatistics`` so it reads
``info["episode"]`` (cumulative reward, length, time) directly.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np


def _fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, default=float, separators=(",", ":"))
    if isinstance(value, np.ndarray):
        return json.dumps(value.tolist(), separators=(",", ":"))
    if isinstance(value, (np.floating, np.integer)):
        return str(value.item())
    if isinstance(value, bool):
        return "1" if value else "0"
    return str(value)


class EpisodeLogger(gym.Wrapper):
    """Append one row per episode to ``train_metrics.csv``; optional step CSVs."""

    SUMMARY_COLUMNS: tuple[str, ...] = (
        "episode",
        "global_step",
        "episode_length",
        "episode_return",
        "episode_time_s",
        "reward_per_step",
        "terminated",
        "truncated",
        "termination_reason",
    )

    def __init__(
        self,
        env: gym.Env,
        log_dir: str | os.PathLike[str],
        enable: bool = True,
        save_trajectories: bool = False,
        info_keys: tuple[str, ...] | None = None,
    ):
        super().__init__(env)
        self._enabled = enable
        self._save_trajectories = save_trajectories
        self._info_keys: tuple[str, ...] = tuple(info_keys or ())
        self._log_dir = Path(log_dir)
        self._traj_dir = self._log_dir / "trajectories"
        self._summary_path = self._log_dir / "train_metrics.csv"
        if self._enabled:
            self._log_dir.mkdir(parents=True, exist_ok=True)
            if self._save_trajectories:
                self._traj_dir.mkdir(parents=True, exist_ok=True)
            self._init_summary()
        self._episode_idx = 0
        self._step_idx = 0
        self._global_step = 0
        self._buffer: list[dict[str, Any]] = []
        self.last_episode_summary: dict[str, Any] | None = None

    @property
    def columns(self) -> tuple[str, ...]:
        return tuple(self.SUMMARY_COLUMNS) + tuple(f"info_{k}" for k in self._info_keys)

    def _init_summary(self) -> None:
        if self._summary_path.exists():
            return
        with self._summary_path.open("w", newline="") as f:
            csv.writer(f).writerow(self.columns)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._step_idx = 0
        self._buffer = []
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._step_idx += 1
        self._global_step += 1
        if self._enabled:
            row = {
                "episode": self._episode_idx,
                "step": self._step_idx,
                "global_step": self._global_step,
                "action": action,
                "reward": float(reward),
                "terminated": bool(terminated),
                "truncated": bool(truncated),
            }
            for k in self._info_keys:
                row[f"info_{k}"] = (info or {}).get(k)
            self._buffer.append(row)
        if terminated or truncated:
            if self._enabled:
                self._flush_episode(info or {}, terminated, truncated)
            self._episode_idx += 1
        return obs, reward, terminated, truncated, info

    def _flush_episode(
        self, info: dict[str, Any], terminated: bool, truncated: bool
    ) -> None:
        if not self._buffer:
            return
        if self._save_trajectories:
            cols = list(self._buffer[0].keys())
            out = self._traj_dir / f"episode_{self._episode_idx:06d}.csv"
            with out.open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(cols)
                for row in self._buffer:
                    w.writerow([_fmt(row.get(c)) for c in cols])

        ep = info.get("episode") or {}
        ep_len = int(ep.get("l", len(self._buffer)))
        ep_ret = float(ep.get("r", sum(r["reward"] for r in self._buffer)))
        ep_time = float(ep.get("t", float("nan")))
        rps = ep_ret / ep_len if ep_len > 0 else float("nan")
        reason = "terminated" if terminated else "truncated" if truncated else "unknown"

        summary = {
            "episode": self._episode_idx,
            "global_step": self._global_step,
            "episode_length": ep_len,
            "episode_return": ep_ret,
            "episode_time_s": ep_time,
            "reward_per_step": rps,
            "terminated": int(terminated),
            "truncated": int(truncated),
            "termination_reason": reason,
        }
        for k in self._info_keys:
            summary[f"info_{k}"] = info.get(k)
        self.last_episode_summary = summary

        with self._summary_path.open("a", newline="") as f:
            csv.writer(f).writerow([_fmt(summary.get(c)) for c in self.columns])
        self._buffer = []
