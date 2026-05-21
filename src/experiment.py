"""Experiment lifecycle: config loading and timestamped run directories."""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from loguru import logger


@dataclass
class TrackingConfig:
    """Experiment tracking (TensorBoard / W&B)."""

    backend: str = "tensorboard"  # tensorboard | wandb | both | none
    project: str = "rl-experiments"
    entity: str | None = None
    tags: list[str] = field(default_factory=list)
    log_interval_updates: int = 1


@dataclass
class ExperimentConfig:
    """Parsed experiment configuration."""

    experiment_name: str
    description: str = ""
    agent: str = "ppo"
    env_id: str = "CartPole-v1"
    env_kwargs: dict[str, Any] = field(default_factory=dict)
    flatten_obs: bool = True
    # MLP widths used for both the actor and the critic. Edit
    # ``MLPActorCritic`` / ``build_policy`` for different actor / critic
    # sizes or non-MLP architectures.
    hidden_sizes: tuple[int, ...] = (64, 64)
    episode_logging: bool = True
    save_trajectories: bool = False
    log_info_keys: tuple[str, ...] = ()
    ppo: dict[str, Any] = field(default_factory=dict)
    # Periodic eval during training. ``eval.interval_updates: N`` rolls a
    # deterministic eval every N PPO updates. Other keys: ``episodes``,
    # ``max_steps``, ``deterministic``.
    eval_during_training: dict[str, Any] = field(default_factory=dict)
    resume_from: str | None = None
    resume_mode: str = "warm"
    seed: int = 42
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    checkpoint_metric: str = "mean_episode_return"
    checkpoint_higher_is_better: bool = True

    @classmethod
    def from_yaml(cls, path: str | os.PathLike[str]) -> ExperimentConfig:
        with open(path) as f:
            raw = yaml.safe_load(f) or {}
        return cls._from_dict(raw, source_path=str(path))

    @classmethod
    def _from_dict(
        cls,
        raw: dict[str, Any],
        *,
        source_path: str | os.PathLike[str] | None = None,
    ) -> ExperimentConfig:
        """Build an ExperimentConfig from a dict.

        ``experiment_name`` is derived from the source file stem unless we
        are reloading a run-directory snapshot (``config.yaml``), in which
        case the in-file name is trusted. This avoids the footgun where a
        copy-pasted YAML keeps the parent's name.
        """
        raw = dict(raw)  # don't mutate caller
        if source_path is not None:
            stem = Path(source_path).stem
            yaml_name = raw.get("experiment_name")
            if stem != "config":
                if yaml_name and yaml_name != stem:
                    logger.warning(
                        f"experiment_name in YAML ({yaml_name!r}) differs from "
                        f"filename stem ({stem!r}); using filename stem for run dir."
                    )
                raw["experiment_name"] = stem
            elif not yaml_name:
                raise ValueError(
                    f"Loading {source_path}: experiment_name missing and filename "
                    f"stem is 'config' (run snapshot); cannot infer name."
                )

        for key in ("hidden_sizes", "log_info_keys"):
            if key in raw and isinstance(raw[key], list):
                raw[key] = tuple(raw[key])

        if "tracking" in raw and isinstance(raw["tracking"], dict):
            raw["tracking"] = TrackingConfig(**raw["tracking"])

        # Friendly alias: ``eval: {...}`` -> ``eval_during_training: {...}``.
        if "eval" in raw and "eval_during_training" not in raw:
            raw["eval_during_training"] = raw.pop("eval")

        valid = {f.name for f in dataclasses.fields(cls)}
        extras = set(raw) - valid
        if extras:
            logger.warning(f"Ignoring unknown YAML keys: {sorted(extras)}")
        kwargs = {k: v for k, v in raw.items() if k in valid}
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["hidden_sizes"] = list(self.hidden_sizes)
        d["log_info_keys"] = list(self.log_info_keys)
        d["tracking"] = dataclasses.asdict(self.tracking)
        return d


class ExperimentRun:
    """Filesystem layout for a single training run."""

    def __init__(self, config: ExperimentConfig, root: str | os.PathLike[str] = "experiments"):
        self.config = config
        self.root = Path(root)
        self.timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
        self.name = f"{self.timestamp}_{config.experiment_name}__seed{config.seed}"
        self.dir = self.root / self.name

    @property
    def config_path(self) -> Path:
        return self.dir / "config.yaml"

    @property
    def summary_path(self) -> Path:
        return self.dir / "summary.md"

    @property
    def checkpoint_dir(self) -> Path:
        return self.dir / "checkpoints"

    @property
    def tb_dir(self) -> Path:
        return self.dir / "tb_logs"

    @property
    def traj_dir(self) -> Path:
        return self.dir / "trajectories"

    @property
    def plot_dir(self) -> Path:
        return self.dir / "plots"

    @property
    def eval_dir(self) -> Path:
        return self.dir / "evaluations"

    @property
    def train_metrics_path(self) -> Path:
        return self.dir / "train_metrics.csv"

    @property
    def update_metrics_path(self) -> Path:
        return self.dir / "update_metrics.csv"

    @property
    def eval_metrics_path(self) -> Path:
        return self.dir / "eval_metrics.json"

    def create(self, source_config_path: str | os.PathLike[str] | None = None) -> ExperimentRun:
        for d in (
            self.dir,
            self.checkpoint_dir,
            self.tb_dir,
            self.traj_dir,
            self.plot_dir,
            self.eval_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

        with self.config_path.open("w") as f:
            yaml.safe_dump(self.config.to_dict(), f, sort_keys=False)

        if source_config_path:
            try:
                shutil.copy(source_config_path, self.dir / "source_config.yaml")
            except Exception as e:
                logger.warning(f"Could not copy source config: {e}")

        self._write_initial_summary()
        logger.info(f"Created experiment run at {self.dir}")
        return self

    def _write_initial_summary(self) -> None:
        cfg = self.config
        lines = [
            f"# {cfg.experiment_name}",
            "",
            f"- **Created:** {self.timestamp}",
            f"- **Seed:** {cfg.seed}",
            f"- **Agent:** {cfg.agent}",
            f"- **Environment:** {cfg.env_id}",
            f"- **Resume from:** {cfg.resume_from or '(none)'}",
            f"- **Resume mode:** {cfg.resume_mode}",
            "",
            "## Purpose",
            "",
            cfg.description or "_(no description provided)_",
            "",
            "## PPO config",
            "",
            "```yaml",
            yaml.safe_dump(cfg.ppo, sort_keys=False).rstrip(),
            "```",
            "",
            "## Result",
            "",
            "_(populated after run completes)_",
            "",
        ]
        self.summary_path.write_text("\n".join(lines))

    def append_result(self, result: dict[str, Any]) -> None:
        with self.summary_path.open("a") as f:
            f.write("## Final result\n\n")
            for k, v in result.items():
                f.write(f"- **{k}:** {v}\n")
            f.write("\n")
        with (self.dir / "result.json").open("w") as f:
            json.dump(result, f, indent=2, default=str)

    def latest_checkpoint(self) -> Path | None:
        last = self.checkpoint_dir / "last.pt"
        return last if last.exists() else None

    @classmethod
    def existing(cls, run_dir: str | os.PathLike[str]) -> ExperimentRun:
        run_dir = Path(run_dir)
        cfg_path = run_dir / "config.yaml"
        if not cfg_path.exists():
            raise FileNotFoundError(f"No config.yaml in {run_dir}")
        cfg = ExperimentConfig.from_yaml(cfg_path)
        run = cls(cfg, root=run_dir.parent)
        run.name = run_dir.name
        run.dir = run_dir
        return run
