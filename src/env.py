"""Environment factory — extend this to wire your simulation / wrappers."""

from __future__ import annotations

import gymnasium as gym
from gymnasium.wrappers import FlattenObservation, RecordEpisodeStatistics

from src.episode_log import EpisodeLogger
from src.experiment import ExperimentConfig, ExperimentRun


def _needs_flatten(env: gym.Env) -> bool:
    """True iff the observation space is multi-dim Box or a Dict/Tuple."""
    space = env.observation_space
    if isinstance(space, (gym.spaces.Dict, gym.spaces.Tuple)):
        return True
    if isinstance(space, gym.spaces.Box):
        return len(space.shape) > 1
    return False


def build_env(cfg: ExperimentConfig, run: ExperimentRun) -> gym.Env:
    """Build the training environment with the standard wrapper stack.

    Extend this function for a custom environment:
      - Register the env (or import a module that does) before ``gym.make``.
      - Pass extra kwargs via ``cfg.env_kwargs``.
      - Insert domain-specific wrappers (reward shaping, observation
        injection, action masking, etc.) at the marked hook below.

    Wrapper order:
      base env -> (custom wrappers) -> FlattenObservation -> RecordEpisodeStatistics -> EpisodeLogger
    """
    env = gym.make(cfg.env_id, **(cfg.env_kwargs or {}))

    # Custom wrappers hook (reward shaping, observation injection, etc.).

    if cfg.flatten_obs and _needs_flatten(env):
        env = FlattenObservation(env)

    env = RecordEpisodeStatistics(env)

    if cfg.episode_logging:
        env = EpisodeLogger(
            env,
            log_dir=run.dir,
            enable=True,
            save_trajectories=cfg.save_trajectories,
            info_keys=tuple(cfg.log_info_keys or ()),
        )

    env.action_space.seed(cfg.seed)
    env.observation_space.seed(cfg.seed)
    return env


def build_eval_env(
    cfg: ExperimentConfig,
    *,
    render_mode: str | None = None,
    seed: int | None = None,
) -> gym.Env:
    """Evaluation env — same stack as training without the EpisodeLogger."""
    kwargs = dict(cfg.env_kwargs or {})
    if render_mode is not None:
        kwargs["render_mode"] = render_mode
    env = gym.make(cfg.env_id, **kwargs)
    if cfg.flatten_obs and _needs_flatten(env):
        env = FlattenObservation(env)
    env = RecordEpisodeStatistics(env)
    seed_val = cfg.seed if seed is None else seed
    env.action_space.seed(seed_val)
    env.observation_space.seed(seed_val)
    return env
