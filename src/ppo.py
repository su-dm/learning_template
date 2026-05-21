"""Pure-PyTorch PPO trainer (CleanRL-style, single file).

Discrete-action PPO over a single Gymnasium environment. No third-party
RL libraries.

Design:

* Single-env rollouts (buffer on CPU; minibatches moved to device on update).
* GAE, advantage normalization, optional value clipping, entropy bonus,
  gradient clipping, LR annealing, KL early stopping.
* Optional value-loss scaling by running or batch return variance.
* Optional per-update gradient + EV diagnostics, both off the hot path.

References:

* Schulman et al., "Proximal Policy Optimization Algorithms" (2017).
* Andrychowicz et al., "What Matters in On-Policy Reinforcement
  Learning? A Large-Scale Empirical Study" (2020).
* CleanRL ``ppo.py`` (readable reference implementation).
"""

from __future__ import annotations

import csv
import math
import os
import time
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from loguru import logger

from src.diagnostics import (
    ev_diagnostics,
    explained_variance,
    gradient_diagnostics,
    post_update_values,
    rollout_stats,
)
from src.networks import MLPActorCritic
from src.tracking import MetricsWriter
from src.utils import resolve_device


# ---------------------------------------------------------------------------
# Return running mean/variance (Welford, used by value_loss_scale="running")
# ---------------------------------------------------------------------------
class RunningMeanStd:
    """Online mean/variance via batched Welford updates.

    Used to track the running distribution of GAE returns across rollouts
    so the value loss can be made scale-invariant to the return
    distribution of the current task.
    """

    def __init__(self, epsilon: float = 1e-4):
        self.mean: float = 0.0
        self.var: float = 1.0
        self.count: float = float(epsilon)

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64).ravel()
        if x.size == 0:
            return
        batch_mean = float(x.mean())
        batch_var = float(x.var())
        batch_count = float(x.size)

        delta = batch_mean - self.mean
        tot = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot
        m2 = (
            self.var * self.count
            + batch_var * batch_count
            + (delta ** 2) * self.count * batch_count / tot
        )
        self.mean, self.var, self.count = new_mean, m2 / tot, tot

    @property
    def std(self) -> float:
        return math.sqrt(max(self.var, 1e-8))

    def state_dict(self) -> dict[str, float]:
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load_state_dict(self, state: dict[str, float]) -> None:
        self.mean = float(state["mean"])
        self.var = float(state["var"])
        self.count = float(state["count"])


# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------
@dataclass
class PPOConfig:
    """All PPO hyperparameters."""

    # Training horizon
    total_timesteps: int = 1_000_000

    # Rollout (single env -> n_steps == buffer size per update)
    n_steps: int = 2048

    # Optimization
    learning_rate: float = 3e-4
    anneal_lr: bool = True
    n_epochs: int = 4
    batch_size: int = 256
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    clip_range_vf: float | None = None  # None disables value clipping
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5
    norm_advantages: bool = True

    # KL early stopping; None disables.
    target_kl: float | None = 0.03

    # Value-loss scaling strategy. The optimized value loss is the raw
    # MSE ``0.5 * (V - R)^2`` divided by the chosen variance estimate:
    #   "none"    -> no scaling (raw MSE).
    #   "running" -> divide by the lifetime running variance of returns
    #                (Welford accumulator across all rollouts). Stable
    #                across distribution shifts but the lifetime variance
    #                inflates as the policy converges and can starve the
    #                value head of gradient late in training.
    #   "batch"   -> divide by THIS rollout's variance of returns
    #                (recomputed each update). Keeps the value loss
    #                magnitude roughly in [0, 1] regardless of absolute
    #                return scale. Use ``value_loss_batch_var_floor`` to
    #                stop a near-zero rollout variance from blowing up.
    value_loss_scale: str = "none"
    value_loss_batch_var_floor: float = 1.0

    # Diagnostics. Each toggle is independent.
    #
    # ``compute_grad_diagnostics`` (default True): one extra forward + 3
    # partial backward passes per update to compute per-component (pg /
    # vf / ent) gradient norms on the actor and critic. ~+15-25%
    # wallclock per update on small networks.
    #
    # ``compute_ev_diagnostics`` (default False): re-evaluates the
    # post-update value head on the rollout to report EV pre/post and
    # within-episode terciles, plus rollout-distribution mean/std. ~+5%
    # wallclock per update.
    compute_grad_diagnostics: bool = True
    compute_ev_diagnostics: bool = False

    # Numerics
    seed: int = 42
    device: str = "auto"

    # Logging / checkpointing cadence (in updates).
    log_interval_updates: int = 1
    # Optional intra-update logging: 0 disables, N>0 prints one log line
    # every Nth minibatch inside the optimizer loop. Useful when the
    # interesting dynamics (KL spike, value-loss collapse, clip-fraction
    # blow-up) happen inside a single update and would otherwise be
    # averaged away in the per-update row.
    log_interval_minibatches: int = 0
    checkpoint_interval_updates: int = 10
    # Step-keyed snapshot cadence. Writes ``step_<N>_update_<U>.pt``
    # (and the matching ``policy_*``) on the first update whose
    # ``global_step`` crosses a multiple of this value. These snapshots
    # are never overwritten. Set to 0 to disable.
    checkpoint_interval_steps: int = 50_000

    def n_minibatches(self) -> int:
        return max(1, self.n_steps // self.batch_size)

    def total_updates(self) -> int:
        return max(1, self.total_timesteps // self.n_steps)


# ---------------------------------------------------------------------------
# Rollout buffer
# ---------------------------------------------------------------------------
class RolloutBuffer:
    """Fixed-size on-policy buffer for a single environment.

    Stores ``n_steps`` of ``(obs, action, log_prob, value, reward, done)``
    and computes GAE advantages + returns at the end of a rollout.
    """

    def __init__(self, n_steps: int, obs_dim: int):
        self.n_steps = n_steps
        self.obs_dim = obs_dim
        self.obs = np.zeros((n_steps, obs_dim), dtype=np.float32)
        self.actions = np.zeros(n_steps, dtype=np.int64)
        self.log_probs = np.zeros(n_steps, dtype=np.float32)
        self.values = np.zeros(n_steps, dtype=np.float32)
        self.rewards = np.zeros(n_steps, dtype=np.float32)
        self.dones = np.zeros(n_steps, dtype=np.float32)
        self.advantages = np.zeros(n_steps, dtype=np.float32)
        self.returns = np.zeros(n_steps, dtype=np.float32)
        self._step = 0

    def __len__(self) -> int:
        return self._step

    def reset(self) -> None:
        self._step = 0

    def add(self, obs, action, log_prob, value, reward, done) -> None:
        i = self._step
        self.obs[i] = obs
        self.actions[i] = action
        self.log_probs[i] = log_prob
        self.values[i] = value
        self.rewards[i] = reward
        self.dones[i] = float(done)
        self._step += 1

    def is_full(self) -> bool:
        return self._step >= self.n_steps

    def compute_gae(self, last_value, last_done, gamma, gae_lambda) -> None:
        n = self._step
        last_gae = 0.0
        for t in reversed(range(n)):
            if t == n - 1:
                next_nt = 1.0 - float(last_done)
                next_v = last_value
            else:
                next_nt = 1.0 - self.dones[t + 1]
                next_v = self.values[t + 1]
            delta = self.rewards[t] + gamma * next_v * next_nt - self.values[t]
            last_gae = delta + gamma * gae_lambda * next_nt * last_gae
            self.advantages[t] = last_gae
        self.returns[:n] = self.advantages[:n] + self.values[:n]

    def get_minibatches(self, batch_size: int):
        n = self._step
        idx = np.random.permutation(n)
        for start in range(0, n, batch_size):
            yield idx[start: start + batch_size]


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------
# Callbacks receive ``(phase, payload)``; ``payload`` always contains the
# trainer (``_trainer``) so a callback can introspect runtime state.
Callback = Callable[[str, dict[str, Any]], None]


class PPOTrainer:
    """Train a discrete-action :class:`MLPActorCritic` with clipped PPO."""

    def __init__(
        self,
        env: gym.Env,
        policy: MLPActorCritic,
        config: PPOConfig,
        writer: MetricsWriter | None = None,
        callbacks: list[Callback] | None = None,
    ):
        self.env = env
        self.config = config
        self.device = resolve_device(config.device)
        self.policy = policy.to(self.device)
        self.optimizer = optim.Adam(
            self.policy.parameters(), lr=config.learning_rate, eps=1e-5
        )
        self.writer = writer
        self.callbacks = callbacks or []

        if not isinstance(env.action_space, gym.spaces.Discrete):
            raise TypeError(
                f"PPOTrainer only supports Discrete action spaces, "
                f"got {type(env.action_space)}"
            )
        if not isinstance(env.observation_space, gym.spaces.Box):
            raise TypeError(
                "PPOTrainer expects a flat Box observation space "
                "(apply FlattenObservation). Got "
                f"{type(env.observation_space)}"
            )
        self.obs_dim = int(np.prod(env.observation_space.shape))
        self.n_actions = int(env.action_space.n)

        self.buffer = RolloutBuffer(config.n_steps, self.obs_dim)
        self.global_step = 0
        self.current_update = 0
        self.start_time = time.time()
        self._total_updates = config.total_updates()

        if config.value_loss_scale not in ("none", "running", "batch"):
            raise ValueError(
                f"PPOConfig.value_loss_scale must be one of "
                f"'none' | 'running' | 'batch'; got {config.value_loss_scale!r}"
            )
        # Welford accumulator only meaningful for the "running" mode.
        self.return_rms: RunningMeanStd | None = (
            RunningMeanStd() if config.value_loss_scale == "running" else None
        )

        logger.info(
            f"PPOTrainer: value_loss_scale={config.value_loss_scale!r} "
            f"(floor={config.value_loss_batch_var_floor}); "
            f"grad_diag={config.compute_grad_diagnostics}, "
            f"ev_diag={config.compute_ev_diagnostics}."
        )

        # Rolling per-episode bookkeeping for the in-rollout progress log.
        self._recent_returns: deque[float] = deque(maxlen=20)
        self._recent_lengths: deque[int] = deque(maxlen=20)
        self._episodes_seen = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def learn(self) -> dict[str, Any]:
        cfg = self.config
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)

        obs, _ = self.env.reset(seed=cfg.seed)
        obs = np.asarray(obs, dtype=np.float32)
        done = False
        update = 0

        while self.global_step < cfg.total_timesteps:
            update += 1
            self.current_update = update
            obs, done = self._collect_rollout(obs, done)
            metrics = self._update()

            elapsed = time.time() - self.start_time
            metrics["update"] = update
            metrics["global_step"] = self.global_step
            metrics["wall_time_s"] = elapsed
            metrics["steps_per_second"] = self.global_step / max(elapsed, 1e-6)
            metrics["mean_episode_return"] = (
                float(np.mean(self._recent_returns))
                if self._recent_returns else float("nan")
            )

            self._log_metrics(metrics)
            payload = {"_trainer": self, **metrics}
            for cb in self.callbacks:
                cb("post_update", payload)

        return {
            "global_step": self.global_step,
            "wall_time_s": time.time() - self.start_time,
        }

    # ------------------------------------------------------------------
    # Rollout collection
    # ------------------------------------------------------------------
    def _collect_rollout(self, obs: np.ndarray, done: bool) -> tuple[np.ndarray, bool]:
        cfg = self.config
        self.buffer.reset()
        self.policy.eval()
        rollout_start = time.time()

        for step_in_rollout in range(cfg.n_steps):
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            action_t, log_prob_t, value_t = self.policy.act(obs_t)
            action = int(action_t.item())

            next_obs, reward, terminated, truncated, info = self.env.step(action)
            self.buffer.add(
                obs=obs,
                action=action,
                log_prob=float(log_prob_t.item()),
                value=float(value_t.item()),
                reward=float(reward),
                done=done,  # done flag for the *current* step
            )

            d = bool(terminated or truncated)
            self.global_step += 1
            obs = np.asarray(next_obs, dtype=np.float32)
            done = d
            if d:
                ep = (info or {}).get("episode", {}) or {}
                ep_ret = float(ep.get("r", float("nan")))
                ep_len = int(ep.get("l", 0))
                reason = "terminated" if terminated else "truncated"
                self._recent_returns.append(ep_ret)
                self._recent_lengths.append(ep_len)

                sps = (step_in_rollout + 1) / max(time.time() - rollout_start, 1e-6)
                mean_ret = (
                    float(np.mean(self._recent_returns))
                    if self._recent_returns else float("nan")
                )
                logger.info(
                    f"ep={self._episodes_seen} step={self.global_step}/{cfg.total_timesteps} "
                    f"rollout={step_in_rollout + 1}/{cfg.n_steps} sps={sps:.1f} "
                    f"ep_len={ep_len} ep_ret={ep_ret:.2f} end={reason} "
                    f"mean_ret(last20)={mean_ret:.2f}"
                )
                self._episodes_seen += 1
                obs, _ = self.env.reset()
                obs = np.asarray(obs, dtype=np.float32)

        # Bootstrap value for the trailing state.
        with torch.no_grad():
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            _, _, last_value_t = self.policy.act(obs_t)
        self.buffer.compute_gae(
            float(last_value_t.item()), done, cfg.gamma, cfg.gae_lambda
        )

        for cb in self.callbacks:
            cb("rollout_end", {"_trainer": self, "global_step": self.global_step})

        return obs, done

    # ------------------------------------------------------------------
    # PPO update
    # ------------------------------------------------------------------
    def _value_loss_divisor(self, returns: np.ndarray) -> tuple[float, float]:
        """Resolve the variance divisor for ``value_loss_scale``.

        Returns ``(var_used, var_batch)`` so the caller can log both —
        ``var_batch`` is the raw per-rollout return variance, useful for
        spotting when the batch-mode floor is binding.
        """
        cfg = self.config
        batch_var = float(np.var(returns)) if returns.size else 0.0
        if cfg.value_loss_scale == "running":
            assert self.return_rms is not None
            self.return_rms.update(returns)
            return max(self.return_rms.var, 1e-8), batch_var
        if cfg.value_loss_scale == "batch":
            return max(batch_var, cfg.value_loss_batch_var_floor), batch_var
        return 1.0, batch_var

    def _update(self) -> dict[str, float]:
        cfg = self.config
        self.policy.train()

        if cfg.anneal_lr:
            frac = max(0.0, 1.0 - self.global_step / max(1, cfg.total_timesteps))
            new_lr = cfg.learning_rate * frac
            for g in self.optimizer.param_groups:
                g["lr"] = new_lr

        n = len(self.buffer)
        b_obs = torch.as_tensor(self.buffer.obs[:n], dtype=torch.float32)
        b_actions = torch.as_tensor(self.buffer.actions[:n], dtype=torch.long)
        b_log_probs = torch.as_tensor(self.buffer.log_probs[:n], dtype=torch.float32)
        b_values = torch.as_tensor(self.buffer.values[:n], dtype=torch.float32)
        b_advantages = torch.as_tensor(self.buffer.advantages[:n], dtype=torch.float32)
        b_returns = torch.as_tensor(self.buffer.returns[:n], dtype=torch.float32)

        if cfg.norm_advantages:
            b_advantages = (b_advantages - b_advantages.mean()) / (b_advantages.std() + 1e-8)

        var_used, var_batch = self._value_loss_divisor(self.buffer.returns[:n])
        return_var_t = torch.tensor(var_used, dtype=torch.float32, device=self.device)

        grad_diag = (
            self._gradient_diagnostics(
                b_obs, b_actions, b_log_probs, b_advantages, b_returns, b_values,
                return_var_t,
            )
            if cfg.compute_grad_diagnostics else {}
        )

        pg_losses, v_losses, v_losses_scaled, entropies = [], [], [], []
        approx_kls, clipfracs, pre_clip_norms = [], [], []
        early_stopped = False
        mb_step = 0

        for epoch in range(cfg.n_epochs):
            for mb_idx in self.buffer.get_minibatches(cfg.batch_size):
                mb_obs = b_obs[mb_idx].to(self.device, non_blocking=True)
                mb_actions = b_actions[mb_idx].to(self.device, non_blocking=True)
                mb_old_logp = b_log_probs[mb_idx].to(self.device, non_blocking=True)
                mb_advantages = b_advantages[mb_idx].to(self.device, non_blocking=True)
                mb_returns = b_returns[mb_idx].to(self.device, non_blocking=True)
                mb_old_values = b_values[mb_idx].to(self.device, non_blocking=True)

                new_logp, entropy, new_value = self.policy.evaluate_actions(
                    mb_obs, mb_actions
                )
                log_ratio = new_logp - mb_old_logp
                ratio = log_ratio.exp()

                # PPO clipped surrogate
                surr1 = ratio * mb_advantages
                surr2 = torch.clamp(
                    ratio, 1.0 - cfg.clip_range, 1.0 + cfg.clip_range
                ) * mb_advantages
                pg_loss = -torch.min(surr1, surr2).mean()

                # Value loss (optionally clipped vs. old values)
                if cfg.clip_range_vf is not None:
                    v_clipped = mb_old_values + torch.clamp(
                        new_value - mb_old_values,
                        -cfg.clip_range_vf, cfg.clip_range_vf,
                    )
                    v_unc = (new_value - mb_returns).pow(2)
                    v_clp = (v_clipped - mb_returns).pow(2)
                    v_loss_raw = 0.5 * torch.max(v_unc, v_clp).mean()
                else:
                    v_loss_raw = 0.5 * (new_value - mb_returns).pow(2).mean()
                v_loss = v_loss_raw / return_var_t

                ent_loss = -entropy.mean()
                loss = pg_loss + cfg.vf_coef * v_loss + cfg.ent_coef * ent_loss

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                total_norm_t = nn.utils.clip_grad_norm_(
                    self.policy.parameters(), cfg.max_grad_norm
                )
                pre_clip_norms.append(float(total_norm_t))
                self.optimizer.step()

                with torch.no_grad():
                    # http://joschu.net/blog/kl-approx.html (k3)
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()
                    clipfrac = ((ratio - 1.0).abs() > cfg.clip_range).float().mean()

                pg_losses.append(pg_loss.item())
                v_losses.append(v_loss_raw.item())
                v_losses_scaled.append(v_loss.item())
                entropies.append(float(entropy.mean().item()))
                approx_kls.append(approx_kl.item())
                clipfracs.append(clipfrac.item())
                mb_step += 1

                if (
                    cfg.log_interval_minibatches > 0
                    and mb_step % cfg.log_interval_minibatches == 0
                ):
                    logger.info(
                        f"  [u={self.current_update} ep={epoch + 1}/{cfg.n_epochs} "
                        f"mb={mb_step}] "
                        f"pg={pg_loss.item():+.4f} v={v_loss_raw.item():.4f} "
                        f"v_scaled={v_loss.item():.4f} "
                        f"ent={float(entropy.mean().item()):.3f} "
                        f"kl={approx_kl.item():.4f} "
                        f"clipfrac={clipfrac.item():.3f} "
                        f"|grad|={float(total_norm_t):.3e}"
                    )

            if cfg.target_kl is not None and approx_kls and approx_kls[-1] > cfg.target_kl:
                logger.debug(
                    f"Early stop at epoch {epoch + 1}/{cfg.n_epochs} "
                    f"approx_kl={approx_kls[-1]:.4f} > target_kl={cfg.target_kl}"
                )
                early_stopped = True
                break

        # ----- Headline metrics (always written) --------------------------
        out: dict[str, float] = {
            "policy_loss":   float(np.mean(pg_losses)) if pg_losses else 0.0,
            "value_loss":    float(np.mean(v_losses)) if v_losses else 0.0,
            "value_loss_scaled": (
                float(np.mean(v_losses_scaled)) if v_losses_scaled else 0.0
            ),
            "entropy":       float(np.mean(entropies)) if entropies else 0.0,
            "approx_kl":     float(np.mean(approx_kls)) if approx_kls else 0.0,
            "clip_fraction": float(np.mean(clipfracs)) if clipfracs else 0.0,
            "learning_rate": float(self.optimizer.param_groups[0]["lr"]),
            "early_stopped": float(early_stopped),
            # Always-on gradient clipping observability (free; computed in
            # the optimizer loop from ``clip_grad_norm_``'s return value).
            "grad_norm_pre_clip_mean": (
                float(np.mean(pre_clip_norms)) if pre_clip_norms else 0.0
            ),
            "grad_norm_pre_clip_max": (
                float(np.max(pre_clip_norms)) if pre_clip_norms else 0.0
            ),
            "clip_fired_fraction": (
                float(np.mean([x > cfg.max_grad_norm for x in pre_clip_norms]))
                if pre_clip_norms else 0.0
            ),
            "max_grad_norm": float(cfg.max_grad_norm),
            # Value-loss scaling diagnostics
            "return_var_used_for_scale": float(var_used),
            "return_var_batch": float(var_batch),
        }
        out.update(grad_diag)

        # ----- Pre-update EV (always; free) -------------------------------
        out["explained_variance"] = explained_variance(
            self.buffer.returns[:n], self.buffer.values[:n]
        )

        # ----- Optional EV diagnostics (post-update + terciles + dist) ----
        if cfg.compute_ev_diagnostics:
            y_true = self.buffer.returns[:n].astype(np.float64)
            y_old = self.buffer.values[:n].astype(np.float64)
            y_new = post_update_values(
                self.policy, b_obs, device=self.device,
                chunk=max(cfg.batch_size, 256),
            ).astype(np.float64)
            out.update(
                ev_diagnostics(
                    returns=y_true, values_pre=y_old, values_post=y_new,
                    dones=self.buffer.dones[:n],
                )
            )
            out.update(
                rollout_stats(
                    values=y_old, returns=y_true,
                    advantages=self.buffer.advantages[:n],
                    rewards=self.buffer.rewards[:n],
                )
            )

        return out

    # ------------------------------------------------------------------
    # Gradient diagnostics (thin wrapper over src.diagnostics)
    # ------------------------------------------------------------------
    def _gradient_diagnostics(
        self,
        b_obs, b_actions, b_log_probs, b_advantages, b_returns, b_values,
        return_var_t: torch.Tensor,
    ) -> dict[str, float]:
        """One-shot gradient diagnostics on a fresh minibatch.

        Computed BEFORE the optimization loop so the numbers reflect the
        state of the network entering this update (uncontaminated by the
        in-loop steps). Builds the same three loss components used by
        the optimizer (with identical coefficients) and reports per-
        component gradient norms on the actor and critic params.
        """
        cfg = self.config
        n = len(self.buffer)
        if n == 0:
            return {}
        size = min(cfg.batch_size, n)
        idx = np.random.choice(n, size=size, replace=False)

        mb_obs = b_obs[idx].to(self.device, non_blocking=True)
        mb_actions = b_actions[idx].to(self.device, non_blocking=True)
        mb_old_logp = b_log_probs[idx].to(self.device, non_blocking=True)
        mb_advantages = b_advantages[idx].to(self.device, non_blocking=True)
        mb_returns = b_returns[idx].to(self.device, non_blocking=True)
        mb_old_values = b_values[idx].to(self.device, non_blocking=True)

        was_training = self.policy.training
        self.policy.train()
        try:
            new_logp, entropy, new_value = self.policy.evaluate_actions(
                mb_obs, mb_actions
            )
            log_ratio = new_logp - mb_old_logp
            ratio = log_ratio.exp()
            surr1 = ratio * mb_advantages
            surr2 = torch.clamp(
                ratio, 1.0 - cfg.clip_range, 1.0 + cfg.clip_range
            ) * mb_advantages
            pg_loss = -torch.min(surr1, surr2).mean()

            if cfg.clip_range_vf is not None:
                v_clipped = mb_old_values + torch.clamp(
                    new_value - mb_old_values,
                    -cfg.clip_range_vf, cfg.clip_range_vf,
                )
                v_unc = (new_value - mb_returns).pow(2)
                v_clp = (v_clipped - mb_returns).pow(2)
                v_loss_raw = 0.5 * torch.max(v_unc, v_clp).mean()
            else:
                v_loss_raw = 0.5 * (new_value - mb_returns).pow(2).mean()
            v_loss = v_loss_raw / return_var_t
            ent_loss = -entropy.mean()

            return gradient_diagnostics(
                self.policy,
                pg_loss=pg_loss, v_loss=v_loss, ent_loss=ent_loss,
                vf_coef=cfg.vf_coef, ent_coef=cfg.ent_coef,
            )
        finally:
            self.policy.train(was_training)

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------
    def _log_metrics(self, m: dict[str, float]) -> None:
        cfg = self.config
        update = int(m["update"])

        # ----- Tracker scalars --------------------------------------------
        if self.writer is not None and (update % cfg.log_interval_updates == 0):
            for k, v in m.items():
                if k in ("update", "global_step"):
                    continue
                if isinstance(v, float) and (v != v):  # skip NaN
                    continue
                tag = "perf" if k in ("steps_per_second", "wall_time_s") else "ppo"
                self.writer.add_scalar(f"{tag}/{k}", v, self.global_step)
            self.writer.add_scalar("perf/update", update, self.global_step)

        # ----- Console line -----------------------------------------------
        if update % cfg.log_interval_updates != 0:
            return

        parts = [
            f"update={update}/{self._total_updates}",
            f"step={self.global_step}/{cfg.total_timesteps}",
            f"sps={m['steps_per_second']:.1f}",
            f"pg={m['policy_loss']:.4f}",
            f"v={m['value_loss']:.4f}",
            f"ent={m['entropy']:.4f}",
            f"kl={m['approx_kl']:.4f}",
            f"clipfrac={m['clip_fraction']:.3f}",
            f"ev={m['explained_variance']:.3f}",
            f"lr={m['learning_rate']:.2e}",
        ]
        if cfg.value_loss_scale != "none":
            parts.append(f"ret_std={math.sqrt(m['return_var_used_for_scale']):.2f}")
        if cfg.compute_ev_diagnostics:
            parts.append(f"d_ev={m.get('ev_delta', float('nan')):+.3f}")
            parts.append(
                "ev[early/mid/late]="
                f"{m.get('ev_ep_early', float('nan')):.2f}/"
                f"{m.get('ev_ep_mid', float('nan')):.2f}/"
                f"{m.get('ev_ep_late', float('nan')):.2f}"
            )
        logger.info(" ".join(parts))

        # Gradient clipping summary (cheap, recorded every minibatch).
        logger.info(
            f"     clip: pre_norm_mean={m['grad_norm_pre_clip_mean']:.3e} "
            f"max={m['grad_norm_pre_clip_max']:.3e} "
            f"fired={100.0 * m['clip_fired_fraction']:.1f}% "
            f"max_grad_norm={m['max_grad_norm']:.2f}"
        )

        if cfg.compute_grad_diagnostics and "actor_grad_norm" in m:
            logger.info(
                f"     grad: actor={m['actor_grad_norm']:.3e} "
                f"(pg={m['pg_grad_norm']:.3e} ent={m['ent_grad_norm']:.3e})  "
                f"critic={m['critic_grad_norm']:.3e} "
                f"(vf={m['vf_grad_norm']:.3e})  "
                f"full={m['full_grad_norm']:.3e}"
            )

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------
    def state_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "global_step": self.global_step,
            "config": asdict(self.config),
            "return_rms": (
                self.return_rms.state_dict() if self.return_rms is not None else None
            ),
        }

    def load_state_dict(
        self,
        state: dict[str, Any],
        *,
        warm_start: bool = False,
    ) -> None:
        """Restore trainer state from a checkpoint.

        Accepts either a full state dict (``last.pt``/``best.pt``) or a
        bare policy state dict (``policy_only.pt``). Bare states are
        only legal in warm-start mode.

        * ``warm_start=False`` — load policy, optimizer, ``global_step``.
        * ``warm_start=True`` — load only policy weights; optimizer and
          LR schedule restart from scratch.
        """
        is_full_state = isinstance(state, dict) and "policy" in state
        if not is_full_state and not warm_start:
            raise ValueError(
                "Cannot full-resume from a bare policy state dict "
                "(policy_only.pt). Use --resume-mode warm or load last.pt."
            )
        policy_state = state["policy"] if is_full_state else state
        self.policy.load_state_dict(policy_state)
        if not is_full_state:
            logger.info(
                "Resume: WARM — loaded bare policy state dict. "
                "Optimizer, global_step, return-RMS, and LR schedule reset."
            )
            self.global_step = 0
            if self.return_rms is not None:
                self.return_rms = RunningMeanStd()
            return

        if warm_start:
            logger.info(
                "Resume: WARM — loaded policy weights only. "
                "Optimizer, global_step, return-RMS, and LR schedule reset."
            )
            self.global_step = 0
            if self.return_rms is not None:
                self.return_rms = RunningMeanStd()
            return

        if "optimizer" in state:
            self.optimizer.load_state_dict(state["optimizer"])
        else:
            logger.warning(
                "Full resume but no 'optimizer' in checkpoint; re-init. "
                "Adam moments lost."
            )
        self.global_step = int(state.get("global_step", 0))
        if self.return_rms is not None and state.get("return_rms") is not None:
            self.return_rms.load_state_dict(state["return_rms"])
            logger.info(
                f"Restored return_rms (mean={self.return_rms.mean:.2f}, "
                f"std={self.return_rms.std:.2f}, count={self.return_rms.count:.0f})."
            )
        logger.info(
            f"Resume: FULL — restored policy, optimizer, global_step={self.global_step}."
        )


# ---------------------------------------------------------------------------
# Default callbacks
# ---------------------------------------------------------------------------
# Reserved schema columns — always at the front of the CSV in this order.
# Anything else is appended in first-row order, so toggling diagnostics
# on or off only changes the trailing columns.
_HEADLINE_COLUMNS: tuple[str, ...] = (
    "update",
    "global_step",
    "wall_time_s",
    "steps_per_second",
    "mean_episode_return",
    "policy_loss",
    "value_loss",
    "value_loss_scaled",
    "entropy",
    "approx_kl",
    "clip_fraction",
    "explained_variance",
    "learning_rate",
    "early_stopped",
)


@dataclass
class UpdateMetricsCallback:
    """Append one row per PPO update to ``<run_dir>/update_metrics.csv``.

    Columns are derived from the first row's keys instead of being
    hard-coded so the schema follows the metrics that ``PPOTrainer``
    actually produces. ``_HEADLINE_COLUMNS`` is written first when those
    keys exist; everything else is appended in encounter order.
    """

    output_path: str | Path
    _path: Path = field(init=False)
    _columns: tuple[str, ...] | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        self._path = Path(self.output_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)

    def _columns_for(self, payload: dict[str, Any]) -> tuple[str, ...]:
        keys = [k for k in payload if not k.startswith("_")]
        front = [c for c in _HEADLINE_COLUMNS if c in keys]
        rest = [k for k in keys if k not in front]
        return tuple(front + rest)

    def __call__(self, phase: str, payload: dict[str, Any]) -> None:
        if phase != "post_update":
            return
        if self._columns is None:
            self._columns = self._columns_for(payload)
            with self._path.open("w", newline="") as f:
                csv.writer(f).writerow(self._columns)
        with self._path.open("a", newline="") as f:
            csv.writer(f).writerow([payload.get(c, "") for c in self._columns])


@dataclass
class CheckpointCallback:
    """Periodic checkpointer.

    * ``last.pt`` — full trainer state. Written every ``interval_updates``
      AND on the final update of the run.
    * ``best.pt`` — full trainer state at the update with the best
      ``metric`` (default: ``mean_episode_return``).
    * ``policy_only.pt`` — bare policy state dict, rewritten in lockstep
      with ``last.pt`` so eval always has a ready-to-load checkpoint.
    * ``step_<step>_update_<update>.pt`` (+ ``policy_*``) — step-keyed
      snapshots after crossing each ``step_interval`` boundary. Never
      overwritten, so earlier checkpoints stay available for replay.
    """

    trainer: PPOTrainer
    output_dir: str
    interval_updates: int = 10
    step_interval: int = 50_000
    metric: str = "mean_episode_return"
    higher_is_better: bool = True

    _best: float = field(default=float("-inf"), init=False)
    _next_step_checkpoint: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if self.step_interval and self.step_interval > 0:
            current_step = int(getattr(self.trainer, "global_step", 0))
            self._next_step_checkpoint = (
                (current_step // self.step_interval) + 1
            ) * self.step_interval

    def __call__(self, phase: str, payload: dict[str, Any]) -> None:
        if phase != "post_update":
            return
        update = int(payload["update"])
        global_step = int(payload.get("global_step", 0))
        cfg = self.trainer.config
        is_last = global_step >= cfg.total_timesteps
        on_interval = (update % self.interval_updates == 0)
        history_due = (
            self.step_interval and self.step_interval > 0
            and global_step >= self._next_step_checkpoint
        )

        if not (on_interval or is_last or history_due):
            return
        os.makedirs(self.output_dir, exist_ok=True)

        trainer_state = self.trainer.state_dict()
        policy_state = self.trainer.policy.state_dict()

        last_path = os.path.join(self.output_dir, "last.pt")
        policy_only_path = os.path.join(self.output_dir, "policy_only.pt")
        torch.save(trainer_state, last_path)
        torch.save(policy_state, policy_only_path)

        if history_due:
            stem = f"step_{global_step:09d}_update_{update:06d}"
            torch.save(trainer_state, os.path.join(self.output_dir, f"{stem}.pt"))
            torch.save(policy_state, os.path.join(self.output_dir, f"policy_{stem}.pt"))
            while self._next_step_checkpoint <= global_step:
                self._next_step_checkpoint += self.step_interval

        m = float(payload.get(self.metric, float("-inf")))
        if m != m:  # skip NaN
            return
        is_better = m > self._best if self.higher_is_better else m < self._best
        if is_better:
            self._best = m
            torch.save(trainer_state, os.path.join(self.output_dir, "best.pt"))
