"""Optional PPO diagnostics: gradient norms and explained-variance.

Each diagnostic family is gated by its own flag in
:class:`src.ppo.PPOConfig`:

* ``compute_grad_diagnostics`` (default ``True``) — per-component
  gradient norms on the actor and critic. Costs one extra forward and
  three partial backward passes per update.
* ``compute_ev_diagnostics`` (default ``False``) — pre/post-update EV
  + within-episode terciles + rollout distribution stats. Costs one
  extra forward pass over the rollout.

The helpers below are pure functions of the data passed in: they never
mutate the policy, optimizer, or ``.grad`` attributes.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Gradient diagnostics
# ---------------------------------------------------------------------------
def _grad_norm(
    loss: torch.Tensor,
    params: list[nn.Parameter],
    *,
    retain_graph: bool = True,
) -> float:
    """L2 norm of ``grad(loss, params)`` via ``autograd.grad``.

    Uses ``allow_unused=True`` because not every loss touches every
    parameter (``pg_loss`` doesn't reach the critic, etc.). Returns 0
    when the loss has no gradient path to any parameter — that's the
    expected, correct behaviour, not a bug.
    """
    if not params or not loss.requires_grad:
        return 0.0
    grads = torch.autograd.grad(
        loss, params, retain_graph=retain_graph, allow_unused=True
    )
    sq = [g.detach().pow(2).sum() for g in grads if g is not None]
    if not sq:
        return 0.0
    return float(torch.sqrt(sum(sq)).item())


def gradient_diagnostics(
    policy,
    *,
    pg_loss: torch.Tensor,
    v_loss: torch.Tensor,
    ent_loss: torch.Tensor,
    vf_coef: float,
    ent_coef: float,
) -> dict[str, float]:
    """Per-loss-component gradient norms on the actor and critic.

    All numbers include the optimizer's coefficient (``vf_coef``,
    ``ent_coef``) so they're directly comparable to each other and to
    the pre-clip total gradient norm reported during the optimization
    loop.

    Returned keys (all floats):

    * ``actor_grad_norm`` — ``||grad(pg_loss + ent_coef*ent_loss, actor)||``
    * ``critic_grad_norm`` — ``||grad(vf_coef*v_loss, critic)||``
    * ``full_grad_norm`` — Pythagorean combination of the two (the actor
      and critic parameter sets are disjoint, so this equals the L2 norm
      over the full network on this minibatch).
    * ``pg_grad_norm`` — ``||grad(pg_loss, actor)||``
    * ``vf_grad_norm`` — ``||grad(vf_coef*v_loss, critic)||`` (same as
      ``critic_grad_norm``, kept for symmetry with the loss-component view).
    * ``ent_grad_norm`` — ``||grad(ent_coef*ent_loss, actor)||``
    """
    actor_params = policy.actor_params
    critic_params = policy.critic_params

    pg = _grad_norm(pg_loss, actor_params)
    ent = _grad_norm(ent_coef * ent_loss, actor_params)
    vf = _grad_norm(vf_coef * v_loss, critic_params)
    actor_total = _grad_norm(pg_loss + ent_coef * ent_loss, actor_params)
    # critic_total is exactly vf for the separate-MLP architecture (no
    # other loss flows into critic params), but we compute it explicitly
    # so it stays correct if a subclass adds another value-side term.
    critic_total = _grad_norm(vf_coef * v_loss, critic_params, retain_graph=False)
    full = math.sqrt(actor_total ** 2 + critic_total ** 2)

    return {
        "actor_grad_norm": actor_total,
        "critic_grad_norm": critic_total,
        "full_grad_norm": full,
        "pg_grad_norm": pg,
        "vf_grad_norm": vf,
        "ent_grad_norm": ent,
    }


# ---------------------------------------------------------------------------
# Explained variance + per-rollout distribution stats
# ---------------------------------------------------------------------------
def explained_variance(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """``1 - Var(y_true - y_pred) / Var(y_true)``.

    Returns NaN when ``Var(y_true) == 0`` (degenerate bucket; no
    fittable structure). NaN is preferable to a fabricated 0/1 because
    downstream plots can drop NaN cleanly.
    """
    yt = np.asarray(y_true).ravel().astype(np.float64)
    yp = np.asarray(y_pred).ravel().astype(np.float64)
    if yt.size == 0:
        return float("nan")
    var_y = yt.var()
    if var_y == 0.0:
        return float("nan")
    return float(1.0 - ((yt - yp).var() / var_y))


def _step_in_episode(dones: np.ndarray) -> np.ndarray:
    """Per-step "steps elapsed since the start of the current episode".

    ``dones[t] == True`` marks the first step of a fresh episode.
    """
    n = dones.shape[0]
    out = np.zeros(n, dtype=np.int64)
    for t in range(1, n):
        out[t] = 0 if dones[t] else out[t - 1] + 1
    return out


def ev_diagnostics(
    *,
    returns: np.ndarray,
    values_pre: np.ndarray,
    values_post: np.ndarray,
    dones: np.ndarray,
) -> dict[str, float]:
    """EV pre/post-update, the delta, and within-episode-position terciles.

    Returned keys:

    * ``ev_pre_update`` — EV using the rollout-time value snapshot
      (``values_pre``). Equivalent to CleanRL's standard ``explained_variance``.
    * ``ev_post_update`` — EV using the post-update value head re-evaluated
      on the rollout (optimistic — we just trained on this data — but the
      DELTA is informative).
    * ``ev_delta`` — ``ev_post_update - ev_pre_update``. Clean "is the
      critic learning per-update" signal.
    * ``ev_ep_early`` / ``ev_ep_mid`` / ``ev_ep_late`` — EV bucketed by
      within-episode-step tercile. Tells you whether the value head can
      resolve episode-position structure.
    """
    ev_pre = explained_variance(returns, values_pre)
    ev_post = explained_variance(returns, values_post)
    delta = (
        ev_post - ev_pre
        if not (math.isnan(ev_pre) or math.isnan(ev_post))
        else float("nan")
    )

    sie = _step_in_episode(dones)
    if sie.size > 0 and sie.max() > 0:
        q1, q2 = np.quantile(sie, [1.0 / 3.0, 2.0 / 3.0])
    else:
        q1 = q2 = 0
    mask_early = sie <= q1
    mask_mid = (sie > q1) & (sie <= q2)
    mask_late = sie > q2

    return {
        "ev_pre_update": float(ev_pre),
        "ev_post_update": float(ev_post),
        "ev_delta": float(delta),
        "ev_ep_early": explained_variance(returns[mask_early], values_pre[mask_early]),
        "ev_ep_mid":   explained_variance(returns[mask_mid],   values_pre[mask_mid]),
        "ev_ep_late":  explained_variance(returns[mask_late],  values_pre[mask_late]),
    }


def rollout_stats(
    *,
    values: np.ndarray,
    returns: np.ndarray,
    advantages: np.ndarray,
    rewards: np.ndarray,
) -> dict[str, float]:
    """Mean + std for the headline rollout distributions.

    Kept deliberately minimal (mean / std only): min/max/var are easily
    recomputed from the raw CSV when needed, and dropping them keeps the
    update_metrics.csv schema readable.
    """

    def ms(a: np.ndarray) -> tuple[float, float]:
        a = np.asarray(a).ravel()
        if a.size == 0:
            return 0.0, 0.0
        return float(a.mean()), float(a.std())

    vm, vs = ms(values)
    rm, rs = ms(returns)
    am, ast = ms(advantages)
    rwm, rws = ms(rewards)
    return {
        "values_mean": vm, "values_std": vs,
        "returns_mean": rm, "returns_std": rs,
        "advantages_mean": am, "advantages_std": ast,
        "rewards_mean": rwm, "rewards_std": rws,
    }


# ---------------------------------------------------------------------------
# Generic helpers shared with PPO update
# ---------------------------------------------------------------------------
def post_update_values(
    policy,
    obs: torch.Tensor,
    *,
    device: torch.device,
    chunk: int = 256,
) -> np.ndarray:
    """Re-evaluate the (now-updated) value head on the rollout buffer.

    Chunked so we don't hold the whole buffer on the GPU. Used by the EV
    diagnostics path and nowhere else.
    """
    was_training = policy.training
    policy.eval()
    chunks: list[np.ndarray] = []
    try:
        with torch.no_grad():
            for i in range(0, obs.shape[0], chunk):
                ob = obs[i:i + chunk].to(device, non_blocking=True)
                _logits, v = policy.forward(ob)
                chunks.append(v.detach().cpu().numpy())
    finally:
        policy.train(was_training)
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32, copy=False)


__all__ = [
    "explained_variance",
    "gradient_diagnostics",
    "ev_diagnostics",
    "rollout_stats",
    "post_update_values",
]
