"""Actor-critic network for discrete PPO on flat observations.

Two independent MLPs (one actor, one critic) with no parameter sharing.
For different actor / critic widths or a non-MLP encoder, subclass
:class:`MLPActorCritic` (or write your own) and expose the same surface
the trainer uses: ``forward`` / ``act`` / ``evaluate_actions`` plus the
``actor_params`` / ``critic_params`` properties.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Categorical


def _init_linear(layer: nn.Linear, std: float = 1.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=std)
    nn.init.constant_(layer.bias, 0.0)
    return layer


def _make_mlp(in_dim: int, hidden_sizes: tuple[int, ...]) -> tuple[nn.Sequential, int]:
    layers: list[nn.Module] = []
    prev = in_dim
    for h in hidden_sizes:
        layers.append(_init_linear(nn.Linear(prev, h)))
        layers.append(nn.Tanh())
        prev = h
    return nn.Sequential(*layers), prev


class MLPActorCritic(nn.Module):
    """Independent actor and critic MLPs for discrete actions."""

    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        hidden_sizes: tuple[int, ...] = (64, 64),
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        hidden_sizes = tuple(hidden_sizes)
        self.actor_mlp, actor_out = _make_mlp(obs_dim, hidden_sizes)
        self.critic_mlp, critic_out = _make_mlp(obs_dim, hidden_sizes)
        self.policy_head = _init_linear(nn.Linear(actor_out, n_actions), std=0.01)
        self.value_head = _init_linear(nn.Linear(critic_out, 1), std=1.0)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.policy_head(self.actor_mlp(obs))
        value = self.value_head(self.critic_mlp(obs)).squeeze(-1)
        return logits, value

    @torch.no_grad()
    def act(
        self, obs: torch.Tensor, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value = self.forward(obs)
        dist = Categorical(logits=logits)
        action = torch.argmax(logits, dim=-1) if deterministic else dist.sample()
        return action, dist.log_prob(action), value

    def evaluate_actions(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value = self.forward(obs)
        dist = Categorical(logits=logits)
        return dist.log_prob(actions), dist.entropy(), value

    @property
    def actor_params(self) -> list[nn.Parameter]:
        """Parameters on the policy path (actor MLP + policy head)."""
        return [
            p for m in (self.actor_mlp, self.policy_head)
            for p in m.parameters() if p.requires_grad
        ]

    @property
    def critic_params(self) -> list[nn.Parameter]:
        """Parameters on the value path (critic MLP + value head)."""
        return [
            p for m in (self.critic_mlp, self.value_head)
            for p in m.parameters() if p.requires_grad
        ]


def build_actor_critic(
    obs_dim: int,
    n_actions: int,
    *,
    hidden_sizes: tuple[int, ...] = (64, 64),
) -> MLPActorCritic:
    return MLPActorCritic(
        obs_dim=obs_dim,
        n_actions=n_actions,
        hidden_sizes=tuple(hidden_sizes),
    )
