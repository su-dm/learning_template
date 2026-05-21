"""Agents for training smoke tests, evaluation, and demos."""

from __future__ import annotations

import abc
from typing import Any

import torch
import torch.nn as nn

from src.networks import build_actor_critic


class Agent(nn.Module, abc.ABC):
    def __init__(self, name: str):
        super().__init__()
        self.name = name

    @abc.abstractmethod
    def get_action(self, x: torch.Tensor) -> Any:
        raise NotImplementedError


class RandomAgent(Agent):
    def __init__(self, environment, name: str = "random"):
        super().__init__(name=name)
        self.action_space = environment.action_space

    def get_action(self, x: torch.Tensor) -> Any:
        return self.action_space.sample()


class PPOAgent(Agent):
    """Wraps an actor-critic for eval / demo (discrete actions)."""

    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        *,
        hidden_sizes: tuple[int, ...] = (64, 64),
        name: str = "ppo",
        deterministic: bool = True,
    ):
        super().__init__(name=name)
        self.policy = build_actor_critic(
            obs_dim=obs_dim,
            n_actions=n_actions,
            hidden_sizes=hidden_sizes,
        )
        self.deterministic = deterministic

    @torch.no_grad()
    def get_action(self, x: torch.Tensor) -> int:
        action, _, _ = self.policy.act(x.float(), deterministic=self.deterministic)
        return int(action.item())

    def save(self, path: str) -> None:
        torch.save({"policy": self.policy.state_dict(), "name": self.name}, path)

    @classmethod
    def load(
        cls,
        path: str,
        obs_dim: int,
        n_actions: int,
        *,
        hidden_sizes: tuple[int, ...] = (64, 64),
        name: str = "ppo",
        map_location: str | torch.device = "cpu",
        deterministic: bool = True,
    ) -> PPOAgent:
        agent = cls(
            obs_dim=obs_dim,
            n_actions=n_actions,
            hidden_sizes=hidden_sizes,
            name=name,
            deterministic=deterministic,
        )
        ckpt = torch.load(path, map_location=map_location, weights_only=False)
        state = ckpt["policy"] if isinstance(ckpt, dict) and "policy" in ckpt else ckpt
        agent.policy.load_state_dict(state)
        return agent
