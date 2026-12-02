from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical


def _layer_init(layer: nn.Linear, std: float = np.sqrt(2.0), bias_const: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class RunningMeanStd:
    """Welford online mean/variance tracker for observation normalization."""

    def __init__(self, shape: tuple[int, ...], eps: float = 1e-4):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = float(eps)

    def update(self, x: np.ndarray) -> None:
        batch_mean = np.mean(x, axis=0, dtype=np.float64)
        batch_var = np.var(x, axis=0, dtype=np.float64)
        batch_count = x.shape[0]
        if batch_count == 0:
            return
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + np.square(delta) * self.count * batch_count / tot_count
        self.mean = new_mean
        self.var = m2 / tot_count
        self.count = tot_count

    def normalize(self, x: np.ndarray, clip: float = 10.0) -> np.ndarray:
        norm = (x - self.mean) / np.sqrt(self.var + 1e-8)
        return np.clip(norm, -clip, clip).astype(np.float32)

    def state_dict(self) -> dict[str, object]:
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load_state_dict(self, state: dict[str, object]) -> None:
        self.mean = np.asarray(state["mean"], dtype=np.float64)
        self.var = np.asarray(state["var"], dtype=np.float64)
        self.count = float(state["count"])


def _make_activation(name: str) -> nn.Module:
    if name == "silu":
        return nn.SiLU()
    if name == "tanh":
        return nn.Tanh()
    raise ValueError(f"Unsupported activation: {name}")


def _build_mlp(
    in_dim: int,
    hidden_dim: int,
    out_dim: int,
    out_std: float,
    use_layer_norm: bool,
    activation: str,
) -> nn.Sequential:
    layers: list[nn.Module] = [_layer_init(nn.Linear(in_dim, hidden_dim))]
    if use_layer_norm:
        layers.append(nn.LayerNorm(hidden_dim))
    layers.append(_make_activation(activation))
    layers.append(_layer_init(nn.Linear(hidden_dim, hidden_dim)))
    if use_layer_norm:
        layers.append(nn.LayerNorm(hidden_dim))
    layers.append(_make_activation(activation))
    layers.append(_layer_init(nn.Linear(hidden_dim, out_dim), std=out_std))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        num_actions: int,
        hidden_dim: int = 256,
        use_layer_norm: bool = False,
        activation: str = "tanh",
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.hidden_dim = hidden_dim
        self.use_layer_norm = use_layer_norm
        self.activation = activation

        self.actor = _build_mlp(
            obs_dim, hidden_dim, num_actions, out_std=0.01,
            use_layer_norm=use_layer_norm, activation=activation,
        )
        self.critic = _build_mlp(
            obs_dim, hidden_dim, 1, out_std=1.0,
            use_layer_norm=use_layer_norm, activation=activation,
        )

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(x).squeeze(-1)

    def get_action_and_value(
        self, x: torch.Tensor, action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.actor(x)
        dist = Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), self.critic(x).squeeze(-1)

    def get_greedy_action(self, x: torch.Tensor) -> torch.Tensor:
        return torch.argmax(self.actor(x), dim=-1)
