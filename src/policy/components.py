"""Building blocks for the policy networks.

This module contains shared neural network components used by both the actor and
critic networks, as well as helper utilities such as orthogonal initialization.
"""

import logging
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


def _orthogonal_init(module: nn.Module, gain: float) -> nn.Module:
    """Apply orthogonal initialization with the given gain to a Linear layer."""
    nn.init.orthogonal_(module.weight, gain=gain)
    nn.init.constant_(module.bias, 0.0)
    return module


class ObsEncoder(nn.Module):
    """Encode a single agent's observation vector into a latent representation."""

    def __init__(self, obs_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.fc1 = _orthogonal_init(nn.Linear(obs_dim, hidden_dim),    gain=2 ** 0.5)
        self.fc2 = _orthogonal_init(nn.Linear(hidden_dim, hidden_dim), gain=2 ** 0.5)
        logger.debug("ObsEncoder | obs_dim=%d hidden_dim=%d", obs_dim, hidden_dim)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        # obs: [B, obs_dim]
        x = torch.tanh(self.fc1(obs))       # [B, hidden_dim]
        x = torch.tanh(self.fc2(x))         # [B, hidden_dim]
        return x


class MessageEncoder(nn.Module):
    """Encode an agent's observation into a fixed-size message vector."""

    def __init__(self, obs_dim: int, msg_dim: int) -> None:
        super().__init__()
        self.fc1 = _orthogonal_init(nn.Linear(obs_dim, msg_dim * 2), gain=2 ** 0.5)
        self.fc2 = _orthogonal_init(nn.Linear(msg_dim * 2, msg_dim), gain=0.01)
        logger.debug("MessageEncoder | obs_dim=%d msg_dim=%d", obs_dim, msg_dim)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        # obs: [B, obs_dim]
        x = torch.tanh(self.fc1(obs))   # [B, msg_dim*2]
        x = torch.tanh(self.fc2(x))     # [B, msg_dim]
        return x


class BandwidthGate(nn.Module):
    """Hard binary gate controlling which neighbors receive a message."""

    def __init__(self, obs_dim: int, max_neighbors: int) -> None:
        super().__init__()
        self.fc = _orthogonal_init(nn.Linear(obs_dim, max_neighbors), gain=1.0)
        nn.init.constant_(self.fc.bias, 0.0)   # 50% send probability at init
        logger.debug("BandwidthGate | obs_dim=%d max_neighbors=%d", obs_dim, max_neighbors)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        # obs: [B, obs_dim]
        logits = self.fc(obs)                           # [B, max_neighbors]
        soft   = torch.sigmoid(logits)                  # [B, max_neighbors]
        hard   = (soft > 0.5).float()                   # [B, max_neighbors]
        gate   = hard - soft.detach() + soft            # STE: hard fwd, soft bwd
        return gate                                     # [B, max_neighbors]


class MessageAttention(nn.Module):
    """Aggregate received neighbor messages via scaled dot-product attention."""

    def __init__(self, hidden_dim: int, msg_dim: int) -> None:
        super().__init__()
        self.query_proj = _orthogonal_init(nn.Linear(hidden_dim, msg_dim), gain=1.0)
        self.key_proj   = _orthogonal_init(nn.Linear(msg_dim,    msg_dim), gain=1.0)
        self.value_proj = _orthogonal_init(nn.Linear(msg_dim,    msg_dim), gain=1.0)
        self.scale      = msg_dim ** 0.5
        logger.debug(
            "MessageAttention | hidden_dim=%d msg_dim=%d", hidden_dim, msg_dim
        )

    def forward(
        self,
        latent: torch.Tensor,
        messages: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Compute message context vector from received messages."""
        if messages is None or messages.shape[1] == 0:
            return self._zero_context(latent)

        query  = self.query_proj(latent).unsqueeze(1)   # [B, 1, msg_dim]
        keys   = self.key_proj(messages)                # [B, n_recv, msg_dim]
        values = self.value_proj(messages)              # [B, n_recv, msg_dim]

        scores  = torch.bmm(query, keys.transpose(1, 2)) / self.scale  # [B, 1, n_recv]
        weights = F.softmax(scores, dim=-1)                             # [B, 1, n_recv]
        context = torch.bmm(weights, values).squeeze(1)                # [B, msg_dim]

        return context

    def _zero_context(self, latent: torch.Tensor) -> torch.Tensor:
        """Return a zero context vector matching the batch size."""
        B = latent.shape[0]
        return torch.zeros(B, self.value_proj.out_features, device=latent.device)


class ActorHead(nn.Module):
    """Map combined latent + message context to action logits."""

    def __init__(self, hidden_dim: int, msg_dim: int, n_actions: int) -> None:
        super().__init__()
        in_dim   = hidden_dim + msg_dim
        self.fc1 = _orthogonal_init(nn.Linear(in_dim,    hidden_dim), gain=2 ** 0.5)
        self.fc2 = _orthogonal_init(nn.Linear(hidden_dim, n_actions), gain=0.01)
        logger.debug(
            "ActorHead | in_dim=%d hidden_dim=%d n_actions=%d", in_dim, hidden_dim, n_actions
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, hidden_dim + msg_dim]
        x = torch.tanh(self.fc1(x))   # [B, hidden_dim]
        x = self.fc2(x)               # [B, n_actions]  — raw logits, no activation
        return x


class CriticEncoder(nn.Module):
    """Encode concatenated observations of all agents into a team-level latent."""

    def __init__(self, obs_dim: int, n_agents: int, hidden_dim: int) -> None:
        super().__init__()
        in_dim   = obs_dim * n_agents
        self.fc1 = _orthogonal_init(nn.Linear(in_dim,     hidden_dim * 2), gain=2 ** 0.5)
        self.fc2 = _orthogonal_init(nn.Linear(hidden_dim * 2, hidden_dim), gain=2 ** 0.5)
        logger.debug(
            "CriticEncoder | in_dim=%d hidden_dim=%d", in_dim, hidden_dim
        )

    def forward(self, joint_obs: torch.Tensor) -> torch.Tensor:
        # joint_obs: [B, obs_dim * n_agents]
        x = torch.tanh(self.fc1(joint_obs))   # [B, hidden_dim*2]
        x = torch.tanh(self.fc2(x))           # [B, hidden_dim]
        return x


class CriticHead(nn.Module):
    """Map critic latent to a scalar value estimate."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.fc1 = _orthogonal_init(nn.Linear(hidden_dim, hidden_dim), gain=2 ** 0.5)
        self.fc2 = _orthogonal_init(nn.Linear(hidden_dim, 1),          gain=1.0)
        logger.debug("CriticHead | hidden_dim=%d", hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, hidden_dim]
        x = torch.tanh(self.fc1(x))   # [B, hidden_dim]
        x = self.fc2(x)               # [B, 1]
        return x
