"""Decentralised actor network for LunarSwarm-RL."""

import logging
from typing import Optional, Tuple

import torch
from torch.distributions import Categorical
import torch.nn as nn

from .config import PolicyConfig
from .components import (
    ActorHead,
    BandwidthGate,
    MessageAttention,
    MessageEncoder,
    ObsEncoder,
)

logger = logging.getLogger(__name__)


class ActorNetwork(nn.Module):
    """Decentralised actor for a single drone."""

    def __init__(self, cfg: PolicyConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.obs_encoder = ObsEncoder(cfg.obs_dim, cfg.hidden_dim)
        self.msg_encoder = MessageEncoder(cfg.obs_dim, cfg.msg_dim)
        self.bandwidth_gate = BandwidthGate(cfg.obs_dim, cfg.n_agents - 1)
        self.attention = MessageAttention(cfg.hidden_dim, cfg.msg_dim)
        self.actor_head = ActorHead(cfg.hidden_dim, cfg.msg_dim, cfg.n_actions)
        self._shapes_logged = False

        n_params = sum(p.numel() for p in self.parameters())
        logger.info("ActorNetwork initialised | params=%d", n_params)

    def forward(
        self,
        obs: torch.Tensor,
        received_messages: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute action logits for one drone."""
        latent = self.obs_encoder(obs)                          # [B, hidden_dim]
        context = self.attention(latent, received_messages)      # [B, msg_dim]
        combined = torch.cat([latent, context], dim=-1)          # [B, hidden_dim + msg_dim]
        logits = self.actor_head(combined)                       # [B, n_actions]

        self._log_shapes_once(obs, latent, context, logits)
        return logits

    def encode_message(self, obs: torch.Tensor) -> torch.Tensor:
        """Encode outgoing message from own observation."""
        return self.msg_encoder(obs)   # [B, msg_dim]

    def compute_gate(self, obs: torch.Tensor) -> torch.Tensor:
        """Compute hard binary gate over neighbors."""
        return self.bandwidth_gate(obs)   # [B, n_agents-1]

    def act(
        self,
        obs: torch.Tensor,
        received_messages: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample an action and return it with its log-probability and entropy."""
        logits = self.forward(obs, received_messages)        # [B, n_actions]
        dist = Categorical(logits=logits)
        actions = dist.sample()                              # [B]
        log_probs = dist.log_prob(actions)                   # [B]
        entropy = dist.entropy()                             # [B]

        logger.debug(
            "act | actions=%s mean_entropy=%.4f",
            actions.tolist(), entropy.mean().item(),
        )
        return actions, log_probs, entropy

    def evaluate_actions(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        received_messages: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate log-probabilities and entropy for given actions."""
        logits = self.forward(obs, received_messages)     # [B, n_actions]
        dist = Categorical(logits=logits)
        log_probs = dist.log_prob(actions)               # [B]
        entropy = dist.entropy()                         # [B]
        return log_probs, entropy

    def _log_shapes_once(
        self,
        obs: torch.Tensor,
        latent: torch.Tensor,
        context: torch.Tensor,
        logits: torch.Tensor,
    ) -> None:
        """Log tensor shapes on the first forward pass only."""
        if self._shapes_logged:
            return
        logger.debug(
            "ActorNetwork shapes | obs=%s latent=%s context=%s logits=%s",
            tuple(obs.shape), tuple(latent.shape),
            tuple(context.shape), tuple(logits.shape),
        )
        self._shapes_logged = True
