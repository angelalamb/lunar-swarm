"""Centralised critic network for LunarSwarm-RL."""

import logging

import torch
import torch.nn as nn

from .config import PolicyConfig
from .components import CriticEncoder, CriticHead

logger = logging.getLogger(__name__)


class CriticNetwork(nn.Module):
    """Centralised critic for the full agent team."""

    def __init__(self, cfg: PolicyConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.critic_encoder = CriticEncoder(cfg.obs_dim, cfg.n_agents, cfg.hidden_dim)
        self.critic_head = CriticHead(cfg.hidden_dim)
        self._shapes_logged = False

        n_params = sum(p.numel() for p in self.parameters())
        logger.info("CriticNetwork initialised | params=%d", n_params)

    def forward(self, joint_obs: torch.Tensor) -> torch.Tensor:
        """Estimate team value from joint observation."""
        latent = self.critic_encoder(joint_obs)   # [B, hidden_dim]
        value = self.critic_head(latent)          # [B, 1]

        self._log_shapes_once(joint_obs, latent, value)
        return value

    def _log_shapes_once(
        self,
        joint_obs: torch.Tensor,
        latent: torch.Tensor,
        value: torch.Tensor,
    ) -> None:
        """Log tensor shapes on the first forward pass only."""
        if self._shapes_logged:
            return
        logger.debug(
            "CriticNetwork shapes | joint_obs=%s latent=%s value=%s",
            tuple(joint_obs.shape), tuple(latent.shape), tuple(value.shape),
        )
        self._shapes_logged = True
