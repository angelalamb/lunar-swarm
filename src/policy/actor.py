"""Decentralised actor network for LunarSwarm-RL."""

import logging
from typing import Optional

import torch
from torch.distributions import Categorical
import torch.nn as nn

from .config import PolicyConfig
from .components import (
    ActorHead,
    MessageAttention,
    ObsEncoder,
)

logger = logging.getLogger(__name__)


# Precomputed flat indices into the 7×7 terrain channel for directional crater checks.
# View layout: flat index = vi*7 + vj (vi=row, vj=col, both 0-indexed).
# North: rows 0-2 (vi < 3) → indices 0-20  [handled as obs[..., :21]]
# South: rows 4-6 (vi > 3) → indices 28-48 [handled as obs[..., 28:49]]
# East:  cols 4-6 (vj > 3)
_CRATER_EAST_IDX = [4,5,6, 11,12,13, 18,19,20, 25,26,27, 32,33,34, 39,40,41, 46,47,48]
# West:  cols 0-2 (vj < 3)
_CRATER_WEST_IDX = [0,1,2,  7,8,9,  14,15,16, 21,22,23, 28,29,30, 35,36,37, 42,43,44]


class ActorNetwork(nn.Module):
    """Decentralised actor for a single drone."""

    def __init__(self, cfg: PolicyConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.obs_encoder = ObsEncoder(cfg.obs_dim, cfg.hidden_dim)
        self.attention   = MessageAttention(cfg.hidden_dim, cfg.msg_dim)
        self.actor_head  = ActorHead(cfg.hidden_dim, cfg.msg_dim, cfg.n_actions)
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
        """Build structured 8-float message from observation.

        Message layout (msg_dim=8):
          [crater_n, crater_s, crater_e, crater_w,  — directional crater warnings
           solar_active, disabled_drone,             — hazard flags
           my_row_norm, my_col_norm]                 — sender position (0-1)

        Directional split of the 7×7 local view (center row/col excluded):
          North = rows 0-2, South = rows 4-6, East = cols 4-6, West = cols 0-2.
        UNSTABLE terrain is encoded as 1.0 in CH_TERRAIN (obs[..., 0:49]).
        """
        # Terrain channel (CH_TERRAIN=0): obs[..., 0:49]
        terrain  = obs[..., 0:49]
        crater_n = (terrain[..., :21]               == 1.0).any(dim=-1, keepdim=True).float()
        crater_s = (terrain[..., 28:49]             == 1.0).any(dim=-1, keepdim=True).float()
        crater_e = (terrain[..., _CRATER_EAST_IDX]  == 1.0).any(dim=-1, keepdim=True).float()
        crater_w = (terrain[..., _CRATER_WEST_IDX]  == 1.0).any(dim=-1, keepdim=True).float()

        # CH_SOLAR=2: obs[..., 98:147]
        solar    = (obs[..., 98:147]  > 0).any(dim=-1, keepdim=True).float()
        # CH_DISABLED_DRONE=5: obs[..., 245:294]
        disabled = (obs[..., 245:294] > 0).any(dim=-1, keepdim=True).float()

        # own_state[0]=norm_r, own_state[1]=norm_c at obs[..., 294:296]
        pos_r = obs[..., 294:295]
        pos_c = obs[..., 295:296]

        return torch.cat(
            [crater_n, crater_s, crater_e, crater_w, solar, disabled, pos_r, pos_c],
            dim=-1,
        )  # [..., 8]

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
