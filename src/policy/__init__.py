"""Top-level policy package for LunarSwarm-RL.

This package exposes the main policy API while keeping implementation details
in smaller modules.

Exports:
  - PolicyConfig
  - LunarSwarmPolicy
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from policy.actor import ActorNetwork
from policy.config import PolicyConfig
from policy.critic import CriticNetwork
from policy.router import CommRouter

__all__ = ["PolicyConfig", "LunarSwarmPolicy"]

logger = logging.getLogger(__name__)


class LunarSwarmPolicy(nn.Module):
    """Full policy for LunarSwarm-RL: actor, critic, and communication router."""

    def __init__(self, cfg: PolicyConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.actor = ActorNetwork(cfg)
        self.critic = CriticNetwork(cfg)
        self.router = CommRouter(cfg)
        self.device = torch.device(cfg.device)

        self.to(self.device)
        self._log_total_params()

    def step(
        self,
        obs: np.ndarray,
        positions: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Run one rollout step for all agents."""
        with torch.no_grad():
            obs_t = self._to_tensor(obs)   # [N, obs_dim]

            messages_t = self._compute_messages(obs_t)
            urgent_senders = self._urgent_per_agent(obs_t)
            received = self.router.route(
                messages_t.squeeze(1), urgent_senders, positions
            )
            actions, log_probs = self._act_all_agents(obs_t, received)
            values = self._compute_values(obs_t)

        return (
            actions.cpu().numpy(),
            log_probs.cpu().numpy(),
            values.cpu().numpy(),
            messages_t.squeeze(1).cpu().numpy(),
        )

    def evaluate(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        positions: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate stored actions for PPO update."""
        B = positions.shape[0]
        N = self.cfg.n_agents

        messages_t = self._compute_messages(obs)
        received = self._batch_route(messages_t, positions, B, N, obs)

        log_probs, entropy = self._evaluate_all_agents(obs, actions, received)

        # Critic is centralised: it observes the joint state of all agents.
        # obs is flattened as [B*N, obs_dim], so reshape to [B, N, obs_dim] first.
        joint_obs = obs.view(B, N, -1).reshape(B, -1)  # [B, N*obs_dim]
        values = self._compute_values(joint_obs)

        logger.debug(
            "evaluate | log_probs mean=%.4f entropy mean=%.4f values mean=%.4f",
            log_probs.mean().item(), entropy.mean().item(), values.mean().item(),
        )
        return log_probs, entropy, values

    def _compute_messages(self, obs: torch.Tensor) -> torch.Tensor:
        """Compute outgoing messages for all agents."""
        return self.actor.encode_message(obs).unsqueeze(1)   # [..., 1, msg_dim]

    def _act_all_agents(
        self,
        obs_t: torch.Tensor,
        received: list[Optional[torch.Tensor]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample actions for all N agents."""
        actions_list = []
        log_probs_list = []

        for i in range(self.cfg.n_agents):
            obs_i = obs_t[i].unsqueeze(0)       # [1, obs_dim]
            msgs_i = received[i]
            a, lp, _ = self.actor.act(obs_i, msgs_i)
            actions_list.append(a)
            log_probs_list.append(lp)

        return torch.cat(actions_list), torch.cat(log_probs_list)

    def _evaluate_all_agents(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        received: list[Optional[torch.Tensor]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate log-probs and entropy for all agents over a batch."""
        log_probs_list = []
        entropy_list = []
        BN = obs.shape[0]

        for i in range(BN):
            obs_i = obs[i].unsqueeze(0)
            action_i = actions[i].unsqueeze(0)
            msgs_i = received[i] if received else None
            lp, ent = self.actor.evaluate_actions(obs_i, action_i, msgs_i)
            log_probs_list.append(lp)
            entropy_list.append(ent)

        return torch.cat(log_probs_list), torch.cat(entropy_list)

    def _compute_values(self, obs: torch.Tensor) -> torch.Tensor:
        """Compute scalar value estimates from (a subset of) agent observations."""
        if obs.dim() == 2 and obs.shape[0] == self.cfg.n_agents:
            joint = obs.flatten().unsqueeze(0)   # [1, N*obs_dim]
        else:
            joint = obs                          # [B, obs_dim] fallback
        return self.critic(joint).squeeze(-1)    # [1] or [B]

    def _batch_route(
        self,
        messages_t: torch.Tensor,
        positions: np.ndarray,
        B: int,
        N: int,
        obs: torch.Tensor,
    ) -> list[Optional[torch.Tensor]]:
        """Route messages for a full batch of steps."""
        all_received = []
        for b in range(B):
            start = b * N
            obs_b  = obs[start:start + N]
            msgs_b = messages_t[start:start + N].squeeze(1)   # [N, msg_dim]
            pos_b  = positions[b]                              # [N, 2]
            urgent_senders = self._urgent_per_agent(obs_b)
            received = self.router.route(msgs_b, urgent_senders, pos_b)
            all_received.extend(received)
        return all_received

    def _urgent_per_agent(self, obs_t: torch.Tensor) -> list[bool]:
        """Return per-agent urgency flags (list of N bools).

        Agent i is urgent if any of:
          - Crater (UNSTABLE terrain, encoded as 1.0) visible in local view CH_TERRAIN
          - Active solar zone visible in CH_SOLAR
          - Disabled drone visible in CH_DISABLED_DRONE
          - Carrying a block AND blueprint cell visible in CH_BLUEPRINT

        obs layout: local_view_flat(view_flat) | own_state(5) | all_drones(N*5) | depot(3)
        Channels are stored channel-major: ch_k occupies obs[k*49:(k+1)*49].
        """
        N = self.cfg.n_agents
        # obs layout: local_view_flat | own_state(5) | all_drones(N*5) | depot(3)
        all_drones_start = self.cfg.obs_dim - N * 5 - 3   # 299
        view_flat        = all_drones_start - 5            # 294
        n_channels       = 6
        view_cells       = view_flat // n_channels         # 49 (7×7)

        # Channel slice offsets within the local view
        ch_terrain  = slice(0 * view_cells, 1 * view_cells)           # 0:49
        ch_blueprint = slice(1 * view_cells, 2 * view_cells)          # 49:98
        ch_solar    = slice(2 * view_cells, 3 * view_cells)           # 98:147
        ch_disabled = slice(5 * view_cells, 6 * view_cells)           # 245:294
        carrying_idx = view_flat + 2                                   # 296

        urgent = []
        for i in range(N):
            obs_i = obs_t[i]   # [obs_dim]
            crater   = (obs_i[ch_terrain] == 1.0).any()
            solar    = (obs_i[ch_solar] > 0).any()
            disabled = (obs_i[ch_disabled] > 0).any()
            carrying = obs_i[carrying_idx] == 1.0
            blueprint_visible = (obs_i[ch_blueprint] > 0).any()
            urgent.append(bool(crater or solar or disabled or (carrying and blueprint_visible)))
        return urgent

    def _to_tensor(self, x: np.ndarray) -> torch.Tensor:
        """Convert numpy array to float32 tensor on the configured device."""
        return torch.tensor(x, dtype=torch.float32, device=self.device)

    def _log_total_params(self) -> None:
        """Log total parameter count for actor and critic separately."""
        actor_params = sum(p.numel() for p in self.actor.parameters())
        critic_params = sum(p.numel() for p in self.critic.parameters())
        logger.info(
            "LunarSwarmPolicy ready | actor_params=%d critic_params=%d total=%d device=%s",
            actor_params, critic_params, actor_params + critic_params, self.cfg.device,
        )
