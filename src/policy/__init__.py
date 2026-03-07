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

            messages_t, gates_t = self._compute_messages_and_gates(obs_t)
            received = self.router.route(
                messages_t.squeeze(1), gates_t.squeeze(1), positions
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

        messages_t, gates_t = self._compute_messages_and_gates(obs)
        received = self._batch_route(messages_t, gates_t, positions, B, N)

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

    def _compute_messages_and_gates(
        self, obs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute outgoing messages and bandwidth gates for all agents."""
        messages = self.actor.encode_message(obs).unsqueeze(1)   # [..., 1, msg_dim]
        gates = self.actor.compute_gate(obs).unsqueeze(1)        # [..., 1, n_agents-1]
        return messages, gates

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
        gates_t: torch.Tensor,
        positions: np.ndarray,
        B: int,
        N: int,
    ) -> list[Optional[torch.Tensor]]:
        """Route messages for a full batch of steps."""
        all_received = []
        for b in range(B):
            start = b * N
            msgs_b = messages_t[start:start + N].squeeze(1)   # [N, msg_dim]
            gates_b = gates_t[start:start + N].squeeze(1)      # [N, N-1]
            pos_b = positions[b]                              # [N, 2]
            received = self.router.route(msgs_b, gates_b, pos_b)
            all_received.extend(received)
        return all_received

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
