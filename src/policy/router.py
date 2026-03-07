"""Message routing utilities for LunarSwarm-RL."""

import logging
from typing import Optional

import numpy as np
import torch

from .config import PolicyConfig

logger = logging.getLogger(__name__)


class CommRouter:
    """Routes messages between agents based on distance and learned gates."""

    def __init__(self, cfg: PolicyConfig) -> None:
        self.cfg = cfg
        logger.debug(
            "CommRouter | n_agents=%d comm_radius=%d comm_k=%d",
            cfg.n_agents, cfg.comm_radius, cfg.comm_k,
        )

    def route(
        self,
        messages: torch.Tensor,
        gates: torch.Tensor,
        positions: np.ndarray,
    ) -> list[Optional[torch.Tensor]]:
        """Route messages to each agent based on proximity and gate decisions."""
        neighbor_map = self._build_neighbor_map(positions)
        received = []
        for i in range(self.cfg.n_agents):
            msgs_i = self._collect_messages_for_agent(i, messages, gates, neighbor_map)
            received.append(msgs_i)
        return received

    def _build_neighbor_map(self, positions: np.ndarray) -> dict[int, list[int]]:
        """Map each agent index to the list of agents within comm_radius."""
        neighbors: dict[int, list[int]] = {i: [] for i in range(self.cfg.n_agents)}
        for i in range(self.cfg.n_agents):
            for j in range(self.cfg.n_agents):
                if i == j:
                    continue
                if self._within_radius(positions[i], positions[j]):
                    neighbors[i].append(j)
        logger.debug("Neighbor map built | %s", {k: v for k, v in neighbors.items()})
        return neighbors

    def _within_radius(self, pos_a: np.ndarray, pos_b: np.ndarray) -> bool:
        """Return True if two positions are within comm_radius (Chebyshev distance)."""
        dist = int(np.max(np.abs(pos_a - pos_b)))
        return dist <= self.cfg.comm_radius

    def _collect_messages_for_agent(
        self,
        agent_idx: int,
        messages: torch.Tensor,
        gates: torch.Tensor,
        neighbor_map: dict[int, list[int]],
    ) -> Optional[torch.Tensor]:
        """Collect all messages actually transmitted to a given agent."""
        received = []
        for sender_idx in neighbor_map[agent_idx]:
            gate_value = self._get_gate_value(gates, sender_idx, agent_idx)
            if gate_value > 0.5:
                received.append(messages[sender_idx])

        if not received:
            return None

        return torch.stack(received, dim=0).unsqueeze(0)   # [1, n_recv, msg_dim]

    def _get_gate_value(
        self,
        gates: torch.Tensor,
        sender_idx: int,
        receiver_idx: int,
    ) -> float:
        """Look up the gate value from sender to receiver."""
        neighbors = sorted(
            [j for j in range(self.cfg.n_agents) if j != sender_idx]
        )
        neighbor_position = neighbors.index(receiver_idx)
        return gates[sender_idx, neighbor_position].item()
