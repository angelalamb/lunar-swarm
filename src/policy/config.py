"""Policy configuration for LunarSwarm-RL.

This module exists to keep policy-specific configuration separate from
training loop configuration (`config.py`).

Exported symbols:
  - PolicyConfig
"""

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class PolicyConfig:
    """Hyperparameters and architecture settings for the policy network."""

    obs_dim:      int   = 332    # must match LunarEnv.obs_dim for n_agents=6
    n_agents:     int   = 6
    n_actions:    int   = 6
    hidden_dim:   int   = 128
    msg_dim:      int   = 8      # structured message: 4 directional crater + solar + disabled + row + col
    comm_radius:  int   = 5      # must match EnvConfig.comm_radius
    device:       str   = "cpu"
