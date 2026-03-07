"""LunarSwarm multi-agent environment package.

This package provides a cooperative multi-agent lunar base construction
environment used for training and evaluation.

Important exports:
  - LunarEnv
  - EnvConfig
  - Action
  - DroneStatus
  - CellType
"""

from __future__ import annotations

# Re-export core API
from lunar_env.config import EnvConfig
from lunar_env.env import LunarEnv
from lunar_env.types import Action, CellType, DroneStatus

__all__ = [
    "EnvConfig",
    "LunarEnv",
    "Action",
    "DroneStatus",
    "CellType",
]
