"""PPO training package for LunarSwarm-RL.

This package provides the core PPO training pipeline and supporting utilities.

Exports:
  - PPOConfig
  - PPOUpdater
  - RolloutBuffer
  - PPOTrainer
  - CheckpointManager
  - MetricLogger
  - VecEnv
"""

from __future__ import annotations

from .config import PPOConfig
from .ppo import PPOUpdater
from .rollout import RolloutBuffer
from .train import PPOTrainer
from .checkpointing import CheckpointManager
from .logger import MetricLogger
from .vec_env import VecEnv

__all__ = [
    "PPOConfig",
    "PPOUpdater",
    "RolloutBuffer",
    "PPOTrainer",
    "CheckpointManager",
    "MetricLogger",
    "VecEnv",
]
