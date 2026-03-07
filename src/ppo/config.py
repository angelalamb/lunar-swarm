"""
config.py

Shared configuration dataclass for LunarSwarm-RL training.

Extracted from ppo.py to break the circular import between ppo.py
(which needs RolloutBuffer) and rollout.py (which needs PPOConfig).

Imported by: ppo.py, rollout.py, train.py, checkpointing.py, logger.py
"""

# ---------------------------------------------------------------------------
# Standard library
# ---------------------------------------------------------------------------
import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class PPOConfig:
    """
    All hyperparameters for the PPO training loop.

    Defaults match the locked architecture decisions (doc v4, sections 6-7).
    Override per run via CLI args in train.py.
    """
    # Rollout collection
    n_envs:           int   = 4         # parallel environments
    rollout_steps:    int   = 256       # steps per env per update
    total_timesteps:  int   = 5_000_000

    # PPO update
    n_epochs:         int   = 4         # PPO epochs per update
    minibatch_size:   int   = 256       # transitions per minibatch
    clip_epsilon:     float = 0.2
    entropy_coef:     float = 0.01      # fixed — no schedule
    value_coef:       float = 0.5
    max_grad_norm:    float = 0.5       # global L2 norm clip

    # GAE
    gamma:            float = 0.99
    gae_lambda:       float = 0.95

    # Optimiser
    learning_rate:    float = 3e-4      # linear decay to 0 over training

    # Checkpointing
    checkpoint_dir:   str   = "checkpoints"
    checkpoint_every: int   = 50        # updates between periodic saves
    reward_window:    int   = 10        # episodes for smoothed best tracking

    # Logging
    log_every:        int   = 10        # updates between metric logs
    wandb_project:    str   = "lunarswarm-rl"
    wandb_run_name:   str   = ""        # empty → W&B auto-names the run
    csv_log_path:     str   = "logs/training.csv"

    # Computed at runtime — do not set manually
    batch_size:       int   = field(init=False)
    total_updates:    int   = field(init=False)

    def __post_init__(self) -> None:
        self.batch_size    = self.n_envs * self.rollout_steps
        self.total_updates = self.total_timesteps // self.batch_size
        logger.debug(
            "PPOConfig | batch=%d total_updates=%d",
            self.batch_size, self.total_updates,
        )
