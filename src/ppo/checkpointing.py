"""
checkpointing.py

Checkpoint management for LunarSwarm-RL.

Two checkpoint types run simultaneously:

  Periodic   — saves every `checkpoint_every` updates regardless of reward.
               Enables crash recovery and post-hoc analysis of how role
               emergence develops over the training trajectory.

  Best-model — saves to best_model.pt whenever the smoothed mean episode
               reward (over a sliding window of `reward_window` episodes)
               reaches a new high. Always has the best policy on disk.

Both types store the full policy state dict. Checkpoint files are ~5MB each.

Public API:
    ckpt = CheckpointManager(checkpoint_dir, checkpoint_every, reward_window)
    ckpt.save_periodic(policy, update)
    improved = ckpt.save_best_if_improved(policy, episode_reward)
    ckpt.save_final(policy)
"""

# ---------------------------------------------------------------------------
# Standard library
# ---------------------------------------------------------------------------
import logging
from pathlib import Path

# ---------------------------------------------------------------------------
# Third-party
# ---------------------------------------------------------------------------
import numpy as np
import torch

logger = logging.getLogger(__name__)


class CheckpointManager:
    """
    Manages periodic and best-model checkpoint saving for a LunarSwarmPolicy.

    Periodic saves happen every checkpoint_every updates.
    Best-model saves happen when the smoothed reward over the last
    reward_window completed episodes exceeds the previous best.
    """

    def __init__(
        self,
        checkpoint_dir:   str,
        checkpoint_every: int,
        reward_window:    int,
    ) -> None:
        self.checkpoint_dir   = Path(checkpoint_dir)
        self.checkpoint_every = checkpoint_every
        self.reward_window    = reward_window
        self.best_reward      = -float("inf")
        self._reward_buf: list[float] = []
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        logger.info(
            "CheckpointManager ready | dir=%s every=%d window=%d",
            checkpoint_dir, checkpoint_every, reward_window,
        )

    def save_periodic(self, policy: torch.nn.Module, update: int) -> None:
        """
        Save a periodic checkpoint if this update hits the interval.

        Args:
            policy: policy whose state_dict to save
            update: current update count
        """
        if update % self.checkpoint_every != 0:
            return
        path = self.checkpoint_dir / f"ckpt_update{update:06d}.pt"
        self._write_checkpoint(policy, path)
        logger.info("Periodic checkpoint saved | update=%d path=%s", update, path)

    def save_best_if_improved(
        self, policy: torch.nn.Module, episode_reward: float
    ) -> bool:
        """
        Record a completed episode reward and save if smoothed reward improves.

        Args:
            policy        : policy whose state_dict to save
            episode_reward: total reward for the just-completed episode

        Returns:
            True if a new best-model was saved.
        """
        self._reward_buf.append(episode_reward)
        if not self._has_enough_episodes():
            return False
        smoothed = self._compute_smoothed_reward()
        if smoothed <= self.best_reward:
            return False
        self.best_reward = smoothed
        path = self.checkpoint_dir / "best_model.pt"
        self._write_checkpoint(policy, path)
        logger.info(
            "Best model saved | smoothed_reward=%.4f path=%s", smoothed, path
        )
        return True

    def save_final(self, policy: torch.nn.Module) -> None:
        """
        Save a final checkpoint at the end of training.

        Args:
            policy: policy whose state_dict to save
        """
        path = self.checkpoint_dir / "final_model.pt"
        self._write_checkpoint(policy, path)
        logger.info("Final checkpoint saved | path=%s", path)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _has_enough_episodes(self) -> bool:
        """Return True once the reward buffer has filled the window."""
        return len(self._reward_buf) >= self.reward_window

    def _compute_smoothed_reward(self) -> float:
        """Return the mean of the last reward_window episode rewards."""
        window = self._reward_buf[-self.reward_window :]
        return float(np.mean(window))

    def _write_checkpoint(self, policy: torch.nn.Module, path: Path) -> None:
        """Serialise policy state dict to disk."""
        torch.save(policy.state_dict(), path)
