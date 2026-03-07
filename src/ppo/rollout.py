"""
rollout.py

Rollout buffer and GAE computation for LunarSwarm-RL.

Stores one full rollout of N envs × T steps, then computes Generalised
Advantage Estimation (GAE, Schulman et al. 2015) and yields shuffled
minibatches for the PPO update.

Shapes throughout:
    T = rollout_steps  (256)
    N = n_envs         (4)
    A = n_agents       (6)
    O = obs_dim        (283)

Public API:
    buf = RolloutBuffer(ppo_cfg, policy_cfg)
    buf.store(obs, actions, log_probs, rewards, dones, values, positions)
    buf.finalise(last_values)
    for batch in buf.iterate_minibatches(device): ...
"""

# ---------------------------------------------------------------------------
# Standard library
# ---------------------------------------------------------------------------
import logging
from typing import Generator

# ---------------------------------------------------------------------------
# Third-party
# ---------------------------------------------------------------------------
import numpy as np
import torch

# ---------------------------------------------------------------------------
# Local
# ---------------------------------------------------------------------------
from .config import PPOConfig
from policy import PolicyConfig

logger = logging.getLogger(__name__)


class RolloutBuffer:
    """
    Fixed-size buffer storing one complete rollout across all parallel envs.

    Call store() once per timestep, then finalise() after T steps to
    compute GAE returns and advantages. Then iterate minibatches for the
    PPO update. The buffer resets automatically inside finalise().

    Rewards stored here are already the shared team mean (applied in VecEnv).
    """

    def __init__(self, cfg: PPOConfig, policy_cfg: PolicyConfig) -> None:
        self.cfg        = cfg
        self.policy_cfg = policy_cfg
        self._step      = 0
        self._allocate_arrays()
        logger.debug(
            "RolloutBuffer allocated | T=%d N=%d A=%d O=%d",
            cfg.rollout_steps, cfg.n_envs,
            policy_cfg.n_agents, policy_cfg.obs_dim,
        )

    def store(
        self,
        obs:       np.ndarray,
        actions:   np.ndarray,
        log_probs: np.ndarray,
        rewards:   np.ndarray,
        dones:     np.ndarray,
        values:    np.ndarray,
        positions: np.ndarray,
    ) -> None:
        """
        Store one timestep of experience across all N environments.

        Args:
            obs      : [N, A, O]
            actions  : [N, A]
            log_probs: [N, A]
            rewards  : [N]       shared team reward (mean across agents)
            dones    : [N]
            values   : [N]
            positions: [N, A, 2]
        """
        t = self._step
        self.obs[t]       = obs
        self.actions[t]   = actions
        self.log_probs[t] = log_probs
        self.rewards[t]   = rewards
        self.dones[t]     = dones
        self.values[t]    = values
        self.positions[t] = positions
        self._step       += 1

    def finalise(self, last_values: np.ndarray) -> None:
        """
        Compute GAE returns and advantages, then reset the step counter.

        Must be called once after all T steps are stored and before
        iterating minibatches. last_values bootstraps truncated episodes.

        Args:
            last_values: [N]  critic estimate at the rollout cutoff
        """
        self._compute_gae(last_values)
        self._step = 0
        logger.debug(
            "Buffer finalised | adv mean=%.4f std=%.4f ret mean=%.4f",
            self.advantages.mean(), self.advantages.std(), self.returns.mean(),
        )

    def iterate_minibatches(
        self, device: torch.device
    ) -> Generator[dict, None, None]:
        """
        Yield shuffled minibatches of tensors ready for the PPO update.

        Flattens (T, N) → (T*N,) before shuffling so transitions from
        different envs and timesteps are fully interleaved.

        Args:
            device: torch device for tensor placement

        Yields:
            dict with keys: obs [mb,A,O], actions [mb,A], log_probs [mb,A],
                            returns [mb], advantages [mb], positions [mb,A,2]
        """
        T, N, A, O = self.obs.shape
        flat        = self._flatten_buffer(T, N, A, O)
        indices     = np.random.permutation(T * N)
        mb          = self.cfg.minibatch_size

        for start in range(0, T * N, mb):
            idx = indices[start : start + mb]
            yield self._make_batch(flat, idx, device)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _allocate_arrays(self) -> None:
        """Allocate all numpy arrays for the buffer."""
        T = self.cfg.rollout_steps
        N = self.cfg.n_envs
        A = self.policy_cfg.n_agents
        O = self.policy_cfg.obs_dim

        self.obs        = np.zeros((T, N, A, O), dtype=np.float32)
        self.actions    = np.zeros((T, N, A),    dtype=np.int64)
        self.log_probs  = np.zeros((T, N, A),    dtype=np.float32)
        self.rewards    = np.zeros((T, N),        dtype=np.float32)
        self.dones      = np.zeros((T, N),        dtype=np.float32)
        self.values     = np.zeros((T, N),        dtype=np.float32)
        self.positions  = np.zeros((T, N, A, 2), dtype=np.int32)
        self.returns    = np.zeros((T, N),        dtype=np.float32)
        self.advantages = np.zeros((T, N),        dtype=np.float32)

    def _compute_gae(self, last_values: np.ndarray) -> None:
        """
        Generalised Advantage Estimation (backwards pass).

        Populates self.returns and self.advantages in-place.

        Args:
            last_values: [N]  bootstrap values at rollout cutoff
        """
        T   = self.cfg.rollout_steps
        gae = np.zeros(self.cfg.n_envs, dtype=np.float32)

        for t in reversed(range(T)):
            next_value    = last_values if t == T - 1 else self.values[t + 1]
            next_non_done = 1.0 - self.dones[t]
            delta = (
                self.rewards[t]
                + self.cfg.gamma * next_value * next_non_done
                - self.values[t]
            )
            gae = (
                delta
                + self.cfg.gamma * self.cfg.gae_lambda * next_non_done * gae
            )
            self.advantages[t] = gae
            self.returns[t]    = gae + self.values[t]

    def _flatten_buffer(
        self, T: int, N: int, A: int, O: int
    ) -> dict[str, np.ndarray]:
        """Reshape all buffer arrays from (T,N,...) to (T*N,...) for minibatching."""
        return {
            "obs":        self.obs.reshape(T * N, A, O),
            "actions":    self.actions.reshape(T * N, A),
            "log_probs":  self.log_probs.reshape(T * N, A),
            "returns":    self.returns.reshape(T * N),
            "advantages": self.advantages.reshape(T * N),
            "positions":  self.positions.reshape(T * N, A, 2),
        }

    def _make_batch(
        self, flat: dict, idx: np.ndarray, device: torch.device
    ) -> dict:
        """
        Select a minibatch by index and move tensors to device.

        Args:
            flat  : flattened buffer arrays
            idx   : integer indices for this minibatch
            device: torch device

        Returns:
            dict of tensors, positions stays as numpy for comm routing
        """
        return {
            "obs":        torch.tensor(flat["obs"][idx],       device=device),
            "actions":    torch.tensor(flat["actions"][idx],   device=device),
            "log_probs":  torch.tensor(flat["log_probs"][idx], device=device),
            "returns":    torch.tensor(flat["returns"][idx],   device=device),
            "advantages": torch.tensor(flat["advantages"][idx],device=device),
            "positions":  flat["positions"][idx],
        }
