"""
vec_env.py

Synchronous vectorised environment wrapper for LunarSwarm-RL.

Runs N independent LunarEnv instances in the same process. Synchronous
execution is sufficient for M4 MPS — the policy forward pass is the
bottleneck, not environment stepping. Async/multiprocess wrappers add
complexity with negligible benefit at N=4.

Shared team reward (mean across agents) is applied here so that the
rest of the training pipeline never sees per-agent rewards.

Public API:
    vec = VecEnv(env_fns)
    obs, positions = vec.reset()
    obs, rewards, dones, infos, positions = vec.step(actions)
"""

# ---------------------------------------------------------------------------
# Standard library
# ---------------------------------------------------------------------------
import logging
from typing import Callable

# ---------------------------------------------------------------------------
# Third-party
# ---------------------------------------------------------------------------
import numpy as np

logger = logging.getLogger(__name__)


class VecEnv:
    """
    Synchronous vectorised wrapper over N independent LunarEnv instances.

    reset() → (obs [N,A,O], positions [N,A,2])
    step()  → (obs, rewards [N], dones [N], infos, positions [N,A,2])

    Rewards are the mean across all agents (shared team signal).
    Environments that terminate are reset automatically inside step().
    """

    def __init__(self, env_fns: list[Callable]) -> None:
        self.envs   = [fn() for fn in env_fns]
        self.n_envs = len(self.envs)
        logger.info("VecEnv ready | n_envs=%d", self.n_envs)

    def reset(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Reset all environments and return initial observations.

        Returns:
            obs      : [N, A, O]
            positions: [N, A, 2]
        """
        results   = [env.reset() for env in self.envs]
        obs       = np.stack([r[0] for r in results])
        positions = np.stack([r[1] for r in results])
        return obs, positions

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict], np.ndarray]:
        """
        Step all N environments with the given actions.

        Done environments are reset in-place before returning.

        Args:
            actions: [N, A]  integer actions per env per agent

        Returns:
            obs      : [N, A, O]
            rewards  : [N]       mean across agents (shared team signal)
            dones    : [N]
            infos    : list of N info dicts
            positions: [N, A, 2]
        """
        results   = [env.step(a) for env, a in zip(self.envs, actions)]
        obs       = np.stack([r[0] for r in results])
        rewards   = np.array([self._team_reward(r[1]) for r in results])
        dones     = np.array([r[2] for r in results], dtype=np.float32)
        infos     = [r[3] for r in results]
        positions = np.stack([r[4] for r in results])

        obs, positions = self._reset_done_envs(obs, positions, dones)
        return obs, rewards, dones, infos, positions

    def _team_reward(self, agent_rewards: np.ndarray) -> float:
        """Return the mean reward across all agents."""
        return float(np.mean(agent_rewards))

    def _reset_done_envs(
        self,
        obs:       np.ndarray,
        positions: np.ndarray,
        dones:     np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Reset any terminated environments and overwrite their obs/positions.

        Args:
            obs      : [N, A, O]  — modified in-place for done envs
            positions: [N, A, 2]  — modified in-place for done envs
            dones    : [N]

        Returns:
            Updated obs and positions arrays.
        """
        for i, done in enumerate(dones):
            if not done:
                continue
            new_obs, new_pos = self.envs[i].reset()
            obs[i]       = new_obs
            positions[i] = new_pos
            logger.debug("Env %d reset after episode end", i)
        return obs, positions
