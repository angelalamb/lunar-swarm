"""Episode termination and info logging for LunarEnv."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


from lunar_env.types import DroneStatus


class EpisodeMixin:
    """Mixin with episode termination checks and info dict building."""

    def _check_episode_done(self, events: dict) -> bool:
        if self.step_count >= self.cfg.max_steps:
            logger.info("Episode done: max steps reached")
            return True
        if self._blueprint_complete():
            logger.info("Episode done: blueprint complete")
            return True
        if self._all_drones_disabled():
            logger.info("Episode done: all drones disabled")
            return True
        return False

    def _blueprint_complete(self) -> bool:
        return bool((self.blueprint == 1).sum() == 0 and (self.blueprint != 0).any())

    def _all_drones_disabled(self) -> bool:
        return all(d.status == DroneStatus.DISABLED for d in self.drones)

    def _compute_reward(self, events: dict) -> float:
        reward = 0.0
        reward += events["cells_built"]     *  1.0
        reward += events["cells_destroyed"] * -0.8
        reward += events["drones_rescued"]  *  0.5
        reward += events["drones_lost"]     * -1.0

        if self._blueprint_complete():
            reward += 10.0
            logger.info("Blueprint complete — terminal bonus awarded")

        if self._all_drones_disabled():
            reward -= 5.0
            logger.info("All drones disabled — terminal penalty awarded")

        logger.debug(
            "Reward breakdown | built=%d destroyed=%d rescued=%d lost=%d total=%.3f",
            events["cells_built"], events["cells_destroyed"],
            events["drones_rescued"], events["drones_lost"], reward,
        )
        return float(reward)

    def _build_info(self, events: dict, reward: float) -> dict:
        total_cells = int((self.blueprint != 0).sum())
        built_cells = int((self.blueprint == -1).sum())
        info = {
            "step":               self.step_count,
            "reward":             reward,
            "cells_built":        events["cells_built"],
            "cells_destroyed":    events["cells_destroyed"],
            "drones_rescued":     events["drones_rescued"],
            "drones_lost":        events["drones_lost"],
            "blueprint_progress": built_cells / total_cells if total_cells else 0.0,
            "depot_stock":        self.depot_stock,
            "active_drones":      self._count_active_drones(),
            "solar_events":       len(self.solar_events),
            "crater_warnings":    len(self.crater_warnings),
            "agent_positions":    [d.position.tolist() for d in self.drones],
            "agent_statuses":     [d.status.name for d in self.drones],
            "agent_carrying":     [d.carrying for d in self.drones],
        }

        # Include the final episode reward in info when the episode ends so the
        # training loop can log mean_episode_reward and save best checkpoints.
        if self.episode_done:
            info["episode_reward"] = float(self.episode_reward)
        return info
