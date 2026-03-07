"""Action processing logic for LunarEnv."""

from __future__ import annotations

import logging
import numpy as np

from lunar_env.types import (
    Action,
    Drone,
    DroneStatus,
    ACTION_DELTAS,
)

logger = logging.getLogger(__name__)


class ActionMixin:
    """Mixin with action processing and movement/interaction logic."""

    def _apply_actions(self, actions: np.ndarray) -> dict:
        """Apply all drone actions. Returns event counts dict."""
        events = {
            "cells_built":     0,
            "cells_destroyed": 0,  # from craters, not actions
            "drones_rescued":  0,
            "drones_lost":     0,
        }
        for drone in self.active_drones():
            action = Action(actions[drone.idx])
            self._apply_single_action(drone, action, events)
        return events

    def _apply_single_action(
        self, drone: Drone, action: Action, events: dict
    ) -> None:
        if action == Action.INTERACT:
            self._handle_interact(drone, events)
        else:
            self._handle_movement(drone, action)

    def _handle_movement(self, drone: Drone, action: Action) -> None:
        dr, dc    = ACTION_DELTAS[action]
        candidate = drone.position + np.array([dr, dc], dtype=np.int32)

        if action == Action.STAY:
            return

        if self._is_movement_blocked(candidate):
            logger.debug("Drone %d blocked moving %s", drone.idx, action.name)
            return

        drone.position = candidate
        self._interrupt_repair_if_moved(drone)

    def _handle_interact(self, drone: Drone, events: dict) -> None:
        """Handle INTERACT actions in priority order (pickup, deposit, repair)."""
        if self._try_pickup(drone):
            return
        if self._try_deposit(drone, events):
            return
        self._try_repair(drone, events)

    def _try_pickup(self, drone: Drone) -> bool:
        """Pick up a block if on depot, empty-handed, and stock available."""
        if drone.carrying:
            return False
        if not self._on_depot(drone):
            return False
        if self.depot_stock <= 0:
            logger.debug("Drone %d: depot empty", drone.idx)
            return False

        drone.carrying   = True
        self.depot_stock -= 1
        logger.debug(
            "Drone %d picked up block | depot_stock=%d", drone.idx, self.depot_stock
        )
        return True

    def _try_deposit(self, drone: Drone, events: dict) -> bool:
        """Deposit block on an incomplete blueprint cell."""
        if not drone.carrying:
            return False
        r, c = drone.position
        if self.blueprint[r, c] != 1:
            return False

        self.blueprint[r, c] = -1
        drone.carrying       = False
        events["cells_built"] += 1
        logger.debug("Drone %d built cell (%d,%d)", drone.idx, r, c)
        return True

    def _try_repair(self, drone: Drone, events: dict) -> bool:
        """Attempt to repair an adjacent disabled drone."""
        target = self._find_adjacent_disabled_drone(drone)
        if target is None:
            return False

        drone.repair_progress[target.idx] = (
            drone.repair_progress.get(target.idx, 0) + 1
        )
        progress = drone.repair_progress[target.idx]
        logger.debug(
            "Drone %d repairing drone %d | progress=%d/%d",
            drone.idx, target.idx, progress, self.cfg.repair_steps,
        )

        if progress >= self.cfg.repair_steps:
            self._complete_rescue(drone, target, events)

        return True

    def _complete_rescue(
        self, rescuer: Drone, target: Drone, events: dict
    ) -> None:
        target.status  = DroneStatus.ACTIVE
        target.carrying = False
        rescuer.repair_progress.pop(target.idx, None)
        events["drones_rescued"] += 1
        logger.info(
            "Drone %d rescued drone %d at step %d",
            rescuer.idx, target.idx, self.step_count,
        )

    def _interrupt_repair_if_moved(self, drone: Drone) -> None:
        """Moving resets all repair progress for that drone."""
        if drone.repair_progress:
            logger.debug(
                "Drone %d repair interrupted by movement", drone.idx
            )
            drone.repair_progress.clear()
