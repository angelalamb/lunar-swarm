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
        """Apply all drone actions simultaneously. Returns event counts dict."""
        events = {
            "cells_built":     0,
            "cells_destroyed": 0,  # from craters, not actions
            "drones_rescued":  0,
            "drones_lost":     0,
        }

        # Resolve movement intentions simultaneously to avoid collisions.
        intentions = {}
        for drone in self.active_drones():
            action = Action(actions[drone.idx])
            if action == Action.STAY:
                intentions[drone.idx] = tuple(drone.position)
            else:
                dr, dc = ACTION_DELTAS[action]
                candidate = drone.position + np.array([dr, dc], dtype=np.int32)
                if self._is_movement_blocked(candidate):
                    intentions[drone.idx] = tuple(drone.position)
                else:
                    intentions[drone.idx] = (int(candidate[0]), int(candidate[1]))

        # Resolve clashes where multiple drones want the same cell
        dest_to_drones: dict[tuple[int, int], list[int]] = {}
        for idx, dest in intentions.items():
            dest_to_drones.setdefault(dest, []).append(idx)

        for dest, idxs in dest_to_drones.items():
            if len(idxs) <= 1:
                continue
            # More than one drone wants the same cell: pick one at random.
            winner = self.rng.choice(idxs)
            for loser in idxs:
                if loser != winner:
                    intentions[loser] = tuple(self.drones[loser].position)

        # Resolve chains & swaps: only allow moves that ultimately lead to an empty cell.
        current_pos = {tuple(d.position): d.idx for d in self.drones}
        allowed_moves = set()
        # Start with moves into currently empty cells.
        for idx, dest in intentions.items():
            if dest == tuple(self.drones[idx].position):
                continue
            if dest not in current_pos:
                allowed_moves.add(idx)

        # Propagate allowed moves along dependency chains
        changed = True
        while changed:
            changed = False
            for idx, dest in intentions.items():
                if idx in allowed_moves:
                    continue
                if dest == tuple(self.drones[idx].position):
                    continue
                occupant = current_pos.get(dest)
                if occupant is not None and occupant in allowed_moves:
                    allowed_moves.add(idx)
                    changed = True

        # Apply resolved moves
        for idx, dest in intentions.items():
            if idx in allowed_moves:
                self.drones[idx].position = np.array(dest, dtype=np.int32)

        # Now apply non-movement actions (INTERACT) in a second pass.
        for drone in self.active_drones():
            action = Action(actions[drone.idx])
            if action == Action.INTERACT:
                self._handle_interact(drone, events)

        return events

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
