"""Hazard handling and failure modes for LunarEnv."""

from __future__ import annotations

import logging
import numpy as np

from lunar_env.types import (
    CellType,
    CraterWarning,
    Drone,
    DroneStatus,
    SolarEvent,
)

logger = logging.getLogger(__name__)


class HazardMixin:
    """Mixin with hazard progression, spawning, and collapse logic."""

    def _advance_solar_events(self) -> None:
        """Tick down solar event durations and remove expired ones."""
        still_active = []
        for event in self.solar_events:
            event.steps_remaining -= 1
            if event.steps_remaining > 0:
                still_active.append(event)
            else:
                logger.debug("Solar event expired")
        self.solar_events = still_active
        self._rebuild_solar_mask()

    def _rebuild_solar_mask(self) -> None:
        g = self.cfg.grid_size
        self.solar_mask = np.zeros((g, g), dtype=bool)
        for event in self.solar_events:
            self.solar_mask[
                event.row_min:event.row_max + 1,
                event.col_min:event.col_max + 1,
            ] = True

    def _apply_solar_damage(self) -> None:
        """Disable any active drone currently inside a solar zone."""
        for drone in self.active_drones():
            r, c = drone.position
            if self.solar_mask[r, c]:
                self._disable_drone(drone, cause="solar")

    def _spawn_solar_event(self) -> None:
        g    = self.cfg.grid_size
        size = int(g * 0.2)
        r0   = int(self.rng.integers(0, g - size))
        c0   = int(self.rng.integers(0, g - size))
        event = SolarEvent(
            row_min=r0, row_max=r0 + size,
            col_min=c0, col_max=c0 + size,
            steps_remaining=self.cfg.solar_duration,
        )
        self.solar_events.append(event)
        self._rebuild_solar_mask()
        logger.info(
            "Solar event spawned | rows=%d-%d cols=%d-%d duration=%d",
            r0, r0 + size, c0, c0 + size, self.cfg.solar_duration,
        )

    def _resolve_crater_warnings(self) -> None:
        """Collapse all cells that were warned last step."""
        for warning in self.crater_warnings:
            self._collapse_cell(warning.row, warning.col)
        self.crater_warnings = []

    def _collapse_cell(self, r: int, c: int) -> None:
        self.terrain[r, c] = CellType.OBSTACLE

        for drone in self.active_drones():
            if drone.position[0] == r and drone.position[1] == c:
                self._disable_drone(drone, cause="crater")

        if self.blueprint[r, c] == -1:
            self.blueprint[r, c] = 1   # built cell reverts to needed
            logger.info("Crater destroyed built cell (%d,%d)", r, c)

        logger.debug("Cell (%d,%d) collapsed into crater", r, c)

    def _spawn_crater_warning(self) -> None:
        """Place a one-step warning on a random open, non-blueprint cell."""
        candidates = self._open_non_blueprint_cells()
        if not candidates:
            return

        idx  = int(self.rng.integers(0, len(candidates)))
        r, c = candidates[idx]
        self.terrain[r, c] = CellType.UNSTABLE
        self.crater_warnings.append(CraterWarning(row=r, col=c))
        logger.info("Crater warning placed at (%d,%d)", r, c)

    def _spawn_new_hazards(self) -> None:
        if self.rng.random() < self.cfg.solar_event_prob:
            self._spawn_solar_event()
        if self.rng.random() < self.cfg.crater_prob:
            self._spawn_crater_warning()

    def _disable_drone(self, drone: Drone, cause: str) -> None:
        if drone.status == DroneStatus.DISABLED:
            return
        drone.status          = DroneStatus.DISABLED
        drone.carrying        = False
        drone.repair_progress = {}
        logger.info(
            "Drone %d disabled at (%d,%d) | cause=%s step=%d",
            drone.idx, drone.position[0], drone.position[1],
            cause, self.step_count,
        )
