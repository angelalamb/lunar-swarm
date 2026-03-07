"""Environment initialisation helpers for LunarEnv."""

from __future__ import annotations

import logging
import numpy as np

from lunar_env.config import EnvConfig
from lunar_env.types import Drone, RING_BLUEPRINT_OFFSETS

logger = logging.getLogger(__name__)


class InitMixin:
    """Mixin with LunarEnv initialisation and config validation methods."""

    def _validate_config(self) -> None:
        g = self.cfg.grid_size
        assert g >= 12,              "Grid must be at least 12×12"
        assert self.cfg.n_agents >= 1, "Need at least 1 agent"
        assert self.cfg.depot_stock > 0, "Depot stock must be positive"
        logger.debug("Config validated")

    def _compute_obs_dim(self) -> int:
        local_view_size = (self.view_size ** 2) * self._n_channels
        own_state_size  = 5   # norm_r, norm_c, carrying, repair_active, disabled
        all_drones_size = self.cfg.n_agents * 5  # same 5 fields per drone
        depot_state_size = 3  # norm_r, norm_c, stock_fraction
        return local_view_size + own_state_size + all_drones_size + depot_state_size

    def _init_terrain(self) -> None:
        g = self.cfg.grid_size
        self.terrain = np.zeros((g, g), dtype=np.int32)
        logger.debug("Terrain initialised | shape=%s", self.terrain.shape)

    def _place_depot(self) -> None:
        g = self.cfg.grid_size
        # Depot 2×2 block in upper-left corner with 2-cell padding
        self.depot_pos = np.array([2, 2], dtype=np.int32)
        logger.debug("Depot placed at %s", self.depot_pos.tolist())

    def _place_blueprint(self) -> None:
        g = self.cfg.grid_size
        self.blueprint = np.zeros((g, g), dtype=np.int32)

        # Blueprint centred in lower-right corner with ~3-cell edge padding
        origin_r = g - 5
        origin_c = g - 5

        placed = 0
        for dr, dc in RING_BLUEPRINT_OFFSETS:
            r, c = origin_r + dr, origin_c + dc
            if self._in_bounds_rc(r, c):
                self.blueprint[r, c] = 1
                placed += 1

        logger.debug("Blueprint placed | cells=%d origin=(%d,%d)", placed, origin_r, origin_c)

    def _place_drones(self) -> None:
        free = self._free_cells_near(self.depot_pos, radius=4)
        assert len(free) >= self.cfg.n_agents, "Not enough free cells near depot for drones"

        indices = self.rng.choice(len(free), size=self.cfg.n_agents, replace=False)
        self.drones = [
            Drone(idx=i, position=np.array(free[indices[i]], dtype=np.int32))
            for i in range(self.cfg.n_agents)
        ]
        logger.debug(
            "Drones placed | positions=%s",
            [d.position.tolist() for d in self.drones],
        )

    def _init_hazard_state(self) -> None:
        self.solar_events    = []
        self.crater_warnings = []
        self.solar_mask      = np.zeros(
            (self.cfg.grid_size, self.cfg.grid_size), dtype=bool
        )
        logger.debug("Hazard state initialised")
