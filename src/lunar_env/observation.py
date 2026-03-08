"""Observation construction logic for LunarEnv."""

from __future__ import annotations

import numpy as np

from lunar_env.types import (
    CH_AGENTS,
    CH_BLUEPRINT,
    CH_DISABLED_DRONE,
    CH_OTHER_DRONES,
    CH_SOLAR,
    CH_TERRAIN,
    Drone,
    DroneStatus,
)


class ObservationMixin:
    """Mixin with observation creation and encoding methods."""

    def _build_all_observations(self) -> np.ndarray:
        """Build observation matrix [N, obs_dim]."""
        return np.stack(
            [self._build_single_observation(drone) for drone in self.drones],
            axis=0,
        ).astype(np.float32)

    def _build_single_observation(self, drone: Drone) -> np.ndarray:
        local_view  = self._extract_local_view(drone)
        own_state   = self._encode_own_state(drone)
        all_drones  = self._encode_all_drone_states(drone)
        depot_state = self._encode_depot_state()
        return np.concatenate([
            local_view.flatten(), own_state, all_drones, depot_state
        ])

    def _extract_local_view(self, drone: Drone) -> np.ndarray:
        """Build (N_CHANNELS, view_size, view_size) local view centred on drone."""
        r, c   = drone.position
        radius = self.cfg.local_view_radius
        size   = self.view_size
        view   = np.full((self._n_channels, size, size), -1.0, dtype=np.float32)

        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                nr, nc = r + dr, c + dc
                vi, vj = dr + radius, dc + radius
                if not self._in_bounds_rc(nr, nc):
                    continue
                count = self._agent_count_at(nr, nc)
                other = count - (1 if (nr, nc) == (int(drone.position[0]), int(drone.position[1])) else 0)
                disabled_here = any(
                    d.status == DroneStatus.DISABLED
                    for d in self.drones
                    if int(d.position[0]) == nr and int(d.position[1]) == nc
                    and d.idx != drone.idx
                )
                view[CH_TERRAIN,        vi, vj] = self.terrain[nr, nc] / 2.0
                view[CH_BLUEPRINT,      vi, vj] = float(self.blueprint[nr, nc])
                view[CH_SOLAR,          vi, vj] = float(self.solar_mask[nr, nc])
                view[CH_AGENTS,         vi, vj] = count / self.cfg.n_agents
                view[CH_OTHER_DRONES,   vi, vj] = float(other > 0)
                view[CH_DISABLED_DRONE, vi, vj] = float(disabled_here)

        return view

    def _encode_own_state(self, drone: Drone) -> np.ndarray:
        g = self.cfg.grid_size - 1
        repair_active = 1.0 if drone.repair_progress else 0.0
        return np.array([
            drone.position[0] / g,
            drone.position[1] / g,
            float(drone.carrying),
            repair_active,
            float(drone.status == DroneStatus.DISABLED),
        ], dtype=np.float32)

    def _encode_all_drone_states(self, observer: Drone) -> np.ndarray:
        """Encode all drones' states as a flat vector."""
        g      = self.cfg.grid_size - 1
        states = []
        for drone in self.drones:
            states.extend([
                drone.position[0] / g,
                drone.position[1] / g,
                float(drone.carrying),
                float(bool(drone.repair_progress)),
                float(drone.status == DroneStatus.DISABLED),
            ])
        return np.array(states, dtype=np.float32)

    def _encode_depot_state(self) -> np.ndarray:
        g = self.cfg.grid_size - 1
        return np.array([
            self.depot_pos[0] / g,
            self.depot_pos[1] / g,
            self.depot_stock / self.cfg.depot_stock,
        ], dtype=np.float32)
