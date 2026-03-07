"""Utility helpers for LunarEnv."""

from __future__ import annotations

import numpy as np

from lunar_env.types import (
    Action,
    ADJACENCY_DELTAS,
    CellType,
    Drone,
    DroneStatus,
    N_CHANNELS,
)


class UtilsMixin:
    """Mixin with spatial/iteration helpers used across LunarEnv."""

    @property
    def _n_channels(self) -> int:
        return N_CHANNELS

    def _get_drone_positions(self) -> np.ndarray:
        """Return current drone positions as [A, 2] int array."""
        return np.stack([d.position for d in self.drones]).astype(np.int32)

    def _in_bounds_rc(self, r: int, c: int) -> bool:
        g = self.cfg.grid_size
        return 0 <= r < g and 0 <= c < g

    def _is_movement_blocked(self, pos: np.ndarray) -> bool:
        r, c = int(pos[0]), int(pos[1])
        if not self._in_bounds_rc(r, c):
            return True
        return self.terrain[r, c] == CellType.OBSTACLE

    def _on_depot(self, drone: Drone) -> bool:
        r,  c  = int(drone.position[0]),  int(drone.position[1])
        dr, dc = int(self.depot_pos[0]),  int(self.depot_pos[1])
        return dr <= r <= dr + 1 and dc <= c <= dc + 1

    def _agent_count_at(self, r: int, c: int) -> int:
        return sum(
            1 for d in self.drones
            if d.position[0] == r and d.position[1] == c
        )

    def _find_adjacent_disabled_drone(self, drone: Drone) -> Drone | None:
        """Return first disabled drone adjacent to this drone, or None."""
        r, c = drone.position
        for dr, dc in ADJACENCY_DELTAS:
            nr, nc = r + dr, c + dc
            for candidate in self.drones:
                if (candidate.idx != drone.idx
                        and candidate.status == DroneStatus.DISABLED
                        and candidate.position[0] == nr
                        and candidate.position[1] == nc):
                    return candidate
        return None

    def _free_cells_near(
        self, center: np.ndarray, radius: int
    ) -> list[tuple[int, int]]:
        """Return open, non-blueprint cells within radius of center."""
        cr, cc = int(center[0]), int(center[1])
        cells  = []
        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                r, c = cr + dr, cc + dc
                if not self._in_bounds_rc(r, c):
                    continue
                if self.terrain[r, c] != CellType.OPEN:
                    continue
                if self.blueprint[r, c] != 0:
                    continue
                cells.append((r, c))
        return cells

    def _open_non_blueprint_cells(self) -> list[tuple[int, int]]:
        g = self.cfg.grid_size
        return [
            (r, c)
            for r in range(g)
            for c in range(g)
            if self.terrain[r, c] == CellType.OPEN
            and self.blueprint[r, c] == 0
        ]

    def active_drones(self):
        """Yield only drones with ACTIVE status."""
        for drone in self.drones:
            if drone.status == DroneStatus.ACTIVE:
                yield drone

    def _count_active_drones(self) -> int:
        return sum(1 for d in self.drones if d.status == DroneStatus.ACTIVE)

    def _validate_actions(self, actions: np.ndarray) -> None:
        assert len(actions) == self.cfg.n_agents, (
            f"Expected {self.cfg.n_agents} actions, got {len(actions)}"
        )
        assert all(0 <= int(a) < len(Action) for a in actions), (
            f"Actions must be in [0, {len(Action) - 1}]"
        )
