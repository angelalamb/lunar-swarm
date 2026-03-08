"""Core types used by the LunarEnv environment."""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional


logger = __import__("logging").getLogger(__name__)


class Action(IntEnum):
    STAY     = 0
    UP       = 1
    DOWN     = 2
    LEFT     = 3
    RIGHT    = 4
    INTERACT = 5


class DroneStatus(IntEnum):
    ACTIVE   = 0
    DISABLED = 1


class CellType(IntEnum):
    OPEN      = 0
    OBSTACLE  = 1
    UNSTABLE  = 2   # pre-collapse warning, becomes OBSTACLE next step


ACTION_DELTAS: dict[int, tuple[int, int]] = {
    Action.STAY:     ( 0,  0),
    Action.UP:       (-1,  0),
    Action.DOWN:     ( 1,  0),
    Action.LEFT:     ( 0, -1),
    Action.RIGHT:    ( 0,  1),
    Action.INTERACT: ( 0,  0),
}


# Local view channel indices
CH_TERRAIN        = 0
CH_BLUEPRINT      = 1
CH_SOLAR          = 2
CH_AGENTS         = 3
CH_OTHER_DRONES   = 4  # binary: another drone occupies this cell
CH_DISABLED_DRONE = 5  # binary: a disabled drone occupies this cell
N_CHANNELS        = 6


ADJACENCY_DELTAS: list[tuple[int, int]] = [(-1,0),(1,0),(0,-1),(0,1)]

RING_BLUEPRINT_OFFSETS: list[tuple[int, int]] = [
    (-3,-2),(-3,-1),(-3, 0),(-3, 1),(-3, 2),
    (-2, 2),(-1, 2),( 0, 2),( 1, 2),( 2, 2),
    ( 2, 1),( 2, 0),( 2,-1),( 2,-2),
    ( 1,-2),( 0,-2),(-1,-2),(-2,-2),
    (-2,-1),(-2, 1),
]  # 20-cell ring, centre at blueprint_origin


@dataclass
class Drone:
    idx:             int
    position:        np.ndarray          # shape (2,) int
    status:          DroneStatus = DroneStatus.ACTIVE
    carrying:        bool        = False
    repair_progress: dict        = field(default_factory=dict)
    # repair_progress: {target_drone_idx: consecutive_steps}


@dataclass
class SolarEvent:
    row_min: int
    row_max: int
    col_min: int
    col_max: int
    steps_remaining: int


@dataclass
class CraterWarning:
    row: int
    col: int
    # Will collapse next step
