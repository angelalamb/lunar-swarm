"""Configuration objects for the LunarEnv environment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class EnvConfig:
    grid_size:          int   = 30
    n_agents:           int   = 6
    local_view_radius:  int   = 3        # 7×7 local view
    max_steps:          int   = 300
    depot_stock:        int   = 30       # finite materials
    repair_steps:       int   = 3        # consecutive adjacent steps to rescue
    comm_radius:        int   = 5        # max distance for message passing
    solar_event_prob:   float = 0.01     # per-step probability of new solar event
    solar_duration:     int   = 20       # steps a solar event lasts
    crater_prob:        float = 0.008    # per-step probability of new crater warning
    seed:               Optional[int] = None
