"""LunarSwarm multi-agent lunar base construction environment."""

from __future__ import annotations

import logging
import numpy as np

from lunar_env.config import EnvConfig
from lunar_env.actions import ActionMixin
from lunar_env.episode import EpisodeMixin
from lunar_env.hazards import HazardMixin
from lunar_env.initialisation import InitMixin
from lunar_env.observation import ObservationMixin
from lunar_env.types import CraterWarning, Drone, SolarEvent
from lunar_env.utils import UtilsMixin

logger = logging.getLogger(__name__)


class LunarEnv(
    InitMixin,
    UtilsMixin,
    ActionMixin,
    HazardMixin,
    ObservationMixin,
    EpisodeMixin,
):
    """Cooperative multi-agent lunar base construction environment.

    reset() -> initial observations [N, obs_dim]
    step(actions) -> (observations, rewards, dones, info, positions)
    """

    def __init__(self, config: EnvConfig = EnvConfig()) -> None:
        self.cfg = config
        self.rng = np.random.default_rng(config.seed)

        self._validate_config()

        self.view_size = 2 * config.local_view_radius + 1
        self.obs_dim   = self._compute_obs_dim()

        # Runtime state — initialised in reset()
        self.terrain:         np.ndarray   = np.array([])   # [H, W] CellType int
        self.blueprint:       np.ndarray   = np.array([])   # [H, W] int: 0=none,1=needed,-1=built
        self.solar_mask:      np.ndarray   = np.array([])   # [H, W] bool active radiation
        self.drones:          list[Drone]  = []
        self.solar_events:    list[SolarEvent]    = []
        self.crater_warnings: list[CraterWarning] = []
        self.depot_pos:       np.ndarray   = np.array([])   # (2,) int
        self.depot_stock:     int          = 0
        self.step_count:      int          = 0
        self.episode_done:    bool         = False
        # Accumulate reward over the episode for logging / checkpointing
        self.episode_reward:  float        = 0.0

        logger.info(
            "LunarEnv created | grid=%dx%d agents=%d obs_dim=%d max_steps=%d depot_stock=%d",
            config.grid_size, config.grid_size, config.n_agents,
            self.obs_dim, config.max_steps, config.depot_stock,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def reset(self) -> tuple[np.ndarray, np.ndarray]:
        """Reset to initial state.

        Returns:
            obs       : [N, obs_dim]
            positions : [A, 2]
        """
        logger.debug("Resetting environment")
        self._init_terrain()
        self._place_depot()
        self._place_blueprint()
        self._place_drones()
        self._init_hazard_state()
        self.depot_stock     = self.cfg.depot_stock
        self.step_count      = 0
        self.episode_done    = False
        self.episode_reward  = 0.0

        obs = self._build_all_observations()
        positions = self._get_drone_positions()
        logger.info(
            "Reset complete | blueprint_cells=%d depot_stock=%d",
            int((self.blueprint == 1).sum()), self.depot_stock,
        )
        return obs, positions

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, bool, dict, np.ndarray]:
        """Advance one timestep.

        Args:
            actions: int array [N]

        Returns:
            observations [N, obs_dim], rewards [N], dones (scalar), info dict, positions [A, 2]
        """
        self._validate_actions(actions)

        events = self._apply_actions(actions)
        self._advance_solar_events()
        self._resolve_crater_warnings()
        self._spawn_new_hazards()
        self._apply_solar_damage()

        reward = self._compute_reward(events)
        self.episode_reward += float(reward)
        rewards = np.full(self.cfg.n_agents, reward, dtype=np.float32)

        self.step_count += 1
        self.episode_done = self._check_episode_done(events)
        dones = self.episode_done  # scalar bool — VecEnv expects per-env done, not per-agent

        obs  = self._build_all_observations()
        info = self._build_info(events, reward)

        logger.debug(
            "step=%d reward=%.3f built=%d/%d stock=%d active=%d done=%s",
            self.step_count, reward,
            int((self.blueprint == -1).sum()),
            int((self.blueprint != 0).sum()),
            self.depot_stock,
            self._count_active_drones(),
            self.episode_done,
        )
        positions = self._get_drone_positions()
        return obs, rewards, dones, info, positions
