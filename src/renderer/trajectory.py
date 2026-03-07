"""
trajectory.py

Trajectory recording helpers for LunarSwarm-RL.

Loads a trained policy, runs one episode, and saves a list of
frame dicts to disk for replay and GIF export.

Imported by replay.py. Not intended to be run directly.
"""

# ---------------------------------------------------------------------------
# Standard library
# ---------------------------------------------------------------------------
import logging
import pickle
from pathlib import Path

# ---------------------------------------------------------------------------
# Third-party
# ---------------------------------------------------------------------------
import numpy as np

# ---------------------------------------------------------------------------
# Local
# ---------------------------------------------------------------------------
# When executed from the renderer/ directory (e.g., `python replay.py`), the
# repository root may not be on sys.path, so ensure the src/ directory is visible.
import sys
from pathlib import Path

_root = Path(__file__).resolve().parents[1]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from lunar_env import LunarEnv, EnvConfig
from policy import LunarSwarmPolicy, PolicyConfig

logger = logging.getLogger(__name__)


def record_trajectory(
    checkpoint: str,
    out_path:   str,
    comm_k:     int,
    device:     str,
    crater_prob: float | None = None,
) -> None:
    """
    Run one episode with the trained policy and save the trajectory.

    Args:
        checkpoint: path to .pt checkpoint file
        out_path  : path to save trajectory pickle
        comm_k    : bandwidth K for PolicyConfig
        device    : torch device string
    """
    policy, policy_cfg       = _load_policy(checkpoint, comm_k, device)
    env_cfg = EnvConfig()
    if crater_prob is not None:
        env_cfg.crater_prob = crater_prob
    env, obs, pos, state     = _init_recording_state(env_cfg)
    logger.info(
        "Recording trajectory | checkpoint=%s K=%d crater_prob=%.4f",
        checkpoint, comm_k, env_cfg.crater_prob,
    )

    done = False
    while not done:
        obs, pos, done, state = _record_step(
            policy, policy_cfg, env, obs, pos, state, comm_k
        )

    logger.info(
        "Recorded %d frames | final_reward=%.2f",
        len(state["frames"]), state["cum_reward"],
    )
    _save_trajectory(state["frames"], out_path)


def _load_policy(
    checkpoint: str, comm_k: int, device: str
) -> tuple[LunarSwarmPolicy, PolicyConfig]:
    """Load policy weights from checkpoint."""
    import torch
    policy_cfg = PolicyConfig(device=device, comm_k=comm_k)
    policy     = LunarSwarmPolicy(policy_cfg)
    policy.load_state_dict(torch.load(checkpoint, map_location=device))
    policy.eval()
    return policy, policy_cfg


def _init_recording_state(env_cfg: EnvConfig) -> tuple:
    """Initialise env and mutable recording state dict."""
    env        = LunarEnv(env_cfg)
    obs, pos   = env.reset()
    built_mask = np.zeros((env.cfg.grid_size, env.cfg.grid_size), dtype=bool)
    state      = {"frames": [], "step": 0, "cum_reward": 0.0, "built_mask": built_mask}
    return env, obs, pos, state


def _record_step(
    policy:     LunarSwarmPolicy,
    policy_cfg: PolicyConfig,
    env:        LunarEnv,
    obs:        np.ndarray,
    pos:        np.ndarray,
    state:      dict,
    comm_k:     int,
) -> tuple:
    """Step policy and env once, append frame to state."""
    actions, _, _, messages = policy.step(obs, pos)
    comm_links  = _extract_comm_links(messages, pos, policy_cfg)
    frame       = _build_frame(
        env, pos, actions, comm_links,
        state["built_mask"], state["cum_reward"],
        0, state["step"], comm_k,
    )
    state["frames"].append(frame)
    obs, rewards, done, info, pos = env.step(actions)
    state["cum_reward"] += float(np.mean(rewards))
    state["step"]       += 1
    _update_built_mask(state["built_mask"], info, env)
    return obs, pos, done, state


def _extract_comm_links(
    messages:   np.ndarray,
    positions:  np.ndarray,
    policy_cfg: PolicyConfig,
) -> list[tuple[int, int]]:
    """
    Return (sender, receiver) pairs for active comm links this step.

    Uses Chebyshev distance + comm_k to mirror CommRouter behaviour.
    """
    links = []
    n     = policy_cfg.n_agents
    for i in range(n):
        distances = []
        for j in range(n):
            if i == j:
                continue
            dist = int(np.abs(positions[i] - positions[j]).max())
            if dist <= policy_cfg.comm_radius:
                distances.append((dist, j))
        distances.sort()
        for _, j in distances[:policy_cfg.comm_k]:
            links.append((i, j))
    return links


def _build_frame(
    env:        LunarEnv,
    positions:  np.ndarray,
    actions:    np.ndarray,
    comm_links: list,
    built_mask: np.ndarray,
    reward:     float,
    episode:    int,
    step:       int,
    comm_k:     int,
) -> dict:
    """Snapshot all render-relevant state into a serialisable dict."""
    return {
        "terrain":         env.terrain.copy(),
        "solar_mask":      env.solar_mask.copy(),
        "blueprint":       env.blueprint.copy(),
        "built_mask":      built_mask.copy(),
        "crater_warnings": [[w.row, w.col] for w in env.crater_warnings],
        "depot_pos":       list(env.depot_pos),
        "depot_stock":     env.depot_stock,
        "agent_positions": [list(p) for p in positions],
        "agent_statuses":  [d.status.name for d in env.drones],
        "agent_carrying":  [d.carrying for d in env.drones],
        "comm_links":      comm_links,
        "reward":          reward,
        "episode":         episode,
        "step":            step,
        "comm_k":          comm_k,
    }


def _update_built_mask(
    built_mask: np.ndarray, info: dict, env: LunarEnv
) -> None:
    """Update built_mask to match which blueprint cells have been built.

    The environment represents built blueprint cells as `-1` in the `blueprint`
    array. Use that to derive the mask instead of relying on the `cells_built`
    count (which lacks per-cell information).
    """
    built_mask[:, :] = env.blueprint == -1


def _save_trajectory(frames: list, out_path: str) -> None:
    """Pickle trajectory frames to disk."""
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump(frames, f)
    logger.info("Trajectory saved | path=%s frames=%d", out_path, len(frames))
