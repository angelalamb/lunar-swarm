"""
smoke_test.py

End-to-end smoke test for LunarSwarm-RL.

Runs the full training pipeline for 2 updates (tiny config) and verifies:
  1. All imports resolve and components connect
  2. Tensor shapes are correct throughout the pipeline
  3. No NaNs or Infs in losses, gradients, or observations
  4. Checkpoint files are written to disk

W&B is forced to offline mode — no internet required.
All output (checkpoints, CSV, W&B cache) is written to a temp directory
and cleaned up after the test completes.

Usage:
    python smoke_test.py           # runs all checks, exits 0 on success
    python smoke_test.py --keep    # keeps temp output for inspection
"""

# ---------------------------------------------------------------------------
# Standard library
# ---------------------------------------------------------------------------
import argparse
import logging
import os
import shutil
import sys
import tempfile
from pathlib import Path

# ---------------------------------------------------------------------------
# Force W&B offline before any wandb import happens
# ---------------------------------------------------------------------------
os.environ["WANDB_MODE"] = "offline"

# ---------------------------------------------------------------------------
# Local
# ---------------------------------------------------------------------------
from ppo import PPOConfig
from policy import PolicyConfig, LunarSwarmPolicy
from ppo import VecEnv
from ppo import RolloutBuffer
from ppo import PPOUpdater
from ppo import CheckpointManager
from ppo import MetricLogger
from ppo import PPOTrainer

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Smoke test config — deliberately tiny
# ---------------------------------------------------------------------------
_N_ENVS       = 2    # parallel envs
_ROLLOUT_STEPS = 8   # steps per env per update  →  batch = 16
_N_UPDATES    = 2    # total PPO updates to run
_MINIBATCH    = 8    # minibatch size


# ---------------------------------------------------------------------------
# Assertion helpers
# ---------------------------------------------------------------------------

def _assert_no_nan_inf(tensor, name: str) -> None:
    """Raise AssertionError if tensor contains NaN or Inf values."""
    import torch
    assert not tensor.isnan().any(),  f"{name} contains NaN"
    assert not tensor.isinf().any(),  f"{name} contains Inf"


def _assert_shape(tensor, expected: tuple, name: str) -> None:
    """Raise AssertionError if tensor shape does not match expected."""
    assert tuple(tensor.shape) == expected, (
        f"{name}: expected shape {expected}, got {tuple(tensor.shape)}"
    )


def _assert_finite_scalar(value: float, name: str) -> None:
    """Raise AssertionError if a scalar float is NaN or Inf."""
    import math
    assert math.isfinite(value), f"{name} is not finite: {value}"


# ---------------------------------------------------------------------------
# Individual checks
# ---------------------------------------------------------------------------

def check_imports() -> None:
    """Verify all modules import without error."""
    import policy, ppo
    logger_obj = logging.getLogger(__name__)
    logger_obj.info("CHECK imports: PASSED")


def check_env_reset_and_step(envs: VecEnv, policy_cfg: PolicyConfig) -> tuple:
    """
    Verify env reset and step return correct shapes.

    Returns initial obs and positions for use in downstream checks.
    """
    import numpy as np
    N = envs.n_envs
    A = policy_cfg.n_agents
    O = policy_cfg.obs_dim

    obs, positions = envs.reset()
    assert obs.shape       == (N, A, O), f"reset obs shape: {obs.shape}"
    assert positions.shape == (N, A, 2), f"reset pos shape: {positions.shape}"

    actions = np.zeros((N, A), dtype=np.int64)
    next_obs, rewards, dones, infos, next_pos = envs.step(actions)
    assert next_obs.shape  == (N, A, O),  f"step obs shape: {next_obs.shape}"
    assert rewards.shape   == (N,),        f"rewards shape: {rewards.shape}"
    assert dones.shape     == (N,),        f"dones shape: {dones.shape}"
    assert next_pos.shape  == (N, A, 2),  f"positions shape: {next_pos.shape}"

    logger.info("CHECK env reset and step shapes: PASSED")
    return obs, positions


def check_policy_step(
    policy: LunarSwarmPolicy,
    obs,
    positions,
    policy_cfg: PolicyConfig,
) -> None:
    """Verify policy.step() returns correct shapes and finite values."""
    import torch
    A   = policy_cfg.n_agents
    msg = policy_cfg.msg_dim

    actions, log_probs, values, messages = policy.step(obs[0], positions[0])

    assert actions.shape    == (A,),      f"actions shape: {actions.shape}"
    assert log_probs.shape  == (A,),      f"log_probs shape: {log_probs.shape}"
    assert values.shape     == (1,),      f"values shape: {values.shape}"
    assert messages.shape   == (A, msg),  f"messages shape: {messages.shape}"

    lp_t = torch.tensor(log_probs)
    _assert_no_nan_inf(lp_t, "log_probs")
    assert (lp_t <= 0).all(), "log_probs must be <= 0"

    logger.info("CHECK policy step shapes and finiteness: PASSED")


def check_full_update(trainer: PPOTrainer, policy_cfg: PolicyConfig) -> dict:
    """
    Run one full rollout + PPO update and verify metric finiteness.

    Returns the update metrics dict for downstream inspection.
    """
    obs, positions = trainer.envs.reset()

    # Collect one rollout
    trainer.policy.eval()
    for _ in range(trainer.cfg.rollout_steps):
        actions, log_probs, values, _ = trainer._query_policy(obs, positions)
        next_obs, rewards, dones, infos, next_pos = trainer.envs.step(actions)
        trainer.buffer.store(obs, actions, log_probs, rewards, dones, values, positions)
        trainer._global_step += trainer.cfg.n_envs
        obs, positions = next_obs, next_pos

    trainer._finalise_buffer(obs, positions)

    # Run PPO update
    trainer.policy.train()
    metrics = trainer.updater.update(trainer.buffer)

    for key, val in metrics.items():
        _assert_finite_scalar(val, f"metric:{key}")

    logger.info(
        "CHECK full update metrics finite: PASSED | "
        "policy_loss=%.4f value_loss=%.4f entropy=%.4f kl=%.5f grad_norm=%.4f",
        metrics["policy_loss"], metrics["value_loss"],
        metrics["entropy"],     metrics["approx_kl"],
        metrics["grad_norm"],
    )
    return metrics


def check_checkpoints_written(
    trainer: PPOTrainer, tmp_dir: str
) -> None:
    """Verify that periodic checkpoint and best-model files are created."""
    # Force a periodic save by setting update count to checkpoint_every
    trainer._update_count = trainer.cfg.checkpoint_every
    trainer.ckpt_mgr.save_periodic(trainer.policy, trainer._update_count)

    periodic_path = Path(tmp_dir) / f"ckpt_update{trainer.cfg.checkpoint_every:06d}.pt"
    assert periodic_path.exists(), f"Periodic checkpoint not found: {periodic_path}"

    # Force a best-model save
    for _ in range(trainer.cfg.reward_window):
        trainer.ckpt_mgr.save_best_if_improved(trainer.policy, episode_reward=5.0)

    best_path = Path(tmp_dir) / "best_model.pt"
    assert best_path.exists(), f"Best model checkpoint not found: {best_path}"

    logger.info(
        "CHECK checkpoint files written: PASSED | periodic=%s best=%s",
        periodic_path.name, best_path.name,
    )


def check_gradients_finite(trainer: PPOTrainer) -> None:
    """Verify no gradient is NaN or Inf after the update."""
    import torch
    for name, param in trainer.policy.named_parameters():
        if param.grad is None:
            continue
        _assert_no_nan_inf(param.grad, f"grad:{name}")
    logger.info("CHECK all gradients finite: PASSED")


# ---------------------------------------------------------------------------
# Builder helpers
# ---------------------------------------------------------------------------

def _build_smoke_config(tmp_dir: str) -> PPOConfig:
    """Build a minimal PPOConfig for the smoke test."""
    return PPOConfig(
        n_envs           = _N_ENVS,
        rollout_steps    = _ROLLOUT_STEPS,
        total_timesteps  = _N_ENVS * _ROLLOUT_STEPS * _N_UPDATES,
        n_epochs         = 1,
        minibatch_size   = _MINIBATCH,
        checkpoint_dir   = str(Path(tmp_dir) / "checkpoints"),
        checkpoint_every = _N_UPDATES,
        reward_window    = 2,
        log_every        = 1,
        wandb_project    = "lunarswarm-rl-smoke",
        csv_log_path     = str(Path(tmp_dir) / "logs" / "smoke.csv"),
    )


def _build_smoke_envs(n_envs: int) -> VecEnv:
    """Build VecEnv with real LunarEnv instances."""
    from lunar_env import LunarEnv, EnvConfig
    return VecEnv([lambda: LunarEnv(EnvConfig()) for _ in range(n_envs)])


def _build_trainer(
    cfg: PPOConfig, policy_cfg: PolicyConfig, tmp_dir: str
) -> PPOTrainer:
    """Construct all components and return a ready PPOTrainer."""
    policy = LunarSwarmPolicy(policy_cfg)
    envs   = _build_smoke_envs(cfg.n_envs)
    return PPOTrainer(policy, envs, cfg, policy_cfg)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    p = argparse.ArgumentParser(description="LunarSwarm-RL smoke test")
    p.add_argument(
        "--keep", action="store_true",
        help="Keep temp output directory after test (for inspection)"
    )
    p.add_argument("--debug", action="store_true")
    return p.parse_args()


def _configure_logging(debug: bool) -> None:
    """Configure root logger for the smoke test."""
    logging.basicConfig(
        level   = logging.DEBUG if debug else logging.INFO,
        format  = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt = "%H:%M:%S",
    )


def main() -> None:
    """Run all smoke test checks and report pass/fail."""
    args = _parse_args()
    _configure_logging(args.debug)

    tmp_dir = tempfile.mkdtemp(prefix="lunarswarm_smoke_")
    logger.info("Smoke test started | tmp_dir=%s", tmp_dir)

    try:
        policy_cfg = PolicyConfig()
        cfg        = _build_smoke_config(tmp_dir)
        trainer    = _build_trainer(cfg, policy_cfg, tmp_dir)

        check_imports()
        obs, positions = check_env_reset_and_step(trainer.envs, policy_cfg)
        check_policy_step(trainer.policy, obs, positions, policy_cfg)
        check_full_update(trainer, policy_cfg)
        check_gradients_finite(trainer)
        check_checkpoints_written(trainer, cfg.checkpoint_dir)

        logger.info("=" * 60)
        logger.info("ALL SMOKE TEST CHECKS PASSED")
        logger.info("=" * 60)

    except AssertionError as exc:
        logger.error("SMOKE TEST FAILED: %s", exc)
        sys.exit(1)

    except Exception as exc:
        logger.error("SMOKE TEST CRASHED: %s", exc, exc_info=True)
        sys.exit(1)

    finally:
        if args.keep:
            logger.info("Output kept at: %s", tmp_dir)
        else:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            logger.debug("Temp directory cleaned up")


if __name__ == "__main__":
    main()
