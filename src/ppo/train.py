"""
train.py

PPOTrainer and CLI entry point for LunarSwarm-RL.

Wires together all components — VecEnv, RolloutBuffer, PPOUpdater,
CheckpointManager, MetricLogger — into the main training loop.

Training loop structure:
    while global_step < total_timesteps:
        collect T steps from N envs  →  RolloutBuffer
        compute GAE                  →  buffer.finalise()
        run n_epochs of PPO updates  →  PPOUpdater.update()
        step LR scheduler
        log metrics every log_every updates
        save periodic checkpoint every checkpoint_every updates
        save best-model whenever smoothed reward improves

Usage:
    python train.py                        # default config
    python train.py --total-timesteps 2e6  # quick test run
    python train.py --wandb-run-name ablation-k0
"""

# ---------------------------------------------------------------------------
# Standard library
# ---------------------------------------------------------------------------
import argparse
import logging
import os
import sys
import time
from dataclasses import asdict
from datetime import date
from pathlib import Path

# When invoked as a script (python ppo/train.py), __package__ is None and
# relative imports (from .config import ...) fail. Fix that by adding the
# package root to sys.path and setting __package__ so the package imports work.
if __name__ == "__main__" and __package__ is None:
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    __package__ = "ppo"

# ---------------------------------------------------------------------------
# Third-party
# ---------------------------------------------------------------------------
import numpy as np
import torch

# ---------------------------------------------------------------------------
# Local
# ---------------------------------------------------------------------------
from .config import PPOConfig
from policy import LunarSwarmPolicy, PolicyConfig
from .ppo import PPOUpdater
from .rollout import RolloutBuffer
from .vec_env import VecEnv
from .logger import MetricLogger
from .checkpointing import CheckpointManager

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class PPOTrainer:
    """
    Orchestrates the full PPO training loop for LunarSwarm-RL.

    All components are injected via __init__ so they can be swapped
    independently for testing or ablation studies.

    Usage:
        trainer = PPOTrainer(policy, envs, cfg, policy_cfg)
        trainer.train()
    """

    def __init__(
        self,
        policy:     LunarSwarmPolicy,
        envs:       VecEnv,
        cfg:        PPOConfig,
        policy_cfg: PolicyConfig,
    ) -> None:
        self.policy     = policy
        self.envs       = envs
        self.cfg        = cfg
        self.policy_cfg = policy_cfg
        self.device     = policy.device
        self._build_components()
        self._reset_counters()
        logger.info(
            "PPOTrainer ready | total_timesteps=%d total_updates=%d batch=%d device=%s",
            cfg.total_timesteps, cfg.total_updates, cfg.batch_size, self.device,
        )

    def _build_components(self) -> None:
        """Construct and attach all training sub-components."""
        self.optimiser  = self._build_optimiser()
        self.scheduler  = self._build_lr_scheduler()
        self.buffer     = RolloutBuffer(self.cfg, self.policy_cfg)
        self.updater    = PPOUpdater(self.policy, self.optimiser, self.cfg)
        self.ckpt_mgr   = CheckpointManager(
            self.cfg.checkpoint_dir,
            self.cfg.checkpoint_every,
            self.cfg.reward_window,
        )
        self.metric_log = MetricLogger(
            self.cfg.wandb_project,
            self.cfg.wandb_run_name,
            self.cfg.csv_log_path,
        )

    def _reset_counters(self) -> None:
        """Initialise all mutable training state counters."""
        self._global_step      = 0
        self._update_count     = 0
        self._episode_rewards: list[float] = []

    def train(self) -> None:
        """
        Run the full training loop until total_timesteps is reached.

        Logs to W&B and CSV, saves periodic and best-model checkpoints.
        """
        self.metric_log.init_wandb(self._build_wandb_config())
        obs, positions = self.envs.reset()
        t_start        = time.time()

        logger.info("Training started")

        while self._global_step < self.cfg.total_timesteps:
            obs, positions = self._collect_rollout(obs, positions)
            update_metrics = self._run_ppo_update()
            self.scheduler.step()
            self._maybe_log(update_metrics, t_start)
            self.ckpt_mgr.save_periodic(self.policy, self._update_count)
            self._update_count += 1

        self.ckpt_mgr.save_final(self.policy)
        self.metric_log.finish()
        logger.info(
            "Training complete | steps=%d updates=%d",
            self._global_step, self._update_count,
        )

    # ------------------------------------------------------------------
    # Rollout collection
    # ------------------------------------------------------------------

    def _collect_rollout(
        self, obs: np.ndarray, positions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Collect T steps from all N environments into the rollout buffer.

        Args:
            obs      : [N, A, O]  current observations
            positions: [N, A, 2]  current agent positions

        Returns:
            obs, positions after the final rollout step
        """
        self.policy.eval()
        for _ in range(self.cfg.rollout_steps):
            actions, log_probs, values, _ = self._query_policy(obs, positions)
            next_obs, rewards, dones, infos, next_pos = self.envs.step(actions)
            self.buffer.store(obs, actions, log_probs, rewards, dones, values, positions)
            self._record_completed_episodes(infos)
            self._global_step += self.cfg.n_envs
            obs, positions = next_obs, next_pos

        self._finalise_buffer(obs, positions)
        return obs, positions

    def _query_policy(
        self, obs: np.ndarray, positions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Query the policy for all N environments.

        Args:
            obs      : [N, A, O]
            positions: [N, A, 2]

        Returns:
            actions  : [N, A]
            log_probs: [N, A]
            values   : [N]
            messages : [N, A, msg_dim]
        """
        all_actions, all_log_probs, all_values, all_messages = [], [], [], []
        for i in range(self.cfg.n_envs):
            a, lp, v, m = self.policy.step(obs[i], positions[i])
            all_actions.append(a)
            all_log_probs.append(lp)
            all_values.append(v)
            all_messages.append(m)
        return (
            np.stack(all_actions),
            np.stack(all_log_probs),
            np.stack(all_values).squeeze(-1),
            np.stack(all_messages),
        )

    def _finalise_buffer(
        self, obs: np.ndarray, positions: np.ndarray
    ) -> None:
        """
        Bootstrap the final value and call buffer.finalise() for GAE.

        Args:
            obs      : [N, A, O]  observations after last rollout step
            positions: [N, A, 2]
        """
        _, _, last_values, _ = self._query_policy(obs, positions)
        self.buffer.finalise(last_values)

    def _record_completed_episodes(self, infos: list[dict]) -> None:
        """
        Extract episode rewards from completed episodes in env infos.

        LunarEnv sets 'episode_reward' in info when an episode ends.
        Passes each reward to the checkpoint manager for best-model tracking.
        """
        for info in infos:
            ep_reward = info.get("episode_reward")
            if ep_reward is None:
                continue
            self._episode_rewards.append(float(ep_reward))
            self.ckpt_mgr.save_best_if_improved(self.policy, ep_reward)

    # ------------------------------------------------------------------
    # Update
    # ------------------------------------------------------------------

    def _run_ppo_update(self) -> dict:
        """Switch to train mode and run the PPO update."""
        self.policy.train()
        return self.updater.update(self.buffer)

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def _maybe_log(self, update_metrics: dict, t_start: float) -> None:
        """Log metrics to W&B and CSV every log_every updates."""
        if self._update_count % self.cfg.log_every != 0:
            return
        metrics = self._build_log_metrics(update_metrics, t_start)
        self.metric_log.log(metrics, step=self._global_step)
        self._log_to_console(metrics)

    def _build_log_metrics(self, update_metrics: dict, t_start: float) -> dict:
        """Build the full metrics dict for one log step."""
        elapsed = max(time.time() - t_start, 1e-6)
        metrics = {
            **update_metrics,
            "fps":           self._global_step / elapsed,
            "learning_rate": self.scheduler.get_last_lr()[0],
            "global_step":   self._global_step,
            "update":        self._update_count,
        }

        # Always include mean_episode_reward so the CSV header contains the column
        # even before the first episode completes.
        if self._episode_rewards:
            metrics["mean_episode_reward"] = float(
                np.mean(self._episode_rewards[-50:])
            )
        else:
            metrics["mean_episode_reward"] = float("nan")

        return metrics

    def _log_to_console(self, metrics: dict) -> None:
        """Emit a single INFO line summarising the current update."""
        logger.info(
            "update=%d step=%d fps=%.0f lr=%.2e "
            "policy_loss=%.4f value_loss=%.4f entropy=%.4f "
            "kl=%.5f grad_norm=%.4f",
            metrics["update"],       metrics["global_step"],
            metrics["fps"],          metrics["learning_rate"],
            metrics["policy_loss"],  metrics["value_loss"],
            metrics["entropy"],      metrics["approx_kl"],
            metrics["grad_norm"],
        )

    # ------------------------------------------------------------------
    # Setup helpers
    # ------------------------------------------------------------------

    def _build_optimiser(self) -> torch.optim.Optimizer:
        """Build Adam optimiser over all policy parameters."""
        return torch.optim.Adam(
            self.policy.parameters(),
            lr  = self.cfg.learning_rate,
            eps = 1e-5,
        )

    def _build_lr_scheduler(self) -> torch.optim.lr_scheduler.LambdaLR:
        """Build linear LR decay from learning_rate to 0 over total_updates."""
        total = self.cfg.total_updates

        def linear_decay(update: int) -> float:
            return max(1.0 - update / total, 0.0)

        return torch.optim.lr_scheduler.LambdaLR(
            self.optimiser, lr_lambda=linear_decay
        )

    def _build_wandb_config(self) -> dict:
        """Flatten PPOConfig and PolicyConfig into a W&B config dict."""
        return {**asdict(self.cfg), **asdict(self.policy_cfg)}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments, mapping to PPOConfig and PolicyConfig fields."""
    p = argparse.ArgumentParser(description="Train LunarSwarm-RL with PPO")
    p.add_argument("--total-timesteps", type=int,   default=5_000_000)
    p.add_argument("--n-envs",          type=int,   default=4)
    p.add_argument("--n-epochs",        type=int,   default=4)
    p.add_argument("--lr",              type=float, default=3e-4)
    p.add_argument("--wandb-run-name",  type=str,   default="")
    p.add_argument("--checkpoint-dir",  type=str,   default="checkpoints")
    p.add_argument("--device",          type=str,   default="cpu")
    p.add_argument("--comm-k",        type=int,   default=2)
    p.add_argument("--entropy-coef",  type=float, default=0.01)
    p.add_argument("--csv-log-path", type=str, default="logs/training.csv")
    p.add_argument("--debug",           action="store_true")
    return p.parse_args()


def _configure_logging(debug: bool) -> None:
    """Set up root logger. Called once from main()."""
    logging.basicConfig(
        level   = logging.DEBUG if debug else logging.INFO,
        format  = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt = "%H:%M:%S",
    )


def _unique_csv_log_path(base_path: str) -> str:
    """Generate a non-overwriting CSV log path.

    Creates a file name based on the current date and an incrementing index:
    `training_MM_DD_YYYY_0.csv`, `training_MM_DD_YYYY_1.csv`, etc.

    If the user provides a custom log path (not `training.csv`) that already
    exists, we also avoid overwriting it by applying the same date+index scheme.
    """

    path = Path(base_path)
    parent = path.parent or Path(".")
    parent.mkdir(parents=True, exist_ok=True)

    date_str = date.today().strftime("%m_%d_%Y")
    stem = path.stem
    suffix = path.suffix or ".csv"

    # If the user already passed a date+index style name, keep it as-is.
    if stem.endswith(date_str) and stem.rsplit("_", 1)[-1].isdigit():
        return str(path)

    pattern = f"{stem}_{date_str}_*{suffix}"
    existing = sorted(parent.glob(pattern))

    max_idx = -1
    for f in existing:
        parts = f.stem.split("_")
        if parts and parts[-1].isdigit():
            max_idx = max(max_idx, int(parts[-1]))

    next_idx = max_idx + 1
    return str(parent / f"{stem}_{date_str}_{next_idx}{suffix}")


def _build_env_fns(n_envs: int) -> list:
    """Return a list of zero-argument callables, each constructing a LunarEnv."""
    from lunar_env import LunarEnv, EnvConfig
    return [lambda: LunarEnv(EnvConfig()) for _ in range(n_envs)]


def main() -> None:
    """Entry point: parse args, build components, run training."""
    args = _parse_args()
    _configure_logging(args.debug)

    # Ensure we never overwrite an existing CSV log by using a date+index suffix.
    csv_log_path = args.csv_log_path
    if Path(csv_log_path).name == "training.csv" or Path(csv_log_path).exists():
        csv_log_path = _unique_csv_log_path(csv_log_path)

    ppo_cfg = PPOConfig(
        total_timesteps = args.total_timesteps,
        n_envs          = args.n_envs,
        n_epochs        = args.n_epochs,
        learning_rate   = args.lr,
        entropy_coef    = args.entropy_coef,
        wandb_run_name  = args.wandb_run_name,
        checkpoint_dir  = args.checkpoint_dir,
        csv_log_path    = csv_log_path,
    )
    policy_cfg = PolicyConfig(
        device = args.device,
        comm_k = args.comm_k,
    )

    policy = LunarSwarmPolicy(policy_cfg)
    envs   = VecEnv(_build_env_fns(args.n_envs))

    trainer = PPOTrainer(policy, envs, ppo_cfg, policy_cfg)
    trainer.train()


if __name__ == "__main__":
    main()
