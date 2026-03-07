"""
logger.py

Dual-sink metric logger for LunarSwarm-RL training.

W&B is the primary sink — used for real-time training curves, run
comparison, and portfolio visualisations. CSV is the fallback — written
simultaneously so training is never blocked by W&B outages or network
issues.

W&B is initialised lazily (call init_wandb() before training starts).
If W&B is unavailable or fails mid-run, the logger silently continues
with CSV only and emits a warning.

Public API:
    metric_log = MetricLogger(ppo_cfg)
    metric_log.init_wandb(config_dict)
    metric_log.log({"policy_loss": 0.1, ...}, step=1024)
    metric_log.finish()
"""

# ---------------------------------------------------------------------------
# Standard library
# ---------------------------------------------------------------------------
import csv
import logging
from pathlib import Path

# ---------------------------------------------------------------------------
# Third-party
# ---------------------------------------------------------------------------
import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional W&B — graceful fallback if not installed / not logged in
# ---------------------------------------------------------------------------
try:
    import wandb
    _WANDB_AVAILABLE = True
except ImportError:
    _WANDB_AVAILABLE = False
    logger.warning("wandb not installed — metrics will be CSV only")


class MetricLogger:
    """
    Writes training metrics to W&B (primary) and a local CSV (fallback).

    init_wandb() must be called once before log() to initialise the W&B run.
    If W&B is unavailable, all calls are silently forwarded to CSV only.
    """

    def __init__(self, wandb_project: str, wandb_run_name: str, csv_log_path: str) -> None:
        self._wandb_project  = wandb_project
        self._wandb_run_name = wandb_run_name
        self._wandb_ok       = False
        self._csv_file       = None
        self._csv_writer     = None
        self._csv_header_written = False
        self._init_csv(csv_log_path)
        logger.info(
            "MetricLogger ready | wandb_available=%s csv=%s",
            _WANDB_AVAILABLE, csv_log_path,
        )

    def init_wandb(self, config_dict: dict) -> None:
        """
        Initialise the W&B run with the given hyperparameter config.

        Safe to call even if wandb is not installed — falls back silently.

        Args:
            config_dict: flat dict of hyperparameters to log in W&B
        """
        if not _WANDB_AVAILABLE:
            return
        try:
            wandb.init(
                project = self._wandb_project,
                name    = self._wandb_run_name or None,
                config  = config_dict,
            )
            self._wandb_ok = True
            logger.info("W&B run initialised | project=%s", self._wandb_project)
        except Exception as exc:
            logger.warning("W&B init failed (%s) — CSV only", exc)

    def log(self, metrics: dict, step: int) -> None:
        """
        Log a dict of scalar metrics at the given global step.

        Writes to both W&B and CSV. W&B failures are non-fatal.

        Args:
            metrics: dict of metric_name → scalar value
            step   : global environment timestep
        """
        self._log_to_wandb(metrics, step)
        self._log_to_csv(metrics, step)

    def finish(self) -> None:
        """Close all logging sinks cleanly at the end of training."""
        if self._wandb_ok:
            wandb.finish()
        if self._csv_file is not None:
            self._csv_file.close()
        logger.info("MetricLogger closed")

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _init_csv(self, path: str) -> None:
        """Create the CSV log file ready for writing."""
        csv_path = Path(path)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._csv_file   = open(csv_path, "w", newline="")
        self._csv_writer = csv.writer(self._csv_file)
        logger.debug("CSV log opened | path=%s", csv_path)

    def _log_to_wandb(self, metrics: dict, step: int) -> None:
        """Write metrics to W&B. Disables W&B on failure."""
        if not self._wandb_ok:
            return
        try:
            wandb.log(metrics, step=step)
        except Exception as exc:
            logger.warning("W&B log failed at step %d: %s — switching to CSV only", step, exc)
            self._wandb_ok = False

    def _log_to_csv(self, metrics: dict, step: int) -> None:
        """Append one row to the CSV file, writing the header on first call."""
        if self._csv_writer is None:
            return
        row = {"step": step, **metrics}
        if not self._csv_header_written:
            self._csv_writer.writerow(row.keys())
            self._csv_header_written = True
        self._csv_writer.writerow(row.values())
        self._csv_file.flush()
