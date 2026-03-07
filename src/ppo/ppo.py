"""
ppo.py

PPO update engine and configuration for LunarSwarm-RL.

This module contains only the update logic — loss computation, advantage
normalisation, gradient clipping, and optimiser step. It has no knowledge
of environment stepping, rollout collection, or logging.

Key decisions (full rationale in architecture doc v4, sections 6-7):
  - Advantage normalisation: zero mean / unit std per minibatch
  - Value loss: plain MSE on GAE returns
  - Gradient clipping: global L2 norm <= 0.5
  - Entropy coefficient: fixed 0.01
  - No early stopping on KL — logged as diagnostic only

Public API:
    updater = PPOUpdater(policy, optimiser, cfg)
    metrics = updater.update(buffer)   # returns dict of scalar metrics
"""

# ---------------------------------------------------------------------------
# Standard library
# ---------------------------------------------------------------------------
import logging

# ---------------------------------------------------------------------------
# Third-party
# ---------------------------------------------------------------------------
import numpy as np
import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Local
# ---------------------------------------------------------------------------
from .config import PPOConfig
from policy import LunarSwarmPolicy
from .rollout import RolloutBuffer

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# PPO update engine
# ---------------------------------------------------------------------------

class PPOUpdater:
    """
    Executes the PPO parameter update given a finalised RolloutBuffer.

    Runs n_epochs passes over the buffer, each pass shuffled into
    minibatches of size minibatch_size.

    Returns a dict of averaged scalar metrics for logging:
        policy_loss, value_loss, entropy, approx_kl, grad_norm, clip_fraction
    """

    def __init__(
        self,
        policy:    LunarSwarmPolicy,
        optimiser: torch.optim.Optimizer,
        cfg:       PPOConfig,
    ) -> None:
        self.policy    = policy
        self.optimiser = optimiser
        self.cfg       = cfg
        self.device    = policy.device
        logger.info(
            "PPOUpdater ready | epochs=%d minibatch=%d clip_eps=%.2f",
            cfg.n_epochs, cfg.minibatch_size, cfg.clip_epsilon,
        )

    def update(self, buffer: RolloutBuffer) -> dict:
        """
        Run all PPO epochs over the buffer.

        Args:
            buffer: finalised RolloutBuffer (GAE already computed)

        Returns:
            dict with keys: policy_loss, value_loss, entropy,
                            approx_kl, grad_norm, clip_fraction
        """
        accumulator: dict[str, list[float]] = {
            k: [] for k in
            ("policy_loss", "value_loss", "entropy",
             "approx_kl", "grad_norm", "clip_fraction")
        }
        for epoch in range(self.cfg.n_epochs):
            self._run_epoch(buffer, accumulator, epoch)
        return self._average_metrics(accumulator)

    def _run_epoch(
        self,
        buffer:      RolloutBuffer,
        accumulator: dict[str, list[float]],
        epoch:       int,
    ) -> None:
        """Iterate all minibatches for one PPO epoch."""
        for batch in buffer.iterate_minibatches(self.device):
            step_metrics = self._update_on_minibatch(batch)
            for k, v in step_metrics.items():
                accumulator[k].append(v)
        logger.debug("PPO epoch %d complete", epoch)

    def _update_on_minibatch(self, batch: dict) -> dict:
        """
        Compute total loss and step the optimiser for one minibatch.

        Args:
            batch: dict from RolloutBuffer.iterate_minibatches()

        Returns:
            dict of scalar metric values for this minibatch
        """
        advantages      = self._normalise_advantages(batch["advantages"])
        team_advantages = advantages.repeat_interleave(self.policy.cfg.n_agents)

        log_probs_new, entropy, values_new = self.policy.evaluate(
            batch["obs"].view(-1, self.policy.cfg.obs_dim),
            batch["actions"].view(-1),
            batch["positions"],
        )

        policy_loss, clip_frac, approx_kl = self._compute_policy_loss(
            batch["log_probs"].view(-1), log_probs_new, team_advantages
        )
        value_loss   = self._compute_value_loss(values_new, batch["returns"])
        entropy_loss = self._compute_entropy_loss(entropy)

        total_loss = policy_loss + value_loss - entropy_loss
        grad_norm  = self._step_optimiser(total_loss)

        return {
            "policy_loss":   policy_loss.item(),
            "value_loss":    value_loss.item(),
            "entropy":       entropy.mean().item(),
            "approx_kl":     approx_kl,
            "grad_norm":     grad_norm,
            "clip_fraction": clip_frac,
        }

    def _normalise_advantages(self, advantages: torch.Tensor) -> torch.Tensor:
        """
        Normalise advantages to zero mean and unit std within the minibatch.

        Args:
            advantages: [B]

        Returns:
            [B] normalised advantages
        """
        return (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    def _compute_policy_loss(
        self,
        old_log_probs: torch.Tensor,
        new_log_probs: torch.Tensor,
        advantages:    torch.Tensor,
    ) -> tuple[torch.Tensor, float, float]:
        """
        PPO clipped surrogate objective.

        Args:
            old_log_probs: [B*A]
            new_log_probs: [B*A]
            advantages   : [B*A]  broadcast team advantages

        Returns:
            (loss tensor, clip_fraction, approx_kl)
        """
        log_ratio = new_log_probs - old_log_probs
        ratio     = log_ratio.exp()

        surr1 = ratio * advantages
        surr2 = torch.clamp(
            ratio,
            1.0 - self.cfg.clip_epsilon,
            1.0 + self.cfg.clip_epsilon,
        ) * advantages

        loss      = -torch.min(surr1, surr2).mean()
        clip_frac = ((ratio - 1.0).abs() > self.cfg.clip_epsilon).float().mean().item()
        approx_kl = (-log_ratio).mean().item()

        return loss, clip_frac, approx_kl

    def _compute_value_loss(
        self, values: torch.Tensor, returns: torch.Tensor
    ) -> torch.Tensor:
        """
        Plain MSE between critic predictions and GAE returns, scaled by value_coef.

        Args:
            values : [B]
            returns: [B]

        Returns:
            scalar loss tensor
        """
        return self.cfg.value_coef * nn.functional.mse_loss(values, returns)

    def _compute_entropy_loss(self, entropy: torch.Tensor) -> torch.Tensor:
        """
        Entropy bonus scaled by entropy_coef (subtracted from total loss).

        Args:
            entropy: [B*A]

        Returns:
            scalar loss tensor
        """
        return self.cfg.entropy_coef * entropy.mean()

    def _step_optimiser(self, loss: torch.Tensor) -> float:
        """
        Zero gradients, backpropagate, clip by global norm, and step.

        Args:
            loss: scalar total loss

        Returns:
            pre-clip global gradient norm
        """
        self.optimiser.zero_grad()
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(
            self.policy.parameters(), self.cfg.max_grad_norm
        ).item()
        self.optimiser.step()
        return grad_norm

    def _average_metrics(self, accumulator: dict[str, list[float]]) -> dict:
        """Return the mean of each accumulated metric list."""
        return {k: float(np.mean(v)) for k, v in accumulator.items()}
