"""Learnability-weighted token loss.

Within each batch, tokens whose loss is very low (already learned) or very high
(likely unlearnable noise) are down-weighted, so the gradient concentrates on
tokens the model is currently able to learn. Weights are computed without
gradients from per-batch loss quantiles; no reference model is needed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class LearnabilityWeighting:
    low_quantile: float = 0.15
    high_quantile: float = 0.95
    min_weight: float = 0.0
    start_step: int = 0

    def __post_init__(self) -> None:
        if not 0.0 <= self.low_quantile < self.high_quantile <= 1.0:
            raise ValueError(
                "learnability_weighting requires 0 <= low_quantile < high_quantile <= 1, "
                f"got {self.low_quantile} and {self.high_quantile}."
            )
        if not 0.0 <= self.min_weight <= 1.0:
            raise ValueError(f"learnability_weighting.min_weight must be in [0, 1], got {self.min_weight}.")
        if self.start_step < 0:
            raise ValueError(f"learnability_weighting.start_step must be >= 0, got {self.start_step}.")

    @classmethod
    def from_config(cls, section: Mapping[str, Any] | None) -> "LearnabilityWeighting | None":
        """Build from the top-level ``learnability_weighting:`` config section."""

        if not section or not bool(section.get("enabled", False)):
            return None
        return cls(
            low_quantile=float(section.get("low_quantile", 0.15)),
            high_quantile=float(section.get("high_quantile", 0.95)),
            min_weight=float(section.get("min_weight", 0.0)),
            start_step=int(section.get("start_step", 0)),
        )

    def is_active(self, step: int) -> bool:
        return int(step) >= self.start_step


def learnability_weights(token_losses: torch.Tensor, weighting: LearnabilityWeighting) -> torch.Tensor:
    """Return per-token weights for a 1-D tensor of real-target token losses."""

    with torch.no_grad():
        losses = token_losses.detach().float()
        if losses.numel() < 2:
            return torch.ones_like(token_losses)
        quantiles = torch.tensor(
            [weighting.low_quantile, weighting.high_quantile],
            device=losses.device,
            dtype=losses.dtype,
        )
        low, high = torch.quantile(losses, quantiles)
        keep = (losses >= low) & (losses <= high)
        weights = torch.where(keep, 1.0, weighting.min_weight)
    return weights.to(dtype=token_losses.dtype)


def weighted_token_mean(token_losses: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return (weights * token_losses).sum() / weights.sum().clamp_min(1e-8)


def learnability_weighted_causal_loss(
    *,
    logits: torch.Tensor,
    labels: torch.Tensor,
    loss_mask: torch.Tensor,
    weighting: LearnabilityWeighting,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(weighted_loss, plain_loss, token_count)`` for a causal LM batch.

    ``plain_loss`` equals the normal next-token cross-entropy and is what should
    be logged; ``weighted_loss`` is what should be backpropagated.
    """

    vocab_size = logits.size(-1)
    token_losses = F.cross_entropy(
        logits.reshape(-1, vocab_size),
        labels.reshape(-1),
        reduction="none",
    )
    valid = loss_mask.reshape(-1).to(torch.bool)
    selected = token_losses[valid]
    token_count = valid.sum().to(dtype=token_losses.dtype).clamp_min(1)
    if selected.numel() == 0:
        zero = token_losses.sum() * 0.0
        return zero, zero, token_count.detach()
    plain_loss = selected.mean()
    weighted_loss = weighted_token_mean(selected, learnability_weights(selected, weighting))
    return weighted_loss, plain_loss, token_count.detach()
