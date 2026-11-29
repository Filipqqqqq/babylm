from __future__ import annotations

import pytest
import torch

from babysteps.training.causal_lm_loop import compute_causal_lm_loss_from_logits
from babysteps.training.hybrid_lm_loop import compute_gpt_bert_loss_from_logits
from babysteps.training.learnability import (
    LearnabilityWeighting,
    learnability_weighted_causal_loss,
    learnability_weights,
)


def test_from_config_is_off_unless_enabled() -> None:
    assert LearnabilityWeighting.from_config(None) is None
    assert LearnabilityWeighting.from_config({"enabled": False}) is None
    cfg = LearnabilityWeighting.from_config({"enabled": True, "low_quantile": 0.1, "start_step": 5})
    assert cfg is not None and cfg.low_quantile == 0.1 and cfg.high_quantile == 0.95
    assert not cfg.is_active(4) and cfg.is_active(5)
    with pytest.raises(ValueError):
        LearnabilityWeighting(low_quantile=0.9, high_quantile=0.5)


def test_weights_drop_the_easiest_and_hardest_tokens() -> None:
    losses = torch.arange(100, dtype=torch.float32)
    weights = learnability_weights(losses, LearnabilityWeighting(low_quantile=0.1, high_quantile=0.9))
    assert weights[:9].sum() == 0
    assert weights[-9:].sum() == 0
    assert weights[20:80].min() == 1
    soft = learnability_weights(losses, LearnabilityWeighting(min_weight=0.25))
    assert soft.min() == 0.25


def test_causal_loss_logs_plain_ce_and_backprops_weighted_ce() -> None:
    torch.manual_seed(0)
    logits = torch.randn(2, 50, 32, requires_grad=True)
    labels = torch.randint(0, 32, (2, 50))
    loss_mask = torch.ones_like(labels, dtype=torch.bool)
    loss_mask[1, 40:] = False

    weighted, plain, count = learnability_weighted_causal_loss(
        logits=logits, labels=labels, loss_mask=loss_mask, weighting=LearnabilityWeighting()
    )
    reference, reference_count = compute_causal_lm_loss_from_logits(
        logits=logits, labels=labels, loss_mask=loss_mask
    )
    assert torch.allclose(plain, reference)
    assert count.item() == reference_count.item() == 90
    assert not torch.allclose(weighted, plain)
    weighted.backward()
    assert logits.grad is not None
    # Padded positions never receive gradient.
    assert logits.grad[1, 40:].abs().sum() == 0


def test_gpt_bert_loss_keeps_plain_ce_for_logging() -> None:
    torch.manual_seed(0)
    logits = torch.randn(2, 20, 32)
    labels = torch.full((2, 20), -100)
    labels[:, ::3] = torch.randint(0, 32, labels[:, ::3].shape)

    plain_total, plain_ce, plain_count = compute_gpt_bert_loss_from_logits(
        logits=logits, labels=labels, z_loss=0.0
    )
    weighted_total, weighted_ce, weighted_count = compute_gpt_bert_loss_from_logits(
        logits=logits, labels=labels, z_loss=0.0, learnability=LearnabilityWeighting()
    )
    assert torch.allclose(plain_ce, weighted_ce)
    assert plain_count == weighted_count
    assert torch.allclose(plain_total, plain_ce)
    assert not torch.allclose(weighted_total, plain_total)
