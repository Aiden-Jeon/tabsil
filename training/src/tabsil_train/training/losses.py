"""Prior-fitting losses: classification cross-entropy, regression pinball loss over the quantile
outputs."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from tabsil.models.quantile_distribution import pinball_loss


def prior_loss(logits: torch.Tensor, y_eval: torch.Tensor, task: str) -> torch.Tensor:
    """Mean loss over the eval rows. Classification: cross-entropy, regression: the pinball loss
    averaged over the quantile levels (`quantile_distribution`)."""
    logits = logits.float()
    if task == "classification":
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y_eval.reshape(-1).long())
    return pinball_loss(logits, y_eval.float()).mean()


def panel_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Mean pinball loss per panel, then across panels. Missing target cells have zero weight."""
    valid = torch.isfinite(targets)
    cells = pinball_loss(logits.float(), targets.masked_fill(~valid, 0.0).float())
    counts = valid.flatten(1).sum(1)
    per_panel = cells.masked_fill(~valid, 0.0).flatten(1).sum(1) / counts.clamp_min(1)
    return per_panel.sum() / (counts > 0).sum().clamp_min(1)
