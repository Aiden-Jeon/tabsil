"""Synthetic panels for the paired stage-one screen, with issue-time inputs and separate labels."""

from dataclasses import dataclass

import torch

from tabsil_train.priors import graph_scm
from tabsil_train.priors.base import PriorBatch

MAX_CLASSES = graph_scm.MAX_CLASSES
check_config = graph_scm.check_config
make_borders = graph_scm.make_borders
OPTIONS = {"panel_share_of_regression_updates": 0.5}


@dataclass
class PanelBatch:
    # Fields in order: targets, historical covariate (when it fits), known covariates.
    visible: torch.Tensor  # [panel, time, field], hidden horizons are NaN
    labels: torch.Tensor  # [panel, horizon, target], future truth for loss only
    target_count: int
    past_count: int
    cutoff: int  # first query position
    target_ids: torch.Tensor  # one scored target per panel for the scalar control
    origins: torch.Tensor  # [panel, 3]: prior worker seed, raw batch ordinal, item
    coupled: torch.Tensor  # [panel, target], generator truth for diagnostics only
    lags: torch.Tensor  # [panel, target], generator truth for diagnostics only

    def case_origins(self, horizon: int) -> range:
        """A case at u uses history [:u] and has a fully observed outcome [u:u+horizon]."""
        if horizon < 1:
            raise ValueError("A case needs at least one outcome")
        return range(1, self.cutoff - horizon + 1)

    def scalar_batch(self) -> PriorBatch:
        """Render the selected target as y and all eligible peer/known fields as x."""
        batch, length, width = self.visible.shape
        item = torch.arange(batch)
        fields = torch.arange(width).expand(batch, -1)
        fields = fields[fields != self.target_ids[:, None]].reshape(batch, width - 1)
        x = self.visible.gather(2, fields[:, None].expand(-1, length, -1))
        support = self.visible[item, : self.cutoff, self.target_ids]
        future = self.labels[item, :, self.target_ids]
        y = torch.cat([support, future], dim=1)
        mean = support.mean(1, keepdim=True)
        scale = support.std(1, unbiased=False, keepdim=True).clamp_min(1e-6)
        return PriorBatch(x, (y - mean) / scale, self.cutoff, panel=self)


def draw_panel(batch, length, cutoff, feature_budget, seed, ordinal):
    """Replaying a worker seed, draw ordinal and shape exactly reconstructs a panel."""
    import numpy as np

    rng = torch.Generator().manual_seed(
        int(np.random.SeedSequence([seed, ordinal]).generate_state(1, dtype=np.uint64)[0])
    )
    past = int(feature_budget >= 3)
    targets = min(3, feature_budget - past)
    known = min(2, feature_budget + 1 - targets - past)
    t = torch.arange(length, dtype=torch.float32)[None, :, None]
    period = torch.randint(5, 60, (batch, 1, 1), generator=rng)
    phase = torch.rand(batch, 1, 1, generator=rng) * (2 * torch.pi)
    cycle = (t * (2 * torch.pi) / period + phase).sin()
    event = (torch.rand(batch, length, 1, generator=rng) < 0.04).float()
    level = torch.randn(batch, length, 1, generator=rng).mul_(0.035).cumsum(1)
    shift = torch.randint(1, length, (batch, 1, 1), generator=rng)
    level += (t >= shift) * torch.randn(batch, 1, 1, generator=rng)
    # The full schedule is issued at the origin. Some targets anticipate the next event.
    next_event = torch.cat([event[:, 1:], torch.zeros_like(event[:, :1])], dim=1)
    signal = cycle + level + event + 0.5 * next_event
    # Some targets share a contemporaneous state, some a lag, and some only noise.
    lags = torch.randint(0, 9, (batch, 1, targets), generator=rng)
    indices = (t.long() - lags).clamp_min(0).expand(-1, length, -1)
    coupled = torch.rand(batch, 1, targets, generator=rng) < 0.75
    values = signal.expand(-1, -1, targets).gather(1, indices) * coupled
    values += torch.randn(batch, 1, targets, generator=rng)
    values += 0.3 * torch.randn(batch, length, targets, generator=rng)
    fields = [values]
    if past:
        fields.append(cycle + 0.1 * torch.randn(batch, length, 1, generator=rng))
    fields.append(event)
    if known == 2:
        fields.append(t.expand(batch, -1, -1) / max(cutoff, 1))
    visible = torch.cat(fields, dim=-1)
    labels = values[:, cutoff:].clone()
    visible[:, cutoff:, : targets + past] = torch.nan
    target_ids = torch.randint(targets, (batch,), generator=rng)
    origins = torch.stack(
        [torch.full((batch,), seed), torch.full((batch,), ordinal), torch.arange(batch)], dim=-1
    )
    return PanelBatch(
        visible,
        labels,
        targets,
        past,
        cutoff,
        target_ids,
        origins,
        coupled.squeeze(1),
        lags.squeeze(1),
    )


class MixedPanelPrior:
    def __init__(self, table_prior, seed):
        self.tables = table_prior
        self.seed = seed
        self.ordinal = 0

    def sample_batch(self, batch_size, *, panel=None):
        # Consume exactly the T0 draw even when replacing it. All other draws retain T0's RNG.
        table = self.tables.sample_batch(batch_size)
        ordinal = self.ordinal
        self.ordinal += 1
        use_panel = ordinal % 2 == 1 if panel is None else panel
        if not use_panel:
            return table
        b, rows, features = table.x.shape
        return draw_panel(b, rows, table.n_train, features, self.seed, ordinal).scalar_batch()


def make_prior(config, task, seed):
    ordinary = graph_scm.make_prior(config, task, seed)
    return MixedPanelPrior(ordinary, seed) if task == "regression" else ordinary
