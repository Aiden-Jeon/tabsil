"""Regression target transforms: scaling with the train rows (`TrainRowTargetScale`) and
heavy-tailed targets (`WarpTargetTails`).

The graph SCM standardizes a regression target over all rows of the table (after clipping it at 4
sds; `tabicl.prior._graph_scm`, `transforms.dependence.regression_target`). Inference standardizes
it with the train rows only (`tabsil.inference`), since the test targets are unknown there.
`TrainRowTargetScale` makes the training tables match inference: the target is standardized again
with the mean and sd of the train rows.

Because of the 4-sd clip, the SCM's targets hardly ever reach 5 train-row sds: 5.0% of the
`graph_scm_hicard_missing` tables at stage-2 sizes do (0.5% reach 8), against 32% (20%) of the
development suite's regression targets (`training/docs/rank1-training.md`). `WarpTargetTails`
makes some targets skewed or heavy-tailed, as Kumo-Tabular does in its stage 3.

Adapted from NVIDIA structured-data-models (Apache-2.0): `train/kumo/tabular/loader.py`
(`PriorDataset.__iter__`: the target minus the context mean, over the context sd with
`correction=0`, an sd below 1e-8 replaced by 1; `PriorDataset._sample_dataset`: a regression
table whose context sd is at most `min_regression_train_std`, 0.1 in every Kumo-Tabular regression
stage, is drawn again) and `sdm/prior/tabular/transform/warp.py` (`WarpTargetTails`, at commit
c17f88f). See NOTICE.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from tabsil_train.priors.pipeline import Group, Rng

# Kumo-Tabular's `--min-regression-train-std` (all regression stages) and its sd floor
MIN_TRAIN_STD = 0.1
STD_FLOOR = 1e-8
# sdm `WarpTargetTails`: a power per side drawn log-uniformly from POWER_RANGE, or an exponential
# warp with a scale drawn log-uniformly from EXP_SCALE_RANGE, then a clip at +-WARP_CLIP. Kumo's
# `--y-heavy-tail-prob` is 0.2 in its stage 3 (0 in stages 1 and 2)
POWER_RANGE = (0.05, 5.0)
EXP_SCALE_RANGE = (0.3, 2.0)
WARP_CLIP = 100.0
TAIL_WARP_PROB = 0.2


class TrainRowTargetScale:
    """Standardize each dataset's regression target with its train rows (mean and sd with ddof 0,
    as at inference). The group is dropped (drawn again) if a dataset's train-row sd, in the units
    of the incoming target (all rows standardized), is at most `min_train_std`: the scaled target
    would reach tens of sds. It draws no random numbers."""

    def __init__(self, min_train_std: float = MIN_TRAIN_STD) -> None:
        if min_train_std < 0:
            raise ValueError(f"min_train_std must be at least 0: {min_train_std}")
        self.min_train_std = min_train_std

    def __call__(self, group: Group, rng: Rng) -> Group | None:
        y = group.y.double()  # (rows, datasets)
        train = y[: group.n_train]
        mean = train.mean(0)
        std = train.std(0, correction=0)
        if (std <= self.min_train_std).any():
            return None
        std = torch.where(std < STD_FLOOR, torch.ones_like(std), std)
        return group.with_tensors(group.x, ((y - mean) / std).to(group.y.dtype))


def _log_uniform(r: np.random.Generator, low: float, high: float) -> float:
    return math.exp(r.uniform(math.log(low), math.log(high)))


def warp_tails(v: torch.Tensor, kind_exp: bool, p_pos: float, p_neg: float, scale: float):
    """sdm's two warps of a target `v` standardized over all rows: a signed power with its own
    power on each side, or a signed `expm1(|v| * scale)`; then the clip at +-`WARP_CLIP`. Both are
    non-decreasing in `v` and keep 0 at 0, so the order of the rows is kept."""
    if kind_exp:
        warped = v.sign() * torch.expm1(v.abs() * scale)
    else:
        warped = torch.where(v >= 0, v.abs().pow(p_pos), -v.abs().pow(p_neg))
    return warped.clamp(-WARP_CLIP, WARP_CLIP)


class WarpTargetTails:
    """With probability `prob` per dataset, the regression target is made skewed or heavy-tailed
    (sdm `WarpTargetTails`, module docstring) and then standardized with its train rows (mean and
    sd with ddof 0), as inference standardizes it. The other datasets are left as they are.

    The train-row scaling removes the scale cue the tails would give about the eval rows: over all
    rows, an extreme eval value widens the sd, and the train targets then have an sd below 1, which
    never happens at inference. The standardization before the warp uses every row (as sdm's
    does), so the warped train values still depend a little on the eval rows. Kumo standardizes
    every target with its train rows in its loader; here only the warped ones are
    (`TrainRowTargetScale` does the others when `target_train_rows` is on).

    Both warps are non-decreasing (ties where the clip binds), and some power draws lighten the
    tails. `prob` is per attempt: a warped dataset with a narrow train spread drops the group (it
    is drawn again), so the share of warped targets among the accepted tables need not be `prob`.

    Differences from sdm: the standardization before the warp uses ddof 1 and clamps the sd at
    1e-6 and the values at +-100 as sdm's `_standardize` does, on the SCM target (already
    standardized over all rows, so it changes little). The group is dropped (drawn again) when a
    warped dataset's train-row sd is at most `min_train_std` of its all-row sd, the check of
    `TrainRowTargetScale` in the same units (Kumo's loader checks the context sd of the target it
    receives). Random numbers come from the prior's numpy generator: one per dataset, and four more
    (two powers, the scale, the kind) for each warped one."""

    def __init__(self, prob: float = TAIL_WARP_PROB, min_train_std: float = MIN_TRAIN_STD):
        if not 0.0 <= prob <= 1.0:
            raise ValueError(f"prob must be between 0 and 1: {prob}")
        if min_train_std < 0:
            raise ValueError(f"min_train_std must be at least 0: {min_train_std}")
        self.prob = prob
        self.min_train_std = min_train_std

    def __call__(self, group: Group, rng: Rng) -> Group | None:
        y = group.y.double()  # (rows, datasets)
        out = y.clone()
        r = rng.numpy
        for d in range(y.shape[1]):
            if r.random() >= self.prob:
                continue
            p_pos = _log_uniform(r, *POWER_RANGE)
            p_neg = _log_uniform(r, *POWER_RANGE)
            scale = _log_uniform(r, *EXP_SCALE_RANGE)
            kind_exp = bool(r.random() < 0.5)
            v = y[:, d]
            ddof = 1 if len(v) > 1 else 0
            v = ((v - v.mean()) / v.std(correction=ddof).clamp_min(1e-6)).clamp(-100.0, 100.0)
            warped = warp_tails(v, kind_exp, p_pos, p_neg, scale)
            train = warped[: group.n_train]
            mean, std = train.mean(), train.std(correction=0)
            if std <= self.min_train_std * warped.std(correction=0):
                return None
            std = std if std >= STD_FLOOR else torch.ones_like(std)
            out[:, d] = (warped - mean) / std
        return group.with_tensors(group.x, out.to(group.y.dtype))


def train_row_scale(y: torch.Tensor, n_train: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The train-row mean and sd (ddof 0, floor as `TrainRowTargetScale`) of batched targets
    y (B, R): two (B, 1) tensors. Used to validate a model trained with the scaling on tables drawn
    without it (`tabsil_train.training.loop._validate`)."""
    train = y[:, :n_train].double()
    mean = train.mean(1, keepdim=True)
    std = train.std(1, correction=0, keepdim=True)
    std = torch.where(std < STD_FLOOR, torch.ones_like(std), std)
    return mean.to(y.dtype), std.to(y.dtype)
