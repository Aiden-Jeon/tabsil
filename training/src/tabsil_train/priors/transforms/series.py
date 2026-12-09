"""Synthetic series as forecasting tables in the forecaster's own form (arm (ii) of the
forecast-prior study of tabsil-research, `studies/v2/2026-12-forecast-prior/plan.md`).

`SortedSplit` (`tasks.py`) orders an SCM table by one of its columns, so its tables have neither
the forecaster's columns nor the structure of a series. `SeriesTable` replaces a regression table
with one drawn here instead:

- a series of the table's row count, at a frequency drawn from minutes to years, with a trend
  (none, linear, damped or with one change point), up to three seasonal components at periods
  natural to the frequency (with harmonics), autoregressive noise, and, with small probabilities,
  a random walk, level shifts, spikes and up to three known covariates that enter the target;
  added, or put through an exponential (multiplicative, positive), and sometimes clipped at a
  floor (intermittent) or rounded to counts;
- its columns are those `TabSilForecaster` builds at inference: the known covariates, then
  `tabsil.tasks.forecast.time_features` of the timestamps, whose seasonal periods are found in
  the train rows' target, as the forecaster finds them in the context;
- the first `n_train` rows are the context (train rows) and the rest the horizon (eval rows); the
  target is standardized with the train rows and clipped, as `SortedSplit` does.

The table keeps the batch's shape. Its columns beyond the forecaster's are zero, which the model
reads as unused (`standardize_cells` sets columns constant on the train rows to 0); with fewer
columns than the forecaster's, the running index and a random subset of the others are kept. The
batch's row count is the table's, so a series table is as long as the prior's tables (contexts
below the prior's smallest table are not drawn here).

The components are of the kind the synthetic series of forecasting models are built from
(KernelSynth's periodic, trend and noise kernels in Chronos, arXiv:2403.07815; ForecastPFN's trend,
seasonality and noise, arXiv:2311.01933; neither was read again for this module), in forms of this
module's own.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import torch

from tabsil_train.priors.pipeline import Group, Rng
from tabsil_train.priors.transforms.target import MIN_TRAIN_STD
from tabsil_train.priors.transforms.tasks import MAX_ABS_TARGET

# (name, weight, periods natural to it in steps). The weights favour the frequencies of
# fev-bench's tasks (minutes to hours 46, days to weeks 37, months to years 17)
FREQUENCIES: tuple[tuple[str, float, tuple[float, ...]], ...] = (
    ("1min", 0.5, (60.0, 1440.0)),
    ("5min", 1.0, (12.0, 288.0, 2016.0)),
    ("15min", 1.0, (4.0, 96.0, 672.0)),
    ("30min", 0.5, (48.0, 336.0)),
    ("hour", 2.0, (24.0, 168.0)),
    ("day", 2.0, (7.0, 365.25)),
    ("week", 1.5, (52.18,)),
    ("month", 1.0, (12.0,)),
    ("quarter", 0.75, (4.0,)),
    ("year", 0.75, ()),
)
# The step of each frequency: a fixed time (minutes) or a number of months. pandas offsets rather
# than frequency aliases, whose names changed between pandas 2 and 3
STEP_MINUTES = {
    "1min": 1,
    "5min": 5,
    "15min": 15,
    "30min": 30,
    "hour": 60,
    "day": 1440,
    "week": 10080,
}
STEP_MONTHS = {"month": 1, "quarter": 3, "year": 12}
# The first and last year a series' timestamps may reach (pandas covers 1677 to 2262)
FIRST_YEAR, LAST_YEAR = 1700, 2200


def _steps_per_year(name: str) -> float:
    if name in STEP_MINUTES:
        return 525_960.0 / STEP_MINUTES[name]
    return 12.0 / STEP_MONTHS[name]


TREND_KINDS = ("none", "linear", "damped", "changepoint")
TREND_PROBS = (0.3, 0.35, 0.15, 0.2)
SEASON_COUNTS = (0, 1, 2, 3)
SEASON_PROBS = (0.25, 0.4, 0.25, 0.1)
RANDOM_PERIOD_PROB = 0.2
RANDOM_WALK_PROB = 0.3
LEVEL_SHIFT_PROB = 0.15
SPIKE_PROB = 0.1
COVARIATE_PROB = 0.3
MULTIPLICATIVE_PROB = 0.3
INTERMITTENT_PROB = 0.1
COUNT_PROB = 0.1


def _log_uniform(r: np.random.Generator, low: float, high: float) -> float:
    return float(np.exp(r.uniform(np.log(low), np.log(high))))


def _ar1(r: np.random.Generator, n: int, phi: float, sigma: float) -> np.ndarray:
    """A stationary AR(1) path of n steps with innovation sd `sigma`."""
    out = np.empty(n)
    out[0] = r.normal() * sigma / np.sqrt(max(1.0 - phi * phi, 1e-6))
    shocks = r.normal(size=n) * sigma
    for t in range(1, n):
        out[t] = phi * out[t - 1] + shocks[t]
    return out


def _trend(r: np.random.Generator, u: np.ndarray) -> np.ndarray:
    kind = r.choice(TREND_KINDS, p=TREND_PROBS)
    total = r.normal(0.0, 2.0)
    if kind == "linear":
        return total * u
    if kind == "damped":
        k = r.uniform(1.0, 6.0)
        return total * (1.0 - np.exp(-k * u)) / (1.0 - np.exp(-k))
    if kind == "changepoint":
        c = r.uniform(0.3, 0.9)
        second = r.normal(0.0, 2.0)
        return total * np.minimum(u, c) + second * np.maximum(u - c, 0.0)
    return np.zeros_like(u)


def _seasons(r: np.random.Generator, t: np.ndarray, periods: tuple[float, ...]) -> np.ndarray:
    n = len(t)
    # periods that fit at least twice in the series
    candidates = [p for p in periods if 2 * p <= n]
    if r.random() < RANDOM_PERIOD_PROB and n >= 12:
        candidates.append(float(r.uniform(3.0, n / 4)))
    count = min(int(r.choice(SEASON_COUNTS, p=SEASON_PROBS)), len(candidates))
    out = np.zeros(n)
    for period in r.permutation(candidates)[:count]:
        amplitude = _log_uniform(r, 0.1, 2.0)
        for k in range(1, int(r.integers(1, 4)) + 1):
            weight = amplitude / k * r.uniform(0.5, 1.0)
            out += weight * np.sin(2 * np.pi * k * t / period + r.uniform(0, 2 * np.pi))
    if r.random() < 0.2:  # an amplitude that grows or shrinks along the series
        out *= 1.0 + r.uniform(-0.8, 2.0) * t / max(n - 1, 1)
    return out


def _covariates(r: np.random.Generator, n: int) -> np.ndarray:
    """Up to three known covariates (rows, k): smooth AR(1) paths or periodic signals."""
    if r.random() >= COVARIATE_PROB:
        return np.zeros((n, 0))
    columns = []
    for _ in range(int(r.integers(1, 4))):
        if r.random() < 0.5:
            c = _ar1(r, n, r.uniform(0.8, 0.99), 1.0)
        else:
            c = np.sin(2 * np.pi * np.arange(n) / r.uniform(4.0, max(n / 2, 5.0)))
        columns.append((c - c.mean()) / (c.std() + 1e-9))
    return np.stack(columns, axis=1)


def draw_series(
    r: np.random.Generator, n: int, periods: tuple[float, ...]
) -> tuple[np.ndarray, np.ndarray]:
    """(y (n,), known covariates (n, k)) of one series (module docstring)."""
    t = np.arange(n, dtype=float)
    u = t / max(n - 1, 1)
    s = r.normal() + _trend(r, u) + _seasons(r, t, periods)
    sigma = _log_uniform(r, 0.02, 1.0)
    s += _ar1(r, n, r.uniform(-0.2, 0.95), sigma)
    if r.random() < RANDOM_WALK_PROB:
        s += np.cumsum(r.normal(size=n)) * _log_uniform(r, 0.005, 0.1)
    if r.random() < LEVEL_SHIFT_PROB:
        for _ in range(int(r.integers(1, 4))):
            s[int(r.integers(1, n)) :] += r.normal()
    if r.random() < SPIKE_PROB:
        at = r.integers(0, n, size=int(r.integers(1, 6)))
        s[at] += r.normal(size=len(at)) * 3.0 * max(sigma, 0.1)
    covariates = _covariates(r, n)
    if covariates.shape[1]:
        s += covariates @ r.normal(size=covariates.shape[1])
    if r.random() < MULTIPLICATIVE_PROB:
        y = np.exp(r.uniform(0.1, 1.0) * (s - s.mean()) / (s.std() + 1e-9))
    else:
        y = s
    if r.random() < INTERMITTENT_PROB:
        y = np.maximum(y - np.quantile(y, r.uniform(0.1, 0.6)), 0.0)
    elif r.random() < COUNT_PROB:
        low = y.min()
        y = np.round((y - low) / (y.std() + 1e-9) * _log_uniform(r, 1.0, 30.0))
    return y, covariates


def _timestamps(r: np.random.Generator, n: int) -> tuple[pd.DatetimeIndex, tuple[float, ...]]:
    """n timestamps at a frequency drawn from `FREQUENCIES` whose span fits the years allowed."""
    allowed = [f for f in FREQUENCIES if n / _steps_per_year(f[0]) <= LAST_YEAR - FIRST_YEAR - 2]
    weights = np.array([w for _, w, _ in allowed])
    name, _, periods = allowed[int(r.choice(len(allowed), p=weights / weights.sum()))]
    latest = int(min(2025, LAST_YEAR - np.ceil(n / _steps_per_year(name)) - 1))
    year = int(r.integers(max(FIRST_YEAR, min(1970, latest)), latest + 1))
    start = pd.Timestamp(year=year, month=int(r.integers(1, 13)), day=1)
    if name in STEP_MINUTES:
        first = np.datetime64(start, "m") + np.timedelta64(int(r.integers(0, 28)), "D")
        steps = np.arange(n) * np.timedelta64(STEP_MINUTES[name], "m")
        return pd.DatetimeIndex(first + steps), periods
    offset = pd.DateOffset(months=STEP_MONTHS[name])
    return pd.date_range(start, periods=n, freq=offset), periods


def series_table(
    n_rows: int,
    n_train: int,
    n_features: int,
    r: np.random.Generator,
    min_train_std: float = MIN_TRAIN_STD,
) -> tuple[np.ndarray, np.ndarray] | None:
    """One forecasting table (x (rows, features), y (rows)) in the forecaster's form (module
    docstring). None if the train rows' target is nearly constant (the group is drawn again, as
    `SortedSplit` does)."""
    from tabsil.tasks.forecast import time_features

    timestamps, periods = _timestamps(r, n_rows)
    y, covariates = draw_series(r, n_rows, periods)
    train = y[:n_train]
    std = train.std()
    if not np.isfinite(y).all() or std <= min_train_std * (y.std() + 1e-12) or std == 0:
        return None
    features = time_features(timestamps, train).to_numpy(dtype=np.float64)
    # the forecaster puts the known covariates before the time features
    columns = np.concatenate([covariates, features], axis=1)
    index_column = covariates.shape[1]  # `running_index`, the first time feature
    if columns.shape[1] > n_features:
        others = [j for j in range(columns.shape[1]) if j != index_column]
        keep = sorted([index_column, *r.choice(others, size=n_features - 1, replace=False)])
        columns = columns[:, keep]
    x = np.zeros((n_rows, n_features))
    x[:, : columns.shape[1]] = columns
    y = np.clip((y - train.mean()) / std, -MAX_ABS_TARGET, MAX_ABS_TARGET)
    return x, y


class SeriesTable:
    """With probability `prob`, each regression dataset that is not already ordered (by
    `SortedSplit`) is replaced by a synthetic series table (`series_table`) and flagged as ordered.
    It runs last in the pipeline, so the table reaches the model as the forecaster builds it,
    without the missing values or recodings the transforms before it add. The group is dropped
    (drawn again) if a series' train-row target is nearly constant."""

    def __init__(self, prob: float) -> None:
        if not 0.0 <= prob <= 1.0:
            raise ValueError(f"prob must be between 0 and 1: {prob}")
        self.prob = prob

    def __call__(self, group: Group, rng: Rng) -> Group | None:
        r = rng.numpy
        n_rows, n_datasets, n_features = group.x.shape
        ordered = group.ordered_flags().clone()
        xs, ys = [], []
        for d in range(n_datasets):
            x, y = group.x[:, d], group.y[:, d]
            if not ordered[d] and r.random() < self.prob:
                out = series_table(n_rows, group.n_train, n_features, r)
                if out is None:
                    return None
                x = torch.as_tensor(out[0], dtype=x.dtype, device=x.device)
                y = torch.as_tensor(out[1], dtype=y.dtype, device=y.device)
                ordered[d] = True
            xs.append(x)
            ys.append(y)
        out = group.with_tensors(torch.stack(xs, 1), torch.stack(ys, 1))
        return replace(out, ordered=ordered)
