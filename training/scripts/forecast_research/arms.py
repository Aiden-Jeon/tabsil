"""Forecast arms: wrappers around `tabsil.TabSilForecaster` that change one part of the inference
recipe. Nothing in `tabsil` changes; an arm that is kept would be moved there as an option.

The tier-1 arms of the v2 plan for priors and tasks (2026-11-28, branch `Aiden-Jeon/v2-tier1`,
`training/scripts/v2_prior_diag/arms.py`), kept with their names so that D1 and fev-bench read
the same recipes:

- `default`: the weights' inference settings (1.5 and v1.2: 8 members over the kinds standard,
  power, robust and quantile; members 2, 3, 6 and 7 with the target power transform)
- `no-target-power`: the same members without the target power transform, whose members keep
  their distribution inside the context's target range (`_clipped_inverse` of
  `tabsil.inference.ensemble`)
- `standard`: 8 members of the `standard` feature kind (the `robust` and `quantile` kinds
  saturate a running index beyond the context rows), half of them with the target power
  transform
- `plain8`: both changes
- `plain`: 2 `standard` members without the target power transform (D1's first arm)
- any of them with `+trend`: a straight line is fitted by least squares to the context target on
  the row index (after the forecaster's filling, on the rows it keeps), the model forecasts the
  residual, and the line's continuation is added to the point forecast and to every quantile

Arms added for this unit (`training/docs/forecast-research.md`, "Rows without training"):

- `ctx<N>` (e.g. `ctx32768`): the default recipe with a context of up to N rows per series
  (`TabSilForecaster(max_context_length=N)`; the default is 4096). Only series longer than 4096
  steps change, so a run on the tasks that have them (`CONTEXT_TASKS`) and the default run on the
  others give the whole suite (`analyze.py splice`)
"""

from __future__ import annotations

import contextlib
import dataclasses

import numpy as np
import pandas as pd

from tabsil import TabSilForecaster
from tabsil.inference.ensemble import EnsembleRegressor

# arm -> (TabSilForecaster keyword arguments, whether members may use the target power transform)
FORECAST_ARMS: dict[str, tuple[dict, bool]] = {
    "default": ({}, True),
    "no-target-power": ({}, False),
    "standard": ({"member_kinds": ("standard",)}, True),
    "plain8": ({"member_kinds": ("standard",)}, False),
    "plain": ({"n_estimators": 2, "member_kinds": ("standard",)}, True),
}
TREND = "+trend"
# A residual whose range is below this share of the target's size is an exact line
EXACT_LINE = 1e-9
# Arms of this unit, besides FORECAST_ARMS and ctx<N> (each a subclass below)
NEW_ARMS: dict[str, type] = {}
CONTEXT_PREFIX = "ctx"
# The fev-bench tasks of the suite with series longer than the default context (4096 steps)
CONTEXT_TASKS = ("epf_be", "ercot_1D", "solar_with_weather_1H")


@contextlib.contextmanager
def no_target_power():
    """Within the block, the members of every `EnsembleRegressor.fit` have no target power
    transform (`Member.target_power` False); seeds and feature kinds stay as they are."""
    original = EnsembleRegressor._default_members

    def members(self, rng):
        return [dataclasses.replace(m, target_power=False) for m in original(self, rng)]

    EnsembleRegressor._default_members = members
    try:
        yield
    finally:
        EnsembleRegressor._default_members = original


def split_arm(arm: str) -> tuple[str, bool]:
    """(base arm, whether the trend is fitted outside the model) of a tier-1 arm name."""
    base = arm.removesuffix(TREND)
    if base not in FORECAST_ARMS:
        known = [*FORECAST_ARMS, *(a + TREND for a in FORECAST_ARMS), *NEW_ARMS]
        raise ValueError(f"unknown forecast arm {arm!r}: one of {known}")
    return base, arm.endswith(TREND)


def fit_line(y: np.ndarray) -> tuple[float, float]:
    """(intercept, slope) of the least-squares line through y on the index 0, 1, ..., n - 1."""
    n = len(y)
    if n < 2:
        return float(y[0]), 0.0
    slope, intercept = np.polyfit(np.arange(n, dtype=float), y, 1)
    return float(intercept), float(slope)


class ArmForecaster(TabSilForecaster):
    """`TabSilForecaster` with the recipe of one tier-1 arm (module docstring). The other keyword
    arguments are `TabSilForecaster`'s."""

    def __init__(self, model, borders, arm: str = "default", **kwargs) -> None:
        base, self.trend = split_arm(arm)
        options, self.target_power = FORECAST_ARMS[base]
        super().__init__(model, borders, **{**options, **kwargs})
        self.arm = arm

    def _predict_series(self, past: pd.DataFrame, steps: pd.DataFrame, levels: list[float]):
        with contextlib.nullcontext() if self.target_power else no_target_power():
            if not self.trend:
                return super()._predict_series(past, steps, levels)
            return self._predict_detrended(past, steps, levels)

    def _predict_detrended(self, past: pd.DataFrame, steps: pd.DataFrame, levels: list[float]):
        # the forecaster's own context handling, done here first so that the line is fitted to
        # the rows and the filled values the model gets: fill within the series, then keep the
        # last `max_context_length` rows
        target = self.target_column
        fill = [target, *(c for c in self.covariates_ if c in past.columns)]
        past = past.copy()
        past[fill] = past[fill].ffill().bfill()
        past[target] = past[target].fillna(0.0)
        past = past.iloc[-self.max_context_length :].reset_index(drop=True)
        y = past[target].to_numpy(float)
        n = len(y)
        intercept, slope = fit_line(y)
        residual = y - (intercept + slope * np.arange(n))
        if np.ptp(residual) <= EXACT_LINE * max(1.0, float(np.abs(y).max())):
            residual = np.zeros(n)  # the forecaster returns a constant target as it is
        past[target] = residual
        point, quantiles = super()._predict_series(past, steps, levels)
        line = intercept + slope * (n + np.arange(len(steps)))
        return point + line, quantiles + line[:, None]


def context_rows(arm: str) -> int | None:
    """N of an arm `ctx<N>`, else None."""
    digits = arm.removeprefix(CONTEXT_PREFIX)
    return int(digits) if arm.startswith(CONTEXT_PREFIX) and digits.isdigit() else None


def make_forecaster(model, borders, arm: str, **kwargs) -> TabSilForecaster:
    """The forecaster of an arm name: a tier-1 arm (`FORECAST_ARMS`, optionally `+trend`), a
    context length (`ctx<N>`) or an arm of this unit (`NEW_ARMS`)."""
    if arm in NEW_ARMS:
        return NEW_ARMS[arm](model, borders, **kwargs)
    rows = context_rows(arm)
    if rows is not None:
        return TabSilForecaster(model, borders, max_context_length=rows, **kwargs)
    return ArmForecaster(model, borders, arm, **kwargs)
