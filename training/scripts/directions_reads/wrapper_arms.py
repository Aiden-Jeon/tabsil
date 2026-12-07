"""Read 3 of `training/docs/tabsil-1-5-directions.md` section 5.3 (candidate B1): three forecaster
features of the TabPFN-TS wrapper, or derived from it, that `TabSilForecaster` does not have. Each
is an arm of `forecast_research/arms.py` (registered in `arms.NEW_ARMS` on import), run by
`fev_wrapper_arms.py` through `forecast_research/fev_run.py`. Nothing in `tabsil` changes; an arm
that is kept would move into the package as an option.

- `periods12`: up to 12 seasonal periods from the FFT instead of 5 (the wrapper's
  `AutoSeasonalFeature.max_top_k` since its 1.1.0).
- `target-season-lag`: the target one season earlier as a column, where it is known: on context
  rows from the season on, and on the first `season` horizon steps (the context's last season);
  missing elsewhere. Not in the wrapper.
- `covariate-lags`: for every numeric or boolean known covariate (present in the horizon), its
  lags 1 and `season` and its trailing mean over `season` rows, over the context and the horizon
  together (the wrapper's `KnownCovariateLagFeature`, its first default feature since 1.4.0). Only
  tasks with known covariates change.

`season` follows the wrapper (`season_from_freq` of `tabpfn_time_series.features.
covariate_features`): one day of steps for sub-daily data, 7 for daily, 12 for monthly, 4 for
quarterly, 4 for weekly or unknown frequencies, at least 4.

The rule (directions section 3, B1; written before the runs): an arm is a candidate only if the
10-task suite's SQL ratio against the default at the same weights is at most 0.98 with the window
interval below 1.
"""

from __future__ import annotations

import contextlib

import numpy as np
import pandas as pd

import tabsil.tasks.forecast as tf
from tabsil import TabSilForecaster

PERIODS = 12
# the package's feature builder, kept before any arm replaces it within a block
_TIME_FEATURES = tf.time_features


def season_from_freq(freq) -> int:
    """The wrapper's window length in steps for a sampling frequency (module docstring)."""
    off = pd.tseries.frequencies.to_offset(freq)
    name, n = off.name.split("-")[0].upper(), max(1, getattr(off, "n", 1))
    if name in {"T", "MIN"}:
        season = 1440 / n
    elif name == "H":
        season = 24 / n
    elif name in {"D", "B"}:
        season = 7 / n
    elif name in {"M", "MS", "ME"}:
        season = 12 / n
    elif name in {"Q", "QS", "QE"}:
        season = 4 / n
    else:
        season = 4
    return max(4, int(round(season)))


def season_of(timestamps: pd.Series | pd.DatetimeIndex) -> int:
    """`season_from_freq` of a series' timestamps: the inferred frequency, else the most common
    step (a step of 28 to 31 days is monthly, 89 to 92 quarterly), else 4."""
    ts = pd.DatetimeIndex(pd.Series(timestamps).dropna().unique()).sort_values()
    if len(ts) >= 3:
        freq = pd.infer_freq(ts)
        if freq is not None:
            return season_from_freq(freq)
    if len(ts) < 2:
        return 4
    step = ts.to_series().diff().dropna().mode().iloc[0]
    days = step / pd.Timedelta(days=1)
    if 28 <= days <= 31:
        return season_from_freq("MS")
    if 89 <= days <= 92:
        return season_from_freq("QS")
    return season_from_freq(pd.tseries.frequencies.to_offset(step)) if step > pd.Timedelta(0) else 4


def time_features_periods(timestamps, context_target: np.ndarray, periods: int = PERIODS) -> pd.DataFrame:
    """`tabsil.tasks.forecast.time_features` with up to `periods` seasonal periods."""
    base = _TIME_FEATURES(timestamps, context_target)
    seasonal = [c for c in base.columns if c.startswith(("sin_#", "cos_#"))]
    out = base.drop(columns=seasonal)
    found = tf.seasonal_periods(context_target, max_periods=periods)
    index = np.arange(len(base))
    for i in range(periods):
        p = found[i] if i < len(found) else None
        out[f"sin_#{i}"] = np.sin(2 * np.pi * index / p) if p else np.zeros(len(base))
        out[f"cos_#{i}"] = np.cos(2 * np.pi * index / p) if p else np.zeros(len(base))
    return out


def target_season_lag(context_target: np.ndarray, horizon: int, season: int) -> np.ndarray:
    """The target `season` steps earlier for the context rows and the horizon rows: known where
    that step is in the context, NaN elsewhere."""
    n = len(context_target)
    full = np.concatenate([np.asarray(context_target, float), np.full(horizon, np.nan)])
    lag = np.full(n + horizon, np.nan)
    lag[season:] = full[:-season] if season > 0 else full
    return lag


def covariate_lag_columns(values: pd.DataFrame, season: int) -> pd.DataFrame:
    """Lags 1 and `season` and the trailing mean over `season` rows of every column of `values`
    (the context rows followed by the horizon rows of one series)."""
    x = values.astype(float)
    columns = {}
    for k in sorted({1, season}):
        shifted = x.shift(k)
        for c in x.columns:
            columns[f"{c}_lag_{k}"] = shifted[c].to_numpy()
    rolled = x.rolling(season, min_periods=1).mean()
    for c in x.columns:
        columns[f"{c}_mean_{season}"] = rolled[c].to_numpy()
    return pd.DataFrame(columns, index=values.index, dtype=np.float64)


@contextlib.contextmanager
def _features(fn):
    """Within the block, the forecaster builds its time features with `fn`."""
    original = tf.time_features
    tf.time_features = fn
    try:
        yield
    finally:
        tf.time_features = original


class Periods12(TabSilForecaster):
    def _predict_series(self, past, steps, levels):
        with _features(time_features_periods):
            return super()._predict_series(past, steps, levels)


class TargetSeasonLag(TabSilForecaster):
    def _predict_series(self, past, steps, levels):
        season = season_of(pd.concat([past[self.timestamp_column], steps[self.timestamp_column]]))
        original = _TIME_FEATURES

        def features(timestamps, context_target):
            out = original(timestamps, context_target)
            out["target_lag_season"] = target_season_lag(
                context_target, len(out) - len(context_target), season
            )
            return out

        with _features(features):
            return super()._predict_series(past, steps, levels)


class CovariateLags(TabSilForecaster):
    def _predict_series(self, past, steps, levels):
        known = [
            c
            for c in self.covariates_
            if c in steps.columns
            and (pd.api.types.is_numeric_dtype(steps[c]) or pd.api.types.is_bool_dtype(steps[c]))
            and steps[c].notna().any()
        ]
        if not known:
            return super()._predict_series(past, steps, levels)
        ts = self.timestamp_column
        season = season_of(pd.concat([past[ts], steps[ts]]))
        both = pd.concat([past[known], steps[known]], ignore_index=True)
        extra = covariate_lag_columns(both, season)
        past = pd.concat([past.reset_index(drop=True), extra.iloc[: len(past)].reset_index(drop=True)], axis=1)
        steps = pd.concat([steps.reset_index(drop=True), extra.iloc[len(past) :].reset_index(drop=True)], axis=1)
        saved = self.covariates_
        self.covariates_ = [*saved, *extra.columns]
        try:
            return super()._predict_series(past, steps, levels)
        finally:
            self.covariates_ = saved


ARMS = {"periods12": Periods12, "target-season-lag": TargetSeasonLag, "covariate-lags": CovariateLags}
# the fev tasks of the 10-task suite with known covariates (the only ones `covariate-lags` changes)
COVARIATE_TASKS = ("rohlik_orders_1D", "solar_with_weather_1H", "epf_be")


def register() -> None:
    """Add the arms to `forecast_research/arms.py`'s `NEW_ARMS` (that folder on the path)."""
    import arms

    arms.NEW_ARMS.update(ARMS)
