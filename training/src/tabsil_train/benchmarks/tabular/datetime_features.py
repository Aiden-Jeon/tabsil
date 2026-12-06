"""Calendar features of datetime columns for the TabArena / BeyondArena system (an experiment,
`training/scripts/eval.py --datetime-features`; off by default).

TabArena's model-agnostic preprocessing gives the other methods each datetime column expanded by
skrub's `DatetimeEncoder(add_weekday=True, periodic_encoding="circular")`
(`tabarena/benchmark/preprocessing/date_feature_generators.py`). TabSil's system
(`_arena_system.prepare_frame`) turns a datetime column into seconds only, so the hour, the weekday
and the season are left for the model to read from one number. `with_calendar_features` wraps
`prepare_frame`: the seconds stay, and per datetime column these columns are appended after all
original columns (so the categorical indices `prepare_frame` returns stay valid):

- year, month, day of month, hour of day (minutes as a fraction), weekday (Monday 0)
- sine and cosine of the month (period 12), the day of month (31), the hour (24) and the
  weekday (7)

A missing timestamp gives missing values. `install` replaces `_arena_system.prepare_frame` (the
system looks the function up when it runs) and returns a function that puts the original back.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

# (name, period) of the circular features
PERIODIC = (("month", 12.0), ("day", 31.0), ("hour", 24.0), ("weekday", 7.0))


def calendar_columns(s: pd.Series, name: str) -> pd.DataFrame:
    """The calendar features (module docstring) of one datetime column `s`."""
    if getattr(s.dt, "tz", None) is not None:
        s = s.dt.tz_localize(None)
    t = s.dt
    values = {
        "year": t.year.astype(float),
        "month": t.month.astype(float),
        "day": t.day.astype(float),
        "hour": t.hour.astype(float) + t.minute.astype(float) / 60.0,
        "weekday": t.weekday.astype(float),
    }
    out = {f"{name}__{k}": v.to_numpy(dtype=float) for k, v in values.items()}
    for key, period in PERIODIC:
        angle = 2 * np.pi * values[key].to_numpy(dtype=float) / period
        out[f"{name}__{key}_sin"] = np.sin(angle)
        out[f"{name}__{key}_cos"] = np.cos(angle)
    return pd.DataFrame(out, index=s.index)


def with_calendar_features(prepare: Callable) -> Callable:
    """`prepare_frame` with the calendar features of the input's datetime columns appended."""

    def prepare_frame(X: pd.DataFrame):
        dates = [c for c in X.columns if pd.api.types.is_datetime64_any_dtype(X[c])]
        out, categorical = prepare(X)
        if not dates:
            return out, categorical
        extra = [calendar_columns(X[c], str(c)) for c in dates]
        extra = pd.concat(extra, axis=1).set_axis(out.index)
        taken = set(map(str, out.columns))
        clash = [c for c in extra.columns if c in taken]
        if clash:
            raise ValueError(f"calendar feature names already in the table: {clash}")
        return pd.concat([out, extra], axis=1), categorical

    prepare_frame.calendar_features = True
    return prepare_frame


def install() -> Callable[[], None]:
    """Use the calendar features in the arena system; returns the function that undoes it."""
    from tabsil_train.benchmarks.tabular import _arena_system as system

    original = system.prepare_frame
    if getattr(original, "calendar_features", False):
        return lambda: None
    system.prepare_frame = with_calendar_features(original)

    def undo() -> None:
        system.prepare_frame = original

    return undo
