"""Calendar features of datetime columns for the arena system
(`tabsil_train.benchmarks.tabular.datetime_features`, `eval.py --datetime-features`)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tabsil_train.benchmarks.tabular.datetime_features import (
    calendar_columns,
    with_calendar_features,
)


def _seconds_only(X: pd.DataFrame):
    # what `_arena_system.prepare_frame` does with datetime and string columns
    X = X.copy()
    categorical = []
    for i, col in enumerate(X.columns):
        if pd.api.types.is_datetime64_any_dtype(X[col]):
            s = X[col]
            s = s.dt.tz_localize(None) if getattr(s.dt, "tz", None) is not None else s
            X[col] = (s - pd.Timestamp(0)) / pd.Timedelta(seconds=1)
        elif not pd.api.types.is_numeric_dtype(X[col]):
            categorical.append(i)
    return X, categorical


def test_calendar_columns_values_and_missing():
    s = pd.Series(pd.to_datetime(["2024-03-05 13:30", None, "2023-12-31 00:00"]))
    out = calendar_columns(s, "t")
    row = out.iloc[0]
    assert (row["t__year"], row["t__month"], row["t__day"]) == (2024, 3, 5)
    assert row["t__hour"] == 13.5 and row["t__weekday"] == 1  # a Tuesday
    np.testing.assert_allclose(row["t__hour_sin"], np.sin(2 * np.pi * 13.5 / 24))
    assert out.iloc[1].isna().all()  # a missing timestamp: missing features
    assert out.iloc[2]["t__weekday"] == 6  # a Sunday
    assert out.shape[1] == 5 + 2 * 4


def test_with_calendar_features_appends_after_the_original_columns():
    X = pd.DataFrame(
        {
            "a": [1.0, 2.0],
            "when": pd.to_datetime(["2024-01-01 06:00", "2024-07-01 18:00"], utc=True),
            "c": ["x", "y"],
        }
    )
    plain, cat = _seconds_only(X)
    out, cat2 = with_calendar_features(_seconds_only)(X)
    assert cat2 == cat == [2]  # the original positions are kept
    assert list(out.columns[:3]) == ["a", "when", "c"]
    np.testing.assert_array_equal(out["when"].to_numpy(), plain["when"].to_numpy())
    assert out["when__month"].tolist() == [1.0, 7.0] and out["when__hour"].tolist() == [6.0, 18.0]
    # no datetime column: unchanged
    same, _ = with_calendar_features(_seconds_only)(X[["a", "c"]])
    assert list(same.columns) == ["a", "c"]
    with pytest.raises(ValueError):
        with_calendar_features(_seconds_only)(X.assign(when__year=0.0))


def test_install_replaces_and_restores_the_systems_prepare_frame():
    system = pytest.importorskip("tabsil_train.benchmarks.tabular._arena_system")
    from tabsil_train.benchmarks.tabular import datetime_features

    original = system.prepare_frame
    undo = datetime_features.install()
    try:
        assert system.prepare_frame is not original
        X = pd.DataFrame({"when": pd.to_datetime(["2024-01-01", "2024-02-01"])})
        out, _ = system.prepare_frame(X)
        assert "when__month" in out.columns
        assert datetime_features.install()() is None  # installing twice is a no-op
    finally:
        undo()
    assert system.prepare_frame is original
