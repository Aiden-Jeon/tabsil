"""Synthetic series tables in the forecaster's form (`transforms.series`, `graph_scm_series_mix`):
the table's shape, its columns against the forecaster's own, the train-row target scaling, the
share of the tables replaced, and that the priors without the option draw what they drew."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from tabsil.tasks.forecast import time_features
from tabsil_train import recipe
from tabsil_train.priors import graph_scm as P
from tabsil_train.priors import prior_module
from tabsil_train.priors.pipeline import Group, Rng
from tabsil_train.priors.transforms import SeriesTable
from tabsil_train.priors.transforms import series as S
from tabsil_train.priors.transforms.tasks import MAX_ABS_TARGET

SIZES = dict(min_rows=80, max_rows=160, log_uniform_rows=True, max_cells=160 * 40, max_features=40)
N_TIME = 28  # running index, year, 8 calendar sin/cos pairs, 5 FFT sin/cos pairs


@pytest.mark.parametrize("n_rows", [16, 40, 400, 2048])
def test_tables_have_the_shape_and_a_train_row_target(n_rows):
    r = np.random.default_rng(n_rows)
    n_train = int(0.8 * n_rows)
    made = 0
    for _ in range(30):
        out = S.series_table(n_rows, n_train, 40, r)
        if out is None:
            continue
        made += 1
        x, y = out
        assert x.shape == (n_rows, 40) and y.shape == (n_rows,)
        assert np.isfinite(x).all() and np.isfinite(y).all()
        assert abs(y[:n_train].mean()) < 1e-6
        assert (
            y[:n_train].std() == pytest.approx(1.0, rel=1e-6) or np.abs(y).max() == MAX_ABS_TARGET
        )
        assert np.abs(y).max() <= MAX_ABS_TARGET
    assert made >= 25  # few series are drawn again


def test_columns_are_the_forecasters_own():
    """Without covariates and with room for every column, the table's first columns are
    `time_features` of its timestamps with the periods found in the train rows' target."""
    r = np.random.default_rng(3)
    checked = 0
    for _ in range(40):
        state = r.bit_generator.state
        timestamps, periods = S._timestamps(r, 300)
        y, covariates = S.draw_series(r, 300, periods)
        r.bit_generator.state = state
        out = S.series_table(300, 240, 40, r)
        if out is None or covariates.shape[1]:
            continue
        x, _ = out
        expected = time_features(timestamps, y[:240]).to_numpy(dtype=np.float64)
        np.testing.assert_allclose(x[:, :N_TIME], expected)
        assert (x[:, N_TIME:] == 0).all()  # the columns beyond the forecaster's are unused
        np.testing.assert_array_equal(x[:, 0], np.arange(300))  # the running index
        checked += 1
    assert checked >= 10


def test_few_columns_keep_the_running_index():
    r = np.random.default_rng(0)
    for n_features in (1, 3, 10):
        out = None
        while out is None:
            out = S.series_table(120, 96, n_features, r)
        x, _ = out
        assert x.shape == (120, n_features)
        assert any(np.array_equal(x[:, j], np.arange(120)) for j in range(n_features))


def test_timestamps_fit_pandas_at_every_frequency():
    r = np.random.default_rng(1)
    for n in (16, 400, 2048, 10_240):
        for _ in range(50):
            timestamps, _ = S._timestamps(r, n)
            assert len(timestamps) == n and timestamps.is_monotonic_increasing
            assert S.FIRST_YEAR <= timestamps[0].year and timestamps[-1].year <= S.LAST_YEAR


def test_monthly_and_coarser_steps_are_calendar_steps():
    r = np.random.default_rng(2)
    seen = set()
    for _ in range(300):
        timestamps, periods = S._timestamps(r, 200)
        step = timestamps[1] - timestamps[0]
        if step >= np.timedelta64(28, "D"):
            seen.add(periods)
            assert (timestamps.day == 1).all()
    assert {(12.0,), (4.0,), ()} <= seen


def _group(n_datasets: int, n_rows: int = 100, n_train: int = 80, n_features: int = 30) -> Group:
    x = torch.randn(n_rows, n_datasets, n_features)
    y = torch.randn(n_rows, n_datasets)
    return Group(x, y, n_train, {})


def test_series_table_replaces_unordered_datasets_only():
    rng = Rng.from_seed(0)
    group = _group(6)
    group = replace(group, ordered=torch.tensor([True, False, True, False, False, False]))
    out = SeriesTable(1.0)(group, rng)
    while out is None:
        out = SeriesTable(1.0)(group, rng)
    assert out.ordered.all()
    # the sorted datasets are left as they were
    for d in (0, 2):
        assert torch.equal(out.x[:, d], group.x[:, d]) and torch.equal(out.y[:, d], group.y[:, d])
    index = torch.arange(100, dtype=out.x.dtype)
    for d in (1, 3, 4, 5):  # replaced: one column is the running index
        assert any(torch.equal(out.x[:, d, j], index) for j in range(out.x.shape[2]))


def test_the_series_prior_of_the_forecast_prior_study():
    mix = prior_module("graph_scm_series_mix")
    base = prior_module("graph_scm_hicard_missing").OPTIONS
    assert mix.OPTIONS == {**base, "sorted_split_prob": 0.25, "series_table_prob": 1.0 / 3.0}
    assert mix.TARGET_OPTIONS == {}  # the borders are the base prior's
    config = replace(recipe.curriculum(2), **SIZES)
    regression = mix.make_prior(config, "regression", 5)
    series = sorted_or_series = 0
    for _ in range(80):
        batch = regression.sample_batch(1)
        if batch.ordered is not None and batch.ordered.any():
            sorted_or_series += 1
            series += bool(torch.equal(batch.x[0, :, 0], torch.arange(batch.x.shape[1]).float()))
    assert 20 <= sorted_or_series <= 60  # about half of the regression tables
    # about a quarter are series; those without covariates (70%) carry the running index first
    assert 5 <= series <= 32
    classification = mix.make_prior(config, "classification", 5)
    batch = classification.sample_batch(2)
    assert batch.ordered is None or not batch.ordered.any()


def test_without_the_option_the_prior_has_no_series_part():
    """`series_table_prob` 0 adds no transform, so the other priors draw what they drew."""
    for name in ("graph_scm_hicard_missing", "graph_scm_sorted_mix"):
        prior = prior_module(name).make_prior(
            replace(recipe.curriculum(2), **SIZES), "regression", 0
        )
        assert prior.series == ()
        assert not any(isinstance(t, SeriesTable) for t in prior.pipeline.transforms)
    # one prior at a time: TabICL's generator uses the global random state, which each seeds
    x = P.GraphSCMPrior("regression", seed=4, missing_dataset_prob=0.0, **SIZES).sample_batch(2)
    y = P.GraphSCMPrior(
        "regression", seed=4, missing_dataset_prob=0.0, series_table_prob=0.0, **SIZES
    ).sample_batch(2)
    assert torch.equal(x.x, y.x) and torch.equal(x.y, y.y)
