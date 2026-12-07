"""The directions reads' scripts (`scripts/directions_reads`): the recalibration arms of
`forecast_calibration.py` on synthetic kept forecasts. No model, no fev, no MLflow."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
LEVELS = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])


@pytest.fixture(scope="module")
def fc():
    paths = [str(SCRIPTS / "directions_reads"), str(SCRIPTS / "forecast_research")]
    sys.path[:0] = paths
    try:
        yield SimpleNamespace(
            calib=importlib.import_module("forecast_calibration"),
            analyze=importlib.import_module("analyze"),
        )
    finally:
        for p in paths:
            sys.path.remove(p)
        for name in ("forecast_calibration", "analyze"):
            sys.modules.pop(name, None)


def _run_folder(tmp_path: Path, sigma: float, n_windows: int = 10, series: int = 40, horizon: int = 6):
    """A run folder as `analyze.fetch` writes it: truths N(0, 1), forecasts the quantiles of
    N(0, sigma^2), scale 1, and fev's window SQL computed from the arrays."""
    rng = np.random.default_rng(0)
    q_row = norm.ppf(LEVELS) * sigma
    windows, rows = {}, []
    for i in range(n_windows):
        y = rng.normal(size=(series, horizon))
        q = np.broadcast_to(q_row, (series, horizon, 9)).copy()
        w = {"ids": np.array([f"s{j}" for j in range(series)]), "y": y, "point": np.zeros_like(y),
             "q": q, "scale": np.ones(series)}  # fmt: skip
        windows[i] = w
        rows.append({"method": "TabSil", "task": "t", "window": i, "cutoff": str(i), "SQL": 0.0, "MASE": 0.0})
    (tmp_path / "arrays").mkdir(parents=True)
    np.savez_compressed(
        tmp_path / "arrays" / "t.npz", **{f"w{i}_{k}": v for i, w in windows.items() for k, v in w.items()}
    )
    frame = pd.DataFrame(rows)
    return tmp_path, windows, frame


def _write_windows(folder: Path, frame: pd.DataFrame, calib, windows) -> None:
    frame = frame.copy()
    frame["SQL"] = [calib.score(windows[i], windows[i]["q"])["SQL"] for i in frame.window]
    frame["MASE"] = [calib.score(windows[i], windows[i]["q"])["MASE"] for i in frame.window]
    (folder / "fev").mkdir(parents=True, exist_ok=True)
    frame.to_csv(folder / "fev" / "windows.csv", index=False)


def test_quantile_function_reads_the_levels_and_extends_linearly(fc):
    q = np.arange(9, dtype=float)[None, None, :] * 2.0  # q(level) = 20 * (level - 0.1)
    assert np.allclose(fc.calib.quantile_at(q, LEVELS), q)
    out = fc.calib.quantile_at(q, np.array([0.05, 0.15, 0.95]))
    assert np.allclose(out, [[[-1.0, 1.0, 17.0]]])


def test_isotonic_and_the_level_map(fc):
    assert np.allclose(fc.calib.isotonic(np.array([0.1, 0.3, 0.2, 0.4])), [0.1, 0.25, 0.25, 0.4])
    assert np.allclose(fc.calib.level_map(LEVELS), LEVELS)  # calibrated: nothing moves
    wide = norm.cdf(norm.ppf(LEVELS) * 2.0)  # coverage of a forecast twice as wide
    u = fc.calib.level_map(wide)
    assert u[0] > 0.1 and u[-1] < 0.9 and u[4] == pytest.approx(0.5)  # read nearer the median
    assert np.isnan(fc.calib.level_map(np.full(9, np.nan))).sum() == 0


def test_arms_narrow_an_over_wide_forecast(fc, tmp_path):
    folder, windows, frame = _run_folder(tmp_path, sigma=1.8)
    _write_windows(folder, frame, fc.calib, windows)
    out = fc.calib.read(folder, ["t"])
    s = out["summary"]
    assert s["windows_scored"] == 8  # 10 windows, the first 2 fit the maps
    assert s["arms"]["own"]["coverage80"] > 0.9
    for arm in ("map_horizon", "map_global", "online"):
        entry = s["arms"][arm]
        assert entry["SQL"]["geomean"] < 0.98, arm
        assert abs(entry["coverage80"] - 0.8) < abs(s["arms"]["own"]["coverage80"] - 0.8), arm
        assert entry["width80"] < s["arms"]["own"]["width80"], arm
    assert s["arms"]["map_global"]["candidate"]


def test_a_calibrated_forecast_is_left_alone(fc, tmp_path):
    folder, windows, frame = _run_folder(tmp_path, sigma=1.0)
    _write_windows(folder, frame, fc.calib, windows)
    s = fc.calib.read(folder, ["t"])["summary"]
    for arm in ("map_horizon", "map_global", "online"):
        assert s["arms"][arm]["SQL"]["geomean"] == pytest.approx(1.0, abs=0.03), arm
        assert not s["arms"][arm]["candidate"]


def test_the_arrays_must_be_the_scored_forecasts(fc, tmp_path):
    folder, windows, frame = _run_folder(tmp_path, sigma=1.0)
    frame["SQL"] = 9.0  # not what the arrays give
    (folder / "fev").mkdir(parents=True, exist_ok=True)
    frame.to_csv(folder / "fev" / "windows.csv", index=False)
    with pytest.raises(RuntimeError, match="from the arrays"):
        fc.calib.read(folder, ["t"])


# --- grouped_probe.py ---------------------------------------------------------------------------


@pytest.fixture()
def probe():
    sys.path.insert(0, str(SCRIPTS / "directions_reads"))
    try:
        module = importlib.import_module("grouped_probe")
        module.RECORDS.clear()
        yield module
    finally:
        sys.path.remove(str(SCRIPTS / "directions_reads"))
        sys.modules.pop("grouped_probe", None)


def test_probe_records_the_group_column_and_repeated_vectors(probe):
    probe.CURRENT.update(task="t", group_on="unit", group_labels="per_sample")
    X = pd.DataFrame({"a": [1.0, 1.0, 2.0, 3.0], "unit": ["u1", "u2", "u1", "u3"], "b": [0, 0, 1, 2]})
    est = probe.Probe("regression", categorical=[1]).fit(X, np.array([1.0, 2.0, 3.0, 4.0]))
    rec = probe.RECORDS[-1]
    assert rec["group_in_X"] and rec["group_categorical"] and rec["group_dtype"] in ("object", "str")
    assert rec["train_groups"] == 3
    assert rec["train_rows_repeated"] == pytest.approx(0.5)  # rows 0 and 1 share (a, b)
    assert rec["train_rows_repeated_with_group"] == 0.0  # not with the unit
    Xt = pd.DataFrame({"a": [1.0, 9.0], "unit": ["u9", "u1"], "b": [0, 0]})
    assert np.allclose(est.predict(Xt), 2.5)
    assert rec["test_rows_in_train"] == pytest.approx(0.5) and rec["test_groups_seen"] == pytest.approx(0.5)


def test_probe_without_the_group_column_and_for_classes(probe):
    probe.CURRENT.update(task="t", group_on="unit", group_labels="per_sample")
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    est = probe.Probe("binary", categorical=[]).fit(X, np.array([0, 1, 1]))
    assert not probe.RECORDS[-1]["group_in_X"]
    proba = est.predict_proba(pd.DataFrame({"a": [5.0]}))
    assert proba.shape == (1, 2) and np.allclose(proba, [[1 / 3, 2 / 3]])


# --- wrapper_arms.py ------------------------------------------------------------------------------


@pytest.fixture()
def wa():
    paths = [str(SCRIPTS / "directions_reads"), str(SCRIPTS / "forecast_research")]
    sys.path[:0] = paths
    try:
        module = importlib.import_module("wrapper_arms")
        module.register()
        yield SimpleNamespace(wa=module, arms=importlib.import_module("arms"))
    finally:
        for p in paths:
            sys.path.remove(p)
        for name in ("wrapper_arms", "arms", "common"):
            sys.modules.pop(name, None)


def test_season_follows_the_wrapper(wa):
    s = wa.wa
    assert s.season_from_freq("h") == 24 and s.season_from_freq("D") == 7
    assert s.season_from_freq("MS") == 12 and s.season_from_freq("W") == 4
    assert s.season_from_freq("15min") == 96
    assert s.season_of(pd.date_range("2024-01-01", periods=30, freq="D")) == 7
    assert s.season_of(pd.date_range("2024-01-01", periods=30, freq="MS")) == 12


def test_target_season_lag_is_known_only_where_it_is_in_the_context(wa):
    lag = wa.wa.target_season_lag(np.arange(10.0), horizon=6, season=4)
    assert np.isnan(lag[:4]).all()
    np.testing.assert_array_equal(lag[4:10], np.arange(6.0))  # context rows 4..9 read rows 0..5
    np.testing.assert_array_equal(lag[10:14], [6.0, 7.0, 8.0, 9.0])  # the first 4 horizon steps
    assert np.isnan(lag[14:]).all()


def test_covariate_lags_and_mean(wa):
    values = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0]})
    out = wa.wa.covariate_lag_columns(values, season=2)
    assert list(out.columns) == ["x_lag_1", "x_lag_2", "x_mean_2"]
    np.testing.assert_array_equal(out["x_lag_1"].to_numpy()[1:], [1.0, 2.0, 3.0, 4.0])
    np.testing.assert_array_equal(out["x_lag_2"].to_numpy()[2:], [1.0, 2.0, 3.0])
    np.testing.assert_allclose(out["x_mean_2"], [1.0, 1.5, 2.5, 3.5, 4.5])


def test_twelve_periods_keep_the_other_features(wa):
    t = np.arange(400.0)
    y = sum(np.sin(2 * np.pi * t / p) for p in (5, 7, 11, 13, 17, 19, 23))
    ts = pd.date_range("2024-01-01", periods=420, freq="h")
    base = wa.wa._TIME_FEATURES(ts, y)
    wide = wa.wa.time_features_periods(ts, y)
    assert [c for c in base.columns if not c.startswith(("sin_#", "cos_#"))] == [
        c for c in wide.columns if not c.startswith(("sin_#", "cos_#"))
    ]
    assert sum(c.startswith("sin_#") for c in wide.columns) == 12
    assert (wide[[f"sin_#{i}" for i in range(5, 12)]].abs().sum() > 0).sum() >= 2  # more than 5 found


def test_wrapper_arms_run_and_change_the_forecast(wa):
    import torch
    import train_helpers as helpers

    borders = torch.linspace(-4, 4, 33)
    rng = np.random.default_rng(0)
    n = 60
    ts = pd.date_range("2024-01-01", periods=n + 6, freq="D")
    y = np.sin(2 * np.pi * np.arange(n) / 7) + 0.1 * rng.normal(size=n)
    cov = rng.normal(size=n + 6)
    context = pd.DataFrame({"timestamp": ts[:n], "target": y, "c": cov[:n]})
    future = pd.DataFrame({"timestamp": ts[n:], "c": cov[n:]})
    out = {}
    for arm in ("default", "periods12", "target-season-lag", "covariate-lags"):
        fc = wa.arms.make_forecaster(helpers.tiny_model(), borders, arm, n_estimators=2, random_state=0)
        out[arm] = fc.fit(context).predict(future=future)["predictions"].to_numpy()
        assert np.isfinite(out[arm]).all()
    assert not np.allclose(out["target-season-lag"], out["default"])
    assert not np.allclose(out["covariate-lags"], out["default"])
    assert wa.wa.tf.time_features is wa.wa._TIME_FEATURES  # restored after every block


# --- drop_group.py ------------------------------------------------------------------------------


def test_drop_group_only_for_label_per_sample_tasks():
    sys.path.insert(0, str(SCRIPTS / "directions_reads"))
    try:
        dg = importlib.import_module("drop_group")
        per_sample = SimpleNamespace(group_on="unit", group_labels=SimpleNamespace(value="per_sample"))
        per_group = SimpleNamespace(group_on="unit", group_labels="per_group")
        assert dg.columns_to_drop(per_sample, ["a", "unit"]) == ["unit"]
        assert dg.columns_to_drop(per_sample, ["a"]) == []
        assert dg.columns_to_drop(per_group, ["a", "unit"]) == []
        assert dg.columns_to_drop(SimpleNamespace(group_on=None, group_labels=None), ["unit"]) == []
        assert dg.columns_to_drop(None, ["unit"]) == []
        two = SimpleNamespace(group_on=["u", "v"], group_labels="PER_SAMPLE")
        assert dg.columns_to_drop(two, ["u", "v", "a"]) == ["u", "v"]
    finally:
        sys.path.remove(str(SCRIPTS / "directions_reads"))
        sys.modules.pop("drop_group", None)


# --- row_selection.py ---------------------------------------------------------------------------


@pytest.fixture()
def rs():
    sys.path.insert(0, str(SCRIPTS / "directions_reads"))
    try:
        yield importlib.import_module("row_selection")
    finally:
        sys.path.remove(str(SCRIPTS / "directions_reads"))
        sys.modules.pop("row_selection", None)


def _regression_table(n: int, m: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n + m, 4))
    y = np.sin(X[:, 0]) + 0.5 * X[:, 1] + 0.1 * rng.normal(size=n + m)
    return pd.DataFrame(X[:n]), y[:n], pd.DataFrame(X[n:]), y[n:]


def test_top_keys_match_the_attention_and_restore_it(rs):
    import torch
    import train_helpers as helpers
    from tabsil.inference.ensemble import EnsembleRegressor

    model = helpers.tiny_model()
    borders = torch.linspace(-4, 4, 33)
    X, y, Xt, _ = _regression_table(50, 7)
    attention = model.icl_layers[-1].attention
    est = EnsembleRegressor(model, borders, n_estimators=1, device="cpu", random_state=0).fit(X, y)
    with rs.TopKeys(attention, keep=5, chunk=3) as top:
        est.predict(Xt)
    idx, w = top.result()
    assert idx.shape == (7, 5) and w.shape == (7, 5)
    assert ((idx >= 0) & (idx < 50)).all()
    assert (np.diff(w.astype(float), axis=1) <= 1e-3).all()  # largest first
    assert "forward" not in attention.__dict__ and "forward_queries" not in attention.__dict__
    # the same keys with the context forwarded jointly (no stored train context)
    est2 = EnsembleRegressor(model, borders, n_estimators=1, device="cpu", random_state=0, train_context=False).fit(X, y)
    with rs.TopKeys(attention, keep=5) as top2:
        est2.predict(Xt)
    idx2, _ = top2.result()
    assert (np.sort(idx2, axis=1) == np.sort(idx, axis=1)).mean() > 0.9


def test_selected_and_random_arms_predict_with_matched_contexts(rs, tmp_path):
    import json

    import torch
    import train_helpers as helpers
    from tabsil.inference.ensemble import EnsembleRegressor

    model = helpers.tiny_model()
    borders = torch.linspace(-4, 4, 33)
    X, y, Xt, _ = _regression_table(120, 40)

    def make():
        return EnsembleRegressor(model, borders, n_estimators=2, device="cpu", random_state=0)

    out = {}
    for arm in ("selected", "random"):
        log = tmp_path / f"{arm}.jsonl"
        est = rs.SelectedRows(make, model, arm=arm, pool_rows=100, keep=10, max_context=30, cap_keys=64, log=log)
        out[arm] = est.fit(X, y).predict(Xt)
        assert np.isfinite(out[arm]).all() and out[arm].shape == (40,)
        stats = json.loads(log.read_text().splitlines()[-1])
        assert stats["pool"] == 100 and sum(c["queries"] for c in stats["clusters"]) == 40
        assert all(c["context"] <= 30 for c in stats["clusters"])
        out[arm + "_sizes"] = [c["context"] for c in stats["clusters"]]
    assert out["selected_sizes"] == out["random_sizes"]  # same clusters, same context sizes
    assert not np.allclose(out["selected"], out["random"])
    assert all(m.__dict__.get("forward") is None for m in [l.attention.log_scale for l in model.icl_layers])


# --- forecast_combination.py --------------------------------------------------------------------


def test_combination_weights_follow_earlier_windows(fc):
    sys.path.insert(0, str(SCRIPTS / "directions_reads"))
    try:
        comb = importlib.import_module("forecast_combination")
        rng = np.random.default_rng(0)
        q_row = norm.ppf(LEVELS)
        kept, stats = {}, {}
        for i in range(5):
            y = rng.normal(size=(3, 4))
            ids = np.array(["a", "b", "c"])
            wide = np.broadcast_to(q_row * 3.0, (3, 4, 9)).copy()  # TabSil: much too wide
            good = np.broadcast_to(q_row, (3, 4, 9)).copy()
            kept[i] = {"ids": ids, "y": y, "q": wide, "point": np.zeros((3, 4)), "scale": np.ones(3)}
            stats[i] = {
                "seasonal_naive": {"ids": ids[::-1], "q": good[::-1], "point": np.zeros((3, 4))},
                "auto_ets": {"ids": ids, "q": wide * 2, "point": np.zeros((3, 4))},
                "auto_theta": {"ids": ids, "q": wide * 2, "point": np.zeros((3, 4))},
            }
        out = comb.combine_task(kept, stats)
        assert np.allclose(out[0]["weights"][:, 0], 1.0)  # first window: TabSil alone
        w = out[4]["weights"]
        assert (w.argmax(1) == 1).all() and np.allclose(w.sum(1), 1.0)  # the calibrated one leads
        assert (np.diff(out[4]["q"], axis=-1) >= 0).all()
        loss_comb = comb.window_loss(kept[4]["y"], out[4]["q"], kept[4]["scale"]).mean()
        equal = np.sort(np.mean([kept[4]["q"], stats[4]["seasonal_naive"]["q"][::-1], stats[4]["auto_ets"]["q"],
                                 stats[4]["auto_theta"]["q"]], axis=0), axis=-1)  # fmt: skip
        loss_equal = comb.window_loss(kept[4]["y"], equal, kept[4]["scale"]).mean()
        assert loss_comb < loss_equal  # the weights beat a plain average of the candidates
    finally:
        sys.path.remove(str(SCRIPTS / "directions_reads"))
        sys.modules.pop("forecast_combination", None)
