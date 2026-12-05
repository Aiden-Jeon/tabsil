"""The forecast research scripts (`scripts/forecast_research`): the forecast arms, the arrays that
`fev_run.py` keeps per window and their recomputed scores, and D1's summary. Run on a tiny
randomized model or without a model; neither fev nor its data is needed."""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import train_helpers as helpers

FR_DIR = Path(__file__).resolve().parents[1] / "scripts" / "forecast_research"
MODULES = ("common", "arms", "fev_run", "d1_forecast", "analyze")
BORDERS = torch.linspace(-4, 4, 33)
LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


@pytest.fixture(scope="module")
def fr(tmp_path_factory):
    """The scripts of the folder as modules (they import each other by name), writing to a
    temporary folder."""
    out = tmp_path_factory.mktemp("fr")
    saved = {k: os.environ.get(k) for k in ("FR_OUT", "FR_DEVICE")}
    os.environ.update(FR_OUT=str(out), FR_DEVICE="cpu")
    sys.path.insert(0, str(FR_DIR))
    try:
        yield SimpleNamespace(out=out, **{m: importlib.import_module(m) for m in MODULES})
    finally:
        sys.path.remove(str(FR_DIR))
        for name in MODULES:
            sys.modules.pop(name, None)
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _series(y: np.ndarray) -> pd.DataFrame:
    ts = pd.date_range("2024-01-01", periods=len(y), freq="D")
    return pd.DataFrame({"timestamp": ts, "target": y})


# --- forecast arms ----------------------------------------------------------------------------


def test_forecast_arms_set_the_recipe(fr):
    arms = fr.arms
    model = helpers.tiny_model()
    plain8 = arms.make_forecaster(model, BORDERS, "plain8+trend", n_estimators=4)
    assert plain8.regressor_kwargs == {"member_kinds": ("standard",)}
    assert plain8.trend and not plain8.target_power and plain8.n_estimators == 4
    default = arms.make_forecaster(model, BORDERS, "default")
    assert default.regressor_kwargs == {} and default.target_power and not default.trend
    assert arms.make_forecaster(model, BORDERS, "plain").n_estimators == 2
    with pytest.raises(ValueError, match="unknown forecast arm"):
        arms.make_forecaster(model, BORDERS, "plain9")


def test_default_arm_is_the_released_forecaster(fr):
    from tabsil import TabSilForecaster

    y = np.sin(np.arange(60.0) / 3) + 0.1 * np.random.default_rng(0).normal(size=60)
    model = helpers.tiny_model()
    arm = fr.arms.make_forecaster(model, BORDERS, "default", n_estimators=2).fit(_series(y))
    released = TabSilForecaster(model, BORDERS, n_estimators=2).fit(_series(y))
    pd.testing.assert_frame_equal(arm.predict(5), released.predict(5))


def test_no_target_power_only_within_the_block(fr):
    from tabsil.inference.ensemble import EnsembleRegressor
    from tabsil.tasks.regression import TabSilRegressor

    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(40, 3)), rng.lognormal(size=40)
    original = EnsembleRegressor._default_members

    def power_members() -> list[bool]:
        reg = TabSilRegressor(helpers.tiny_model(), BORDERS, n_estimators=4).fit(x, y)
        return [m is not None for m in reg.border_maps_]

    assert power_members() == [False, False, True, True]
    with fr.arms.no_target_power():
        assert power_members() == [False] * 4
    assert EnsembleRegressor._default_members is original
    with pytest.raises(RuntimeError), fr.arms.no_target_power():
        raise RuntimeError
    assert EnsembleRegressor._default_members is original
    assert power_members() == [False, False, True, True]


def test_trend_arm_continues_an_exact_line(fr):
    t = np.arange(50.0)
    fc = fr.arms.make_forecaster(helpers.tiny_model(), BORDERS, "default+trend", n_estimators=2)
    pred = fc.fit(_series(3.0 + 0.5 * t)).predict(6)
    expected = 3.0 + 0.5 * (50 + np.arange(6))
    for column in ("predictions", "0.1", "0.9"):
        np.testing.assert_allclose(pred[column], expected, atol=1e-8)


def test_trend_arm_forecasts_the_residual_and_adds_the_line(fr):
    rng = np.random.default_rng(1)
    t = np.arange(80.0)
    y = np.sin(2 * np.pi * t / 7) + 0.3 * rng.normal(size=80)

    def make(arm):
        return fr.arms.make_forecaster(helpers.tiny_model(), BORDERS, arm, n_estimators=2)

    base = make("plain8+trend").fit(_series(y)).predict(5)
    shifted = make("plain8+trend").fit(_series(y + 10.0 + 2.0 * t)).predict(5)
    line = 10.0 + 2.0 * (80 + np.arange(5))
    for column in ("predictions", "0.1", "0.5", "0.9"):
        np.testing.assert_allclose(shifted[column], base[column] + line, atol=1e-3)
    intercept, slope = fr.arms.fit_line(y)
    residual = make("plain8").fit(_series(y - intercept - slope * t)).predict(5)
    continued = intercept + slope * (80 + np.arange(5))
    np.testing.assert_allclose(base["predictions"], residual["predictions"] + continued, atol=1e-6)


# --- the arrays fev_run.py keeps ----------------------------------------------------------------


def test_seasonal_error_follows_fev(fr):
    y = np.array([1.0, 2.0, np.nan, 4.0, 7.0, 7.0])
    # lag-2 differences: |nan-1|, |4-2|, |7-nan|, |7-4| -> mean of 2 and 3
    out = fr.fev_run.seasonal_error([y, np.array([5.0]), np.array([np.nan, np.nan, 1.0])], 2)
    assert out[0] == pytest.approx(2.5)
    assert np.isnan(out[1]) and np.isnan(out[2])  # too short; no pair without a missing value


def test_context_stats_of_a_line(fr):
    y = 10.0 + 0.5 * np.arange(200.0)
    y[3] = np.nan  # filled forward like the forecaster does
    stats = fr.fev_run.context_stats(y, 100, seasonality=7, horizon=10, scale=2.0)
    assert stats["n_past"] == 200 and stats["n_ctx"] == 100
    assert stats["ctx_max"] == pytest.approx(y[-1]) and stats["ctx_min"] == pytest.approx(y[100])
    # slope 0.5 per step, so the rise over one horizon of 10 steps is 5, which is 2.5 scales
    assert stats["slope_all"] == pytest.approx(2.5) and stats["slope_recent"] == pytest.approx(2.5)
    # k = max(7, 10) = 10: the last 10 values against the 10 before them, 10 steps apart
    assert stats["level_change"] == pytest.approx(0.5 * 10 / 2.0)


def test_sql_and_mase_from_the_arrays(fr):
    rng = np.random.default_rng(0)
    n, h = 4, 3
    y = rng.normal(size=(n, h))
    q = np.sort(rng.normal(size=(n, h, len(LEVELS))), axis=-1)
    point = q[..., 4]
    scale = np.array([1.0, 2.0, np.nan, 0.0])  # the last two are left out, as fev does
    y[0, 1] = np.nan  # a missing truth is left out too
    sql, mase = fr.fev_run.sql_mase({"y": y, "q": q, "point": point, "scale": scale})
    keep = [(i, j) for i in range(2) for j in range(h) if not (i == 0 and j == 1)]
    losses = [
        np.mean(
            [2 * abs((y[i, j] - q[i, j, k]) * ((y[i, j] <= q[i, j, k]) - lv)) for k, lv in
             enumerate(LEVELS)]
        )
        / scale[i]
        for i, j in keep
    ]  # fmt: skip
    assert sql == pytest.approx(np.mean(losses))
    assert mase == pytest.approx(np.mean([abs(y[i, j] - point[i, j]) / scale[i] for i, j in keep]))


def test_window_arrays_keep_the_scored_forecasts(fr):
    """`window_arrays` reads fev's past, truth and predictions columns (list per series); a fake
    window with the same columns stands in for fev's."""
    horizon = 2
    past = {"id": ["a", "b"], "y": [[1.0, 2.0, 3.0, 5.0], [4.0, 4.0, 6.0, np.nan, 8.0]]}
    truth = {"id": ["a", "b"], "y": [[6.0, 7.0], [9.0, 9.5]]}
    window = SimpleNamespace(get_input_data=lambda: (past, None), get_ground_truth=lambda: truth)
    task = SimpleNamespace(
        target_columns=["y"], id_column="id", seasonality=1, horizon=horizon, task_name="t"
    )
    pred = {"predictions": [[5.5, 6.5], [8.5, 9.0]]}
    pred.update({str(lv): [[5.0 + lv, 6.0 + lv], [8.0 + lv, 9.0 + lv]] for lv in LEVELS})
    arrays = fr.fev_run.window_arrays(task, window, {"y": pred}, max_context_length=3)
    assert list(arrays["ids"]) == ["a", "b"]
    np.testing.assert_allclose(arrays["y"], [[6.0, 7.0], [9.0, 9.5]])
    assert arrays["q"].shape == (2, horizon, 9) and arrays["q"][1, 0, 0] == pytest.approx(8.1)
    # lag-1 pairs: a has 1, 1, 2; b has 0, 2 and two pairs with its missing value
    np.testing.assert_allclose(arrays["scale"], [4.0 / 3, 1.0])
    assert arrays["stats"][1]["n_ctx"] == 3 and arrays["stats"][1]["ctx_max"] == 8.0
    truth_bad = {"id": ["b", "a"], "y": truth["y"]}
    window.get_ground_truth = lambda: truth_bad
    with pytest.raises(ValueError, match="order"):
        fr.fev_run.window_arrays(task, window, {"y": pred}, max_context_length=3)


def test_save_arrays_round_trip(fr, tmp_path):
    arrays = {
        "ids": np.asarray(["a"]),
        "y": np.ones((1, 2)),
        "point": np.zeros((1, 2)),
        "q": np.zeros((1, 2, 9)),
        "scale": np.ones(1),
        "stats": [{"item": "a", "n_ctx": 5}],
    }
    fr.fev_run.save_arrays([("t", 3, arrays, {"SQL": 1.0})], tmp_path)
    kept = np.load(tmp_path / "arrays" / "t.npz")
    assert set(kept.files) == {f"w3_{k}" for k in ("ids", "y", "point", "q", "scale")}
    assert list(kept["w3_ids"]) == ["a"]
    series = pd.read_csv(tmp_path / "series.csv")
    assert list(series.columns) == ["task", "window", "item", "n_ctx"]
    assert pd.read_csv(tmp_path / "quantile_sql.csv").SQL.tolist() == [1.0]


# --- D1 ---------------------------------------------------------------------------------------


def test_d1_series_and_summary(fr):
    d1 = fr.d1_forecast
    rng = np.random.default_rng(0)
    y = d1.series("linear", 15.0, rng)
    assert len(y) == d1.L + d1.H
    # the rise over the horizon is the strength in noise sds
    t = np.arange(d1.L + d1.H, dtype=float)
    assert (15.0 * t / d1.H)[-1] - (15.0 * t / d1.H)[-1 - d1.H] == pytest.approx(15.0)
    rows = [
        {"arm": "a", "kind": k, "strength": s, "seed": seed, "capture": 1.0, "mase_tabsil": m,
         "mase_snaive": 2.0, "mase_ols": 1.0, "max_pred_minus_ctx_max": seed,
         "true_max_minus_ctx_max": 0.0}
        for (k, s), m in zip(d1.CELLS, range(len(d1.CELLS)), strict=True)
        for seed in range(2)
    ]  # fmt: skip
    summary = d1.summarize(pd.DataFrame(rows))
    cells = summary[summary.kind == "trend cells"]
    # the 9 trend cells have MASE 1..9 (the no-trend cell is 0)
    assert cells.mase_tabsil.item() == pytest.approx(5.0)
    assert (summary[summary.kind != "trend cells"].max_pred_minus_ctx_max_seed_max == 1).all()


# --- analyze.py -------------------------------------------------------------------------------


def _windows_folder(folder: Path, task_errors: dict[str, list[float]]) -> Path:
    rows = [
        {"method": "TabSil", "task": task, "window": i, "cutoff": str(-i), "SQL": e, "MASE": 2 * e}
        for task, errors in task_errors.items()
        for i, e in enumerate(errors)
    ]
    (folder / "fev").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(folder / "fev" / "windows.csv", index=False)
    return folder


def test_paired_ratios_and_intervals(fr, tmp_path):
    an = fr.analyze
    a = an.windows(_windows_folder(tmp_path / "a", {"t1": [1.0, 2.0, 3.0], "t2": [1.0, 1.0]}))
    b = an.windows(_windows_folder(tmp_path / "b", {"t1": [0.5, 1.0, 1.5], "t2": [2.0, 2.0]}))
    out = an.paired(a, b, "SQL")
    assert out["table"].loc["t1", "ratio"] == pytest.approx(0.5)
    assert out["table"].loc["t2", "ratio"] == pytest.approx(2.0)
    assert out["table"].loc["t1", "b_lower"] == 3 and out["table"].loc["t2", "b_lower"] == 0
    assert out["geomean"] == pytest.approx(1.0) and out["tasks_lower"] == 1
    # a constant ratio within each task leaves no window noise
    assert out["ci_windows"][0] == pytest.approx(1.0) and out["ci_windows"][1] == pytest.approx(1.0)
    lo, hi = out["ci_tasks"]
    assert lo == pytest.approx(0.5) and hi == pytest.approx(2.0)
    with pytest.raises(ValueError, match="different windows"):
        an.paired(a, b.iloc[1:], "SQL")


def _arrays_folder(folder: Path, task: str, windows: dict[int, dict]) -> Path:
    (folder / "arrays").mkdir(parents=True, exist_ok=True)
    keep = {f"w{i}_{k}": v for i, w in windows.items() for k, v in w.items()}
    np.savez_compressed(folder / "arrays" / f"{task}.npz", **keep)
    return folder


def test_diagnose_reads_quantiles_bias_and_coverage(fr, tmp_path):
    y = np.array([[1.0, 2.0, 3.0], [10.0, 10.0, 10.0]])
    q = np.repeat((y - 1.0)[..., None], 9, axis=-1)  # every quantile one below the truth
    w = {"ids": np.asarray(["a", "b"]), "y": y, "point": y - 1.0, "q": q, "scale": np.ones(2)}
    folder = _arrays_folder(tmp_path / "r", "t", {0: w})
    stats = pd.DataFrame({"task": "t", "window": 0, "item": ["a", "b"], "ctx_max": [2.0, 20.0]})
    out = fr.analyze.diagnose_task(folder, "t", stats)
    # quantile loss 2 * level * 1 for a truth above every quantile
    assert out["SQL[0.1]"] == pytest.approx(0.2) and out["SQL[0.9]"] == pytest.approx(1.8)
    assert out["SQL"] == pytest.approx(1.0) and out["bias"] == pytest.approx(-1.0)
    assert out["below 0.9"] == 0.0 and out["width80"] == 0.0
    # series a: the median reaches 2 = its context maximum and the truth goes to 3
    assert out["median at ctx max"] == 0.5 and out["truth above ctx max"] == 0.5


def test_combine_averages_the_quantiles(fr, tmp_path):
    an = fr.analyze
    rng = np.random.default_rng(0)
    task, n_windows = "ecdc_ili", 10
    x_windows = {}
    for i in range(n_windows):
        q = np.sort(rng.normal(size=(2, 13, 9)), axis=-1)
        x_windows[i] = {"ids": np.asarray(["a", "b"]), "y": rng.normal(size=(2, 13)),
                        "point": q[..., 4], "q": q, "scale": np.ones(2)}  # fmt: skip
    # run z is run x moved up by 1, so their average is x moved up by 0.5
    z_windows = {i: dict(w, q=w["q"] + 1.0, point=w["point"] + 1.0) for i, w in x_windows.items()}
    for name, windows in (("x", x_windows), ("z", z_windows)):
        folder = _arrays_folder(tmp_path / name, task, windows)
        _windows_folder(folder, {task: [fr.fev_run.sql_mase(w)[0] for w in windows.values()]})
    out = an.combine(["x", "z"], "avg", data=tmp_path)
    mixed = an.windows(out)
    for i, w in x_windows.items():
        moved = dict(w, q=w["q"] + 0.5, point=w["point"] + 0.5)
        sql, mase = fr.fev_run.sql_mase(moved)
        assert mixed.loc[(task, i), "SQL"] == pytest.approx(sql)
        assert mixed.loc[(task, i), "MASE"] == pytest.approx(mase)
    elo = pd.read_csv(out / "fev" / "elo.csv")
    assert {"mean", "windows"} == set(elo["pool"]) and "TabSil" in set(elo.method)
    # runs with other series are not combined
    z_other = {i: dict(w, y=w["y"] + 1.0) for i, w in z_windows.items()}
    _arrays_folder(tmp_path / "z2", task, z_other)
    with pytest.raises(ValueError, match="other series"):
        an.combine(["x", "z2"], "bad", data=tmp_path)


def test_context_arm_and_splice(fr, tmp_path):
    from tabsil import TabSilForecaster

    fc = fr.arms.make_forecaster(helpers.tiny_model(), BORDERS, "ctx32768", n_estimators=2)
    assert type(fc) is TabSilForecaster and fc.max_context_length == 32768
    assert fr.arms.context_rows("ctx12") == 12 and fr.arms.context_rows("ctxx") is None
    an = fr.analyze
    base = {t: [1.0] * fr.fev_run.fevbench.TASKS[t]["num_windows"] for t in ("ecdc_ili", "epf_be")}
    _windows_folder(tmp_path / "base", base)
    _windows_folder(tmp_path / "over", {"epf_be": [0.5] * 20})
    for name, task in (("base", "ecdc_ili"), ("base", "epf_be"), ("over", "epf_be")):
        (tmp_path / name / "arrays").mkdir(exist_ok=True)
        np.savez(tmp_path / name / "arrays" / f"{task}.npz", marker=np.array([name == "over"]))
    out = an.splice("base", "over", "spliced", data=tmp_path)
    rows = an.windows(out)
    assert rows.loc["epf_be", "SQL"].eq(0.5).all() and rows.loc["ecdc_ili", "SQL"].eq(1.0).all()
    assert np.load(out / "arrays" / "epf_be.npz")["marker"][0]
    assert not np.load(out / "arrays" / "ecdc_ili.npz")["marker"][0]
    _windows_folder(tmp_path / "short", {"epf_be": [0.5] * 3})
    with pytest.raises(ValueError, match="every window"):
        an.splice("base", "short", "bad", data=tmp_path)


def test_width_split_and_whatif(fr, tmp_path):
    an = fr.analyze
    rng = np.random.default_rng(3)
    task = "ecdc_ili"
    windows, other = {}, {}
    for i in range(10):
        q = np.sort(rng.normal(size=(2, 13, 9)), axis=-1)
        y = rng.normal(size=(2, 13))
        windows[i] = {"ids": np.asarray(["a", "b"]), "y": y, "point": q[..., 4], "q": q,
                      "scale": np.ones(2)}  # fmt: skip
        m = q[..., 4:5]
        other[i] = dict(windows[i], q=m + 2 * (q - m))  # widened around the same median
    for name, kept in (("r", windows), ("s", other)):
        folder = _arrays_folder(tmp_path / name, task, kept)
        _windows_folder(folder, {task: [fr.fev_run.sql_mase(w)[0] for w in kept.values()]})
        stats = [{"task": task, "window": i, "item": item, "ctx_max": 0.0 if item == "a" else 9.0}
                 for i in range(10) for item in ("a", "b")]  # fmt: skip
        pd.DataFrame(stats).to_csv(folder / "series.csv", index=False)
    table = an.width(["r", "s"], [0.5], data=tmp_path)
    assert table.loc[(task, "r"), 1.0] == 1.0
    # run s is run r widened by 2, so s at c = 0.5 is r at c = 1
    s_half = table.loc[(task, "s"), 0.5] * np.mean(
        [fr.fev_run.sql_mase(w)[0] for w in other.values()]
    )
    r_one = np.mean([fr.fev_run.sql_mase(w)[0] for w in windows.values()])
    assert s_half == pytest.approx(r_one)
    out = an.split_above("r", "s", data=tmp_path)
    assert out.n.sum() == 20 and set(out.index.get_level_values("above")) <= {True, False}
    elo, place = an.whatif("r", [task], to=None, scale=1.0, data=tmp_path)
    assert np.isfinite(elo) and 1 <= place <= 10
