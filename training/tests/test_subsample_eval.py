"""The eval script's `--subsample-train-rows` (`tabsil_train.benchmarks.tabular.subsample`; the
subsampling itself: test_subsample.py)."""

from __future__ import annotations

import json
import types

import numpy as np
import pytest
import torch
from train_helpers import load_script, tiny_model

from tabsil.inference.ensemble import EnsembleClassifier, EnsembleRegressor
from tabsil_train.benchmarks.tabular.subsample import SubsampledEstimator


def _eval_script():
    return load_script("scripts/eval.py", "eval_subsample")


def _tiny_model():
    # one multitask model: classification and regression (999 quantiles)
    return tiny_model()


def test_eval_flag_off_is_the_old_estimator(monkeypatch, tmp_path):
    script = _eval_script()
    model = _tiny_model()
    monkeypatch.setattr(script, "load_model", lambda *a, **k: (model, None))
    paths = {"classification": "unused"}
    task = types.SimpleNamespace(categorical_indices=[])
    g = np.random.default_rng(1)
    X, y = g.normal(size=(120, 3)), g.choice(3, 120)

    off = script.parse_args(["--classifier-path", "unused", "--out-dir", str(tmp_path)])
    assert off.subsample_train_rows is None
    factories = {"classification": script.make_estimator_factory("classification", off)}
    plain = factories["classification"](task)
    assert type(plain) is EnsembleClassifier
    printed = json.loads(script.arena_fingerprint(off, paths, factories))
    assert "subsample_train_rows" not in printed  # default keeps the old fingerprint

    on = script.parse_args(
        ["--classifier-path", "unused", "--out-dir", str(tmp_path), "--subsample-train-rows", "50"]
    )
    wrapped = script.make_estimator_factory("classification", on)(task)
    assert isinstance(wrapped, SubsampledEstimator) and wrapped.stratify
    printed = json.loads(script.arena_fingerprint(on, paths, factories))
    assert printed["subsample_train_rows"] == 50
    # At most N training rows: bit-identical to no subsampling
    big = script.parse_args(
        ["--classifier-path", "unused", "--out-dir", str(tmp_path), "--subsample-train-rows", "500"]
    )
    same = script.make_estimator_factory("classification", big)(task).fit(X, y)
    plain.fit(X, y)
    assert np.array_equal(same.predict_proba(X[:30]), plain.predict_proba(X[:30]))
    with pytest.raises(SystemExit):
        script.parse_args(["--subsample-train-rows", "0"])


def test_eval_regression_subsample_is_not_stratified(monkeypatch, tmp_path):
    script = _eval_script()
    model = _tiny_model()
    borders = torch.linspace(-3, 3, 17)
    monkeypatch.setattr(script, "load_model", lambda *a, **k: (model, borders))
    args = script.parse_args(
        ["--regressor-path", "unused", "--out-dir", str(tmp_path), "--subsample-train-rows", "40"]
    )
    est = script.make_estimator_factory("regression", args)(
        types.SimpleNamespace(categorical_indices=[])
    )
    assert isinstance(est, SubsampledEstimator) and not est.stratify
    assert isinstance(est.estimator, EnsembleRegressor)
    X = np.random.default_rng(2).normal(size=(90, 3))
    est.fit(X, X[:, 0])
    assert est.train_rows_ == (90, 40) and est.predict(X[:5]).shape == (5,)


def test_eval_context_flags_reach_the_ensemble_and_the_fingerprint(monkeypatch, tmp_path):
    script = _eval_script()
    model = _tiny_model()
    monkeypatch.setattr(script, "load_model", lambda *a, **k: (model, None))
    paths = {"classification": "unused"}
    task = types.SimpleNamespace(categorical_indices=[])
    base = ["--classifier-path", "unused", "--out-dir", str(tmp_path)]
    args = script.parse_args(
        [*base, "--max-context-rows", "40", "--context-sampling", "per_member"]
    )
    factories = {"classification": script.make_estimator_factory("classification", args)}
    est = factories["classification"](task)
    assert type(est) is EnsembleClassifier
    assert (est.max_context_rows, est.context_sampling) == (40, "per_member")
    printed = json.loads(script.arena_fingerprint(args, paths, factories))
    assert (printed["max_context_rows"], printed["context_sampling"]) == (40, "per_member")
    assert script.context_cap(args) == 40
    both = script.parse_args([*base, "--max-context-rows", "40", "--subsample-train-rows", "30"])
    assert script.context_cap(both) == 30
    off = script.parse_args(base)
    assert script.context_cap(off) is None
    plain = script.make_estimator_factory("classification", off)(task)
    assert plain.max_context_rows is None and plain.context_sampling == "shared"
    with pytest.raises(SystemExit):
        script.parse_args([*base, "--context-sampling", "per_member"])  # needs a cap


def test_eval_context_rows_per_task(monkeypatch, tmp_path):
    script = _eval_script()
    model = _tiny_model()
    monkeypatch.setattr(script, "load_model", lambda *a, **k: (model, torch.linspace(-4, 4, 33)))
    base = ["--classifier-path", "unused", "--regressor-path", "unused", "--out-dir", str(tmp_path)]
    args = script.parse_args(
        [
            *base,
            "--max-context-rows",
            "regression=50,classification=200",
            "--context-sampling",
            "per_member",
        ]  # fmt: skip
    )
    assert args.max_context_rows == {"classification": 200, "regression": 50}
    task = types.SimpleNamespace(categorical_indices=[])
    clf = script.make_estimator_factory("classification", args)(task)
    reg = script.make_estimator_factory("regression", args)(task)
    assert (clf.max_context_rows, reg.max_context_rows) == (200, 50)
    assert clf.context_sampling == reg.context_sampling == "per_member"
    assert script.context_cap(args) == 200  # the larger cap: an upper bound for the queue
    assert script.inference_options(args)["max_context_rows"] == {
        "classification": 200,
        "regression": 50,
    }
    only = script.parse_args([*base, "--max-context-rows", "regression=50"])
    assert script.make_estimator_factory("classification", only)(task).max_context_rows is None
    assert script.context_cap(only) is None  # classification keeps every row
    for bad in ("0", "ranking=5", "regression=0"):
        with pytest.raises(SystemExit):
            script.parse_args([*base, "--max-context-rows", bad])
