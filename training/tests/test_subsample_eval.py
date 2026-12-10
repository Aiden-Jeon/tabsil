"""The eval script's `--subsample-train-rows` (`tabsil_train.benchmarks.tabular.subsample`; the
subsampling itself: test_subsample.py) and the context of large tables (`--max-context-rows`,
`--context-sampling`; without them the package's default, `tabsil.recipe.default_context`)."""

from __future__ import annotations

import json
import types

import numpy as np
import pytest
import torch
from train_helpers import load_script, tiny_model

from tabsil import TabSilClassifier, TabSilRegressor, recipe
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
    args = script.parse_args([*base, "--max-context-rows", "40", "--context-sampling", "shared"])
    factories = {"classification": script.make_estimator_factory("classification", args)}
    est = factories["classification"](task)
    assert type(est) is EnsembleClassifier
    assert (est.max_context_rows, est.context_sampling) == (40, "shared")
    applied = json.loads(script.arena_fingerprint(args, paths, factories))["inference"]
    applied = applied["classification"]
    assert (applied["max_context_rows"], applied["context_sampling"]) == (40, "shared")
    assert script.context_cap(args) == 40
    # a size alone: the package's sampling, as `TabSilClassifier(max_context_rows=40)`
    alone = script.parse_args([*base, "--max-context-rows", "40"])
    est = script.make_estimator_factory("classification", alone)(task)
    assert (est.max_context_rows, est.context_sampling) == (40, "per_member")
    both = script.parse_args([*base, "--max-context-rows", "40", "--subsample-train-rows", "30"])
    assert script.context_cap(both) == 30
    # 0: no cap, the ensemble's own default, and nothing in the applied settings
    off = script.parse_args([*base, "--max-context-rows", "0"])
    assert script.context_cap(off) is None
    factory = script.make_estimator_factory("classification", off)
    plain = factory(task)
    assert plain.max_context_rows is None and plain.context_sampling == "shared"
    assert not {"max_context_rows", "context_sampling"} & set(factory.inference)
    with pytest.raises(SystemExit):  # nothing to sample without a cap
        script.parse_args([*base, "--max-context-rows", "0", "--context-sampling", "per_member"])


def test_eval_without_flags_gives_the_ensembles_the_package_default_context(monkeypatch, tmp_path):
    # a run without flags evaluates what `TabSilClassifier` / `TabSilRegressor` do on large tables
    # (`tabsil.recipe.default_context`), and is the run that these sizes given by flag are
    script = _eval_script()
    model = _tiny_model()
    monkeypatch.setattr(script, "load_model", lambda *a, **k: (model, torch.linspace(-4, 4, 33)))
    monkeypatch.setattr(script, "weights_digest", lambda model, borders=None: "0" * 40)
    paths = {"classification": "unused", "regression": "unused"}
    base = ["--classifier-path", "unused", "--regressor-path", "unused", "--out-dir", str(tmp_path)]
    # the regression default given by flag; classification's default (50,000 rows per member
    # above 200,000) is the package's threshold too, which a flag's cap does not carry
    flags = ["--max-context-rows", "regression=50000"]
    task = types.SimpleNamespace(categorical_indices=[])
    fingerprints = []
    for argv in (base, [*base, *flags, "--context-sampling", "per_member"]):
        args = script.parse_args(argv)
        factories = {t: script.make_estimator_factory(t, args) for t in paths}
        for name, factory in factories.items():
            est = factory(task)
            context = {
                "max_context_rows": est.max_context_rows,
                "context_sampling": est.context_sampling,
            }
            if est.context_threshold is not None:
                context["context_threshold"] = est.context_threshold
            assert context == recipe.default_context(name)
            assert {k: factory.inference[k] for k in context} == context
        assert script.context_cap(args) == 200_000
        fingerprints.append(script.arena_fingerprint(args, paths, factories))
    assert fingerprints[0] == fingerprints[1]


@pytest.mark.parametrize("name", ["classification", "regression"])
def test_eval_without_flags_predicts_as_the_package_estimator(name, monkeypatch, tmp_path):
    # above the size (set to 25 rows here) the script's estimator predicts exactly as
    # `TabSilClassifier` / `TabSilRegressor`, and `--max-context-rows 0` as these without the cap
    script = _eval_script()
    model = _tiny_model()
    borders = torch.linspace(-4, 4, 33)
    monkeypatch.setattr(script, "load_model", lambda *a, **k: (model, borders))
    monkeypatch.setitem(
        recipe.CONTEXT, "max_context_rows", {"classification": 25, "regression": 25}
    )
    # with the classification threshold lowered too: the cap applies above 25 rows
    monkeypatch.setitem(
        recipe.CONTEXT, "context_threshold", {"classification": None, "regression": None}
    )
    g = np.random.default_rng(3)
    X = g.normal(size=(60, 3))
    if name == "classification":
        y, flag, predict = g.choice(3, 60), "--classifier-path", "predict_proba"
    else:
        y, flag, predict = X[:, 0] + 0.1 * g.normal(size=60), "--regressor-path", "predict"
    base = [flag, "unused", "--out-dir", str(tmp_path), "--device", "cpu"]
    task = types.SimpleNamespace(categorical_indices=[])
    predictions = {}
    for case, extra, kw in (
        ("default", [], {}),
        ("off", ["--max-context-rows", "0"], {"max_context_rows": None}),
    ):
        est = script.make_estimator_factory(name, script.parse_args([*base, *extra]))(task)
        ours = getattr(est.fit(X, y), predict)(X[:20])
        if name == "classification":
            package = TabSilClassifier(model, device="cpu", random_state=0, **kw)
        else:
            package = TabSilRegressor(model, borders, device="cpu", random_state=0, **kw)
        assert np.array_equal(ours, getattr(package.fit(X, y), predict)(X[:20]))
        predictions[case] = ours
    assert not np.array_equal(predictions["default"], predictions["off"])


def test_eval_context_rows_per_task(monkeypatch, tmp_path):
    script = _eval_script()
    model = _tiny_model()
    monkeypatch.setattr(script, "load_model", lambda *a, **k: (model, torch.linspace(-4, 4, 33)))
    base = ["--classifier-path", "unused", "--regressor-path", "unused", "--out-dir", str(tmp_path)]
    args = script.parse_args([*base, "--max-context-rows", "regression=50,classification=200"])
    assert args.max_context_rows == {"classification": 200, "regression": 50}
    task = types.SimpleNamespace(categorical_indices=[])
    clf = script.make_estimator_factory("classification", args)(task)
    reg = script.make_estimator_factory("regression", args)(task)
    assert (clf.max_context_rows, reg.max_context_rows) == (200, 50)
    assert clf.context_sampling == reg.context_sampling == "per_member"
    assert script.context_cap(args) == 200  # the larger cap: an upper bound for the queue
    # a task left out keeps the package's default; 0 takes a task's cap away
    only = script.parse_args([*base, "--max-context-rows", "regression=50"])
    assert only.max_context_rows == {"regression": 50}
    clf = script.make_estimator_factory("classification", only)(task)
    assert clf.max_context_rows == recipe.CONTEXT["max_context_rows"]["classification"]
    # below its threshold a classification table keeps every row: the threshold bounds a member
    assert script.context_cap(only) == recipe.CONTEXT["context_threshold"]["classification"]
    no_clf = script.parse_args([*base, "--max-context-rows", "regression=50,classification=0"])
    assert no_clf.max_context_rows == {"classification": None, "regression": 50}
    assert script.make_estimator_factory("classification", no_clf)(task).max_context_rows is None
    assert script.make_estimator_factory("regression", no_clf)(task).max_context_rows == 50
    assert script.context_cap(no_clf) is None  # classification keeps every row
    for bad in ("-1", "ranking=5", "regression=-5", "regression=many", "regression=5,regression=0"):
        with pytest.raises(SystemExit):
            script.parse_args([*base, "--max-context-rows", bad])
    # the sampling needs a cap on a task that is evaluated: classification's default cap does
    # not count when only the regressor is given
    only_regressor = ["--regressor-path", "unused", "--out-dir", str(tmp_path)]
    capless = ["--max-context-rows", "regression=0", "--context-sampling", "shared"]
    with pytest.raises(SystemExit):
        script.parse_args([*only_regressor, *capless])
    assert script.parse_args([*base, *capless]).context_sampling == "shared"
