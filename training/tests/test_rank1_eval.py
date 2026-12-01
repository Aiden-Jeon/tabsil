"""CPU invariants for opt-in inference and score provenance/coverage."""

import importlib
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import train_helpers


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return SimpleNamespace(
        **{
            n: importlib.import_module(f"rank1_eval.{n}")
            for n in ("inference", "audit", "acquire", "validate")
        }
    )


def mixed_table():
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(60, 5)), columns=list("abcde"))
    X.loc[::7, "a"] = np.nan
    X["constant"] = 3.0
    X["small"] = ["a", "b", "c"] * 20
    X["counts"] = [f"category-{i % 27}" for i in range(60)]
    return X, np.arange(60) % 4


def options(**kw):
    return {
        "n_estimators": 8,
        "random_state": 8,
        "member_kinds": ("standard", "power", "robust", "quantile"),
        "categories": "counts",
        "feature_subsampling": "balanced",
        **kw,
    }


def test_mirror_preserves_members_categories_identifiers_and_balances_columns(modules):
    from tabsil.inference.ensemble import EnsembleClassifier

    X, y = mixed_table()
    model = train_helpers.tiny_model()
    kw = options(train_context=False, max_features_per_member=6)
    base = EnsembleClassifier(model, **kw).fit(X, y)
    mirror = modules.inference.MirrorClassifier(model, **kw).fit(X, y)
    by_column = {}
    for i, (bp, mp, cols, signs) in enumerate(
        zip(
            base.preprocessors_,
            mirror.preprocessors_,
            mirror.feature_subsets_,
            mirror.feature_signs_,
            strict=True,
        )
    ):
        np.testing.assert_array_equal(bp.order, mp.order)
        np.testing.assert_array_equal(bp.member.class_permutation, mp.member.class_permutation)
        np.testing.assert_array_equal(base.feature_subsets_[i], cols)
        np.testing.assert_array_equal(base.y_trains_[i], mirror.y_trains_[i])
        np.testing.assert_allclose(mirror.X_trains_[i], base.X_trains_[i] * signs, equal_nan=True)
        original = np.arange(X.shape[1]) if cols is None else cols
        kept = [j for j in range(len(original)) if j not in mp.one_hot_sizes]
        numeric_outputs = []
        for position, local in enumerate(kept):
            if local not in mp.cat_ix:
                output = np.flatnonzero(mp.order == position)[0]
                numeric_outputs.append(output)
                by_column.setdefault(original[local], []).append(signs[output])
        extra = [j for j in range(len(signs)) if j not in numeric_outputs]
        assert (signs[extra] == 1).all()  # includes counts and identifier
    assert by_column
    for signs in by_column.values():
        assert abs(sum(signs)) <= 1
    # No fitted state or signs are recomputed from queries (including unknown categories).
    query = X.iloc[:3].copy()
    query["counts"] = "unseen"
    q0, q1 = base._test_inputs(query), mirror._test_inputs(query)
    for i, signs in enumerate(mirror.feature_signs_):
        np.testing.assert_allclose(q1(i), q0(i) * signs, equal_nan=True)


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_mirror_cached_joint_and_query_batching_agree(modules, task):
    X, y = mixed_table()
    model = train_helpers.tiny_model()
    if task == "classification":
        cls, extra = modules.inference.MirrorClassifier, ()

        def predict(e, x):
            return e.predict_proba(x)
    else:
        cls, extra = modules.inference.MirrorRegressor, (torch.linspace(-4, 4, 33),)
        y = np.random.default_rng(7).lognormal(size=len(X))

        def predict(e, x):
            return e.predict(x)

    cached = cls(model, *extra, **options()).fit(X.iloc[:48], y[:48])
    joint = cls(model, *extra, **options(train_context=False)).fit(X.iloc[:48], y[:48])
    query = X.iloc[48:52]
    a = predict(cached, query)
    b = predict(joint, query)
    assert np.isfinite(a).all()
    np.testing.assert_allclose(a, b, atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(a[[2, 0]], predict(cached, query.iloc[[2, 0]]), atol=2e-5)
    assert all(p.grad is None for p in model.parameters())


def test_all_categorical_mirror_is_control_and_non_eight_is_rejected(modules):
    from tabsil.inference.ensemble import EnsembleClassifier

    X = pd.DataFrame({"a": ["x", "y"] * 15, "b": ["p", "q", "r"] * 10})
    y = np.arange(30) % 2
    model = train_helpers.tiny_model()
    base = EnsembleClassifier(model, **options()).fit(X, y)
    mirror = modules.inference.MirrorClassifier(model, **options()).fit(X, y)
    np.testing.assert_array_equal(base.predict_proba(X[:3]), mirror.predict_proba(X[:3]))
    with pytest.raises(ValueError, match="eight"):
        modules.inference.MirrorClassifier(model, **options(n_estimators=4)).fit(X, y)


def test_trim_is_per_query_in_original_units_without_more_forwards(modules, monkeypatch):
    means = torch.tensor(
        [
            [-100.0, 100.0],
            [0.0, 7.0],
            [1.0, 6.0],
            [2.0, 5.0],
            [3.0, 4.0],
            [4.0, 3.0],
            [5.0, 2.0],
            [1000.0, -100.0],
        ]
    )
    expected = torch.tensor([2.5, 4.5])
    torch.testing.assert_close(modules.inference.trimmed_mean(means), expected)
    estimator = modules.inference.TrimmedRegressor(
        train_helpers.tiny_model(), torch.linspace(-3, 3, 9), **options()
    )
    estimator.y_std_, estimator.y_mean_ = 2.0, 100.0
    calls = []

    def probs(X):
        calls.append(X)
        yield from enumerate(means)

    monkeypatch.setattr(estimator, "_member_probs", probs)
    monkeypatch.setattr(estimator, "_member_mean", lambda i, p: p)
    np.testing.assert_allclose(estimator.predict("queries"), expected.numpy() * 2 + 100)
    assert calls == ["queries"]
    with pytest.raises(NotImplementedError, match="point"):
        estimator.predict_full(None)
    with pytest.raises(ValueError, match="finite"):
        modules.inference.trimmed_mean(torch.full((8, 2), torch.nan))


def tiny_scores():
    datasets = pd.DataFrame(
        [
            {"dataset": "a", "problem_type": "binary", "metric": "roc_auc", "splits": 2},
            {"dataset": "b", "problem_type": "regression", "metric": "rmse", "splits": 1},
        ]
    )
    scores = pd.DataFrame(
        [
            {
                "dataset": d.dataset,
                "fold": f,
                "problem_type": d.problem_type,
                "metric": d.metric,
                "metric_error": 0.1,
                "imputed": "False",
            }
            for d in datasets.itertuples()
            for f in range(d.splits)
        ]
    )
    return datasets, scores


@pytest.mark.parametrize("damage", ["missing", "duplicate", "nan", "negative", "metric", "imputed"])
def test_bad_scores_cannot_silently_enter_a_pair(modules, damage):
    datasets, scores = tiny_scores()
    assert not modules.audit.validate_scores(scores, datasets).imputed.any()
    if damage == "missing":
        scores = scores.iloc[1:]
    elif damage == "duplicate":
        scores = pd.concat([scores, scores.iloc[:1]])
    elif damage in ("nan", "negative"):
        scores.loc[0, "metric_error"] = np.nan if damage == "nan" else -1
    elif damage == "metric":
        scores.loc[0, "metric"] = "accuracy"
    else:
        scores.loc[0, "imputed"] = ""
    with pytest.raises(ValueError):
        modules.audit.validate_scores(scores, datasets)


def test_imputed_scores_are_reported_and_dataset_means_precede_ratios(modules):
    datasets, scores = tiny_scores()
    reference = modules.audit.validate_scores(scores, datasets)
    candidate = reference.copy()
    candidate["metric_error"] = [0.05, 0.15, 0.2]
    candidate.loc[0, "imputed"] = True
    report, _ = modules.audit.paired_summary(candidate, reference)
    assert report["all"]["G_candidate_over_reference"] == pytest.approx(np.sqrt(2))
    assert report["all"]["candidate_imputed"] == 1
    assert report["all"]["observed_only_splits"] == 2
    assert report["all"]["observed_only_wins"] == 0


def test_rank_bounds_include_candidate_points_given_to_incumbents(modules):
    errors = np.array([[1.0, 4.0], [2.0, 2.0], [4.0, 1.0]])
    candidate = np.array([1.5, 1.5])
    low, high = modules.audit.win_bounds(
        np.vstack([errors, candidate]), np.vstack([errors, candidate])
    )
    brute = []
    for i in range(4):
        brute.append(
            sum(
                float(a < b) + 0.5 * float(a == b)
                for j in range(4)
                if i != j
                for a, b in zip(
                    np.vstack([errors, candidate])[i],
                    np.vstack([errors, candidate])[j],
                    strict=True,
                )
            )
        )
    np.testing.assert_array_equal(low, brute)
    np.testing.assert_array_equal(high, brute)
    # Uncertain intervals must enclose every corner realization's rank.
    lower, upper = errors - 0.6, errors + 0.6
    interval = modules.audit.insertion_rank(lower, upper, candidate)
    for bits in itertools.product([False, True], repeat=errors.size):
        corner = np.where(np.array(bits).reshape(errors.shape), upper, lower)
        rank = modules.audit.insertion_rank(corner, corner, candidate)
        assert interval["rank_min"] <= rank["rank_min"]
        assert interval["rank_max_including_ties"] >= rank["rank_max_including_ties"]


def test_validation_partition_is_disjoint_reproducible_and_stratified(modules):
    y = np.arange(100) % 4
    a, b = modules.validate.validation_indices(y, "multiclass", 2)
    aa, bb = modules.validate.validation_indices(y, "multiclass", 2)
    np.testing.assert_array_equal(a, aa)
    np.testing.assert_array_equal(b, bb)
    assert not set(a) & set(b) and len(a) + len(b) == len(y)
    assert set(y[a]) == set(y[b]) == set(y)
    with pytest.raises(ValueError):
        modules.validate.validation_indices(np.array([0] * 29 + [1]), "binary", 2)


def test_validation_labels_never_reach_member_fit(modules, monkeypatch):
    seen = []

    class Classifier:
        def __init__(self, *args, **kw):
            pass

        def fit(self, X, y):
            self.train = set(X.row_id)
            np.testing.assert_array_equal(y, X.row_id.to_numpy() % 2)
            self.classes_ = np.unique(y)
            return self

        def predict_proba(self, X):
            assert not self.train & set(X.row_id)
            seen.append((self.train, set(X.row_id)))
            return np.full((len(X), 2), 0.5)

    monkeypatch.setattr(modules.validate, "estimator_classes", lambda arm: (Classifier, None))
    X = pd.DataFrame({"row_id": np.arange(100)})
    scores, receipt = modules.validate.validate_table(
        SimpleNamespace(), None, X, np.arange(100) % 2, "binary"
    )
    assert len(scores) == 3 and len(seen) == 2  # trim8 reuses control classification
    assert seen[0] == seen[1]
    assert scores.fit_count.sum() == 2 and scores.iloc[2].reused_from == "control"
    assert receipt["train_rows"] == 80 and receipt["validation_rows"] == 20


def test_dev_validation_reads_only_allowed_outer_train_rows(modules, monkeypatch):
    from tabsil_train.benchmarks.tabular import amlb

    task = SimpleNamespace(
        X=pd.DataFrame({"row_id": np.arange(100)}),
        y=pd.Series(np.arange(100) % 2),
        task_type="classification",
        name="pc4",
        folds=lambda count: iter([(0, np.arange(80), np.arange(80, 100))]),
    )
    monkeypatch.setattr(amlb, "load_openml_task", lambda task_id: task)
    X, y, kind, receipt = modules.validate.dev_training_table(359958)
    assert kind == "binary" and X.row_id.max() == 79 and len(y) == 80
    assert receipt["outer_fold"] == 0
    with pytest.raises(ValueError, match="fixed"):
        modules.validate.dev_training_table(359955)  # excluded: TabArena blood transfusion


def test_factory_defaults_and_cache_namespace_are_preserved(modules, tmp_path, monkeypatch):
    from tabsil.inference.ensemble import EnsembleClassifier

    script = train_helpers.load_script("scripts/eval.py", "rank1_eval_factory_test")
    monkeypatch.setattr(script, "load_model", lambda *args: (train_helpers.tiny_model(), None))
    task = SimpleNamespace(categorical_indices=[])
    factories = {}
    for arm in modules.inference.ARMS:
        args = script.parse_args(
            ["--classifier-path", "unused", "--out-dir", str(tmp_path), "--rank1-inference", arm]
        )
        factories[arm] = script.make_estimator_factory("classification", args)
        assert factories[arm].n_estimators == 8
        estimator = factories[arm](task)
        assert isinstance(estimator, EnsembleClassifier)
        fingerprint = script.arena_fingerprint(
            args, {"classification": "same"}, {"classification": factories[arm]}
        )
        assert ("rank1_experiment" in json.loads(fingerprint)["inference"]["classification"]) == (
            arm != "control"
        )
        assert script.shard_worker_command(
            args.__dict__.get("argv", []) + ["--rank1-inference", arm], tmp_path
        )[-3:] == ["--out-dir", str(tmp_path), "--shard-worker"]
    assert "rank1_experiment" not in factories["control"].inference


def test_frozen_evidence_recomputes_without_network_or_gpu(modules, tmp_path):
    evidence = Path(__file__).resolve().parents[1] / "scripts/rank1_eval/evidence"
    summary = modules.audit.audit(evidence, tmp_path)
    all_splits = summary["suites"]["all"]["v12_vs_causilo15_exact"]["all"]
    assert (all_splits["splits"], all_splits["split_wins"], all_splits["split_losses"]) == (
        816,
        152,
        664,
    )
    assert all_splits["candidate_imputed"] == all_splits["reference_imputed"] == 0
    assert summary["all_splits_public_insertion_rank"] is None
    assert summary["suites"]["lite"]["insertion_rank_with_display_bounds"]["rank_min"] == 6
