"""Small mock/synthetic regressions; no data/model download, benchmark or GPU."""

import hashlib
import importlib
import json
import os
import shlex
from pathlib import Path
from string import Template
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return SimpleNamespace(
        **{n: importlib.import_module(f"rank1_eval.{n}") for n in ("run", "protocol", "validate")}
    )


def fake_task(task_id, *, poisoned=False, regression=False):
    y = np.arange(100, dtype=float) / 100 if regression else np.arange(100) % 2
    if poisoned:
        y[80:] = 9999
    return SimpleNamespace(
        X=pd.DataFrame({"row_id": np.arange(100)}),
        y=pd.Series(y),
        name=f"d{task_id}",
        task_type="regression" if regression else "classification",
        folds=lambda n: iter([(0, np.arange(80), np.arange(80, 100))]),
    )


def fake_estimators(monkeypatch, modules, trace, *, train_only):
    class Estimator:
        def __init__(self, arm):
            self.arm = arm

        def fit(self, X, y):
            assert (X.row_id < 80).all() and (np.asarray(y) != 9999).all()
            self.classes_ = np.unique(y)
            trace.append(("fit", self.arm, X.row_id.tolist()))
            return self

        def predict(self, X):
            if train_only:
                assert (X.row_id < 80).all()
            trace.append(("predict", self.arm, X.row_id.tolist()))
            return np.full(len(X), 0.5)

        def predict_proba(self, X):
            self.predict(X)
            return np.full((len(X), 2), 0.5)

    def classes(arm):
        def factory(*a, **k):
            return Estimator(arm)

        return factory, factory

    monkeypatch.setattr(modules.validate, "estimator_classes", classes)


def test_real_yaml_timing_dispatch_never_fits_predicts_or_scores_outer_rows(
    modules, monkeypatch, tmp_path
):
    from tabsil_train.benchmarks.tabular import amlb

    package = yaml.safe_load(
        (Path(__file__).parents[1] / "scripts/rank1_eval/gpu.yaml").read_text()
    )
    for key, value in package["env_variables"].items():
        monkeypatch.setenv(key, str(value))
    monkeypatch.setenv("TABSIL_MODE", "timing")
    monkeypatch.setenv("TABSIL_DEVICE", "cpu")
    monkeypatch.setenv("TABSIL_OUTPUT", str(tmp_path / "timing"))
    calls = []
    fake_estimators(monkeypatch, modules, calls, train_only=True)
    monkeypatch.setattr(
        amlb, "load_openml_task", lambda i: fake_task(i, poisoned=True, regression=i == 167210)
    )
    monkeypatch.setattr(modules.run, "load_checkpoint", lambda *a: (SimpleNamespace(), None))
    monkeypatch.setattr(modules.run, "identity", lambda *a: {"test": "no model loaded"})
    original = modules.validate.score_error
    scored = []

    def score(kind, y, prediction, classes):
        assert (np.asarray(y) != 9999).all()
        scored.append((kind, len(y)))
        return original(kind, y, prediction, classes)

    monkeypatch.setattr(modules.validate, "score_error", score)
    # Execute the actual module/arguments selected by YAML, through the real main
    # and run_inner/validate/evaluate_split path; only data/model IO is mocked.
    command = Template(package["command"].split("&&", 1)[1]).substitute(os.environ)
    tokens = shlex.split(command)
    assert tokens[:3] == ["python", "-m", "rank1_eval.run"]
    importlib.import_module(tokens[2]).main(tokens[3:])
    receipt = json.loads((tmp_path / "timing/receipt.json").read_text())
    assert receipt["phase"] == "timing_train_only"
    assert receipt["fit_count"] == 5  # binary control/mirror + regression all three
    assert sorted(receipt["tasks"]) == [167210, 359958]
    assert scored == [("binary", 16)] * 2 + [("regression", 16)] * 3
    assert sum(c[0] == "fit" for c in calls) == 5
    assert all(max(rows) < 80 for _, _, rows in calls)
    assert package["max_retries"] == 0


@pytest.fixture
def synthetic_inner(modules, monkeypatch, tmp_path):
    ids = list(range(1, 7))  # six tiny synthetic score rows, not benchmark results
    monkeypatch.setattr(modules.protocol, "development_tasks", lambda: ids)
    identity = {
        "model": "local-test",
        "member_seed": 0,
        "split_seed": 20261201,
        "weights_digest": "fake",
        "model_config": {},
        "model_type": "mock-no-neural-model",
        "inference": {"n_estimators": 8},
        "source_sha256": {},
    }

    def write(*, mirror=0.9, trim=0.96, phase="inner", folder="inner"):
        output = tmp_path / folder
        output.mkdir()
        rows, data = [], {}
        for i in ids:
            task = fake_task(i, regression=i > 2)
            kind = "binary" if i <= 2 else "regression"
            data[str(i)] = {
                "dataset": task.name,
                "problem_type": kind,
                "outer_train_indices_sha256": hashlib.sha256(
                    np.arange(80, dtype="<i8").tobytes()
                ).hexdigest(),
                "outer_query_indices_sha256": hashlib.sha256(
                    np.arange(80, 100, dtype="<i8").tobytes()
                ).hexdigest(),
                "training_data_sha256": modules.validate.training_hash(
                    task.X.iloc[:80], task.y.iloc[:80]
                ),
                "train_indices_sha256": "synthetic-inner-train-hash",
                "validation_indices_sha256": "synthetic-inner-query-hash",
            }
            for arm in ("control", "mirror8", "trim8"):
                error = (
                    1
                    if arm == "control" or (arm == "trim8" and i <= 2)
                    else mirror
                    if arm == "mirror8"
                    else trim
                )
                rows.append(
                    {
                        "task_id": i,
                        "dataset": task.name,
                        "arm": arm,
                        "fold": 0,
                        "problem_type": kind,
                        "metric": "roc_auc" if i <= 2 else "rmse",
                        "metric_error": error,
                        "imputed": False,
                        "seconds": 0.0,
                        "fit_count": int(not (arm == "trim8" and i <= 2)),
                    }
                )
        modules.run.write_results(output, phase, [pd.DataFrame(rows)], data, identity)
        return output

    return SimpleNamespace(write=write, identity=identity, ids=ids)


def test_freeze_uses_inner_only_and_has_a_deterministic_tie_rule(
    modules, synthetic_inner, tmp_path
):
    inner = synthetic_inner.write(mirror=0.95, trim=0.95**1.5)
    lock = modules.protocol.freeze(inner, tmp_path / "lock.json")
    assert all(r["passed"] for r in lock["inner_reports"].values())
    assert lock["arm"] == "mirror8"  # tied overall G to twelve decimals
    assert lock["identity"] == synthetic_inner.identity
    assert lock["policy"] == modules.protocol.POLICY
    with pytest.raises(FileExistsError):
        modules.protocol.freeze(inner, tmp_path / "lock.json")
    timing = synthetic_inner.write(phase="timing_train_only", folder="timing")
    with pytest.raises(ValueError, match="phase"):
        modules.protocol.freeze(timing, tmp_path / "forbidden.json")


def write_confirmation(modules, synthetic_inner, lock, folder, *, error):
    rows = []
    for i in synthetic_inner.ids:
        for arm in ("control", lock["arm"]):
            rows.append(
                {
                    "task_id": i,
                    "dataset": f"d{i}",
                    "arm": arm,
                    "fold": 0,
                    "problem_type": "binary" if i <= 2 else "regression",
                    "metric": "roc_auc" if i <= 2 else "rmse",
                    "metric_error": 1.0 if arm == "control" else error,
                    "imputed": False,
                    "fit_count": 1,
                    "seconds": 0.0,
                }
            )
    folder.mkdir()
    modules.run.write_results(
        folder,
        "confirmation",
        [pd.DataFrame(rows)],
        lock["datasets"],
        lock["identity"],
        lock_sha256=lock["sha256"],
    )


def test_outer_failure_cannot_replace_the_locked_candidate(modules, synthetic_inner, tmp_path):
    lock_path = tmp_path / "lock.json"
    lock = modules.protocol.freeze(synthetic_inner.write(), lock_path)
    assert lock["arm"] == "mirror8"
    folder = tmp_path / "outer"
    write_confirmation(modules, synthetic_inner, lock, folder, error=1.1)
    result = modules.protocol.confirm(lock_path, folder, tmp_path / "rejected.json")
    assert result["arm"] == "mirror8" and not result["passed"]
    assert result["action"] == "keep_control_no_alternative"
    with pytest.raises(ValueError, match="passed confirmation"):
        modules.protocol.final_arm(lock_path, tmp_path / "rejected.json")
    # Even an arbitrarily favorable other candidate is rejected, never selected.
    scores = pd.read_csv(folder / "scores.csv")
    extra = scores[scores.arm == "mirror8"].assign(arm="trim8", metric_error=0.01)
    pd.concat([scores, extra]).to_csv(folder / "scores.csv", index=False)
    receipt = json.loads((folder / "receipt.json").read_text())
    receipt["scores_sha256"] = modules.protocol.digest(folder / "scores.csv")
    (folder / "receipt.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="task/arm"):
        modules.protocol.confirm(lock_path, folder, tmp_path / "cannot-switch.json")
    assert modules.protocol.load_lock(lock_path)["arm"] == "mirror8"


def test_confirmation_is_locked_pair_only_and_detects_changes_before_reading_outer(
    modules, synthetic_inner, monkeypatch, tmp_path
):
    from tabsil_train.benchmarks.tabular import amlb

    path = tmp_path / "lock.json"
    lock = modules.protocol.freeze(synthetic_inner.write(), path)
    monkeypatch.setattr(modules.run, "identity", lambda *a: synthetic_inner.identity)
    loads, trace = [], []

    def load(i):
        loads.append(i)
        return fake_task(i, regression=i > 2)

    monkeypatch.setattr(amlb, "load_openml_task", load)
    fake_estimators(monkeypatch, modules, trace, train_only=False)
    result = modules.run.run_confirmation(
        SimpleNamespace(), None, "local-test", path, tmp_path / "confirmation", device="cpu"
    )
    assert result["arm"] == lock["arm"] == "mirror8"
    assert {arm for _, arm, _ in trace} == {"control", "mirror8"}
    assert len(loads) == 6
    with pytest.raises(FileExistsError):
        modules.run.run_confirmation(
            SimpleNamespace(), None, "local-test", path, tmp_path / "confirmation", device="cpu"
        )
    monkeypatch.setattr(
        modules.run,
        "identity",
        lambda *a: {**synthetic_inner.identity, "weights_digest": "changed"},
    )
    with pytest.raises(ValueError, match="after lock"):
        modules.run.run_confirmation(
            SimpleNamespace(), None, "local-test", path, tmp_path / "not-started", device="cpu"
        )
    assert len(loads) == 6 and not (tmp_path / "not-started").exists()


def test_passed_confirmation_and_tamper_guards(modules, synthetic_inner, tmp_path):
    path = tmp_path / "lock.json"
    lock = modules.protocol.freeze(synthetic_inner.write(), path)
    outer = tmp_path / "outer"
    write_confirmation(modules, synthetic_inner, lock, outer, error=0.9)
    result = modules.protocol.confirm(path, outer, tmp_path / "confirmed.json")
    assert (
        result["passed"]
        and modules.protocol.final_arm(path, tmp_path / "confirmed.json") == "mirror8"
    )
    content = json.loads(path.read_text())
    content["arm"] = "trim8"
    path.write_text(json.dumps(content))
    with pytest.raises(ValueError, match="hash"):
        modules.protocol.load_lock(path)


def test_no_inner_winner_keeps_control(modules, synthetic_inner, tmp_path):
    path = tmp_path / "lock.json"
    lock = modules.protocol.freeze(synthetic_inner.write(mirror=1.1, trim=1.1), path)
    assert lock["arm"] == "control"
    with pytest.raises(ValueError, match="keep control"):
        modules.protocol.confirm(path, tmp_path / "outer-never-opened", tmp_path / "result.json")


def test_trim_confirmation_reuses_classification_and_never_runs_mirror(
    modules, synthetic_inner, monkeypatch, tmp_path
):
    from tabsil_train.benchmarks.tabular import amlb

    path = tmp_path / "lock.json"
    lock = modules.protocol.freeze(synthetic_inner.write(mirror=1.1), path)
    assert lock["arm"] == "trim8"
    monkeypatch.setattr(modules.run, "identity", lambda *a: synthetic_inner.identity)
    monkeypatch.setattr(amlb, "load_openml_task", lambda i: fake_task(i, regression=i > 2))
    trace = []
    fake_estimators(monkeypatch, modules, trace, train_only=False)
    modules.run.run_confirmation(
        SimpleNamespace(), None, "local-test", path, tmp_path / "confirmation", device="cpu"
    )
    receipt = json.loads((tmp_path / "confirmation/receipt.json").read_text())
    assert receipt["fit_count"] == 2 + 2 * 4  # C + 2Q, not both candidates
    assert "mirror8" not in {arm for _, arm, _ in trace}


def test_missing_grid_and_changed_policy_cannot_be_frozen_or_confirmed(
    modules, synthetic_inner, tmp_path
):
    inner = synthetic_inner.write()
    path = tmp_path / "lock.json"
    lock = modules.protocol.freeze(inner, path)
    changed = {**lock, "policy": {**lock["policy"], "ci_upper_strictly_below": 0.99}}
    changed.pop("sha256")
    modules.protocol.write_new(tmp_path / "changed.json", changed)
    with pytest.raises(ValueError, match="contract"):
        modules.protocol.load_lock(tmp_path / "changed.json")
    scores = pd.read_csv(inner / "scores.csv").iloc[1:]
    scores.to_csv(inner / "scores.csv", index=False)
    receipt = json.loads((inner / "receipt.json").read_text())
    receipt["scores_sha256"] = modules.protocol.digest(inner / "scores.csv")
    (inner / "receipt.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="task/arm"):
        modules.protocol.freeze(inner, tmp_path / "incomplete.json")


def test_changed_outer_partition_is_rejected_before_prediction(
    modules, synthetic_inner, monkeypatch, tmp_path
):
    from tabsil_train.benchmarks.tabular import amlb

    path = tmp_path / "lock.json"
    modules.protocol.freeze(synthetic_inner.write(), path)
    monkeypatch.setattr(modules.run, "identity", lambda *a: synthetic_inner.identity)
    trace = []
    fake_estimators(monkeypatch, modules, trace, train_only=False)

    def changed(i):
        task = fake_task(i, regression=i > 2)
        task.folds = lambda n: iter([(0, np.arange(80), np.arange(80, 99))])
        return task

    monkeypatch.setattr(amlb, "load_openml_task", changed)
    with pytest.raises(ValueError, match="outer split"):
        modules.run.run_confirmation(
            SimpleNamespace(), None, "local-test", path, tmp_path / "never-scored", device="cpu"
        )
    assert trace == []
