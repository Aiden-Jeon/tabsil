"""Reads 3 and 4 of `training/docs/tabsil-1-5-directions.md` section 5.2, before any model runs:
what TabSil's arena system is handed on BeyondArena's grouped datasets (A1c), and how often their
rows repeat a feature vector (A10).

TabSil enters TabArena as an external system (`tabarena`'s `ExternalSystemModel`, which sets
`preprocess_data = False`), so it is handed the raw table, not the output of the model-agnostic
preprocessing that drops the group column for other methods. Whether the group column is in that
table, with which dtype, and whether TabSil's `prepare_frame` passes it as a categorical column,
decides what A1c's arm has to be. This script answers it by running the harness itself
(`tabsil_train.benchmarks.tabular.arena.run`, the first split of each dataset, `beyondarena-lite`)
with a probe in place of the model: it records what `fit` and `predict` receive and predicts a
constant (the training mean, or the training class shares), so the scores mean nothing.

Recorded per dataset (from the tabarena package's task metadata: the group column and whether its
labels are per sample or per group):

- `group_in_X`, `group_dtype`, `group_categorical`: whether the group column is among the columns
  the estimator is handed, its dtype after `prepare_frame`, and whether it is among the categorical
  indices the estimator gets;
- `train_groups`, `test_groups`, `test_groups_seen`: groups in the training and test rows, and the
  share of test rows whose group occurs among the training rows;
- `train_rows_repeated`: the share of training rows whose feature vector (every column the
  estimator is handed except the group column) occurs more than once among the training rows;
  `train_rows_repeated_with_group` the same with the group column included;
  `test_rows_in_train`: the share of test rows whose feature vector occurs among the training rows.

A10's rule (directions section 5.2, read 4, written before the run): a regression dataset with at
least 10% of its training rows in repeated vectors is read with the averaging of A10; none: A10 is
void.

    python grouped_probe.py --out /tmp/grouped_probe

On AI Runtime (`MLFLOW_RUN_ID` set) the outputs are logged under `directions_reads/grouped_probe`.
"""

from __future__ import annotations

import argparse
import json
import os
from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd

from tabsil_train.benchmarks.tabular import arena, beyondarena

CURRENT: dict = {}
RECORDS: list[dict] = []
MAX_TRAIN_ROWS = 1_000_000  # TabSil's limit on BeyondArena (amex_non_iid_1m is above it)


def grouped_tasks() -> pd.DataFrame:
    """One row per grouped BeyondArena dataset: its task name, group column, label type, problem
    type and largest training-row count (the tabarena package's task metadata)."""
    path = resources.files("tabarena") / "benchmark/task/metadata/sources/data/BeyondArena_tasks_metadata.csv"
    meta = pd.read_csv(str(path))
    meta = meta[meta.group_on.notna()]
    return (
        meta.groupby("tabarena_task_name")
        .agg(
            dataset=("dataset_name", "first"),
            group_on=("group_on", "first"),
            group_labels=("group_labels", "first"),
            problem_type=("problem_type", "first"),
            max_train_rows=("num_instances_train", "max"),
        )
        .reset_index()
        .sort_values("max_train_rows")
    )


def _hashes(X: pd.DataFrame) -> np.ndarray:
    return pd.util.hash_pandas_object(X, index=False).to_numpy()


class Probe:
    """An estimator for the arena system that records what it is handed and predicts a constant."""

    def __init__(self, problem_type: str, categorical: list[int]):
        self.problem_type = problem_type
        self.categorical = list(categorical)

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        group = CURRENT["group_on"]
        cols = list(X.columns)
        rec = {
            "task": CURRENT["task"],
            "group_on": group,
            "group_labels": CURRENT["group_labels"],
            "problem_type": self.problem_type,
            "train_rows": int(len(X)),
            "columns": len(cols),
            "categorical_columns": len(self.categorical),
            "group_in_X": group in cols,
        }
        features = X.drop(columns=[group]) if group in cols else X
        h = _hashes(features)
        _, inverse, counts = np.unique(h, return_inverse=True, return_counts=True)
        rec["train_rows_repeated"] = float((counts[inverse] > 1).mean())
        rec["train_vectors_distinct"] = int(len(counts))
        if group in cols:
            rec["group_dtype"] = str(X[group].dtype)
            rec["group_categorical"] = cols.index(group) in self.categorical
            rec["train_groups"] = int(X[group].nunique(dropna=False))
            hg = _hashes(X)
            _, inv_g, cnt_g = np.unique(hg, return_inverse=True, return_counts=True)
            rec["train_rows_repeated_with_group"] = float((cnt_g[inv_g] > 1).mean())
            self.train_groups_ = set(X[group].dropna().tolist())
        self.train_hashes_ = set(h.tolist())
        self.record_ = rec
        RECORDS.append(rec)
        y = np.asarray(y)
        if self.problem_type == "regression":
            self.mean_ = float(np.nanmean(y.astype(float)))
        else:
            self.classes_, n = np.unique(y, return_counts=True)
            self.prior_ = n / n.sum()
        return self

    def _see_test(self, X: pd.DataFrame) -> None:
        rec, group = self.record_, CURRENT["group_on"]
        if "test_rows" in rec:
            return
        rec["test_rows"] = int(len(X))
        features = X.drop(columns=[group]) if group in X.columns else X
        rec["test_rows_in_train"] = float(np.isin(_hashes(features), list(self.train_hashes_)).mean())
        if group in X.columns:
            rec["test_groups"] = int(X[group].nunique(dropna=False))
            rec["test_groups_seen"] = float(X[group].isin(self.train_groups_).mean())

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        self._see_test(X)
        return np.full(len(X), self.mean_)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        self._see_test(X)
        return np.tile(self.prior_, (len(X), 1))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", default="/tmp/grouped_probe")
    p.add_argument("--tasks", default="", help="comma-separated task names (default: every grouped one)")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tasks = grouped_tasks()
    if args.tasks:
        tasks = tasks[tasks.tabarena_task_name.isin(args.tasks.split(","))]
    tasks.to_csv(out / "grouped_tasks.csv", index=False)
    suite = beyondarena.suite("lite")
    limits = arena.ModelLimits(max_train_rows=MAX_TRAIN_ROWS)
    for row in tasks.itertuples():
        if row.max_train_rows > MAX_TRAIN_ROWS:
            RECORDS.append({"task": row.tabarena_task_name, "skipped": "above the row limit"})
            continue
        CURRENT.update(task=row.tabarena_task_name, group_on=row.group_on, group_labels=row.group_labels)
        n = len(RECORDS)
        arena.run(
            suite,
            Probe,
            limits=limits,
            out_dir=out / "arena" / row.tabarena_task_name,
            method="grouped-probe",
            datasets=[row.tabarena_task_name],
            breakdown=False,
        )
        if len(RECORDS) == n:
            RECORDS.append({"task": row.tabarena_task_name, "skipped": "the harness did not fit it"})
        print(json.dumps(RECORDS[-1]), flush=True)

    frame = pd.DataFrame(RECORDS)
    frame.to_csv(out / "grouped_probe.csv", index=False)
    reg = frame[(frame.get("problem_type") == "regression")] if "problem_type" in frame else frame.iloc[:0]
    summary = {
        "datasets": int(frame.task.nunique()),
        "group_in_X": int(frame.get("group_in_X", pd.Series(dtype=bool)).fillna(False).sum()),
        "a10_regression_at_10pct": sorted(reg[reg.train_rows_repeated >= 0.10].task.tolist()),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(frame.drop(columns=[c for c in ("group_on",) if c in frame]).to_string())
    print(json.dumps(summary, indent=1))
    if "MLFLOW_RUN_ID" in os.environ:
        import mlflow

        with mlflow.start_run(run_id=os.environ["MLFLOW_RUN_ID"]):
            for name in ("grouped_probe.csv", "grouped_tasks.csv", "summary.json"):
                mlflow.log_artifact(str(out / name), "directions_reads/grouped_probe")
            mlflow.log_artifact(__file__, "code/directions_reads")


if __name__ == "__main__":
    main()
