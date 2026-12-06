"""Which columns the text rule of `text_features` (`tabsil.inference.text.text_columns`) calls text
on a TabArena / BeyondArena suite's tables, as this repository's harness hands them to the
estimator, without a model (the guard of `training/docs/weakness-research-1-5.md`).

Each dataset's splits of the suite (TabArena-Lite: the first split of each of the 51 datasets) go
through `arena.run` with a probe in place of the estimator: the same TabArena experiment, data
loading and `_arena_system.prepare_frame` as an evaluation. At fit the probe records the columns
`text_columns(X, exclude=categorical)` finds and, for every object or string column, its dtype,
distinct values over rows in the rule's sample, words per distinct value and whether the caller
marked it categorical, so a column near the rule's thresholds (more than 1% distinct, 3 words) is
visible. It then predicts the training rows' class shares or mean; the scores mean nothing and
are not computed.

Writes `text_probe.jsonl` (one record per fit) and `text_probe.json` (per dataset: the text
columns found) to `--out-dir`, and logs both to the job's MLflow run. Exit code 0 whether or not
a text column is found; the summary line says how many datasets have one. Needs the `arena`
extra (tabarena): run it as a job (`text_probe.yaml`).

    python training/scripts/weakness_wrapup/text_probe.py --suite tabarena-lite --out-dir /tmp/tp
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from tabsil.inference.text import TEXT_SAMPLE_ROWS, text_columns
from tabsil_train.benchmarks.tabular import arena

RECORDS: list[dict] = []
CURRENT = {"dataset": None}


def column_stats(X: pd.DataFrame, categorical: list[int]) -> list[dict]:
    """The rule's inputs for every object or string column of X (`looks_like_text`)."""
    out = []
    for i, (name, dtype) in enumerate(X.dtypes.items()):
        if not (pd.api.types.is_object_dtype(dtype) or isinstance(dtype, pd.StringDtype)):
            continue
        column = X.iloc[:, i]
        sample = column
        if len(sample) > TEXT_SAMPLE_ROWS:
            sample = sample.sample(n=TEXT_SAMPLE_ROWS, random_state=0)
        unique = sample.unique()
        words = pd.Series(unique.astype(str)).str.split().str.len().mean() if len(unique) else 0
        out.append(
            {
                "column": str(name),
                "position": i,
                "dtype": str(dtype),
                "marked_categorical": i in set(categorical),
                "distinct": int(column.nunique(dropna=False)),
                "unique_ratio_in_sample": float(len(unique) / max(1, len(sample))),
                "words_per_distinct_value": float(words),
            }
        )
    return out


class Probe:
    """Records the text rule's view of the training frame and predicts the training prior."""

    def __init__(self, problem_type: str, categorical: list[int]) -> None:
        self.problem_type = problem_type
        self.categorical = list(categorical)

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> Probe:
        found = text_columns(X, exclude=self.categorical)
        RECORDS.append(
            {
                "dataset": CURRENT["dataset"],
                "problem_type": self.problem_type,
                "rows": int(len(X)),
                "columns": int(X.shape[1]),
                "text_columns": [str(X.columns[i]) for i in found],
                "object_or_string_columns": column_stats(X, self.categorical),
            }
        )
        y = np.asarray(y)
        if self.problem_type == "regression":
            self.mean_ = float(np.mean(y.astype(float)))
        else:
            self.classes_, counts = np.unique(y, return_counts=True)
            self.prior_ = counts / counts.sum()
        return self

    def predict(self, X) -> np.ndarray:
        if self.problem_type == "regression":
            return np.full(len(X), self.mean_)
        return np.repeat(self.classes_[np.argmax(self.prior_)], len(X))

    def predict_proba(self, X) -> np.ndarray:
        return np.tile(self.prior_, (len(X), 1))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--suite", default="tabarena-lite", choices=arena_suites())
    p.add_argument("--out-dir", required=True)
    args = p.parse_args(argv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    suite = suite_of(args.suite)
    context = arena.make_context(suite)
    limits = arena.ModelLimits()
    grid = arena.task_grid(context, suite, limits)
    datasets = sorted(grid.loc[grid["skip_reason"].isna(), "dataset"].unique())
    print(f"{suite.name}: {len(datasets)} datasets, {int(grid['skip_reason'].isna().sum())} splits")
    for dataset in datasets:
        CURRENT["dataset"] = dataset
        arena.run(
            suite,
            Probe,
            limits=limits,
            out_dir=out / "runs",
            method="text-probe",
            datasets=[dataset],
            breakdown=False,
            fingerprint="text-probe",
            results_path=out / "runs" / f"{dataset}.pkl",
        )
    found = {}
    for record in RECORDS:
        found.setdefault(record["dataset"], set()).update(record["text_columns"])
    missing = sorted(set(datasets) - {r["dataset"] for r in RECORDS})
    summary = {
        "suite": suite.name,
        "datasets": len(datasets),
        "fits": len(RECORDS),
        "datasets_without_a_fit": missing,
        "datasets_with_text_columns": {d: sorted(c) for d, c in found.items() if c},
    }
    with open(out / "text_probe.jsonl", "w") as f:
        for record in RECORDS:
            f.write(json.dumps(record) + "\n")
    (out / "text_probe.json").write_text(json.dumps(summary, indent=2))
    near = [
        (r["dataset"], c["column"], round(c["unique_ratio_in_sample"], 4),
         round(c["words_per_distinct_value"], 2))
        for r in RECORDS
        for c in r["object_or_string_columns"]
        if not c["marked_categorical"]
    ]  # fmt: skip
    print("object or string columns not marked categorical (dataset, column, unique ratio, words):")
    for row in near:
        print("  ", row)
    print(json.dumps(summary, indent=2))
    print(
        f"TEXT PROBE: {len(summary['datasets_with_text_columns'])} of {len(datasets)} datasets"
        f" have a text column; {len(missing)} datasets without a fit"
    )
    if "MLFLOW_RUN_ID" in os.environ:
        import mlflow

        with mlflow.start_run(run_id=os.environ["MLFLOW_RUN_ID"]):
            mlflow.log_artifact(str(out / "text_probe.json"), "eval")
            mlflow.log_artifact(str(out / "text_probe.jsonl"), "eval")
    return 1 if missing else 0


def arena_suites() -> tuple[str, ...]:
    return ("tabarena-lite", "tabarena-3split", "tabarena", "beyondarena", "beyondarena-lite")


def suite_of(name: str):
    from tabsil_train.benchmarks.tabular import beyondarena, tabarena

    return {
        "tabarena-lite": tabarena.SUITE,
        "tabarena-3split": tabarena.SUITE_3SPLIT,
        "tabarena": tabarena.SUITE_ALL,
        "beyondarena": beyondarena.SUITE,
        "beyondarena-lite": beyondarena.suite("lite"),
    }[name]


if __name__ == "__main__":
    sys.exit(main())
