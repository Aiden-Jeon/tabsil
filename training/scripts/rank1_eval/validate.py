"""Compare the three fixed recipes using only a supplied training table.

Input: parquet with predictors and a target column, never an official test table.
One reproducible 80/20 split is shared by the arms. No test-label argument exists.
Repeat on the predeclared development tables, then aggregate dataset errors before
freezing ONE recipe for final evaluation. This command does not choose a winner.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import log_loss, mean_squared_error, roc_auc_score
from sklearn.model_selection import train_test_split

from tabsil.recipe import default_inference

from .inference import ARMS, VERSION, estimator_classes


def validation_indices(y, problem_type, seed):
    y = np.asarray(y)
    if y.ndim != 1 or len(y) < 20 or pd.isna(y).any():
        raise ValueError("validation needs at least 20 rows and complete one-dimensional targets")
    stratify = None if problem_type == "regression" else y
    train, val = train_test_split(
        np.arange(len(y)), test_size=0.2, random_state=seed, stratify=stratify
    )
    if problem_type != "regression" and set(y[train]) != set(y[val]):
        raise ValueError("both partitions must contain every class")
    return train, val


def validate_table(
    model, borders, X, y, problem_type, *, device="cpu", seed=20261201, member_seed=0
):
    if problem_type not in ("binary", "multiclass", "regression"):
        raise ValueError("unknown problem type")
    X = pd.DataFrame(X).reset_index(drop=True)
    y = np.asarray(y)
    if len(X) != len(y):
        raise ValueError("X/y length mismatch")
    if problem_type == "binary" and len(np.unique(y)) != 2:
        raise ValueError("binary validation needs exactly two classes")
    train, val = validation_indices(y, problem_type, seed)
    task = "regression" if problem_type == "regression" else "classification"
    options = {
        **default_inference(model, task),
        "n_estimators": 8,
        "device": device,
        "random_state": member_seed,
    }
    rows = []
    for arm in ARMS:
        classifier, regressor = estimator_classes(arm)
        estimator = (
            regressor(model, borders, **options)
            if task == "regression"
            else classifier(model, **options)
        )
        if str(device).startswith("cuda"):
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        estimator.fit(X.iloc[train], y[train])
        prediction = (
            estimator.predict(X.iloc[val])
            if task == "regression"
            else estimator.predict_proba(X.iloc[val])
        )
        if str(device).startswith("cuda"):
            torch.cuda.synchronize(device)
        seconds = time.perf_counter() - start
        if not np.isfinite(prediction).all():
            raise ValueError(f"{arm}: nonfinite validation predictions")
        if task == "regression":
            error, metric = float(np.sqrt(mean_squared_error(y[val], prediction))), "rmse"
        elif problem_type == "binary":
            error = 1 - roc_auc_score(y[val] == estimator.classes_[1], prediction[:, 1])
            metric = "roc_auc"
        else:
            error = log_loss(y[val], prediction, labels=estimator.classes_)
            metric = "log_loss"
        rows.append(
            {
                "arm": arm,
                "metric_error": error,
                "metric": metric,
                "problem_type": problem_type,
                "seconds": seconds,
                "fold": 0,
                "imputed": False,
            }
        )
        del estimator  # release each arm's cached contexts before fitting the next
    receipt = {
        "train_rows": len(train),
        "validation_rows": len(val),
        "seed": seed,
        "member_seed": member_seed,
        "train_indices_sha256": hashlib.sha256(train.astype("<i8").tobytes()).hexdigest(),
        "validation_indices_sha256": hashlib.sha256(val.astype("<i8").tobytes()).hexdigest(),
        "experiment_version": VERSION,
        "selection": "none; aggregate development tables",
        "training_data_sha256": hashlib.sha256(
            pd.util.hash_pandas_object(X, index=True).to_numpy(dtype="<u8").tobytes()
            + pd.util.hash_pandas_object(pd.Series(y), index=True).to_numpy(dtype="<u8").tobytes()
        ).hexdigest(),
    }
    return pd.DataFrame(rows), receipt


def dev_training_table(task_id):
    from tabsil_train.benchmarks.tabular import amlb

    allowed = {i for ids in amlb.DEV_SUITE.values() for i in ids}
    if task_id not in allowed:
        raise ValueError("--dev-task must belong to the fixed, TabArena-disjoint dev suite")
    task = amlb.load_openml_task(task_id)
    _, train, _ = next(task.folds(1))
    X, y = task.X.iloc[train], task.y.iloc[train].to_numpy()
    kind = amlb.problem_type(task.task_type, len(np.unique(y)))
    return (
        X,
        y,
        kind,
        {
            "dataset": task.name,
            "dev_task_id": task_id,
            "outer_fold": 0,
            "outer_train_indices_sha256": hashlib.sha256(
                np.asarray(train, dtype="<i8").tobytes()
            ).hexdigest(),
            "scope": "outer train only; outer test is reserved",
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--train-table", type=Path)
    source.add_argument("--dev-task", type=int, help="fixed dev task; use only outer fold 0 train")
    parser.add_argument("--target")
    parser.add_argument("--problem-type", choices=("binary", "multiclass", "regression"))
    parser.add_argument("--model", required=True, help="load_model URI; pin a checkpoint revision")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--member-seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    from tabsil_train.hub import load_model, weights_digest

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.dev_task is not None:
        if args.target or args.problem_type:
            parser.error("--dev-task determines its target and problem type")
        table, y, kind, source_receipt = dev_training_table(args.dev_task)
    else:
        if not args.target or not args.problem_type:
            parser.error("--train-table needs --target and --problem-type")
        table = pd.read_parquet(args.train_table)
        y, kind = table.pop(args.target).to_numpy(), args.problem_type
        source_receipt = {
            "dataset": args.train_table.stem,
            "train_table_sha256": hashlib.sha256(args.train_table.read_bytes()).hexdigest(),
        }
    task = "regression" if kind == "regression" else "classification"
    model, borders = load_model(args.model, task, args.out_dir / "checkpoint")
    scores, receipt = validate_table(
        model,
        borders,
        table,
        y,
        kind,
        device=args.device,
        seed=args.seed,
        member_seed=args.member_seed,
    )
    scores["dataset"] = source_receipt["dataset"]
    for arm in ARMS:
        scores[scores.arm == arm].to_csv(args.out_dir / f"{arm}.csv", index=False)
    receipt.update(
        model=args.model,
        weights_digest=weights_digest(model, borders),
        **source_receipt,
    )
    (args.out_dir / "validation.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
