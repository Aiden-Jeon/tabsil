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


def training_hash(X, y):
    X = pd.DataFrame(X).reset_index(drop=True)
    return hashlib.sha256(
        pd.util.hash_pandas_object(X, index=True).to_numpy(dtype="<u8").tobytes()
        + pd.util.hash_pandas_object(pd.Series(np.asarray(y)), index=True)
        .to_numpy(dtype="<u8")
        .tobytes()
    ).hexdigest()


def score_error(kind, y, prediction, classes=None):
    """Score exactly these query labels; unknown classes/nonfinite scores fail."""
    if not np.isfinite(prediction).all():
        raise ValueError("nonfinite predictions")
    if kind == "regression":
        result, metric = float(np.sqrt(mean_squared_error(y, prediction))), "rmse"
    elif classes is None or not np.isin(y, classes).all():
        raise ValueError("query contains classes absent from training")
    elif kind == "binary":
        result, metric = 1 - roc_auc_score(np.asarray(y) == classes[1], prediction[:, 1]), "roc_auc"
    else:
        result, metric = log_loss(y, prediction, labels=classes), "log_loss"
    if not np.isfinite(result) or result < 0:
        raise ValueError("nonfinite/negative metric error")
    return float(result), metric


def evaluate_split(
    model,
    borders,
    X_train,
    y_train,
    X_query,
    y_query,
    kind,
    arms,
    *,
    device="cpu",
    member_seed=0,
    progress=None,
):
    """Shared computation; callers decide the split before any estimator is built."""
    task = "regression" if kind == "regression" else "classification"
    options = {
        **default_inference(model, task),
        "n_estimators": 8,
        "device": device,
        "random_state": member_seed,
    }
    rows = []
    for arm in arms:
        if arm not in ARMS:
            raise ValueError(f"unknown arm {arm}")
        # trim8's classifier IS the control classifier. Reuse its actual result.
        if arm == "trim8" and task == "classification" and rows and rows[0]["arm"] == "control":
            rows.append(
                {**rows[0], "arm": arm, "seconds": 0.0, "fit_count": 0, "reused_from": "control"}
            )
            if progress:
                progress(rows[-1])
            continue
        classifier, regressor = estimator_classes(arm)
        estimator = (
            regressor(model, borders, **options)
            if task == "regression"
            else classifier(model, **options)
        )
        if str(device).startswith("cuda"):
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        estimator.fit(X_train, y_train)
        prediction = (
            estimator.predict(X_query) if task == "regression" else estimator.predict_proba(X_query)
        )
        if str(device).startswith("cuda"):
            torch.cuda.synchronize(device)
        seconds = time.perf_counter() - start
        error, metric = score_error(kind, y_query, prediction, getattr(estimator, "classes_", None))
        rows.append(
            {
                "arm": arm,
                "metric_error": error,
                "metric": metric,
                "problem_type": kind,
                "seconds": seconds,
                "fold": 0,
                "imputed": False,
                "fit_count": 1,
                "reused_from": None,
            }
        )
        if progress:
            progress(rows[-1])
        del estimator
    return pd.DataFrame(rows)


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
    model,
    borders,
    X,
    y,
    problem_type,
    *,
    device="cpu",
    seed=20261201,
    member_seed=0,
    progress=None,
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
    rows = evaluate_split(
        model,
        borders,
        X.iloc[train],
        y[train],
        X.iloc[val],
        y[val],
        problem_type,
        ARMS,
        device=device,
        member_seed=member_seed,
        progress=progress,
    )
    receipt = {
        "train_rows": len(train),
        "validation_rows": len(val),
        "seed": seed,
        "member_seed": member_seed,
        "train_indices_sha256": hashlib.sha256(train.astype("<i8").tobytes()).hexdigest(),
        "validation_indices_sha256": hashlib.sha256(val.astype("<i8").tobytes()).hexdigest(),
        "experiment_version": VERSION,
        "selection": "none; aggregate development tables",
        "training_data_sha256": training_hash(X, y),
        "fit_count": int(rows.fit_count.sum()),
    }
    return rows, receipt


def outer_partition(task):
    """Validate/hashable row IDs only; do not read outer query values or labels."""
    fold, train, query = next(task.folds(1))
    train, query = np.asarray(train), np.asarray(query)
    if (
        fold != 0
        or not len(train)
        or not len(query)
        or any(
            not np.issubdtype(ix.dtype, np.integer)
            or len(np.unique(ix)) != len(ix)
            or ix.min() < 0
            or ix.max() >= len(task.X)
            for ix in (train, query)
        )
        or np.intersect1d(train, query).size
    ):
        raise ValueError("invalid/overlapping outer fold 0 row indices")
    return train, query


def dev_training_table(task_id):
    from tabsil_train.benchmarks.tabular import amlb

    allowed = {i for ids in amlb.DEV_SUITE.values() for i in ids}
    if task_id not in allowed:
        raise ValueError("--dev-task must belong to the fixed, TabArena-disjoint dev suite")
    task = amlb.load_openml_task(task_id)
    train, query = outer_partition(task)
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
            "outer_query_indices_sha256": hashlib.sha256(
                np.asarray(query, dtype="<i8").tobytes()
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
