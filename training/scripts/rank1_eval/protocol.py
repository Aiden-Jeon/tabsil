"""Inner-only selection, immutable recipe lock, then a single outer pass/fail.

This module consumes small result artifacts. It never fits a model, loads an
OpenML task, or uses outer scores to select or replace an arm.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .acquire import digest
from .audit import booleans
from .inference import ARMS, VERSION

POLICY = {
    "version": "inner-lock-outer-confirm-v1",
    "split_seed": 20261201,
    "member_seed": 0,
    "outer_fold": 0,
    "bootstrap_seed": 20261201,
    "bootstrap_rounds": 2000,
    "error_floor": 1e-6,
    "ci_upper_strictly_below": 1.0,
    "G_strictly_below": 1.0,
    "leave_one_out_G_strictly_below": 1.0,
    "mirror8": "overall CI and every LOO below 1; classification G and regression G below 1",
    "trim8": "overall and regression CI below 1; regression LOO below 1; classification identical",
    "selection": "minimum inner overall G rounded to 12 decimals; ties prefer mirror8 then trim8",
    "confirmation": "locked arm/control only; same gates; failure keeps control; no fallback arm",
    "required_failures_and_imputation": 0,
}


def development_tasks():
    from tabsil_train.benchmarks.tabular.amlb import DEV_SUITE

    return sorted(i for tasks in DEV_SUITE.values() for i in tasks)


def seal(value):
    payload = {k: v for k, v in value.items() if k != "sha256"}
    raw = json.dumps(payload, sort_keys=True, allow_nan=False).encode()
    return {**payload, "sha256": hashlib.sha256(raw).hexdigest()}


def read_sealed(path):
    value = json.loads(Path(path).read_text())
    if value != seal(value):
        raise ValueError("artifact hash mismatch")
    return value


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        stream.write(json.dumps(seal(value), indent=2, allow_nan=False) + "\n")
    return read_sealed(path)


def read_results(folder, *, phase, tasks, arms, identity=None):
    folder = Path(folder)
    receipt = json.loads((folder / "receipt.json").read_text())
    if receipt["phase"] != phase or sorted(receipt["tasks"]) != sorted(tasks):
        raise ValueError("wrong phase or development task coverage")
    if receipt["experiment_version"] != VERSION or receipt["policy"] != POLICY:
        raise ValueError("experiment/policy changed")
    required_identity = {
        "model",
        "weights_digest",
        "model_type",
        "model_config",
        "inference",
        "source_sha256",
        "split_seed",
        "member_seed",
    }
    if (
        required_identity - set(receipt["identity"])
        or receipt["identity"]["split_seed"] != POLICY["split_seed"]
        or receipt["identity"]["member_seed"] != POLICY["member_seed"]
    ):
        raise ValueError("incomplete or different model/source/config/seed identity")
    if identity is not None and receipt["identity"] != identity:
        raise ValueError("model, source, config or seed changed after lock")
    if digest(folder / "scores.csv") != receipt["scores_sha256"]:
        raise ValueError("score hash mismatch")
    scores = pd.read_csv(folder / "scores.csv", float_precision="round_trip")
    required = {
        "task_id",
        "dataset",
        "arm",
        "fold",
        "metric",
        "metric_error",
        "problem_type",
        "imputed",
    }
    if required - set(scores):
        raise ValueError("incomplete score schema")
    if scores.duplicated(["task_id", "arm"]).any() or set(
        zip(scores.task_id, scores.arm, strict=True)
    ) != {(task, arm) for task in tasks for arm in arms}:
        raise ValueError("missing, extra or duplicate task/arm results")
    if booleans(scores.imputed).any() or (scores.fold != 0).any():
        raise ValueError("failed/imputed results or wrong fold cannot pass")
    if not np.isfinite(scores.metric_error).all() or (scores.metric_error < 0).any():
        raise ValueError("invalid metric error")
    for task, rows in scores.groupby("task_id"):
        data = receipt["datasets"][str(task)]
        if {
            "outer_train_indices_sha256",
            "outer_query_indices_sha256",
            "training_data_sha256",
            "train_indices_sha256",
            "validation_indices_sha256",
        } - set(data):
            raise ValueError("split/data hashes are required before freezing")
        metrics = {"binary": "roc_auc", "multiclass": "log_loss", "regression": "rmse"}
        if (
            set(rows.dataset) != {data["dataset"]}
            or set(rows.problem_type) != {data["problem_type"]}
            or set(rows.metric) != {metrics.get(data["problem_type"])}
        ):
            raise ValueError("dataset/problem type mismatch")
    return scores, receipt


def stats(ratios):
    log_r = np.log(np.asarray(ratios, dtype=float))
    if len(log_r) < 2:
        raise ValueError("at least two datasets per primary gate are required")
    rng = np.random.default_rng(POLICY["bootstrap_seed"])
    draws = rng.integers(len(log_r), size=(POLICY["bootstrap_rounds"], len(log_r)))
    return {
        "datasets": len(log_r),
        "G": float(np.exp(log_r.mean())),
        "ci_high": float(np.quantile(np.exp(log_r[draws].mean(axis=1)), 0.975)),
        "loo_max": float(np.exp((log_r.sum() - log_r).max() / (len(log_r) - 1))),
    }


def gate(scores, arm):
    control = scores[scores.arm == "control"].set_index("task_id").sort_index()
    candidate = scores[scores.arm == arm].set_index("task_id").sort_index()
    if not control.index.equals(candidate.index):
        raise ValueError("unpaired task coverage")
    ratios = candidate.metric_error.clip(lower=POLICY["error_floor"]) / control.metric_error.clip(
        lower=POLICY["error_floor"]
    )
    classification = control.problem_type.isin(["binary", "multiclass"])
    regression = control.problem_type == "regression"
    if not (classification | regression).all() or not classification.any():
        raise ValueError("unknown/missing task kinds")
    report = {
        name: stats(ratios[mask])
        for name, mask in (
            ("all", np.ones(len(ratios), dtype=bool)),
            ("regression", regression),
            ("classification", classification),
        )
    }
    passed = report["all"]["G"] < 1 and report["all"]["ci_high"] < 1
    if arm == "mirror8":
        passed &= (
            report["all"]["loo_max"] < 1
            and report["regression"]["G"] < 1
            and report["classification"]["G"] < 1
        )
    elif arm == "trim8":
        passed &= (
            report["regression"]["G"] < 1
            and report["regression"]["ci_high"] < 1
            and report["regression"]["loo_max"] < 1
            and np.array_equal(
                candidate.metric_error[classification].to_numpy(),
                control.metric_error[classification].to_numpy(),
            )
        )
    else:
        raise ValueError("only the two preregistered candidates can be gated")
    floored = (candidate.metric_error < POLICY["error_floor"]) | (
        control.metric_error < POLICY["error_floor"]
    )
    return {"passed": bool(passed), "floored_task_ids": control.index[floored].tolist(), **report}


def freeze(inner_dir, output):
    scores, receipt = read_results(inner_dir, phase="inner", tasks=development_tasks(), arms=ARMS)
    reports = {arm: gate(scores, arm) for arm in ARMS[1:]}
    eligible = [arm for arm in ARMS[1:] if reports[arm]["passed"]]
    chosen = (
        min(eligible, key=lambda arm: (round(reports[arm]["all"]["G"], 12), ARMS.index(arm)))
        if eligible
        else "control"
    )
    return write_new(
        output,
        {
            "phase": "locked",
            "arm": chosen,
            "policy": POLICY,
            "experiment_version": VERSION,
            "identity": receipt["identity"],
            "tasks": receipt["tasks"],
            "datasets": receipt["datasets"],
            "inner_reports": reports,
            "inner_receipt_sha256": digest(Path(inner_dir) / "receipt.json"),
            "inner_scores_sha256": receipt["scores_sha256"],
            "confirmation_attempt": "one candidate/control pass; no alternative after failure",
        },
    )


def load_lock(path):
    lock = read_sealed(path)
    if (
        lock["phase"] != "locked"
        or lock["policy"] != POLICY
        or lock["experiment_version"] != VERSION
        or lock["arm"] not in ARMS
        or sorted(lock["tasks"]) != development_tasks()
    ):
        raise ValueError("lock contract changed")
    return lock


def confirm(lock_path, results_dir, output):
    lock = load_lock(lock_path)
    if lock["arm"] == "control":
        raise ValueError("no candidate passed inner selection; keep control")
    scores, receipt = read_results(
        results_dir,
        phase="confirmation",
        tasks=lock["tasks"],
        arms=("control", lock["arm"]),
        identity=lock["identity"],
    )
    if receipt["lock_sha256"] != lock["sha256"] or receipt["datasets"] != lock["datasets"]:
        raise ValueError("confirmation used another lock or training split")
    report = gate(scores, lock["arm"])
    return write_new(
        output,
        {
            "phase": "confirmed",
            "arm": lock["arm"],
            "lock_sha256": lock["sha256"],
            "passed": report["passed"],
            "report": report,
            "action": "advance_locked_arm" if report["passed"] else "keep_control_no_alternative",
            "scores_sha256": receipt["scores_sha256"],
            "receipt_sha256": digest(Path(results_dir) / "receipt.json"),
        },
    )


def final_arm(lock_path, confirmation_path):
    lock, result = load_lock(lock_path), read_sealed(confirmation_path)
    if (
        lock["arm"] == "control"
        or result["phase"] != "confirmed"
        or result["lock_sha256"] != lock["sha256"]
        or result["arm"] != lock["arm"]
        or result["passed"] is not True
    ):
        raise ValueError("final evaluation requires a passed confirmation of this locked arm")
    return lock["arm"]
