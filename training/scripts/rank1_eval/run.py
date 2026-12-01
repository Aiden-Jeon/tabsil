"""Prepared phase runner. Only timing/inner use development training rows.

freeze consumes inner artifacts; confirm opens outer fold 0 for ONE frozen arm;
final requires its passed confirmation. No CLI option selects an outer candidate.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from tabsil.recipe import default_inference

from . import protocol, validate
from .acquire import digest
from .inference import VERSION

MODEL = "hf://aiden-jeon/tabsil@764735f3ab8c366be3f0ed445b0b6aa6ff63f397"


def load_checkpoint(uri, output):
    from tabsil_train.hub import load_model

    return load_model(uri, "classification", output.with_name(output.name + "-checkpoint"))


def identity(model, borders, uri):
    from tabsil_train.hub import weights_digest

    root = Path(__file__).resolve().parents[3]
    files = [
        *sorted((root / "src/tabsil").rglob("*.py")),
        *sorted(Path(__file__).parent.glob("*.py")),
        Path(__file__).with_name("gpu.yaml"),
        root / "training/scripts/eval.py",
        root / "training/src/tabsil_train/benchmarks/tabular/amlb.py",
        root / "training/src/tabsil_train/hub.py",
    ]
    value = {
        "model": uri,
        "weights_digest": weights_digest(model, borders),
        "model_type": model.model_type,
        "model_config": model.config.to_dict(),
        "inference": {
            task: {**default_inference(model, task), "n_estimators": 8}
            for task in ("classification", "regression")
        },
        "source_sha256": {str(p.relative_to(root)): digest(p) for p in files},
        "split_seed": protocol.POLICY["split_seed"],
        "member_seed": protocol.POLICY["member_seed"],
    }
    return json.loads(json.dumps(value, sort_keys=True))


def start_output(output, phase):
    output.mkdir(parents=True, exist_ok=False)
    (output / "started.json").write_text(json.dumps({"phase": phase, "retries": 0}) + "\n")


def write_results(output, phase, frames, data, model_identity, **extra):
    scores = pd.concat(frames, ignore_index=True)
    scores.to_csv(output / "scores.csv", index=False)
    receipt = {
        "phase": phase,
        "experiment_version": VERSION,
        "policy": protocol.POLICY,
        "identity": model_identity,
        "tasks": sorted(int(t) for t in data),
        "datasets": data,
        "fit_count": int(scores.fit_count.sum()),
        "scores_sha256": digest(output / "scores.csv"),
        **extra,
    }
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    return receipt


def run_inner(model, borders, uri, tasks, output, *, phase, device, progress=None):
    allowed = protocol.development_tasks()
    if len(set(tasks)) != len(tasks) or not set(tasks) <= set(allowed):
        raise ValueError("unknown/duplicate development task")
    if phase == "inner" and sorted(tasks) != allowed:
        raise ValueError("selection requires the complete fixed development suite")
    if phase not in ("timing_train_only", "inner"):
        raise ValueError("inner runner cannot evaluate an outer phase")
    model_identity = identity(model, borders, uri)
    start_output(output, phase)
    frames, data = [], {}
    for task_id in tasks:
        # This helper returns only outer train, before inner split/fit/predict/score.
        X, y, kind, source = validate.dev_training_table(task_id)
        scores, receipt = validate.validate_table(
            model,
            borders,
            X,
            y,
            kind,
            device=device,
            seed=protocol.POLICY["split_seed"],
            member_seed=protocol.POLICY["member_seed"],
            progress=(
                lambda row, task_id=task_id, source=source: progress(
                    {**row, "task_id": task_id, "dataset": source["dataset"]}
                )
            )
            if progress
            else None,
        )
        scores["task_id"], scores["dataset"] = task_id, source["dataset"]
        frames.append(scores)
        data[str(task_id)] = {**receipt, **source, "problem_type": kind}
    return write_results(output, phase, frames, data, model_identity)


def run_confirmation(model, borders, uri, lock_path, output, *, device):
    from tabsil_train.benchmarks.tabular import amlb

    lock = protocol.load_lock(lock_path)
    if lock["arm"] == "control":
        raise ValueError("no candidate passed inner selection; keep control")
    current = identity(model, borders, uri)
    if current != lock["identity"]:
        raise ValueError("model, source, config or seed changed after lock")
    start_output(output, "confirmation")
    frames = []
    for task_id in lock["tasks"]:
        task = amlb.load_openml_task(task_id)
        train, query = validate.outer_partition(task)
        X, y = task.X.iloc[train], task.y.iloc[train].to_numpy()
        expected = lock["datasets"][str(task_id)]
        indices_hash = hashlib.sha256(np.asarray(train, dtype="<i8").tobytes()).hexdigest()
        query_hash = hashlib.sha256(np.asarray(query, dtype="<i8").tobytes()).hexdigest()
        if (
            task.name != expected["dataset"]
            or amlb.problem_type(task.task_type, len(np.unique(y))) != expected["problem_type"]
            or indices_hash != expected["outer_train_indices_sha256"]
            or query_hash != expected["outer_query_indices_sha256"]
            or validate.training_hash(X, y) != expected["training_data_sha256"]
        ):
            raise ValueError("outer split or training data changed after inner selection")
        # Outer labels are first used here, after the complete recipe was locked.
        scores = validate.evaluate_split(
            model,
            borders,
            X,
            y,
            task.X.iloc[query],
            task.y.iloc[query].to_numpy(),
            expected["problem_type"],
            ("control", lock["arm"]),
            device=device,
            member_seed=lock["identity"]["member_seed"],
        )
        scores["task_id"], scores["dataset"] = task_id, task.name
        frames.append(scores)
    write_results(
        output, "confirmation", frames, lock["datasets"], current, lock_sha256=lock["sha256"]
    )
    return protocol.confirm(lock_path, output, output / "confirmation.json")


def run_final(lock_path, confirmation_path, uri, suite, output, *, device, shards):
    arm = protocol.final_arm(lock_path, confirmation_path)
    lock = protocol.load_lock(lock_path)
    if uri != lock["identity"]["model"] or suite not in ("tabarena-lite", "tabarena"):
        raise ValueError("final suite/model differs from the frozen plan")
    model, borders = load_checkpoint(uri, output)
    if identity(model, borders, uri) != lock["identity"]:
        raise ValueError("final model/source/config changed after lock")
    del model, borders
    start_output(output, "final_" + suite)
    path = Path(__file__).parents[1] / "eval.py"
    spec = importlib.util.spec_from_file_location("rank1_final_eval", path)
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    for candidate in ("control", arm):
        evaluator.main(
            [
                "--suite",
                suite,
                "--classifier-path",
                uri,
                "--regressor-path",
                uri,
                "--rank1-inference",
                candidate,
                "--n-estimators",
                "8",
                "--device",
                device,
                "--seed",
                str(lock["identity"]["member_seed"]),
                "--shards",
                str(shards),
                "--out-dir",
                str(output / candidate),
                "--mlflow",
            ]
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase", choices=("smoke", "timing", "inner", "freeze", "confirm", "final"), required=True
    )
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dev-tasks", default=os.environ.get("TABSIL_DEV_TASKS", "359958,167210"))
    parser.add_argument(
        "--inner-dir", type=Path, default=os.environ.get("TABSIL_INNER_DIR") or None
    )
    parser.add_argument("--lock", type=Path, default=os.environ.get("TABSIL_LOCK") or None)
    parser.add_argument(
        "--confirmation", type=Path, default=os.environ.get("TABSIL_CONFIRMATION") or None
    )
    parser.add_argument("--suite", default=os.environ.get("TABSIL_SUITE", "tabarena-lite"))
    parser.add_argument("--shards", type=int, default=int(os.environ.get("TABSIL_SHARDS", "1")))
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.phase == "smoke":
        subprocess.run(
            [
                sys.executable,
                "-m",
                "rank1_eval.smoke",
                "--model",
                args.model,
                "--device",
                args.device,
                "--rows",
                "128",
                "--features",
                "12",
                "--out",
                str(args.out_dir / "smoke.json"),
            ],
            check=True,
        )
    elif args.phase == "freeze":
        if not args.inner_dir:
            parser.error("freeze needs --inner-dir")
        print(json.dumps(protocol.freeze(args.inner_dir, args.out_dir / "lock.json"), indent=2))
    elif args.phase == "final":
        if not args.lock or not args.confirmation:
            parser.error("final needs --lock and --confirmation")
        run_final(
            args.lock,
            args.confirmation,
            args.model,
            args.suite,
            args.out_dir,
            device=args.device,
            shards=args.shards,
        )
    else:
        if args.phase == "confirm":
            if not args.lock:
                parser.error("confirm needs --lock")
            lock = protocol.load_lock(
                args.lock
            )  # fail before loading weights for invalid/no-candidate locks
            if lock["arm"] == "control":
                parser.error("no candidate passed inner selection; keep control")
        model, borders = load_checkpoint(args.model, args.out_dir)
        if args.phase == "confirm":
            print(
                json.dumps(
                    run_confirmation(
                        model, borders, args.model, args.lock, args.out_dir, device=args.device
                    ),
                    indent=2,
                )
            )
        else:
            tasks = (
                protocol.development_tasks()
                if args.dev_tasks == "all"
                else [int(t) for t in args.dev_tasks.split(",")]
            )
            print(
                json.dumps(
                    run_inner(
                        model,
                        borders,
                        args.model,
                        tasks,
                        args.out_dir,
                        phase="inner" if args.phase == "inner" else "timing_train_only",
                        device=args.device,
                    ),
                    indent=2,
                )
            )


if __name__ == "__main__":
    main()
