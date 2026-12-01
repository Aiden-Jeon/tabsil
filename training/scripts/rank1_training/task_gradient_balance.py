"""How much each task moves the shared parts of the model: the ratio of the regression to the
classification gradient norm per parameter group, from a training run's logged metrics
(`grad_norm/<task>/<group>/muon`, `tabsil_train.training.diagnostics.GroupNormWindow`). Reads
MLflow only; nothing is trained or evaluated.

One model learns both tasks, alternating them per step, and Muon keeps one momentum buffer per
parameter for both (`tabsil_train.training.muon`). Where the two gradients point the same way, the
larger one sets the direction of the update on both tasks' steps. The ratio says how large the
regression gradient is next to the classification one in each shared group.

    DATABRICKS_CONFIG_PROFILE=<profile> MLFLOW_TRACKING_URI=databricks \
      uv run --frozen --package tabsil-train python \
      training/scripts/rank1_training/task_gradient_balance.py \
      --run "stage 1 (1B C s0)=2c0aaf05b27846fa944051ea0be59d53" \
      --run "stage 2 (2.1)=1802820ca03f44de9dd7682d9c2762ae+c58eaed229cc46c3a8f1e20aae75b0b8" \
      --out training/scripts/rank1_training/results/task_gradient_balance.json

A run of several chunks is given as its MLflow run ids joined with `+`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

# the groups both tasks use (`diagnostics.parameter_groups`; the task-only groups end in _<task>)
SHARED_GROUPS = ("cell_encoder", "column_stage", "row_stage", "row_icl")
TASKS = ("classification", "regression")


def history(client, run_ids: list[str], key: str) -> dict[int, float]:
    values: dict[int, float] = {}
    for run_id in run_ids:
        values.update({m.step: m.value for m in client.get_metric_history(run_id, key)})
    return values


def balance(client, run_ids: list[str]) -> dict:
    out = {}
    for group in SHARED_GROUPS:
        norms = {t: history(client, run_ids, f"grad_norm/{t}/{group}/muon") for t in TASKS}
        steps = sorted(set(norms["classification"]) & set(norms["regression"]))
        if not steps:
            continue
        ratio = np.array([norms["regression"][s] / norms["classification"][s] for s in steps])
        tenth = max(1, len(steps) // 10)
        out[group] = {
            "logged_windows": len(steps),
            "ratio_median": round(float(np.median(ratio)), 4),
            "ratio_first_tenth": round(float(np.median(ratio[:tenth])), 4),
            "ratio_last_tenth": round(float(np.median(ratio[-tenth:])), 4),
            "classification_median": float(np.median([norms["classification"][s] for s in steps])),
            "regression_median": float(np.median([norms["regression"][s] for s in steps])),
        }
    for task in TASKS:
        losses = history(client, run_ids, f"train_loss_{task}")
        if losses:
            steps = sorted(losses)
            out[f"train_loss_{task}"] = {"first": losses[steps[0]], "last": losses[steps[-1]]}
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", action="append", required=True, help="label=run_id[+run_id]")
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    from mlflow.tracking import MlflowClient

    client = MlflowClient()
    result = {}
    for item in args.run:
        label, _, ids = item.rpartition("=")  # labels may hold "=", run ids do not
        result[label] = {"run_ids": ids.split("+"), **balance(client, ids.split("+"))}
    text = json.dumps(result, indent=1)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
