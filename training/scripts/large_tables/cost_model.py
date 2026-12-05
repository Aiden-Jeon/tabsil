"""Predicted fit + predict seconds of TabSil on BeyondArena's large splits for an inference setting
(context rows per member, members, the device budget of the cell state), from per-member
coefficients measured with `profile_large.py` (one H100), checked against the per-split times of
a measured run.

Per member, with C = min(features, 768) + high-cardinality count columns + 1 identifier column,
n = context rows and t = test rows:

- GPU: `TRAIN_CELL` x n x C (cell encoder, column summaries and block pairs of the context rows)
  + `TEST_CELL` x t x C (the test rows' block pairs) + `ICL` x n x (n + t) (row ICL and head)
- host copies: `COPY` seconds per GB of the context rows' cell state (n x C x 1,024 bytes) when
  that state is larger than the device budget (`--state-device-gb`, default 16 GiB)
- CPU (all members together, the default 8 member kinds): `FIT_CPU` x n x C at fit and
  `PREDICT_CPU` x t x C at prediction

The real column count can be larger: categorical columns with at most 20 categories are one-hot
encoded up to the one-hot width (100 columns for the 1.5 weights; porto_seguro's 37 features
become about 100). With `--measured`, each split's prediction for another setting is also given
scaled by the split's measured / predicted ratio under the measured run's setting (`_calibrated`).

    uv run --no-project --with pandas python -I training/scripts/large_tables/cost_model.py \
        --tasks ~/.cache/tabsil-bench/beyondarena/art/beyondarena/tasks.csv \
        --metadata <tabarena>/benchmark/task/metadata/sources/data/BeyondArena_tasks_metadata.csv \
        --measured ~/.cache/tabsil-bench/beyondarena/art/beyondarena/results_per_split.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# per-member seconds per unit, profile_large.py on one H100 (MLflow run of job 812023223398270):
# maps_router (200,000 x 771, 250,000 test rows) and santander (133,333 x 601, 66,667 test rows)
TRAIN_CELL = 0.38e-6  # s per context cell
TEST_CELL = 0.23e-6  # s per test cell
ICL = 2.4e-10  # s per (context row, row) pair
COPY_1X = 1.0  # s per GB of offloaded state, GPU_1xH100 node (both directions, 5 block pairs)
COPY_8X = 2.8  # the same fitted to the 2026-12-04 run's split times on a GPU_8xH100 node
FIT_CPU = 2.6e-6  # s per context cell, all 8 members (power-transform fits dominate)
PREDICT_CPU = 0.69e-6  # s per test cell, all 8 members
STATE_BYTES_PER_CELL = 256 * 4  # one float32 token of width 256 per cell
MEMBER_COLUMNS = 768


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--tasks", required=True, help="a BeyondArena run's tasks.csv")
    p.add_argument("--metadata", required=True, help="tabarena's BeyondArena_tasks_metadata.csv")
    p.add_argument("--measured", help="a run's results_per_split.csv to check the model against")
    p.add_argument("--min-train-rows", type=int, default=100_000)
    p.add_argument("--out", help="CSV of the per-split predictions")
    return p.parse_args(argv)


def splits(tasks: pd.DataFrame, metadata: pd.DataFrame, min_rows: int) -> pd.DataFrame:
    meta = metadata.rename(columns={"tabarena_task_name": "dataset"})[
        ["dataset", "repeat", "fold", "num_instances_train", "num_instances_test"]
    ]
    out = tasks.merge(meta, on=["dataset", "repeat", "fold"], how="left")
    out = out[(out["max_train_rows"] >= min_rows) & out["skip_reason"].isna()].copy()
    out["columns"] = (
        out["n_features"].clip(upper=MEMBER_COLUMNS) + out["num_high_cardinality_cats"] + 1
    )
    return out


def predict_seconds(
    s: pd.DataFrame,
    context_rows: int | None,
    members: int = 8,
    state_gb: float = 16 * 2**30 / 1e9,
    copy: float = COPY_8X,
) -> pd.Series:
    """Fit + predict seconds per split (index of `s`)."""
    n = s["num_instances_train"].astype(float)
    if context_rows is not None:
        n = n.clip(upper=float(context_rows))
    t = s["num_instances_test"].astype(float)
    c = s["columns"].astype(float)
    state = n * c * STATE_BYTES_PER_CELL / 1e9
    copies = np.where(state > state_gb, copy * state, 0.0)
    gpu = TRAIN_CELL * n * c + TEST_CELL * t * c + ICL * n * (n + t) + copies
    cpu = (FIT_CPU * n * c + PREDICT_CPU * t * c) * members / 8
    return pd.Series(members * gpu + cpu, index=s.index)


SETTINGS = {
    # name: (context rows per member, members, device budget GB, copy s/GB)
    "200K shared, 16 GiB, 8x node (2026-12-04)": (200_000, 8, 17.2, COPY_8X),
    "200K, 16 GiB, 1x node": (200_000, 8, 17.2, COPY_1X),
    "200K, 48 GB on the device": (200_000, 8, 48.0, COPY_8X),
    "50K, 48 GB on the device": (50_000, 8, 48.0, COPY_8X),
    "10K, 48 GB on the device": (10_000, 8, 48.0, COPY_8X),
    "all rows, 16 GiB, 8x node": (None, 8, 17.2, COPY_8X),
}


def main(argv=None) -> None:
    args = parse_args(argv)
    tasks = pd.read_csv(Path(args.tasks).expanduser())
    meta = pd.read_csv(Path(args.metadata).expanduser())
    s = splits(tasks, meta, args.min_train_rows)
    table = s[["dataset", "split", "num_instances_train", "num_instances_test", "columns"]].copy()
    for name, (rows, members, gb, copy) in SETTINGS.items():
        table[name] = predict_seconds(s, rows, members, gb, copy)
    names = list(SETTINGS)
    if args.measured:
        m = pd.read_csv(Path(args.measured).expanduser())
        m = m[~m["imputed"].astype(bool)].rename(columns={"fold": "split"})
        m["measured_s"] = m["time_train_s"] + m["time_infer_s"]
        table = table.merge(m[["dataset", "split", "measured_s"]], on=["dataset", "split"])
        ref = names[0]
        ratio = table["measured_s"] / table[ref]
        print(f"measured / predicted ({ref}): median {ratio.median():.2f},"
              f" range {ratio.min():.2f}-{ratio.max():.2f}, total"
              f" {table['measured_s'].sum() / table[ref].sum():.2f}")  # fmt: skip
        for name in names[1:]:
            table[f"{name}_calibrated"] = table[name] * ratio
        names += [f"{name}_calibrated" for name in names[1:]] + ["measured_s"]
    totals = table[names].sum() / 3600
    print("GPU-hours of fit + predict over the splits (one GPU at a time):")
    print(totals.round(2).to_string())
    longest = table[names].max() / 3600
    print("longest split (h):")
    print(longest.round(2).to_string())
    if args.out:
        table.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
