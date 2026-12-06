"""BeyondArena Elo of the wrap-up's arms (`training/docs/weakness-research-1-5.md` section 3), as a
summary next to the paired ratios: all 2,000 core2k splits and every subset of the public board
(split type, size, feature kind; `beyondarena.BREAKDOWN`).

Each arm is a per-split file `wrapup_report.py` composed (`arms/<arm>.csv`: the 2026-12-04 run's
splits, each dataset from the run whose setting is the arm's). Every arm is scored in its own
`compare` against the same pool as the harness (`arena.model_pool`), as
`training/scripts/text_columns/text_elo.py` does, so the `control` arm reproduces the 2026-12-04
run's numbers (1296.8 on all splits). Splits no arm ran (`amex_non_iid_1m`, above the supported
size) are filled in by `compare` the same way for every arm. Each subset is its own Elo fit, as
on the public board. Needs the `arena` extra (tabarena); run it as a job (`wrapup_elo.yaml`).

    python training/scripts/weakness_wrapup/wrapup_elo.py --arm control=arms/control.csv \\
      --arm combined=arms/combined.csv --out-dir elo
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd

from tabsil_train.benchmarks.tabular import arena, beyondarena

METHOD = "tabsil-wrapup"
SUBSETS = {"all": (), **{name: s for name, (s, _) in beyondarena.BREAKDOWN.items()}}
# reference methods as the leaderboard names them
REFERENCES = {"TabPFN-3.5": "TA-TABPFN-3.5 (default)", "Kumo-Tabular": "TA-KUMO-TABULAR (default)"}


def named(frame: pd.DataFrame, arm: str) -> pd.DataFrame:
    """One method name in every name column (as a run's own results), without the harness's
    imputation columns: `compare` fills in what is missing itself."""
    name = f"{METHOD}-{arm}_c1"
    frame = frame.drop(columns=["imputed", "impute_method"], errors="ignore")
    return frame.assign(**{c: name for c in ("method", "ta_name", "ta_suite") if c in frame})


def score(context, pool: pd.DataFrame, frame: pd.DataFrame, subset: tuple[str, ...]) -> dict:
    """The arm's Elo, interval and place (and the references' Elo) on the core2k splits of
    `subset`."""
    suite = beyondarena.SUITE
    board = context.compare(
        output_dir=None,
        subset=[*suite.subset, *subset],
        ta_results=pd.concat([pool, frame], ignore_index=True),
        return_results=False,
    )
    name = arena._new_method_name(board, METHOD)
    row = board[board["method"] == name].iloc[0]
    out = {
        "elo": float(row["elo"]),
        "elo_ci_plus": float(row["elo+"]),
        "elo_ci_minus": float(row["elo-"]),
        "position": int((board["elo"] > row["elo"]).sum()) + 1,
        "n_methods": int(len(board)),
    }
    for ref, method in REFERENCES.items():
        match = board[board["method"] == method]
        if len(match):
            out[ref] = float(match["elo"].iloc[0])
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arm", action="append", required=True, help="name=arms/<arm>.csv")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args(argv)
    frames = {}
    for spec in args.arm:
        name, path = spec.split("=", 1)
        frame = pd.read_csv(path)
        if "imputed" in frame and frame["imputed"].astype(bool).any():
            raise ValueError(f"{path}: imputed splits; arms hold only splits that ran")
        frames[name] = named(frame, name)
    context = arena.make_context(beyondarena.SUITE)
    pool = arena.model_pool(context, METHOD)
    results = {}
    for name, frame in frames.items():
        results[name] = {}
        for label, subset in SUBSETS.items():
            results[name][label] = score(context, pool, frame, subset)
            print(name, label, results[name][label], flush=True)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "wrapup_elo.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    if "MLFLOW_RUN_ID" in os.environ:  # inside an AI Runtime job, keep the result with the run
        import mlflow

        with mlflow.start_run(run_id=os.environ["MLFLOW_RUN_ID"]):
            mlflow.log_artifact(str(out / "wrapup_elo.json"), "eval")


if __name__ == "__main__":
    main()
