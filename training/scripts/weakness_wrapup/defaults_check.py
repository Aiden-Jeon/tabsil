"""Does the merged branch with every option off reproduce a finished BeyondArena run? Compares a
rerun's per-split errors with the run's on the datasets the rerun ran (`training/docs/
weakness-research-1-5.md` section 6): the splits that are equal bit for bit, and the largest
difference otherwise. Exit code 1 if a split differs or the rerun has a failed or missing split.

    DATABRICKS_CONFIG_PROFILE=<workspace> MLFLOW_TRACKING_URI=databricks \\
    uv run --package tabsil-train python training/scripts/weakness_wrapup/defaults_check.py \\
      --rerun runs:/<id> --control runs:/<id> --tasks <12-04 run>/tasks.csv
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np


def _report_module():
    path = Path(__file__).with_name("wrapup_report.py")
    spec = importlib.util.spec_from_file_location("wrapup_report", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv=None) -> int:
    report = _report_module()
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--rerun", required=True, help="results_per_split.csv or runs:/<id>")
    p.add_argument("--control", required=True, help="the 2026-12-04 run: a csv or runs:/<id>")
    p.add_argument("--cache", default="/tmp/wrapup-runs")
    args = p.parse_args(argv)
    cache = Path(args.cache)
    rerun = report.read_run(args.rerun, cache)
    control = report.read_run(args.control, cache)
    want = control[control["dataset"].isin(set(rerun["dataset"]))]
    merged = want.merge(rerun, on=["dataset", "fold"], how="left", suffixes=("", "_rerun"))
    missing = merged["metric_error_rerun"].isna()
    diff = (merged["metric_error_rerun"] - merged["metric_error"]).abs()
    equal = merged["metric_error_rerun"] == merged["metric_error"]
    for dataset, part in merged.groupby("dataset"):
        d = diff[part.index]
        print(
            f"{dataset}: {int(equal[part.index].sum())} of {len(part)} splits equal"
            f" bit for bit, largest difference {np.nanmax(d.to_numpy()):.3g}"
        )
    print(
        f"total: {int(equal.sum())} of {len(merged)} splits equal, {int(missing.sum())} missing,"
        f" largest difference {np.nanmax(diff.to_numpy()):.3g}"
    )
    return 0 if equal.all() else 1


if __name__ == "__main__":
    sys.exit(main())
