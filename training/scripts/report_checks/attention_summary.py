"""Summary of the attention statistics that `eval.py --attention-stats` records (section 8.3.8 of
the technical report): per run, how many keys the row ICL heads attend to.

A run's file (`eval/attention_<suite>.jsonl` of its MLflow run, or a local copy) has one line per
prediction forward, member, row ICL layer and query head: the effective number of keys
n_eff = 1 / sum_i w_i^2 of the first test rows (median, 10% and 90% quantiles over those rows),
the entropy of the weights and the key count. This script prints, per run and per table (told
apart by the training rows the fit got):

- the share n_eff / n by groups of layers (the median over heads, members and fits),
- the share of heads that attend to fewer than 10 keys, and to more than half of the keys.

    DATABRICKS_CONFIG_PROFILE=<profile> MLFLOW_TRACKING_URI=databricks \\
    uv run --package tabsil-train python training/scripts/report_checks/attention_summary.py \\
        ctx200k=runs:/<run id> ctx50k=runs:/<run id> --out-dir /tmp/attention
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ARTIFACT = "eval/attention_beyondarena.jsonl"
LAYER_GROUPS = ((0, 0), (1, 5), (6, 11), (12, 17), (18, 23))


def load(source: str, out_dir: Path) -> pd.DataFrame:
    if source.startswith("runs:/"):
        import mlflow

        path = mlflow.artifacts.download_artifacts(
            f"{source}/{ARTIFACT}", dst_path=str(out_dir / source.removeprefix("runs:/"))
        )
    else:
        path = source
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, pool: bool = False) -> pd.DataFrame:
    """One row per table (training rows of the fit) and layer group; with `pool`, one row per
    layer group over all tables of the run (`train_rows` 0)."""
    df = df.assign(share=df.neff_median / df.n_keys)
    if pool:
        df = df.assign(train_rows=0)
    out = []
    for (train_rows, n_keys), table in df.groupby(["train_rows", "n_keys"]):
        for lo, hi in LAYER_GROUPS:
            part = table[(table.layer >= lo) & (table.layer <= hi)]
            if part.empty:
                continue
            out.append(
                {
                    "train_rows": int(train_rows),
                    "n_keys": int(n_keys),
                    "layers": f"{lo}" if lo == hi else f"{lo}-{hi}",
                    "lines": len(part),
                    "median n_eff": float(part.neff_median.median()),
                    "median n_eff / n": float(part.share.median()),
                    "heads below 10 keys": float((part.neff_median < 10).mean()),
                    "heads above n / 2": float((part.share > 0.5).mean()),
                    "geo-mean n_eff": float(np.exp(part.log_neff_mean.mean())),
                }
            )
    return pd.DataFrame(out)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("runs", nargs="+", help="name=runs:/<id> or name=<local jsonl>")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--pool", action="store_true", help="one row per layer group over all tables")
    p.add_argument(
        "--train-rows", help="only the fits with these training row counts (comma-separated)"
    )
    args = p.parse_args(argv)
    keep = None if args.train_rows is None else {int(v) for v in args.train_rows.split(",")}
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = []
    for item in args.runs:
        name, _, source = item.partition("=")
        df = load(source, out_dir)
        if keep is not None:
            df = df[df.train_rows.isin(keep)]
        table = summarize(df, pool=args.pool)
        table.insert(0, "run", name)
        tables.append(table)
    result = pd.concat(tables, ignore_index=True)
    result.to_csv(out_dir / "attention_summary.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 500):
        print(result.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
