"""Paired comparison of BeyondArena runs on the large tables: each arm's per-split errors and times
against a control run on the same splits (`tabsil_train.benchmarks.tabular.paired`: per dataset
the ratio of split-mean errors, G = their geometric mean over datasets with a bootstrap 95%
interval and the Wilcoxon p), overall and by group (training rows, split type, problem type), and
the fit + predict seconds of the splits.

A run is a local `results_per_split.csv` or an MLflow run (`runs:/<run_id>`: its
`eval/beyondarena/results_per_split.csv`). A run made with `--datasets` imputes the other
datasets; only splits that ran in every run are compared, and the report names the splits left
out (a dataset that ran in one run and not in another is an error, as is a failed split).

    DATABRICKS_CONFIG_PROFILE=e2-demo-field-eng MLFLOW_TRACKING_URI=databricks \\
    uv run --package tabsil-train python training/scripts/large_tables/paired_large.py \\
        --tasks ~/.cache/tabsil-bench/beyondarena/art/beyondarena/tasks.csv \\
        --control ~/.cache/tabsil-bench/beyondarena/art/beyondarena/results_per_split.csv \\
        --arm cap50k=runs:/<id> --arm cap10k=runs:/<id> --out-dir /tmp/large-paired
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from tabsil_train.benchmarks.tabular import paired

ARTIFACT = "eval/beyondarena/results_per_split.csv"
GROUPS = ("size", "split_type", "problem_type")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--tasks", required=True, help="a BeyondArena run's tasks.csv (dataset sizes)")
    p.add_argument("--control", required=True, help="results_per_split.csv or runs:/<id>")
    p.add_argument("--arm", action="append", required=True, help="name=results file or runs:/<id>")
    p.add_argument("--min-train-rows", type=int, default=100_000)
    p.add_argument("--datasets", help="comma-separated: only these datasets")
    p.add_argument("--out-dir", required=True)
    return p.parse_args(argv)


def read_run(source: str) -> pd.DataFrame:
    """A run's per-split rows (dataset, fold, metric_error, times, imputed). Several sources joined
    with `+` are one run: the splits each ran (a rerun of the splits that failed in the first);
    a split that ran in more than one is an error."""
    if "+" in source:
        parts = [ran(read_run(part)) for part in source.split("+")]
        both = pd.concat(parts, ignore_index=True)
        dup = both.duplicated(["dataset", "fold"], keep=False)
        if dup.any():
            names = sorted(set(both.loc[dup, "dataset"]))
            raise ValueError(f"splits that ran in more than one of {source}: {names}")
        return both
    if source.startswith("runs:/"):
        import mlflow

        run_id = source.removeprefix("runs:/").split("/")[0]
        with tempfile.TemporaryDirectory() as tmp:
            path = mlflow.artifacts.download_artifacts(
                run_id=run_id, artifact_path=ARTIFACT, dst_path=tmp
            )
            return pd.read_csv(path)
    return pd.read_csv(Path(source).expanduser())


def ran(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[~frame["imputed"].astype(bool)]


def dataset_table(tasks: pd.DataFrame) -> pd.DataFrame:
    g = tasks.groupby("dataset")
    out = pd.DataFrame(
        {
            "train_rows": g["max_train_rows"].max(),
            "split_type": g["task_type"].first(),
            "problem_type": g["problem_type"].first(),
        }
    )
    out["size"] = pd.cut(
        out["train_rows"],
        [0, 100_000, 200_000, 500_000, 2_000_000],
        labels=["<100K", "100K-200K", "200K-500K", "500K-1M"],
        right=False,
    ).astype(str)
    return out


def splits_of(frame: pd.DataFrame) -> pd.DataFrame:
    """`paired`'s split frame (dataset, split, problem_type, error) of the rows that ran."""
    out = ran(frame).rename(columns={"fold": "split", "metric_error": "error"})
    return out[["dataset", "split", "problem_type", "error"]]


def compare(control: pd.DataFrame, arm: pd.DataFrame, datasets: pd.DataFrame) -> dict:
    keys = ["dataset", "fold"]
    c, a = ran(control).set_index(keys), ran(arm).set_index(keys)
    shared = c.index.intersection(a.index)
    c_sets = set(c.index.get_level_values(0))
    a_sets = set(a.index.get_level_values(0))
    partial = sorted(
        d for d in c_sets & a_sets
        if set(c.loc[d].index) != set(a.loc[d].index)
    )  # fmt: skip
    if partial:
        raise ValueError(f"datasets with different splits in the two runs: {partial}")
    c_rows = c.loc[shared].reset_index()
    a_rows = a.loc[shared].reset_index()
    ratios = paired.dataset_ratios(splits_of(c_rows), splits_of(a_rows))
    ratios = ratios.join(datasets, on="dataset", rsuffix="_meta")
    out = {"all": paired.summarize(ratios)}
    for group in GROUPS:
        for value, part in ratios.groupby(group):
            out[f"{group}={value}"] = paired.summarize(part)
    seconds = {}
    for label, rows in (("control", c_rows), ("arm", a_rows)):
        seconds[label] = {
            "fit_s": float(rows["time_train_s"].sum()),
            "predict_s": float(rows["time_infer_s"].sum()),
        }
    per_dataset = ratios[["dataset", "problem_type", "splits", "error_a", "error_b", "ratio",
                          "train_rows", "split_type", "size"]]  # fmt: skip
    times = (
        pd.DataFrame(
            {
                "control_s": c_rows.groupby("dataset")[["time_train_s", "time_infer_s"]]
                .sum()
                .sum(axis=1),
                "arm_s": a_rows.groupby("dataset")[["time_train_s", "time_infer_s"]]
                .sum()
                .sum(axis=1),
            }
        )
        .reset_index()
        .rename(columns={"index": "dataset"})
    )
    per_dataset = per_dataset.merge(times, on="dataset", how="left")
    return {
        "summary": out,
        "seconds": seconds,
        "per_dataset": per_dataset,
        "only_control": sorted(c_sets - a_sets),
        "only_arm": sorted(a_sets - c_sets),
    }


def fmt(s: dict) -> str:
    if s.get("G") is None:
        return "-"
    return (f"{s['G']:.4f} ({s['ci_low']:.4f}-{s['ci_high']:.4f}), {s['better']}/{s['worse']},"
            f" p {s['wilcoxon_p']:.2g}, n {s['datasets']}")  # fmt: skip


def main(argv=None) -> None:
    args = parse_args(argv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tasks = pd.read_csv(Path(args.tasks).expanduser())
    datasets = dataset_table(tasks)
    keep = datasets.index[datasets["train_rows"] >= args.min_train_rows]
    if args.datasets:
        keep = keep.intersection(args.datasets.split(","))
    control = read_run(args.control)
    control = control[control["dataset"].isin(keep)]
    lines = ["# Paired large-table comparison", "", f"Control: `{args.control}`", ""]
    report = {}
    for spec in args.arm:
        name, source = spec.split("=", 1)
        arm = read_run(source)
        arm = arm[arm["dataset"].isin(keep)]
        result = compare(control, arm, datasets)
        result["per_dataset"].to_csv(out / f"{name}_per_dataset.csv", index=False)
        report[name] = {k: v for k, v in result.items() if k != "per_dataset"}
        sec = result["seconds"]
        lines += [f"## {name} (`{source}`)", ""]
        lines += [f"- {label}: {fmt(s)}" for label, s in result["summary"].items()]
        lines.append(
            f"- seconds (fit + predict, shared splits): control {sec['control']['fit_s']:.0f} +"
            f" {sec['control']['predict_s']:.0f}, arm {sec['arm']['fit_s']:.0f} +"
            f" {sec['arm']['predict_s']:.0f}"
        )
        if result["only_control"]:
            lines.append(f"- not run in the arm: {', '.join(result['only_control'])}")
        lines.append("")
        table = result["per_dataset"].sort_values("train_rows")
        lines += ["| dataset | rows | split | type | ratio | control s | arm s |",
                  "|---|---|---|---|---|---|---|"]  # fmt: skip
        for _, r in table.iterrows():
            lines.append(
                f"| {r['dataset'].rsplit('-', 1)[0]} | {int(r['train_rows'])} | {r['split_type']}"
                f" | {r['problem_type']} | {r['ratio']:.4f} | {r['control_s']:.0f} |"
                f" {r['arm_s']:.0f} |"
            )
        lines.append("")
    # one ratio column per arm (datasets in every arm's comparison)
    wide = None
    for name in report:
        part = pd.read_csv(out / f"{name}_per_dataset.csv")[["dataset", "ratio"]]
        part = part.rename(columns={"ratio": name})
        wide = part if wide is None else wide.merge(part, on="dataset", how="outer")
    if wide is not None and len(report) > 1:
        wide = wide.merge(datasets, left_on="dataset", right_index=True, how="left")
        wide = wide.sort_values(["problem_type", "train_rows"])
        wide.to_csv(out / "paired_large_wide.csv", index=False)
        names = list(report)
        lines += ["## Ratios by arm (error over the control's)", "",
                  "| dataset | rows | type | " + " | ".join(names) + " |",
                  "|---|---|---|" + "---|" * len(names)]  # fmt: skip
        for _, r in wide.iterrows():
            cells = ["-" if pd.isna(r[n]) else f"{r[n]:.3f}" for n in names]
            lines.append(
                f"| {r['dataset'].rsplit('-', 1)[0]} | {int(r['train_rows'])} |"
                f" {r['problem_type']} | " + " | ".join(cells) + " |"
            )
        lines.append("")
    (out / "paired_large.md").write_text("\n".join(lines) + "\n")
    (out / "paired_large.json").write_text(json.dumps(report, indent=1, default=float))
    print("\n".join(lines))


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
