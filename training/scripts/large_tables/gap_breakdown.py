"""Where TabSil is behind on BeyondArena's large tables, from result files that already exist (no
GPU, no model): TabSil's per-split errors of one BeyondArena run (`training/scripts/eval.py --suite
beyondarena`, its `results_per_split.csv` and `tasks.csv`) against the per-split errors of the
methods `tabarena` downloads into `~/.cache/tabarena/artifacts` (`hpo_results.parquet`: the
leaderboard's "(default)" and "(tuned + ensemble)" entries).

Per split the error ratio is TabSil's `metric_error` over the reference's (TabArena's error: 1 - ROC
AUC for binary, log loss for multiclass, RMSE for regression; above 1 means TabSil is worse). A
dataset's ratio is the geometric mean over its splits, and a group's G the geometric mean over its
datasets, with a 95% bootstrap interval over the datasets and the count of datasets where TabSil
is ahead. Groups: training rows, split type, column kinds (text, high-cardinality categorical,
datetime), problem type and feature count.

    uv run --no-project --with pandas --with pyarrow python -I \
        training/scripts/large_tables/gap_breakdown.py \
        --run-dir ~/.cache/tabsil-bench/beyondarena/art/beyondarena \
        --artifacts ~/.cache/tabarena/artifacts --out-dir /tmp/large-tables/gap

Writes `per_split.csv` (TabSil and each reference per split, with times), `per_dataset.csv` (log
ratios per dataset and reference, the dataset's attributes, TabSil's rank in the pool and the best
method), `groups.csv` and `gap_breakdown.md`.
"""

from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd

# leaderboard name -> method name in `hpo_results.parquet`
REFERENCES = {
    "TabPFN-3.5": "TA-TABPFN-3.5 (default)",
    "TabPFN-3.5-Fast": "TA-TABPFN-3.5-FAST (default)",
    "Kumo-Tabular": "TA-KUMO-TABULAR (default)",
    "Kumo-Tabular-M": "TA-KUMO-TABULAR-MEDIUM (default)",
    "Kumo-Tabular-S": "TA-KUMO-TABULAR-SMALL (default)",
    "Causilo 1.0": "TA-CAUSILO (default)",
    "TabICLv2": "TA-TABICLv2 (default)",
    "TabPFN-3": "TA-TABPFN-3 (default)",
    "LimiX-2": "TA-LIMIX-2 (default)",
    "TabFM": "TA-TABFM (default)",
    "RealMLP (t+e)": "TA-REALMLP (tuned + ensemble)",
    "RealMLP": "TA-REALMLP (default)",
    "CatBoost (t+e)": "CAT (tuned + ensemble)",
    "CatBoost": "CAT (default)",
    "LightGBM (t+e)": "GBM (tuned + ensemble)",
    "XGBoost (t+e)": "XGB (tuned + ensemble)",
    "XGBoost": "XGB (default)",
    "TabM (t+e)": "TA-TABM (tuned + ensemble)",
}
# the references of the summary tables (the rest are in the CSV files)
MAIN = ("TabPFN-3.5", "Kumo-Tabular", "Kumo-Tabular-M", "RealMLP (t+e)", "CatBoost (t+e)",
        "CatBoost", "Causilo 1.0")  # fmt: skip


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--run-dir", required=True, help="eval.py's <out-dir>/beyondarena folder")
    p.add_argument("--artifacts", default=os.path.expanduser("~/.cache/tabarena/artifacts"))
    p.add_argument("--min-train-rows", type=int, default=100_000)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--bootstrap", type=int, default=10_000)
    return p.parse_args(argv)


def load_references(artifacts: str, methods: dict[str, str]) -> pd.DataFrame:
    """Per-split errors and times of `methods` from every BeyondArena artifact (one row per
    dataset, fold, method; the leaderboard name in `name`)."""
    wanted = {v: k for k, v in methods.items()}
    frames = []
    pattern = os.path.join(artifacts, "beyond*", "methods", "*", "results", "hpo_results.parquet")
    for path in sorted(glob.glob(pattern)):
        cols = ["dataset", "fold", "method", "metric_error", "time_train_s", "time_infer_s"]
        d = pd.read_parquet(path, columns=cols)
        d = d[d["method"].isin(wanted)]
        if len(d):
            frames.append(d.assign(name=d["method"].map(wanted)))
    refs = pd.concat(frames, ignore_index=True)
    dup = refs.duplicated(["dataset", "fold", "name"])
    if dup.any():  # the same method in two artifacts: keep the first (sorted by artifact date)
        refs = refs[~dup]
    return refs


def dataset_table(tasks: pd.DataFrame) -> pd.DataFrame:
    """One row per dataset: its attributes from the run's `tasks.csv`."""
    g = tasks.groupby("dataset")
    out = pd.DataFrame(
        {
            "train_rows": g["max_train_rows"].max(),
            "splits": g.size(),
            "features": g["n_features"].max(),
            "columns_after_prep": g["num_cols_after_preprocessing"].max(),
            "split_type": g["task_type"].first(),
            "problem_type": g["problem_type"].first(),
            "classes": g["n_classes"].max(),
            "text_cols": g["num_text_cols"].max(),
            "high_card_cols": g["num_high_cardinality_cats"].max(),
            "datetime": g["has_datetime"].max().astype(bool),
            "categorical": g["has_categorical"].max().astype(bool),
            "imbalance": g["target_imbalance_ratio"].max(),
            "skip_reason": g["skip_reason"].first(),
        }
    )
    out["size"] = pd.cut(
        out["train_rows"],
        [0, 2_000, 10_000, 100_000, 200_000, 500_000, 2_000_000],
        labels=["<2K", "2K-10K", "10K-100K", "100K-200K", "200K-500K", "500K-1M"],
        right=False,
    )
    out["columns"] = np.select(
        [out["text_cols"] > 0, out["high_card_cols"] > 0], ["text", "high-card"], "plain"
    )
    out["features_bin"] = pd.cut(
        out["features"], [0, 20, 100, 500, 100_000], labels=["<=20", "21-100", "101-500", ">500"]
    )
    return out


def bootstrap_g(values: np.ndarray, n: int, seed: int = 0) -> tuple[float, float, float]:
    """Geometric mean of exp(values) and a 95% percentile bootstrap interval over the values."""
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return (np.nan, np.nan, np.nan)
    g = float(np.exp(values.mean()))
    if len(values) == 1:
        return (g, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (n, len(values)))].mean(1)
    lo, hi = np.exp(np.quantile(means, [0.025, 0.975]))
    return (g, float(lo), float(hi))


def main(argv=None) -> None:
    args = parse_args(argv)
    run = Path(args.run_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tasks = pd.read_csv(run / "tasks.csv")
    ours = pd.read_csv(run / "results_per_split.csv")
    ours = ours[~ours["imputed"].astype(bool)]
    datasets = dataset_table(tasks)
    big = datasets[datasets["train_rows"] >= args.min_train_rows]

    # per split: TabSil and every reference on the run's splits (fold = split index)
    core = tasks[["dataset", "split"]].rename(columns={"split": "fold"})
    refs = load_references(args.artifacts, REFERENCES)
    refs = refs.merge(core, on=["dataset", "fold"])
    wide_err = refs.pivot_table(index=["dataset", "fold"], columns="name", values="metric_error")
    wide_inf = refs.pivot_table(index=["dataset", "fold"], columns="name", values="time_infer_s")
    mine = ours.set_index(["dataset", "fold"])[["metric_error", "time_train_s", "time_infer_s"]]
    per_split = mine.rename(columns=lambda c: f"tabsil_{c}").join(wide_err, how="left")
    per_split = per_split.join(wide_inf.add_prefix("infer_s_"), how="left")
    per_split = per_split.reset_index()
    per_split["train_rows"] = per_split["dataset"].map(datasets["train_rows"])
    per_split.to_csv(out / "per_split.csv", index=False)

    # per dataset: mean log ratio over its splits, per reference
    names = [n for n in REFERENCES if n in wide_err.columns]
    logs = {}
    for name in names:
        a, b = per_split["tabsil_metric_error"], per_split[name]
        ok = (a > 0) & (b > 0)
        logs[name] = np.log(a[ok] / b[ok]).groupby(per_split.loc[ok, "dataset"]).mean()
    per_dataset = datasets.join(pd.DataFrame(logs).add_prefix("log_"), how="left")

    # TabSil's rank among the pool on each split (1 = best), and the best method of the dataset
    pool = per_split.set_index(["dataset", "fold"])[["tabsil_metric_error", *names]]
    ranks = pool.rank(axis=1, method="average")["tabsil_metric_error"]
    per_dataset["tabsil_rank"] = ranks.groupby("dataset").mean()
    per_dataset["pool_size"] = pool.notna().sum(axis=1).groupby("dataset").mean()
    mean_err = pool.groupby("dataset").mean()
    per_dataset["best"] = mean_err[names].idxmin(axis=1)
    per_dataset["best_ratio"] = mean_err["tabsil_metric_error"] / mean_err[names].min(axis=1)
    per_dataset["tabsil_predict_s"] = mine["time_infer_s"].groupby("dataset").mean()
    per_dataset["tabsil_fit_s"] = mine["time_train_s"].groupby("dataset").mean()
    per_dataset.to_csv(out / "per_dataset.csv")
    big = per_dataset.loc[big.index]

    # groups over the large datasets (and, for contrast, the size buckets over all datasets)
    rows = []

    def add(label: str, value: str, frame: pd.DataFrame) -> None:
        for name in names:
            v = frame[f"log_{name}"].dropna().to_numpy()
            g, lo, hi = bootstrap_g(v, args.bootstrap)
            rows.append(
                {"group": label, "value": value, "reference": name, "datasets": len(v),
                 "G": g, "lo": lo, "hi": hi, "ahead": int((v < 0).sum()),
                 "median": float(np.exp(np.median(v))) if len(v) else np.nan}
            )  # fmt: skip

    has = big["skip_reason"].isna()
    add("all >= min rows", "all", big[has])
    for col in ("size", "split_type", "columns", "problem_type", "features_bin"):
        for value, frame in big[has].groupby(col, observed=True):
            add(col, str(value), frame)
    add("datetime column", "yes", big[has & big["datetime"]])
    add("datetime column", "no", big[has & ~big["datetime"]])
    plain = has & (big["text_cols"] == 0) & ~big["datetime"]
    add("no text, no datetime", "yes", big[plain])
    add("no text", "yes", big[has & (big["text_cols"] == 0)])
    for value, frame in per_dataset[per_dataset["skip_reason"].isna()].groupby(
        "size", observed=True
    ):
        add("size (all datasets)", str(value), frame)
    groups = pd.DataFrame(rows)
    groups.to_csv(out / "groups.csv", index=False)

    # markdown summary
    lines = [f"# Gap breakdown: datasets with at least {args.min_train_rows:,} training rows", ""]
    lines.append(
        f"Run `{run}`: {len(big)} datasets, {int(big['splits'].sum())} splits; skipped:"
        f" {', '.join(big.index[~has]) or 'none'}."
    )
    lines.append("")
    lines.append(
        "G = geometric mean over datasets of TabSil's error / the reference's (>1: TabSil"
        " worse), 95% bootstrap interval over datasets, datasets where TabSil is ahead."
    )
    for label in groups["group"].unique():
        part = groups[(groups["group"] == label) & groups["reference"].isin(MAIN)]
        lines += ["", f"## {label}", "", "| value | datasets | " + " | ".join(MAIN) + " |"]
        lines.append("|---|---|" + "---|" * len(MAIN))
        for value, sub in part.groupby("value", sort=False):
            cells = []
            for name in MAIN:
                r = sub[sub["reference"] == name]
                if not len(r):
                    cells.append("-")
                    continue
                r = r.iloc[0]
                ci = "" if np.isnan(r["lo"]) else f" ({r['lo']:.3f}-{r['hi']:.3f})"
                cells.append(f"{r['G']:.3f}{ci}, {r['ahead']}/{r['datasets']}")
            lines.append(f"| {value} | {int(sub['datasets'].max())} | " + " | ".join(cells) + " |")
    lines += ["", "## Per dataset (large)", ""]
    cols = ["train_rows", "splits", "features", "split_type", "problem_type", "text_cols",
            "high_card_cols", "datetime"]  # fmt: skip
    show = per_dataset.loc[big.index].sort_values("train_rows")
    head = "| dataset | " + " | ".join(cols) + " | vs TabPFN-3.5 | vs Kumo | rank | best (ratio) |"
    lines += [head, "|" + "---|" * (len(cols) + 5)]
    for d, r in show.iterrows():

        def ratio(name, r=r):
            v = r.get(f"log_{name}")
            return "-" if v is None or pd.isna(v) else f"{np.exp(v):.3f}"

        rank = "-" if pd.isna(r["tabsil_rank"]) else f"{r['tabsil_rank']:.1f}/{r['pool_size']:.0f}"
        best = "-" if pd.isna(r["best_ratio"]) else f"{r['best']} ({r['best_ratio']:.3f})"
        lines.append(
            f"| {d.split('-')[0]} | "
            + " | ".join(str(r[c]) for c in cols)
            + f" | {ratio('TabPFN-3.5')} | {ratio('Kumo-Tabular')} | {rank} | {best} |"
        )
    (out / "gap_breakdown.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
