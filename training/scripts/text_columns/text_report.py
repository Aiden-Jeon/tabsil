"""Report of the text columns research (`training/docs/text-columns-research.md`): each arm's
error against the control on the same splits, and against reference methods' BeyondArena results.

Every comparison is `tabsil_train.benchmarks.tabular.paired`'s: per dataset, the ratio of the
split-mean errors (TabArena's `metric_error`), and over datasets their geometric mean G with a
bootstrap 95% CI (datasets resampled), the Wilcoxon p and the datasets better and worse. The
references are the per-split results TabArena ships for its methods (`model_results.parquet` of
`~/.cache/tabarena/artifacts/beyondarena-*`, downloaded by any BeyondArena run), on the arm's
splits.

An arm is a local `results_per_split.csv` of `eval.py --suite beyondarena --datasets ...`; only
the datasets given with `--datasets` (a file with one name per line) are read, and a split of
them without a result (imputed) stops the report. `--legacy` adds the per-split log-ratio mean of
the supervisor's comparison of 2026-12-05 (the mean over a dataset's splits of ln(error ratio),
then the mean over datasets), so its numbers can be matched.

    uv run --package tabsil-train python training/scripts/text_columns/text_report.py \\
      --arm control=out/control/results_per_split.csv --arm tfidf=out/tfidf/results_per_split.csv \\
      --control control --datasets training/scripts/text_columns/datasets_small.txt --out-dir rep
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tabsil_train.benchmarks.tabular import paired

POOL = "~/.cache/tabarena/artifacts/beyondarena-*/methods/*/results/model_results.parquet"
# reference methods: report name -> the method folder in the TabArena artifacts
REFERENCES = {"TabPFN-3.5": "TA-TabPFN-3.5", "Kumo-Tabular": "TA-Kumo-Tabular"}


def load_arm(path: str | Path, datasets: list[str]) -> pd.DataFrame:
    """One arm's per-split errors on `datasets` (`paired.COLUMNS`); every dataset must be there."""
    frame = pd.read_csv(path)
    frame = frame[frame["dataset"].isin(datasets)]
    missing = sorted(set(datasets) - set(frame["dataset"]))
    if missing:
        raise ValueError(f"{path}: no results for {missing}")
    return paired.splits_frame(frame, str(path))


def load_reference(pattern: str, folder: str) -> pd.DataFrame:
    """A reference method's per-split errors (`paired.COLUMNS`) from the TabArena artifacts: the
    method folder `folder`, one row per (dataset, split) (the mean if it appears twice)."""
    paths = [p for p in glob.glob(str(Path(pattern).expanduser())) if f"/methods/{folder}/" in p]
    if not paths:
        raise FileNotFoundError(f"no TabArena results for {folder} under {pattern}")
    frame = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    frame = (
        frame.groupby(["dataset", "fold"])
        .agg(metric_error=("metric_error", "mean"), problem_type=("problem_type", "first"))
        .reset_index()
    )
    return paired.splits_frame(frame, folder)


def on_splits(reference: pd.DataFrame, arm: pd.DataFrame) -> pd.DataFrame:
    """The reference's rows on the arm's (dataset, split) pairs; all of them must be there."""
    keys = ["dataset", "split"]
    out = arm[keys].merge(reference, on=keys, how="left")
    if out["error"].isna().any():
        lost = out[out["error"].isna()][keys].to_numpy().tolist()
        raise ValueError(f"the reference has no result on {lost[:5]}")
    return out[paired.COLUMNS]


def legacy_ratio(a: pd.DataFrame, b: pd.DataFrame) -> pd.Series:
    """Per dataset, the mean over splits of ln(error_b / error_a) (the supervisor's comparison)."""
    m = a.merge(b, on=["dataset", "split"], suffixes=("_a", "_b"))
    m = m[(m["error_a"] > 0) & (m["error_b"] > 0)]
    return np.log(m["error_b"] / m["error_a"]).groupby(m["dataset"]).mean()


def compare_all(
    arms: dict[str, pd.DataFrame],
    control: str,
    references: dict[str, pd.DataFrame],
    legacy: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """(per-dataset table, summary). For each arm: `<arm>/<control>` (not for the control itself)
    and `<arm>/<reference>` ratios per dataset, and their `paired.summarize` statistics."""
    base = arms[control]
    table = None
    summary: dict = {}
    for name, frame in arms.items():
        pairs = {} if name == control else {control: base}
        pairs.update({ref: on_splits(r, frame) for ref, r in references.items()})
        for other, against in pairs.items():
            ratios = paired.dataset_ratios(against, frame)
            col = f"{name}/{other}"
            summary[col] = paired.summarize(ratios)
            part = ratios[["dataset", "problem_type", "splits", "ratio"]].rename(
                columns={"ratio": col}
            )
            if legacy:
                lr = legacy_ratio(against, frame)
                summary[col]["G_legacy"] = float(np.exp(lr.mean()))
            table = (
                part
                if table is None
                else table.merge(part, on=["dataset", "problem_type", "splits"])
            )
    return table, summary


def format_summary(summary: dict) -> str:
    lines = ["| comparison | G | 95% CI | better / worse | Wilcoxon p |", "|---|---|---|---|---|"]
    for col, s in summary.items():
        legacy = f" (legacy {s['G_legacy']:.3f})" if "G_legacy" in s else ""
        lines.append(
            f"| {col} | {s['G']:.3f}{legacy} | {s['ci_low']:.3f} to {s['ci_high']:.3f} | "
            f"{s['better']} / {s['worse']} of {s['datasets']} | {s['wilcoxon_p']:.3g} |"
        )
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arm", action="append", required=True, help="name=results_per_split.csv")
    parser.add_argument("--control", required=True, help="the arm the others are compared to")
    parser.add_argument("--datasets", required=True, help="file with one dataset name per line")
    parser.add_argument("--pool", default=POOL, help="glob of the TabArena per-split results")
    parser.add_argument("--no-references", action="store_true")
    parser.add_argument("--legacy", action="store_true")
    parser.add_argument("--out-dir", required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    datasets = [d.strip() for d in Path(args.datasets).read_text().splitlines() if d.strip()]
    arms = {}
    for spec in args.arm:
        name, path = spec.split("=", 1)
        arms[name] = load_arm(path, datasets)
    if args.control not in arms:
        raise SystemExit(f"--control {args.control} is not an --arm")
    references = (
        {}
        if args.no_references
        else {name: load_reference(args.pool, folder) for name, folder in REFERENCES.items()}
    )
    table, summary = compare_all(arms, args.control, references, legacy=args.legacy)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "per_dataset.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    text = format_summary(summary)
    (out / "summary.md").write_text(text + "\n")
    print(text)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
