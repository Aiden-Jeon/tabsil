"""The measurements of the 1.5 weakness wrap-up (`training/docs/weakness-research-1-5.md` section 2)
from finished BeyondArena runs: arms composed per dataset from the runs whose setting equals the
arm's there, their paired comparisons, and the per-split files `wrapup_elo.py` scores. No GPU, no
model: it reads `results_per_split.csv` files and the reference methods' results that `tabarena`
downloads.

Arms (`arm_source`): for each core2k dataset the 2026-12-04 run ran (the control), the source
whose setting is the arm's on that dataset. A dataset is *capped* when a context cap binds on it
(regression above 50,000 training rows, classification above 200,000: unit A's proposal) and
*text* when it has text columns (the run's `tasks.csv`, `num_text_cols`):

- `control`: the 2026-12-04 run (one shared random 200,000-row context, text as codes)
- `per_member`: unit A's proposal alone: capped datasets from unit A's per-member runs (50,000
  rows for regression, 200,000 for classification), the rest from the control
- `tfidf`: unit C's option alone: text datasets from unit C's `tfidf` runs, the rest from the
  control
- `combined`: both: capped text datasets from the wrap-up's run (`--combined`), capped ones
  without text as `per_member`, text ones below the caps as `tfidf`, the rest from the control
- `large_15` and `large_stage3` (measurement b, `--stage3`): the 22 datasets with at least
  100,000 training rows at 50,000 rows per member for both tasks, with the 1.5 weights (unit A's
  run) and with the stage-3 end weights

A source must have every control split of a dataset it is picked for, none imputed; anything
else stops the report. A source is a `results_per_split.csv` or `runs:/<run id>` (downloaded into
`--cache`), several joined with `+` (no split in two of them).

Comparisons use `tabsil_train.benchmarks.tabular.paired` (per dataset the ratio of split-mean
errors; G, its bootstrap 95% interval over datasets, better / worse counts), against the control,
between arms, and against TabPFN-3.5 and Kumo-Tabular (their per-split results in
`hpo_results.parquet` under `--artifacts`, on the same splits).

Writes to `--out-dir`: `arms/<arm>.csv` (an arm's every split, in a run's column layout),
`per_dataset.csv`, `report.json` and `report.md`.

    DATABRICKS_CONFIG_PROFILE=e2-demo-field-eng MLFLOW_TRACKING_URI=databricks \\
    uv run --package tabsil-train python training/scripts/weakness_wrapup/wrapup_report.py \\
      --tasks <12-04 run>/tasks.csv --combined runs:/<id> --stage3 runs:/<a>+runs:/<b> \\
      --artifacts ~/.cache/tabarena/artifacts --out-dir /tmp/wrapup-report
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from tabsil_train.benchmarks.tabular import paired

ARTIFACT = "eval/beyondarena/results_per_split.csv"
REGRESSION_CAP = 50_000
CLASSIFICATION_CAP = 200_000
LARGE_ROWS = 100_000

# Finished runs (MLflow experiment pfn-cookbook/tabsil); see the report for their jobs
CONTROL = "runs:/7cbe6fbc7aa84d82b9d7be36624673d6"  # 2026-12-04, shared 200K context
# unit A: per member 50,000 (the 22 large datasets, maps_router_eta_1m rerun, 5g_energy_consumption)
MEMBER_50K = (
    "runs:/243beda11bd1474c9fd8cc2685376291+runs:/c7bdfe9a65be45b18ee95f3fd2637c23"
    "+runs:/391737eed1f34581ab92786af569a01e"
)
# unit A: per member 200,000 (the 8 classification datasets above 200,000 rows)
MEMBER_200K = "runs:/90868364195e49d493bc39aee08253cd+runs:/a837805fdaf9472cad89a0861e8205f1"
# unit C: tfidf on the 11 smaller and the 5 large text datasets
TFIDF = "runs:/1b1d5e19a06f4a1d910d62e081573306+runs:/a3047196d3414379ab045f8784cb55e4"
# unit A: the 1.5 weights at 50,000 rows per member on the 22 large datasets (measurement b)
LARGE_15 = "runs:/243beda11bd1474c9fd8cc2685376291+runs:/c7bdfe9a65be45b18ee95f3fd2637c23"

REFERENCES = {"TabPFN-3.5": "TA-TABPFN-3.5 (default)", "Kumo-Tabular": "TA-KUMO-TABULAR (default)"}


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--tasks", required=True, help="the 2026-12-04 run's tasks.csv")
    p.add_argument("--control", default=CONTROL)
    p.add_argument("--member-50k", default=MEMBER_50K)
    p.add_argument("--member-200k", default=MEMBER_200K)
    p.add_argument("--tfidf", default=TFIDF)
    p.add_argument("--combined", help="the wrap-up run of both options on the capped text tables")
    p.add_argument("--large-15", default=LARGE_15)
    p.add_argument("--stage3", help="the stage-3 runs at 50,000 rows per member (measurement b)")
    p.add_argument("--artifacts", default=os.path.expanduser("~/.cache/tabarena/artifacts"))
    p.add_argument("--cache", default="/tmp/wrapup-runs", help="download folder for runs:/ sources")
    p.add_argument("--out-dir", required=True)
    return p.parse_args(argv)


def read_run(source: str, cache: Path) -> pd.DataFrame:
    """The splits a source ran (not imputed), with its own columns; `a+b` joins runs."""
    parts = []
    for part in source.split("+"):
        if part.startswith("runs:/"):
            run_id = part.removeprefix("runs:/").split("/")[0]
            path = cache / run_id / "results_per_split.csv"
            if not path.exists():
                import mlflow

                mlflow.artifacts.download_artifacts(
                    run_id=run_id, artifact_path=ARTIFACT, dst_path=str(cache / run_id)
                )
        else:
            path = Path(part)
        frame = pd.read_csv(path)
        parts.append(frame[~frame["imputed"].astype(bool)].assign(source=part))
    out = pd.concat(parts, ignore_index=True)
    dup = out.duplicated(["dataset", "fold"], keep=False)
    if dup.any():
        raise ValueError(f"{source}: splits in more than one part: {sorted(set(out[dup].dataset))}")
    return out


def datasets_table(tasks: pd.DataFrame) -> pd.DataFrame:
    """One row per dataset: training rows (its largest split), task, text columns, split type."""
    g = tasks.groupby("dataset").agg(
        rows=("max_train_rows", "max"),
        problem_type=("problem_type", "first"),
        text=("num_text_cols", "max"),
        split_type=("task_type", "first"),
        datetime=("has_datetime", "max"),
        high_cardinality=("num_high_cardinality_cats", "max"),
    )
    g["text"] = g["text"].fillna(0).astype(int) > 0
    g["datetime"] = g["datetime"].fillna(False).astype(bool)
    g["high_cardinality"] = g["high_cardinality"].fillna(0).astype(int) > 0
    regression = g["problem_type"] == "regression"
    g["capped"] = np.where(regression, g["rows"] > REGRESSION_CAP, g["rows"] > CLASSIFICATION_CAP)
    g["large"] = g["rows"] >= LARGE_ROWS
    return g


def arm_source(arm: str, d: pd.Series) -> str:
    """The source of dataset `d` in `arm` (module docstring)."""
    member = "member_50k" if d["problem_type"] == "regression" else "member_200k"
    if arm == "control":
        return "control"
    if arm == "per_member":
        return member if d["capped"] else "control"
    if arm == "tfidf":
        return "tfidf" if d["text"] else "control"
    if arm == "combined":
        if d["capped"] and d["text"]:
            return "combined"
        if d["capped"]:
            return member
        return "tfidf" if d["text"] else "control"
    if arm == "large_15":
        return "large_15" if d["large"] else "control"
    if arm == "large_stage3":
        return "stage3" if d["large"] else "control"
    raise ValueError(arm)


def compose(arm: str, control: pd.DataFrame, sources: dict, table: pd.DataFrame) -> pd.DataFrame:
    """The arm's splits: the control's, each dataset's rows from its source (module docstring)."""
    rows = []
    for dataset, want in control.groupby("dataset"):
        name = arm_source(arm, table.loc[dataset])
        frame = sources[name]
        have = frame[frame["dataset"] == dataset]
        if set(have["fold"]) != set(want["fold"]):
            raise ValueError(
                f"{arm}: {name} has splits {sorted(have['fold'])} of {dataset}, the control "
                f"{sorted(want['fold'])}"
            )
        rows.append(have.assign(arm_source=name))
    return pd.concat(rows, ignore_index=True)


def load_references(artifacts: str, control: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """{name: per-split frame} of each reference on the control's splits (as
    `large_tables/gap_breakdown.py`: the first artifact that has a method)."""
    out: dict[str, list] = {name: [] for name in REFERENCES}
    wanted = {v: k for k, v in REFERENCES.items()}
    pattern = os.path.join(artifacts, "beyond*", "methods", "*", "results", "hpo_results.parquet")
    for path in sorted(glob.glob(pattern)):
        cols = ["dataset", "fold", "method", "metric_error", "problem_type"]
        d = pd.read_parquet(path, columns=cols)
        d = d[d["method"].isin(wanted)]
        for method, part in d.groupby("method"):
            out[wanted[method]].append(part)
    keys = control[["dataset", "fold"]]
    refs = {}
    for name, parts in out.items():
        if not parts:
            raise ValueError(f"no results of {name} under {artifacts}")
        frame = pd.concat(parts, ignore_index=True).drop_duplicates(["dataset", "fold"])
        refs[name] = keys.merge(frame, on=["dataset", "fold"], how="left")
    return refs


def splits(frame: pd.DataFrame, datasets) -> pd.DataFrame:
    part = frame[frame["dataset"].isin(datasets)]
    return paired.splits_frame(part.assign(imputed=False), "arm")


def compare(a: pd.DataFrame, b: pd.DataFrame, datasets) -> dict:
    """b against a on `datasets`: the paired statistics and the per-dataset ratios."""
    ratios = paired.dataset_ratios(splits(a, datasets), splits(b, datasets))
    per = dict(zip(ratios.dataset, ratios.ratio, strict=True))
    return {**paired.summarize(ratios), "ratios": per}


def median_ratio(a: pd.DataFrame, b: pd.DataFrame, datasets) -> float:
    """The median over `datasets` of b's split-mean error over a's."""
    ratios = paired.dataset_ratios(splits(a, datasets), splits(b, datasets))
    return float(ratios["ratio"].median())


def times(frame: pd.DataFrame, datasets) -> dict:
    part = frame[frame["dataset"].isin(datasets)]
    return {
        "fit_s": float(part["time_train_s"].sum()),
        "predict_s": float(part["time_infer_s"].sum()),
    }


def groups(table: pd.DataFrame, ran: set) -> dict[str, list[str]]:
    t = table[table.index.isin(ran)]
    reg = t["problem_type"] == "regression"
    new = t["capped"] & t["text"]
    return {
        "changed by combined": sorted(t.index[t["capped"] | t["text"]]),
        "large (100K+ rows)": sorted(t.index[t["large"]]),
        "large regression": sorted(t.index[t["large"] & reg]),
        "large classification": sorted(t.index[t["large"] & ~reg]),
        "text": sorted(t.index[t["text"]]),
        "text, large": sorted(t.index[t["text"] & t["large"]]),
        "capped and text (new run)": sorted(t.index[new]),
        "capped, no text": sorted(t.index[t["capped"] & ~t["text"]]),
        "regression above 50K": sorted(t.index[t["capped"] & reg]),
        "classification above 200K": sorted(t.index[t["capped"] & ~reg]),
    }


def size_groups(table: pd.DataFrame, ran: set) -> dict[str, list[str]]:
    """The control's groups for section 4 of the report: temporal splits, datetime and
    high-cardinality columns, below and above 100,000 training rows, without text columns."""
    t = table[table.index.isin(ran) & ~table["text"]]
    small, temporal = ~t["large"], t["split_type"] == "temporal"
    return {
        "temporal, under 100K": sorted(t.index[temporal & small]),
        "temporal, 100K+": sorted(t.index[temporal & ~small]),
        "datetime column, under 100K": sorted(t.index[t["datetime"] & small]),
        "high-cardinality, under 100K": sorted(t.index[t["high_cardinality"] & small]),
        "high-cardinality, 100K+": sorted(t.index[t["high_cardinality"] & ~small]),
        "neither, under 100K": sorted(t.index[~t["datetime"] & ~t["high_cardinality"] & small]),
        "neither, 100K+": sorted(t.index[~t["datetime"] & ~t["high_cardinality"] & ~small]),
    }


def fmt(s: dict) -> str:
    if s.get("G") is None:
        return "n/a"
    return (
        f"{s['G']:.3f} ({s['ci_low']:.3f}-{s['ci_high']:.3f}), {s['better']} / {s['worse']}"
        f" of {s['datasets']}"
    )


def main(argv=None) -> None:
    args = parse_args(argv)
    cache, out = Path(args.cache), Path(args.out_dir)
    (out / "arms").mkdir(parents=True, exist_ok=True)
    table = datasets_table(pd.read_csv(args.tasks))
    named = {
        "control": args.control,
        "member_50k": args.member_50k,
        "member_200k": args.member_200k,
        "tfidf": args.tfidf,
        "large_15": args.large_15,
    }
    arms = ["control", "per_member", "tfidf"]
    if args.combined:
        named["combined"] = args.combined
        arms.append("combined")
    if args.stage3:
        named["stage3"] = args.stage3
        arms += ["large_15", "large_stage3"]
    sources = {k: read_run(v, cache) for k, v in named.items()}
    control = sources["control"]
    frames = {arm: compose(arm, control, sources, table) for arm in arms}
    for arm, frame in frames.items():
        arm_file = out / "arms" / f"{arm}.csv"
        frame.drop(columns=["source", "arm_source"]).to_csv(arm_file, index=False)

    ran = set(control["dataset"])
    grp = groups(table, ran)
    refs = load_references(args.artifacts, control)
    report: dict = {"sources": named, "groups": grp, "against_control": {}, "against_refs": {}}
    for arm in [a for a in arms if a not in ("control", "large_15", "large_stage3")]:
        report["against_control"][arm] = {
            g: compare(control, frames[arm], ds) for g, ds in grp.items() if ds
        }
    ref_groups = ("large (100K+ rows)", "text")
    for arm in [a for a in arms if a not in ("large_15", "large_stage3")]:
        report["against_refs"][arm] = {
            ref: {g: compare(refs[ref], frames[arm], grp[g]) for g in ref_groups}
            for ref in REFERENCES
        }
    # section 4: the control against the references by column kind and size (no text columns)
    report["control_by_kind"] = {
        ref: {
            g: {**compare(refs[ref], control, ds), "median": median_ratio(refs[ref], control, ds)}
            for g, ds in size_groups(table, ran).items()
            if ds
        }
        for ref in REFERENCES
    }
    if "combined" in frames:
        new = grp["capped and text (new run)"]
        report["interaction"] = {
            "combined vs per_member": compare(frames["per_member"], frames["combined"], new),
            "combined vs tfidf": compare(frames["tfidf"], frames["combined"], new),
        }
    if "large_stage3" in frames:
        report["stage3"] = {
            g: compare(frames["large_15"], frames["large_stage3"], grp[g])
            for g in ("large (100K+ rows)", "large regression", "large classification")
        }
        report["stage3_times"] = {
            arm: times(frames[arm], grp["large (100K+ rows)"])
            for arm in ("large_15", "large_stage3")
        }
    report["times"] = {
        arm: {g: times(frames[arm], grp[g]) for g in ("large (100K+ rows)", "text")}
        for arm in arms
        if arm not in ("large_15", "large_stage3")
    }

    # per dataset: every arm's split-mean error and its ratio to the control
    per = pd.DataFrame(
        {arm: f.groupby("dataset")["metric_error"].mean() for arm, f in frames.items()}
    )
    for ref, frame in refs.items():
        per[ref] = frame.groupby("dataset")["metric_error"].mean()
    per = table.join(per, how="inner")
    for arm in frames:
        if arm != "control":
            per[f"{arm}/control"] = per[arm] / per["control"]
    per.to_csv(out / "per_dataset.csv")
    (out / "report.json").write_text(json.dumps(report, indent=2, default=float))
    (out / "report.md").write_text(markdown(report))
    print(markdown(report))


def markdown(report: dict) -> str:
    lines = ["## Against the 2026-12-04 run (G, 95% interval, better / worse)", ""]
    arms = list(report["against_control"])
    lines += ["| Group | " + " | ".join(arms) + " |", "|---" * (len(arms) + 1) + "|"]
    for g in report["groups"]:
        cells = [fmt(report["against_control"][a][g]) if g in report["against_control"][a] else ""
                 for a in arms]  # fmt: skip
        lines.append(f"| {g} | " + " | ".join(cells) + " |")
    lines += ["", "## Against the references (TabSil arm / reference)", ""]
    for ref in REFERENCES:
        for g in ("large (100K+ rows)", "text"):
            cells = [
                f"{a} {fmt(report['against_refs'][a][ref][g])}" for a in report["against_refs"]
            ]
            lines.append(f"- {ref}, {g}: " + "; ".join(cells))
    lines += ["", "## The control against the references, without text columns", ""]
    for ref, by in report["control_by_kind"].items():
        for g, st in by.items():
            lines.append(f"- {ref}, {g}: {fmt(st)}, median {st['median']:.3f}")
    if "interaction" in report:
        lines += ["", "## Both options against each alone, on the capped text tables", ""]
        for k, s in report["interaction"].items():
            per = ", ".join(f"{d.rsplit('-', 1)[0]} {r:.3f}" for d, r in s["ratios"].items())
            lines.append(f"- {k}: {fmt(s)} ({per})")
    if "stage3" in report:
        lines += ["", "## Stage-3 weights against 1.5 at 50,000 rows per member", ""]
        for g, s in report["stage3"].items():
            lines.append(f"- {g}: {fmt(s)}")
        lines.append(f"- times: {report['stage3_times']}")
    lines += ["", "## Fit and predict seconds", ""]
    for arm, t in report["times"].items():
        lines.append(f"- {arm}: {t}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
