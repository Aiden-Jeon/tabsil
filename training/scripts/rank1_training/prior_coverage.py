"""Coverage of the training prior against real tables, on a CPU: the evidence for the two
hypotheses of `training/docs/rank1-training.md`. No model is run and no benchmark is scored.

What a run records for each table:

- **Target and class statistics, from train rows only, on both sides.** Prior tables: the
  table's first `n_train` rows. Development-suite tables: fold 0's outer-train rows.
  - regression: the largest |z| of the target (standardized with those rows, ddof 0, as
    inference does), its skewness and excess kurtosis, and the share of distinct values
  - classification: the class count and the share of the rarest class
- **`probe_ratio`, a diagnostic proxy of the near-deterministic-table filter.** It uses the
  estimator and the threshold of TabICL's `should_filter` (`tabicl.prior._dataset`): ExtraTrees
  with 25 trees of depth 6, bootstrap OOB predictions, `random_state` 1, the one-hot or numeric
  target, and the OOB RMSE over the RMSE of the mean, "near-deterministic" at 0.05 or below. The
  rows it is fitted on:
  - prior tables: at most `--probe-cap` rows (default 3,000), drawn by a seed-0 permutation from
    every row of the table, train and eval (`--probe-rows train`: the train rows only). The table
    is the one `GraphSCMPrior._one_dataset` returns: after DropInvalid, the dependence parts and
    CoverClasses' row order or the regression target transforms; before the realism parts and
    the missing values
  - development-suite tables: at most the cap of fold 0's outer-train rows (the same
    permutation), categorical columns as integer codes and missing values as the column median

**The proxy is not the filter of training.** `reject_trivial_prob` decides inside
`generator.filtered`, on the generator's raw table: every row (train and eval, up to 10,240 in
stage 2), in generation order, with no cap. Other rows or another row order change the probe's
bootstrap and can change its decision. The same estimator and threshold do not make the same
sample, input or decision.

`--delivered-trivial-predicate` (not run) is a third, post-hoc quantity.

- **What it computes.** It takes the tables the chosen prior's generator delivers, after that
  prior's own bounded filters. It leaves out invalid deliveries (TabICL's NaN tables, every target
  -100). On each of the others it evaluates the trivial check of the training probe alone. It
  reports the share on which that check is true, with every count it depends on.
- **What it does not see:**
  - the generator's internal attempts, rejections and its unprobed fallback after
    `FILTER_ATTEMPTS` tries;
  - the pipeline's later acceptance and redraws (DropInvalid, the target transforms);
  - the population of tables that training finally uses.
- **So it is no removal, redraw or cost rate of H1.** On H1's prior a delivery kept without the
  fallback should evaluate false under the same predicate, and a fallback delivery can be true; how
  often the fallback occurs is not measured. On the control prior it counts trivial deliveries, not
  the attempts H1 would spend. An operational removal rate needs a counter protocol across those
  stages, which is not implemented.

    PYTHONHASHSEED=0 uv run --frozen --package tabsil-train python \
      training/scripts/rank1_training/prior_coverage.py --stage 2 --tables 200 \
      --priors graph_scm_hicard_missing graph_scm_hicard_missing_tails \
      graph_scm_hicard_missing_nontrivial --out training/scripts/rank1_training/results

writes `prior_tables.csv`, `real_tables.csv` and `coverage_summary.json` to `--out`. Every run
also writes `provenance.json`: its argv, the row scopes, cap and permutation seed, where the probe
input is taken, the packages' distribution metadata and the versions and files of the modules the
main process imports. `--openml-census` writes only the class balance of
OpenML's binary datasets (`binary_census`, metadata, one API call). Set `PYTHONHASHSEED=0`: the
`tabicl` prior iterates over a set of strings. Generating hundreds of tables is remote work, not
laptop work (`training/docs/rank1-training.md` §7).
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

PROBE_CAP = 3_000
PERMUTATION_SEED = 0
TRIVIAL_RATIO = 0.05  # TabICL `trivial_dataset_threshold`, Kumo-Tabular's `should_drop`
FAR_SDS = (4.2, 5.0, 8.0)  # 4.2: the last inner border of the v1.2 regression borders
PRIOR_PROBE_INPUT = (
    "GraphSCMPrior._one_dataset: after DropInvalid, the dependence parts and CoverClasses' row"
    " order or the regression target transforms; before the realism parts and missing values"
)
ESTIMATOR = (
    "ExtraTreesRegressor(n_estimators=25, max_depth=6, bootstrap=True, oob_score=True,"
    " random_state=1); ratio = OOB RMSE / RMSE of the mean; near-deterministic at <= 0.05"
)


def target_stats(y: np.ndarray) -> dict:
    """Tail statistics of a regression target (train rows), standardized as inference does."""
    y = np.asarray(y, dtype=np.float64)
    y = y[np.isfinite(y)]
    z = (y - y.mean()) / (y.std() + 1e-12)
    return {
        "max_abs_z": float(np.abs(z).max()),
        "skew": float(np.mean(z**3)),
        "excess_kurtosis": float(np.mean(z**4) - 3.0),
        "distinct_share": float(len(np.unique(y)) / len(y)),
    }


def class_stats(y: np.ndarray) -> dict:
    _, counts = np.unique(np.asarray(y), return_counts=True)
    return {"n_classes": int(len(counts)), "rarest_share": float(counts.min() / counts.sum())}


def probe_ratio(x: np.ndarray, y: np.ndarray, classification: bool) -> float:
    """OOB RMSE of the TabICL / Kumo-Tabular ExtraTrees probe over the RMSE of the mean
    (`tabicl.prior._dataset.should_filter`'s estimator and settings, on the rows given)."""
    from sklearn.ensemble import ExtraTreesRegressor

    if classification:
        codes = pd.factorize(np.asarray(y))[0]
        target = np.eye(codes.max() + 1, dtype=np.float32)[codes]
        if target.shape[1] == 2:
            target = target[:, :1]
    else:
        target = np.asarray(y, dtype=np.float32).reshape(-1, 1)
    trees = ExtraTreesRegressor(
        n_estimators=25, bootstrap=True, oob_score=True, n_jobs=1, random_state=1, max_depth=6
    )
    trees.fit(x, target.squeeze(-1) if target.shape[1] == 1 else target)
    pred = trees.oob_prediction_
    pred = pred[:, None] if pred.ndim == 1 else pred
    keep = ~np.isnan(pred).any(1)
    base = ((target[keep] - target.mean(0, keepdims=True)) ** 2).sum(1).mean()
    error = ((target[keep] - pred[keep]) ** 2).sum(1).mean()
    return float(np.sqrt(error) / np.sqrt(base))


def probe_index(n_rows: int, n_train: int, rows: str = "all", cap: int = PROBE_CAP) -> np.ndarray:
    """The rows the diagnostic probe is fitted on: a seed-0 permutation of every row (`rows`
    "all") or of the first `n_train` ("train"), cut at `cap` (0: no cut). With "all" and 3,000 it
    is the selection of the runs recorded in `results/`."""
    if rows not in ("all", "train"):
        raise ValueError(f"rows must be all or train: {rows}")
    n = n_rows if rows == "all" else n_train
    ix = np.random.default_rng(PERMUTATION_SEED).permutation(n)
    return ix[:cap] if cap else ix


def stage_config(stage: int, prior_type: str):
    """The training config whose table sizes and prior a run draws from (curriculum `stage`)."""
    from tabsil_train.recipe import curriculum

    return replace(curriculum(stage), prior_type=prior_type, micro_batch=1)


def real_table(args: tuple[str, int, int]) -> dict:
    """One development-suite task: fold 0's outer-train rows."""
    task, task_id, cap = args
    from tabsil_train.benchmarks.tabular import amlb

    t = amlb.load_openml_task(task_id)
    train_ix, _ = t._task.get_train_test_split_indices(fold=0, repeat=0, sample=0)
    X, y = t.X.iloc[train_ix], t.y.iloc[train_ix]
    row = {"task": task, "name": t.name, "task_id": task_id, "train_rows": len(y)}
    if task == "regression":
        row.update(target_stats(y.to_numpy(dtype=np.float64)))
    else:
        row.update(class_stats(y.to_numpy()))
    codes = X.apply(
        lambda c: c.astype(float) if pd.api.types.is_numeric_dtype(c) else pd.factorize(c)[0]
    ).astype(float)
    codes = codes.fillna(codes.median()).fillna(0.0)
    ix = probe_index(len(codes), len(codes), "all", cap)
    row["probe_ratio"] = probe_ratio(
        codes.to_numpy()[ix], y.to_numpy()[ix], task == "classification"
    )
    return row


def prior_tables(args: tuple[str, str, int, int, int, str, int]) -> list[dict]:
    """`n` tables of one prior and task at the table sizes of curriculum `stage`."""
    prior_type, task, stage, seed, n, probe_rows, cap = args
    import torch

    torch.set_num_threads(1)
    prior = stage_config(stage, prior_type).make_prior(task, seed)
    rows = []
    for _ in range(n):
        n_train, n_features, n_eval = prior.sample_shape()
        x, y = prior._one_dataset(n_train, n_features, n_eval)  # before missing values
        x, y = x.numpy(), y.numpy()
        row = {"prior": prior_type, "task": task, "stage": stage, "train_rows": n_train}
        y_train = y[:n_train]
        row.update(target_stats(y_train) if task == "regression" else class_stats(y_train))
        ix = probe_index(len(y), n_train, probe_rows, cap)
        row["probe_ratio"] = probe_ratio(np.nan_to_num(x[ix]), y[ix], task == "classification")
        rows.append(row)
    return rows


def delivered_trivial_predicate_tables(args: tuple[str, str, int, int, int]) -> list[dict]:
    """`n` tables as one prior's generator delivers them (`generator._dataset`, after that prior's
    own bounded filters), each with the training probe's trivial check alone (`tabicl`
    `should_filter` with `remove_trivial_datasets` on and `filter_unpredictable_datasets` off),
    evaluated post hoc on the delivered table: every row, in generation order, no cap.

    A row per delivery: `invalid_delivery` (TabICL discarded the table, every target -100; its
    `trivial_predicate` is None and it is left out of the share), `trivial_predicate`, and
    `requested_classes`, the class count asked of the generator (not the classes present). The
    generator's internal attempts, rejections and fallbacks are not observed (module docstring)."""
    prior_type, task, stage, seed, n = args
    import torch

    torch.set_num_threads(1)
    prior = stage_config(stage, prior_type).make_prior(task, seed)
    generator = prior.pipeline.generator
    trivial_only = replace(
        generator._config, remove_trivial_datasets=True, filter_unpredictable_datasets=False
    )
    classification = task == "classification"
    rows = []
    for _ in range(n):
        n_train, n_features, n_eval = prior.sample_shape()
        hyper = prior.pipeline.hyperparameters
        hp = hyper(prior.rng, n_train, n_features) if hyper else {}
        x, y = generator._dataset(n_train + n_eval, hp.get("num_features_used", n_features), hp)
        invalid = bool((y == -100).all())
        rows.append(
            {
                "prior": prior_type,
                "task": task,
                "stage": stage,
                "delivered_rows": int(len(y)),
                "requested_classes": hp.get("num_classes"),
                "invalid_delivery": invalid,
                "trivial_predicate": None
                if invalid
                else bool(generator._should_filter(x, y, trivial_only, is_classif=classification)),
            }
        )
    return rows


def summarize(table: pd.DataFrame) -> dict:
    out = {"tables": int(len(table))}
    ratio = table["probe_ratio"].to_numpy()
    out["probe_trivial_share"] = float(np.mean(ratio <= TRIVIAL_RATIO))
    out["probe_ratio_quantiles_10_50_90"] = np.quantile(ratio, [0.1, 0.5, 0.9]).round(4).tolist()
    if "max_abs_z" in table and table["max_abs_z"].notna().any():
        z = table["max_abs_z"].to_numpy()
        for sds in FAR_SDS:
            out[f"share_max_abs_z_above_{sds}"] = float(np.mean(z > sds))
        out["max_abs_z_quantiles_10_50_90"] = np.quantile(z, [0.1, 0.5, 0.9]).round(3).tolist()
        out["excess_kurtosis_quantiles_10_50_90"] = (
            np.quantile(table["excess_kurtosis"], [0.1, 0.5, 0.9]).round(3).tolist()
        )
        out["distinct_share_median"] = float(table["distinct_share"].median())
    if "rarest_share" in table and table["rarest_share"].notna().any():
        binary = table[table["n_classes"] == 2]["rarest_share"].to_numpy()
        out["binary_share"] = float(np.mean(table["n_classes"] == 2))
        if len(binary):
            out["binary_rarest_below_0.1"] = float(np.mean(binary < 0.1))
            out["binary_rarest_below_0.2"] = float(np.mean(binary < 0.2))
            out["binary_rarest_quantiles_10_50"] = np.quantile(binary, [0.1, 0.5]).round(3).tolist()
    return out


def _share(true: int, evaluable: int) -> float | None:
    """`true / evaluable`, or None (JSON null) when nothing is evaluable."""
    return true / evaluable if evaluable else None


def summarize_delivered(table: pd.DataFrame) -> dict:
    """The post-hoc trivial-predicate share on deliveries, with its counts. `deliveries` counts
    every delivered table, `invalid_deliveries` the ones left out, `predicate_evaluable` the
    denominator. The subgroups split the evaluable deliveries by `requested_classes`: 2, and more
    than 2."""
    evaluable = table[~table["invalid_delivery"].astype(bool)]
    true = int(evaluable["trivial_predicate"].astype(bool).sum())
    out = {
        "deliveries": int(len(table)),
        "invalid_deliveries": int(table["invalid_delivery"].astype(bool).sum()),
        "predicate_evaluable": int(len(evaluable)),
        "trivial_predicate_true": true,
        "trivial_predicate_share": _share(true, len(evaluable)),
    }
    requested = evaluable["requested_classes"]
    if requested.notna().any():
        for name, part in (
            ("requested_binary", evaluable[requested == 2]),
            ("requested_multiclass", evaluable[requested > 2]),
        ):
            part_true = int(part["trivial_predicate"].astype(bool).sum())
            out[name] = {
                "predicate_evaluable": int(len(part)),
                "trivial_predicate_true": part_true,
                "trivial_predicate_share": _share(part_true, len(part)),
            }
    return out


def provenance(args: argparse.Namespace, protocol: str) -> dict:
    """What a run measured and with what (written as `provenance.json`)."""
    import importlib.metadata
    import platform
    import subprocess

    # Distribution metadata says what is installed, not what a process imported: with a name
    # installed twice the two can differ (`serverless_import_probe.py`). So the modules this
    # process imports are recorded too; the worker processes use the same interpreter and path
    metadata = {"python": platform.python_version()}
    imported = {}
    for package, module in (
        ("numpy", "numpy"),
        ("pandas", "pandas"),
        ("scipy", "scipy"),
        ("scikit-learn", "sklearn"),
        ("torch", "torch"),
        ("tabicl", "tabicl"),
    ):
        try:
            metadata[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            metadata[package] = None
        try:
            loaded = importlib.import_module(module)
            imported[module] = {
                "__version__": getattr(loaded, "__version__", None),
                "__file__": getattr(loaded, "__file__", None),
            }
        except ImportError as error:
            imported[module] = {"import_error": repr(error)}
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).resolve().parent,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    out = {
        "protocol": protocol,
        "argv": sys.argv,
        "git_commit": commit,
        "distribution_metadata": metadata,
        "imported_modules_main_process": imported,
    }
    if protocol == "diagnostic_proxy":
        out.update(
            {
                "stats_rows": "train rows only: the prior table's first n_train rows; the"
                " development suite's fold 0 outer-train rows",
                "estimator": ESTIMATOR,
                "prior_probe_rows": "train and eval rows"
                if args.probe_rows == "all"
                else "train rows",
                "prior_probe_input": PRIOR_PROBE_INPUT,
                "real_probe_rows": "fold 0 outer-train rows; categorical codes, NaN -> median",
                "probe_cap": args.probe_cap,
                "permutation_seed": PERMUTATION_SEED,
                "not_the_training_filter": "generator.filtered probes the generator's raw table:"
                " every row, in generation order, no cap",
            }
        )
    elif protocol == "delivered_trivial_predicate":
        out.update(
            {
                "quantity": "post-hoc trivial-predicate share on generator deliveries, conditional"
                " on non-invalid deliveries and the chosen prior's own bounded filters",
                "predicate": "tabicl should_filter with remove_trivial_datasets on and"
                " filter_unpredictable_datasets off, on the table generator._dataset delivers"
                " (every row, generation order, no cap)",
                "estimator": ESTIMATOR,
                "requested_classes": "the class count asked of the generator, not the classes"
                " present in the table",
                "not_observed": "the generator's internal attempts, rejections and fallback after"
                " FILTER_ATTEMPTS tries; the pipeline's later acceptance and redraws; the final"
                " population of training tables. Not a removal, redraw or cost rate",
            }
        )
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--priors", nargs="+", default=["graph_scm_hicard_missing"])
    parser.add_argument("--stage", type=int, default=2)
    parser.add_argument("--tables", type=int, default=200, help="per prior and task")
    parser.add_argument("--processes", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2_000)
    parser.add_argument("--no-real", action="store_true", help="skip the development suite")
    parser.add_argument("--probe-rows", choices=("all", "train"), default="all")
    parser.add_argument("--probe-cap", type=int, default=PROBE_CAP, help="0: no cap")
    parser.add_argument(
        "--delivered-trivial-predicate",
        action="store_true",
        help="post hoc: the training probe's trivial check on each table the generator delivers"
        " (after the prior's own bounded filters); not a removal or redraw rate",
    )
    parser.add_argument("--out", default="prior_coverage")
    parser.add_argument(
        "--openml-census",
        action="store_true",
        help="only the binary class-balance census of OpenML's dataset list (one API call)",
    )
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.openml_census:
        import openml

        listing = openml.datasets.list_datasets(output_format="dataframe", status="active")
        table, summary = binary_census(listing)
        table.to_csv(out / "openml_binary_census.csv", index=False)
        (out / "openml_binary_census.json").write_text(json.dumps(summary, indent=1) + "\n")
        (out / "provenance.json").write_text(
            json.dumps(provenance(args, "openml_census"), indent=1) + "\n"
        )
        print(json.dumps(summary, indent=1))
        return
    per = -(-args.tables // args.processes)
    seeds = [
        (prior, task, args.seed + 1_000 * i + (0 if task == "classification" else 500))
        for prior in args.priors
        for task in ("classification", "regression")
        for i in range(args.processes)
    ]
    if args.delivered_trivial_predicate:
        jobs = [(prior, task, args.stage, seed, per) for prior, task, seed in seeds]
        with ProcessPoolExecutor(args.processes) as pool:
            rows = pool.map(delivered_trivial_predicate_tables, jobs)
            table = pd.DataFrame([r for chunk in rows for r in chunk])
        table.to_csv(out / "delivered_trivial_predicate.csv", index=False)
        summary = {"stage": args.stage, "deliveries_per_prior_and_task": per * args.processes}
        for (name, task), part in table.groupby(["prior", "task"]):
            summary.setdefault(name, {})[task] = summarize_delivered(part)
        # standard JSON: a share without an evaluable delivery is null, never NaN
        text = json.dumps(summary, indent=1, allow_nan=False)
        (out / "delivered_trivial_predicate_summary.json").write_text(text + "\n")
        (out / "provenance.json").write_text(
            json.dumps(provenance(args, "delivered_trivial_predicate"), indent=1) + "\n"
        )
        print(json.dumps(summary, indent=1))
        return
    jobs = [
        (prior, task, args.stage, seed, per, args.probe_rows, args.probe_cap)
        for prior, task, seed in seeds
    ]
    from tabsil_train.benchmarks.tabular import amlb

    real_jobs = [
        (t, i, args.probe_cap) for t in ("classification", "regression") for i in amlb.DEV_SUITE[t]
    ]
    with ProcessPoolExecutor(args.processes) as pool:
        prior = pd.DataFrame([r for chunk in pool.map(prior_tables, jobs) for r in chunk])
        real = None if args.no_real else pd.DataFrame(list(pool.map(real_table, real_jobs)))
    prior.to_csv(out / "prior_tables.csv", index=False)
    summary = {"stage": args.stage, "tables_per_prior_and_task": per * args.processes}
    for (name, task), table in prior.groupby(["prior", "task"]):
        summary.setdefault(name, {})[task] = summarize(table)
    if real is not None:
        real.to_csv(out / "real_tables.csv", index=False)
        summary["development_suite"] = {
            task: summarize(table) for task, table in real.groupby("task")
        }
    (out / "coverage_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    (out / "provenance.json").write_text(
        json.dumps(provenance(args, "diagnostic_proxy"), indent=1) + "\n"
    )
    print(json.dumps(summary, indent=1))


# OpenML datasets that are draws of known generators, left out of the census (name prefixes)
GENERATED = r"^(fri_c|BNG|RandomRBF|Hyperplane|LED|SEA|Stagger|Agrawal|rmftsa|analcatdata)"


def binary_census(listing: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """The rarest-class share of the active binary OpenML datasets with 500 to 100,000 rows and 3
    to 501 features (metadata only: `openml.datasets.list_datasets`), one row per name, without
    draws of known generators. A reference for the class balance of real tables that holds no
    benchmark score."""
    d = listing.dropna(subset=["NumberOfInstances", "NumberOfClasses", "MinorityClassSize"])
    d = d[(d.NumberOfClasses == 2) & d.NumberOfInstances.between(500, 100_000)]
    d = d[d.NumberOfFeatures.between(3, 501) & ~d.name.str.contains(GENERATED, regex=True)]
    d = d.sort_values("did").drop_duplicates("name").copy()
    d["rarest_share"] = d.MinorityClassSize / (d.MinorityClassSize + d.MajorityClassSize)
    shares = d.rarest_share.to_numpy()
    summary = {
        "datasets": int(len(d)),
        "rarest_quantiles_5_10_25_50": (
            np.quantile(shares, [0.05, 0.1, 0.25, 0.5]).round(3).tolist()
        ),
        "rarest_below_0.05": float(np.mean(shares < 0.05)),
        "rarest_below_0.1": float(np.mean(shares < 0.1)),
        "rarest_below_0.2": float(np.mean(shares < 0.2)),
    }
    return d[["did", "name", "NumberOfInstances", "NumberOfFeatures", "rarest_share"]], summary


if __name__ == "__main__":
    main()
