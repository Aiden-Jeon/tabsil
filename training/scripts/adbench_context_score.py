"""ADBench with the small-context outlier score of `TabSilUnsupervised` (`outlier_score(X,
context_rows=64)`, `tabsil.tasks.unsupervised`) next to the default score and IsolationForest, in
one process: the suite's tables, splits and metrics (`tabsil_train.benchmarks.unsupervised.adbench`,
12 tables x 3 seeds, the contaminated training rows as the context, test AUROC and AUPRC), with the
seconds of each score per (table, split).

    uv run --package tabsil-train python training/scripts/adbench_context_score.py \\
        --device cuda --out-dir /tmp/adbench_context [--datasets yeast,cardio] \\
        [--holdout thyroid,pendigits]

`--holdout` adds ADBench Classical tables outside the suite's 12 (downloaded from the same commit,
their sha256 printed, not pinned), as a check of the setting chosen on the 12. `--context-rows`
lists the context sizes scored (default 64). The column `tabsil_unsup` is the density the small
contexts are an option of (`tabsil_scorer(method="density")`: 10 column orders, the model's
regression member count, random_state = the split seed), the suite's default score until tabsil
0.2.5, so its cells can be compared with a suite run of the same weights and
`--outlier-score density`. Rows go to
`<out-dir>/adbench_context.csv` as they are computed, and to the platform's MLflow run
(`MLFLOW_RUN_ID`) at the end. A failed cell stops the run (nothing is imputed).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from tabsil.hub import from_pretrained
from tabsil.recipe import HUB_DEFAULT, default_inference
from tabsil.tasks.unsupervised import N_PERMUTATIONS, TabSilUnsupervised
from tabsil_train.benchmarks.unsupervised import adbench

# ADBench Classical files of the held-out tables (number_name at adbench.ADBENCH_COMMIT)
HOLDOUT = {
    "thyroid": "38_thyroid",
    "Cardiotocography": "7_Cardiotocography",
    "satellite": "30_satellite",
    "pendigits": "28_pendigits",
    "letter": "20_letter",
    "donors": "11_donors",
}


def load_holdout(name: str) -> tuple[np.ndarray, np.ndarray]:
    path = adbench.cache_dir() / f"{HOLDOUT[name]}.npz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        # to a `.part` file first: an interrupted download is not taken for the cached file
        part = path.with_name(path.name + ".part")
        urllib.request.urlretrieve(f"{adbench.ADBENCH_URL}/{HOLDOUT[name]}.npz", part)
        part.replace(path)
    print(f"[holdout] {name}: sha256 {hashlib.sha256(path.read_bytes()).hexdigest()}", flush=True)
    d = np.load(path, allow_pickle=False)
    return np.asarray(d["X"], dtype=float), np.asarray(d["y"]).astype(int)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=HUB_DEFAULT)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out-dir", default="/tmp/adbench_context")
    p.add_argument("--datasets", default=",".join(adbench.DATASETS))
    p.add_argument("--holdout", default="")
    p.add_argument("--splits", default=",".join(adbench.SPLITS))
    p.add_argument("--context-rows", default="64")
    p.add_argument("--no-default", action="store_true", help="skip the default score")
    args = p.parse_args()
    model, borders = from_pretrained(args.model)
    sizes = [int(m) for m in args.context_rows.split(",") if m]
    # the density, the suite's default score until tabsil 0.2.5 (`eval.py --suite adbench
    # --outlier-score density`): the regression member count for both tasks, seed offset 0
    n_estimators = default_inference(model, "regression")["n_estimators"]
    default = adbench.tabsil_scorer(
        model, borders, N_PERMUTATIONS, n_estimators, args.device, method="density"
    )
    scorers = {"iforest": adbench.iforest_scores}
    if not args.no_default:
        scorers["tabsil_unsup"] = default
    for m in sizes:

        def score(X_train, X_test, seed, m=m):
            est = TabSilUnsupervised(model, borders, random_state=seed, device=args.device)
            return est.fit(X_train).outlier_score(X_test, context_rows=m)

        scorers[f"ctx{m}"] = score
    tables = [(d, "suite") for d in args.datasets.split(",") if d]
    tables += [(d, "holdout") for d in args.holdout.split(",") if d]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for dataset, kind in tables:
        X, y = adbench.load(dataset) if kind == "suite" else load_holdout(dataset)
        for split in args.splits.split(","):
            seed = adbench.SPLITS[split]
            X_train, X_test, _, y_test = adbench.adbench_split(X, y, seed)
            for method, scorer in scorers.items():
                t0 = time.time()
                s = np.asarray(scorer(X_train, X_test, seed), dtype=float)
                seconds = round(time.time() - t0, 1)
                if s.shape != (len(X_test),) or not np.isfinite(s).all():
                    raise ValueError(f"{dataset} {split} {method}: scores are not finite")
                rows.append(
                    dict(
                        dataset=dataset, kind=kind, split=split, seed=seed, method=method,
                        auroc=float(roc_auc_score(y_test, s)),
                        aupr=float(average_precision_score(y_test, s)), seconds=seconds,
                        n_context=len(X_train), n_test=len(X_test),
                        test_anomalies=int(y_test.sum()), n_features=X.shape[1],
                    )
                )  # fmt: skip
                print(
                    f"[adbench] {dataset} {split} {method}: AUROC {rows[-1]['auroc']:.4f}"
                    f" ({seconds:.0f}s)",
                    flush=True,
                )
            pd.DataFrame(rows).to_csv(out / "adbench_context.csv", index=False)
    df = pd.DataFrame(rows)
    for kind, part in df.groupby("kind", sort=False):
        auroc = part.pivot_table(index="dataset", columns="method", values="auroc", sort=False)
        secs = part.pivot_table(
            index="dataset", columns="method", values="seconds", aggfunc="sum", sort=False
        )
        print(f"\n{kind}: AUROC by table (mean of the splits)\n{auroc.round(4).to_string()}")
        print(f"\n{kind}: seconds by table (sum of the splits)\n{secs.round(0).to_string()}")
        mean = part.groupby("method", sort=False)[["auroc", "aupr"]].mean()
        mean["seconds"] = part.groupby("method", sort=False).seconds.sum()
        mean["cells"] = part.groupby("method", sort=False).size()
        print(f"\n{kind}: mean over cells\n{mean.round(4).to_string()}")
    if "MLFLOW_RUN_ID" in os.environ:
        import mlflow

        with mlflow.start_run():
            mlflow.log_params({"model": args.model, "context_rows": args.context_rows,
                               "datasets": args.datasets, "holdout": args.holdout})  # fmt: skip
            mlflow.log_artifact(str(out / "adbench_context.csv"), "adbench_context")


if __name__ == "__main__":
    main()
