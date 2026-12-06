"""BeyondArena Elo of the text arms (`training/docs/text-columns-research.md`), as a summary next
to the paired ratios: all 2,000 core2k splits and the text subset.

Each arm is the base run (the 2026-12-04 BeyondArena run of the 1.5 weights, every split) with its
splits on the text datasets replaced by the arm's (`--arm name=results_per_split.csv`, one or more
files, each with only the arm's datasets taken). The base itself is the control. Every arm is
scored in its own `compare`, against the same pool as `tabsil_train.benchmarks.tabular.arena.run`
(the models of the public board's default table, `arena.model_pool`), so its Elo is on the scale
of the 12-04 run (1296.8 on all splits, 1102 on the text subset). Splits the base filled in
(imputed) are left out, and `compare` fills them in again the same way. Needs the `arena` extra
(tabarena); run it as a job (`text_elo.yaml`).

    python training/scripts/text_columns/text_elo.py --base base/results_per_split.csv \\
      --arm tfidf=small/results_per_split.csv --arm tfidf=large/results_per_split.csv \\
      --datasets training/scripts/text_columns/datasets_small.txt \\
      --datasets training/scripts/text_columns/datasets_large.txt --out-dir elo
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from tabsil_train.benchmarks.tabular import arena, beyondarena

SUBSETS = {"all": (), "text": ("text",)}
METHOD = "tabsil-text"
# reference methods as the leaderboard names them
REFERENCES = {"TabPFN-3.5": "TA-TABPFN-3.5 (default)", "Kumo-Tabular": "TA-KUMO-TABULAR (default)"}


def _named(frame: pd.DataFrame, arm: str) -> pd.DataFrame:
    # one method name in every name column (as a run's own results), without the harness's
    # imputation columns: compare fills in what is missing itself
    name = f"{METHOD}-{arm}_c1"
    frame = frame.drop(columns=["imputed", "impute_method"], errors="ignore")
    return frame.assign(**{c: name for c in ("method", "ta_name", "ta_suite") if c in frame})


def arm_frames(base: pd.DataFrame, arms: dict[str, list[Path]], datasets: list[str]) -> dict:
    """{arm: per-split frame}: the base's real (not imputed) splits, with the arm's rows in place
    of the base's on the text `datasets` the arm ran (split for split; the base's results stay on
    the text datasets it did not run)."""
    base = base[~base["imputed"].astype(bool)]
    out = {"control": _named(base, "control")}
    for name, paths in arms.items():
        rows = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
        rows = rows[rows["dataset"].isin(datasets) & ~rows["imputed"].astype(bool)]
        # the text datasets this arm ran; the base's results stay on the others
        covered = sorted(set(rows["dataset"]))
        want = base[base["dataset"].isin(covered)][["dataset", "fold"]]
        have = rows[["dataset", "fold"]]
        if len(have) != len(want) or len(want.merge(have)) != len(want):
            raise ValueError(f"arm {name} does not cover the base's splits on its datasets")
        kept = base[~base["dataset"].isin(covered)]
        frame = pd.concat([kept, rows[kept.columns.intersection(rows.columns)]])
        out[name] = _named(frame, name)
        print(f"{name}: its own results on {len(covered)} of {len(datasets)} text datasets")
    return out


def score(context, pool: pd.DataFrame, frame: pd.DataFrame, subset: tuple[str, ...]) -> dict:
    """This arm's Elo (and the references') on the core2k splits of `subset`."""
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
    parser.add_argument("--base", required=True)
    parser.add_argument("--arm", action="append", default=[], help="name=results_per_split.csv")
    parser.add_argument("--datasets", action="append", required=True, help="dataset list files")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args(argv)
    datasets = [
        d.strip() for f in args.datasets for d in Path(f).read_text().splitlines() if d.strip()
    ]
    arms: dict[str, list[Path]] = {}
    for spec in args.arm:
        name, path = spec.split("=", 1)
        arms.setdefault(name, []).append(Path(path))
    frames = arm_frames(pd.read_csv(args.base), arms, datasets)
    context = arena.make_context(beyondarena.SUITE)
    pool = arena.model_pool(context, METHOD)
    results = {
        name: {label: score(context, pool, frame, s) for label, s in SUBSETS.items()}
        for name, frame in frames.items()
    }
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "text_elo.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    try:  # inside an AI Runtime job, keep the result with the run
        import os

        import mlflow

        if "MLFLOW_RUN_ID" in os.environ:
            with mlflow.start_run(run_id=os.environ["MLFLOW_RUN_ID"]):
                mlflow.log_artifact(str(out / "text_elo.json"), "eval")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
