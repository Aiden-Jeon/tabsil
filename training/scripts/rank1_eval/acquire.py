"""Pin public pages/raw Causilo scores and existing v1.2 artifacts; never run a model.

Run as ``python -m rank1_eval.acquire --cache-dir /tmp/rank1-cache --out-dir ...``.
``--mlflow`` reads the two existing runs through MLflow's managed authentication.
Alternatively supply ``--artifacts-dir`` with full/ and lite/ artifact folders.
The page-pack decoder is adapted from PR #54's gap_report.py (29c097c).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import lzma
import re
import sqlite3
import urllib.request
from pathlib import Path

import pandas as pd

SPACE_REVISION = "24383f9b5c3217cef64f1194fefb14e1a268815d"
UPSTREAM_REVISION = "8e55fb9fd20f0ba453a7f4318c763911ec13d019"
FULL_RUN = "fd8a85ffc1dc4fb3af38094bb11221e2"
LITE_RUN = "1772c7aa917e4e269acf09b2529daf64"
SPACE = f"https://huggingface.co/spaces/TabArena/leaderboard/resolve/{SPACE_REVISION}"
CAUSILO_URL = (
    "https://data.tabarena.ai/cache/artifacts/tabarena-2026-11-26/"
    "methods/Causilo-1.5/results/model_results.parquet"
)
SCORE_COLUMNS = ["dataset", "fold", "metric", "problem_type", "metric_error", "imputed"]
RAW_SHA256 = {
    "pages.sqlite": "285350d72681bfae879b267fb890eabcee71b4b20b7c3f0fc96a5021b322b69d",
    "leaderboard_all.csv": "b91c73978f1de02e3ec51acc54864bc8ccac71cfb66a805fff71a62672b57ae2",
    "leaderboard_lite.csv": "63f1a2ac0f897d4b7e0babc27a40a7eab2dee370a3cc9c4d4a7f3c1a2f6ca156",
    "causilo15.parquet": "2cf02070ac8e226006dd01088991649b5b807812b5603fd250efb07079938105",
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def page_text(db_path, page):
    with sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True) as db:
        if db.execute("select value from meta where key='format'").fetchone() != ("1",):
            raise ValueError("unknown page-pack format")
        row = db.execute("select chunks from page where path=?", (page,)).fetchone()
        if row is None:
            raise ValueError(f"page missing: {page}")
        ids = list(map(int, row[0].split()))
        chunks = {
            i: db.execute("select stream, start, length from chunk where id=?", (i,)).fetchone()
            for i in set(ids)
        }
        streams = {
            s: lzma.decompress(db.execute("select data from stream where id=?", (s,)).fetchone()[0])
            for s in {c[0] for c in chunks.values()}
        }
        return b"".join(
            streams[chunks[i][0]][chunks[i][1] : sum(chunks[i][1:])] for i in ids
        ).decode()


def js_constant(html, name):
    match = re.search(rf"^  const {name} = (.+);$", html, re.MULTILINE)
    if match is None:
        raise ValueError(f"missing page constant: {name}")
    return json.loads(match[1])


def method_name(cell):
    match = re.match(r"^\[(.+?)\]\(", cell)
    name = match[1] if match else cell.split(" [")[0]
    return name.replace("ensembled", "ensemble")


def extract_board(db_path, leaderboard, split):
    html = page_text(
        db_path,
        f"entrants_models/imputation_yes/splits_{split}/tasks_all/"
        "datasets_all/per_dataset_explorer.html",
    )
    config, points = (js_constant(html, n) for n in ("CONFIG", "POINTS"))
    methods = [method_name(m["name"]) for m in config["methods"]]
    board = pd.read_csv(leaderboard, float_precision="round_trip").rename(
        columns={"Model": "method"}
    )
    board["method"] = board["method"].map(method_name)
    if set(board.method) != set(methods) or board.method.duplicated().any():
        raise ValueError("page and leaderboard entrant pools differ")
    datasets = pd.DataFrame(config["datasets"])[["name", "task", "metric", "splits"]].rename(
        columns={"name": "dataset", "task": "problem_type"}
    )
    errors = pd.DataFrame(
        [
            {
                "dataset": config["datasets"][p["d"]]["name"],
                "method": methods[p["m"]],
                "metric_error": p["e"],
            }
            for p in points
        ]
    )
    if errors.duplicated(["method", "dataset"]).any():
        raise ValueError("duplicate public error")
    return datasets, errors, board


def acquire(cache, output, artifacts, *, offline=False, mlflow=False):
    cache.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    sources = []

    def get(url, name):
        dest = cache / name
        if not dest.exists():
            if offline:
                raise FileNotFoundError(dest)
            with urllib.request.urlopen(url, timeout=120) as response:
                data = response.read()
            dest.write_bytes(data)
        if digest(dest) != RAW_SHA256[name]:
            raise ValueError(f"pinned public input changed: {name}")
        sources.append({"url": url, "bytes": dest.stat().st_size, "sha256": digest(dest)})
        return dest

    db = get(f"{SPACE}/data/pages.sqlite", "pages.sqlite")
    for split in ("all", "lite"):
        url = f"{SPACE}/data/entrants_models/imputation_yes/splits_{split}/tasks_all/datasets_all/"
        csv = get(url + "website_leaderboard.csv", f"leaderboard_{split}.csv")
        datasets, errors, board = extract_board(db, csv, split)
        datasets.to_csv(output / f"datasets_{split}.csv", index=False)
        errors.to_csv(output / f"public_{split}.csv", index=False)
        board.to_csv(output / f"leaderboard_{split}.csv", index=False)

    raw = get(CAUSILO_URL, "causilo15.parquet")
    causilo = pd.read_parquet(raw)
    # This is an observed-results file, not the evaluator's RF-imputed export.
    if set(causilo.method) != {"Causilo-1.5_c1_default_BAG_L1"}:
        raise ValueError("unexpected Causilo raw method")
    causilo.assign(imputed=False)[SCORE_COLUMNS].to_csv(output / "causilo15.csv", index=False)
    for split, run, suite in (("all", FULL_RUN, "tabarena"), ("lite", LITE_RUN, "tabarena-lite")):
        folder = artifacts / ("full" if split == "all" else "lite")
        folder.mkdir(parents=True, exist_ok=True)
        for filename in ("results_per_split.csv", "tasks.csv", "summary.json"):
            uri = f"runs:/{run}/eval/{suite}/{filename}"
            if mlflow:
                import mlflow as tracking

                path = Path(
                    tracking.artifacts.download_artifacts(artifact_uri=uri, dst_path=folder)
                )
            else:
                path = folder / filename
            sources.append({"url": uri, "bytes": path.stat().st_size, "sha256": digest(path)})
            if filename == "results_per_split.csv":
                pd.read_csv(path, float_precision="round_trip")[SCORE_COLUMNS].to_csv(
                    output / f"v12_{split}.csv",
                    index=False,
                )
            elif filename == "tasks.csv":
                tasks = pd.read_csv(path)
                tasks[["dataset", "split", "skip_reason"]].to_csv(
                    output / f"tasks_{split}.csv",
                    index=False,
                )

    manifest = {
        "space_revision": SPACE_REVISION,
        "upstream_revision": UPSTREAM_REVISION,
        "pool": "entrants_models/imputation_yes/tasks_all/datasets_all",
        "sources": sources,
        "note": "Public explorer errors have six significant digits and are dataset means. "
        "Only Lite means are split scores. v1.2 is a single-fit harness result. "
        "Causilo raw scores describe the hosted Causilo 1.5 entry, not an evaluation "
        "of arbitrary current defaults. The pinned registry documents classification "
        "1.5.1/E4 and regression 1.5.0/E8; the current model card says 1.5.1 is pending.",
        "files": {p.name: digest(p) for p in sorted(output.glob("*.csv"))},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--artifacts-dir", type=Path)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--mlflow", action="store_true")
    args = parser.parse_args()
    if args.offline and args.mlflow:
        parser.error("--offline and --mlflow cannot be combined")
    acquire(
        args.cache_dir,
        args.out_dir,
        args.artifacts_dir or args.cache_dir / "artifacts",
        offline=args.offline,
        mlflow=args.mlflow,
    )


if __name__ == "__main__":
    main()
