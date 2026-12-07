"""Read 2 of `training/docs/tabsil-1-5-directions.md` section 5.3 (candidate B6): the kept
forecasts of B0's fev run combined with statistical forecasts of the same windows, each series'
weights taken from the errors of earlier windows only.

Candidates per window: TabSil (the run's kept forecasts), the harness's Seasonal Naive
(`fevbench.seasonal_naive`, the fev statsforecast wrapper's model), and statsforecast's AutoETS and
AutoTheta on the last 1,000 steps of each series with the same season (quantiles from their
prediction intervals at the levels 20, 40, 60 and 80, the median their mean; a series a model
cannot fit, such as one too short for AutoETS, gets Seasonal Naive's forecast through
statsforecast's fallback, and every candidate's quantiles are sorted per step, since the fallback's
interval columns come out in another order). Weights, fixed
before the read: per series, each candidate's weight is proportional to 1 / (its mean scaled
quantile loss over that series' earlier windows) squared, the inverse-error weights of forecast
combination on the squared scale; a series' first window uses TabSil alone. The
combined quantiles are the weighted average of the candidates' quantiles, sorted per step.

Scored, as `forecast_calibration.py` scores, on the windows after the first fifth of each task, and
paired with TabSil's own forecasts there (`analyze.paired`); each candidate alone is reported too.
The rule (directions section 5.3; written before the read): the combination is a candidate if its
SQL ratio is at most 0.98 with the window interval below 1 and its 80% coverage is nearer 0.8 than
TabSil's; otherwise dropped.

    python forecast_combination.py --run-name tabsil-fr-v12-fev-default --out /tmp/fcomb

Needs fev and statsforecast; on AI Runtime the outputs are logged under
`directions_reads/forecast_combination`. No model, no GPU work.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_calibration import LEVELS, n_fit, score

STATS = ("seasonal_naive", "auto_ets", "auto_theta")
CONTEXT = 1000  # steps of each series the statistical models see (as the fev wrapper)
_INTERVALS = (20, 40, 60, 80)


def window_loss(y: np.ndarray, q: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Per series, the mean scaled quantile loss over steps and levels (NaN where undefined)."""
    ql = 2 * np.abs((y[..., None] - q) * ((y[..., None] <= q) - LEVELS))
    with np.errstate(divide="ignore", invalid="ignore"):
        s = ql / scale[:, None, None]
    s = np.where(np.isfinite(s), s, np.nan)
    with np.errstate(invalid="ignore"):
        return np.nanmean(s, axis=(1, 2))


def combine_task(kept: dict[int, dict], stats: dict[int, dict[str, dict]]) -> dict[int, dict]:
    """The combined forecasts of every window of one task (`kept`: TabSil's arrays per window;
    `stats`: per window and candidate, {ids, point, q} in any series order). Returns per window
    {q, point, weights (series, candidates)}."""
    names = ("tabsil", *STATS)
    past: dict[str, np.ndarray] = {}  # series -> summed loss per candidate
    count: dict[str, int] = {}
    out = {}
    for i in sorted(kept):
        w = kept[i]
        ids = [str(s) for s in w["ids"]]
        qs, points = [w["q"]], [w["point"]]
        for name in STATS:
            c = stats[i][name]
            where = {str(s): j for j, s in enumerate(c["ids"])}
            order = [where[s] for s in ids]
            qs.append(np.asarray(c["q"])[order])
            points.append(np.asarray(c["point"])[order])
        qs, points = np.stack(qs), np.stack(points)  # (C, S, H, 9), (C, S, H)
        weights = np.zeros((len(ids), len(names)))
        for j, s in enumerate(ids):
            if count.get(s, 0) == 0 or not np.isfinite(past[s]).all():
                weights[j, 0] = 1.0
            else:
                inv = 1.0 / (past[s] / count[s] + 1e-12) ** 2
                weights[j] = inv / inv.sum()
        q = np.sort(np.einsum("sc,cshl->shl", weights, qs), axis=-1)
        point = np.einsum("sc,csh->sh", weights, points)
        out[i] = {"q": q, "point": point, "weights": weights}
        losses = np.stack([window_loss(w["y"], qs[c], w["scale"]) for c in range(len(names))], axis=1)
        for j, s in enumerate(ids):
            if np.isfinite(losses[j]).all():
                past[s] = past.get(s, 0.0) + losses[j]
                count[s] = count.get(s, 0) + 1
    return out


def _rows_to_arrays(preds, target: str) -> dict:
    rows = preds[target]
    point = np.asarray([r["predictions"] for r in rows], dtype=float)
    q = np.stack([np.asarray([r[str(lv)] for r in rows], dtype=float) for lv in LEVELS], axis=-1)
    return {"point": point, "q": q}


def statistical(task, window) -> dict[str, dict]:
    """The three statistical candidates' forecasts of one window."""
    import fev
    from statsforecast import StatsForecast
    from statsforecast.models import AutoETS, AutoTheta, SeasonalNaive

    from tabsil_train.benchmarks.forecast import fevbench

    sn = fevbench.seasonal_naive(task, window)
    past, _, _ = fev.convert_input_data(window, "nixtla", as_univariate=True)
    ids = list(dict.fromkeys(past["unique_id"]))
    out = {"seasonal_naive": {"ids": ids, **_rows_to_arrays(sn, task.target_columns[0])}}
    out["seasonal_naive"]["q"] = np.sort(out["seasonal_naive"]["q"], axis=-1)
    m = max(task.seasonality, fevbench.freq_seasonality(task.freq))
    m = 1 if m > CONTEXT else m
    df = past[["unique_id", "ds", "y"]].copy()
    df["y"] = df.groupby("unique_id", sort=False)["y"].transform(lambda s: s.ffill().fillna(0.0))
    df = df.groupby("unique_id", sort=False).tail(CONTEXT)
    sf = StatsForecast(
        models=[AutoETS(season_length=m), AutoTheta(season_length=m)],
        freq=task.freq,
        n_jobs=1,
        fallback_model=SeasonalNaive(season_length=m),
    )
    fc = sf.forecast(df=df, h=window.horizon, level=list(_INTERVALS)).reset_index()
    for name, col in (("auto_ets", "AutoETS"), ("auto_theta", "AutoTheta")):
        point, q = [], []
        for s in ids:
            g = fc[fc.unique_id == s]
            mean = g[col].to_numpy(float)
            levels = []
            for lv in LEVELS:
                if abs(lv - 0.5) < 1e-9:
                    levels.append(mean)
                else:
                    width = round(abs(lv - 0.5) * 200)
                    side = "lo" if lv < 0.5 else "hi"
                    levels.append(g[f"{col}-{side}-{width}"].to_numpy(float))
            point.append(mean)
            q.append(np.stack(levels, axis=-1))
        point, q = np.nan_to_num(np.asarray(point)), np.sort(np.nan_to_num(np.asarray(q)), axis=-1)
        out[name] = {"ids": ids, "point": point, "q": q}
    return out


def read(folder: Path, tasks: list[str]) -> dict:
    from analyze import arrays, paired, windows

    from tabsil_train.benchmarks.forecast import fevbench

    own = windows(folder)
    rows = []
    for name in tasks:
        kept = arrays(folder, name)
        task = fevbench.make_task(name)
        stats = {i: statistical(task, task.get_window(i)) for i in sorted(kept)}
        combined = combine_task(kept, stats)
        order = sorted(kept)
        for i in order[n_fit(len(order)) :]:
            w = kept[i]
            base = score(w, w["q"])
            if abs(base["SQL"] - float(own.loc[(name, i), "SQL"])) > 1e-4 * max(1.0, base["SQL"]):
                raise RuntimeError(f"{name} window {i}: the arrays are not the scored forecasts")
            rows.append({"task": name, "window": i, "arm": "own", **base})
            arm = {**w, "point": combined[i]["point"]}
            rows.append({"task": name, "window": i, "arm": "combined", **score(arm, combined[i]["q"])})
            mean_w = combined[i]["weights"].mean(0)
            rows[-1].update({f"weight_{c}": float(x) for c, x in zip(("tabsil", *STATS), mean_w)})
            for c in STATS:
                alone = {**w, "point": stats[i][c]["point"][[list(map(str, stats[i][c]["ids"])).index(str(s)) for s in w["ids"]]]}
                qa = stats[i][c]["q"][[list(map(str, stats[i][c]["ids"])).index(str(s)) for s in w["ids"]]]
                rows.append({"task": name, "window": i, "arm": c, **score(alone, qa)})
        print(f"{name}: done", flush=True)
    frame = pd.DataFrame(rows)
    base = frame[frame.arm == "own"].set_index(["task", "window"]).sort_index()
    summary = {"windows_scored": int(len(base)), "arms": {}}
    for arm in ("own", "combined", *STATS):
        part = frame[frame.arm == arm].set_index(["task", "window"]).sort_index()
        entry = {"coverage80": float(part.coverage80.mean()), "width80": float(part.width80.mean())}
        if arm != "own":
            out = paired(base, part, "SQL")
            entry["SQL"] = {
                "geomean": out["geomean"],
                "ci_windows": list(out["ci_windows"]),
                "ci_tasks": list(out["ci_tasks"]),
                "tasks_lower": out["tasks_lower"],
                "per_task": out["table"]["ratio"].round(4).to_dict(),
            }
        if arm == "combined":
            sql = entry["SQL"]
            entry["candidate"] = bool(
                sql["geomean"] <= 0.98
                and sql["ci_windows"][1] < 1
                and abs(entry["coverage80"] - 0.8) < abs(summary["arms"]["own"]["coverage80"] - 0.8)
            )
            entry["mean_weights"] = part[[c for c in part.columns if c.startswith("weight_")]].mean().round(3).to_dict()
        summary["arms"][arm] = entry
    return {"summary": summary, "windows": frame}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--run-name", default="tabsil-fr-v12-fev-default")
    p.add_argument("--run-id", default="")
    p.add_argument("--folder", default="")
    p.add_argument("--out", default="/tmp/forecast_combination")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.folder:
        folder = Path(args.folder)
    else:
        import mlflow
        from analyze import fetch

        run_id = args.run_id
        if not run_id:
            experiment = mlflow.get_run(os.environ["MLFLOW_RUN_ID"]).info.experiment_id
            found = mlflow.search_runs([experiment], filter_string=f"tags.mlflow.runName = '{args.run_name}'")
            if len(found) != 1:
                raise RuntimeError(f"{len(found)} runs named {args.run_name!r}")
            run_id = found.run_id.iloc[0]
        folder = fetch(run_id, args.run_name, out / "data")
    tasks = list(dict.fromkeys(pd.read_csv(folder / "fev" / "windows.csv").task))
    result = read(folder, tasks)
    result["summary"]["source_run"] = args.run_name
    (out / "summary.json").write_text(json.dumps(result["summary"], indent=1))
    result["windows"].to_csv(out / "windows.csv", index=False)
    print(json.dumps(result["summary"], indent=1))
    if "MLFLOW_RUN_ID" in os.environ:
        import mlflow

        with mlflow.start_run(run_id=os.environ["MLFLOW_RUN_ID"]):
            for name in ("summary.json", "windows.csv"):
                mlflow.log_artifact(str(out / name), "directions_reads/forecast_combination")
            mlflow.log_artifact(__file__, "code/directions_reads")


if __name__ == "__main__":
    main()
