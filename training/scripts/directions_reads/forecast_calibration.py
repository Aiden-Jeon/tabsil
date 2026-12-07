"""Reads B7 and B8 of `training/docs/tabsil-1-5-directions.md` (section 5.3, read 1): the quantile
forecasts that a finished `forecast_research/fev_run.py` run kept, recalibrated without a fit of the
model, against the same forecasts as they are.

The run's files are fetched by `analyze.fetch` (`eval/fev` and `forecast_research/arrays`). Per
task, the first fifth of its fev windows (at least one) are the fitting windows and the rest are
the scored windows, in fev's order of cutoffs. Arms, each written before the run:

- `map_horizon` (B7): per task and horizon step, the coverage of each of the 9 quantile levels on
  the fitting windows (the share of the truth at or below the forecast quantile), made monotone
  over the levels (pool adjacent violators), and inverted: the forecast at level t is the
  forecast's quantile function at the level whose fitted coverage is t. The quantile function is
  linear between the 9 levels and extended linearly beyond the outer two; the level read is kept
  in [0.01, 0.99].
- `map_global` (B7): the same with one map per task over all horizon steps.
- `online` (B8): per task, series and quantile level, the level read starts at the nominal one
  and moves after every window by `GAMMA` times (nominal level - the window's coverage over its
  horizon steps), from the first window on: adaptive conformal inference on the levels. It is the
  first feedback of DDCI (arXiv:2610.26987 section 4.1) without its second, estimated one.

Every arm is scored on the scored windows only, as fev scores a window (`sql_mase`, the same
arithmetic as `fev_run.sql_mase`), and paired with the run's own forecasts on the same windows by
`analyze.paired` (per task the ratio of task-mean SQL; over tasks the geometric mean with a 95%
interval from windows resampled within every task). Also per arm: the coverage of the 80%
interval (between the 0.1 and 0.9 quantiles) and its mean width in scales.

The rule of the document (written before the read): an arm is a candidate if its SQL ratio is at
most 0.98 with the window interval below 1 and its 80% coverage is nearer 0.8 than the run's own.

    python forecast_calibration.py --run-name tabsil-fr-v12-fev-default --out /tmp/fc

On AI Runtime (`MLFLOW_RUN_ID` set) the run is found by name in the job's own experiment and the
outputs are logged to the job's run under `directions_reads/forecast_calibration`. No GPU and no
model are used.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

LEVELS = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
FIT_SHARE = 0.2  # the first fifth of a task's windows fit a map (arXiv:2611.03592 section 5)
LEVEL_RANGE = (0.01, 0.99)  # the levels a map may read
GAMMA = 0.1  # step of the online update per window
ARMS = ("map_horizon", "map_global", "online")


# ---------------------------------------------------------------------------
# Quantile functions and maps
# ---------------------------------------------------------------------------
def quantile_at(q: np.ndarray, u: np.ndarray) -> np.ndarray:
    """The forecast quantile function of `q` (..., 9 levels) read at levels `u` (broadcast against
    q's leading axes plus a last axis of any length): linear between the 9 levels, extended
    linearly with the outer segments' slopes."""
    u = np.broadcast_to(u, q.shape[:-1] + np.shape(u)[-1:])
    # segment index of each u: 0 for u < 0.2 (and below 0.1), 7 for u >= 0.8 (and above 0.9)
    k = np.clip(np.searchsorted(LEVELS, u, side="right") - 1, 0, len(LEVELS) - 2)
    lo = np.take_along_axis(q, k, axis=-1)
    hi = np.take_along_axis(q, k + 1, axis=-1)
    t = (u - LEVELS[k]) / (LEVELS[k + 1] - LEVELS[k])
    return lo + t * (hi - lo)


def isotonic(p: np.ndarray) -> np.ndarray:
    """The nondecreasing sequence nearest to `p` in squared error (pool adjacent violators)."""
    blocks: list[list[float]] = []  # [mean, count]
    for value in p:
        blocks.append([float(value), 1.0])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            m2, c2 = blocks.pop()
            m1, c1 = blocks.pop()
            blocks.append([(m1 * c1 + m2 * c2) / (c1 + c2), c1 + c2])
    return np.concatenate([np.full(int(c), m) for m, c in blocks])


def level_map(coverage: np.ndarray) -> np.ndarray:
    """The levels to read for the 9 nominal levels, given the observed coverage of each nominal
    level: the inverse of the piecewise-linear curve through (0, 0), (level, coverage) and (1, 1),
    after making the coverage monotone. A level without data (NaN) keeps its nominal value."""
    if np.isnan(coverage).any():
        return LEVELS.copy()
    p = isotonic(coverage)
    nodes = np.concatenate([[0.0], LEVELS, [1.0]])
    curve = np.concatenate([[0.0], p, [1.0]])
    curve = np.maximum.accumulate(curve + 1e-9 * np.arange(len(curve)))  # strictly increasing
    return np.clip(np.interp(LEVELS, curve, nodes), *LEVEL_RANGE)


def covered(y: np.ndarray, q: np.ndarray) -> np.ndarray:
    """1 where the truth is at or below each quantile, NaN where the truth is missing:
    (series, steps, levels)."""
    hit = (y[..., None] <= q).astype(float)
    return np.where(np.isfinite(y)[..., None], hit, np.nan)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def score(w: dict, q: np.ndarray) -> dict:
    """A window's SQL and MASE as fev computes them (`fev_run.sql_mase`) with the quantiles `q`,
    and the 80% interval's coverage and mean width in scales."""
    y, point, scale = w["y"], w["point"], w["scale"]
    ql = 2 * np.abs((y[..., None] - q) * ((y[..., None] <= q) - LEVELS))
    with np.errstate(divide="ignore", invalid="ignore"):
        sql = ql / scale[:, None, None]
        mase = np.abs(y - point) / scale[:, None]
        width = (q[..., -1] - q[..., 0]) / scale[:, None]
    sql = np.where(np.isfinite(sql), sql, np.nan)
    mase = np.where(np.isfinite(mase), mase, np.nan)
    width = np.where(np.isfinite(width) & np.isfinite(y), width, np.nan)
    inside = ((y >= q[..., 0]) & (y <= q[..., -1])).astype(float)
    inside = np.where(np.isfinite(y), inside, np.nan)
    return {
        "SQL": float(np.nanmean(np.nanmean(sql, axis=(0, 1)))),
        "MASE": float(np.nanmean(mase)),
        "coverage80": float(np.nanmean(inside)),
        "width80": float(np.nanmean(width)),
    }


def n_fit(n_windows: int) -> int:
    return max(1, int(n_windows * FIT_SHARE))


def arm_forecasts(windows: dict[int, dict]) -> dict[str, dict[int, np.ndarray]]:
    """Per arm, the recalibrated quantiles of every scored window of one task."""
    order = sorted(windows)
    fit, scored = order[: n_fit(len(order))], order[n_fit(len(order)) :]
    hits = np.concatenate([covered(windows[i]["y"], windows[i]["q"]) for i in fit])  # (S, H, 9)
    out: dict[str, dict[int, np.ndarray]] = {arm: {} for arm in ARMS}

    u_global = level_map(np.nanmean(hits, axis=(0, 1)))
    u_horizon = np.stack([level_map(np.nanmean(hits[:, h], axis=0)) for h in range(hits.shape[1])])
    for i in scored:
        q = windows[i]["q"]
        out["map_global"][i] = quantile_at(q, u_global)
        out["map_horizon"][i] = quantile_at(q, u_horizon[None, : q.shape[1]])

    offsets: dict[str, np.ndarray] = {}
    for i in order:
        w = windows[i]
        ids = [str(s) for s in w["ids"]]
        delta = np.stack([offsets.get(s, np.zeros(len(LEVELS))) for s in ids])  # (S, 9)
        u = np.clip(LEVELS + delta, *LEVEL_RANGE)
        u = np.maximum.accumulate(u, axis=-1)
        q = quantile_at(w["q"], u[:, None, :])
        if i in scored:
            out["online"][i] = q
        rate = np.nanmean(covered(w["y"], q), axis=1)  # (S, 9)
        rate = np.where(np.isnan(rate), LEVELS, rate)
        for s, d, r in zip(ids, delta, rate, strict=True):
            offsets[s] = d + GAMMA * (LEVELS - r)
    return out


def read(folder: Path, tasks: list[str]) -> dict:
    """Every arm against the run's own forecasts on the scored windows of `tasks`."""
    from analyze import arrays, paired, windows

    own = windows(folder)
    rows = []
    for task in tasks:
        kept = arrays(folder, task)
        arms = arm_forecasts(kept)
        for i in sorted(kept):
            base = score(kept[i], kept[i]["q"])
            fev_sql = float(own.loc[(task, i), "SQL"])
            if abs(base["SQL"] - fev_sql) > 1e-4 * max(1.0, abs(fev_sql)):
                raise RuntimeError(f"{task} window {i}: SQL {base['SQL']} from the arrays, {fev_sql} in fev")
            if i not in arms["online"]:
                continue  # a fitting window
            rows.append({"task": task, "window": i, "arm": "own", **base})
            for arm in ARMS:
                rows.append({"task": task, "window": i, "arm": arm, **score(kept[i], arms[arm][i])})
    frame = pd.DataFrame(rows)
    base = frame[frame.arm == "own"].set_index(["task", "window"]).sort_index()
    summary = {"windows_scored": int(len(base)), "fit_share": FIT_SHARE, "gamma": GAMMA, "arms": {}}
    for arm in ("own", *ARMS):
        part = frame[frame.arm == arm].set_index(["task", "window"]).sort_index()
        entry = {
            "coverage80": float(part.coverage80.mean()),
            "width80": float(part.width80.mean()),
        }
        if arm != "own":
            for metric in ("SQL", "MASE"):
                out = paired(base, part, metric)
                entry[metric] = {
                    "geomean": out["geomean"],
                    "ci_windows": list(out["ci_windows"]),
                    "ci_tasks": list(out["ci_tasks"]),
                    "tasks_lower": out["tasks_lower"],
                    "per_task": out["table"]["ratio"].round(4).to_dict(),
                }
            sql = entry["SQL"]
            entry["candidate"] = bool(
                sql["geomean"] <= 0.98
                and sql["ci_windows"][1] < 1
                and abs(entry["coverage80"] - 0.8) < abs(summary["arms"]["own"]["coverage80"] - 0.8)
            )
        summary["arms"][arm] = entry
    return {"summary": summary, "windows": frame}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--run-name", default="tabsil-fr-v12-fev-default", help="the fev_run.py run to read")
    p.add_argument("--run-id", default="", help="its MLflow run id (instead of finding it by name)")
    p.add_argument("--folder", default="", help="a local run folder of analyze.fetch instead")
    p.add_argument("--out", default="/tmp/forecast_calibration")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    use_mlflow = "MLFLOW_RUN_ID" in os.environ
    if args.folder:
        folder = Path(args.folder)
    else:
        import mlflow
        from analyze import fetch

        run_id = args.run_id
        if not run_id:
            experiment = mlflow.get_run(os.environ["MLFLOW_RUN_ID"]).info.experiment_id
            found = mlflow.search_runs(
                [experiment], filter_string=f"tags.mlflow.runName = '{args.run_name}'"
            )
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
    if use_mlflow:
        import mlflow

        with mlflow.start_run(run_id=os.environ["MLFLOW_RUN_ID"]):
            mlflow.log_artifact(str(out / "summary.json"), "directions_reads/forecast_calibration")
            mlflow.log_artifact(str(out / "windows.csv"), "directions_reads/forecast_calibration")
            mlflow.log_artifact(__file__, "code/directions_reads")


if __name__ == "__main__":
    main()
