"""fev-bench with one forecast arm, keeping every window's forecasts for diagnosis.

The suite is `eval.py --suite fev`'s (`tabsil_train.benchmarks.forecast.fevbench.run`: every
window of the 10 tasks, our Seasonal Naive check against fm-agent-bench, the comparison table and
the Elo pools), run with the forecaster of `--arm` (`arms.make_forecaster`) on the weights
`--model` (default `FR_MODEL`), seed 0 and the weights' member count, as the suite runs it.
Besides the suite's files (`fev/windows.csv`, `comparison.csv`, `elo.csv`, `summary.json`), every
TabSil window's forecasts are kept:

- `arrays/<task>.npz`: per window i the arrays `w<i>_ids` (series ids in fev's order), `w<i>_y`
  (the truth, series x horizon), `w<i>_point` (the point forecast), `w<i>_q` (series x horizon x
  the 9 quantile levels) and `w<i>_scale` (fev's in-sample seasonal error per series, the SQL and
  MASE denominator)
- `series.csv`: per (task, window, series) the context statistics of `context_stats`
- `quantile_sql.csv`: per (task, window) fev's SQL at each quantile level

Each window's SQL and MASE are recomputed from the arrays and the run stops if they differ from
fev's by more than `CHECK_TOLERANCE` (relative), so the arrays are the forecasts fev scored.

    python fev_run.py --arm default --model hf://aiden-jeon/tabsil-1-5@v1.5
    python fev_run.py --arm default --tasks ecdc_ili --windows 2  # a quick check

On AI Runtime (`MLFLOW_RUN_ID` set) everything is logged to the platform's run: the suite's files
under `eval/fev` (as `eval.py` logs them) and the arrays under `forecast_research/`.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from arms import make_forecaster
from common import DEVICE, MODEL, OUT, load_model

from tabsil_train.benchmarks.forecast import fevbench

QUANTILE_LEVELS = fevbench.QUANTILE_LEVELS
# Largest relative difference between fev's window SQL / MASE and the ones from the kept arrays
CHECK_TOLERANCE = 1e-9


# ---------------------------------------------------------------------------
# What is kept per window
# ---------------------------------------------------------------------------
def _lists(column) -> list[np.ndarray]:
    return [np.asarray(v, dtype=float) for v in column]


def seasonal_error(pasts: list[np.ndarray], seasonality: int) -> np.ndarray:
    """fev 0.10.0's in-sample seasonal error per series (its
    `fev.metrics._abs_seasonal_error_per_item`): the mean of |y_t - y_(t-m)| over the whole past,
    pairs with a missing value left out, NaN for a series without such a pair. The check in
    `Capture` confirms that SQL and MASE recomputed with it equal fev's."""
    out = np.full(len(pasts), np.nan)
    for i, y in enumerate(pasts):
        if len(y) > seasonality:
            diffs = np.abs(y[seasonality:] - y[:-seasonality])
            if np.isfinite(diffs).any():
                out[i] = float(np.nanmean(diffs))
    return out


def _slope(y: np.ndarray) -> float:
    """Least-squares slope per step of y on its index (NaN for fewer than 2 values)."""
    if len(y) < 2:
        return float("nan")
    t = np.arange(len(y), dtype=float)
    t -= t.mean()
    return float((t * (y - y.mean())).sum() / (t**2).sum())


def context_stats(
    past: np.ndarray, max_context_length: int, seasonality: int, horizon: int, scale: float
) -> dict:
    """Statistics of one series' context as the forecaster keeps it (filled forward then backward,
    the last `max_context_length` values), in units of `scale` where they are levels or slopes:

    - `n_past`, `n_ctx`: the past's length and the kept context's
    - `ctx_min`, `ctx_max`, `ctx_mean`, `ctx_std`, `last` (original units)
    - `recent`, `previous`: the means of the last k values and of the k before them, with
      k = max(seasonality, horizon); `level_change` = (recent - previous) / scale
    - `slope_all`, `slope_recent`: least-squares slope over the kept context and over its last
      4k values, as the rise over one horizon in units of `scale` (slope x horizon / scale)
    """
    y = pd.Series(past).ffill().bfill().fillna(0.0).to_numpy()[-max_context_length:]
    k = max(int(seasonality), int(horizon), 1)
    recent = y[-k:].mean()
    previous = y[-2 * k : -k].mean() if len(y) > k else np.nan
    unit = scale if np.isfinite(scale) and scale > 0 else np.nan
    return {
        "n_past": len(past),
        "n_ctx": len(y),
        "ctx_min": float(y.min()),
        "ctx_max": float(y.max()),
        "ctx_mean": float(y.mean()),
        "ctx_std": float(y.std()),
        "last": float(y[-1]),
        "recent": float(recent),
        "previous": float(previous),
        "level_change": float((recent - previous) / unit),
        "slope_all": float(_slope(y) * horizon / unit),
        "slope_recent": float(_slope(y[-4 * k :]) * horizon / unit),
    }


def window_arrays(task, window, predictions, max_context_length: int) -> dict:
    """The arrays and series statistics of one window's TabSil forecasts (module docstring)."""
    target = task.target_columns[0]
    past, _ = window.get_input_data()
    truth = window.get_ground_truth()
    pred = predictions[target]
    ids = [str(v) for v in truth[task.id_column]]
    if [str(v) for v in past[task.id_column]] != ids:
        raise ValueError(f"{task.task_name}: past and truth series differ in order")
    y = np.stack(_lists(truth[target]))
    point = np.stack(_lists(pred["predictions"]))
    q = np.stack([np.stack(_lists(pred[str(level)])) for level in QUANTILE_LEVELS], axis=-1)
    pasts = _lists(past[target])
    scale = seasonal_error(pasts, task.seasonality)
    stats = [
        {"item": item, **context_stats(p, max_context_length, task.seasonality, task.horizon, s)}
        for item, p, s in zip(ids, pasts, scale, strict=True)
    ]
    return {"ids": np.asarray(ids), "y": y, "point": point, "q": q, "scale": scale, "stats": stats}


def sql_mase(arrays: dict) -> tuple[float, float]:
    """A window's SQL and MASE from its arrays, as fev computes them: the scaled losses are
    averaged over the series and steps where they are defined (a series with an undefined or
    zero seasonal error is left out, as fev's `_safemean` does)."""
    y, q, point, scale = arrays["y"], arrays["q"], arrays["point"], arrays["scale"]
    levels = np.asarray(QUANTILE_LEVELS)
    ql = 2 * np.abs((y[..., None] - q) * ((y[..., None] <= q) - levels))
    with np.errstate(divide="ignore", invalid="ignore"):
        sql = ql / scale[:, None, None]
        mase = np.abs(y - point) / scale[:, None]
    sql = np.where(np.isfinite(sql), sql, np.nan)
    mase = np.where(np.isfinite(mase), mase, np.nan)
    return float(np.nanmean(np.nanmean(sql, axis=(0, 1)))), float(np.nanmean(mase))


class Capture:
    """Replaces `fevbench.predict_tabsil` while active, so that `fevbench.run` scores the
    forecasts as always and every TabSil window's arrays are kept (`self.windows`: (task name,
    window index, arrays, per-quantile SQL))."""

    def __init__(self, max_context_length: int) -> None:
        self.max_context_length = max_context_length
        self.windows: list[tuple[str, int, dict, dict]] = []
        # time spent keeping and checking the arrays, inside fev's per-window `seconds`
        self.seconds = 0.0
        self._original = None

    def __enter__(self) -> Capture:
        self._original = fevbench.predict_tabsil
        fevbench.predict_tabsil = self._predict
        return self

    def __exit__(self, *exc) -> None:
        fevbench.predict_tabsil = self._original

    def _predict(self, forecaster, task, window):
        from fev.metrics import get_metric

        predictions = self._original(forecaster, task, window)
        t0 = time.perf_counter()
        index = task.cutoffs.index(window.cutoff)
        arrays = window_arrays(task, window, predictions, self.max_context_length)
        clean = task.clean_and_validate_predictions(predictions)
        per_q = window.compute_metrics(
            clean,
            [get_metric("SQL"), get_metric("MASE")],
            task.seasonality,
            task.quantile_levels,
            per_quantile_scores=True,
        )
        sql, mase = sql_mase(arrays)
        for name, mine in (("SQL", sql), ("MASE", mase)):
            ref = float(per_q[name])
            if abs(mine - ref) > CHECK_TOLERANCE * max(1.0, abs(ref)):
                raise ValueError(
                    f"{task.task_name} window {index}: {name} from the kept arrays {mine} differs"
                    f" from fev's {ref}"
                )
        self.windows.append((task.task_name, index, arrays, per_q))
        self.seconds += time.perf_counter() - t0
        return predictions


def save_arrays(windows: list, out_dir: Path) -> None:
    """`arrays/<task>.npz`, `series.csv` and `quantile_sql.csv` (module docstring)."""
    folder = out_dir / "arrays"
    folder.mkdir(parents=True, exist_ok=True)
    by_task: dict[str, dict] = {}
    series, quantiles = [], []
    for task, index, arrays, per_q in windows:
        keep = by_task.setdefault(task, {})
        for name in ("ids", "y", "point", "q", "scale"):
            keep[f"w{index}_{name}"] = arrays[name]
        series += [{"task": task, "window": index, **s} for s in arrays["stats"]]
        quantiles.append({"task": task, "window": index, **per_q})
    for task, keep in by_task.items():
        np.savez_compressed(folder / f"{task}.npz", **keep)
    pd.DataFrame(series).to_csv(out_dir / "series.csv", index=False)
    pd.DataFrame(quantiles).to_csv(out_dir / "quantile_sql.csv", index=False)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--arm", default=os.environ.get("FR_ARM", "default"))
    parser.add_argument("--model", default=MODEL, help="weights spec (default FR_MODEL)")
    parser.add_argument("--tasks", default=os.environ.get("FR_TASKS", ""))
    parser.add_argument(
        "--windows",
        type=int,
        default=int(os.environ["FR_WINDOWS"]) if os.environ.get("FR_WINDOWS") else None,
        help="only the last N windows of each task (a quick check)",
    )
    parser.add_argument("--out-dir", default=OUT)
    return parser.parse_args(argv)


def main(argv=None) -> None:
    from tabsil_train.utils import mlflow_eval_run

    args = parse_args(argv)
    use_mlflow = "MLFLOW_RUN_ID" in os.environ
    # the code that ran (this script, tabsil, tabsil_train) and the FR_* settings are logged first
    with mlflow_eval_run(use_mlflow, __file__, "FR_", "tabsil"):
        run(args, use_mlflow)


def run(args: argparse.Namespace, use_mlflow: bool) -> None:
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()] or None
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, borders = load_model(args.model)
    forecaster = make_forecaster(model, borders, args.arm, device=DEVICE, random_state=0)
    print(
        f"fev: arm {args.arm}, model {args.model}, tasks {tasks or list(fevbench.TASKS)},"
        f" windows {args.windows or 'all'}, context {forecaster.max_context_length},"
        f" device {DEVICE}",
        flush=True,
    )
    t0 = time.perf_counter()
    with Capture(forecaster.max_context_length) as capture:
        summary = fevbench.run(
            forecaster, tasks, args.windows, out_dir / "fev", log=lambda s: print(s, flush=True)
        )
    save_arrays(capture.windows, out_dir)
    summary["arm"], summary["model"] = args.arm, args.model
    summary["wall_seconds"] = time.perf_counter() - t0
    summary["capture_seconds"] = capture.seconds  # included in tabsil_seconds
    (out_dir / "fev" / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    elo = pd.read_csv(out_dir / "fev" / "elo.csv")
    print(f"\nElo (Seasonal Naive = 1000):\n{elo.round(1).to_string(index=False)}", flush=True)
    print(f"TabSil time {summary['tabsil_seconds']:.0f}s, wall {summary['wall_seconds']:.0f}s")
    if use_mlflow:
        log_mlflow(args, summary, out_dir)


def log_mlflow(args: argparse.Namespace, summary: dict, out_dir: Path) -> None:
    """Params, metrics and files of the run, into the active MLflow run (`main`)."""
    import mlflow

    mlflow.log_params(
        {
            "suite": "fev",
            "forecast_arm": args.arm,
            "regressor_path": args.model,
            "seed": 0,
            "fev_windows": args.windows or "all",
            "fev_tasks": ",".join(summary["tasks"]),
        }
    )
    mlflow.log_metrics(
        {
            **{f"fev_elo_{k}": v["elo"] for k, v in summary["elo"].items()},
            **{
                f"fev_{m}_{t}": v
                for m, by_task in summary["task_mean"].items()
                for t, v in by_task.items()
            },
            "fev_tabsil_seconds": summary["tabsil_seconds"],
            "fev_imputed_pct": 100 * summary["imputed"],
        }
    )
    for path in sorted((out_dir / "fev").glob("*")):
        mlflow.log_artifact(str(path), "eval/fev")
    mlflow.log_artifacts(str(out_dir / "arrays"), "forecast_research/arrays")
    for name in ("series.csv", "quantile_sql.csv"):
        mlflow.log_artifact(str(out_dir / name), "forecast_research")
    here = Path(__file__).resolve().parent
    for path in sorted(here.glob("*.py")):
        mlflow.log_artifact(str(path), "code/forecast_research")


if __name__ == "__main__":
    main()
