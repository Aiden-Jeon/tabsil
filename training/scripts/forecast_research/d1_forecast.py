"""D1: does the forecaster continue a trend beyond the context's index range?

The diagnostic of the v2 plan for priors and tasks (branch `Aiden-Jeon/v2-tier2`,
`training/scripts/v2_prior_diag/d1_forecast.py`), unchanged in its series and metrics so that its
numbers compare with tiers 1 and 2. Synthetic daily series: level + trend + weekly and monthly
seasonality + noise, 365 context steps and a horizon of 56, 4 seeds. Trend strength is the
trend's rise over the horizon in units of the noise sd (0 = control). Metrics per series:

- trend capture: (mean forecast - mean of the last 28 context values) over the same for the true
  future mean (1 = the trend continues, 0 = flat)
- MASE (seasonal period 7) of the forecaster's median, of seasonal naive, and of least squares on
  [index, weekly and monthly sin/cos] (a linear model that extrapolates by construction)
- the largest forecast minus the largest context value

`D1_ARMS` (comma-separated arm names of `arms.py`) picks the recipes; tier 2 read the pilot's
weights with `default`, `no-target-power` and `plain8`. Writes `d1_forecast_<arm>.csv` (per series)
and `d1_summary.csv` (means over seeds) to `FR_OUT`, and logs them to the platform's MLflow run.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from arms import make_forecaster
from common import DEVICE, MODEL, OUT, load_model

L, H = 365, 56
SEEDS = range(4)
ARMS = [a.strip() for a in os.environ.get("D1_ARMS", "default").split(",") if a.strip()]


def series(kind: str, strength: float, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(L + H, dtype=float)
    noise_sd = 1.0
    season = 2.0 * np.sin(2 * np.pi * t / 7) + 1.5 * np.sin(2 * np.pi * t / 30.4 + 1.0)
    if kind == "linear":
        trend = strength * noise_sd * t / H
    elif kind == "exp":  # same rise over the horizon at the end, growing
        r = 0.01
        trend = strength * noise_sd * (np.exp(r * t) - 1) / (np.exp(r * (L + H)) - np.exp(r * L))
    elif kind == "piecewise":  # flat, then a slope change at 70% of the context
        k = int(0.7 * L)
        trend = strength * noise_sd * np.maximum(t - k, 0) / H
    else:
        raise ValueError(kind)
    return 10 + trend + season + rng.normal(0, noise_sd, L + H)


def design(t: np.ndarray) -> np.ndarray:
    return np.column_stack(
        [np.ones_like(t), t] + [f(2 * np.pi * t / p) for p in (7, 30.4) for f in (np.sin, np.cos)]
    )


CELLS = [
    (kind, strength)
    for kind in ("linear", "exp", "piecewise")
    for strength in (0.0, 2.0, 5.0, 15.0)
    if kind == "linear" or strength > 0
]


def run_arm(arm: str, fc) -> pd.DataFrame:
    rows = []
    t0 = time.time()
    ts = pd.date_range("2020-01-01", periods=L + H, freq="D")
    for kind, strength in CELLS:
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            y = series(kind, strength, rng)
            ctx = pd.DataFrame({"timestamp": ts[:L], "target": y[:L]})
            pred = fc.fit(ctx).predict(horizon=H)
            p = pred["predictions"].to_numpy(float)[:H]
            true = y[L:]
            last = y[L - 28 : L].mean()
            denom = true.mean() - last
            capture = (p.mean() - last) / denom if abs(denom) > 0.5 else np.nan
            scale = np.abs(y[7:L] - y[: L - 7]).mean()
            snaive = np.array([y[L - 7 + (h % 7)] for h in range(H)])
            t = np.arange(L + H, dtype=float)
            beta, *_ = np.linalg.lstsq(design(t[:L]), y[:L], rcond=None)
            ols = design(t[L:]) @ beta
            rows.append(
                dict(
                    arm=arm,
                    kind=kind,
                    strength=strength,
                    seed=seed,
                    capture=capture,
                    mase_tabsil=np.abs(p - true).mean() / scale,
                    mase_snaive=np.abs(snaive - true).mean() / scale,
                    mase_ols=np.abs(ols - true).mean() / scale,
                    max_pred_minus_ctx_max=p.max() - y[:L].max(),
                    true_max_minus_ctx_max=true.max() - y[:L].max(),
                )
            )
        print(f"{arm} {kind} {strength} done {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Means over the seeds per (arm, kind, strength), with the largest forecast-over-context
    excess over the seeds, and the mean MASE over the 9 trend cells as kind `trend cells`."""
    groups = df.groupby(["arm", "kind", "strength"])
    out = groups.mean(numeric_only=True).drop(columns="seed")
    out["max_pred_minus_ctx_max_seed_max"] = groups.max_pred_minus_ctx_max.max()
    out = out.reset_index()
    trend = out[out.strength > 0].groupby("arm", as_index=False)[["mase_tabsil", "mase_snaive"]]
    cells = trend.mean().assign(kind="trend cells", strength=np.nan)
    return pd.concat([out, cells], ignore_index=True)


def main() -> None:
    from tabsil_train.utils import mlflow_eval_run

    use_mlflow = "MLFLOW_RUN_ID" in os.environ
    with mlflow_eval_run(use_mlflow, __file__, "FR_", "tabsil"):
        model, borders = load_model(MODEL)
        frames = []
        for arm in ARMS:
            df = run_arm(arm, make_forecaster(model, borders, arm, device=DEVICE))
            df.to_csv(Path(OUT) / f"d1_forecast_{arm}.csv", index=False)
            frames.append(df)
        summary = summarize(pd.concat(frames, ignore_index=True))
        summary.to_csv(Path(OUT) / "d1_summary.csv", index=False)
        print(summary.round(3).to_string(index=False), flush=True)
        if use_mlflow:
            import mlflow

            mlflow.log_params(
                {"diagnostic": "d1_forecast", "d1_arms": ",".join(ARMS), "regressor_path": MODEL}
            )
            for path in sorted(Path(OUT).glob("d1_*.csv")):
                mlflow.log_artifact(str(path), "forecast_research/d1")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    main()
