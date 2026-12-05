# Forecast research scripts

The measurements of [`training/docs/forecast-research.md`](../../docs/forecast-research.md): why `TabSilForecaster` is weaker on fev-bench with the 1.5 weights than with v1.2's, which inference changes help, and what a short fine-tuning on sorted-split tables does. Nothing here changes `tabsil`; an arm that is kept would move into the package as an option.

| Script | What it does | Where it runs |
| --- | --- | --- |
| `fev_run.py` | The fev suite of `eval.py --suite fev` (10 tasks, every window, the Seasonal Naive check, the Elo pools) with one forecast arm, keeping every window's truth, point forecast, quantiles and seasonal error (`arrays/<task>.npz`, `series.csv`). It stops if SQL or MASE recomputed from the kept arrays differ from fev's | `job.yaml`, 1x H100, about 35 minutes |
| `d1_forecast.py` | D1, the synthetic trend check of the v2 tiers (365 context steps, horizon 56, linear, exponential and piecewise trends), for the arms in `D1_ARMS` | `job.yaml` with `FR_SCRIPT=d1_forecast`, a few minutes |
| `arms.py` | The forecast arms: the tier-1 arms (`default`, `no-target-power`, `standard`, `plain8`, `plain`, each with `+trend`) and the arms of this unit (`NEW_ARMS`) | imported by the two above |
| `analyze.py` | Readings of finished runs from their files: `fetch` (MLflow artifacts to a local folder), `paired` (per-task ratios, the geometric mean and its intervals), `diagnose` (SQL per quantile and per third of the horizon, bias, coverage, width), `combine` (the quantile average of runs, scored and given Elo like a run), `splice` (a run of some tasks in place of the same tasks of another), `width` (forecasts narrowed or widened around the median), `split` (by whether the truth goes above the context's maximum), `whatif` (the Elo with some tasks moved) | locally, seconds |
| `common.py` | The weights spec (`FR_MODEL`), the device and the output folder | |

Run a job from the repository root (submit from a frozen copy of the commit, `git archive HEAD src training/src training/scripts/forecast_research | tar -x -C <dir>`, so that later edits do not enter queued jobs):

```
databricks air run -f training/scripts/forecast_research/job.yaml -o json \
  --override mlflow_experiment_directory=/Workspace/Users/<user>/pfn-cookbook \
  --override mlflow_run_name=tabsil-fr-v15-fev-default \
  --override env_variables.FR_MODEL=hf://aiden-jeon/tabsil-1-5@v1.5 \
  --override env_variables.FR_ARM=default
```

`FR_TASKS=ecdc_ili` and `FR_WINDOWS=2` shorten a run for a check. Read the results locally (the uv environment of `tabsil-train`; `--frozen` keeps `uv.lock` as committed):

```
uv run --frozen --package tabsil-train python training/scripts/forecast_research/analyze.py fetch --run-id <MLflow run> --name v15
uv run --frozen --package tabsil-train python training/scripts/forecast_research/analyze.py paired --a v15 --b v12
```

The tests are `training/tests/test_forecast_research.py` (a tiny randomized model; neither fev nor its data).
