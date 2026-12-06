# Forecast research: `TabSilForecaster` on fev-bench with the 1.5 weights

**Status:** 2026-12-06, measured. Row 1 of section 4 (the forecaster on v1.2's weights) is draft PR #70 against main, and the second pilot seed (row 4) is read; the rest of section 4 waits for the user. This branch changes nothing in `tabsil`, uploads nothing to the Hub, and leaves the released defaults alone. 7.3 H100-h of the unit's 30.

The question: why the forecaster is weaker on fev-bench with the 1.5 weights (SQL Elo 1507) than with v1.2's (1583), what raises it, and what the next step would gain and cost. The reading is the paired SQL ratio against the 1.5 default on the same 129 windows (per task, the geometric mean over the 10 tasks, intervals); SQL Elo is the summary. The line to pass is v1.2's 1583, which costs nothing. The scripts are in [`training/scripts/forecast_research`](../scripts/forecast_research/README.md).

## Summary

| Forecaster | SQL Elo (place of 10) | MASE Elo | SQL ratio to 1.5 (window interval) | SQL ratio to v1.2 (window interval) | Cost |
| --- | --- | --- | --- | --- | --- |
| 1.5 weights (released) | 1507 (5th) | 1461 | 1 | 1.030 | |
| **v1.2 weights** (`aiden-jeon/tabsil@v1.2`) | **1583** (5th) | 1499 | 0.971 (0.959 to 0.985) | 1 | 0 H100-h |
| Pilot's weights: 1.5 fine-tuned on sorted-split tables, seed 11 | 1584 (5th) | 1556 | **0.943** (0.911 to 0.977) | 0.971 (0.945 to **1.001**) | 2.24 H100-h of training |
| The same, seed 12 | 1605 (5th) | 1544 | **0.936** (0.907 to 0.971) | 0.964 (0.939 to 0.995) | 2.21 H100-h of training |
| Quantile average of the pilot's (seed 11) and v1.2's forecasts | 1606 (4th) | 1514 | 0.948 (0.928 to 0.970) | **0.976** (0.963 to 0.991) | two fits per series |
| The same with seed 12 | **1616 (4th)** | 1535 | 0.945 (0.925 to 0.966) | **0.973** (0.960 to 0.988) | two fits per series |
| For comparison, in 1.5's pool (each refit moves them by up to 12): TabPFN-TS (v2) 1604, TimesFM-2.5 1707, TabPFN-TS-3 1752, Chronos-2 1841 | | | | | |

- **Why 1.5 is behind v1.2:** its forecast intervals are wider (by 5% to 33% on the tasks it lost), and the extra width costs in the windows where nothing unusual happens. It is not trend capture: neither set of weights continues a trend (D1), and v1.2 is not the better extrapolator.
- **Where TabSil loses to the field:** four tasks (rohlik_orders_1D, us_consumption_1M, ecdc_ili, redset_1H), on which TabPFN-TS (v2), TabPFN-TS-3, TimesFM-2.5 and Chronos-2 are each 10% to 37% better; TabPFN-TS (v2), with the same features, by 13% to 22%. Two have a trend, on which TabSil's median is 1.1 to 1.6 seasonal errors too low.
- **No inference change of the 1.5 weights reaches v1.2:** the average of 1.5's and v1.2's forecasts (1561), contexts of 10,240 or 32,768 steps (1507), and a width factor chosen on these tasks (0.8% at best).
- **The pilot reproduces tier 2 on the 1.5 weights:** SQL 5.7% lower (tier 2: 5.0%), Elo +77 (tier 2: +44), trend capture on D1 as tier 2's. It also narrows 1.5's intervals: to v1.2's width on ecdc_ili, below it on rohlik_orders_1D. Against v1.2 it is level in Elo, and the window interval of the ratio contains 1 (its upper end is 1.001). Its weights are forecaster-only: TabArena-Lite 1905 to 1236.
- **The best measured row is the average of the pilot's and v1.2's forecasts** (1606 and 1616 with the two seeds, ahead of TabPFN-TS (v2)), better than v1.2 on 7 and 8 of the 10 tasks. It was set up after the first pilot's reading, on the same tasks.
- **A second seed confirms the pilot** (section 4.1): the two seeds differ by 0.7% of SQL, against gains of 5.7% and 6.4% over 1.5, and both rows of section 4 that rest on the pilot hold on seed 12.
- **Done on the user's word of 2026-12-06:** the forecaster on v1.2's weights (+76 Elo, no GPU) is draft PR #70 against main; the second seed ran (2.8 H100-h). Still the user's: whether to keep forecaster-only weights (the pilot's, +77 and +98 over 1.5 for the two seeds; averaged with v1.2, +99 and +109), which needs a Hub upload and a default that points to it. Nothing measured here comes near TimesFM-2.5 (1707): the four weak tasks at TabPFN-TS (v2)'s level would give about 1663 (a what-if, section 4).

## Reading

- **The suite** is `eval.py --suite fev` ([docs/task-results.md](../../docs/task-results.md#forecasting-fev-bench)): 10 univariate fev-bench tasks, every rolling window (129), fev 0.10.0's SQL and MASE, the fm-agent-bench P7 pool, Elo over the task means with Seasonal Naive at 1000. Its Elo interval is about +200/−150 with 10 tasks, so the verdicts use the paired ratios.
- **A ratio** is b's task-mean SQL over a's on the same windows (below 1: b is better). Per task its 95% interval is a paired bootstrap over the task's windows (2,000 rounds). Over the tasks it is the geometric mean, with two intervals: windows resampled within every task (the noise of these windows, tasks fixed) and tasks resampled (the spread over tasks). `analyze.py paired`.
- **The runs** are `fev_run.py` jobs, which run the suite unchanged and keep every window's truth, quantiles, point forecast and seasonal error; a check stops a job if SQL or MASE recomputed from the kept arrays differ from fev's. The reruns of 1.5 and v1.2 reproduce the suite's earlier runs window by window (largest relative difference 0 in SQL and MASE), so the Hub tags `aiden-jeon/tabsil-1-5@v1.5` and `aiden-jeon/tabsil@v1.2` are the weights those numbers came from.

## 1. Diagnosis

### 1.1 1.5 against v1.2

v1.2 over 1.5, from the reruns (MLflow `9a8a31e7…` for 1.5, `370efc57…` for v1.2):

| Task | SQL ratio v1.2 / 1.5 | 95% interval | Windows where v1.2 is lower | MASE ratio |
| --- | --- | --- | --- | --- |
| rohlik_orders_1D | 0.903 | 0.843 to 0.972 | 5 of 5 | 0.988 |
| ecdc_ili | 0.910 | 0.849 to 0.956 | 10 of 10 | 0.948 |
| us_consumption_1M | 0.938 | 0.901 to 0.968 | 8 of 10 | 0.958 |
| ercot_1D | 0.969 | 0.926 to 1.005 | 13 of 20 | 0.971 |
| redset_1H | 0.974 | 0.950 to 0.991 | 9 of 10 | 0.991 |
| hospital | 0.995 | 0.989 to 1.001 | 3 of 4 | 0.997 |
| solar_1D | 0.998 | 0.986 to 1.012 | 4 of 10 | 1.004 |
| hospital_admissions_1D | 1.000 | 0.999 to 1.000 | 14 of 20 | 1.000 |
| solar_with_weather_1H | 1.010 | 0.961 to 1.064 | 6 of 20 | 1.018 |
| epf_be | 1.026 | 0.978 to 1.080 | 11 of 20 | 1.052 |
| **Geometric mean** | **0.971** | windows 0.959 to 0.985; tasks 0.946 to 0.995 | 8 of 10 tasks | 0.992 |

- **The drop is real and concentrated.** v1.2 is better on 8 of 10 tasks, on every window of rohlik_orders_1D and ecdc_ili, and the interval over windows excludes 1.
- **It is a drop of the quantiles, not of the median.** The MASE ratio, which reads only the point forecast, is 0.992 overall and near 1 on rohlik_orders_1D (0.988), where the SQL ratio is 0.903.

What the kept forecasts show (`analyze.py diagnose`; scale = the series' in-sample seasonal error, the SQL denominator; means over windows):

| Task | Run | SQL at 0.1 / 0.5 / 0.9 | 80% interval width (scales) | Median bias (scales) | Truth below the 0.5 / 0.9 quantile | Truth above the context maximum |
| --- | --- | --- | --- | --- | --- | --- |
| rohlik_orders_1D | 1.5 | 0.86 / 1.55 / 1.75 | 11.4 | −1.11 | 23% / 90% | 26% |
| | v1.2 | 0.79 / 1.53 / 1.37 | 9.3 | −1.15 | 23% / 91% | |
| ecdc_ili | 1.5 | 0.83 / 2.99 / 4.03 | 17.3 | −0.55 | 54% / 91% | 12% |
| | v1.2 | 0.83 / 2.83 / 3.40 | 13.0 | −0.82 | 51% / 89% | |
| us_consumption_1M | 1.5 | 1.47 / 2.20 / 1.45 | 7.1 | −1.57 | 23% / 70% | 67% |
| | v1.2 | 1.31 / 2.11 / 1.28 | 6.8 | −1.44 | 24% / 75% | |
| redset_1H | 1.5 | 0.60 / 1.54 / 2.21 | 6.1 | −0.77 | 55% / 95% | 2% |
| | v1.2 | 0.55 / 1.53 / 2.17 | 5.5 | −0.72 | 54% / 95% | |

- **1.5's intervals are wider**, by 5% to 33% on the five tasks where it lost most (ercot_1D 3.93 against 3.69), and the loss sits in the upper quantiles (0.7 to 0.9) on rohlik_orders_1D and ecdc_ili.
- **The extra width costs where nothing unusual happens.** Split by whether the truth of a series and window goes above the context's largest value (`analyze.py split`), the ratio 1.5 / v1.2 of the mean SQL over those series and windows is 1.15 (rohlik_orders_1D), 1.13 (ecdc_ili) and 1.05 (redset_1H) where the truth stays inside, and 1.02, 1.04 and 1.00 where it goes above. us_consumption_1M loses 6% to 7% in both groups.
- **Both weights under-forecast a rising series.** On rohlik_orders_1D and us_consumption_1M the truth lies above the median in 77% of the cases (50% for a calibrated median), the median is 1.1 to 1.6 scales too low, and on us_consumption_1M the truth exceeds the context's largest value in two thirds of the series and windows. That is D1's finding on real series (section 1.3).
- **The width is a part of the drop, not all of it.** Narrowing every forecast around its median by a factor c (`analyze.py width`; a diagnostic chosen on these tasks, not a candidate): the best common factor for 1.5, c = 0.8, lowers its SQL by 0.8%, and leaves it 2.1% behind v1.2; the best factor per task leaves it 1.0% behind. The same factor helps v1.2 by 0.5%. Narrowing helps the tasks with uncertain peaks and trends (rohlik_orders_1D 0.95, ecdc_ili 0.97, redset_1H 0.98 at c = 0.8) and hurts the regular ones (hospital 1.015, solar_1D 1.003, ercot_1D 1.006).

### 1.2 Against the other methods

Task-mean SQL of each method over 1.5's (below 1: the method is better). The other methods' per-window values are fm-agent-bench's (`fev_windows.csv`); TabPFN-TS-3's are the public task means (`fev_public.csv`).

| Task | v1.2 | TabPFN-TS (v2) | TabPFN-TS-3 | TimesFM-2.5 | Chronos-2 | Context steps (median) |
| --- | --- | --- | --- | --- | --- | --- |
| rohlik_orders_1D | 0.903 | 0.782 | 0.697 | 0.666 | 0.635 | 939 |
| us_consumption_1M | 0.938 | 0.818 | 0.878 | 0.830 | 0.757 | 726 |
| ecdc_ili | 0.910 | 0.822 | 0.864 | 0.778 | 0.798 | 125 |
| redset_1H | 0.974 | 0.867 | 0.879 | 0.897 | 0.896 | 2,016 |
| ercot_1D | 0.969 | 1.070 | 0.927 | 0.910 | 0.953 | 4,096 of 6,158 |
| solar_with_weather_1H | 1.010 | 0.978 | 0.933 | 1.153 | 1.086 | 4,096 of 49,396 |
| hospital | 0.995 | 0.998 | 0.966 | 0.975 | 0.984 | 54 |
| solar_1D | 0.998 | 0.999 | 0.983 | 1.012 | 0.971 | 211 |
| epf_be | 1.026 | 1.065 | 1.041 | 0.964 | 0.983 | 4,096 of 52,164 |
| hospital_admissions_1D | 1.000 | 1.013 | 0.999 | 1.002 | 0.999 | 1,436 |
| **Geometric mean** | 0.971 | 0.936 | 0.912 | 0.909 | 0.896 | |

- **Four tasks carry the gap**: rohlik_orders_1D, us_consumption_1M, ecdc_ili and redset_1H. Each of TabPFN-TS (v2), TabPFN-TS-3, TimesFM-2.5 and Chronos-2 is 10% to 37% better on each of them. Two of them have a trend, ecdc_ili has seasonal epidemics with irregular peaks, and redset_1H has the cases where the series leaves its range: in 25 of its 1,370 series and windows the truth goes above the context's largest value, and their mean SQL is 41, against 0.78 for the others, so these 2% of the cases carry half of the task's loss.
- **On the other six tasks the gap is smaller**: 0% to 4% to the best method on four of them, 9% on ercot_1D (TimesFM-2.5) and 7% on solar_with_weather_1H (TabPFN-TS-3), where 1.5 is ahead of Chronos-2 and TimesFM-2.5.
- **TabPFN-TS (v2) has the same features as TabSil's forecaster** (running index, calendar, FFT periods; section 1.4) and is 13% to 22% better on the four tasks. So on these tasks the gap is the tabular model's answer beyond the context, not the features. Its paper says it "does not extrapolate trends when future values fall outside the range of the conditioning set" either (arXiv 2501.02945, the qualitative evaluation, "Trend", Figure 4b), so the difference is in how the two models fall short. Not examined here: the TabPFN v2 regressor's quantiles (only its per-window SQL and MASE are on file) and its D1 reading. (my guess) It holds a level near the context's end where TabSil falls back toward the context (D1's capture −1.08). Its inference pipeline differs too: its own feature and target transforms, a context of 5,000.

### 1.3 D1: the trend beyond the context

D1 of the v2 tiers (synthetic daily series, 365 context steps, horizon 56, linear trend of strength 15; MASE, mean of 4 series seeds) on the 1.5 weights (job `636862283480665`, MLflow `bf075519…`) and v1.2's (job `328564831596739`, MLflow `2d75d58c…`), next to tier 2's reading of #14's weights:

| Arm | 1.5: trend capture | 1.5: MASE | v1.2: trend capture | v1.2: MASE | #14's run: MASE | Mean MASE of the 9 trend cells: 1.5 / v1.2 |
| --- | --- | --- | --- | --- | --- | --- |
| default | −1.08 | 10.63 | −1.54 | 12.96 | 12.76 | 3.96 / 3.90 |
| `no-target-power` | −0.92 | 9.89 | −1.48 | 12.63 | 12.46 | 3.89 / 3.79 |
| `plain8` | −0.75 | 9.33 | −1.22 | 11.36 | 10.25 | 3.52 / 3.33 |
| seasonal naive | | 3.67 | | 3.67 | 3.67 | 2.25 |
| least squares on index and seasonal terms | | 0.37 | | 0.37 | 0.37 | |

- **Neither weights continue a trend.** The forecast falls back toward the context (capture below 0, where 1 continues the trend and 0 holds the last level), as v1.1's and #14's did. Longer training on the same prior did not change this.
- **v1.2 is not the better extrapolator.** On the strongest linear trend it is further off than 1.5 (12.96 against 10.63) and over the 9 trend cells level with it (3.90 against 3.96). So what v1.2 gains on fev-bench is not trend capture, which agrees with section 1.1: 1.5's extra loss is its wider forecast where nothing unusual happens.

### 1.4 TabPFN-TS-3 against TabPFN-TS (v2)

From the primary sources (read 2026-12-05):

| | TabPFN-TS (v2) | TabPFN-TS-3 | Source |
| --- | --- | --- | --- |
| Checkpoint | the general TabPFN v2 regressor (`tabpfn-v2-regressor-2noar4o2.ckpt`) | a TabPFN-3 checkpoint "fine-tuned on synthetic time-series data" (`tabpfn-v3-regressor-v3_20260506_timeseries.ckpt`) | TabPFN-3 report (arXiv 2605.13986), section 3.3; fev `benchmarks/fev_bench/results/tabpfn-ts-3.csv`, `model_kwargs` |
| Features | running index, calendar, FFT periods (top 5); no lags of the target | the same three (`tabpfn-time-series` 1.1.0); FFT periods up to 12 | TabPFN-TS paper (arXiv 2501.02945) section 3.2; `tabpfn-time-series` CHANGELOG 1.1.0: "`AutoSeasonalFeature.max_top_k` default: 5 → 12" |
| Context | 4,096 in the paper ("gains diminish beyond 4096 points", for v2); 5,000 in the fev wrapper | 32,768 ("evaluated with up to 32k historical time steps") | paper; CHANGELOG 1.1.0: "`max_context_length` default: 4096 → 32768"; report section 3.3 |
| Covariates | known covariates as columns | the same, `use_covariates: true` | fev results `model_kwargs` |
| fev-bench, 100 tasks, SQL skill | 39.6% | 43.1% (2nd of the foundation models) | report Table 1(a) |

- **The 3.5-point gain cannot be split from the sources.** The checkpoint, the base model (TabPFN-3 against v2), the context and the FFT period count all changed at once, and no ablation is reported. The report says the time-series prior has "zero contamination from any specific real time series"; its generator is not described.
- **What it does say:** a time-series checkpoint of a tabular model, trained on synthetic series only and used with the same three features, is the form that reached 2nd place. That is the form of the pilot here (sorted-split tables) and of a forecaster-only weight file.
- (my inference) The fine-tuned checkpoint is a separate file, used only by the forecaster: the general TabPFN-3 classifier and regressor are not the time-series one.

## 2. Rows without training

Each arm's expectation and the decision for each outcome were written here before its run, except the first average (1.5 with v1.2): it was computed from the diagnosis runs before this document existed, with the rule in its row set before the computation.

| Row | Expected beforehand | Decision rule | Measured |
| --- | --- | --- | --- |
| **v1.2 weights for the forecaster** (`aiden-jeon/tabsil@v1.2`) | measured: 1583 | the line to pass | SQL Elo **1583** / MASE 1499; ratio to 1.5 0.971 (windows 0.959 to 0.985). 0 H100-h |
| Quantile average of 1.5 and v1.2 (two fits per series) | between the two; better than v1.2 on the tasks where 1.5 is better | kept only if better than v1.2 with the window interval below 1 | 1561 / 1509; ratio to v1.2 **1.010** (windows 1.003 to 1.017). Dropped. 0 H100-h (computed from the kept forecasts) |
| `ctx32768`: context up to 32,768 steps | changes only epf_be, ercot_1D and solar_with_weather_1H, whose series are longer than 4,096 (TabPFN-TS-3 uses 32,768 and is 7% better than 1.5 on ercot_1D and solar_with_weather_1H, 4% worse on epf_be; for TabPFN v2 the paper saw little gain beyond 4,096). Within ±3% per task, ±1% over the suite; sign unknown | a candidate setting only if the three tasks' geometric mean is below 0.98 with the window interval below 1 and none of the three is worse by more than 2%; otherwise recorded and dropped | the three tasks 0.986 (windows 0.945 to 1.032): solar_with_weather_1H **0.934**, ercot_1D 0.983, epf_be **1.043**; the suite 0.996 (0.983 to 1.010), SQL Elo 1507, MASE 1482. Dropped by the rule. 0.16 H100-h |
| `ctx10240`: context up to 10,240 steps, the largest table of 1.5's stage 2 | as `ctx32768`, between it and the default | as `ctx32768` | the three tasks 1.003 (0.963 to 1.049): solar_with_weather_1H 0.975, ercot_1D 0.983 (its series are shorter than 10,240, so as `ctx32768`), epf_be 1.053; the suite 1.001, SQL Elo 1507. Dropped. 0.09 H100-h |

Not run, with the reason:

- **A wider or narrower forecast** (a spread factor or a per-series calibration from a backtest on the context): the best factor per task, chosen on the scored tasks, leaves 1.5 1.0% behind v1.2 (section 1.1), so no width rule reaches the line.
- **More members** (16 instead of 8): they reduce the members' sampling noise, not the width or the bias found in section 1.1; expected below 0.5% of SQL (about 10 Elo), below what the user has called worth a run.
- **The tier-1 arms** (`no-target-power`, `standard`, `plain8`, a line fitted outside the model): measured on v1.1, #14's and the tier-2 weights, none better than the default (v2-findings).

## 3. Pilot

Tier 2's pilot from the 1.5 weights (job `185225611660063`, MLflow `b2345ca5…`, `tabsil-fr-pilot-v15`): `graph_scm_task_probe` (every regression table a sorted split, every classification table an outlier table; `priors/transforms/tasks.py`, carried over from the tier-2 branch), 2,000 steps at batch 32 on one H100, tables of 400 to 2,048 rows, stage 2's other settings (lr 1e-4, 1% warmup, weight average of 10 snapshots), seed 11, from `runs:/f3156150…/checkpoints/step_0040000.pt`. Its params equal those of tier 2's pilot (`485af416…`) except the start. Read like tier 2's: `model/final.pt` on fev-bench (default recipe), D1 (default, `no-target-power`, `plain8`) and TabArena-Lite (`--member-kinds numeric-cycle --categories counts`, one H100).

Written before the results:

- **Expected:** tier 2's pilot from #14's weights gave a SQL ratio of 0.950 against its start (Elo 1538 to 1582; rohlik_orders_1D 0.72, us_consumption_1M 0.87, ercot_1D 0.95, redset_1H 0.96), D1's linear trend from MASE 12.46 to 0.66 without the target transform, and TabArena-Lite 1808 to 1252. If the gain carries over to 1.5, the ratio against 1.5 is about 0.95 and the Elo about 1550 to 1590. Whether that passes v1.2 is open: v1.2 is at 0.971 against 1.5, so the pilot has to be about 2% better than v1.2, and its extra width (section 1.1) is not what the sorted-split tables train.
- **Decision by the result**, read as the paired ratio pilot / v1.2:
  - below 1 with the window interval below 1: the pilot's weights are a forecaster-only candidate, and the next step is the user's decision on keeping such weights (section 4)
  - an interval that contains 1: v1.2's weights stay the best row; the pilot is recorded
  - pilot / 1.5 at or above 1: the sorted-split tables do not help the 1.5 weights; that line stops
- **TabArena-Lite of the pilot's weights is a record, not a guard:** the weights would be used by the forecaster only. Expected far below 1.5 (tier 2: 1808 to 1252), since every classification table was an outlier table.

The training run: 8,050 s on one H100 (2.24 H100-h; tier 2's pilot 2.26), 3.8 s per step, data wait 0% to 2%; loss 0.85 over the first 50 steps, 0.16 at the end; validation loss 0.138 (classification 0.194, regression 0.083).

**D1** (job `412804440754922`, MLflow `98ba9d33…`; MASE, mean of 4 series seeds):

| Arm | Weights | Linear 15: trend capture | Linear 15 | Exponential 15 | Piecewise 15 | Linear 5 | No trend | Mean of the 9 trend cells | Piecewise 15: largest forecast minus largest context value (truth 14.1) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| default | 1.5 | −1.08 | 10.63 | 5.82 | 6.07 | 4.47 | 0.510 | 3.96 | 0.1 |
| default | pilot | 0.43 | **2.95** | 3.50 | 3.90 | 0.90 | 0.511 | **1.74** | 0.0 |
| `no-target-power` | 1.5 | −0.92 | 9.89 | 5.86 | 6.13 | 4.40 | 0.509 | 3.89 | 2.9 |
| `no-target-power` | pilot | 1.39 | 2.04 | 1.62 | 1.52 | 0.96 | 0.510 | 1.15 | 23.5 |
| `plain8` | 1.5 | −0.75 | 9.33 | 5.18 | 5.24 | 4.19 | 0.510 | 3.52 | 4.0 |
| `plain8` | pilot | 1.50 | 2.62 | 2.84 | 4.03 | 1.25 | 0.512 | 1.62 | 53.9 |
| seasonal naive | | | 3.67 | 4.36 | 4.59 | 1.62 | 0.858 | 2.25 | |

- **The pilot continues a trend from the 1.5 weights as it did from #14's.** With the default recipe the numbers are close to tier 2's (trend capture 0.43 against 0.42, linear-15 MASE 2.95 against 2.97, mean of the trend cells 1.74 against 1.77), and the series without a trend is unchanged.
- **Without the target transform it overshoots more than tier 2's pilot did**: capture 1.39 against 0.93, and on the piecewise trend a forecast 23.5 above the context's maximum where the truth is 14.1 (tier 2's pilot 12.8, its probe 32.8). The default recipe's cap holds the median at the context's range, as before.

**fev-bench** (job `988213333833712`, MLflow `4e949a67…`; 129 windows, none imputed). Per task, the pilot against 1.5 and against v1.2, the average of the pilot's and v1.2's forecasts against v1.2, and tier 2's pilot against #14's weights:

| Task | Pilot / 1.5 (window interval) | Windows lower | Pilot / v1.2 (window interval) | Average / v1.2 | Tier 2: pilot / #14 |
| --- | --- | --- | --- | --- | --- |
| rohlik_orders_1D | **0.710** (0.526 to 0.962) | 4 of 5 | 0.786 (0.624 to 1.032) | 0.874 | 0.722 |
| ecdc_ili | **0.867** (0.814 to 0.914) | 10 of 10 | 0.953 (0.933 to 0.980) | 0.966 | 1.028 |
| ercot_1D | 0.924 (0.822 to 0.999) | 15 of 20 | 0.953 (0.884 to 1.007) | 0.965 | 0.945 |
| us_consumption_1M | 0.942 (0.884 to 1.028) | 4 of 10 | 1.005 (0.947 to 1.091) | 0.982 | 0.873 |
| redset_1H | 0.966 (0.932 to 0.995) | 7 of 10 | 0.992 (0.948 to 1.028) | 0.990 | 0.964 |
| hospital_admissions_1D | 1.001 (1.000 to 1.002) | 7 of 20 | 1.001 | 1.000 | 1.001 |
| hospital | 1.002 (0.989 to 1.013) | 2 of 4 | 1.007 | 0.999 | 1.004 |
| solar_1D | 1.007 (0.985 to 1.031) | 6 of 10 | 1.009 | 1.001 | 1.011 |
| solar_with_weather_1H | 1.011 (0.970 to 1.070) | 11 of 20 | 1.002 | 0.990 | 0.990 |
| epf_be | **1.049** (0.989 to 1.118) | 6 of 20 | 1.023 | 1.002 | 1.004 |
| **Geometric mean, SQL** | **0.943** (windows 0.911 to 0.977; tasks 0.872 to 0.999) | 5 of 10 tasks | **0.971** (windows 0.945 to 1.001; tasks 0.920 to 1.004) | **0.976** (windows 0.963 to 0.991; tasks 0.949 to 0.994) | 0.950 (0.929 to 0.977) |
| Geometric mean, MASE | 0.965 (0.936 to 0.994) | | 0.973 (0.942 to 1.004) | 0.978 (0.962 to 0.994) | 0.950 |
| SQL Elo / MASE Elo | 1507 → **1584** / 1461 → 1556 | | 1583 → 1584 | 1583 → **1606** / 1514 | 1538 → 1582 |

- **The gain carries over to the 1.5 weights and is a little larger:** 5.7% of SQL against tier 2's 5.0%, +77 Elo against +44. The same tasks gain (rohlik_orders_1D, ercot_1D, us_consumption_1M, redset_1H), and ecdc_ili, which tier 2's pilot left 3% worse, now gains 13%.
- **It repairs both problems of section 1.1 in part.** On ecdc_ili the 80% interval narrows from 17.3 to 12.8 scales (v1.2: 13.0), on rohlik_orders_1D from 11.4 to 7.0 and its median bias from −1.11 to −0.83 scales; on us_consumption_1M the share of the truth above the 0.9 quantile falls from 30% to 13%, though its SQL stays at v1.2's. It costs epf_be 5%, where the median moves too high (bias +0.20 against +0.15).
- **Against v1.2 it is level:** Elo 1584 against 1583, the SQL ratio 0.971 with a window interval up to 1.001, better on 4 of 10 tasks. By the rule written above, v1.2's weights stay the best row and the pilot is recorded.

**Written after the pilot's fev reading and before its computation:** the quantile average of the pilot's and v1.2's forecasts (two fits per series, computed from the kept forecasts). Expected: better than both on SQL where they err in different directions (the pinball loss is convex, so the average's loss is at most the mean of the two); overall a ratio to v1.2 of about 0.96 to 0.98. Decision: a row of the next-step table if it beats v1.2 with the window interval below 1 and the SQL Elo is above 1583; otherwise recorded.

- **Result: a row.** 0.976 against v1.2 (windows 0.963 to 0.991), better on 7 of 10 tasks, SQL Elo 1606, 4th of 10, ahead of TabPFN-TS (v2) (1596 in that pool). The pilot alone has the lower geometric mean (0.971) but gains on fewer tasks, and the Elo counts tasks won. Two caveats: the average was set up after the pilot was read, not planned before the runs, and is scored on the same 10 tasks; and it rests on one fine-tuning seed.

**TabArena-Lite of the pilot's weights** (a record; job `826859660292671`, MLflow `de5145f7…`, one H100, 51 datasets, none imputed; paired with 1.5's reading at the tag, MLflow `10e12e59…`, by `paired_report.py`):

| Group | Elo, 1.5 → pilot | G against 1.5 (95% CI) | Better / worse |
| --- | --- | --- | --- |
| all | 1905 → **1236** | 1.256 (1.170 to 1.353) | 2 / 49 |
| classification | 1880 → 1102 | 1.347 (1.241 to 1.478) | 2 / 36 |
| regression | 2294 → 1973 | 1.022 (1.013 to 1.033) | 0 / 13 |

- As expected (tier 2: 1808 to 1252, G 1.220): every classification table of the fine-tuning was an outlier table, and every regression table a sorted split. The pilot's weights can only be forecaster-only weights; regression on ordinary tables is 2% worse too, so they are not a regressor either.

## 4. Next steps

Each row: the gain in SQL Elo on this suite (±150 to ±230 per run, so the paired ratio is the reading) and its basis, the cost, and what it changes. "Measured" rows have a run behind them; the others are estimates.

| # | Step | Gain | Basis | Cost | What it changes, who decides |
| --- | --- | --- | --- | --- | --- |
| 1 | **The forecaster on v1.2's weights** (`TabSilForecaster()` loads `aiden-jeon/tabsil@v1.2`; classification and regression stay on 1.5) | **+76** (1507 → 1583) | measured; ratio 0.971 (windows 0.959 to 0.985), better on 8 of 10 tasks | 0 H100-h; a `forecast` entry in `tabsil.recipe.HUB_REPOS` used by the forecaster, a test, the forecasting table of docs/task-results.md (a release) | the forecaster's default weights; reverses the user's choice of 2026-12-05 ("예측도 일단 바꿔"). A user of both tasks downloads two weights files |
| 2 | Forecaster-only weights: the pilot's, on the Hub | +77 and +98 for the two seeds (→ 1584, 1605); +1 and +22 over row 1 | measured on two seeds (section 4.1); against v1.2 0.971 (window interval up to 1.001) and 0.964 (0.939 to 0.995) | 0 H100-h; a Hub upload (a branch of `aiden-jeon/tabsil-1-5` or a repo of its own) with a card saying the weights are for forecasting only (TabArena-Lite 1236), the change of row 1 pointing there | a Hub upload and the forecaster's default: the user's |
| 3 | The forecaster averaging the pilot's and v1.2's forecasts | +99 and +109 for the two seeds (→ 1606, 1616, 4th); +23 and +33 over row 1 | measured on two seeds; against v1.2 0.976 (windows 0.963 to 0.991) and 0.973 (0.960 to 0.988), better on 7 and 8 of 10 tasks; set up after the first pilot was read | 0 H100-h; two weights files for the forecaster and an option that averages two models' quantiles; forecasts take twice as long (32 → about 64 minutes on this suite) | as row 2 |
| 4 | A second seed of the pilot (same setup, seed 12), read on fev-bench and D1 | **done** (section 4.1): rows 2 and 3 hold; the seeds differ by 0.7% of SQL | measured | 2.81 H100-h | approved by the user on 2026-12-06 |
| 5 | A mixed fine-tuning (ordinary tables plus a share of sorted-split tables) for one weights file for every task, against a control of the same steps on ordinary tables | between 0 and the pilot's on fev-bench (unmeasured); on TabArena near zero by the derivation (formulations, section 10), unmeasured | the derivation; the pilot (the share of 1 gives +77 and breaks TabArena) | at the pilot's scale (one H100, tables up to 2,048 rows) about 10 H100-h: two runs 4.6, their fev 1.2, TabArena on every split for both 3.8. At stage 2's scale (batch 256, up to 10,240 rows, the scale of 1.5's training) about 110 H100-h for two runs of 2,000 steps (27 H100-h per 1K steps on 32 GPUs) plus the reads | the classification and regression weights only if the TabArena guard holds: the user's. A short fine-tuning on small tables may move TabArena by itself; the control is there to show it |
| 6 | fev-bench, all 100 tasks, for 1.5, v1.2 and the pilot | none; an Elo interval narrower than ±150 to ±230 and the public board's skill score | TabSil took 191 s per task here; TabPFN-TS-3 reports 235 s per task on fev-bench | 5 to 10 H100-h per weights (an estimate from those times; 15 to 30 for three), plus code for the 35 multivariate tasks (`as_univariate`); the other methods' results are public task means only, without per-window values | a measurement |
| 7 | A prior of synthetic series (the TabPFN-TS-3 form) | unknown | TabPFN-TS-3 is 3.5 points of SQL skill over TabPFN-TS (v2) on 100 tasks, with the checkpoint, the base model, the context and the FFT period count changed together | a series generator (implementation), then fine-tunings as the pilot's (2 to 3 H100-h each) | training: the user's |
| 8 | TabPFN-TS (v2) through `fev_run.py`'s capture and D1, to see why it is better on the four weak tasks | none by itself; may point to an inference change | the guess of section 1.2 | about 2 H100-h (fm-agent-bench: about 1.5 GPU-h for TabPFN-TS on these 10 tasks) | a measurement |

What bounds these gains (a what-if, `analyze.py whatif`: the four weak tasks' task-mean SQL set to another method's, the other six left at 1.5's, the pool refit without bootstrap):

| The four weak tasks at | SQL Elo |
| --- | --- |
| 1.5 (today) | 1507 |
| 5% / 10% / 15% lower SQL | 1532 / 1553 / 1607 |
| TabPFN-TS-3's | 1607 |
| TabPFN-TS (v2)'s | 1663 |
| TimesFM-2.5's | 1679 |
| Chronos-2's | 1742 |

The same 5% on all ten tasks would give 1661: the Elo follows how many tasks improve, not how much one does.

My recommendation: row 1 (now PR #70) is the change to ship. Rows 2 and 3 hold on two seeds, with about 3% lower SQL than row 1 in the paired ratio and +1 to +33 Elo, which is within this suite's interval; they are worth it only if the user wants a separate forecaster weights file, with its upload, card and upkeep (and for row 3, forecasts that take twice as long). Row 5 is the path to one weights file, at about 10 H100-h for a first answer, with no measured support yet. Rows 6 to 8 are measurements; row 6 is what any claim beyond this 10-task pool needs.

### 4.1 Row 4: the second seed of the pilot

Approved by the user on 2026-12-06 ("ㄱ" to the two decisions put to them: row 1 and row 4). Row 1 is a change of `tabsil` and is its own pull request against main, [#70](https://github.com/Aiden-Jeon/tabsil/pull/70) (draft; the release that ships it updates the forecasting texts and table of the README, `docs/pypi.md` and `docs/task-results.md`). Row 4: the pilot's setup with seed 12 (`TABSIL_SEED=12`; another stream of prior tables, the same start), read on fev-bench (default recipe) and D1 (the three arms).

Written before its run:

- **Readings:** seed 12 / 1.5; seed 12 / seed 11, the spread of the fine-tuning on these windows; the quantile average of seed 12's and v1.2's forecasts against v1.2.
- **Expected:** seed 12 / 1.5 near seed 11's 0.943. Tier 2's two stage-2 trainings differed by 0.5% in the task-mean SQL; a 2,000-step fine-tuning at batch 32 may differ more, so a spread of 1% to 2% would not be a surprise.
- **Decision:** row 2 holds if seed 12 / 1.5 has a window interval below 1 and its SQL Elo is at least 1583; row 3 holds if the average of seed 12's and v1.2's forecasts beats v1.2 with the window interval below 1 and an Elo above 1583. A row that fails stays unconfirmed, and row 1 is then the only recommendation for it.

**Result** (training job `596468266850747`, MLflow `dffcd12a…`, 7,970 s on one H100; fev job `479766973008269`, MLflow `9f171f1d…`, 129 windows, none imputed; D1 job `790791836240636`, MLflow `c2101d4f…`):

| Task | Seed 12 / 1.5 | Seed 12 / seed 11 (window interval) | Seed 12 / v1.2 | Average of seed 12 and v1.2 / v1.2 |
| --- | --- | --- | --- | --- |
| rohlik_orders_1D | 0.689 | 0.971 (0.940 to 1.010) | 0.763 | 0.859 |
| ecdc_ili | 0.884 | 1.019 (1.002 to 1.048) | 0.971 | 0.973 |
| us_consumption_1M | 0.914 | 0.970 (0.933 to 1.001) | 0.975 | 0.973 |
| ercot_1D | 0.938 | 1.015 (0.977 to 1.058) | 0.968 | 0.970 |
| redset_1H | 0.955 | 0.988 (0.963 to 1.010) | 0.980 | 0.985 |
| solar_with_weather_1H | 0.988 | 0.977 (0.905 to 1.030) | 0.979 | 0.978 |
| hospital_admissions_1D | 1.001 | 1.001 (0.999 to 1.002) | 1.002 | 1.001 |
| solar_1D | 1.006 | 1.000 (0.996 to 1.003) | 1.009 | 1.000 |
| hospital | 1.011 | 1.009 (1.004 to 1.013) | 1.016 | 1.003 |
| epf_be | 1.030 | 0.982 (0.928 to 1.036) | 1.004 | 0.995 |
| **Geometric mean, SQL** | **0.936** (windows 0.907 to 0.971; tasks 0.862 to 0.991) | **0.993** (windows 0.981 to 1.004; tasks 0.983 to 1.004) | **0.964** (windows 0.939 to 0.995) | **0.973** (windows 0.960 to 0.988; tasks 0.943 to 0.992) |
| Geometric mean, MASE | 0.958 (0.932 to 0.988) | 0.993 (0.979 to 1.005) | 0.966 (0.938 to 0.998) | 0.974 (0.959 to 0.990) |
| Tasks lower | 6 of 10 | 6 of 10 | 6 of 10 | 8 of 10 |
| SQL Elo / MASE Elo | **1605** (5th, level with TabPFN-TS (v2)) / 1544 | | | **1616** (4th) / 1535 |

- **Both rows hold on the second seed.** Seed 12 against 1.5 has a window interval below 1 and an Elo of 1605 (row 2); the average of seed 12's and v1.2's forecasts beats v1.2 with a window interval below 1 and an Elo of 1616 (row 3).
- **The spread of the fine-tuning is small next to its gain:** the two seeds differ by 0.7% in the geometric mean of the SQL (an interval that contains 1) and by 2% to 3% on four tasks (us_consumption_1M, rohlik_orders_1D, solar_with_weather_1H, ecdc_ili), against a gain of 5.7% and 6.4% over 1.5. Tier 2's two stage-2 trainings differed by 0.5%.
- **Seed 12 is the better of the two on these tasks** (1605 against 1584 alone, 1616 against 1606 averaged with v1.2). Choosing it after this reading is a choice on the scored tasks; what a seed of this recipe gives is the mean of the two, about 0.94 against 1.5 and 0.97 against v1.2.
- **D1:** with the default recipe seed 12 is seed 11 (trend capture 0.43, linear-15 MASE 2.95, mean of the trend cells 1.71 against 1.74). Without the target transform the two differ much more (mean of the trend cells 1.43 against 1.15 with `no-target-power`, 2.78 against 1.62 with `plain8`; on the piecewise trend a forecast 39.6 and 67.6 above the context's maximum where the truth is 14.1): what the fine-tuning learns beyond the context's range varies between seeds, and the default recipe's cap hides it.

## 5. Not measured

- **Why TabPFN-TS (v2) is better on the four weak tasks.** Only its per-window SQL and MASE are on file (fm-agent-bench), not its quantiles, and it was not run on D1. The guess in section 1.2 (it holds a level where TabSil falls back) is untested.
- **The noise of the fine-tuning beyond two seeds.** Seeds 11 and 12 differ by 0.7% of SQL (section 4.1); a third seed was not run, and the two differ much more in D1 without the target transform.
- **fev-bench beyond the 10 tasks**, and the multivariate tasks, past and static covariates. With 10 tasks the Elo interval is about +200/−150, and the pool is fm-agent-bench's, not the public board's.
- **A fine-tuning that mixes ordinary and sorted-split tables**, and what it does to TabArena. Never run (tier 2 neither).
- **A prior of synthetic series** (the TabPFN-TS-3 form). Its generator is not public.
- **A per-series calibration of the width** (a backtest on the context). Ruled out by the bound in section 1.1, not run.
- **The pilot's weights on the other task suites** (ADBench, imputation, treatment effects). As forecaster-only weights they would not be used there.

## Cost

Counted from the job records (`duration_seconds` of each job times its GPUs).

| Job | Run name | Job id | Seconds | GPUs | H100-h |
| --- | --- | --- | --- | --- | --- |
| fev, 1.5, default (diagnosis) | `tabsil-fr-v15-fev-default` | `314100483870296` | 2,027 | 1 | 0.563 |
| fev, v1.2, default (diagnosis) | `tabsil-fr-v12-fev-default` | `62293612992489` | 2,016 | 1 | 0.560 |
| D1, 1.5, three arms | `tabsil-fr-v15-d1` | `636862283480665` | 122 | 1 | 0.034 |
| fev, 1.5, `ctx32768`, three tasks | `tabsil-fr-v15-fev-ctx32768` | `841455233719000` | 573 | 1 | 0.159 |
| fev, 1.5, `ctx10240`, three tasks | `tabsil-fr-v15-fev-ctx10240` | `282747508595748` | 332 | 1 | 0.092 |
| D1, v1.2, three arms | `tabsil-fr-v12-d1` | `328564831596739` | 112 | 1 | 0.031 |
| Pilot training | `tabsil-fr-pilot-v15` | `185225611660063` | 8,050 | 1 | 2.236 |
| fev, pilot, default | `tabsil-fr-pilot-v15-fev-default` | `988213333833712` | 2,096 | 1 | 0.582 |
| D1, pilot, three arms | `tabsil-fr-pilot-v15-d1` | `412804440754922` | 92 | 1 | 0.026 |
| TabArena-Lite, pilot | `tabsil-fr-pilot-v15-lite` | `826859660292671` | 693 | 1 | 0.193 |
| Pilot training, seed 12 (row 4) | `tabsil-fr-pilot-v15-s12` | `596468266850747` | 7,970 | 1 | 2.214 |
| fev, seed 12, default | `tabsil-fr-pilot-v15-s12-fev-default` | `479766973008269` | 2,046 | 1 | 0.568 |
| D1, seed 12, three arms | `tabsil-fr-pilot-v15-s12-d1` | `790791836240636` | 112 | 1 | 0.031 |
| **Total** | | | | | **7.289** (the approved pilot's training 2.236 of 3; row 4, approved 2026-12-06, 2.813) |

## Runs

MLflow experiment `tabsil` (`/Users/<user>/pfn-cookbook/tabsil`). The fev runs hold the suite's files under `eval/fev` and the kept forecasts under `forecast_research/`; `analyze.py fetch` downloads both.

| Run | MLflow run | Weights | Arm |
| --- | --- | --- | --- |
| `tabsil-fr-v15-fev-default` | `9a8a31e70c7b45afb7556494161c13f1` | `hf://aiden-jeon/tabsil-1-5@v1.5` | default |
| `tabsil-fr-v12-fev-default` | `370efc57c43f473aa2e66b578f355e9b` | `hf://aiden-jeon/tabsil@v1.2` | default |
| `tabsil-fr-v15-d1` | `bf07551976ea4082b6da616358e2137a` | 1.5 | D1: default, `no-target-power`, `plain8` |
| `tabsil-fr-v12-d1` | `2d75d58ce63f4c5382ccd1aed7a57440` | v1.2 | D1: the same arms |
| `tabsil-fr-v15-fev-ctx32768` | `861c2ef4ccae4045a3b2fdf5c9f7f365` | 1.5 | `ctx32768` on epf_be, ercot_1D, solar_with_weather_1H |
| `tabsil-fr-v15-fev-ctx10240` | `1bf60354ec7148bd8f7d6057c2ef9e15` | 1.5 | `ctx10240` on the same tasks |
| `tabsil-fr-pilot-v15` (training) | `b2345ca5428c42909a92c5ac2e65636d` | from `runs:/f3156150…/checkpoints/step_0040000.pt` | `graph_scm_task_probe`, 2,000 steps |
| `tabsil-fr-pilot-v15-fev-default` | `4e949a674517455bb13077e106464867` | `runs:/b2345ca5…/model/final.pt` | default |
| `tabsil-fr-pilot-v15-d1` | `98ba9d33acf34b3d93927d10e1fcf829` | the same | D1: default, `no-target-power`, `plain8` |
| `tabsil-fr-pilot-v15-lite` | `de5145f75b864e9482615b34ef518e89` | the same | TabArena-Lite, `--member-kinds numeric-cycle --categories counts`, OpenML cache `ebbbbf83…` |
| `tabsil-fr-pilot-v15-s12` (training) | `dffcd12a89f34d38a1b40ce257603432` | from the same start | `graph_scm_task_probe`, 2,000 steps, seed 12 |
| `tabsil-fr-pilot-v15-s12-fev-default` | `9f171f1d09cc485e8111ce6c1d8939b5` | `runs:/dffcd12a…/model/final.pt` | default |
| `tabsil-fr-pilot-v15-s12-d1` | `c2101d4f7cc34058bb976d91697b7807` | the same | D1: default, `no-target-power`, `plain8` |

The quantile averages (1.5 with v1.2, the pilot with v1.2), the context arms on the whole suite, the width factors, the split by the context's maximum and the what-ifs are computed from the kept forecasts and files of these runs (`analyze.py combine`, `splice`, `width`, `split`, `whatif`), without a job.

The earlier suite runs the reruns reproduce: 1.5 `cdaaa76944224f898d9a92af7c76ffaf`, v1.2 `bb90e5f1a6fe4a5c9b844a0b9d61f296`. Tier 2's pilot: training `485af41601ff457088ddd86fb4156574`, fev `35c34c3b793946359fc1d80b8ec8cac2`. The code of every job is this branch, submitted from frozen copies of its commits (`git archive`).
