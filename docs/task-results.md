# Task-suite results

Zero-shot results of the 1.5 weights (Hub repo `aiden-jeon/tabsil-1-5` at the tag `v1.5`, tabsil 0.2.2) on forecasting, outlier detection, treatment effects and imputation (`TabSilForecaster`, `TabSilUnsupervised`, `TabSilCATE`; tabsil ≥ 0.1.2), with the protocol, the comparison methods, the caveats and how to reproduce each. The 1.5 numbers were measured from the training run's final weights, the checkpoint the tag `v1.5` was converted from (`training/hub/push_to_hub.py` checks the converted tensors and inference settings against it); a TabArena-Lite run that reads the weights from the Hub at that tag gives the checkpoint's own harness Elo, 1905, with the same per-task values. The task suites themselves were not run again from the Hub; the commands below give the Hub path that reproduces them. The numbers of the earlier weights (v1.2 and v1, the tags `v1.2` and `v1.1` of the repo `aiden-jeon/tabsil`) are kept where they differ. The summary is in the [README](../README.md#other-tasks), next to the TabArena results. The suites, their job specs and environments are listed in [`training/README.md`](../training/README.md#evaluation).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/charts/other-tasks-dark.svg">
    <img alt="Four small charts comparing TabSil with the baselines of each benchmark: forecasting (fev-bench), outlier detection (ADBench), treatment effects (IHDP, ACIC 2016) and imputation (OpenML, MCAR). The tables below have the numbers." src="../assets/charts/other-tasks-light.svg" width="840">
  </picture>
</p>

## Forecasting (fev-bench)

Zero-shot forecasting with the 1.5 weights (`TabSilForecaster`, no retraining) on 10 univariate [fev-bench](https://github.com/autogluon/fev) tasks, every rolling window (129), scored with fev's SQL (scaled quantile loss, the main metric) and MASE. The tasks, windows and comparison results are those of [fm-agent-bench](https://github.com/Aiden-Jeon/fm-agent-bench) P7 (commit `b1b0101`), which ran the other methods with the same protocol. Elo is computed over the task means with Seasonal Naive at 1000, with a 95% CI from 200 bootstrap rounds over the tasks.

| Method | SQL Elo | MASE Elo |
| --- | --- | --- |
| Chronos-2 | 1841 (+171/−84) | 1676 (+211/−97) |
| TabPFN-TS-3 (public result) | 1752 (+287/−159) | 1664 (+313/−150) |
| TimesFM-2.5 | 1707 (+228/−132) | 1629 (+260/−144) |
| TabPFN-TS (TabPFN v2) | 1604 (+225/−140) | 1491 (+183/−117) |
| **TabSil** | **1507** (+202/−157) | **1461** (+194/−136) |
| Chronos-Bolt | 1458 (+129/−137) | 1333 (+147/−173) |
| TabICL-TS | 1448 (+120/−79) | 1211 (+116/−152) |
| AutoARIMA (public result) | 1325 (+112/−248) | 1167 (+157/−219) |
| AutoETS | 1230 (+244/−475) | 1167 (+243/−287) |
| Seasonal Naive | 1000 (+79/−260) | 1000 (+121/−351) |

- Snapshot 2026-12-04: fev 0.10.0, data `autogluon/fev_datasets` at `d3e7e72`, 1×H100 (32 min for TabSil), the 1.5 weights with tabsil 0.1.1's inference settings, which `TabSilForecaster()` loads without a model (tabsil 0.2.2 downloads `aiden-jeon/tabsil-1-5` at the tag `v1.5`). Our Seasonal Naive reproduces fm-agent-bench's on every window. No window is imputed. Reproduce with `training/scripts/eval.py --suite fev --regressor-path hf://aiden-jeon/tabsil-1-5@v1.5 --no-clip-nonnegative` (job spec `training/scripts/eval_fev.yaml` with `TABSIL_REGRESSOR` set to that tag): these snapshots are from before the forecaster clipped at 0 (`clip_nonnegative`, 2026-12-09), which lowered v1.2's suite SQL by 0.07% (tabsil-research, `studies/v2/2026-12-forecast-recipe/`, check C7).
- **From tabsil 0.2.3 `TabSilForecaster()` downloads the v1.2 weights**, because of the next point; the table's TabSil row is `TabSilForecaster("aiden-jeon/tabsil-1-5@v1.5")`.
- **1.5 is behind v1.2 on this suite.** The v1.2 weights (`aiden-jeon/tabsil@v1.2`, snapshot 2026-12-01, same data and windows) had SQL Elo 1583 (+233/−129) and MASE Elo 1499 (+231/−109), 10 SQL Elo below TabPFN-TS (TabPFN v2); 1.5 is 97 below it, in the same place (5th of 10). Over the 10 tasks the geometric mean of the ratio 1.5 / v1.2 is 1.030 for SQL and 1.008 for MASE: 1.5 is better on 2 tasks (epf_be −2.5%, solar_with_weather_1H −1.0%) and worse by more than 5% on 3 (rohlik_orders_1D +10.8%, ecdc_ili +9.9%, us_consumption_1M +6.6%). On hospital, a near tie, TabPFN-TS (TabPFN v2) is ahead again (SQL 0.6959 against 0.6972 for 1.5 and 0.6940 for v1.2). That flip is a small part of the 76 Elo: the same flip was worth 9 SQL Elo between the tags `v1` and `v1.1`, so most of the drop comes from the tasks that got worse.
- The v1 weights at the tag `v1.1` (snapshot 2026-11-26, same data and windows) had SQL Elo 1535 (+220/−129) and MASE Elo 1460 (+181/−110), the same place (5th of 10) and 49 SQL Elo below TabPFN-TS (TabPFN v2). The other methods' Elo moves by a few points because the pool is refit with TabSil's new results.
- At the tag `v1` (tabsil 0.1.0's settings) TabSil had SQL Elo 1526 (+202/−132) and MASE Elo 1460 (+192/−130), the same place. The settings do not change the task means overall (geometric mean of the ratio `v1.1` / `v1` over the tasks: 1.001 for SQL, 0.999 for MASE). Three tasks move by more than two standard errors over their windows: ecdc_ili is better (SQL −2.1%, on 10 of 10 windows), us_consumption_1M worse (SQL +4.4%, on 9 of 10) and rohlik_orders_1D better in MASE (−2.3%, on 5 of 5). The SQL Elo is higher only because TabSil now passes TabPFN-TS (TabPFN v2) on hospital, a near tie (SQL 0.6939 against 0.6959; 0.6963 at `v1`). The per-task comparison is in [#30](https://github.com/Aiden-Jeon/tabsil/pull/30).
- The tasks are redset_1H, solar_with_weather_1H, ercot_1D, epf_be, rohlik_orders_1D, solar_1D, ecdc_ili, hospital, us_consumption_1M and hospital_admissions_1D. Only known covariates are used, and only by TabSil and TabPFN-TS. The pool differs from the fev-bench leaderboard's, so the numbers are not comparable to it.

## Outlier detection (ADBench)

**From tabsil 0.2.5 the default score is a kNN distance in TabSil's row representation** (`TabSilUnsupervised.outlier_score`; the module docstring of `tabsil.tasks.unsupervised`). On the same 12 tables × 3 splits with the 1.5 weights its mean AUROC is 0.769 and its mean AUPRC 0.376. That is +0.104 over the density score below (95% interval over the tables +0.002 to +0.206) and +0.047 over IsolationForest (+0.0003 to +0.094). It takes 55 s of GPU time for the 36 cells against 2,531 s for the density. On 6 ADBench tables outside the 12 (thyroid, Cardiotocography, satellite, pendigits, letter, donors) it is 0.815 against 0.759 for the density and 0.783 for IsolationForest, lower than the density on letter only (by 0.048). Those 6 tables alone do not resolve the difference (+0.056, −0.026 to +0.138), and three of them share a source with three of the 12 (thyroid and annthyroid, Cardiotocography and cardio, satellite and landsat); over the 18 tables the gain over the density is +0.088 (+0.020 to +0.157). These numbers were measured by tabsil-research's study `studies/v1-5/2026-12-outlier-embedding` (runs `2026-12-outlier-embedding-r12-8x` and `-r3-holdout`) at tabsil 88cf946, with this suite's tables, splits and metrics, by a script whose scores equal this package's to the last bit on a test model. `eval.py --suite adbench` at 0.2.5 has not been run, and the table and Elo below are the density score's (`eval.py --outlier-score density`), the default until 0.2.4.

Unsupervised outlier detection on 12 [ADBench](https://github.com/Minqi824/ADBench) tables × 3 seeds, zero-shot with the 1.5 weights (`TabSilUnsupervised`, 10 column orders). Each model is fitted on the unlabeled training split, which keeps its anomalies (a contaminated context), and scores the test split. The split, the tables and the comparison numbers come from the fm-agent-bench anomaly track: the official TabPFN extension (`TabPFNUnsupervisedModel.outliers`, TabPFN v2 weights) and pyod's default methods. Our IsolationForest equals ADBench Table D4 on 12/12 tables.

| Method | Mean AUROC | Mean AUPRC | Elo (IsolationForest = 1000) |
| --- | --- | --- | --- |
| IsolationForest | 0.722 | 0.358 | 1000 (+92/−82) |
| TabPFN v2 extension | 0.704 | 0.308 | 987 (+196/−163) |
| ECOD | 0.695 | 0.358 | 969 (+192/−128) |
| **TabSil** | **0.665** | **0.262** | **890** (+144/−158) |

- Elo pool: TabSil, the TabPFN extension and pyod's 10 default methods; TabSil places 9th of 12. TabSil is above the TabPFN extension on 3 of 12 tables (cover by 0.019, cardio by 0.004 and Waveform by 0.002), above IsolationForest on 5.
- With a clean context (only the training rows labeled normal, a diagnostic that uses labels and stays out of the Elo) TabSil's mean AUROC is 0.820 (TabPFN extension 0.847, IsolationForest 0.767), and it is within 0.01 of the best pyod method or above it on 8 of 12 tables. Like the TabPFN extension, the density model is much stronger than the unsupervised score suggests; the anomalies in the context hurt it most (cover +0.40, cardio +0.32).
- Measured with the 1.5 weights (snapshot 2026-12-04, 8×H100, 13 min; tabsil 0.1.1's inference settings, which `TabSilUnsupervised()` loads without a model). The earlier weights scored the same: v1.2 mean AUROC 0.666, AUPRC 0.265 and Elo 893 (+147/−143); v1 at the tag `v1.1` 0.663, 0.265 and 893 (+149/−156), and at the tag `v1` (tabsil 0.1.0's settings) 0.662, 0.264 and 896 (+149/−143). Neither the weights nor the settings move this task. `TabSilUnsupervised` ships in tabsil 0.1.2. Run with `training/scripts/eval.py --suite adbench --regressor-path hf://aiden-jeon/tabsil-1-5@v1.5` (8×H100 `--shards 8`); from tabsil 0.2.5 this table's score needs `--outlier-score density`. Per-table numbers at `v1`, the differences from the official extension and what is not verified are in [#19](https://github.com/Aiden-Jeon/tabsil/pull/19); the comparison of the two settings is in [#30](https://github.com/Aiden-Jeon/tabsil/pull/30).

## Treatment effects (IHDP, ACIC 2016)

CATE estimation zero-shot with the 1.5 weights (Hub tag `v1.5`; tabsil 0.1.1's inference settings, which `TabSilCATE()` loads without a model). TabSil is the base learner of S/T/X/DR meta-learners, on IHDP (100 realizations: the files of Shalit et al. 2017, 672 training and 75 test rows each) and ACIC 2016 (the 10 simulations shipped with causallib, 4,802 rows × 58 covariates, CausalPFN's 90/10 split). √PEHE is against the noiseless effect mu1 − mu0, within-sample (training rows) and out-of-sample (test rows); ε_ATE is the absolute ATE error. Mean ± standard error over realizations, lower is better. The EconML baselines (0.17.1, default settings, scikit-learn gradient boosting as every base model) ran on the same splits.

| Method | IHDP √PEHE in | IHDP √PEHE out | IHDP ε_ATE out | ACIC √PEHE in | ACIC √PEHE out | ACIC ε_ATE out |
| --- | --- | --- | --- | --- | --- | --- |
| **TabSil S-learner** (default) | **0.50 ± 0.07** | **0.53 ± 0.09** | **0.11 ± 0.01** | 1.07 ± 0.39 | 0.59 ± 0.14 | 0.05 ± 0.01 |
| TabSil T-learner | 0.58 ± 0.06 | 0.61 ± 0.09 | 0.12 ± 0.01 | 1.01 ± 0.21 | 0.71 ± 0.12 | 0.05 ± 0.02 |
| TabSil X-learner | 0.87 ± 0.09 | 0.97 ± 0.16 | 0.17 ± 0.02 | **0.85 ± 0.27** | **0.37 ± 0.06** | **0.05 ± 0.02** |
| TabSil DR-learner | 0.63 ± 0.05 | 0.65 ± 0.06 | 0.15 ± 0.01 | 1.07 ± 0.29 | 0.58 ± 0.17 | 0.05 ± 0.02 |
| EconML T-learner (GBM) | 1.43 ± 0.17 | 2.08 ± 0.33 | 0.25 ± 0.04 | 1.22 ± 0.19 | 0.86 ± 0.03 | 0.13 ± 0.03 |
| EconML X-learner (GBM) | 2.58 ± 0.36 | 2.91 ± 0.48 | 0.32 ± 0.04 | 1.04 ± 0.24 | 0.69 ± 0.09 | 0.08 ± 0.02 |
| EconML S-learner (GBM) | 2.99 ± 0.48 | 3.24 ± 0.58 | 0.49 ± 0.11 | 1.54 ± 0.30 | 1.16 ± 0.15 | 0.21 ± 0.05 |
| EconML DR-learner (GBM) | 19.49 ± 2.75 | 11.38 ± 1.20 | 1.84 ± 0.26 | 2.06 ± 0.44 | 1.32 ± 0.24 | 0.16 ± 0.04 |
| EconML CausalForestDML | 3.60 ± 0.53 | 3.85 ± 0.61 | 0.60 ± 0.07 | 1.65 ± 0.37 | 1.23 ± 0.24 | 0.15 ± 0.04 |

- On IHDP, every TabSil learner has a lower mean √PEHE, within- and out-of-sample, than every EconML baseline (the ATE errors are closer). The means are pulled up by a few realizations with large effects (TabSil S: within-sample √PEHE 6.2 on realization 85 and 7.4 out-of-sample on realization 9; EconML's T-learner reached 17.6 on realization 9 in the 2026-11-26 run). On ACIC 2016 the X-learner is best out-of-sample, TabSil's T-learner is behind EconML's X-learner, and within-sample TabSil's X- and T-learners are ahead of EconML's X-learner. The default is the S-learner: the best average rank of the four and one fit.
- The v1.2 weights (`aiden-jeon/tabsil@v1.2`, snapshot 2026-12-01): IHDP √PEHE S 0.50 / 0.54 (in / out), T 0.56 / 0.60, X 0.86 / 0.97, DR 0.63 / 0.65; ACIC S 1.04 / 0.56, T 1.05 / 0.71, X 0.89 / 0.39, DR 1.12 / 0.57. 1.5 moves every learner by 0.05 or less, within the standard errors.
- The v1 weights at the tag `v1.1` (the table in [#30](https://github.com/Aiden-Jeon/tabsil/pull/30)): IHDP √PEHE S 0.52 / 0.55 (in / out), T 0.60 / 0.62, X 0.90 / 0.99, DR 0.71 / 0.70; ACIC S 1.09 / 0.54, T 1.05 / 0.72, X 0.85 / 0.37, DR 1.20 / 0.65. v1.2 moved the DR-learner most (IHDP 0.71 → 0.63 within-sample and 0.70 → 0.65 out-of-sample; ACIC 1.20 → 1.12 and 0.65 → 0.57) and the other learners by 0.05 or less, within the standard errors. Against the tag `v1` (tabsil 0.1.0's settings) the same v1 weights had the DR-learner at 0.82 / 0.75 on IHDP (the table in [#22](https://github.com/Aiden-Jeon/tabsil/pull/22)).
- Published numbers on the same files, with protocol differences (`training/src/tabsil_train/benchmarks/causal/causal_reference.csv`): CausalPFN (Balazadeh et al. 2025) reports out-of-sample √PEHE 0.58 ± 0.07 on IHDP and 0.92 ± 0.11 on ACIC 2016, TabPFN as the outcome model 0.95 ± 0.20 and 0.54 ± 0.08, with baselines tuned per dataset (their Table 1, IHDP T-learner 1.73, BART 2.50). Shalit et al. 2017 report CFR-Wass 0.71 / 0.76 (in / out) on IHDP, averaged over 1,000 realizations instead of these 100.
- `TabSilCATE` ships in tabsil 0.1.2.
- Snapshot 2026-12-04: TabSil on 1×H100 (440 fits of a learner on a realization, 0 failed, nothing imputed); EconML on a laptop CPU (2026-11-26, unchanged). Reproduce with `training/scripts/eval.py --suite causal --regressor-path hf://aiden-jeon/tabsil-1-5@v1.5` (job spec `training/scripts/eval_causal.yaml` with `TABSIL_REGRESSOR` set to that tag; the EconML methods need the `causal` extra).

## Imputation (OpenML, MCAR)

Zero-shot missing value imputation with the 1.5 weights (`TabSilUnsupervised.impute`: the predictive mean for numeric cells, the most probable class for categorical cells) on 10 OpenML tables: 3 numeric only and 7 with categorical columns, at most 2,000 rows and 21 columns. Cells are masked completely at random (MCAR) at 10, 30 and 50%, with 3 seeds each. Every method fills the same masked table (it is fitted on the rows it imputes) and is scored on the masked cells. NRMSE is the RMSE divided by the column's standard deviation (mean imputation is about 1; lower is better), averaged over numeric columns. Accuracy is averaged over categorical columns. Both are then averaged over tables. No published results exist for this protocol, so every method was run here on the same rows and masks.

| Method | NRMSE 10% | NRMSE 30% | NRMSE 50% | Accuracy 10% | Accuracy 30% | Accuracy 50% |
| --- | --- | --- | --- | --- | --- | --- |
| **TabSil** | **0.542** | **0.640** | **0.741** | **0.656** | **0.634** | **0.590** |
| MissForest | 0.616 | 0.744 | 0.863 | 0.632 | 0.602 | 0.556 |
| MICE | 0.670 | 0.807 | 0.960 | 0.617 | 0.589 | 0.552 |
| TabPFN v2 extension, `simple_impute` | 0.745 | 0.855 | 0.937 | 0.624 | 0.602 | 0.565 |
| KNN | 0.724 | 0.912 | 1.005 | 0.576 | 0.519 | 0.483 |
| Mean / most frequent | 0.974 | 0.995 | 0.994 | 0.496 | 0.487 | 0.489 |
| TabPFN v2 extension, `impute` | 1.467 | 2.167 | 2.651 | 0.564 | 0.533 | 0.490 |

- TabSil has a lower NRMSE than every baseline on 26 of the 30 (table, rate) cells. The other 4 are bank-marketing at all three rates and adult at 10%, where TabPFN's `simple_impute` is lower (at adult 10% MICE equals TabSil to three decimals, at bank-marketing 10% MICE and MissForest are lower too). TabSil's accuracy is higher than every baseline's on 20 of 21 cells; at yeast 10% MissForest is higher (0.595 against 0.575).
- The median instead of the mean gives NRMSE 0.559 / 0.665 / 0.764, slightly worse, as expected for RMSE. TabSil with the TabPFN extension's column kinds (below) gives 0.581 / 0.687 / 0.800.
- Both TabPFN extension methods also treat numeric columns with few distinct values (at most 40, more than 10 rows per value) as categorical and cast their values to `int`. This gives large errors on such columns: yeast `erl`, with values 0.5 and 1, has NRMSE 10.4 under both methods. `impute` also has large errors on numeric-only tables (california_housing `totalBedrooms` 5.6), so the column kinds do not explain all of it; the cause was not investigated. To run at all, `impute` needed tabpfn-extensions at commit a049fd7, because the 0.6.3 release fails on CUDA, and a fix of its class count for categorical columns with missing values.
- Time per (table, rate, seed) on H100: TabSil 3.4 s (8 members), `simple_impute` 6.7 s, `impute` 328 s. MissForest takes 11.6 s on the CPU.
- Measured with the 1.5 weights on 2026-12-04 (tabsil 0.1.1's inference settings; 90 (table, rate, seed) fits, 0 failed). The v1 weights at the Hub tag `v1.1` of `aiden-jeon/tabsil` had NRMSE 0.546 / 0.646 / 0.745 and accuracy 0.652 / 0.632 / 0.590, ahead of every baseline on 25 of 30 and 19 of 21 cells; at the tag `v1` (tabsil 0.1.0's settings) 0.547 / 0.647 / 0.746 and 0.653 / 0.632 / 0.590 ([#30](https://github.com/Aiden-Jeon/tabsil/pull/30)). The v1.2 weights were not measured: OpenML's data download was failing on 2026-12-01. `TabSilUnsupervised.impute` ships in tabsil 0.1.2.
- Run with `training/scripts/eval.py --suite impute` (job spec `training/scripts/eval_impute.yaml`, 8×H100 `--shards 8`, 68 min). MICE comes from a second run (14 min) after a fix of its categorical encoding, and TabSil from a third (the 1.5 weights with `--impute-methods tabsil,tabsil_inferred`, 1×H100, 12 min; `--regressor-path hf://aiden-jeon/tabsil-1-5@v1.5` reproduces it); the baselines were not run again. The per-table numbers, the differences from the official `impute` and what is not verified are in [#24](https://github.com/Aiden-Jeon/tabsil/pull/24).
