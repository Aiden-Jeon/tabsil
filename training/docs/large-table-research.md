# Large tables: why TabSil 1.5 is behind and slow above 100,000 training rows

Unit A of the 1.5 follow-up research (the user's decision of 2026-12-05). The question: on BeyondArena's tables with at least 100,000 training rows, where does TabSil 1.5's error and its prediction time come from, what does changing only the inference do, and what would the next step (with training) be worth. Everything here uses the 1.5 weights (`runs:/f3156150cb9f4dc9915e294003bbb227/model/final.pt`, the Hub tag `v1.5`) and changes no published table.

**Status: draft.** Sections 3 to 5 are filled in as the runs finish.

## Outlook

- Spent so far: 0.62 H100-h (job records; the table in "GPU time").
- The gap (section 1): over the 22 datasets with at least 100,000 training rows that TabSil runs, TabSil's error is 1.077 times TabPFN-3.5's (geometric mean over datasets, 95% interval 1.021 to 1.147; ahead on 4 of 22). Most of it is on the tables with 500,000 rows or more (1.114, 11 datasets), which the 2026-12-04 run read with a 200,000-row context.
- The time (section 2): on a GPU_1xH100 node, about 73% of the training-row stages of the widest split is waiting for the host copies of the cell state the inference keeps on the CPU. On the 2026-12-04 GPU_8xH100 run these copies were about 2.8 times slower again, and 62% of that job's GPU time was idle GPUs.

## Scope and sources

- Datasets: the BeyondArena core2k datasets with `max_train_rows` of at least 100,000 in the 2026-12-04 run's `tasks.csv`: 23 datasets, 40 splits. `amex_non_iid_1m` (1,000,350 rows) is above `SUPPORTED_SIZE` and is not run, so the comparisons have 22 datasets and 39 splits. A dataset's `max_train_rows` is its largest split; the temporal splits of `sf_permit_time` and `acquire_valued_shoppers_challenge` have 60,784 to 140,701 training rows.
- TabSil's control run: BeyondArena core2k of 2026-12-04, `--subsample-train-rows 200000` (one random 200,000-row context per fit, shared by the 8 members), job `26616261538602`, MLflow `7cbe6fbc7aa84d82b9d7be36624673d6` (`eval/beyondarena/results_per_split.csv`, `tasks.csv`).
- The other methods: their per-split results that `tabarena` 0.1.1.dev20261031114042 downloads (`hpo_results.parquet` under `~/.cache/tabarena/artifacts/beyondarena-*` and `beyond_iid_benchmark_2026`): the "(default)" and "(tuned + ensemble)" entries of the leaderboard. They were run with TabArena's protocol (8-fold bagging, refits), TabSil with one fit per split (the harness's difference, `docs/benchmark-results.md`).
- Error: TabArena's `metric_error` (1 − ROC AUC, log loss, RMSE). A dataset's ratio is the mean over its splits; G is the geometric mean over datasets, with a 95% percentile bootstrap interval over datasets. Above 1 means TabSil is worse.
- Scripts and job specs: `training/scripts/large_tables/` (README at the end).

## 1. The gap

`gap_breakdown.py` on the 2026-12-04 run (no GPU). TabSil's error over each reference's, G (95% interval), and the datasets where TabSil is ahead:

| Group | Datasets | TabPFN-3.5 | Kumo-Tabular | RealMLP (tuned + ens.) | CatBoost (default) | TabICLv2 |
|---|---|---|---|---|---|---|
| All, at least 100K rows | 22 | **1.077** (1.021-1.147), 4 | 1.077 (1.033-1.133), 2 | 1.110 (1.043-1.189), 4 | 1.079 (1.021-1.143), 5 | 0.967 (0.904-1.030), 11 |
| 100K-200K rows | 7 | 1.058 (0.974-1.190), 1 | 1.074 (1.012-1.193), 0 | 1.066 (0.998-1.177), 2 | 1.076 (0.993-1.191), 3 | 0.987, 4 |
| 200K-500K rows | 4 | 1.013 (0.947-1.074), 1 | 1.009 (0.996-1.021), 1 | 1.018 (0.859-1.219), 2 | 0.997 (0.837-1.181), 2 | 0.853, 4 |
| 500K-1M rows | 11 | **1.114** (1.029-1.227), 2 | 1.105 (1.040-1.186), 1 | 1.176 (1.087-1.289), 0 | 1.112 (1.052-1.196), 0 | 1.000, 3 |
| Random splits | 7 | 1.051 (0.973-1.168), 1 | 1.054, 0 | 1.056, 3 | 1.053, 3 | 0.982, 5 |
| Temporal splits | 12 | 1.099 (1.018-1.210), 2 | 1.085, 0 | 1.094, 1 | 1.076, 2 | 0.945, 5 |
| Grouped splits | 3 | 1.053 (0.937-1.138), 1 | 1.100, 2 | 1.325, 0 | 1.151, 0 | 1.024, 1 |
| Text columns | 5 | 1.185 (1.046-1.343), 0 | 1.156, 0 | 1.152, 0 | 1.135, 0 | 1.096, 1 |
| High-cardinality, no text | 12 | 1.048 (0.983-1.144), 3 | 1.052, 0 | 1.055, 4 | 1.036, 4 | 0.905, 7 |
| Neither | 5 | 1.045 (0.980-1.106), 1 | 1.062, 2 | 1.208, 0 | 1.129, 1 | 1.000, 3 |
| No text | 17 | 1.047 (0.996-1.117), 4 | 1.055, 2 | 1.098, 4 | 1.063, 5 | 0.932, 10 |
| No text, no datetime column | 8 | 1.037 (0.997-1.076), 1 | 1.044, 2 | 1.128, 2 | 1.077, 2 | 0.994, 5 |
| Binary | 11 | 1.039 (0.977-1.126), 3 | 1.044, 1 | 1.052, 4 | 1.044, 5 | 0.932, 9 |
| Multiclass | 2 | 1.091, 0 | 1.001, 1 | 1.168, 0 | 1.151, 0 | 0.971, 1 |
| Regression | 9 | **1.123** (1.025-1.255), 1 | 1.137, 0 | 1.173, 0 | 1.107, 0 | 1.011, 1 |
| At most 20 features | 6 | 1.250 (1.095-1.435), 0 | 1.158, 1 | 1.262, 1 | 1.216, 1 | 1.020, 3 |
| 101-500 features | 7 | 0.976 (0.936-1.014), 3 | 1.071, 0 | 1.034, 2 | 0.979, 3 | 0.903, 3 |

For contrast, the same ratio against TabPFN-3.5 on BeyondArena's smaller tables: 0.984 below 2,000 rows (63 datasets), 0.931 for 2,000-10,000 (27), 1.016 for 10,000-100,000 (29). Against the gradient-boosted trees the turn is sharper: CatBoost (default) 0.821, 0.660, 0.925, then 1.076, 0.997 and 1.112 above 100,000 rows.

Reading:

- The gap grows with the rows the 2026-12-04 run did not use. Between 100,000 and 500,000 rows TabSil is close to TabPFN-3.5 once the text tables are left out (G about 1.00 over the 9 datasets without text). Above 500,000 rows, where TabSil read 200,000 random rows of up to 1,000,000 and TabPFN-3.5 read all of them, it is 1.114 (1.099 without the three text tables).
- Regression and few-feature tables are the worst groups; they overlap with the 1M-row tables (7 of the 9 regression datasets have at least 500,000 rows). On `cooking_time_1m`, `delivery_eta_1m`, `climate_model_weather_forecasting_1m` and `maps_router_eta_1m` every method is within a few percent and TabSil is the last of the 17 methods with results.
- Temporal and high-cardinality tables are weak because they are large here (12 of the 22 large datasets are temporal); below 100,000 rows and without text, TabSil is ahead of TabPFN-3.5 on 5 of 7 datasets with a datetime column (the supervising session's count).
- Text columns (5 datasets, 1.185) are unit C's.
- The worst single datasets against TabPFN-3.5: `rossmann_store_sales` 1.590 (803K rows, 15 features, store ids), `kickstarter` 1.446 (text), `mercari_price_suggestion_1m` 1.386 (text), `sepsis_prediction_1m` 1.138, `climate_model_weather_forecasting_1m` 1.131. TabSil is ahead on `homesite_quote_conversion` 0.895, `ieee_fraud_detection` 0.921, `electric_motor_temperature_prediction` 0.937 and `home_credit_default_stability_1m` 0.975.

Per dataset (TabSil's error over the reference's; rank among the methods with results on the split; the best method and TabSil's error over it):

| Dataset | Train rows | Splits | Split | Task | Features | Text | High-card | vs TabPFN-3.5 | vs Kumo | vs RealMLP t+e | vs CatBoost | Rank | Best |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| give_me_some_credit | 100,000 | 2 | random | binary | 10 | 0 | 1 | 1.004 | 1.005 | 0.982 | 0.958 | 6/19 | TabPFN-3 1.12 |
| sf_permit_time | 108,379 | 5 | temporal | regression | 37 | 14 | 0 | 1.043 | 1.045 | 1.015 | 1.031 | 13/17 | Kumo-M 1.05 |
| allstate_claims_severity | 125,545 | 1 | random | regression | 130 | 0 | 5 | 1.026 | 1.030 | 1.025 | 1.020 | 17/17 | Kumo 1.03 |
| santander_customer_transaction | 133,334 | 1 | random | binary | 600 | 0 | 0 | 1.063 | 1.002 | 1.101 | 1.210 | 12/17 | LightGBM t+e 1.24 |
| acquire_valued_shoppers | 140,701 | 5 | temporal | binary | 111 | 0 | 0 | 1.004 | 1.013 | 1.005 | 0.996 | 8/17 | TabPFN-3.5-Fast 1.02 |
| kickstarter | 166,292 | 3 | temporal | binary | 15 | 5 | 1 | 1.446 | 1.457 | 1.408 | 1.388 | 17/17 | Kumo-M 1.47 |
| homesite_quote_conversion | 173,836 | 1 | random | binary | 295 | 0 | 3 | 0.895 | 1.030 | 0.981 | 0.994 | 3/17 | Kumo 1.03 |
| home_credit_default_risk | 205,005 | 1 | random | binary | 504 | 0 | 1 | 1.012 | 1.003 | 0.999 | 0.993 | 5/17 | TabPFN-3.5 1.01 |
| porto_seguro | 396,804 | 2 | random | binary | 37 | 0 | 1 | 1.029 | 1.021 | 1.020 | 1.015 | 16/17 | TabPFN-3.5 1.03 |
| ieee_fraud_detection | 417,559 | 2 | temporal | binary | 435 | 0 | 20 | 0.921 | 1.021 | 0.811 | 0.785 | 2/17 | Kumo 1.02 |
| covertype | 482,741 | 3 | grouped | multiclass | 14 | 0 | 0 | 1.096 | 0.989 | 1.302 | 1.252 | 13/17 | TabM t+e 1.33 |
| rossmann_store_sales | 802,996 | 3 | temporal | regression | 15 | 0 | 1 | 1.590 | 1.240 | 1.622 | 1.506 | 16/17 | RealMLP t+e 1.61 |
| lending_club_1m | 814,751 | 1 | temporal | binary | 96 | 5 | 0 | 1.029 | 1.011 | 1.030 | 1.023 | 13/17 | XGBoost t+e 1.03 |
| electric_motor_temperature | 968,996 | 1 | grouped | regression | 110 | 0 | 0 | 0.937 | 1.372 | 1.437 | 1.021 | 14/17 | RealMLP t+e 1.44 |
| sepsis_prediction_1m | 970,175 | 1 | grouped | binary | 43 | 0 | 0 | 1.138 | 0.982 | 1.244 | 1.192 | 16/17 | LightGBM t+e 1.27 |
| climate_model_weather_1m | 1,000,000 | 1 | temporal | regression | 100 | 0 | 1 | 1.131 | 1.132 | 1.135 | 1.096 | 17/17 | RealMLP t+e 1.13 |
| consumer_complaints_1m | 1,000,000 | 1 | temporal | multiclass | 12 | 3 | 3 | 1.086 | 1.014 | 1.048 | 1.059 | 15/17 | TabPFN-3.5-Fast 1.11 |
| cooking_time_1m | 1,000,000 | 1 | temporal | regression | 196 | 0 | 5 | 1.030 | 1.040 | 1.040 | 1.040 | 17/17 | CatBoost t+e 1.04 |
| delivery_eta_1m | 1,000,000 | 1 | temporal | regression | 225 | 0 | 2 | 1.030 | 1.030 | 1.030 | 1.028 | 17/17 | RealMLP t+e 1.03 |
| home_credit_default_stability_1m | 1,000,000 | 1 | temporal | binary | 711 | 0 | 26 | 0.975 | 1.012 | 1.094 | 1.043 | 9/17 | XGBoost t+e 1.10 |
| maps_router_eta_1m | 1,000,000 | 1 | temporal | regression | 988 | 0 | 2 | 1.070 | 1.079 | 1.085 | 1.085 | 17/17 | LightGBM t+e 1.09 |
| mercari_price_suggestion_1m | 1,000,000 | 1 | random | regression | 6 | 4 | 0 | 1.386 | 1.323 | 1.318 | 1.216 | 17/17 | TabPFN-3.5 1.39 |
| amex_non_iid_1m | 1,000,350 | 1 | grouped | binary | 190 | 0 | 0 | not run (above `SUPPORTED_SIZE`) | | | | | |

### How the other methods read a large table

From the `tabarena` wrappers they were run with (`tabarena/models/<method>/model.py`, `contexts/beyondarena/methods.py`, version 0.1.1.dev20261031114042):

| Method | Rows it reads on a 1M-row table |
|---|---|
| TabPFN-3.5, TabPFN-3.5-Fast | all training rows (`ignore_pretraining_limits=True`; the checkpoint "accepts up to 1,000,000 rows"); test rows in batches of 150,000; one refit on all training rows instead of the bag. 16 h fit limit on tables above 10,000 rows |
| Kumo-Tabular (L) | 16 members; above 200,000 training rows each member gets its own random 200,000 rows, "consecutive slices of concatenated random permutations, so every row is used about equally often" (`context_subsample_index`); M and S: 8 members |
| Causilo 1.0 | 8 estimators, no cap in the wrapper |
| TabICLv2 | all rows, one estimator from 700,000 rows on (`_get_n_estimators_override`) |
| LimiX-2, TabFM, RealTabPFN-2.5, TabDPT-1.3, EXAONE-Tabular, TabSwift | not run above 100,000 training rows (imputed) |
| Trees, RealMLP, TabM | trained on all rows, 8-fold bagging |
| TabSil 1.5 (2026-12-04) | one random 200,000-row subsample for all 8 members |

TabPFN-4's preview reports 1591 on BeyondArena's 100K+ subset against 1161 for TabPFN-3.5 default; its method is not published.

## 2. Where the time and the memory go

### The 2026-12-04 job

- 3 h 37 min on one GPU_8xH100 node; the per-split fit and predict times of all 2,000 splits add up to 10.2 GPU-h.
- The 39 large splits take 8.3 GPU-h of that (81%; 29,837 s). The largest: `maps_router_eta_1m` 4,966 s (fit 408, predict 4,558), `home_credit_default_stability_1m` 3,990, `ieee_fraud_detection` 2,670 and 2,669, `santander_customer_transaction_prediction` 2,438, `home_credit_default_risk` 2,428.
- **Idle GPUs**: from the queue's 5-minute heartbeats in the job log, about 17.7 of the job's 28.5 GPU-h were GPUs without work. From minute 14 to 84 seven GPUs waited while `maps_router_eta_1m` ran alone, and the same happened behind `ieee_fraud_detection` and `home_credit_default_stability_1m` until minute 150.
- The cause is the queue's host-memory estimate (`eval.py --shards`, budget 50% of the container memory, 966 GB). For a split with `--subsample-train-rows` it counted the test rows as held state: `maps_router_eta_1m` was estimated at 708 GB, while its 200,000 training rows hold 158 GB (measured below). The other large tables then waited for host memory, and the queue's rule that later large tables wait behind a waiting one kept the GPUs idle. Fixed on this branch: the held rows are the capped training rows (`host_state_bytes(..., subsample_rows)`, `context_cap`; test in `training/tests/test_arena.py`). The estimate still counts one count column per original column on tables with categorical columns, an upper bound (about twice the real width of `maps_router_eta_1m`).
- The cancelled first job (no cap, `7795604f…`): `maps_router_eta_1m` was estimated at 1,575 GB (1,000,000 held rows; about 790 GB real), above the whole budget, so it ran alone and every other large table waited behind it; it had not finished after 2 hours.

### One member, measured

`profile_large.py` on one H100 (job `812023223398270`, 2,247 s, MLflow `eece5210d8c84db3bed828f7a1f76a43`), synthetic tables of the same shape (`maps_router`: 200,000 training rows × 986 numeric and 2 categorical features, 250,000 test rows), the 1.5 weights, one member:

| Table | Path | Fit s | Predict s | Training-row stages, wall s | of which GPU s (encoder + summaries + block pairs) | Test-row block pairs, GPU s | Host state GB |
|---|---|---|---|---|---|---|---|
| maps_router (200K × 771 columns, 250K test) | context | 248.4 | 65.8 | 219.6 | 58.2 | 45.3 | 157.9, pinned |
| maps_router | joint | 5.8 | 307.0 | 264.0 (both) | 56.1 | 45.0 | 159.4 |
| santander (133K × 601, 67K test) | context | 124.4 | 13.7 | 110.1 | 28.8 | 9.3 | 82.1 |
| porto (200K × 38, 198K test) | context | 13.0 | 14.0 | 2.8 | 2.1 | 1.9 | on the device |
| covertype (200K × 15, 226K test) | context | 11.1 | 14.4 | 1.2 | 1.0 | 1.1 | on the device |

- The context rows' cell state (rows × columns × 256 × 4 bytes) stays on the GPU up to 16 GiB (`interleaved_state_device_bytes`); above, it is kept on the CPU and every block pair reads it in and writes it back (`_HostRows`). On `maps_router` the wall time of those stages is 219.6 s for 58.2 s of GPU work: 161 s, 73%, is waiting for copies of 1.58 TB (5 reads and 5 writes of 158 GB), about 10 GB/s. The grid tables give the same rate: about 1.0 s per GB of state on this node.
- Fit on the joint path is CPU only; prediction then runs the training rows again. Both paths cost the same for one prediction (TabArena predicts once).
- Row ICL and the head: about 10 s for the 200,000 training rows and 13 s for the 250,000 test rows (one member).
- CPU preprocessing, one member on 200,000 × 768: the `power` kind's Yeo-Johnson fit 123.7 s (sklearn `PowerTransformer.fit`), `quantile` 12.8 s fit and 27.3 / 33.8 s to transform the training / test rows, `robust` 6.8 s, `standard` 2.2 s. The 8 default members (2 of each kind) take 397 s to fit, which is the 408 s fit time of the 2026-12-04 split.
- The 8-member split is about 8 × 290 s + 530 s of CPU, 2,850 s, on this node. The same split took 4,966 s on the 2026-12-04 GPU_8xH100 node. Fitting the copy rate to that run's offloaded splits (`maps_router`, `santander`) gives about 2.8 s per GB there, against 1.0 here. The splits without an offloaded state agree with the profile (`covertype` predicted 207 s, measured 217).

### The copies, and the state on the GPU

- The copy bandwidth of the GPU_1xH100 node itself (`profile_large.py --copy-bench`, job `275515795649419`): a 1.6 GB chunk host to device 14.2 GB/s, device to host 6.9-7.3 GB/s, both at once 9.5-9.9 GB/s, the same for a pinned buffer from the caching allocator and for one registered in place. The offload's 10 GB/s is that limit, so the copy pipeline (`_HostRows`) is not what to fix; keeping the state off the CPU is.
- `maps_router` at 50,000 context rows with the state on the GPU (`interleaved_state_device_bytes` 48 GB; the state is 39.5 GB): one member fits in 16.0 s and predicts in 57.0 s, 4.3 times faster than the 314 s at 200,000 rows on the CPU. The test rows' block pairs, 45.2 s, are now most of it. Peak GPU memory 54.9 GB.
- `torch.compile` of the row blocks, the column spread and summary and the row ICL layers (dynamic shapes; `--variants compile`): the test rows' block pairs take 22.4 s instead of 45.2, after a fit slowed by the compilation (35.2 s against 16.0). The largest prediction difference from the eager run is 0.096 target standard deviations, more than rounding; it is not used below without an accuracy check.
- 4 times larger row chunks (`chunk4`) ran out of GPU memory with the state on the GPU.

### A cost model

`cost_model.py`: per member, 0.38 µs per context cell, 0.23 µs per test cell, 0.24 ns per (context row, row) pair of the row ICL, 1.0 s (one-H100 node) or 2.8 s (eight-H100 node) per GB of offloaded state, and 2.6 µs per context cell and 0.69 µs per test cell of CPU for all 8 members. On the 39 large splits of 2026-12-04 it predicts 8.81 GPU-h against 8.29 measured (median split ratio 1.02; the range 0.47-3.20 is mostly the column count, which one-hot encoding raises: `porto_seguro`'s 37 features become about 100 columns).

| Setting | GPU-h of fit + predict, 39 splits | Longest split, h |
|---|---|---|
| 200K shared context, 16 GiB state on the GPU, 8x node (2026-12-04) | 8.3 measured | 1.38 measured |
| the same on a 1x node | 5.1 | 0.76 |
| 50K context per member, state up to 48 GB on the GPU | 1.2 | 0.20 |
| 10K, the same | 0.7 | 0.15 |
| all training rows, 16 GiB, 8x node | about 31 | 6.8 |

## 3. Error and time by context size

The 22 large datasets (39 splits; `eval_large.yaml`) with one random context of 10,000 or 50,000 rows per fit, shared by the 8 members (`--subsample-train-rows`, as the 200,000 of the control), seed 0, against the 2026-12-04 control (200,000 rows, seed 0) on the same splits; and the 50,000-row arm again with seed 1, which draws other rows and other member seeds (the noise). The cell state stays on the GPU up to 48 GB (`--state-device-gb 48`; the values are those of the CPU path up to rounding), on GPU_1xH100 nodes. G is the arm's error over the control's (`paired_large.py`), below 1 better.

| Group | Datasets | 10K | 50K | 50K, seed 1 |
|---|---|---|---|---|
| All | 22 | 1.049 (0.989-1.126), 9 better / 13 worse | 0.988 (0.953-1.026), 12 / 10 | 0.996 (0.963-1.034), 12 / 10 |
| Regression | 9 | **0.945** (0.890-0.992), 8 / 1 | **0.939** (0.893-0.973), 9 / 0 | 0.944 (0.907-0.975), 9 / 0 |
| Binary | 11 | **1.146** (1.070-1.257), 0 / 11 | 1.030 (0.991-1.086), 2 / 9 | 1.040 (0.999-1.095), 2 / 9 |
| Multiclass | 2 | 1.028, 1 / 1 | 0.985, 1 / 1 | 1.000, 1 / 1 |
| 100K-200K rows | 7 | 1.083, 1 / 6 | 1.011, 3 / 4 | 1.017, 3 / 4 |
| 200K-500K rows | 4 | 1.173, 1 / 3 | 1.062, 1 / 3 | 1.072, 1 / 3 |
| 500K-1M rows | 11 | 0.987, 7 / 4 | 0.948 (0.904-0.985), 8 / 3 | 0.957, 8 / 3 |
| Grouped splits | 3 | 0.897, 2 / 1 | 0.923, 3 / 0 | 0.931, 3 / 0 |
| Fit + predict, s (control: 29,836) | | 2,595 | 4,263 | 4,242 |

Runs: 10K job `776582315906457` (MLflow `8e1b3cc7f70d49daa7cb968fb2e5d7b6`); 50K job `61893951226475` (`1151ea5c…`) with `maps_router_eta_1m` from job `423009569974162` (`57cfc33d…`); 50K seed 1 job `308558418292828` (`c11eb48a…`) with `maps_router_eta_1m` from job `224191220716427` (`73905bdf…`). In the first jobs `maps_router_eta_1m` ran out of GPU memory: its 37.5 GiB state did not fit as one block next to 28.6 GiB the caching allocator held reserved but unused. The reruns of that split alone use `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (now in `eval_large.yaml`). No other split failed; `amex_non_iid_1m` is above the supported size in every run.

Per dataset (error over the control's):

| Dataset | Train rows | Task | 10K | 50K | 50K, seed 1 |
|---|---|---|---|---|---|
| give_me_some_credit | 100,000 | binary | 1.034 | 1.003 | 1.009 |
| santander_customer_transaction | 133,334 | binary | 1.184 | 1.026 | 1.043 |
| acquire_valued_shoppers | 140,701 | binary | 1.011 | 0.997 | 0.993 |
| kickstarter | 166,292 | binary | 1.202 | 1.040 | 1.065 |
| homesite_quote_conversion | 173,836 | binary | 1.174 | 1.038 | 1.032 |
| home_credit_default_risk | 205,005 | binary | 1.096 | 1.023 | 1.025 |
| porto_seguro | 396,804 | binary | 1.093 | 1.008 | 1.011 |
| ieee_fraud_detection | 417,559 | binary | 1.738 | 1.288 | 1.311 |
| lending_club_1m | 814,751 | binary | 1.053 | 1.009 | 1.021 |
| sepsis_prediction_1m | 970,175 | binary | 1.033 | 0.919 | 0.932 |
| home_credit_default_stability_1m | 1,000,000 | binary | 1.136 | 1.019 | 1.035 |
| covertype | 482,741 | multiclass | 0.910 | 0.956 | 0.972 |
| consumer_complaints_1m | 1,000,000 | multiclass | 1.161 | 1.015 | 1.029 |
| sf_permit_time | 108,379 | regression | 1.003 | 0.991 | 0.998 |
| allstate_claims_severity | 125,545 | regression | 0.998 | 0.982 | 0.983 |
| rossmann_store_sales | 802,996 | regression | 0.855 | 0.784 | 0.823 |
| electric_motor_temperature | 968,996 | regression | 0.767 | 0.895 | 0.890 |
| climate_model_weather_1m | 1,000,000 | regression | 1.000 | 0.960 | 0.957 |
| cooking_time_1m | 1,000,000 | regression | 0.980 | 0.970 | 0.973 |
| delivery_eta_1m | 1,000,000 | regression | 0.991 | 0.981 | 0.981 |
| maps_router_eta_1m | 1,000,000 | regression | 0.951 | 0.944 | 0.944 |
| mercari_price_suggestion_1m | 1,000,000 | regression | 0.994 | 0.960 | 0.959 |

Reading:

- **Regression gets worse with long contexts.** A 50,000-row context beats the 200,000-row one on all 9 regression datasets (G 0.939), and 10,000 rows beat it on 8 of 9 (0.945); between the two, 50,000 is better on 8 of 9 (not on `electric_motor_temperature_prediction`, 0.767 at 10,000). So the regression error has a minimum between 10,000 and 200,000 context rows, near 50,000 on most of these tables. This is the pattern the stage-1 weights showed on TabArena with the full context ("Outside the plan: the stage-1 end with the full context", `v2-top5-results.md`: regression the worst beyond the trained length), now for the 1.5 weights at about 5 to 20 times their trained 10,240 rows.
- **Classification keeps gaining from rows.** On the binary tables the error falls from 10,000 to 50,000 to 200,000 rows (G 1.146, 1.030, 1); `ieee_fraud_detection` most (1.738 and 1.288). The exceptions are the grouped splits (`sepsis_prediction_1m`, `covertype`, and `electric_motor_temperature_prediction` among the regressions), where fewer rows did better.
- **Noise.** Seed 1 against seed 0 at 50,000 rows: G 1.008 (1.004-1.014), the error per dataset differing by 1.0% on average (standard deviation of the log ratio 1.2%) and at most 4.9% (`rossmann_store_sales`). The member seeds are the same for every dataset of a run, so a seed moves all datasets a little in the same direction, and the interval of one G over datasets does not cover that. Below, a difference is read as an effect only when it is clearly above this: about 1% on G between runs with different seeds, a few percent on one dataset. Comparisons at the same seed share the member seeds.
- **Time.** 50,000 rows take 4,263 s of fit and predict on the 39 splits instead of 29,836, 7.0 times less (the control ran on an 8x node, where copies are about 2.8 times slower; the cost model puts the control's setting at 5.1 GPU-h on a 1x node, so about 1.6 times of the 7.0 is the node and about 4.3 times the setting).

## 4. Inference-only prescriptions

Each was planned with its expected effect, the resolution of the comparison and the decision before it ran (rule 5 of `v2-retrospective.md`); the resolution is the seed noise of section 3.

### 4.1 One context per member (`max_context_rows`, `context_sampling="per_member"`)

The option added to `tabsil.inference.ensemble` on this branch (off by default): above `max_context_rows` training rows, each member's context is its own slice of one shuffled row order, so the 8 members together see up to 8 times as many distinct rows as one shared subsample, at the same cost; every class keeps a row in every context. Kumo-Tabular's adapter does the same with 16 members of 200,000 rows.

- Planned: expected 0 to −3%, more for classification (more distinct rows); read against the shared 50,000-row arm at the same seed. Adopt if G ≤ 0.99 with the interval below 1.
- Run: 50,000 rows per member, job `557690439006603` (MLflow `243beda11bd1474c9fd8cc2685376291`) with `maps_router_eta_1m` from job `494035453615731` (`c7bdfe9a…`); 22 datasets, no failed split.

| Group | vs shared 50K, same seed | vs the control (shared 200K) |
|---|---|---|
| All, 22 datasets | **0.979** (0.962-0.990), 22 better / 0 worse | **0.967** (0.938-0.992), 13 / 9 |
| Regression, 9 | 0.988 (0.981-0.995), 9 / 0 | **0.927** (0.880-0.967), 9 / 0 |
| Binary, 11 | 0.969 (0.938-0.988), 11 / 0 | 0.998 (0.973-1.018), 3 / 8 |
| Multiclass, 2 | 0.992, 2 / 0 | 0.977, 1 / 1 |
| 500K-1M rows, 11 | 0.985 (0.980-0.991), 11 / 0 | 0.934 (0.889-0.972), 8 / 3 |
| Fit + predict, s | 4,471 (shared 50K: 4,263) | 4,471 (control 29,836) |

- Every dataset is better with a context per member than with the shared one, at the same cost. Against the control, the binary tables are level with the 200,000-row context at a quarter of its rows per member (`ieee_fraud_detection` 1.067 is the one still behind; `sepsis_prediction_1m` 0.898 ahead), and the regression tables keep the gain of the shorter context (`rossmann_store_sales` 0.770, `electric_motor_temperature_prediction` 0.877, `climate_model_weather_forecasting_1m` 0.929, `mercari_price_suggestion_1m` 0.939, `maps_router_eta_1m` 0.938).
- Decision: adopted as the inference-only setting for large tables (section 5).

### 4.2 Calendar features of datetime columns (`eval.py --datetime-features`)

TabArena's model-agnostic preprocessing gives every other method its datetime columns expanded by skrub's `DatetimeEncoder` (year, month, day, hour, weekday, circular encodings; `tabarena/benchmark/preprocessing/date_feature_generators.py`). TabSil's arena system is an external system that gets the raw table and passes a datetime column as its seconds only (`_arena_system.prepare_frame`). The flag appends year, month, day, hour, weekday and the sines and cosines of month, day, hour and weekday per datetime column, by wrapping `prepare_frame` from `eval.py` (the module `datetime_features.py`; `_arena_system.py` is unit C's file and is not changed).

- Planned: expected 0 to −5% on the tables where time of day, weekday or season matter; read at the same seed against the same setting without the flag. Adopt as a default if G ≤ 0.99 with the interval below 1 on the large tables and no loss below 100,000 rows.
- Large tables with a datetime column (13), at the shared 50,000-row setting, against the 50K arm: job `595129987883947` (MLflow `177e7d55249f4a6bb7d699bc086e02f1`); `maps_router_eta_1m` rerun pending. On the 12 others G **0.986** (0.963-1.005), 5 better / 7 worse: `rossmann_store_sales` **0.877**, `kickstarter` 0.940, the others within 2.5% of 1 (`consumer_complaints_1m` 1.024).
- The 10 BeyondArena datasets below 100,000 rows with a datetime column, at the control's setting, against the control: job `493226433834789` (MLflow `40a8330a0e154883b11ccb763d17f3db`), 101 splits, none failed: G **0.999** (0.974-1.017), 3 / 7; the 4 binary tables 1.006 to 1.034 worse, `ghanas_indigenous_intel` 0.904.
- Decision: not adopted. The gain is two datasets' (`rossmann_store_sales` −12%, `kickstarter` −6%), the rest is within the seed noise. A change of the column count reshuffles every member's column order, which is itself a reseed, so single-dataset moves of 1-3% are expected either way.
- Found on the way, not measured: the package's own preprocessing (`tabsil.inference.preprocessing.to_numeric`, for callers outside this harness) treats a datetime column as categorical; a later timestamp than any training row is then an unseen category and becomes missing (checked on a 3-row frame). On a temporal split every test row would lose the column. That file is unit C's.

### 4.3 Speed without a change of values

- **The cell state on the GPU.** With the context rows' state allowed up to 48 GB on an 80 GB H100 (`interleaved_state_device_bytes`, `eval.py --state-device-gb 48`), a 50,000-row context of the widest table stays on the GPU and the host copies of section 2 disappear (`maps_router` one member: 73 s against 314 s at 200,000 rows on the CPU). The same computation runs either way (`_rows_interleaved_offload` with the state on the device or on the CPU), so the values agree to rounding. A state that large is one allocation: it needs `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` after other tables have fragmented the caching allocator (section 3). No TabArena table reaches the default 16 GiB, so TabArena does not change.
- **`torch.compile`** of the repeated blocks: 2.0 times faster on the test rows' block pairs after a compilation of about 20 s, but the largest prediction difference was 0.096 target standard deviations; not adopted without an accuracy run (not done).
- **CPU preprocessing** (not changed): the `power` kind's Yeo-Johnson fit is 124 s per member on 200,000 × 768 (2 of 8 members). At 50,000 context rows it is about 31 s per member. Fitting its λ on a subsample would save most of it; not measured.

## 5. Proposal and estimates for the next step

Pending.

## Not measured

Pending.

## GPU time

| Job | What | GPUs | Seconds | H100-h |
|---|---|---|---|---|
| 812023223398270 | one-member profile (`profile_large.py`) | 1 | 2,247 | 0.62 |
| 275515795649419 | copy benchmark and speed variants (failed at `chunk4`, out of GPU memory) | 1 | 232 | 0.06 |

## Files

`training/scripts/large_tables/`:

- `gap_breakdown.py`: the gap of section 1 from a run's files and the `tabarena` result cache (no GPU)
- `profile_large.py`, `profile_large.yaml`: the one-member profile and the copy benchmark
- `cost_model.py`: the cost model of section 2
- `eval_large.yaml`: BeyondArena on the 22 large datasets (`eval.py --datasets`)
- `paired_large.py`: paired comparison of such runs against a control
