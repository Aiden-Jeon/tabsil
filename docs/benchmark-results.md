# Results on other tabular benchmarks

The 1.5 weights (Hub repo `aiden-jeon/tabsil-1-5` at the tag `v1.5`) on five public benchmarks besides [TabArena](../README.md#benchmarks), measured from 2026-12-04. They are benchmarks that both Causilo 1.5 and TabPFN-4 report. Every run uses TabSil's default inference (8 members, no tuning). BeyondArena runs in this repository's harness, which is not the leaderboard's protocol (one fit per split without bagging, a context cap, one split filled in; see its section); the other four run through each benchmark's own evaluation code and protocol for a model. The RamanBench, STRABLE and MulTaBench ranks are TabSil added alone to the benchmark's published results with the benchmark's own ranking code.

**Submissions (state on 2026-12-07).** All five were submitted to their leaderboards on 2026-12-04; the last column of the table says where each result comes from.

- **ScoringBench:** merged on 2026-12-05 ([ScoringBench#21](https://github.com/jonaslandsgesell/ScoringBench/pull/21), the model; [ScoringBenchOutput#7](https://github.com/jonaslandsgesell/ScoringBenchOutput/pull/7), the results). The leaderboard is a ledger of submitted results, so TabSil's rows are on it; the ScoringBench numbers below are the ledger's own ranking, read on 2026-12-07.
- **RamanBench:** merged on 2026-12-05 ([ml-lab-htw/RamanBench#246](https://github.com/ml-lab-htw/RamanBench/pull/246)). The maintainers run the model on their own hardware for the leaderboard; on 2026-12-07 the board had no TabSil row yet.
- **STRABLE:** merged on 2026-12-07 ([gblayer/strable-leaderboard#153](https://github.com/gblayer/strable-leaderboard/pull/153)). The board runs the 108 tables after the merge; on 2026-12-07 there was no TabSil result yet.
- **MulTaBench:** the pull request ([alanarazi7/MulTaBench#333](https://github.com/alanarazi7/MulTaBench/pull/333)) is open.
- **BeyondArena:** a run was requested with the TabArena submission ([autogluon/tabarena#770](https://github.com/autogluon/tabarena/pull/770), merged 2026-12-07); there is no board result for TabSil.

| Benchmark | What it tests | TabSil 1.5 | Place | TabPFN-3.5 | Best entry | Source |
| --- | --- | --- | --- | --- | --- | --- |
| [BeyondArena](#beyondarena-core2k) Core2K, repository harness | 142 datasets, random, temporal and grouped splits, up to 1M rows | Elo 1297 (+48/−40) | 7th of 41 | 1372 | Kumo-Tabular 1426 | repository harness |
| [RamanBench](#ramanbench-v1) v1 | 135 tasks on Raman spectra (up to 11,700 columns) | Elo 1436 (+30/−28) | 10th of 72 | 1404 | Kumo-Tabular 1519 | own run; board's run pending |
| [STRABLE](#strable-tf-idf-board), TF-IDF board | 108 tables with string columns | median score 0.804 | 2nd to 4th of 18 | 0.790 | Kumo-Tabular 0.807 | own run; board's run pending |
| [MulTaBench](#multabench-frozen-s) text, Frozen-S | 40 tables with text columns | Elo 1602 (1521 to 1684) | 10th of 25 | 1630 | Causilo 1.5 1822 | own run; submission open |
| [MulTaBench](#multabench-frozen-s) image, Frozen-S | 40 tables with images | Elo 1743 (1677 to 1817) | 6th of 25 | 1739 | Causilo 1.5 1873 | own run; submission open |
| [ScoringBench](#scoringbench), 98 datasets | probabilistic regression (CRPS) | mean rank 16.2 | 12th of 70 | 13.0 | TabPFN-4 Thinking (API) 3.3 | leaderboard ledger, 2026-12-07 |

In short: TabSil is near the top on ordinary tables of up to medium size, and behind on temporal splits, on tables with more than about 100,000 rows, and on text and high-cardinality features. It was trained on tables of at most 10,240 rows and 100 features.

TabBench-Bio, the sixth benchmark both vendors report, is not measured: on 2026-12-04 the evaluation job could not download several of its sources (Harvard Dataverse, ChEMBL, GDC).

The wrappers and job specs of the four external benchmarks are not in this repository; BeyondArena runs with `training/scripts/eval.py`.

## BeyondArena (Core2K)

[BeyondArena](https://huggingface.co/datasets/TabArena/BeyondArena) extends TabArena to 142 datasets with temporal and grouped splits, text and high-cardinality columns and tables of up to a million rows; `core2k` is its official 2,000-split roster. The repository's harness runs it like TabArena: one fit per split without bagging, Elo with TabArena's method against the 40 methods shipped with the pinned `tabarena` package plus the checkpoint, with XGBoost (default) at 1000. It is on the board's scale but not the official protocol.

- **Context cap.** Splits with more than 200,000 training rows use 200,000 of them, drawn at random once per fit (`--subsample-train-rows 200000`); Causilo's own BeyondArena run caps its context at the same size. Without it a single one-million-row table did not finish in two hours.
- **tabsil 0.2.3.** The table below is the tabsil 0.2.2 run. From 0.2.3 the estimators replace the shared subset by their default for large tables: above 50,000 (regression) or 200,000 (classification) training rows, each of the 8 members reads its own subset of that many rows. The 18 datasets this changes were run again on 2026-12-07 and put into the run below: Elo 1312 (+42/−40) on all splits (7th of 41), 913 on large tables (23rd of 35), 978 on temporal splits (21st), 1134 on grouped splits (17th) and 1108 on high-cardinality columns (11th). On the 22 datasets with at least 100,000 training rows the error is 0.966 of the table's run (geometric mean, 95% interval 0.938 to 0.985; regression 0.927, classification 0.993) and the fit and predict time 0.44 of it; the slowest million-row split took 38 minutes instead of 83.
- **Coverage.** 1,999 of the 2,000 splits ran. `amex_non_iid_1m` has 1,000,350 training rows, above TabSil's limit of 1,000,000 (checked before the cap), and is filled with the RandomForest (default) result, as the board does. From tabsil 0.2.4 the limit is 10,000,000 rows with the per-member contexts, and the split runs (ROC AUC 0.937 at 0.2.3's default context, in 503 s on one H100; not in the table).
- **tabsil 0.2.4.** Classification above 200,000 training rows gives each member 50,000 rows instead of 200,000. The tables here were run before that.

| Subset | TabSil 1.5 Elo | Place | TabPFN-3.5 | Best in the pool |
| --- | --- | --- | --- | --- |
| **All 2,000 splits** | **1297** (+48/−40) | **7th of 41** | 1372 | Kumo-Tabular 1426 |
| Random splits | 1453 | 4th | 1499 | Kumo-Tabular 1571 |
| Temporal splits | 920 | 26th | 1173 | 1173 (three methods) |
| Grouped splits | 1120 | 19th | 1158 | RealMLP (tuned + ensembled) 1247 |
| Tiny tables | 1426 | 6th | 1446 | Kumo-Tabular 1498 |
| Small tables | 1475 | 6th | 1490 | LimiX-2 1597 |
| Medium tables | 1388 | 4th | 1456 | Kumo-Tabular 1539 |
| Large tables | 820 | 23rd of 35 | 1166 | RealMLP (tuned + ensembled) 1273 |
| Low-dimensional | 1391 | 5th | 1433 | Kumo-Tabular 1460 |
| High-dimensional | 1159 | 8th | 1292 | Kumo-Tabular 1398 |
| Text columns | 1102 | 20th | 1454 | Kumo-Tabular, TabPFN-3.5 1454 |
| High-cardinality columns | 1052 | 16th | 1280 | Kumo-Tabular 1296 |

- The pool's first eight: Kumo-Tabular 1426, Kumo-Tabular-Medium 1373, TabPFN-3.5 1372, Causilo (1.0) 1323, TabPFN-3.5-Fast 1317, Kumo-Tabular-Small 1316, TabSil 1.5 1297, LimiX-2 1288. Causilo 1.5 and TabPFN-4 are not in the package's pool; their vendors report 1455 and 1521.
- Each subset is its own Elo fit, as on the public board, so the subset values are not on one scale.
- Time: 3 h 37 min on 8×H100 (29 H100-hours). Prediction on the largest test sets takes most of it: 76 minutes for the one split of `maps_router_eta_1m`, 62 for `home_credit_default_stability_1m`.
- Reproduce: `training/scripts/eval.py --suite beyondarena --subsample-train-rows 200000 --max-context-rows 0 --classifier-path hf://aiden-jeon/tabsil-1-5@v1.5 --regressor-path hf://aiden-jeon/tabsil-1-5@v1.5 --shards 8` (job spec `training/scripts/eval_arena.yaml` with `TABSIL_SUITE=beyondarena`). `--max-context-rows 0` is for the table's run: the script gives the ensembles the estimators' default for large tables, which that run did not have. Without the two flags it runs the tabsil 0.2.3 setting.

## RamanBench v1

[RamanBench](https://github.com/ml-lab-htw/RamanBench) (arXiv 2605.02003) predicts material, chemical, biological and medical properties from Raman spectra: the features are the intensities at up to about 11,700 wavenumbers. Its v1 protocol has 135 tasks (21 classification, 114 regression), three outer folds each, and bags every model over three inner folds with AutoGluon.

- **Run.** TabSil as a scikit-learn estimator through the benchmark's `evaluate_estimator`, with the protocol's bagging, time limit (600 s per fit) and row caps. Tasks wider than 768 columns use TabSil's 768 columns per member. 405 of 405 folds, none failed.
- **Result.** With the benchmark's `compare` on its bundled reference results (71 models and TabSil): Elo **1436** (+30/−28), **10th of 72**; regression 1461 (7th), classification 1355 (11th).

| Model | Elo, all tasks |
| --- | --- |
| Kumo-Tabular | 1519 |
| Kumo-Tabular-Medium | 1492 |
| Chakra-Tab (full) | 1479 |
| RamanPFN | 1462 |
| TabFM | 1452 |
| Seldon | 1450 |
| **TabSil 1.5** | **1436** |
| LimiX-2 | 1423 |
| TabPFN-3.5 | 1404 |

- The public board has entries without per-fold results in the bundle (TabPFN-4 1582, Causilo 1.5 1524, TabPFN-3.5-Thinking 1501, Lattice 1467). Placed by its Elo among the board's 78 published entries, TabSil would be 16th.
- Time: 3 h 39 min on 8×H100 (29 H100-hours) for the run, about 11 to 17 minutes per task, most of it the benchmark's harness and the preprocessing of thousands of columns.

## STRABLE (TF-IDF board)

[STRABLE](https://github.com/soda-inria/strable) (arXiv 2605.12292) is 108 real tables with string columns (76 regression, 32 classification). On its TF-IDF board a pipeline is the board's string encoder followed by a tabular model; the score is R² or ROC-AUC per fold, and the board orders pipelines by the median over the 324 folds.

- **Run.** The board's tables, official outer folds, TF-IDF encoder and metric at snapshot v0.1.24, with TabSil as the model. 324 of 324 folds scored. Three tables have more than 768 encoded columns (at most 992). The board's sandbox was not used, so times are not comparable.
- **Result.** Median score **0.804** (regression 0.727, classification 0.897): 2nd of 18 TF-IDF pipelines by the board's ordering, 4th by the mean rank over folds.

| TF-IDF pipeline | Median score | Mean rank over folds | Folds where TabSil is ahead |
| --- | --- | --- | --- |
| Kumo-Tabular | 0.807 | 2.15 | 26% |
| **TabSil 1.5** | **0.804** | **3.79** | |
| Kumo-Tabular-Medium | 0.803 | 3.52 | 49% |
| Chakra-Tab (medium) | 0.803 | 3.57 | 53% |
| TabFM | 0.795 | 6.83 | 78% |
| TabPFN-3.5 | 0.790 | 6.45 | 81% |
| Causilo (1.0) | 0.790 | 7.56 | 90% |

- **How far the place can be trusted.** The board's Ridge entry, run through the same driver on eight tables, differs from the board's own per-fold scores by 0.010 (standard deviation) with a mean of +0.002. That is as large as the gaps among the second to fourth pipelines and much smaller than the gap to TabPFN-3.5. So TabSil is in the group behind Kumo-Tabular and ahead of TabPFN-3.5; its place inside that group is not resolved.
- Causilo 1.5 and TabPFN-4 have no TF-IDF rows on the board. The board has no Elo; the Elo values the vendors quote for it are their own.

## MulTaBench (Frozen-S)

[MulTaBench](https://github.com/alanarazi7/MulTaBench) (arXiv 2605.10616) has 40 tables with text columns and 40 with images. In its Frozen-S setting the text is embedded with a frozen `e5-small` and the images with a frozen DINOv3-small, and a tabular model predicts from the embeddings and the other columns; each track has six splits per dataset and at most 10,000 training rows.

- **Run.** The benchmark's evaluator with its pinned embedding caches, TabSil as the tabular model. 240 of 240 runs on each track. The widest table has 680 columns, so the 768-column cap never applies.
- **Result.** Elo with the benchmark's code on its published per-fold results (it reproduces the public board within 1 Elo):

| Frozen-S entry | Text Elo | Image Elo |
| --- | --- | --- |
| Causilo 1.5 | 1822 | 1873 |
| Kumo-Tabular | 1805 | 1832 |
| LimiX-2 | 1784 | 1832 |
| Kumo-Tabular-M | 1752 | 1778 |
| TabFM | 1702 | 1751 |
| TabPFN-3.5 | 1630 | 1739 |
| **TabSil 1.5** | **1602** (1521 to 1684), 10th of 25 | **1743** (1677 to 1817), 6th of 25 |

- TabPFN-4 is not in the published results at the commit used (`89fa285`).

## ScoringBench

[ScoringBench](https://github.com/jonaslandsgesell/ScoringBench) (arXiv 2603.29928) scores the predictive distribution of regression models with CRPS and other proper scoring rules: 98 datasets, five folds, at most 3,000 rows per dataset. Its leaderboard ranks models by their mean rank over the datasets.

- **Run.** TabSil's predictive distribution (the bucket probabilities on its regression borders) is handed to the benchmark as a histogram, without resampling. All 98 datasets ran, 490 folds, none failed. For 34 of them the OpenML description's file URL returned HTTP 404 (2026-12-04), so their ARFF files were read from OpenML's dataset store (checked against the description's MD5) into scikit-learn's cache; the data are the same files.
- **Submitted** on 2026-12-04 and **merged** on 2026-12-05 ([ScoringBench#21](https://github.com/jonaslandsgesell/ScoringBench/pull/21), [ScoringBenchOutput#7](https://github.com/jonaslandsgesell/ScoringBenchOutput/pull/7)). The places below are the ledger's own ranking files (`cd_data_<metric>.json` of [ScoringBenchOutput](https://github.com/jonaslandsgesell/ScoringBenchOutput)), read on 2026-12-07 with 70 models; the ledger ranks the models on 97 of the datasets (56 for CDE loss). A model added later moves the places: on 2026-12-05, before TabPFN-4 Thinking (API, medium) was added, TabSil was one place higher on every metric.
- **Result.** CRPS mean rank **16.2**, **12th of 70** (17th by the board's z-score ranking). On the other metrics: RMSE 9th, MAE 11th, 90% interval score 13th, CDE loss 52nd.

| Model | Mean rank (CRPS) | Place |
| --- | --- | --- |
| TabPFN-4 Thinking (API, medium) | 3.30 | 1 |
| TabPFN-4 (API) | 4.66 | 2 |
| Zitra | 5.19 | 3 |
| Causilo 1.5 | 5.39 | 4 |
| Kumo-Tabular (large) | 6.34 | 5 |
| Kumo-Tabular (medium) | 8.70 | 8 |
| TabPFN-3.5 | 12.96 | 9 |
| Kumo-Tabular (small) | 13.42 | 10 |
| **TabSil 1.5** | **16.18** | **12** |

- The repository has no Elo; the "CRPS Elo" the vendors quote is their own computation.
- The stage-3 trial's weights (see the model card) read the same here: a CRPS ratio of 1.0008 to the published weights over the 64 datasets that could be downloaded on 2026-12-04, 60 of them within 0.5%.
