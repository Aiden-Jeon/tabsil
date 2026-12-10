---
license: apache-2.0
library_name: pytorch
pipeline_tag: tabular-classification
tags:
  - tabular-foundation-model
  - prior-data-fitted-networks
  - in-context-learning
  - tabular-classification
  - tabular-regression
---

![TabSil](images/tabsil-banner.png)

# TabSil 1.5

TabSil is a tabular foundation model. One set of weights handles both classification and regression: give it a training table and it predicts the test rows in a single forward pass (in-context learning), with no gradient steps on your data. It was trained only on synthetic tables from the TabICLv2 graph SCM prior, extended with two groups of table transforms adapted from Kumo-Tabular's prior (see Training). Code: [Aiden-Jeon/tabsil](https://github.com/Aiden-Jeon/tabsil) (model `src/tabsil/models/column_row_transformer.py`, structure and inference `src/tabsil/recipe.py`, training `training/src/tabsil_train/recipe.py`, prior `training/src/tabsil_train/priors/`).

*Sil* (실) is Korean for *thread*: the model reads a table by weaving through its columns and rows.

TabSil combines published designs (TabPFN-3.5, Kumo-Tabular, TabICLv2; see Acknowledgements). It is not a checkpoint of any of them, and it includes none of their weights.

This card describes the **1.5 weights** on `main` and at the tag `v1.5` (`sha256:6331968e6d5f`, the first 12 hex digits of the SHA-256 of `model.safetensors`). The earlier weights, v1 and v1.2, are in the repo [aiden-jeon/tabsil](https://huggingface.co/aiden-jeon/tabsil) (see Versions). The architecture, the priors and the inference are those of v1.2; what changed is the amount of training: stage 1 has 500k steps instead of 250k, and stage 2 has 40k steps instead of 10k.

## Model

- Architecture: column/row stages → in-context stage (`column_row_transformer`), 221,548,733 parameters.
  - **Cell encoder** (TabPFN-3.5): each feature is z-normalised over the training rows, and missing cells get an indicator. A token holds 3 features. Learned Fourier features and within-column ECDF ranks are added. Width 256.
  - **Column / row stages** (Kumo-Tabular): 6 interleaved pairs of a column block (256 inducing points that summarise the training rows) and a row block (4 CLS tokens per row), 4 heads each. The 4 CLS outputs are joined into one 1,024-wide row vector. Test rows read the training-row summaries but never each other.
  - **In-context stage** (TabPFN-3.5): 24 layers, 16 heads, width 1,024. Training rows attend to each other; test rows attend to training rows only.
  - **Attention temperature** (Kumo-Tabular): gain-free q/k RMSNorm × a learned log-scale (`logscale`; the row stage uses `gated_logscale`, whose query gate follows TabICLv2's QASSMax). No logit soft-cap.
  - **Outputs:** classification uses a many-class retrieval decoder (TabPFN-3.5). Regression predicts 999 quantiles trained with the pinball loss (Kumo-Tabular), turned into a distribution over 5,000 buckets for prediction. The target encoders and a pre-head MLP are per task; everything else is shared.
- Inputs: up to 160 classes, 1,000,000 training rows and 6,000 features (the limits TabSil is evaluated with, the same as TabPFN-3.5's). From tabsil 0.2.4, 10,000,000 training rows with the per-member contexts of large tables; 1,000,000 for a context read whole. Training covered up to 10,240 rows and 100 features (see Limitations).
- Inference (tabsil 0.1.1 and later): an ensemble of 8 members. Each member shuffles features and classes and adds a row-identifier column: random for the training rows, a hash of the row's values for test rows (so a test row's prediction does not depend on the other test rows).
  - Numeric columns: the members cycle through four transforms, following Kumo-Tabular: the values as they are, Yeo-Johnson, robust scaling (median and interquartile range, squashed smoothly into ±3) and rank-Gauss.
  - Categorical columns: those with at most 20 categories are one-hot encoded, as long as the table stays within 100 columns. Those with more also get a column of log(1 + training-row count of the category).
  - Wide tables: tables with more than 768 columns give each member 768 of them, split so that every column is used about equally often (`balanced`).
  - Large tables (tabsil 0.2.3 and later): on a table with more than 50,000 (regression) or 200,000 (classification) training rows, each member reads its own subset of that many rows (from tabsil 0.2.4: 50,000 for both tasks), taken from one shuffled order so that every row is in about the same number of members. Smaller tables predict as before. `max_context_rows=None` turns it off.
  - Outputs: classification averages the members' softmax at temperature 1.0. In regression, half of the members also power-transform the target, and each numeric transform meets both target forms.
  - Settings: the member count, kinds, column cap, category counts and temperature ship in `config.json` (`inference`); they are those of v1.2. Every number on this card uses them. The large-table sizes are in the package, not in `config.json`. The card's numbers were measured with tabsil 0.2.2, before that default: TabArena's tables are all below the sizes, so its numbers do not change; BeyondArena's change is given in its section; the other benchmarks were not run again.
  - Speed: `fit` runs the training rows through the model once and keeps what the test rows read from them, so `predict` runs only the test rows.

## Training

Two stages of the TabICLv2 curriculum ([arXiv 2602.11139](https://arxiv.org/abs/2602.11139), public scripts `scripts/train_v2_clf_stage{1,2,3}.sh`): stage 1 on short tables, stage 2 on long tables. Stage 2 starts from stage 1's weights with a fresh optimizer. Both stages: batches of 256 tables, each step one task (the tasks alternate), Muon on every parameter (momentum 0.9, decoupled weight decay 0.01, the Newton-Schulz step split over the GPUs), 1% warmup then cosine decay to 0, gradient clip 10, bf16 autocast with TF32 matmuls, `torch.compile`. Tables have at most 100 features (fewer for the longest tables); half of the classification tables are binary; graphs and datasets that the TabICL filter marks as unpredictable are drawn again.

| Stage | Steps | Tables | Prior | Peak lr (warmup) | GPUs | Compute |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 500k, as two schedules of 250k | 1,024 rows, 30–90% of them training rows | `graph_scm` (TabICLv2) | 8e-4 (2,500 steps), in each schedule | 32×H100 for the first schedule; 8×H100 for 80k steps of the second, then 32×H100; 4 tables per GPU | 1,593 + 1,192 H100-hours |
| 2 | 40k | 400–10,240 rows (log-uniform), 79–81% training rows | `graph_scm_hicard_missing` | 1e-4 (400 steps) | 32×H100, 1 table per GPU, 8 accumulation steps | 33.5 h, 1,071 H100-hours |

**Stage 1** is v1.2's 250k-step stage 1 followed by a second schedule of 250k steps that starts from its end weights: a new optimizer, a 1% warmup back to 8e-4 and a cosine decay to 0, with another seed, so the tables are new. The first schedule was trained with the same model code in [minipfn](https://github.com/Aiden-Jeon/minipfn) (2026-11-19 to 11-21) and converted to the TabSil format tensor by tensor (the conversion script of [#55](https://github.com/Aiden-Jeon/tabsil/pull/55)); its end weights are published as `aiden-jeon/tabsil@v1.2-stage1-250k`. The second schedule ran with this repository's training code from 2026-11-29 to 12-02, its first 80k steps on 8×H100 (8 accumulation steps) and the rest on 32×H100 (2 accumulation steps). On that run's validation tables (64 prior tables per task) the loss at its end is 0.2988 (classification cross-entropy) / 0.0398 (regression pinball), against 0.3003 / 0.0405 at its step 300, when the weights were still nearly those of the first schedule's end.

**Stage 2's prior** is TabICLv2's graph SCM (`tabicl` 2.2.0) with two groups of transforms adapted from the tabular prior of NVIDIA's Kumo-Tabular (`structured-data-models`, `sdm/prior/tabular/transform`; see `NOTICE`), applied to each table before the prior's own missing-value step:

- **High-cardinality categorical columns** (`high_cardinality_prob` 0.1): in 10% of the tables, 1 to 3 columns are recoded as categorical columns with 21 to (rows) categories (log-uniform), coded as inference codes them (categories of the training rows; unseen categories become missing). The TabICL SCM alone stops at 9 categories.
- **Value-dependent missing values** (`structured_missing_prob` 0.2, `near_empty_missing_prob` 0.05, `latent_missing_prob` 0.03, Kumo-Tabular's stage 2/3 values): missing values in column groups that depend on the table's values (MAR/MNAR), near-empty columns and missingness driven by a latent factor. With the prior's own MCAR step (30% of tables, as in v1) about half of the tables have missing values.

Everything else in stage 2 is v1.2's stage-2 recipe with four times the steps: the same table sizes, and activation checkpointing for tables longer than 2,048 rows (memory and speed only). The run went in one piece (2026-12-02 12:24 to 12-03 21:52 UTC). Its final validation loss on 64 prior tables per task at stage-2 sizes is 0.2822 / 0.0659, against 0.2841 / 0.0666 at the end of v1.2's stage 2 on the same tables (both runs draw them from the same seed).

**No stage 3, after trying it.** The TabICLv2 curriculum ends with a stage 3 on longer tables. On v1's weights a 2,000-step stage 3 left TabArena-Lite unchanged, and v1.2 dropped it. For 1.5 it was tried again from these weights: 2,000 steps on tables of 400 to 60,000 rows (peak lr 2e-5 after 20 warmup steps, the stage-2 prior, batches of 256 on 32×H100, seed 0; 328 H100-hours of training). Evaluated like the published weights, the result is level with them:

| Weights | TabArena every split, harness Elo | Error ratio to the stage-2 end (95% CI) | Datasets better / worse | Ratio on the 15 datasets above 10,000 training rows | TabArena-Lite, live refit |
| --- | --- | --- | --- | --- | --- |
| **Stage-2 end (published)** | **1874.2** | | | | 1927.0 |
| Stage 3, step 1,000 | 1872.3 | 0.9991 (0.9975 to 1.0002) | 25 / 26 | 0.9985 (0.9958 to 1.0004) | |
| Stage 3, step 2,000 (its end) | 1873.2 | 0.9995 (0.998 to 1.000) | 25 / 26 | 0.9987 (0.9966 to 1.0003) | 1924.0 |

On the stage's own validation tables the loss went from 0.2245 to 0.2241. Stage 3 changes the error by less than 0.1% overall and by 0.13% on the long tables it is meant for, and neither can be told from zero, so its weights are not published. On ScoringBench the two sets of weights are level too (CRPS ratio 1.0008 over the 64 datasets that could be downloaded on 2026-12-04). The published weights stop after stage 2 and never saw a table longer than 10,240 rows in training (see Limitations).

**Why these changes** (every number is a paired comparison of two evaluations with the same inference; the records are in the repository's pull request [#55](https://github.com/Aiden-Jeon/tabsil/pull/55)):

- *The longer stage 1.* Read alone on TabArena 3-split with the context capped at 1,024 rows, the 500k-step stage 1 is 1.4% better than the 250k-step one (geometric-mean error ratio 0.986, 95% CI 0.975 to 0.994, 37 of 51 datasets), about what the step from 150k to 250k had given (0.987). The gain came at the end of the second schedule: at its step 175k the weights were level with the 250k end (0.996, CI 0.989 to 1.002).
- *The longer stage 2.* The run was evaluated on every TabArena split while it trained. Against v1.2 the error ratio was 0.989 at step 10k, 0.983 at 20k, 0.983 at 30k and 0.983 at the end; the last 10k steps changed nothing measurable (ratio 1.000 against step 30k, 95% CI 0.999 to 1.001).
- *One run.* These weights are one run with seed 0; the recipe was not repeated with a second seed. For v1.2's recipe a second seed landed within 6 Elo on the live TabArena-Lite board.

**The weights** in this repo are the raw weights at the end of stage 2 (the training run's `final.pt`), seed 0. The run also kept a latest-weight average (the last 10 weights taken every 100 steps, `final_avg.pt`); its validation loss is the same and it is not what is published. Compute for the two stages: about 3,860 H100-hours. This does not count the evaluations, the stage-3 trial (334 H100-hours with its evaluations) or the experiments that led here.

## Results

### TabArena (every split)

[TabArena](https://huggingface.co/spaces/TabArena/leaderboard) is 51 datasets (38 classification, 13 regression) evaluated on every split, 816 in all (3-fold cross-validation, repeated 10 times on the 17 smaller datasets and 3 times on the other 34); the leaderboard's default view ranks methods by Elo over these splits, RandomForest (default) at 1000.

**Official result.** TabArena's maintainers ran this model (tabsil 0.2.2, the weights at the tag `v1.5`) with the leaderboard's protocol on all 816 splits (8-fold bagging with the refit, no failed or imputed split) and merged it as a verified entry, `TabSil 1.5` ([autogluon/tabarena#770](https://github.com/autogluon/tabarena/pull/770), 2026-12-07). The v1 entry `TabSil` (tabsil 0.1.0, [autogluon/tabarena#753](https://github.com/autogluon/tabarena/pull/753)) stays on the leaderboard next to it. Places among the models of that run, as read on 2026-12-07 from the maintainers' [result files](https://github.com/LennartPurucker/tabarena/tree/dc1931876dbcd46069153282de99ac1d50d508f2/runs/tabsil15_06122026):

| Slice | TabSil 1.5, Elo | Place | TabSil (v1), Elo | Place |
| --- | --- | --- | --- | --- |
| **All 816 splits** | **1893** (+118/−70) | **6th of 115** | 1724 (+74/−53) | 17th of 115 |
| Binary | 1846 (+131/−93) | 7th of 113 | 1703 | 18th of 113 |
| Multiclass | 1999 (+284/−106) | 4th of 113 | 1745 | 17th of 113 |
| Regression | 2231 (+166/−114) | 5th of 111 | 1993 | 15th of 111 |

The five models above it on all splits are Causilo 1.5 (2029), LimiX-2-1016 (2006), Kumo-Tabular (1975), Kumo-Tabular-Medium (1910) and Seldon (1908); TabPFN-3.5 (1868) is next below. 1.5 has a lower error than the v1 entry on 48 of the 51 datasets. Median times are 2.78 s per 1K training rows to fit and 0.214 s per 1K rows to predict. The public leaderboard adds the entry with its next update; on 2026-12-07 it still showed its state of 2026-12-03, with only the v1 entry.

#### Repository harness

The repository's harness (`training/scripts/eval.py --suite tabarena`) runs the same 816 splits, one fit per split without bagging, and computes Elo with TabArena's own method against the 98 public methods shipped with the pinned `tabarena` package (without the seven newest entrants) plus the checkpoint. It is on the leaderboard's scale but not the official protocol; it compares weights with each other under the same inference.

| Weights | Harness Elo, 816 splits | Classification | Regression | Binary | Multiclass | Official run, 816 splits |
| --- | --- | --- | --- | --- | --- | --- |
| **1.5 (this model)** | **1874** (+123/−74), 4th of 99 | 1854 | 2190 | 1834 | 1991 | 1893, 6th of 115 |
| v1.2 (`aiden-jeon/tabsil@v1.2`) | 1827 (+90/−66), 5th of 99 | 1812 | 2106 | 1797 | 1914 | not submitted |
| v1 (`aiden-jeon/tabsil@v1.1`, same inference) | 1759 (+80/−59), 10th of 99 | 1748 | 2010 | 1726 | 1882 | the entry `TabSil` (v1 with tabsil 0.1.0's inference): 1724, 17th of 115 |

In the harness's own pool the neighbours of 1.5 are Kumo-Tabular-Medium (1895) above and TabPFN-3.5 (1856) below. Over the 816 splits 1.5 has a lower error than v1.2 on 45 of the 51 datasets (geometric-mean error ratio 0.983, 95% CI 0.968 to 0.993; classification 0.980, regression 0.992). No split is imputed. OpenML's split download has been failing since 2026-11-30, so these runs read the official splits from the TabArena maintainers' backup of the OpenML cache. The official run gives 1.5 19 Elo more than the harness.

### TabArena-Lite

TabArena-Lite is the first split of each of the 51 datasets, the leaderboard's quicker table; Elo is Bradley-Terry on per-dataset wins against the pool of methods, with RandomForest (default) at 1000. The numbers below are Lite numbers; they are above the every-split ones.

**Repository harness** (`training/scripts/eval.py --suite tabarena-lite`): each split is fit once without bagging, and Elo is computed against the 98 public methods of the pinned `tabarena` package plus the checkpoint (99 methods). It is a quick check for comparing checkpoints, not the official protocol.

| Weights | Elo (+CI) | Classification | Regression | Binary | Multiclass |
| --- | --- | --- | --- | --- | --- |
| **1.5 (this model)** | **1905** (+134/−86), 3rd of 99 | 1880 | 2294 | 1881 | 1921 |
| v1.2 (`aiden-jeon/tabsil@v1.2`) | 1861 (+100/−79), 4th of 99 | 1832 | 2263 | 1828 | 1892 |
| v1 (`aiden-jeon/tabsil@v1.1`, same inference) | 1768 (+94/−86), 9th of 99 | 1741 | 2130 | 1735 | 1803 |

Per split, 1.5 has a lower error than v1.2 on 33 of the 51 datasets and a higher one on 18 (geometric-mean ratio 0.986, 95% CI 0.965 to 0.999; classification 0.982, regression 0.998). Median times are 0.229 s per 1K training rows to fit and 0.169 s per 1K test rows to predict, on one H100. The same evaluation reading the weights from this repo at the tag `v1.5` gives the same Elo (1905; classification 1880, regression 2294).

**The live board, refit.** A script of the repository ([#54](https://github.com/Aiden-Jeon/tabsil/pull/54), `gap_report.py`) reads the per-dataset errors of every entrant of the public leaderboard and refits its Elo with TabArena's method (it reproduces the 114 published values within 1.1 Elo), then inserts a TabSil run as a new entrant. At the board of 2026-12-04 (Space revision `1babafb1`), 1.5 inserted alone is **1927.0, which would place 5th of 115**, between Seldon (1950) and Kumo-Tabular-Medium (1922); v1.2 inserted alone is 1880.7 (6th), and the official `TabSil` entry (v1) is 1745. The 5 Elo to Kumo-Tabular-Medium are within the difference of two seeds of one recipe (6 and 17 Elo in the two cases measured). This is a refit of published numbers, not the official run: the leaderboard's own protocol bags every method 8-fold, which the harness does not do.

**Official protocol.** On split 0 of the maintainers' run ([autogluon/tabarena#770](https://github.com/autogluon/tabarena/pull/770)), this model is 6th of 115 models with 1921 Elo (+115/−73), and 1914 when the systems and API methods are ranked too. The Lite run submitted with that pull request (TabArena's official pipeline, 8-fold bagging) gave the same Elo, 1921 and 1914; its raw results are in [aiden-jeon/tabsil-tabarena-lite](https://huggingface.co/datasets/aiden-jeon/tabsil-tabarena-lite/tree/4260244558bf9b5d290a0145adfc505d988d3591/tabsil-1-5). The v1 entry `TabSil` (tabsil 0.1.0's inference, [autogluon/tabarena#753](https://github.com/autogluon/tabarena/pull/753)) was 1755 Elo (+88/−73), 18th of 121 methods on the Lite pool of 2026-11-25.

**Where 1.5 is behind.** On split 0 the geometric-mean error ratio against Kumo-Tabular-Medium is 1.001 (1.5 is better on 25 of 51 datasets; regression alone 1.016, better on 3 of 13) and 1.019 against the geometric mean of the top five (1.032 on the 18 datasets with fewer than 2,000 training rows, 1.008 from 2,000 to 10,000 and 1.015 above). The largest gaps to the top five: hazelnut-spread-contaminant-detection (1.21× their error), airfoil_self_noise (1.16), customer_satisfaction_in_airline (1.15), polish_companies_bankruptcy (1.08) and website_phishing (1.05).

### TabPFN v2 benchmark

Not yet measured with these weights. The benchmark is the 29 AMLB classification and 28 regression datasets from the TabPFN v2 paper on their OpenML folds, and OpenML's split download has been failing since 2026-11-30. The v1 weights (`aiden-jeon/tabsil@v1.1`) have a mean ROC AUC of 0.9387 and a geometric-mean RMSE ratio to the paper of 0.992; v1.2 was not measured for the same reason.

### BeyondArena

[BeyondArena](https://huggingface.co/datasets/TabArena/BeyondArena) extends TabArena to 142 datasets with temporal and grouped splits, text and high-cardinality columns and tables of up to a million rows. On its official 2,000-split roster (`core2k`), with the repository's harness (one fit per split, no bagging, Elo against the 40 methods of the pinned `tabarena` package with XGBoost (default) at 1000; not the leaderboard's protocol) and the context capped at 200,000 training rows:

| Subset | Harness Elo | Place | TabPFN-3.5 | Best in the pool |
| --- | --- | --- | --- | --- |
| **All 2,000 splits** | **1297** (+48/−40) | **7th of 41** | 1372 | Kumo-Tabular 1426 |
| Random splits | 1453 | 4th | 1499 | Kumo-Tabular 1571 |
| Temporal splits | 920 | 26th | 1173 | 1173 (three methods) |
| Grouped splits | 1120 | 19th | 1158 | RealMLP (tuned + ensembled) 1247 |
| Large tables | 820 | 23rd of 35 | 1166 | RealMLP (tuned + ensembled) 1273 |
| Text columns | 1102 | 20th | 1454 | Kumo-Tabular, TabPFN-3.5 1454 |
| High-cardinality columns | 1052 | 16th | 1280 | Kumo-Tabular 1296 |

On random splits and on tiny to medium tables the model is 4th to 6th; on temporal splits, large tables, text and high-cardinality columns it is far behind. 1,999 of the 2,000 splits ran; one (`amex_non_iid_1m`, 1,000,350 training rows) is above the row limit and filled with the RandomForest result, as the board does. Causilo 1.5 and TabPFN-4 are not in the package's pool. A BeyondArena run was requested with the TabArena submission ([autogluon/tabarena#770](https://github.com/autogluon/tabarena/pull/770)); on 2026-12-07 there was no board result for this model.

The table is the tabsil 0.2.2 run. tabsil 0.2.3 gives each member its own context on large tables (see Model) instead of the shared 200,000-row subset. With the 18 datasets this changes run again on 2026-12-07 and the rest taken from the table's run, the harness Elo is 1312 (+42/−40) on all splits (7th of 41), 913 on large tables (23rd of 35), 978 on temporal splits (21st) and 1108 on high-cardinality columns (11th). On the 22 datasets with at least 100,000 training rows the error falls to 0.966 of the table's run (95% interval 0.938 to 0.985) in 0.44 of the time.

### Other benchmarks

With the default inference and each benchmark's own protocol. The last column says where each result comes from. The RamanBench, STRABLE and MulTaBench rows were measured on 2026-12-04 and ranked with each benchmark's own code, this model added alone to the published results. RamanBench ([#246](https://github.com/ml-lab-htw/RamanBench/pull/246), merged 2026-12-05) and STRABLE ([#153](https://github.com/gblayer/strable-leaderboard/pull/153), merged 2026-12-07) run submitted models themselves, and on 2026-12-07 their boards had no result for this model yet; the MulTaBench submission ([#333](https://github.com/alanarazi7/MulTaBench/pull/333)) is open. ScoringBench's leaderboard is a ledger of submitted results: this model's, on all 98 datasets (490 folds), were merged into it ([ScoringBench#21](https://github.com/jonaslandsgesell/ScoringBench/pull/21), [ScoringBenchOutput#7](https://github.com/jonaslandsgesell/ScoringBenchOutput/pull/7), 2026-12-05), and its row is the ledger's ranking (over 97 of the datasets), read on 2026-12-07 with 70 models. The protocols, the full tables and the caveats are in the repository's [docs/benchmark-results.md](https://github.com/Aiden-Jeon/tabsil/blob/main/docs/benchmark-results.md).

| Benchmark | This model | Place | TabPFN-3.5 | Best entry | Source |
| --- | --- | --- | --- | --- | --- |
| RamanBench v1 (135 tasks on Raman spectra) | Elo 1436 (+30/−28) | 10th of 72 | 1404 | Kumo-Tabular 1519 | own run; board's run pending |
| STRABLE, TF-IDF board (108 tables with strings) | median score 0.804 | 2nd to 4th of 18 | 0.790 | Kumo-Tabular 0.807 | own run; board's run pending |
| MulTaBench text, Frozen-S (40 tables) | Elo 1602 (1521 to 1684) | 10th of 25 | 1630 | Causilo 1.5 1822 | own run; submission open |
| MulTaBench image, Frozen-S (40 tables) | Elo 1743 (1677 to 1817) | 6th of 25 | 1739 | Causilo 1.5 1873 | own run; submission open |
| ScoringBench (98 datasets, CRPS; probabilistic regression) | mean rank 16.2 | 12th of 70 | 13.0 | TabPFN-4 Thinking (API) 3.3 | leaderboard ledger, 2026-12-07 |

On ScoringBench's other metrics in the same ledger this model is 9th on RMSE, 11th on MAE, 13th on the 90% interval score and 52nd on CDE loss (56 datasets). TabBench-Bio is not measured (its data sources failed in the evaluation job).

### Other tasks

Forecasting (fev), outlier detection (ADBench), CATE estimation (IHDP, ACIC 2016) and imputation, zero-shot with these weights, are in the repository's [docs/task-results.md](https://github.com/Aiden-Jeon/tabsil/blob/main/docs/task-results.md).

## Limitations

- **Synthetic prior only.** The model never saw real data during training.
- **Long and wide tables.** Training stopped at 10,240 rows and 100 features. Longer tables are handled by the in-context stage at inference, but they were not trained on, and it shows: on BeyondArena's large tables the model is 23rd of 35 (Elo 820 against 1166 for TabPFN-3.5), and one split of a million-row table takes more than an hour to predict. That is tabsil 0.2.2; the per-member contexts of tabsil 0.2.3 raise the Elo to 913 and bring the slowest million-row split to 38 minutes, and the place stays 23rd. Wider tables rely on the 768-column cap per member.
- **Temporal splits, text and high-cardinality columns.** On BeyondArena the model is 26th of 41 on temporal splits, 20th on tables with text columns and 16th on high-cardinality columns (see BeyondArena).
- **One run.** The recipe was run once; how much of the gain over v1.2 a second seed would reproduce is not measured.
- **Curriculum.** Stage 1 is two 250k-step schedules where the TabICLv2 scripts have one, stage 2 has 40k steps instead of 20k, and there is no stage 3.
- **Weakest TabArena-Lite datasets.** hazelnut-spread-contaminant-detection, airfoil_self_noise, customer_satisfaction_in_airline, polish_companies_bankruptcy and website_phishing (see TabArena-Lite).

## Usage

```bash
uv add tabsil   # or: pip install tabsil; 0.2.2 and later download these weights
```

```python
from tabsil import TabSilClassifier, TabSilRegressor

# both download aiden-jeon/tabsil-1-5 at the tag v1.5 (one multitask model)
# x_train can be a pandas DataFrame with categorical columns
clf = TabSilClassifier(device="cuda").fit(x_train, y_train)
proba = clf.predict_proba(x_test)  # (n_test, n_classes), columns in clf.classes_ order

reg = TabSilRegressor(device="cuda").fit(x_train, y_train)
pred = reg.predict(x_test)  # mean of the predictive distribution
```

Each class above loads its own copy of the 222M weights. To use both tasks with one copy, load the model once and pass it in (the inference settings come with it):

```python
from tabsil import TabSilClassifier, TabSilRegressor, from_pretrained

model, borders = from_pretrained("aiden-jeon/tabsil-1-5@v1.5")
clf = TabSilClassifier(model, device="cuda")
reg = TabSilRegressor(model, borders, device="cuda")
```

tabsil 0.2.1 and earlier download the earlier weights without a model. From 0.1.1 to 0.2.1, pass the repo id to use these: `TabSilClassifier("aiden-jeon/tabsil-1-5@v1.5")`. tabsil 0.1.0 cannot load them: it does not know the member kinds in their `config.json`.

From tabsil 0.2.3, a table with more than 50,000 (regression) or 200,000 (classification) training rows gives each member its own subset of that many rows (from tabsil 0.2.4: 50,000 for both tasks); `max_context_rows=None` gives every member every row. `text_features="tfidf"` turns free-text columns into TF-IDF features (off by default). `TabSilForecaster()` of tabsil 0.2.3 downloads the v1.2 weights of the earlier repo, which forecast better on fev-bench; `TabSilForecaster("aiden-jeon/tabsil-1-5@v1.5")` uses these.

`fit` does not train weights. It fits each ensemble member's preprocessing on the training rows and runs them through the model once; prediction reads that context and runs only the test rows. To reproduce the TabArena-Lite harness numbers (from a clone, `uv sync --all-packages`; the arena suites need the `arena` extra and download the OpenML tasks):

```bash
uv run --package tabsil-train python training/scripts/eval.py --suite tabarena-lite \
  --classifier-path hf://aiden-jeon/tabsil-1-5@v1.5 \
  --regressor-path hf://aiden-jeon/tabsil-1-5@v1.5
```

`--suite tabarena` runs every split, `--suite all` the TabPFN v2 benchmark and `--suite beyondarena` BeyondArena; see `training/README.md` in the repository.

## Versions

`main` holds the newest weights of this repo and this card describes them. Releases of the `tabsil` package pin a tag, so a release keeps its weights when `main` changes:

| Revision | Weights | Recipe | Inference settings | Downloaded by |
| --- | --- | --- | --- | --- |
| `main`, tag `v1.5` | `sha256:6331968e6d5f` | 500k stage 1 + 40k stage 2 on `graph_scm_hicard_missing` (this card) | tabsil 0.1.1's | tabsil 0.2.2 and later |

tabsil 0.2.3 downloads the same weights and settings and adds the default for large tables (see Model); its `TabSilForecaster()` downloads the v1.2 weights from the earlier repo.

The earlier weights are in [aiden-jeon/tabsil](https://huggingface.co/aiden-jeon/tabsil), with their card and intermediate checkpoints: its tag `v1.2` (250k stage 1 + 10k stage 2 on `graph_scm_hicard_missing`; tabsil 0.2.1), and `v1.1` and `v1` (the v1 weights: 150k / 10k / 2k steps on `graph_scm`; tabsil 0.1.0 to 0.2.0).

The end of stage 1 is a branch of this repo, with the weights, config and a short README that points back here:

| Branch | Weights | What it is | TabArena 3-split (harness, context capped at 1,024 rows) |
| --- | --- | --- | --- |
| `stage1-500k` | `sha256:ecbee36419c5` | the end of stage 1 (500k steps, 1,024-row tables), the start of stage 2 | 1245 Elo against 1239 for the 250k-step stage 1 (`aiden-jeon/tabsil@v1.2-stage1-250k`) read the same way (ratio 0.986) |

The 1245 in the table is read with the context capped at 1,024 rows, the table size stage 1 trains on. With the full context on every TabArena split, the stage-1 weights read 1417 in the harness, against 1874 for the 1.5 weights on `main`. The two suites rate against the same methods and differ by 17 Elo for the 1.5 weights, so most of the step from 1245 to 1417 comes from the cap: the stage-1 weights do use contexts longer than they were trained on. Per dataset, their error against the 1.5 weights' (mean over the dataset's splits):

| Training rows | Datasets | Error ratio, geometric mean | Median | Classification | Regression |
| --- | --- | --- | --- | --- | --- |
| Fewer than 2,000 | 18 | 1.00 | 1.00 | 1.00 | 1.00 |
| 2,000 to 10,000 | 18 | 1.20 | 1.04 | 1.13 | 1.65 |
| More than 10,000 | 15 | 1.36 | 1.16 | 1.16 | 1.86 |

Up to about 2,500 training rows the stage-1 weights are level with the 1.5 weights (within 2% on each of the 21 datasets). All 30 datasets above that are behind. In the middle group most of them are behind by a few percent, and four carry the mean (polish_companies_bankruptcy 2.39, miami_housing 2.21, in_vehicle_coupon_recommendation 1.62, QSAR-TID-11 1.56); on the largest tables the gap is wider, most of all in regression. Stage 2 is what carries the model beyond a few thousand rows.

A revision of a repo is written after `@`:

```python
clf = TabSilClassifier("aiden-jeon/tabsil-1-5@stage1-500k")  # the stage-1 weights, a branch of this repo
clf = TabSilClassifier("aiden-jeon/tabsil@v1.2")  # the v1.2 weights, a tag of the earlier repo
```

In the benchmark script the revision is written the same way, after the `hf://` prefix: `--classifier-path hf://aiden-jeon/tabsil-1-5@stage1-500k`.

## Files

- `model.safetensors`: weights, plus the regression bucket borders (`borders`)
- `config.json`: model size (`ColumnRowTransformerConfig` fields), task (`multitask`) and inference settings

## Acknowledgements

- **TabPFN** (Prior Labs): the prior-fitted network approach, and the TabPFN-3 / 3.5 technical reports for the column → row → in-context backbone, the cell encoder and the retrieval decoder. No TabPFN weights are used.
- **TabICL / TabICLv2** (Inria SODA): the graph SCM prior (used through the `tabicl` package), the three-stage curriculum, and the QASSMax query gate of the row-stage temperature.
- **Kumo-Tabular** (NVIDIA; Qu et al. 2026, [arXiv 2611.23001](https://arxiv.org/abs/2611.23001)): interleaved column/row stages, log-scale attention temperatures, the quantile regression head, and the high-cardinality and structured-missing prior transforms of stage 2 (adapted from `structured-data-models`).
- **Muon** optimizer.

## License

Apache-2.0. The training data were generated with the TabICL prior (BSD-3-Clause). A few inference routines and the stage-2 prior transforms are adapted from Apache-2.0 TabPFN and NVIDIA code, and the query gate from BSD-3-Clause TabICLv2 code; see `NOTICE` in the repository. No TabPFN weights are included.

## Citation

```bibtex
@misc{tabsil2026,
  title        = {{TabSil}: a tabular foundation model},
  author       = {Jeon, Jongseob},
  year         = {2026},
  howpublished = {\url{https://github.com/Aiden-Jeon/tabsil}}
}

@article{priorlabs2026tabpfn35,
  title   = {{TabPFN-3.5}: Technical Report},
  author  = {{Prior Labs}},
  journal = {arXiv preprint arXiv:2609.17895},
  year    = {2026}
}

@article{qu2026kumotabular,
  title   = {{NVIDIA Kumo Tabular}: Pushing the Accuracy-Efficiency Frontier for Tabular Prediction},
  author  = {Qu, Jingang and Hudovernik, Valter and Jurkovi{\v{c}}, Martin and Lorenz, Cedric and Holzm{\"u}ller, David and Lopez, Federico and Gordeev, Dmitry and Nitta, Akihiro and Bendias, Ramona and Wong, Ardrian and Jain, Vedaant and Kothapalli, Vignesh and Titericz Junior, Gilberto and Leskovec, Jure and Fey, Matthias},
  journal = {arXiv preprint arXiv:2611.23001},
  year    = {2026}
}

@inproceedings{qu2025tabicl,
  title     = {{TabICL}: A Tabular Foundation Model for In-Context Learning on Large Data},
  author    = {Qu, Jingang and Holzm{\"u}ller, David and Varoquaux, Ga{\"e}l and Le Morvan, Marine},
  booktitle = {International Conference on Machine Learning},
  year      = {2025}
}
```
