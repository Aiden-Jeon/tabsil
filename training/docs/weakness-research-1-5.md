# TabSil 1.5's weaknesses: what the four research units found, and two measurements of the result

The 1.5 weights (tabsil 0.2.2, Hub `aiden-jeon/tabsil-1-5` tag `v1.5`, `runs:/f3156150cb9f4dc9915e294003bbb227/model/final.pt`) were released on 2026-12-04. On 2026-12-05 the user started research on their weaknesses, in four units: A large tables, B forecasting, C text columns, D small fixes. This note puts their results in one place, with two measurements made on the merged code (section 2, written before the runs; results in section 3), corrections to what the published texts say about 1.5 (section 4), and the decisions left to the user (section 5). Every number names its run; GPU time is counted from the job records. The published result tables, the model card and the package defaults are not changed here.

## Outlook

(Filled in when the runs of section 2 are in.)

## 1. The weaknesses, one line each

The paired unit is the dataset: the ratio of TabSil's split-mean errors in two runs on the same splits, and G, their geometric mean over datasets (below 1 better), with a bootstrap 95% interval over datasets. "12-04" is the BeyondArena core2k run of the 1.5 weights in this repository's harness (one random 200,000-row context shared by the 8 members, text columns as categorical codes; job 26616261538602, MLflow `7cbe6fbc7aa84d82b9d7be36624673d6`).

| Weakness | Cause found | What was measured | What went into the code | Before → after | Report |
|---|---|---|---|---|---|
| **Large tables** (100,000+ training rows): 23rd of 35 on BeyondArena's large subset, over an hour per million-row split | Regression gets worse with long contexts (50,000 rows beat 200,000 on all 9 regression tables, G 0.939); one subsample shared by the 8 members wastes rows (one context per member is better on 22 of 22 at equal cost, G 0.979); classification still gains from rows. The time is host copies of a cell state kept on the CPU (73% of the training-row stages of the widest table) and, on 2026-12-04, GPUs idle behind the eval queue's host-memory estimate (62% of the job's GPU time) | 22 datasets, 39 splits, paired against 12-04; context lengths 10K to 200K, shared and per member, two seeds, calendar features | `max_context_rows` and `context_sampling="per_member"` (off by default); a cell state that cannot be allocated on the device falls back to the CPU; the eval queue's host-memory estimate counts the capped rows (fixed) | per member, regression 50,000 / classification 200,000: G **0.966** (0.939-0.986) against 12-04; regression 0.927 (9 of 9 better); TabSil / TabPFN-3.5 **1.077 → 1.040**; with 50,000 rows for both tasks 6.7 times less fit and predict time (29,836 → 4,471 s) | [large-table-research.md](large-table-research.md), #69 |
| **Forecasting** (`TabSilForecaster`): SQL Elo 1507 with 1.5, below v1.2's 1583 | 1.5's 80% intervals are 5-33% wider on the tasks it loses, and the width costs in ordinary windows; not trend capture (neither weights continue a trend) | fev-bench, 10 tasks, 129 windows; inference arms of 1.5; a sorted-split fine-tuning pilot from 1.5, two seeds | the forecaster downloads the v1.2 weights by default (#70, approved by the user 2026-12-06; **the only default this note's branch changes**); the pilot's prior options on dev-v2 (#68, off by default) | v1.2 weights: **1507 → 1583** (SQL ratio 0.971, window interval 0.959-0.985, 8 of 10 tasks better). Pilot weights (forecaster-only, not shipped): 1584 / 1605; their quantile average with v1.2: 1606 / 1616 (4th of 10) | [forecast-research.md](forecast-research.md), #70, #68 |
| **Text columns**: 20th of 41 on BeyondArena's text subset (Elo 1102) | The harness gave TabSil the raw strings, which became ordinal codes, while the official pipeline gives every compared method a 32-dimension Qwen3-Embedding-8B vector per text column. With that embedding TabSil / TabPFN-3.5 on the 11 smaller text tables goes 1.093 → 0.984 | 16 text datasets: codes, the TabArena embedding, TF-IDF, dropping the text | `text_features="tfidf"` (character 3-4 gram TF-IDF, 30 SVD components per text column, fitted on the training rows; off by default); the harness no longer lists `"string"` columns as categorical (no change by default) | `tfidf`: G **0.895** (0.810-0.966) on 16 text tables, 13 better; TabSil / TabPFN-3.5 **1.121 → 1.003**; harness Elo text subset 1102 → 1248, all splits 1297 → 1314 | [text-columns-research.md](text-columns-research.md), #71 |
| **A fit on CUDA did not predict on the CPU** (`est.device = torch.device("cpu")` after fit: dtype error) | The train contexts did not follow the estimator's device; on CUDA they hold bfloat16 keys and values | CUDA → CPU → CUDA round trip on a tiny model and the 1.5 weights (1×H100) | the contexts follow `device` at prediction, in that device's attention dtype | moved predictions within bfloat16 rounding of a CPU fit; moved back, bit-identical with the same device memory | #66 |
| **Outlier detection** (`TabSilUnsupervised`): ADBench AUROC 0.665, 9th of 12 | The fit rows hold the anomalies; under the whole context a group of similar anomalies looks normal | ADBench's 12 tables × 3 seeds, and 6 held-out ADBench tables | `outlier_score(X, context_rows=64)`: the mean over 32 random 64-row contexts (off by default) | suite 0.665 → **0.758** (Elo 890 → 1055), but the setting was chosen on those tables; held-out 0.759 → **0.757** (5 of 6 better, `letter` −0.19) | #67 |

## 2. Measurements of this wrap-up (written before the runs, 2026-12-06)

The integration branch holds every option of the four units, all off by default (the only default that changes is the forecaster's weights, #70). Two measurements use the merged code; all are inference and scoring, within the unit's cap of 15 H100-h.

### 2.1 (a) Both options together on BeyondArena

The setting: each member reads its own context, at most 50,000 training rows for regression and 200,000 for classification (unit A's proposal, `--max-context-rows regression=50000,classification=200000 --context-sampling per_member`), and text columns as TF-IDF features (unit C's option, `--text-features tfidf`), with the 1.5 weights and seed 0. With both on, the text features are fitted on every training row, like the categorical encoder and the regression target normalization; each member's preprocessing takes its context (`tests/test_text_features.py::test_text_features_with_per_member_contexts_are_fitted_on_every_training_row`).

Which datasets change, against the 2026-12-04 run (shared random 200,000-row context, codes for text; MLflow `7cbe6fbc…`): the text tables (16), regression with more than 50,000 training rows (10: the 9 large ones and `5g_energy_consumption`) and classification with more than 200,000 (8 that run; `amex_non_iid_1m` is above the supported size). Every other dataset keeps its 12-04 results. Of the changed ones, those where one option alone changes the fit reuse that option's run, after checking that its settings equal the combined setting on them:

| Datasets | Source | Why it equals the combined setting there |
|---|---|---|
| 11 text tables under 100,000 rows | unit C's `tfidf` run (MLflow `1b1d5e19…`) | none is above a cap (the largest regression one, `california_house_prices_2020`, has 31,146 training rows, the largest classification one, `pva_revenue_prediction_kddcup98`, 96,064); its `--subsample-train-rows 200000` leaves tables below 200,000 rows whole (`SubsampledEstimator.fit`) |
| `kickstarter` (binary, 166,292 rows, text) | unit C's large-table `tfidf` run (`a3047196…`) | below the classification cap and the 200,000-row subsample |
| 7 large regression tables without text, `5g_energy_consumption` | unit A's per-member 50,000 runs (`243beda1…` with `maps_router_eta_1m` from `c7bdfe9a…`; `391737ee…`) | no text column, so `--text-features` changes nothing (bit for bit, unit C's test) |
| 6 classification tables above 200,000 rows without text | unit A's per-member 200,000 runs (`90868364…`, `a837805f…`) | the same |
| `sf_permit_time`, `mercari_price_suggestion_1m`, `lending_club_1m`, `consumer_complaints_1m` (text, above a cap) | **new run** (`eval_wrapup.yaml`, 8 splits) | both options change the fit |

The reused runs differ from the combined setting only in speed settings: unit A's ran with the cell state up to 48 GB on the GPU and unit C's with the default 16 GiB (the values agree to float rounding, `large-table-research.md` section 4.4), and C's runs name the weights by the Hub tag `v1.5`, A's by the training run (the same tensors: C's control equals the 12-04 run bit for bit).

- **Expected effect** on the 4 new tables, if the two options compose: the product of their single effects against 12-04 (per-member from unit A's runs, TF-IDF from unit C's): `sf_permit_time` 0.990 × 0.991 = 0.981, `mercari_price_suggestion_1m` 0.939 × 0.909 = 0.854, `lending_club_1m` 0.994 × 1.005 = 1.000, `consumer_complaints_1m` 0.973 × 0.971 = 0.944; G 0.943 over the 4. On all 16 text tables about 0.88 (C's `tfidf` 0.895), on the 22 large tables about 0.955 (A's proposal 0.966).
- **Resolution:** the member seeds are the same in every run (seed 0), so a run against another at the same seed has no seed noise; unit A's seed-to-seed spread at 50,000 rows was G 1.008 over 22 datasets, 1.0% per dataset on average and at most 4.9%. With 4 datasets, a per-dataset difference from the product above about 2% is read as an interaction; less is "they compose".
- **Decision:** if the 4 are within about 2% of the products, the two options are independent and section 4 lists them as two decisions with these combined numbers. If a dataset is worse than either option alone by more than 2%, the summary says the two do not compose there and the decision list says which option to keep on such tables; no further run either way.

Also read, from the composed results of all 2,000 core2k splits (`wrapup_report.py`, `wrapup_elo.py`): BeyondArena Elo overall and by subset against 12-04 (1297 overall; large 820, text 1102, temporal 920, grouped 1120, high-cardinality 1052), per-dataset paired G against the 12-04 run, TabPFN-3.5 and Kumo-Tabular, and fit and predict seconds. The same composition gives each option alone (A's proposal alone, C's `tfidf` alone) on the same scale, as a check of the composition against the units' own numbers.

**Cost:** about 1.5 to 2.5 H100-h, from the same tables' times in unit C's large-table job (fit + predict 6,169 s at a shared 200,000-row context) with the TF-IDF fitted on all training rows (up to 5 times the rows on the 1M-row tables).

### 2.2 The guard: does the text rule find a text column on TabArena?

The per-member caps change no TabArena table (its largest regression table has 35,960 training rows, its largest classification table 100,000; `large-table-research.md` section 5.1). The text option changes a table only if the rule finds a text column in it (the 12-04 tables without one predict bit for bit). The TabArena task metadata has no text columns (`num_text_cols` empty), but the rule also takes `object` columns that look like text by AutoGluon's check.

- **Run:** `text_probe.py` on TabArena-Lite (the first split of each of the 51 datasets) through the harness's own data path with a probe in place of the model (no GPU work; about 0.2 H100-h of node time). OpenML's split download returns an HTML page today, so the job reads the TabArena maintainers' OpenML cache, as `training/scripts/eval_arena.yaml` does.
- **Expected:** no text column on any of the 51 (the metadata).
- **Decision:** none found: the combined setting changes no TabArena table, and TabArena is not run. One or more found: `--suite tabarena` with `--text-features tfidf` (about 1.9 H100-h) and its paired G against the 1.5 run of the full board.

### 2.3 (b) The stage-3 end weights on the large tables

Stage 3 trained the 1.5 weights 2,000 more steps on tables of 400 to 60,000 rows (`runs:/3d56fa9082524235850195e723b7570d/model/final.pt`); it was read on TabArena (G 0.9995) and never on tables above 100,000 rows. Here it is read on the 22 large datasets with 50,000 training rows per member for both tasks (`--max-context-rows 50000 --context-sampling per_member`, no text features, seed 0) and compared, paired, with the 1.5 weights at the same setting and seed: unit A's per-member 50,000 run (`243beda1…` with `maps_router_eta_1m` from `c7bdfe9a…`), regression and classification apart.

- **Expected effect:** unknown, near 1. Stage 3 moved TabArena by 0.05% and its 15 largest tables by 0.13%; its training tables reach 60,000 rows, just above the 50,000-row contexts here.
- **Resolution:** same seed and the same context rows (the draw depends on the seed only), so no seed noise, but a weight change moves every dataset a little: read G only beyond about ±1% (unit A's seed spread), per task (9 regression, 13 classification datasets).
- **Decision:** regression G at or below 0.98 with its interval below 1: training on longer tables helps here, and a long-regression-table stage (unit A's row 3) gets a timing job and an estimate in the decision list. Between 0.98 and 1.02, or the interval across 1: no evidence that longer training tables help, and the decision list says so (no estimate). Classification is read the same way and reported; it decides nothing alone.
- **Cost:** about 1.5 H100-h (unit A's per-member 50,000 job on the same 22 datasets: 1.48 H100-h), as two one-H100 jobs (regression, classification).
- **Changed before the classification run:** the first version of this entry read classification at unit A's proposal (200,000 rows per member) as well. From unit A's job times that costs about 3.7 H100-h in all instead of 1.5 (classification above 200,000 rows alone 8,155 s), and by the decision above the classification read decides nothing, so the supervising session chose 50,000 rows for both tasks (2026-12-06). The regression read is the same in both versions (50,000 rows per member); its job had started with the first version's flags, which for regression are the same.

## 3. Results of the wrap-up's measurements

(Filled in when the runs are in.)

## 4. What the published texts say about 1.5, read again

Written down here only; the model card (`training/hub/tabsil-1-5/README.md`), `README.md` and `docs/benchmark-results.md` are not changed (a release decision, section 5).

### 4.1 Temporal splits and high-cardinality columns are mostly the large-table weakness

The card lists "temporal splits, text and high-cardinality columns" as a limitation by their BeyondArena subset Elo (26th of 41 on temporal splits, 16th on high-cardinality columns), and `docs/benchmark-results.md` and `README.md` say TabSil is "behind on temporal splits ... and on text and high-cardinality features". The per-dataset errors of the 12-04 run against TabPFN-3.5 say that, without text columns, both are level below 100,000 training rows and behind above (`wrapup_report.py`, section "The control against the references"; G over datasets, better / worse, median ratio):

| Datasets without text columns | Under 100,000 rows | 100,000 rows or more |
|---|---|---|
| Temporal splits | 1.006 (0.983-1.035), 4 / 3 of 7, median 0.994 | 1.078 (0.990-1.217), 2 / 6 of 8, median 1.030 |
| A datetime column | 1.002 (0.977-1.033), 5 / 2 of 7, median 0.994 | (the temporal row: every large temporal table has one) |
| High-cardinality columns | 1.001 (0.986-1.015), 7 / 5 of 12, median 0.996 | 1.048 (0.983-1.143), 3 / 9 of 12, median 1.027 |
| Neither | 0.964 (0.914-1.001), 46 / 47 of 93, median 1.000 | 1.059 (0.977-1.123), 1 / 3 of 4, median 1.085 |

12 of the 22 large datasets have temporal splits (`large-table-research.md` section 1), and the temporal subset's Elo is a fit over all its datasets, so the large ones weigh on it. Against Kumo-Tabular the small temporal and high-cardinality tables are about 1% behind (1.006, 1.004), as the ordinary small tables are (median 1.008). Calendar features of datetime columns did not help (G 0.987 on 13 large tables, 0.999 on 10 small ones; `large-table-research.md` section 4.3). Section 3 gives the temporal and high-cardinality subset Elo with the large-table fix.

### 4.2 The BeyondArena text number measures the harness's input more than the model

The text subset's 1102 (20th of 41) in `docs/benchmark-results.md` and the card was measured with TabSil reading text columns as categorical codes and every compared method reading TabArena's Qwen3-Embedding-8B vectors (`text-columns-research.md` section 1). With the same embedding, TabSil / TabPFN-3.5 on the 11 smaller text tables is 0.984 instead of 1.093, and with the package's TF-IDF option the text subset is 1248 (7th) in the same harness. On the official board nothing changes: TabSil's AutoGluon wrapper (autogluon/tabarena#770) gets the pipeline's embeddings there and never sees a string.

### 4.3 Speed: fast per 1,000 rows, slow only above 100,000 rows

The card says one split of a million-row table takes more than an hour to predict, which is true of the 2026-12-04 setting. Over all of BeyondArena the same run is among the fastest methods per 1,000 rows (TabArena's median time per 1K rows in the run's `comparison.csv`): prediction 0.374 s, 11th fastest of 41 (TabPFN-3.5 1.308 s, Kumo-Tabular 0.774 s), fit 0.41 s, the fastest of 41 (fit stores the train context; TabPFN-3.5 5.72 s, Kumo-Tabular 7.99 s). The 39 splits of the 22 large datasets took 81% of the run's split time (8.3 of 10.2 GPU-h), and 62% of that job's GPU time was idle GPUs behind the eval queue's host-memory estimate, fixed in #69 (`large-table-research.md` section 2). With one 50,000-row context per member for both tasks, the 39 splits take 4,471 s of fit and predict instead of 29,836 s.
