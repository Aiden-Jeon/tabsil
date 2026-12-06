# TabSil 1.5's weaknesses: what the four research units found, and two measurements of the result

The 1.5 weights (tabsil 0.2.2, Hub `aiden-jeon/tabsil-1-5` tag `v1.5`, `runs:/f3156150cb9f4dc9915e294003bbb227/model/final.pt`) were released on 2026-12-04. On 2026-12-05 the user started research on their weaknesses, in four units: A large tables, B forecasting, C text columns, D small fixes. This note puts their results in one place, with two measurements made on the merged code (section 2, written before the runs; results in section 3), corrections to what the published texts say about 1.5 (section 4), and the decisions left to the user (section 5). Every number names its run; GPU time is counted from the job records. The published result tables, the model card and the package defaults are not changed here.

## Outlook

- **The two inference options compose** (section 3.1). Per-member contexts (regression 50,000 rows, classification 200,000) and TF-IDF text features together, on BeyondArena in this repository's harness against 2026-12-04: the 30 datasets they change G 0.919 (0.867-0.962), 25 better; the 22 large ones 0.947 (TabSil / TabPFN-3.5 1.077 → 1.020); the 16 text ones 0.890 (→ 0.997). On the 4 tables where both act, each dataset is within 1% of the product of the two single effects.
- **BeyondArena Elo 1297 → 1331, 7th → 4th of 41** (section 3.2); large tables 820 → 948, temporal splits 920 → 1059 (26th → 15th), text 1102 → 1280 (20th → 6th), high-cardinality 1052 → 1148 (16th → 7th). Each option alone gives about half of the overall gain (+15, +17). This is the harness, not the official board, where the text option has no effect.
- **TabArena is unchanged** by the combined setting: both caps are above its largest tables and the text rule finds no text column on its 51 tables (section 3.4), so the full board was not run.
- **The stage-3 weights are level with 1.5 on the large tables** (G 0.999; regression 1.002, classification 0.997; section 3.3), so a long-table training stage has no measured support.
- **The merged branch with every option off reproduces 2026-12-04 bit for bit** (109 of 109 splits, section 6); the one default it changes is the forecaster's weights (#70, +76 fev Elo).
- **Spent:** 3.26 H100-h in this wrap-up by the job records (cap 15); the four units and this note 37.94 (section 7). Nothing is left running.
- **Left to the user:** the defaults, the release and the published texts (section 5).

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
- **Decision:** if the 4 are within about 2% of the products, the two options are independent and section 5 lists them as two decisions with these combined numbers. If a dataset is worse than either option alone by more than 2%, the summary says the two do not compose there and the decision list says which option to keep on such tables; no further run either way.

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

### 3.1 (a) Both options together: they compose

The new run: job `762296226256023` (GPU_1xH100, 4,484 s, MLflow `6b36faf5f65a41fd988d9cf4ac46a8d1`), 8 of 8 splits, none failed or imputed; the text feature and arena unit tests ran first in the job's environment and passed. The text columns found are TabArena's on every fit (fit records: `mercari_price_suggestion_1m` 4 columns → 120 features, `consumer_complaints_1m` 3 → 90, `lending_club_1m` 5 → 150, `sf_permit_time` 14 → 401 or 402). All other datasets come from the runs of section 2.1 (`wrapup_report.py`; its composition of the finished runs alone gives back unit A's G 0.966 on the large tables and unit C's 0.895 on the text tables).

**The 4 new tables**, error against 12-04:

| Dataset | Per-member alone (unit A) | TF-IDF alone (unit C) | Product | **Both** | Both / product | TabSil / TabPFN-3.5, 12-04 → both |
|---|---|---|---|---|---|---|
| `mercari_price_suggestion_1m` (regression, 1M rows) | 0.939 | 0.909 | 0.854 | **0.859** | 1.006 | 1.386 → 1.192 |
| `consumer_complaints_1m` (multiclass, 1M) | 0.973 | 0.971 | 0.944 | **0.954** | 1.010 | 1.086 → 1.036 |
| `sf_permit_time` (regression, 61K-100K, 5 splits) | 0.990 | 0.991 | 0.981 | **0.987** | 1.006 | 1.042 → 1.028 |
| `lending_club_1m` (binary, 815K) | 0.994 | 1.005 | 1.000 | **0.997** | 0.997 | 1.029 → 1.026 |
| G over the 4 | 0.974 | 0.968 | 0.943 | **0.948** (0.890-0.992), 4 / 0 | | |

Against the decision written before the run: every dataset is within 1% of the product of the two single effects (the bar was about 2%), so **the two options compose**: each keeps its gain with the other on, and section 5 lists them as two independent decisions. Both together are better than either alone on these 4 (against per-member alone G 0.973, against TF-IDF alone 0.979).

**All datasets the combined setting changes** (composed; G against 12-04, 95% interval, better / worse):

| Group | Per-member alone | TF-IDF alone | **Both** |
|---|---|---|---|
| Changed by either option, 30 datasets | 0.974 (0.954-0.989), 15 / 3 | 0.942 (0.890-0.986), 13 / 3 | **0.919** (0.867-0.962), 25 / 5 |
| Large (100,000+ rows), 22 | 0.966 (0.938-0.985), 14 / 3 | 0.980 (0.947-1.000), 4 / 1 | **0.947** (0.910-0.978), 15 / 3 |
| Large regression, 9 | 0.927 (0.880-0.967), 9 / 0 | 0.988, 2 / 0 | **0.918** (0.871-0.960), 9 / 0 |
| Large classification, 13 | 0.993 (0.985-0.999), 5 / 3 | 0.973, 2 / 1 | **0.967** (0.918-0.998), 6 / 3 |
| Text, 16 | 0.993, 4 / 0 | 0.895 (0.810-0.966), 13 / 3 | **0.890** (0.806-0.961), 14 / 2 |
| Text, large, 5 | 0.979, 4 / 0 | 0.913 (0.812-0.993), 4 / 1 | **0.897** (0.807-0.984), 5 / 0 |
| Regression above 50,000 rows, 10 | 0.933 (0.886-0.970), 10 / 0 | 0.990, 2 / 0 | **0.925** (0.878-0.965), 10 / 0 |
| Classification above 200,000 rows, 8 | 0.989 (0.978-0.998), 5 / 3 | 0.997, 1 / 1 | **0.987** (0.974-0.999), 5 / 3 |

**Against the references** (TabSil's error over theirs on the same splits, G):

| | 12-04 | Per-member alone | TF-IDF alone | **Both** |
|---|---|---|---|---|
| Large, 22: TabPFN-3.5 | 1.077 (1.020-1.150), ahead on 4 | 1.041, 5 | 1.055, 4 | **1.020** (0.982-1.059), 5 |
| Large, 22: Kumo-Tabular | 1.078 (1.033-1.132), 2 | 1.041, 5 | 1.056, 3 | **1.020** (1.002-1.044), 5 |
| Text, 16: TabPFN-3.5 | 1.121 (1.039-1.223), 2 | 1.113, 2 | 1.003, 7 | **0.997** (0.953-1.042), 7 |
| Text, 16: Kumo-Tabular | 1.166 (1.064-1.321), 1 | 1.158, 2 | 1.043, 4 | **1.037** (0.997-1.087), 4 |

On the large tables about three quarters of the gap to TabPFN-3.5 and Kumo-Tabular is closed (1 − ln 1.020 / ln 1.077); on the text tables all of it to TabPFN-3.5. (Unit A's report has 1.040 for the per-member arm against TabPFN-3.5, with a dataset's ratio taken as the geometric mean over its splits, `gap_breakdown.py`; the paired ratio of split means used here gives 1.041.)

**Time.** Fit + predict summed over the splits (the 12-04 control ran on a GPU_8xH100 node with the cell state up to 16 GiB on the GPU, the arms on GPU_1xH100 nodes with up to 48 GB, so the ratio mixes node and setting; unit A puts about 1.6 times of such a ratio on the node):

| | 12-04 | Per-member alone | TF-IDF alone | Both |
|---|---|---|---|---|
| Large, 22 datasets, 39 splits | 29,837 s | 13,888 s | 34,445 s | 18,021 s |
| Text, 16 datasets, 118 splits | 3,313 s | 2,766 s | 9,088 s | 8,065 s |

With both options the TF-IDF is fitted on every training row, so on the million-row text tables the fit takes longer than in unit C's run, which fitted it on the 200,000 subsampled rows (fit records, the whole estimator's fit): `consumer_complaints_1m` 1,141 s (unit C at 200,000 rows: 267 s; unit A's per-member run without text features: 15 s), `mercari_price_suggestion_1m` 349 s (128 s; 20 s), `lending_club_1m` 202 s at 814,751 rows (127 s; 48 s). The TF-IDF of `consumer_complaints_1m`'s complaint narratives is most of its 19 minutes; fitting it on a row sample would cut it and was not measured.


### 3.2 BeyondArena Elo

Job `899373966057753` (GPU_1xH100, 493 s, MLflow `1f4c8f2245ff4a989f7b943f62c827b7`; `wrapup_elo.py` on the composed arms). Each arm is scored alone against the harness's pool of 40 methods, and each subset is its own Elo fit, as on the public board, so the subset values are not on one scale. The 12-04 arm reproduces the published numbers (1297.1 against 1296.8 on all splits; 820, 1102, 920, 1120 and 1052 on the large, text, temporal, grouped and high-cardinality subsets), so the composition and the scoring match the run. The place is among the 41 methods (35 on the large subset).

| Subset | 12-04 | Per-member alone | TF-IDF alone | **Both** | Both − 12-04 | TabPFN-3.5 (in the fit of both) | Kumo-Tabular (same) |
|---|---|---|---|---|---|---|---|
| **All 2,000 splits** | 1297 (7) | 1312 (7) | 1314 (7) | **1331 (4)** | +34 | 1373 | 1427 |
| Random splits | 1454 (4) | 1457 (4) | 1463 (4) | **1468 (4)** | +14 | 1499 | 1572 |
| Temporal splits | 920 (26) | 978 (21) | 988 (21) | **1059 (15)** | +139 | 1173 | 1173 |
| Grouped splits | 1120 (19) | 1134 (17) | 1120 (19) | **1134 (17)** | +14 | 1158 | 1218 |
| Tiny tables | 1427 (6) | 1427 (6) | 1435 (6) | **1435 (6)** | +7 | 1446 | 1497 |
| Small tables | 1475 (6) | 1475 (6) | 1515 (5) | **1515 (5)** | +40 | 1491 | 1597 |
| Medium tables | 1388 (4) | 1390 (4) | 1403 (4) | **1405 (4)** | +17 | 1454 | 1540 |
| Large tables | 820 (23) | 913 (23) | 846 (23) | **948 (21)** | +128 | 1166 | 1161 |
| Low-dimensional | 1391 (5) | 1394 (5) | 1391 (5) | **1394 (5)** | +3 | 1433 | 1460 |
| High-dimensional | 1159 (8) | 1192 (8) | 1202 (7) | **1245 (5)** | +86 | 1292 | 1400 |
| Text columns | 1102 (20) | 1108 (20) | 1248 (7) | **1280 (6)** | +178 | 1449 | 1453 |
| High-cardinality columns | 1052 (16) | 1108 (11) | 1082 (12) | **1148 (7)** | +96 | 1281 | 1299 |

- **All splits: 1297 → 1331, 7th → 4th of 41** (interval +48/−40 → +40/−36). Each option alone gives about half: +15 (per-member) and +17 (TF-IDF). The methods passed are Causilo (1.0), TabPFN-3.5-Fast and Kumo-Tabular-Small (1323, 1317 and 1316 in the 12-04 fit); Kumo-Tabular (1427 in this fit), TabPFN-3.5 (1373 in this fit) and Kumo-Tabular-Medium (1373 in the 12-04 fit) stay ahead. This is the repository's harness (one fit per split, no bagging), not the official board.
- **The subsets the card lists as weak:** large tables 820 → 948 (23rd → 21st of 35; interval +96/−86), temporal splits 920 → 1059 (26th → 15th), text 1102 → 1280 (20th → 6th), high-cardinality 1052 → 1148 (16th → 7th). Temporal and high-cardinality move with the large-table option (per-member alone: +59 and +56), which is section 4.1's reading in Elo.
- Small and tiny tables move only with the text option (its 11 smaller text tables), and the large subset mostly with the per-member option, as the composition says.
- **Stage 3 (section 3.3) in Elo**, both arms at 50,000 rows per member on the 22 large datasets and the 12-04 results elsewhere: all splits 1310 (1.5) and 1315 (stage 3), large subset 899 and 931 (intervals +92/−83 and +87/−74). The paired error is level (G 0.999); the large subset's Elo moves by more because its methods are within a few percent of each other on most of these tables, so small changes reorder them. It is inside the interval and does not change the reading of section 3.3. The 1.5 arm's 899 also replaces unit A's low estimate of 892 for this setting (which had one dataset filled in).

### 3.3 (b) The stage-3 end weights on the large tables: no difference

Jobs `28959800221945` (regression, 9 datasets, 15 splits, 2,387 s, MLflow `b27249dd1f704dc5b7f9a2f40a3b6401`) and `372418346014409` (classification, 13 datasets, 24 splits, 2,969 s, MLflow `a98c427a17cc4fb7a175e22799a82dcd`), 50,000 training rows per member, seed 0; against unit A's run of the 1.5 weights at the same setting and seed (`243beda1…` with `c7bdfe9a…`). Every split ran in both; none failed or was imputed.

| Datasets | Stage 3 / 1.5, G (95% interval) | better / worse |
|---|---|---|
| All 22 | **0.999** (0.995-1.004) | 16 / 6 |
| Regression, 9 | **1.002** (0.997-1.012) | 7 / 2 |
| Classification, 13 | 0.997 (0.992-1.001) | 9 / 4 |
| Binary, 11 | 0.998 (0.993-1.003) | 8 / 3 |
| Multiclass, 2 | 0.992 | 1 / 1 |

- Per dataset the ratio is 0.983 to 1.002 except `ieee_fraud_detection` 1.016 and `electric_motor_temperature_prediction` 1.041 (the one grouped regression table that preferred a 10,000-row context in unit A's runs). The regression tables other than that one are 0.996 to 1.001.
- Fit and predict time is the same (4,463 s against 4,470 s over the 39 splits): stage 3 changes no shape.
- **Against the decision written before the run:** regression G 1.002, inside 0.98 to 1.02 with its interval across 1. The 2,000 steps on tables of up to 60,000 rows give no sign of helping on these tables at 50,000-row contexts, so section 5 lists a long-table training stage without an estimate. This reading is about stage 3 as it was trained (2,000 steps, the 1.5 recipe's prior); it says nothing about a stage built for long regression tables, and it was not read where the 1.5 weights lose most (regression at 200,000-row contexts, section 8).

### 3.4 The guard: no text column on TabArena

Job `1020705228204958` (GPU_1xH100, 593 s, MLflow `67804b1322a848279ac5255774b68700`, `text_probe.py` on TabArena-Lite): 51 datasets, 51 fits (one split each), none missing. The text rule found **no text column on any of the 51**. The tables reach the estimator with 7 `object` columns in all (`HR_Analytics_Job_Change_of_Data_Scientists` experience, `Marketing_Campaign` Dt_Customer, `bank-marketing` poutcome, `coil2000_insurance_policies` avgAge and contributionPrivateThirdPartyInsurance, `in_vehicle_coupon_recommendation` coupon, `seismic-bumps` ghazard), every one marked categorical by `prepare_frame`, and none would pass the rule unmarked either (distinct values in at most 1% of the rows, or one word per value; `Dt_Customer`, 41% distinct, is one word). The other non-numeric columns are pandas categoricals, which the rule never takes. With the caps above TabArena's largest tables, **the combined setting changes no TabArena table**, and by the decision written before the run the full board was not run.

OpenML's split download returned an HTML page on 2026-12-06 (`https://www.openml.org/api_splits/get/31/Task_31_splits.arff`: "Unable to process request", as since 2026-11-30), so the job read the TabArena maintainers' OpenML cache of the 51 tasks (MLflow run `ebbbbf8301524749b45e7c402b89b6a1`, `openml_cache_tabarena_v0.1_nopkl.zip`), as `training/scripts/eval_arena.yaml` does with `TABSIL_OPENML_CACHE_RUN`.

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

12 of the 22 large datasets have temporal splits (`large-table-research.md` section 1), and the temporal subset's Elo is a fit over all its datasets, so the large ones weigh on it. Against Kumo-Tabular the small temporal and high-cardinality tables are about 1% behind (1.006, 1.004), as the ordinary small tables are (median 1.008). Calendar features of datetime columns did not help (G 0.987 on 13 large tables, 0.999 on 10 small ones; `large-table-research.md` section 4.3). In Elo (section 3.2), the per-member option alone moves the temporal subset from 920 to 978 and the high-cardinality subset from 1052 to 1108, without touching a table under 50,000 rows.

### 4.2 The BeyondArena text number measures the harness's input more than the model

The text subset's 1102 (20th of 41) in `docs/benchmark-results.md` and the card was measured with TabSil reading text columns as categorical codes and every compared method reading TabArena's Qwen3-Embedding-8B vectors (`text-columns-research.md` section 1). With the same embedding, TabSil / TabPFN-3.5 on the 11 smaller text tables is 0.984 instead of 1.093, and with the package's TF-IDF option the text subset is 1248 (7th) in the same harness. On the official board nothing changes: TabSil's AutoGluon wrapper (autogluon/tabarena#770) gets the pipeline's embeddings there and never sees a string.

### 4.3 Speed: fast per 1,000 rows, slow only above 100,000 rows

The card says one split of a million-row table takes more than an hour to predict, which is true of the 2026-12-04 setting. Over all of BeyondArena the same run is among the fastest methods per 1,000 rows (TabArena's median time per 1K rows in the run's `comparison.csv`): prediction 0.374 s, 11th fastest of 41 (TabPFN-3.5 1.308 s, Kumo-Tabular 0.774 s), fit 0.41 s, the fastest of 41 (fit stores the train context; TabPFN-3.5 5.72 s, Kumo-Tabular 7.99 s). The 39 splits of the 22 large datasets took 81% of the run's split time (8.3 of 10.2 GPU-h), and 62% of that job's GPU time was idle GPUs behind the eval queue's host-memory estimate, fixed in #69 (`large-table-research.md` section 2). With one 50,000-row context per member for both tasks, the 39 splits take 4,471 s of fit and predict instead of 29,836 s.

## 5. Decisions for the user

Each row: what it gains (measured or estimated, in the unit the evidence has), what it costs, and what it touches. None is done on this branch; the branch changes one default, the forecaster's weights (#70, approved 2026-12-06).

| # | Decision | Gain | Basis | Cost | Touches |
|---|---|---|---|---|---|
| 1 | Per-member contexts as the default (`max_context_rows` 50,000 for regression, 200,000 for classification, `context_sampling="per_member"`) | BeyondArena's 22 large datasets G 0.966 against 2026-12-04 (regression 0.927), TabSil / TabPFN-3.5 1.077 → 1.041; BeyondArena Elo 1297 → 1312, large subset 820 → 913, temporal 920 → 978, high-cardinality 1052 → 1108 (section 3.2); TabArena unchanged (its largest tables are below both caps) | measured (unit A; composed in section 3.1) | no GPU; fit and predict faster on the 1M-row regression tables (the 22 large datasets: 13,888 s against 29,837 s, partly the node), the same on classification up to 200,000 rows | `tabsil.recipe.INFERENCE`, every fit above the caps; the package version; the BeyondArena tables of the card and `docs/benchmark-results.md` |
| 2 | TF-IDF text features as the default (`text_features="tfidf"`) | 16 text datasets G 0.895, TabSil / TabPFN-3.5 1.121 → 1.003; BeyondArena Elo 1297 → 1314, text subset 1102 → 1248 (section 3.2); **none on the official board** (its pipeline gives TabSil embeddings, not strings); TabArena unchanged (no text column on its 51 tables, section 3.4) | measured (unit C; probe here) | no GPU; on text tables fit 4-5 times and predict 2-4 times as long; with all training rows, the TF-IDF fit of a million-row table with long texts takes up to 19 minutes (`consumer_complaints_1m`, section 3.1) | as row 1; a user's table with free-text `object` columns changes |
| 3 | Rows 1 and 2 together | they compose (every dataset within 1% of the product of the two effects): the 30 changed datasets G 0.919, the 22 large 0.947 (TabSil / TabPFN-3.5 1.077 → 1.020), the 16 text 0.890 (→ 0.997); BeyondArena Elo **1297 → 1331, 7th → 4th of 41**, large 820 → 948, temporal 920 → 1059, text 1102 → 1280, high-cardinality 1052 → 1148 (section 3.2) | measured here (section 3.1) | as rows 1 and 2 | as rows 1 and 2 |
| 4 | The small-context outlier score as the default (`context_rows=64`) | ADBench suite +0.093 AUROC (Elo 890 → 1055), but chosen on those tables; 6 held-out tables −0.002 (`letter` −0.19) | measured (unit D) | no GPU now; a larger held-out check is about 1 H100-h per 6 tables | `TabSilUnsupervised.outlier_score`, the ADBench row of `docs/task-results.md`. Not recommended on this evidence |
| 5 | Forecaster-only weights on the Hub (the sorted-split pilot), alone or averaged with v1.2 | over #70 (v1.2, 1583): +1 / +22 Elo alone, +23 / +33 averaged (two seeds), SQL about 3% lower; within the suite's Elo interval | measured (unit B, two seeds) | 0 H100-h; a Hub upload with its card; averaging doubles forecast time | the Hub, `HUB_REPOS["forecast"]` |
| 6 | Release 0.2.3: #66 (device move), #70 (forecaster on v1.2) and whatever rows 1-5 the user picks; the result tables and the card | the fixes; the texts of section 4 corrected | | the release steps; the card's BeyondArena and forecasting text, `README.md`, `docs/pypi.md`, `docs/task-results.md`, `docs/benchmark-results.md` | the package version, PyPI, the Hub card |
| 7 | Training-sized next steps | see below | | | the weights |

Row 7, what is known about each (none is proposed for a run here):

- **A training stage on long regression tables** (unit A's row 3): aims at regression getting worse beyond about 50,000 context rows. The one available evidence, the stage-3 weights (2,000 steps on tables of up to 60,000 rows), is level with 1.5 on the 22 large tables (regression G 1.002, section 3.3), so there is no measured support, and by the rule written before that read no estimate is given. Unit A's extrapolation, without a timing job: stage 3 cost 137 H100-h per 1,000 steps on 32 GPUs at up to 60,000 rows, and at 200,000 rows a table's row attention costs about 11 times as much.
- **A mixed forecast fine-tuning** (unit B's row 5): one weights file for every task; gain between 0 and the pilot's on fev-bench, near zero on TabArena by derivation, both unmeasured; about 10 H100-h at the pilot's scale, about 110 at stage 2's.
- **Regression and small tables against the top of TabArena** (found by the supervising session on 2026-12-05, not dispatched): on TabArena-Lite TabSil is ahead of the top-5 mean on 1 of 13 regression datasets; matching Kumo-Tabular-M on regression would be about +23 live Lite Elo (a what-if); tables under 2,000 rows are 3.2% behind the top-5 mean. The one inference-only attempt (`trim8`) failed its gate on 2026-12-02; the known levers are retraining-sized.

## 6. The integration branch

`Aiden-Jeon/weakness-wrapup`, from `origin/main` (9df76c7, equal to `dev-v2` on 2026-12-06), with the six branches merged in this order with `git merge --no-ff`, so their commits are kept and each pull request is marked merged when this branch reaches main by a merge commit:

| PR | Branch | Base | Content |
|---|---|---|---|
| #66 | `Aiden-Jeon/small-fixes` | main | train contexts follow the estimator's device |
| #67 | `Aiden-Jeon/outlier-small-contexts` | main | `outlier_score(context_rows=64)` option |
| #70 | `Aiden-Jeon/forecaster-v1.2` | main | the forecaster downloads the v1.2 weights (the one default change) |
| #69 | `Aiden-Jeon/large-table-research` | main | per-member contexts, eval flags, the large-table report |
| #71 | `Aiden-Jeon/text-columns` | main | TF-IDF text features, the harness's text columns, the text report |
| #68 | `Aiden-Jeon/forecast-research` | dev-v2 | the forecast report, `SortedSplit` / `OutlierTable` prior options (off by default) |

Conflicts and how they were resolved:

- `tests/test_ensemble.py` (merging #69): #66's two device tests and #69's three context tests were added at the same place; both kept.
- `src/tabsil/inference/ensemble.py` (merging #71): the module docstring, the constructor arguments and `_fit_members` had #69's `max_context_rows` / `context_sampling` and #71's `text_features`; all kept. With both on, the text features are fitted on every training row (before the members' contexts are taken), like the categorical encoder and the regression target normalization, and each member's preprocessing sees its context only; the text feature columns still do not count toward the one-hot width. Pinned by `test_text_features_with_per_member_contexts_are_fitted_on_every_training_row` (the vocabulary and SVD equal a fit on all training rows; the joint path gives the same predictions).

Checked without a textual conflict: `eval.py` (#69's `--max-context-rows`, `--context-sampling`, `--state-device-gb`, `--datetime-features` and #71's `--text-features` reach the estimator through separate functions and both enter the cache fingerprint); `prepare_frame` (#71 no longer lists `"string"` columns as categorical; #69's calendar features wrap it from outside and append columns after all original ones, so the text columns keep their positions); #66's `_device_contexts` and #69's per-member contexts (the contexts are built by the same `_fit_contexts`; the device tests pass). One line of #69 that ruff found too long was rewrapped.

Tests on the branch (local, macOS, Python 3.14):

- `uv run --frozen python -m pytest tests`: 246 passed, 13 skipped (CUDA-only tests and the Hub-weights test).
- `uv run --frozen --package tabsil-train python -m pytest training/tests`: 597 passed, 17 skipped (one GPU-only test; the `tabarena`, `bencheval`, `econml` and impute extras are not installed locally); the `tabarena`-dependent text and arena tests ran in every evaluation job's environment before its evaluation (pandas 2.3).
- `ruff check` and `ruff format --check` on `src tests training`: clean except what main already has (E402 in `training/tests/test_tag_inference.py`; the two Hub card READMEs' code blocks).
- With every option off, the merged branch against the 2026-12-04 run on 6 small BeyondArena datasets (`wine_world_cost` with text columns, `ghanas_indigenous_intel` and `marketing_campaign` with datetime columns, `churn` with high-cardinality columns, `forensic_glass_identification` multiclass, `telemonitoring_parkinsons_biomedical_voice` grouped regression): **109 of 109 splits equal bit for bit** (`defaults_check.py`; job `612806001854765`, 533 s, MLflow `332899a42de549f796aac67786a39780`, the 12-04 flags: `--subsample-train-rows 200000`, the 1.5 weights by run).

Not done: the first three merge commits carry git's default message (rewriting them was refused by the session's permission check; their content equals the branches).

## 7. Spend

Counted from the job records (seconds × GPUs).

| Unit | H100-h | Cap | Report |
|---|---|---|---|
| A large tables | 10.49 | 80 | `large-table-research.md`, GPU time |
| B forecasting | 7.29 | 30 | `forecast-research.md`, Cost |
| C text columns | 14.54 (of which about 8.1 one-row timing of `--latency`) | 25 | `text-columns-research.md` section 7 |
| D small fixes | 2.36 (#67 2.25, #66 0.11) | 5 | #66, #67 |
| This wrap-up | 3.26 | 15 | below |
| **Total** | **37.94** | | |

This wrap-up's jobs, all on GPU_1xH100 nodes (`databricks air get`, `duration_seconds`):

| Job | What | Seconds | H100-h |
|---|---|---|---|
| `762296226256023` | (a) both options, the 4 capped text tables (8 splits) | 4,484 | 1.246 |
| `1020705228204958` | the TabArena text probe (no model) | 593 | 0.165 |
| `28959800221945` | (b) stage 3, regression, 9 large datasets | 2,387 | 0.663 |
| `372418346014409` | (b) stage 3, classification, 13 large datasets | 2,969 | 0.825 |
| `612806001854765` | every option off, 6 small datasets against 12-04 | 533 | 0.148 |
| `375571130371429` | Elo scoring, failed at once (the inputs folder was not uploaded) | 283 | 0.079 |
| `899373966057753` | Elo scoring of the 6 arms on 12 subsets | 493 | 0.137 |
| **Total** | | 11,742 | **3.26** |

## 8. Not measured

- The two options together beyond BeyondArena: TabArena is unchanged by construction (section 3.4's probe and the caps), so not run. The official BeyondArena board (TabSil's AutoGluon wrapper gets the pipeline's embeddings there): not run.
- The TF-IDF fitted on a sample of the training rows, which would cut the 19-minute fit of `consumer_complaints_1m` (section 3.1): not measured.
- Other member seeds of the combined setting: the effects are read at seed 0 against runs at seed 0; unit A's seed spread was G 1.008 at 50,000 rows.
- The stage-3 weights' classification at 200,000 rows per member (beyond its 60,000-row training tables): read at 50,000 only (section 2.3).
- The stage-3 weights' regression at long contexts (200,000 rows), where the 1.5 weights lose 6% against 50,000: not read.
- From the units' lists, still open: other context lengths per member (100,000) and per split type; context selection by similarity (a new inference path); the most recent rows as the context of temporal splits; target statistics for high-cardinality categories; `torch.compile` and a faster `power` transform fit; the TabArena embedding on the 5 large text tables (about 2 H100-h); other member seeds of the text option; fewer SVD components; ctx64 on more held-out tables; fev-bench's 100 tasks; why TabPFN-TS (v2) is better on four forecast tasks.
