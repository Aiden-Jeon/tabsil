# TabSil 1.5's weaknesses: what the four research units found, and two measurements of the result

Draft. The measurements of section 2 are written down before their runs (rule 5 of `v2-retrospective.md`); their results follow when the runs are in.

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
