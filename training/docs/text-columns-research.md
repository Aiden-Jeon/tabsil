# Text columns: why TabSil 1.5 trails on tables with text, and an inference-only fix

Unit C of the 1.5 weakness research (the user's plan of 2026-12-05, "4개 모두 실행"). The question: on BeyondArena's tables with text columns, TabSil 1.5 has a higher error than the methods it is compared with; how much of that is how the text reaches the model, and does turning text columns into numeric features at inference (weights unchanged) close it. Every run is in the MLflow experiment `/Users/jongseob.jeon@databricks.com/pfn-cookbook/tabsil`; GPU time is counted from the job records.

## Starting point (not rerun)

- BeyondArena core2k in this repository's harness (2026-12-04, 200,000-row context cap, MLflow `7cbe6fbc…`, job 26616261538602): on the 16 datasets with text columns, TabSil 1.5 / TabPFN-3.5 has a geometric-mean error ratio of 1.122, and TabSil is ahead on 2 of them. On the 11 with fewer than 100,000 training rows it is 1.094 (median 1.028), again 2 ahead. On the 108 datasets without text columns and under 100,000 rows the same ratio is 0.968 (median 1.000). Text-subset Elo 1102 (20th of 41); TabPFN-3.5 and Kumo-Tabular 1454. (Per-dataset ratios: the supervisor's comparison, `~/.cache/tabsil-bench/weakness-1-5/per_dataset.csv`.)
- When the text arrives already encoded, TabSil does well: on STRABLE's TF-IDF board it is 2nd to 4th of 18 and ahead of TabPFN-3.5 on 81% of the folds; on MulTaBench text (frozen e5-small embeddings) 10th of 25.

## 1. Do the methods get the same input?

No. On BeyondArena the compared methods and TabSil do not see the same columns.

- **The compared methods.** `BeyondArenaExperimentBundle` runs every model with the `tabarena_default` preprocessing (`tabarena` 0.1.1.dev20261031114042, `benchmark/experiment/bundle.py`). Its model-agnostic step, `TabArenaModelAgnosticPreprocessing`, replaces each text column with a **semantic embedding**: `Qwen/Qwen3-Embedding-8B`, Matryoshka-truncated to **32 dimensions per text column** (prompt "query", L2-normalized, fp16; `text_cache.SEMANTIC_EMBEDDING`), looked up from a cache shipped with each dataset (`text_cache_mode="require"`). The raw text is not passed on, neither as a category nor as n-grams (`enable_text_ngram_features`, `enable_text_special_features` and the TF-IDF `StatisticalTextFeatureGenerator` are off; the PCA of the model-specific step is off, `use_pca = False`). A column is text if it has pandas' `"string"` dtype, or if AutoGluon's type inference calls it text (`check_if_nlp_feature`).
- **TabPFN-3.5 and Kumo-Tabular** take these columns as they are: neither wrapper in `tabarena/models/` has any text handling of its own. The task metadata agrees: `num_cols_after_preprocessing` is the feature count minus the text columns plus 32 per text column (mutual_funds_india 12 − 3 + 96 = 105, wine_world_cost 14 − 8 + 256 = 262, drug_induced_autoimmunity_prediction 177 − 1 + 32 = 208).
- **TabSil in this repository's harness** is an `ExternalSystemModel` (`preprocess_data = False`): it gets the raw frame. `prepare_frame` passes every non-numeric column, text included, as categorical, and the estimator turns it into ordinal codes. A free-text column, where nearly every value is new, becomes a near-unique code; nothing from the text's content reaches the model.
- **TabSil's official wrapper** (autogluon/tabarena PR #770, `models/tabsil/model.py`) is an AutoGluon model. On BeyondArena it would get the 32-dimension embeddings like every other model, since the preprocessing is the bundle's, not the model's. It has not been run on BeyondArena (PR #770 ran TabArena-Lite, whose bundle uses AutoGluon's default preprocessing).

So the 12% is measured with TabSil on codes against methods on an 8B-parameter text embedding. Part of it is the harness, not the model. The first arm below gives TabSil the same embedding.

## 2. Arms

All arms: the 1.5 weights (`hf://aiden-jeon/tabsil-1-5@v1.5`), default inference, the 200,000-row cap, BeyondArena core2k splits of the 11 text datasets under 100,000 training rows (107 splits; `training/scripts/text_columns/datasets_small.txt`), one H100 per arm (`training/scripts/text_columns/eval_text.yaml`, code `67227ca`). The comparison is `paired.py`'s G (the geometric mean over datasets of the ratio of split-mean errors) with a dataset bootstrap CI (`text_report.py`). On the 12-04 results this gives TabSil / TabPFN-3.5 = 1.093 (the supervisor's per-split log-ratio mean: 1.094) and TabSil / Kumo-Tabular = 1.170 on the 11.

The text feature columns of an arm do not count toward the one-hot width cap, so the one-hot choices are those of the table without its text columns in every arm except the control.

| Arm | Text columns become | Expected effect (G against the control) | Decision |
|---|---|---|---|
| control | categorical codes (today's default), rerun on this code | 1.000 on every split (same code path as 12-04) | If a split differs from 12-04, the rerun is the control and the difference is reported |
| `tabarena-embedding` | the cached Qwen3-Embedding-8B vectors, 32 per column: the compared methods' input | 0.88 to 0.93, so that TabSil / TabPFN-3.5 falls to about 0.97 to 1.02 (the level of tables without text, 0.968) if the gap is the harness | Gives the harness share of the gap. If TabSil / TabPFN-3.5 stays above 1.05, the model itself is weak on text and the estimator options matter more |
| `tfidf` | TF-IDF of character 3-4 grams within words, 30-component SVD per column, fitted on the training rows (skrub's `StringEncoder` defaults, STRABLE's encoder) | 0.90 to 0.97 (STRABLE: with these features TabSil is ahead of TabPFN-3.5 on 81% of folds) | If G ≤ 0.97 with its CI below 1 and no dataset worse by more than 3%, it is the candidate option and the 5 large text datasets run with it. If it is within 1% of `drop`, the text content adds nothing that TabSil uses |
| `drop` | nothing (the columns are removed) | 0.97 to 1.01 (the codes are mostly noise) | Diagnostic: separates removing the codes from adding the content |

Resolution: a rerun of the same seed is deterministic up to GPU rounding, and the seed-to-seed spread of TabSil's G on a suite is 0.1% to 0.5% (v2 retrospective), well below the effects above. With 11 datasets, the CI over datasets is the limit: a G of 0.97 is resolved only if most datasets move the same way.

(Correction after the runs: the 0.1% to 0.5% of the v2 retrospective is the rerun noise of training runs, not the spread over the members' seed at inference, which was not measured here. The rerun of the same seed was bit-identical.)

## 3. Results on the 11 smaller text tables

Jobs (1×H100 each, code `7c02ba6` for the text arms): control 142945100047481 (MLflow `bd1f6cf9…`), `tabarena-embedding` 128281759494578 (`a70d6389…`), `tfidf` 103778534100533 (`1b1d5e19…`), `drop` 985524984885000 (`c7aa9c0c…`). Every arm ran 107 of 107 splits; none failed or was imputed. Report: `text_report.py` on the four `results_per_split.csv`.

**The first four jobs did not test text features.** On code `67227ca` the harness listed every non-numeric column, text included, as categorical, and the estimator never takes a caller's categorical column for text, so no fit found a text column (their fit records list none) and all four ran as the control. They are kept as a determinism check: the control rerun and one of them (171989483368691, MLflow `6e2f8c51…`) equal the 12-04 run on all 107 splits, bit for bit. The fix is `7c02ba6` (`prepare_frame` leaves pandas `"string"` columns out of the categorical indices), with a system test through `EstimatorSystem`. In the text arms, the columns found are TabArena's text columns on every dataset (`num_text_cols` of the task metadata, against the fit records).

| | G against the control (95% CI) | better / worse | against TabPFN-3.5 | against Kumo-Tabular |
|---|---|---|---|---|
| control (codes) | 1 | | 1.093 (1.002 to 1.221), 2 of 11 ahead | 1.170 (1.049 to 1.386), 1 ahead |
| `tabarena-embedding` | **0.900** (0.797 to 0.982) | 10 / 1 | **0.984** (0.948 to 1.030), 8 ahead | 1.053 (1.011 to 1.110), 1 ahead |
| `tfidf` | **0.886** (0.781 to 0.980) | 9 / 2 | **0.969** (0.921 to 1.023), 7 ahead | 1.037 (0.980 to 1.103), 3 ahead |
| `drop` | 1.335 (1.061 to 1.947) | 2 / 9 | 1.459 | 1.562 |

`tfidf` against `tabarena-embedding` directly: G 0.985 (0.959 to 1.003), 6 better and 5 worse.

Per dataset (error ratios; the reference columns are against TabPFN-3.5):

| Dataset | train rows | text columns | control / TabPFN-3.5 | tfidf / control | tfidf / TabPFN-3.5 | embedding / control | embedding / TabPFN-3.5 | drop / control |
|---|---|---|---|---|---|---|---|---|
| drug_induced_autoimmunity_prediction | 398 | 1 | 0.907 | 0.982 | 0.890 | 0.991 | 0.898 | 0.999 |
| regensburg_pediatric_appendicitis | 509 | 3 | 1.194 | 0.999 | 1.193 | 0.999 | 1.193 | 0.991 |
| mutual_funds_india | 529 | 3 | 1.027 | 0.984 | 1.011 | 0.966 | 0.992 | 1.078 |
| wine_world_cost | 853 | 8 | 1.030 | 0.881 | 0.908 | 0.918 | 0.946 | 1.234 |
| coffee_rating_prediction | 2,137 | 6 | 1.230 | 0.663 | 0.815 | 0.758 | 0.933 | 1.053 |
| immoscout_german_house_prices | 6,878 | 4 | 1.015 | 0.972 | 0.987 | 0.969 | 0.984 | 1.581 |
| emscad | 11,640 | 8 | 1.753 | 0.520 | 0.911 | 0.520 | 0.912 | 6.908 |
| california_house_prices_2020 | 31,146 | 19 | 0.966 | 0.984 | 0.951 | 0.991 | 0.957 | 1.023 |
| labour_inspection_compliance | 42,423 | 4 | 1.052 | 0.938 | 0.987 | 0.943 | 0.992 | 1.515 |
| wids_diabetes_mellitus | 84,906 | 2 | 1.028 | 1.002 | 1.031 | 0.999 | 1.028 | 1.027 |
| pva_revenue_prediction_kddcup98 | 96,064 | 27 | 1.011 | 1.007 | 1.018 | 1.004 | 1.015 | 1.000 |

Against the decisions written before the runs:

- **The gap is mostly the harness.** With the compared methods' own input, TabSil / TabPFN-3.5 falls from 1.093 to 0.984, inside the range expected if the gap were the harness (0.97 to 1.02), and next to the level of tables without text (0.968). Of the text tables' excess over that level (ln(1.093 / 0.968)), the embedding removes 87%. TabSil is then ahead of TabPFN-3.5 on 8 of the 11 tables. Against Kumo-Tabular it stays behind (1.053), as it is on tables without text (the 108 under 100,000 rows: geometric mean 1.188, median 1.008).
- **`tfidf` passes its bar** (G 0.886 ≤ 0.97, CI below 1, the worst dataset pva at +0.7%), so it ran on the 5 large text tables (section 4). It is as good as the 8B-parameter embedding (0.985 against it, CI 0.959 to 1.003) and needs no model and no new dependency.
- **`drop` was expected at 0.97 to 1.01 and came out at 1.335.** The codes are not noise: removing them costs a factor of 6.9 on emscad and 1.5 on immoscout and labour_inspection. Why was not checked; a likely reason is that some "text" columns repeat their values (emscad's text columns include location, department and salary range), so a code works as a category. TF-IDF and the embedding keep that information (equal strings give equal vectors) and add the content, so dropping is not an option.
- regensburg_pediatric_appendicitis stays at 1.19 behind TabPFN-3.5 in every arm: its gap is not in the text columns.

**Time.** Text feature columns make the table wider (california_house_prices_2020: 41 columns become 592), and the network's time grows with it. Summed over the 107 splits (seconds, as the harness times them):

| | fit | predict |
|---|---|---|
| control | 344 | 631 |
| `tfidf` | 1,788 (5.2×) | 1,130 (1.8×) |
| `tabarena-embedding` (a table lookup) | 1,322 (3.8×) | 1,026 (1.6×) |

Most of the increase is the wider table, not the TF-IDF: the embedding arm, whose features are a lookup, grows almost as much. The TF-IDF itself costs most on long texts (emscad: fit 538 s against 178 s with the embedding over 9 splits). Job wall time: control 59 min, `tfidf` 113 min, `tabarena-embedding` 106 min. Of these, 40, 62 and 60 minutes were the one-row timing of `--latency` (section 4), mostly on pva, whose train context does not fit its budget in any arm (a one-row prediction there took 7 to 12 minutes).

## 4. The 5 large text tables

`tfidf` on the 5 text tables with more than 100,000 training rows, with the same 200,000-row context cap: job 10587746166896 (MLflow `a3047196…`, code `7c02ba6`), 11 of 11 splits, none failed. The control is the 12-04 run: the control rerun of section 3 equals it bit for bit, so it was not run again.

| Dataset | train rows | text columns | splits | control / TabPFN-3.5 | tfidf / control | tfidf / TabPFN-3.5 | tfidf / Kumo-Tabular |
|---|---|---|---|---|---|---|---|
| sf_permit_time | 108,379 | 14 | 5 | 1.042 | 0.991 | 1.033 | 1.037 |
| kickstarter | 166,292 | 5 | 3 | 1.450 | 0.721 | 1.046 | 1.055 |
| lending_club_1m | 814,751 | 5 | 1 | 1.029 | 1.005 | 1.034 | 1.016 |
| consumer_complaints_1m | 1,000,000 | 3 | 1 | 1.086 | 0.971 | 1.055 | 0.984 |
| mercari_price_suggestion_1m | 1,000,000 | 4 | 1 | 1.386 | 0.909 | 1.260 | 1.203 |

On the 5: G against the control 0.913 (0.812 to 0.993), 4 better and 1 worse (lending_club, +0.5%); against TabPFN-3.5 the ratio goes from 1.186 to 1.082, still behind on all 5. The large tables keep a gap that the text features do not close, as large tables without text do (unit A's subject).

**All 16 text tables:**

| | G against the control (95% CI) | better / worse | against TabPFN-3.5 | against Kumo-Tabular |
|---|---|---|---|---|
| control | 1 | | 1.121 (1.039 to 1.223), 2 of 16 ahead | 1.166 (1.064 to 1.321), 1 ahead |
| `tfidf` | **0.895** (0.810 to 0.966) | 13 / 3 | **1.003** (0.955 to 1.054), 7 ahead | 1.043 (1.000 to 1.095), 4 ahead |

So of the 12% by which TabSil trailed TabPFN-3.5 on the text tables, `tfidf` removes nearly all: the two are level (1.003). Measured from the level of tables without text instead (0.968), it removes 76% of the excess (ln(1.121 / 1.003) / ln(1.121 / 0.968)).

**Time on the large tables.** Summed harness time over the 11 splits: fit 511 s (control) against 2,213 s (`tfidf`, 4.3×), predict 1,050 s against 3,955 s (3.8×). Besides the wider table, the text columns push the train context (`EnsembleClassifier`'s per-member cache of the training rows, `train_context_device_bytes`, at most an eighth of the GPU) over its budget: in 8 of the 11 fits the prediction ran the training rows again. On kickstarter and sf_permit the control kept its context (predict 28 s and 21 s summed over their splits); with `tfidf` it was kept on kickstarter's first split and sf_permit's first two (12 to 16 s), and not on the later, larger ones (324 to 463 s per split). A one-row prediction then takes 4.9 to 8.8 minutes instead of 0.1 to 0.3 s.

**This job's cost.** 5.93 H100-h, of which about 4.2 went into `--latency`: the flag, which I passed only to get the fit records, times five one-row predictions per fit outside the harness timing, and each of them reran the training rows. Without it the job would have taken about 1.7 H100-h. The job spec no longer passes it (`c199ab7`).

## 5. Elo (summary)

`text_elo.py` (job 990675306126012, 0.03 H100-h): each arm is the 12-04 run with its own results in place of the 12-04 ones on the text datasets it ran, scored alone against the same 40-method pool as the harness. The control reproduces the 12-04 numbers (1297.1 against 1296.8 on all splits; 1101.8 against 1102 on the text subset), so the method matches. Each subset is its own Elo fit, as on the public board.

| | All 2,000 core2k splits | Text subset (16 datasets) |
|---|---|---|
| control (codes) | 1297.1 (+48/−40), 7th of 41 | 1101.8 (+135/−140), 20th |
| `tfidf` (all 16 text datasets) | **1313.9** (+46/−36), 7th | **1248.1** (+176/−115), 7th |
| `tabarena-embedding` (the 11 smaller; codes on the 5 large) | 1309.9 (+47/−39), 7th | 1211.5 (+198/−139), 8th |
| TabPFN-3.5, Kumo-Tabular (in the `tfidf` fit) | 1372.3, 1425.9 | 1447.6, 1451.7 |

The text tables are 118 of the 2,000 splits, so the whole board moves by 17 Elo, without a change of place.

## 6. Proposal

- **`text_features="tfidf"` as an option now (this PR), default off.** It is the only change that reached its bar: 13 of 16 text tables better, G 0.895 (0.810 to 0.966), TabSil level with TabPFN-3.5 on them (1.003). It needs no model and no new dependency, and a table without text columns predicts bit for bit as before (tested).
- **Turning it on by default: worth doing in the next release, after one check.** Expected gain where it applies: the 16 text tables' error falls by about 10%; BeyondArena text-subset Elo +146 and whole-board Elo +17 in this harness. Cost: on text tables, fit 4 to 5 times and predict 2 to 4 times as long; on large text tables the train context may no longer fit its budget, so predictions there are slower. Before switching, check that the rule finds no text column on TabArena's 51 tables (by its rule a TabArena table with a free-text `object` column would change; the TabArena task metadata in `tabarena` has empty `num_text_cols`). That check reads the tables and runs no model (well under 1 H100-h); if it finds text columns, the guard is the full TabArena board (`--suite tabarena`). The default is the user's release decision.
- **The published BeyondArena text numbers measure the harness more than the model.** In this repository's harness TabSil gets codes where every other method gets TabArena's embedding. With that embedding, TabSil / TabPFN-3.5 on the 11 smaller text tables is 0.984. For a like-for-like harness number, `--text-features tabarena-embedding` reproduces the official input. `docs/benchmark-results.md` is not changed here (published numbers are a release decision).
- **On the official board nothing in tabsil changes the input.** TabSil's wrapper in autogluon/tabarena#770 is an AutoGluon model, and on BeyondArena the pipeline gives it the embeddings and drops the raw text, so `text_features` never sees a string there.
- **Not proposed:** `drop` (worse by a third); a sentence-embedding encoder as an optional extra. TF-IDF already matches the 8B embedding on the 11 tables (0.985, CI 0.959 to 1.003), so a smaller encoder has no measured room. The callable `text_features` lets a user pass one without a new dependency.

## 7. Not measured, and other notes

- `tabarena-embedding` on the 5 large text tables (about 2 H100-h without `--latency`): the harness share of the gap is measured on the 11 smaller tables only.
- Other seeds of the members: every arm used the default seed. Rerun noise of the same seed is zero here (bit-identical); the spread over seeds is not measured.
- Fewer SVD components per column (cheaper on wide or large text tables): not tried.
- The official pipeline with TabSil's AutoGluon wrapper on BeyondArena (the maintainers' run): not run.
- Unit A reported (2026-12-06) that the package's `to_numeric` treats a `datetime64` column as categorical, so a test date not seen in the training rows becomes missing; the harness is not affected (`prepare_frame` turns dates into seconds first). Datetime columns are outside this unit; noted only.
- **Spend** (job records, GPUs × run time): 14.54 H100-h of the 25 approved. Small tables: control 0.99, `tabarena-embedding` 1.77, `tfidf` 1.89, `drop` 0.90, and the three text-arm jobs that ran as the control because of the harness bug, 3.03 (171989483368691 0.998, 968841643859578 0.983, 1117841288911614 1.053; the first is the determinism check of section 3). Large tables: `tfidf` 5.93. Elo: 0.03. **About 8.1 H100-h of the 14.54 went into the one-row timing of `--latency`** (summed from the fit records: 4.16 on the large tables, 0.6 to 1.0 per small-table arm; about 1.3 more on the two bug jobs whose records were not downloaded): the flag was there only to get the fit records, which no longer need it (`c199ab7`). Without it this unit would have cost about 5 to 6 H100-h.
