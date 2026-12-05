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
- **TabSil's official wrapper** (autogluon/tabarena PR #770, `models/tabsil/model.py`) is an AutoGluon model. On BeyondArena it would get the 32-dimension embeddings like every other model, since the preprocessing is the bundle's, not the model's. It has not been run on BeyondArena (PR #770 ran TabArena-Lite, whose bundle uses AutoGluon's default preprocessing and has no text tables).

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
