<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo/tabsil-logo-dark.svg">
    <img alt="TabSil" src="assets/logo/tabsil-logo.svg" width="320">
  </picture>
</p>

# TabSil

TabSil is a tabular foundation model. One model handles both classification and regression: give it a training table and it predicts test rows in a single forward pass (in-context learning), with no gradient steps on your data. It is trained only on synthetic tables drawn from a structural causal model prior.

*Sil* (실) is Korean for *thread*: the model reads a table by weaving through its columns and rows.

This repository has everything needed to reproduce TabSil. It holds two packages:

- `tabsil` (`src/tabsil/`): inference only. The model, the scikit-learn style estimators, and loading weights from the Hugging Face Hub.
- `tabsil-train` (`training/`, imported as `tabsil_train`): the synthetic-data prior, the training curriculum, the benchmark harness, and the Hub upload scripts.

The weights (1.5) and the model card are on the Hugging Face Hub: [aiden-jeon/tabsil-1-5](https://huggingface.co/aiden-jeon/tabsil-1-5). The earlier weights stay in [aiden-jeon/tabsil](https://huggingface.co/aiden-jeon/tabsil): v1.2 at its tag `v1.2`, v1 at `v1.1` and `v1`.

## Install

```bash
uv add tabsil                     # or: pip install tabsil
uv add "tabsil @ git+https://github.com/Aiden-Jeon/tabsil"   # the latest main instead of a release
```

Python ≥ 3.11, PyTorch ≥ 2.11.

## Use

Without a model, the estimators download the 1.5 weights from the Hub repo `aiden-jeon/tabsil-1-5` at the tag `v1.5` (`tabsil.recipe.HUB_REPO` and `HUB_REVISION`; tabsil 0.2.1 downloads `aiden-jeon/tabsil` at `v1.2`, and 0.1.1 to 0.2.0 at `v1.1`, the v1 weights), so a release keeps the same weights when the repo's `main` changes. Other weights are given as the first argument: a Hub repo id (`"aiden-jeon/tabsil@v1.2"` for a branch, tag or commit), a folder written by `tabsil.hub.save_pretrained`, or a model from `tabsil.models.load_checkpoint`.

### Classification and regression

```python
from tabsil import TabSilClassifier, TabSilRegressor

clf = TabSilClassifier(device="cuda").fit(X_train, y_train)
proba = clf.predict_proba(X_test)

reg = TabSilRegressor(device="cuda").fit(X_train, y_train)
y_pred = reg.predict(X_test)
```

Both average an ensemble of 8 preprocessing members (column subsets, four numeric transforms, count columns for high-cardinality categories). `fit` runs the training rows through the model once, so `predict` runs only the test rows.

(tabsil ≥ 0.2.3) On a table with more than 50,000 (regression) or 200,000 (classification) training rows, each member reads its own subset of that many rows, so the 8 members together cover up to 8 times as many; smaller tables predict as before. `max_context_rows=None` gives every member every row, and `max_context_rows=<n>` sets another size.

(tabsil ≥ 0.2.3) `text_features="tfidf"` replaces free-text columns by TF-IDF features; it is off by default. On BeyondArena's 16 datasets with text columns it lowers the error by a tenth (geometric mean ratio 0.895) and takes 2.7 times as long.

### Forecasting

(tabsil ≥ 0.1.2) Zero-shot, as TabPFN-TS: each time step is a row of time features (index, calendar, FFT-detected seasonality; no lags), and the quantiles come from the regressor. Each series is fit on its last 4,096 rows (`max_context_length`). On fev-bench the 1.5 weights score below the v1.2 weights (SQL Elo 1507 against 1583, [docs/task-results.md](docs/task-results.md#forecasting-fev-bench)), so from tabsil 0.2.3 `TabSilForecaster()` downloads the v1.2 weights; with 0.2.2 pass them as `TabSilForecaster("aiden-jeon/tabsil@v1.2")`. `TabSilForecaster("aiden-jeon/tabsil-1-5@v1.5")` uses the 1.5 weights.

```python
from tabsil import TabSilForecaster

# context: one row per (item_id, timestamp) with a target column; other columns are covariates
fc = TabSilForecaster(device="cuda").fit(context)
pred = fc.predict(24)  # item_id, timestamp, predictions, "0.1" ... "0.9"
pred = fc.predict(future=future, quantile_levels=[0.05, 0.5, 0.95])  # known covariates in `future`
```

### Outlier detection

(tabsil ≥ 0.1.2) Without labels: a log density per row from column conditionals chained along 10 random column orders, as the official TabPFN extension does.

```python
from tabsil import TabSilUnsupervised

model = TabSilUnsupervised(device="cuda").fit(X_train)  # unlabeled rows: the context
scores = model.outlier_score(X_test)  # = -model.log_density(X_test); higher = more anomalous
```

### Imputation

(tabsil ≥ 0.1.2) From the same conditionals, one fit per column with a missing value: the predictive mean for numeric cells (`strategy="median"` for the median), the most probable class for categorical ones. Without `categorical_features`, columns with at most 40 distinct values and more than 10 rows per value are treated as categorical.

```python
model = TabSilUnsupervised(categorical_features=[3, 5], device="cuda").fit(X)  # X with NaN
X_filled = model.impute(X)  # observed cells unchanged
draws = model.impute(X, n_samples=5)  # multiple imputation: (5, n, d)
```

### Treatment effects

(tabsil ≥ 0.1.2) A meta-learner (`learner="s" | "t" | "x" | "dr"`) with TabSil as the base learner, for a binary treatment and a continuous outcome. `regressor=` and `classifier=` take any scikit-learn estimator instead of TabSil.

```python
from tabsil import TabSilCATE

est = TabSilCATE(device="cuda").fit(X, treatment, y)  # the S-learner
tau = est.effect(X_test)  # CATE per row
ate = est.ate()  # mean CATE over the training rows
```

The module docstrings of `src/tabsil/tasks/forecast.py`, `unsupervised.py` and `causal.py` give the defaults, the missing value handling and the differences from TabPFN-TS, the TabPFN extension and EconML.

## Benchmarks

### TabArena

[TabArena](https://huggingface.co/spaces/TabArena/leaderboard) is 51 datasets (38 classification, 13 regression) evaluated on every split, 816 in all (3-fold cross-validation, repeated 10 times on the 17 smaller datasets and 3 times on the other 34); the leaderboard's default view ranks methods by Elo over these splits, RandomForest (default) at 1000. The repository's harness (`training/scripts/eval.py --suite tabarena`) runs the same 816 splits, one fit per split without bagging, and computes Elo with TabArena's own method against the 98 public methods shipped with the pinned `tabarena` package (without the seven newest entrants) plus the checkpoint. It is on the leaderboard's scale but it is not the official protocol.

| Weights | Harness Elo, 816 splits | Classification | Regression | Against the leaderboard of 2026-12-03 |
| --- | --- | --- | --- | --- |
| **1.5** (tabsil 0.2.2) | **1874** (+123/−74) | 1854 | 2190 | between Seldon (1908, 5th) and TabPFN-3.5 (1868, 6th); not submitted yet |
| v1.2 (tabsil 0.2.1) | 1827 (+90/−66) | 1812 | 2106 | |
| v1 (`v1.1`) | 1759 (+80/−59) | 1748 | 2010 | the official entry `TabSil` (v1, tabsil 0.1.0, 8-fold bagging) is 1726, 16th |

Over the 816 splits 1.5 has a lower error than v1.2 on 45 of the 51 datasets (geometric-mean error ratio 0.983, 95% CI 0.968 to 0.993), and v1.2 than v1 on 40 (0.973, 95% CI 0.938 to 0.992). The official entry comes from TabArena's own run of the v1 weights ([autogluon/tabarena#753](https://github.com/autogluon/tabarena/pull/753)); 1.5 has not been submitted yet.

### TabArena-Lite

TabArena-Lite is the first split of each dataset (51 splits), the leaderboard's quicker table. The 1.5 weights score 1905 Elo (+134/−86) in the repository's harness (v1.2: 1861, v1: 1768), and 1927.0 when inserted into a refit of the Lite table of 2026-12-04 (TabArena's Elo method on the published per-dataset errors; the script is in [#54](https://github.com/Aiden-Jeon/tabsil/pull/54)), which would place 5th of 115 on that table (v1.2: 1880.7, 6th). The official Lite result below is the v1 weights: with TabArena's official pipeline (51 datasets, 8-fold bagging, [autogluon/tabarena#753](https://github.com/autogluon/tabarena/pull/753)), TabSil places 18th of 121 methods. Elo puts RandomForest (default) at 1000. Shown: a hand-picked subset (4 of the 17 methods above TabSil, TabPFN-3 and TabICLv2, RandomForest); the [full table](https://huggingface.co/datasets/aiden-jeon/tabsil-tabarena-lite/blob/1c4beda3ed9683fa5bd15f4cc9569a8180b04ec4/leaderboard_website.md) has all 121. Measured with tabsil 0.1.0.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/charts/tabarena-lite-dark.svg">
    <img alt="Dot plot of TabArena-Lite Elo with 95% confidence intervals for TabSil and the compared methods; the table below it has the numbers." src="assets/charts/tabarena-lite-light.svg" width="840">
  </picture>
</p>

<details>
<summary>Table: Elo, improvability, fit and infer time</summary>

| Method | Place | Elo (+CI) | Improvability (%) | Fit (s/1K) | Infer (s/1K) |
| --- | --- | --- | --- | --- | --- |
| Kumo-Tabular (default) | 1 | 2090 (+159/−110) | 3.7 | 2.33 | 0.254 |
| TabPFN-3.5 (default) | 7 | 1882 (+139/−91) | 7.5 | 1.85 | 0.473 |
| TabPFN-3.5-Fast (default) | 16 | 1806 (+91/−59) | 9.1 | 0.73 | 0.153 |
| Mitra-v2 (default) | 17 | 1774 (+101/−68) | 8.5 | 59.03 | 0.886 |
| **TabSil** | **18** | **1755** (+88/−73) | 9.0 | 2.53 | 0.812 |
| TabPFN-3 (default) | 25 | 1626 (+73/−48) | 11.6 | 1.29 | 0.383 |
| TabICLv2 (default) | 29 | 1567 (+61/−57) | 13.1 | 0.73 | 0.137 |
| RandomForest (default) | 112 | 1000 (+74/−75) | 28.4 | 0.43 | 0.053 |

</details>

### Other tasks

Zero-shot with the same 1.5 weights. The tables, protocols and comparison methods are in [docs/task-results.md](docs/task-results.md).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/charts/other-tasks-dark.svg">
    <img alt="Four small charts comparing TabSil with the baselines of each benchmark: forecasting (fev-bench), outlier detection (ADBench), treatment effects (IHDP, ACIC 2016) and imputation (OpenML, MCAR). The tables in docs/task-results.md have the numbers." src="assets/charts/other-tasks-light.svg" width="840">
  </picture>
</p>

### Other benchmarks

The 1.5 weights on the benchmarks that Causilo 1.5 and TabPFN-4 both report (2026-12-04; not submitted). BeyondArena runs in this repository's harness, as TabArena above: one fit per split without bagging, here with the context capped at 200,000 training rows and one of the 2,000 splits filled with the RandomForest result. The others run with each benchmark's own protocol and ranking code. TabSil is added alone to the published results. The tables, protocols and caveats are in [docs/benchmark-results.md](docs/benchmark-results.md).

| Benchmark | TabSil 1.5 | Place | TabPFN-3.5 | Best entry |
| --- | --- | --- | --- | --- |
| BeyondArena Core2K (142 datasets, 2,000 splits), repository harness | Elo 1297 (+48/−40) | 7th of 41 | 1372 | Kumo-Tabular 1426 |
| RamanBench v1 (135 tasks on Raman spectra) | Elo 1436 (+30/−28) | 10th of 72 | 1404 | Kumo-Tabular 1519 |
| STRABLE, TF-IDF board (108 tables with strings) | median score 0.804 | 2nd to 4th of 18 | 0.790 | Kumo-Tabular 0.807 |
| MulTaBench text, Frozen-S (40 tables) | Elo 1602 | 10th of 25 | 1630 | Causilo 1.5 1822 |
| MulTaBench image, Frozen-S (40 tables) | Elo 1743 | 6th of 25 | 1739 | Causilo 1.5 1873 |
| ScoringBench, 64 of its 98 datasets | mean rank 14.6 | 11th of 69 | 12.2 | TabPFN-4 (API) 4.1 |

On BeyondArena TabSil is 4th to 6th on random splits and on tables of up to medium size, and far behind on temporal splits (26th), large tables (23rd of 35), text and high-cardinality columns: it was trained on tables of at most 10,240 rows and 100 features. These are the numbers of tabsil 0.2.2. With the large-table default of tabsil 0.2.3 the Elo is 1312 on all splits and 913 on large tables ([docs/benchmark-results.md](docs/benchmark-results.md#beyondarena-core2k)).

More results (per-problem-type Elo, the stage-1 checkpoint, the training recipe) are on the [model card](https://huggingface.co/aiden-jeon/tabsil-1-5); the AMLB numbers of the v1 weights are on the [earlier card](https://huggingface.co/aiden-jeon/tabsil).

## Training and evaluation

From a clone:

```bash
git clone https://github.com/Aiden-Jeon/tabsil
cd tabsil
uv sync --all-packages            # tabsil + tabsil-train + dev tools
```

TabSil is trained on synthetic tables from the TabICLv2 graph SCM prior, in the TabICLv2 three-stage curriculum. `training/scripts/eval.py` runs AMLB, TabArena-Lite, BeyondArena and the task suites. Its arena suites fit each split once without bagging, a quick check whose Elo is not the official one; the result above comes from TabArena's `TabSil` model ([autogluon/tabarena#753](https://github.com/autogluon/tabarena/pull/753)). The stage table, the training and evaluation commands, the job specs and the other environments are in [`training/README.md`](training/README.md).

### Model

| Part | Choice | From |
|---|---|---|
| Row in-context learning | 24 layers × 16 heads, width 1024 | TabPFN-3.5 report |
| Cell encoder | Fourier features + within-column ECDF, q/k RMSNorm, target LayerNorm, pre-head MLP | TabPFN-3.5 report |
| Column / row stages | 6 interleaved pairs, cell width 256, 4 heads, 256 inducing points, 4 CLS tokens | Kumo-Tabular |
| Attention temperature | gain-free q/k RMSNorm × learned log-scale (`logscale`, `gated_logscale`), no soft-cap | Kumo-Tabular |
| Classification head | many-class retrieval decoder | TabPFN-3.5 |
| Regression head | 999 quantiles, pinball loss | Kumo-Tabular |
| Tasks | one multitask model for classification and regression | TabPFN-3.5 |

Code: `src/tabsil/models/column_row_transformer.py`; the structure and inference settings are in `src/tabsil/recipe.py`.

## Acknowledgements

TabSil puts together ideas from published work:

- **TabPFN** (Prior Labs): the prior-fitted network approach; the TabPFN-3 / 3.5 technical reports for the column → row → row-ICL backbone. No weights are used. A few inference routines (balanced feature subsampling, chunked class attention) are adapted from the Apache-2.0 TabPFN inference code; see `NOTICE`.
- **TabICL / TabICLv2** (Inria SODA): the graph SCM prior (used through the `tabicl` package), the three-stage training curriculum, and the QASSMax query gate of the `gated_logscale` attention temperature (BSD-3-Clause, `LICENSES/TabICL-BSD-3-Clause.txt`; see `NOTICE`).
- **Kumo-Tabular** (NVIDIA, `NVIDIA/structured-data-models`; Qu et al. 2026, [arXiv 2611.23001](https://arxiv.org/abs/2611.23001)): interleaved column/row stages, log-scale attention temperatures, and the quantile regression head, re-implemented from the blog post and public source. The per-member numeric transforms and the category count columns of the inference ensemble follow its `numerical_processor` and `AddCategoryCounts` (re-implemented, not copied). The log-scale attention temperature (`LogScale`) follows the Apache-2.0 NVIDIA code (`sdm/nn/scaling.py`), and the optional prior transforms (high-cardinality categorical columns, structured missing values, coarse values, correlated column blocks, relabeled targets) are adapted from its tabular prior (`sdm/prior/tabular/transform`); see `NOTICE`.
- **TabPFN-TS** (Prior Labs): forecasting with a tabular model; `TabSilForecaster`'s time features are adapted from the Apache-2.0 `tabpfn-time-series` package (see `NOTICE`). The forecasting evaluation uses **fev** / **fev-bench** (AutoGluon) and the comparison results of fm-agent-bench.
- **Treatment effects**: the meta-learners of Künzel et al. (S/T/X) and Kennedy (DR), with EconML as the baseline. The benchmarks are IHDP (Hill 2011, in the 100-realization files of Shalit et al. 2017) and ACIC 2016 (Dorie et al. 2019, from causallib, CDLA-Sharing-1.0), with the ACIC split of CausalPFN (see `NOTICE`). The data is downloaded at run time.
- **Muon** optimizer, and the **nanoTabPFN speedrun** for the training speed options.

## License

Apache License 2.0. See `LICENSE` and `NOTICE`.
