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

The technical report describes the model, its training, what is taken from which published method, and the evaluation: [TabSil 1.5: Reproducing a Tabular Foundation Model from Published Methods](docs/tabsil-1-5-report.pdf) (PDF, 23 pages).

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

(tabsil ≥ 0.2.4) Above 200,000 training rows a classification member reads 50,000 rows instead of 200,000: as accurate on the 8 BeyondArena tables measured, and about 4 times faster. A `max_context_rows=<n>` of the caller applies above that many rows. The members' preprocessing runs in threads (`n_jobs`, the same values; at most the CPUs the process may use, and fewer members at once on very large contexts or test sets), and a table of up to 10,000,000 training rows is supported. At the 0.2.4 defaults, a 10M × 500 table took 163–164 s for fit and predict on one H100 with eight members and 77 s with one (`2026-12-inference-speed-r6-pr91`).

(tabsil ≥ 0.2.5) A sampled fit on a plain float32 array with only numeric features casts each member's selected rows to float64. On one RTX PRO 6000 with 134 GB of host RAM, fit on a synthetic 10M × 500 array and prediction on 1,000 rows took **110.62 s for regression and 110.35 s for binary classification** with eight members. One member took 12.74 s and 12.84 s respectively. The process host peak ranged from 24.45 to 31.25 GB across the four entries. The contexts used 50,000 feature rows per member. Run `2026-12-rtx-host-memory-rtx-retry` measured revision `732770f3876ba64ee1ad122b1fd254efd2d5ec29`.

On one H100, the same four splits peaked at 143.41–144.32 GB with 0.2.4 and 24.05–30.60 GB with the sampled cast. The two revisions produced identical prediction bytes in all four comparisons. With eight members, fit and predict took 96.14 s for regression and 95.74 s for binary classification at the measured revision (run `2026-12-rtx-host-memory-h100-verify`).

(tabsil ≥ 0.2.3) `text_features="tfidf"` replaces free-text columns by TF-IDF features; it is off by default. On BeyondArena's 16 datasets with text columns it lowers the error by a tenth (geometric mean ratio 0.895) and takes 2.7 times as long.

### Forecasting

(tabsil ≥ 0.1.2) Zero-shot, as TabPFN-TS: each time step is a row of time features (index, calendar, FFT-detected seasonality; no lags), and the quantiles come from the regressor. Each series is fit on its last 4,096 rows (`max_context_length`). On fev-bench the 1.5 weights score below the v1.2 weights (SQL Elo 1507 against 1583, [docs/task-results.md](docs/task-results.md#forecasting-fev-bench)), so from tabsil 0.2.3 `TabSilForecaster()` downloads the v1.2 weights; with 0.2.2 pass them as `TabSilForecaster("aiden-jeon/tabsil@v1.2")`. `TabSilForecaster("aiden-jeon/tabsil-1-5@v1.5")` uses the 1.5 weights. The forecasts of a series whose kept context has no negative value are clipped at 0 (`clip_nonnegative=False` turns it off; `eval.py --suite fev --no-clip-nonnegative`).

```python
from tabsil import TabSilForecaster

# context: one row per (item_id, timestamp) with a target column; other columns are covariates
fc = TabSilForecaster(device="cuda").fit(context)
pred = fc.predict(24)  # item_id, timestamp, predictions, "0.1" ... "0.9"
pred = fc.predict(future=future, quantile_levels=[0.05, 0.5, 0.95])  # known covariates in `future`
```

### Outlier detection

(tabsil ≥ 0.1.2) Without labels. From tabsil 0.2.5 the outlier score is a kNN distance in TabSil's own row representation, in the form ZEN gives it with TabPFN (arXiv 2610.06693): one member fitted on the rows with arbitrary labels, six views of the columns, 18 one-member fits per table whatever its width. On ADBench's 12 tables its mean AUROC is 0.769, against 0.665 for the chain-rule density (1st of the 12 methods by Elo, where the density was 9th), and on 6 held-out ADBench tables 0.815 against 0.759 (a difference those 6 alone do not resolve), in about a fiftieth of the time. It reads every column as a number (a category value never seen in a small table's rows can rank low), and a view reads at most 768 columns. `method="density"` gives the earlier score: a log density per row from column conditionals chained along 10 random column orders, as the official TabPFN extension does.

```python
from tabsil import TabSilUnsupervised

model = TabSilUnsupervised(device="cuda").fit(X_train)  # unlabeled rows: the context
scores = model.outlier_score(X_test)  # higher = more anomalous: kNN in the row representation
log_p = model.log_density(X_test)  # the chain-rule density; outlier_score(method="density") = -log_p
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

[TabArena](https://huggingface.co/spaces/TabArena/leaderboard) is 51 datasets (38 classification, 13 regression) evaluated on every split, 816 in all (3-fold cross-validation, repeated 10 times on the 17 smaller datasets and 3 times on the other 34); the leaderboard's default view ranks methods by Elo over these splits, RandomForest (default) at 1000.

**Official result.** TabArena's maintainers ran TabSil 1.5 (tabsil 0.2.2, the weights at the tag `v1.5`) with the leaderboard's protocol on all 816 splits (8-fold bagging with the refit, no failed or imputed split) and merged it as a verified entry ([autogluon/tabarena#770](https://github.com/autogluon/tabarena/pull/770), 2026-12-07). In their run TabSil 1.5 is 6th of the 115 models with 1893 Elo (+118/−70); by problem type it is 7th of 113 on binary classification (1846), 4th of 113 on multiclass (1999) and 5th of 111 on regression (2231). The v1 entry `TabSil` (tabsil 0.1.0, [autogluon/tabarena#753](https://github.com/autogluon/tabarena/pull/753)) stays on the leaderboard next to it, 17th with 1724 in the same run. Places are as read on 2026-12-07 from the maintainers' [result files](https://github.com/LennartPurucker/tabarena/tree/dc1931876dbcd46069153282de99ac1d50d508f2/runs/tabsil15_06122026). The public leaderboard adds TabSil 1.5 with its next update; on 2026-12-07 it still showed its state of 2026-12-03, with only the v1 entry. Shown: a hand-picked subset (the five models above TabSil 1.5, both TabPFN-3.5 entries, the v1 entry, TabPFN-3, TabICLv2, RandomForest).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/charts/tabarena-dark.svg">
    <img alt="Dot plot of TabArena Elo on all 816 splits with 95% confidence intervals for TabSil 1.5 and the compared methods, from the maintainers' run; the table below it has the numbers." src="assets/charts/tabarena-light.svg" width="840">
  </picture>
</p>

<details>
<summary>Table: Elo, improvability, fit and infer time</summary>

| Method | Place | Elo (+CI) | Improvability (%) | Fit (s/1K) | Infer (s/1K) |
| --- | --- | --- | --- | --- | --- |
| Causilo 1.5 (default) | 1 | 2029 (+174/−104) | 3.4 | 0.88 | 0.274 |
| LimiX-2-1016 (default) | 2 | 2006 (+140/−84) | 4.3 | 31.24 | 8.398 |
| Kumo-Tabular (default) | 3 | 1975 (+149/−93) | 5.2 | 2.39 | 0.253 |
| Kumo-Tabular-Medium (default) | 4 | 1910 (+98/−73) | 6.6 | 1.37 | 0.151 |
| Seldon (default) | 5 | 1908 (+148/−94) | 6.1 | 1.78 | 0.124 |
| **TabSil 1.5** | **6** | **1893** (+118/−70) | 6.7 | 2.78 | 0.214 |
| TabPFN-3.5 (default) | 7 | 1868 (+98/−61) | 8.2 | 1.84 | 0.473 |
| TabPFN-3.5-Fast (default) | 14 | 1778 (+87/−53) | 9.5 | 0.72 | 0.152 |
| TabSil (v1) | 17 | 1724 (+74/−53) | 9.7 | 1.89 | 0.637 |
| TabPFN-3 (default) | 20 | 1628 (+55/−46) | 12.2 | 1.29 | 0.382 |
| TabICLv2 (default) | 23 | 1566 (+51/−50) | 13.0 | 0.75 | 0.139 |
| RandomForest (default) | 108 | 1000 (+44/−52) | 28.2 | 0.43 | 0.054 |

</details>

#### Repository harness

The repository's harness (`training/scripts/eval.py --suite tabarena`) runs the same 816 splits, one fit per split without bagging, and computes Elo with TabArena's own method against the 98 public methods shipped with the pinned `tabarena` package (without the seven newest entrants) plus the checkpoint. It is on the leaderboard's scale but it is not the official protocol; it compares weights with each other under the same inference.

| Weights | Harness Elo, 816 splits | Classification | Regression | Official run, 816 splits |
| --- | --- | --- | --- | --- |
| **1.5** (tabsil 0.2.2) | **1874** (+123/−74) | 1854 | 2190 | 1893, 6th of 115 ([#770](https://github.com/autogluon/tabarena/pull/770)) |
| v1.2 (tabsil 0.2.1) | 1827 (+90/−66) | 1812 | 2106 | not submitted |
| v1 (`v1.1`) | 1759 (+80/−59) | 1748 | 2010 | the entry `TabSil` (v1, tabsil 0.1.0): 1724, 17th of 115 |

Over the 816 splits 1.5 has a lower error than v1.2 on 45 of the 51 datasets (geometric-mean error ratio 0.983, 95% CI 0.968 to 0.993), and v1.2 than v1 on 40 (0.973, 95% CI 0.938 to 0.992). The official run gives 1.5 19 Elo more than the harness; in it 1.5 has a lower error than the v1 entry on 48 of the 51 datasets.

### TabArena-Lite

TabArena-Lite is the first split of each dataset (51 splits), the leaderboard's quicker table. On split 0 of the maintainers' run ([#770](https://github.com/autogluon/tabarena/pull/770)), TabSil 1.5 is 6th of 115 models with 1921 Elo (+115/−73), and 1914 when the systems and API methods are ranked too; the Lite run submitted with that pull request (TabArena's official pipeline, 8-fold bagging) gave the same Elo, 1921 and 1914, and its raw results are in [aiden-jeon/tabsil-tabarena-lite](https://huggingface.co/datasets/aiden-jeon/tabsil-tabarena-lite/tree/4260244558bf9b5d290a0145adfc505d988d3591/tabsil-1-5). In the repository's harness the 1.5 weights score 1905 (+134/−86) (v1.2: 1861, v1: 1768), and 1927.0 when inserted into a refit of the Lite table of 2026-12-04 (TabArena's Elo method on the published per-dataset errors; the script is in [#54](https://github.com/Aiden-Jeon/tabsil/pull/54)). The v1 entry's official Lite result was 1755, 18th of 121 methods on the pool of 2026-11-25 ([#753](https://github.com/autogluon/tabarena/pull/753)).

### Other tasks

Zero-shot with the same 1.5 weights. The tables, protocols and comparison methods are in [docs/task-results.md](docs/task-results.md).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/charts/other-tasks-dark.svg">
    <img alt="Four small charts comparing TabSil with the baselines of each benchmark: forecasting (fev-bench), outlier detection (ADBench), treatment effects (IHDP, ACIC 2016) and imputation (OpenML, MCAR). The tables in docs/task-results.md have the numbers." src="assets/charts/other-tasks-light.svg" width="840">
  </picture>
</p>

### Other benchmarks

The 1.5 weights on the benchmarks that Causilo 1.5 and TabPFN-4 both report. BeyondArena runs in this repository's harness, as the harness numbers of TabArena above: one fit per split without bagging, here with the context capped at 200,000 training rows and one of the 2,000 splits filled with the RandomForest result. The others run with each benchmark's own protocol. The last column says where each result comes from. The RamanBench, STRABLE and MulTaBench rows were measured on 2026-12-04 and ranked with each benchmark's own code, TabSil added alone to the published results. ScoringBench's leaderboard is a ledger of submitted results: TabSil's (all 98 datasets) were merged into it ([ScoringBench#21](https://github.com/jonaslandsgesell/ScoringBench/pull/21), [ScoringBenchOutput#7](https://github.com/jonaslandsgesell/ScoringBenchOutput/pull/7), 2026-12-05), and its row is the ledger's own ranking (over 97 of the datasets), read on 2026-12-07 with 70 models. RamanBench ([#246](https://github.com/ml-lab-htw/RamanBench/pull/246), merged 2026-12-05) and STRABLE ([#153](https://github.com/gblayer/strable-leaderboard/pull/153), merged 2026-12-07) run submitted models themselves; their boards had no TabSil result on 2026-12-07, so those rows are this repository's runs. The MulTaBench submission ([#333](https://github.com/alanarazi7/MulTaBench/pull/333)) is open, and BeyondArena has no board result for TabSil. The tables, protocols and caveats are in [docs/benchmark-results.md](docs/benchmark-results.md).

| Benchmark | TabSil 1.5 | Place | TabPFN-3.5 | Best entry | Source |
| --- | --- | --- | --- | --- | --- |
| BeyondArena Core2K (142 datasets, 2,000 splits), repository harness | Elo 1297 (+48/−40) | 7th of 41 | 1372 | Kumo-Tabular 1426 | repository harness |
| RamanBench v1 (135 tasks on Raman spectra) | Elo 1436 (+30/−28) | 10th of 72 | 1404 | Kumo-Tabular 1519 | own run; board's run pending |
| STRABLE, TF-IDF board (108 tables with strings) | median score 0.804 | 2nd to 4th of 18 | 0.790 | Kumo-Tabular 0.807 | own run; board's run pending |
| MulTaBench text, Frozen-S (40 tables) | Elo 1602 | 10th of 25 | 1630 | Causilo 1.5 1822 | own run; submission open |
| MulTaBench image, Frozen-S (40 tables) | Elo 1743 | 6th of 25 | 1739 | Causilo 1.5 1873 | own run; submission open |
| ScoringBench (98 datasets, CRPS) | mean rank 16.2 | 12th of 70 | 13.0 | TabPFN-4 Thinking (API) 3.3 | leaderboard ledger, 2026-12-07 |

On BeyondArena TabSil is 4th to 6th on random splits and on tables of up to medium size, and far behind on temporal splits (26th), large tables (23rd of 35), text and high-cardinality columns: it was trained on tables of at most 10,240 rows and 100 features. These are the numbers of tabsil 0.2.2. With the large-table default of tabsil 0.2.3 the Elo is 1312 on all splits and 913 on large tables ([docs/benchmark-results.md](docs/benchmark-results.md#beyondarena-core2k)).

More results (per-problem-type Elo, the stage-1 checkpoint, the training recipe) are on the [model card](https://huggingface.co/aiden-jeon/tabsil-1-5); the AMLB numbers of the v1 weights are on the [earlier card](https://huggingface.co/aiden-jeon/tabsil).

## Training and evaluation

From a clone:

```bash
git clone https://github.com/Aiden-Jeon/tabsil
cd tabsil
uv sync --all-packages            # tabsil + tabsil-train + dev tools
```

TabSil is trained on synthetic tables from the TabICLv2 graph SCM prior, in the TabICLv2 three-stage curriculum. `training/scripts/eval.py` runs AMLB, TabArena-Lite, BeyondArena and the task suites. Its arena suites fit each split once without bagging, a quick check whose Elo is not the official one; the official result above comes from TabArena's own `TabSil` model, run by its maintainers ([autogluon/tabarena#770](https://github.com/autogluon/tabarena/pull/770)). The stage table, the training and evaluation commands, the job specs and the other environments are in [`training/README.md`](training/README.md).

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
