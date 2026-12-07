# TabSil 1.5: A Prior-Fitted Network for Tabular Classification and Regression

Technical report, December 2026.

## Abstract

TabSil 1.5 is a tabular foundation model: one prior-fitted transformer of 222 million parameters that predicts the test rows of a table from its training rows in a single forward pass, for classification and for regression, with no gradient step on the user's data. It is trained only on synthetic tables of at most 10,240 rows (about 3,860 H100-hours). In our evaluation harness it reaches an Elo of 1874 on the 816 splits of TabArena, between the fifth and sixth entries of the public leaderboard, and 1297 on BeyondArena, seventh of 41 methods. It is weakest on tables above 100,000 rows. This report specifies the model and analyses its behaviour beyond the trained context length. Regression loses accuracy on long contexts, and the cause is the attention temperature, which grows with the logarithm of the context length. At 200,000 context rows the regression error is 9.5% higher than at 50,000, and the temperature of 200,000 rows on an unchanged 50,000-row context raises it by 18%. Capping the row count that the temperature reads removes the loss without training, up to a million rows. Two thousand further training steps on longer tables remove it as well, by another route, and only up to a few times their length. Removing the loss makes long contexts safe, not better: once each ensemble member reads its own 50,000 rows, four times as many rows per member change nothing in regression. The appendix gives the full specification and a component-by-component comparison with contemporary tabular foundation models.

## 1. Introduction

Tabular foundation models replace per-dataset training by in-context learning. A network is trained once on synthetic tables drawn from a prior over data-generating processes. At use it reads the training rows of a new table as context and predicts the test rows in one forward pass [1, 2, 3, 4]. On tables of moderate size these models now lead the public benchmarks: the BeyondArena study finds that "current open-source tabular foundation models are competitive or excel on datasets up to 100k rows, while traditional tree-based and deep learning models still dominate on grouped or large data" [11].

TabSil is an open model of this family. It combines published designs: the cell encoder, the in-context stage and the retrieval decoder of TabPFN-3.5 [2]; the interleaved column and row stages, the log-scaled attention temperatures and the quantile regression head of Kumo-Tabular [4]; and the synthetic prior, the curriculum and the query gate of TabICLv2 [3]. It is not a checkpoint of any of them and contains none of their weights. One set of weights serves classification and regression. The 1.5 weights, the subject of this report, are released on the Hugging Face Hub (`aiden-jeon/tabsil-1-5`, tag `v1.5`) with the `tabsil` package under the Apache-2.0 license.

The model is used on tables far longer than those it was trained on: no training table has more than 8,293 context rows, and its weakest results are on tables above 100,000 rows. What happens between these lengths is the main question of this report, which has three parts.

1. **A specification** (sections 3 and 4, appendices A and B). The model, its prior, its training and its inference are written down from the code. Quantities that only the trained weights contain are read from the weight files: the parameters per stage, the learned attention temperatures of all 438 heads, and the geometry of the regression target's code.
2. **An evaluation** (section 5, appendix C). TabArena on every split, BeyondArena, five further benchmarks and four other tasks, with the ablations along which the weights were developed.
3. **An analysis of the context length** (section 6, appendix E). Why regression gets worse on long contexts while classification improves, tested with inference-only experiments whose decision rules were fixed before they ran.

Appendix D compares TabSil with TabPFN-3 and 3.5, TabICLv2, Kumo-Tabular, Mitra-v2, LimiX-2, Causilo and, for forecasting, TabPFN-TS and Chronos-2 on nine design axes, from the sections of their papers that we read.

The main findings:

- TabSil 1.5 is among the first six methods on TabArena in our harness and seventh of 41 on BeyondArena, and regression is its stronger task. Its weaknesses are large tables, forecasting and grouped splits (section 5).
- The loss of regression accuracy on long contexts has one cause: the attention temperature, which is proportional to the logarithm of the context length and keeps rising beyond the lengths of training. The temperature of 200,000 rows on an unchanged 50,000-row context raises the error by 18% (section 6.4).
- Two remedies remove the loss. Capping the row count that the temperature reads needs no training. A short training stage on longer tables works by another route, and only up to a few times its length (section 6.5).
- Both make long contexts safe, not better. With a context per ensemble member, the setting used for large tables, four times the rows per member add nothing to regression. The remaining gap on large tables is not in the context length (section 6.6).

## 2. Related work

**Prior-fitted networks for tables.** TabPFN-3 [1] encodes the cells of three columns into one token, summarizes each column with inducing points, forms row vectors and predicts with an in-context stage. TabPFN-3.5 [2] adds learned Fourier features and in-context ranks to the cell encoder and trains one checkpoint for classification and regression. TabICLv2 [3] contributes a graph-based prior, a three-stage curriculum from 1,024-row to 60,000-row tables, a query-aware scaling of the attention (QASSMax) and a regression head of 999 quantiles. Kumo-Tabular [4] alternates column and row attention instead of running them in sequence, which its ablation calls "the most significant architectural improvement". Mitra-v2 [5], LimiX-2 [6], Causilo [7] and TabFM [8] are further models of the family. TabAbax [9] reports that "improved prior alone yields +228 Elo for regression", and InducedTFMs [10] replace the quadratic row attention by induced attention. What is specific to TabSil is the combination, trained as one model for two tasks. Appendix D compares it with these models axis by axis. Three differences matter below. Its longest training context is 8,293 rows, against 48,000 for TabICLv2 and Kumo-Tabular [3, 4]. Its prior has no table whose test rows lie beyond the context in time or in another group, which TabPFN-3 and 3.5 train on [1, 2]. And like Kumo-Tabular it needs the cell state of the whole context between its interleaved blocks, where the TabPFN-3 line and TabICLv2 can summarize a column from that column alone.

**Attention and the length of the context.** A softmax over $n$ keys spreads its mass as $n$ grows, and these models counter it by scaling the logits with $\log n$: a learned scale per head (SSMax), small networks of $\log n$ and of the query (QASSMax [3], used in [1]), and bounded variants [6, 7]. Mitra-v2 tried such a scaling and dropped it [5]. TabSil's form is the plainest: exactly proportional to $\log n$, with no constant term and no bound. For language models, a study of zero-shot context extension reports that "calibrating one temperature per model and length" repairs an "8–15%" miscalibration at 3.7 times the trained length [14]. None of the tabular reports we read gives the regression error against the context length beyond the trained length. Section 6 does so for TabSil.

**Benchmarks.** TabArena ranks methods by Elo over 51 datasets on 816 splits. BeyondArena [11] adds temporal and grouped splits, text and high-cardinality columns and tables of up to a million rows, and finds that more than 100,000 training rows and grouped splits are the two properties that significantly worsen the best foundation model's rank.

**Other uses of a pretrained model.** TabSil's forecaster follows TabPFN-TS [12], which casts forecasting as regression on features of time; Chronos-2 [13] is a time-series model that shares information across the series of a group (appendix D.9). Test-time methods train a small share of the parameters or an input adapter on the table at hand [15, 16]. TabSil 1.5 does none of this: its `fit` runs no gradient step.

## 3. Model

One network serves classification and regression; only the target encoders, a pre-head MLP and the output layer are per task. Appendix A gives every component with the function that implements it.

### 3.1 Setting

A table is $n$ training rows with features and a target, the context, and $m$ test rows whose targets are hidden. TabSil is a prior-fitted network. Training draws tables from a prior over data-generating processes, splits each into context and query rows, and minimizes a proper loss of the query targets given the context. The minimizer is the conditional distribution of the hidden target given the query's features and the context, under the distribution of training tables: class probabilities for the cross-entropy, and the quantiles $F^{-1}(k/1000)$, $k = 1, \dots, 999$, for the pinball loss. Outside the tables the prior can produce, the loss constrains nothing. Two facts about the training distribution matter throughout: no training table has more than 8,293 context rows, and every split is random, so no table has test rows that lie beyond the training rows in time or in a group.

### 3.2 Architecture

**Cell encoder.** Each cell is described by its value standardized with the training rows of its column, $z$, and by its rank among them, $u$ between 0 and 1. The token of feature $j$ holds the cells of columns $j$, $j+1$ and $j+3$. 32 learned Fourier frequencies of $z$ and four harmonics of $u$ are mapped linearly to a token of width $E = 256$. In the training rows the target is added to every cell token.

**Interleaved column and row blocks.** A column block summarizes the training rows of each column with $K = 256$ learned inducing points, and every cell of the column, training or test, then reads that summary. A row block is a self-attention over the tokens of one row: its features and $S = 4$ CLS tokens. Six column blocks and six row blocks alternate. So from the second pair on, the summary of a column depends on every column of every training row, and the cell state of the whole context, $n \times c \times E$ numbers for $c$ columns, has to exist between block pairs.

**Row ICL.** The CLS tokens of a row are concatenated to a row vector of width $D = 1{,}024$, and the training rows get a second embedding of their target. In $L = 24$ layers with 16 heads, a training row attends to all training rows and a test row to the training rows only. Test rows never read each other. This stage holds 90.9% of the model's 221,548,733 parameters.

**Outputs.** For classification, a retrieval decoder attends from the test row to the training rows with 6 heads and returns the attention-weighted class frequencies,

$$
p_{c} = \frac{1}{6} \sum_{h=1}^{6} \sum_{i=1}^{n} w^h_{i} \mathbf{1}[y_i = c]
$$

It has no parameter per class, and its output is a convex combination of the training labels for every $n$. For regression, one linear layer maps the test row's final vector to 999 values, trained with the pinball loss at the levels $k/1000$. Inference sorts them and reads them as a distribution (section 4).

### 3.3 Attention temperature

In the column summaries, the row blocks and the row ICL, the query and the key of a head of width $d = 64$ are normalized to $\lVert q \rVert = \lVert k \rVert = \sqrt d$, and the query is multiplied by $a_h \log n$, with one learned scalar $a_h$ per head and $n$ the number of keys. The logit of key $i$ is then

$$
s_i = \tau \cos(q, k_i), \qquad \tau = a_h \sqrt d \log n = \gamma_h \log n
$$

so $e^{s_i} = n^{\gamma_h \cos(q, k_i)}$: a key's unnormalized weight is a power of the number of keys. The retrieval decoder scales its query by $a_h \log n$ too. The number of context rows enters the parametrization explicitly in this one place, in the column summaries, the row ICL and the decoder. Everything else sees it only through the set of keys.

The learned values, read from the weight file, have a mean $a_h$ of 0.198 over the 384 heads of the row ICL ($\gamma_h = 1.58$) and of 0.299 in the column summaries. The first row ICL layer is far lower (0.056). Stage 2 of the training moved no $a_h$ by more than 0.020, and the stage-3 trial of section 4 none by more than 0.0014.

## 4. Training and inference

**Prior.** Tables come from the graph-based generator of TabICLv2 [3]: a random DAG with random node functions, converted to numeric and categorical columns. Classification tables have up to 10 classes. Tables whose target cannot be predicted are drawn again. A regression target is clipped at 4 standard deviations and standardized. In 30% of the tables cells are erased at random, and stage 2 adds high-cardinality categorical columns and value-dependent missingness. Rows are independent given the process, and the context is a random subset of the rows. The prior has no notion of time or of groups, no target beyond 4 standard deviations, and no table drawn from real data.

**Curriculum.** A step is 256 tables of one task, and the tasks alternate.

| Stage | Steps | Rows per table | Longest context | Tables per task | H100-hours |
|---|---|---|---|---|---|
| 1 | 500,000 | 1,024 | 921 rows | 64 million | 2,785 |
| 2 | 40,000 | 400 to 10,240 | 8,293 | 5.1 million | 1,071 |
| 3 (trial, not released) | 2,000 | 400 to 60,000 | 48,600 | 0.26 million | 334 |

The loss is the cross-entropy of the decoder's output or the mean pinball loss of the 999 quantiles. The optimizer is Muon with a decoupled weight decay of 0.01 on every parameter, so the temperatures $a_h$ are decayed toward 0 like every other parameter. Training runs in bf16. The stage-3 trial left TabArena level (section 5) and was not adopted. Its end weights are kept, unpublished, and section 6 reads them again.

**Inference.** An ensemble of 8 members reads the table, each with its own column order and one of four numeric transforms. For classification the members' probabilities are averaged. For regression the target is standardized with the training rows, each member's sorted quantiles become probabilities of 5,000 buckets, and the prediction is the mean, which stays within the range of the training targets. Two options for large tables were added after the release and are off by default: `max_context_rows` caps a member's context, and `context_sampling="per_member"` gives each member its own rows instead of one shared subsample.

**Cost.** Two things bind on large tables (appendices B.3 and D.2). The row ICL is quadratic in the context, 0.24 ns per pair of rows on an H100: 300 s per member at a million rows, 40 minutes for the 8 members. And the cell state of the context is 157.9 GB for 200,000 rows of 771 columns. Above 16 GiB it is kept on the host and copied in and out for every block pair, so for wide tables memory binds before time.

## 5. Results

All results are for the released weights with the default inference: 8 members, no tuning, one fit per split. They are the project's evaluation records, given in full in appendix C. Elo is computed with each benchmark's method against the public results shipped with the `tabarena` package: 99 methods for TabArena and 41 for BeyondArena. These are harness numbers, not leaderboard entries: the official protocols bag every model, and on BeyondArena the harness caps the context at 200,000 rows. Two settings of TabSil are compared on the same splits by the ratio of their errors: per dataset the ratio of the split-mean errors, and over datasets the geometric mean $G$ with a 95% bootstrap interval. $G$ below 1 means the first setting is better.

| Benchmark, subset | TabSil 1.5 | Place | TabPFN-3.5 |
|---|---|---|---|
| **TabArena, 816 splits** | **1874** (+123/−74) | 4th of 99 | 1856 |
| **BeyondArena, 2,000 splits** | **1297** (+48/−40) | 7th of 41 | 1372 |
| Random splits | 1453 | 4th | 1499 |
| Temporal splits | 920 | 26th | 1173 |
| Grouped splits | 1120 | 19th | 1158 |
| Medium tables | 1388 | 4th | 1456 |
| Large tables | 820 | 23rd of 35 | 1166 |
| Text columns | 1102 | 20th | 1454 |
| High-cardinality columns | 1052 | 16th | 1280 |

**TabArena.** In the harness's pool TabSil 1.5 stands between Kumo-Tabular-Medium (1895) and TabPFN-3.5 (1856). Against the public leaderboard of 2026-12-03 its Elo lies between Seldon (1908, 5th) and TabPFN-3.5 (1868, 6th). Regression is the stronger task: 2190 against 1854 for classification. The earlier weights read 1827 (v1.2) and 1759 (v1).

**BeyondArena.** Kumo-Tabular leads the pool (1426), and RealMLP (tuned + ensembled) leads the large tables (1273). TabSil is 4th to 6th on random splits and on tables up to medium size, and far behind on temporal splits, on tables above 100,000 rows, and on text and high-cardinality columns. Two of these gaps are the large-table gap seen from another side. Without text columns, TabSil's error over TabPFN-3.5's on temporal splits is 1.006 below 100,000 training rows and 1.078 above; on tables with high-cardinality columns it is 1.001 and 1.048. The text gap is mostly the harness's input: TabSil read text columns as categorical codes, while every compared method read the text embeddings of the benchmark's pipeline. With TF-IDF features of its own the error on the 16 text tables falls by 10.5%. The grouped-split values are not like for like either: TabSil, run as an external system, read each dataset's group column, whose test values never occur in the context, while the benchmark's shared preprocessing drops that column for the methods it prepares (appendix C.3).

**Other benchmarks and tasks** (appendices C.4 and C.5). The model is 10th of 72 on RamanBench and 11th of 69 on ScoringBench. Zero-shot forecasting is the weak task: 5th of 10 on a 10-task suite of fev-bench, and behind the earlier v1.2 weights.

**Training length.** On TabArena both stages contributed, and a third did not.

| Change | Read on | $G$ (95% interval) | Better |
|---|---|---|---|
| Stage 1: 500,000 steps against 250,000 | TabArena 3-split, context capped at 1,024 rows | 0.986 (0.975 to 0.994) | 37 of 51 |
| Stage 2: 40,000 steps against 10,000, with the longer stage 1 | TabArena, every split | 0.983 (0.968 to 0.993) | 45 of 51 |
| Stage 3: 2,000 steps on tables of up to 60,000 rows | TabArena, every split | 0.9995 (0.998 to 1.000) | 25 of 51 |

What stage 2 buys shows against the stage-1 weights, which saw tables of 1,024 rows only. On TabArena's datasets with fewer than 2,000 training rows the two are level. Above 10,000 rows the error of the stage-1 weights is 1.36 times that of 1.5, and 1.86 times in regression. Beyond its trained length the model loses accuracy, most of all in regression.

**Large tables.** BeyondArena has 22 datasets with at least 100,000 training rows. With one random context shared by the 8 members, their error against a 200,000-row context depends on the task.

| Task | Datasets | 10,000 rows | 50,000 rows |
|---|---|---|---|
| Regression | 9 | 0.945 (0.890 to 0.992) | 0.939 (0.893 to 0.973) |
| Binary classification | 11 | 1.146 (1.070 to 1.257) | 1.030 (0.991 to 1.086) |
| Grouped splits, both tasks | 3 | 0.897 | 0.923 |

Classification keeps gaining from rows up to 200,000: at 10,000 rows it is worse on 11 of 11 datasets. Regression does not: it is best near 50,000 rows, better there than at 200,000 on 9 of 9 datasets, and 6% worse at 200,000. A context per member recovers part of the large-table gap at no cost. At 50,000 rows it is better than the shared context on 22 of 22 datasets ($G$ 0.979), and with 50,000 rows for regression and 200,000 for classification the error on the 22 datasets falls by 3.4% against the default. TabSil's error over TabPFN-3.5's on these datasets is then 1.040, from 1.077 with the default. Section 6 asks why regression loses on long contexts, and whether removing that loss closes the rest.

## 6. The context length and the attention temperature

This section derives what the temperature of section 3.3 does as the context grows, states the hypothesis that it causes the loss of regression accuracy, and tests it with inference-only experiments on existing weights. Appendix E gives the derivations, every arm with its results per dataset, and the decision rule of each experiment.

### 6.1 What the temperature does as the context grows

Write $c_i = \cos(q, k_i)$. By section 3.3 the weight of key $i$ before normalization is $n^{\gamma_h c_i}$.

**Dilution.** Let $k$ keys be relevant with cosine $c_r$ and the other $n - k$ have cosine $c_0$, with gap $\Delta = c_r - c_0$. The attention mass on the relevant keys is

$$
m(n) = \frac{1}{1 + \frac{n - k}{k} n^{-\gamma_h \Delta}}
$$

For a fixed $k$ it tends to 1 if $\gamma_h \Delta > 1$ and to 0 if $\gamma_h \Delta < 1$. With a temperature that does not grow with $n$ it tends to 0 for every gap. This is the dilution that the factor $\log n$ exists to prevent. With the learned values, the mean head of the row ICL keeps a fixed set of keys if the gap exceeds 0.63. The mean head of the first layer never does: it would need a gap of 2.2, and a gap is at most 2. That layer averages over the context whatever its length.

**Sharpening.** If the rows near a query are a share $\rho$ of the context, as they are when rows are drawn independently, then $k = \rho n$ and

$$
m(n) = \frac{1}{1 + \frac{1 - \rho}{\rho} n^{-\gamma_h \Delta}} \to 1 \quad \text{for every } \gamma_h \Delta > 0
$$

For $\rho = 1\%$ and $\gamma_h \Delta = 0.3$ the mass is 0.07 at 1,000 keys, 0.13 at 8,293, 0.28 at 200,000 and 0.39 at a million. A temperature proportional to $\log n$ makes every head with a positive $a_h$ more selective as the context grows, without limit, also where no dilution threatened.

**How many keys remain.** The effective number of keys of a head is $n_{\text{eff}} = (\sum_i w_i)^2 / \sum_i w_i^2$. Two toy models bracket how it grows with the context. If the cosines of the keys were independent Gaussian scores, the share $n_{\text{eff}}/n$ would fall faster than any power of $n$, and beyond a critical length a handful of keys would carry the sum whatever $n$ is. If the keys lie on a manifold of dimension $p$ with the query on it, the kernel $e^{\tau \cos}$ has width $\tau^{-1/2}$ and $n_{\text{eff}} \propto n \tau^{-p/2}$: it grows almost in proportion to $n$, and nothing freezes. Which of the two a head resembles is an empirical matter (section 6.4).

**Two readouts.** The classification output is a convex combination of the context's labels (section 3.2). If the attention is sharper than it was in training, the estimate is that of fewer neighbours: more variance, but still a nearest-neighbour estimate, and more rows put nearer neighbours within reach. The regression output is a linear map of the test row's final vector, fitted to the vectors that contexts of at most 8,293 rows produce. A shift in the sharpness of 24 layers shifts those vectors, and the head extrapolates. So the same shift should cost regression more than classification.

### 6.2 Hypotheses

The trained range of $\log n$ ends at 9.02, for 8,293 rows. At 50,000 rows every temperature is 1.20 times its largest trained value, at 200,000 rows 1.35 times and at a million 1.53 times. For the weights of the stage-3 trial, trained to 48,600 context rows, the factors are 1.00, 1.13 and 1.28.

- **H1, the temperature beyond its trained range.** There the attention is sharper than anything the rest of the network was trained with, and the regression readout pays for it. The development records pointed this way (appendix E.5). For earlier weights trained on 1,024-row tables, a context capped at that length improved regression (0.873) and worsened classification (1.357). And longer training made regression better on tables of at most 1,100 rows (0.96) and worse on tables above 2,500 rows (1.68).
- **H2, precision.** bf16 rounding in an attention over 200,000 keys.
- **H3, the code path.** At 200,000 rows the wider tables keep the cell state on the host, and the larger attentions may run on another kernel.
- **H4, one temperature for two tasks.** Regression might want softer attention than classification at every length.
- **H5, distribution shift.** On temporal and grouped splits the test rows differ from the training rows, and sharper attention fits the training rows more closely. Against it from the start: the two random-split tables also prefer 50,000 rows.

**An identity that separates the temperature from the rows.** If every context row appears $k$ times, every softmax over the context has each key $k$ times, and the copies of row $i$ together get the weight

$$
\frac{k e^{s_i}}{\sum_j k e^{s_j}} = \frac{e^{s_i}}{\sum_j e^{s_j}}
$$

of the row taken once. So every attention output over the context is unchanged, and the cell statistics (mean, standard deviation, ranks) do not change under repetition either. The one thing that changes is the number of keys that the temperature reads, $kn$ instead of $n$. A context of $n$ rows with the temperature of $kn$ keys is therefore exactly a context of $n$ rows repeated $k$ times: the information of $n$ rows at the sharpness of $kn$.

### 6.3 Experiments

Every experiment is inference with existing weights; nothing is trained. The expectation and the decision rule of each were written into the repository before it ran (appendix E.8). The first experiments use five of BeyondArena's nine large regression datasets (7 splits): two with temporal splits (`rossmann_store_sales`, `climate_model_weather_forecasting_1m`), one grouped (`electric_motor_temperature_prediction`) and two random (`mercari_price_suggestion_1m`, `allstate_claims_severity`). Each run uses one H100, seed 0 and one random context shared by the 8 members, so an arm draws the same context rows and the same member seeds as its reference and differs only in what it changes.

The error is the RMSE, and the unit is $G$ over the five datasets against the control, the 1.5 weights at 200,000 rows. A 50,000-row context reads 0.913, so the 200,000-row context is 9.5% worse. The recovery of an arm at 200,000 rows is $\ln G_{\mathrm{arm}} / \ln 0.913$: 1 means that it is as good as 50,000 rows, 0 that it changes nothing. A reseed moves $G$ by 0.8%, and a change is read as an effect above 1%. The arms rescale or cap the key count that the temperatures of a group of attentions read, and a probe records the effective number of keys of every head (the diagnostic flags of `training/scripts/eval.py`). In all, 27 runs took 16.0 H100-hours, and no split failed.

| Arm | Context | All five | Ungrouped | Grouped |
|---|---|---|---|---|
| A shorter context | 50,000 | 0.913 | 0.918 | 0.895 |
| A shorter context | 10,000 | 0.918 | 0.959 | 0.767 |
| (b) The temperatures of 200,000 rows | 50,000 | 1.080 | 1.109 | 0.972 |
| (a3) Cap at 8,293 keys in both attentions | 200,000 | **0.9036** | 0.928 | 0.813 |
| (a1) Cap at 8,293 keys in the row ICL only | 200,000 | 1.031 | 1.080 | 0.857 |
| (a2) Cap at 8,293 keys in the column summaries only | 200,000 | 1.181 | 1.202 | 1.104 |
| Cap at 20,000 keys in both | 200,000 | 0.9044 | 0.912 | 0.877 |
| Cap at 50,000 keys in both | 200,000 | 0.9070 | 0.906 | 0.910 |
| (c) The stage-3 weights | 200,000 | **0.9145** | 0.897 | 0.988 |
| The stage-3 weights | 50,000 | 0.920 | 0.919 | 0.922 |

### 6.4 The cause

**The temperature alone reproduces the loss, and more.** Arm (b) gives the unchanged 50,000-row context the temperatures of 200,000 rows, by the identity of section 6.2. Its error is 1.182 times that of the 50,000-row context (interval 1.116 to 1.248), worse on 5 of 5 datasets. The loss at 200,000 rows is 9.5%, so the temperature's share is 1.8 times the net loss. The rest is the rows: at the same temperature, 200,000 rows are 7.4% better than 50,000. H1 is confirmed for regression.

**The alternatives.** Arms (a3) and (c) run through the control's code path in the control's precision and show no loss, which closes H2 and H3. Inside the trained range the learned temperatures are where regression wants them: at 10,000 rows, every $a_h$ times 0.8 gives $G$ 1.074 and times 1.25 gives 1.273. H4 is refuted. The two arms also bracket the sensitivity: a temperature 25% above the trained one costs 27%, and one 20% below it costs 7%. H5 shows on the large grouped tables and comes on top of H1 (section 6.7).

**What the attention does.** The probe measures the effective number of keys of every head of the row ICL, for 64 test rows.

| Row ICL layers | 10,000 rows | 50,000 | 200,000 | 200,000, capped (a3) | 50,000, arm (b) | 200,000, stage 3 |
|---|---|---|---|---|---|---|
| 0 | 0.94 | 0.92 | 0.91 | 0.94 | 0.91 | 0.913 |
| 1 to 5 | 0.62 | 0.53 | 0.48 | 0.61 | 0.47 | 0.481 |
| 6 to 11 | 0.29 | 0.22 | 0.16 | 0.34 | 0.17 | 0.158 |
| 12 to 17 | 0.22 | 0.13 | 0.079 | 0.22 | 0.092 | 0.077 |
| 18 to 23 | 0.22 | 0.17 | 0.12 | 0.23 | 0.19 | 0.127 |

The first layer averages over the context, as its temperatures said it would. In the layers after it, the share of the context that a head attends to is set by the temperature, not by the rows: arm (b) has the shares of 200,000 rows in the first 18 layers, and 200,000 rows with the cap have those of 10,000. Nothing freezes: in layers 12 to 17 the median head attends to 2,169, 6,563 and 15,738 keys at the three lengths. The toy model of independent scores is wrong for this network, and the manifold model fits the middle layers with a dimension of 6 to 8.5. So the loss is not a shortage of keys. What moves is the share, and the regression readout is that sensitive to it: in arm (b) a drop from 0.13 to 0.09 costs 18%.

### 6.5 Two remedies

**A cap, without training.** Arm (a3) holds the key count that the temperatures read at the trained maximum of 8,293, in the row ICL and the column summaries, while the model still reads all 200,000 rows. $G$ is 0.9036 (interval 0.836 to 0.977), 5 of 5 better, a recovery of 1.12. The two attentions must be capped together. With the row ICL alone capped (a1), `rossmann_store_sales` is 53% worse than the control. With the column summaries alone capped (a2), every dataset is worse. What breaks is the combination that no training table contains: column summaries at the temperature of one length feeding a row ICL at that of another. Caps at 20,000 and 50,000 keys equal the first within 0.4% over the five datasets. A higher cap is better for the ungrouped tables and worse for the grouped one, and the value matters little: chosen per table on the test error, an upper bound for any calibration, the best of the three caps gives 0.886 against 0.904 for the best common cap, nearly all of it on the grouped table. At 50,000 keys the ungrouped tables are 1.3% better than with a 50,000-row context: that is what four times the rows are worth at the same temperature. Over all nine large regression datasets the cap at 8,293 keys is level with a 50,000-row context (0.936 against 0.939).

**Training on longer tables, by another route.** The weights of the stage-3 trial read 0.9145 at 200,000 rows (interval 0.836 to 0.973), a recovery of 0.985, and the loss is already gone at the trial's step 1,000 (0.9175). At 50,000 rows they are level with 1.5 (1.007), which is why the trial showed nothing on TabArena. Their $a_h$ differ from those of 1.5 by at most 0.0014, and the probe finds the same attention shares in both sets of weights. So stage 3 did not soften the attention. It changed what the network does with attention this sharp. The loss returns one level up: at 500,000 rows, 1.22 times their trained $\log n$, `rossmann_store_sales` is 1.162 against their own 200,000-row result. A cap at their trained maximum of 48,600 keys brings it back to 1.022. A stage buys contexts up to a few times its own length and no further. The cap is the general device: each set of weights is capped at a length it was trained to.

### 6.6 What removing the loss is worth

**More rows under the cap.** With the cap at 50,000 keys the released weights read 500,000 rows and all rows of a table, up to a million, without the loss: `rossmann_store_sales` 0.992 and 0.986, `mercari_price_suggestion_1m` 0.996 and 0.995 of their 200,000-row values. The rows beyond 200,000 add 0.5% to 1.4%, inside what one dataset resolves. One split of a million rows takes 2,537 s for the 8 members.

**The cap as a setting.** The setting for large tables is a context of 50,000 rows per member (section 5). Against it, a context of 200,000 rows per member with the cap at 50,000 keys gives $G$ 1.004 (interval 0.998 to 1.013) on the nine large regression datasets. The eight ungrouped tables are level (1.000), the grouped one is 3.8% worse, and the long context takes 3.5 times the time. The 8 members of the short setting already read 400,000 distinct rows between them. The 1.3% that the cap gained over a short context when all members shared one context does not carry over.

So removing the loss makes a long context safe, and it does not make it better. The gap that remains on large tables, an error 1.040 times TabPFN-3.5's on the 22 datasets, is not in the context length.

| Experiment, against its reference | Datasets | Error ratio |
|---|---|---|
| Cap at 8,293 keys, against no cap | 9 large regression | 0.936 (0.889 to 0.980) |
| Cap at 50,000 keys: 500,000 rows against 200,000 | rossmann, mercari | 0.992, 0.996 |
| Cap at 50,000 keys: all rows against 200,000 | rossmann, mercari | 0.986, 0.995 |
| Stage-3 weights: 500,000 rows against 200,000 | rossmann | 1.162 |
| The same with a cap at 48,600 keys | rossmann | 1.022 |
| A context per member: 200,000 rows with the cap at 50,000 keys, against 50,000 rows | 9 large regression | 1.004 (0.998 to 1.013) |
| Stage-3 weights, against the 1.5 weights | 6 large classification | 0.9902 (0.982 to 0.997) |
| Cap at 8,293 keys with the decoder, against no cap | 6 large classification | 1.008 (0.961 to 1.057) |
| The same on TabArena's datasets above 8,293 rows | 6 regression | 1.0103 (1.003 to 1.018) |
| The same on TabArena's datasets above 8,293 rows | 11 classification | 1.0704 (1.026 to 1.129) |
| Every temperature times 0.8, against the control | 14 smaller grouped | 0.968 (0.889 to 1.028) |

### 6.7 Scope

**Classification needs the growing temperature.** On six large classification datasets (10 splits) at 200,000 rows, the stage-3 weights gain about 1%, on 6 of 6 tables. The cap at 8,293 keys, here also in the decoder, is level on average, and the average is two opposite effects: the two grouped tables gain 7% and the four others lose 5%. On TabArena's 17 datasets with more training rows than the cap, the cap costs regression 1% and classification 7% ($G$ 1.0103 and 1.0704), and the loss grows with the table's rows. On these tables, of at most 35,960 training rows for regression, the temperatures above the trained range are the better ones. So the loss on long regression contexts is not the extrapolation as such. It begins near 1.2 times the trained $\log n$, and below that the growth of the temperature with $n$ still helps. Two points stand behind that factor: the stage-1 weights are level with 1.5 up to about 2,500 rows, 1.15 times their trained $\log n$, and the 1.5 weights are best near 50,000 rows, 1.20 times theirs. A cap is therefore for regression only and belongs near 50,000 keys, which changes no TabArena table.

**Grouped tables.** The three grouped tables among the 22 large datasets prefer softer attention than they get, in both tasks: the regression table is best at the lowest cap, and the two classification tables gain from the cap that costs the others 5%. This was found after the fact on three tables, and an experiment on tables that played no part in the finding does not confirm it as a property of grouped tables in general. On BeyondArena's fourteen grouped datasets below 100,000 training rows, every temperature times 0.8 gives an interval that includes 1, with one dataset carrying the mean and the other thirteen level. Softer attention helps large grouped tables, not grouped tables as such. All of this is measured on the input that TabSil had in the harness, with the group column among the features (appendix C.3).

## 7. Limitations

**Of the model.** It never saw real data in training. Its prior has no table whose test rows lie beyond the context in time or in another group, no target beyond 4 standard deviations, and no table longer than 10,240 rows or wider than 100 features. On large tables the row attention is quadratic and the interleaved layout needs the cell state of the whole context (section 4); with its defaults the model is 23rd of 35 on BeyondArena's large tables. The forecaster is 5th of 10 on a 10-task suite: a regression on features of time cannot use the memory of the residual, and the prior never asks for a prediction beyond the context's range (appendix D.9). The code of a regression target saturates beyond a few standard deviations, and predictions stay within the range of the context's targets (appendices A.7 and D.4). The model has no text encoder. The recipe was run once, with one seed.

**Of this report.** The numbers of section 5 come from the repository's harness and are not leaderboard entries. The experiments of section 6 use five regression datasets (7 splits) and six classification datasets (10 splits) with one seed. Effects of 10% and more are safe; differences of 1% to 2% between two remedies are at the edge of the resolution. The cap at 50,000 keys was chosen on the five datasets it is first judged on. The stage-3 weights are one run. For classification the cap was measured only at 8,293 keys and with the decoder capped as well. Statements about other models rest on the sections of their papers that appendix G names, and a paper's silence there is not reported as absence. On grouped splits TabSil read the group column and the methods prepared by the benchmark's preprocessing did not, so its grouped-split values in sections 5 and 6 are for another input than the pool's.

## 8. Conclusion

TabSil 1.5 shows that the published components of current tabular foundation models compose. A Fourier and rank cell encoder, interleaved column and row attention, a deep in-context stage and a quantile head, trained as one model for both tasks on a public synthetic prior, reach the level of the leading models on TabArena for about 3,860 H100-hours. Its two training stages each contributed; a third stage on longer tables did not, on the benchmark it was judged by.

The analysis of long contexts explains that judgement and corrects it. What a long-table stage changes is not visible on tables of TabArena's size. On contexts of 200,000 rows it removes a loss of regression accuracy that the released weights have, and whose cause is a single design choice: an attention temperature exactly proportional to the logarithm of the context length, which keeps rising beyond the lengths the network was trained with. The same loss disappears, without training, when the row count that the temperature reads is capped. For the next model this argues for a temperature that is bounded by construction. For the released one it gives a setting with which a long context no longer hurts. It does not give a better one: against a context of 50,000 rows per member, four times the rows per member change nothing (1.004) at 3.5 times the time, and from 200,000 rows to all rows of a table the gain is about 1%. The remaining gap on large tables is not in the context length.

What remains are the limits of section 7: the cost of the quadratic row attention and of the interleaved state on large tables, test rows that are not exchangeable with the context, and forecasting. The companion document `training/docs/tabsil-1-5-directions.md` ranks candidate changes of the architecture and of the training for each.

## References

Numbers in brackets refer to this list. The arXiv HTML of each paper was read on 2026-12-06 and 2026-12-07; appendix G names the sections.

1. TabPFN-3 technical report. arXiv:2605.13986.
2. TabPFN-3.5: Technical Report. arXiv:2609.17895.
3. TabICLv2: A Better, Faster, Scalable, and Open Tabular Foundation Model. arXiv:2602.11139.
4. NVIDIA Kumo Tabular: Pushing the Accuracy–Efficiency Frontier for Tabular Prediction. arXiv:2611.23001.
5. Mitra-v2. arXiv:2609.04540.
6. LimiX-2: A Contextual Mechanism Network Towards General Structured-Data Intelligence. arXiv:2609.17488.
7. Causilo Technical Report. arXiv:2609.22866.
8. TabFM: A Zero-Shot Foundation Model for Tabular Data. arXiv:2609.37959.
9. TabAbax. arXiv:2611.00562.
10. InducedTFMs: A family of sub-quadratic tabular foundation models using induced attention. arXiv:2611.32504.
11. Beyond IID: How General Are Tabular Foundation Models, Really? (BeyondArena). arXiv:2606.30410.
12. From Tables to Time: Extending TabPFN-v2 to time-series forecasting (TabPFN-TS). arXiv:2501.02945.
13. Chronos-2: From Univariate to Universal Forecasting. arXiv:2510.15821.
14. Attention Temperature Confounds Zero-Shot Context Extension. arXiv:2611.31113.
15. Test-Time Compute for Tabular Foundation Models: Mechanisms, Gains, and Limits. arXiv:2610.12005.
16. TFM-Retouche: A Lightweight Input-Space Adapter for Tabular Foundation Models. arXiv:2605.06047.
17. Time-Aware Prior Fitted Networks for Zero-Shot Forecasting with Exogenous Variables (ApolloPFN). arXiv:2603.15802.
18. Tafsut: Temporal Abstractions for Forecasting through Syntheticity, Universality, and Transfer. arXiv:2611.38847.
19. Baguan-TS: A Sequence-Native In-Context Learning Model for Time Series Forecasting with Covariates. arXiv:2603.17439.
20. What a Forecasting Leaderboard Can Establish: Resolution Reporting for Zero-Shot Time-Series Models. arXiv:2611.31619.
21. `tabpfn-time-series`, CHANGELOG. GitHub, PriorLabs.
22. `fev`, the repository of fev-bench with its result files. GitHub, autogluon.

Entries 1, 5 and 9 are named as the text refers to them; their full titles were not recorded.

## Appendix A. Model details

This appendix is the specification behind section 3: every component with the function that implements it, and the quantities read from the released weights.

A table is $n$ training rows with features and a target, and $m$ test rows whose targets are hidden. A member of the ensemble sees the table after its own preprocessing, with $c$ columns. One network serves classification and regression. Only the target encoders, a pre-head MLP and the output layer are per task (`column_row_transformer.py:ColumnRowTransformer.forward`).

| Symbol | Meaning | Value in TabSil 1.5 |
|---|---|---|
| $n$, $m$ | training rows (the context), test rows (the queries) | trained up to $n = 8{,}293$ (appendix B.1) |
| $c$ | columns one member reads | at most 768 original columns, plus count and identifier columns (appendix B.2) |
| $E$ | width of a cell token | 256 |
| $G$ | cells per token | 3 (columns $j$, $j+1$, $j+3$, circular) |
| $B$ | interleaved column/row block pairs | 6 |
| $K$ | inducing points per column | 256 |
| $S$ | CLS tokens per row | 4 |
| $D = S E$ | width of a row vector | 1,024 |
| $L$ | row ICL layers | 24 |
| $H$, $d$ | heads and head width in the row ICL | 16, 64 (column and row blocks: 4 heads of 64) |
| $M$ | ensemble members | 8 |
| $a_h$ | learned temperature of head $h$ (`LogScale.head_scale`) | appendix A.6 |

Sources: `src/tabsil/recipe.py:STRUCTURE`, `src/tabsil/models/column_row_transformer.py:ColumnRowTransformerConfig`.

**What is approximated.** TabSil is a prior-fitted network. Training draws tables from a prior over data-generating processes, splits each into context and query rows, and minimizes a proper loss of the query targets given the context. The minimizer is the conditional distribution of the hidden target given the query's features and the context, under the distribution of training tables: class probabilities for the cross-entropy, and the quantiles $F^{-1}(k/1000)$, $k = 1, \dots, 999$, for the pinball loss (`training/docs/v2-task-formulations.md`, Proposition 1, with the proof and its numerical check). Outside the tables the prior can produce, the loss constrains nothing (Proposition 3 there). Two facts about the training distribution matter throughout this report: no training table has more than 8,293 context rows, and every split is random, so no table has test rows that lie beyond the training rows in time or in a group.

### A.1 Cell encoder

Input $x \in \mathbb{R}^{(n+m) \times c}$. Per column $j$, with mean $\mu_j$ and standard deviation $\sigma_j$ of the training rows (`standardize_cells`, `ecdf_midrank`):

$$
z_{ij} = \mathrm{clip}\left(\frac{x_{ij} - \mu_j}{\sigma_j}, -100, 100\right), \qquad u_{ij} = \frac{\lvert\{i' \le n : x_{i'j} < x_{ij}\}\rvert + \tfrac12 \lvert\{i' \le n : x_{i'j} = x_{ij}\}\rvert}{n}
$$

A missing cell has $z = 0$, $u = 0.5$ and an indicator of $-2$; a column that is constant on the training rows has $z = 0$ and $u = 0.5$ everywhere. The token of feature $j$ holds the cells of columns $j$, $j+1$ and $j+3$ (mod $c$). With 32 learned frequencies $f$ and four harmonics (`FourierCellEncoder`):

$$
t_{ij} = \mathrm{LayerNorm}\Big( W_F \big[\sin(z f), \cos(z f)\big] + W_M \big[z, \text{indicator}, \sin(\pi k u), \cos(\pi k u)\big]_{k=1..4} \Big) \in \mathbb{R}^{E}
$$

Training rows also get the target: $t_{ij} \leftarrow t_{ij} + \mathrm{LayerNorm}(e(y_i))$, the same vector on every column, where $e$ is one vector per class (10 of them) or a linear map of $y$ (`TargetEncoder`).

Two properties follow from the definitions. The rank $u$ saturates at 0 or 1 outside the training rows' range, so two test values beyond the largest training value differ only in $z$. And the target code of a regression row is bounded: appendix A.7.

### A.2 Column block

Each column is a set of $n + m$ tokens. A column block (`InducedBlock`) has $K$ learned inducing points $I \in \mathbb{R}^{K \times E}$ and two attentions:

$$
I' = I + \mathrm{Attn}^{\log}\big(\text{queries } I; \text{ keys, values } h_{1..n, j}\big), \qquad h_{ij} \leftarrow h_{ij} + \mathrm{Attn}\big(\text{query } h_{ij}; \text{ keys, values } I'\big)
$$

each followed by a residual MLP of width $2E$, with pre-norm RMSNorms. The first attention (the summary) reads the training rows only and carries the temperature of appendix A.6 with $n$ keys. The second (the spread) has $K$ keys and no temperature. Test rows read the summary and never each other.

### A.3 Row block

Each row is a sequence of $S$ CLS tokens and $c$ feature tokens. A row block (`Block` with `rope_base`) is a self-attention over these $S + c$ tokens with rotary positions (base $10^5$) and the gated temperature, then an MLP. The CLS tokens carry over between row blocks; the last row block computes only the CLS outputs. The row vector is their concatenation after an RMSNorm, $r_i \in \mathbb{R}^{D}$.

The six column blocks and six row blocks alternate: column block 1, row block 1, column block 2, and so on (`_rows`). So the summary of column block $b \ge 2$ depends on every column of every training row through row block $b - 1$. Appendix D.2 is about what this costs.

### A.4 Row ICL

Training rows get a second target embedding, $r_i \leftarrow r_i + \mathrm{LayerNorm}(e'(y_i))$. Then $L$ layers (`Block` with `n_context`), each an attention and an MLP of width $2D$:

- a training row attends to all training rows, with $H = 16$ heads;
- a test row attends to the training rows only, and all its 16 query heads read the keys and values of the first head (`Attention.forward`, "multi-query"). So prediction needs, per layer and training row, one key and one value of width 64.

Both carry the temperature with $n$ keys.

### A.5 Outputs

After an RMSNorm and a per-task residual MLP:

- **Classification** (`RetrievalDecoder`): with projections $W_q$, $W_k$ to 6 heads of width 64 (no normalization of $q$ and $k$ here) and attention weights $w^h_{i}$ of a test row over the training rows,

$$
p_{c} = \frac{1}{6} \sum_{h=1}^{6} \sum_{i=1}^{n} w^h_{i} \mathbf{1}[y_i = c], \qquad \ell_c = \log\big(\max(p_c, 10^{-5}) + 3 \cdot 10^{-5}\big)
$$

  The decoder has no parameter per class. Its output is a convex combination of the training labels for every $n$.
- **Regression** (`_quantile_head`): one linear layer to 999 values $\hat q_k$, trained with the mean pinball loss at the levels $k/1000$ (`quantile_distribution.pinball_loss`). They are not constrained to be sorted; inference sorts them.

### A.6 Attention temperature

In the column summaries, the row blocks and the row ICL, $q$ and $k$ pass an RMSNorm without gain, so $\lVert q \rVert = \lVert k \rVert = \sqrt d$ per head, and the query is multiplied by $a_h \log n_{\text{keys}}$ (`LogScale`; the row blocks multiply also by the gate $\tanh(\mathrm{MLP}(q)) + 1$). With the kernel's $1/\sqrt d$, the logit of key $i$ is

$$
s_i = \frac{q \cdot k_i}{\sqrt d} a_h \log n = \tau \cos(q, k_i), \qquad \tau = a_h \sqrt d \log n = \gamma_h \log n
$$

so $\lvert s_i \rvert \le \tau$ and $e^{s_i} = n^{\gamma_h \cos(q, k_i)}$. The retrieval decoder scales its query by $a_h \log n$ too, without the normalization.

The learned values, read from the weight files without a forward pass (`training/scripts/report_checks/weights_facts.py`):

| Attention | Heads | Mean $a_h$ | Largest | $\gamma_h = 8 a_h$ at the mean |
|---|---|---|---|---|
| Column summary (6 blocks) | 24 | 0.299 | 0.778 | 2.4 |
| Row block (6 blocks, gated) | 24 | 0.177 | 0.279 | 1.4 |
| Row ICL (24 layers) | 384 | 0.198 | 0.722 (6 heads are negative, the lowest $-0.077$) | 1.6 |
| Row ICL, first layer | 16 | 0.056 | 0.282 | 0.45 |
| Retrieval decoder | 6 | 0.148 | 0.222 | (no norm) |

- The first row ICL layer has by far the lowest temperatures: 15 of its 16 heads are between 0.014 and 0.061. Its mean fell with the length of training: 0.189 in v1 (150K stage-1 steps), 0.107 in v1.2 (250K), 0.056 in 1.5 (500K) (read the same way; v1 and v1.2 from the Hub tags `v1.1` and `v1.2`).
- Stage 2 moved no $a_h$ by more than 0.020 (the 500K-step stage-1 end against 1.5), and the stage-3 trial by more than 0.0014 (mean absolute change 0.0002). Whatever stages 2 and 3 teach about long contexts is not in these scalars.

### A.7 The target code of a regression row

The regression target enters twice as $\mathrm{LayerNorm}(w y + b)$ with $w, b \in \mathbb{R}^{E}$ or $\mathbb{R}^{D}$. A LayerNorm removes the mean over the channels and the norm, so its output (before its gain and bias) is $\sqrt{\text{width}}$ times the unit vector along $\tilde w y + \tilde b$, where the tilde removes the channel mean. That vector moves on a half circle in the plane of $\tilde w$ and the part of $\tilde b$ orthogonal to it, at the angle

$$
\theta(y) = \arctan\frac{y - y_0}{\rho}, \qquad y_0 = -\frac{\langle \tilde b, \tilde w \rangle}{\lVert \tilde w \rVert^2}, \qquad \rho = \frac{\lVert \tilde b - \langle \tilde b, \hat w \rangle \hat w \rVert}{\lVert \tilde w \rVert}
$$

and the distance between the codes of two targets is the chord $2 \lvert \sin((\theta_1 - \theta_2)/2) \rvert$ (checked against a LayerNorm in `training/tests/test_report_weights_facts.py`). The resolution $d\theta/dy = \rho^{-1} / (1 + ((y - y_0)/\rho)^2)$ falls with the square of the distance from $y_0$. In the 1.5 weights (read the same way):

| Encoder | $y_0$ | $\rho$ | Chord $0 \to 1$ | $1 \to 2$ | $2 \to 4$ | $4 \to 8$ | $4 \to 40$ |
|---|---|---|---|---|---|---|---|
| Cell stage | $-0.016$ | 0.55 | 1.00 | 0.23 | 0.13 | 0.067 | 0.12 |
| Row ICL | $-0.017$ | 1.05 | 0.74 | 0.32 | 0.22 | 0.125 | 0.23 |

The largest possible chord is 2. A target at 4 standard deviations and one at 40 are closer in this code than targets at 0 and 0.2. Within the training prior this loses nothing: its targets are clipped at 4 standard deviations (appendix B.1). On a real table with a heavy-tailed target, the rows in the tail are nearly indistinguishable to the network by their targets. This is a property of the target LayerNorm, which TabPFN-3.5 also has (appendix D.1); what it costs on real tables is not measured.

### A.8 Parameters

221,548,733 in all (counted from the weight file; equal to `ColumnRowTransformer.num_parameters_by_stage` in the test):

| Stage | Parameters | Share |
|---|---|---|
| Cell encoder and its target encoders | 61,472 | 0.03% |
| Column blocks | 6,693,912 | 3.0% |
| Row blocks | 3,200,024 | 1.4% |
| Row ICL | 201,391,488 | 90.9% |
| Pre-head MLPs and outputs | 10,201,837 | 4.6% |

## Appendix B. Prior, training, inference and cost

The details behind section 4.

### B.1 Synthetic prior and training

**Prior** (`training/src/tabsil_train/priors/graph_scm/`). Tables come from the TabICLv2 graph SCM of the `tabicl` package: a random DAG with random node functions, converted to numeric and categorical columns. On top of it:

- classification tables have 2 classes with probability 0.5 and up to 10 otherwise; rows are reordered so that every class of the query rows also appears in the context (`CoverClasses`);
- graphs whose features share no ancestor with the target, and tables on which an ExtraTrees probe does not beat the mean, are drawn again (`filter_unpredictable`);
- a regression target is clipped at 4 standard deviations and standardized over all rows of the table (`priors/transforms/target.py`); inference standardizes with the context rows;
- in 30% of the tables cells are erased at random (MCAR);
- in stage 2 (`graph_scm_hicard_missing`): in 10% of the tables 1 to 3 columns become categorical columns with 21 to $n$ categories, and value-dependent missingness in column groups (`training/hub/tabsil-1-5/README.md`, Training).

Rows are independent given the process, and the context is a random subset of the rows. The prior has no notion of time or of groups, no target beyond 4 standard deviations, and no table drawn from real data.

**Sizes** (`priors/table_size.py`). Stage 1: 1,024 rows, of which 30% to 90% are context. Stage 2: 400 to 10,240 rows, log-uniform, of which 79% to 81% are context, so at most 8,293 context rows. Features: uniform on 1 to 100.

**Curriculum of the 1.5 weights** (`training/docs/v2-top5-results.md`, "Recipe of the final weights"; the card):

| Stage | Steps | Rows per table | Tables per step | Tables per task | Peak lr | H100-h |
|---|---|---|---|---|---|---|
| 1 | 500,000, as two cosine schedules of 250,000 | 1,024 | 256 | 64 million | 8e-4 | 1,593 + 1,192 |
| 2 | 40,000 | 400 to 10,240 | 256 | 5.1 million | 1e-4 | 1,071 |
| 3 | not used | | | | | |

A step is one task; the tasks alternate (`training/loop.py`). A stage-3 trial of 2,000 steps on tables of 400 to 60,000 rows (peak lr 2e-5, 512,000 tables, 334 H100-h with its reads) left TabArena level (G 0.9995) and was not adopted; its end weights are kept, unpublished, and are read again in appendix E.

**Loss and optimizer.** Cross-entropy of the retrieval decoder's logits; mean pinball loss of the 999 quantiles (`training/losses.py`). Muon on every parameter, with parameters that are not matrices flattened to matrices, momentum 0.9, decoupled weight decay 0.01, 1% warmup and a cosine to 0, gradient clipping at 10 (`training/muon.py`, `tabsil_train/recipe.py`). So the temperatures $a_h$ are trained by Muon and decayed toward 0 like every other parameter.

**Precision.** bf16 autocast for both tasks, TF32 matrix products, no gradient scaler: a step with a non-finite gradient is skipped (`training/loop.py`). Tables above 2,048 rows use activation checkpointing, and then the retrieval decoder computes its scores in float32.

### B.2 Inference

`src/tabsil/inference/ensemble.py`, `preprocessing.py`; defaults in `recipe.py:INFERENCE`.

- **Members.** 8 members. Each shuffles the column order (and the class indices), appends an identifier column of noise, clips numeric values at 12 standard deviations, and applies one of four numeric transforms in turn (as they are, Yeo-Johnson, robust scaling squashed into ±3, rank-Gauss). Categorical columns with at most 20 categories are one-hot encoded while the table stays within 100 columns; larger ones stay codes and get a log-count column. A table with more than 768 columns gives each member 768 of them, spread evenly.
- **Train context.** `fit` runs each member's training rows through the model once and keeps what the test rows read: the column summaries ($B \cdot c \cdot K \cdot E$ float32), the row ICL keys and values of the first head ($L \cdot 2 \cdot n \cdot d$ bf16) and, for classification, the decoder keys. Prediction then runs the test rows only (`train_context`, `forward_test`). When the contexts of all members exceed a budget (16 GiB, at most an eighth of the GPU), prediction runs training and test rows together.
- **Classification.** The members' softmax at temperature 1.0, averaged.
- **Regression.** The target is standardized with the training rows; half of the members also apply a Yeo-Johnson transform to it. Per member, the sorted quantiles become probabilities of 5,000 buckets, with the CDF taken as linear between quantiles and the mass outside $\hat q_1$ and $\hat q_{999}$ (0.001 each) put into the buckets that hold them (`quantiles_to_bucket_probs`). The buckets' borders come from the prior's target distribution: 4,998 buckets between $-4.34$ and $4.22$ with a median width of 0.0005, and two outer buckets that reach $\pm 22.6$ (read from the weights, as in appendix A.6). The prediction is the mean, per member in its own space, with the two outer buckets valued at the ends of the training targets' range, and the inverse of the target transform clipped to that range (`_bucket_values`, `_clipped_inverse`).
- **Large tables** (two options added after the release, off by default). `max_context_rows` caps a member's context, and `context_sampling="per_member"` gives each member its own rows (appendix C.6).
- **Forecasting** (`tasks/forecast.py`). Each series is one table: a row per time step with a running index, calendar sines and cosines and up to 5 seasonal periods found by FFT; no lag of the target; the last 4,096 steps as context; quantiles 0.1 to 0.9 from the regressor's mixture distribution (appendix C.5).
- **Other estimators.** Outlier scores and imputation use the regressor and the classifier column by column (`tasks/unsupervised.py`); treatment effects wrap the regressor (`tasks/causal.py`).

### B.3 Computational cost

Per member, with $c$ columns after preprocessing:

| Part | Time | Memory that grows with the table |
|---|---|---|
| Cell encoder, column and row blocks | $O\big((n + m) c (K + S + c) E B\big)$ | the cell state, $(n + m) c E$ float32 while computed; for the context rows it must exist for all $n$ at once (appendix D.2) |
| Row ICL, training rows | $O(L n^2 D)$ | keys and values of one head: $2 L n d$ bf16, 6.1 KB per row |
| Row ICL and decoder, test rows | $O(L m n D)$ | |

Measured constants for the 1.5 weights on one H100 (`training/docs/large-table-research.md` §2): 0.38 µs per context cell and 0.23 µs per test cell for the stages before the row ICL, 0.24 ns per pair of the row ICL, and for the 8 members' CPU preprocessing 2.6 µs per context cell at fit and 0.69 µs per test cell at prediction. A cell state above 16 GiB is kept on the host and copied in and out for every block pair, at about 1.0 s per GB of state on a GPU_1xH100 node and 2.8 s on a GPU_8xH100 node.

What these give for one member (`training/scripts/report_checks/c03_state_cost.py`):

| Context | Cell state | Row ICL keys and values | Stages before the row ICL | Row ICL (with 250,000 test rows) |
|---|---|---|---|---|
| 50,000 rows × 771 columns | 39.5 GB | 0.31 GB | 15 s | 4 s |
| 200,000 × 771 | 157.9 GB | 1.23 GB | 216 s with the host copies (measured: 219.6 s) | 22 s |
| 1,000,000 × 771 | 789.5 GB | 6.14 GB | 1,081 s, if a host held the state | 300 s |
| 1,000,000 × 100 | 102.4 GB | 6.14 GB | 140 s with the host copies | 300 s |
| 1,000,000 × 17 | 17.4 GB | 6.14 GB | 7 s | 300 s |

So on a million rows two different things bind. For wide tables it is the cell state, which is memory before it is time. For every table it is the row ICL, 300 s per member and 40 minutes for 8 members, quadratic in $n$.

## Appendix C. Experiments in full

Every result in this appendix is for the released 1.5 weights (Hub repository `aiden-jeon/tabsil-1-5`, tag `v1.5`) with the default inference of appendix B.2: 8 members, no tuning, one fit per split. Nothing here is measured anew. The numbers are the project's evaluation records, given in full in the model card (`training/hub/tabsil-1-5/README.md`), `docs/benchmark-results.md` and `docs/task-results.md`; the ablations of appendix C.6 name their record.

### C.1 Protocol

- **Harness.** `training/scripts/eval.py` fits each split once and scores it with the benchmark's metric. Elo is computed with the benchmark's method against the public methods shipped with the pinned `tabarena` package plus TabSil: 99 methods for TabArena with RandomForest (default) at 1000, and 41 for BeyondArena with XGBoost (default) at 1000.
- **These are harness numbers, not leaderboard entries.** The official protocols bag every model; the harness does not. On BeyondArena the harness also caps the context at 200,000 rows (appendix C.3).
- **Paired comparisons.** Two settings of TabSil are compared on the same splits by the ratio of their errors: per dataset the ratio of the split-mean errors, and over datasets the geometric mean $G$, with a 95% bootstrap interval over datasets (`tabsil_train.benchmarks.tabular.paired`). $G$ below 1 means the first setting is better.
- **Hardware.** H100 GPUs. Times are for one H100 unless stated.

### C.2 TabArena

TabArena is 51 datasets (38 classification, 13 regression) on 816 splits: 3-fold cross-validation, repeated 10 times on the 17 smaller datasets and 3 times on the other 34. The leaderboard's default view ranks methods by Elo over all splits.

| Weights | Elo, 816 splits | Place in the pool of 99 | Classification | Regression | Binary | Multiclass |
|---|---|---|---|---|---|---|
| **TabSil 1.5** | **1874** (+123/−74) | 4th | 1854 | 2190 | 1834 | 1991 |
| TabSil v1.2 | 1827 (+90/−66) | 5th | 1812 | 2106 | 1797 | 1914 |
| TabSil v1 | 1759 (+80/−59) | 10th | 1748 | 2010 | 1726 | 1882 |

- In the harness's pool the neighbours of 1.5 are Kumo-Tabular-Medium (1895) above and TabPFN-3.5 (1856) below. Against the public leaderboard of 2026-12-03 its Elo lies between Seldon (1908, 5th) and TabPFN-3.5 (1868, 6th).
- Regression is the stronger task: 2190 against 1854.
- Against v1.2 on the same splits, 1.5 has the lower error on 45 of the 51 datasets: $G$ 0.983 (0.968 to 0.993), classification 0.980, regression 0.992. No split is imputed.
- On TabArena-Lite, the first split of each dataset, 1.5 reads 1905 (+134/−86), 3rd of 99; v1.2 1861 and v1 1768. Median times are 0.229 s per 1,000 training rows to fit and 0.169 s per 1,000 test rows to predict.
- Where it is behind. On the first split, the error against the geometric mean of the top five methods is 1.019: 1.032 on the 18 datasets with fewer than 2,000 training rows, 1.008 from 2,000 to 10,000 and 1.015 above. Against Kumo-Tabular-Medium it is 1.001 over all datasets and 1.016 on regression.
- The public leaderboard's entry `TabSil` is the v1 weights with an earlier inference. A run of 1.5 by the benchmark's maintainers was posted on its submission (autogluon/tabarena#770) on 2026-12-06; its numbers are not used here.

### C.3 BeyondArena

BeyondArena [11] extends TabArena to 142 datasets with temporal and grouped splits, text and high-cardinality columns and tables of up to a million rows. The harness runs its 2,000-split roster with one change: a split with more than 200,000 training rows uses 200,000 of them, drawn at random once per fit. 1,999 of the 2,000 splits ran; `amex_non_iid_1m` has 1,000,350 training rows, above the supported size, and is filled with the RandomForest result, as the leaderboard does.

| Subset | TabSil 1.5 | Place | TabPFN-3.5 | Best in the pool |
|---|---|---|---|---|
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

- Each subset is its own Elo fit, so the subset values are not on one scale.
- The pool's first eight: Kumo-Tabular 1426, Kumo-Tabular-Medium 1373, TabPFN-3.5 1372, Causilo (1.0) 1323, TabPFN-3.5-Fast 1317, Kumo-Tabular-Small 1316, TabSil 1.5 1297, LimiX-2 1288.
- The pattern: 4th to 6th on random splits and on tables up to medium size; far behind on temporal splits, on tables above 100,000 rows, and on text and high-cardinality columns.
- Two of these gaps are the large-table gap seen from another side. Without text columns, TabSil's error over TabPFN-3.5's on temporal splits is 1.006 below 100,000 training rows and 1.078 above; on tables with high-cardinality columns 1.001 and 1.048 (`training/docs/weakness-research-1-5.md` §4.1). 12 of the 22 large datasets have temporal splits.
- The text gap is mostly the harness's input: here TabSil read text columns as categorical codes, while every compared method read the text embeddings of the benchmark's pipeline (appendix C.6).
- **The group column.** On grouped splits TabSil and the pool are not scored on the same input. The benchmark package hands an external system the raw table (`ExternalSystemModel`, `preprocess_data = False`), and TabSil is run as one (`training/src/tabsil_train/benchmarks/tabular/_arena_system.py`), without using the split metadata that names the group column. For the methods that the package prepares, its shared preprocessing drops the group column and, where a group has one label, adds per-group aggregates of the other features (`GroupAggregationFeatureGenerator`). A probe of the harness on the 17 grouped datasets that run confirms it: TabSil's estimator received the group column in all 17, as a categorical column in 16 and as a number in one, and in all 17 no test group occurs among the training rows. Every test row therefore carries a category that the context does not have, which TabSil's preprocessing encodes as missing. On the 6 datasets with one label per group the other methods read the aggregates, and TabSil only the raw column. Whether every entry of the pool was run through the shared preprocessing was not checked, and what the column costs or gains TabSil is not measured.
- The TabPFN-3.5 report scores its own models with the group identifier passed as a categorical feature on grouped tasks whose labels vary within a group. It states that "no other model gains from passing the group id in any encoding" and that it tried this "for the default model, not the tuned and ensembled version" ([2] App. C.2.3). Whether the TabPFN-3.5 results of the harness's pool were scored that way was not checked. Its grouped-split Elo in the pool (1158) is nearer the value its report gives without the identifier (1187) than with it (1267), in another pool.
- The run took 3 h 37 min on 8 H100. Per 1,000 rows it is among the fastest of the pool (fit 0.41 s, the fastest of 41; prediction 0.374 s, 11th), and slow only above 100,000 rows: the 39 splits of the 22 large datasets take 81% of the time, 76 minutes for the one split of `maps_router_eta_1m`.

### C.4 Other tabular benchmarks

Each with the benchmark's own protocol and ranking code, TabSil added alone to the published results; none is a submission (`docs/benchmark-results.md`).

| Benchmark | What it tests | TabSil 1.5 | Place | TabPFN-3.5 | Best entry |
|---|---|---|---|---|---|
| RamanBench v1 | 135 tasks on Raman spectra, up to 11,700 columns | Elo 1436 (+30/−28) | 10th of 72 | 1404 | Kumo-Tabular 1519 |
| STRABLE, TF-IDF board | 108 tables with string columns | median score 0.804 | 2nd to 4th of 18 | 0.790 | Kumo-Tabular 0.807 |
| MulTaBench text, Frozen-S | 40 tables with text columns | Elo 1602 (1521 to 1684) | 10th of 25 | 1630 | Causilo 1.5 1822 |
| MulTaBench image, Frozen-S | 40 tables with images | Elo 1743 (1677 to 1817) | 6th of 25 | 1739 | Causilo 1.5 1873 |
| ScoringBench, 64 of 98 datasets | probabilistic regression (CRPS) | mean rank 14.6 | 11th of 69 | 12.2 | TabPFN-4 (API) 4.1 |

- Wide inputs are within reach of the 768-column members: on RamanBench the model is 10th of 72, ahead of TabPFN-3.5.
- On ScoringBench, which scores the predictive distribution and not the point prediction, the model is 11th of 69, two places behind TabPFN-3.5.

### C.5 Other tasks with the same weights

Zero-shot, with wrappers around the classifier and the regressor (`docs/task-results.md`).

| Task | Benchmark | TabSil 1.5 | Reference points |
|---|---|---|---|
| Forecasting | fev-bench, 10 univariate tasks, 129 windows, SQL Elo | 1507 (+202/−157), 5th of 10 | Chronos-2 1841, TabPFN-TS-3 1752, TimesFM-2.5 1707, TabPFN-TS on TabPFN v2 1604, Chronos-Bolt 1458 |
| Outlier detection | ADBench, 12 tables, 3 seeds, mean AUROC | 0.665 | IsolationForest 0.722, TabPFN v2 extension 0.704; with a clean context TabSil 0.820, TabPFN v2 extension 0.847, IsolationForest 0.767 |
| Treatment effects | IHDP, 100 realizations, out-of-sample $\sqrt{\text{PEHE}}$ | 0.53 ± 0.09 (S-learner) | EconML T-learner with gradient boosting 2.08 ± 0.33 |
| Imputation | 10 OpenML tables, cells missing completely at random at 10%, 30%, 50%, NRMSE | 0.542, 0.640, 0.741 | MissForest 0.616, 0.744, 0.863 |

- Forecasting is the weak task. The v1.2 weights read 1583 on the same windows, so the longer training of 1.5 made the forecaster worse (the ratio of the scaled quantile loss, 1.5 over v1.2, is 1.030 over the 10 tasks). Appendix D.9 says why the formulation limits it and what the prior lacks.
- Outlier detection is limited by the contaminated context, not by the density model: with only normal rows as context the model is within 0.01 of the best classical method, or above it, on 8 of 12 tables.

### C.6 Ablations along the development of the weights

**Training length** (model card, "Why these changes"; `training/docs/v2-top5-results.md`).

| Change | Read on | Error ratio $G$ (95% interval) | Datasets better |
|---|---|---|---|
| Stage 1: 500,000 steps against 250,000 | TabArena 3-split, context capped at 1,024 rows | 0.986 (0.975 to 0.994) | 37 of 51 |
| Stage 2: 40,000 steps against v1.2's 10,000, with the longer stage 1 | TabArena, every split | 0.983 (0.968 to 0.993) | 45 of 51 |
| Stage 3: 2,000 steps on tables of up to 60,000 rows | TabArena, every split | 0.9995 (0.998 to 1.000) | 25 of 51 |

- Stage 2's gain was complete after 30,000 steps: the last 10,000 changed nothing measurable (1.000, interval 0.999 to 1.001).
- Stage 3 left TabArena level, also on its 15 datasets above 10,000 training rows (0.9987, interval 0.9966 to 1.0003), and its weights were not published. Appendix E reads them again on contexts of 200,000 rows, where they differ.
- The recipe was run once, with one seed.

**What stage 2 buys.** The stage-1 weights, which saw tables of 1,024 rows only, against the 1.5 weights on every TabArena split (model card, "Versions"):

| Training rows | Datasets | Error ratio, stage 1 over 1.5 | Classification | Regression |
|---|---|---|---|---|
| Fewer than 2,000 | 18 | 1.00 | 1.00 | 1.00 |
| 2,000 to 10,000 | 18 | 1.20 | 1.13 | 1.65 |
| More than 10,000 | 15 | 1.36 | 1.16 | 1.86 |

Up to about 2,500 training rows the two are level; beyond, the stage-1 weights fall behind, most of all in regression. This is the first sign of the effect that appendix E analyses.

**Ensemble size.** With the v1 weights on TabArena-Lite, 4 members cost 11 Elo and 1 member 81, and the prediction time falls from 0.81 to 0.49 and 0.19 s per 1,000 rows (evaluation runs `tabsil-main-arena-time-n{4,2,1}`).

**Context length on large tables** (`training/docs/large-table-research.md` §3). The 22 BeyondArena datasets with at least 100,000 training rows, one random context shared by the 8 members, error against a 200,000-row context:

| Task | Datasets | 10,000 rows | 50,000 rows |
|---|---|---|---|
| Regression | 9 | 0.945 (0.890 to 0.992) | 0.939 (0.893 to 0.973), 9 of 9 better |
| Binary classification | 11 | 1.146 (1.070 to 1.257), 11 of 11 worse | 1.030 (0.991 to 1.086) |
| Grouped splits, both tasks | 3 | 0.897 | 0.923 |

Classification keeps gaining from rows up to 200,000. Regression does not: it is best near 50,000 rows and 6% worse at 200,000. Appendix E traces this to the attention temperature.

**Two inference options for large tables and text** (`training/docs/weakness-research-1-5.md` §3), both off by default:

- *A context per member.* Above a cap, each member reads its own rows instead of one shared subsample. At 50,000 rows it is better than the shared context on 22 of 22 large datasets at the same cost ($G$ 0.979, interval 0.962 to 0.990). With 50,000 rows for regression and 200,000 for classification the error on the 22 datasets falls by 3.4% against the default ($G$ 0.966, interval 0.939 to 0.986). With 50,000 rows for both tasks the 22 datasets take 6.7 times less time than with the default.
- *TF-IDF features for text columns.* In the BeyondArena run TabSil read text columns as categorical codes, while every compared method read the embeddings of the benchmark's pipeline. With TF-IDF features of its own the error on the 16 text tables falls by 10.5% ($G$ 0.895, interval 0.810 to 0.966).
- *Together.* The two compose. BeyondArena Elo goes from 1297 to 1331, 7th to 4th of 41; large tables 820 to 948, temporal splits 920 to 1059, text 1102 to 1280, high-cardinality columns 1052 to 1148. Temporal splits and high-cardinality columns move with the large-table option alone (920 to 978 and 1052 to 1108).

**The remaining gap on large tables.** TabSil's error over TabPFN-3.5's on the 22 large datasets is 1.077 with the default (1.123 on the 9 regression datasets), 1.040 with a context per member, and 1.020 with TF-IDF features as well. Appendices D.2 and E are about the rest.

## Appendix D. Comparison with other tabular foundation models

Every statement about another model names the section of its paper where it was read for this report (the arXiv HTML of the listed version, read on 2026-12-06; appendix G lists the sections read and what was not read). A paper's silence in those sections is reported as "not given in the sections read", not as absence. Each axis ends with four lines: the difference, what it predicts, how that meets our measurements, and what is not known.

### D.1 Tokens and the cell encoder

| Model | Cell token | Source |
|---|---|---|
| TabPFN-3 | standardized value and NaN/Inf mask of 3 columns (circular shifts 0, 1, 3) through one linear layer | [1], Figure 5 |
| TabPFN-3.5 | adds 32 learned Fourier frequencies of the value ("inspired by TabFM") and the in-context ECDF rank in 4 harmonics; width 128; a bucketed ECDF so that its cache does not grow with the rows | [2] §3.1, Figure 8, §2.6 |
| TabFM | learned Fourier frequency banks, columns paired at offsets 0, 1, 3 | [8] §1 |
| TabICLv2 | repeated feature grouping by circular shifts, and the target added to the cells from the start | [3] §3, Figure 2 |
| LimiX-2 | an MLP per cell, one learned vector for a missing cell, the target in 4 slots | [6] Figure 2 |
| TabSil 1.5 | TabPFN-3.5's encoder at width 256, with the target added to the training rows' cells | appendix A.1 |

- **Difference.** None in kind from TabPFN-3.5. TabSil's cell tokens are twice as wide (256 with 4 CLS tokens, against 128 with 8), so a cell of the state costs twice the memory.
- **Prediction.** The rank feature saturates outside the context's range, so the encoder separates out-of-range test values by the standardized value alone. This matters where test rows lie beyond the training rows: a running index in forecasting, a timestamp on a temporal split.
- **Measurement.** On D1 (synthetic series with a trend) the forecast falls back toward the context instead of continuing (`forecast-research.md` §1.3). That agrees with the prediction but does not isolate the encoder: the prior's random splits predict the same (appendix D.9).
- **Not known.** The effect of the ECDF features by themselves on any benchmark; TabPFN-3.5 reports no ablation of them in the sections read.

### D.2 Columns, rows and what must be held in memory

| Model | Layout before the row ICL | What it says about large tables | Source |
|---|---|---|---|
| TabICLv2 | column stage, then row stage ("chains") | activations offloaded to CPU or disk; 1M × 500 in 450 s under 24 GB CPU and 50 GB GPU with disk offload; "datasets with millions of samples remain challenging" | [3] §3, §4.2, §8 |
| TabPFN-3 | 3 column layers (128 inducing points), then 3 row layers | row chunking: "the inducing states are computed once over the full training set, chunked along the (independent) column dimension", then rows are streamed in chunks; exact; it calls TabICLv2's offload a 250 GB or 4-times-slower alternative | [1] §2.4.1 |
| TabPFN-3.5 | the same family at row width 1,024 | "All scale quadratically in the number of training rows for datasets larger than 128k rows" | [2] §3.1, §2.6 |
| Kumo-Tabular | column and row attention alternate 4 (S) or 6 (M, L) times | "Interleaving ... makes memory optimizations such as row chunking more expensive"; fitting memory is "the table encoder, which holds one token per train cell in memory at once"; above 200K rows each estimator subsamples to 200K | [4] §2, §5, §8 |
| TabSil 1.5 | 6 alternations, as Kumo-Tabular M and L | the cell state of the context rows on the GPU up to 16 GiB, on the host above | appendix B.3 |

Kumo-Tabular calls the interleaved encoder "the most significant architectural improvement" of its ablation ([4] §7), so the layout is not an accident to undo lightly. What it costs follows from one dependency. In a staged model, the summary of column $j$ in column layer $b$ depends on the cells of column $j$ alone, because columns do not mix before the row stage. All summaries of a few columns can therefore be computed from all rows of those columns, and the memory is $n \times (\text{columns in the chunk}) \times E$. In an interleaved model, the summary of column $j$ in block $b \ge 2$ depends on every column of every training row through row block $b - 1$. Either the whole state of the training rows is kept between block pairs, or it is recomputed.

Three exact ways to compute the summaries of $B$ block pairs, and one approximation, with $T_g$ the GPU time of one pass of the context rows through all pairs and $S = 4 n c E$ bytes the state (`training/scripts/report_checks/c03_state_cost.py`):

| Way | Time for the context rows | Memory for the state |
|---|---|---|
| State on the GPU | $T_g$ | $S$ on the GPU (fits up to about 48 GB on an H100: 50,000 rows × 771 columns) |
| State on the host (today above 16 GiB) | $T_g + r S$, with $r$ the seconds of all $2(B-1)$ copies per GB: 1.0 on a GPU_1xH100 node, 2.8 on a GPU_8xH100 node | $S$ on the host |
| Recompute: for block $b$, run the context rows again through pairs $1..b-1$ in chunks and keep only the summaries | $T_g (B + 1) / 2$, 3.5 passes for $B = 6$ | one chunk |
| Approximation: summaries from a subset of $n_s$ rows, every row streamed once | $T_g + T_g (n_s / n)(B - 1)/2$ | one chunk |

With the measured constants, recomputing costs 0.92 s per GB of state against 1.0 or 2.8 s for the copies:

| Context (one member) | Host state | Recompute | Subset summaries (50,000 rows) |
|---|---|---|---|
| 200,000 × 771 | 216 s on a 1x node, 500 s on an 8x node, 158 GB of host memory | 204 s, no host memory | 95 s |
| 1,000,000 × 771 | 1,081 s and 790 GB of host memory (a 1x node has 266 GB) | 1,019 s | 327 s |
| 1,000,000 × 100 | 140 s, 102 GB | 132 s | 42 s |

- **Difference.** TabSil and Kumo-Tabular hold or recompute the full cell state of the context; the TabPFN-3 line and TabICLv2 can summarize a column from that column alone.
- **Prediction.** For wide tables the context length is limited by memory before time, and the time above the GPU's capacity is copies, not computation.
- **Measurement.** Agrees: on the widest table the host copies are 73% of the context rows' wall time at 200,000 rows (`large-table-research.md` §2), and a million rows of 771 columns do not fit a node.
- **Not known.** The recompute path is derived, not built: its 3.5 passes use the measured per-cell time, and whether chunked recomputation reaches that time is not measured. The error of summaries taken from a subset of rows is not measured either; it is the one approximation here, and it can be read against the exact path by inference alone.

### D.3 Attention temperature and the context length

Every model of this family scales its attention logits with the number of keys, so that a query can still single out a few rows when the context grows (appendix E.2). The forms differ.

| Model | Scaling of the query | Where | Source |
|---|---|---|---|
| SSMax | $q s_h \log n$ | | as given in [3] §3 |
| TabICLv2 | $q_{hi} \cdot b_{hi}(\log n) \cdot (1 + \tanh g_i(q_h))$ with two small MLPs $b$ and $g$ (QASSMax) | the column stage's summary and the row ICL | [3] §3, Figure 2 |
| TabPFN-3 | QASSMax | "Stages 1 and 3, and in the many-class decoder" | [1] §2 |
| Kumo-Tabular | QK-norm and learned scales under weight decay, which "pulls the temperature coefficients $\alpha_{h}$ toward zero"; its ablation "replaces QASSMax with SSMax" and adds "bounded QASSMax along the row attention axis" | row ICL; row attention | [4] §4, §7 |
| LimiX-2 | $s_h = (1 + w_h \log n) \beta_h$ after QK normalization, $w_h$ and $\beta_h$ "softly truncated by the tanh function" | its attention over samples | [6] §2 |
| Causilo | QASSMax with both factors bounded and positive ("the output of $f$ is unconstrained ... can therefore be negative or arbitrarily large") | | [7] §2.3 |
| Mitra-v2 | tried and dropped: "Scaling the logit temperature with support length gave no reliable gain" | | [5], appendix |
| TabSil 1.5 | $q a_h \log n$ after QK RMSNorm; the row blocks also gate by the query | column summary, row blocks, row ICL, decoder | appendix A.6 |

TabSil's form is the plainest: exactly proportional to $\log n$, with no constant term and no bound. Two consequences. First, between the longest trained context and a test context the temperature of every head changes by the same factor, $\log n_{\text{test}} / \log n_{\text{train}}$; a form with a constant term, $(1 + w \log n)\beta$, can learn a weaker dependence, and a bounded form caps it. Second, an MLP of $\log n$ is not constrained outside the trained range of $\log n$ at all, which is the weakness Causilo's bound addresses. None of the papers read reports regression error against context length beyond the trained length for its form, so which form extrapolates best is not known from the literature.

On precision: Kumo-Tabular trains its regressors in FP16 in stage 1 because "BF16 caused the first ICL layer's mean temperature coefficient to grow to about 30 times its FP16 value" ([4] §4). In TabSil, trained in bf16 throughout, the same coefficient fell with training (appendix A.6). The growth is not present here.

- **Difference.** TabSil's temperature is exactly proportional to $\log n$, with no constant term and no bound. The QASSMax forms are small MLPs of $\log n$; LimiX-2 and Causilo bound theirs.
- **Prediction.** From the longest trained context to a longer one, every head's temperature rises by the same factor, $\log n_{\text{test}} / \log n_{\text{train}}$, and nothing limits it. The layers downstream then see attention sharper than any they were trained with.
- **Measurement.** Appendix E. Giving a 50,000-row context the temperatures of 200,000 rows raises the regression error by 18%, and capping the key count that the temperatures read removes the loss on long contexts without training.
- **Not known.** How the other forms behave beyond their trained lengths. None of the papers read reports regression error against context length beyond the trained length.

### D.4 Output heads

| Model | Regression output | Source |
|---|---|---|
| TabPFN-3 | a bar distribution; "arbitrary quantiles are decoded at inference by inverting the predicted CDF" | [1] §3 |
| TabPFN-3.5 | "a predicted distribution over fixed bins"; classification "by attention over the one-hot training labels" | [2] §3.1 |
| TabICLv2 | 999 quantiles at the levels 0.001 to 0.999, pinball loss; the point estimate is the average of the quantiles; a distribution by sorting or isotonic regression | [3] §3 |
| Kumo-Tabular | 999 quantiles per estimator; per level the highest and lowest 20% of the estimators are dropped; heavy-tailed targets in the prior from stage 3; "trails density-native methods on ScoringBench rules that score the predicted density itself" | [4] §5, §3, §9 |
| LimiX-2 | 5,000 ordered bins | [6] §2 |
| Mitra-v2 | the target discretized into 1,000 bins, each context target embedded by its bin | [5] §2 |
| TabSil 1.5 | 999 quantiles, turned into 5,000 buckets on borders from the prior, mean per member | appendices A.5 and B.2 |

- **Difference.** TabSil trains Kumo-Tabular's and TabICLv2's head and reads it like a bar distribution. Four properties of that reading bound what it can predict: (i) the buckets are fine only between $-4.34$ and $4.22$ standard deviations of the context target, with one bucket of width 18 on each side; (ii) the distribution has no mass beyond $\hat q_1$ and $\hat q_{999}$; (iii) half of the members map their distribution back through an inverse that is clipped to the context's target range, so the mixture's median cannot exceed the context's largest target by more than a bucket (`v2-task-formulations.md` §3, step 7); (iv) the target code saturates (appendix A.7) and the prior clips targets at 4 standard deviations.
- **Prediction.** Predictions stay within the context's target range; the mean of a heavy-tailed target is low by $E[(Y - q_{999})^+]$, which is 0.5% of the mean for a lognormal target with $\sigma = 1$ and 7% for $\sigma = 2$ (`c04_quantile_tails.py`); the training loss cannot see the difference, since its quadrature of the CRPS over the 999 levels is within 0.1% of the exact CRPS for a normal target (the same script).
- **Measurement.** The range bound is measured: on D1 no forecast of the default recipe exceeds the context maximum by more than 0.14 where the truth is 14.1 above it (`v2-task-formulations.md` §3; `forecast-research.md` §3). The head is not a general weakness: regression is TabSil's stronger task on TabArena (Elo 2190 against 1854).
- **Not known.** Whether heavy-tailed targets in the prior and an unclipped target code change the error on real tables with skewed targets (prices, durations). An opt-in prior with heavy-tailed targets exists in the repository and was never run.

### D.5 What the prior covers

| | TabSil 1.5 | Others | Source |
|---|---|---|---|
| Generator | TabICLv2's graph SCM | Kumo-Tabular builds on the same generator and adds noisy measurements, correlated feature blocks, target relabeling, coarsened features, codes with more than 200 categories, missingness patterns | [4] §3, App. A |
| Too-hard and too-easy tables | graphs without a path and tables an ExtraTrees probe cannot predict are redrawn; too-easy tables are kept | TabICLv2: the same two filters. Kumo-Tabular: the same probe, and "tables with at most 5% of the baseline error are considered too easy" | [3] §5; [4] A.6 |
| Target distribution | clipped at 4 standard deviations | Kumo-Tabular: heavy-tailed regression targets from stage 3 | [4] §3 |
| Time | none | TabPFN-3: "we extend the SCM into a discrete-time Dynamic Structural Causal Model", and out-of-distribution tasks "moving from pure interpolation to extrapolation" | [1] §2.5 |
| Groups | none | TabPFN-3.5: "grouped data, where the test set is from a different group than the train set" | [2] §3.3 |
| Rows | independent, split at random | Kumo-Tabular: "Pretraining uses i.i.d. tables with at most 60K rows and therefore does not cover grouped or temporal dependencies, or longer contexts" | [4] §9 |
| What the prior is worth | | TabAbax: "improved prior alone yields +228 Elo for regression" over TabICLv2 on TabArena | [9] §1 |

- **Difference.** TabSil's prior has no table whose test rows are not exchangeable with its context rows. TabPFN-3 and 3.5 train on such tables.
- **Prediction.** Weakness where test rows lie beyond the context in time or in another group: temporal and grouped splits, and forecasting.
- **Measurement.** Mixed, and the three cases differ.
  - *Temporal splits:* without text columns, TabSil is level with TabPFN-3.5 on BeyondArena's temporal tables under 100,000 rows (1.006) and behind above (1.078) (`weakness-research-1-5.md` §4.1). So that gap is size, not time.
  - *Grouped splits:* the three large grouped tables prefer short contexts and soft attention, in both tasks and whatever the weights (appendix E.7), measured with the group column among TabSil's features (appendix C.3). The BeyondArena paper reports the weakness for the field: "only two properties are significant: more than 100k training rows ... and grouped splits" ([11] App. D.4).
  - *Forecasting:* the prediction holds. Neither weights continue a trend, and 2,000 steps on tables split in the order of a column repair it (`forecast-research.md` §3).
- **Not known.** What tables with temporal or grouped splits do to the error on ordinary tables when mixed into training. The mixed fine-tune was never run.

### D.6 Curriculum and compute

| Model | Stage 1 (steps × tables, rows) | Stage 2 | Stage 3 | H100-h | Source |
|---|---|---|---|---|---|
| TabICLv2 | 500K × 64, 1,024 | 40K × 64, 400 to 10,240 | 10K × 64, 400 to 60K | about 588 per model (24.5 GPU-days) | [3] §4.1 |
| Kumo-Tabular-M | 500K × 128, 1,024 | 40K × 128, 400 to 10,240 | 12K × 128, 200 to 60K with fewer features on the longest tables | 1,935 + 946 + 749 (classifier) | [4] §4, Table 2 |
| Kumo-Tabular-L | 1M × 128 | 60K × 128 | 18K × 128 | 7,212 + 2,285 + 2,120 | the same |
| TabFM | four stages from 2,048 to 16,384 rows at constant tokens per step | | | not given | [8] Figure 3 |
| Mitra-v2 | context 160 to 5,120 rows; then fine-tuned per dataset at up to 8,192 or 20,480 rows | | | | [5] §2.4, §3.5 |
| TabPFN-3, 3.5 | rows per stage not given in the sections read | | | | |
| TabSil 1.5 | 500K × 256 (both tasks), 1,024 | 40K × 256, 400 to 10,240 | trial only: 2K × 256, 400 to 60K | 2,785 + 1,071 (+ 334 for the trial) | appendix B.1 |

Per task, TabSil saw as many stage-1 and stage-2 tables as Kumo-Tabular-M (64 million and 5.1 million). Stage 3 is the difference: none in the released weights, and 0.26 million tables per task in the trial, against 0.64 million for TabICLv2 and 1.5 million for Kumo-Tabular-M.

What a stage is reported to be worth: for Kumo-Tabular, "stage 2 adds 65 to 170 points, and stage 3 adds at most 23" on TabArena and BeyondArena ([4] §7); for TabICLv2 on TALENT the average rank goes 9.94, 5.69, 5.41 over the stages, and on datasets above 10,000 samples 14.91, 5.50, 4.71 ([3] App. B). Both boards have few tables beyond the stage's own 60,000 rows, so neither number says what stage 3 does there. Kumo-Tabular's own remark is that "larger context does not yet show a clear lift, potentially due to the global pretraining limit of 60K rows" (§8).

Mitra-v2's support sweep is the one published context-length curve read here: on its six largest regression tables (9,200 to 36,000 rows) error falls monotonically from a cap of 512 to 32,768 rows, 21% in all, with checkpoints fine-tuned per dataset at up to 8,192 rows ([5] §3.6). That is at most 4 times the tuned length, a factor 1.15 in $\log n$, where TabSil 1.5 does not lose either (50,000 rows are 1.20). It does not show that regression survives a factor of 24.

- **Difference.** The longest context in training: 8,293 rows for TabSil 1.5, 48,000 for TabICLv2 and Kumo-Tabular.
- **Prediction** (H1, appendix E.5). TabSil 1.5 loses beyond about 50,000 rows; a stage 3 moves that point out by its longer contexts, whatever it does to TabArena.
- **Measurement.** Agrees: the 2,000-step trial is level on TabArena (G 0.9995) and at 50,000-row contexts (1.007), removes the loss at 200,000 rows (G 0.9145 against 1.5 at 200,000), and loses again at 500,000 rows (appendix E.7).
- **Not known.** How many steps a finished stage needs (the trial's halfway checkpoint already shows no loss at 200,000 rows), and what training rows beyond 60,000 add.

### D.7 Ensembles and the choice of context rows

| Model | Members and their contexts | Source |
|---|---|---|
| Kumo-Tabular | 8 estimators (S, M) or 16 (L); "on datasets with more than 200K rows, each estimator subsamples its training set to 200K rows"; four monotone feature maps in turn, sign flips, column orders from a Latin square | [4] §5 |
| TabPFN-3.5 | 8 estimators "that operate on distinct permutations of the dataset", no other transformation | [2] §3.2 |
| Mitra-v2 | a prediction-time cap of 32,768 rows; "picking the support rows by stratified or clustering-based selection did not help and sometimes hurt" | [5] §3.5, appendix |
| TabSil 1.5 | 8 members with four numeric transforms; one shared random subsample by default, or one context per member (appendix C.6) | appendix B.2 |

For an ensemble of $M$ members with $m$ of $N$ rows each: a shared subsample leaves the subsample's variance unaveraged; disjoint contexts give the variance of $Mm$ rows and the bias of $m$ rows (`c02_context_sampling.py`: for a sample mean with 8 members and 50,000 of 1,000,000 rows the variance ratio is 0.079; for a local estimator the squared bias is unchanged and the variance falls to an eighth, while one context of $Mm$ rows also lowers the bias).

- **Prediction.** Per-member contexts are better than a shared one at equal cost wherever the subsample's variance matters, and cannot replace a longer context where the error is bias, that is, where rows near the query are scarce.
- **Measurement.** Agrees on both counts: per-member contexts are better on 22 of 22 large datasets at equal cost (G 0.979), and classification still needs the long context (per member 200,000 rows beats 50,000 on the tables that gain from rows) (`large-table-research.md` §4).
- **Not known.** Selection of context rows by similarity for these weights (not built). For a frozen TabPFN-3 with rows ranked by query-to-context attention, one study reports this: against the full context the log loss falls on four of five large classification tables, by 0.9% to 87%, and rises about 25-fold on the fifth; against the same number of random rows the selected rows are better by 65%, 91% and 3% to 4% on three of the tables; and on 15 TabArena datasets under the default ensemble two improve and two worsen, from −8.9% on `wine_quality` to +5.4% on `SDSS17` ([15] §7, Tables 15 and 18). The selection and compression papers of the survey (CRUMB arXiv:2606.11473, TabDivER arXiv:2611.37302, QCOC arXiv:2610.11784) were not read for this report. Per-member contexts with the stage-3 weights at 200,000 rows are not measured.

### D.8 One model for two tasks, and the precision of training

| Model | Tasks | Precision | Source |
|---|---|---|---|
| TabPFN-3.5 | one checkpoint, "trained jointly on classification and regression, with the task type supplied as an input"; to keep that stable it added QK-norm, a LayerNorm after the input encoding and an RMSNorm before the head | not given in the sections read | [2] §3.1 |
| Kumo-Tabular | a classifier and a regressor per size | "Classifiers train in BF16 throughout; regressors use FP16 with dynamic loss scaling in the first stage and BF16 in later stages" | [4] §4, Table 2 |
| TabSil 1.5 | one model, the tasks alternating per step, sharing every temperature | bf16 throughout | appendix B.1 |

- **Difference.** Like TabPFN-3.5 and unlike Kumo-Tabular, TabSil shares the trunk and the temperatures between the tasks.
- **Prediction** (H4, appendix E.6). If regression wanted softer attention than classification, a shared $a_h$ would be a compromise, and regression would gain from a lower temperature also within the trained length.
- **Measurement.** Refuted. At 10,000 rows, inside the trained length, both a softer and a sharper temperature make regression worse (1.074 and 1.273, appendix E.7). On precision: the growth Kumo-Tabular guards against is absent (appendix A.6), also with AdamW on the scales (`v2-experiment-results.md`, "Attention temperatures under OPTK").
- **Not known.** What separate models would be worth at equal compute; never run.

### D.9 Forecasting as regression on time features

`TabSilForecaster` follows TabPFN-TS: a row per time step, features of time, the target as the regression target, the horizon as test rows ([12] §3: "we do not rely on lagged or auto-regressive features"). What this form can and cannot represent:

- **The residual's memory is out of reach.** Write $y_t = g(\varphi(t)) + r_t$ with a stationary residual of autocorrelation $\rho_h$ at lag $h$. A regression on $\varphi(t)$ predicts 0 for $r_{T+h}$ and leaves its whole variance; a forecaster that conditions on the last residual leaves $1 - \rho_h^2$ of it. For an AR(1) residual with coefficient 0.9 that is 19% of the variance at one step and 65% at five. Features of time cannot recover this, whatever the prior; lags of the target, or attention over the series itself, can.
- **A trend beyond the context's range** is representable (the index is a feature, and its standardized value keeps growing), but the answer there is set by training, and the prior never asks for it: under a random split a query lies beyond the context's largest value of a feature by a share $\delta$ of its range with probability $(1-\delta)^{n+1}/(n+1)$, which is $10^{-29}$ for D1's last step (`v2-task-formulations.md` §3). The head's reading then caps it (appendix D.4).
- **No joint distribution over the horizon**: test rows do not see each other.
- **One series per fit**: other series help only as rows of the same table.

The time-series models differ in exactly these points. Chronos-2 standardizes each series and applies $\sinh^{-1}$, cuts it into patches, and lets a "group attention" layer share information across the series of a group ([13] §3). TabPFN-TS states its own limit: it "does not extrapolate trends when future values fall outside the range of the conditioning set" ([12] §6.1).

The wrapper of TabPFN-TS has moved since TabSil's forecaster copied it (`tabpfn-time-series` CHANGELOG, read 2026-12-06):

| | TabSil forecaster | TabPFN-TS 1.4.0 |
|---|---|---|
| Default model | the TabSil weights | the general TabPFN-3.5 checkpoint (since 1.3.0); the fine-tuned TabPFN-TS-3 checkpoint only by `model_path` |
| Context | last 4,096 steps | 32,768 (since 1.1.0) |
| Seasonal periods from the FFT | 5 | 12 (since 1.1.0) |
| Known covariates | as columns | also their lags (1 and one season) and a trailing mean (`KnownCovariateLagFeature`, added in 1.4.0 "as the first default TabPFN-TS feature") |
| Lags of the target | none | none |

The longer context was measured for TabSil and gave nothing (0.996 on the suite; `forecast-research.md`). The 12 periods and the covariate lags are not measured.

Where the tabular line stands on fev-bench (100 tasks, skill over Seasonal Naive). In the TabPFN-3 report, as of 2026-05, the SQL skill is 39.6 for TabPFN-TS on TabPFN v2, 43.1 for TabPFN-TS-3 and 47.3 for Chronos-2 ([1] Table 1). "TabPFN-TS" names the wrapper, and each of these values belongs to the model that the wrapper loaded. TabPFN-TS-3 is the wrapper with a checkpoint "fine-tuned on synthetic time-series data" (§3.3; its recipe is not published). The general TabPFN-3.5 checkpoint in the same wrapper, run with the settings of the TabPFN-TS-3 entry (a context of 32,768 steps and 12 seasonal periods), "places sixth, 1.1 points above TabPFN-TS-3 ... with no time-series finetuning" among 29 methods ([2] App. C.6). Its Figure 21 gives both skills: 44.2 (SQL) and 31.8 (MASE), against 43.1 and 30.6 for TabPFN-TS-3 and 48.7 and 37.4 for TimesFM-3, the first of that field. The wrapper's default has followed: "Default model is now TabPFN-3.5 in both `LOCAL` and `CLIENT` mode. `LOCAL` mode previously pinned the finetuned TabPFN-TS-3 checkpoint" (CHANGELOG, 1.3.0 of 2026-09-16). So the TabPFN-TS of today runs a general tabular checkpoint by default, as TabSil's forecaster does, and not the fine-tuned one that the 43.1 belongs to.

The board has moved since. The benchmark's repository [22] holds the result files of 67 methods and of Seasonal Naive (commit of 2026-12-05). Recomputed from them in the way of the repository's `leaderboard` function (per task the error over that of Seasonal Naive, clipped to 0.01 and 100, a missing task counted as Seasonal Naive, and one minus the geometric mean over the tasks), the SQL and MASE skills are 53.5 and 43.0 for Chronos-3 (Large), the first of the 67; 49.0 and 37.8 for TimesFM-3 (25th); 47.3 and 35.5 for Chronos-2 (33rd); 43.1 and 30.6 for TabPFN-TS-3 (45th); and 41.5 and 29.8 for TabPFN-TS on TabPFN v2 (50th, on 99 of the 100 tasks), which differs from the 39.6 of 2026-05. The recomputation leaves out the leaderboard's treatment of models that were trained on a task's dataset; none of the five methods named here is marked as such on any task. The leaderboard page itself was not read.

- **Difference.** TabSil's general weights have no temporal structure in their prior; TabPFN-3.5's have, and need no forecasting fine-tune to match the one TabPFN-3 needed.
- **Prediction.** The gap to the TabPFN-TS line closes with temporal splits in training; the gap from that line to the time-series models (4 skill points from TabPFN-TS-3 to Chronos-2, and 10 to Chronos-3 (Large) in the current files) is the formulation's and does not.
- **Measurement.** The first half agrees: the sorted-split pilot gives SQL ratios of 0.943 and 0.936 against 1.5 and reaches TabPFN-TS (v2)'s Elo on the 10-task suite (1584 and 1605 against 1604) (`forecast-research.md` §3, §4.1). The second half is not tested.
- **Not known.** Whether one set of weights can hold both (the mixed fine-tune); what lags of the target or the 12 periods add in TabSil's wrapper; anything beyond the 10 tasks, whose Elo interval is ±150 to ±230.

### D.10 The axes in one table

| Axis | Difference | What it predicts | Measurement | Open |
|---|---|---|---|---|
| Cell encoder | none in kind (TabPFN-3.5's, twice as wide) | rank features saturate beyond the context's range | D1 agrees, not isolated | effect of ECDF features alone |
| Column/row layout | interleaved: the whole context state is needed between block pairs | wide large tables are bound by memory and copies | 73% of the time is copies; 1M × 771 does not fit | the recompute path and subset summaries are not built |
| Temperature and length | $a_h \log n$, no constant, no bound; trained to 8,293 rows | regression loses far beyond the trained range; classification degrades gracefully | the temperature alone costs 18%; a cap of the key count, or the stage-3 weights, remove the loss; classification needs its temperature | the other forms beyond their trained lengths; why grouped tables want softer attention |
| Output head | quantiles read as buckets, clipped inverse, saturating target code | predictions stay in the context's target range | D1's cap measured; TabArena regression is strong | heavy-tailed targets |
| Prior | no time, no groups, targets within 4 sd | weak where test rows are not exchangeable | forecasting yes; temporal splits are mostly size; grouped splits are their own effect | mixed training |
| Curriculum | no stage 3 | the loss point moves with the trained length | agrees: gone at 200,000 rows, back at 500,000 | steps and rows needed |
| Ensemble | shared or per-member subsamples | per-member recovers variance, not bias | 22 of 22; classification still needs rows | similarity selection |
| Tasks and precision | one model, shared temperatures, bf16 | regression may want its own temperature | refuted at 10,000 rows | separate models |
| Forecasting | time features only, one series, no lags | the gap to TabPFN-TS closes with temporal splits; the gap to series models does not | the first half measured | the second half |

## Appendix E. The context-length study in full

Appendix C.6 shows that regression gets worse on long contexts where classification keeps improving. This appendix is the full study behind section 6. It derives what the temperature of appendix A.6 does as the context grows (E.1 to E.4), states the hypothesis that it causes the loss (E.5), tests it against four alternatives with inference-only experiments on existing weights (E.6 and E.7), and restates the decision rule that was fixed for each experiment before it ran (E.8).

### E.1 The logit

From appendix A.6: the logit of key $i$ is $s_i = \tau c_i$ with $c_i = \cos(q, k_i) \in [-1, 1]$ and $\tau = \gamma_h \log n$, $\gamma_h = 8 a_h$. So $e^{s_i} = n^{\gamma_h c_i}$: a key's unnormalized weight is a power of the number of keys.

### E.2 A fixed set of relevant keys: dilution

Let $k$ keys be relevant with cosine $c_r$ and the other $n - k$ have cosine $c_0$, with gap $\Delta = c_r - c_0$. The attention mass on the relevant keys is

$$
m(n) = \frac{k n^{\gamma_h c_r}}{k n^{\gamma_h c_r} + (n - k) n^{\gamma_h c_0}} = \frac{1}{1 + \frac{n - k}{k} n^{-\gamma_h \Delta}}
$$

For fixed $k$, $m(n) \to 1$ if $\gamma_h \Delta > 1$ and $m(n) \to 0$ if $\gamma_h \Delta < 1$. With a temperature that does not grow with $n$, the mass is $1 / (1 + (n-k) e^{-\tau \Delta} / k) \to 0$ for every gap. This is the dilution that a factor $\log n$ exists to prevent (SSMax, as quoted in [3] §3: the factor "counteracts the linear growth of the softmax denominator"). With the learned values (`c01_attention_length.py`):

| Head | $a_h$ | $\gamma_h$ | Keeps a fixed set of keys if the cosine gap exceeds |
|---|---|---|---|
| Mean row ICL head | 0.198 | 1.58 | 0.63 |
| Largest row ICL head | 0.722 | 5.8 | 0.17 |
| Mean head of the first row ICL layer | 0.056 | 0.45 | 2.2 (never: a gap is at most 2) |

So the first row ICL layer averages over the context whatever its length, and only the sharper heads of later layers can hold on to a fixed handful of rows.

### E.3 A relevant set that grows with the context: sharpening

If the rows near a query are a share $\rho$ of the context (rows drawn independently, as in the prior), $k = \rho n$ and

$$
m(n) = \frac{1}{1 + \frac{1 - \rho}{\rho} n^{-\gamma_h \Delta}} \to 1 \quad \text{for every } \gamma_h \Delta > 0
$$

For $\rho = 1\%$ and $\gamma_h \Delta = 0.3$ the mass is 0.07 at 1,000 keys, 0.13 at 8,293, 0.28 at 200,000 and 0.39 at a million. A temperature proportional to $\log n$ makes every head with a positive $a_h$ more selective as the context grows, without limit, also where no dilution threatened.

How many keys remain is the effective number $n_{\text{eff}} = (\sum_i w_i)^2 / \sum_i w_i^2$. Two toy models bracket it (`c01_attention_length.py`; both are assumptions about how the cosines are spread, not properties of the model):

- **Independent Gaussian scores**, $c_i \sim N(0, s^2)$: $n_{\text{eff}} = n e^{-(\gamma_h s \log n)^2}$ while $\gamma_h s \log n$ is small against $\sqrt{\log n}$; the share $n_{\text{eff}}/n$ falls faster than any power of $n$, and beyond $\log n_c = 2/(\gamma_h s)^2$ a handful of keys carry the sum whatever $n$ is (the freezing of a random-energy model). For $\gamma_h s = 0.12$: $n_{\text{eff}}/n$ = 0.50, 0.30, 0.15, 0.06 at $10^3$ to $10^6$ keys. With the temperature fixed at its value for 8,293 keys instead, $n_{\text{eff}}/n$ stays at 0.31.
- **Keys on a manifold of dimension $p$** (uniform on a sphere, the query on it): the kernel $e^{\tau \cos}$ has width $\tau^{-1/2}$ and $n_{\text{eff}} \propto n \tau^{-p/2}$: it grows almost in proportion to $n$, and nothing freezes.

Which of the two a head resembles is an empirical matter. Appendix E.7 measures $n_{\text{eff}}$ per layer and head at 10,000, 50,000 and 200,000 rows.

### E.4 Why classification and regression can differ

The two outputs read the attention differently.

- The classification output is a convex combination of the context's labels (appendix A.5). Whatever the attention weights are, at any $n$, it is a probability vector made of observed labels. If the attention is sharper than it was in training, the estimate is that of fewer neighbours: more variance, but still a nearest-neighbour estimate, and more rows put nearer neighbours within reach.
- The regression output is a linear map of the test row's final vector. That vector is the result of 24 layers of attention-weighted sums of values, and nothing constrains the quantiles to lie among the context's targets. The linear head was fitted to the distribution of final vectors that contexts of at most 8,293 rows produce. A shift in the sharpness of 24 layers shifts that distribution, and the head extrapolates.

So the same shift should cost regression more than classification, and classification should keep its gain from more rows. The records agree in sign for both: on the large tables regression is 6% worse at 200,000 rows than at 50,000, and classification improves from 10,000 to 50,000 to 200,000 rows (appendix C.6). Appendix E.7 tests the mechanism for both tasks.

### E.5 The temperature beyond its trained range

The parametrization contains $n$ explicitly in one place, the temperature, in the column summaries, the row ICL and the decoder. Everything else sees $n$ only through the set of keys. The trained range of $\log n$ ends at 9.02:

| Weights | Longest trained context | 50,000 rows | 200,000 | 500,000 | 1,000,000 |
|---|---|---|---|---|---|
| Stage 1 only | 921 rows ($\log n$ = 6.83) | 1.58 | 1.79 | 1.92 | 2.02 |
| 1.5 (stage 2) | 8,293 (9.02) | 1.20 | 1.35 | 1.45 | 1.53 |
| Stage-3 trial | 48,600 (10.79) | 1.00 | 1.13 | 1.22 | 1.28 |

(the factor by which $\log n$, and with it every temperature, exceeds its largest trained value).

**The hypothesis (H1).** Beyond the trained range the attention is sharper than anything the rest of the network was trained with, and the regression readout pays for it. What the development records showed before the experiments of this appendix:

- The same weights with and without a cap. The stage-1 weights of v1 read with the context capped at 1,024 rows against the full context: regression error 0.873 (the full context is worse), classification 1.357 (the full context is better), pooled over 99 datasets (`v2-experiment-results.md`, phase 0.2).
- More training makes it worse beyond the trained length. Within stage 1, from 25,000 to 250,000 steps, regression improves on tables of at most 1,100 rows (0.96) and gets worse on tables above 2,500 rows (1.68) (`v2-experiment-plan.md` §1.2). The better the network is fitted to its length, the more it loses beyond it.
- The 1.5 weights: regression is best near 50,000 rows (appendix C.6).
- Where the loss sets in. The stage-1 weights are level with 1.5 up to about 2,500 rows, a factor 1.15 in $\log n$ (`v2-top5-results.md`, "the stage-1 end with the full context"; this compares two sets of weights, so the lengths are mixed with the training); the 1.5 weights are best near 50,000 rows, 1.20. These are two points. Read as a rule ("the loss begins near 1.2 times the trained $\log n$"), they would put the stage-3 weights' best context near 420,000 rows. That is a guess with two points behind it.

**An identity that separates the temperature from the information.** If every context row appears $k$ times, every softmax over the context has each key $k$ times, and

$$
\frac{\sum_{\text{copies}} e^{s_i}}{\sum_j k e^{s_j}} = \frac{e^{s_i}}{\sum_j e^{s_j}}
$$

so every attention output over the context is that of the rows taken once: in the column summaries, in the row ICL (copies of a row have equal vectors, by induction over the layers) and in the decoder. The cell statistics (mean, standard deviation, midranks) do not change under repetition either. The one thing that changes is the number of keys the temperature reads, $kn$ instead of $n$. So a context of $n$ rows with the temperature of $kn$ keys is exactly a context of $n$ rows repeated $k$ times: the information of $n$ rows at the sharpness of $kn$ (tested in float64 on a small model for $k = 2, 3$, both tasks: `training/tests/test_report_diagnostics.py`). Arm (b) of appendix E.6 uses it to change the temperature of a context without changing its rows.

### E.6 Experimental design

Every experiment of this appendix is inference with existing weights; nothing is trained. The expectation and the decision rule of each were written down before it ran. Appendix E.8 lists them with their outcomes, including the two cases where a result missed its rule's threshold by a hair.

**Setting.** BeyondArena, five of its nine large regression datasets: `rossmann_store_sales` (3 splits), `electric_motor_temperature_prediction`, `climate_model_weather_forecasting_1m`, `mercari_price_suggestion_1m` and `allstate_claims_severity` (1 split each); 7 splits. One H100 per run, seed 0, one random context per fit shared by the 8 members, the 1.5 weights unless stated. With the same seed an arm draws the same context rows and the same member seeds as its reference, so the two differ only in what the arm changes. The other four large regression datasets were left out of the first experiments, three for their cost or because the context length hardly moves them and one because its contexts are shorter than 200,000 rows; appendix E.7 adds them.

**References.** The error is the RMSE, and the unit is $G$ of appendix C.1 over the five datasets.

| Context of the 1.5 weights | Error against the 200,000-row control |
|---|---|
| 200,000 rows (the control: the BeyondArena run of appendix C.3) | 1 |
| 50,000 rows | **0.913**: rossmann 0.784, electric_motor 0.895, climate 0.960, mercari 0.960, allstate 0.982 |
| 10,000 rows | 0.918: 0.855, 0.767, 1.000, 0.994, 0.998 |
| 50,000 rows, seed 1 against seed 0 | 1.008 (rossmann 1.050, the others within 0.5%) |

So on these five the 200,000-row context is 9.5% worse than the 50,000-row one. The **recovery** of an arm read at 200,000 rows is $\rho = \ln G_{\mathrm{arm}} / \ln 0.913$: 1 means the arm at 200,000 rows is as good as 50,000 rows, 0 that it changes nothing.

**Resolution.** Same-seed pairs have no seed noise, but any change of the computation moves every dataset a little, and a reseed moves $G$ by 0.8% (rossmann by 5%). A change is read as an effect when $G$ moves by more than 1%, and a single dataset when it moves by more than 3% (5% for rossmann). The effect to explain is 9.5%.

**Hypotheses.**

- **H1, the temperature beyond its trained range** (appendix E.5). The trained range ends at 8,293 context rows; 200,000 rows put every temperature at 1.35 times its largest trained value.
- **H2, precision.** bf16 rounding in an attention over 200,000 keys.
- **H3, the code path.** At 200,000 rows the wider tables keep the cell state on the host and the larger attentions may run on another kernel than at 50,000 rows.
- **H4, one temperature for two tasks.** The row ICL's $a_h$ is shared by classification and regression; regression might want softer attention at every length.
- **H5, distribution shift.** On temporal and grouped splits the test rows differ from the training rows, and sharper attention fits the training rows' local structure more closely. Against it from the start: the two random-split tables also prefer 50,000 rows.

**Arms and what each hypothesis predicts** ("recovers" means $\rho$ clearly above 0, "worse" a $G$ clearly above 1 against the arm's reference).

| Arm | Context | H1 | H2 | H3 | H4 | H5 |
|---|---|---|---|---|---|---|
| (a3) the key count that the temperatures read is capped at 8,293 in the row ICL and the column summaries | 200,000 | recovers | no change | no change | recovers | recovers on temporal and grouped tables only |
| (a1) the cap in the row ICL only | 200,000 | part of (a3) | no change | no change | as (a3) | as (a3) |
| (a2) the cap in the column summaries only | 200,000 | the rest of (a3) | no change | no change | small | as (a3) |
| (b) a 50,000-row context with the temperatures of 200,000 rows (by the identity of appendix E.5, each context row repeated 4 times) | 50,000 | worse, toward the control | no change | no change | worse | worse on temporal and grouped tables |
| (c) the stage-3 trial's weights, trained to 48,600 context rows | 200,000 | recovers: 200,000 rows are 1.13 times their trained $\log n$, not 1.35 | no change | no change | no change | no change |
| every $a_h$ times 0.8, and times 1.25 | 10,000 | no gain at either | no change | no change | 0.8 is better | no gain |
| a probe of the row ICL: the effective number of keys per layer and head for 64 test rows | 10,000, 50,000, 200,000 | $n_{\mathrm{eff}} / n$ falls with $n$ | | | | |

Checks of H2 (the whole forward pass in float32) and H3 (the state on the GPU, another attention kernel) were planned and not run: arms (a3) and (c) go through the same code path in the same precision as the control and show no loss, which closes both.

**Further experiments**, added as the first results came in, each with its rule in appendix E.8: the cap at 20,000 and at 50,000 keys; the stage-3 weights at 50,000 and at 500,000 rows, at 500,000 rows with a cap, and at the trial's halfway checkpoint; the probe with the stage-3 weights; both remedies on six large classification datasets; the cap on the four regression datasets left out; the cap on TabArena; the capped model at 500,000 rows and at all rows; a context of 200,000 rows per member with the cap against one of 50,000 rows per member; and softer attention on BeyondArena's grouped datasets.

**Implementation.** `training/scripts/eval.py --log-n` rescales or caps the key count that the temperatures of a group of attentions read (row ICL, column summaries, decoder, row blocks), and `--attention-stats` records the probe (`training/scripts/report_checks/diagnostics.py`). Both are off by default and leave the default evaluation's fingerprint unchanged. That a cap equals a repetition of the context is tested in float64 on a small model (`training/tests/test_report_diagnostics.py`).

**Compute.** 27 runs on one H100 each, 16.0 H100-hours in all by the job records.

### E.7 Results

Every split ran in every experiment; none failed or was imputed. A run with the control's setting reproduces the control's errors bit for bit on another node type.

Error over the 200,000-row control of the 1.5 weights:

| Dataset | 1.5 at 50,000 rows | 1.5 at 10,000 | (b) 50,000 rows, temperature of 200,000 | (a3) both capped | (a1) row ICL capped | (a2) summaries capped | (c) stage 3 at 200,000 | Stage 3 at 50,000 |
|---|---|---|---|---|---|---|---|---|
| rossmann_store_sales (temporal) | 0.784 | 0.855 | 0.979 | 0.805 | **1.526** | 1.223 | 0.769 | 0.788 |
| electric_motor_temperature (grouped) | 0.895 | 0.767 | 0.972 | 0.813 | 0.857 | 1.104 | 0.988 | 0.922 |
| climate_model_weather_1m (temporal) | 0.960 | 1.000 | 1.238 | 0.972 | 0.945 | 1.324 | 0.920 | 0.964 |
| mercari_price_suggestion_1m (random) | 0.960 | 0.994 | 1.068 | 0.952 | 0.959 | 1.107 | 0.939 | 0.960 |
| allstate_claims_severity (random) | 0.982 | 0.998 | 1.167 | 0.994 | 0.985 | 1.163 | 0.976 | 0.981 |
| **G, five datasets** | 0.913 | 0.918 | 1.080 | **0.9036** | 1.031 | 1.181 | **0.9145** | 0.920 |
| G, the four ungrouped | 0.918 | 0.959 | 1.109 | 0.928 | 1.080 | 1.202 | 0.897 | 0.919 |

**The temperature alone reproduces the loss, and more (arm b).** With the same 50,000 rows and the temperatures of 200,000, the error is 1.182 times that of the 50,000-row context (interval 1.116 to 1.248), worse on 5 of 5 tables: climate 1.289, rossmann 1.249, allstate 1.188, mercari 1.112, electric_motor 1.086. The loss at 200,000 rows is 9.5%, so the temperature's share is $\ln 1.182 / \ln 1.095 = 1.8$ times the net loss. The rest is the rows: at the same temperature, 200,000 rows are 7.4% better than 50,000. H1 is confirmed for regression.

**Holding the temperatures at a trained value removes the loss, with no training (arm a3).** $G$ 0.9036 (interval 0.836 to 0.977), 5 of 5 better; recovery 1.12. The 1.5 weights at 200,000 rows with the cap are 1.1% better than at 50,000 rows without it.

**The two attentions must be capped together (arms a1, a2).** With the row ICL alone capped, four tables recover and `rossmann_store_sales` is 53% worse. With the column summaries alone capped, every table is worse ($G$ 1.181, interval 1.117 to 1.257). With both capped rossmann is 0.805. So what breaks is the combination that no training table contains: column summaries at the temperature of one length feeding a row ICL at that of another.

**Where the cap sits.** Both temperatures capped, 200,000 rows:

| Setting | G, five datasets | Four ungrouped | electric_motor (grouped) | rossmann | climate | mercari | allstate |
|---|---|---|---|---|---|---|---|
| Cap at 8,293 keys (a3) | 0.9036 | 0.928 | 0.813 | 0.805 | 0.972 | 0.952 | 0.994 |
| Cap at 20,000 | 0.9044 | 0.912 | 0.877 | 0.784 | 0.948 | 0.942 | 0.986 |
| Cap at 50,000 | 0.9070 | 0.906 | 0.910 | 0.787 | 0.931 | 0.939 | 0.981 |
| No cap, a 50,000-row context | 0.9133 | 0.918 | 0.895 | 0.784 | 0.960 | 0.960 | 0.982 |
| No cap, stage-3 weights at 200,000 rows | 0.9145 | 0.897 | 0.988 | 0.769 | 0.920 | 0.939 | 0.976 |

- Over the five datasets the three caps are equal (within 0.4%), and equal to the short context.
- A higher cap is better for the ungrouped tables and worse for the grouped one, monotonically. At 50,000 keys the ungrouped tables are 1.3% better than with a 50,000-row context: that is what four times the rows are worth at the same temperature.
- The cap at 50,000 keys is the value used in the experiments below. It was chosen after these five tables were seen, so its 1.3% is an optimistic figure; the experiments on other tables follow.
- One cap has to serve both kinds of split, since the kind is not known at inference. The value that is best for the ungrouped tables costs the grouped one 12% against the cap at 8,293.
- Chosen per table on the test error, an upper bound for any per-table calibration, the best of the three caps gives $G$ 0.886 against 0.904 for the best common cap. Nearly all of that is the grouped table; on the four ungrouped ones the choice adds 0.1%.

**All nine large regression datasets.** With the four datasets left out (`maps_router_eta_1m` 0.948, `cooking_time_1m` 0.977, `delivery_eta_1m` 0.993, `sf_permit_time` 0.993 against the control), the cap at 8,293 keys gives $G$ 0.936 over the nine (interval 0.889 to 0.980), 9 of 9 better than the control, against 0.939 for a 50,000-row context. Capped long context over short context: 0.997 (interval 0.972 to 1.013). The eight ungrouped tables are 0.8% worse with the cap at 8,293 and the grouped one 9% better.

**Training on longer tables removes the loss by another route (arm c).**

- The stage-3 weights at 200,000 rows: $G$ 0.9145 (interval 0.836 to 0.973), 5 of 5 better; recovery 0.985. At 50,000 rows they are level with 1.5 (1.007, interval 1.000 to 1.019), which is why the trial showed nothing on TabArena.
- Their $a_h$ differ from 1.5's by at most 0.0014 (appendix A.6), and the probe below finds the same attention shares in both sets of weights. So stage 3 did not soften the attention. It changed what the network does with attention this sharp.
- The loss is already gone at the trial's step 1,000, the halfway point of its 2,000-step cosine: $G$ 0.9175 (interval 0.840 to 0.975), each table within 1% of the end weights. The stage-3 weights are one run, and their halfway checkpoint is not the end of a stage of half the length.
- On the four ungrouped tables the stage-3 weights are 2.3% better than a 50,000-row context of the 1.5 weights, and 1.0% better than the capped 1.5 weights. On the grouped table they are the worst arm measured (0.988).
- **The loss returns one level up.** At 500,000 rows, 1.22 times the stage-3 weights' trained $\log n$, `rossmann_store_sales` is 1.162 against their own 200,000-row result and `mercari_price_suggestion_1m` 1.009. Training to 60,000 rows moved the loss from between 50,000 and 200,000 rows to between 200,000 and 500,000. A stage buys contexts up to a few times its own length and no further.
- **The cap carries these weights further too.** With both temperatures capped at the stage-3 weights' trained maximum (48,600 keys), rossmann at 500,000 rows is 1.022 against their 200,000-row result, where the uncapped one was 1.162. The cap is the general device: each set of weights is capped at a length it was trained to.

**Inside the trained range the learned temperatures are where regression wants them (H4).** At 10,000 rows, against the 10,000-row context: every temperature of the row ICL and the column summaries times 0.8 gives $G$ 1.074 (only the grouped table is better, 0.904; rossmann 1.412, climate 1.064, mercari 1.030, allstate 1.020); times 1.25 it gives 1.273 (climate 1.510, rossmann 1.385, allstate 1.266, electric_motor 1.160, mercari 1.091). H4 is refuted: a temperature of its own for regression is not a remedy. The two arms also bracket the sensitivity: 25% above the trained temperature costs 27%, 20% below costs 7%.

**What the attention does.** The probe: median over heads of $n_{\text{eff}}/n$ by layers, for the first 64 test rows of every prediction, on `rossmann_store_sales` / `climate_model_weather_forecasting_1m`.

| Row ICL layers | 10,000 rows | 50,000 | 200,000 | 200,000, both capped (a3) | 50,000 at the temperature of 200,000 (b) | 200,000, stage-3 weights |
|---|---|---|---|---|---|---|
| 0 | 0.94 / 0.95 | 0.92 / 0.93 | 0.91 / 0.91 | 0.94 / 0.94 | 0.91 / 0.91 | 0.913 / 0.915 |
| 1 to 5 | 0.62 / 0.65 | 0.53 / 0.55 | 0.48 / 0.47 | 0.61 / 0.67 | 0.47 / 0.45 | 0.481 / 0.469 |
| 6 to 11 | 0.29 / 0.30 | 0.22 / 0.22 | 0.16 / 0.15 | 0.34 / 0.34 | 0.17 / 0.15 | 0.158 / 0.145 |
| 12 to 17 | 0.22 / 0.24 | 0.13 / 0.14 | 0.079 / 0.099 | 0.22 / 0.26 | 0.092 / 0.099 | 0.077 / 0.095 |
| 18 to 23 | 0.22 / 0.24 | 0.17 / 0.16 | 0.12 / 0.13 | 0.23 / 0.25 | 0.19 / 0.17 | 0.127 / 0.128 |

- The first layer averages over the context, as its temperatures said it would (appendix E.2).
- The share of the context a head attends to is set by the temperature, not by the rows: 200,000 rows and 50,000 rows at the temperature of 200,000 have the same shares in the first 18 layers, and 200,000 rows with the cap have the shares of 10,000 rows.
- Nothing freezes. In layers 12 to 17 the median head attends to 2,169, 6,563 and 15,738 keys at 10,000, 50,000 and 200,000 rows on rossmann; heads with fewer than 10 keys are 1% to 3% of a layer group at 200,000 rows. The toy model of independent scores (appendix E.3) is wrong for this network; the manifold model fits the middle layers with a dimension of 6 to 8.5.
- So the loss is not a shortage of keys. What moves is the share, from 0.22 at the longest trained context to 0.08, and the regression readout is that sensitive to it: in arm (b) a drop from 0.13 to 0.09 costs 18%.

**Longer contexts under the cap.** The 1.5 weights with the cap at 50,000 keys, against the same setting at 200,000 rows:

| Context | rossmann_store_sales | mercari_price_suggestion_1m |
|---|---|---|
| 500,000 rows | 0.992 | 0.996 |
| All rows (728,478 to 802,996; 1,000,000) | 0.986 | 0.995 |

With the cap the released weights read up to a million rows without the loss. The rows beyond 200,000 add 0.5% to 1.4%, inside what one dataset resolves. One split of a million rows takes 2,537 s for the 8 members, as the cost model of appendix B.3 says.

**The cap as a setting, against the short context.** A context of 200,000 rows per member with the cap at 50,000 keys, against one of 50,000 rows per member without it (the setting of appendix C.6), on the nine large regression datasets: $G$ 1.004 (interval 0.998 to 1.013), 2 better and 7 worse. The eight ungrouped tables are level (1.000) and the grouped one is 3.8% worse. The long capped context takes 3.5 times the time (6,291 s against 1,815 s of fit and predict). So with a context per member, four times the rows per member add nothing to regression: the 8 members of the short setting already read 400,000 distinct rows between them. The 1.3% that the cap at 50,000 keys gained over a short context when all members shared one context does not carry over.

**Classification.** On six large classification datasets (10 splits) at 200,000 rows, against the control:

| Arm | G (interval) | The two grouped tables | The four others |
|---|---|---|---|
| Stage-3 weights | 0.9902 (0.982 to 0.997), 6 of 6 better | covertype 0.973, sepsis_prediction_1m 0.982 | 0.995, 0.995, 0.998, 0.998 |
| Cap at 8,293 keys in the row ICL, the column summaries and the decoder | 1.008 (0.961 to 1.057), 2 of 6 better | covertype 0.913, sepsis_prediction_1m 0.947 | 1.023, 1.033, 1.070, 1.074 |

Training on longer tables helps classification by about 1%, most of it on the grouped tables. The cap is level on average, and the average is two opposite effects: the grouped tables gain 7% and the four others lose 5%. Classification needs its temperature. For classification the temperature was changed only with the cap at 8,293 keys and with the decoder capped as well: a cap at 50,000 keys, and a cap that leaves the decoder alone, are not measured.

**TabArena.** The cap at the trained maximum (8,293 keys, in all three attentions) on TabArena's 17 datasets with more training rows than that, all 153 splits, against the every-split run of appendix C.2:

| Task | Datasets | G | Interval | Better / worse |
|---|---|---|---|---|
| Regression | 6 | 1.0103 | 1.003 to 1.018 | 1 / 5 |
| Classification | 11 | 1.0704 | 1.026 to 1.129 | 0 / 11 |

In both tasks the loss grows with the table's rows (rank correlation 0.89 and 0.65): `physiochemical_protein` 1.027 and `diamonds` 1.019 among the regression tables, `customer_satisfaction_in_airline` 1.298 and `APSFailure` 1.210 among the classification ones. On these tables, 8,456 to 35,960 rows for regression and up to 100,000 for classification, the temperatures above the trained range are the better ones. So the loss on long regression contexts is not the extrapolation as such. It begins near 1.2 times the trained $\log n$, and below that the growth of the temperature with $n$ still helps. A cap for regression therefore belongs above TabArena's tables: 50,000 keys change none of them (the largest has 35,960 training rows).

**Grouped tables.** The three grouped tables among the 22 large datasets prefer softer attention than they get, in both tasks: `electric_motor_temperature_prediction` is best at the lowest cap (0.813, 0.877, 0.910 as the cap rises) and gains 10% from temperatures times 0.8 at 10,000 rows, where every ungrouped table loses; `covertype` and `sepsis_prediction_1m` gain 9% and 5% from the cap that costs the ungrouped classification tables 5%. This was found after the fact on three tables. An experiment on tables that played no part in the finding does not confirm it as a property of grouped tables in general. On BeyondArena's fourteen grouped datasets below 100,000 training rows, every temperature times 0.8 gives $G$ 0.968 against the control (interval 0.889 to 1.028; 9 better, 5 worse). One dataset carries it (`video_game_fps_prediction`, 0.601); the other thirteen are level (1.004). The three large grouped tables gain again with this form of softening (0.870, 0.901 and 0.967). So softer attention helps large grouped tables, not grouped tables as such. Every reading of this paragraph is for the input that TabSil has in the harness: the group column is among the features, a category in the context and an unseen one, encoded as missing, in every test row (appendix C.3). Whether the preference holds without that column is not measured.

### E.8 Decision rules

Each experiment's expectation and decision rule were written into this repository before the experiment ran. They are restated here with the outcome. Two outcomes missed a threshold narrowly; the rule's verdict as written and the observation are both given, and no rule was changed afterwards.

**The first experiments** (arms of appendix E.6).

- **(c), the stage-3 weights at 200,000 rows.**
  - *Rule.* Recovery of at least 0.3 with $G$ below 0.99: a longer training length moves the loss, and a long-context stage is a candidate. $G$ within 1% of 1: stage 3 as trained gives no support at 200,000 rows either.
  - *Outcome.* $G$ 0.9145, recovery 0.985: the first.
- **(a1) to (a3), the cap.**
  - *Rule.* Recovery of (a3) of at least 0.3: the extrapolated temperature is a cause, and the split between (a1) and (a2) says where. Within ±0.11: H1 is not the cause as stated.
  - *Outcome.* Recovery 1.12: a cause. Neither attention alone: (a1) and (a2) are each worse than no cap.
- **(b), the temperature of 200,000 rows on 50,000 rows.**
  - *Rule.* Worse than the 50,000-row context by more than 1%: the temperature alone, with the information of 50,000 rows, reproduces part of the loss. Within 1%: the loss needs the extra keys, not the temperature.
  - *Outcome.* 1.182: the temperature alone reproduces 1.8 times the net loss.
- **The check of H3** (the cell state on the GPU and another attention kernel) **and of H2** (the forward pass in float32).
  - *Rule.* H3: any dataset beyond 1% means the large-table path changes values. H2: rossmann below 0.97 against the control means precision is a cause.
  - *Outcome.* Not run. Arms (a3) and (c) use the control's path and precision and show no loss.
- **H4, every $a_h$ times 0.8 and times 1.25 at 10,000 rows.**
  - *Rule.* Times 0.8 better than the reference by more than 1%: regression wants a softer temperature inside the trained length. Otherwise H4 is closed.
  - *Outcome.* 1.074 and 1.273: closed.
- **The probe.**
  - *Rule* (descriptive). If $n_{\text{eff}}$ grows in proportion to $n$ in every layer, the sharpening that H1 rests on is absent.
  - *Outcome.* The share $n_{\text{eff}}/n$ falls with $n$, from 0.22 to 0.08 in the middle layers.

**The further experiments.**

- **The stage-3 trial at step 1,000, 200,000 rows.**
  - *Expected.* Between the 1.5 weights (1) and the end weights (0.9145).
  - *Rule.* Recovery of at least 0.7 ($G$ at most 0.939): half the trial was enough, and a stage of 500 to 1,000 steps is the next training candidate. Below 0.3 ($G$ at least 0.973): the second thousand steps did the work. In between: reported only.
  - *Outcome.* $G$ 0.9175, recovery 0.95: the first.
- **The stage-3 weights on six large classification datasets.**
  - *Expected.* Within 1% of the control.
  - *Rule.* $G$ at most 0.99 with its interval below 1: training at length helps classification on long contexts too. Within 1%: no such claim.
  - *Outcome.* $G$ 0.9902 (interval 0.982 to 0.997). By the rule as written this is "within 1%". The observation is a gain of about 1% on 6 of 6 tables with an interval that excludes 1.
- **The cap at 50,000 and at 20,000 keys.**
  - *Expected.* For 50,000 keys, $G$ against the control between 0.85 and 0.91.
  - *Rule.* At most 0.895 with every ungrouped table at or below its 50,000-row value: the cap is the setting for long regression contexts, ahead of the short context. Between 0.895 and 0.92: the cap removes the loss and adds nothing over a 50,000-row context; an equal alternative. Above 0.92: the loss returns between 8,293 and 50,000 keys, and the cap belongs at the trained maximum.
  - *Outcome.* 0.9070 and 0.9044: an equal alternative. The rule names no value inside that band.
- **The stage-3 weights with both temperatures capped at 48,600 keys, 500,000 rows, `rossmann_store_sales`.**
  - *Expected.* The loss against their 200,000-row result (1.162) disappears: at most 1.03.
  - *Rule.* At most 1.03: the cap is the general device. Above 1.10: something else binds at 500,000 rows.
  - *Outcome.* 1.022: the general device.
- **The probe with the stage-3 weights.**
  - *Expected.* The same shares as the 1.5 weights, within a tenth of their value.
  - *Rule* (descriptive). The same shares: stage 3 did not soften the attention. Shares larger by a fifth or more in layers 6 to 17: stage 3 learned through its queries and keys what a cap imposes.
  - *Outcome.* The same shares.
- **The cap at 8,293 keys on six large classification datasets** (row ICL, column summaries and decoder).
  - *Expected.* Worse than the control, $G$ between 1.00 and 1.05.
  - *Rule.* $G$ at least 1.01 with its interval above 1: the cap is for regression only. Within 1%: one rule can serve both tasks. At most 0.99: classification has a loss from the temperature that its gain from rows hides.
  - *Outcome.* $G$ 1.008 (interval 0.961 to 1.057). By the rule as written this is "within 1%". The observation is two opposite effects, 0.930 on the two grouped tables and 1.050 on the four others, and with the result on TabArena below the cap is not used for classification.
- **The cap at 8,293 keys on the four regression datasets left out.**
  - *Expected.* $G$ against the control between 0.96 and 0.98.
  - *Rule.* Over all nine, within 1% of the shared 50,000-row context (0.939) or better: the cap is an equal of the short context on every large regression table measured. Worse by more than 1%: it is not a substitute on the tables left out.
  - *Outcome.* 0.977 on the four; 0.936 over the nine: an equal.
- **More rows under the cap** (50,000 keys; 500,000 rows and all rows; `rossmann_store_sales`, `mercari_price_suggestion_1m`).
  - *Expected.* No loss from 200,000 rows to all rows; a gain of 0% to 3% per step.
  - *Rule.* Both tables within 2% of their 200,000-row value, or better, at all rows: with the cap the released weights read a million rows without loss. A rise of more than 5% on either: the cap does not hold beyond 200,000 rows.
  - *Outcome.* 500,000 rows: rossmann 0.992, mercari 0.996 of their 200,000-row values. All rows: rossmann 0.986, mercari 0.995. Both are within 2%, and better: with the cap the released weights read a million rows without loss.
- **The cap as a setting** (a context of 200,000 rows per member with the cap at 50,000 keys, against one of 50,000 rows per member without it, nine regression datasets).
  - *Expected.* Between level and 3% better.
  - *Rule.* At most 0.99 with its interval below 1: the capped long context replaces the short one as the regression setting for large tables. Within 1%: an equal alternative, and the short context stays for its speed. Worse: the short context stays.
  - *Outcome.* $G$ 1.004 (interval 0.998 to 1.013): an equal alternative, and the short context stays for its speed (the long one takes 3.5 times the time).
- **The cap at 8,293 keys on TabArena** (17 datasets, row ICL, column summaries and decoder).
  - *Expected.* Slightly worse: $G$ between 1.00 and 1.04 for each task.
  - *Rule.* $G$ at most 1.005 on the changed datasets of a task: a cap at the trained maximum is safe for that task on TabArena. Worse: the cap must sit above TabArena's tables for that task.
  - *Outcome.* Regression 1.0103, classification 1.0704: above TabArena's tables.
- **Softer attention on grouped tables** (BeyondArena's 17 grouped datasets that run, every temperature times 0.8).
  - *Expected.* If the preference is general, $G$ at most 0.97 on the fourteen datasets below 100,000 rows, which played no part in the finding. If it belongs to long contexts, level or worse.
  - *Rule.* $G$ at most 0.98 with its interval below 1 on the fourteen: an option for tables declared grouped is worth building. Level or worse: the preference belongs to long contexts.
  - *Outcome.* On the fourteen: $G$ 0.968 (interval 0.889 to 1.028), 9 better and 5 worse. The interval includes 1, so the condition for building the option is not met; one dataset (`video_game_fps_prediction`, 0.601) carries the mean, and the other thirteen are level (1.004). On the three large tables: 0.912, 3 of 3 better. The preference belongs to long contexts.

## Appendix F. Reproducibility

- **Model and inference.** `src/tabsil/models/column_row_transformer.py`, `src/tabsil/inference/`, `src/tabsil/recipe.py`. The released weights load with `from_pretrained("aiden-jeon/tabsil-1-5@v1.5")`.
- **Prior and training.** `training/src/tabsil_train/priors/`, `training/src/tabsil_train/training/`, `training/src/tabsil_train/recipe.py`.
- **Evaluation.** `training/scripts/eval.py` (`--suite tabarena`, `tabarena-lite`, `beyondarena`, `fev`, and the task suites); the model card gives the commands of appendix C.
- **Quantities read from the weights** (appendices A.6 to A.8 and B.2). `training/scripts/report_checks/weights_facts.py` opens weight files and runs no model; `weights_facts_job.json` is its job specification.
- **Derivations.** `training/scripts/report_checks/c01_attention_length.py` (appendices E.2 and E.3), `c02_context_sampling.py` (appendix D.7), `c03_state_cost.py` (appendices B.3 and D.2), `c04_quantile_tails.py` (appendix D.4). Each runs in seconds on a CPU and ends in assertions.
- **Experiments of section 6 and appendix E.** `training/scripts/eval.py --log-n` and `--attention-stats` with `training/scripts/report_checks/diagnostics.py`; job specifications `eval_report.yaml` (BeyondArena) and `eval_report_tabarena.yaml` (TabArena); `paired_large.py` in `training/scripts/large_tables/` pairs two runs; `attention_summary.py` summarizes the probe.
- **Tests.** `training/tests/test_report_diagnostics.py`, `training/tests/test_report_weights_facts.py`.

## Appendix G. Sources

**Read for this report** (arXiv HTML unless stated, on 2026-12-06; Figure 21 of [2], §7 and the tables of [15], and [22] on 2026-12-07): [1] §2, §2.4.1, §2.5, §3.3, Table 1, Figure 5; [2] §1, §2.2, §2.6, §3, App. C.2.3, App. C.6 with Figure 21; [3] §3, §4, §5, §8, App. B; [4] §2, §4, §5, §7, §8, §9, App. A.6, Table 2; [5] §2.4, §3.5, §3.6, one appendix paragraph; [6] §2, Figure 2; [7] §2.3; [8] §1, Figure 3; [9] §1; [10] results and limitations; [11] §5, App. D.4, App. F.5; [12] §3, §6.1; [13] §3; [14] abstract, §1; [15] §1, §7, Tables 15 and 18; [16] §1, §3; [17] §1 and section titles; [18] section titles; [19] abstract; [20] §1; [21]; [22] the result files of `benchmarks/fev_bench/results`, the model folders of the two TabPFN-TS entries and `fev.analysis.leaderboard`.

**Not read.** TabPFN-4's pages; the Causilo 1.5 card; the papers of Chronos-3, TimesFM-2.5 and TimesFM-3; the fev-bench leaderboard page; the appendices of [1] beyond the passages above (its training rows per stage were not found); App. H of [3]; the papers on context selection and compression (arXiv:2606.11473, arXiv:2611.37302, arXiv:2610.11784); the other tables of [15]; the numbers of [16] (its App. F), [17], [18] and [19]; arXiv:2510.25502; arXiv:2610.08118 (opened, the cited numbers not found); arXiv:2610.25558; FirePFN; Seldon; the code of [4]. No statement about another model in this report comes from a source that is not in the list above.
