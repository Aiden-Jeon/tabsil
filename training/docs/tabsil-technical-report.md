# TabSil 1.5: a technical report, and a component-by-component comparison with other tabular foundation models

**Status:** 2026-12-06. An internal report written to find directions for changing the model and retraining it, not a paper for publication. It trains nothing. Its diagnostic reads (section 8.3.7, written before they ran) are inference with existing weights, 9.23 so far (20 jobs; others are running) H100-h by the job records. The inference-only prescriptions for the same weaknesses are PR #72's and are only summarized here.

## 1. Abstract and contributions

TabSil 1.5 is one prior-fitted network of 222 million parameters for classification and regression: a Fourier and rank cell encoder, six interleaved pairs of a column block (256 inducing points) and a row block, a 24-layer in-context stage over row vectors, a retrieval decoder and a 999-quantile head, trained on synthetic tables of at most 10,240 rows. Its two known weaknesses are tables of 100,000 to a million rows and forecasting. This report writes the model down from its code and its weights (sections 2 to 7), compares it axis by axis with TabPFN-3 and 3.5, TabICLv2, Kumo-Tabular, Mitra-v2, LimiX-2, Causilo and, for forecasting, TabPFN-TS and Chronos-2, from their papers (section 8), tests what the comparison predicts with inference-only reads (section 8.3), and ranks what to build (section 9).

What it finds:

1. **The regression loss on long contexts is the attention temperature far outside its trained range.** Every attention over rows scales its logits by $a_h \log n$, and training ended at 8,293 rows. Up to about 50,000 rows (1.2 times the trained $\log n$) the growing temperature still helps. Beyond that it costs: giving a 50,000-row context the temperatures of 200,000 rows, with the rows unchanged, raises the error by 18% on five of five tables; the loss at 200,000 rows itself is 9.5% (section 8.3.8, arm (b) and the guard).
2. **Two remedies exist, and neither needs new training.** Capping the key count the temperatures read, in the row ICL and the column summaries together, removes the loss on five of five tables with no training, at any of three caps tried (capping one of the two alone is worse than capping neither). The discarded stage-3 weights (2,000 steps on tables of up to 60,000 rows) remove it too, with temperatures and attention shares unchanged: a different remedy, already in place halfway through those steps (arms (a3), (a1), (a2), (c) and the sweep). The cap also carries the stage-3 weights to 500,000 rows, where they lose 16% without it. On TabArena a cap at the trained maximum costs 1.0% on the regression tables above it and 7.0% on the classification ones, so the cap proposed is at 50,000 keys and for regression only, which changes no TabArena table.
3. **What retraining adds so far is small.** At 200,000 rows with the cap at 50,000 keys, the released weights are 1.3% better than with PR #72's 50,000-row context on the four regression tables that are not grouped. The stage-3 weights are another 1.0% better there, and about 1% better on six large classification tables. Grouped splits prefer soft attention and short contexts whatever the weights. On the yardstick of large tables (TabSil's error over TabPFN-3.5's on 22 datasets, 1.040 with PR #72) each measured candidate moves 0.4% to 1%, by an estimate from eleven tables. The stage-3 weights lose again at 500,000 rows (one table 16% worse than at 200,000): a stage buys contexts a few times its own length and no further.
4. **For wide tables the limit is the layout, and it has an exact way out.** Interleaving columns and rows means the cell state of the whole context must exist between block pairs: 158 GB at 200,000 × 771, 790 GB at a million. Recomputing instead of storing costs 3.5 passes in place of one, which by the measured constants is the time of today's host copies on one kind of node and 2.5 times less on the other, with no host memory (section 8.2). It is derived, not built.
5. **Forecasting has two separable gaps.** The prior never puts test rows beyond the context, which a short fine-tune on sorted splits repairs (measured before) and which TabPFN-3.5 handles in its general prior; and the formulation, a regression on features of time, cannot use the residual's memory, which no prior changes (section 8.9).
6. **Smaller facts from the weights:** the first in-context layer's temperatures have decayed to an average-everything regime (mean $a_h$ 0.19, 0.11, 0.056 over three generations of weights); the BF16 growth Kumo-Tabular guards against is absent; the code of a regression target saturates beyond a few standard deviations (sections 3.6, 3.7).

What it proposes, in order (section 9): for large tables, a cap on the key count the temperatures read, an inference change whose reads as a prescription are running; the recompute path; and, as options worth about 1% inside 200,000 rows, the existing stage-3 weights or a long-context stage of 500 to 1,000 steps. For forecasting, two wrapper reads and the full fev-bench, then sorted-split tables mixed into a short fine-tune against a same-steps control.

## 2. Problem setting and notation

A table is $n$ training rows with features and a target, and $m$ test rows whose targets are hidden. A member of the ensemble sees the table after its own preprocessing, with $c$ columns.

| Symbol | Meaning | Value in TabSil 1.5 |
|---|---|---|
| $n$, $m$ | training rows (the context), test rows (the queries) | trained up to $n = 8{,}293$ (section 4) |
| $c$ | columns one member reads | at most 768 original columns, plus count and identifier columns (section 5) |
| $E$ | width of a cell token | 256 |
| $G$ | cells per token | 3 (columns $j$, $j+1$, $j+3$, circular) |
| $B$ | interleaved column/row block pairs | 6 |
| $K$ | inducing points per column | 256 |
| $S$ | CLS tokens per row | 4 |
| $D = S E$ | width of a row vector | 1,024 |
| $L$ | row ICL layers | 24 |
| $H$, $d$ | heads and head width in the row ICL | 16, 64 (column and row blocks: 4 heads of 64) |
| $M$ | ensemble members | 8 |
| $a_h$ | learned temperature of head $h$ (`LogScale.head_scale`) | section 3.6 |

Sources: `src/tabsil/recipe.py:STRUCTURE`, `src/tabsil/models/column_row_transformer.py:ColumnRowTransformerConfig`.

**What is approximated.** TabSil is a prior-fitted network. Training draws tables from a prior over data-generating processes, splits each into context and query rows, and minimizes a proper loss of the query targets given the context. The minimizer is the conditional distribution of the hidden target given the query's features and the context, under the distribution of training tables: class probabilities for the cross-entropy, and the quantiles $F^{-1}(k/1000)$, $k = 1, \dots, 999$, for the pinball loss (`training/docs/v2-task-formulations.md`, Proposition 1, with the proof and its numerical check). Outside the tables the prior can produce, the loss constrains nothing (Proposition 3 there). Two facts about the training distribution matter throughout this report: no training table has more than 8,293 context rows, and every split is random, so no table has test rows that lie beyond the training rows in time or in a group.

## 3. The model

One network serves classification and regression. Only the target encoders, a pre-head MLP and the output layer are per task (`column_row_transformer.py:ColumnRowTransformer.forward`).

### 3.1 Cell encoder

Input $x \in \mathbb{R}^{(n+m) \times c}$. Per column $j$, with mean $\mu_j$ and standard deviation $\sigma_j$ of the training rows (`standardize_cells`, `ecdf_midrank`):

$$
z_{ij} = \mathrm{clip}\left(\frac{x_{ij} - \mu_j}{\sigma_j}, -100, 100\right), \qquad u_{ij} = \frac{\lvert\{i' \le n : x_{i'j} < x_{ij}\}\rvert + \tfrac12 \lvert\{i' \le n : x_{i'j} = x_{ij}\}\rvert}{n}
$$

A missing cell has $z = 0$, $u = 0.5$ and an indicator of $-2$; a column that is constant on the training rows has $z = 0$ and $u = 0.5$ everywhere. The token of feature $j$ holds the cells of columns $j$, $j+1$ and $j+3$ (mod $c$). With 32 learned frequencies $f$ and four harmonics (`FourierCellEncoder`):

$$
t_{ij} = \mathrm{LayerNorm}\Big( W_F \big[\sin(z f), \cos(z f)\big] + W_M \big[z, \text{indicator}, \sin(\pi k u), \cos(\pi k u)\big]_{k=1..4} \Big) \in \mathbb{R}^{E}
$$

Training rows also get the target: $t_{ij} \leftarrow t_{ij} + \mathrm{LayerNorm}(e(y_i))$, the same vector on every column, where $e$ is one vector per class (10 of them) or a linear map of $y$ (`TargetEncoder`).

Two properties follow from the definitions. The rank $u$ saturates at 0 or 1 outside the training rows' range, so two test values beyond the largest training value differ only in $z$. And the target code of a regression row is bounded: section 3.7.

### 3.2 Column block

Each column is a set of $n + m$ tokens. A column block (`InducedBlock`) has $K$ learned inducing points $I \in \mathbb{R}^{K \times E}$ and two attentions:

$$
I' = I + \mathrm{Attn}^{\log}\big(\text{queries } I; \text{ keys, values } h_{1..n, j}\big), \qquad h_{ij} \leftarrow h_{ij} + \mathrm{Attn}\big(\text{query } h_{ij}; \text{ keys, values } I'\big)
$$

each followed by a residual MLP of width $2E$, with pre-norm RMSNorms. The first attention (the summary) reads the training rows only and carries the temperature of section 3.6 with $n$ keys. The second (the spread) has $K$ keys and no temperature. Test rows read the summary and never each other.

### 3.3 Row block

Each row is a sequence of $S$ CLS tokens and $c$ feature tokens. A row block (`Block` with `rope_base`) is a self-attention over these $S + c$ tokens with rotary positions (base $10^5$) and the gated temperature, then an MLP. The CLS tokens carry over between row blocks; the last row block computes only the CLS outputs. The row vector is their concatenation after an RMSNorm, $r_i \in \mathbb{R}^{D}$.

The six column blocks and six row blocks alternate: column block 1, row block 1, column block 2, and so on (`_rows`). So the summary of column block $b \ge 2$ depends on every column of every training row through row block $b - 1$. Section 8.2 is about what this costs.

### 3.4 Row ICL

Training rows get a second target embedding, $r_i \leftarrow r_i + \mathrm{LayerNorm}(e'(y_i))$. Then $L$ layers (`Block` with `n_context`), each an attention and an MLP of width $2D$:

- a training row attends to all training rows, with $H = 16$ heads;
- a test row attends to the training rows only, and all its 16 query heads read the keys and values of the first head (`Attention.forward`, "multi-query"). So prediction needs, per layer and training row, one key and one value of width 64.

Both carry the temperature with $n$ keys.

### 3.5 Outputs

After an RMSNorm and a per-task residual MLP:

- **Classification** (`RetrievalDecoder`): with projections $W_q$, $W_k$ to 6 heads of width 64 (no normalization of $q$ and $k$ here) and attention weights $w^h_{i}$ of a test row over the training rows,

$$
p_{c} = \frac{1}{6} \sum_{h=1}^{6} \sum_{i=1}^{n} w^h_{i} \mathbf{1}[y_i = c], \qquad \ell_c = \log\big(\max(p_c, 10^{-5}) + 3 \cdot 10^{-5}\big)
$$

  The decoder has no parameter per class. Its output is a convex combination of the training labels for every $n$.
- **Regression** (`_quantile_head`): one linear layer to 999 values $\hat q_k$, trained with the mean pinball loss at the levels $k/1000$ (`quantile_distribution.pinball_loss`). They are not constrained to be sorted; inference sorts them.

### 3.6 Attention temperature

In the column summaries, the row blocks and the row ICL, $q$ and $k$ pass an RMSNorm without gain, so $\lVert q \rVert = \lVert k \rVert = \sqrt d$ per head, and the query is multiplied by $a_h \log n_{\text{keys}}$ (`LogScale`; the row blocks multiply also by the gate $\tanh(\mathrm{MLP}(q)) + 1$). With the kernel's $1/\sqrt d$, the logit of key $i$ is

$$
s_i = \frac{q \cdot k_i}{\sqrt d} a_h \log n = \tau \cos(q, k_i), \qquad \tau = a_h \sqrt d \log n = \gamma_h \log n
$$

so $\lvert s_i \rvert \le \tau$ and $e^{s_i} = n^{\gamma_h \cos(q, k_i)}$. The retrieval decoder scales its query by $a_h \log n$ too, without the normalization.

The learned values, read from the weight files without a forward pass (`training/scripts/report_checks/weights_facts.py`, Databricks job run `<job_id>`):

| Attention | Heads | Mean $a_h$ | Largest | $\gamma_h = 8 a_h$ at the mean |
|---|---|---|---|---|
| Column summary (6 blocks) | 24 | 0.299 | 0.778 | 2.4 |
| Row block (6 blocks, gated) | 24 | 0.177 | 0.279 | 1.4 |
| Row ICL (24 layers) | 384 | 0.198 | 0.722 (6 heads are negative, the lowest $-0.077$) | 1.6 |
| Row ICL, first layer | 16 | 0.056 | 0.282 | 0.45 |
| Retrieval decoder | 6 | 0.148 | 0.222 | (no norm) |

- The first row ICL layer has by far the lowest temperatures: 15 of its 16 heads are between 0.014 and 0.061. Its mean fell with the length of training: 0.189 in v1 (150K stage-1 steps), 0.107 in v1.2 (250K), 0.056 in 1.5 (500K) (the same job; v1 and v1.2 from the Hub tags `v1.1` and `v1.2`).
- Stage 2 moved no $a_h$ by more than 0.020 (the 500K-step stage-1 end against 1.5), and the stage-3 trial by more than 0.0014 (mean absolute change 0.0002). Whatever stages 2 and 3 teach about long contexts is not in these scalars.

### 3.7 The target code of a regression row

The regression target enters twice as $\mathrm{LayerNorm}(w y + b)$ with $w, b \in \mathbb{R}^{E}$ or $\mathbb{R}^{D}$. A LayerNorm removes the mean over the channels and the norm, so its output (before its gain and bias) is $\sqrt{\text{width}}$ times the unit vector along $\tilde w y + \tilde b$, where the tilde removes the channel mean. That vector moves on a half circle in the plane of $\tilde w$ and the part of $\tilde b$ orthogonal to it, at the angle

$$
\theta(y) = \arctan\frac{y - y_0}{\rho}, \qquad y_0 = -\frac{\langle \tilde b, \tilde w \rangle}{\lVert \tilde w \rVert^2}, \qquad \rho = \frac{\lVert \tilde b - \langle \tilde b, \hat w \rangle \hat w \rVert}{\lVert \tilde w \rVert}
$$

and the distance between the codes of two targets is the chord $2 \lvert \sin((\theta_1 - \theta_2)/2) \rvert$ (checked against a LayerNorm in `training/tests/test_report_weights_facts.py`). The resolution $d\theta/dy = \rho^{-1} / (1 + ((y - y_0)/\rho)^2)$ falls with the square of the distance from $y_0$. In the 1.5 weights (the same job):

| Encoder | $y_0$ | $\rho$ | Chord $0 \to 1$ | $1 \to 2$ | $2 \to 4$ | $4 \to 8$ | $4 \to 40$ |
|---|---|---|---|---|---|---|---|
| Cell stage | $-0.016$ | 0.55 | 1.00 | 0.23 | 0.13 | 0.067 | 0.12 |
| Row ICL | $-0.017$ | 1.05 | 0.74 | 0.32 | 0.22 | 0.125 | 0.23 |

The largest possible chord is 2. A target at 4 standard deviations and one at 40 are closer in this code than targets at 0 and 0.2. Within the training prior this loses nothing: its targets are clipped at 4 standard deviations (section 4). On a real table with a heavy-tailed target, the rows in the tail are nearly indistinguishable to the network by their targets. This is a property of the target LayerNorm, which TabPFN-3.5 also has (section 8.1); what it costs on real tables is not measured (section 9, row 9).

### 3.8 Parameters

221,548,733 in all (the same job; equal to `ColumnRowTransformer.num_parameters_by_stage` in the test):

| Stage | Parameters | Share |
|---|---|---|
| Cell encoder and its target encoders | 61,472 | 0.03% |
| Column blocks | 6,693,912 | 3.0% |
| Row blocks | 3,200,024 | 1.4% |
| Row ICL | 201,391,488 | 90.9% |
| Pre-head MLPs and outputs | 10,201,837 | 4.6% |

## 4. Prior and training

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

A step is one task; the tasks alternate (`training/loop.py`). A stage-3 trial of 2,000 steps on tables of 400 to 60,000 rows (peak lr 2e-5, 512,000 tables, 334 H100-h with its reads) left TabArena level (G 0.9995) and was not adopted; its end weights exist (`runs:/<run_id>/model/final.pt`) and are read again in section 8.3.

**Loss and optimizer.** Cross-entropy of the retrieval decoder's logits; mean pinball loss of the 999 quantiles (`training/losses.py`). Muon on every parameter, with parameters that are not matrices flattened to matrices, momentum 0.9, decoupled weight decay 0.01, 1% warmup and a cosine to 0, gradient clipping at 10 (`training/muon.py`, `tabsil_train/recipe.py`). So the temperatures $a_h$ are trained by Muon and decayed toward 0 like every other parameter.

**Precision.** bf16 autocast for both tasks, TF32 matrix products, no gradient scaler: a step with a non-finite gradient is skipped (`training/loop.py`). Tables above 2,048 rows use activation checkpointing, and then the retrieval decoder computes its scores in float32.

## 5. Inference

`src/tabsil/inference/ensemble.py`, `preprocessing.py`; defaults in `recipe.py:INFERENCE`.

- **Members.** 8 members. Each shuffles the column order (and the class indices), appends an identifier column of noise, clips numeric values at 12 standard deviations, and applies one of four numeric transforms in turn (as they are, Yeo-Johnson, robust scaling squashed into ±3, rank-Gauss). Categorical columns with at most 20 categories are one-hot encoded while the table stays within 100 columns; larger ones stay codes and get a log-count column. A table with more than 768 columns gives each member 768 of them, spread evenly.
- **Train context.** `fit` runs each member's training rows through the model once and keeps what the test rows read: the column summaries ($B \cdot c \cdot K \cdot E$ float32), the row ICL keys and values of the first head ($L \cdot 2 \cdot n \cdot d$ bf16) and, for classification, the decoder keys. Prediction then runs the test rows only (`train_context`, `forward_test`). When the contexts of all members exceed a budget (16 GiB, at most an eighth of the GPU), prediction runs training and test rows together.
- **Classification.** The members' softmax at temperature 1.0, averaged.
- **Regression.** The target is standardized with the training rows; half of the members also apply a Yeo-Johnson transform to it. Per member, the sorted quantiles become probabilities of 5,000 buckets, with the CDF taken as linear between quantiles and the mass outside $\hat q_1$ and $\hat q_{999}$ (0.001 each) put into the buckets that hold them (`quantiles_to_bucket_probs`). The buckets' borders come from the prior's target distribution: 4,998 buckets between $-4.34$ and $4.22$ with a median width of 0.0005, and two outer buckets that reach $\pm 22.6$ (read from the weights, the same job as section 3.6). The prediction is the mean, per member in its own space, with the two outer buckets valued at the ends of the training targets' range, and the inverse of the target transform clipped to that range (`_bucket_values`, `_clipped_inverse`).
- **Large tables** (options of PR #72, off by default). `max_context_rows` caps a member's context, and `context_sampling="per_member"` gives each member its own rows.
- **Forecasting** (`tasks/forecast.py`). Each series is one table: a row per time step with a running index, calendar sines and cosines and up to 5 seasonal periods found by FFT; no lag of the target; the last 4,096 steps as context; quantiles 0.1 to 0.9 from the regressor's mixture distribution. Since PR #70 the forecaster loads the v1.2 weights.
- **Other estimators.** Outlier scores and imputation use the regressor and the classifier column by column (`tasks/unsupervised.py`); treatment effects wrap the regressor (`tasks/causal.py`).

## 6. Complexity

Per member, with $c$ columns after preprocessing:

| Part | Time | Memory that grows with the table |
|---|---|---|
| Cell encoder, column and row blocks | $O\big((n + m) c (K + S + c) E B\big)$ | the cell state, $(n + m) c E$ float32 while computed; for the context rows it must exist for all $n$ at once (section 8.2) |
| Row ICL, training rows | $O(L n^2 D)$ | keys and values of one head: $2 L n d$ bf16, 6.1 KB per row |
| Row ICL and decoder, test rows | $O(L m n D)$ | |

Measured constants for the 1.5 weights on one H100 (`training/docs/large-table-research.md` §2, job `<job_id>`): 0.38 µs per context cell and 0.23 µs per test cell for the stages before the row ICL, 0.24 ns per pair of the row ICL, and for the 8 members' CPU preprocessing 2.6 µs per context cell at fit and 0.69 µs per test cell at prediction. A cell state above 16 GiB is kept on the host and copied in and out for every block pair, at about 1.0 s per GB of state on a GPU_1xH100 node and 2.8 s on a GPU_8xH100 node.

What these give for one member (`training/scripts/report_checks/c03_state_cost.py`):

| Context | Cell state | Row ICL keys and values | Stages before the row ICL | Row ICL (with 250,000 test rows) |
|---|---|---|---|---|
| 50,000 rows × 771 columns | 39.5 GB | 0.31 GB | 15 s | 4 s |
| 200,000 × 771 | 157.9 GB | 1.23 GB | 216 s with the host copies (measured: 219.6 s) | 22 s |
| 1,000,000 × 771 | 789.5 GB | 6.14 GB | 1,081 s, if a host held the state | 300 s |
| 1,000,000 × 100 | 102.4 GB | 6.14 GB | 140 s with the host copies | 300 s |
| 1,000,000 × 17 | 17.4 GB | 6.14 GB | 7 s | 300 s |

So on a million rows two different things bind. For wide tables it is the cell state, which is memory before it is time. For every table it is the row ICL, 300 s per member and 40 minutes for 8 members, quadratic in $n$.

## 7. Results, in brief

Nothing here is measured anew; each number names its record.

- **TabArena, every split** (816 splits, repository harness, one fit per split): Elo 1874 for 1.5, 1827 for v1.2, 1759 for v1; regression 2190, classification 1854 (the card, "TabArena (every split)"; `v2-top5-results.md` R3b). The maintainers' own run of 1.5 was posted on the submission PR (autogluon/tabarena#770) on 2026-12-06; it was not re-read for this report.
- **BeyondArena** (2,000 splits, harness): Elo 1297, 7th of 41; large tables 820 (23rd of 35), temporal splits 920, text 1102 (the card). With the two inference options of PR #72 (per-member contexts, TF-IDF text features): 1331, 4th; large tables 948 (`weakness-research-1-5.md` §3.2).
- **Large tables** (22 BeyondArena datasets with at least 100,000 training rows): TabSil's error over TabPFN-3.5's is 1.077, 1.123 on the 9 regression tables; with per-member contexts of 50,000 rows for regression and 200,000 for classification, 1.040 (`large-table-research.md` §1, §5).
- **Context length** (the same datasets): regression is best near 50,000 context rows and 6% worse at 200,000; classification keeps improving to 200,000 (`large-table-research.md` §3).
- **Forecasting** (fev-bench, 10 tasks, 129 windows): SQL Elo 1507 with the 1.5 weights and 1583 with v1.2's; TabPFN-TS on TabPFN v2 1604, TimesFM-2.5 1707, TabPFN-TS-3 1752, Chronos-2 1841 in the same pool (`forecast-research.md`). A 2,000-step fine-tune on tables split in the order of one column reaches 1584 and 1605 (two seeds) and loses TabArena-Lite (1905 to 1236).
- **Other suites**: `docs/task-results.md`, `docs/benchmark-results.md`.

## 8. Comparison, component by component

Every statement about another model names the section of its paper where it was read for this report (the arXiv HTML of the listed version, read on 2026-12-06; the list and what was not read are in section 10). Each axis ends with four lines: the difference, what it predicts, how that meets our measurements, and what is not known.

### 8.1 Tokens and the cell encoder

| Model | Cell token | Source |
|---|---|---|
| TabPFN-3 | standardized value and NaN/Inf mask of 3 columns (circular shifts 0, 1, 3) through one linear layer | 2605.13986, Figure 5 |
| TabPFN-3.5 | adds 32 learned Fourier frequencies of the value ("inspired by TabFM") and the in-context ECDF rank in 4 harmonics; width 128; a bucketed ECDF so that its cache does not grow with the rows | 2609.17895 §3.1, Figure 8, §2.6 |
| TabFM | learned Fourier frequency banks, columns paired at offsets 0, 1, 3 | 2609.37959 §1 |
| TabICLv2 | repeated feature grouping by circular shifts, and the target added to the cells from the start | 2602.11139 §3, Figure 2 |
| LimiX-2 | an MLP per cell, one learned vector for a missing cell, the target in 4 slots | 2609.17488 Figure 2 |
| TabSil 1.5 | TabPFN-3.5's encoder at width 256, with the target added to the training rows' cells | section 3.1 |

- **Difference.** None in kind from TabPFN-3.5. TabSil's cell tokens are twice as wide (256 with 4 CLS tokens, against 128 with 8), so a cell of the state costs twice the memory.
- **Prediction.** The rank feature saturates outside the context's range, so the encoder separates out-of-range test values by the standardized value alone. This matters where test rows lie beyond the training rows: a running index in forecasting, a timestamp on a temporal split.
- **Measurement.** On D1 (synthetic series with a trend) the forecast falls back toward the context instead of continuing (`forecast-research.md` §1.3). That agrees with the prediction but does not isolate the encoder: the prior's random splits predict the same (section 8.9).
- **Not known.** The effect of the ECDF features by themselves on any benchmark; TabPFN-3.5 reports no ablation of them in the sections read.

### 8.2 Columns, rows and what must be held in memory

| Model | Layout before the row ICL | What it says about large tables | Source |
|---|---|---|---|
| TabICLv2 | column stage, then row stage ("chains") | activations offloaded to CPU or disk; 1M × 500 in 450 s under 24 GB CPU and 50 GB GPU with disk offload; "datasets with millions of samples remain challenging" | 2602.11139 §3, §4.2, §8 |
| TabPFN-3 | 3 column layers (128 inducing points), then 3 row layers | row chunking: "the inducing states are computed once over the full training set, chunked along the (independent) column dimension", then rows are streamed in chunks; exact; it calls TabICLv2's offload a 250 GB or 4-times-slower alternative | 2605.13986 §2.4.1 |
| TabPFN-3.5 | the same family at row width 1,024 | "All scale quadratically in the number of training rows for datasets larger than 128k rows" | 2609.17895 §3.1, §2.6 |
| Kumo-Tabular | column and row attention alternate 4 (S) or 6 (M, L) times | "Interleaving ... makes memory optimizations such as row chunking more expensive"; fitting memory is "the table encoder, which holds one token per train cell in memory at once"; above 200K rows each estimator subsamples to 200K | 2611.23001 §2, §5, §8 |
| TabSil 1.5 | 6 alternations, as Kumo-Tabular M and L | the cell state of the context rows on the GPU up to 16 GiB, on the host above | section 6 |

Kumo-Tabular calls the interleaved encoder "the most significant architectural improvement" of its ablation (2611.23001 §7), so the layout is not an accident to undo lightly. What it costs follows from one dependency. In a staged model, the summary of column $j$ in column layer $b$ depends on the cells of column $j$ alone, because columns do not mix before the row stage. All summaries of a few columns can therefore be computed from all rows of those columns, and the memory is $n \times (\text{columns in the chunk}) \times E$. In an interleaved model, the summary of column $j$ in block $b \ge 2$ depends on every column of every training row through row block $b - 1$. Either the whole state of the training rows is kept between block pairs, or it is recomputed.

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
- **Not known.** The recompute path is derived, not built: its 3.5 passes use the measured per-cell time, and whether chunked recomputation reaches that time is not measured. The error of summaries taken from a subset of rows is not measured either; it is the one approximation here, and section 9 (row 3) makes it an inference experiment.

### 8.3 In-context attention and the length of the context

#### 8.3.1 The logit

From section 3.6: the logit of key $i$ is $s_i = \tau c_i$ with $c_i = \cos(q, k_i) \in [-1, 1]$ and $\tau = \gamma_h \log n$, $\gamma_h = 8 a_h$. So $e^{s_i} = n^{\gamma_h c_i}$: a key's unnormalized weight is a power of the number of keys.

#### 8.3.2 A fixed set of relevant keys: dilution

Let $k$ keys be relevant with cosine $c_r$ and the other $n - k$ have cosine $c_0$, with gap $\Delta = c_r - c_0$. The attention mass on the relevant keys is

$$
m(n) = \frac{k n^{\gamma_h c_r}}{k n^{\gamma_h c_r} + (n - k) n^{\gamma_h c_0}} = \frac{1}{1 + \frac{n - k}{k} n^{-\gamma_h \Delta}}
$$

For fixed $k$, $m(n) \to 1$ if $\gamma_h \Delta > 1$ and $m(n) \to 0$ if $\gamma_h \Delta < 1$. With a temperature that does not grow with $n$, the mass is $1 / (1 + (n-k) e^{-\tau \Delta} / k) \to 0$ for every gap. This is the dilution that a factor $\log n$ exists to prevent (SSMax, as quoted in 2602.11139 §3: the factor "counteracts the linear growth of the softmax denominator"). With the learned values (`c01_attention_length.py`):

| Head | $a_h$ | $\gamma_h$ | Keeps a fixed set of keys if the cosine gap exceeds |
|---|---|---|---|
| Mean row ICL head | 0.198 | 1.58 | 0.63 |
| Largest row ICL head | 0.722 | 5.8 | 0.17 |
| Mean head of the first row ICL layer | 0.056 | 0.45 | 2.2 (never: a gap is at most 2) |

So the first row ICL layer averages over the context whatever its length, and only the sharper heads of later layers can hold on to a fixed handful of rows.

#### 8.3.3 A relevant set that grows with the context: sharpening

If the rows near a query are a share $\rho$ of the context (rows drawn independently, as in the prior), $k = \rho n$ and

$$
m(n) = \frac{1}{1 + \frac{1 - \rho}{\rho} n^{-\gamma_h \Delta}} \to 1 \quad \text{for every } \gamma_h \Delta > 0
$$

For $\rho = 1\%$ and $\gamma_h \Delta = 0.3$ the mass is 0.07 at 1,000 keys, 0.13 at 8,293, 0.28 at 200,000 and 0.39 at a million. A temperature proportional to $\log n$ makes every head with a positive $a_h$ more selective as the context grows, without limit, also where no dilution threatened.

How many keys remain is the effective number $n_{\text{eff}} = (\sum_i w_i)^2 / \sum_i w_i^2$. Two toy models bracket it (`c01_attention_length.py`; both are assumptions about how the cosines are spread, not properties of the model):

- **Independent Gaussian scores**, $c_i \sim N(0, s^2)$: $n_{\text{eff}} = n e^{-(\gamma_h s \log n)^2}$ while $\gamma_h s \log n$ is small against $\sqrt{\log n}$; the share $n_{\text{eff}}/n$ falls faster than any power of $n$, and beyond $\log n_c = 2/(\gamma_h s)^2$ a handful of keys carry the sum whatever $n$ is (the freezing of a random-energy model). For $\gamma_h s = 0.12$: $n_{\text{eff}}/n$ = 0.50, 0.30, 0.15, 0.06 at $10^3$ to $10^6$ keys. With the temperature fixed at its value for 8,293 keys instead, $n_{\text{eff}}/n$ stays at 0.31.
- **Keys on a manifold of dimension $p$** (uniform on a sphere, the query on it): the kernel $e^{\tau \cos}$ has width $\tau^{-1/2}$ and $n_{\text{eff}} \propto n \tau^{-p/2}$: it grows almost in proportion to $n$, and nothing freezes.

Which of the two a head resembles is an empirical matter. The probe of section 8.3.7 measures $n_{\text{eff}}$ per layer and head at 10,000, 50,000 and 200,000 rows.

#### 8.3.4 The forms other models use

| Model | Scaling of the query | Where | Source |
|---|---|---|---|
| SSMax | $q s_h \log n$ | | as given in 2602.11139 §3 |
| TabICLv2 | $q_{hi} \cdot b_{hi}(\log n) \cdot (1 + \tanh g_i(q_h))$ with two small MLPs $b$ and $g$ (QASSMax) | the column stage's summary and the row ICL | 2602.11139 §3, Figure 2 |
| TabPFN-3 | QASSMax | "Stages 1 and 3, and in the many-class decoder" | 2605.13986 §2 |
| Kumo-Tabular | QK-norm and learned scales under weight decay, which "pulls the temperature coefficients $\alpha_{h}$ toward zero"; its ablation "replaces QASSMax with SSMax" and adds "bounded QASSMax along the row attention axis" | row ICL; row attention | 2611.23001 §4, §7 |
| LimiX-2 | $s_h = (1 + w_h \log n) \beta_h$ after QK normalization, $w_h$ and $\beta_h$ "softly truncated by the tanh function" | its attention over samples | 2609.17488 §2 |
| Causilo | QASSMax with both factors bounded and positive ("the output of $f$ is unconstrained ... can therefore be negative or arbitrarily large") | | 2609.22866 §2.3 |
| Mitra-v2 | tried and dropped: "Scaling the logit temperature with support length gave no reliable gain" | | 2609.04540, appendix |
| TabSil 1.5 | $q a_h \log n$ after QK RMSNorm; the row blocks also gate by the query | column summary, row blocks, row ICL, decoder | section 3.6 |

TabSil's form is the plainest: exactly proportional to $\log n$, with no constant term and no bound. Two consequences. First, between the longest trained context and a test context the temperature of every head changes by the same factor, $\log n_{\text{test}} / \log n_{\text{train}}$; a form with a constant term, $(1 + w \log n)\beta$, can learn a weaker dependence, and a bounded form caps it. Second, an MLP of $\log n$ is not constrained outside the trained range of $\log n$ at all, which is the weakness Causilo's bound addresses. None of the papers read reports regression error against context length beyond the trained length for its form, so which form extrapolates best is not known from the literature.

On precision: Kumo-Tabular trains its regressors in FP16 in stage 1 because "BF16 caused the first ICL layer's mean temperature coefficient to grow to about 30 times its FP16 value" (2611.23001 §4). In TabSil, trained in bf16 throughout, the same coefficient fell with training (section 3.6). The growth is not present here.

#### 8.3.5 Why classification and regression can differ

The two outputs read the attention differently.

- The classification output is a convex combination of the context's labels (section 3.5). Whatever the attention weights are, at any $n$, it is a probability vector made of observed labels. If the attention is sharper than it was in training, the estimate is that of fewer neighbours: more variance, but still a nearest-neighbour estimate, and more rows put nearer neighbours within reach.
- The regression output is a linear map of the test row's final vector. That vector is the result of 24 layers of attention-weighted sums of values, and nothing constrains the quantiles to lie among the context's targets. The linear head was fitted to the distribution of final vectors that contexts of at most 8,293 rows produce. A shift in the sharpness of 24 layers shifts that distribution, and the head extrapolates.

So the same shift should cost regression more than classification, and classification should keep its gain from more rows. The measurement agrees in sign for both: on the large tables regression is 6% worse at 200,000 rows than at 50,000 and classification improves from 10,000 to 50,000 to 200,000 (G 1.146, 1.030, 1; `large-table-research.md` §3). The mechanism for classification is not tested: no arm of section 8.3.7 changes the temperature for classification, so whether classification also loses to the temperature and gains more than that from the rows is not known. (Read later, section 8.3.8: on TabArena's classification tables of 8,456 to 100,000 rows, holding the temperatures at the trained maximum costs 7%, and on four large ungrouped tables at 200,000 rows 5%. Classification does not lose to the temperature there; it needs it. The two grouped tables are the exception and gain 7% from the softer attention.)

#### 8.3.6 The temperature beyond its trained range (R1)

The parametrization contains $n$ explicitly in one place, the temperature, in the column summaries, the row ICL and the decoder. Everything else sees $n$ only through the set of keys. The trained range of $\log n$ ends at 9.02:

| Weights | Longest trained context | 50,000 rows | 200,000 | 500,000 | 1,000,000 |
|---|---|---|---|---|---|
| Stage 1 only | 921 rows ($\log n$ = 6.83) | 1.58 | 1.79 | 1.92 | 2.02 |
| 1.5 (stage 2) | 8,293 (9.02) | 1.20 | 1.35 | 1.45 | 1.53 |
| Stage-3 trial | 48,600 (10.79) | 1.00 | 1.13 | 1.22 | 1.28 |

(the factor by which $\log n$, and with it every temperature, exceeds its largest trained value).

**R1** says: beyond the trained range the attention is sharper than anything the rest of the network was trained with, and the regression readout pays for it. What the records showed before the reads of section 8.3.7:

- The same weights with and without a cap. The stage-1 weights of v1 read with the context capped at 1,024 rows against the full context: regression error 0.873 (the full context is worse), classification 1.357 (the full context is better), pooled over 99 datasets (`v2-experiment-results.md`, phase 0.2).
- More training makes it worse beyond the trained length. Within stage 1, from 25,000 to 250,000 steps, regression improves on tables of at most 1,100 rows (0.96) and gets worse on tables above 2,500 rows (1.68) (`v2-experiment-plan.md` §1.2). The better the network is fitted to its length, the more it loses beyond it.
- The 1.5 weights: regression is best near 50,000 rows (section 7).
- Where the loss sets in. The stage-1 weights are level with 1.5 up to about 2,500 rows, a factor 1.15 in $\log n$ (`v2-top5-results.md`, "the stage-1 end with the full context"; this compares two sets of weights, so the lengths are mixed with the training); the 1.5 weights are best near 50,000 rows, 1.20. These are two points. Read as a rule ("the loss begins near 1.2 times the trained $\log n$"), they would put the stage-3 weights' best context near 420,000 rows. That is a guess with two points behind it.

**An identity that separates the temperature from the information.** If every context row appears $k$ times, every softmax over the context has each key $k$ times, and

$$
\frac{\sum_{\text{copies}} e^{s_i}}{\sum_j k e^{s_j}} = \frac{e^{s_i}}{\sum_j e^{s_j}}
$$

so every attention output over the context is that of the rows taken once: in the column summaries, in the row ICL (copies of a row have equal vectors, by induction over the layers) and in the decoder. The cell statistics (mean, standard deviation, midranks) do not change under repetition either. The one thing that changes is the number of keys the temperature reads, $kn$ instead of $n$. So a context of $n$ rows with the temperature of $kn$ keys is exactly a context of $n$ rows repeated $k$ times: the information of $n$ rows at the sharpness of $kn$ (tested in float64 on a small model for $k = 2, 3$, both tasks: `training/tests/test_report_diagnostics.py`). Arm (b) below uses it, and section 9 (row 2) turns it into a way to train on long-context sharpness without long tables.

### 8.3.7 Diagnostic reads (written before they ran, 2026-12-06)

These reads are proposed here. This session writes their code and job specs and reads their results; it submits no job. The supervising session, which reports holding the user's approval of GPU time for them (up to 8 H100-h), submits each job. All are inference: no weight is trained.

**Common setting.** BeyondArena core2k, five of the nine large regression datasets (**D5**): `rossmann_store_sales` (3 splits), `electric_motor_temperature_prediction`, `climate_model_weather_forecasting_1m`, `mercari_price_suggestion_1m` and `allstate_claims_severity` (1 split each); 7 splits. One H100 per job (`training/scripts/report_checks/eval_report.yaml`), seed 0, one random context per fit shared by the 8 members (`--subsample-train-rows`), the 1.5 weights unless stated. With the same seed an arm draws the same context rows and the same member seeds as its reference, so the two differ only in what the arm changes. The four large regression datasets left out are `maps_router_eta_1m` (2,738 s at 200,000 rows on one H100 by unit A's cost model, more than the five together), `cooking_time_1m` and `delivery_eta_1m` (0.970 and 0.981 between 50,000 and 200,000 rows) and `sf_permit_time` (at most 99,847 training rows, so a 200,000-row cap leaves its contexts whole).

**References** (paired by split; the unit is G, the geometric mean over the five datasets of the split-mean RMSE ratio, arm over reference):

| Reference | Run | D5 against the 200,000-row control |
|---|---|---|
| 200,000 rows (the 2026-12-04 control) | MLflow `<run_id>` | 1 |
| 50,000 rows | unit A, MLflow `<run_id>` (with `maps_router_eta_1m` elsewhere) | **0.913**: rossmann 0.784, electric_motor 0.895, climate 0.960, mercari 0.960, allstate 0.982 |
| 10,000 rows | unit A, MLflow `<run_id>` | 0.918: 0.855, 0.767, 1.000, 0.994, 0.998 |
| 50,000 rows, seed 1 against seed 0 | unit A, MLflow `<run_id>` | 1.008 (rossmann 1.050, the others within 0.5%) |

So on D5 the 200,000-row context is 9.5% worse than the 50,000-row one (1 / 0.913). **The recovery** of an arm read at 200,000 rows is $\rho = \ln G_{\mathrm{arm}} / \ln 0.913$: 1 means the arm at 200,000 rows is as good as 50,000 rows, 0 that it changes nothing, below 0 that it is worse.

**Resolution.** Same-seed pairs have no seed noise, but any change of the computation moves every dataset a little: the stage-3 weights against 1.5 at 50,000 rows moved the nine regression datasets by 0.996 to 1.002 except `electric_motor_temperature_prediction` (1.041) (`weakness-research-1-5.md` §3.3), and a reseed moved D5 by 0.8% (rossmann 5%). A change is read as an effect when G moves by more than 1% (that is $|\rho| > 0.11$), and a single dataset when it moves by more than 3% (5% for rossmann). The effect to explain is 9.5%, about ten times that.

**The hypotheses** (section 8.3.6 derives R1 and its toy model):

- **R1, the temperature beyond its trained range.** The logits of a log-scaled attention grow with $a_h \log n$; the trained range ends at $n = 8{,}293$ train rows ($\log n = 9.02$), and 200,000 rows put the temperature at 1.35 times that. The network downstream of the attention was never trained on that sharpness.
- **R2, precision.** bf16 rounding in the attention over 200,000 keys (the kernels' inputs and the stored keys and values are bf16).
- **R3, the code path.** At 200,000 rows the wider tables keep the cell state on the CPU (`_rows_interleaved_offload`, column summaries accumulated over chunks) and the larger attentions may run on cuDNN's kernel (`cudnn_attention_pairs`), where unit A's 50,000-row arms kept the state on the GPU. The paths are tested equal to float32 rounding on small models (`tests/test_interleaved_host_state.py`), not on these tables.
- **R4, one temperature for two tasks.** The row ICL's $a_h$ is shared by classification and regression; regression might want a softer temperature at every length, not only beyond the trained one.
- **R5, distribution shift.** On temporal and grouped splits the test rows differ from the training rows; a sharper attention fits the training rows' local structure more closely. It predicts the loss on temporal and grouped splits only. Against it already: the two random-split tables of D5 also prefer 50,000 rows (mercari 0.960, allstate 0.982).

**Arms and what each hypothesis predicts** (read at the context size in the second column; "recovers" means $\rho$ clearly above 0, "worse" a G clearly above 1 against the arm's reference):

| Arm | Context | Reference | R1 | R2 | R3 | R4 | R5 | Cost (H100-h, estimated) |
|---|---|---|---|---|---|---|---|---|
| (c) stage-3 end weights (`runs:/<run_id>`, trained to 48,000 train rows) | 200,000 | control | recovers: 200,000 rows are 1.13 times its trained $\log n$, not 1.35 | no change | no change | no change | no change | 0.7 |
| (a3) $\log n$ capped at $\log 8{,}293$ in the row ICL and the column summaries | 200,000 | control | recovers | no change | no change | recovers | recovers on temporal and grouped tables only | 0.7 |
| (a1) the cap in the row ICL only | 200,000 | control | the part of (a3) due to the row ICL | no change | no change | as (a3) | as (a3) | 0.7 |
| (a2) the cap in the column summaries only | 200,000 | control | the rest of (a3) | no change | no change | small | as (a3) | 0.7 |
| (b) the 200,000-row temperature on 50,000 rows: $\log n$ set to $\log 200{,}000$ (identical to repeating each context row 4 times, section 8.3.6) | 50,000 | 50,000 rows | worse, toward the control | no change (50,000 keys) | no change (50,000-row path) | worse | worse on temporal and grouped tables | 0.3 |
| R3 check: the state on the GPU (up to 48 GB) and no cuDNN attention | 200,000 | control | equal to rounding | equal | **differs** | equal | equal | 0.7 |
| R2 check: the whole forward in float32 (no autocast), rossmann only | 200,000 | control | equal to rounding | **recovers** | equal | equal | equal | about 0.8 (the float32 slowdown is not measured) |
| R4 check: $a_h$ times 0.8 and times 1.25 in the row ICL and the column summaries (two jobs) | 10,000 | 10,000 rows | no gain at either (10,000 rows are within 1.02 times the trained $\log n$) | no change | no change | 0.8 better | no gain | 0.5 for both |
| $n_{\mathrm{eff}}$ probe: per row-ICL layer and head, the effective number of keys of 64 test rows, at 10,000, 50,000 and 200,000 rows (three jobs, rossmann and climate) | as stated | itself | the toy model of 8.3.6: $n_{\mathrm{eff}} / n$ falls with $n$ | — | — | — | — | 0.8 for the three |

**Decisions, by outcome:**

- **(c)** $\rho \ge 0.3$ with G below 0.99: a longer training length moves the 200,000-row loss, and a long-context stage gets a cost estimate in section 9. G within 1% of 1: stage 3 as trained (2,000 steps) gives no support at 200,000 rows either, and section 9 ranks the temperature rows above a longer stage.
- **(a1) to (a3)** $\rho_{a3} \ge 0.3$: the extrapolated temperature is a cause, and the split between (a1) and (a2) says where; section 9's first training row is a length parametrization of that attention. $\rho_{a3}$ within ±0.11: R1 is not the cause as stated, and the toy model's reading of the 50,000-row optimum is dropped.
- **(b)** worse than 50,000 rows by more than 1%: the temperature alone, with the information of 50,000 rows, reproduces part of the loss ($\ln G_b / \ln (1/0.913)$ is that part). Within 1%: the loss needs the extra keys (R2, R3 or the information of the extra rows), not the temperature.
- **R3 check** any dataset beyond 1%: the large-table path changes values and is investigated before any other reading of the 200,000-row results; within 1%: R3 is closed for these tables.
- **R2 check** rossmann below 0.97 against the control: precision is a cause, and float32 attention for long contexts enters section 9; within 1%: R2 is closed.
- **R4 check** 0.8 better than 1 by more than 1% at 10,000 rows: regression wants a softer temperature within the trained length, a task-specific temperature enters section 9 (it is a parameter of the shared trunk, so it is a fine-tuning row); otherwise R4 is closed.
- **$n_{\mathrm{eff}}$ probe:** descriptive. It decides between the toy model's two regimes (8.3.6): if $n_{\mathrm{eff}}$ grows in proportion to $n$ in every layer, the sharpening R1 rests on is absent, whatever (a) shows.

**Budget:** about 6 H100-h estimated for all arms (cap 8). The supervising session submits (c) first; after it, the spend is re-estimated from its measured time and sent to the supervising session, and the rest goes ahead only within the cap.


#### 8.3.8 Results of the diagnostic reads

In the worker's chat the user approved the eleven jobs first listed there on 2026-12-06 ("11개 모두 승인"); the supervising session submitted every job, the added ones under the approval it reports from its own chat. Changes to the list of section 8.3.7 after the first results, each made before the job it concerns: R3 and R2 were not run, because (c) and (a3) answer them (below); the stage-3 weights were also read at 50,000 and at 500,000 rows; (a1) ran before (a3); section 8.3.9 lists what was added after the first draft.

Jobs (one H100 each, commit `29aab8a`, (c) at `386f706`; seconds from the job records):

| Arm | Job | MLflow run | Seconds | H100-h |
|---|---|---|---|---|
| (c) stage-3 weights, 200,000 rows | `<job_id>` | `<run_id>` | 2,076 | 0.58 |
| (a1) row ICL capped, 200,000 rows | `<job_id>` | `<run_id>` | 2,117 | 0.59 |
| (a3) row ICL and column summaries capped, 200,000 rows | `<job_id>` | `<run_id>` | 2,116 | 0.59 |
| (b) 50,000 rows at the temperature of 200,000 | `<job_id>` | `<run_id>` | 663 | 0.18 |
| stage-3 weights, 50,000 rows | `<job_id>` | `<run_id>` | 633 | 0.18 |
| probe at 200,000 rows | `<job_id>` | `<run_id>` | 1,034 | 0.29 |
| probe at 50,000 rows | `<job_id>` | `<run_id>` | 352 | 0.10 |
| probe at 10,000 rows | `<job_id>` | `<run_id>` | 272 | 0.08 |
| R4: every $a_h$ times 0.8, 10,000 rows | `<job_id>` | `<run_id>` | 462 | 0.13 |
| R4: every $a_h$ times 1.25, 10,000 rows | `<job_id>` | `<run_id>` | 462 | 0.13 |
| stage-3 weights, 500,000 rows (rossmann, mercari) | `<job_id>` | `<run_id>` | 3,069 | 0.85 |
| (a2) column summaries capped, 200,000 rows | `<job_id>` | `<run_id>` | 2,087 | 0.58 |
| both capped at 20,000 keys, 200,000 rows | `<job_id>` | `<run_id>` | 2,097 | 0.58 |
| both capped at 50,000 keys, 200,000 rows | `<job_id>` | `<run_id>` | 2,096 | 0.58 |
| stage-3 trial at step 1,000, 200,000 rows | `<job_id>` | `<run_id>` | 2,116 | 0.59 |
| probe with the stage-3 weights, 200,000 rows | `<job_id>` | `<run_id>` | 1,024 | 0.28 |
| stage-3 weights, six classification datasets, 200,000 rows | `<job_id>` | `<run_id>` | 2,629 | 0.73 |
| stage-3 weights, both capped at 48,600 keys, 500,000 rows (rossmann) | `<job_id>` | `<run_id>` | 2,257 | 0.63 |
| TabArena guard: all three capped at 8,293 keys, 17 datasets (commit `a50625b`) | `<job_id>` | `<run_id>` | 2,989 | 0.83 |
| all three capped at 8,293 keys, six classification datasets, 200,000 rows | `<job_id>` | `<run_id>` | 2,677 | 0.74 |

Every split ran in every job; none failed or was imputed. The probe at 200,000 rows has the control's setting and reproduces the control's errors on its two datasets bit for bit, on another node type and with this branch's code. Error over the 200,000-row control of the 1.5 weights (`paired_large.py`; the two references are unit A's runs `<run_id>` and `<run_id>`):

| Dataset | 1.5 at 50,000 rows | 1.5 at 10,000 | (c) stage 3 at 200,000 | Stage 3 at 50,000 | (a1) row ICL capped | (a3) both capped | (b) 50,000 rows, temperature of 200,000 |
|---|---|---|---|---|---|---|---|
| rossmann_store_sales (temporal) | 0.784 | 0.855 | 0.769 | 0.788 | **1.526** | 0.805 | 0.979 |
| electric_motor_temperature (grouped) | 0.895 | 0.767 | 0.988 | 0.922 | 0.857 | 0.813 | 0.972 |
| climate_model_weather_1m (temporal) | 0.960 | 1.000 | 0.920 | 0.964 | 0.945 | 0.972 | 1.238 |
| mercari_price_suggestion_1m (random) | 0.960 | 0.994 | 0.939 | 0.960 | 0.959 | 0.952 | 1.068 |
| allstate_claims_severity (random) | 0.982 | 0.998 | 0.976 | 0.981 | 0.985 | 0.994 | 1.167 |
| **G, five datasets** | 0.913 | 0.918 | **0.9145** | 0.920 | 1.031 | **0.9036** | 1.080 |
| G without rossmann | 0.949 | 0.934 | 0.955 | 0.956 | 0.935 | 0.930 | 1.107 |
| G without electric_motor | 0.918 | 0.959 | 0.897 | 0.919 | 1.080 | 0.928 | 1.109 |

Against the decisions written before the runs:

- **(b): the temperature alone reproduces the loss, and more.** With the same 50,000 rows and the temperatures of 200,000, the error is 1.182 times that of the 50,000-row reference (interval 1.116 to 1.248), worse on 5 of 5 tables: climate 1.289, rossmann 1.249, allstate 1.188, mercari 1.112, electric_motor 1.086. The rule asked for more than 1%; the loss at 200,000 rows is 9.5%, so the temperature's share is $\ln 1.182 / \ln 1.095 = 1.8$ times the net loss. The rest is the rows: at the same temperature, 200,000 rows are 7.4% better than 50,000 (1 / 1.080). **R1 is confirmed for regression.**
- **(a3): holding both temperatures at their trained maximum removes the loss, with no training.** G 0.9036 (interval 0.836 to 0.977), 5 of 5 better; recovery $\rho = \ln 0.9036 / \ln 0.9133 = 1.12$, above the rule's 0.3. The 1.5 weights at 200,000 rows with the cap are 1.1% better than at 50,000 rows without it.
- **(a1): a cap in one of the two attentions is a mismatch.** With the row ICL alone capped, four tables recover and `rossmann_store_sales` is 53% worse. With both capped it is 0.805. So its collapse in (a1) is the combination, column summaries at the temperature of 200,000 keys feeding a row ICL at that of 8,293, which no training table and no other arm contains. An earlier reading of this arm, that the table needs sharp attention to find a query's store, is refuted by (a3). (a2), the cap in the summaries alone, is the mirror arm (below).
- **(c): the stage-3 weights remove the loss too, with unchanged temperatures.** G 0.9145 (interval 0.836 to 0.973), 5 of 5 better; $\rho = 0.985$. Their $a_h$ differ from 1.5's by at most 0.0014 (section 3.6), so at 200,000 rows both networks attend with the same temperatures; one loses 9.5% and the other nothing. What 2,000 steps on long tables changed is how the network works at that sharpness. This corrects the wrap-up's reading that stage 3 had "no measured support" on the large tables (`weakness-research-1-5.md` §3.3): that read was at 50,000 rows, where there is no loss to remove, and the stage-3 weights are level with 1.5 there here too (1.007, interval 1.000 to 1.019).
- **Two remedies, and they differ in what the rows are worth.** Against a 50,000-row context of the 1.5 weights, on the four tables that are not grouped: the cap at 200,000 rows is 1.1% worse (0.928 against 0.918), the stage-3 weights at 200,000 rows are 2.3% better (0.897). With the stage-3 weights themselves, 200,000 rows against 50,000 are 0.976 on those four (climate 0.955, rossmann 0.975, mercari 0.978, allstate 0.995). So the cap at the trained maximum removes the harm and gains nothing from four times the rows; training at length gains about 2%. Where the cap should sit is the sweep below.
- **The grouped table wants soft attention, whatever the rows.** `electric_motor_temperature_prediction` is best with 10,000 rows (0.767), then with both temperatures capped (0.813), the row ICL capped (0.857), 50,000 rows (0.895), and worst with the stage-3 weights at 200,000 rows (0.988). The softer the attention, the better. That is R5 on the one grouped table, on top of R1.
- **R3 (the code path) and R2 (precision) are closed without their runs.** The stage-3 weights and the capped 1.5 weights went through the same large-table path in bf16 as the control and show no loss.

**The probe** (`attention_summary.py`; the first 64 test rows of every prediction, all members; median over heads of $n_{\text{eff}}/n$ by layers, `rossmann_store_sales` / `climate_model_weather_forecasting_1m`):

| Row ICL layers | 10,000 rows | 50,000 | 200,000 | 200,000, both capped (a3) | 50,000 at the temperature of 200,000 (b) |
|---|---|---|---|---|---|
| 0 | 0.94 / 0.95 | 0.92 / 0.93 | 0.91 / 0.91 | 0.94 / 0.94 | 0.91 / 0.91 |
| 1 to 5 | 0.62 / 0.65 | 0.53 / 0.55 | 0.48 / 0.47 | 0.61 / 0.67 | 0.47 / 0.45 |
| 6 to 11 | 0.29 / 0.30 | 0.22 / 0.22 | 0.16 / 0.15 | 0.34 / 0.34 | 0.17 / 0.15 |
| 12 to 17 | 0.22 / 0.24 | 0.13 / 0.14 | 0.079 / 0.099 | 0.22 / 0.26 | 0.092 / 0.099 |
| 18 to 23 | 0.22 / 0.24 | 0.17 / 0.16 | 0.12 / 0.13 | 0.23 / 0.25 | 0.19 / 0.17 |

- **The first layer averages**, as its temperatures said it would (section 8.3.2).
- **The share of the context a head attends to is set by the temperature.** 200,000 rows and 50,000 rows at the temperature of 200,000 have the same shares in the first 18 layers; 200,000 rows with the cap have the shares of 10,000 rows.
- **Nothing freezes.** In layers 12 to 17 the median head attends to 2,169, 6,563 and 15,738 keys at 10,000, 50,000 and 200,000 rows on rossmann; heads with fewer than 10 keys are at most 9% of a layer group, and 1% to 3% at 200,000 rows. The toy model of independent scores (section 8.3.3) is wrong for this network. The manifold model fits the middle layers with a dimension of 6 to 8.5: the share goes 0.22, 0.13, 0.08 as $\tau$ goes 9.2, 10.8, 12.2 in units of $\gamma_h$.
- **So the loss is not a shortage of keys.** At 200,000 rows the middle layers still average over 15,000 rows. What moves is the share, from 0.22 at the longest trained context to 0.08, and the regression readout is that sensitive to it: in (b) a drop from 0.13 to 0.09 costs 18%.

**The reads that finished later** (the rest of section 8.3.7's list and those of section 8.3.9):

- **(a2): the mirror mismatch.** With the column summaries alone capped, every table is worse: G 1.181 (interval 1.117 to 1.257; climate 1.324, rossmann 1.223, allstate 1.163, mercari 1.107, electric_motor 1.104). Capping one of the two attentions hurts either way; they must move together.
- **The sweep of the cap** (both temperatures, 200,000 rows; G over the five datasets, over the four that are not grouped, and the grouped table):

  | Cap | G, five datasets | Four ungrouped | electric_motor (grouped) | rossmann | climate | mercari | allstate |
  |---|---|---|---|---|---|---|---|
  | 8,293 keys (a3) | 0.9036 | 0.928 | 0.813 | 0.805 | 0.972 | 0.952 | 0.994 |
  | 20,000 | 0.9044 | 0.912 | 0.877 | 0.784 | 0.948 | 0.942 | 0.986 |
  | 50,000 | 0.9070 | 0.906 | 0.910 | 0.787 | 0.931 | 0.939 | 0.981 |
  | none, with a 50,000-row context | 0.9133 | 0.918 | 0.895 | 0.784 | 0.960 | 0.960 | 0.982 |
  | none, stage-3 weights at 200,000 rows | 0.9145 | 0.897 | 0.988 | 0.769 | 0.920 | 0.939 | 0.976 |

  Over the five datasets the three caps are equal (within 0.4%). A higher cap is better for the ungrouped tables and worse for the grouped one, monotonically. At 50,000 keys the ungrouped tables are 1.3% better than with a 50,000-row context: that is what four times the rows are worth at the same temperature, against the 7.4% that arm (b) suggested at the temperature of 200,000. The stage-3 weights are another 1.0% better on those four. By the sweep's rule (between 0.895 and 0.92) the cap is an equal of the short context, not ahead of it. The rule names no value inside that band. The reads of the prescription use 50,000 keys, chosen after these five tables were seen: equal on average, best on the four ungrouped tables, and above every TabArena regression table. That choice was made on the tables it is judged on, so its 1.3% is an optimistic figure; the reads on tables outside the choice are the cap at 8,293 keys on the other four regression datasets and the per-member read at 50,000 keys on all nine (section 8.3.9). The limit of any single cap is the grouped table, which is better the lower the cap (0.813, 0.877, 0.910). The kind of split is not known at inference, so one value has to serve both kinds, and the value that is best for the ungrouped tables costs the grouped one 1.7% against a 50,000-row context and 12% against the cap at 8,293.
- **R4: within the trained length the learned temperatures are where regression wants them.** At 10,000 rows, against the 10,000-row reference: the temperatures of the row ICL and the column summaries times 0.8 give G 1.074 (1 of 5 better: the grouped table 0.904; rossmann 1.412, climate 1.064, mercari 1.030, allstate 1.020); times 1.25 they give 1.273 (0 of 5: climate 1.510, rossmann 1.385, allstate 1.266, electric_motor 1.160, mercari 1.091). The rule asked for the softer arm to be better by 1%; it is 7% worse. R4 is refuted, and a temperature of its own for regression is not a candidate. The two arms also bracket the sensitivity: a temperature 25% above the trained one (that of 100,000 rows on a 10,000-row context) costs 27%, and one 20% below costs 7%, so a cap must not sit far below the trained range either.
- **The stage-3 weights at 500,000 rows: the loss returns.** Against their own 200,000-row read, `rossmann_store_sales` is 1.162 and `mercari_price_suggestion_1m` 1.009 (G 1.083 on the two; against the 1.5 control at 200,000 rows they are still 0.893 and 0.948). 500,000 rows are 1.22 times the stage-3 weights' trained $\log n$, and the two-point rule of section 8.3.6 had put their turn near 420,000 rows. The mechanism repeats one level up: training to 60,000 rows moved the loss from between 50,000 and 200,000 rows to between 200,000 and 500,000. A stage buys contexts up to a few times its own length and no further. The fit and predict of these four splits took 2,931 s, as the cost model says (0.24 ns per pair).
- **The stage-3 trial at step 1,000: the loss is already gone.** G 0.9175 (interval 0.840 to 0.975), 5 of 5; recovery 0.95; per dataset within 1% of the end weights (rossmann 0.775, climate 0.922, mercari 0.940, allstate 0.976, electric_motor 0.993). By the rule (at least 0.7) section 9 prices a shorter stage. This checkpoint is the halfway point of a 2,000-step cosine, at half the peak learning rate; it shows that the loss is gone by then, not that a stage of 1,000 steps with its own schedule would do the same.
- **The probe with the stage-3 weights: the same attention.** At 200,000 rows the shares $n_{\text{eff}}/n$ by layers are 0.91, 0.48, 0.16, 0.077, 0.13 on rossmann, against 0.91, 0.48, 0.16, 0.079, 0.12 for the 1.5 weights (climate: the same agreement), and the errors equal (c)'s bit for bit. Stage 3 did not soften the attention. It changed what the network does with attention this sharp, so it is a different remedy from the cap, which restores the trained shares.
- **Classification with the stage-3 weights.** Six datasets, 10 splits, 200,000 rows: G 0.9902 against the control (interval 0.982 to 0.997), 6 of 6 better: covertype 0.973 and sepsis_prediction_1m 0.982 (both grouped), porto_seguro 0.995, lending_club_1m 0.995, give_me_some_credit 0.998, consumer_complaints_1m 0.998.
  - *The verdict by the rule as written.* The rule asked for G at most 0.99 with its interval below 1. 0.9902 is not at most 0.99, so the read is "within 1%" and the estimate of section 9 for W1 stays the regression part.
  - *What was observed.* A gain of about 1% whose interval excludes 1, on 6 of 6 tables, most of it on the two grouped ones, against 0.3% at 50,000 rows per member (`weakness-research-1-5.md` §3.3).
  - The rule is not changed after the fact; section 9 gives its estimate both ways and says which one is the rule's. A read on `ieee_fraud_detection`, proposed only for a result outside 1%, was not run.
- **The stage-3 weights with the cap at 500,000 rows: the loss is gone again.** `rossmann_store_sales`, 3 splits, both temperatures capped at these weights' trained maximum (48,600 keys): 1.022 against their 200,000-row read, where the uncapped read at 500,000 rows was 1.162; 0.880 against that uncapped read; 0.786 against the 1.5 control. By the rule (at most 1.03) the cap is the general device: each set of weights is capped at a length it was trained to, and a longer context needs no training to its length. The rows beyond 200,000 added nothing on this table (1.022 is inside its 5% under a reseed). Two things differ from the 200,000-row read, the rows and the temperature (uncapped there), so the arm does not say what the cap alone does to these weights at 200,000 rows.
- **The guard on TabArena: a cap at the trained maximum is not safe there, for either task.** The 17 datasets above 8,293 training rows, all 153 splits; the cap at 8,293 keys in the row ICL, the column summaries and the retrieval decoder, against the 1.5 weights' every-split run:

  | Task | Datasets | G | Interval | Better / worse |
  |---|---|---|---|---|
  | regression | 6 | 1.0103 | 1.003 to 1.018 | 1 / 5 |
  | classification | 11 | 1.0704 | 1.026 to 1.129 | 0 / 11 |

  The rule allowed 1.005, and the expectation was 1.00 to 1.04 for each task; classification is outside it. Regression: `physiochemical_protein` 1.027 and `diamonds` 1.019 (30,487 and 35,960 training rows), `Food_Delivery_Time` 1.008, `superconductivity` 1.006, `miami_housing` 1.003, `houses` 1.000. Classification: `customer_satisfaction_in_airline` 1.298, `APSFailure` 1.210, `kddcup09_appetency` 1.075, `Amazon_employee_access` 1.070, `Diabetes130US` 1.070, `SDSS17` 1.044, `GiveMeSomeCredit` 1.022, and the other four within 1%. In both tasks the loss grows with the table's rows (rank correlation 0.89 and 0.65).
  - *What it says about the temperature.* On these tables, 8,456 to 35,960 rows for regression and up to 100,000 for classification, the temperatures above the trained range are the better ones. The loss on long regression contexts is not the extrapolation as such; it begins near 1.2 times the trained $\log n$ (section 8.3.6), and below that the growth of the temperature with $n$ still helps.
  - *By the rule.* For regression the cap belongs above TabArena's tables: 50,000 keys change none of them (the largest has 35,960 training rows), and that is also the sweep's best value for the ungrouped tables. For classification a cap is not a candidate on this evidence: the eleven datasets lose 7%, and four of them are above 50,000 rows. This arm capped the decoder with the other two attentions, so it does not say which of the three classification needs sharp.
- **The cap on classification: level on average, and the average is two opposite effects.** Six datasets, 10 splits, 200,000 rows, the cap at 8,293 keys in the row ICL, the column summaries and the retrieval decoder: G 1.008 against the control (interval 0.961 to 1.057), 2 better and 4 worse. The two grouped tables gain (`covertype` 0.913, `sepsis_prediction_1m` 0.947; G 0.930) and the four others lose (`consumer_complaints_1m` 1.074, `porto_seguro` 1.070, `lending_club_1m` 1.033, `give_me_some_credit` 1.023; G 1.050).
  - *The verdict by the rule as written.* G is within 1% of the control, and the rule's sentence for that is "one rule can serve both tasks".
  - *What was observed.* The rule was written for one effect and the read shows two. Every ungrouped table loses, three of the four by more than the 3% that one dataset resolves, and on TabArena's eleven classification datasets, all random splits, the same cap loses 7% (above). The grouped tables prefer soft attention in classification as the grouped table does in regression.
  - Section 9 does not propose the cap for classification: this read is level only because two of its six tables are grouped, and the guard's rule, also written before its run, excludes the cap at the trained maximum. Neither rule is changed after the fact. Against the stage-3 weights on the same tables the capped 1.5 weights are 1.018 (interval 0.977 to 1.061).
- **Pending:** the cap on the other four regression datasets, and the reads of the prescription (section 8.3.9).


#### 8.3.9 Two further reads (written before they ran, 2026-12-06 12:25 UTC)

Added after the supervising session's review of the first draft; the same setting as section 8.3.7 (one H100, seed 0, one shared 200,000-row context, against the 2026-12-04 control).

- **The stage-3 trial at step 1,000** (`runs:/<run_id>/checkpoints/step_0001000.pt`), on the five regression datasets: how short can a long-context stage be?
  - *Expected:* between the 1.5 weights (1) and (c) (0.9145). The trial's learning rate is a cosine over 2,000 steps, so at step 1,000 it is at half its peak: this is not the end of a 1,000-step stage, and a finished one could do better.
  - *Resolution:* as in section 8.3.7 (1% on G).
  - *Decision:* a recovery of at least 0.7 (G at most 0.939): half the trial was enough, a stage of 500 to 1,000 steps is the next training candidate (69 to 137 H100-h at the measured rate) and section 9 prices it. Below 0.3 (G at least 0.973): the second thousand steps did the work, and 2,000 steps are the shortest stage known to suffice. In between: reported, no repricing.
- **The stage-3 end weights on six large classification datasets** (`porto_seguro`, `lending_club_1m`, `consumer_complaints_1m`, `covertype`, `sepsis_prediction_1m`, `give_me_some_credit`; 10 splits; about 0.9 H100-h by unit A's cost model): is there a loss in classification that the gain from rows hides?
  - *Expected:* within 1% of the control. With the 1.5 weights classification shows no loss at 200,000 rows, and at 50,000 rows per member the stage-3 weights were 0.997 over 13 datasets (`weakness-research-1-5.md` §3.3).
  - *Resolution:* 1% on G over the six datasets, 3% on one dataset.
  - *Decision:* G at most 0.99 with its interval below 1: training at length helps classification at long contexts too, and section 9's estimate for W1 covers the 22 large datasets instead of the 9 regression ones. Within 1%: the estimate stays the regression part.
- **A sweep of the cap** (added at 12:32 UTC, after (a3) and before these two ran): the cap of both temperatures at 50,000 keys and at 20,000 keys, 200,000 rows, the five regression datasets, the 1.5 weights.
  - *Why:* (a3) held both temperatures at their trained maximum (8,293 keys) and removed the loss without training. The 1.5 weights are at their best with the temperature of 50,000 keys, 1.20 times the trained maximum. A cap there gives the rows of 200,000 the temperature of 50,000.
  - *Expected:* for the cap at 50,000, G against the control between 0.85 and 0.91. Arm (b) priced the rows at a fixed temperature: 200,000 rows are 7.4% better than 50,000 at the temperature of 200,000. If the same holds at the temperature of 50,000, the arm lands near $0.913 \times 0.926 = 0.85$; if the rows add nothing there, at 0.913. The cap at 20,000 should fall between (a3) and the cap at 50,000.
  - *Resolution:* 1% on G; 3% on one dataset (5% on rossmann).
  - *Decision:* the cap at 50,000 at most 0.895 (1% below (a3) and 2% below the 50,000-row context) with every table that is not grouped at or below its 50,000-row value: a cap of the temperature's key count is the inference prescription for long regression contexts, ahead of the shorter context of PR #72, and section 9 puts it first with its guard (TabArena's tables above the cap). Between 0.895 and 0.92: the cap removes the loss and adds nothing over a 50,000-row context; section 9 keeps it as an equal alternative. Above 0.92: the loss returns between 8,293 and 50,000 keys, and the cap belongs at the trained maximum.

**Four more reads, written at 12:50 UTC before they ran.** The supervising session reports that the user lifted the 8 H100-h cap for these inference reads in its chat ("예산 상한 풀어줄 테니까 다 해봐") and scheduled them; the spend is still counted from the job records.

- **The stage-3 weights at 500,000 rows with both temperatures capped at their own trained maximum** (48,600 keys; `rossmann_store_sales`, 3 splits), against their 500,000-row read without the cap and against (c).
  - *Expected:* the loss against their 200,000-row read (1.162) disappears: at most 1.03, and possibly below 1 if the rows beyond 200,000 are worth anything.
  - *Resolution:* rossmann moves by up to 5% under a reseed; the effect to remove is 16%.
  - *Decision:* at most 1.03: the cap is the general device, each set of weights capped at its own trained length, and a million-row context needs no training to its length. Above 1.10: at 500,000 rows something else binds for these weights, and the cap's reach is what (a3) measured.
- **The probe with the stage-3 weights at 200,000 rows** (`rossmann_store_sales`, `climate_model_weather_forecasting_1m`), against the probe of the 1.5 weights at 200,000 rows.
  - *Expected:* the same shares $n_{\text{eff}}/n$ in every group of layers, within a tenth of their value: the two sets of weights have the same $a_h$ to 0.0014, and only the query and key projections could move the cosines. The errors should equal (c)'s on these two datasets bit for bit.
  - *Decision* (descriptive): the same shares: stage 3 did not soften the attention; it changed what the network does with sharp attention, and it is a different remedy from the cap. Shares larger by a fifth or more in layers 6 to 17: stage 3 learned through its queries and keys what a cap imposes, and the 2% between the two has another source.
- **The cap on classification**: the 1.5 weights, the six classification datasets of the second read above, 200,000 rows, the key count capped at 8,293 in the row ICL, the column summaries and the retrieval decoder together (the lesson of (a1): every attention that reads $n$ is capped).
  - *Expected:* worse than the control, G between 1.00 and 1.05. Classification gains from rows, its decoder is a weighted vote over the context's labels, and a softer vote over 200,000 rows is a more diluted one (sections 8.3.2, 8.3.5); the temperature it has at 200,000 rows is the one that goes with those gains.
  - *Resolution:* 1% on G over the six datasets, 3% on one dataset.
  - *Decision:* G at least 1.01 with its interval above 1: the cap is a prescription for regression only, and classification keeps its temperature. Within 1%: one rule can serve both tasks. At most 0.99: classification has a loss from the temperature that its gain from rows hides, and this arm is read next to the stage-3 weights on the same tables. If this arm loses, the cap without the decoder is the arm that says whether the decoder or the trunk wants the sharpness.
- **The cap on the four regression datasets left out so far** (`maps_router_eta_1m`, `cooking_time_1m`, `delivery_eta_1m`, `sf_permit_time`; 8 splits; about 1.4 H100-h, most of it `maps_router_eta_1m`), the 1.5 weights, 200,000 rows, both temperatures capped at 8,293.
  - *Expected:* near these tables' 50,000-row values against the control (0.944, 0.970, 0.981, 0.991; geometric mean 0.971): G between 0.96 and 0.98. `sf_permit_time`'s contexts are 60,784 to 99,847 rows, above the cap, so it changes too.
  - *Resolution:* 1% on G over the four.
  - *Decision:* with the five datasets above this gives the cap on all nine large regression datasets. Within 1% of the shared 50,000-row context over the nine (0.939 in unit A's run), or better: the cap stands as an equal of the short context on every large regression table measured. Worse by more than 1%: the cap at the trained maximum is not a substitute on the tables left out, and section 9 says where.

**Reads of the prescription, written at 12:58 UTC before they ran.** In the worker's chat the user approved these three on 2026-12-06 (option "세 가지 모두 진행", with an outlook of about 16 H100-h for all diagnostic reads and a question back if it passes 20). "The cap" below is the key count the sweep above prefers by its rule (8,293, 20,000 or 50,000), in the row ICL and the column summaries.

- **More rows under the cap** (the question behind W1): the 1.5 weights with the cap at 500,000 rows and at all rows, on `rossmann_store_sales` (728,478 to 802,996 rows) and `mercari_price_suggestion_1m` (1,000,000 rows), against the same weights and cap at 200,000 rows.
  - *Expected:* no loss from 200,000 to 500,000 rows to all rows (within 2% of the 200,000-row value on both tables). Whether the error falls is the open part: the stage-3 weights gained 2.4% from four times the rows inside their range, so 0% to 3% per step here.
  - *Resolution:* 3% on mercari, 5% on rossmann.
  - *Decision:* both tables within 2% of their 200,000-row value, or better, at all rows: with the cap the released weights read a million rows without loss; section 9 says so, with the time it takes (about 40 minutes for 8 members). A rise of more than 5% on either table: the cap does not hold beyond 200,000 rows, something other than the temperature binds, and a million-row context stays out of reach for these weights.
- **The cap as a prescription against PR #72's**: per-member contexts of 200,000 rows with the cap, on the 9 large regression datasets, against per-member contexts of 50,000 rows without it (unit A's runs `<run_id>` and `<run_id>`, the same seed).
  - *Expected:* between level and 3% better (G 0.97 to 1.00 against PR #72's setting), at four times the rows and about four times the time.
  - *Resolution:* 1% on G over the nine datasets.
  - *Decision:* at most 0.99 with its interval below 1: the cap with long contexts replaces the short context as the regression setting for large tables. Within 1%: an equal alternative, and the short context stays for its speed. Worse: PR #72's setting stays.
- **The guard on TabArena**: every split of the 17 TabArena datasets with more than 8,293 training rows (6 regression, 11 classification; 153 splits), the cap at 8,293 keys in the row ICL, the column summaries and the retrieval decoder, against the 1.5 weights' every-split run (`<run_id>`; the other 34 datasets are unchanged by any cap). This is the most invasive cap; a cap at 50,000 keys changes no TabArena regression table (the largest has 35,960 training rows) and four classification tables.
  - *Expected:* slightly worse, G between 1.00 and 1.04 on the six regression datasets and on the eleven classification ones. These tables are inside the range where the uncapped temperature serves the 1.5 weights well (up to 1.2 times the trained $\log n$), and at 10,000 rows a temperature 20% lower cost 7% (the R4 arm); the cap lowers the temperature of a 36,000-row table by 14%.
  - *Resolution:* the every-split suite resolves about 0.2% between two reads of the same weights (`v2-top5-results.md`).
  - *Decision:* G at most 1.005 on the changed datasets of a task: a cap at the trained maximum is safe for that task on TabArena. Worse than that: the cap must sit above TabArena's tables for that task (50,000 keys for regression), whatever the sweep says about 200,000-row contexts.

**A read awaiting approval, written at 14:20 UTC.** It is not among the reads the user approved in the worker's chat, and it is not submitted; the supervising session has put it to the user.

- **Softer attention on grouped tables**: BeyondArena's 17 grouped datasets that run (263 splits; `amex_non_iid_1m` is above the supported size), the 1.5 weights, every temperature times 0.8 (`--log-n icl=mult:0.8,summary=mult:0.8,decoder=mult:0.8`), otherwise the control's setting, against the 2026-12-04 control. About 0.85 H100-h (2,602 s of fit and predict in the control, plus the setup).
  - *Why:* the three grouped tables among the 22 large ones prefer the softest setting measured, in both tasks, and that was found after the fact on those three (section 9, A1b). Fourteen of the 17 have fewer than 100,000 training rows and played no part in it.
  - *Expected:* if the preference is general, G at most 0.97 on the fourteen. If it belongs to long contexts, level or worse: at 10,000 rows the ungrouped regression tables lost 2% to 41% to the same factor.
  - *Resolution:* 1% on G over fourteen datasets.
  - *Decision:* G at most 0.98 with its interval below 1 on the fourteen: an option for tables the caller declares grouped is worth building, and a grouped prior (A7) has a measured target. Level or worse: the preference belongs to long contexts, and the choice of the cap (A1) is all there is to it.

### 8.4 Output heads

| Model | Regression output | Source |
|---|---|---|
| TabPFN-3 | a bar distribution; "arbitrary quantiles are decoded at inference by inverting the predicted CDF" | 2605.13986 §3 |
| TabPFN-3.5 | "a predicted distribution over fixed bins"; classification "by attention over the one-hot training labels" | 2609.17895 §3.1 |
| TabICLv2 | 999 quantiles at the levels 0.001 to 0.999, pinball loss; the point estimate is the average of the quantiles; a distribution by sorting or isotonic regression | 2602.11139 §3 |
| Kumo-Tabular | 999 quantiles per estimator; per level the highest and lowest 20% of the estimators are dropped; heavy-tailed targets in the prior from stage 3; "trails density-native methods on ScoringBench rules that score the predicted density itself" | 2611.23001 §5, §3, §9 |
| LimiX-2 | 5,000 ordered bins | 2609.17488 §2 |
| Mitra-v2 | the target discretized into 1,000 bins, each context target embedded by its bin | 2609.04540 §2 |
| TabSil 1.5 | 999 quantiles, turned into 5,000 buckets on borders from the prior, mean per member | sections 3.5, 5 |

- **Difference.** TabSil trains Kumo-Tabular's and TabICLv2's head and reads it like a bar distribution. Four properties of that reading bound what it can predict: (i) the buckets are fine only between $-4.34$ and $4.22$ standard deviations of the context target, with one bucket of width 18 on each side; (ii) the distribution has no mass beyond $\hat q_1$ and $\hat q_{999}$; (iii) half of the members map their distribution back through an inverse that is clipped to the context's target range, so the mixture's median cannot exceed the context's largest target by more than a bucket (`v2-task-formulations.md` §3, step 7); (iv) the target code saturates (section 3.7) and the prior clips targets at 4 standard deviations.
- **Prediction.** Predictions stay within the context's target range; the mean of a heavy-tailed target is low by $E[(Y - q_{999})^+]$, which is 0.5% of the mean for a lognormal target with $\sigma = 1$ and 7% for $\sigma = 2$ (`c04_quantile_tails.py`); the training loss cannot see the difference, since its quadrature of the CRPS over the 999 levels is within 0.1% of the exact CRPS for a normal target (the same script).
- **Measurement.** The range bound is measured: on D1 no forecast of the default recipe exceeds the context maximum by more than 0.14 where the truth is 14.1 above it (`v2-task-formulations.md` §3; `forecast-research.md` §3). The head is not a general weakness: regression is TabSil's stronger task on TabArena (Elo 2190 against 1854).
- **Not known.** Whether heavy-tailed targets in the prior and an unclipped target code change the error on real tables with skewed targets (prices, durations). The opt-in prior of PR #61 has heavy-tailed targets and was never run.

### 8.5 What the prior covers

| | TabSil 1.5 | Others | Source |
|---|---|---|---|
| Generator | TabICLv2's graph SCM | Kumo-Tabular builds on the same generator and adds noisy measurements, correlated feature blocks, target relabeling, coarsened features, codes with more than 200 categories, missingness patterns | 2611.23001 §3, App. A |
| Too-hard and too-easy tables | graphs without a path and tables an ExtraTrees probe cannot predict are redrawn; too-easy tables are kept | TabICLv2: the same two filters. Kumo-Tabular: the same probe, and "tables with at most 5% of the baseline error are considered too easy" | 2602.11139 §5; 2611.23001 A.6 |
| Target distribution | clipped at 4 standard deviations | Kumo-Tabular: heavy-tailed regression targets from stage 3 | 2611.23001 §3 |
| Time | none | TabPFN-3: "we extend the SCM into a discrete-time Dynamic Structural Causal Model", and out-of-distribution tasks "moving from pure interpolation to extrapolation" | 2605.13986 §2.5 |
| Groups | none | TabPFN-3.5: "grouped data, where the test set is from a different group than the train set" | 2609.17895 §3.3 |
| Rows | independent, split at random | Kumo-Tabular: "Pretraining uses i.i.d. tables with at most 60K rows and therefore does not cover grouped or temporal dependencies, or longer contexts" | 2611.23001 §9 |
| What the prior is worth | | TabAbax: "improved prior alone yields +228 Elo for regression" over TabICLv2 on TabArena | 2611.00562 §1 |

- **Difference.** TabSil's prior has no table whose test rows are not exchangeable with its context rows. TabPFN-3 and 3.5 train on such tables.
- **Prediction.** Weakness where test rows lie beyond the context in time or in another group: temporal and grouped splits, and forecasting.
- **Measurement.** Mixed, and the three cases differ.
  - *Temporal splits:* without text columns, TabSil is level with TabPFN-3.5 on BeyondArena's temporal tables under 100,000 rows (1.006) and behind above (1.078) (`weakness-research-1-5.md` §4.1). So that gap is size, not time.
  - *Grouped splits:* these prefer short contexts on every large table measured, and still do with the stage-3 weights (`electric_motor_temperature_prediction`: 200,000 rows over 50,000 is 1.071, section 8.3.8). That is not the temperature. It is what the BeyondArena paper reports for the field: "only two properties are significant: more than 100k training rows ... and grouped splits" (2606.30410 App. D.4).
  - *Forecasting:* the prediction holds. Neither weights continue a trend, and 2,000 steps on tables split in the order of a column repair it (`forecast-research.md` §3).
- **Not known.** What tables with temporal or grouped splits do to the error on ordinary tables when mixed into training. The mixed fine-tune was never run.

### 8.6 Curriculum and compute

| Model | Stage 1 (steps × tables, rows) | Stage 2 | Stage 3 | H100-h | Source |
|---|---|---|---|---|---|
| TabICLv2 | 500K × 64, 1,024 | 40K × 64, 400 to 10,240 | 10K × 64, 400 to 60K | about 588 per model (24.5 GPU-days) | 2602.11139 §4.1 |
| Kumo-Tabular-M | 500K × 128, 1,024 | 40K × 128, 400 to 10,240 | 12K × 128, 200 to 60K with fewer features on the longest tables | 1,935 + 946 + 749 (classifier) | 2611.23001 §4, Table 2 |
| Kumo-Tabular-L | 1M × 128 | 60K × 128 | 18K × 128 | 7,212 + 2,285 + 2,120 | the same |
| TabFM | four stages from 2,048 to 16,384 rows at constant tokens per step | | | not given | 2609.37959 Figure 3 |
| Mitra-v2 | context 160 to 5,120 rows; then fine-tuned per dataset at up to 8,192 or 20,480 rows | | | | 2609.04540 §2.4, §3.5 |
| TabPFN-3, 3.5 | rows per stage not given in the sections read | | | | |
| TabSil 1.5 | 500K × 256 (both tasks), 1,024 | 40K × 256, 400 to 10,240 | trial only: 2K × 256, 400 to 60K | 2,785 + 1,071 (+ 334 for the trial) | section 4 |

Per task, TabSil saw as many stage-1 and stage-2 tables as Kumo-Tabular-M (64 million and 5.1 million). Stage 3 is the difference: none in the released weights, and 0.26 million tables per task in the trial, against 0.64 million for TabICLv2 and 1.5 million for Kumo-Tabular-M.

What a stage is reported to be worth: for Kumo-Tabular, "stage 2 adds 65 to 170 points, and stage 3 adds at most 23" on TabArena and BeyondArena (2611.23001 §7); for TabICLv2 on TALENT the average rank goes 9.94, 5.69, 5.41 over the stages, and on datasets above 10,000 samples 14.91, 5.50, 4.71 (2602.11139 App. B). Both boards have few tables beyond the stage's own 60,000 rows, so neither number says what stage 3 does there. Kumo-Tabular's own remark is that "larger context does not yet show a clear lift, potentially due to the global pretraining limit of 60K rows" (§8).

Mitra-v2's support sweep is the one published context-length curve read here: on its six largest regression tables (9,200 to 36,000 rows) error falls monotonically from a cap of 512 to 32,768 rows, 21% in all, with checkpoints fine-tuned per dataset at up to 8,192 rows (2609.04540 §3.6). That is at most 4 times the tuned length, a factor 1.15 in $\log n$, where TabSil 1.5 does not lose either (50,000 rows are 1.20). It does not show that regression survives a factor of 24.

- **Difference.** The longest context in training: 8,293 rows for TabSil 1.5, 48,000 for TabICLv2 and Kumo-Tabular.
- **Prediction** (R1). TabSil 1.5 loses beyond about 50,000 rows; a stage 3 moves that point out by its longer contexts, whatever it does to TabArena.
- **Measurement.** Agrees: the 2,000-step trial is level on TabArena (G 0.9995) and at 50,000-row contexts (1.007), and removes the loss at 200,000 rows (G 0.9145 against 1.5 at 200,000; section 8.3.8).
- **Not known.** How many steps are needed (2,000 sufficed for 200,000 rows), what training rows beyond 60,000 add, and where the stage-3 weights start to lose.

### 8.7 Ensembles and the choice of context rows

| Model | Members and their contexts | Source |
|---|---|---|
| Kumo-Tabular | 8 estimators (S, M) or 16 (L); "on datasets with more than 200K rows, each estimator subsamples its training set to 200K rows"; four monotone feature maps in turn, sign flips, column orders from a Latin square | 2611.23001 §5 |
| TabPFN-3.5 | 8 estimators "that operate on distinct permutations of the dataset", no other transformation | 2609.17895 §3.2 |
| Mitra-v2 | a prediction-time cap of 32,768 rows; "picking the support rows by stratified or clustering-based selection did not help and sometimes hurt" | 2609.04540 §3.5, appendix |
| TabSil 1.5 | 8 members with four numeric transforms; one shared random subsample (2026-12-04) or one context per member (PR #72) | section 5 |

For an ensemble of $M$ members with $m$ of $N$ rows each: a shared subsample leaves the subsample's variance unaveraged; disjoint contexts give the variance of $Mm$ rows and the bias of $m$ rows (`c02_context_sampling.py`: for a sample mean with 8 members and 50,000 of 1,000,000 rows the variance ratio is 0.079; for a local estimator the squared bias is unchanged and the variance falls to an eighth, while one context of $Mm$ rows also lowers the bias).

- **Prediction.** Per-member contexts are better than a shared one at equal cost wherever the subsample's variance matters, and cannot replace a longer context where the error is bias, that is, where rows near the query are scarce.
- **Measurement.** Agrees on both counts: per-member contexts are better on 22 of 22 large datasets at equal cost (G 0.979), and classification still needs the long context (per member 200,000 rows beats 50,000 on the tables that gain from rows) (`large-table-research.md` §4).
- **Not known.** Selection of context rows by similarity for these weights (not built); the selection and compression papers of the survey (CRUMB 2606.11473, TabDivER 2611.37302, QCOC 2610.11784) were not read for this report. Per-member contexts with the stage-3 weights at 200,000 rows are not measured.

### 8.8 One model for two tasks, and the precision of training

| Model | Tasks | Precision | Source |
|---|---|---|---|
| TabPFN-3.5 | one checkpoint, "trained jointly on classification and regression, with the task type supplied as an input"; to keep that stable it added QK-norm, a LayerNorm after the input encoding and an RMSNorm before the head | not given in the sections read | 2609.17895 §3.1 |
| Kumo-Tabular | a classifier and a regressor per size | "Classifiers train in BF16 throughout; regressors use FP16 with dynamic loss scaling in the first stage and BF16 in later stages" | 2611.23001 §4, Table 2 |
| TabSil 1.5 | one model, the tasks alternating per step, sharing every temperature | bf16 throughout | section 4 |

- **Difference.** Like TabPFN-3.5 and unlike Kumo-Tabular, TabSil shares the trunk and the temperatures between the tasks.
- **Prediction** (R4). If regression wanted softer attention than classification, a shared $a_h$ would be a compromise, and regression would gain from a lower temperature also within the trained length.
- **Measurement.** Section 8.3.8 (the two R4 arms). On precision: the growth Kumo-Tabular guards against is absent (section 3.6), also with AdamW on the scales (`v2-experiment-results.md`, "Attention temperatures under OPTK").
- **Not known.** What separate models would be worth at equal compute; never run.

### 8.9 Forecasting as regression on time features

`TabSilForecaster` follows TabPFN-TS: a row per time step, features of time, the target as the regression target, the horizon as test rows (2501.02945 §3: "we do not rely on lagged or auto-regressive features"). What this form can and cannot represent:

- **The residual's memory is out of reach.** Write $y_t = g(\varphi(t)) + r_t$ with a stationary residual of autocorrelation $\rho_h$ at lag $h$. A regression on $\varphi(t)$ predicts 0 for $r_{T+h}$ and leaves its whole variance; a forecaster that conditions on the last residual leaves $1 - \rho_h^2$ of it. For an AR(1) residual with coefficient 0.9 that is 19% of the variance at one step and 65% at five. Features of time cannot recover this, whatever the prior; lags of the target, or attention over the series itself, can.
- **A trend beyond the context's range** is representable (the index is a feature, and its standardized value keeps growing), but the answer there is set by training, and the prior never asks for it: under a random split a query lies beyond the context's largest value of a feature by a share $\delta$ of its range with probability $(1-\delta)^{n+1}/(n+1)$, which is $10^{-29}$ for D1's last step (`v2-task-formulations.md` §3). The head's reading then caps it (section 8.4).
- **No joint distribution over the horizon**: test rows do not see each other.
- **One series per fit**: other series help only as rows of the same table.

The time-series models differ in exactly these points. Chronos-2 standardizes each series and applies $\sinh^{-1}$, cuts it into patches, and lets a "group attention" layer share information across the series of a group (2510.15821 §3). TabPFN-TS states its own limit: it "does not extrapolate trends when future values fall outside the range of the conditioning set" (2501.02945 §6.1).

The wrapper of TabPFN-TS has moved since TabSil's forecaster copied it (`tabpfn-time-series` CHANGELOG, read 2026-12-06):

| | TabSil forecaster | TabPFN-TS 1.4.0 |
|---|---|---|
| Context | last 4,096 steps | 32,768 (since 1.1.0) |
| Seasonal periods from the FFT | 5 | 12 (since 1.1.0) |
| Known covariates | as columns | also their lags (1 and one season) and a trailing mean (`KnownCovariateLagFeature`, 1.4.0) |
| Lags of the target | none | none |

Unit B measured the longer context (no gain: 0.996 on the suite). The 12 periods and the covariate lags are not measured.

Where the tabular line stands on fev-bench (100 tasks, SQL skill): TabPFN-TS on TabPFN v2 39.6, TabPFN-TS-3 43.1, Chronos-2 47.3 (2605.13986 Table 1, as of 2026-05). TabPFN-TS-3 is "fine-tuned on synthetic time-series data" (§3.3; its recipe is not published), and the general TabPFN-3.5 checkpoint in the same wrapper "places sixth, 1.1 points above TabPFN-TS-3 ... with no time-series finetuning" (2609.17895 App. C.6; the text does not say on which of the two skills). The current leaders of the board were not read for this report.

- **Difference.** TabSil's general weights have no temporal structure in their prior; TabPFN-3.5's have, and need no forecasting fine-tune to match the one TabPFN-3 needed.
- **Prediction.** The gap to the TabPFN-TS line closes with temporal splits in training; the gap from that line to the time-series models (4 skill points to Chronos-2 in that table) is the formulation's and does not.
- **Measurement.** The first half agrees: the sorted-split pilot gives SQL ratios of 0.943 and 0.936 against 1.5 and reaches TabPFN-TS (v2)'s Elo on the 10-task suite (1584 and 1605 against 1604) (`forecast-research.md` §3, §4.1). The second half is not tested.
- **Not known.** Whether one set of weights can hold both (the mixed fine-tune); what lags of the target or the 12 periods add in TabSil's wrapper; anything beyond the 10 tasks, whose Elo interval is ±150 to ±230.

### 8.10 The axes in one table

| Axis | Difference | What it predicts | Measurement | Open |
|---|---|---|---|---|
| Cell encoder | none in kind (TabPFN-3.5's, twice as wide) | rank features saturate beyond the context's range | D1 agrees, not isolated | effect of ECDF features alone |
| Column/row layout | interleaved: the whole context state is needed between block pairs | wide large tables are bound by memory and copies | 73% of the time is copies; 1M × 771 does not fit | the recompute path and subset summaries are not built |
| Temperature and length | $a_h \log n$, no constant, no bound; trained to 8,293 rows | regression loses beyond the trained range; classification degrades gracefully | (b): the temperature alone costs 18%; a cap of both temperatures, or the stage-3 weights, remove the loss | where the cap should sit; what more rows are worth; classification |
| Output head | quantiles read as buckets, clipped inverse, saturating target code | predictions stay in the context's target range | D1's cap measured; TabArena regression is strong | heavy-tailed targets |
| Prior | no time, no groups, targets within 4 sd | weak where test rows are not exchangeable | forecasting yes; temporal splits are mostly size; grouped splits are their own effect | mixed training |
| Curriculum | no stage 3 | the loss point moves with the trained length | agrees ((c)) | steps and rows needed |
| Ensemble | shared or per-member subsamples | per-member recovers variance, not bias | 22 of 22; classification still needs rows | similarity selection |
| Tasks and precision | one model, shared temperatures, bf16 | regression may want its own temperature | R4 arms | separate models |
| Forecasting | time features only, one series, no lags | the gap to TabPFN-TS closes with temporal splits; the gap to series models does not | the first half measured | the second half |

## 9. Directions

The user's two weaknesses are the unit: **W1**, tables of 100,000 to a million rows (error and time), and **W2**, forecasting. Each row gives the mechanism, the evidence by kind (derived here, measured by us, read in a paper), what would have to be built, the cost and where the cost comes from, and the cheapest experiment that decides it with the decision for each outcome. Rows that train nothing come first in each track. No run of this section is approved; the costs are for the decision.

### What can be expected, in the user's units

**W1, error.** The yardstick is TabSil's error over TabPFN-3.5's on BeyondArena's 22 datasets with at least 100,000 training rows (G over datasets): 1.077 on 2026-12-04, 1.040 with PR #72's per-member contexts, 1.020 with its TF-IDF option as well (`weakness-research-1-5.md` §3.1). The candidates of track A act mostly on the regression part, 9 of the 22:

- Removing the long-context loss is measured two ways (the cap, the stage-3 weights). Neither moves the yardstick by itself: PR #72 already avoids the loss by reading 50,000 rows.
- What is gained beyond PR #72 is what more rows are worth once the loss is gone. Measured at 200,000 rows, against a 50,000-row context of the 1.5 weights (section 8.3.8), with what it implies for the yardstick:

| Row of track A | Four ungrouped regression tables | The grouped regression table | Six classification tables | Yardstick, from 1.040 |
|---|---|---|---|---|
| A1, the cap at 50,000 keys | 1.3% better | 1.7% worse | unchanged if the cap is used for regression only | about 1.036 |
| A2, the stage-3 weights | 2.3% better | 10% worse | about 1% better (observed; "within 1%" by the rule) | about 1.036 by the rule; about 1.030 with the observed classification gain |
| A4, a stage of 500 to 1,000 steps | 2.0% better at the trial's step 1,000 | 11% worse at step 1,000 | not measured | A2's if a finished short stage does what the checkpoint did: about 1.037, or 1.031 |
| Temperatures drawn in training (the variant under A4) | not measured | not measured | not measured | not known; between A1's and A2's at best |
| A1b, the softest setting on tables declared grouped | unchanged | 9% better (the cap at 8,293 keys) | the two grouped tables 9% and 5% better, the other four unchanged | about 1.029, if all three grouped tables are declared |

- How the last column is made: the ungrouped tables' ratio for 8 of the 9 regression datasets, the grouped table's for the ninth, and for the 13 classification datasets either nothing (the rule of section 8.3.9) or 0.990 (the observation), as a geometric mean over the 22. It is an estimate from five regression and six classification tables at one shared context, not a run of the 22 datasets. With PR #72's TF-IDF option every value is 2% lower (1.040 becomes 1.020).
- So each measured candidate moves the yardstick by 0.4% to 1.1%. That grows only if more rows keep helping under the cap (the reads at 500,000 rows and at all rows, section 8.3.9). It does not grow with longer contexts alone: the stage-3 weights lose again at 500,000 rows (section 8.3.8).
- In BeyondArena's large-subset Elo: not known. The subset moved from 820 to 948 when the error fell by 5.3% (`weakness-research-1-5.md` §3.2), with an interval of about ±90.
- For scale: no published tabular foundation model is strong here. TabPFN-3.5: "Tuned and ensembled MLPs retain the highest performance on grouped, temporal, and large datasets" (2609.17895 §2.2). Kumo-Tabular: "On tables with more than 100K training rows, it ranks ninth" (2611.23001 §9). The BeyondArena paper finds more than 100,000 training rows one of the two properties that significantly worsen the best foundation model's rank (2606.30410 App. D.4).

**W1, time.** Two things bind, and they are different (section 6).

- Wide tables: the cell state. A3 removes that limit.
- Every table: the row ICL, in which each training row attends to all others in 24 layers: 0.24 ns per pair, so $2.4 \cdot 10^{-10} n (n + m)$ s per member. At a million rows and 250,000 test rows that is 300 s per member, 40 minutes for the 8 members, whatever else is done.
- "A million rows of context in minutes" is therefore possible today only with one member on a table of up to about 100 columns (about 5 minutes of row ICL and 1 to 2 before it). It is not possible with 8 members, nor on wide tables before A3.
- The levers within the architecture: fewer members (on TabArena-Lite with the v1 weights, 4 members cost 11 Elo and 1 member 81, with the prediction time falling from 0.81 to 0.49 and 0.19 s per 1,000 rows; MLflow runs `tabsil-main-arena-time-n{4,2,1}`, 2026-11-25); per-member contexts, which make the cost linear in the rows used (PR #72: 6.7 times less time at 50,000 rows).
- Beyond the architecture: a row ICL that is not quadratic. TabPFN-3.5 states its own limit, "All scale quadratically in the number of training rows for datasets larger than 128k rows" (2609.17895 §2.6). InducedTFMs report 15.5 times the speed of TabICLv2 at 320,000 rows with induced attention, for classification, and "Regression and longer training stages are untested here" (2611.32504 §5, §6). TabPFN-4's pages were not read.

**W2.** The measured rows (B0, B3) reach the level of TabPFN-TS on TabPFN v2 on the 10-task suite. On the full board that line stood at 39.6 (TabPFN-TS) and 43.1 (TabPFN-TS-3) SQL skill against 47.3 for Chronos-2 in 2026-05 (2605.13986 Table 1). A second survey of 2026-12-06 recomputed the current result files and reports the leaders near 53.5 and TabPFN-TS-3 about 44th of 67; those files were not re-read for this report. So B0 to B3 aim at a place in the lower half of today's board; anything above is another kind of change (B4).

### Track A: large tables

| Rank | Candidate | Kind | Effect on W1 | Cost |
|---|---|---|---|---|
| A0 | Per-member contexts, regression 50,000 rows and classification 200,000 (PR #72) | inference, done | measured: G 0.966 on the 22 large datasets, the yardstick from 1.077 to 1.040; 6.7 times less time at 50,000 rows for both tasks | none |
| A1 | Cap the key count that the temperatures read, in the row ICL and the column summaries together | inference: the model's code, no training | measured: with a cap at 8,293, 20,000 or 50,000 keys the loss is gone (G 0.904 to 0.907 on five tables at 200,000 rows). At 50,000 keys: 1.3% better than a 50,000-row context on the four ungrouped tables, 1.7% worse on the grouped one. Yardstick: 1.040 to about 1.036 (estimate) | none to train; reads below |
| A1b | The softest setting when the caller declares that the test rows come from other groups | inference option, no training | measured on the three grouped tables among the 22, and found on them after the fact: 0.813, 0.913 and 0.947 against the control with the temperatures held at 8,293 keys. Yardstick: 1.040 to about 1.029 if all three are declared (estimate) | none to train; one read of about 0.85 H100-h on tables not used to find it |
| A2 | The stage-3 end weights as they are | existing weights | measured: 2.3% better than A0's regression setting on the four ungrouped tables (1.0% better than A1 there); 10% worse on the grouped one; about 1% better on six classification tables; level on TabArena. Yardstick: 1.040 to about 1.036, or 1.030 with the classification gain (estimate) | none to train |
| A3 | The context of wide tables without the host state (recompute; or summaries from a subset) | inference code | time and memory: 500 s to 204 s per member at 200,000 × 771 on an 8x node; a million rows of a wide table become possible. The yardstick does not move | none to train; about 2 H100-h of profiling |
| A4 | A long-context stage, as short as suffices | additional stage | A2's, if a finished short stage does what the trial's step 1,000 did: yardstick about 1.037, or 1.031 (estimate) | 137 H100-h per 1,000 steps on 32 GPUs at up to 60,000 rows (measured): 69 to 137 for 500 to 1,000 steps, twice that with a control |
| A5 | A temperature per table, fitted on held-out context rows | per-table calibration at inference | an upper bound of 1.9% on five tables, nearly all of it the grouped table, which held-out context rows cannot find; not pursued | per table, a few forward passes over held-out rows |
| A6 | A temperature form that saturates, in the next training from scratch | architecture | not known; it would make A1 unnecessary | none by itself |
| A7 | Grouped splits in the prior | prior, retraining | the grouped tables (3 of the 22). At most what A1b measures, 1.1% of the yardstick, if the network learns to recognize them; not known | a stage-2-size run |
| A8 | A staged encoder or a row ICL that is not quadratic | from scratch | time; error not known | at least the 3,860 H100-h of the 1.5 recipe |

**A1. A cap on the temperature's key count.**
- *Mechanism.* Beyond the trained range, $a_h \log n$ makes every head attend to a smaller share of the context than the network was trained with (section 8.3.8, the probe). Reading $\min(n, n_{\max})$ instead of $n$ holds the share where training left it. Both attentions over rows must be capped together: capping either one alone is worse than capping neither ((a1), (a2)).
- *Evidence.* Measured: (b), (a3), (a1), (a2), the sweep, the probe, the guard. Read: other models bound this scale by construction (Causilo's bounded QASSMax, LimiX-2's truncated $(1 + w_h \log n)\beta_h$; section 8.3.4), and in language models "calibrating one temperature per model and length" repairs an "8–15%" miscalibration at 3.7 times the trained length (2611.31113, abstract; another architecture and task).
- *To build.* An inference option of the model, the cap, and the value shipped with the weights. A change of `tabsil`, so the user's decision. Below the cap nothing changes.
- *Where the cap sits.* The sweep (section 8.3.8): 8,293, 20,000 and 50,000 keys are equal over five tables; a higher cap is better for ungrouped tables and worse for the grouped one (0.813, 0.877, 0.910 as the cap rises). 50,000 keys is the value used below: it is the temperature of the 1.5 weights' best context, and no TabArena regression table has that many training rows.
- *Two limits of that choice.* It was made on the five tables it is judged on, so its 1.3% is optimistic until the reads on other tables are in (the cap at 8,293 on the other four regression datasets; the cap at 50,000 per member on all nine). And one cap has to serve both kinds of split, because the kind is not known at inference: for the cap at 50,000 instead of 8,293 the grouped table pays 12%.
- *The guard on TabArena* (section 8.3.8). A cap at the trained maximum (8,293 keys) costs 1.0% on TabArena's six regression datasets above it and 7.0% on the eleven classification ones, more the larger the table. On six large classification tables at 200,000 rows the same cap is level on average (1.008), which hides that the two grouped tables gain 7% and the four others lose 5%. So the cap is proposed for regression only and at 50,000 keys, above every TabArena regression table: TabArena does not change, by construction. Classification keeps its temperature.
- *Deciding reads, running* (section 8.3.9). (i) More rows under the cap: 500,000 rows and all rows on two tables. (ii) The cap as a prescription: per-member contexts of 200,000 rows with the cap against A0 on the 9 large regression datasets. (iii) The cap at 8,293 keys on the other four regression datasets.
- *Decision.* By the sweep's rule the cap is an equal of the short context at 200,000 rows, not ahead of it. It goes ahead of A0 if read (ii) is at most 0.99 with its interval below 1, or if read (i) shows that it makes a million rows usable where A0 stops at 50,000. Its one certain advantage otherwise is that it needs no rule about how many rows to read.

**A1b. The softest setting for tables declared grouped.**
- *What was seen.* Every grouped table among the 22 prefers softer attention than it gets, in both tasks. In regression, `electric_motor_temperature_prediction` at 200,000 rows is 0.813 against the control with the temperatures held at 8,293 keys, 0.877 and 0.910 with the caps at 20,000 and 50,000, and 0.895 with a 50,000-row context: it is best at the lowest cap, where the four ungrouped tables are best at the highest. In classification the cap at 8,293 keys gains `covertype` 0.913 and `sepsis_prediction_1m` 0.947 and loses on each of the four ungrouped tables. At 10,000 rows, inside the trained range, temperatures 20% lower cost the four ungrouped regression tables 2% to 41% and gain the grouped one 10% (the R4 arm).
- *What it is not.* A finding made after the fact on three tables, one of which was the example that raised the question. And nothing a model can do by itself today: whether the test rows come from other groups is not in the table.
- *To build.* An option by which the caller says so (a group column, or a flag), which holds the temperatures at the trained maximum for that table. A change of `tabsil`, so the user's decision.
- *Read elsewhere: can a benchmark pass it?* BeyondArena removes the information by design: "For label-per-sample datasets, we drop the group-index column to prevent models from overfitting to it during training" (2606.30410 §5). The three grouped tables among the 22 are of that kind (`group_labels` is `per_sample` in the run's `tasks.csv`), and TabSil's harness has no code for groups, so TabSil gets the default. TabPFN-3.5's report puts the group back for its own models: "Simply passing the group id as a categorical variable helps every TabPFN model and we score TabPFN-3.5, TabPFN-3.5-Fast, TabPFN-3.5-Thinking and TabPFN-3 with it"; with it, "On grouped data including large tables, TabPFN-3.5 moves from 1187 to 1267 Elo (rank 9 to rank 4) and TabPFN-3 from 1078 to 1108" (2609.17895 App. C.2.3; the captions of its Figures 3 and 4 say so too). So one published evaluation on this benchmark does give the model the group, as a feature. Whether the public leaderboard takes an entry scored that way was not checked. What the group id as a categorical feature does for TabSil is not measured either; it is a second form of the same option and needs the harness to keep the column.
- *Deciding read, awaiting approval* (section 8.3.9). BeyondArena's 17 grouped datasets that run (263 splits; 2,602 s of fit and predict in the 2026-12-04 run, about 0.85 H100-h with the setup), the 1.5 weights, every temperature times 0.8 (`--log-n icl=mult:0.8,summary=mult:0.8,decoder=mult:0.8`), against the 2026-12-04 control. Fourteen of the 17 have fewer than 100,000 training rows and played no part in the finding. Expected if the preference is general: G at most 0.97 on those fourteen. At most 0.98 with its interval below 1 on the fourteen: the option is worth building, and A7 has a measured target. Level or worse: the preference belongs to long contexts, and the choice of the cap in A1 is all there is to it.

**A2. The stage-3 weights as they are.**
- *Mechanism.* 2,000 steps on tables of up to 60,000 rows left every $a_h$ where it was and changed how the rest of the network works at the sharpness of long contexts.
- *Evidence.* Measured: (c), the read at 50,000 rows, the probe (the same attention shares as the 1.5 weights); level on TabArena (G 0.9995, `v2-top5-results.md`).
- *To build.* Nothing: `runs:/<run_id>/model/final.pt`. Shipping them is a release decision.
- *Their reach.* 200,000 rows. At 500,000 they lose again (section 8.3.8), so by themselves they do not make a million rows usable.
- *Classification.* About 1% better than the 1.5 weights on six large classification tables at 200,000 rows, 6 of 6, most of it on the two grouped tables (section 8.3.8).
- *Deciding read.* Per-member contexts of 200,000 rows for regression on the 9 large regression datasets against A0 at the same protocol (about 1.5 H100-h, from unit A's job times). Expected from the shared-context reads: about 1% better over the nine, the grouped table worse. At most 0.98 with its interval below 1: worth a release as the weights for large tables. Level: A0 or A1 stay, and these weights are evidence for A4 only. Not submitted.
- *A1 and A2 together.* Measured on one table: with both temperatures capped at their own trained maximum (48,600 keys), the stage-3 weights at 500,000 rows are 1.022 against their 200,000-row read on `rossmann_store_sales`, where the uncapped read was 1.162 (section 8.3.8). By the rule the cap is the general device: weights are capped at a length they were trained to, and a longer context needs no training to its length. The rows beyond 200,000 added nothing on that table.

**A3. Wide tables without the host state.**
- *Mechanism and evidence.* Section 8.2: derived from the measured per-cell time and copy rates; TabPFN-3 does the staged counterpart (2605.13986 §2.4.1). Not built.
- *To build.* A third path next to `_rows_interleaved_offload` that recomputes, with the equality tests the offload path has; optionally summaries from a row subset as an approximation, read against the exact path on the wide tables at 50,000 rows first.
- *Effect.* It removes a limit; it lowers no error. With it, a million rows of a 771-column table cost about 17 minutes per member before the row ICL.

**A4. A long-context stage, as short as suffices.**
- *What is known.* A stage 3 works: 2,000 steps removed the loss at 200,000 rows. What is not known is how few steps do, and what more length adds.
- *Evidence.* Measured: (c). Read: TabICLv2's rank on datasets above 10,000 samples goes from 5.50 to 4.71 with its stage 3 (2602.11139 App. B); Kumo-Tabular's stage 3 "adds at most 23" Elo on boards with few tables beyond its 60,000 rows (2611.23001 §7).
- *Cost.* Measured for the trial's setup: 137 H100-h per 1,000 steps. A stage of 500 steps is 69 H100-h. Rows beyond 60,000 are extrapolated: the row ICL of a 200,000-row table costs about 11 times that of a 60,000-row one.
- *What length buys.* The loss began near 1.2 times the trained $\log n$ for the 1.5 weights and between 1.13 and 1.22 times for the stage-3 weights. By that, an uncapped million-row context needs training to 100,000 to 200,000 context rows ($10^{6/1.2}$ to $10^{6/1.13}$), where a table's row ICL costs about 11 times that of a 60,000-row table. A cap needs none of it. So the case for a stage is not reach. It is what the stage-3 weights have over the cap inside their range: 1.0% on the ungrouped regression tables (2.3% over the short context) and about 1% on classification.
- *How short.* The trial had removed the loss by its step 1,000, halfway through its cosine and at half its peak learning rate: recovery 0.95, each table within 1% of the end weights (section 8.3.8). So the candidate is a stage of 500 to 1,000 steps with its own schedule, 69 to 137 H100-h at the measured rate, and as much again for a control of the same steps on stage-2 tables. That a finished stage of that length does what the halfway checkpoint did is expected, not measured.
- *Decision.* What the stage buys is known from the trial: about 1% over the cap on ungrouped regression tables and about 1% on classification at 200,000 rows, nothing on TabArena, and no reach beyond a few times its length. Whether that is worth 140 to 270 H100-h is the user's decision. This report does not put it ahead of A1.
- *A variant, ranked below the stage: temperatures drawn in training, without long tables.* By the identity of section 8.3.6, drawing a factor $k$ per table and letting the temperatures read $kn$ keys trains on the sharpness of long contexts at the price of short ones.
  - One condition is measured: the same $k$ goes to the row ICL and to the column summaries of a table. A temperature that differs between the two is worse than no change, in either direction ((a1), (a2)).
  - What it would give is not measured. Against expecting more than the cap (an argument, not a measurement): the target does not depend on $k$, so the best network under that training is the one whose output ignores it. It learns that sharpness beyond $\log n$ carries nothing, which is what A1 imposes without training, and it is the wrong lesson for real long tables, where more rows mean nearer neighbours. For expecting more: the stage-3 weights show that a network can learn to work at that sharpness, and this training shows it the same shares of the context. So its effect is somewhere from A1's to A2's, and where is not known.
  - If it is run, it is as a share of a stage with real long tables, and its test is whether the tables that gain from rows (climate, mercari, rossmann with the stage-3 weights) still gain.

**A5. A temperature per table.** The user removed test-time adaptation from the code in PR #6 for adding time without a measured gain on the model of that day, and asked not to see it proposed again without new evidence on the current model. The evidence here is new and specific: one scalar, the key count the temperatures read, moves the error of a large regression table by 10% to 50% (the arms above), and its best value differs between tables (the three grouped tables want the softest setting measured, in both tasks). A per-table fit of that scalar on held-out context rows costs a few forward passes, not a training, and uses every row. Read elsewhere: DiagScale "trains only 0.003–0.03% of model parameters and achieves gains comparable to full fine-tuning across three independently pretrained backbones" (2610.12005 §1); TFM-Retouche trains an input adapter through a frozen model with a guard that "falls back to the unmodified TFM when adaptation does not improve" (2605.06047 §3); Mitra-v2 fine-tunes per dataset in its released configuration (2609.04540 §3.5). The cheapest test needed no new run: from the sweep's arms, the best of the three caps per table against the best common cap, with more than 1% of G as the bar for building a calibration step. Chosen per table on the test error, which is an upper bound, the caps give G 0.886 against 0.904 for the best common one: 1.9% better, above the bar. But the grouped table is nearly all of it (0.813 against 0.910 at 50,000 keys); on the four ungrouped tables the choice adds 0.1% over the cap at 50,000. And a fit on held-out context rows cannot find the grouped table's value: rows held out at random share their groups with the rest of the context, so they behave like a random split. What the 1.9% asks for is knowing that the test rows come from other groups, which is A1b's subject, not a calibration. A5 is not pursued.

**A6 to A8.** A6 follows from A1: a form that is bounded in $n$ by construction would not need a cap chosen after the fact; it matters only at the next training from scratch. A7 has this behind it: the three grouped tables among the 22 all prefer soft attention, in both tasks (with the cap at 8,293 keys `electric_motor_temperature_prediction` is 0.813, `covertype` 0.913 and `sepsis_prediction_1m` 0.947 against the control, where the ungrouped tables prefer the sharper settings; section 8.3.8), and TabPFN-3.5 reports that its grouped prior moved that slice (2609.17895 §3.3; its grouped results are with the group id passed to the model, App. C.2.3); nothing at TabSil's scale. A8 would give up the interleaved encoder that Kumo-Tabular's ablation ranks first, or replace the row ICL by a design whose regression accuracy no paper read here reports.

### Track B: forecasting

| Rank | Candidate | Kind | Effect on W2 | Cost |
|---|---|---|---|---|
| B0 | The forecaster on the v1.2 weights (PR #70) | inference, done | measured: SQL Elo 1507 to 1583 on the 10 tasks | none |
| B1 | Wrapper features not yet measured: 12 seasonal periods; the target one season earlier as a feature | inference | not known | about 0.6 H100-h per arm (one fev run took 0.56) |
| B2 | The full fev-bench (100 tasks) for the 1.5 weights, the v1.2 weights and the pilot's | measurement | none; without it no forecasting row can be ranked | 5 to 10 H100-h per weights (unit B's estimate) |
| B3 | Sorted-split tables as a share of a stage-2-size fine-tune, against a same-steps control | fine-tune of all weights | between 0 and the pilot's 6% of SQL; on TabArena near zero by the derivation, unmeasured | about 10 H100-h at the pilot's scale, about 110 at stage 2's (unit B's estimates) |
| B4 | Forecaster-only weights (the pilot's) | existing weights | measured: SQL 5.7% and 6.4% lower than 1.5 (two seeds); 3% lower than B0 | none to train; a second weights file |
| B5 | Beyond the TabPFN-TS line: four mechanisms | prior, adapter or architecture | not known | below |

**B1.** The formulation cannot use the residual's memory (section 8.9). The one lag that needs no recursion over the horizon is the seasonal one: the target one period earlier is known for every horizon step up to a period. It is a wrapper change and is not in TabPFN-TS. The 12 periods are TabPFN-TS's current default. Each is one fev run against the default at the same weights; a candidate only if the suite's ratio is at most 0.98 with the window interval below 1.

**B2.** The 10-task suite cannot rank neighbours: its Elo interval is ±150 to ±230 (`forecast-research.md`), and a study of forecasting leaderboards finds that even the full boards' "ten displayed places" hold "fewer than two resolvable steps" (2611.31619 §1). Before any forecasting training is decided, the weights in question are read on the 100 tasks.

**B3.** The frame is TabPFN-3.5's: temporal structure belongs in the general model's prior, and a general checkpoint then matches a forecasting fine-tune (2609.17895 App. C.6). TabSil's cheap test of it is the mixed fine-tune that was never run: `sorted_split_prob` below 1 (PR #68) with the same steps for a control. Adopt for the next general weights if the fev ratio against the control is at most 0.97 with its window interval below 1 and TabArena is within the noise of two runs; if fev gains and TabArena loses, B4 remains the answer; if fev does not gain, B5.

**B4** is measured and waits for the user's decision on a second weights file (`forecast-research.md` §4).

**B5, by mechanism.** None is measured for TabSil.
- *Time in the general prior* (B3's frame): what TabPFN-3 and 3.5 did (2605.13986 §2.5; 2609.17895 App. C.6). To build: a series generator or the dynamic-SCM form; B3 is its cheapest test.
- *Attention that knows order and the horizon.* ApolloPFN argues that TabPFN-TS "lacks appropriate temporal inductive biases" and adds "Full Attention for Horizon-Aware Forecasting" (2603.15802 §1, §3; its numbers were not read). For TabSil this means test rows that see each other and positions over the rows, both changes of the row ICL and so a retraining.
- *An adapter on a frozen trunk.* Tafsut has adapter stages on a pretrained backbone (2611.38847 §4; numbers not read). On TabSil the classification and regression weights would stay bit for bit, so TabArena cannot move. To build: a small module on the regression head's inputs, trained on series; the cheapest test is the pilot's setup with the trunk frozen (2 to 3 H100-h).
- *A sequence-native in-context forecaster.* Baguan-TS describes "sequence-native ICL on raw multivariate inputs" as the third way between tabularized features and sequence models (2603.17439, abstract). That is another model, not a change of this one.

### Across both tracks

- **The order proposed.** For W1: decide A1 by its reads of the prescription and its guards; read A1b on the grouped tables it was not found on; build A3; keep A2 and A4 as the options that add about 1% on ungrouped regression tables and about 1% on classification inside 200,000 rows (0.4% to 1% of the yardstick), at no training (A2) or 140 to 270 H100-h (A4). For W2: B1 and B2, then B3.
- **A4 and B3 can share a control**: both are short stages of all weights at stage-2 or stage-3 sizes against the same steps without the change.
- **Not proposed:** separate models per task (no evidence at equal compute); a change of the regression head (regression is the stronger task on TabArena, and the head's bounds bind in forecasting, where B3 addresses the cause).
- **Smaller findings that need no decision now:** the target code saturates beyond a few standard deviations (section 3.7) and the prior clips targets at 4; a heavy-tailed prior exists unrun in PR #61. The first row ICL layer's temperatures have fallen to an average-everything regime (section 8.3.2).

## 10. Limits of this analysis, and sources

**Limits.**

- Most diagnostic reads are five regression datasets, 7 splits, one seed; the classification reads are six datasets, 10 splits. A reseed moves their G by about 1% and one of them (`rossmann_store_sales`) by 5%. Effects of 10% and more are safe; differences of 1% to 2% between two remedies are at the edge of that resolution.
- The stage-3 weights are one run of one recipe. Its step-1,000 checkpoint is the halfway point of a 2,000-step schedule, not the end of a stage of 1,000 steps.
- For classification the temperature was changed in two arms, both with the cap at 8,293 keys and the decoder capped with the rest: the guard on TabArena and six large tables. A cap at 50,000 keys for classification, and a cap that leaves the decoder alone, are not measured.
- That grouped tables prefer the softest setting (A1b) was found after the fact on three tables, and no read on other tables tests it.
- The cap is measured at three values on five regression tables, and 50,000 keys was chosen on those tables. Its reads on other regression tables are pending (section 8.3.9). TabArena is read with the cap at 8,293 keys only; that the cap at 50,000 leaves TabArena's regression tables unchanged follows from their sizes, not from a run.
- The yardstick values of section 9 are geometric means built from five regression and six classification tables at one shared context. None is a run of the 22 datasets.
- The toy models of section 8.3.3 assume how cosines are spread; the probe decided between them after the fact.
- The recompute path and the subset summaries are derived, not built. Their costs use measured constants of other paths.
- Costs marked as extrapolated are not from a timing job on the setup that would run.
- The comparison rests on the sections of the papers named in the text. A paper's silence in those sections is reported as "not given in the sections read", not as absence.

**Read for this report** (arXiv HTML unless stated, 2026-12-06): TabPFN-3 technical report 2605.13986 (§2, §2.4.1, §2.5, §3.3, Table 1, Figure 5); TabPFN-3.5 technical report 2609.17895 (§1, §2.2, §2.6, §3, App. C.6); TabICLv2 2602.11139 (§3, §4, §5, §8, App. B); Kumo-Tabular 2611.23001 (§2, §4, §5, §7, §8, §9, App. A.6, Table 2); Mitra-v2 2609.04540 (§2.4, §3.5, §3.6, one appendix paragraph); LimiX-2 2609.17488 (§2, Figure 2); Causilo 2609.22866 (§2.3); TabFM 2609.37959 (§1, Figure 3); TabAbax 2611.00562 (§1); InducedTFMs 2611.32504 (results and limitations); the BeyondArena paper 2606.30410 (§5, App. D.4); TabPFN-TS 2501.02945 (§3, §6.1); Chronos-2 2510.15821 (§3); the attention-temperature paper 2611.31113 (abstract, §1); DiagScale 2610.12005 (§1); TFM-Retouche 2605.06047 (§1, §3); ApolloPFN 2603.15802 (§1 and section titles); Tafsut 2611.38847 (section titles); Baguan-TS 2603.17439 (abstract); Vernier 2611.31619 (§1); the `tabpfn-time-series` CHANGELOG (GitHub, PriorLabs).

**Not read** (named in the surveys of 2026-12-06, which were guides and not sources): TabPFN-4's pages; the Causilo 1.5 card; Chronos-3, TimesFM-2.5 and TimesFM-3; the fev-bench result files and the current leaderboard; TabPFN-3's appendices beyond the passages above (its training rows per stage were not found); TabICLv2's appendix H; the selection and compression papers (CRUMB 2606.11473, TabDivER 2611.37302, QCOC 2610.11784); the numbers of DiagScale, TFM-Retouche (its appendix F), ApolloPFN, Tafsut and Baguan-TS; TempoPFN 2510.25502; the forgetting study 2610.08118 (opened, the cited numbers not found); FTFM 2610.25558; FirePFN; Seldon; Kumo-Tabular's code. A second round of surveys (`5-`, `6-`, `7-` in the same folder) arrived while this was written; its pointers were followed where the text above cites a source, and not otherwise.

**Checks.** `training/scripts/report_checks/`: `c01_attention_length.py` (section 8.3), `c02_context_sampling.py` (8.7), `c03_state_cost.py` (6, 8.2), `c04_quantile_tails.py` (8.4), each seconds on a CPU and ending in assertions; `weights_facts.py` with `weights_facts_job.json` (sections 3.6 to 3.8, a CPU job that opens weight files and runs no model); `diagnostics.py`, `eval_report.yaml`, `eval_report_tabarena.yaml` and `attention_summary.py` (the reads of sections 8.3.7 to 8.3.9). Tests: `training/tests/test_report_diagnostics.py`, `training/tests/test_report_weights_facts.py`.
