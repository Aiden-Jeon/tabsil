# Rank-1 work, unit C: training distribution, objective and curriculum

Status: written on 2026-12-01 on the branch `Aiden-Jeon/rank1-training`. **Nothing was trained or evaluated for it, and it used 0 H100-h.** It adds two opt-in prior variants, one training option and CPU checks, and prepares the GPU runs that would test them; those runs wait for the user's approval. No number below is an expected Elo gain: none has a basis. What a run would have to show is stated instead.

How to read it: **measured** is a number from a script of this pull request or from the records, **reported** is another group's statement, and **unknown** has no basis. G is the paired error ratio of `training/scripts/paired_report.py` (below 1 is better). The selection set is the development suite (48 AMLB tasks without TabArena data, `--suite dev`). The final evaluation is full TabArena (`--suite tabarena`, 816 splits), read once per arm after its decision.

## Summary

- **Where things stand.** The reference is the full TabArena board. Causilo 1.5 (default) is first there with 2026 Elo. The v1.2 weights score 1827 in the repository's harness, whose pool lacks the seven newest entrants, so the two numbers are not subtracted here. Causilo publishes no training recipe (README, model card, blog and arXiv 2609.22866 were read). Its config shows width 256 and 24 prediction layers, against width 128 and 12 layers for 1.0, and its classifier and regressor are separate files of about 1.1 GB each. The one lever with a measured broad gain for TabSil is compute (item 2.1: +63.4 live Lite Elo over #14). The 500K stage-1 continuation is another session's and is not touched here.
- **H1: no near-deterministic tables in stage 2** (`graph_scm_hicard_missing_nontrivial`). A diagnostic proxy flags 13.0% of the classification and 19.5% of the regression tables of the v1.2 stage-2 prior as near-deterministic, and none of the 48 development tables. The proxy is the estimator and threshold of the ExtraTrees probe of TabICL and Kumo-Tabular (OOB RMSE at most 5% of the mean's), run on at most 3,000 permuted rows of each table. It is not H1's own removal rate in training (§1.5). Kumo-Tabular draws such tables again in its stage 1 and keeps half in stages 2 and 3. TabSil has the option (`reject_trivial_prob`) but ran it only inside the PS1 bundle, which was stopped without a result. The change applies to every table, so it is broad. Its size is unknown.
- **H2: heavy-tailed regression targets in stage 2** (`graph_scm_hicard_missing_tails`, with `redraw_borders`). The graph SCM clips targets at 4 sds. 5% of the prior's stage-2 regression targets reach 5 train-row sds and 0.5% reach 8. Of the development suite's 25 regression targets, 32% and 20% do. The v1.2 regression borders put a single bucket on everything above 4.22 sds. The variant ports Kumo-Tabular's stage-3 target warp (20% of the regression tables, per attempt). The change is narrow: about 10 of the 25 development regression tasks, and classification tables are unchanged.
- **Measured but not chosen: the tasks' weight in the shared layers.** In v1.2's own stage-2 run, the regression gradient in the shared column and row stages is 22% of the classification gradient (25–30% in stage 1). Muon keeps one momentum buffer for both tasks. TabICLv2, Kumo-Tabular and Causilo train separate models. Which way a change would move the board is unknown (§2.3), so no run is proposed.
- **For unit A (inference): the border grid.** A raw-z ensemble member can express tail mass above 4.2 sds only as the training maximum (§2.4). Testing other borders on the v1.2 weights is an inference experiment, which `swap_borders.py` supports.
- **Cost, if both arms run to the end:** about 420 H100-h. Each arm is about 200 H100-h at item 2.1's measured cost, with the smoke and the evaluations on top. This is a control-based estimate: H1's redraws and H2's border draw can change it, and the smoke measures both. A futility read at step 5,000 can stop an arm after about 100.

## 1. What is measured here

All on a CPU, without any benchmark score. Target and class statistics come from train rows only; the probe column is a diagnostic proxy with its own row scope (§1.5). Per-table files of `prior_coverage.py` (`PYTHONHASHSEED=0`), each folder with a `PROVENANCE.json` (argv, row scopes, cap, seeds, pipeline point, package versions):

- `training/scripts/rank1_training/results/stage2/`: 200 tables per prior and task at stage-2 sizes, and the development suite. Run on a laptop before the user's rule of 2026-12-01 against large local work.
- `results/stage1/`: the control's stage-1 prior (`graph_scm`), 200 tables per task at stage-1 sizes. Run on Databricks serverless CPU, job 716735804590100, run 117330089690771, attempt 0 only. The coverage subprocess took 227.7 s, inside a task execution of 327 s, a setup of 226 s and a parent run of 553.732 s. The source was a frozen 81-file snapshot (content sha256 `4edb8e45…`), equal file by file to commit `9faf7a9`; later commits changed three of those files (§1.6).

The census is `results/openml_binary_census.*`, and the gradient balance `results/task_gradient_balance.json`.

### 1.1 Prior against the development suite

| | Near-deterministic by the diagnostic proxy (§1.5): classification / regression | Regression target \|z\| > 4.2 / > 5 / > 8 | Distinct-value share of the target (median) | Binary tables with a rarest class below 10% |
|---|---|---|---|---|
| `graph_scm_hicard_missing` (v1.2's stage-2 prior) | 13.0% / 19.5% | 9.0% / 5.0% / 0.5% | 0.96 | 9.8% |
| `…_nontrivial` (H1) | 0.0% / 0.5% | 16.0% / 8.5% / 3.5% | 0.98 | 9.2% |
| `…_tails` (H2) | 13.0% / 21.0% | 19.0% / 12.0% / 6.0% | 0.91 | 9.8% (same tables) |
| Development suite, fold 0's train rows (23 / 25 tasks) | 0 of 23 / 0 of 25 | 40% / 32% / 20% | 0.47 | 3 of 13 |
| `graph_scm` at stage-1 sizes (v1.2's stage-1 prior; the remote run) | 16.5% / 19.0% | 7.0% / 4.0% / 1.5% | 0.98 | 10.7% |

- The rows in this table are stage-2 sizes, except the last.
- The proxy's scope is in §1.5. On the development suite its lowest ratio is 0.37 for classification and 0.065 for regression (`energy_efficiency`).
- H1's 0.0% / 0.5% is the proxy applied to the tables H1's generator delivers. It does not show that the filter worked or failed: the proxy fits other rows than the filter, and after 1,000 attempts the generator accepts the next table.
- H2's probe column is measured after the warp; the training filter sees the target before it.
- The stage-1 tables have 1,024 rows, under the cap, so the probe saw every row, but permuted and after `_accept`. This is still the proxy. Which numeric package versions that run imported is not known (§1.6).
- By the proxy, prior tables are also easier overall. The median probe ratio is 0.54 for classification and 0.36 for regression, against 0.77 and 0.65 on the development suite.
- By the proxy, the near-deterministic classification tables are mostly binary: 22 of 122 binary tables (18%), against 4 of 78 multiclass (5%). The median binary ratio is 0.47, against 0.77 for the development suite's 13 binary tasks, whose lowest ratio is 0.37. So H1 mainly changes the binary tables. This describes the prior; it does not say what H1 does to binary accuracy.
- The target |z| uses the train rows (ddof 0), as inference standardizes the target.

### 1.2 Class balance: no gap

The rarest-class share of 735 active binary OpenML datasets (500 to 100,000 rows, 3 to 501 features, without draws of known generators; metadata only, read on 2026-12-01): 12.5% below 10%, 25.6% below 20%, median 0.445. The prior has 9.8% and 22%. **A class-imbalance prior is not proposed.**

### 1.3 Task balance in the shared layers

The median over the logged windows of `grad_norm/regression/<group>` over `grad_norm/classification/<group>` (`task_gradient_balance.py`):

| Run | cell encoder | column stage | row stage | row ICL (first / last tenth) |
|---|---|---|---|---|
| Stage 1, 30K steps from scratch (1B C s0) | 0.26 | 0.25 | 0.30 | 2.80 (2.56 / 0.46) |
| Stage 2, #14 (150K stage 1) | 0.22 | 0.22 | 0.23 | 0.86 (1.59 / 0.42) |
| Stage 2, item 2.1 (the v1.2 weights) | 0.22 | 0.22 | 0.23 | 0.96 (1.74 / 0.39) |

The ratio is close to the ratio of the loss values: cross-entropy about 0.30 and the pinball loss about 0.06 at the end of stage 2.

### 1.4 The v1.2 border grid

Read from `model.safetensors` at the Hub tag `v1.2` (HTTP range requests, about 20 KB). There are 5,001 borders from −22.59 to 22.59. The 0.9998 border is at 4.22, so the last bucket is [4.22, 22.59], and the first one is [−22.59, −4.34]. `EnsembleRegressor` values the outer buckets at the training minimum and maximum. Four of the eight members see the target in z units, and the other four after a Yeo–Johnson transform. A z member can therefore express any mass above 4.22 sds only as the training maximum.

### 1.5 What the probe numbers are

`prior_coverage.py`'s `probe_ratio` is a diagnostic proxy of the filter that H1 turns on, not that filter. It uses the estimator and the threshold of `tabicl` 2.2.0's `should_filter`: 25 trees of depth 6, bootstrap OOB, `random_state` 1, near-deterministic at a ratio of 0.05 or below. It differs from the training filter in three ways:

| | The recorded proxy | The training filter (`generator.filtered`) |
|---|---|---|
| Rows of a prior table | train and eval rows | train and eval rows |
| Rows of a real table | fold 0's outer-train rows (no real tables in training) | — |
| Order and cap | a seed-0 permutation, cut at 3,000 | generation order, every row (up to 10,240 in stage 2) |
| Pipeline point | after `_accept`: DropInvalid, CoverClasses' row order, H2's warp; before the realism parts and missing values | the generator's raw table, before all of these (targets before the warp) |

- Permuting the rows changes the bootstrap's draws, so even without the cap the proxy's decision is not the filter's decision.
- On the real side, categorical columns are integer codes and missing values the column median.
- So the recorded 13.0% / 19.5% are records of this definition. They are not H1's rejection rate in training, and they are not a matched train-only comparison of prior and real tables. The stage-1 numbers use the same definition.
- **Two more diagnostics are implemented and not run. Neither is H1's removal rate.**
  - **The post-hoc trivial-predicate share on generator deliveries** (`--delivered-trivial-predicate`). It takes the tables the chosen prior's generator delivers, after that prior's own bounded filters, and leaves out invalid deliveries (TabICL's NaN tables). On each of the others it evaluates the training probe's trivial check alone, on the delivered table: every row, generation order. It reports the counts: deliveries, invalid deliveries, evaluable deliveries, and true. With no evaluable delivery the share is null. `requested_classes` is the class count asked of the generator, not the classes present.
    - It does not observe the generator's internal attempts, rejections or its unprobed fallback after 1,000 tries, the pipeline's later acceptance and redraws, or the final training tables.
    - On the control prior it counts trivial deliveries, not the attempts H1 would spend on redraws.
    - On H1's prior, a delivery kept without the fallback should evaluate false under the same predicate, and a fallback delivery can be true. Mocked tests show both; how often the fallback occurs is not measured.
    - An operational removal rate needs a counter protocol across those stages, which is not implemented.
    - Its scope is under A's review, so it is not run before that.
  - **A train-only proxy** (`--probe-rows train`), whose prior rows match the real side's outer-train scope.

  Each is about 400–600 tables at stage-2 sizes, a few minutes on 4 remote CPUs.

### 1.6 Provenance of the stage-1 run

- **Source.** The run used a frozen 81-file snapshot (content sha256 `4edb8e4556399b72…`, base `7ebb59f`). File by file, it equals commit `9faf7a9`, the earliest commit of this pull request that matches all 81; commits `9faf7a9` to `1e3acfa` all match. `80839d4` later changed three of the files:
  - `prior_coverage.py`'s code: new options, with the defaults keeping the run's selection; sha256 `750e29a6…` in the snapshot, `c9e919a5…` at `80839d4` and `4bc18b5` (later corrections changed the script again);
  - the comments and docstrings of `variants.py` and `target.py`, whose code is unchanged (their ASTs without docstrings are equal).
- **Packages, kept apart (`results/stage1/RUNTIME_PROVENANCE.json`).**
  - **Requested:** the job's environment spec asked for numpy 2.4.6, pandas 3.0.6, scipy 1.17.1, scikit-learn 1.9.1, torch 2.11.0+cpu and tabicl 2.2.0.
  - **Recorded distribution metadata:** the run recorded numpy 2.1.3, pandas 2.2.3, scipy 1.15.1, scikit-learn 1.6.1, torch 2.11.0+cpu and tabicl 2.2.0, in `remote-run-metadata.json`, kept as written. They come from a name-keyed dict over every installed distribution in the task's parent process, where a later duplicate overwrites an earlier one.
  - **Imported by the run: unknown.** The coverage ran in a child process (`sys.executable`, `PYTHONPATH` replaced by the source folders), and no module version or file was recorded.
- **A later probe of the same environment spec** (`serverless_import_probe.py`: job 659580337468925, run 22890280693146, attempt 0 only, SUCCESS; setup 196 s, execution 55 s, parent run 252.131 s; imports only).
  - In the parent and in a child started as the run started its own, numpy, pandas, scipy and scikit-learn each have two distributions: the venv's requested version first, then the base image's in `/databricks/python/lib/python3.12/site-packages`. The platform puts that folder on `sys.path` after the venv, although `pyvenv.cfg` has `include-system-site-packages = false`.
  - `import` and `importlib.metadata.version` give the requested versions, and the run's dict reproduces exactly the recorded values.
  - This shows the mechanism of the environment spec. It is not proof of what the earlier run, in another environment instance, imported.

## 2. Candidates and why two

| Candidate | Evidence | Verdict |
|---|---|---|
| Near-deterministic tables (H1) | §1.1; Kumo-Tabular's recipe (stage 1 `--keep-trivial-prob 0`, stages 2–3 keep half); TabICLv2's scripts filter only unpredictable tables | **chosen**: broad, a published remedy, never tested alone |
| Heavy-tailed regression targets (H2) | §1.1, §1.4; Kumo-Tabular's `WarpTargetTails` (`--y-heavy-tail-prob 0.2` in stage 3, 0 before) | **chosen**: a measured gap, a published remedy, narrow |
| Task weight in the shared layers: step ratio, a momentum buffer per task, or one stage-2 checkpoint per task | §1.3; separate models in TabICLv2, Kumo-Tabular and Causilo | measured, not run: §2.3 |
| Class imbalance | §1.2 | no gap |
| Discrete regression targets | median distinct-value share 0.47 real against 0.96 prior | measured gap, no published remedy and no reason to expect an RMSE effect; noted only |
| Context-size curriculum | stage 3 on tables up to 60K rows: 1.000, 0.999 above 10K rows (v2 results); 2,048 → 4,096 context rows negative for TabSil and Kumo-M (Codex line); the 500K/40K plan holds the length lever | not proposed |
| More real tables | the 79-table continuation was 1.4% worse than its control. A plausible cause, not tested: 32,000 classification draws from 27 tables in 2,000 steps, about 1,200 per table. No larger leakage-checked corpus exists | not proposed |
| A second prior family (tree or MLP SCMs) | reported (arXiv 2602.11139, through a search summary, not opened): TabICLv2's architecture trained on TabICL v1's mixed prior worsens in validation loss; Kumo-Tabular's other prior parts measured 1.003 (R10) | not proposed |
| Ranking loss, masked-feature reconstruction | Codex line: both stopped for futility | not repeated |

### 2.3 Why the task balance is not run

By gradient norm, the classification gradient is about 80% of the two in the column and row stages, and the momentum carries it into the regression steps. A change in either direction is plausible. Giving regression its own momentum or its own stage-2 checkpoint should help regression (13 of 51 board datasets). It also takes away the classification direction that regression steps now repeat, and classification is 38 of the 51 datasets. More classification steps would shift a part that is already classification-heavy. The records give no sign for any of these, so the measurement is left here as evidence for a later plan. If one is wanted, the smallest test is a stage-2 branch with one momentum buffer per task (no code yet).

### 2.4 For unit A

The coarse tail bucket (§1.4) is an inference property of the v1.2 weights, independent of H2's training. `training/scripts/rank1_training/swap_borders.py` writes a checkpoint with one model's weights and another's borders. For example, the v1.2 weights with borders drawn from the H2 prior can be evaluated with `eval.py --regressor-path`. This pull request does not change any inference default.

## 3. H1: `graph_scm_hicard_missing_nontrivial`

- **Change.** `graph_scm_hicard_missing` plus `reject_trivial_prob` 1. A table the probe solves is drawn again, for up to 1,000 attempts. After that the generator accepts the next table, so the variant does not guarantee zero near-deterministic tables. The probe already runs for every table, because `filter_unpredictable` is on in the recipe, so the option adds redraws and no probe. Classification and regression change alike.
- **Why it could help.** By the proxy, no real table of the development suite is near-deterministic, while 13–20% of the prior's stage-2 tables are; among classification tables they are mostly binary (§1.1, §1.5). Those tables use stage-2 compute, and their answer can be read off one or two features. They also teach the model confident answers on tables that look clean. Removing them aims the same compute at tables shaped more like real ones.
- **Why it could fail.** Kumo-Tabular keeps half of them in stages 2 and 3 and gives no ablation, so the published evidence is a design choice and not a measurement. Removing them also removes practice with sharp functions. The probe sees the SCM table before missing values, and Kumo's sees the finished table.
- **Expected effect: unknown.**
  - The change acts on every table, and on the live board breadth is what moves Elo: a uniform 0.73% error cut is about +107 Lite Elo.
  - Nothing measured gives its size, and TabSil's stage-2 response to more informative tables has never been measured.
  - How many tables H1 replaces in training is not measured either. The proxy suggests a share of that order. The delivered-table diagnostic of §1.5 would not measure it either: an operational removal rate needs a counter protocol, which is not implemented.

## 4. H2: `graph_scm_hicard_missing_tails` with `redraw_borders`

- **Change.** `graph_scm_hicard_missing` plus `tail_warp_prob` 0.2 (`transforms.WarpTargetTails`, a port of sdm's transform at commit `c17f88f`). With probability 0.2 per attempt, a regression target is standardized and then warped:
  - with equal chance, a signed power, $v^{p_+}$ for $v \ge 0$ and $-\lvert v\rvert^{p_-}$ below, with $p_\pm \sim \text{LogU}(0.05, 5)$;
  - or a signed $\operatorname{expm1}(\lvert v\rvert s)$ with $s \sim \text{LogU}(0.3, 2)$.

  The result is clipped at ±100 and standardized with its train rows.
  - Both warps are non-decreasing, so the rows keep their order, with ties where the clip binds.
  - Some power draws lighten the tails, so not every warped target is heavier-tailed. §1.1: 12% of the variant's targets pass 5 sds, against 5% without.
  - A warped table whose train-row spread is at most a tenth of its all-row spread is drawn again, so the accepted share of warped tables need not be exactly 20%.
- **Train-row scaling.** Over all rows, an extreme eval value widens the sd, and the train targets then have an sd below 1, which never happens at inference. Kumo-Tabular standardizes every target with its train rows in its loader. Here only the warped tables are, so the other tables stay those of the control. This removes the scale cue, since the warped train targets have sd 1. The standardization before the warp uses all rows, as sdm's does, so the warped train values still depend a little on the eval rows.
- **Borders.** A stage-2 run from stage-1 weights keeps the stage-1 borders by default. With `redraw_borders` it draws them from its own prior, so the grid gets buckets past 4.2 sds (tested on CPU). The borders do not enter the loss, so training is the same either way.
- **What does not change.** Classification tables: the same tables, draw for draw (tested).
- **Expected effect: unknown, and small in Elo if it is confined to its subset.** The pre-registered subset is the development regression tasks whose fold-0 train targets exceed 4.2 sds: 10 of 25 (task ids 359939, 359940, 233215, 359933, 359932, 359951, 359944, 361622, 359930, 361256). The predicted sign is a lower RMSE there and no change elsewhere. A narrow change was worth few Elo before: #14's four named datasets gave 4.5 of its 37.6 live Elo. The cross term (the v1.2 weights with H2's borders) can rule out a gain that is the grid's alone. It does not separate the warp, the train-row scaling, the larger regression gradient and their interaction with the grid.
- **A side effect to read.** Heavier targets give larger pinball losses, so the regression gradient grows and §1.3's ratio rises. Part of a regression gain could then come from that and not from the tails. The run logs the ratio, and the read compares it with item 2.1's 0.22.

## 5. The experiment package (not approved; 0 H100-h spent)

### Control and arms

- **Control: item 2.1, the v1.2 weights, seed 0 alone, fixed here before any arm runs.**
  - The recipe: stage 2 on `graph_scm_hicard_missing`, 10K steps, one 8xH100 node, micro batch 1, weight average 10 every 100.
  - The stage-1 weights: Hub commit `502504a4b5d612619e84e549da644c89ab10cc40`, the branch `v1.2-stage1-250k` as read on 2026-12-01. The branch name can move, so the commands use the commit.
  - The runs: MLflow `1802820ca03f44de9dd7682d9c2762ae` (steps 0–5,000, with `checkpoints/step_0005000.pt`) and `c58eaed229cc46c3a8f1e20aae75b0b8` (the final weights, `model/final.pt`). These are the Hub tag `v1.2`, at commit `764735f3ab8c366be3f0ed445b0b6aa6ff63f397`.
  - The evaluations: `da9665b3…` (development suite) and `fd8a85ff…` (full TabArena, harness 1827).
  - 2.1's seed-1 replication on 32 GPUs is not part of the control. Changing the control after an arm's result is seen would let the result choose it.
- **Arms: the control's recipe with one change each, seed 0.**
  - H1: `TABSIL_PRIOR_TYPE=graph_scm_hicard_missing_nontrivial`.
  - H2: `TABSIL_PRIOR_TYPE=graph_scm_hicard_missing_tails` and `TABSIL_REDRAW_BORDERS=1`.

  Neither is combined with the other, nor with the 500K stage 1.

### Commands

One 10,000-step schedule per arm, in three jobs.

- **Steps 0–200**, the smoke and timing job, start from the weights of the 250K stage 1 (`TABSIL_INIT_HUB`).
- **Steps 200–5,000** resume the smoke job's last checkpoint (`latest.pt` at step 200).
- **Steps 5,000–10,000** resume that job's checkpoint (`latest.pt` at step 5,000).

A resume keeps the run's weights, optimizer, scheduler, step, seed, prior, batch, table sizes and regression borders. `train.py` accepts only one of `TABSIL_INIT_HUB` and `TABSIL_RESUME_RUN_ID`, so `INIT` is given to the first job only. Every job gives `TABSIL_STEPS=10000`: `train.yaml`'s default of 300 would become a resumed run's step count. `tests/test_rank1_doc_commands.py` runs these three lines, for both arms, through `train.py`'s own argument and resume handling.

```bash
# shared by the three jobs of an arm: item 2.1's recipe
COMMON="--override mlflow_experiment_directory=$MLFLOW_EXPERIMENT_DIR \
  --override env_variables.TABSIL_CONFIG_NAME=stage2 --override env_variables.TABSIL_STEPS=10000 \
  --override env_variables.TABSIL_SEED=0 \
  --override env_variables.TABSIL_WEIGHT_AVERAGE=10 --override env_variables.TABSIL_WEIGHT_AVERAGE_EVERY=100 \
  --override env_variables.TABSIL_NUM_WORKERS=16 --override env_variables.TABSIL_COMPILE=1 \
  --override env_variables.TABSIL_TF32=1 --override env_variables.TABSIL_MUON_DISTRIBUTED=all"
# the first job only: the weights (and borders) of the 250K stage 1, the commit of the Hub branch
# v1.2-stage1-250k on 2026-12-01
INIT="--override env_variables.TABSIL_INIT_HUB=aiden-jeon/tabsil@502504a4b5d612619e84e549da644c89ab10cc40"
H1="--override env_variables.TABSIL_PRIOR_TYPE=graph_scm_hicard_missing_nontrivial"
H2="--override env_variables.TABSIL_PRIOR_TYPE=graph_scm_hicard_missing_tails --override env_variables.TABSIL_REDRAW_BORDERS=1"
ARM="$H1"  # or "$H2", with run names tabsil-rank1-h2-*

# 1. smoke and timing: steps 0-200, with per-GPU timing
databricks air run -f training/scripts/train.yaml $COMMON $INIT $ARM --override mlflow_run_name=tabsil-rank1-h1-s2 \
  --override env_variables.TABSIL_STOP_STEP=200 --override env_variables.TABSIL_RANK_TIMING=1 \
  --override timeout_minutes=90
# 2. if the smoke passes: steps 200-5,000; SMOKE_RUN is the MLflow run id of job 1
databricks air run -f training/scripts/train.yaml $COMMON $ARM --override mlflow_run_name=tabsil-rank1-h1-s2-c1 \
  --override env_variables.TABSIL_RESUME_RUN_ID=$SMOKE_RUN --override env_variables.TABSIL_STOP_STEP=5000 \
  --override timeout_minutes=1080
# 3. if the step-5,000 futility read passes: steps 5,000-10,000; CHUNK1_RUN is the run id of job 2
databricks air run -f training/scripts/train.yaml $COMMON $ARM --override mlflow_run_name=tabsil-rank1-h1-s2-c2 \
  --override env_variables.TABSIL_RESUME_RUN_ID=$CHUNK1_RUN --override timeout_minutes=1080

# 4. evaluations, with item 2.1's inference flags
#    development suite (the selection set), one H100:
databricks air run -f training/scripts/eval.yaml --override mlflow_experiment_directory=$MLFLOW_EXPERIMENT_DIR \
  --override env_variables.TABSIL_SUITE=dev --override mlflow_run_name=tabsil-rank1-h1-dev \
  --override "env_variables.TABSIL_EXTRA_ARGS=--classifier-path runs:/<final run>/model/final.pt \
  --regressor-path runs:/<final run>/model/final.pt --member-kinds numeric-cycle --categories counts"
#    full TabArena (the final evaluation): eval_arena.yaml with TABSIL_SUITE=tabarena, TABSIL_SHARDS=8,
#    compute.accelerator_type=GPU_8xH100 and compute.num_accelerators=8, TABSIL_CHECKPOINTS="--classifier-path
#    runs:/<final run>/model/final.pt --regressor-path runs:/<final run>/model/final.pt" and the same
#    TABSIL_EXTRA_ARGS flags (--member-kinds numeric-cycle --categories counts)
#    step-5,000 reads: the same dev job on runs:/<job 2's run>/checkpoints/step_0005000.pt and, once,
#    on item 2.1's runs:/1802820ca03f44de9dd7682d9c2762ae/checkpoints/step_0005000.pt
# 5. H2's cross terms (borders only, no training): swap_borders.py --weights <v1.2 final> --borders <H2 final>
#    --log-run-name tabsil-rank1-h2-cross-v12w, then the dev job on its runs:/<id>/model/final.pt
```

### Smoke checks, before continuing (read on steps 100–200)

- **Speed.** Seconds per step against item 2.1's 9.3 s at the same steps (same seed and schedule; the tables differ by design). If an arm is more than 30% slower, its cost goes back to the user (rule 9). H1's redraws add CPU work per table; the smoke also shows whether any GPU waits for its tables (`rank_*` metrics).
- **Health.** Finite losses, no collapse rewind, no skipped step (`skipped_steps` and `rewinds` in the checkpoint).
- **H2 only.**
  - The time of the border draw before step 0: 20,000 prior tables on rank 0's CPUs while the GPUs wait (the log line `regression borders: 20000 datasets, …s`). It is not timed yet.
  - The number of borders beyond ±4.2 sds; v1.2 has one per side, and the H2 prior should give more.
  - The column/row-stage gradient ratio, against 2.1's 0.22.

### Decision rules (fixed before any run)

- **Futility at step 5,000.** Pair the arm's step-5,000 checkpoint with item 2.1's at the same step and schedule point, on the development suite. Both runs must have 0 skipped steps and 0 rewinds by then; otherwise the read is reported as not comparable. Stop the arm if:
  - its pooled G is at or above 1.009 (worse than the control by more than ν_dev, the 0.9% between two stage-2 seeds on this suite, phase 1A);
  - for H2, also if its pre-registered subset's G is at or above 1.000.

  Stopping saves about 100 H100-h per arm.
- **Adoption at step 10,000, on the development suite only.**
  - Pooled G ≤ 0.982, which is exp(−2ν_dev), the branch rule the v2 plan used for this suite, with the 95% CI below 1.
  - Neither task worse than the control by more than 0.5%.
  - For H2, the subset G below 1, and the cross term (the v1.2 weights with H2's borders) not reaching the arm's subset G. That shows the gain is the training's and not the grid's.
- **If neither passes: "not resolved", and no further run starts from it.** The 1.8% gate is a decision rule set from the historical seed difference on this suite, not a measured detection limit or a power guarantee. An effect smaller than that will most likely end here (retrospective rule 5).
- **The final evaluation reports and does not select.** Full TabArena (816 splits, harness Elo against 1827 and the 816-split paired G against the v1.2 run) is read once per finished arm. A disagreement with the development suite goes to the user, with no change of mixture, stop point or checkpoint made on TabArena.

### Budget

$$\text{H100-h} = \frac{g \times (u + S \times t)}{3600}$$

- g = 8 GPUs, S = 10,000 steps.
- t ≈ 9.0 s per step all-in, measured for item 2.1: its two 5,000-step chunks took 45,228 s and 44,995 s on the node.
- u covers compiles, uploads and the chunk restarts, already inside 2.1's chunk times. H2 adds its border draw, which is not timed.
- Each arm is about 200 H100-h at the control's speed. This is a control-based estimate: H1's redraws and H2's border draw can change it, and the smoke measures both.

| Item | H100-h |
|---|---|
| Smoke, per arm (200 steps plus compile, uploads and, for H2, the border draw; it continues into the run) | about 7, of which about 6 count toward the run |
| Arm to step 5,000, per arm | about 100 |
| Arm to step 10,000, per arm | about 200 |
| Evaluations per arm: two development-suite reads (0.2 each), full TabArena (1.7), TabArena-Lite (0.3) | about 2.5 |
| Item 2.1's step-5,000 development read (once); H2's two cross-term reads | 0.2; 0.4 |
| **Both arms to the end** | **about 410 to 420** |
| Both arms stopped at step 5,000 | about 210 |

- **Wall time.** About 26 hours per arm on one node; the two arms can run side by side on two nodes.
- **Expected gain in Elo: unknown for both arms.** H1 is the broader. If only one arm runs, H1 first.

## 6. Implementation

- `priors/transforms/target.py`: `WarpTargetTails` and `warp_tails` (sdm, Apache-2.0; NOTICE).
- `priors/graph_scm/__init__.py`: the `tail_warp_prob` option, one of `TARGET_FIELDS`, so the borders follow it.
- `priors/graph_scm/variants.py`: the two variants. `priors/__init__.py`: their names.
- `training/config.py`, `training/loop.py`, `scripts/train.py`: `redraw_borders` (`--redraw-borders`, `TABSIL_REDRAW_BORDERS=1`). A resumed run keeps its own borders.
- `scripts/rank1_training/`:
  - `prior_coverage.py`: §1.1, with `--openml-census` for §1.2, and the two unexecuted diagnostics of §1.5 (`--delivered-trivial-predicate`, `--probe-rows train`, `--probe-cap`). Its defaults reproduce the recorded runs' selection, and every run writes a `provenance.json`;
  - `task_gradient_balance.py`: §1.3;
  - `swap_borders.py`: §2.4 and H2's cross terms;
  - `serverless_import_probe.py`: §1.6, which packages a serverless task and its child import;
  - `results/`: their small outputs.
- **Defaults unchanged.** Every option is off by default, and the existing priors draw the same tables (`tests/test_default_behavior.py` passes). The release weights and inference defaults are untouched.
- **Tests: `tests/test_rank1_priors.py`.**
  - The warp's formulas, its order preservation, its train-row scaling, its share, its redraw and its seed.
  - The warp takes SCM targets past the 4-sd clip (paired), and the borders follow it.
  - The classification tables of the tails prior are identical to the control prior's.
  - The non-trivial prior's probe rejects what it should.
  - `redraw_borders` with init and resume.
  - A tiny CPU training run on the tails prior with finite losses and weights.
  - The train-script flag, and `swap_borders`.
- **Tests: `tests/test_rank1_doc_commands.py`.** The three documented jobs of each arm run through `train.py`'s `main`, with MLflow, the Hub download and training replaced. It checks the environment each line gives, the 10,000-step schedule, the stops at 200 and 5,000, and that each job resumes the one before it. It also checks that a resume that also takes the stage-1 weights is refused.
- **Tests: `tests/test_rank1_coverage_script.py`.**
  - The probe's row selection.
  - The delivered-table diagnostic's contract, on mocked tables through the real `filtered`:
    - the bounded fallback can deliver a trivial table on H1;
    - the share counts deliveries, not attempts;
    - invalid deliveries leave the denominator;
    - the share is null without an evaluable delivery;
    - `requested_classes` is the request.
  - The provenance.
- **Shared files with other units.** `training/config.py`, `training/loop.py` and `scripts/train.py` get one option each, a few lines; nothing else outside `priors/` and `scripts/rank1_training/` changes.

## 7. Reproduction (CPU)

```bash
uv sync --all-packages --frozen
PYTHONHASHSEED=0 uv run --frozen --package tabsil-train pytest training/tests/test_rank1_priors.py \
  training/tests/test_rank1_doc_commands.py training/tests/test_rank1_coverage_script.py
PYTHONHASHSEED=0 uv run --frozen --package tabsil-train python training/scripts/rank1_training/prior_coverage.py \
  --stage 2 --tables 200 --priors graph_scm_hicard_missing graph_scm_hicard_missing_tails \
  graph_scm_hicard_missing_nontrivial --out training/scripts/rank1_training/results/stage2
uv run --frozen --package tabsil-train python training/scripts/rank1_training/prior_coverage.py --openml-census \
  --out training/scripts/rank1_training/results
DATABRICKS_CONFIG_PROFILE=<profile> MLFLOW_TRACKING_URI=databricks uv run --frozen --package tabsil-train \
  python training/scripts/rank1_training/task_gradient_balance.py --run "<label>=<run id>[+<run id>]" ...
```

The coverage run is about 1,250 tables of CPU work, which takes a few minutes on 8 processes. Under the user's rule of 2026-12-01 against large local work, it is repeated on a remote CPU, not on a laptop. The stage-1 run was done that way, on Databricks serverless CPU. The two diagnostics of §1.5 are not run. If they are, they are remote CPU jobs too:

```bash
# the post-hoc trivial-predicate share on deliveries (not a removal rate; not run, under A's review)
python training/scripts/rank1_training/prior_coverage.py --delivered-trivial-predicate --stage 2 \
  --tables 300 --processes 4 --priors graph_scm_hicard_missing --out <dir>
# a train-only proxy (prior probe rows = train rows, the real side's outer-train scope)
python training/scripts/rank1_training/prior_coverage.py --stage 2 --tables 200 --processes 4 \
  --priors graph_scm_hicard_missing --probe-rows train --no-real --out <dir>
```

## 8. Limits

- **Stage 1 covers the control's stage-1 prior (`graph_scm`) only**, from the remote run, and not the variants.
- **The probe numbers are a diagnostic proxy** (§1.5). The stage-2 run used the laptop venv's scikit-learn 1.9.1. The stage-1 run requested 1.9.1, and which version it imported is not known (§1.6).
- **The development suite is small.** It has 23 classification and 25 regression tasks, up to 10,000 rows. Its seed noise between two stage-2 runs is 0.9%, three times TabArena's, and nothing in it is longer than 10,000 rows. A selection set built from TabArena's inner train splits, or from BeyondArena without TabArena's data, would resolve finer; that is unit A's area.
- **No property of TabArena's datasets was computed**, so how many board regression datasets have heavy tails is unknown here. Nothing in this document chose by a TabArena test score.
- **The 200-table prior samples have a sampling error of about 2–3 points per share.** An earlier draw of the same prior gave 18% near-deterministic classification tables, against 13% here.
- **Causilo's training is not public.** Its parameter counts are inferred from the file sizes, assuming float32, and are not verified.
