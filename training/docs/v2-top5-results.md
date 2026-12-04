# v2 top-5 plan: results

Results of the runs of [v2-top5-plan.md](v2-top5-plan.md) (PR #54), in the order of its §10. The user approved the plan on 2026-11-29 ("실행") with the compute lever in scope by path 3A, a budget cap of about 2,150 H100-h and the stop threshold at the bar (Kumo-Tabular-Medium + 25 live Elo). Every run is in the MLflow experiment `/Users/jongseob.jeon@databricks.com/pfn-cookbook/tabsil`. GPU time is counted from the job records (run time × GPUs).

## Outlook

| | |
|---|---|
| Best weights so far | **3.2's** (`runs:/f3156150…/model/final.pt`), adopted over 2.1's at R3b by the rule, with part (i) read without the development suite (accepted by the user, 2026-12-04). On the full TabArena: **1874.2** by the every-split harness, between Seldon (1908, 5th) and TabPFN-3.5 (1868, 6th) among the published values. On Lite: 1927.0 live, rank 5 (Space revision `1babafb1…`). 2.1's weights (Hub tag `v1.2`): 1826.7 on every split, 1880.7 live on Lite |
| The bar | **5th on the full TabArena (every split): Seldon at 1908** (4th Kumo-Tabular-Medium 1910; Space revision `24383f9b…`, 2026-12-01). That is +81 over 2.1's 1826.7 on the harness scale. The user's decision of 2026-12-01; before it, the plan's Lite bar (Kumo-Tabular-Medium + 25 = 1948.9 live). **Not reached: 3.2's weights are 34 below it** |
| Where the plan ends | At R3b, on 2026-12-04, 34 below the bar. Item 3.3 (stage 3) is put to the user only within 23 of the bar, so by the plan's rule nothing more runs. The next step is the user's decision |
| Spent | 2,492.1 H100-h (job records): tier 1 0.9, item 2.2 8.4, item 2.1 204.0, item 3.0 2.1, item 3.1 1,192.6 (chunks 1 to 3, the chunk on four nodes, and the intermediate reads of steps 45,000, 175,000 and 225,000), R3a 0.8, item 3.2 1,079.9 (the run on four nodes 1,070.8 and the intermediate reads of steps 10,000 to 30,000 9.1), R3b 3.4 |
| Left of the cap | The cap no longer binds (the user, 2026-12-01). Nothing is running: the plan's runs are done |
| Outside the plan | A stage-3 taste on 3.2's weights (2,000 steps), run from the supervising session at the user's word in its chat. No gain: every split 1873.2 against 3.2's 1874.2 (G 0.9995), so stage 3 stops. **334.1 H100-h** (below) |

## Recipe of the final weights

The final weights are 3.2's end: `runs:/f3156150cb9f4dc9915e294003bbb227/model/final.pt`, weights digest `b0e6ba8a…` (`tabsil_train.hub.weights_digest`, regression borders included). They are v1's 250K-step stage 1, continued for 250K more stage-1 steps, then 40K steps of stage 2. There is no stage 3: the stage-3 taste (the section "Outside the plan: a stage-3 taste on 3.2's weights") made them slightly worse. Every step below names its runs, so each can be checked against the records.

**Where it runs.**
- Databricks AI Runtime, `training/scripts/train.yaml`, GPU_8xH100 nodes, image `databricks_ai_v6` (Python 3.12, torch 2.11.0+cu130).
- The job's command sets `PYTHONHASHSEED=0`, which fixes the prior's table order.
- Every training run of tier 3 ran the training code of `3e2f61c`, submitted from frozen copies (`git archive` of `src`, `training/src`, `training/scripts`). No later commit of this branch changes the training code or the package.
- The overrides below are added to `databricks air run -f training/scripts/train.yaml -p <profile> -o json`, together with `--override mlflow_run_name=<name>` and `--override mlflow_experiment_directory=/Workspace/Users/<user>/pfn-cookbook`.

**Step 0: v1's 250K-step stage 1, converted.**
- The source is v1's stage-1 run, written by minipfn in MLflow experiment `tabpfn-v3-reproduction`. Its chunks are listed in [v2-scaling.md](v2-scaling.md); the last is `32b8195f4f794208a3425878e5c3fcf3`.
- Its `model/final.pt` was converted with `training/hub/convert_minipfn.py`, which checks every tensor bit for bit, and logged as `runs:/1c6ff838472b49cfa15263e7f84282d1/model` (run `tabsil-stage1-250k`, digest `04d8b862…`):

```
DATABRICKS_CONFIG_PROFILE=<profile> MLFLOW_TRACKING_URI=databricks \
  uv run --frozen --package tabsil-train python training/hub/convert_minipfn.py \
  --checkpoint runs:/32b8195f4f794208a3425878e5c3fcf3/model/final.pt --out-dir /tmp/convert-250k \
  --log-run-name tabsil-stage1-250k --experiment /Users/<user>/pfn-cookbook/tabsil
```

**Step 1: stage 1 continued for 250K steps (items 3.0 and 3.1).**
- Setup: the stage-1 preset (1,024 rows, train fraction 0.3 to 0.9, lr 8e-4, micro batch 4) on `graph_scm`, batch 256.
- Schedule: a new 250K-step schedule, a 1% warmup (2,500 steps) and a cosine to 0. Seed 1.
- The first chunk starts from step 0's folder:

```
--override timeout_minutes=90
--override env_variables.TABSIL_CONFIG_NAME=stage1
--override env_variables.TABSIL_STEPS=250000
--override env_variables.TABSIL_STOP_STEP=300
--override env_variables.TABSIL_SEED=1
--override env_variables.TABSIL_INIT_HUB=runs:/1c6ff838472b49cfa15263e7f84282d1/model
--override env_variables.TABSIL_NUM_WORKERS=16
--override env_variables.TABSIL_COMPILE=1
--override env_variables.TABSIL_TF32=1
--override env_variables.TABSIL_MUON_DISTRIBUTED=all
```

- Every later chunk resumes the run before it. It passes `TABSIL_RESUME_RUN_ID=<the previous MLflow run>`, `TABSIL_CONFIG_NAME=stage1`, `TABSIL_STEPS=250000` and `TABSIL_NUM_WORKERS=16`, and a new `TABSIL_STOP_STEP`.
  - `TABSIL_STEPS` must be given again on every resume, because `train.yaml` sets 300.
  - The seed, the schedule, the batch, the prior and the speed options carry over from the resumed run.
- The chunks as run:
  - Steps 0 to 300: `929cd2ca…`.
  - Steps 300 to 5,000: `2991281a…`.
  - Steps 5,000 to 45,000: `45c1c73a…`.
  - Steps 45,000 to 80,000: `d1d7a05e…`. It was cancelled at 80,800, and the next chunk resumed its step-80,000 checkpoint.
  - All of these ran on one node (8 GPUs, 8 accumulation steps).
  - Steps 80,000 to 250,000: `eff7307741f346d890fe0ca0d6c34d90`, on four nodes (`--override compute.num_accelerators=32`, 2 accumulation steps).
- The end is `checkpoints/step_0250000.pt` of the last run. It holds the same weights as its `model/final.pt` (digest `4317da5d…`).
- The GPU count decides which tables a step draws, as a seed does. One uninterrupted run on 8 or on 32 GPUs draws other tables from the same prior, so its weights differ from these by run-to-run noise. 2.1's 32-GPU replication read G 1.004 against 2.1.

**Step 2: stage 2 for 40K steps (item 3.2).**
- Setup: the stage-2 preset (400 to 10,240 rows, lr 1e-4, micro batch 1) on `graph_scm_hicard_missing`, batch 256 on 32 GPUs, so 8 accumulation steps.
- Schedule: 40K steps, a 1% warmup (400 steps) and a cosine to 0. Seed 0, the default.
- `TABSIL_INIT_RUN_ID` takes only the weights and the regression borders. It starts a new optimizer at step 0, and inherits no seed, schedule, batch, prior or table sizes.
- One chunk:

```
--override compute.num_accelerators=32
--override timeout_minutes=2700
--override env_variables.TABSIL_CONFIG_NAME=stage2
--override env_variables.TABSIL_STEPS=40000
--override env_variables.TABSIL_INIT_RUN_ID=eff7307741f346d890fe0ca0d6c34d90
--override env_variables.TABSIL_INIT_STEP=250000
--override env_variables.TABSIL_PRIOR_TYPE=graph_scm_hicard_missing
--override env_variables.TABSIL_BATCH_SIZE=256
--override env_variables.TABSIL_NUM_WORKERS=16
--override env_variables.TABSIL_COMPILE=1
--override env_variables.TABSIL_TF32=1
--override env_variables.TABSIL_MUON_DISTRIBUTED=all
--override env_variables.TABSIL_WEIGHT_AVERAGE=10
--override env_variables.TABSIL_WEIGHT_AVERAGE_EVERY=100
```

- The run is `f3156150cb9f4dc9915e294003bbb227`. Its `model/final.pt` holds the end weights, and `model/final_avg.pt` the average of the last 10 snapshots; their validation losses are equal. The final weights are `model/final.pt`, as for 2.1.
- Checkpoints are written every 1,000 steps and kept every 5,000. A resume passes `TABSIL_RESUME_RUN_ID`, `TABSIL_CONFIG_NAME=stage2`, `TABSIL_STEPS=40000` and `compute.num_accelerators=32`.

**Step 3: the reads (R3b).**
- All reads use `--member-kinds numeric-cycle --categories counts`, 8 members, uncapped training rows and `--shards 8`, on one 8xH100 node.
- Every split: `training/scripts/eval_arena.yaml` of main (`7ebb59f`) with:

```
--override env_variables.TABSIL_SUITE=tabarena
--override "env_variables.TABSIL_CHECKPOINTS=--classifier-path runs:/f3156150cb9f4dc9915e294003bbb227/model/final.pt --regressor-path runs:/f3156150cb9f4dc9915e294003bbb227/model/final.pt"
--override "env_variables.TABSIL_EXTRA_ARGS=--method-name tabsil-top5-3-2 --member-kinds numeric-cycle --categories counts"
--override env_variables.TABSIL_SHARDS=8
--override env_variables.TABSIL_OPENML_CACHE_RUN=ebbbbf8301524749b45e7c402b89b6a1
```

  The last override is only needed while OpenML's split download fails.
- 3-split and Lite: `--suite tabarena-3split` and `--suite tabarena-lite` with the same arguments, run with this branch's `eval.py`, the code of 2.1's runs. While OpenML fails, they read the TabArena cache (`runs:/97a64b202111426fa98cc29df376d037/cache/oc.zip`, extracted into `OPENML_CACHE_DIR`).
- Pairing: `training/scripts/paired_report.py --a runs:/<control eval> --b runs:/<arm eval>` (`--out-dir` writes the per-dataset ratios).
- Lite's live Elo: `training/scripts/gap_report.py --cache-dir <dir> --out-dir <dir> --run "3.2=<Lite eval run>" --no-planning` (added with the plan, PR #54).
- Expected results: every split 1874.2, 3-split 1891.7, Lite 1905.0 in repo units and 1927.0 live. Within run-to-run noise, these are what a rerun should give.

**Cost and speed** (job records):
- Step 1: 1,192.6 H100-h, with three intermediate reads. On 32 GPUs a step took 0.575 s, 5.13 H100-h per 1K steps; on one node, 1.71 s and 3.84.
- Step 2: 1,079.9 H100-h, with five intermediate reads. 3.0 s per step on 32 GPUs, 27.1 H100-h per 1K steps.
- R3b: 3.4 H100-h.
- Stage 3, for scale: 15.4 s per step on 32 GPUs, 137 H100-h per 1K steps.

**Stage 3 is left out.** Measured on 2,000 steps from these weights (the stage-3 taste's section):
- Every split: 1874.2 to 1873.2.
- Lite, repo Elo: 1905.0 to 1902.2.
- Lite, live: 1927.0 to 1924.0.
- G 0.9995 against these weights, with no dataset group better beyond noise.

## Code before the runs

- **The 250K-step stage 1 as a start for stage 2** (item 1.1; PR #55). `training/hub/convert_minipfn.py` applies the config mapping PR #3 removed and checks every tensor bit for bit. Converting the 150K run's `model/final.pt` (`064d9d34…`) gives exactly the weights of `hf://aiden-jeon/tabsil@stage1-150k` (weights digest `50105695…`), so the conversion is the one that produced the published branch. The 250K run's `model/final.pt` (`32b8195f…`, MLflow experiment `tabpfn-v3-reproduction`) is converted and logged as `tabsil-stage1-250k`, `runs:/1c6ff838472b49cfa15263e7f84282d1/model` (digest `04d8b862…`); the weights are not on the Hub. `train.py --init-hub` takes such a `runs:/` folder.

## Tier 1

### 1.1: the 250K-step stage 1, capped at 1,024 rows

The converted 250K-step stage 1 against `stage1-150k`, both read with the training rows capped at 1,024 (`--subsample-train-rows 1024`) and the inference of #14's runs (`--member-kinds numeric-cycle --categories counts`, 8 members), on TabArena 3-split (51 datasets, 3 splits each) and the development suite (48 datasets, 10 splits each). The 150K runs are phase 0.6's (`151d71dd…` and `089d674c…`), the 250K runs `581c5064…` and `35e8771d…`. Paired with `training/scripts/paired_report.py`; no split imputed.

| Suite | Datasets (splits) | G (95% CI) | Wilcoxon p | Better / worse | Repo Elo, capped |
|---|---|---|---|---|---|
| TabArena 3-split | 51 (153) | 0.987 (0.980 to 0.994) | 1.1e-05 | 41 / 10 | 1222 → 1239 |
| Development suite | 48 (480) | 0.986 (0.973 to 0.996) | 0.005 | 33 / 15 | — |
| **Pooled** | 99 (633) | **0.987 (0.980 to 0.993)** | 4.0e-07 | 74 / 25 | — |

Pooled by task: classification 0.987 (0.976 to 0.995), regression 0.986 (0.978 to 0.993); binary 0.989 (0.978 to 1.000), multiclass 0.982 (0.959 to 0.999).

**Reading.** G is 0.987 pooled with its CI below 1, so by the plan's rule item 2.1 runs. The difference is 2.6 to 13 times the noise of two stage-1 seeds (0.1 to 0.5% pooled, v2-findings §4). This reads stage 1 alone, on tables of at most 1,024 training rows: the 100K more steps of stage 1 are not flat there. How much of it carries through stage 2 to the full context is item 2.1's question; the capped Elo is not a forecast of it.

GPU time: 312 s on 8 H100 (3-split) and 764 s on one H100 (development suite), 0.90 H100-h.

### 1.2: the real-table corpus and its leakage check

`training/scripts/real_corpus.py` (at `1ee94c9`; CPU only, public downloads). OpenML only: Kaggle needs an account token, which this work does not use.

- **The benchmark side:** TabArena's 51 datasets, the development suite's 57 (AMLB, CTR23), BeyondArena's 142, ADBench's 12 and the 10 imputation tables. 232 of the 240 sources have row hashes; BeyondArena has no parquet for 27 datasets at the pinned revision (name and shape only), and 8 are over the size cap.
- **Candidates:** every active OpenML dataset with 500 to 100,000 rows, 3 to 101 features and 0 or 2 to 10 classes: 1,892 examined, 871 through the filters.
- **Exclusions** (each in `excluded.csv` with the matched benchmark dataset): drawn from a known generator 749; the filters 272 (among them 128 FOREX price series and 93 classification tables with a string target); rule 1 (OpenML id or name) 189; rule 2 (shape and feature names) 41; rule 3 (feature names) 65; rule 6 (a row count within 1% of a benchmark dataset's) 290; rule 7 (columns shared with a benchmark dataset) 87; duplicates among the candidates 119; one table failed to load.
- **Kept: 79 tables**: 15 binary, 12 multiclass, 52 regression; 309 MB as parquet. Logged with the records as `runs:/90572b03b0e341deb11f15c447343676/corpus` (MLflow run `tabsil-real-corpus`); the manifest's digest (`fb5ba33b…`) pins every table, and `real_tables` checks it on load.

**How the rules grew** (the plan's rules are 1 to 5):

- The first build kept 104 tables of the first 365 candidates. 46 of them came from known generators: 40 of Friedman's `fri_c*` tables, `fried`, `2dplanes`, `mv`, and Delve's simulators. An item that screens real tables cannot use them, so a step for generated tables was added (name families, and OpenML descriptions that call the data synthetic, artificial, simulated or generated).
- The second build kept 340 of the 1,892. Among them were copies of benchmark datasets that rules 1 to 5 cannot match:
  - `German-Credit-Risk-with-Target`: credit-g's 1,000 rows, 9 of its columns.
  - `Bank-Churn` and `shrutime`: the rows of Bank_Customer_Churn.
  - `california`: the districts of houses, with a binary target.
  - `TabClustPFN-pima-maxscaled`: diabetes, max-scaled.
  - `COIL2000-train`: coil2000's training rows.

  Rule 4's row hashes cannot match these. TabArena's curated copies label the categories and name the columns their own way: coil2000 has "Low income catholics" where the original has the code 33. Rules 6 and 7 were added, and they exclude all of the copies above.
- Rule 7 also excludes unrelated tables, mostly against the large BeyondArena tables whose value columns cover many values (`lending_club_1m`, `home_credit_default_risk`). That is accepted: only over-exclusion has this cost.

**Reading.** 79 tables with no overlap these rules find: by the plan's rule, item 2.2 runs. The rules are a best effort, not a proof. A copy that changes every column can still pass, for example a subsample with rescaled values and relabelled categories.

The prior that draws the corpus, `real_tables` (`3e2f61c`), gives each table to the model as inference gives it one:
- the predictors are encoded on the train rows and go through one ensemble member's preprocessing (a random member kind, category counts, the sample identifier, the column shuffle);
- the target is the table's own, with the classes in a random order.

On a CPU every one of the 79 tables gives a dataset at 400 and at 2,048 rows, in 18 ms per table.

### 1.3: the board

Read on 2026-11-29: the Space `TabArena/leaderboard` is at revision `a525fe89…` (last modified 2026-11-27 23:36 UTC), the revision the plan's numbers come from. The plan's §1 stands: #14's weights at 1816.9 live, rank 11; Kumo-Tabular-Medium at 1924.3 in the same fit; the bar at 1949.3.

## Tier 2

### 2.1: stage 2 from the 250K-step stage 1

Job `770158738861775`, MLflow run `tabsil-top5-2-1-s2-from-250k`, started 2026-11-28 15:51 UTC: stage 2 on `graph_scm_hicard_missing`, 10K steps, seed 0, from `runs:/1c6ff838…/model`, on one 8xH100 node with batch 256 at micro batch 1 (32 accumulation steps; #14's run had 8 on 32 GPUs) and #14's weight average (10 snapshots, every 100 steps). Everything else is the stage-2 preset, as in #14's run and N10. It runs in two chunks of 5,000 steps (`TABSIL_STOP_STEP`), each with a timeout of 18 hours; the second resumes the first's run.

- A step takes 9.3 s after the compile (steps 100 to 200; the first 100 steps 13.9 s with the compile), as the cost basis's 9.1 s (`bf797ac1…`, its steps 30 to 110). At that rate the 10K steps are about 26 hours on the node, 207 H100-h before the start, the checkpoints and the second chunk's start; the plan has 223.
- **Chunk 1** (steps 0 to 5,000, MLflow `1802820ca03f44de9dd7682d9c2762ae`) ended on 2026-11-29 at 04:25 UTC after 45,228 s on the node (100.5 H100-h), at 8.5 to 9.2 s per step. At step 5,000 the loss is 0.179 and the validation loss 0.1757 (classification 0.2845, regression 0.0669).
- **Chunk 2** (steps 5,000 to 10,000): job `395909186256345`, MLflow run name `tabsil-top5-2-1-s2-from-250k-c2`, started 04:29 UTC. It resumes chunk 1's step-5,000 checkpoint with the run's own seed, schedule, batch, prior and speed options; air gives it an MLflow run of its own, which holds the final weights. At step 5,100 the loss (0.179) and the learning rate (4.92e-5) go on from chunk 1's.
- A first submission of chunk 2 (job `819616103822661`) stopped at once: `train.yaml` sets `TABSIL_STEPS=300`, which a resume then takes for the run's step count ("nothing to train ... stop step 300"). The second passes `TABSIL_STEPS=10000`.
- Chunk 2 ended on 2026-11-29 at 16:59 UTC after 44,995 s on the node (100.0 H100-h). At step 10,000 the loss is 0.181 and the validation loss 0.1753 (classification 0.2841, regression 0.0666). The final weights are `runs:/c58eaed229cc46c3a8f1e20aae75b0b8/model/final.pt`.

**Result.** The final weights on TabArena-Lite, 3-split and the development suite with #14's inference (`--member-kinds numeric-cycle --categories counts`, 8 members); no split was imputed. Evaluation runs: Lite `1772c7aa…`, 3-split `23492c9e…`, development suite `da9665b3…`. The live Elo is each run inserted alone into the board (`gap_report.py`, revision `a525fe89…`):

| Weights | Live Elo (rank) | Repo Elo, Lite |
|---|---|---|
| #14's run (`stage1-150k` + 10K steps of stage 2, seed 0) | 1817.4 (11) | 1807.6 |
| N10 (the same, seed 1) | 1800.3 (14) | 1788.3 |
| **2.1** (the 250K-step stage 1 + 10K steps of stage 2, seed 0) | **1880.7 (6)** | **1861.3** |

Paired on 3-split and the development suite, pooled (99 datasets, 633 splits; the control's error on each split is the mean of #14's run and N10, `paired_report.py` with `runs:/a+runs:/b`):

| Comparison | G (95% CI) | Better / worse | Classification | Regression |
|---|---|---|---|---|
| 2.1 against the mean of #14's run and N10 | **0.978 (0.966 to 0.989)** | 73 / 26 | 0.974 (0.956 to 0.991) | 0.985 (0.973 to 0.995) |
| 2.1 against #14's run | 0.977 (0.964 to 0.988) | 73 / 26 | 0.972 (0.951 to 0.990) | 0.984 (0.971 to 0.995) |

On TabArena-Lite's split 0, 2.1 against #14's run: G 0.979, 38 of 51 datasets better.

**Reading.** 2.1 meets all three parts of the adoption rule:

- (i) pooled G 0.978, with the CI below 1;
- (ii) both tasks better;
- (iii) +63.4 live Elo over #14's run, the better of the two control seeds.

The difference is 3.7 times the resolution of one pair (0.6% pooled), and the live gain 3 times its noise (about 20). So TabSil's stage-1 slope is not flat: 100K more stage-1 steps carry through stage 2. The gain is above the plan's scenario for this step (+31 to +43, by Kumo's slopes). By the plan, 2.1's weights are the candidate, and their adoption is put to the user.

GPU time: 204.0 H100-h by the job records (the two chunks 100.5 and 100.0, the stopped submission 0.2, the three evaluations 3.3); the plan has 225.

### 2.2: a short continuation of #14's weights on real tables

Running since 2026-11-28 21:11 UTC, two jobs on one H100 each, from the code at `3e2f61c`. Both start from #14's weights (its run's last checkpoint, the weights its evaluation read) and run 2,000 steps at batch 32 (micro batch 1) with rows drawn from 400 to 2,048, stage 3's learning rate (2e-5, 1% warmup, a cosine to 0) and seed 21; everything else is the stage-2 preset. They differ only in the tables:

| Run | Tables | Job | MLflow run name |
|---|---|---|---|
| Arm | `real_tables` (the corpus of 1.2) | `398414074037114` | `tabsil-top5-2-2-real` |
| Control | `graph_scm_hicard_missing`, #14's prior | `529083906523625` | `tabsil-top5-2-2-control` |

- A step takes 3.4 s (arm) and 3.7 s (control) after the compile, as the pilot's 3.8 s; neither waits for tables.

**Result.** Both runs finished: the arm in 7,190 s and the control in 7,931 s, on one H100 each. On the real tables the arm's loss fell from 0.370 over the first 50 steps to about 0.354; the control's loss stayed near 0.17. Their final weights (`model/final.pt`, as #14's run was read) were evaluated on TabArena-Lite, 3-split and the development suite with #14's inference, and no split was imputed. The live Elo is each run inserted alone into the board (`gap_report.py`, revision `a525fe89…`):

| Weights | Live Elo (rank) | Repo Elo, Lite |
|---|---|---|
| #14's run, the start of both | 1817.4 (11) | 1807.6 |
| Control: 2,000 steps on `graph_scm_hicard_missing` | 1790.5 (14) | 1776.5 |
| Arm: 2,000 steps on `real_tables` | **1712.2 (17)** | 1703.5 |

Paired on 3-split and the development suite, pooled (99 datasets, 633 splits):

| Comparison | G (95% CI) | Better / worse | Classification | Regression |
|---|---|---|---|---|
| Arm against control | **1.014 (1.002 to 1.026)** | 29 / 70 | 1.022 (1.005 to 1.039) | 1.001 (0.988 to 1.009) |
| Control against #14's run | 1.002 (0.999 to 1.004) | 36 / 63 | 1.001 (0.998 to 1.004) | 1.002 (1.000 to 1.005) |

**Reading.** The arm is 1.4% worse than its control, with the CI above 1, and 78 live Elo below it. By the rule it is not adopted, and the real-table branch (B) ends. The arm learned the corpus, and it is worse on the benchmarks: 2.2% on classification, level on regression. The control is itself 27 live Elo below #14's weights. Its 2,000 steps on tables of at most 2,048 rows at stage 3's learning rate moved the weights a little away from #14's: G 1.002, with 63 of the 99 datasets worse. Neither run's weights go into the candidate.

GPU time: 4.2 H100-h for the two runs and 4.2 for the six evaluations, 8.4 in all; the plan has about 10.

## R2

- **The gate:** tier 3 runs if 2.1 measures +49 live Elo or more over #14's run (the user's decision, the plan's §15). 2.1 measures **+63.4**, so tier 3 (path 3A) runs.
- **Tier 3's forecast** (scenarios by analogy, not expected values; `r2_forecast` in the way of the plan's §8): a Kumo step's shape is scaled until 2.1's share of it (compute ×1.49) gives the measured +63.4, and then taken at tier 3's compute (×3.23).
  - With the shape of Kumo's S → M step (scale 2.55): +128.8 over #14, 1946.2, rank 4. That is 2.7 below the bar (Kumo-Tabular-Medium + 25 = 1948.9 in #14's fit).
  - With the shape of its M → L step (scale 1.62): +165.3, 1982.6, rank 4, above the bar.
  - Not part of the rule: 2.1's own change on each dataset, extended by the same power law (2.94 times its log ratios), gives +90.6, 1907.9, rank 6.
- **Where 2.1 stands:** 1880.7 at rank 6. Kumo-Tabular-Medium, the 5th, is 1924.7 in the same fit, 44 above.
- **2.2** adds nothing: not adopted.

## Tier 3 (path 3A)

### 3.0: smoke and timing of the continued stage 1

Job `62453398810629`, MLflow run `tabsil-top5-3-1-s1-500k` (`929cd2ca2b29498496de6d38eb39f887`), code at `3e2f61c`, stopped at step 300.

- **Setup:** stage 1 on `graph_scm`, from the 250K-step stage 1 (`runs:/1c6ff838…/model`).
- **Schedule:** a new schedule of 250K steps: a 1% warmup (2,500 steps) to the stage's lr of 8e-4, then a cosine to 0.
- **Rows, batch and seed:** rows of 1,024, batch 256 at micro batch 4, seed 1, so that the tables are not those of a seed-0 stream.
- **Speed options:** those of the cost basis (`7266d800…`): 16 workers, compile, TF32, distributed Muon.
- **Time:** 964 s on the node, 2.1 H100-h.

Results:

- **Cost.** A step takes 1.70 s after the compile (steps 200 to 300): 3.78 H100-h per 1K steps against the plan's 3.74. The projection for 3.1 stays within the plan's 975 to 1,025, so there is no return to the user on cost (rule 9).
- **Validation loss at step 300:** 0.3003 (classification) and 0.0405 (regression).
- **The validation check, applied on this run's own tables.** The plan compares the validation loss after the new warmup with the 250K run's own at its step 25K (0.2135 and 0.0546). Those numbers come from minipfn's fixed validation tables. This run validates on `train.py`'s tables, 64 per task drawn from its seed.
  - At step 300 the weights are still nearly those of the 250K end (the learning rate is 9.6e-5 of 8e-4), and the classification loss is already 0.3003. On these tables the plan's numbers would stop the run whatever the restart does.
  - The check is therefore taken on this run's own tables. The 250K run's loss at step 25K was 7.6% (classification) and 12.0% (regression) above its loss at the end. The restart passes if its loss after the warmup is at most that much above its own at step 300: **0.323 and 0.0454**.
  - It is read at step 5,000, the first validation after the warmup, where 3.1's first chunk stops.

### 3.1: stage 1 to 500K steps

- Chunk 1 (steps 300 to 5,000): job `1120879951032119`, MLflow run `2991281aed584aa38ced10705cca067e`, resuming 3.0's run; 8,432 s on the node (18.7 H100-h), 1.68 s per step.
- **The warmup check passes.** At step 5,000, after the warmup to 8e-4, the validation loss is 0.3091 (classification) and 0.0434 (regression): 2.9% and 7.2% above the start's at step 300, within 7.6% and 12.0% (thresholds 0.323 and 0.0454).
- Chunk 2 (steps 5,000 to 45,000): job `443560563120983`, MLflow run `45c1c73a2d03439895f5b9f08a01dda2`, ended 2026-11-30 15:30 UTC after 69,039 s on the node (153.4 H100-h; 1.71 s per logged step, 3.84 H100-h per 1K steps with the start). At step 45,000 the learning rate is 7.43e-4, the loss 0.181 and the validation loss 0.3078 (classification) and 0.0435 (regression).
- **An intermediate read of step 45,000** (it decides nothing by the plan's rule: a checkpoint in the middle of a cosine is not an end point).
  - Run from the supervising session: job `386983182894455`, MLflow `389871a03e9f4851b38b40c567b94632`, started 2026-11-30 22:25 UTC.
  - Weights: `runs:/45c1c73a…/checkpoints/latest.pt`, at 93% of the peak learning rate.
  - Protocol: 1.1's, TabArena 3-split only, 153 splits, none imputed. OpenML's split download was failing at the time, so the job read the splits from the TabArena maintainers' cache backup (`runs:/97a64b202111426fa98cc29df376d037/cache/oc.zip`). That backup holds no development-suite tasks, so the development suite was not read.
  - Paired against the 250K end (`581c5064…`): **G 1.019 (1.012 to 1.027)**, 5 / 46 datasets better; classification 1.021, regression 1.015.
  - Paired against the 150K end (`151d71dd…`): **G 1.006 (1.001 to 1.012)**, 18 / 33; classification 1.008, regression 1.001 (0.995 to 1.008).
  - Capped repo Elo 1203, against 1239 for the 250K end and 1222 for the 150K end.
  - Reading: mid-schedule, the weights are behind the end of the 250K schedule (whose learning rate had reached 0) and a little behind the 150K end. That is the expected direction for a checkpoint at a high learning rate and says nothing about the 500K end. R3a remains the read that decides.
  - GPU time: 332 s on 8 H100, 0.7 H100-h, counted with 3.1. The supervising session reports two failed attempts before it, about 0.5 H100-h, which are not in these job records.
- Chunk 3 (steps 45,000 to 80,000 kept): job `482153863211075`, MLflow run `d1d7a05e14ea494ba6b2510046535d4e`, started 2026-11-30 15:31 UTC. It was cancelled at step 80,800 on 2026-12-01 at 08:38 UTC for the move to four nodes: 61,528 s on the node, 136.7 H100-h. The 800 steps after its step-80,000 checkpoint are run again.
- **On four nodes from step 80,000, by the user's decision of 2026-12-01** ("4개로 빨리 바꿔"; the cap no longer binds: "캡 상관없지 ... 유일하게 1900을 넘을 수 있는 방법"). Job `753308761738554`, MLflow run name `tabsil-top5-3-1-s1-500k-c4-32gpu`, started 08:38 UTC.
  - Setup: 32 GPUs with the run's batch of 256 at micro batch 4, so 2 accumulation steps instead of 8; one chunk to step 250,000 with a timeout of 45 hours.
  - Cost, estimated at the start: stage 1 on several nodes had not been measured with today's code. v1's 32-GPU record (6.31 H100-h per 1K steps, older code) put it at about 0.71 s per step and 34 hours, ending about 2026-12-02 19:00 UTC.
  - Cost, measured on 2026-12-01 at 13:41 UTC (step 110,100): 0.577 s per step (87,400 to 110,100 in 13,107 s; 0.575 logged), so 5.13 H100-h per 1K steps, 5.38 with the start (162.0 H100-h for 30,100 steps). One node gave 1.71 s per step and 3.84 per 1K. The end is expected about 2026-12-02 12:10 UTC.
  - The GPU count changes which tables a step draws, as a seed does.
- **An intermediate read of step 175,000.** Like the read of step 45,000, it decides nothing.
  - Run from the supervising session, at the user's word in its chat ("중간 체크포인트로 평가 돌려서 확인해볼까?"): job `781629996210087`, MLflow `3d3ce7f8a01546cbadde4aa2a264c86e`.
  - Code: `eval_arena.yaml` on main (`7ebb59f`) with its OpenML cache option.
  - GPU time: 362 s on one 8xH100 node, 0.8 H100-h, counted with 3.1.
  - Weights: `runs:/eff73077…/checkpoints/step_0175000.pt`, at a learning rate of 1.68e-4 (21% of the peak), with 30% of the schedule left.
  - Protocol: 1.1's, TabArena 3-split only, 153 splits, none imputed.
  - Paired against the 250K end (`581c5064…`): **G 0.996 (0.989 to 1.002)**, 24 / 27 datasets better; classification 0.995 (0.985 to 1.002), regression 1.001 (0.997 to 1.004).
  - Paired against the 150K end (`151d71dd…`): G 0.984 (0.975 to 0.991), 41 / 10.
  - Paired against the read of step 45,000 (`389871a0…`): G 0.978 (0.968 to 0.986), 44 / 7.
  - The three paired reports were recomputed from MLflow in this plan's session; they match the supervising session's.
  - Capped repo Elo 1235, against 1239 for the 250K end, 1222 for the 150K end and 1203 at step 45,000.
  - Validation loss at step 175,000: 0.1708 (classification 0.3010, regression 0.0406). That is level with step 300's 0.1704, when the weights were still nearly those of the 250K end.
  - Reading: with 30% of the schedule left, the weights are level with the 250K end.
    - R3a passes at G at most 0.995 with its CI below 1.
    - At this read's CI width, that needs about 0.3% more from the last 75K steps, over which the learning rate goes from 1.7e-4 to 0.
- **An intermediate read of step 225,000.** Like the two before it, it decides nothing.
  - Run from the supervising session, after the user asked in its chat whether the plan now looks feasible ("어때 지금은 가능성 있어 보여 ?"): job `1004950138455882`, MLflow `5b252a01765a4b1498674393946f8c0b`.
  - Code: `eval_arena.yaml` on main with its OpenML cache option, as at step 175,000.
  - GPU time: 322 s on one 8xH100 node, 0.7 H100-h, counted with 3.1.
  - Weights: `runs:/eff73077…/checkpoints/step_0225000.pt`, at a learning rate of 2.0e-5 (2.5% of the peak), with 10% of the schedule left.
  - Protocol: 1.1's, TabArena 3-split only, 153 splits, none imputed.
  - Paired against the 250K end (`581c5064…`): **G 0.987 (0.977 to 0.996)**, Wilcoxon p 0.007, 32 / 19 datasets better; classification 0.984 (0.971 to 0.995), regression 0.996 (0.990 to 1.001).
  - Paired against the read of step 175,000 (`3d3ce7f8…`): G 0.991 (0.985 to 0.995), 40 / 11.
  - Paired against the 150K end (`151d71dd…`): G 0.975 (0.961 to 0.986), 43 / 8.
  - The three paired reports were recomputed from MLflow in this plan's session; they match the supervising session's.
  - Capped repo Elo 1244, against 1239 for the 250K end.
  - Validation loss at step 220,000: 0.1694 (classification 0.2990, regression 0.0398), against 0.1704 at step 300.
  - Reading: the weights already meet R3a's threshold on the capped 3-split. The margin is the size of 1.1's step from the 150K end to the 250K end (0.987). The read of the 500K end decides.
- **The end.** The chunk on four nodes ended on 2026-12-02 at about 12:08 UTC, after 99,180 s on 32 GPUs (881.6 H100-h).
  - 3.1 in all: 1,192.6 H100-h with the three intermediate reads. The plan had 975 to 1,025, so this is 116 to 122%, under rule 9's 130%.
  - Final validation loss: 0.1693 (classification 0.2988, regression 0.0398), against 0.1704 at step 300.
  - The final weights are `runs:/eff7307741f346d890fe0ca0d6c34d90/checkpoints/step_0250000.pt`. `model/final.pt` holds the same weights: weights digest `4317da5d…` for both.

### R3a: the 500K end against the 250K end

Read on 2026-12-02 as the user decided on 2026-12-01 (last section): TabArena 3-split alone, from the TabArena OpenML cache. OpenML's split file was still an HTML page at 12:12 UTC.

- Job `185876681096902`, MLflow `2a91c603d2e54541a0eb5df3f49a3fda`, submitted at 12:12 UTC from a frozen copy of `bbd20ab`. GPU time: 342 s on one 8xH100 node, 0.8 H100-h.
- Protocol: that of the intermediate reads, with the cache step of the read of step 45,000. That is 1.1's: training rows capped at 1,024, `--member-kinds numeric-cycle --categories counts`, 8 members.
- Weights: `runs:/eff73077…/checkpoints/step_0250000.pt`, the file 3.2 starts from.
- 153 splits, none imputed. Capped repo Elo 1245, against 1239 for the 250K end.

| Against | G (95% CI) | Wilcoxon p | Better / worse | Classification | Regression |
|---|---|---|---|---|---|
| **The 250K end** (`581c5064…`) | **0.986 (0.975 to 0.994)** | 0.0007 | 37 / 14 | 0.983 (0.969 to 0.994) | 0.996 (0.990 to 1.001) |
| The read of step 225,000 (`5b252a01…`) | 0.999 (0.997 to 1.000) | 0.17 | 27 / 24 | 0.998 | 1.000 |
| The 150K end (`151d71dd…`) | 0.974 (0.959 to 0.985) | 1.1e-07 | 44 / 7 | 0.971 | 0.983 |

**Reading.**
- G is 0.986 with its CI below 1, so R3a passes and stage 2 runs. By the user's decision, 3.2 runs on four nodes.
- The 250K more steps of stage 1 improve the capped readout about as much as the 100K steps from 150K to 250K did (1.1: 0.987).
- Regression moves less (0.996, with the CI reaching 1.001) than classification (0.983).
- The development-suite half is read later, as information, once OpenML is back.
- The supervising session reviewed the numbers and the three checks of the launch, and had no objection to 3.2: one model for the gate and the start, a fresh stage 2, and the protection against a failure (below).

### 3.2: stage 2, 40K steps from the 500K end

Job `912034254638656`, MLflow run `tabsil-top5-3-2-s2-40k-from-500k-32gpu` (`f3156150cb9f4dc9915e294003bbb227`), started on 2026-12-02 at 12:24 UTC from a frozen copy of `bbd20ab`.

- **Setup:** stage 2 on `graph_scm_hicard_missing`, 40,000 steps.
  - The start is the weights and regression borders of `runs:/eff73077…/checkpoints/step_0250000.pt` (`TABSIL_INIT_RUN_ID`, `TABSIL_INIT_STEP=250000`).
  - The run begins at step 0 with a new optimizer and schedule: a 1% warmup (400 steps) to the stage's lr of 1e-4, then a cosine to 0. Seed 0.
  - 32 GPUs (four nodes), batch 256 at micro batch 1, so 8 accumulation steps as in #14's run.
  - Otherwise 2.1's options: weight average 10 × 100, compile, TF32, distributed Muon, 16 workers.
- **Against a failure:**
  - One chunk, with a timeout of 45 hours.
  - `checkpoints/latest.pt` is written every 1,000 steps, and a step file is kept every 5,000.
  - A resume passes `TABSIL_RESUME_RUN_ID`, `TABSIL_CONFIG_NAME=stage2` and `TABSIL_STEPS=40000`. It redoes at most 1,000 steps.
  - The averaging window refills 1,000 steps after a resume, so a resume at or before step 39,000 still ends with a full average.
- **Cost, estimated:** about 1,050 to 1,170 H100-h and about 33 hours.
  - The range comes from the 32-GPU replication of 2.1 (2.9 to 3.0 s per step) and #14's rate.
  - The plan had 648 on one node at micro batch 2. The user chose four nodes with this cost shown.
- **Cost, measured** on 2026-12-02 at 13:59 UTC (step 1,500):
  - 13.5 s per step over the first 100 steps, with the compile.
  - Then 2.74 to 3.42 s per step in 100-step windows, 3.05 on average.
  - Data wait 0%, and 3% in one window.
  - That is 27.1 H100-h per 1K steps. The run projects to about 34 hours and 1,090 to 1,100 H100-h, ending about 2026-12-03 22:40 UTC.
- **An intermediate read of step 10,000 on the full TabArena.** It decides nothing: the run is a quarter into its schedule, at 86% of the peak learning rate.
  - Run from the supervising session, at the user's word in its chat ("성능 중간 점검"): job `713271019504460`, MLflow `347bfd9da2584222a134298d66961054`.
  - Code: `eval_arena.yaml` on main (`7ebb59f`) with its OpenML cache option, `--suite tabarena` (every split), `--member-kinds numeric-cycle --categories counts`.
  - GPU time: 834 s on one 8xH100 node, 1.9 H100-h, counted with 3.2.
  - Weights: `runs:/f3156150…/checkpoints/step_0010000.pt`. 816 splits, none imputed.
  - Every-split harness Elo **1856** (classification 1838, regression 2152), against 1827 for 2.1's weights (`v1.2`, `fd8a85ff…`).
  - Paired against 2.1's weights on the 816 splits: **G 0.989 (0.981 to 0.996)**, Wilcoxon p 0.0003, 38 / 13 datasets better; classification 0.987 (0.976 to 0.996), regression 0.995 (0.991 to 0.999).
  - The paired report was recomputed from MLflow in this plan's session; it matches the supervising session's.
  - Validation loss: 0.1742 at step 5,000 and 0.1743 at step 10,000, against 0.1753 at 2.1's end. These are the same validation tables: `_make_val_batches` draws them from the seed alone, and both runs have seed 0.
  - Reading: the weights are 1.1% ahead of 2.1's end on the every-split board, +29 on the harness scale. The bar (Seldon 1908) is 52 above this read.
- **An intermediate read of step 15,000 on the full TabArena**, at the user's word in this plan's chat ("15k 로도 평가 한번 더"). It decides nothing.
  - Job `325466619766656`, MLflow `be514559826c4157ba38553cc31f91d2`. The spec is the read of step 10,000 with the checkpoint, the run name and the method name changed, submitted from a frozen copy of main (`7ebb59f`).
  - GPU time: 824 s on one 8xH100 node, 1.8 H100-h, counted with 3.2.
  - Weights: `runs:/f3156150…/checkpoints/step_0015000.pt`, at a learning rate of 7.0e-5 (70% of the peak). 816 splits, none imputed.
  - Every-split harness Elo **1856** (classification 1837, regression 2165), the same as at step 10,000.
  - Paired against 2.1's weights on the 816 splits: **G 0.986 (0.973 to 0.995)**, Wilcoxon p 8e-06, 42 / 9 datasets better; classification 0.983 (0.967 to 0.995), regression 0.994 (0.990 to 0.998).
  - Paired against the read of step 10,000 (`347bfd9d…`): G 0.997 (0.991 to 1.000), p 0.37, 25 / 26.
  - Validation loss at step 15,000: 0.1743 (classification 0.2823, regression 0.0662), level since step 5,000.
  - Reading: between steps 10,000 and 15,000, at a high learning rate, the weights moved within the noise of one pair. The harness Elo stayed at 1856, 52 below the bar.
- **An intermediate read of step 20,000 on the full TabArena**, at the user's word in this plan's chat ("20k 에 평가 한번더 돌려"). It decides nothing.
  - Job `717909559131832`, MLflow `ec332e41143c4101beacafd66615560e`. The spec is that of the read of step 15,000, submitted from a frozen copy of main (`7ebb59f`).
  - GPU time: 814 s on one 8xH100 node, 1.8 H100-h, counted with 3.2.
  - Weights: `runs:/f3156150…/checkpoints/step_0020000.pt`, at a learning rate of 5.1e-5 (51% of the peak). 816 splits, none imputed.
  - Every-split harness Elo **1865** (classification 1843, regression 2190), 9 above the reads of steps 10,000 and 15,000.
  - Paired against 2.1's weights on the 816 splits: **G 0.983 (0.967 to 0.993)**, Wilcoxon p 5e-06, 42 / 9 datasets better; classification 0.979 (0.961 to 0.993), regression 0.993 (0.989 to 0.996).
  - Paired against the read of step 15,000 (`be514559…`): G 0.997 (0.994 to 1.000), p 0.10, 30 / 21.
  - Validation loss at step 20,000: 0.1743 (classification 0.2825, regression 0.0661), level since step 5,000.
  - Reading: halfway through the schedule, G against 2.1's weights went 0.989, 0.986 and 0.983 at steps 10,000, 15,000 and 20,000. The harness Elo is 1865, 43 below the bar.
- **An intermediate read of step 25,000 on the full TabArena**, at the user's word in this plan's chat ("25k 평가해봐"). It decides nothing.
  - Job `205820961888438`, MLflow `193a2407236f45ee8cf4bf11e59d8fc0`. The spec is that of the read of step 20,000, submitted from a frozen copy of main (`7ebb59f`).
  - GPU time: 824 s on one 8xH100 node, 1.8 H100-h, counted with 3.2.
  - Weights: `runs:/f3156150…/checkpoints/step_0025000.pt`, at a learning rate of 3.1e-5 (31% of the peak). 816 splits, none imputed.
  - Every-split harness Elo **1861** (classification 1840, regression 2181).
  - Paired against 2.1's weights on the 816 splits: **G 0.985 (0.973 to 0.994)**, Wilcoxon p 5e-06, 42 / 9 datasets better; classification 0.982 (0.967 to 0.994), regression 0.993 (0.989 to 0.997).
  - Paired against the read of step 20,000 (`ec332e41…`): G 1.002 (1.000 to 1.006), p 0.12, 20 / 31.
  - Validation loss at step 25,000: 0.1739 (classification 0.2820, regression 0.0659), the first fall since step 5,000.
  - Reading: the reads of steps 10,000 to 25,000 lie within 9 Elo of each other (1856, 1856, 1865, 1861). The weights are level with those of step 20,000, and the bar is 47 above.
    - In 3.1, the capped readout gained 0.9% while the learning rate fell from 21% of the peak (step 175,000) to 2.5% (step 225,000).
    - 3.2 is at 31% of the peak, so that part of its schedule is still ahead. How much it gives on this board is not known.
- **An intermediate read of step 30,000 on the full TabArena**, at the user's word in this plan's chat ("30k 되면 또 돌려봐"). It decides nothing.
  - Job `602034702455618`, MLflow `78b8707bfd224f24bb3a3f325c238241`. The spec is that of the read of step 25,000, submitted from a frozen copy of main (`7ebb59f`).
  - GPU time: 824 s on one 8xH100 node, 1.8 H100-h, counted with 3.2.
  - Weights: `runs:/f3156150…/checkpoints/step_0030000.pt`, at a learning rate of 1.5e-5 (15% of the peak). 816 splits, none imputed.
  - Every-split harness Elo **1872** (classification 1851, regression 2191), the highest of the reads. Among the published values it sits between Seldon (1908, 5th) and TabPFN-3.5 (1868, 6th).
  - Paired against 2.1's weights on the 816 splits: **G 0.983 (0.968 to 0.993)**, Wilcoxon p 1e-06, 42 / 9 datasets better; classification 0.979 (0.961 to 0.992), regression 0.993 (0.988 to 0.997).
  - Paired against the read of step 25,000 (`193a2407…`): G 0.998 (0.995 to 1.000), p 0.01, 35 / 16. Against the read of step 20,000 (`ec332e41…`): G 1.000 (0.998 to 1.002), 30 / 21.
  - Validation loss at step 30,000: 0.1742 (classification 0.2824, regression 0.0659).
  - Reading: the reads of steps 10,000 to 30,000 are 1856, 1856, 1865, 1861 and 1872. The bar is 36 above.
- **R3b** reads `model/final.pt`, as 2.1's evaluation did.
- **The end.** The run ended on 2026-12-03 at about 21:52 UTC, after 120,468 s on 32 GPUs (1,070.8 H100-h).
  - 3.2 in all: 1,079.9 H100-h with the five intermediate reads. The plan had 648 on one node; the user chose four nodes with about 1,170 shown.
  - Final validation loss: 0.1741 (classification 0.2822, regression 0.0659). The weight average's is the same.
  - The final weights are `runs:/f3156150cb9f4dc9915e294003bbb227/model/final.pt`. `model/final_avg.pt` holds the average.

### R3b: 3.2's end against 2.1's weights

Read from 2026-12-03 21:53 UTC, at the end of 3.2, on `runs:/f3156150…/model/final.pt`.
- OpenML's split file was still an HTML page at 21:43 UTC. So the three reads use the TabArena cache, and the development suite is not read.
- The jobs:
  - Every split: job `444800009295651`, MLflow `0ec92b41e7a047d2a1ee78ad08137b56`, from a frozen copy of main (`7ebb59f`), the code of v1.2's run.
  - 3-split: job `155834083510700`, MLflow `f1a69f1a3442474498b479171bd84454`.
  - Lite: job `75644269318701`, MLflow `21d7dde7ee4344fba30d1dabce3001f6`.
  - The 3-split and Lite jobs ran from a frozen copy of this branch's head, the code of 2.1's runs.
- Protocol: `--member-kinds numeric-cycle --categories counts`, 8 members, training rows uncapped. 0 splits imputed.
- GPU time: 845, 423 and 282 s on one 8xH100 node each, 3.4 H100-h.

| Suite | 3.2's end | 2.1's weights | G (95% CI) against 2.1 | Wilcoxon p | Better / worse | Classification | Regression |
|---|---|---|---|---|---|---|---|
| **Full TabArena, every split** (816 splits) | **1874.2** | 1826.7 (`fd8a85ff…`) | **0.983 (0.968 to 0.993)** | 4e-07 | 45 / 6 | 0.980 (0.962 to 0.993) | 0.992 (0.988 to 0.996) |
| TabArena 3-split (153) | 1891.7 | 1831.7 (`23492c9e…`) | 0.979 (0.962 to 0.991) | 5e-06 | 40 / 11 | 0.975 (0.954 to 0.990) | 0.993 (0.987 to 0.998) |
| TabArena-Lite (51), repo Elo | 1905.0 | 1861.3 (`1772c7aa…`) | 0.986 (0.965 to 0.999) | 0.06 | 33 / 18 | 0.982 (0.955 to 0.998) | 0.998 (0.989 to 1.008) |
| TabArena-Lite, live (each run inserted alone) | **1927.0, rank 5** | 1880.7, rank 6 | | | | | |

- The live Elo is from `gap_report.py` on Space revision `1babafb164afb7fb208124ba313a63a4e189ccb2` (2026-12-04). It reproduces the published Lite Elo of 114 entrants within 1.1.
  - In 3.2's fit: Seldon 1949.8 (4th), 3.2 1927.0 (5th), Kumo-Tabular-Medium 1921.9 (6th), TabPFN-3.5 1873.3.
  - Against Kumo-Tabular-Medium on split 0: G 1.001 (0.990 to 1.012), 25 / 26.
- Every split, against the read of step 30,000 (`78b8707b…`): G 1.000 (0.999 to 1.001), 32 / 19. The last 10,000 steps changed nothing measurable.
- The paired reports were computed with `paired_report.py` from MLflow in this plan's session.

**The adoption rule against 2.1's weights:**
- (i) The pooled G on 3-split and the development suite cannot be taken, because the development suite needs OpenML. On 3-split alone, G is 0.979 with the CI's upper end at 0.991. On every split it is 0.983, with the upper end at 0.993. Both are below 0.9944 with the CI below 1. The user accepted this reading of (i) on 2026-12-04 in this plan's chat ("업는거 해"): the development suite is read later, as information, as at R3a.
- (ii) Neither task is worse on any of the three suites.
- (iii) The every-split Elo is 47.5 above 2.1's 1826.7, where the rule asks for 20. The 816-split G is below 1.
- So 3.2's weights are adopted over 2.1's by the rule, with part (i) read without the development suite, as the user accepted.

**The bar.**
- Seldon, at 1908, is 34 above 3.2's 1874.2 on the full TabArena.
- Among the published every-split values, 1874 sits between Seldon (1908, 5th) and TabPFN-3.5 (1868, 6th). The exact rank needs a submission.
- On Lite, 3.2's weights are 5th live, 5.1 above Kumo-Tabular-Medium. That is within a pair's noise (about 20) and short of the plan's former Lite bar (Kumo-Tabular-Medium + 25).
- Stage 3 (item 3.3) is put to the user only when R3b is within 23 of the bar, the most Kumo reports for its stage 3. 34 is outside that, so by the plan's rule the plan ends here.
- Whether to submit, to release, or to go on is the user's decision.

## Outside the plan: a stage-3 taste on 3.2's weights

The plan ended at R3b. On 2026-12-04 the user decided, in the supervising session's chat, to taste stage 3 on 3.2's weights ("stage3 맛만 봐볼까?", then "맛보기 ㄱ"). The supervising session designed and launched it; this plan's session launched nothing for it. Its GPU time is counted on its own line, apart from the plan's.

- **The design** (the supervising session's):
  - A timing chunk of 200 steps.
  - Then the rest of a 2,000-step stage 3, if the projection stays under 260 H100-h and the data wait under 5%.
  - Then reads on every split, 3-split and Lite against 3.2's end.
  - A full stage 3 goes to the user only if the 15 TabArena datasets above 10K training rows improve by at least 1%.
- **The timing chunk:** job `857991996218206`, MLflow `7f0a84d618e74feb866dcf63dec15460` (`tabsil-top5-s3-taste-2k-from-3-2-32gpu`), submitted on 2026-12-03 at 22:32 UTC from a frozen copy of this branch at `6b779ff`.
  - Setup: the stage-3 preset (rows 400 to 60,000, max cells 6M, lr 2e-5, grad clip 1.0, micro batch 1) on `graph_scm_hicard_missing`.
  - Schedule: 2,000 steps with a warmup of 20, batch 256 on 32 GPUs, seed 0.
  - Start: 3.2's `checkpoints/step_0040000.pt` with a new optimizer; 3.2's options otherwise.
  - The start's weights digest, `b0e6ba8a…`, equals that of 3.2's `model/final.pt` (checked in this plan's session).
  - It stopped at step 200 (`TABSIL_STOP_STEP`).
  - Its overrides, for a rerun: `compute.num_accelerators=32`, `TABSIL_CONFIG_NAME=stage3`, `TABSIL_STEPS=2000`, `TABSIL_STOP_STEP=200`, `TABSIL_INIT_RUN_ID=f3156150cb9f4dc9915e294003bbb227`, `TABSIL_INIT_STEP=40000`, `TABSIL_PRIOR_TYPE=graph_scm_hicard_missing`, `TABSIL_BATCH_SIZE=256`, `TABSIL_NUM_WORKERS=16`, `TABSIL_COMPILE=1`, `TABSIL_TF32=1`, `TABSIL_MUON_DISTRIBUTED=all`, `TABSIL_WEIGHT_AVERAGE=10` and `TABSIL_WEIGHT_AVERAGE_EVERY=100`. The later chunks resume with `TABSIL_RESUME_RUN_ID=<the previous run>`, `TABSIL_CONFIG_NAME=stage3` and `TABSIL_STEPS=2000`.
  - GPU time: 4,343 s on 32 GPUs, **38.6 H100-h**.
  - Steps 1 to 100: 22.7 s per step, with the compile. Steps 101 to 200: 15.4 s per step. Data wait 0%.
  - Validation loss at step 200, on the stage-3 tables (not comparable with stage 2's): 0.2245 (classification 0.3843, regression 0.0647).
- **The rate:** 137 H100-h per 1K steps; v1's 32-GPU stage-3 record was 144.
  - The 2,000 steps would take about 274 H100-h, or about 293 with the two starts. That is above the 260 line, so the run was not resumed, and the question is with the user.
  - A full stage 3 at this rate: about 685 H100-h for 5K steps, about 1,645 for 12K.
- **The user's choice** (2026-12-04, in the supervising session's chat): "1,000에서 읽고 판단".
  - The question put to the user gave three options: (a) resume and read the step-1,000 checkpoint; (b) run to 2,000 without a middle read; (c) stop. It stated the measured cost of 2,000 steps (about 293 H100-h), the 38.6 already spent, and an expected gain of 0 to +10 Elo.
  - The user chose (a).
- **The resume:** job `378854242784919`, MLflow `aedcb470f8f745ae895c94824a3358e2`, submitted on 2026-12-04 at 00:55 UTC from the supervising session.
  - It resumes `7f0a84d6…` at step 200 to the 2,000-step end, with the same options and the same frozen copy.
  - The averaging window restarts with the resume and is full 1,000 steps after step 200.
- **The rule at step 1,000** (the supervising session's), read on `checkpoints/step_0001000.pt`:
  - The read is the uncapped 3-split from the cache (numeric-cycle / counts, 8 members), paired against 3.2's `f1a69f1a…` overall and on the 15 datasets above 10K training rows.
  - If G on those 15 is above 0.997, the run is cancelled and stage 3 stops. That puts the taste at about 185 H100-h.
  - Otherwise the run goes to 2,000 steps and the end reads of the design apply, about 325 H100-h in all.
- **Step 1,000.** The resume reached it at about 04:36 UTC, at a learning rate of 1.0e-5, 14.9 s per step, data wait 0%. Validation loss: 0.2242, against 0.2245 at step 200.
- **The read** (from the supervising session): job `875909910349023`, MLflow `017b76eeac354de8a8c8f4398f0e2b11`, on `runs:/aedcb470…/checkpoints/step_0001000.pt`.
  - Uncapped 3-split from the cache, 153 splits, none imputed.
  - GPU time: 453 s on one 8xH100 node, 1.0 H100-h.
  - Paired against 3.2's 3-split (`f1a69f1a…`): **G 0.998 (0.997 to 1.000)**, Wilcoxon p 0.87, 25 / 26 datasets better; classification 0.998 (0.996 to 1.000), regression 1.000 (0.999 to 1.001). Elo 1892 to 1893.
  - The 15 datasets above 10K training rows (instances × 2/3 above 10,000): **G 0.9986 (0.9956 to 1.0008)**, 7 / 8.
  - The other 36 datasets: 0.9984 (0.9961 to 1.0003), 18 / 18.
  - The largest gains are customer_satisfaction_in_airline (0.985) and APSFailure (0.986). The other 13 large datasets are within 0.3% of 1.
  - The paired report and the split by size (TabArena's metadata at `8e55fb9f…`) were recomputed from MLflow in this plan's session. They match the supervising session's.
- **The stop.** 0.9986 is above the user's 0.997, so the supervising session cancelled the resume at 04:56 UTC, near step 1,075.
  - The resume ran 14,524 s on 32 GPUs, 129.1 H100-h.
- **The taste's GPU time to the stop:** 38.6 + 129.1 + 1.0 = **168.7 H100-h**, apart from the plan's 2,492.1.
- **Against the adoption rule over 3.2's weights:** G 0.998 is not at most 0.9944, and the Elo moves by 1. The step-1,000 weights are not a candidate, and 3.2's weights stay the adopted ones.
- **Reopened by the user** (2026-12-04, in the supervising session's chat): "잘 오르는거 아니야? 이정도면 계속 해봐도 될거 같은데".
  - The supervising session's answer: the +1 Elo on 3-split is inside rerun noise, and the regression +13 comes with an error ratio of 1.000. Continuing costs about 145 H100-h for an estimated +3 to +8 Elo on the full board. It recommended stopping.
  - Asked to choose, the user chose "2,000까지 이어 돌리기". The step-1,000 rule is replaced by this decision.
- **The continuation:** job `971611282284110`, MLflow `a14689bf981c4987a393b2e0370b504e`, submitted at 05:03 UTC from the supervising session.
  - It resumes `aedcb470…` from its `latest.pt` at step 1,000. Steps 1,001 to about 1,075 of the cancelled job are lost.
  - Same options and frozen copy; expected end about 09:30 UTC.
  - The end is read on `model/final.pt`, as R3b read 3.2's.
- **Step 1,000 on every split** (from the supervising session): eval job `1030361199928497`, MLflow `41f3607ab76f4db8baf1ab59d58a28d2`.
  - 816 splits, none imputed. GPU time: 834 s on one 8xH100 node, 1.9 H100-h.
  - Harness Elo **1872.3** (classification 1851.4, regression 2190.9), against 3.2's 1874.2.
  - Paired against 3.2's end (`0ec92b41…`): **G 0.999 (0.997 to 1.000)**, Wilcoxon p 0.45, 25 / 26; classification 0.999 (0.997 to 1.000), regression 1.000 (1.000 to 1.001).
  - The 15 large datasets (135 splits): G 0.9985 (0.9958 to 1.0004), 9 / 6. The other 36: 0.9993 (0.9975 to 1.0006), 16 / 20.
  - Recomputed from MLflow in this plan's session; it matches the supervising session's.
  - Reading: on the full board, the step-1,000 weights are level with 3.2's. The 1.9 Elo below is inside rerun noise.
- **The continuation failed once.** Job `971611282284110` failed at 05:30 UTC after 1,665 s on 32 GPUs (14.8 H100-h), with no step line and no checkpoint.
  - The cause in the log is an NCCL collective timeout (the 600 s watchdog; the dump signal came from rank 30), in the first steps after the resume.
  - The same spec had resumed at step 200 without this. The supervising session read it as a transient fault and resubmitted it once with the same spec: job `459361391850914`, MLflow `3d56fa9082524235850195e723b7570d`, at 05:32 UTC.
- **The end (step 2,000).** The retry, job `459361391850914` (MLflow `3d56fa9082524235850195e723b7570d`), ran steps 1,000 to 2,000 and ended on 2026-12-04 at 10:05 UTC.
  - GPU time: 16,349 s on 32 GPUs, 145.3 H100-h.
  - 14.2 to 16.0 s per step after the compile; data wait 0 to 2%.
  - Validation loss at step 2,000: 0.2241 (classification 0.3836, regression 0.0646), and 0.2240 for the weight average. It was 0.2245 at step 200.
- **The end reads** (from the supervising session), on `runs:/3d56fa90…/model/final.pt`: 0 splits imputed, 3.4 H100-h.

| Suite | Stage-3 end | 3.2's end | G against 3.2 (95% CI) | Better / worse | 15 large datasets | Other 36 |
|---|---|---|---|---|---|---|
| Every split (eval `aa01bb9c…`) | **1873.2** | 1874.2 | **0.9995 (0.998 to 1.000)** | 25 / 26 | 0.9987 (0.9966 to 1.0003), 11 / 4 | 0.9999 (0.9983 to 1.0010) |
| 3-split (`6f39e14d…`) | 1893.9 | 1891.7 | 0.9992 (0.998 to 1.000) | 25 / 26 | 0.9988 (0.9964 to 1.0008), 8 / 7 | 0.9993 |
| Lite, repo Elo (`841480a8…`) | 1902.2 | 1905.0 | 0.9993 (0.998 to 1.001) | 26 / 25 | 0.9987 (0.9957 to 1.0011) | 0.9995 |
| Lite, live (Space revision `a525fe89…`, from the supervising session) | 1924.0, rank 5 | 1927.0, rank 5 | | | | |

- The paired reports and the split by size were recomputed from MLflow in this plan's session; they match the supervising session's.
- On every split, the largest changes across the 51 datasets are polish_companies_bankruptcy (0.979), customer_satisfaction_in_airline (0.986) and churn (1.006).
- **The outcome by the taste's rule:** the 15 large datasets needed G at most 0.990 with the CI below 1. They read 0.9987, with the CI reaching 1.0003. Stage 3 stops, and no full stage 3 is proposed.
- **Against the adoption rule over 3.2's weights:** G 0.9995 is not at most 0.9944, and the every-split Elo is 1.0 lower. The stage-3 end is not a candidate, and 3.2's weights stay the adopted ones.
- **The taste's GPU time:** 38.6 + 129.1 + 14.8 + 145.3 + 1.0 + 1.9 + 3.4 = **334.1 H100-h**, apart from the plan's 2,492.1.

## Outside the plan: the stage-1 end with the full context, on every split

Asked by the user on 2026-12-02, apart from the plan's rules and its GPU time: the 500K-step stage-1 end (`runs:/eff73077…/checkpoints/step_0250000.pt`, the weights 3.2 starts from) on the full TabArena without the 1,024-row cap of R3a.

- Job `789404771570155`, MLflow `03123c9ae2524f9eab237e5f468d7320`: `--suite tabarena`, `--member-kinds numeric-cycle --categories counts`, 8 members. 853 s on one 8xH100 node, 1.9 H100-h. 816 splits, none imputed.
- Harness Elo **1416.8**: classification 1530.8 (binary 1476.1, multiclass 1878.4), regression 1183.5. 3.2's end reads 1874.2 on the same splits (`0ec92b41…`), and R3a's capped 3-split read of these weights is 1245.
- Per dataset against 3.2's end: the mean error over the dataset's splits, the stage-1 end's divided by 3.2's; G is the geometric mean over the datasets of a group. The groups are by the dataset's training rows (`max_train_rows` in the run's `tasks.csv`).

| Training rows | Datasets | G | Median | Range | Behind | Classification G | Regression G |
|---|---|---|---|---|---|---|---|
| Fewer than 2,000 | 18 | 1.001 | 1.000 | 0.993 to 1.018 | 11 | 1.002 (13) | 1.000 (5) |
| 2,000 to 10,000 | 18 | 1.202 | 1.036 | 1.003 to 2.389 | 18 | 1.129 (15) | 1.647 (3) |
| More than 10,000 | 15 | 1.357 | 1.163 | 1.029 to 2.654 | 15 | 1.158 (10) | 1.863 (5) |

- The three smallest datasets of the middle group are within 1%: splice (2,127 training rows) 1.006, Bioresponse (2,501) 1.007, hiva_agnostic (2,563) 1.003. So the stage-1 weights are level with 3.2's up to about 2,500 training rows, 2.5 times the tables they were trained on, and behind on all 30 datasets above.
- The largest ratios: diamonds 2.65, polish_companies_bankruptcy 2.39, miami_housing 2.21, superconductivity 2.08, houses 1.92, physiochemical_protein 1.82, in_vehicle_coupon_recommendation 1.62, QSAR-TID-11 1.56.
- These group ratios are not `paired_report.py` output (it has no size groups): they are computed from the two runs' `eval/tabarena/results_per_split.csv`.

## The reference board (the user's decision of 2026-12-01)

On 2026-12-01 the user set the reference board to the full TabArena: the leaderboard's default table, every split of the 51 datasets (`splits_all`), not Lite ("전체 tab arena 기준임"). The plan's reading points change accordingly:

- **The bar:** 5th place on that table, Seldon at 1908 (4th Kumo-Tabular-Medium 1910, 6th TabPFN-3.5 1868, 7th Inpriora 1835; TabSil v1's official entry 1726, 16th). Read at Space revision `24383f9b…` (last modified 2026-11-30 21:06 UTC). Lite's top five are unchanged at this revision.
- **The Elo read:** `training/scripts/eval.py --suite tabarena` (every split, 816; PR #58). While OpenML's split download fails, it runs on one 8xH100 node with `eval_arena.yaml`'s OpenML cache option (`TABSIL_OPENML_CACHE_RUN=ebbbbf8301524749b45e7c402b89b6a1`), about 1.7 H100-h.
  - Its Elo is TabArena's comparison against the pinned pool of 99 methods, which lacks the 7 newest entrants. It is placed among the published every-split values and not given as a position in that pool.
  - The board cannot be refit as Lite's is: its Space holds per-dataset means only. So there is no insertion into the live board, and the exact rank needs an official submission (the user decides after R3b).
- **2.1's weights there:** Hub tag `v1.2` (the same weights as `runs:/c58eaed2…/model/final.pt`: weights digest `dcf7d803…` for both), evaluation run `fd8a85ffc1dc4fb3af38094bb11221e2` (no split imputed): 1826.7, classification 1811.8, regression 2105.5. v1.1 is 1758.8 (`65874e6da78346e4b41ab935cb95dbb8`). 1826.7 sits between Inpriora (1835) and Seldon-Mini (1818), so the bar is 81 above it.
- **R3a is unchanged** (the capped stage-1 read of the 500K end against the 250K end). What it is read on while OpenML's split download fails is in the next section.
- **R3b:** the adoption rule against 2.1's weights. (i) the pooled G on 3-split and the development suite; (ii) neither task worse by more than 0.5%; (iii) the every-split Elo against 2.1's 1826.7, with the paired G on the 816 every-split splits. Lite's live Elo is reported as secondary.
- **Where the plan is expected to end** is not restated on this board: the scenarios of R2 are in Lite's live units, and the every-split board cannot be refit to translate them.

## R3a without the development suite, and 3.2 on four nodes (the user's decision of 2026-12-01)

OpenML's split download still failed on 2026-12-01: at 13:45 UTC, task 31's split file was an HTML page ("Unable to process request"). The development suite cannot be read without it, and the TabArena cache backup holds the 51 TabArena tasks only. So R3a's pooled readout (3-split plus the development suite, 99 datasets) cannot be taken at the 500K end.

The user decided in the supervising session's chat at about 14:00 UTC: "캐시로 사용 가능한 부분으로 확인 후 3.2 로 진행하고 4노드". In this plan's chat the user then confirmed ("ㅇㅇ") this reading of it:

- **R3a** is read at the 500K end on what the cache allows: TabArena 3-split alone (51 datasets, 153 splits), capped at 1,024 rows, against the 250K end (`581c5064…`).
  - The threshold is unchanged: G at most 0.995 with its CI below 1. On 3-split alone, item 1.1 resolved 0.987 (0.980 to 0.994).
  - The development-suite half is read later, as information, once OpenML is back. It does not hold the gate.
- **If R3a passes,** 3.2 runs on four nodes (32 GPUs, #14's setup): stage 2, 40K steps on `graph_scm_hicard_missing`, from the 500K end.
  - Cost: about 1,170 H100-h at #14's 32-GPU rate and about 1.5 days. The plan had 648 H100-h on one node at micro batch 2, about 3.4 days.
  - At 181% of the plan's cost, this is above rule 9's 130%. The user was shown the cost and the option not to run it.
- **If R3a does not pass,** nothing launches and the result goes to the user.
- R3b's part (i) also pools the development suite. If OpenML still fails at R3b, that question goes to the user.
