# Rank 1 architecture: grouped support K/V for row queries

2026-12-01. **Implemented prototype; additional Elo and GPU timing unmeasured;
new GPU use 0 H100-h.** This is a falsifiable architecture experiment, not a claim
that it reaches first place. Base: `origin/main` `7ebb59f`; release defaults and
weights remain v1.2. No AGENTS.md or CLAUDE.md was present in this checkout or its
instruction ancestors. Other worktrees and the separately owned 500K continuation
were read only through git refs and were not changed.

## Evidence and current target

The models-only, imputation_yes, tasks_all/datasets_all CSVs at Space revision
`24383f9b5c3217cef64f1194fefb14e1a268815d` put **Causilo 1.5 (default)** first:
2026 all-split Elo, 2137 Lite Elo. URLs, full CSV hashes, two leading rows, pinned
Causilo configs and source hashes are in [the small evidence receipt](evidence/rank1-architecture.json).
The older README Kumo-first table is not the current target. TabSil v1.2's
1827 all-816 harness Elo and 1861.3 Lite harness Elo use an older comparison pool
and a different inference protocol. Subtracting them from official Elo does not
measure an exact gap or rank. PRs [#57](https://github.com/Aiden-Jeon/tabsil/pull/57)
and [#58](https://github.com/Aiden-Jeon/tabsil/pull/58) establish the weights/suites.

Read alongside `README.md`, `training/README.md`, `v2-experiment-results.md`,
`v2-retrospective.md` Summary/Rules, and the current model/recipe. Prior work was
read at fixed local refs, without merging their evidence trees:

- [#55](https://github.com/Aiden-Jeon/tabsil/pull/55),
  `Aiden-Jeon/v2-top5-run` `c7abbcf1`: `training/docs/v2-top5-results.md`.
- [#54](https://github.com/Aiden-Jeon/tabsil/pull/54),
  `Aiden-Jeon/v2-top5-plan` `29c097cf`: `training/docs/v2-top5-plan.md`.
- `dev-v2-codex-2` `ce866d43`: `training/docs/rank-gap-audit.md`,
  `training/scripts/top5_research/work-stopped-20261201.md`, and
  `training/scripts/top5_research/masked_feature/control500-lite51-cached/result/report.md`.

79-real-table continuation worsened pooled error 1.4%; masked-feature lambda0.1
stopped for futility (first pair +0.01435979% error, binary AUC -0.0000335304).
Arithmetic/geometric mixing and simply expanding support had negative results.
Those experiments did not change query-facing K/V heads or isolate task sharing.
Control500's 1813.5 was a weaker #14-family baseline, not v1.2. None is rerun here.

## What the public Causilo sources actually establish

Compare [v1.5.0 source `d06b19e3`](https://github.com/nums-ai/causilo/tree/d06b19e304e09ae94f672f3131f42cf3b7a15515)
with its pinned [HF revision `4ca2275b`](https://huggingface.co/nums-ai/causilo-1.5/tree/4ca2275bae85014a19422e8c18fcf8f24c5c14e1).
This is a reproducible public implementation reference; the leaderboard CSV does
not establish that the official submission used exactly these bytes.

| Public inference/config evidence | Difference from TabSil |
|---|---|
| Separate classifier/regressor config and weight files; max_classes 10/0 | Supports investigating specialization; does not prove how their pretraining was separated |
| Width256, 8 column/row pairs, 256 inducing slots, 4 row latents, 24 prediction layers at width1024/8 heads | Similar aggregate width to TabSil's 6 pairs and 24-layer width1024/16-head ICL |
| One original scalar feature per cell token; learned Fourier/rank embedding | TabSil retains F tokens too, but each groups three circularly shifted features |
| Row latent gather/broadcast, final dual gather | Linear attention in F for fixed latent count, versus TabSil's full within-row attention |
| Support-only prediction attention retains corresponding K/V heads | TabSil queries share just the first support K/V head |
| Fixed-class classifier/ECOC; 999-quantile regressor; SwiGLU | TabSil uses a retrieval classifier; quantile count already agrees |

Relevant fixed source files: [prediction.py](https://github.com/nums-ai/causilo/blob/d06b19e304e09ae94f672f3131f42cf3b7a15515/src/causilo/v1_5/nn/prediction.py),
[attention.py](https://github.com/nums-ai/causilo/blob/d06b19e304e09ae94f672f3131f42cf3b7a15515/src/causilo/v1_5/nn/layers/attention.py),
[functional.py](https://github.com/nums-ai/causilo/blob/d06b19e304e09ae94f672f3131f42cf3b7a15515/src/causilo/v1_5/nn/layers/functional.py#L94),
[row.py](https://github.com/nums-ai/causilo/blob/d06b19e304e09ae94f672f3131f42cf3b7a15515/src/causilo/v1_5/nn/row.py),
[column.py](https://github.com/nums-ai/causilo/blob/d06b19e304e09ae94f672f3131f42cf3b7a15515/src/causilo/v1_5/execution/column.py),
[embeddings.py](https://github.com/nums-ai/causilo/blob/d06b19e304e09ae94f672f3131f42cf3b7a15515/src/causilo/v1_5/nn/embeddings.py).
Both models already add support targets at the cell and ICL stages; early label
conditioning is not a new TabSil hypothesis.

[arXiv 2609.22866v1](https://arxiv.org/html/2609.22866v1) describes **Causilo 1.0**
(width128, 12 prediction layers, three-feature groups), not the released 1.5
training recipe. The [1.5 blog](https://nums.world/blog/causilo-1-5/) describes
feature handling and performance but supplies no reproducible 1.5 prior/training
recipe. Column-order consistency also involves canonical content ordering in
`data/columns.py`; it is not proof of neural permutation equivariance. Main
`9507adc1` is 1.5.1 and explicitly says TabArena evaluation pending. Code is
Apache-2.0, weights use a separate Nums AI license. No Causilo weights/code were
copied, distilled or loaded in this implementation.

## Bottlenecks and the two shortlisted hypotheses

Four CLS tokens concatenate to width1024: they are not averaged. They compress
F cell vectors, but increasing CLS alone also increases the entire 24-layer ICL
width, confounding representation with parameters. ISAB's 256 slots summarize
support per column, but cell residuals and the later row ICL still exist: it is
not a hard limit of 256 support rows. The feature cap100 is a **training** size
rule, not a forward limit; release inference samples up to768 original features
per member. Three-feature grouping retains F tokens, with overlapping values
and order dependence. None of these facts proves the cause of an accuracy gap.
The retrieval classifier directly accesses support labels/rows; the regressor
predicts999 unsorted quantiles. Their errors do not establish that either decoder
needs replacing. Existing temperature tests found no BF16 scale explosion.

| Hypothesis | Mechanism, falsification, and decision |
|---|---|
| **1. More query-facing support K/V views (selected)** | Support uses16 heads while every query head reads K0/V0. G=4 exposes four separately projected views, keeping parameters fixed. If paired development error does not improve at matched examples and GPU budget, reject. G=16 is a boundary/technical stress check, not a second architecture or a free inference improvement. |
| **2. Task specialization (deferred)** | Classification and regression share211,331,536 parameters out of221,548,733; only target encoders/pre-heads/heads differ. Zero-init task adapters or two copied specialists could reduce gradient interference, but negative transfer has not been measured. Adapters would add capacity; specialists roughly double stored backbone and optimizer state if trained together. Test same-task vs cross-task gradient cosine first, then compare shared continuation against adapters or two specialists under the same total GPU-time and report per-task examples. No improvement, or improvement only by sacrificing the other task, rejects the proposal. |

Selected #1 is a narrower causal test with exact tensor transfer and no extra
parameters. Specialization remains a plausible larger redesign, not a fixed
one-model constraint. The Causilo latent mixer/scalar encoder differences remain
alternative explanations; this PR does not bundle them into the selected test.
Neither hypothesis has a calibrated expected effect or Elo range; zero or harm
is plausible. A head-sharing interface is not proof that other head information
is discarded: support output projections/residuals mix it, and multiple query
heads can form different weighted means of V0. Output rank is not bounded at64.

## Implementation, transfer, and CPU reproduction

Registry name `grouped_kv_column_row_transformer`, config `query_kv_heads=4`.
G must divide the query-head count. Consecutive H/G query heads read each of the
first G support K/V heads. Support self-attention still uses all H heads. Direct,
cached and chunked inference use the same rule; caches and byte estimates retain
G heads. G=1 preserves the release function and all variants have221,548,733
parameters. Defaults, heads, prior and preprocessing are unchanged.

```bash
uv sync --all-packages --frozen
.venv/bin/pytest -q tests/test_grouped_kv_attention.py tests/test_grouped_kv_model.py \
  training/tests/test_rank1_architecture.py
.venv/bin/ruff check src/tabsil/models tests/test_grouped_kv* \
  training/scripts/rank1_architecture_transfer.py training/tests/test_rank1_architecture.py

# Already available, independently verified local v1.2 folder/checkpoint; no download fallback.
.venv/bin/python training/scripts/rank1_architecture_transfer.py \
  --source /path/to/v1.2 --destination /path/to/rank1-g4 --query-kv-heads 4
```

Transfer copies the complete source config and every tensor strictly, preserves
borders/inference settings and writes `transfer.json` with source/target hashes,
configs, and the fact that G>1 changes the function immediately. It transfers no
optimizer state. Ordinary training init/resume rejects different model types,
G values, and config-less experimental/legacy cross-type checkpoints even when
weight shapes match. G=1 is the equality control. CPU tests use small models,
not downloaded v1.2 weights: exact equality is checked there. From-scratch training
is supported but unnecessary for initial transfer experiments; it needs its own
full curriculum cost, not a short-continuation price.

Evaluation caches now include each task's canonical registry `model_type` and
full normalized `model.config`, as well as the existing path, tensor/borders
digest, inference settings, seed and feature caps. Thus resaving G1 as G4 at the
same checkpoint path cannot reuse G1 splits; config key order does not change
identity. The tensor-only meaning of `weights_digest` is unchanged. This cache
schema change invalidates earlier arena caches once, including release-model
caches; do not spend compute to repopulate them without execution approval.

CPU checks exercise explicit repeated-K/V reference attention, nonzero learned
branches, both task shapes, finite gradients, query independence/permutation,
zero gradient from query0 into query1, support-only summaries/cache invariance,
direct/cached/chunked equality, cache bytes, strict transfer, local Hub/checkpoint
round trips, a real optimizer training/init/save/resume run and mismatch errors.
Tiny smoke losses demonstrate code execution only. Final CPU verification:
`pytest tests` **258 passed,11 skipped**; selected training integration suites
(`test_rank1_architecture`, `test_registry_training`,
`test_column_row_transformer_training`, `test_resume_data_options`,
`test_activation_checkpointing`, `test_default_behavior`) **56 passed,1 skipped**.
Ruff on all touched Python files and `git diff --check` pass. PyTorch process tests
needed execution outside the macOS sandbox's shared-memory restriction. An
independent review prompted the legacy checkpoint guard; another checked the
Causilo source comparison. No GPU or service-backed training was run.

Review-fix validation only: **11 targeted CPU checks passed**, covering the new
cache-routing/default/order/type guards, job YAML/shell parsing and training-config
construction, plus four existing cache/digest checks; Ruff and whitespace checks
passed. These checks fit no estimator, generate no prior and launch no training,
timeout stress test or remote job. The small new checks can be reproduced with
`pytest training/tests/test_rank1_architecture_cache.py
training/tests/test_rank1_architecture_execution.py`; larger validation belongs on
the coordinator-confirmed Jobs serverless CPU environment, not this local machine.

## Compute, memory and the next experiment (not executed)

Let N be support rows, T query rows, H16, d64, D1024, L24, batch B, dtype s bytes.
Query QK/AV work remains O(B H T N d); projection/MLP work and support attention
are unchanged. Grouping reshapes queries rather than repeating K/V. Kernel shapes,
memory traffic and speed can still differ. No context-length limit is increased.
ICL cache alone is `2 B L N G d s`: for B1/N10K/bf16 it is61.44MB at G1,
245.76MB at G4, 983.04MB at G16 (decimal MB). At N1M these become6.144/24.576/98.304GB,
before column statistics/summaries, decoder, activations and weights. The supported
size declaration is not a promise that G4/G16 fits the largest tables. Peak training
memory and end-to-end timing are **unmeasured**. The earlier XS model cost81% of M
despite a FLOPs ratio0.29 (`v2-experiment-results.md` §0.3); parameter ratios cannot
price this experiment.

The [smoke](../scripts/rank1_architecture/smoke.yaml) and
[timing](../scripts/rank1_architecture/timing.yaml) packages are **unsubmitted
future GPU templates**. Current approval remains0 H100-h and forbids GPU/AIR
execution; the coordinator's separately approved serverless CPU workspace is
not GPU authorization. No remote execution was used to validate these templates.
Prepare G1/G4 transfers from the same verified v1.2 source on the eventual remote
runtime. Keep distinct remote paths and MLflow runs; run arms sequentially.
G16 requires its own later technical-stress decision.

```bash
# Future submission example only: requires new GPU/AIR execution authorization.
# The transfer directory must already exist on that remote runtime.
rank1_g=4
databricks air run -p "$RANK1_APPROVED_GPU_PROFILE" \
  -f training/scripts/rank1_architecture/smoke.yaml \
  --override mlflow_experiment_directory="$MLFLOW_EXPERIMENT_DIR" \
  --override mlflow_run_name="rank1-smoke-g${rank1_g}" \
  --override env_variables.TABSIL_QUERY_KV_HEADS="$rank1_g" \
  --override env_variables.TABSIL_INIT_HUB="/remote/rank1-g${rank1_g}" \
  --override env_variables.TABSIL_OUT_DIR="/remote/smoke-g${rank1_g}"
# For timing, use timing.yaml and fresh timing-gG paths/run names, one arm/job.
```

The launcher uses GNU `timeout --signal=TERM --kill-after=60s`: TERM at600s for
smoke and900s for timing, followed by a nominal60s launcher termination grace
before KILL is requested. `torchrun --max-restarts=0` prevents rank restarts;
normal launcher shutdown forwards termination to its ranks. Its ranks can live
in separate process sessions, so even the secondary KILL is **not proof that all
ranks or the GPU allocation have stopped**. There is no new watcher framework.

Native job `timeout_minutes` is12/17, with retries0: a60s secondary process grace
plus60s nominal job headroom beyond the600/900s soft deadline. Task-scoped native
job/container teardown must reclaim **all rank sessions and the allocation**;
the coordinator must confirm that lifecycle/cancellation behavior on the selected
remote service before execution. If it cannot be verified, do not launch this
package. A native timeout also does not prove instantaneous allocation release.
After a timeout/failure, use the service's native job cancellation for this job
if still active, verify every task/rank container is terminal and the allocation
is released, and record that confirmation before starting another arm. Launcher
exit or a terminal driver alone is insufficient; never kill unrelated processes.

The former **hard4.334-H100-h claim is withdrawn**. Nominal launcher-duration
arithmetic is `2×1×600/3600 + 2×8×900/3600 = 4.333... H100-h`, excluding startup
and shutdown. The configured native12/17-minute durations give nominal arithmetic
`2×(1×12 + 8×17)/60 = 4.933... H100-h`; this too is **not a billing cap or measured
runtime estimate**. Approval must include separately assessed startup/termination
allowance. Settle the actual allocated interval through confirmed release × GPU
count (or a metered record); label job-wall-time × GPUs as a proxy if allocation
timestamps are unavailable and disclose any unaccounted lifecycle time. A timeout
can leave an incomplete measurement and authorizes no extension or next run.

Record the clean source commit/snapshot, transfer/weight hashes, exact command and
environment version/dependencies, native job/run ID and URL, configured deadlines,
terminal timestamps and allocation-release evidence. The native timeout and grace
semantics are unmeasured here; no hard execution/charging bound is guaranteed.
Record maximum per-rank allocated/reserved memory, data wait, step-time distribution,
G1/G4 context construction and query timing at fixed N/T/F (including8K-support
and wide-feature cases), and forward/backward stability before choosing batch size.
Price the exact timing profile, including its `--rank-timing`/`--grad-cosine`
diagnostics, consistently for both arms. `v2_eff/step_probe.py` is an optional
separately budgeted diagnostic because its additional synchronizations cost time.

If smoke/timing pass, restart from the original transfers, not timing checkpoints.
For a separately approved screen, reuse timing.yaml with `TABSIL_STOP_STEP` unset,
seeds0/1/2 and unique `screen-gG-sS` paths. Set fresh launcher/native deadlines and
shutdown allowances from measured timing and approved budget; retain lifecycle
guards instead of removing timeouts. No screen deadline/budget is approved here.
This is six 2K-step runs, not an authorization to launch them. Freeze the 2K
checkpoint in advance and change no prior, objective, task ratio, or ensemble.
Primary equal-exposure comparison: identical seed/size/prior batches and2K steps
for both arms. Record actual per-task examples/updates, skipped optimizer steps
and collapse rewinds; differing skips/rewinds invalidate an equal-exposure claim.
Equal-time comparison: use setup-matched per-update times t1/t4
and setup-matched total overhead estimates o1/o4 (startup, validation and saves) to
predeclare `steps4 = 2*floor((2000*t1+o1-o4)/(2*t4))`. A nonpositive result cancels
this comparison; even steps retain the task ratio. Give it its own full schedule;
it is a separate comparison with different example exposure. Require actual total
GPU time within5% across arms; otherwise report the mismatch and make no claim
of an equal-time win. Overheads depend on checkpoint count, so estimate them for
the proposed schedule before fixing steps4, not just from the 300-step prefix.
Do not select whichever comparison looks better. Both must support continuation.

Cost formula for equal-exposure screen: `8/3600 × sum_over_3_seeds[2000*(t1+t4)
+ startup1+startup4+validation1+validation4+save1+save4]`, plus development evaluation.
Only a positive equal-exposure result motivates three additional G4 equal-time
runs against the existing G1 controls; add `8/3600 × sum[steps4*t4+overheads4]`
and their development evaluations. A negative result starts no equal-time runs.
Settle through confirmed allocation release as above. From scratch costs
`sum_stages[g_stage*(steps_stage*t_stage+overhead_stage)/3600]` per arm/seed;
every stage needs its own timing. A run above100 H100-h needs setup-matched timing
evidence before approval. A cost rise above30% reopens the decision (retrospective).

## Selection, falsification and final evaluation

Selection uses fixed synthetic reference validation plus the existing development
suite outside TabArena (`eval.py --suite dev`), checking the overlap manifest before
use. Real-table diagnostics, if used, split only development training rows into
support/validation; no official test labels choose G, steps, checkpoints or tasks.
The development command (run each frozen arm/seed, after separate GPU approval) is:

```bash
.venv/bin/python training/scripts/eval.py --suite dev --device cuda --seed 0 \
  --classifier-path /path/to/screen-g4-s0/final.pt \
  --regressor-path /path/to/screen-g4-s0/final.pt --out-dir /path/to/dev-g4-s0
```

Paired dataset-level error ratios aggregate splits per dataset before bootstrap;
report classification/regression and seeds separately, missing/failing splits,
uncapped/capped context, memory and time. Do not select datasets by public weaknesses.

For a proposed screen, predeclare practical gate pooled geometric error ratio
G<=0.99, upper95% CI<1, and no task mean worse than1.005, across three seeds and
both equal-exposure/equal-time comparisons. This is a proposed development decision
rule, not an expected effect or an approved GPU plan. Estimate resolution from
paired control variability before launching a larger screen; if its uncertainty
cannot resolve1%, do not spend more automatically. Harm rejects this continuation
schedule (not every possible from-scratch architecture); no clear effect
keeps v1.2 and starts no further run. Improved reference loss alone is insufficient.
Final GPU budget and a gain worth its cost require a separate user decision.

Only a frozen winner proceeds to an intermediate Lite check and then all816 splits
with the same dataset/split/metric/pool/inference protocol as its control. Do not
iterate on Lite or full official test outcomes. An official rank claim needs the
official evaluation/submission; neither public means nor the older harness pool
can establish it. No submission, model publication or automatic merge is included.

Integration conflict surface: model registry, the row-ICL Attention/cache byte
calculation, `TrainConfig`'s one optional field, `train.py`'s model/G selection,
and the legacy checkpoint guard in `training/loop.py`. No prior, release recipe,
benchmark protocol or other worktree changes are required.
The `eval.py` fingerprint/helper/import change overlaps PR60's factory/cache
metadata area; retain both its arm/version metadata and this model identity when
integrating. Review fixes add only small cache fixtures and job/YAML static checks;
the earlier whole-suite counts above are historical, not repeated for these fixes.
