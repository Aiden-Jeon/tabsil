# Two-job inference feasibility preparation

The initial preparation at cdc798f had GPU authorization **0 H100-h** and submitted neither job.
Root subsequently received bounded smoke/timing authorization and operates those jobs. The
preparation record below is historical; the future-source correction at the end adds no execution.
Scientific baseline is f9b2a4c. No inner48, outer confirmation, Lite, full816, training,
architecture combination, recipe selection or performance claim is included.

The jobs are separate, sequential decisions:

| Job | Payload | Actual estimator fits | Native task window |
|---|---|---:|---:|
| smoke | fixed v1.2,128 support×12 features,5 queries,3 arms×2 tasks |6|10min,1 H100|
| timing | fixed pc4/Moneyball, outer fold0 **train only**, fixed internal80/20 |5|30min,1 H100|

Smoke must finish with six finite, correctly shaped outputs, matching model/config/seed/source,
eight members and a valid persistent completion receipt. Timing additionally requires the explicit
finished smoke MLflow run ID and its matching package receipt. Its classification trim8 result
reuses control with fit_count0. The underlying train-only partition and all scientific arm logic
remain unchanged. If smoke fails/times out, timing does not start; no automatic followup exists.

## Freeze and destinations

`rank1_eval.prepare_feasibility` exports **committed HEAD**, rather than the working tree, into
a fresh local package. It copies source/config only; excludes raw evidence, scores, weights,
caches, credentials and uv.lock; writes file SHA256s, source/plan hashes, exact commit, unique
package ID, two YAMLs and idempotency tokens. It never uploads or submits anything. A later
package must use a fresh output directory. Verify its manifest before any authorized submission.

```sh
PYTHONPATH=src:training/src:training/scripts .venv/bin/python \
  -m rank1_eval.prepare_feasibility --out /private/tmp/rank1-inference-ready/package
```

`feasibility-plan.json` pins Hub revision764735f3ab8c366be3f0ed445b0b6aa6ff63f397,
the full model/inference config, seed20261201 for smoke/split and member seed0. The small public
config JSON was read at that immutable revision (SHA2560b8d2571eafd8318fae0cb90cde0ad057946fabb619333bd98cc589288b749ea);
no weights were downloaded. Actual tensor/borders hash is recorded before fits in the future
runtime, with its scope distinguished from a Hub-file byte hash.

Authenticated read-only discovery on2026-12-01 resolved the project's existing MLflow experiment:

- profile `e2-demo-field-eng`, host `https://e2-demo-field-eng.cloud.databricks.com`, workspace1444828305810485;
- experiment634945255951077, `/Users/jongseob.jeon@databricks.com/pfn-cookbook/tabsil`;
- AIR directory `/Workspace/Users/jongseob.jeon@databricks.com/pfn-cookbook`, experiment_name tabsil;
- managed root returned by the service: `dbfs:/databricks/mlflow-tracking/634945255951077`.

The latter is an opaque MLflow-managed artifact URI. All payload writes use MLflow's managed
artifact API with the AIR run identity; no DBFS filesystem API, manually handled token or new
storage resource is used. A wrong experiment ID or initial artifact-upload failure stops before
model IO. Artifact prefix is `rank1-inference-feasibility/<package-id>/<smoke|timing>/`, resolved as
`runs:/<actual-MLflow-run-id>/<prefix>` and recorded with the returned physical artifact URI.
Run IDs become known only after authorized submission; no prospective ID is invented.

The local /tmp directory is a staging copy. Persistent started/source/plan/artifact receipts are
uploaded before model loading, then runtime/model receipts and progress/logs after each completed
fit (including a zero-fit control reuse row). Completion is uploaded last. A Python failure after
initial storage setup writes failed.json and traceback/logs; a forced timeout may leave only the
last durable milestone. Native AIR logs/receipts are required for failures before storage setup,
forced kill and any upload failure. Missing completion is incomplete, never successful. Even a
payload completion marker requires native SUCCESS/attempt0 and allocation-release review.

## Runtime contract and pins

The two YAMLs use AI-v6 and the same explicit package pins from the plan: numpy2.4.6,
pandas3.0.6, scipy1.17.1, scikit-learn1.9.1, openml0.15.1, safetensors0.8.0,
huggingface-hub2.2.0 and mlflow-skinny2.22.0. They satisfy current source lower bounds. Numeric
pins have a Python3.12 import witness from the separately reviewed serverless CPU environment;
that is **not** proof of this unexecuted GPU/runtime combination. Hub/safetensors pins come from
the committed project lock; the MLflow API used is supported by2.22.0. Transitive dependencies,
resolved image identity and GPU compatibility remain runtime facts to capture, not proven here.
Torch stays the AI-v6 CUDA build; require version prefix2.11.0 and exactly one visible H100.

`runtime-main.json` records imported module versions and files, distinct distribution metadata,
Python/executable/path and CUDA/device facts. Imported versions must match the plan before model
IO. This captures the payload main process, not arbitrary worker/historical interpreters. The
receipt also records command, source/plan hashes, model/config/inference/tensor-borders identities,
MLflow/native IDs when available, per-fit counts, finite-output checks and payload wall interval.
Do not confuse that interval with native setup/execution/cleanup/termination or billed GPU time.

## Prospective commands and execution blocker

The generated package contains the exact source and both configs. **Do not execute now.** Root
owns final user authorization and the sequential decision. The exact commands, after those gates:

```sh
databricks air run -p e2-demo-field-eng \
  -f /private/tmp/rank1-inference-ready/package/smoke.yaml -o json
# Only after smoke payload/native success, reviewed artifacts and confirmed release:
# SMOKE_MLFLOW_RUN_ID is that observed smoke run's actual MLflow ID, not its native run ID.
databricks air run -p e2-demo-field-eng \
  -f /private/tmp/rank1-inference-ready/package/timing.yaml \
  --override env_variables.TABSIL_SMOKE_RUN_ID="$SMOKE_MLFLOW_RUN_ID" -o json
```

No retry/extension: max_retries0 (the native CLI defaults to3 if omitted), unique fixed per-phase
idempotency token, no watch/repair/resume loop. AIR CLI1.19.0 help states timeout_minutes is a
wall-clock limit; the package sets10/30. `(10+30)/60=0.666667 H100-h` is **window arithmetic only**,
excluding allocation startup/shutdown. Actual runtime and a lifecycle allowance are unmeasured;
this is neither a hard billing ceiling nor a cost estimate.

**Unresolved execution blocker:** the inspected AIR/Jobs help/schema and the historical TabSil
AIR status response do not establish when *all task processes/ranks and the GPU allocation* are
released, or provide authoritative allocation/billing termination timestamps. Native SUCCESS or
driver exit alone is insufficient. Before either job runs, root must establish the selected
service's cancellation/teardown/release contract and budget startup/termination allowance; without
that evidence do not submit. This package adds no signal/process-kill workaround or new watcher.

Scoped future status/log/cancel commands (IDs must come from these submissions only):

```sh
databricks air get "$JOB_RUN_ID" -p e2-demo-field-eng -o json
databricks jobs get-run "$JOB_RUN_ID" -p e2-demo-field-eng -o json
databricks air logs "$JOB_RUN_ID" --retry 0 --download-to "$NATIVE_RECEIPT_DIR" -p e2-demo-field-eng
databricks air cancel "$JOB_RUN_ID" -p e2-demo-field-eng
# Alternative native Jobs cancellation; asynchronous request, not proof of resource release:
databricks jobs cancel-run "$JOB_RUN_ID" --no-wait -p e2-demo-field-eng
```

Jobs cancel help explicitly says cancellation is asynchronous. After cancellation/timeout,
collect all task terminal records and separately verified allocation-release/accounting evidence
before proceeding. Never use --all or cancel other jobs. Preserve native submission/status/cancel
JSON, attempts, setup/execution/cleanup/termination times and logs under the same managed MLflow
run's prefix via MlflowClient.log_artifacts with existing OAuth authentication. Settle actual
allocated GPU intervals through confirmed release, or label job-wall×GPUs as an incomplete proxy
when authoritative accounting is unavailable. No billing query/warehouse/job was started here.

## Local checks

Only small mocked/static tests are used: frozen-source rejection, two-phase arguments, six fake
smoke fits, five fake timing fits with outer row/label sentinels, persistent failure/completion
handling, smoke receipt gating and imported-versus-metadata guards. No model/prior/tree fit or
download is part of those checks. GPU timing/memory, candidate gains and Elo remain unmeasured.

## Future automation: bind the actual smoke model witness

B's review found that cdc798f checked the smoke completion header but did not bind its recorded
actual tensor/borders state to the timing model. This is a future-source correction; the submitted
`/private/tmp/rank1-inference-ready/package` and execution evidence remain unchanged. There is no
evidence that the real loaded weights changed.

New completions bind the actual `model.json` bytes with `model_sha256`. `require_smoke` creates
the download directory (required by MLflow2.22), downloads complete.json and the corresponding
model.json from that smoke run, checks the artifact hash and validates/returns the model witness.
Timing persists that verified witness and compares its loaded tensor+borders digest, canonical
model type, complete normalized config, effective inference, member/split seeds and source hashes
**before any estimator fit**. Missing/mismatched/legacy witness data fail closed with an error;
there is no fallback to a URI/config-only check. Main-process runtime/import paths remain separate
evidence and are not cross-job equality requirements. Six/five fits and all partition/scoring/
selection behavior are unchanged.

Root reports smoke native258395283738999 / MLflowd683fcef4cc74f2da9629fbab3c5c383 succeeded,
with tensor+borders digest dcf7d8035e54a5301dba87e5daaccb2ea8a74b13. The first timing attempt
616953759033894 failed before model loading/fits because the download directory was missing.
Root's corrected timing submission238372171825149 uses a separately manifested operator overlay
that creates the directory and enforces the pinned smoke identity before fits; root also owns
the subsequent receipt comparison and outcome report. This source fix neither operates those
jobs nor retroactively changes their package/receipts. Future automation rejects the original
witness-less smoke completion normally. No new package export, upload, run, fit or GPU use is
part of this correction, and it introduces no new approval or lifecycle-research step.
