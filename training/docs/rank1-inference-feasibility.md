# Fixed-weight inference: feasibility and inner48 execution

The initial preparation at cdc798f had GPU authorization **0 H100-h** and submitted neither job.
Root subsequently received bounded smoke/timing authorization and completed the execution below.
The preparation record is historical; the later reusable-source correction was not GPU-executed.
Scientific baseline is f9b2a4c. The two-job execution below includes no inner48, outer confirmation,
Lite, full816, training, architecture combination, recipe selection or performance claim.
The separately authorized completed inner48 selection is recorded at the end: keep control.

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

## Execution addendum: 2026-12-01

Root independently verified the successful pair's native SUCCESS/attempt0, finite outputs,
matching loaded model identities and actual train-only data checks. The author performed no new
job, fit or download for this documentation update. The compact [execution receipt](results/rank1-inference-feasibility-20261201/execution-summary.json)
records exact hashes, persistent artifact references, imported versions and all four attempts.

| Attempt | Native parent / task | Result | Fits |
|---|---|---|---:|
| smoke | [258395283738999](https://e2-demo-field-eng.cloud.databricks.com/?o=1444828305810485#job/905827557781994/run/258395283738999) / 356416982311361 | SUCCESS |6|
| first timing | [616953759033894](https://e2-demo-field-eng.cloud.databricks.com/?o=1444828305810485#job/637473796334613/run/616953759033894) / 87583800003591 | FAILED: MLflow download destination absent, before model load |0|
| timing-op1 | [238372171825149](https://e2-demo-field-eng.cloud.databricks.com/?o=1444828305810485#job/706064178672460/run/238372171825149) / 222428628377187 | FAILED: OpenML split acquisition, after identity check and before fits |0|
| timing-op2 | [132907799899670](https://e2-demo-field-eng.cloud.databricks.com/?o=1444828305810485#job/762622750072798/run/132907799899670) / 699026995940624 | SUCCESS, six output rows |5|

All four attempts are terminal, each attempt0. The timing corrections were deliberate operator
resubmissions; native automatic retries remained0. Successful MLflow runs are
[smoke d683fcef4cc74f2da9629fbab3c5c383](https://e2-demo-field-eng.cloud.databricks.com/ml/experiments/634945255951077/runs/d683fcef4cc74f2da9629fbab3c5c383)
and [timing 896191ded81d411d95222892a6e9a778](https://e2-demo-field-eng.cloud.databricks.com/ml/experiments/634945255951077/runs/896191ded81d411d95222892a6e9a778).
Their persistent prefix is `rank1-inference-feasibility/rank1-inf-cdc798f60ea9-20261201T103958Z/<smoke|timing>/`.

Executed scientific source is **cdc798f60ea9c4a19c7f9deb339e5a822001b6cc**, source SHA256
`e3396c040712c755039daed995859fbb791cb2df5b983b05be0ab77602068867`; frozen manifest SHA256
`d44d413708492b5d2bef5e56922f31ff33c8920f134b05556bc794d2935cd5b8`.
All85 original source/config files remained unchanged. Separate operator overlays created the
download destination, compared the pinned smoke witness with the timing model **before fits**,
then staged an isolated verified raw OpenML cache and checked actual training data before fits.
The reusable mkdir/witness fix **c4531644f1ba18749237d06ba25d90dcf8a5952e was not run**;
these runs do not validate that later source revision on GPU.

Both successful runs loaded Hub revision `764735f3ab8c366be3f0ed445b0b6aa6ff63f397`, with
tensor+borders SHA1 `dcf7d8035e54a5301dba87e5daaccb2ea8a74b13` (names/dtypes/shapes/bytes plus
borders, not a Hub-file checksum). Normalized model-config SHA256 is
`1e8eb438f3601a0b462669faa94fe777d41ba663826e821a42c3def41ce7e413`;
the smoke and timing `model.json` bytes have SHA256
`b2ad26c6854bf73367b7795050b684b6eaa849d5bc82f402a2e6cff1373b0d04`.
Member seed0, split seed20261201, eight members and the scientific gates are unchanged.
Main-process imports matched the pins below; actual Torch was2.11.0+cu130 on NVIDIA H10080GB HBM3.
This is main-process provenance, not proof about arbitrary child interpreters.

The cache manifest SHA256 is `5624ec5fd0354aa9f5fe37cfd720415fcdf273d4564139caf9dc2657bbc1ca93`.
Current task XML was byte-identical and current official parquet bytes/semantic rows matched.
Both live split endpoints returned a56-byte HTTP200 error body, so the split ARFFs retain
**conditional historical provenance**: no current split checksum/download receipt or historical
acquisition-client proof exists. Root accepted this only for bounded timing. It does not establish
official evaluation split equivalence. No historical pickle was read. The receipt preserves raw
file hashes, ordered fold0/inner index hashes and actual train-data hashes without data rows.
pc4 outer train/query1312/146 yielded inner1049/263; Moneyball1108/124 yielded886/222.
Outer query values/labels were not used in fit, predict or score.

| Successful phase | Native parent wall (s) | Native task execution (s) | Payload wall (s) |
|---|---:|---:|---:|
| smoke |152.904|152|85.331203|
| timing-op2 |102.332|101|33.711465|

| Fixed-order timing, fit+predict seconds | control | mirror8 | trim8 |
|---|---:|---:|---:|
| pc4 |4.739682|0.919090|0 (control reused, zero new fits)|
| Moneyball |0.680989|0.324543|0.519125|

These are single fixed-order observations including CUDA synchronization, not repeated randomized
performance evidence. pc4 control may include warmup. Classification trim8's0 is result reuse,
**not zero-cost deployed inference**. This two-job checkpoint selected no arm and established no
accuracy/Elo gain, dev48/full runtime extrapolation or peak-memory conclusion. Inner48 subsequently
completed below; outer confirmation and Lite/full final remain unexecuted. Native elapsed seconds
are not billed H100 usage. The original
10/30min windows'0.666667H100-h arithmetic excludes startup/shutdown and does not account for the
failed attempts. Billing was not measured; the user waived further lifecycle/billing research.
This addendum authorizes no further execution.

## Freeze and destinations

`rank1_eval.prepare_feasibility` exports **committed HEAD**, rather than the working tree, into
a fresh local package. It copies source/config only; excludes raw evidence, scores, weights,
caches, credentials and uv.lock; writes file SHA256s, source/plan hashes, exact commit, unique
package ID, two YAMLs and idempotency tokens. It never uploads or submits anything. A later
package must use a fresh output directory. Verify its manifest before any authorized submission.
The export command below is historical; the existing submitted directory is immutable.

```sh
PYTHONPATH=src:training/src:training/scripts .venv/bin/python \
  -m rank1_eval.prepare_feasibility --out /private/tmp/rank1-inference-ready/package
```

`feasibility-plan.json` pins Hub revision764735f3ab8c366be3f0ed445b0b6aa6ff63f397,
the full model/inference config, seed20261201 for smoke/split and member seed0. The small public
config JSON was read at that immutable revision (SHA2560b8d2571eafd8318fae0cb90cde0ad057946fabb619333bd98cc589288b749ea);
the initial preparation downloaded no weights. The later execution recorded the actual
tensor/borders hash before fits, with its scope distinguished from a Hub-file byte hash.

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
payload completion marker requires native SUCCESS/attempt0; neither marker measures billed usage.

## Runtime contract and pins

The two YAMLs use AI-v6 and the same explicit package pins from the plan: numpy2.4.6,
pandas3.0.6, scipy1.17.1, scikit-learn1.9.1, openml0.15.1, safetensors0.8.0,
huggingface-hub2.2.0 and mlflow-skinny2.22.0. They satisfy current source lower bounds. Numeric
pins first had a Python3.12 import witness from the separately reviewed serverless CPU environment.
The successful pair now provides a main-process witness for this particular GPU/runtime combination,
not blanket compatibility with other environments. Hub/safetensors pins came from the committed
project lock; the MLflow API used is supported by2.22.0. Resolved runtime metadata is retained in
the persistent receipts; this document does not claim every transitive dependency was pinned.
Torch stays the AI-v6 CUDA build; require version prefix2.11.0 and exactly one visible H100.

`runtime-main.json` records imported module versions and files, distinct distribution metadata,
Python/executable/path and CUDA/device facts. Imported versions must match the plan before model
IO. This captures the payload main process, not arbitrary worker/historical interpreters. The
receipt also records command, source/plan hashes, model/config/inference/tensor-borders identities,
MLflow/native IDs when available, per-fit counts, finite-output checks and payload wall interval.
Do not confuse that interval with native setup/execution/cleanup/termination or billed GPU time.

## Historical preparation commands and native windows

The immutable package contains the original source and both configs. These are the archived
preparation templates, not commands to resubmit. Root's timing used separately manifested operator
overlays as recorded above; the original template alone does not reproduce the successful run.

```sh
databricks air run -p e2-demo-field-eng \
  -f /private/tmp/rank1-inference-ready/package/smoke.yaml -o json
# Historical timing template, after smoke payload/native success and reviewed artifacts:
# SMOKE_MLFLOW_RUN_ID is that observed smoke run's actual MLflow ID, not its native run ID.
databricks air run -p e2-demo-field-eng \
  -f /private/tmp/rank1-inference-ready/package/timing.yaml \
  --override env_variables.TABSIL_SMOKE_RUN_ID="$SMOKE_MLFLOW_RUN_ID" -o json
```

The original configs set max_retries0 (the native CLI defaults to3 if omitted), unique per-phase
idempotency tokens and no watch/repair/resume loop. Explicit timing corrections are recorded above.
AIR CLI1.19.0 help states timeout_minutes is a
wall-clock limit; the package sets10/30. `(10+30)/60=0.666667 H100-h` is **window arithmetic only**,
excluding allocation startup/shutdown. The observed elapsed times are recorded above; neither
those clocks nor this arithmetic establish a hard billing ceiling or actual billed cost.

The original preparation flagged unknown allocation/billing termination semantics. The user later
waived further lifecycle/billing research and authorized the bounded execution. This is a historical
uncertainty, not a pending execution blocker or a new approval requirement. Native SUCCESS/driver
exit are not presented as allocation-accounting evidence. No signal/process-kill workaround or
new watcher was added.

Scoped future status/log/cancel commands (IDs must come from these submissions only):

```sh
databricks air get "$JOB_RUN_ID" -p e2-demo-field-eng -o json
databricks jobs get-run "$JOB_RUN_ID" -p e2-demo-field-eng -o json
databricks air logs "$JOB_RUN_ID" --retry 0 --download-to "$NATIVE_RECEIPT_DIR" -p e2-demo-field-eng
databricks air cancel "$JOB_RUN_ID" -p e2-demo-field-eng
# Alternative native Jobs cancellation; asynchronous request, not proof of resource release:
databricks jobs cancel-run "$JOB_RUN_ID" --no-wait -p e2-demo-field-eng
```

Jobs cancel help says cancellation is asynchronous; the command is not proof of resource release.
Never use --all or cancel other jobs. The archived native submission/status JSON, attempts and
logs remain with the execution evidence. Billing/accounting was not measured or researched further.

## Local checks

Only small mocked/static tests are used: frozen-source rejection, two-phase arguments, six fake
smoke fits, five fake timing fits with outer row/label sentinels, persistent failure/completion
handling, smoke receipt gating and imported-versus-metadata guards. No model/prior/tree fit or
download was part of those author checks. The bounded GPU observations are reported above;
general performance, peak memory, candidate gains and Elo remain unestablished. This documentation
update used only small receipt/JSON/hash/whitespace checks and did not repeat passing suites.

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

The addendum records root's two failed timing attempts and successful final corrected timing.
The reusable fix at c4531644 was CPU mock-checked only; it neither operated those jobs nor
retroactively changed their package/receipts. Future automation rejects the original witness-less
smoke completion normally. No new package export, upload, run, fit or GPU use was part of that
author correction or this documentation update.

## Dev48 inner execution: 2026-12-02 KST

After the user's **"진행해"**, root completed the fixed inner48 selection and unchanged freeze.
**48 tasks,121 actual estimator fits,144 finite rows; lock control (`keep_control`).** Neither
candidate passed. This is valid scientific completion; no candidate is adopted. All evaluation
used fixed80/20 partitions inside outer fold0 training rows; outer query values/labels were not
scored. There was no task exclusion, new row cap, seed/gate change or candidate-based early stop.
Full-precision gate values and artifact hashes are in the compact [inner execution receipt](results/rank1-dev48-inner-20261201/execution-summary.json).

| arm | group | G | Bootstrap q0.975 | Worst leave-one-out G |
|---|---|---:|---:|---:|
| mirror8 | all48 |1.001041917|1.009629142|1.002087180|
| mirror8 | classification23 |1.001997461|1.020023550|1.004277532|
| mirror8 | regression25 |1.000163622|1.003871291|1.000617357|
| trim8 | all48 |1.000022335|1.001107126|1.000476158|
| trim8 | classification23 |1.000000000|1.000000000|1.000000000|
| trim8 | regression25 |1.000042884|1.001982553|1.000932689|

G is the paired candidate/control error-ratio geometric mean; smaller than1 favors the candidate.
Both overall G and bootstrap bounds exceed1, so both fail the prespecified gates. The original
2000 remote dataset-bootstrap draws/seed20261201 and1e-6 floor were unchanged; no task was floored.
Classification trim8 exactly reuses control (23 zero-new-fit rows), not zero-cost deployed inference.
No bootstrap or scientific arithmetic was rerun for documentation. Canonical lock SHA256:
`37d262c70940a7dfa497076e71a5066856b1d66689ff005ba94316bd55297363`.

| Inner submission | Native parent / task | Result / fits | Parent wall s | Task execution s | Payload wall s |
|---|---|---|---:|---:|---:|
| original | [91172206543733](https://e2-demo-field-eng.cloud.databricks.com/jobs/runs/91172206543733) / 631468386624035 | FAILED,attempt0 /0|132.539|131|27.935182|
| corrected | [734710486836005](https://e2-demo-field-eng.cloud.databricks.com/?o=1444828305810485#job/100384139858489/run/734710486836005) / 250445008952727 | SUCCESS,attempt0 /121|924.083|923|840.538556|

The original operator failed before its first input guard/fit: pinned OpenML wrote a disposable
split pickle during task acquisition, then encountered it again during fold lookup. The separately
reviewed correction matches C's successful full48 CPU raw-only mechanism: hide derivative existence,
deny pickle reads and restore all9 temporary patches before cloud/model I/O. Five tiny regression
cases covered that twice-read path and restoration. No scientific/data/policy change was made.
Both packages and the failure remain immutable; root made the deliberate corrected submission,
with one H100/AI-v6/60min/retry0 each. These clocks are not billed usage or repeated speed evidence.

Actual science stays cdc798f, all85 original files/preparation/plan and the same smoke tensors/config.
Original inner operator package manifest: `32eb99fe9dc20d104cc807b3904d4d6af60a70ae1e052b15f346566bbf719dda`.
Executed corrected operator: `rank1-dev48-cdc798f60ea9-20261201T145815Z-raw1`;
package/runtime/YAML SHA256 respectively:
`9c10496a27dcca96d3f098ffdf042027c2b0b82584efe79eb77e9fe71f3bd0d8`,
`9c3534b03766a69cc63b08ece6e8dbdb821862ca44b74f7953fd9f8f560246b1`,
`9f336f759210c3e8c553178ebf5cf18c66c727a5de42567512885c685973212f`.
The reusable c4531644 source fix was not the executed scientific source.

C's CPU preflight679645800305217/task457385534610806 passed at attempt0. Its215 raw files,
67,306,834 bytes, bind cache manifest `8769df7a75ec348efbe5853b7ec2bfdb752c0b4b92e89649ba4b965cd9648b3e`.
All48 actual training-data/ordered outer+inner index/column/dtype identities matched that witness.
Current task/data identity and96 parquet raw/semantic comparisons passed, but all48 live split
URLs failed. Historical split ARFF provenance remains conditional for development, not current
official split equivalence. No historical pickle was consumed. Eight members, split seed20261201,
member0 and actual main-process imported-version pins matched; arbitrary child paths are not proven.

Root verified native SUCCESS/attempt0 and all final receipts; B's accepted final review found no
remaining material discrepancy and closed the native/task/MLflow ID-binding P2. Actual MLflow:
[a15e6b1e13e34431af1e7f46633dcfeb](https://e2-demo-field-eng.cloud.databricks.com/ml/experiments/634945255951077/runs/a15e6b1e13e34431af1e7f46633dcfeb),
artifacts `runs:/a15e6b1e13e34431af1e7f46633dcfeb/rank1-inference-feasibility/rank1-inf-cdc798f60ea9-20261201T103958Z/inner/`.
No outer confirmation/final/Lite/full/training/architecture phase followed. This inner-only result
does not establish generalization, official rank or Elo improvement. The author performed only
small saved JSON/hash/doc checks for this update; commands, source, weights and policy are unchanged.
