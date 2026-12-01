# Rank 1: 평가 정렬과 고정 가중치 추론

2026-12-01. **신규 GPU 사용 0 H100-h, 추가 Elo 미측정.** v1.2는 같은 816개 split에서 Causilo 1.5에 152승·664패, 데이터셋 평균 오류로는 6승·45패다. 오류비의 데이터셋 균등 기하평균은 **1.05627** (dataset bootstrap 95%: 1.02403–1.10166)이다. 추론 후보의 개선은 아직 측정하지 않았다. 이 PR은 공식 1위 달성을 주장하거나 새 GPU 실행을 승인하지 않는다.

## 근거와 비교 단위

- checkout의 README, training README, v2 회고(Summary / Rules for the next plan), v2 결과, 모델 및 recipe를 확인했다. 이 checkout 및 상위 경로에 적용할 AGENTS.md / CLAUDE.md는 없었다. [#57](https://github.com/Aiden-Jeon/tabsil/pull/57), [#58](https://github.com/Aiden-Jeon/tabsil/pull/58), 로컬 ref의 [#54](https://github.com/Aiden-Jeon/tabsil/pull/54) 계획/`gap_report.py`, [#55](https://github.com/Aiden-Jeon/tabsil/pull/55) 결과, supervisor ref의 gap audit / stopped / control500 기록은 `git show`로 읽었다. 다른 checkout을 수정하거나 증거 디렉터리를 merge하지 않았다.
- Space: [`24383f9b5c3217cef64f1194fefb14e1a268815d`](https://huggingface.co/spaces/TabArena/leaderboard/tree/24383f9b5c3217cef64f1194fefb14e1a268815d). `entrants_models / imputation_yes / tasks_all / datasets_all`, **114개 기존 참가 행**. 전체와 Lite를 별도 파일로 보관한다. Causilo 1.5(default)는 전체 **2026**, Lite **2137** Elo로 각각 1위다. Kumo 1위였던 README 그림을 기준으로 쓰지 않았다.
- v1.2: Hub [`764735f3ab8c366be3f0ed445b0b6aa6ff63f397`](https://huggingface.co/aiden-jeon/tabsil/tree/764735f3ab8c366be3f0ed445b0b6aa6ff63f397), `v1.2` tag. 전체 원본 run `fd8a85ffc1dc4fb3af38094bb11221e2`, Lite 원본 run `1772c7aa917e4e269acf09b2529daf64`. 기존 MLflow artifact를 OAuth 경로로 읽었다. 전체 run의 fold 0을 옛 Lite run 대신 사용하지 않았다. supervisor의 control500/Lite1813.5는 #14 계열이므로 이 기준선에 섞지 않았다.
- Causilo: [공개 원정밀도 816행 parquet](https://data.tabarena.ai/cache/artifacts/tabarena-2026-11-26/methods/Causilo-1.5/results/model_results.parquet). 모든 split의 dataset/fold/problem_type/metric을 검증했고, 전체 평균 51개와 Lite fold 0의 51개 모두 고정 Space 표시값의 반올림 범위 안에 든다. 원본 SHA-256은 `2cf02070ac8e226006dd01088991649b5b807812b5603fd250efb07079938105`.
- [manifest](../scripts/rank1_eval/evidence/manifest.json)에 원본 URL/URI·크기·해시와 축약 CSV 해시가 있다. 대용량 pages.sqlite와 모델 가중치는 커밋하지 않았다. [research receipts](../scripts/rank1_eval/evidence/research_sources.json)는 별도 공개 자료의 고정 revision/해시다.

**점수 정렬과 실행 프로토콜의 동일성은 구분한다.** binary는 `1 − ROC AUC`, multiclass는 log loss, regression은 RMSE다. v1.2는 8-member numeric-cycle/counts/temperature 1의 split당 1회 fit이다. 기존 harness 비교군은 98개로, 위 공개 pool에서 Causilo 1.5·LimiX-2-1016·Seldon·Lattice·Seldon-Mini·Inpriora·TabAbax가 빠진다. 따라서 **1827과 2026을 빼서 공식 Elo 격차라고 하지 않는다.** 입력 행 자체의 해시는 과거 score artifact에 없어 새롭게 동일하다고 검증하지 않았다.

공식 TabArena registry는 [`8e55fb9f…`](https://github.com/autogluon/tabarena/tree/8e55fb9fd20f0ba453a7f4318c763911ec13d019)에 고정했다. `validation_protocol="8x1"`과 실제 예측 bag 수는 같은 뜻이 아니다. [TabSil adapter](https://github.com/autogluon/tabarena/blob/8e55fb9fd20f0ba453a7f4318c763911ec13d019/packages/tabarena/src/tabarena/models/tabsil/model.py)는 `refit_folds=True`, `vary_seed_across_folds=False`를 선언하고 전체 train refit을 예측에 쓴다. 과거 entry는 tabsil 0.1.0/v1 고정 snapshot이다. [#753](https://github.com/autogluon/tabarena/pull/753)의 "8-fold bagging"이라는 요약만으로 테스트 예측이 8개 context의 평균이라고 가정하지 않는다. v1.2를 현재 공식 adapter로 재실행한 결과는 없다.

### Causilo 설명과 실제 고정 코드

[블로그](https://nums.world/blog/causilo-1-5/)의 2033 Elo/E8 주장은 이번 고정 보드의 2026과 다르다. [arXiv:2609.22866v1](https://arxiv.org/html/2609.22866v1)은 2026-09-19의 원 Causilo 보고서이며, §2.4는 네 수치 변환·feature permutation·평균 logits를 설명한다. 이것을 1.5의 실제 설정이라고 옮기지 않았다.

[현재 README](https://github.com/nums-ai/causilo/tree/9507adc1a700b8f39a80355f7e18be3eb232b85c)와 [Hub card](https://huggingface.co/nums-ai/causilo-1.5/blob/c2109e225b6cad0e827acf2e454c82fc550f5e7e/README.md)는 1.5.1의 TabArena 평가가 pending이라고 쓴다. 한편 위 **고정 TabArena registry의 `causilo/info.py:96`은 출품을 classification 1.5.1/E4, regression 1.5.0/E8로 기록**한다. 두 설명을 하나의 버전으로 단정하지 않았다. 비교 대상의 정체성은 검산된 hosted scores로 고정한다. 공개 코드의 `model_selection.py`는 두 버전 모두 Hub weights [`4ca2275b…`](https://huggingface.co/nums-ai/causilo-1.5/tree/4ca2275bae85014a19422e8c18fcf8f24c5c14e1)를 가리킨다. 코드상 pin이 과거 worker의 실제 로드 해시를 대신하지는 않는다.

추론 가설의 근거로 읽은 것은 [v1.5.0 고정 코드](https://github.com/nums-ai/causilo/tree/d06b19e304e09ae94f672f3131f42cf3b7a15515)의 `data/ensemble.py`와 `execution/outputs.py`다. feature 부호 균형과 회귀 절사 집계가 구현되어 있다. 해당 요소가 Causilo의 우위를 만들었다는 ablation 근거는 확보하지 못했다. 이 PR의 구현은 TabSil의 현재 전처리에 맞춘 독립 구현이며 Causilo 가중치를 사용하지 않는다.

## 기존 점수에서 확인한 범위

오류비 `G`는 **각 데이터셋 안에서 split 오류를 평균한 뒤** v1.2/Causilo 비율을 구하고 데이터셋끼리 기하평균한다. CI는 데이터셋 10,000회 paired bootstrap(seed 20261201)이며 미래 데이터에 대한 성능 보장이 아니다. 오류 floor는 1e-6이고 실제 적용된 데이터셋은 0개다.

| 전체 816 | split 승 / 패 | 데이터셋 평균 승 / 패 | G |
|---|---:|---:|---:|
| 전체 | 152 / 664 | 6 / 45 | 1.05627 |
| 이진 | 93 / 345 | 6 / 24 | 1.07495 |
| 다중 분류 | 29 / 127 | 0 / 8 | 1.02761 |
| 회귀 | 30 / 192 | 0 / 13 | 1.03171 |

**양쪽 모두 816/816 관측, 실패/대치/누락 0.** Lite는 별도로 5승·46패, G=1.04455다. [전체 dataset pairs](../scripts/rank1_eval/results/paired_all.csv), [Lite pairs](../scripts/rank1_eval/results/paired_lite.csv), [기계 판독 summary](../scripts/rank1_eval/results/summary.json).

공개 pool 114개 모두와의 [전체 dataset-mean 비교](../scripts/rank1_eval/results/pool_all.csv)도 작성했다. 예를 들어 Causilo 6승/45패, LimiX-2-1016 8/43, Kumo-L 8/43, Kumo-M 18/33, Seldon 13/38, TabPFN-3.5 22/29다. 이는 **평균 오류 간 승패**이며 816개 split 승패나 공식 순위가 아니다. G가 좋아도 상대 승수가 적을 수 있다(TabPFN-3.5 대비 G≈0.9962지만 22승/29패).

공개 explorer에는 114×51=5,814칸 중 **215칸이 없다**. 표시 오류는 유효숫자 6자리이고 부분 split 실패는 평균 하나로 복구할 수 없다. 각 비교의 관측/누락 수, 공개 imputed %, 반올림 겹침, floor 수를 CSV에 남겼다. **전체 표의 누락 평균을 RF로 채워 816개 결과를 만든 것처럼 취급하지 않는다.** 원정밀도 Causilo 외 참가자들의 전체 per-split export는 이번 세션에서 확보하지 않았다.

Lite에서는 한 데이터셋이 split 하나이므로 215개 누락 칸에 같은 split의 RF 표시 구간을 대입할 수 있다. PR #54의 decoder를 재사용하고 **반올림 구간 및 후보가 기존 참가자에게 주는 승점까지** 반영했다. 기존 114개 순위 모두 재구성 구간 안에 든다. 기존 entry를 유지하고 v1.2를 넣으면 순위 구간은 **6–6/115**다. Elo는 새로 계산하지 않았다. 같은 113개 상대(Causilo 자신 제외)에 대한 총승점은 v1.2 **5187–5190**, Causilo **5570**으로, 최소 **380승점**(전체 5,763대결의 6.59%p) 차이다. 특정 데이터셋 처방이나 기대 효과가 아닌 고정 Lite 표의 진단이다.

회귀 13개에서 모두 이기는 불가능할 만큼 유리한 oracle을 넣어도 Lite **5–5위**다. 따라서 회귀 전용 개선만으로 전체 1위를 계획할 근거가 없다. 이 상한을 전체 816개 순위로 옮기지 않는다. 전체 공식 1위 판단에는 114개 원정밀도 split pool과 공식 실행이 필요하다.

## 두 후보와 대조군

대조군은 공개 v1.2와 현재 구조의 기본 **8개 멤버**다. 모델 파라미터를 업데이트하지 않는다.

| arm | 바꾸는 것 | 범위와 근거 | 비용/불확실성 |
|---|---|---|---|
| `mirror8` | 현재 전처리 뒤 수치 열의 부호를 참여 멤버 사이에서 균형 있게 반전. 범주 코드/one-hot/count/identifier 및 class/target 변환은 보존 | Fourier/ECDF 인코더의 방향 비대칭을 기존 8개 멤버로 평균할 가설. train/query에 같은 부호 적용 | forward 수·shape는 동일. 수치 전처리 O(8NF) 추가. 같은 가중치의 bias가 강하면 무효; 범주형만 있으면 control과 동일 |
| `trim8` | 회귀 멤버 평균 예측 8개를 원래 y 단위에서 query별 정렬하고 양끝 2개씩 제외 | outlier member 영향 감소 가설. **회귀 13개에만 적용**, 분류는 control | 추가 forward 없음, 정렬 O(8 log 8). 유용한 극단 예측도 버릴 수 있음. Causilo의 quantile 절사와 동일하지 않음 |

`trim8`의 `predict_distribution`/`predict_full`은 명시적으로 거부한다. 절사 점예측을 기본 mixture 분포의 평균이라고 보고하지 않는다. 구현은 [inference.py](../scripts/rank1_eval/inference.py), 접점은 `eval.py --rank1-inference`. 기본 `control`은 기존 캐시와 설정을 유지하고 후보 캐시에는 arm/version을 넣는다. shard 명령에도 flag가 전달된다.

기존 음성 결과와의 차이: 2,048→4,096 문맥 확대를 반복하지 않으며 멤버 수/문맥 길이를 늘리지 않는다. 기존 8-member 산술/기하 확률 혼합의 다중분류 악화(0.461474→0.462958)와 달리 `mirror8`은 **모델 입력 view**, `trim8`은 **회귀 point aggregation**을 바꾼다. 단순 온도 calibration은 단일 binary score의 순위를 바꾸지 못하고 회귀에도 닿지 않아 이번 후보에서 제외했다. 기존 checkpoint/seed ensemble은 상보성 원예측이 없고 추가 추론 비용이 들어 우선하지 않았다. real_tables 재학습, masked-feature, 다른 세션의 500K continuation은 재개하지 않는다.

## 선택과 최종 평가를 분리하는 실행 순서

1. 개발셋은 기존 `dev`의 48개 테이블로 고정한다. `amlb.DEV_SUITE` / `TABARENA_OVERLAP`의 9개 제외를 유지한다. 각 OpenML task의 **outer fold 0 train 행만** 별도 parquet으로 내보내고 outer test는 보류한다. 그 파일에서 `validate.py`가 고정 seed의 80/20 train-only validation을 만든다. 같은 행/seed/weights로 세 arm을 비교한다. 클래스가 양쪽에 없거나 fit/predict가 실패하면 실패로 남기고 해당 실행을 선택에 쓰지 않는다. validation label은 멤버 fit에 전달되지 않는다.
2. 각 데이터셋 오류를 먼저 평균하고 paired bootstrap/leave-one-dataset-out으로 비교한다. `mirror8`의 진행 조건은 개발 전체 G의 95% 상한<1, 분류/회귀 각각 G<1, 모든 leave-one-out G<1, 실패/대치 0이다. `trim8`은 회귀에서 같은 조건과 분류 동일성이 필요하며 회귀 보완 후보로만 판단한다. 둘 다 통과하면 **별도 보류한 dev outer fold 0**에서 한 번 확인하고, 전체 G가 작은 단일 arm을 선택한다. 통과하지 못하면 control 유지. 조합 후보는 만들지 않는다.
3. 선택 결과·weight hash·arm/version·멤버 seed를 잠근 후 Lite를 중간 검증, 전체 816을 최종 검증으로 한 번씩 실행한다. Lite/전체 오류로 후보/부호 seed/절사율/혼합비/중단 시점을 다시 고르지 않는다. 데이터셋별 정책은 없다. 이미 관측된 v1.2/공개 점수는 격차 진단에만 썼다.
4. 최종은 공식 adapter의 전체 train refit/validation 설정까지 맞춘 결과와 전체 원정밀도 pool로 집계한다. 기존 harness 결과나 이 PR의 Lite 삽입 순위를 공식 출품으로 보고하지 않는다. 공식 제출·배포는 별도 승인 대상이다.

효과 크기와 설계 분해능(MDE)은 **미측정**이다. tiny random CPU 결과로 이를 추정하지 않는다. GPU 본실험은 현재 권고/승인하지 않았으며, timing 뒤 비용과 식별 가능한 효과를 함께 검토해야 한다. 미세한 개발 개선만으로 1위 도달을 주장하지 않는다.

## CPU 재현

루트에서 `P`는 numpy/pandas/scipy/torch/scikit-learn/pytest/ruff를 갖춘 Python이다. 공개 원본 재취득과 parquet 입력에는 pyarrow, `--dev-task`에는 openml, 기존 run 다운로드에는 mlflow-skinny와 해당 workspace 읽기 권한이 추가로 필요하다. 검증 환경은 Python 3.14.2 / torch 2.11.0, numpy 2.5.3, pandas 3.0.6이다. 기존 `uv.lock`의 작업 전 변경은 포함하지 않았다.

```sh
P=.venv/bin/python
export PYTHONPATH=src:training/src:training/scripts
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
$P -m rank1_eval.audit --evidence training/scripts/rank1_eval/evidence --out-dir /tmp/rank1-audit
$P -m rank1_eval.smoke --out /tmp/rank1-cpu-smoke.json
$P -m pytest training/tests/test_rank1_eval.py tests/test_ensemble.py tests/test_recipe.py \
  training/tests/test_paired_report.py training/tests/test_eval_benchmark.py \
  training/tests/test_subsample_eval.py -q
.venv/bin/ruff check training/scripts/rank1_eval training/scripts/eval.py training/tests/test_rank1_eval.py

# 고정 dev task에서 outer fold 0 train만 추출하고, 그 안에서 80/20 검증한다.
$P -m rank1_eval.validate --dev-task 359958 \
  --model hf://aiden-jeon/tabsil@764735f3ab8c366be3f0ed445b0b6aa6ff63f397 \
  --device cpu --out-dir /tmp/rank1-validation/pc4
# 또는 train-only parquet. 원래 train 행만 있어야 한다. 테스트 테이블을 주지 않는다.
$P -m rank1_eval.validate --train-table /tmp/dev-train/pc4.parquet --target target \
  --problem-type binary --model hf://aiden-jeon/tabsil@764735f3ab8c366be3f0ed445b0b6aa6ff63f397 \
  --device cpu --out-dir /tmp/rank1-validation/pc4
```

`validate`는 같은 분할로 만든 control/mirror8/trim8 CSV와 행 인덱스·입력·가중치 해시를 기록한다. 분할 seed는 20261201, 멤버 seed는 최종 harness와 같은 0이다. `--dev-task`는 고정 48개 외의 task를 거부한다. 48개 결과를 arm별로 합친 뒤 기존 `paired_report.py --a control.csv --b mirror8.csv`를 사용한다. 자동 승격은 없다.

고정 원본을 새 cache에서 다시 가져오는 명령(기존 인증 사용, GPU 불사용):

```sh
DATABRICKS_CONFIG_PROFILE=e2-demo-field-eng MLFLOW_TRACKING_URI=databricks \
  $P -m rank1_eval.acquire --cache-dir /tmp/rank1-public --out-dir /tmp/rank1-evidence --mlflow
$P -m rank1_eval.audit --evidence /tmp/rank1-evidence --out-dir /tmp/rank1-rebuilt
# 이미 받아 둔 full/와 lite/ artifact 폴더가 있으면 --mlflow 대신:
# --artifacts-dir /tmp/rank1-artifacts --offline (공개 원본 cache도 필요)
```

전체 pool의 부족한 원점수는 [고정 upstream export 스크립트](https://github.com/autogluon/tabarena/blob/8e55fb9fd20f0ba453a7f4318c763911ec13d019/examples/plots/run_export_results_per_split.py)로 확보할 수 있다. 별도 `/tmp` clone을 해당 SHA에 checkout하고 upstream 의존성을 설치한 뒤 `python examples/plots/run_export_results_per_split.py`를 실행한다. 저장된 모델 결과를 집계하는 CPU 작업이며 모델 평가 명령이 아니다. export의 method 이름/pool/816개 키/imputed flag를 이 PR의 고정 CSV와 대조하기 전에는 순위를 확정하지 않는다. 다운로드 크기와 실행 시간은 미측정이다.

## 준비한 GPU package와 비용

[gpu.yaml](../scripts/rank1_eval/gpu.yaml)은 제출하지 않았다. 기본은 **1 H100·10분 timeout·retry 0**에서 실제 고정 v1.2 가중치로 128×12 합성 입력의 여섯 fit/predict(3 arms×2 tasks)를 확인한다. CPU tiny smoke는 [receipt](../scripts/rank1_eval/results/cpu_smoke.json)에 있으며 GPU나 큰 테이블 속도의 근거가 아니다. GPU kernel/큰 문맥 메모리/성능은 미측정이다.

아래는 **추가 승인 후 실행할 명령**이다. `PROFILE`과 `MLFLOW_EXPERIMENT_DIR`는 이 프로젝트에서 승인받은 workspace 값이다.

```sh
databricks air run -p "$PROFILE" -f training/scripts/rank1_eval/gpu.yaml \
  --override mlflow_experiment_directory="$MLFLOW_EXPERIMENT_DIR"

# smoke 통과 후 실제 dev 2개 테이블 timing. 전환 자체가 후속 실행 승인이다.
databricks air run -p "$PROFILE" -f training/scripts/rank1_eval/gpu.yaml \
  --override mlflow_experiment_directory="$MLFLOW_EXPERIMENT_DIR" \
  --override env_variables.TABSIL_MODE=evaluate --override timeout_minutes=30

# timing과 개발 선택을 통과한 단일 arm의 최종 816 harness 실행 예시.
# 사전에 고정한 arm 값을 사용한다. 모든 데이터셋을 실행하므로 부분 --datasets는 없다.
databricks air run -p "$PROFILE" -f training/scripts/rank1_eval/gpu.yaml \
  --override mlflow_experiment_directory="$MLFLOW_EXPERIMENT_DIR" \
  --override env_variables.TABSIL_MODE=evaluate --override env_variables.TABSIL_ARM="$LOCKED_ARM" \
  --override env_variables.TABSIL_SUITE=tabarena \
  --override 'env_variables.TABSIL_EVAL_ARGS=--heartbeat-minutes 1' \
  --override compute.accelerator_type=GPU_8xH100 --override compute.num_accelerators=8 \
  --override env_variables.TABSIL_SHARDS=8 --override timeout_minutes=30
# Lite 중간 검증은 TABSIL_SUITE=tabarena-lite; 개발 outer 확인은 dev, EVAL_ARGS='--folds 1'.
```

| 단계 | 측정/예산 산식 | 현재 상태 |
|---|---|---|
| 이번 조사·CPU 검증 | GPU 0 | 완료 |
| 실제 가중치 GPU smoke | `1 × job_wall_s / 3600`; 10분 timeout 상한 **1/6 H100-h** | 미실행, 별도 승인 필요 |
| dev 2개 timing (arm별 control/mirror8/trim8) | 각 `1 × job_wall_s / 3600`; 한 job 30분 상한 0.5, 세 arm이면 **1.5 H100-h 상한** | 미실행; YAML의 ARM을 각각 바꿔 별도 실행 |
| train-only 48개 선택 + dev outer 확인 | `Σ_gpu job_wall_s / 3600`; 단일 GPU는 startup + `Σ_dataset Σ_arm (fit_s+predict_s)`로 사전 산정 | 실제 데이터/가중치 시간 미측정. timing 뒤 별도 cap 필요 |
| control + 잠근 후보, Lite + 전체 | `Σ_jobs GPUs × job_wall_s / 3600` | #58의 전체 1회 약 1.7 H100-h는 과거 참고치. 이번 코드/하드웨어의 견적이 아님. 8 GPU×30분이면 job당 상한 **4 H100-h**, 두 arm의 전체만 최대8 |

10분·30분은 실행 예산 상한이지 완료 시간 추정이 아니다. 원격 job startup/다운로드/실패도 비용에 포함하고 timeout 시 점수를 대치해 통과시키지 않는다. 실제 workload에 재는 timing 전에는 48개 선택 또는 전체 평가 예산을 확정하지 않는다. 신규 GPU 승인 범위는 계속 **0 H100-h**다.

## 검증과 충돌 지점

CPU: 후보 입력 불변성(범주/카운트/identifier), 숫자 부호 균형·feature subset, many-class 복원, cached/joint 및 query batch 동등성, 회귀 절사 수식/단위/추가 forward 없음, train-only 분할과 label 전달 경계, 누락/중복/metric/NaN/대치 상태, 후보 삽입의 양쪽 승점, 증거 재집계를 검증했다. 기존 관련 테스트와 함께 **102 passed, 2 skipped**(CUDA 전용), lint 통과. 가중치 성능·GPU 속도·추가 Elo 검증은 아니다.

공용 변경은 `training/scripts/eval.py`의 opt-in CLI/factory/cache metadata에 한정한다. `src/tabsil`, release defaults/weights, training 진입점은 그대로다. B/C 작업이 같은 factory를 수정하면 이 작은 접점만 조정하면 된다. 다른 worktree·예산·원격 학습 job은 변경하지 않았다.
