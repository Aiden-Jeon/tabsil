# Rank 1: 평가 정렬과 고정 가중치 추론

2026-12-01 고정 점수 분석,2026-12-02(KST) 실행 갱신. **train-only dev48의 48 tasks·121 fits·144 finite 행과 freeze가 완료됐고, 두 후보 모두 gate 미통과로 control을 유지한다.** [최종 inner 결과](rank1-inference-feasibility.md#dev48-inner-execution-2026-12-02-kst)에 최초 pre-fit 실패와 수정도 남겼다. 초기 준비·CPU 수정의 GPU 사용은0이었고 실제 smoke/dev2/inner 실행은 root가 별도 승인 범위에서 수행했다. 추가 Elo와 일반화 개선은 미확인이다. 고정 v1.2/Causilo 비교는 동일816 split에서152승·664패, 데이터셋 평균6승·45패, 오류비의 데이터셋 균등 기하평균 **1.05627** (bootstrap95%:1.02403–1.10166)이다. 이 PR은 공식1위 달성이나 새 실행을 승인하지 않는다.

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

`trim8`의 `predict_distribution`/`predict_full`은 명시적으로 거부한다. 절사 점예측을 기본 mixture 분포의 평균이라고 보고하지 않는다. 구현은 [inference.py](../scripts/rank1_eval/inference.py), 접점은 `eval.py --rank1-inference`. control 계산/설정은 그대로고 후보 캐시에는 arm/version을 넣는다. shard 명령에도 flag가 전달된다. PR59 통합 시 기존 캐시의 일괄 무효화는 아래 통합 지점을 따른다.

기존 음성 결과와의 차이: 2,048→4,096 문맥 확대를 반복하지 않으며 멤버 수/문맥 길이를 늘리지 않는다. 기존 8-member 산술/기하 확률 혼합의 다중분류 악화(0.461474→0.462958)와 달리 `mirror8`은 **모델 입력 view**, `trim8`은 **회귀 point aggregation**을 바꾼다. 단순 온도 calibration은 단일 binary score의 순위를 바꾸지 못하고 회귀에도 닿지 않아 이번 후보에서 제외했다. 기존 checkpoint/seed ensemble은 상보성 원예측이 없고 추가 추론 비용이 들어 우선하지 않았다. real_tables 재학습, masked-feature, 다른 세션의 500K continuation은 재개하지 않는다.

## 선택 → 고정 → 확인 계약

독립 리뷰에서 미실행 준비 패키지의 P1 두 건을 확인했다. 옛 timing이 `eval.py --suite dev --folds 1`로 보류한 outer test를 채점했고, 옛 절차는 outer G로 arm을 다시 골랐다. **해당 GPU 경로를 실행하지 않았으므로 실제 후보 평가가 이미 오염됐다는 뜻은 아니다.** 아래는 두 결함을 수정한 절차다.

실행 진입점은 [run.py](../scripts/rank1_eval/run.py), 고정 규칙과 artifact 검사는 [protocol.py](../scripts/rank1_eval/protocol.py)다. `gpu.yaml`도 같은 runner만 호출한다. 범용 `evaluate` 분기, `TABSIL_ARM`, 자유로운 `TABSIL_EVAL_ARGS`는 제거했다.

| phase | 데이터와 실행 경로 | 결과/다음 조건 |
|---|---|---|
| `timing` | pc4(359958)/Moneyball(167210)의 **outer fold 0 train만** 추출하고, 그 안의 고정 80/20 분할에서 control/mirror8/trim8 fit·predict·score | `phase=timing_train_only`. 후보 선택에 사용 불가 |
| `inner` | 고정 `amlb.DEV_SUITE` 48개 모두에서 같은 train-only 경로. outer query 행·label은 사용하지 않음 | 48 tasks×3 arm 점수와 행/데이터/설정 hash. 실패·누락은 완료로 처리하지 않음 |
| `freeze` | **inner artifact만**으로 사전 규칙을 적용하고 후보 하나 선택 | `lock.json`. control이면 종료. 기존 lock 덮어쓰기 거부 |
| `confirm` | lock과 model/source/config/seed를 먼저 검증한 뒤, 처음으로 outer fold 0을 **control과 고정 후보만** 평가 | 사전 규칙의 `passed` 또는 `keep_control_no_alternative`. 다른 후보 입력 불가 |
| `final` | 같은 lock과 passed confirmation이 필요. control과 고정 후보를 별도 출력에서 한 번씩 실행 | suite는 `tabarena-lite`/`tabarena`만 허용. dev 우회·다른 arm·실패 confirmation 거부 |

분할 seed **20261201**, member seed **0**, 8 members다. 데이터셋별 error 비율을 쓰고 dataset bootstrap 2,000회/seed20261201, error floor1e-6 및 floor 대상도 기록한다. inner와 confirmation에 같은 gate를 적용한다.

- `mirror8`: 전체 G<1, 95% 상한<1, 모든 leave-one-dataset-out G<1, classification/regression 각각 G<1.
- `trim8`: 전체 G<1·95% 상한<1, regression G<1·95% 상한<1·모든 regression leave-one-out G<1, classification은 데이터셋마다 control과 동일.
- 공통: 전체 48개 같은 키, metric/problem type 일치, finite error, 실패/대치0. 클래스 부족이나 예외로 빠진 결과를 버리고 진행하지 않는다.
- 둘 다 inner gate를 통과하면 **inner 전체 G를 소수점 12자리로 반올림한 값이 작은 arm**을 선택한다. 동률은 **mirror8 → trim8** 순서다. 통과 후보가 없으면 control 유지. 조합·데이터셋별 정책은 만들지 않는다.

`lock.json`에는 arm, 위 policy, seed, weight+borders digest, model type/전체 config, 실제 inference 설정, 관련 source 파일 SHA-256, 48 task IDs, outer train/query·inner train/validation index hash, train 데이터 hash, inner score/receipt hash가 들어간다. outer query는 이때 행 ID만 검산하며 값/label을 평가하지 않는다. 봉인 hash 및 source/config/weight/seed 재검사는 파일 혼동과 의도하지 않은 변경을 탐지하며, 비밀키 서명에 의한 접근 통제는 아니다.

**outer는 선택에 사용하지 않는다.** 고정 후보의 pass/fail만 판정하고 실패하면 control을 유지한다. 같은 outer로 다른 후보 전환, 재시도, seed/가중치/threshold 변경을 하지 않는다. 다른 가설은 새 독립 실험과 별도 확인 데이터로 다룬다. 출력 디렉터리는 새 경로여야 하며, outer 최초 접근 전에 started marker를 쓴다. 자동 retry는0이고, 다른 출력 이름으로 수동 재관측하는 것도 coordinator의 실험 기록으로 금지한다.

Lite는 한 번의 중간 검증, 816은 최종 검증이다. 이 점수로 후보·seed·분할·중단 시점을 다시 고르지 않는다. 기존 공개 점수는 격차 진단에만 사용했다. 공식 순위에는 공식 adapter/전체 원정밀도 pool/공식 평가가 여전히 필요하다. 아래 inner 개발 결과는 control 유지이며, outer/공식 일반화 성능·MDE·추가 Elo는 미확인이다.

## 재현과 실행 위치

현재 로컬에서는 편집·정적 검사·작은 mock/sentinel 회귀 테스트만 한다. 큰 CPU 검증, 실제 전체 48개 평가, 전체 pool 집계, 큰 다운로드는 coordinator가 지정한 **e2-demo-field-eng / workspace1444828305810485의 Jobs serverless CPU**에서 수행한다. 기존 OAuth CLI를 쓰고 raw token은 읽지 않는다. 제출 시 `environment_key`+`environments`, cluster 필드 생략, 고정 source/의존성, retry0, task timeout과 전용 결과 경로를 기록한다. 선택 분리 수정(f9b2a4c)은 작은 테스트로 검증해 원격 job을 제출하지 않았다. 이후 root의 승인된 한정 GPU 실행은 아래 별도 기록과 구분한다.

로컬의 작은 검사(실제 모델 fit/download·pool 재집계 없음):

```sh
export PYTHONPATH=src:training/src:training/scripts
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
.venv/bin/python -m pytest training/tests/test_rank1_eval_protocol.py \
  training/tests/test_rank1_eval.py -k 'protocol or validation_labels or dev_validation_reads' \
  -q -p no:cacheprovider
.venv/bin/ruff check training/scripts/rank1_eval training/tests/test_rank1_eval_protocol.py \
  training/tests/test_rank1_eval.py training/scripts/eval.py
```

다음은 **승인된 원격 환경 안에서의 phase 명령 예시**이며, 지금 로컬/GPU에서 실행하라는 지시가 아니다. 모든 phase에서 source/의존성/weights를 고정한다. `R`은 run 전용 영속 결과 경로, `P`는 해당 환경의 Python이다. lock/confirmation은 다음 phase에 명시적으로 stage하며, 서로 다른 job 사이에 /tmp가 남아 있다고 가정하지 않는다.

```sh
MODEL=hf://aiden-jeon/tabsil@764735f3ab8c366be3f0ed445b0b6aa6ff63f397
$P -m rank1_eval.run --phase timing --model "$MODEL" --device cpu --out-dir "$R/timing"
$P -m rank1_eval.run --phase inner --model "$MODEL" --device cpu \
  --dev-tasks all --out-dir "$R/inner"
$P -m rank1_eval.run --phase freeze --inner-dir "$R/inner" --out-dir "$R/frozen"
# 여기서 lock을 검토한다. control이면 후속 실행하지 않는다.
$P -m rank1_eval.run --phase confirm --model "$MODEL" --device cpu \
  --lock "$R/frozen/lock.json" --out-dir "$R/confirmation"
# passed인 경우에만 실행한다. 실패를 다른 후보 점수로 구제하지 않는다.
$P -m rank1_eval.run --phase final --model "$MODEL" --device cpu --suite tabarena-lite \
  --lock "$R/frozen/lock.json" --confirmation "$R/confirmation/confirmation.json" \
  --out-dir "$R/final-lite"
# 최종816은 같은 계약으로 --suite tabarena, 별도 out-dir. 공식 protocol 확인도 필요하다.
```

기존 고정 자료의 재집계는 원격 CPU에서 `python -m rank1_eval.audit --evidence training/scripts/rank1_eval/evidence --out-dir <전용경로>`로 한다. 원본 재취득은 `rank1_eval.acquire --cache-dir <cache> --out-dir <evidence> --mlflow`와 기존 인증을 사용한다. 공개 페이지/raw hash와 full/Lite별 MLflow URI는 바꾸지 않았다. parquet에는 pyarrow, OpenML에는 openml, run 취득에는 mlflow-skinny/읽기 권한이 필요하다. 부족한 전체 pool의 816 raw export는 고정 upstream의 `examples/plots/run_export_results_per_split.py`로 원격 CPU에서 가져오고, pool/키/imputed를 확인하기 전 전체 순위를 확정하지 않는다.

## GPU package와 비용(한정 실행 기록 포함)

최초 smoke/timing 두 phase의 영속 artifact·고정 dependency·2026-12-01 실행 결과는
[별도 feasibility 문서](rank1-inference-feasibility.md)를 따른다. root가 검증한 성공 pair는
합성 smoke 6 fits와 outer train 내부 dev2 timing 5 fits/6행이다. 실제 실행 소스는
`cdc798f60ea9c4a19c7f9deb339e5a822001b6cc`와 별도 operator overlay이며, 이후 재사용 수정
`c4531644f1ba18749237d06ba25d90dcf8a5952e`는 GPU에서 실행하지 않았다. 두 timing 실패도
기록했다. 이 결과로 arm을 고르거나 성능 향상을 주장하지 않는다. 아래 legacy YAML은
그 승인 패키지가 아니며, inner/confirmation/final은 이번 두-job 범위에 포함되지 않는다.

[gpu.yaml](../scripts/rank1_eval/gpu.yaml)은 미래의 별도 승인용이며 제출하지 않았다. 기본은 `run --phase smoke`의 실제 v1.2 합성128×12, 3 arms×2 tasks=**6 estimator fit/predict**다. `TABSIL_MODE=timing`은 같은 runner의 train-only 경로에서 **분류2 fits+회귀3 fits=총5 fits**를 한 job에서 수행한다. 분류 trim8은 control과 같은 classifier라 실제 control 결과를 재사용하고 `fit_count=0,reused_from=control`을 명시한다. 각 fit은 기존8-member estimator이며 native forward가 항상8회라는 뜻은 아니다.

미래 GPU 승인 후 사용할 설정 예시(현재 실행 금지):

```sh
# default smoke. PROFILE/MLFLOW_EXPERIMENT_DIR은 coordinator가 승인한 환경 값이다.
databricks air run -p "$PROFILE" -f training/scripts/rank1_eval/gpu.yaml \
  --override mlflow_experiment_directory="$MLFLOW_EXPERIMENT_DIR"
# timing은 outer test를 쓰지 않는다. 한 job에 총5 fits이며 arm별3 job은 필요 없다.
databricks air run -p "$PROFILE" -f training/scripts/rank1_eval/gpu.yaml \
  --override mlflow_experiment_directory="$MLFLOW_EXPERIMENT_DIR" \
  --override env_variables.TABSIL_MODE=timing --override timeout_minutes=30
# inner: MODE=inner, DEV_TASKS=all.
# freeze는 위 CPU artifact 명령으로 실행한다. 이 단계에 GPU를 예약하지 않는다.
# confirm: MODE=confirm, LOCK=<staged-lock>. 자유로운 arm/threshold 인자는 없다.
# final: MODE=final, LOCK=<staged-lock>, CONFIRMATION=<staged-passed-confirmation>,
# SUITE=tabarena-lite 또는 tabarena. 모델/source/config/seed는 lock과 같아야 한다.
# 최종8 GPU harness라면 compute=GPU_8xH100/num_accelerators=8/SHARDS=8도 함께 지정한다.
```

dev의 `C=23` classification, `Q=25` regression에 대한 호출 수는 다음과 같다. smoke/dev2의 한정 실측은 별도 문서에 있으며, fit 수를 전체 시간 견적으로 바꾸거나 dev48/전체로 외삽하지 않는다.

| phase | estimator fit/predict 수 | 비용 처리 |
|---|---:|---|
| 선택 분리 CPU 수정(f9b2a4c) | 실제 모델0, mock/sentinel만 | 당시 GPU0, 원격 job0 |
| GPU smoke | 6, 완료 | 1 GPU×10분 task window=1/6 H100-h. 실제 elapsed/billing과 구분 |
| dev2 timing | 5, 성공 job 하나(앞선 실패2개는 fit0) | 1 GPU×30분 task window=0.5 H100-h. 실패 시도도 실행 기록에 포함 |
| inner 전체48 | `2C+3Q=121`,144행 완료 | [실행 결과](rank1-inference-feasibility.md#dev48-inner-execution-2026-12-02-kst): 두 gate 미통과,control lock. 첫 pre-fit 실패/수정 이력과 실측 clocks 보존; 과금 미측정 |
| 고정 후보 confirmation | mirror8: `2(C+Q)=96`; trim8: `C+2Q=73` | 미실행. 이번 control lock으로 진행하지 않음 |
| Lite / 전체 final | suite별 control+고정 후보, `2×51` / `2×816` | 미실행·시간 미측정. `Σ GPUs×whole-job-wall-s/3600`도 할당·과금 자료 없이는 불완전한 proxy |

timeout×GPU는 task window 계산이며 모든 rank/할당의 중단과 과금 종료를 보장하지 않는다. 10/30분 합계0.666667 H100-h는 startup/shutdown과 실패 시도를 포함한 사용량이 아니며 실제 과금량은 측정하지 않았다. 사용자는 추가 lifecycle/billing 조사를 면제하고 root의 한정 실행을 승인했다. 두 timing 수정과 한 번의 inner 수정 재제출은 명시적으로 수행됐고 모든 native attempt는0이다. 자동 재시도·연장·후속 phase 실행은 없다. #58의 약1.7 H100-h는 과거 참고치로 이번 견적이 아니다. 이번 문서 수정은 추가 실행을 승인하지 않는다.

dev2 초는 CUDA 동기화를 포함한 단일 고정 순서 fit+predict 관측이다. pc4 control에는 warmup이 포함됐을 수 있고 분류 trim8의0초는 control 결과 재사용이지 배포 추론 비용0이 아니다. cache의 현재 task XML/parquet는 일치했으나 split ARFF는 조건부 과거 provenance여서 이 timing에만 사용했다. 공식 split 검증이나 outer 채점은 수행하지 않았다. inner 선택 → 단일 arm 고정 → outer pass/fail → 최종 평가 계약은 바꾸지 않았다.

## 검증과 통합 지점

원 commit c0a1c0a의102 CPU pass/2 CUDA skip은 과거 검증이며, 선택 분리 수정에서 전체 테스트를 반복하지 않았다. 위 작은 검사에서는 **11 passed, 16 deselected (1.54초)**와 Ruff 통과를 확인했다. 새 회귀 테스트는 실제 YAML에서 전개한 module/argv→main→train-only 경로를 통과해 sentinel outer 행/label이 fit/predict/score로 흐르지 않는지 확인한다. inner-only lock/동률 규칙, timing 결과의 선택 거부, 고정 pair confirmation, 실패 후 control 유지/다른 후보 거부, source/weight 변경과 outer partition 변경의 사전 거부, 덮어쓰기/변조 hash 거부, mock estimator 호출 수도 검사한다. 이후 한정 GPU smoke/timing/inner 완료와 control 결정을 별도 실행 기록으로 확인했다. root/B 최종 검토에 남은 실질 불일치는 없고 native/task/MLflow ID 연결 P2도 닫혔다. 일반 성능 개선·peak memory·추가 Elo는 미확인이다. 이번 문서 변경은 작은 JSON/hash/문서 검사만 했고 기존 passing suite·통계 계산을 반복하지 않았다.

이번 수정은 `rank1_eval/`과 관련 test/doc만 바꾼다. `eval.py`는 원 PR의 opt-in CLI/factory/arm-version metadata에서 추가 변경하지 않았다. PR59의 accepted cache schema 수정(`499620a`)을 통합하면 canonical model_type/전체 config가 fingerprint에 추가되어 **release/control을 포함한 모든 옛 arena cache가 한 번 무효화**된다. PR60의 arm/version metadata도 함께 보존해야 한다. 통합/recompute는 이번에 하지 않았다. release defaults/weights, 원 score/evidence, 다른 checkout/job은 변경하지 않았다.
