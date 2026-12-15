# 현재 실험 계획 · re_v21 기반

발표 6–7장에 맞춰 두 가지 비교를 수행한다. 이력은 현재 모델 기준 72시간(최대 1,536토큰), 생성은 이후 24시간을 1시간 격자로 사례당 100개 경로다. 이산 호흡 지원 상태, 9채널 처치 사슬, 추가 입력(labs, therapy, urine, body)은 공통이다. re_v22의 처치 FiLM·처치 가리기·처치 guidance는 기본값으로 둔다.

## 다른 컴퓨터에서 실행

프로젝트 루트에서 실행한다. [README의 설치 및 데이터 준비](../README.md#설치)에 따라 장치에 맞는 PyTorch와 의존성을 설치한다. `data/`, `outputs/`, `.env`는 Git에 포함되지 않는다. 기본 코호트와 시간별 호흡 지원 상태 파일이 없는 환경에서는 README의 기본 데이터 준비를 먼저 수행한다. 관측 또는 추가 입력을 추출해야 하면 해당 컴퓨터의 MIMIC-IV PostgreSQL 접속 정보가 필요하다.

```powershell
python scripts/run_experiments.py --device cuda --dry-run
python scripts/run_experiments.py --device cuda
# 실험 2의 검증 결과와 설정을 확인한 뒤 실행
python scripts/run_experiments.py --device cuda --through test
```

첫 명령은 실행할 명령을 출력한다. 두 번째 명령은 누락된 검사·추가 입력을 추출하고 처치 채널을 준비한 뒤 모델 학습과 **실험 2의 validation 평가**까지 진행한다. 마지막 명령은 완료된 모델과 validation 결과를 재사용하고 **실험 1의 test 평가**를 실행한다. validation 결과가 없으면 먼저 생성한다. NVIDIA GPU 이외의 환경은 `--device auto`, `mps`, `cpu` 중 해당 값으로 바꾼다. 데이터만 준비하려면 `--through prepare`, 학습까지만 하려면 `--through train`을 사용한다.

같은 코호트와 설정의 기존 `re_v21`을 재사용할 때는 `outputs/re_v21/model.pt`, `outputs/re_v21/report.json`, `outputs/re_v13/fm_noise_cross.json`을 함께 둔다. 세 파일 모두 없이 시작해도 된다. 이 경우 스크립트가 iid FM을 학습하고 **학습 분할에서** GP 모수를 추정한 뒤 본 모델을 학습한다. 기존 `re_v13/model.pt`가 있으면 GP 추정에 그 모델을 사용한다. 중간에 종료되면 같은 명령으로 다시 시작할 수 있다. 완료된 학습 산출물은 건너뛴다. validation 또는 test 평가를 다시 실행하려면 해당 단계를 지정한다. 코호트나 실험 설정을 바꿀 때는 이전 실행의 산출물을 별도 경로에 보관한다.

| 확인할 결과 | 출력 경로 |
|---|---|
| 실험 2 · Brier skill | `outputs/{re_v21,exp2_guided}/heldout_state_brier_val_grid.csv` |
| 실험 2 · 표본 폐기율·ESS | `outputs/exp2_guided/guidance_diagnostics_val_grid.csv` |
| 실험 1 · 변수별 CRPS | `outputs/{exp1_nf,re_v21}/heldout_forecast_test_grid.csv` |
| 실험 1 · LOCF 대비 기하평균 | `outputs/{exp1_nf,re_v21}/heldout_forecast_geomean_test_grid.csv` |

## 데이터와 모델 준비

기존 산출물이 있으면 같은 코호트와 특성 공간인지 확인해 재사용한다. 기존 관측 파일에 혈소판·빌리루빈·혈당이 없으면 현재 코드로 관측값을 먼저 다시 추출한다. 추가 입력과 처치 채널도 없는 환경에서는 아래 순서로 준비한다.

```bash
python -m ventflow.data.observations
python -m ventflow.data.extra_inputs --only sedation fluids nmb urine body
python -m ventflow.data.therapy
```

`outputs/re_v21/{model.pt,report.json}`과 `outputs/re_v13/fm_noise_cross.json`을 복원한다. GP 모수 파일이 없고 re_v13 체크포인트가 있으면 `python -m ventflow.fit_fm_noise --run re_v13 --cross --no-nugget --out outputs/re_v13/fm_noise_cross.json`으로 다시 추정한다. 둘 다 없으면 아래 FM 옵션에서 `--fm-noise gp --fm-noise-params …`를 뺀 iid 모델을 먼저 학습해 같은 명령으로 학습 분할에서 GP 모수를 추정할 수 있다. 이 경로는 기존 GP 모수를 복원하는 대신 현재 데이터에서 다시 맞추므로 direct FM도 새로 학습한다.

아래 세 학습 명령은 공통으로 seed 7, 환자당 유지 표집 4건, 60 epoch와 cosine 학습률을 사용한다. 기존 direct FM을 복원했으면 첫 명령을 건너뛴다.

```bash
python -m ventflow.train --run re_v21 --history-encoder transformer --strategy --discrete-states --derived-inputs all --history-h 72 --therapy-chain --more-inputs labs,therapy,urine,body --generator fm --fm-arch mix --fm-prior locf --fm-noise gp --fm-noise-params outputs/re_v13/fm_noise_cross.json --cfg-drop 0.1 --epochs 60 --lr-cosine --max-history 1536
python -m ventflow.train --run exp1_nf_flow --history-encoder transformer --strategy --discrete-states --derived-inputs all --history-h 72 --therapy-chain --more-inputs labs,therapy,urine,body --generator nf --cfg-drop 0.1 --epochs 60 --lr-cosine --max-history 1536
python -m ventflow.train --run exp2_fm_base --history-encoder transformer --discrete-states --derived-inputs all --history-h 72 --therapy-chain --more-inputs labs,therapy,urine,body --generator fm --fm-arch mix --fm-prior locf --fm-noise gp --fm-noise-params outputs/re_v13/fm_noise_cross.json --epochs 60 --lr-cosine --max-history 1536
python scripts/compose_checkpoint.py --path-from re_v21 --flow-from exp1_nf_flow --run exp1_nf --allow-generator-change
python -m ventflow.guidance.train_classifier --base exp2_fm_base --run exp2_guided --epochs 10 --max-history 1536
```

## 실험 2 · 발관 조건화 비교 (validation에서 먼저 실행)

```bash
python -m ventflow.evaluate --run re_v21 --split val --grid --samples 100 --batch-size 8 --max-history 1536
python -m ventflow.evaluate --classifier exp2_guided --split val --grid --samples 100 --proposals 200 --w 1 --batch-size 8 --max-history 1536
```

`heldout_state_brier_val_grid.csv`의 실제 발관(`extubation`) 행에서 0–1h, 0–6h, 12–24h Brier skill을 비교한다. 기준선은 검증 분할의 시간별 발관 후 관측 상태 비율이다. 현재 로컬 코호트에서 평가에 선정된 발관 사례는 311건이다. Guidance의 폐기율·ESS와 실제 채점 사례 수를 함께 기록한다.

기준선은 관찰된 결정(발관)과 그 분할의 시간별 상태 비율을 이미 안다. 따라서 skill이 0 근처라는 것은 결정 조건화의 효과가 없다는 뜻이 아니라, 결정 이상으로 환자별 차이를 거의 구분하지 못했다는 뜻이다. 결정 조건화의 효과는 결정 없이 생성한 행과의 차이로 읽는다. 사후 재추출과 direct conditioning은 둘 다 첫 시간 상태가 결정과 모순인 표본을 버리므로(direct는 정합성 필터, 재추출은 guidance 거부) 첫 상태 규칙은 이미 같다.

### 실험 2 기준 비교 · 결정 없는 생성과 발관 가중 학습

```powershell
python scripts/run_experiments.py --exp2-references
```

이 명령은 `exp2_fm_base_w15`(결정 없는 FM, 발관 손실 가중 15)와 그 분류기 `exp2_guided_w15`를 학습하고, 검증 분할에서 다음 네 조건을 평가한 뒤 `scripts/summarize_exp2.py`로 `outputs/exp2_summary_val.csv`에 모은다.

| 조건 | 출력 |
|---|---|
| 결정 없이 생성(조건화 없음) | `outputs/exp2_fm_base/heldout_state_brier_val_grid.csv` |
| Direct conditioning, 첫 시간 필터 없음 | `outputs/re_v21/heldout_state_brier_val_nofilter_grid.csv` |
| 상태 제약 조건화 | `outputs/exp2_fm_base/heldout_state_brier_val_constrained_grid.csv` |
| 상태 제약 조건화, 발관 가중 15 | `outputs/exp2_fm_base_w15/heldout_state_brier_val_constrained_grid.csv` |
| 사후 재추출, 발관 가중 15 | `outputs/exp2_guided_w15/heldout_state_brier_val_grid.csv` |

가중 모델의 분류기 guidance는 기반의 `ext_weight`로 분류기 odds를 보정한다(`guidance/sampler.py`). 사후 재추출은 표본을 모두 버린 사례가 채점에서 빠지므로 사례 수(`patients`)를 함께 확인한다.

기존 두 조건(`re_v21`, `exp2_guided`)도 다시 평가한다. 첫 시간 정합성 필터가 +1h 사망 표본을 결정과 모순으로 버리던 문제를 고쳤고(사망 표본의 support_state 칸이 직전 상태 4로 채워져 발관과 모순으로 판정됐다), 모든 평가가 사례별 Brier(`heldout_state_brier_cases_*.csv`)와 환자 단위 bootstrap 구간(`skill_lo`, `skill_hi`)을 남긴다. 요약은 각 조건의 자기 사례 기준 표(`outputs/exp2_summary_val.csv`)와, 모든 조건이 채점한 공통 사례에서 direct conditioning 대비 skill 차이와 짝지은 bootstrap 구간을 낸 표(`outputs/exp2_summary_common_val.csv`)다.

결과(2026-12-12, 검증 발관 302건, state skill 0–1h / 0–6h / 12–24h):

| 조건 | skill | direct 대비 12–24h 차이(공통 301건) | 폐기 / ESS |
|---|---|---|---|
| 결정 없이 생성 | −5.977 / −2.135 / −0.237 | −0.290 (−0.422, −0.160) | – |
| Direct conditioning | 0.051 / 0.056 / 0.061 | – | 0.8% / – |
| Direct conditioning, 필터 없음 | 0.047 / 0.057 / 0.061 | +0.000 (−0.002, +0.003) | – |
| 상태 제약 | −0.228 / −0.043 / −0.002 | −0.058 (−0.119, +0.002) | 0 / 100% |
| 사후 재추출 | −0.229 / −0.113 / −0.070 | −0.131 (−0.201, −0.059) | 58.9% / 29.8% |
| 상태 제약, 가중 15 | 0.090 / 0.092 / 0.073 | +0.012 (−0.035, +0.061) | 0 / 100% |
| 사후 재추출, 가중 15 | 0.033 / 0.060 / 0.075 | +0.013 (−0.043, +0.069) | 22.0% / 73.8% |

필터 수정으로 direct의 0–1h skill이 0.015에서 0.051로 올랐다. 필터를 끈 direct와의 차이가 없어, 첫 시간 침습 환기로 기록된 1.7% 사례는 0–1h skill의 주된 원인이 아니다. 가중 학습하면 사후 방법이 direct와 같은 수준이 되지만 유지 skill이 0.18에서 0.13–0.14로 낮아지고 사망을 약 2배 생성한다. 재삽관은 모든 조건에서 과소 생성된다(24h 침습 환기 direct 0.051, 가중 사후 방법 0.067–0.070, 실제 0.099). 재삽관 Brier도 관측 비율 기준선과 같다.

### 실험 2 추가 비교 · 생성 중 생리 변수 classifier guidance

기존 FM 학습은 그대로 완료한다. `exp2_fm_base`와 `re_v21` 체크포인트가 준비되면 아래 명령으로
생성 중간 시점의 분류기 하나를 학습하고, 각 FM에서 guidance를 끈 경우와 켠 경우를 검증 분할에서 평가한다.

```powershell
python -m ventflow.guidance.physiology --base exp2_fm_base --run exp2_physiology
foreach ($model in @("exp2_fm_base", "re_v21")) {
    python -m ventflow.evaluate --run $model --split val --grid --samples 100 --batch-size 8 --max-history 1536 --physiology-comparison
    python -m ventflow.evaluate --run $model --split val --grid --samples 100 --batch-size 8 --max-history 1536 --physiology-comparison --physiology-classifier exp2_physiology
}
```

기존 전체 실행 스크립트에서는 `--physiology-guidance`를 추가하면 이 비교까지 실행한다.
네 조건에서 같은 검증 사례와 시작 상태 허용 규칙을 사용한다. 관찰된 발관 사례는 첫 시간에
침습 환기 이외의 생존 상태 또는 사망을 허용한다. 유지 사례는 침습 환기 또는 사망을 허용한다.
각 모델의 두 실행은 같은 seed로 상태와 처치 경로를 뽑는다. `exp2_fm_base`에도 첫 상태 제약은
적용하며, 별도의 전략 입력은 `re_v21`에만 들어간다.

분류기는 HR·MAP·RR·SpO₂ 격자, FM 시각, 마지막 관측값으로 만든 FM 시작 중심을 사용한다.
관측 격자에 해당 FM의 잡음을 섞어 학습한다. 생성 중에는 로그확률의 입력 기울기가 생리 변수
속도장을 보정한다. 발관 여부와 첫 호흡지원 상태는 분류기 입력에 포함하지 않는다.
생성 중 분류기는 발관군에서 관찰된 생리 패턴을 강화하는 비교군이다.

`heldout_forecast_val_physiology_*_grid.csv`의 `extubation` 행에서 변수별 CRPS를 비교한다.
`guidance_diagnostics_val_physiology_*_grid.csv`의 `generation_seconds_per_case`는
묶음 생성 시간을 사례 수로 나눈 값이다. `--physiology-strength` 기본값은 1이다.

결과 뷰어는 `python -m ventflow.review.abrupt_view --results-only --port 8766`으로 실행한 뒤
`http://127.0.0.1:8766`에서 연다. 기존 급변 뷰어를 `--serve`로 실행한 경우에는
**Experiment Results** 링크를 누르면 된다. 저장된 집계 CSV와 진행 로그를 15초마다 읽는다.
평가 출력을 별도 파일로 남기지 않은 실행은 결과가 저장될 때 표시된다.

### 실험 2 본 비교 · 공통 상태 경로 (2026-12-13)

결정은 첫 1시간 호흡 지원 상태로 정의된다. 그래서 상태 사슬에 거는 정확한 classifier guidance는 분류기가
그 상태의 indicator가 되어 첫 상태 제약과 같아지고, direct conditioning과 같은 분포 p(Y | H, a)를 겨냥한다.
앞의 비교(상태 제약)에서 두 방법이 같게 나온 것은 이 때문이다. 본 비교는 두 방법을 같은 상태·처치 경로 위에
올려, 결정을 연속 임상 변수 생성에 반영하는 방식만 비교한다.

```powershell
python scripts/run_experiments.py --exp2-shared-path
```

| 조건 | 상태·처치 경로 | 연속 임상 변수 | 출력 접미사 |
|---|---|---|---|
| Direct conditioning | `re_v21`(첫 상태를 결정에 맞게 제한) | `re_v21`(결정 입력) | `_sharedpath_re_v21_mm50` |
| Classifier guidance | 같은 경로 | `exp2_fm_base` + `exp2_physiology` gradient | `_sharedpath_re_v21_physiology_exp2_physiology_w1_mm50` |
| 결정 없는 FM, gradient 없음 | 같은 경로 | `exp2_fm_base` | `_sharedpath_re_v21_mm50` |

- 경로와 연속값의 시작 잡음은 서로 다른 난수 생성기에서 같은 seed로 뽑아, 세 조건이 사례마다 같은 경로와
  같은 잡음을 쓴다(`ventflow/guidance/sampler.py`의 `SharedPathSampler`, `evaluate --shared-path-from`).
- 재삽관·사망은 경로가 같으므로 세 조건이 같다. 비교는 CRPS / 발관 사례 확률적 LOCF, 80% 구간 포함률,
  급변 AUROC로 한다. 세 번째 조건은 gradient 자체의 효과를 보기 위한 것이다.
- 실험 2는 발관 사례만 채점하므로 유지 사례는 50개만 생성한다(`--max-maintain 50`).
- 요약은 `scripts/summarize_exp2.py`(기본 `--design shared`)가 `outputs/exp2_summary_val.csv`에 쓴다.
  앞의 상태 제약 비교는 `--design constrained`로 `outputs/exp2_summary_constrained_val.csv`에 남긴다.

#### 나중에 시도할 안 · 결정 정의를 첫 상태에서 떼기

상태 사슬에서도 classifier guidance가 첫 상태 제약 이상의 일을 하게 하려면, 결정을 생성 경로에서 읽히지 않는
별도 행위로 정의해야 한다. 예를 들어 결정을 t₀의 임상의 행위(발관 시도 기록)로 두고, 첫 1시간 상태는 결정과
독립적으로 생성되게 한다. 그러면 분류기 p(a | H, Y)는 indicator가 아니라 경로 전체에서 학습한 확률이 되어,
상태 사슬에도 학습한 분류기의 guidance를 걸 수 있다.

- 필요한 일: 결정 라벨 재정의(cases의 action과 첫 상태 정합성 규칙 분리), 생성된 첫 상태가 결정과 어긋나는
  경우의 처리 규칙, 결정 없는 모델과 direct 모델 재학습, 상태 사슬용 단계별 분류기(FUDGE 방식) 학습.
- 대가: 재학습 비용이 크고, 실험 1과 같은 결정 정의를 쓰지 않게 되어 두 실험의 연결이 약해진다.

## 실험 1 · NF와 FM의 24시간 예측 비교 (설정 확정 후 test)

```bash
python -m ventflow.evaluate --run exp1_nf --split test --grid --samples 100 --batch-size 8 --max-history 1536
python -m ventflow.evaluate --run re_v21 --split test --grid --samples 100 --batch-size 8 --max-history 1536
```

2026-12-13 첫 시간 필터 수정(+1h 사망 허용) 뒤 두 test 평가를 다시 돌렸다(이전 결과는 `outputs/{exp1_nf,re_v21}/test_before_filterfix/`). 전체 사례 FM/NF 0.982와 LOCF 대비 비율은 같고, 발관 사례 FM/NF는 1.010에서 1.008(0.993–1.023)로, 급변 경로 비율은 FM 0.105→0.107, NF 0.090→0.092로 바뀌었다.

인공호흡기 발관·유지 전체 사례에서 관측값을 해당 시간 격자 분포와 비교한다. `heldout_forecast_test_grid.csv`의 `all` 행으로 12개 연속 변수별 FM/NF CRPS 비율을 구하고 기하평균을 보고한다. LOCF·확률적 LOCF 대비 비율은 `heldout_forecast_geomean_test_grid.csv`에서 확인한다. 현재 로컬 코호트에서 평가에 선정된 사례는 발관 250건, 유지 4,313건이다. 발관·유지별 결과와 실제 채점 사례 수를 함께 남긴다.

---

# 이전 실행 기록 (2026-11-26)

PowerShell에서 한 줄씩, **위에서부터 하나씩** 실행한다(GPU 하나). 각 단계가 끝나면 결과를 확인하고 다음으로 간다.
모든 비교는 축소 설정(전체 자료, epoch 12)이다.

## 1단계. NF guidance 비교 (약 50분)

전략 조건 모델과, 전략 없는 p(Y|H) 위의 두 guidance 방식을 같은 격자 평가로 비교한다.

```powershell
python -m ventflow.train --run q_strat --strategy --discrete-states --derived-inputs all --epochs 12
python -m ventflow.train --run q_base --discrete-states --derived-inputs all --epochs 12
python -m ventflow.guidance.train_classifier --base q_base --run q_guided --epochs 10
python -m ventflow.evaluate --run q_strat --grid --batch-size 8 --samples 100
python -m ventflow.evaluate --run q_base --constrained --grid --batch-size 8 --samples 100
python -m ventflow.evaluate --classifier q_guided --grid --batch-size 8 --samples 100 --proposals 200
```

| 결과 폴더 | 방식 |
|---|---|
| `outputs/q_strat/*_val_grid.csv` | 전략 조건 p(Y\|H,a) |
| `outputs/q_base/*_val_constrained_grid.csv` | p(Y\|H) + 상태 제약 조건화 |
| `outputs/q_guided/*_val_grid.csv` | p(Y\|H) + 분류기 guidance |

## 2단계. 처치 생성 비교 (약 45분)

입력은 같고(처치 이력 포함) 처치 사슬만 다르다.

```powershell
python -m ventflow.data.treatments
python -m ventflow.train --run q_tx_in --strategy --discrete-states --derived-inputs all --treat-inputs --epochs 12
python -m ventflow.train --run q_tx --strategy --discrete-states --derived-inputs all --treat-chain --epochs 12
python -m ventflow.evaluate --run q_tx_in --grid --batch-size 8 --samples 100
python -m ventflow.evaluate --run q_tx --grid --batch-size 8 --samples 100
```

| 비교 | 보는 것 |
|---|---|
| `q_tx` 대 `q_tx_in` | 처치를 생성하면 생리 예측이 좋아지는가 |
| `q_tx_in` 대 `q_strat` | 처치 이력 입력의 효과 |

## 3단계. NF 대 FM (약 1–1.5시간)

같은 설정에서 연속값 generator만 다르다. FM 평가는 느려서 발관 전부 + 유지 1,000개(`--max-maintain 1000`)로 채점하고, NF도 같은 표본으로 다시 채점한다.

```powershell
python -m ventflow.train --run q_fm --strategy --discrete-states --derived-inputs all --generator fm --cfg-drop 0.1 --epochs 12
python -m ventflow.evaluate --run q_strat --grid --batch-size 8 --samples 50 --max-maintain 1000
python -m ventflow.evaluate --run q_fm --grid --batch-size 8 --samples 50 --max-maintain 1000 --fm-steps 8
python -m ventflow.evaluate --run q_fm --grid --batch-size 8 --samples 50 --max-maintain 1000 --fm-steps 8 --cfg-w 2
```

| 결과 | 방식 |
|---|---|
| `outputs/q_strat/*_val_grid_mm1000.csv` | NF(ProFITi) |
| `outputs/q_fm/*_val_grid_mm1000.csv` | FM, w = 1 |
| `outputs/q_fm/*_val_cfgw2_grid_mm1000.csv` | FM + classifier-free guidance, w = 2 |

FM 평가의 진행 속도가 너무 느리면 `--fm-steps`·`--samples`를 줄인다.

## 4단계. 최종 모델 (전체 크기, 결정 2026-11-26: 안 A = FM 최종)

1–3단계 결과(처치 사슬은 넣음, NF가 축소 설정에서 약 2% 나음, CFG w = 2는 나쁨)로 FM + 처치 사슬 + CFG를 최종으로 하고,
같은 크기의 NF를 함께 학습해 전체 크기 기준 NF 대 FM을 비교한다.

```powershell
python -m ventflow.train --run strategy_v10 --strategy --discrete-states --derived-inputs all --treat-chain --generator fm --cfg-drop 0.1 --epochs 80
python -m ventflow.train --run strategy_v9 --strategy --discrete-states --derived-inputs all --treat-chain --epochs 80
python -m ventflow.evaluate --run strategy_v9 --grid --batch-size 8 --samples 100
python -m ventflow.evaluate --run strategy_v10 --grid --batch-size 8 --samples 100 --fm-steps 16
python -m ventflow.evaluate --run strategy_v9 --grid --batch-size 8 --samples 50 --max-maintain 1000
python -m ventflow.evaluate --run strategy_v10 --grid --batch-size 8 --samples 50 --max-maintain 1000 --fm-steps 16
python -m ventflow.evaluate --run strategy_v10 --grid --batch-size 8 --samples 50 --max-maintain 1000 --fm-steps 16 --cfg-w 1.5
```

| 결과 | 내용 |
|---|---|
| `strategy_v9/*_val_grid.csv`, `strategy_v10/*_val_grid.csv` | 전체 검증 분할: NF 대 FM |
| `*_val_mm1000_grid.csv` | 빠른 표본: CFG 세기 비교의 기준 |
| `strategy_v10/*_val_cfgw1.5_mm1000_grid.csv` | FM + CFG w = 1.5 |

## 4-1단계. 결과 (2026-11-27)

전체 크기에서 NF가 나았다(CRPS 기하평균 FM/NF = 1.041, FM은 ABG 변수가 산증 쪽으로 치우침). FM은 처음 학습이
patience 5로 17 epoch에서 멈춰 `--patience 15`로 다시 학습했다(73 epoch, 58 선택). 적분 오차 확인:

```powershell
python -m ventflow.evaluate --run strategy_v10 --grid --batch-size 8 --samples 50 --max-maintain 1000 --fm-steps 64
```

결과: 64단계(`*_val_fmsteps64_mm1000_grid.csv`)도 16단계(`*_val_mm1000_grid.csv`)와 CRPS 0.4% 차이, 치우침 그대로 → 적분 오차는 원인이 아님. 이제 학습 설정과 다른 `--fm-steps`는 파일 이름에 `_fmsteps<N>`이 붙는다.

## 4-2단계. NF + classifier-free guidance (`strategy_v11`)

`strategy_v9`에 `--cfg-drop 0.1`만 더한다. 생성은 전략 조건 표본(제안 `--proposals`개)을 정확한 밀도 비
[p(Y|H,c)/p(Y|H,∅)]^(w−1)로 재표집한다(`guidance/sampler.py`의 `CFGSampler`).

```powershell
python -m ventflow.train --run strategy_v11 --strategy --discrete-states --derived-inputs all --treat-chain --cfg-drop 0.1 --epochs 80
python -m ventflow.evaluate --run strategy_v11 --grid --batch-size 8 --samples 50 --max-maintain 1000
python -m ventflow.evaluate --run strategy_v11 --grid --batch-size 8 --samples 50 --max-maintain 1000 --cfg-w 1.5 --proposals 200
python -m ventflow.evaluate --run strategy_v11 --grid --batch-size 8 --samples 50 --max-maintain 1000 --cfg-w 1.25 --proposals 200
```

| 결과 | 보는 것 |
|---|---|
| `strategy_v11/*_val_mm1000_grid.csv` 대 `strategy_v9/*_val_mm1000_grid.csv` | cfg_drop이 조건부 성능을 깎는가 |
| `strategy_v11/*_val_cfgw1.5_mm1000_grid.csv`, `_cfgw1.25_` | guidance 세기별 CRPS·event |
| `strategy_v11/guidance_diagnostics_val_cfgw*_mm1000_grid.csv` | ESS, 밀도 비 표준편차(가중치 쏠림) |

## 4-3단계. FM의 측정 패턴 지름길 진단과 개조 FM(`strategy_v12`)

FM(`strategy_v10`)의 velocity 네트워크는 질의끼리 self-attention한다. 실제 측정 시각으로 학습하고 격자로 생성하면
"잦은 측정 = 중증" 패턴이 생성값을 중증 쪽으로 옮길 수 있다(NF에서 `query_self_attn`을 끈 이유와 같다). FM의 산증 쪽
치우침(pH −, PaCO₂ +, lactate +, GCS motor −)이 예전 self-attention NF의 치우침과 방향이 같다.

진단(재학습 없음): 실제 측정 시각 질의로 채점한다(`--grid` 없이). 학습과 같은 측정 패턴을 보므로, 지름길이 원인이면
FM의 치우침이 격자 채점보다 크게 줄고 NF와의 CRPS 격차도 줄어야 한다.

```powershell
python -m ventflow.evaluate --run strategy_v10 --batch-size 8 --samples 50 --max-maintain 1000 --fm-steps 16
python -m ventflow.evaluate --run strategy_v9 --batch-size 8 --samples 50 --max-maintain 1000
```

개조 FM: velocity 구조만 `--fm-arch mix`로 바꾼다(models/fm.py `MixVelocityField`). 나머지는 `strategy_v10`과 같다.

```powershell
python -m ventflow.train --run strategy_v12 --strategy --discrete-states --derived-inputs all --treat-chain --generator fm --fm-arch mix --cfg-drop 0.1 --epochs 80 --patience 15
python -m ventflow.evaluate --run strategy_v12 --grid --batch-size 8 --samples 50 --max-maintain 1000 --fm-steps 16
python -m ventflow.evaluate --run strategy_v12 --grid --batch-size 8 --samples 100 --fm-steps 16
```

| 비교 | 보는 것 |
|---|---|
| `strategy_v10` 실제 시각 채점 대 격자 채점 | 측정 패턴 지름길이 FM 치우침의 원인인가 |
| `strategy_v12/*_val_mm1000_grid.csv` 대 `strategy_v9`·`strategy_v10`의 같은 파일 | 개조 FM의 CRPS(FM/NF), ABG·GCS motor 치우침, 호흡부전 비율 |

마지막 관측값 prior(계획 2단계, [fm_plan.md](fm_plan.md)): `strategy_v12`에 `--fm-prior locf`만 더한다.

```powershell
python -m ventflow.train --run strategy_v13 --strategy --discrete-states --derived-inputs all --treat-chain --generator fm --fm-arch mix --fm-prior locf --cfg-drop 0.1 --epochs 80 --patience 15
python -m ventflow.evaluate --run strategy_v13 --grid --batch-size 8 --samples 50 --max-maintain 1000 --fm-steps 16
```

| 비교 | 보는 것 |
|---|---|
| `strategy_v13/*_val_mm1000_grid.csv` 대 `strategy_v12`의 같은 파일 | prior가 가까운 시점(0–1h, 1–6h) CRPS와 치우침을 줄이는가 |

local mixing 정규화(계획 1b단계, `strategy_v14`)는 v12 격자 재평가에서 희석의 몫이 작아 학습하지 않았고 코드도 지웠다.
희석 확인에 쓴 v12 실제 측정 시각 채점:

```powershell
python -m ventflow.evaluate --run strategy_v12 --batch-size 8 --samples 50 --max-maintain 1000 --fm-steps 16
```

결합 구조 진단(`heldout_pairs_*.csv`)은 모든 평가에서 나오므로, 기존 실행(v9, v10, v12)도 다시 평가하면 같은 표를 얻는다.

상관 base noise(계획 2b단계, [fm_plan.md](fm_plan.md)): `strategy_v13`에 `--fm-noise gp`만 더한다. 모수는 v13의 평균 head
잔차에서 먼저 추정한다(학습 분할 5,000 사례, 수 분). 1b단계(local mixing)는 건너뛰었다.

```powershell
python -m ventflow.fit_fm_noise --run strategy_v13
python -m ventflow.train --run strategy_v15 --strategy --discrete-states --derived-inputs all --treat-chain --generator fm --fm-arch mix --fm-prior locf --fm-noise gp --fm-noise-params outputs/strategy_v13/fm_noise.json --cfg-drop 0.1 --epochs 80 --patience 15
python -m ventflow.evaluate --run strategy_v15 --grid --batch-size 8 --samples 50 --max-maintain 1000 --fm-steps 16
```

| 비교 | 보는 것 |
|---|---|
| `fit_fm_noise` 출력 | 변수별 ρ·ℓ와 Δt별 잔차 상관, 맞춤 rmse(곡선이 자료를 따르는가) |
| `heldout_pairs_val_mm1000_grid.csv`(v13 대 v15) | lag1 `sd_diff_ratio`가 1에 가까워지는가, `gen_persist`가 `obs_persist`에 가까워지는가(넘치면 ρ·ℓ 과대) |
| `heldout_events_val_mm1000_grid.csv`, `heldout_forecast_val_mm1000_grid.csv` | extubation `rf_tachypnea`(관측 4.1%), `rf_hypoxemic_spo2`, CRPS(FM/NF)가 0.966 근처로 유지되는가 |

변수 간 상관(계획 2c단계, [fm_plan.md](fm_plan.md)): `strategy_v15`에 변수 사이 상관만 더한다(linear model of coregionalization).
같은 변수 곡선은 v15와 같은 2모수로 맞추고, 모수 파일은 v15의 파일과 겹치지 않게 따로 쓴다.

```powershell
python -m ventflow.fit_fm_noise --run strategy_v13 --cross --no-nugget --out outputs/strategy_v13/fm_noise_cross.json
python -m ventflow.train --run strategy_v18 --strategy --discrete-states --derived-inputs all --treat-chain --generator fm --fm-arch mix --fm-prior locf --fm-noise gp --fm-noise-params outputs/strategy_v13/fm_noise_cross.json --cfg-drop 0.1 --epochs 80 --patience 15
python -m ventflow.evaluate --run strategy_v18 --grid --batch-size 8 --samples 50 --max-maintain 1000 --fm-steps 16
```

| 비교 | 보는 것 |
|---|---|
| `heldout_pairs_val_mm1000_grid.csv`(v15 대 v18) | cross pH–PaCO₂ 상관(관측 −0.39), 같은 변수 lag1 상관이 v15 수준으로 유지되는가 |
| `heldout_events_val_mm1000_grid.csv` | extubation 고탄산성(관측 4.2%), SpO₂ 저산소(관측 1.4%), 급변 경로 비율·AUROC, CRPS |

v18 결과: 변수 간 상관은 재현했으나(pH–PaCO₂ −0.38) 경로가 거칠어(MAP sd_diff 1.37배) 문턱 event가 과대였다. 흐름 검증 손실이 epoch 16 뒤로 ±0.01 안에서 출렁여 선택 epoch(24)가 고정 학습률의 출렁임으로 정해진 탓으로 본다. v19는 학습률을 cosine으로 줄이고 흐름은 마지막 epoch를 쓴다.

```powershell
python -m ventflow.train --run strategy_v19 --strategy --discrete-states --derived-inputs all --treat-chain --generator fm --fm-arch mix --fm-prior locf --fm-noise gp --fm-noise-params outputs/strategy_v13/fm_noise_cross.json --cfg-drop 0.1 --epochs 60 --patience 15 --lr-cosine
python -m ventflow.evaluate --run strategy_v19 --grid --batch-size 8 --samples 50 --max-maintain 1000 --fm-steps 16
```

v18 대비 `heldout_pairs`의 sd_diff_ratio(1 근처로), event 비율(호흡부전 `_abgobs` 관측 10.8%, 빈호흡 4.0%), 발관 급변 AUROC(v18 0.75)를 본다.

## strategy_v20: v18의 사슬 + v19의 흐름 (학습 없음)

v19는 흐름 성분이 나아졌으나(문턱 event 과대 해소, 1시간 변화량 SD 비 HR 0.99·RR 1.01, 급변 순위 상관 0.45) 상태 사슬이 흔들렸다(재삽관 4.5%, 실제 10.6%; 사슬 검증 NLL은 v18과 거의 같음). 두 성분은 매개변수를 공유하지 않으므로 v18의 사슬과 v19의 흐름을 합친다.

```powershell
python scripts/compose_checkpoint.py --path-from strategy_v18 --flow-from strategy_v19 --run strategy_v20
python -m ventflow.evaluate --run strategy_v20 --grid --batch-size 8 --samples 50 --max-maintain 1000 --fm-steps 16
```

v18·v19 대비 재삽관(실제 10.6%), extubation state skill, 흐름 지표(v19와 같아야 함)를 본다.

## 사후 conditioning 재검증: 발관 가중 p(Y|H) (v19 학습이 끝난 뒤)

결정은 첫 시각 상태로 정해지므로, 발관 가중은 p(a|H)만 바꾸고 결정별 경과 p(Y|H,a)는 그대로 둔다. 1단계의 사후 conditioning이 실패한 원인이 "결정 없이 학습한 모델이 드문 발관 갈래를 덜 배운 것"인지 확인한다. 가중 15는 학습 사례 중 발관 비중을 약 6%에서 약 50%로 올린다. 분류기 guidance는 기반의 ext_weight로 분류기 발관 odds를 자동 보정한다. 1단계와 같은 축소 설정(NF, epoch 12)이다.

```powershell
python -m ventflow.train --run q_base_w15 --discrete-states --derived-inputs all --epochs 12 --ext-weight 15
python -m ventflow.guidance.train_classifier --base q_base_w15 --run q_guided_w15 --epochs 10
python -m ventflow.evaluate --run q_base_w15 --constrained --grid --batch-size 8 --samples 100
python -m ventflow.evaluate --classifier q_guided_w15 --grid --batch-size 8 --samples 100 --proposals 200
```

| 비교 | 보는 것 |
|---|---|
| `heldout_state_brier_val_constrained_grid.csv`(q_base_w15 대 q_base) | 발관 state skill 0–1h·0–6h·12–24h가 direct conditioning(q_strat 0.155 / 0.095 / 0.073)에 다가가는가 |
| `outputs/q_guided_w15/heldout_state_brier_val_grid.csv` | 분류기 guidance도 같은 방향인가, rejection 비율·ESS(`guidance_diagnostics_*.csv`) |

## 5단계. 화면 생성

```powershell
python -m ventflow.review.export --runs strategy_v10 strategy_v9
```

결과 요약 화면 명령은 구현 뒤 추가한다.

## 확인할 지표 (모든 단계 공통)

- 격자 상태 Brier skill(`heldout_state_brier_*.csv`): 발관·유지, 시간대별
- event 예측 비율·Brier(`heldout_events_*.csv`). 호흡부전 보정은 `_abgobs` 행으로
- 연속 변수 CRPS(`heldout_forecast_*.csv`)
- guidance: 버린 비율·ESS(`guidance_diagnostics_*.csv`)

## 2026-11-30 급변 손실 가중치 40

- `experiment/abrupt-weight` (`fa42bf6`)의 비교 스크립트 설정에서 급변 손실 가중치를 40으로 설정해 `abrupt_weight_40`을 학습했다. NF, 전략 직접 조건화, 이산 호흡 지원 상태, 급변 변수 HR·MAP·SpO₂, `--abrupt-pre --no-abrupt-film --derived-inputs all`, 시드 7을 사용했다.
- 환자 수 제한 없이 CUDA에서 학습했다. 최대 80 epoch 설정에서 44 epoch까지 실행됐고, 학습 보고서의 최고 체크포인트는 39 epoch였다.
- 검증 분할의 발관 사례를 환자별 화면에서 살펴봤을 때 급변 경과에서 뚜렷한 개선이 보이지 않았다. 정성적 검토 결과이며, 동일 설정의 가중치 1·20과 정량 비교는 수행하지 않았다.
- 로컬 산출물은 실험 worktree의 `outputs/abrupt_weight_40/{model.pt,report.json}` 및 `outputs/review/abrupt_weight_40_val.html`에 있다.

## 원본 GraFITi 인코더 · NF와 FM

```powershell
python scripts/run_experiments.py --device cuda --grafiti-nf-fm
```

새 학습의 기본 인코더는 Transformer다. 이 비교에서는 `grafiti-original`을 명시해 `grafiti_fm`과 `grafiti_nf`를 각각 처음부터
학습하고 검증한다. `--through train`이면 학습까지만 진행한다. 모형을 선택한 다음 `--through test`로 두
체크포인트를 테스트 분할에서 평가한다. 기존 Transformer 체크포인트와 기존 `re_v21` 실험 명령은 호환된다.

[GraFITi 논문](https://arxiv.org/html/2305.12932#S5)의 시간·변수 이분 그래프, 관측·질의 엣지,
이웃 multi-head attention과 엣지 갱신을 구현한다. 원 논문의 스칼라 출력 위치에는 NF 또는 FM이 읽는 질의
엣지 임베딩을 사용한다. 환자 공변량·전략·마지막 측정값·기록 지연은 기존 입력에서 유지한다.
학습·생성에서 미래 관측값은 인코더에 전달하지 않지만 미래 질의의 시각과 변수는 그래프에 포함된다.
따라서 관측 시각 질의와 고정 격자 질의에 따른 성능 차이는 평가에서 함께 확인한다.

### 2026-12-12 검증 결과

세 모델을 같은 검증 사례 4,603건(발관 302건, 유지 4,301건)에서 1시간 격자로 평가했다.
점수는 생리 변수의 확률적 LOCF 대비 CRPS 비율의 기하평균이다. 낮을수록 좋다.
시간은 각 60 epoch 학습 보고서의 `epoch_seconds` 중앙값이며 검증 시간을 포함한다.

| 모델 | 전체 24시간 | 발관 0–6시간 | 전체 12–24시간 | epoch 시간 중앙값 |
|---|---:|---:|---:|---:|
| Transformer FM `re_v21` | 0.846 | 0.782 | 0.841 | 123.8초 |
| GraFITi FM `grafiti_fm` | 0.864 | 0.813 | 0.856 | 70.2초 |
| GraFITi NF `grafiti_nf` | 0.911 | 0.829 | 0.929 | 56.8초 |

환자 단위로 짝지은 CRPS의 전체 비율은 GraFITi FM/Transformer FM **1.022**(95% bootstrap 구간 1.017–1.027),
GraFITi FM/GraFITi NF **0.949**(0.942–0.956)였다. 발관 0–6시간의 GraFITi FM/Transformer FM 비율은
**1.040**(1.019–1.060)이었다. GraFITi FM의 epoch 시간은 Transformer FM보다 약 43% 짧았다.

예측 정확도를 기준으로 `re_v21`을 주력으로 유지하고 새 학습의 기본 인코더는 Transformer로 정했다.
세 모델의 상태·처치 사슬도 각자 학습했으므로 관찰된 차이는 모델 전체의 차이다. GraFITi FM의 테스트 평가는 수행하지 않았다(GraFITi NF는 아래).
원본 집계와 시간은 각 `outputs/{re_v21,grafiti_fm,grafiti_nf}`의 `heldout_forecast_geomean_val_grid.csv`와 `report.json`에 있다.

### 2026-12-13 GraFITi NF test 평가 (실험 1 추가 비교)

```powershell
python -m ventflow.evaluate --run grafiti_nf --split test --grid --samples 100 --batch-size 8 --max-history 1536 --device cuda
```

실험 1과 같은 test 사례(발관 247건, 유지 4,290건)에서 평가했다. 짝지은 비율은 `heldout_queries_test_grid.csv.gz`의
질의별 CRPS로 변수 × 시간대 환자 평균의 비를 구해 12변수 기하평균하고, 환자 단위 bootstrap 2,000회로 95% 구간을 냈다.
같은 계산으로 기존 FM/NF 0.982를 재현했다.

| 비율 | 0–1시간 | 0–6시간 | 6–12시간 | 12–24시간 | 전체 (95% 구간) | 발관 사례 (95% 구간) |
|---|---:|---:|---:|---:|---:|---:|
| FM `re_v21` / NF `exp1_nf` | 1.002 | 0.987 | 0.979 | 0.961 | 0.982 (0.975–0.989) | 1.008 (0.993–1.023) |
| FM `re_v21` / GraFITi NF | 0.970 | 0.932 | 0.920 | 0.911 | 0.933 (0.925–0.940) | 0.928 (0.905–0.947) |
| NF `exp1_nf` / GraFITi NF | 0.969 | 0.944 | 0.940 | 0.948 | 0.950 (0.942–0.958) | 0.921 (0.901–0.936) |

GraFITi NF의 확률적 LOCF 대비 비율은 전체 0.913(0.902–0.925), 발관 사례 0.842이고, LOCF 대비는 0.719다.
GraFITi NF는 상태·처치 사슬을 따로 학습했으므로 FM과의 차이는 encoder·사슬·generator를 함께 바꾼 전체 효과다.

## 이력 경과 시간 Fourier encoding (`--hist-time-enc`, 학습 전)

Transformer 이력 토큰은 측정 경과 시간을 log1p(경과 h) 하나의 선형 변환으로만 받는다(위치 번호 encoding은 쓰지 않는다).
`--hist-time-enc`는 미래 질의와 같은 `TimeEncoding`(sin/cos, 주기 24h/n, n = 1…8)을 경과 시간에 적용해 이력 토큰에 더한다.
기존 체크포인트에는 이 키가 없어 꺼진 채로 읽히므로, 효과를 보려면 `re_v21`과 같은 설정에 옵션만 더해 처음부터 학습한다.
상태·처치 사슬의 전용 인코더도 같은 이력 토큰을 쓰므로 함께 바뀌고, 그래서 `--freeze-path-from re_v21`은 쓸 수 없다.

```bash
python -m ventflow.train --run re_v21_htime --history-encoder transformer --hist-time-enc --strategy --discrete-states --derived-inputs all --history-h 72 --therapy-chain --more-inputs labs,therapy,urine,body --generator fm --fm-arch mix --fm-prior locf --fm-noise gp --fm-noise-params outputs/re_v13/fm_noise_cross.json --cfg-drop 0.1 --epochs 60 --lr-cosine --max-history 1536
python -m ventflow.evaluate --run re_v21_htime --split val --grid --samples 100 --batch-size 8 --max-history 1536
```

`outputs/{re_v21,re_v21_htime}/heldout_forecast_geomean_val_grid.csv`의 확률적 LOCF 대비 CRPS 비율과 `report.json`의 검증 NLL을 비교한다.
