# VentFlow

침습적 인공호흡기를 쓰는 성인 ICU 환자에서, 특정 시점에 발관할 경우와 유지할 경우의 이후 24시간 임상 경과를 생성해 임상의의 판단에 참고 자료로 제공하는 연구 프로젝트입니다. 발관 여부를 권고하지 않습니다.

전체 계획은 [project_plan.md](project_plan.md)를 따릅니다.

## 데이터

- MIMIC-IV v3.1 (PostgreSQL, 읽기 전용)을 사용합니다. PhysioNet credentialed access와 데이터 사용 약정(DUA)이 필요합니다.
- 환자 단위 자료는 외부 서비스(온라인 LLM 포함)로 보내지 않습니다. 자세한 원칙은 계획서 2.5를 따릅니다.
- `data/`, `outputs/`, `.env`는 버전 관리에서 제외됩니다.

## 설치

1. 장치에 맞는 PyTorch를 먼저 설치합니다.
   - macOS (Apple Silicon, MPS): `python -m pip install torch`
   - NVIDIA GPU (CUDA): [pytorch.org](https://pytorch.org/get-started/locally/)에서 설치된 CUDA 버전에 맞는 명령을 사용합니다. 예: `python -m pip install torch --index-url https://download.pytorch.org/whl/cu124`
   - CPU만: `python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`
2. 나머지 의존성을 설치합니다.
   ```bash
   python -m pip install -r requirements.txt
   ```
3. 접속 설정을 만듭니다.
   ```bash
   cp .env.example .env   # 접속 정보·스키마·MIMIC 버전을 채웁니다
   ```

가상환경을 쓰는 경우(권장) 위 명령의 `python` 대신 `.venv/bin/python`을 씁니다.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install torch          # 장치에 맞게, 위 1번 참고
.venv/bin/python -m pip install -r requirements.txt
```

## 실행 순서

모든 명령은 프로젝트 폴더에서 실행합니다. 화면에는 집계만 출력하며, 환자 단위 결과는 `data/`, `outputs/`에만 저장합니다.

발표 자료의 실험 1·2는 [현재 실험 계획](docs/experiments.md#다른-컴퓨터에서-실행)에 있는 실행 스크립트를 사용합니다.

### 1. 확인

```bash
python -m pytest -q                  # 테스트(합성 입력, 실제 환자 자료 없이 동작)
python -m ventflow.data.check_db     # DB 접속과 필요한 테이블 점검
```

### 2. 데이터 준비 (순서대로, 처음 한 번)

| 순서 | 명령 | 시간(참고) | 결과 |
|---|---|---|---|
| 1 | `python -m ventflow.data.cohort --refresh` | 약 2분 | 코호트·판단 사례 `data/m1/cases.parquet`, 집계 `data/m1/report.json` |
| 2 | `python -m ventflow.data.observations` | 약 2분 | 관측값 `data/m2/obs_*.parquet`, NE equivalent |
| 3 | `python -m ventflow.data.readiness` | 약 20초 | 사례 표에 이탈 준비 표시 추가, 결측률·측정 빈도 `data/m1/obs_summary.json` |
| 4 | `python -m ventflow.data.support` | 약 10초 | 시간별 support_state·death `data/m2/hourly_states.parquet`, FiO₂ 환산 `fio2_effective.parquet` |

- 1번에서 `--refresh`를 빼면 이미 받아 둔 `data/m1/raw/`를 재사용합니다.
- 1번을 다시 실행했다면 2–4번도 다시 실행합니다. 뒤 단계 파일은 사례 표의 행 순서를 따릅니다.

### 3. 학습과 평가

주력 모델은 전략 a(0 발관, 1 유지)를 조건으로 넣어 학습한 p(Y|H,a)입니다. 같은 이력 H에 a만 바꿔 두 전략의 경과를 생성합니다(계획서 5.1). 전략 조건이 없는 p(Y|H)는 조건 효과를 보는 기준입니다.

```bash
# 주력: 전략 조건 모델 p(Y|H,a). CUDA에서 약 50분
python -m ventflow.train --run profiti_strategy --strategy
python -m ventflow.evaluate --run profiti_strategy

# 기준: 전략 조건 없는 p(Y|H)
python -m ventflow.train --run profiti_base
python -m ventflow.evaluate --run profiti_base
```

**이산 상태 사슬(`--discrete-states`).** support_state와 death를 흐름 대신 시간별 6상태 범주 사슬(0..4, 5 사망)로 냅니다. 연속 변수 흐름은 그 경로를 조건으로 받습니다(계획서 5.2). 학습 로그에 상태 사슬 NLL(시각당)과 연속 NLL(질의당)이 따로 나옵니다. 사슬은 층마다 이력을 읽는 인과 decoder이고 전용 이력 인코더를 써서, 두 성분의 epoch를 따로 고릅니다(마지막에 `선택: 상태 사슬 epoch …, 흐름 epoch …`). `--path-arch ctx --shared-state-encoder`는 strategy_v3의 예전 구조입니다. 질의 decoder는 기본으로 질의끼리 self-attention하지 않습니다(조건이 측정 패턴을 보지 않게, 계획서 5.2). `--query-self-attn`은 예전 방식입니다. 평가·화면 명령은 같습니다.

```bash
python -m ventflow.train --run strategy_v5 --strategy --discrete-states --epochs 80
python -m ventflow.evaluate --run strategy_v5 --grid --batch-size 8          # 주 지표(상태·event, 연속 격자 지표)
python -m ventflow.evaluate --run strategy_v5 --batch-size 8                 # 실제 질의 채점(연속 지표, 격자와의 차이)
```

**급변 점수 조건(`--abrupt`).** 사례마다 급변 점수 s(t₀ 전후 생체징후·산소화 변화의 정도, 평균 0·표준편차 1의 연속 점수, `ventflow/features/abrupt.py`)를 만들고, 모델이 이력으로 s를 예측한 뒤 그 s를 조건으로 상태 경로와 연속 경과를 생성합니다. 학습은 실제 s, 생성은 예측 분포에서 뽑은 s입니다.

```bash
python -m ventflow.train --run strategy_v6 --strategy --discrete-states --abrupt --epochs 80
python -m ventflow.evaluate --run strategy_v6 --grid --batch-size 8                   # 급변 점수 비례도: heldout_abrupt_val_grid.csv
python -m ventflow.evaluate --run strategy_v6 --grid --batch-size 8 --abrupt-actual   # 구조 점검: 실제 s로 생성(*_actual)
```

**strategy_v8(v6 기반).** 급변 점수 정의는 v6(HR·MAP·SpO₂, FiLM 없음)으로 두고, 급변 점수 예측기와 입력을 고칩니다(`docs/model_versions.md`).

- `--abrupt-vars hr,map,spo2`: 급변 점수 변수(기본은 RR 포함).
- `--abrupt-weight 20`: 급변 점수 항의 학습 가중. 사례당 1항이라 1이면 거의 학습되지 않습니다.
- `--abrupt-pre`: 예측기에 t₀ 이전 6시간 HR·MAP·SpO₂·RR의 평균·SD·측정 수를 직접 넣습니다.
- `--derived-inputs all`: P/F, S/F, ROX, VE_corr, f/VT를 이력 토큰으로 넣습니다(`ventflow/features/derived.py`). 평가·검토 화면은 특성 공간에 이 변수가 있으면 같은 규칙으로 다시 만듭니다.

```bash
python -m ventflow.train --run strategy_v8 --strategy --discrete-states --abrupt --no-abrupt-film \
    --abrupt-vars hr,map,spo2 --abrupt-weight 20 --abrupt-pre --derived-inputs all --epochs 80
python -m ventflow.evaluation.abrupt_head --run strategy_v8       # 급변 점수 예측기 진단(GBM 기준선과 비교)
```

`--grid` 채점은 어느 모델이든 급변 점수 비례도를 냅니다: 사례마다 실제 s와 생성 경과에서 같은 함수로 잰 s의 평균을 비교한 순위 상관(spearman)과 기울기(slope, 1이면 비례)입니다.

전략 조건 모델을 채점할 때는 관찰된 전략으로 생성하고, **정합성 필터**로 첫 1시간 support_state가 전략과 모순되는 표본(발관인데 침습 환기, 유지인데 침습 환기가 아님)을 버린 뒤 모자란 만큼 다시 뽑습니다(최대 `--max-rounds 4`번). 사례별 버린 비율은 `generation_diagnostics_val.csv`에 남고 화면에 전략별 요약이 나옵니다. `--no-filter`로 끌 수 있습니다.

**positivity(대상 범위).** 이력만 보는 분류기 p(발관|H)를 학습해 사례별로 계산합니다. 기반은 같은 입력의 p(Y|H) 모델입니다.

```bash
python -m ventflow.guidance.train_classifier --base profiti_base --run propensity --propensity
python -m ventflow.evaluate --run profiti_strategy --propensity propensity                       # p(발관|H) 분포 보고
python -m ventflow.evaluate --run profiti_strategy --propensity propensity --positivity-min 0.05  # [0.05, 0.95] 안 사례만 채점
```

확률은 학습 표집 분포(환자별 유지 최대 K개)에서의 값입니다. `--positivity-min`을 주면 결과 파일 이름에 `_pos0.05`처럼 붙고, 제외한 비율을 관찰된 전략별로 출력합니다.

결과는 `outputs/<run>/`에 저장됩니다.

| 파일 | 내용 |
|---|---|
| `model.pt` | 가중치, 구조 설정, 변수 목록, 정규화 중심/척도 |
| `checkpoint.pt` | 학습 중에만 있는 이어 학습 상태(가중치, optimizer, scheduler, EMA, 최선 epoch 상태, RNG). `--resume`으로 잇고, `model.pt`를 쓰면 지운다 |
| `report.json` | 학습 곡선, 선택 epoch, 사례 수, epoch별 발관:유지 비율, 사용 장치 |
| `heldout_forecast_val.csv` | 검증 분할의 변수 × 시간대 환자 평균 지표(관찰된 전략별), 마지막 값 유지 기준선 비교 |
| `heldout_events_val.csv` | 24시간 event(death, reintubation, rescue_ventilation, respiratory_failure, respiratory_failure_2plus)의 예측 확률, 관측 발생률, Brier(발생률 기준선과 함께), censoring 비율. 관찰된 전략별 환자 평균 |
| `heldout_events_calibration_val.csv` | event 예측 확률 구간별 관측 발생률(10명 미만 구간은 감춤) |
| `heldout_hourly_states_val.csv` | 시각(+1…+24h)별 support_state 상태 비율과 death 비율, 예측 대 관측(관측을 아는 사례끼리). death는 단조 적용 전(`death_pred_raw`)·후(`death_pred`)를 함께 보여 이산 출력이 이웃 범주로 넘치는지 확인합니다 |
| `*_grid.csv` (`--grid`) | 격자 전용 채점: 실제 관측 질의 없이 1시간 격자 × 모든 출력 변수로 생성해 event·시간별 상태·범주 Brier를 채점합니다. `heldout_forecast_val_grid.csv`는 실제 측정값을 그 시각이 속한 시간(⌈t⌉시)의 격자 생성값과 비교한 연속 지표로, 실제 질의로 생성한 점수와 차이가 크면 흐름이 질의 패턴에 기대고 있다는 뜻입니다(검토 화면도 격자로 생성합니다). 실제 사용 조건과 같고, 실제 질의로 생성할 때 생기는 질의 패턴 누출(FiO₂ 기록 = 산소 사용, 퇴실·사망 뒤 질의 없음 등)이 없어 상태·event의 주 지표로 씁니다. ABG 기준 respiratory_failure(PaO₂, 고탄산성)는 실제 측정 빈도에 맞춰 `--abg-every`(기본 6h) 간격의 생성값에서만 판정하고, 판정 간격의 근거로 실제 ABG 측정 수/24h 분포를 출력합니다 |
| event 표의 `rf_*` 행 | respiratory_failure의 기준별 분해: `rf_hypercapnic`(pH < 7.35 & PaCO₂ > 45), `rf_hypoxemic_spo2`(FiO₂ ≥ 0.4에서 SpO₂ < 90, 2시간), `rf_hypoxemic_pao2`(FiO₂ ≥ 0.4에서 PaO₂ < 60), `rf_tachypnea`(RR > 35, 2시간) |
| `heldout_state_brier_val.csv` | 6상태(0..4 support_state, 5 사망) 범주 Brier, 전략 × 시간대별 환자 평균. `brier_base`는 그 시각의 관측 상태 비율을 모든 사례에 내는 기준선, `skill = 1 − brier/brier_base`. 상태 번호 사이 거리를 쓰지 않으므로 support_state의 주 지표로 씁니다(CRPS는 0과 4 사이 중간값(NIV)을 섞어 낸 예측을 유리하게 봅니다) |
| `generation_diagnostics_val.csv` | 사례별 정합성 필터로 버린 비율, 남은 표본 수, 실패 여부, p(발관\|H), 대상 범위 여부 |

event는 계획서 4.4 정의를 생성 표본과 실제 관측에 같은 함수로 적용합니다. reintubation·rescue_ventilation은 발관 경로에서만 정의합니다. 유지 경로의 respiratory_failure는 '환기 보조 아래 악화'라 발관 경로와 직접 비교하지 않습니다. 24시간 전에 퇴실해 그때까지 event가 없는 사례는 관측 결과를 모르므로 발생률·Brier에서 빼고 비율을 보고합니다(informative censoring 점검은 계획서 7장). 생성값에는 사망 단조(한 번 1이면 계속 1)·사망 뒤 값 지우기·실내 공기 FiO₂ 0.21을 적용하며, 1차 지표 채점에는 사망 뒤 값 지우기를 쓰지 않습니다.

자주 쓰는 옵션:

| 옵션 | 뜻 |
|---|---|
| `--limit-patients 300 --epochs 2` | 환자 일부로 빠르게 점검 |
| `--device {auto,cuda,mps,cpu}` | 장치 지정. 기본은 CUDA → MPS → CPU 자동 선택(계획서 8장) |
| `--k 4`, `--max-queries 256` | 환자별 유지 사례 표집 수, 사례당 질의 상한 |
| `--split test` (evaluate) | 테스트 분할 채점. 모든 선택이 끝난 뒤 한 번만 씁니다(계획서 5.3) |

### 4. (비교 분석) classifier guidance (계획서 5.2의 2단계)

처음 계획한 주력 방법이었으나, 검증 결과 발관 경과를 충분히 만들지 못해 비교 분석으로 남겼습니다(계획서 5.2 전환 기록). 기반 p(Y|H) 모델의 이력 인코더를 고정하고 전략 분류기 p_φ(a | H, Y)를 학습한 뒤, p(Y|H)의 제안 표본을 분류기 확률로 재표집해 발관·유지 경과를 생성합니다.

```bash
# 분류기 학습 → outputs/guided_row/classifier.pt, report.json
python -m ventflow.guidance.train_classifier --base profiti_row --run guided_row
# 관찰된 전략으로 생성해 채점 + 사례별 진단 → outputs/guided_row/heldout_forecast_val.csv, guidance_diagnostics_val.csv
python -m ventflow.evaluate --classifier guided_row
```

- 분류기 입력: 고정한 이력 context + hr·map·rr·spo2의 1시간 격자(+1…+24h, 직전 값 채우기, 결측 mask 없음).
- 분류기 점검(report.json): 검증 AUROC·log loss·Brier·ECE(temperature scaling 전후), `measurement_pattern_auroc`(측정 여부만으로 학습한 로지스틱 회귀의 AUROC, 0.5 근처여야 함), 분류기 확률 분포.
- 생성: 제안 표본 `--proposals 200`개에서 정합성 필터(첫 1시간 support_state가 전략과 모순되면 버림) 후 p_φ(a|H,Y)^w로 `--samples 100`개 재표집. `--w 1`이 기본(Bayes 규칙).
- 진단: 사례별 p(발관|H), 버린 비율, ESS(제안 수의 10% 미만이면 신뢰 낮음), positivity 표시(p(발관|H) < 0.05 또는 > 0.95).
- 기반 모델은 전략 조건이 없는 p(Y|H)여야 하고, 분류기와 같은 입력·특성 공간을 씁니다.

### 5. 사례 검토 화면

학습한 모델이 사례별로 어떻게 예측하는지 보는 연구자용 화면입니다(계획서 6장 `review.html`). 여러 run을 주면 같은 그래프에 겹쳐 비교합니다.

```bash
python -m ventflow.review.export --runs profiti_row profiti_strategy
# → outputs/review/review_val.html  (브라우저로 엽니다)
```

- 사례: 분할 안에서 환자당 하나, 발관·유지 관찰 반반(`--n-cases 60`, `--seed 7`).
- **지정한 환자:** `--subjects 10001234 10005678`을 주면 그 환자들의 사례(발관 사례 전부 + 유지 사례 하나, 환자당 최대 `--max-per-subject 3`)만 분할과 무관하게 넣습니다(→ `review_subjects.html`). 화면에는 subject_id 대신 지정 순서의 번호(P1-1, P1-2, P2-1, …)만 나옵니다. 학습 분할 환자는 "모델이 학습에 본 자료"로 표시됩니다.
- 색: "발관 대 유지" 보기에서 발관 빨강, 유지 파랑.
- **보기 방식:** "발관 대 유지"(모델 하나를 골라 같은 이력에서 두 전략의 경과를 겹침), "모델 비교"(조건 하나를 골라 모델끼리 겹침), "직접 선택". 주소 끝에 `#mode=model&cond=maintain` 또는 `#mode=strategy&model=strategy_v4`를 붙여 열 수도 있습니다.
- **24시간 event 확률:** 사례·조건마다 사망, 재삽관, 구조 환기, 호흡부전 확률(격자 채점과 같은 판정, ABG 기준은 `--abg-every 6`시간마다)과 그 사례의 실제 결과(관찰된 전략에서)를 표로 보여 줍니다. 실제 관측은 관찰된 전략 쪽에만 있습니다.
- 질의끼리 self-attention하는 모델(strategy_v4까지)은 연속 경로가 중증 쪽으로 치우친다는 경고가 붙습니다(계획서 5.2).
- 모델·조건마다 1시간 격자(+1…+24h)를 `--samples 200`번 생성해 중앙값, 10–90% 범위, 예시 경로(`--paths 5`), 호흡 지원 상태 분포, 시간별 사망 확률을 보여 줍니다. p(Y|H) 모델은 조건 없이 한 번, 전략 조건 모델은 발관·유지 각각 생성합니다.
- 이력 관측(t₀ 이전, 모델 입력과 같은 규칙), 실제 관측(t₀ 이후), 마지막 값 유지 기준선, 이탈 준비 표시, 관측 종료(퇴실·사망)를 함께 표시합니다.
- **환자 단위 자료가 들어 있으므로 로컬에서만 엽니다. 외부에 공유·업로드하지 않습니다(계획서 2.5).** 파일은 외부 요청 없이 혼자 동작합니다.
- `--propensity propensity`를 주면 사례마다 p(발관|H)를 표시하고, `--positivity-min`(기본 0.05) 밖이면 "반사실 경로는 외삽" 경고를 붙입니다. 사례 머리에는 계열별 정합성 필터로 버린 비율(guidance면 ESS)이 나옵니다.
- guidance 결과도 분류기 실행 이름을 그대로 넣으면 발관·유지로 나옵니다: `--runs profiti_strategy guided_row`
- 다른 모델 연결: `ventflow/review/forecaster.py`의 `Forecaster` 프로토콜(사례 위치 + 격자 + 조건 → 원래 단위 샘플 `[B, n, T, V]`)을 구현하고, 체크포인트의 `architecture` 값으로 `@register(...)` 하면 export를 고치지 않고 화면에 나옵니다.

오래 걸리는 학습을 터미널과 분리해 돌리려면:

```bash
nohup python -m ventflow.train --run profiti_base > outputs/profiti_base.log 2>&1 &
tail -f outputs/profiti_base.log
```
