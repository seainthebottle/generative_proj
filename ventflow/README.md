# `ventflow` 패키지 구성

이 문서는 `ventflow/` 아래의 서브디렉토리와 파일이 각각 무엇을 하는지 설명한다. 설치와 전체 실행 순서는 프로젝트 루트의 [README.md](../README.md)가, 연구 설계는 [project_plan.md](../project_plan.md)가 다룬다. 이 문서의 괄호 안 번호(예: 2.3, 4.4)는 project_plan.md의 절 번호다.

> **갱신 규칙.** `ventflow/` 아래에 `.py` 파일을 추가하거나 지우거나 옮기면 이 문서의 해당 표도 함께 고친다. [tests/test_package_docs.py](../tests/test_package_docs.py)는 모든 `.py` 파일이 이 문서에 경로로 적혀 있는지, 이 문서에 적힌 경로가 실제로 있는지를 검사한다. 따라서 문서를 고치지 않으면 `python -m pytest`가 실패한다. 파일의 역할이 크게 바뀐 경우에도 설명을 고친다. 마지막 전체 점검: 2026-11-27.

## 1. 전체 흐름

VentFlow는 MIMIC-IV에서 판단 사례를 만들고, 사례마다 결정 직전 48시간 이력 $H$와 결정 $a$(0 extubation, 1 유지)를 조건으로 이후 24시간 경과 $Y$를 생성한다. 패키지는 다음 순서로 자료와 모델을 다룬다.

```
PostgreSQL (MIMIC-IV, 읽기 전용)
  │  data/        코호트·판단 사례, 관측값, 시간별 support_state, treatment 추출
  ▼
data/m1/, data/m2/ (parquet, 버전 관리 제외)
  │  features/    관측값 → 정규화된 사례(CaseExample) 조립
  ▼
models/  ←  train.py      이력 인코더 + 상태·treatment 사슬 + 연속값 generator(NF 또는 FM) 학습
  │
  ├─ generation.py, guidance/   결정 조건 생성(direct conditioning, guidance)
  ├─ evaluate.py, evaluation/   검증·테스트 분할 채점, 기준선 비교, 진단
  └─ review/                    연구자용 사례 검토 화면, treatment 지정 시나리오
  ▼
outputs/<run>/ (체크포인트, 지표, 화면, 버전 관리 제외)
```

모든 모듈은 화면에 집계만 출력한다. 환자 단위 결과는 `data/`와 `outputs/`에만 저장한다(2.5).

## 2. 최상위 파일

| 파일 | 역할 |
|---|---|
| [__init__.py](__init__.py) | 패키지 표시. 내용은 docstring 한 줄이다. |
| [train.py](train.py) | **학습 CLI.** `data/m1/`, `data/m2/`를 읽어 사례를 조립하고 모델을 학습한 뒤 `outputs/<run>/model.pt`와 `report.json`을 저장한다. 학습 중에는 epoch마다 `checkpoint.pt`를 덮어쓰고(끝나면 지움), 끊긴 학습은 같은 인자에 `--resume`을 붙여 이어 돌린다(`scripts/run_experiments.py --resume`은 체크포인트가 있는 학습에만 붙인다). `--strategy`(결정 $a$를 조건으로 넣는 direct conditioning), `--discrete-states`(support_state·death를 이산 상태 사슬로), `--treat-chain`(시간별 treatment 사슬), `--generator`(연속값 generator NF/FM 선택), `--fm-arch`(FM velocity 구조 attn/mix), `--fm-prior`(FM base noise 중심 none/locf), `--fm-noise`·`--fm-noise-params`(FM base noise 공분산 iid/gp), `--cfg-drop`(NF·FM의 classifier-free guidance 학습), `--treat-inputs`($t_0$ 이전 treatment를 이력 토큰으로), `--abrupt*`(급변 점수 조건), `--derived-inputs`(유도 지표 이력), `--query-self-attn`(예전 질의 self-attention 구조) 등을 받는다. |
| [fit_fm_noise.py](fit_fm_noise.py) | **CLI.** FM 상관 base noise(`--fm-noise gp`)의 모수 추정. 학습한 FM mix 모델의 평균 head로 학습 분할의 조건부 잔차를 계산하고, 같은 사례·같은 변수 짝의 잔차 상관을 시간 차이별로 모아 변수마다 $(1-\eta_v)[\rho_v + (1-\rho_v)e^{-\Delta t/\ell_v}]$(nugget + 사례 공통 성분 + 시간 AR(1))를 맞춘다. `--cross`면 같은 시각의 변수 간 잔차 상관 행렬 $R$도 추정한다(모델은 $R^{1/2}$로 변수별 GP를 섞는다, linear model of coregionalization). `outputs/<run>/fm_noise.json`을 쓰고, train.py가 `--fm-noise-params`로 읽는다. |
| [evaluate.py](evaluate.py) | **평가 CLI.** 학습한 모델을 검증(`--split test`이면 테스트) 분할에서 채점하고 LOCF·확률적 LOCF 기준선과 비교한다. `--grid`는 1시간 격자 생성으로 상태·event 지표를, 기본 모드는 실제 측정 시각에서 연속 지표를 낸다. `--classifier`(classifier guidance), `--constrained`(state-constrained conditioning), `--cfg-w`(CFG 세기), `--treat-w`(처치 guidance 세기), `--fix-treat`(실제 처치 고정), `--propensity`·`--positivity-min`(positivity 범위 제한), `--n-boot`(환자 단위 bootstrap) 등을 받는다. 결과는 `outputs/<run>/` 아래 CSV·JSON이다. |
| [generation.py](generation.py) | 결정 조건 모델의 생성과 정합성 필터. 같은 $H$에 결정 $a$를 넣어 생성하고, 첫 1시간 support_state가 결정과 모순되는 표본(extubation인데 침습 환기, 유지인데 침습 환기 아님, 단 +1h 사망은 두 결정 모두와 맞음)을 버린 뒤 다시 뽑아 채운다. 사례별 버린 비율을 기록한다. `evaluate.py`와 `review/`가 쓴다. |

## 3. `config/`: 설정

| 파일 | 역할 |
|---|---|
| [config/__init__.py](config/__init__.py) | `select_device`, `seed_everything`을 내보낸다. |
| [config/device.py](config/device.py) | 장치 선택(`auto`이면 CUDA → MPS → CPU)과 Python·NumPy·PyTorch seed 고정(8장). |
| [config/settings.py](config/settings.py) | 환경 변수나 프로젝트 루트의 `.env`에서 DB 접속 정보를 읽는다(2.1). 비밀번호는 출력하거나 기록하지 않는다. |

## 4. `data/`: MIMIC-IV 추출

이 디렉토리의 CLI는 루트 README의 "데이터 준비" 순서대로 실행한다. 앞 단계를 다시 실행하면 뒤 단계도 다시 실행해야 한다. 뒤 단계 파일이 사례 표의 행 순서를 따르기 때문이다.

| 파일 | 역할 | 산출 |
|---|---|---|
| [data/__init__.py](data/__init__.py) | 빈 패키지 표시. | – |
| [data/db.py](data/db.py) | PostgreSQL 연결. 모든 세션을 읽기 전용으로 연다(2.1). | – |
| [data/check_db.py](data/check_db.py) | **CLI.** DB 접속과 필요한 테이블 존재를 점검한다. 환자 단위 행은 읽지 않고 스키마와 행 수 추정치만 본다. | 화면 출력 |
| [data/queries.py](data/queries.py) | M1에 필요한 SQL 조회(ICU 입실, 환기 구간, 기도 시술, code status). 결과는 환자 단위 자료이므로 `data/` 아래에만 저장한다. | – |
| [data/cohort.py](data/cohort.py) | **CLI(M1).** 코호트 선정과 판단 사례(extubation `action=0`, 유지 `action=1`) 구성, 환자 단위 70/15/15 분할(seed 7), 24시간 기술 결과를 만든다(2.2, 2.3). `--refresh`면 DB에서 다시 조회한다. | `data/m1/cases.parquet`, `raw/*.parquet`, `report.json` |
| [data/variables.py](data/variables.py) | 관측 변수 정의: 이름, 출처 itemid, 단위 변환, 허용 범위(2.4, 4.1, 4.4). 허용 범위는 기록 오류를 거르는 생리적 한계로, 정규화 중심·척도와는 다르다. | – |
| [data/observations.py](data/observations.py) | **CLI.** chartevents·labevents에서 관측값을 한 번의 스캔으로 뽑아 단위 변환·범위 필터를 적용하고 `available_time`(저장 시각)을 붙인다. 혈액가스는 동맥혈 검체만 남긴다. NE equivalent도 추출한다(2.4). | `data/m2/obs.parquet`, `obs_text.parquet`, `ne_equivalent.parquet`, `obs_report.json` |
| [data/readiness.py](data/readiness.py) | **CLI.** 각 $t_0$의 weaning readiness 표시(선정 기준 아님)와 변수별 결측률·측정 빈도를 학습 표집 규칙으로 뽑은 사례에서 낸다(2.2, 11.1). | `cases.parquet`의 `ready_*` 열, `data/m1/obs_summary.json` |
| [data/support.py](data/support.py) | **CLI.** 시간별 support_state(0 room air, 1 low-flow oxygen, 2 HFNC, 3 NIV, 4 invasive ventilation)와 death, 학습 목표용 FiO₂ 환산값을 만든다(4.4). | `data/m2/hourly_states.parquet`, `fio2_effective.parquet`, `support_summary.json` |
| [data/extra_inputs.py](data/extra_inputs.py) | **CLI.** 추가 입력(SBT·NIF·RSBI·cuff leak, 진정제·마약성 진통제, 이전 입원 동반 질환, SBP·DBP, 수액, 근이완제, 소변량, 체중·키)을 추출한다. `train --more-inputs`가 이탈 평가·소변량·체중·키를 입력으로 쓰고, `treatments.py`·`therapy.py`가 진정제·수액·근이완제 기록을 쓴다. | `data/m2/extra/*.parquet` |
| [data/therapy.py](data/therapy.py) | **CLI.** 시간별 처치 채널(FiO₂, PEEP, 압력 지지, 설정 호흡수, 설정 일회호흡량, 수액량, 승압제 평균 용량, 진정제·근이완제 on/off)을 구간 범주로 만든다. 처치 채널 사슬(`train --therapy-chain`)의 학습 목표이고, 실제값과 대조할 때 `evaluate --fix-treat`이 이 실제 처치로 고정해 생성한다. 수액·승압제·근이완제 시간별 이력 토큰도 만든다. | `data/m2/therapy_case_hourly.npy`, `therapy_obs.parquet` |
| [data/treatments.py](data/treatments.py) | **CLI.** 시간별 treatment(sedative 지속 주입 on/off, vasopressor on/off)를 사례별 비트열과 입실별 시간 관측으로 만든다(11.4). 한 시간 창 $(t-1h, t]$에 주입 구간이 조금이라도 겹치면 on이다. | `data/m2/treat_case_hourly.parquet` 등 |

## 5. `features/`: 사례 조립

| 파일 | 역할 |
|---|---|
| [features/__init__.py](features/__init__.py) | 빈 패키지 표시(docstring만). |
| [features/transforms.py](features/transforms.py) | 변수 유형별 변환(identity, log, slog1p, logit, ordinal, binary), 학습 때만 출력에 넣는 dequantization 잡음, 학습 분할 기준 중심·척도(중앙값, IQR/1.349)(4.1). |
| [features/dataset.py](features/dataset.py) | 관측값을 `CaseExample`로 조립한다(4.1–4.4, 2.3). 유지 사례가 수십만 건이라 입실별 배열만 메모리에 두고, epoch마다 표집한 사례만 그때 조립한다. 이력 토큰($[t_0-48h, t_0]$, $t_0$까지 저장된 값), 출력 변수별 anchor, 질의, 상태 경로, 정적 공변량을 만든다. `FeatureSpace`(학습 분할로 정한 특성 공간), `CaseAssembler`, `sample_cases`(extubation 전부 + 환자별 유지 최대 K개)가 핵심이다. |
| [features/derived.py](features/derived.py) | 짝지은 관측으로 만든 유도 지표 이력 토큰(P/F, S/F, ROX, VE_corr, f/VT). `train --derived-inputs`에서 쓴다. 저장 시각은 두 값 중 늦은 쪽이라 이력 규칙(4.1)이 그대로 지켜진다. |
| [features/abrupt.py](features/abrupt.py) | 급변 점수: $t_0$ 전후 6시간의 HR·MAP·SpO₂·RR 평균·변동 변화를 유지 사례 기준으로 표준화한 크기 A와, 이를 정규 점수로 바꾼 s. 실제 경과와 생성 경과에 같은 함수를 쓴다. `AbruptReference`가 정의(변수, 구간)를 함께 저장해 예전 체크포인트도 그 정의대로 쓴다. |

## 6. `models/`: 모델

| 파일 | 역할 |
|---|---|
| [models/__init__.py](models/__init__.py) | `CaseExample`, `ForecastBatch`, `collate_examples`, `ModelConfig`, `ForecastModel`, `ContinuousGenerator`, `build_generator`, `build_model`을 내보낸다. |
| [models/batch.py](models/batch.py) | 모델 입력 형식. `CaseExample`(사례 하나)과 `ForecastBatch`(padding한 배치), `collate_examples`. 값은 이미 정규화된 상태이며, 이 모듈은 텐서를 묶고 장치로 옮기기만 한다. |
| [models/config.py](models/config.py) | 예측 모델 설정 `ModelConfig`. 골격(인코더·사슬)과 연속값 generator(NF: `n_flow_blocks`·`sita_*`, FM: `fm_*`)의 항목을 한 평평한 dict로 체크포인트 `config`에 저장하고, 예전 체크포인트의 빠진 키는 `from_dict`가 채운다. |
| [models/encoder.py](models/encoder.py) | 이력 인코더(정적 토큰, anchor 토큰, 48시간 이력 토큰을 Transformer encoder로 요약한 memory)와 질의 decoder(질의마다 memory에 cross-attention해 flow 조건 $h_k$를 만듦). 기본값은 질의끼리 self-attention하지 않는 구조다. 질의 self-attention은 측정 패턴을 통해 격자 생성을 중증 쪽으로 치우치게 했다. `ModelConfig`가 구조 설정이다. |
| [models/model.py](models/model.py) | 예측 모델의 공통 골격 `ForecastModel`: 이력 인코더, 상태·treatment 사슬, classifier-free guidance(cfg_drop), 생성 순서(상태 → treatment → 연속값)를 맡고 연속값은 등록된 연속값 generator에 맡긴다. `build_model(cfg)`가 `cfg.generator`에 맞는 generator를 끼운 완성 모델을 돌려준다. `n_strategies = 2`면 결정 조건 모델이다. 체크포인트 표기는 `"architecture": "forecast_model"`이고 예전 표기 `"profiti"`도 읽는다(매개변수 키는 같다). ProFITi라는 이름은 NF generator(nf.py)에만 쓴다. |
| [models/generator.py](models/generator.py) | 연속값 generator의 공통 인터페이스 `ContinuousGenerator`(`loss`·`decode`·`guidance_log_ratio`)와 등록부(`register`, `build_generator`). NF와 FM은 이 인터페이스만 달리 구현하므로 NF 대 FM 비교는 연속값 generator만 다른 비교다. |
| [models/nf.py](models/nf.py) | NF 연속값 generator `ProFITiFlow`("nf"): ProFITi conditional triangular normalizing flow. 블록은 조건부 affine → SITA → Shiesh이고, SITA는 행 대각 우세($\sum_j \lvert A_{kj}\rvert < \rho A_{kk}$)로 긴 생성 질의에서도 inverse가 발산하지 않게 한다. 정확한 로그 밀도를 내므로 classifier-free guidance는 밀도 비 재표집(`guidance_log_ratio`)으로 한다. |
| [models/states.py](models/states.py) | support_state·death를 합친 6상태(0–4, 5 사망)의 시간별 autoregressive 범주 사슬 $p(S_h \mid S_{<h}, H, a)$(`StateDecoder`), 시간별 treatment 사슬 $p(T_h \mid T_{<h}, S, H, a)$(`TreatDecoder`), 처치 채널 사슬(`TherapyDecoder`)과 처치를 generator에 넣는 `TherapyCondition`·`TherapyWindow`(지연·t₀ 대비 변화, FiLM용), 상태 경로를 연속 flow 조건에 넣는 `PathConditioner`, 급변 점수 조건(`AbruptEmbed`, `AbruptFiLM`). 사망은 흡수 상태다. |
| [models/grafiti.py](models/grafiti.py) | GraFITi 그래프 encoder(Yalavarthi et al., 2024). 채널과 시각을 node로, 관측을 edge로 두고 이웃 attention 층을 쌓아 질의별 조건을 만든다. `train --history-encoder grafiti-original`의 비교용 encoder다. |
| [models/fm.py](models/fm.py) | 조건부 Flow Matching 연속값 generator. NF와 같은 골격(인코더·조건)을 쓰고 flow 대신 velocity field $v_\theta(y_\tau, \tau; h)$를 학습한다(`cfm_loss`). 생성은 midpoint method 적분(`integrate`)이며, classifier-free guidance와 처치 guidance(처치만 모르는 조건과의 속도 차이를 키움)를 지원한다. `therapy_film`이면 `MixVelocityField`가 처치 표현으로 층마다 FiLM 조절한다. velocity 구조는 `fm_arch`로 고른다. `attn`(`VelocityField`, 예전 기본)은 질의끼리 self-attention해 측정 패턴을 볼 수 있고, `mix`(`MixVelocityField`)는 질의별 pointwise 네트워크가 중심을 정하고 잔차에 거는 유계 선형 mixing이 상관을 맡아 측정 패턴이 중심을 옮기지 못하게 한다. base noise의 공분산은 `fm_noise`로 고른다(`iid` 또는 같은 변수 질의끼리 사례 공통 + 시간 AR(1) 상관을 둔 `gp`, `correlated_noise`). base noise의 중심은 `fm_prior`로 고른다(`none` 또는 마지막 관측값 중심의 `locf`). 이것들을 묶은 `FMGenerator`("fm")가 `ProFITiFlow`와 같은 인터페이스(models/generator.py)로 `ForecastModel`에 붙는다. |
| [models/training.py](models/training.py) | 학습 루프와 체크포인트. 질의당 평균 NLL 손실, extubation 사례 가중치(`ext_weight`), 검증 NLL early stopping, 성분별 epoch 선택, CPU 텐서 체크포인트 저장·읽기(5.3, 8장). |

## 7. `guidance/`: 결정을 사후에 conditioning하는 생성

결정 없이 학습한 $p(Y \mid H)$ 위에서 결정별 시나리오를 만드는 방법을 모았다. 이론은 [보고서](../docs/report.md) 부록 A.5을 본다.

| 파일 | 역할 |
|---|---|
| [guidance/__init__.py](guidance/__init__.py) | 하위 모듈 안내(docstring만). |
| [guidance/grid.py](guidance/grid.py) | 분류기 입력 격자(HR·MAP·RR·SpO₂의 1시간 격자)와 생성 시 필요한 질의 추가. 결정과 직접 얽힌 support_state, FiO₂, 측정 빈도가 결정별로 다른 혈액가스는 넣지 않는다. |
| [guidance/classifier.py](guidance/classifier.py) | 결정 분류기 $p_\phi(a \mid H, Y)$. 기반 모델의 이력 인코더를 고정하고 attention pooling과 격자 MLP만 학습한다. `n_grid_vars = 0`이면 이력만 보는 propensity 분류기 $p(a \mid H)$다(`propensity_extubation`). |
| [guidance/train_classifier.py](guidance/train_classifier.py) | **CLI.** 분류기 학습, temperature scaling, 보정 지표(AUROC, log loss, Brier, ECE), 측정 패턴 누출 점검. `--propensity`면 positivity용 $p(a \mid H)$를 학습한다. 산출은 `outputs/<run>/classifier.pt`. |
| [guidance/physiology.py](guidance/physiology.py) | **CLI.** FM 생성 중 생리 변수 classifier guidance. 경로 위 중간 시점 $\tau$의 생리 변수 격자와 $\tau$를 받아 결정을 예측하는 시간 의존 분류기를 학습하고, 생성 중 그 gradient를 velocity에 더한다(`evaluate --physiology-comparison --physiology-classifier`). |
| [guidance/sampler.py](guidance/sampler.py) | 결정별 표본 추출기. `GuidedSampler`(classifier guidance: importance resampling + 정합성 필터, ESS·버린 비율 진단), `ConstrainedSampler`(state-constrained conditioning: 첫 시각 상태 분포를 잘라 재정규화), `CFGSampler`(NF의 classifier-free guidance: 정확한 밀도 비로 importance resampling). |

## 8. `evaluation/`: 지표와 진단

| 파일 | 역할 |
|---|---|
| [evaluation/__init__.py](evaluation/__init__.py) | 빈 패키지 표시. |
| [evaluation/forecast.py](evaluation/forecast.py) | 연속·순서형 1차 지표(7장). 표본 기반 CRPS, LOCF와 확률적 LOCF(`ResidualLOCF`: 마지막 값 + 변수 × 경과 시간 구간별 잔차 분포) 기준선, 환자 평균 요약, 환자 단위 cluster bootstrap 구간. 시간대는 0–1, 0–6, 6–12, 12–24h다. |
| [evaluation/events.py](evaluation/events.py) | 생성 후처리(사망 단조, 사망 뒤 값 지우기, room air FiO₂ 0.21)와 event 판정(death, reintubation, rescue ventilation, respiratory failure 등, 4.4). 생성 표본과 실제 관측에 같은 함수를 적용한다. 실제 추적이 24시간 전에 끝나면 censoring으로 NaN을 준다. |
| [evaluation/pairs.py](evaluation/pairs.py) | 생성 표본의 시간·변수 간 결합 구조 진단. 관측된 사례·시간의 짝(같은 변수 연속 두 시간, 같은 시간 두 변수)에서 관측과 생성의 상관, 변화량 SD, 꼬리 지속 비율(두 시간 모두 임계값을 넘는 비율 / 첫 시간이 넘는 비율)을 비교한다. 값 하나하나의 분포가 맞아도 "2시간 연속"이나 "동시" 기준 event가 어긋나는 원인을 본다. evaluate.py가 `heldout_pairs_*.csv`로 쓴다. |
| [evaluation/abrupt.py](evaluation/abrupt.py) | **CLI.** 모델 학습 전, 자료만으로 급변 가정을 검증한다. extubation 사례의 급변 정도가 유지보다 큰지, 평탄군과 급변군이 갈리는지, 이력만으로 급변을 예측할 수 있는지(GBM)를 본다. `--extra`면 분석 전용 추가 입력 묶음의 기여도를 비교한다. |
| [evaluation/abrupt_head.py](evaluation/abrupt_head.py) | **CLI.** 급변 조건 모델의 급변 점수 예측기 $p(s \mid H, a)$를 생성 없이 진단한다(순위 상관, AUROC, NLL, 80% 구간 coverage). |
| [evaluation/extra_features.py](evaluation/extra_features.py) | 분석 전용 추가 입력을 사례별 이력 특성(승압제, 진정제, 동반 질환, weaning 검사, 유도 지표)으로 바꾼다. `evaluation/abrupt.py --extra`에서만 쓴다. 모델 입력이 아니다. |

## 9. `review/`: 연구자용 화면과 시나리오

이 디렉토리의 산출물은 환자 단위 자료를 담으므로 로컬에서만 연다(2.5).

| 파일 | 역할 |
|---|---|
| [review/__init__.py](review/__init__.py) | 하위 모듈 안내(docstring만). |
| [review/forecaster.py](review/forecaster.py) | 모델과 무관한 생성 인터페이스 `Forecaster`(이름, 조건 목록, `sample`)와 어댑터 등록(`register`, `load_forecaster`). 새 모델은 이 프로토콜을 구현해 체크포인트의 `architecture` 값에 연결하면 `export.py`를 고치지 않고 화면에 나온다. |
| [review/context.py](review/context.py) | 검토 화면용 실제 자료 적재와 사례별 표시 자료(원래 단위, $t_0$ 기준 상대 시각). 날짜와 ID는 화면에 넣지 않는다. |
| [review/experiment_results.py](review/experiment_results.py) | 실험 2 공통 경로 비교(direct conditioning, 경로를 보는 결정 없는 FM과 보지 않는 결정 없는 FM의 guidance On/Off)의 변수별 집계 결과와 진행 상황을 읽어 화면용 자료로 만든다. |
| [review/export.py](review/export.py) | **CLI.** 사례 선택 → 모델별·조건별 격자 생성 → event 확률·급변 지수 요약 → `review.html`. `--subjects`로 특정 환자를 고를 수 있으며, 화면에는 P1, P2 같은 번호만 넣는다. |
| [review/abrupt_view.py](review/abrupt_view.py) | **CLI.** 임의 환자 30명의 입실 전체 급변 점수 히트맵, 호흡 지원 상태, 바이탈(입실 전체 + 48시간 상세). `--serve`면 127.0.0.1 서버가 누른 시점의 발관·유지 24시간 예측 범위를 생성한다. 예측 시점은 기본으로 ICU 입실 후 24시간부터다(`--min-icu-hours`, 코호트는 48시간). 기본 모델은 re_v21이다. 실험 2 체크포인트(re_v21, exp2_fm_base, exp2_fm_pathfree)가 있으면 Forecast에서 모델과 생리 guidance On/Off를 바꾸어 같은 시점의 생리 경과를 비교한다. 실험 1 체크포인트(re_v21, exp1_nf, grafiti_nf)가 있으면 같은 선택 상자의 Experiment 1 묶음에서 Transformer FM·Transformer NF·GraFITi NF를 고른다. 모델을 고르는 동안에는 같은 시점에 모델마다 같은 난수를 쓴다. |
| [review/early_cases.py](review/early_cases.py) | 뷰어 전용. 고른 입실에 코호트 규칙 중 ICU 입실 후 시간 조건만 줄여 이른 판단 사례를 더하고, 사례별 시간별 상태·처치 비트·처치 채널을 같은 함수로 만든다. 학습·평가 자료는 바꾸지 않는다. |
| [review/scenarios.py](review/scenarios.py) | **CLI.** treatment 사슬 모델(`--treat-chain`)에서 treatment를 지정한 생성(vasopressor·sedative 24시간 유지 대 중단). 같은 난수를 공유해 사례별 차이가 treatment 지정만의 효과가 되게 한다. 이 차이는 관찰 연관성의 재현이며 인과 효과 추정이 아니다(보고서 §4.2). |

## 10. 관련 위치

| 위치 | 내용 |
|---|---|
| [../tests/](../tests/) | 합성 입력으로 동작하는 테스트(`synthetic.py`가 가짜 자료를 만든다). 실제 환자 자료 없이 실행된다. |
| [../scripts/build_code_appendix.py](../scripts/build_code_appendix.py) | 보고서 부록 C(핵심 코드와 각주)를 만드는 스크립트. |
| [../scripts/summarize_exp2.py](../scripts/summarize_exp2.py) | 실험 2(발관 조건화) 비교군의 발관 사례 state skill·폐기율·ESS를 한 표(`outputs/exp2_summary_<split>.csv`)로 모은다. 기준선은 발관을 이미 아는 관측 상태 비율이다. |
| [../scripts/compose_checkpoint.py](../scripts/compose_checkpoint.py) | 두 run의 체크포인트에서 상태·처치 사슬과 흐름 성분을 골라 하나의 모델로 합친다(다시 학습하지 않음). 두 성분이 매개변수를 공유하지 않는 모델(`separate_components`)에서만 쓴다. |
| [../docs/](../docs/) | 보고서(이론 부록 포함), 핵심 코드 부록, 실험 기록. |
