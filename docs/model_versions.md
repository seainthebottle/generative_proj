# 전략 조건 모델 버전 기록 (strategy_v2 – v8)

나중에 참고하기 위한 정리다. 수치는 모두 `outputs/<run>/`의 검증 분할(val, 사례 4,603 중 발관 302, 환자 발관 288·유지 1,099) 결과이며, seed 7 한 번씩만 학습했다. 발관 쪽 skill 차이 0.01–0.02는 잡음 범위일 수 있다.

`outputs/`는 git에 올라가지 않는다(.gitignore). 모델 파일이 지워지면 이 문서와 커밋만 남는다.

## 한눈에

| run | 학습 시각 | 코드(커밋) | 구조 | 주 지표 판단 |
|---|---|---|---|---|
| strategy_v2 | 11-25 02:18 | `53de5c1` | 상태도 흐름(dequantization 0.5) + 질의 self-attn | 격자에서 붕괴. 버림 |
| strategy_v3 | 11-25 16:18 | `9370ab1` | 이산 상태 사슬(ctx 구조, 공유 인코더) | 격자 채점 없음. 환자 구분 약함 |
| strategy_v4 | 11-25 17:29 | `266f1bb` | 사슬 = 인과 decoder + 전용 인코더, 성분별 epoch | 격자에서 연속 값이 중증 쪽으로 치우침 |
| strategy_v5 | 11-25 19:09 | `a61ed1f` | v4 − 질의 self-attn | 기준선. 발관 초반 skill 최고 |
| strategy_v6 | 11-25 21:36 | `d95772b` | v5 + 급변 점수 s 조건(HR·MAP·SpO₂) | **유지 skill 최고, 발관 RF 과대 가장 적음** |
| strategy_v7 | 11-26 00:19 | `d4d8566` | v6 + s에 RR 추가 + 흐름 FiLM 조건 | val NLL 최저이나 격자 지표는 v6보다 약간 나쁨 |
| strategy_v8 | 11-26 11:00 | `51e0c48` | v6 기반: 급변 예측기 가중 20·이전 구간 통계, 유도 지표 토큰 | 급변 예측기·유지 RF 보정 개선, 유지 상태 skill·사망은 v6보다 나쁨 |

학습 시각은 `model.pt` 수정 시각이다. 커밋은 그 시점에 쓰인 코드로, 학습 직후 커밋된 경우(v3, v4)도 포함한다. 각 커밋에는 run 이름과 같은 로컬 git tag(`strategy_v2` … `strategy_v8`)가 붙어 있다(2026-11-26).

### 커밋·태그 규칙 (v8부터)

- 커밋 메시지 맨 앞에 어느 버전의 코드인지 적는다: `[strategy_v8] …`. 다음 학습 run을 위한 변경이면 그 run 이름을, 평가·화면처럼 모델과 무관한 변경이면 `[공통]`을 쓴다.
- 기존 버전을 바탕으로 고친 모델도 새 번호를 붙이고, 기반 버전을 이 문서에 적는다(예: strategy_v8 = v6 기반).
- run을 학습한 코드의 커밋에 run 이름으로 annotated tag를 붙인다: `git tag -a strategy_v8 <커밋> -m "strategy_v8 학습에 쓴 코드"`.
- 이 문서의 표에 행을 추가한다.

### strategy_v8 (v6 기반)

v6 구조(급변 점수 HR·MAP·SpO₂, FiLM 없음)를 현재 코드에서 재현하고(`--abrupt-vars hr,map,spo2`), 급변 점수 예측기와 입력을 고쳤다. 재현 run(`strategy_v6_rep`) 없이 v8만 학습해 v6과 직접 비교했다(seed 1개).

```
python -m ventflow.train --run strategy_v8 --strategy --discrete-states --abrupt --no-abrupt-film --abrupt-vars hr,map,spo2 --abrupt-weight 20 --abrupt-pre --derived-inputs all --epochs 80
```

- 결과(2026-11-26): 급변 예측기 순위 상관 0.378 [0.27, 0.48], AUROC 0.739(v6 0.316, 0.713, GBM 기준선 0.406, 0.730). 그러나 생성 경로의 급변 점수 비례도는 그대로(발관 spearman 0.454, slope 0.218 대 v6 0.469, 0.233). 유지 경로 respiratory_failure·고탄산성의 예측 비율과 Brier가 나아졌고(걸러내기의 유도 지표 결과와 같은 방향), 발관 PaCO₂ 치우침이 줄었다(12–24h −2.66 → −1.82 mmHg). 유지 상태 skill은 0.017–0.026 낮고, 사망 예측이 나빠졌다(유지 예측 0.027 대 관측 0.049, 발관 Brier 0.0099 대 v6 0.0049).
- 해석: v5·v7·v8의 유지 상태 skill이 0.13/0.17/0.175 근처로 모이고 v6만 0.15/0.19/0.19다. v6의 유지 skill이 seed 운일 수 있어, seed 반복 없이는 v8이 나빠졌다고 단정할 수 없다.

- 입력 후보: 유도 지표(P/F, S/F, ROX, VE_corr), 계산한 f/VT, 이탈 평가 기록(SBT 등, 계획서 4.1 전환 기록 2026-11-26).
  - 급변 정도 예측으로 걸러낸 결과(2026-11-26, `abrupt.py --extra --maintain-per-patient 4`): 모델에 새로 들어갈 묶음(유도 지표·f/VT·SBT)은 순위 상관 +0.00–0.02로 seed 흔들림(0.01–0.03)과 구분되지 않음. 오른 묶음은 진정제(+0.044–0.048)뿐이다. (정정 2026-11-26: 진정제·승압제는 계획서 4.1에 입력으로 적혀 있으나 구현되지 않아 v2–v8 모델 입력에 없다. 처치 생성 작업에서 넣는다.) 이력만으로 낸 상한은 순위 상관 0.40–0.45.
  - event 예측으로 걸러낸 결과(⑤, `extra_events.csv`, 2026-11-26): 구간이 0을 넘은 개선은 유도 지표의 유지 경로 고탄산성(Brier skill +0.043 [0.020, 0.068])과 respiratory_failure(+0.031 [0.013, 0.048]), f/VT의 발관 고탄산성(AUROC +0.062 [0.013, 0.127], event 10건), 전부 넣은 묶음의 유지 사망(AUROC +0.083, 대부분 승압제·진정제. 이 둘은 모델 입력에 없다). 재삽관은 어느 묶음도 유의하지 않음(+derived +0.038 [−0.016, 0.096], event 32건). SBT는 발관 event에 유의한 개선 없음. 동반 질환은 효과 없음.
  - 판단: 유도 지표(P/F·S/F·ROX·VE_corr)와 f/VT를 입력에 넣는다. SBT·동반 질환은 넣지 않는다.
- 급변 점수 예측기 진단(`ventflow.evaluation.abrupt_head`, 검증 분할 발관 301건): v6 순위 상관 0.316 [0.20, 0.41], AUROC 0.713 대 GBM 기준선 0.406, 0.730. v7 0.264, 0.657 대 0.371, 0.674. 모델 예측기가 GBM보다 순위 상관 약 0.09–0.11 낮다. 보정은 맞음(cover80 0.78–0.81). 예측 평균의 퍼짐 sd_mu 0.32–0.37, 평균 σ 0.86–0.98.
  - 판단: 손실 가중치와 t₀ 이전 구간 통계 직접 입력으로 GBM 수준까지 올릴 여지가 있다. 혼합분포 head는 보정이 맞아 뒤로 미룬다.

### 급변 점수 폐기, guidance 재평가 (2026-11-26)

- 급변 점수 조건(`--abrupt`)은 새 run에서 쓰지 않는다(계획서 5.2). 코드는 v6–v8 체크포인트용으로 남긴다.
- guidance 재평가: 축소 설정(`--epochs 12`)에서 세 방식을 같은 격자 평가로 비교한다(계획서 11.4). 상태 제약 조건화(`evaluate --constrained`)를 새로 넣었다.
  - 작은 시험(환자 300명, 1 epoch): 분류기 guidance는 발관 사례에서 제안 표본의 97%를 버렸고(ESS 2.5%, 실패 3건), 상태 제약 조건화는 버리는 표본이 없다.

## 주 지표: 격자 상태 Brier skill (`heldout_state_brier_val_grid.csv`)

관측 비율 기준선 대비 skill. 높을수록 좋다. 유지 0–1h는 모든 버전이 −0.02로 같아 뺐다.

| 전략 | 구간 | v2 | v4 | v5 | v6 | v7 | v8 |
|---|---|---|---|---|---|---|---|
| 발관 | 0–1h | −0.76 | 0.112 | **0.125** | 0.067 | 0.110 | 0.036 |
| 발관 | 0–6h | −1.66 | **0.097** | 0.089 | 0.070 | 0.084 | 0.077 |
| 발관 | 6–12h | −1.86 | 0.074 | 0.089 | 0.078 | 0.073 | **0.091** |
| 발관 | 12–24h | −1.61 | 0.070 | **0.075** | 0.067 | 0.061 | 0.071 |
| 유지 | 0–6h | −0.02 | 0.107 | 0.126 | **0.150** | 0.131 | 0.126 |
| 유지 | 6–12h | −0.13 | 0.160 | 0.174 | **0.189** | 0.171 | 0.163 |
| 유지 | 12–24h | −0.24 | 0.176 | 0.178 | **0.189** | 0.175 | 0.172 |

v3은 격자 채점이 없다(실제 질의 채점: 발관 0.06–0.09, 유지 0.11–0.14).

## event (격자, `heldout_events_val_grid.csv`)

예측 비율 / 관측 비율. v4까지는 ABG 기준을 매시간 판정해 respiratory_failure가 크게 부풀었으므로 v5부터만 비교한다(커밋 `a61ed1f`, `--abg-every 6`).

| event | 관측 | v5 | v6 | v7 | v8 |
|---|---|---|---|---|---|
| 발관 respiratory_failure | 0.108 | 0.255 | **0.178** | 0.202 | 0.191 |
| 발관 rf_hypercapnic | 0.043 | 0.166 | **0.091** | 0.115 | 0.096 |
| 발관 rf_hypoxemic_pao2 | 0.019 | 0.062 | **0.043** | 0.055 | 0.060 |
| 발관 reintubation | 0.106 | 0.059 | 0.072 | 0.079 | **0.085** |
| 유지 respiratory_failure | 0.159 | 0.270 | 0.287 | 0.270 | **0.227** |
| 유지 rf_hypercapnic | 0.110 | – | 0.222 | – | **0.170** |
| 유지 death | 0.049 | 0.043 | 0.041 | 0.045 | 0.027 |

6시간마다 판정하면 모든 버전이 respiratory_failure를 과대 예측하며, 대부분 고탄산성(PaCO₂) 기준에서 온다.

**실제 ABG 시각에서만 판정(`_abgobs`, 커밋 `5c34840`, 2026-11-26):** 같은 생성 표본을 사례마다 실제로 ABG를 잰 시각에서만 판정하면 과대 예측이 사라진다. 6시간마다 판정한 과대 예측은 대부분 판정 기회(격자 4회/24h 대 실제 발관 약 1.2회, 유지 약 2회) 차이에서 온 것이다.

| event (_abgobs) | 관측 | v6 | v8 |
|---|---|---|---|
| 발관 respiratory_failure | 0.108 | 0.102 | 0.097 |
| 발관 rf_hypercapnic | 0.043 | 0.027 | 0.027 |
| 발관 rf_hypoxemic_pao2 | 0.019 | 0.019 | 0.023 |
| 유지 respiratory_failure | 0.159 | 0.177 | 0.144 |
| 유지 rf_hypercapnic | 0.110 | 0.119 | 0.097 |

- 예측 비율(보정) 비교에는 `_abgobs`가 공정하다. 다만 `_abgobs`의 Brier·구분력은 "ABG를 쟀는가"라는 측정 기회 정보를 채점에 쓰므로(ABG가 없는 사례는 예측·관측 모두 0) 기준선보다 좋게 나온다. 구분력 비교는 6시간 판정 행으로 한다.
- 발관 고탄산성은 `_abgobs`에서 오히려 약간 낮다(0.027 대 0.043).

## 연속 변수 CRPS (격자)

v5–v8 사이 차이는 작다. v7/v6 비율은 평균 1.00(0.91–1.05), v8/v6은 0.99(0.84–1.15: HR 0.88·GCS 0.93·FiO₂ 0.93이 낫고 death 1.15가 나쁨)이다. HR·lactate는 v7이 낫고, PaO₂·PaCO₂·RR은 v6이 약간 낫다. v4는 질의 self-attn 때문에 12–24h에서 lactate +1.2~1.8 mmol/L, pH −0.04~−0.06의 치우침이 있었다(계획서 5.2).

## 급변 점수 비례도 (`heldout_abrupt_val_grid.csv`, `heldout_abrupt_tail_val_grid.csv`)

| 지표 | v5 | v6 | v7 | v8 |
|---|---|---|---|---|
| 발관 spearman / slope | 0.47 / 0.20 | 0.47 / 0.23 | 0.47 / 0.21 | 0.45 / 0.22 |
| 유지 spearman / slope | 0.35 / 0.18 | 0.37 / 0.20 | 0.37 / 0.19 | 0.37 / 0.20 |
| 발관 꼬리 AUROC | – | 0.758 | 0.694 | **0.781** |
| 유지 꼬리 AUROC | – | 0.756 | **0.779** | 0.733 |
| 발관 within_sd_gen | 0.77 | 0.82 | 0.90 |

v7은 s 정의에 RR이 들어가 v5·v6과 정의가 다르다. 직접 비교하지 말 것. s 조건(v6)은 비례도를 조금 올렸지만 slope ≈ 0.2로 여전히 크게 눌려 있다.

## 학습 손실 (최저 val NLL)

| | v3 | v4 | v5 | v6 | v7 |
|---|---|---|---|---|---|
| 전체 | 0.5305 | 0.5333 | 0.5416 | 0.5433 | 0.5410 |
| 상태 사슬 | 0.1458 | 0.1399 | 0.1405 | 0.1401 | 0.1397 |
| 흐름 | 0.5985 | 0.6029 | 0.6124 | 0.6085 | 0.6058 |

v5부터 질의 수 구성이 같아 전체 NLL 비교가 가능하다(v3·v4와는 질의 self-attn 유무가 달라 그대로 비교하기 어렵다). val NLL 순위와 격자 지표 순위가 일치하지 않는다(v7이 NLL 최저, 격자는 v6이 나음).

## 버전별 장단점

**strategy_v2**: 범주(상태)를 연속 흐름 + dequantization으로 냄.
- 장점: 실제 질의 채점에서 skill이 가장 높음(0.18–0.38).
- 단점: 그 점수는 질의 패턴이 미래 정보를 흘린 결과. 격자에서는 skill −0.76 ~ −1.86, reintubation 0.94·RF 0.85로 붕괴. 버림.

**strategy_v3**: 상태를 6상태 범주 사슬로 분리(첫 구조).
- 장점: 범주를 제대로 냄. 격자 붕괴 해결의 출발점.
- 단점: 환자별 구분이 약함(skill 0.06–0.14). 사슬 NLL이 0.1458에서 멈춤.

**strategy_v4**: 사슬을 인과 decoder + 전용 인코더로, 성분별 epoch 선택.
- 장점: 사슬 NLL 개선(0.1399), 발관 초반 skill 상승.
- 단점: 질의끼리 self-attn이 측정 빈도 = 중증을 배워 격자 연속 값이 중증 쪽으로 치우침.

**strategy_v5**: v4에서 질의 self-attn 제거.
- 장점: 치우침 해소. 발관 skill이 전 구간에서 가장 좋거나 근접. 구조가 가장 단순.
- 단점: 발관 RF·고탄산성 과대 예측이 가장 큼(0.255 대 관측 0.108).

**strategy_v6**: v5 + 급변 점수 s(HR·MAP·SpO₂) 조건.
- 장점: 유지 skill 최고(0.15–0.19). 발관 RF·고탄산성 과대 예측이 가장 적음. 발관 꼬리 AUROC 0.758.
- 단점: 발관 0–1h skill이 0.067로 가장 낮음. s 비례도 slope 0.23으로 여전히 낮음.
- **현재 근거로는 가장 나은 균형.**

**strategy_v7**: v6 + s에 RR 추가 + 흐름에 FiLM 조건 + 기준 정의(변수·구간)를 모델에 저장.
- 장점: val NLL 최저. 발관 초반 skill은 v6보다 회복(0.110). 유지 꼬리 AUROC 0.779. 기준 정의가 모델과 함께 저장돼 재현성이 좋아짐.
- 단점: 유지 skill이 v5 수준으로 내려감. 발관 RF·고탄산성 과대가 v6보다 다시 커짐. 발관 꼬리 AUROC 0.694, within_sd_gen 증가(생성 잡음 증가 가능성).
- 원인 분리 안 됨: RR 추가와 FiLM 중 무엇 때문인지 모름.

## 재현 방법

현재 코드(`main`)에서 플래그로 예전 구조를 낼 수 있는 경우와 커밋을 체크아웃해야 하는 경우가 있다.

| run | 현재 코드로 | 정확히 재현하려면 |
|---|---|---|
| v2 | `--strategy --query-self-attn --epochs 50` (근사) | `git checkout 53de5c1` |
| v3 | `--strategy --discrete-states --path-arch ctx --shared-state-encoder --query-self-attn --epochs 50` | `git checkout 9370ab1` |
| v4 | `--strategy --discrete-states --query-self-attn --epochs 80` | `git checkout 266f1bb` |
| v5 | `--strategy --discrete-states --epochs 80` | `git checkout a61ed1f` |
| v6 | 불가(s 변수에 RR이 기본으로 들어감) | `git checkout d95772b` 후 `--strategy --discrete-states --abrupt --epochs 80` |
| v7 | `--strategy --discrete-states --abrupt --epochs 80` | `git checkout d4d8566` |

평가 명령은 모두 같다: `python -m ventflow.evaluate --run <run> --grid --batch-size 8`. 예전 모델 파일(v6)은 저장된 기준에 변수 목록이 없으면 `LEGACY_VARS`(HR·MAP·SpO₂)로 읽으므로 현재 코드로도 평가된다.

## 열린 질문 / 다음 실험

- **v7 원인 분리:** 현재 코드에서 `--abrupt --no-abrupt-film`(= v6 구조 + RR)로 학습해 v6·v7과 비교한다.
- **seed 반복:** v6·v7을 seed 2–3개 더 돌려 차이가 잡음인지 확인한다.
- **고탄산성 과대 예측:** 모든 버전 공통. PaCO₂ 생성 분포나 ABG 판정 간격(`--abg-every`) 점검.

---

## 실험 브랜치 기록 (`exp-extubation-sofa-abrupt`, 2026-11-27)

### 추가 입력 및 구조 변경 요약
1. **발관 전 맥락 추출 (`ventflow.data.sofa`, `--sofa-inputs`):**
   - `mimiciv_derived.sofa`의 6개 subscore(`sofa_resp`, `sofa_coag`, `sofa_liver`, `sofa_cv`, `sofa_cns`, `sofa_renal`) 변화점 이력 토큰 + $t_0$ 스냅샷(`available_time = endtime + 1h` 누출 차단), 총점(`sofa_total`), 24시간 변화량(`sofa_delta_24h`), 48시간 최고점(`sofa_max_48h`).
   - 중환자실 입실 기간(`icu_elapsed_log1p_h`), 삽관 지속 시간(`intub_elapsed_log1p_h`, `storetime <= t0` 삽관 시술 시각 우선), 입실 내 누적 침습환기 시간(`cum_imv_log1p_h`), 입실 후 삽관 지연(`pre_intub_icu_log1p_h`), 삽관·판단 시각대(`sin/cos`).
2. **분포형 연속 급변·악화 분류기 (`ventflow.guidance.abrupt_classifier`, `--abrupt-clf`):**
   - 연속 급변 점수 $s \in [-3, 3]$의 다중 분위수 문턱 누적 분류기 + 발관 악화(`reintub`, `rescue`, `death24`) 분류기 학습(학습 분할 환자 단위 5-fold OOF 조건화 + 생성 시 계층화 역CDF 연속 점수 표집).
   - 사후 Classifier Guidance 재표집(`evaluate --abrupt-guidance`)도 함께 지원.
3. **발관 예측 보강 (`--ext-boost`):**
   - 질의별 직전 `anchor`·전략 직접 주입(`query_anchor_cond`), `StateDecoder` 전략별 전용 출력 head 분리(`head_ext` / `head`) + 분류기 악화 위험 잔차 연결(`clf_skip`), 변수·anchor·전략 결합 `VarAbruptFiLM`, 발관 손실 가중(`ext_weight=5.0`).

### 검증 분할 실험 수치

1. **분류기 단독 평가 (`exp_abrupt_clf`, 발관 사례):**
   - 급변 점수 탐지: **Spearman `0.453` [0.346, 0.541]**, 상위 20% **AUROC `0.756`**, 상위 10% **AUROC `0.784`** (맥락 제외 시 `0.444` / `0.744` / `0.778`, 기존 `v8` `0.378` / `0.739`).
   - 발관 악화 예측: `reintub` **AUROC `0.592`** (맥락 제외 `0.559`, 예측률 `0.1214` 대 관측 `0.1151`), `rescue` **AUROC `0.620`** (맥락 제외 `0.600`), 24h 사망 Brier skill **`0.5830`** (맥락 제외 `0.5552`).

2. **축소 학습(`q_exp_v1`, 12 epoch, 커밋 `3ddad76`) 격자 평가 비교 (`q_tx` 12 ep 및 `strategy_v9` 49 ep 대비):**
   - **발관 event 예측률 (실제 관측):**
     - `reintubation` (관측 `0.1055`): `strategy_v9` `0.0366` / `q_tx` `0.0720` → **`q_exp_v1` `0.1007`**
     - `rescue_ventilation` (관측 `0.1171`): `strategy_v9` `0.0586` / `q_tx` `0.0817` → **`q_exp_v1` `0.1112`**
     - `death` (관측 `0.0177`): `q_tx` `0.0282`(Brier `0.0060`) → **`q_exp_v1` `0.0183`(Brier `0.0050`)**
   - **상태 Brier skill:** 발관 `0–1h / 0–6h` `q_tx` `−0.048 / +0.012` → **`q_exp_v1` `+0.061 / +0.045`**; 유지 `0–6h / 6–12h / 12–24h` `q_tx` `0.089 / 0.136 / 0.156` → **`0.121 / 0.162 / 0.163`**.
   - **급변 생성 비례도 (발관):** **Spearman `0.509`**, **slope `0.238`**, 급변 꼬리 생성률 `0.110`(관측 `0.123`, `q_tx` `0.087`). 실제 $s$ 대입(`--abrupt-actual`) 시 Spearman `0.860`, slope `0.602`, 꼬리 구분 AUROC `0.973`.

```powershell
python -m ventflow.data.sofa
python -m ventflow.guidance.abrupt_classifier --run exp_abrupt_clf --ablate-context
python -m ventflow.train --run q_exp_v1 --strategy --discrete-states --derived-inputs all --treat-chain --sofa-inputs --ext-boost --abrupt-clf --epochs 12
python -m ventflow.evaluate --run q_exp_v1 --grid --batch-size 8 --samples 100
```

