# 전략 조건 모델 버전 기록 (strategy_v2 – v7)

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

학습 시각은 `model.pt` 수정 시각이다. 커밋은 그 시점에 쓰인 코드로, 학습 직후 커밋된 경우(v3, v4)도 포함한다. 각 커밋에는 run 이름과 같은 로컬 git tag(`strategy_v2` … `strategy_v7`)가 붙어 있다(2026-11-26).

### 커밋·태그 규칙 (v8부터)

- 커밋 메시지 맨 앞에 어느 버전의 코드인지 적는다: `[strategy_v8] …`. 다음 학습 run을 위한 변경이면 그 run 이름을, 평가·화면처럼 모델과 무관한 변경이면 `[공통]`을 쓴다.
- run을 학습한 코드의 커밋에 run 이름으로 annotated tag를 붙인다: `git tag -a strategy_v8 <커밋> -m "strategy_v8 학습에 쓴 코드"`.
- 이 문서의 표에 행을 추가한다.

## 주 지표: 격자 상태 Brier skill (`heldout_state_brier_val_grid.csv`)

관측 비율 기준선 대비 skill. 높을수록 좋다. 유지 0–1h는 모든 버전이 −0.02로 같아 뺐다.

| 전략 | 구간 | v2 | v4 | v5 | v6 | v7 |
|---|---|---|---|---|---|---|
| 발관 | 0–1h | −0.76 | 0.112 | **0.125** | 0.067 | 0.110 |
| 발관 | 0–6h | −1.66 | **0.097** | 0.089 | 0.070 | 0.084 |
| 발관 | 6–12h | −1.86 | 0.074 | **0.089** | 0.078 | 0.073 |
| 발관 | 12–24h | −1.61 | 0.070 | **0.075** | 0.067 | 0.061 |
| 유지 | 0–6h | −0.02 | 0.107 | 0.126 | **0.150** | 0.131 |
| 유지 | 6–12h | −0.13 | 0.160 | 0.174 | **0.189** | 0.171 |
| 유지 | 12–24h | −0.24 | 0.176 | 0.178 | **0.189** | 0.175 |

v3은 격자 채점이 없다(실제 질의 채점: 발관 0.06–0.09, 유지 0.11–0.14).

## event (격자, `heldout_events_val_grid.csv`)

예측 비율 / 관측 비율. v4까지는 ABG 기준을 매시간 판정해 respiratory_failure가 크게 부풀었으므로 v5부터만 비교한다(커밋 `a61ed1f`, `--abg-every 6`).

| event | 관측 | v5 | v6 | v7 |
|---|---|---|---|---|
| 발관 respiratory_failure | 0.108 | 0.255 | **0.178** | 0.202 |
| 발관 rf_hypercapnic | 0.043 | 0.166 | **0.091** | 0.115 |
| 발관 rf_hypoxemic_pao2 | 0.019 | 0.062 | **0.043** | 0.055 |
| 발관 reintubation | 0.106 | 0.059 | 0.072 | **0.079** |
| 유지 respiratory_failure | 0.159 | 0.270 | 0.287 | 0.270 |
| 유지 death | 0.049 | 0.043 | 0.041 | 0.045 |

모든 버전이 respiratory_failure를 과대 예측하며, 대부분 고탄산성(PaCO₂) 기준에서 온다.

## 연속 변수 CRPS (격자)

v5–v7 사이 차이는 작다. v7/v6 비율은 평균 1.00(0.91–1.05)이다. HR·lactate는 v7이 낫고, PaO₂·PaCO₂·RR은 v6이 약간 낫다. v4는 질의 self-attn 때문에 12–24h에서 lactate +1.2~1.8 mmol/L, pH −0.04~−0.06의 치우침이 있었다(계획서 5.2).

## 급변 점수 비례도 (`heldout_abrupt_val_grid.csv`, `heldout_abrupt_tail_val_grid.csv`)

| 지표 | v5 | v6 | v7 |
|---|---|---|---|
| 발관 spearman / slope | 0.47 / 0.20 | 0.47 / 0.23 | 0.47 / 0.21 |
| 유지 spearman / slope | 0.35 / 0.18 | 0.37 / 0.20 | 0.37 / 0.19 |
| 발관 꼬리 AUROC | – | **0.758** | 0.694 |
| 유지 꼬리 AUROC | – | 0.756 | **0.779** |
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
