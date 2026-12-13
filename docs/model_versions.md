# 전략 조건 모델 버전 기록 (strategy_v2 – v19)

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
| strategy_v8 | 11-26 11:00 | `3c46c71` | v6 기반: 급변 예측기 가중 20·이전 구간 통계, 유도 지표 토큰 | 급변 예측기·유지 RF 보정 개선, 유지 상태 skill·사망은 v6보다 나쁨 |
| strategy_v9 | 11-26 20:14 | `801ffcd` | v8 기반: treatment 사슬 + treatment 이력 입력(NF) | 보고서의 NF 비교 모델 |
| strategy_v10 | 11-26 21:33 | `801ffcd` | v9 + FM 연속값 generator(질의 attention velocity) + CFG | 격자에서 측정 패턴으로 중심이 치우침(CRPS FM/NF 1.05) |
| strategy_v11 | – | `d4e279b` | NF classifier-free guidance(밀도 비 importance resampling) | outputs 없음 |
| strategy_v12 | 11-28 18:51 | `93ee69a` | v10 + query별 중심·잔차 mixing(`--fm-arch mix`) | 치우침 해소, CRPS FM/NF 0.966 |
| strategy_v13 | 11-28 20:28 | `173457f` | v12 + 마지막 관측값 중심 base noise(`--fm-prior locf`) | 가까운 시점 개선, 시간 상관 부족(급변 경로 4.7%) |
| strategy_v15 | 11-28 22:19 | `f73cff3`(추정) | v13 + GP base noise 2모수(`--fm-noise gp`) | 급변 경로 비율 회복(12.6%), AUROC 0.72 |
| strategy_v16 | 11-28 23:18 | `f73cff3` | v13 + GP base noise nugget 3모수 | v15와 차이는 표본 안, lag1 상관 낮아짐 |
| strategy_v17 | 11-29 00:04 | `75bd301`(추정) | v15 + `--ext-weight` | 이른 epoch 선택으로 나빠짐. 버림 |
| strategy_v18 | 11-29 01:17 | `1c241c7` | v15 + 변수 간 상관(LMC) GP noise | 변수 간 상관 재현. 경로가 거칠어 event 과대 |
| strategy_v19 | 11-29 10:52 | `ae4bcdf` | v18 + `--lr-cosine`(cosine 학습률, 흐름은 마지막 epoch) | 흐름 개선(event 과대 해소), 상태 사슬 흔들림(재삽관 4.5%) |
| strategy_v20 | 11-29 11:01 | `fcf1850` | v18의 상태·처치 사슬 + v19의 흐름(`scripts/compose_checkpoint.py`, 학습 없음) | **최종 FM**(보고서 기준). CRPS NF 대비 0.95, 재삽관 9.1% |
| re_v21 | 12-10 22:50 | `604704b` | re_v20 설정 + 72시간 이력, 처치 채널 사슬 9개(`--therapy-chain`), 추가 입력(`--more-inputs labs,therapy,urine,body`) | 연속값·급변 개선(test CRPS LV 대비 0.681→0.671, 급변 calib 0.96/0.92). 발관 6–12h 상태 skill·유지 사망 예측은 나빠짐 |
| q_base_w15 | 미학습 | `fc587fb` | 결정 없는 p(Y\|H)(NF) + 발관 가중 15 | 사후 conditioning 재검증용 |
| exp2_fm_base_w15 | 12-12 20:05 | `0c4a6fb` | exp2_fm_base(결정 없는 FM) + 발관 가중 15(`--ext-weight 15`), 분류기 exp2_guided_w15 | 실험 2 가중 비교군. val 발관 state skill 상태 제약 0.090/0.092/0.073, 사후 재추출 0.033/0.060/0.075(폐기 22%, ESS 74%): direct(0.051/0.056/0.061)와 차이 CI 안. 유지 12–24h skill 0.141/0.128(direct 0.182), 사망 과대(0.034–0.037 대 0.018) |

학습 시각은 `model.pt` 수정 시각이다. 커밋은 그 시점에 쓰인 코드로, 학습 직후 커밋된 경우(v3, v4)도 포함한다. 각 커밋에는 run 이름과 같은 git tag(`strategy_v2` … `strategy_v19`, `q_base_w15`)가 붙어 있고 원격에도 올렸다(2026-11-29). v12–v19 모델 코드 커밋의 메시지는 run 이름 접두어로 고치고 `[공통]`은 지웠다(2026-11-29, 이력 재작성으로 해시가 바뀜). 2026-12-10에 커밋 메시지의 `[공통]` 접두어를 모두 지우며 이력을 다시 써서 strategy_v8 이후 커밋의 해시가 다시 바뀌었다(이 문서의 해시와 태그는 새 해시로 고침, v2–v7은 그대로). (추정)은 학습 시작 시각을 몰라 커밋을 시각으로 짐작한 것이다.

### 커밋·태그 규칙 (v8부터)

- 커밋 메시지 맨 앞에 어느 버전의 코드인지 적는다: `[strategy_v8] …`. 다음 학습 run을 위한 변경이면 그 run 이름을, 평가·화면·문서처럼 모델과 무관한 변경에는 접두어를 붙이지 않는다(2026-11-29부터, 이전의 `[공통]`도 이 브랜치에서 지움).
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

**실제 ABG 시각에서만 판정(`_abgobs`, 커밋 `9b9f759`, 2026-11-26):** 같은 생성 표본을 사례마다 실제로 ABG를 잰 시각에서만 판정하면 과대 예측이 사라진다. 6시간마다 판정한 과대 예측은 대부분 판정 기회(격자 4회/24h 대 실제 발관 약 1.2회, 유지 약 2회) 차이에서 온 것이다.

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

(2026-12-10 정정) slope(생성 평균을 실제 s에 회귀)는 이상적인 예측기라도 이력으로 설명되는 분산 비율만큼만 나와 압축의 근거가 아니다. 보정은 `calib_slope`(실제를 생성 평균에 회귀, 1이면 보정)로 본다. 체온 포함 정의에서 re_v20 0.93/0.85, re_v9 1.07/0.88(발관/유지, test)로 두 모델 모두 거의 보정되어 있었다.

### 급변 정의 변경 기록

급변 점수는 발관·유지 구분이 아니라 **생리 지표의 급변**을 재는 측정이다. 정의는 `features/abrupt.py`에 있고, 체크포인트에 기준을 저장한 모델(v6–v8)은 저장된 정의를 쓴다. 기준이 없는 모델(re_v9, re_v20 등)은 평가 때 현재 정의로 맞춘다.

| 시점 | 변수 | 비고 |
|---|---|---|
| 처음 (v6) | HR·MAP·SpO₂ | |
| 2026-11-25 (v7, 보고서 B.2) | HR·MAP·SpO₂·RR | |
| 2026-12-10 (시험, 폐기) | HR·MAP·S/F·RR·체온 | S/F = SpO₂/FiO₂(직전 6시간 안 FiO₂, t₀ 같은 쪽, SpO₂ > 97% 제외). 발관 때 FiO₂가 장비 설정 → 비강 캐뉼라 추정값으로 바뀌어 S/F가 기계적으로 뜀: 발관 \|z\| 중앙값 9.4(SpO₂ 1.1), 발관 급변 비율 27%(11%), 격자 상한 0.77(0.99). 생성 평가도 나빠짐(발관 급변 비율 실제 0.207, FM 0.229, NF 0.308) |
| **2026-12-10 (현재)** | **HR·MAP·SpO₂·RR·체온** | 체온: 임상 조기경보(NEWS2)처럼 포함. SpO₂의 산소 설정 의존성은 남는다 |

공통: 변수마다 t₀ 전후 6시간의 평균 변화와 log SD 비를 유지 사례(학습 분할) 중앙값·MAD로 표준화하고 A = √(평균 z²)로 합친다(방향 무시). 유지 사례 A의 95백분위를 넘으면 급변 경로.

검토 중 비교한 정의(자료 검증 `evaluation.abrupt`, val 발관 301건): SBP·DBP로 MAP 대체(`--bp`)는 MAP과 거의 같은 정보였다. 체온 포함은 FM 순위 상관 0.486 → 0.407로 낮췄지만 급변 비율·AUROC는 거의 그대로였다. 단, 이력 예측성이나 발관·유지 구분은 정의를 고르는 기준이 아니다. 기준은 재삽관·구조 환기·사망·승압제 시작 같은 독립 결과와의 연관(미구현)으로 한다.

### re_v21 (re_v20 기반, 2026-12-10)

```
python -m ventflow.data.therapy
python -m ventflow.train --run re_v21 --strategy --discrete-states --derived-inputs all --therapy-chain --more-inputs labs,therapy,urine,body --generator fm --fm-arch mix --fm-prior locf --fm-noise gp --fm-noise-params outputs/re_v13/fm_noise_cross.json --cfg-drop 0.1 --epochs 60 --lr-cosine --max-history 1536
python -m ventflow.evaluate --run re_v21 --split test --grid --batch-size 8 --max-history 1536
```

- 학습: 이력 token 중앙값 1069, 99% 1478. 상태 사슬 val NLL 0.1404(epoch 12, v19와 같음). 흐름·처치 NLL은 입력과 처치 목표가 달라 이전 run과 비교하지 않는다.
- test(re_v20 → re_v21): 급변 spearman 발관 0.407→0.443, 유지 0.371→0.402. calib_slope 0.93/0.85→0.96/0.92. CRPS LV 대비 0.681→0.671(12–24h 0.676→0.653), LVR 대비 0.865→0.852. 발관 상태 skill 0–6h 0.025→0.011, 6–12h 0.056→0.028. 유지 사망 예측 0.077→0.040(관측 0.070).
- `--fix-treat all`(실제 처치 고정) 평가는 아직 돌리지 않았다.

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

## 추후 할 일: 성능 향상 (2026-12-10)

근거: re_v18·re_v19의 학습 NLL은 60 epoch까지 0.81 → 0.72로 계속 내려가지만, 검증 NLL은 8 epoch 무렵부터 0.80 안팎에 머문다. 상태·처치 사슬의 검증 NLL은 5–10 epoch에서 가장 낮고(0.141, 0.136) 그 뒤 나빠진다(0.169, 0.161). 용량 부족이 아니라 과적합이 병목이다. 학습 사례 55만 개는 입실 7,366개를 시간 간격으로 자른 것이라 서로 크게 겹친다. 그래서 모델 크기를 키우는 것보다 아래를 먼저 한다. re_v21(72시간 이력, 처치 채널 사슬, 추가 입력) 결과를 본 뒤 작은 것부터 진행한다.

1. **자료 늘림(augmentation)** (코드 수정 작음): 학습 때마다 이력 토큰 일부를 무작위로 빼기, 이력 길이를 무작위로 줄이기, 측정 시각 흔들기.
2. **가중치 평균(EMA)·앙상블** (EMA는 코드 수정 작음): 학습 중 가중치의 이동평균을 저장한다. seed만 다른 모델 몇 개의 표본을 섞어 생성 분포의 보정을 본다.
3. **정규화 조정** (옵션만): dropout과 weight decay를 올리고, 상태·처치 사슬의 early stopping을 더 엄격하게 한다.
4. **생성 설정 조정** (재학습 없음): CFG 강도(`--cfg-w`)와 FM 적분 단계(`--fm-steps`)를 검증 분할에서 고른다.
5. **모델 크기** (위의 것들 뒤에): 연속값 흐름만 검증값이 끝까지 조금씩 내려갔으므로(1.05 → 1.03), 흐름만 d_model 128에 dropout을 올려 짧게 비교한다.
6. **더 많은 입실로 사전학습** (효과가 가장 클 것으로 예상, 작업량도 가장 큼): MIMIC-IV ICU 입실 약 7만 개 전체(환기가 없거나 짧은 입실 포함)로 "이력 → 이후 24시간 생리값"을 먼저 학습하고, 지금 코호트로 미세조정한다. 코호트 정의·추출·학습 단계를 새로 만들어야 한다.

### 먼저 비교할 설정

- 생성 설정은 `python scripts/run_experiments.py --device cuda --sweep-fm-generation`으로 비교한다. 기존 `re_v21`을 사용하며, 같은 발관 검증 사례와 시드로 고른 유지 1,000건에서 기본값, 적분 32단계, CFG 0.75, CFG 1.25를 각각 평가한다. `heldout_forecast_val*_mm1000_grid.csv`에서 발관 0–6시간과 전체 12–24시간 CRPS를 비교한다.
- 학습 비교는 `re_v21` 학습 명령에 새 실행 이름을 주고, 다음 설정을 한 묶음씩 추가한다. 이력 증강은 측정 토큰에만 적용하며 시각, 마지막 관측값 특성, 검증 데이터는 기존 설정대로 사용한다.
  - 이력 증강: `--history-drop 0.1 --history-min-fraction 0.8`
  - EMA: `--ema-decay 0.995`. 학습은 원래 가중치로 진행하고 검증과 체크포인트 선택에는 평균 가중치를 쓴다.
  - 정규화: `--dropout 0.15 --weight-decay 0.0003`

### Transformer와 GraFITi 방식 이력 인코더 비교

`python scripts/run_experiments.py --device cuda --compare-history-encoders`로 두 변형을 각각 학습하고
같은 검증 분할에서 평가한다. `--through train`을 추가하면 학습까지만 진행한다. 두 모델은 `re_v21`의 상태 인코더와
상태·처치 사슬을 복사해 고정하며, FM mix 속도장과 GP 잡음의 설정은 동일하게 유지한다.
GraFITi만 먼저 학습·평가하려면 `--history-encoder grafiti`를 추가한다.

GraFITi 변형은 측정 시각과 관측 변수를 연결하는 이분 그래프를 구성하고, 관측이 있는 연결만 집계한다.
집계로 갱신한 과거 관측 표현을 기존 질의 cross-attention에 넘긴다. 미래 질의는 그래프 집계에 참여하지 않는다.
두 `outputs/exp_fm_history_*` 실행에서 발관 0–6시간 및 전체 12–24시간 CRPS와 학습 시간을 비교한다.
사례당 생성 시간은 `generation_diagnostics_val_grid.csv`의 `generation_seconds_per_case`에 기록한다.

## 실험 1 encoder 층 수 3층 재학습 (2026-12-13)

`python scripts/run_experiments.py --device cuda --exp1-layers 3`으로 Transformer FM(`re_v21_l3`), Transformer NF(`exp1_nf_l3`), GraFITi NF(`grafiti_nf_l3`)를 3층 encoder, 40 epoch로 다시 학습했다. 기존 모델은 2층(`n_enc_layers` 기본값)이다. 아래 수치는 검증 분할의 마지막 관측값 대비 CRPS 비(geomean, 낮을수록 좋음)와 검증 NLL이다.

| 모델 | 전체 (2층 → 3층) | 발관 (2층 → 3층) | 검증 NLL (2층 → 3층) |
|---|---|---|---|
| Transformer FM | 0.664 → 0.673 | 0.584 → 0.592 | 0.796 → 0.797 |
| Transformer NF | 없음 → 0.690 | 없음 → 0.599 | 0.505 → 0.507 |
| GraFITi NF | 0.715 → 0.721 | 0.615 → 0.614 | 0.529 → 0.531 |

- 세 모델 모두 개선이 없다. FM은 전 구간에서 조금 나빠졌지만 신뢰구간이 대부분 겹친다.
- 3층에서도 FM이 NF보다 좋다(0.673 대 0.690). 실험 1의 결론은 바뀌지 않는다.
- 기존 2층 `exp1_nf`는 검증 분할 평가가 없고, 과적합된 60 epoch 가중치였다. 3층 NF는 검증 NLL이 가장 낮은 epoch(26)를 썼다. 그래서 NF의 CRPS는 2층과 직접 비교하지 않는다.
- 병목이 용량이 아니라 과적합이라는 위의 판단과 맞는다. 2층을 유지한다. 실험 2의 3층 재학습(`--exp2-layers 3`)은 아직 하지 않았다.
