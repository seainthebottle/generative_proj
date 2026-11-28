# FM 개선 계획 (브랜치 `fm-mix-velocity`, 2026-11-28)

보고서 4.4절의 결과(전체 크기에서 CRPS FM/NF = 1.041, FM은 pH·PaCO₂·lactate가 산증 쪽, GCS motor가 아래쪽으로
치우침)를 출발점으로, FM을 단계적으로 고친다. 단계마다 플래그 하나만 켜서 이전 단계와 비교하므로, 개선이나 악화의
원인을 단계별로 가릴 수 있다. 코드는 이 Mac에서 고치고, 학습·평가·테스트는 CUDA 머신에서 실행한다.
명령은 [experiments.md](experiments.md) 4-3단계에 있다.

## 원인 가설

| 가설 | 내용 | 확인 방법 |
|---|---|---|
| A. 측정 패턴 지름길 | `fm_arch = "attn"`의 velocity 네트워크는 질의끼리 self-attention한다. 실제 측정 시각으로 학습하고 모든 변수를 매시간 묻는 격자로 생성하면, "잦은 측정 = 중증" 패턴이 생성값의 중심을 중증 쪽으로 옮긴다. NF에서 `query_self_attn`을 끈 이유와 같고, 치우침의 방향도 예전 self-attention NF와 같다. | 0단계 진단, 1단계 |
| B. Training objective | CFM loss는 줄일 수 없는 분산이 대부분을 차지해 작은 systematic bias를 거의 벌하지 않고, 적분하며 그 bias가 표본 전체의 이동으로 쌓인다(보고서 4.4절의 현재 설명). | 1단계 뒤에도 치우침이 남으면 2단계 |

## 단계

| 단계 | 내용 | 플래그 | 상태 |
|---|---|---|---|
| 0 | 진단: `strategy_v10`(FM)과 `strategy_v9`(NF)를 실제 측정 시각 질의로 채점한다. 학습과 같은 측정 패턴을 보므로, 가설 A가 맞으면 FM의 치우침이 격자 채점보다 크게 준다. | 없음(평가만) | 실행됨: 가설 A 지지. 연속 변수 12개 CRPS FM/NF 기하평균이 격자 1.056 → 실제 시각 0.987, 치우침(bias)은 GCS motor −0.24 → +0.07, pH −0.034 → 0.001, PaCO₂ +2.2 → +0.5, lactate +0.63 → +0.06(12–24h). NF는 GCS motor가 그대로이고, ABG 쪽 변화도 FM보다 작다 |
| 1 | 측정 패턴 차단: 중심은 질의별 pointwise 네트워크가, 질의 사이 상관은 잔차에 거는 유계 선형 mixing이 맡는 `MixVelocityField`. | `--fm-arch mix` | 실행됨(`strategy_v12`): 격자 채점 CRPS FM/NF 기하평균 1.056 → 0.966(12–24h 0.918), 변수 × 시간 구간 48칸 중 47칸에서 v10보다 낮다(예외는 MAP 6–12h, 0.983 대 0.981). 12–24h bias는 pH −0.034 → −0.002, PaCO₂ +2.2 → −0.4, GCS motor −0.24 → +0.07. lactate는 +0.63 → −0.24로 반대쪽에 남았고, extubation 뒤 호흡부전(ABG 관측 시각)은 5.7%로 관측 10.8%보다 낮다. extubation 상태 Brier skill(12–24h)은 0.066 → 0.023. 전체 val(`--samples 100`): FM/NF 1.045 → 0.962(0–1h 1.011, 12–24h 0.910), maintain 4301건의 호흡부전 13.6%(관측 15.9%), 상태 Brier skill은 maintain에서 v9와 비슷하거나 높다 |
| 1b | local mixing 정규화: v12는 mixing 계수를 다른 모든 질의의 점수 합으로 나눠, 질의가 수백 개인 격자에서 시간·변수 간 상관이 희석된다(extubation 빈호흡 1.5% 대 관측 4.1%, SpO₂ 저산소 0.7% 대 1.4%; 값 하나하나의 bias·꼬리는 맞음). 짝을 같은 변수 ±3h, 같은 시각 다른 변수로 제한한다. 결합 구조는 `heldout_pairs_*.csv`(evaluation/pairs.py)로 직접 잰다. | `--fm-mix-norm local --fm-mix-window 24` | 구현됨(`strategy_v14`), 실행 전. v12 실제 시각 채점: extubation 빈호흡 2.8%(격자 1.5%, 관측 4.1%)라 희석은 원인의 일부다. 학습과 같은 질의에서도 결합이 약하다: lag1 변화량 SD 생성/관측 HR 1.33, SpO₂ 1.90, 체온 1.70, 상관 pH–PaCO₂ −0.15(관측 −0.30), pH–lactate −0.13(−0.38). 같은 변수의 먼 시간끼리도 묶이도록 창을 24h로 둔다. v12 격자 재평가(같은 모델의 격자 대 실제 시각): extubation lag1 상관 HR 관측 0.88, 실제 시각 0.75, 격자 0.67, 변화량 SD 비 1.38 → 1.43으로 격자가 조금 더 약할 뿐, 격차 대부분은 실제 시각에서도 남는다. 희석의 몫이 작아 **건너뛴다**(3단계 상관 base noise가 희석도 함께 없앤다) |
| 2 | 마지막 관측값 prior: base noise의 중심을 각 질의 변수의 마지막 관측값(anchor)으로 옮긴다. FM은 y − μ를 학습하고 생성 뒤 μ를 더한다. 운반 거리가 짧아져, FM이 특히 약했던 가까운 시점의 오차와 목표 속도의 분산이 줄 것으로 기대한다. | `--fm-prior locf` | 실행됨(`strategy_v13`, 1000건 표본 격자): CRPS FM/NF 0.966으로 v12와 같다(0–1h 1.023 → 1.009, 12–24h 0.918 → 0.933). 12–24h bias는 HR −1.8 → −0.2, PaCO₂ −0.4 → 0.0, PaO₂ −9.5 → −6.1로 줄고 MAP은 −0.9 → −1.5로 늘었다. 80% coverage는 FiO₂ 0.82 → 0.71, pH 0–1h 0.84 → 0.74로 줄어 가까운 시점 분포가 좁아졌다. extubation 호흡부전(ABG 관측 시각) 5.7% → 7.8%(관측 10.8%)이지만 빈호흡은 1.6%로 그대로이고, 결합 구조(lag1 변화량 SD 비 HR 1.46, SpO₂ 1.48)도 v12와 같아 prior는 상관 부족을 고치지 못한다 |
| 2b | 상관 base noise: z ~ N(μ, Σ), 같은 변수 질의끼리 Cov = ρ_v + (1 − ρ_v)·exp(−\|Δt\|/ℓ_v)(사례 공통 + 시간 AR(1)), 대각 1이라 질의별 분포는 그대로. ρ_v·ℓ_v는 학습 전에 조건부 잔차(v13 평균 head 기준)에서 추정해 고정한다. 가우시안 과정이라 질의를 더해도 기존 질의의 결합 분포가 바뀌지 않아 격자 희석이 생기지 않고, Σ는 y를 보지 않으므로 CFM 학습 조건을 지킨다. 변수 사이 상관(pH–PaCO₂)은 다음 확장 | `--fm-noise gp --fm-noise-params …`(모수: `python -m ventflow.fit_fm_noise`) | 구현됨(`strategy_v15` = v13 + gp), 실행 전 |
| 3 | GCS motor·RASS 처리: 상한이 있는 이산형 변수를 범주형 head나 범위 변환으로 다룬다. NF 비교 조건도 바뀌므로, 2단계까지의 결과를 보고 정한다. | 미정 | 보류 |
| 4 | NLL fine-tuning: ODE trace 적분으로 exact likelihood를 계산해 마지막 단계만 likelihood로 학습한다. 학습이 크게 느려 마감 안에는 어렵다. | 미정 | 보류 |

## 뺀 항목: minibatch OT coupling

배치 안에서 noise와 데이터를 가까운 것끼리 다시 짝지으면 목표 속도의 분산이 줄어든다. 하지만 이 문제는 사례마다
조건(이력 $H$, 결정, state·treatment 경로)이 모두 다른 conditional 생성이다. 조건이 다른 사례끼리 noise를 다시
배정하면, 사례에 배정된 noise가 그 사례의 $y$에 가까운 쪽으로 골라지므로 조건부 noise 분포가 $\mathcal{N}(0, I)$에서
벗어난다. 생성할 때는 조건과 무관하게 $\mathcal{N}(0, I)$에서 뽑으므로 학습과 생성이 어긋난다. 같은 조건끼리만 짝짓는
방식은 조건이 사례마다 하나뿐이라 쓸 수 없다. 분산을 줄이는 목적은 2단계(조건에서 정해지는 prior)가 대신 맡는다.

## 비교 순서

1. 0단계 결과로 가설 A를 확인한다.
2. `strategy_v12`(1단계)를 `strategy_v10`(attn)·`strategy_v9`(NF)와 같은 표본(`--max-maintain 1000`)으로 비교한다.
3. `strategy_v13`(1 + 2단계)을 `strategy_v12`와 비교한다.
4. 볼 지표: 연속 임상 변수 CRPS(FM/NF, 시간 구간별), pH·PaCO₂·lactate·GCS motor의 bias, extubation 후 respiratory
   failure 비율(grid와 실제 ABG 시각).
