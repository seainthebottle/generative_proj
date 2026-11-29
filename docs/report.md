<!--
작성 메모(렌더링되지 않음, 2026-11-28 FM 중심 재구성):
- 본문(1–4장)은 A4 3장 이내. 방법 세부는 부록 A, 세부 결과는 부록 B.
- 굵은 글씨는 가장 중요한 문장에만, 합쳐 5줄 이내(과제 조건). 지금 1장 1줄, 3장(목표 2·3·4) 3줄.
- 구도: 서론(배경 → 목표 네 가지) → 목표별 최종 결과와 그 이유. 최종 모델(FM) 기준으로만 쓰고, 개발 과정의 이력(앞선 구성과의
  비교, 시행착오)은 쓰지 않는다. NF는 목표 1·2의 비교 대상으로만 나온다.
- 독자는 프로젝트 이력을 모른다: 내부 버전 이름·실행 이름·파일 경로·내부 용어를 본문에 쓰지 않는다.
- 주요 용어(임상·인과추론·ML)는 한국어로 옮기지 않고 영어로 쓴다(extubation, counterfactual, treatment, conditioning 등).
- 최종 FM은 GP base noise에 변수 간 상관(linear model of coregionalization)을 넣은 구성. 목표 1(NF 대비)·2·3의 수치는 이 모델의
  전체 validation(extubation 302건, 유지 4,301건, 사례당 표본 100개) 결과(2026-11-29). NF 수치도 같은 전체 validation.
  【대기】: 최종 FM으로 아직 재지 않은 수치(목표 1의 test 결과, 목표 4의 treatment 지정 생성).
-->

# VentFlow: 불규칙·희소한 ICU 자료에서 Flow Matching으로 extubation 후 경과와 급변을 생성하기 — g-computation 적용과 한계

## 1. 서론

Intensive care unit(ICU)에서 invasive mechanical ventilation을 언제 끝낼지(extubation) 결정하는 것은 매우 까다로운 결정에 속한다. Extubation이 너무 이르면 재삽관 위험이 커지고, 너무 늦으면 호흡기계 합병증과 재원 기간이 늘어난다. 특히 extubation 뒤 소수의 환자에게서 짧은 시간에 활력 징후가 크게 나빠지는 급변이 일어나며, 의료진이 알고 싶은 것은 평균적인 경과보다 이런 급변의 가능성이다. 한 환자에게서는 두 선택 중 하나의 경과만 관찰되므로, 두 선택의 결과를 비교하려면 observational data로 counterfactual을 추정해야 한다. 그 고전적인 방법이 g-computation(Robins, 1986)이며, conditional generative model을 outcome model로 쓰면 경과 전체의 분포를 시나리오로 생성할 수 있다. 다만 ICU 자료는 변수마다 측정 시각과 빈도가 제각각이어서 일반적인 시계열 모델을 그대로 적용하기 어렵다.

이 연구는 irregularly sampled time series를 위한 conditional normalizing flow(NF)인 ProFITi(Yalavarthi et al., 2025)의 조건 encoder를 바탕으로, 그 NF 생성기 대신 Flow Matching(FM; Lipman et al., 2023) 생성기를 새로 만들어 네 가지 목표를 검증했다. 첫째, 변수마다 측정 시각과 빈도가 다른 자료에서 향후 24시간의 연속 임상 변수를, 마지막 관측값을 이어 쓰는 LOCF·확률적 LOCF와 같은 encoder를 쓰는 NF보다 낮은 CRPS로 생성한다. 둘째, extubation 뒤 급변 경로를 실제 빈도로 생성하고 실제 급변 환자를 NF만큼 가려낸다. 셋째, decision point의 0.24%에 불과한 extubation 결정을 조건으로 거는 방법(direct conditioning, classifier guidance, state-constrained conditioning)을 비교해, extubation 뒤 respiratory support state를 관측 비율 baseline보다 정확하게 생성하는 방법을 찾는다. 넷째, g-computation으로 결정이나 treatment를 바꾼 counterfactual 경과를 얻는다.

결론부터 말하면 **FM은 NF보다 정확하면서 extubation 뒤 급변을 실제 빈도로 재현했지만, g-computation을 통한 counterfactual 시나리오는 목표에 이르지 못했다.**

## 2. 이론과 방법

본 실험은 Medical Information Mart for Intensive Care IV(MIMIC-IV) v3.1의 invasive mechanical ventilation 환자 7,366명에서 추출한 decision point(extubation 여부를 판단하는 시점) 777,145건(이 중 extubation 1,846건)을 사용했다(부록 A.1). 모델은 결정 시점 $t_0$ 이전 48시간의 이력 $H$와 결정 $a$(0: 발관, 1: 유지)를 받아 이후 24시간의 경과 $Y$를 생성한다. $Y$는 시간별 respiratory support state $S$, 시간별 treatment $T$(sedative·vasopressor 투여 여부), 연속 임상 변수 12종 $Y_{\text{cont}}$로 이루어진다. 모델은 $p(Y \mid H, a) = p(S \mid H, a)\,p(T \mid S, H, a)\,p(Y_{\text{cont}} \mid S, T, H, a)$로 나누어, $S$와 $T$는 시간별 autoregressive categorical model로, $Y_{\text{cont}}$는 FM으로 생성한다. FM은 Gaussian noise를 데이터 쪽으로 옮기는 속도(velocity field)를 regression loss로 학습하고, 생성할 때 이 속도를 따라 noise를 적분한다. 실제 측정 시각을 '시각–변수' 쌍(query)으로 주면 '언제 무엇을 쟀는가'라는 미래 정보가 새어 들어가므로(예: FiO₂ 기록은 산소 치료 중임을 알려 준다), 생성과 평가는 모두 1시간 간격의 grid에서 수행했다.

새로 만든 FM 생성기의 핵심은 이 자료에 맞춘 세 가지 설계다(부록 A.4). 첫째, 분포의 중심은 query마다 자기 조건만 보는 네트워크가 정하고, query 사이의 상관은 평균이 0인 잔차에만 거는 유계 선형 mixing이 맡는다. 학습 자료에서는 자주 측정되는 환자가 중증이므로, query끼리 직접 참조하면 이 측정 패턴이 grid 생성에서 분포의 중심을 중증 쪽으로 옮기기 때문이다. 둘째, base noise의 중심을 각 변수의 마지막 관측값으로 둔다. 셋째, query끼리 상관이 있는 Gaussian process(GP) base noise를 쓴다. 변수마다 자기 시간 상관을 갖는 GP를 두고, 이를 같은 시각의 변수 간 상관(예: pH와 PaCO₂)으로 섞는다. Query마다 독립인 noise에서는 생성 경로가 시간마다 따로 흔들려 몇 시간에 걸쳐 일관되게 변하는 급변 경로가 드물어지고, 두 변수가 함께 기준을 넘어야 하는 event도 드물어진다. 이 공분산은 query의 시각과 변수로만 정해지므로 FM의 학습 조건을 지키고, query를 더해도 기존 query들의 결합 분포가 바뀌지 않아 학습(실제 측정 시각)과 생성(grid)에서 일관된다(보충 자료 5장).

결정을 $a$로 정했다면 나타났을 경과를 $Y(a)$라 하자. g-computation은 실제로 내려진 결정의 경과가 곧 관찰된 경과이고(consistency), 어떤 이력에서든 두 결정이 모두 일어날 수 있으며(positivity), 결정과 경과에 함께 영향을 주는 요인이 모두 이력에 들어 있다는(conditional exchangeability) 가정에 기댄다. 이때 $p(Y(a) \mid H) = p(Y \mid H, a)$이므로, 같은 이력에 두 결정을 각각 넣어 생성한 경과가 곧 counterfactual 시나리오가 된다. 결정을 조건으로 거는 방법은 세 가지를 비교했다. Direct conditioning은 학습 단계부터 $a$를 입력에 넣는다. Classifier guidance와 state-constrained conditioning은 결정 없이 학습한 $p(Y \mid H)$에서 생성한 뒤, 각각 생성 경로로 결정을 맞히는 classifier의 확률로 표본을 다시 뽑거나 첫 시각의 state를 결정에 맞는 값으로 제한한다. 이 문제에서는 결정이 첫 시각의 state로 정해지므로 classifier guidance는 이론상 첫 시각 state가 결정과 맞지 않는 표본을 버리는 것과 같고, 가중치 $w > 1$인 classifier-free guidance는 결정의 효과를 과장한 분포여서 g-computation이 요구하는 분포가 아니다(보충 자료).

연속 임상 변수는 continuous ranked probability score(CRPS)를 last observation carried forward(LOCF), 확률적 LOCF(마지막 값에 경과 시간별 잔차 분포를 더한 것), NF와 비교했다. State는 평균 state 비율 baseline 대비 Brier score 개선율(state skill, 0보다 크면 baseline보다 나음)로, 주요 event는 예측 발생 비율을 실제와 비교했다. 급변은 HR·MAP·RR·SpO₂의 $t_0$ 전후 6시간 평균·변동 변화를 유지 사례 분포로 표준화한 점수로 정의하고, 유지 사례 95백분위를 넘는 경로의 비율(급변 경로 비율)과, 그 비율로 실제 급변 환자를 가르는 AUROC로 평가했다. 모든 평가는 실제로 내려진 결정을 조건으로 사례당 표본 100개를 생성해 수행했고, 모델과 설정은 validation split에서, 최종 성능은 test split에서 쟀다(부록 A.5).

## 3. 결과와 원인

아래 표는 네 목표의 결과를 요약한 것이다. 목표 1의 LOCF·확률적 LOCF 비교는 test split, 나머지는 validation split의 결과이며, 세부 결과는 부록 B에 있다.

| 목표 | 판정 | 핵심 수치 | 원인 |
|---|---|---|---|
| 1. 연속 임상 변수의 생성 정확도 | 【대기】 | 【대기】 LOCF·확률적 LOCF 대비 CRPS. CRPS가 NF의 0.97배(12–24시간 0.94배) | 【대기】 |
| 2. Extubation 뒤 급변의 재현 | 대부분 성립 | 급변 경로 비율 11.8%(NF 12.6%, 실제 12.3%), 같은 시각 pH–PaCO₂ 상관 −0.36(실제 −0.39). 급변 판별 AUROC는 0.74(NF 0.77) | 급변의 상당 부분은 이력으로 예측되지 않음. 생성 경로가 실제보다 거칠어 기준을 넘는 event를 과대 생성 |
| 3. 희소한 결정의 conditioning | Direct conditioning만 성립 | Extubation state skill(0–1h): direct conditioning 0.16, state-constrained −0.21, classifier guidance −0.24 | 결정 없이 학습한 모델은 extubation 경과도 유지 쪽으로 생성하고, 사후 conditioning은 첫 시각 state만 바로잡음 |
| 4. g-computation | 실패 | 유지 사례의 72%에서 이력으로 추정한 extubation 확률 < 0.05. 【대기】 vasopressor 중단 시 MAP 변화 | Positivity 위반, 생성 순서(treatment를 임상 변수보다 먼저 생성) |

목표 1에서 【대기: 최종 FM의 test split 결과(LOCF·확률적 LOCF 대비)를 쓴다.】 같은 encoder를 쓰는 NF와 비교하면 FM은 CRPS가 3% 낮았고, 예측 시점이 멀수록 격차가 커졌다(0–1시간 0.99배, 12–24시간 0.94배). 특히 SpO₂·FiO₂·pH의 12–24시간 CRPS가 NF의 0.81–0.86배였고, 생성 분포의 중심도 실제에 가까웠다(12–24시간 PaCO₂ bias +0.17 mmHg, NF −1.36 mmHg).

목표 2에서 FM은 extubation 뒤 급변 경로를 실제와 비슷한 빈도로 생성했고(11.8%, 실제 12.3%), 1시간 lag 상관(HR 0.87, 실제 0.88)과 같은 시각 pH–PaCO₂ 상관(−0.36, 실제 −0.39)도 실제에 가까웠다. 급변 환자를 가르는 AUROC는 NF보다 0.03 낮았는데(extubation 302건에서 표준오차보다 작은 차이), 두 모델 모두 이력만으로 급변의 크기를 예측하는 상한(rank correlation 0.40–0.45) 근처에 있어 누가 급변할지는 이력만으로 부분적으로만 예측되었다. 다만 FM은 생성 경로가 실제보다 거칠어 tachypnea·SpO₂ 저산소처럼 기준을 넘는 event를 실제의 2–3배로 생성했다. 결국 **FM은 NF보다 정확하면서 급변을 대등하게 재현했다.**

목표 3에서는 extubation이 decision point의 0.24%에 불과하다는 점이 걸림돌이었다. 결정 없이 학습한 모델은 extubation 환자의 경과도 유지 쪽으로 생성했고, 생성 뒤에 결정을 거는 두 방법은 첫 시각의 state만 바로잡을 뿐이었다. Classifier guidance가 보인 개선도 대부분 첫 시각 state가 결정과 맞지 않는 표본을 버린 효과여서, 그 filtering만 정확히 수행한 state-constrained conditioning보다도 state skill이 낮았다. **Extubation 시나리오는 결정을 학습 단계부터 직접 조건으로 넣었을 때만 관측 비율 baseline을 넘었다.** 이렇게 학습한 최종 모델의 reintubation 비율은 9.1%로 실제(10.6%)에 가까웠다.

목표 4는 결정과 treatment 양쪽에서 실패했다. 먼저 유지 사례 대부분은 extubation이 사실상 일어나지 않는 이력을 가지고 있어서, 이들에게 extubation을 대입한 시나리오는 자료에 근거가 없는 extrapolation이 되었다. 다음으로 treatment를 바꾸어 생성하자 【대기: 최종 FM의 수치로 쓴다】. 모델이 treatment를 먼저 정한 뒤 같은 시각의 임상 변수를 생성하기 때문에, 예컨대 "vasopressor 중단"은 약을 끊는 행위가 아니라 "이미 안정된 환자"라는 증거로 작동한다. 결국 **treatment를 지정해 생성한 경과는 causal intervention이 아니라 관찰된 treatment에 대한 단순 conditioning이었다.**

## 4. 결론과 한계

최종 모델은 ProFITi의 조건 encoder 위에, 이 연구에서 새로 만든 FM 생성기(query별 중심, 잔차 mixing, 변수 간 상관을 담은 GP base noise)를 두고, direct conditioning과 시간별 state·treatment model을 결합한 구성이다. 이 연구에는 한계도 있다. Extubation 사례가 적고(validation 302건), 모든 비교를 학습 seed 하나로만 수행했으며, LOCF와 NF 외의 생성 모델과는 비교하지 않았다(부록 B.5). FM의 생성 경로는 실제보다 거칠어(MAP의 1시간 변화량 SD가 실제의 1.36배) respiratory failure·tachypnea·SpO₂ 저산소처럼 기준을 넘는 event를 과대 생성했다. 또한 treatment의 intervention 효과를 추정하려면 상태와 treatment를 시각마다 번갈아 생성하는 sequential 구조가 필요하다.

---

[보충 자료. 이론의 세부 설명과 g-computation의 VentFlow 적용](appendix_theory.md)

## 부록 A. 방법 세부

### A.1 자료

실험에는 MIMIC-IV v3.1(Johnson et al.)의 invasive mechanical ventilation 환자 7,366명(train 5,156명, validation 1,105명, test 1,105명)에서 추출한 decision point 777,145건(이 중 extubation 1,846건)을 사용했다. 각 decision point에서 모델이 생성할 향후 24시간 경과 $Y$는 연속 임상 변수 12종의 불규칙 측정, 시간별 respiratory support state $S_h$(room air, low-flow oxygen, high-flow nasal cannula(HFNC), noninvasive ventilation(NIV), invasive ventilation, death), 시간별 treatment $T_h$(sedative 지속 주입 및 vasopressor on/off)로 구성된다. 연속 임상 변수 12종은 vital sign 5종(heart rate(HR), mean arterial pressure(MAP), respiratory rate(RR), pulse oximetry로 잰 oxygen saturation(SpO₂), body temperature), 의료진이 조절하는 산소 설정값인 fraction of inspired oxygen(FiO₂), arterial blood gas(ABG) 검사값 4종(arterial partial pressure of oxygen(PaO₂), PaCO₂, pH, lactate), 그리고 의식·진정 척도 2종(Glasgow Coma Scale의 motor score(GCS motor, 1–6), Richmond Agitation-Sedation Scale(RASS, −5–+4))이다.

### A.2 전체 모델 구성

모델은 invasive mechanical ventilation을 받는 ICU 환자의 decision 시점 $t_0$ 이전 48시간 이력을 받아 이후 24시간의 경과를 생성하며, 같은 이력에 유지와 extubation 두 결정을 각각 넣어 두 시나리오를 만든다. A.1의 $Y$를 이루는 세 요소는 성격이 서로 다르다. $S$와 $T$는 매시간 하나의 범주를 갖는 이산 변수인 반면, $Y_{\text{cont}}$는 변수마다 측정 시각과 빈도가 다른 불규칙한 연속값이다. 그래서 $Y$의 분포를 세 개의 조건부 분포로 나누고 각각을 다른 생성기로 학습했다.

$$p(Y \mid H, a) = p(S \mid H, a)\,p(T \mid S, H, a)\,p(Y_{\text{cont}} \mid S, T, H, a)$$

첫째 항과 둘째 항은 각각 24시간의 respiratory support state 경로와 시간별 treatment를 한 시각씩 차례로 뽑는 autoregressive categorical model이다. 셋째 항은 state와 treatment 경로가 정해진 뒤 24시간의 연속 임상 변수를 함께 생성하는 FM 생성기(A.4)이다. 비교 모델(NF)은 같은 자리에 A.3에서 수정한 ProFITi의 flow를 쓰며, 조건 encoder와 앞의 두 항은 같다. 따라서 시나리오는 state → treatment → 연속 임상 변수의 순서로 생성되며, B.4에서 다루는 treatment 지정 생성의 한계는 이 순서에서 비롯된다.

연속 임상 변수를 생성할 시각은 1시간 간격의 grid로 고정했다. 미래의 측정 시각은 그 자체로 정보를 담고 있어서, 예를 들어 FiO₂가 기록되었다는 사실만으로도 환자가 산소 치료 중임을 알 수 있다. 실제 측정 시각을 query로 주면 이런 미래 정보가 모델에 누출(leakage)되므로, 시나리오 생성과 평가를 모두 1시간 grid 위에서 수행했다.

### A.3 ProFITi의 수정

조건 encoder와 비교 모델(NF)은 원래의 ProFITi를 아래 표와 같이 수정한 것이다.

| ProFITi에서 수정한 부분 | 이유 |
|---|---|
| Respiratory support state·death를 flow 밖의 autoregressive categorical model로 분리 | 이산 state를 숫자로 두고 균일 잡음을 더해(dequantization) 연속값으로 생성하면, 생성값이 반올림 경계를 넘어 엉뚱한 category로 나옴 |
| Query 간 self-attention 제거 | 측정 빈도 패턴("자주 재는 환자 = 중증")을 학습해 grid 생성 결과가 중증 쪽으로 치우침 |
| Sorted invertible triangular attention(SITA)의 off-diagonal 항을 row diagonal dominance($\sum_{j<k} \lvert A^{\text{tri}}_{kj}\rvert < 0.9\,A^{\text{tri}}_{kk}$)로 제한(NF만) | 학습 때보다 많은 query(1시간 grid의 $K = 336$개)를 한꺼번에 생성할 때 역변환 값이 수치적으로 폭주함 |
| 결정 $a$와 시간별 treatment model 추가 | 기존 구조에는 counterfactual 조건을 넣을 경로가 없음 |

### A.4 FM 생성기

FM은 query별 조건 embedding $h_k$를 받아 velocity field $v_\theta(y_\tau, \tau; h)$를 conditional flow matching(CFM) loss $\mathbb{E}\lVert v_\theta(y_\tau, \tau; h) - (y - z)\rVert^2$, $y_\tau = (1-\tau)z + \tau y$로 학습하고, 생성할 때 base noise $z$에서 출발해 $\tau = 0 \to 1$로 적분한다(midpoint method 16단계). 생성기의 세 구성 요소와 그 이유는 다음과 같다.

| 구성 요소 | 내용 | 이유 |
|---|---|---|
| Query별 중심과 잔차 mixing | Velocity를 query별 pointwise 네트워크(분포의 중심)와, 잔차 $y_{\tau,j} - \tau\, m(h_j)$에 거는 유계 선형 mixing(query 사이 상관)의 합으로 둔다. $m$은 $h_j$만 보는 평균 head | Query끼리 직접 참조하면 측정 패턴이 분포의 중심을 옮긴다. 측정 패턴을 mixing 계수에만 넣고 평균이 0인 잔차에 곱하면 중심은 옮기지 못한다 |
| 마지막 관측값 중심 | $z \sim \mathcal{N}(\mu, \Sigma)$, $\mu$는 각 query 변수의 마지막 관측값 | 운반 거리를 줄여 가까운 시점의 오차를 줄인다 |
| GP base noise | 변수 $w$마다 시간 커널 $K_w(\Delta t) = \rho_w + (1-\rho_w)\exp(-\lvert \Delta t\rvert/\ell_w)$의 독립 GP를 두고, 같은 시각의 변수 간 상관 행렬 $R$의 대칭 제곱근 $M = R^{1/2}$로 섞는다(linear model of coregionalization): $\mathrm{Cov}(z_k, z_j) = \sum_w M_{v_k w} M_{v_j w} K_w(t_k - t_j)$ | 독립 noise에서는 생성 경로가 시간마다 따로 흔들려 몇 시간에 걸친 일관된 변화(급변)가 드물고, 두 변수가 함께 기준을 넘어야 하는 event도 드물다. 같은 시각의 변수 간 상관은 정확히 $R$이고, 대각이 1이라 query별 분포는 그대로다 |

GP의 모수는 CFM loss가 정해 주지 않으므로 학습 전에 정해 고정했다. 평균 head로 계산한 train split의 조건부 잔차에서, 같은 변수 query 짝의 상관을 시간 차이 구간별로 모아 $\rho_w$(24시간 내내 함께 움직이는 성분의 비율)와 $\ell_w$(단기 변동의 기억 길이)를 짝 수 가중 최소제곱으로 맞췄다(예: HR $\rho = 0.23$, $\ell = 3.0$시간; temperature $\rho = 0.21$, $\ell = 5.0$시간). $R$은 같은 사례에서 0.5시간 안에 잰 서로 다른 변수 짝의 잔차 상관으로 정했다. 강한 짝은 pH–PaCO₂ −0.64, RASS–GCS motor +0.37, HR–temperature +0.29, pH–lactate −0.27, SpO₂–PaO₂ +0.27이었다. 변수 간 상관은 시간이 지나면 각 변수의 시간 커널을 따라 줄어든다(실제 pH–PaCO₂ 잔차 상관: 0시간 −0.64, 4.6시간 −0.30).

### A.5 평가 지표와 절차

생성한 시나리오는 구성 요소마다 다른 오차 지표로 실제 관측과 비교했고, baseline이 있는 경우에는 같은 지표로 baseline도 채점했다.

| 채점 대상 | 오차 지표 | Baseline |
|---|---|---|
| 연속 임상 변수(vital sign 5종, FiO₂, ABG 검사값 4종, GCS motor·RASS) | 실제 측정값과, 그 측정이 속한 grid 시각의 생성 분포 사이의 CRPS | LOCF, 확률적 LOCF, NF |
| 시간별 respiratory support state | 생성한 state 분포와 실제 state 사이의 Brier score | 단순 관측 비율 |
| 주요 event(reintubation, respiratory failure, death) | 생성한 표본에서의 발생 비율과 실제 발생 비율의 차이 | NF |
| Extubation 뒤 급변 | 급변 경로 비율(실제와 비교), 생성 급변 비율로 실제 급변 여부를 가르는 AUROC, 실제 급변 점수와 생성 표본 평균 급변 점수의 rank correlation | NF |
| 시간·변수 간 결합 구조 | 같은 변수 연속 두 시간, 같은 시각 두 변수의 상관과 극단값 지속 비율(실제 짝과 같은 사례·시각에서 비교) | 실제 관측 |

연속 임상 변수의 예측 성능은 모델의 CRPS를 비교 대상의 CRPS로 나눈 비율로 나타냈으며, 비율이 1보다 작으면 모델이 낫다는 뜻이다. 변수 여러 개를 묶어 말할 때는 변수별 비율의 geometric mean을 썼다. LOCF는 마지막 관측값을 그대로 내는 점 예측이어서 CRPS가 절대 오차와 같다. 확률적 LOCF는 마지막 관측값에, train split에서 변수와 경과 시간 구간별로 모은 잔차 분포를 더한 것이다. 48시간 이력에 해당 변수의 관측이 없어 두 baseline을 만들 수 없는 query(lactate 6%, 나머지 변수 0–2%)는 비교에서 뺐다. 비율은 환자별 평균을 먼저 구한 뒤 그 비로 냈고, 같은 환자의 decision point가 여러 번 들어가므로 95% confidence interval(CI)은 환자 단위 bootstrap(1,000회)으로 구했다.

급변 점수는 HR·MAP·RR·SpO₂마다 $t_0$ 직전 6시간과 직후 6시간의 평균 변화와 변동(SD) 변화를 train split 유지 사례의 분포(중앙값·MAD)로 표준화한 뒤, 그 제곱 평균의 제곱근으로 낸다. 생성 표본에도 같은 함수를 1시간 grid의 값에 적용하며, 유지 사례 95백분위를 넘으면 급변 경로로 본다. ABG 기준 respiratory failure는 grid에서 매시간 판정하면 실제(하루 평균 약 1.2회 측정)보다 판정 기회가 많아지므로, 사례마다 실제로 ABG를 잰 시각에서만 판정했다.

Counterfactual 시나리오는 실제 관측값이 없어 채점할 수 없다. 따라서 모든 평가는 실제로 내려진 결정을 조건으로 사례당 표본 100개를 생성해 수행했다. 평가 사례는 split마다 extubation 전부와, 환자당 최대 4건의 유지 사례로 구성했다(validation: extubation 302건, 유지 4,301건; test: extubation 247건, 유지 4,290건). 모델과 설정은 모두 validation split에서 골랐고, test split은 최종 모델의 연속 임상 변수 CRPS 비율(목표 1)을 잴 때 한 번만 썼다. 결정 conditioning 방법의 비교는 짧은 학습(12 epoch)으로, 나머지는 early stopping까지 학습한 모델로 수행했다.

## 부록 B. 세부 결과

본문 3장의 목표별 결과를 자세히 보인다. 목표 1의 LOCF·확률적 LOCF 비교는 test split, 나머지는 모두 validation split 결과이다.

### B.1 목표 1: 연속 임상 변수의 생성 정확도

【대기: 최종 FM의 test split 결과로 쓴다.】 아래 표는 test split에서 생성한 연속 임상 변수의 CRPS를 두 baseline의 CRPS로 나눈 비율이다(12개 변수 geometric mean, 1보다 작으면 모델이 나음).

| 비교 baseline | 0–1시간 | 6–12시간 | 12–24시간 | 전체 (95% CI) |
|---|---|---|---|---|
| LOCF | 【대기】 | 【대기】 | 【대기】 | 【대기】 |
| 확률적 LOCF | 【대기】 | 【대기】 | 【대기】 | 【대기】 |

NF와의 비교는 같은 조건 encoder·state model·treatment model에 연속 임상 변수 생성기만 FM과 NF로 달리 한 두 모델을 early stopping까지 학습해, 전체 validation(extubation 302건, 유지 4,301건)에서 수행했다.

| 지표 | FM | NF |
|---|---|---|
| 연속 임상 변수 CRPS, NF 대비(0–1h / 6–12h / 12–24h / 전체) | 0.991 / 0.966 / 0.939 / 0.970 | 1 |
| 12–24h bias: pH / PaCO₂ / lactate | +0.008 / +0.17 / −0.09 | −0.014 / −1.36 / +0.22 |

FM은 예측 시점이 멀수록 NF보다 정확했고, 0–1시간에서는 비슷했다(0.99배). 생성 분포의 중심도 FM이 실제에 더 가까웠다.

#### B.1.1 변수별 비교, NF 대비 (validation split, CRPS 비 FM/NF, 1보다 작으면 FM이 나음)

| 변수 | 0–1h | 6–12h | 12–24h | 12–24h bias FM | 12–24h bias NF |
|---|---|---|---|---|---|
| HR | 1.02 | 0.98 | 0.93 | −0.18 | −1.69 |
| MAP | 1.01 | 0.98 | 0.95 | −0.25 | −2.86 |
| RR | 1.03 | 1.00 | 0.98 | +0.42 | −0.29 |
| SpO₂ | 1.04 | 0.95 | 0.81 | +0.85 | +0.27 |
| Temperature | 1.00 | 1.01 | 0.99 | +0.10 | −0.06 |
| FiO₂ | 0.90 | 0.87 | 0.85 | −0.03 | −0.05 |
| PaO₂ | 1.03 | 1.00 | 0.98 | −6.18 | −3.03 |
| PaCO₂ | 1.01 | 1.00 | 0.98 | +0.17 | −1.36 |
| pH | 1.02 | 0.94 | 0.86 | +0.008 | −0.014 |
| Lactate | 0.80 | 0.85 | 0.96 | −0.09 | +0.22 |
| GCS motor | 1.04 | 1.02 | 1.00 | +0.11 | +0.09 |
| RASS | 1.04 | 1.01 | 1.01 | −0.02 | −0.01 |
| 12변수 geometric mean | 0.991 | 0.966 | 0.939 | 전체 0.970 | |

#### B.1.2 변수별 비교, LOCF·확률적 LOCF 대비 (test split)

【대기: 변수 × 시간 구간의 LOCF·확률적 LOCF 대비 CRPS 비율과 95% CI, 결정별(extubation·유지) 결과.】

- 확률적 LOCF의 경과 시간 구간(마지막 관측 → 질의 시각): 0–1, 1–3, 3–6, 6–12, 12–24, 24–48, 48h 이상. 잔차 분포는 train split 20,000 사례에서 모았다.

### B.2 목표 2: extubation 뒤 급변의 재현

두 번째 가설은 대부분 성립했다. 아래 표는 B.1과 같은 두 모델을 같은 validation 사례에서 비교한 것이다.

| 지표 | FM | NF | 실제 |
|---|---|---|---|
| Extubation 급변 경로 비율 | 0.118 | 0.126 | 0.123 |
| Extubation 급변 판별 AUROC / rank correlation | 0.739 / 0.419 | 0.768 / 0.506 | – |
| 유지 급변 판별 AUROC | 0.764 | 0.769 | – |
| Extubation respiratory failure(실제 ABG 시각에서 판정) | 0.163 | 0.125 | 0.108 |
| Extubation tachypnea(RR > 35, 2시간 연속) | 0.076 | 0.067 | 0.041 |
| Extubation SpO₂ 저산소(SpO₂ < 90, 2시간 연속) | 0.044 | 0.015 | 0.014 |
| Extubation hypercapnic respiratory failure(pH < 7.35, PaCO₂ > 45 동시, 실제 ABG 시각에서 판정) | 0.034 | 0.030 | 0.042 |

급변 경로 비율은 두 모델 모두 실제와 비슷했지만, extubation 급변 환자를 가르는 능력은 NF가 높았다(AUROC 0.03, rank correlation 0.09 차이). Extubation이 302건뿐이라 AUROC 차이는 표준오차보다 작고, rank correlation 차이는 표준오차의 약 1.5배다. 유지 사례에서는 AUROC가 두 모델이 같았다. 두 모델 모두 판별력은 이력만으로 급변을 예측하는 상한(rank correlation 0.40–0.45) 근처에 머물렀다. Event에서는 FM이 기준을 넘는 event를 두루 과대 생성했다(respiratory failure 실제의 1.5배, tachypnea 1.9배, SpO₂ 저산소 3.2배). 생성 경로가 시간마다 실제보다 크게 흔들려 기준 근처의 경로가 기준을 넘나드는 일이 잦기 때문이다(B.2.1). 두 변수가 함께 기준을 넘는 hypercapnic respiratory failure는 두 모델 모두 실제보다 조금 낮았다. ABG 기준 respiratory failure를 1시간 grid에서 6시간마다 판정하면 FM의 예측 비율이 0.281로 실제의 2.6배가 되지만, 같은 표본을 실제 ABG 시각에서만 판정하면 0.163으로 줄어든다. 검사가 드물어 실제로는 포착되지 않는 구간까지 grid 위에서 촘촘히 판정하면 과대 예측처럼 보이는 셈이다.

#### B.2.1 시간·변수 간 결합 구조 (FM, extubation, 실제 짝과 같은 사례·시각)

| 짝 | 상관: 실제 / FM | 1시간 변화량 SD 비(FM/실제) | 극단값 지속 비율: 실제 / FM |
|---|---|---|---|
| HR, 연속 두 시간 | 0.882 / 0.873 | 1.07 | 0.59 / 0.58 (HR > 120) |
| MAP, 연속 두 시간 | 0.674 / 0.517 | 1.36 | 0.44 / 0.33 (MAP < 65) |
| RR, 연속 두 시간 | 0.604 / 0.604 | 1.12 | 0.21 / 0.24 (RR > 35) |
| SpO₂, 연속 두 시간 | 0.661 / 0.646 | 1.21 | 0.37 / 0.38 (SpO₂ < 90) |
| Temperature, 연속 두 시간 | 0.913 / 0.881 | 0.96 | – |
| pH–PaCO₂, 같은 시각 | −0.390 / −0.356 | – | 0.50 / 0.45 (두 기준 동시) |

같은 변수의 시간 상관과 같은 시각 pH–PaCO₂ 상관은 실제에 가까웠다. 급변 점수의 주성분인 몇 시간에 걸친 평균 변화가 실제처럼 표본 사이에서 퍼지려면 이 시간 상관이 필요하다. 반면 1시간 변화량의 SD는 temperature를 뺀 네 변수에서 실제보다 7–36% 컸고, MAP은 lag 상관도 낮았다(0.52, 실제 0.67). 생성 경로가 시간마다 실제보다 크게 흔들리는 것으로, B.2의 event 과대 생성은 여기서 온다.

### B.3 목표 3: 희소한 extubation 결정의 conditioning

세 번째 가설은 direct conditioning에서만 성립했다. 아래 표는 결정을 조건으로 거는 세 방법을 짧은 학습(12 epoch) 설정에서 비교한 결과이다. 지표는 state model에서 나온다.

| Conditioning 방법 | Extubation state skill (0–1h / 0–6h / 12–24h) | 유지 state skill (12–24h) | Extubation 사례의 표본 rejection 비율 / effective sample size(ESS) |
|---|---|---|---|
| Direct conditioning | 0.155 / 0.095 / 0.073 | 0.174 | – |
| State-constrained conditioning | −0.208 / −0.040 / −0.012 | 0.173 | 0% / 100% |
| Classifier guidance | −0.242 / −0.130 / −0.075 | 0.167 | 68% / 25% |

유지 시나리오는 세 방법 모두 관측 비율 baseline보다 나았지만, extubation 시나리오에서는 결과가 크게 갈렸다. 전체 decision point 중 extubation이 0.24%에 불과해, 결정 없이 학습한 $p(Y \mid H)$는 extubation 환자의 경과조차 유지 쪽으로 예측하는 경향이 강했다. 그 위에 post-hoc conditioning을 얹어도, 설령 exact Bayesian conditioning(state-constrained)을 쓰더라도 첫 시각 state만 extubation에 맞춰 줄 뿐 이후 경과까지 바로잡지는 못했다. Classifier guidance는 결정 없이 학습한 모델의 생성보다는 나아졌지만(state를 categorical model 대신 flow로 생성하는 별도 기반 모델에서 extubation 첫 1시간 state CRPS 1.031 → 0.708, direct conditioning 0.111), 그 개선의 대부분은 첫 state가 결정과 모순되는 표본을 걸러내는 filter 효과에서 왔다. 실제로 filtering만 정확히 수행한 state-constrained conditioning이 classifier guidance보다 state skill이 높았고, 연속 임상 변수의 CRPS는 classifier guidance가 결정 없이 학습한 모델의 생성보다도 나빴다. 이는 classifier guidance가 첫 state filter에 classifier의 오차만 더한다는 보충 자료 4장의 이론적 예측과 일치한다.

최종 모델(direct conditioning)의 extubation 시나리오는 다음과 같았다.

| Extubation 시나리오의 지표 | 최종 모델 | 실제 |
|---|---|---|
| State skill (0–1h / 6–12h / 12–24h) | 0.053 / 0.056 / 0.058 | – |
| Reintubation 비율(24시간) | 0.091 | 0.106 |
| Death 비율(24시간) | 0.013 | 0.018 |

#### B.3.1 결정 conditioning 진단

- Classifier guidance: extubation proposal 표본 rejection 68%, ESS 25%, ESS가 10% 미만인 사례 28%.

### B.4 목표 4: g-computation

네 번째 목표에서 모델은 결정 $a$와 시간별 treatment를 바꾼 시나리오를 형식상 모두 생성했지만, 그 시나리오를 intervention의 결과로 해석할 근거는 얻지 못했다.

먼저 extubation·유지 결정에 대해서는 causal inference의 가정이 자료 단계에서 이미 깨져 있었다. 유지 사례의 72%는 추정된 propensity $p(\text{extubation} \mid H)$가 0.05 미만이어서, 이 환자들에게 extubation을 대입한 시나리오는 사실상 extrapolation에 해당한다(positivity 위반). 또한 실제 extubation 결정에는 수치 이력 밖의 정보(spontaneous breathing trial(SBT) 결과, 의료진의 임상 판단 등)가 크게 작용한다. 과거 이력만으로 향후 24시간 임상 변수 변화의 크기를 예측했을 때 예측값과 실제값의 rank correlation이 0.40–0.45에 그쳤다는 점도 unmeasured confounding이 크다는 방증이며, counterfactual 경과는 실제 관측값이 없어 사후 검증도 불가능하다.

시간별 treatment에 대해서는 같은 환자에게 같은 난수를 고정한 채 treatment만 바꿔 생성하고, 12–24시간 임상 변수의 차이("중단 − 유지")를 비교했다. 대상은 $t_0$에 해당 treatment를 받고 있던 사례이다.

| 시나리오 | 사례 | RASS | GCS motor | HR | MAP | Lactate |
|---|---|---|---|---|---|---|
| Sedative 중단 | 【대기】 | 【대기】 | 【대기】 | 【대기】 | 【대기】 | – |
| Vasopressor 중단 | 【대기】 | 【대기】 | 【대기】 | 【대기】 | 【대기】 | 【대기】 |

【대기: 수치에 맞춰 해석을 쓴다.】 원인은 모델의 generative order에 있다. 실제 임상에서는 의료진이 시각 $h$의 혈압과 lactate 같은 임상 변수 $L_h$를 보고 vasopressor $T_h$를 조절하지만($L_h \to T_h$), 이 모델은 24시간 respiratory support state를 먼저 뽑고 treatment를 정한 뒤 각 시각의 임상 변수를 같은 시각의 treatment에 conditioning해 생성한다($T_h \to L_h$). 그 결과 모델에게 "vasopressor 중단"은 약을 끊는 intervention이 아니라 "약을 끌 수 있을 만큼 이미 안정된 환자"라는 증거로 작동해, confounding by indication을 그대로 재현한다. 게다가 treatment $T$는 같은 이력 $H$에서 뽑히는 latent variable이므로 marginalize하면 $\sum_T p(T \mid H, a)\,p(Y \mid T, H, a) = p(Y \mid H, a)$가 된다.

#### B.4.1 Treatment를 지정한 생성 (validation split, $t_0$에 해당 treatment 중인 사례, 12–24h "중단 − 유지")

【대기: 95% CI와 pH를 포함한 전체 표.】 다른 treatment는 $t_0$ 시점의 상태로 고정했다. 세 시나리오(유지·중단·모델 생성)는 같은 난수를 공유해 state 경로와 base noise가 동일하다.

### B.5 한계

Validation split의 extubation 사례가 302건으로 적고, 각 실험 비교를 single seed로만 수행했다. 같은 구조의 state model이라도 training seed에 따라 extubation state skill이 0.04–0.06 정도 달라지므로, FM 대 NF 비교는 seed 변동의 영향을 덜 받는 연속 임상 변수의 CRPS와 급변 지표로 한정했다. 목표 2는 LOCF, 확률적 LOCF, NF 외의 비교 대상(다른 생성 모델)이 없다. FM의 GP base noise 모수는 조건부 잔차의 상관으로 정했는데, 생성 경로의 상관은 noise의 상관보다 작게 나오는 경향이 있어 최적이라고 할 수 없다. 변수 간 상관은 같은 시각의 상관 하나($R$)로 나타내고, 시간에 따른 감소는 각 변수의 시간 커널에 맡겼다. FM의 생성 경로는 1시간 변화량이 실제보다 커서 기준을 넘는 event를 과대 생성한다(B.2.1). A.3의 ProFITi 수정 중 이산 state 분리와 row diagonal dominance 제약의 영향은 비교 모델이 없어 확인하지 못했고, treatment 기록은 데이터셋에 저장 시각이 없어 leakage 차단이 완전하다고 보장하기 어렵다.

## 부록 C. 핵심 코드 (각주 포함)

별도 문서(appendix_code.md)로 첨부한다. 핵심 소스를 그대로 옮기고 묶음마다 본문과 연결되는 각주를 달았다. 수록 항목은 C.1 element-wise conditional affine(논문 식 14), C.2 SITA와 row diagonal dominance(식 8–10), C.3 Shiesh(식 12–13), C.4 conditional triangular flow(식 15), C.5 log-likelihood의 분해와 flow density(식 3), C.6 generative order(state → treatment → 임상 변수, 부록 B.4), C.7 첫 state 제약, C.8 treatment 지정, C.9 conditional Flow Matching과 classifier-free guidance, C.10 classifier guidance, C.11 state-constrained conditioning, C.12 grid 생성과 실제 ABG 시각 판정, C.13 treatment를 지정한 생성, C.14 FM의 query별 중심과 잔차 mixing, C.15 GP base noise(변수 간 상관 포함), C.16 GP base noise 모수의 맞춤이다.

## 부록 D. 참고문헌

- Yalavarthi, V. K., Scholz, R., Born, S., & Schmidt-Thieme, L. (2025). Probabilistic Forecasting of Irregularly Sampled Time Series with Missing Values via Conditional Normalizing Flows. *AAAI-25*, 21877–21885.
- Robins, J. (1986). A new approach to causal inference in mortality studies with a sustained exposure period—application to control of the healthy worker survivor effect. *Mathematical Modelling*, 7(9–12), 1393–1512. https://doi.org/10.1016/0270-0255(86)90088-6
- Wu, S., Zhou, W., Chen, M., & Zhu, S. (2024). Counterfactual Generative Models for Time-Varying Treatments. arXiv:2305.15742.
- Wang, F., Yang, Y., Balzarotti, C., & Kamaleswaran, R. (2026). Intervention Granularity Matters: Coherent Treatment Bundles in Counterfactual Simulation with Clinical World Models. arXiv:2609.21906.
- Villani, C. (2009). *Optimal Transport*. Springer. (Knothe–Rosenblatt rearrangement; 위 논문 4장에서 인용)
- Ho, J., & Salimans, T. (2022). Classifier-Free Diffusion Guidance. arXiv:2207.12598 (NeurIPS 2021 Workshop on Deep Generative Models and Downstream Applications).
- Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., & Le, M. (2023). Flow Matching for Generative Modeling. *ICLR 2023*. arXiv:2210.02747.
- Johnson, A. et al. MIMIC-IV (v3.1). PhysioNet.

## 부록 E. AI 활용 기록 【작성 예정】

- 전체 기록(RAW)과 AI·인간 기여 구분을 여기에 첨부한다.
