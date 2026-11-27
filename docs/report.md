<!--
작성 메모(렌더링되지 않음, 2026-11-27):
- 본문(1–5장)은 A4 3장 이내. 세부 표는 부록 D.
- 굵은 글씨는 가장 중요한 문장에만, 합쳐 5줄 이내(과제 조건). 지금 §1·§4.2·§4.3·§4.4에 한 문장씩 4줄.
- 구도: 서론(배경 → 목표 네 가지)에서 목표를 밝히고, 목표별로 무엇이 안 되었고 왜인지를 이론으로 설명한다.
- 독자는 프로젝트 이력을 모른다: 내부 버전 이름·실행 이름·파일 경로·내부 용어를 본문에 쓰지 않는다.
- 주요 용어(임상·인과추론·ML)는 한국어로 옮기지 않고 영어로 쓴다(extubation, counterfactual, treatment, conditioning 등).
-->

# VentFlow: 불규칙·희소한 ICU 자료에 생성 모델과 g-computation을 적용한 extubation 시나리오 예측과 실패 원인 분석

## 1. 서론

ICU에서 invasive mechanical ventilation을 언제 끝낼지(extubation)는 의료진에게는 매우 까다로운 결정 중 하나이다. Ventilator를 너무 일찍 extubation하면 reintubation 위험이 커지고, 반대로 시기를 늦추면 ventilator 관련 합병증과 재원 기간이 늘어난다. 같은 환자에게 "지금 발관했을 때"와 "유지했을 때"의 경과를 나란히 비교하는 것은 불가능하며, 현실에서는 한 환자에게 두 선택 중 하나만 관찰할 수 있다.

Observational data만으로 이런 counterfactual 비교를 시도하는 고전적인 방법이 g-computation이다(Robins, 1986). 결정에 따른 결과의 조건부 분포를 모형화한 뒤, 같은 환자의 이력에 서로 다른 결정을 대입해 경과를 시뮬레이션하는 접근이다. 이때 conditional generative model을 사용하면 평균적인 추세뿐만 아니라 향후 경과 전체의 분포와 불확실성까지 함께 표현할 수 있어 outcome model로 잘 맞는다. 다만 ICU 자료는 변수마다 측정 시점이 불규칙하고, 각 변수마다 측정 빈도와 결측의 빈도 차이도 커서 일반적인 시계열 모델을 그대로 적용하기에는 어려움이 있다.

이 연구에서는 irregularly sampled time series용 conditional normalizing flow(NF) model인 ProFITi(Yalavarthi et al., 2025)를 출발점이자 비교 기준으로 삼고, 다음 네 가지 목표와 가설을 검증했다.

| 목표 | 가설 (무엇으로 판정하는가) |
|---|---|
| (1) 불규칙·희소한 ICU 자료에 생성 모델 적용 | Irregular time series용 conditional flow를 쓰면 측정 시각이 제각각인 생리값의 24시간 경과를 LOCF(last observation carried forward)와, 마지막 값에 경과 시간별 잔차 분포를 더한 확률적 LOCF보다 정확하게(CRPS) 생성할 수 있다. |
| (2) Observational data만으로 counterfactual 경과를 만드는 g-computation | 결정과 treatment를 조건으로 학습한 생성 모델에 다른 결정이나 치료를 대입하면, 그 intervention이 이루어졌을 때의 경과를 얻을 수 있다. |
| (3) "Extubation"과 "유지" 두 결정의 24시간 시나리오 생성 | Guidance로 결정을 conditioning하면 드문 extubation 쪽도 유지 쪽처럼 관측 비율 baseline보다 정확한 시나리오를 만들 수 있다. |
| (4) Flow Matching(FM) 모델 도입 | 같은 구조에서 FM을 쓰면 NF보다 유연한 분포를 표현할 수 있어 더 정확한 예측이 가능하다. |

실험에는 MIMIC-IV v3.1의 invasive mechanical ventilation 환자 7,366명(train 5,156명, validation 1,105명, test 1,105명)에서 추출한 decision point 777,145건(이 중 extubation 1,846건)을 사용했다. 모델은 decision 시점 $t_0$ 이전 48시간 이력 $H$와 결정 $a$(0: extubation, 1: 유지)를 받아 향후 24시간 경과 $Y$를 생성한다. $Y$는 연속 생리값 12종의 불규칙 측정, 시간별 respiratory support state $S_h$(room air, low-flow oxygen, HFNC, NIV, invasive ventilation, death), 시간별 treatment $T_h$(sedative 지속 주입 및 vasopressor on/off)로 구성된다.

결론부터 말하면 **불규칙한 ICU 자료에 대한 생성 모델의 적용은 가능했지만, g-computation과 Flow Matching은 목표에 이르지 못했다.** 목표 1은 LOCF보다는 정확했지만 확률적 LOCF는 자주 측정되는 변수에서만 넘었고, 목표 2는 이론적 가정의 위반 때문에 실패했다. 목표 3은 인공호흡기 유지 쪽에서만 baseline을 안정적으로 웃도는 성능을 보였으며, 목표 4는 training objective의 차이 때문에 실패했다. 이하에서는 목표마다 어디까지 확인했고 무엇이 왜 작동하지 않았는지를 이론과 실험으로 나누어 살펴본다.

## 2. 이론

### 2.1 g-computation

Conditional exchangeability($Y^a \perp A \mid H$), positivity($p(A = a \mid H) > 0$), consistency($Y = Y^A$)의 세 가정이 성립하면 $p(Y^a \mid H) = p(Y \mid H, A = a)$가 된다(g-formula; Robins, 1986). 이 조건 아래에서는 conditional generative model $p(Y \mid H, a)$에 두 결정을 각각 대입해 표본을 뽑는 것만으로 환자별 counterfactual 시나리오를 얻을 수 있다.

여기에 time-varying treatment까지 intervention하려면 causal generative order가 추가로 필요하다. 각 시각 $h$의 생리 상태 $L_h$를 오직 그 이전까지의 상태와 treatment만으로 생성하고, 그다음에 treatment를 정하는 sequential 구조 $\prod_h p(L_h \mid \bar L_{h-1}, \bar T_{h-1} = \bar t_{h-1})$를 따라야 한다. 이 순서를 지키지 않으면 특정 treatment를 입력하더라도 그 treatment를 강제로 시행했을 때의 효과(intervention, do)가 아니라, 실제로 그 treatment를 받았던 환자 집단으로의 단순 conditioning(seeing)에 그치게 된다.

### 2.2 Conditional normalizing flow(ProFITi)와 Flow Matching

ProFITi는 과거 이력과 '어떤 시각에 어떤 변수를 예측할지'를 나타내는 query $((t_k, c_k))_{k=1:K}$가 주어졌을 때, 해당 측정값 $y \in \mathbb{R}^K$의 joint density를 change-of-variables 공식 $\hat p(y) = p_Z(f^{-1}(y))\,|\det \partial f^{-1}(y)/\partial y|$(논문 식 3)로 정확히 계산한다. 학습은 query 수로 정규화한 negative log-likelihood(NLL; 식 1, 17)를 최소화하는 방식으로 진행된다. Invertible transformation $f^{-1}$은 정렬된 query에 lower-triangular attention을 적용하는 SITA(식 8–10), invertible activation인 Shiesh(식 12), 그리고 조건별 element-wise affine 변환(식 14)을 쌓아 구성한다.

반면 Flow Matching(FM; Lipman et al., 2023)은 Gaussian noise $z$에서 실제 데이터 $y$로 이어지는 linear path $y_\tau = (1-\tau)z + \tau y$의 target velocity $u = y - z$를 regression loss $\mathbb{E}\sum_k \|v_\theta(y_\tau, \tau; h)_k - u_k\|^2$로 학습한다. 생성할 때는 학습된 velocity field $dy/d\tau = v_\theta$를 numerical integration해 표본을 얻는다. Invertibility 제약이 없어 구조가 유연하지만, NF와 달리 exact likelihood를 직접 계산해 최적화하지는 않는다.

### 2.3 결정 $a$를 conditioning하는 네 가지 방법

1. Direct conditioning: 학습 단계부터 결정 $a$를 모델 입력에 넣어 $p(Y \mid H, a)$를 직접 학습한다.
2. Classifier guidance: 결정 없이 학습한 모델 $p(Y \mid H)$에서 proposal 표본을 뽑은 뒤, 별도로 학습한 classifier $p_\phi(a \mid H, Y)$의 확률로 importance resampling을 수행해 $p(Y \mid H, a) \propto p(Y \mid H)\,p_\phi(a \mid H, Y)$를 근사한다. Target distribution은 g-computation과 같지만, proposal distribution $p(Y \mid H)$가 target 영역을 충분히 덮어 주어야 제대로 작동한다.
3. State-constrained conditioning: 이 문제에서 결정 $a$는 extubation 직후 첫 시각의 respiratory support state로 정의된다($a = 0 \Leftrightarrow S_1 \in A_0$). 따라서 $p(Y \mid H, a) = p(Y \mid H)\,\mathbf{1}[S_1 \in A_a]/p(S_1 \in A_a \mid H)$가 정확히 성립하며, autoregressive state model의 첫 시각 분포를 admissible set $A_a$로 truncate해 renormalize하면 rejection 없이 exact conditional 표본을 뽑을 수 있다. 경과 $Y$가 주어지면 결정 $a$는 이미 확정되므로 이론상 true classifier는 indicator function $\mathbf{1}[S_1 \in A_a]$와 같다. 결국 classifier guidance는 이론적으로 이 방법과 같은 분포를 겨냥하며, 별도로 학습한 classifier는 approximation error만 더하는 셈이 된다.
4. Classifier-free guidance(CFG; Ho & Salimans, 2022): 학습 때 확률 0.1로 조건을 가려 conditional·unconditional 분포를 함께 배운 뒤, 생성 시 $p(Y \mid H, c)^w p(Y \mid H)^{1-w} = p(Y \mid H, c)\,[p(c \mid H, Y)/p(c \mid H)]^{w-1}$에서 표본을 뽑는다. $w = 1$이면 direct conditioning과 같지만, $w > 1$은 조건의 영향을 인위적으로 과장한 분포이므로 g-computation이 요구하는 true conditional distribution이 아니며, 분포를 좁혀 calibration도 해친다.

## 3. 구현과 평가

원래의 ProFITi를 ICU 자료에 그대로 적용하자 몇 가지 구조적 문제가 드러나, 아래 표와 같이 모델을 수정했다.

| ProFITi에서 수정한 부분 | 원래 구조를 그대로 썼을 때 생긴 문제 |
|---|---|
| Respiratory support state·death를 flow 밖의 autoregressive categorical model로 분리 | Continuous flow와 dequantization으로 이산 state를 다루자 grid 생성에서 확률이 category 경계 밖으로 새어 나가 예측이 무너짐(state skill −0.8 ~ −1.9) |
| Query 간 self-attention 제거 | 측정 빈도 패턴("자주 재는 환자 = 중증")을 학습해 생성 결과가 중증 쪽으로 치우침(12–24h CRPS/LOCF: FiO₂ 1.47, lactate 1.20, pH 1.05 → 제거 후 0.89, 0.94, 0.74) |
| SITA의 off-diagonal 항을 row diagonal dominance($\sum_j \lvert A_{kj}\rvert < 0.9\,A_{kk}$)로 제한 | 학습 때보다 긴 grid query($K = 336$)를 생성할 때 inverse가 수치적으로 발산함 |
| 결정 $a$와 시간별 treatment model 추가 | 기존 구조에는 counterfactual 조건을 넣을 경로가 없음 |

전체 모델은 $p(Y \mid H, a) = p(S \mid H, a)\,p(T \mid S, H, a)\,p(Y_{\text{cont}} \mid S, T, H, a)$로 분해해 구현했다. Respiratory support state $S$와 treatment $T$는 시간별 autoregressive categorical model로, 연속 생리값 $Y_{\text{cont}}$는 NF 또는 FM으로 생성한다. 생성 시 실제 측정 시각을 그대로 query로 주면 측정 패턴 자체가 미래 정보를 누출(leakage)하게 되므로(예: FiO₂가 기록되었다는 사실만으로 산소 치료 중임을 알 수 있음), 시나리오 생성과 평가는 1시간 간격의 grid 위에 모든 변수를 올려놓고 수행했다.

성능은 세 가지 지표로 평가했다. 시간별 6개 respiratory support state는 단순 관측 비율 baseline 대비 Brier score 개선 정도를 나타내는 skill score로 채점했고(0보다 크면 baseline보다 우수, 음수면 미달), reintubation·respiratory failure·death 같은 주요 event는 예측 발생 비율을 관측 비율과 비교했으며, 연속 생리값은 실제 측정값을 그 시각이 속한 grid 시각의 생성 분포와 비교한 CRPS로 평가했다. 연속값 baseline은 LOCF(점 예측이므로 CRPS = 절대 오차)와, 마지막 값에 train split에서 모은 변수 × 경과 시간 구간별 잔차 분포를 더한 확률적 LOCF 두 가지이며, 48시간 이력에 해당 변수의 관측이 없는 질의(lactate 6%, 나머지 0–2%)는 비교에서 뺐다. 비율은 환자 평균의 비로 내고, 같은 환자의 decision point가 반복되므로 환자 단위 bootstrap(1,000회)으로 95% CI를 구했다. Counterfactual 시나리오는 실제 관측값이 없어 검증할 수 없으므로, 실제로 관찰된 결정을 조건으로 사례당 표본 100개를 생성해 채점했다. 평가 사례는 각 split의 extubation 전부와 환자당 유지 최대 4건이다(validation: extubation 302건, 유지 4,301건). 모델과 설정 선택은 모두 validation split에서 마쳤고, 목표 1의 최종 성능만 test split(extubation 247건, 유지 4,290건)에서 한 번 평가했다. Conditioning 방법과 treatment modeling 비교는 짧은 학습(12 epoch) 설정에서, NF 대 FM 비교와 최종 모델 평가는 early stopping까지 충분히 학습한 뒤 진행했다.

## 4. 목표별 결과와 실패 원인 (§4.1의 연속값 성능은 test split, 나머지는 validation split)

### 4.1 목표 1: 불규칙·희소 자료의 생성

첫 번째 가설은 LOCF와 비교하면 성립했지만, 확률적 LOCF와 비교하면 일부 변수에서만 성립했다. Test split에서 최종 NF 모델의 연속 생리값 12종 CRPS는 LOCF 절대 오차의 geometric mean 0.705배(95% CI 0.695–0.715)로 validation split(0.701배)과 같았다. 그러나 점 예측인 LOCF는 분포를 내는 어떤 모델이든 이기기 쉬운 상대다. 마지막 값에 경과 시간별 잔차 분포를 더한 확률적 LOCF 대비로는 개선이 0.895배(0.883–0.908)로 줄었고, 예측 시점이 멀수록 더 작아졌다(0–1시간 0.873배, 12–24시간 0.928배). 변수별로는 HR·MAP·RR·temperature·PaO₂·PaCO₂·RASS·GCS motor가 전 구간에서 0.72–0.95배로 앞섰다. 반면 FiO₂(6–24시간 1.12–1.22배)와 lactate(6–24시간 1.12–1.24배)는 확률적 LOCF보다 나빴고, pH와 SpO₂도 12–24시간에는 1.08–1.10배로 뒤졌다(부록 D.0). 이력을 조건으로 쓴 이득은 자주 측정되면서 시간에 따라 변하는 변수에서만 확인된 셈이다. 다만 뒤진 변수 중 lactate는 측정이 드물고 FiO₂는 의료진이 계단식으로 조정하는 설정값이어서, 원인이 sparsity인지 변수 자체의 변화 양상인지는 이 비교만으로 구분되지 않는다. 또한 비교 대상이 두 LOCF뿐이어서 불규칙 시계열용 구조가 다른 생성 모델보다 낫다는 것까지 보인 것은 아니다. §3의 수정은 LOCF를 이기기 위해서가 아니라 1시간 grid에서 시나리오를 생성하기 위해 필요했다. 실제 측정 시각을 query로 넣은 수정 전 ProFITi도 LOCF보다는 나았지만, 이 설정에서는 측정 패턴을 통해 미래 정보가 누출되므로 시나리오 생성에 쓸 수 없다.

Sparsity는 평가 결과도 왜곡했다(validation split). 예를 들어 extubation 후 respiratory failure(ABG 기준)를 1시간 grid에서 6시간마다 판정하면 예측 발생률이 0.230으로 실제 관측(0.108)의 두 배가 넘었다. 반면 같은 표본을 실제 ABG가 측정된 시각(하루 평균 약 1.2회)에서만 판정하자 예측 비율이 0.131로 내려와 관측치에 훨씬 가까워졌다. 실제 임상에서는 검사를 자주 시행하지 않아 포착되지 않는 구간까지 grid 위에서 촘촘히 판정하면서 과대 예측처럼 보였던 셈이다.

### 4.2 목표 2: g-computation

Observational data만으로 counterfactual 경과를 얻으려던 두 번째 목표는 결정 $a$와 시간별 treatment 모두에서 한계에 부딪혔다. 먼저 extubation·유지 결정에 대한 g-computation은 형식상 구현되었지만 causal inference의 가정이 자료 단계에서 이미 깨져 있었다. 유지 사례의 72%는 추정된 propensity $p(\text{extubation} \mid H)$가 0.05 미만이어서, 이 환자들에게 extubation을 대입한 시나리오는 사실상 extrapolation에 해당한다(positivity 위반). 또한 실제 extubation 결정에는 수치 이력 밖의 정보(spontaneous breathing trial(SBT) 결과, 의료진의 임상 판단 등)가 크게 작용한다. 과거 이력만으로 향후 24시간 생리값 변화의 크기를 예측했을 때 rank correlation이 0.40–0.45에 그쳤다는 점도 unmeasured confounding이 크다는 방증이며, counterfactual 경과는 실제 관측값이 없어 사후 검증도 불가능하다.

시간별 treatment에 대한 g-computation은 모델의 generative order 때문에 구조적으로 실패했다. 같은 환자에게 같은 난수를 고정한 채 treatment만 바꿔 12–24시간 경과("중단 − 유지", 부록 D.3)를 비교하자, sedative 중단은 RASS +0.41, GCS +0.24, HR +4.1, MAP +2.1로 임상적으로 그럴듯한 방향을 보였다. 그러나 vasopressor 중단은 MAP −0.02(95% CI −0.11, 0.07), lactate −0.15로 나타나 혈압 저하와 lactate 상승을 일으켜야 하는 약리 효과와 반대였다. 실제 임상에서는 의료진이 그 시각의 혈압과 lactate를 보고 vasopressor를 조절하지만($L_h \to T_h$), 현재 모델은 24시간 respiratory support state를 먼저 뽑고 treatment를 정한 뒤 각 시각의 생리값을 같은 시각의 treatment에 conditioning해 생성한다($T_h \to L_h$). 그 결과 모델에게 "vasopressor 중단"은 약을 끊는 intervention이 아니라 "약을 끌 수 있을 만큼 이미 안정된 환자"라는 증거로 작동해, confounding by indication을 그대로 재현하고 말았다. 결국 **treatment를 지정해 생성한 경과는 causal intervention이 아니라 관찰된 treatment에 대한 단순 conditioning이었다.** 게다가 treatment $T$는 같은 이력 $H$에서 뽑히는 latent variable이므로 marginalize하면 $\sum_T p(T \mid H, a)\,p(Y \mid T, H, a) = p(Y \mid H, a)$가 되며, 실제로 treatment를 함께 생성해도 연속값 CRPS 비율은 0.996으로 treatment 없는 모델과 차이가 없었다(부록 D.4).

### 4.3 목표 3: extubation 대 유지 시나리오

세 번째 가설은 유지 시나리오에서만 성립했다. Extubation 쪽에서는 기대했던 guidance 기법이 모두 baseline을 밑돌았고, **Extubation 시나리오는 결정을 학습 단계부터 직접 조건으로 넣었을 때만 관측 비율 baseline을 넘었다.**

| Conditioning 방법 (짧은 학습) | Extubation state skill (0–1h / 0–6h / 12–24h) | 유지 state skill (12–24h) | Extubation 표본 rejection / ESS |
|---|---|---|---|
| Direct conditioning | 0.155 / 0.095 / 0.073 | 0.174 | – |
| State-constrained conditioning | −0.208 / −0.040 / −0.012 | 0.173 | 0% / 100% |
| Classifier guidance | −0.242 / −0.130 / −0.075 | 0.167 | 68% / 25% |

유지 시나리오는 세 방법 모두 baseline보다 나았지만 extubation 시나리오에서는 결과가 크게 갈렸다. 전체 decision point 중 extubation이 0.24%에 불과해 학습 시 extubation에 가중치를 주어도 여전히 사례의 94%가 유지이기 때문에, 결정 없이 학습한 $p(Y \mid H)$는 extubation 환자의 경과조차 유지 쪽으로 예측하는 경향이 강했다. 그 위에 post-hoc conditioning을 얹어 봐야, 설령 exact Bayesian conditioning(state-constrained)을 쓰더라도 첫 시각 state만 extubation에 맞춰 줄 뿐 이후 경과까지 바로잡지는 못했다. Classifier guidance 역시 결정을 무시한 생성보다는 나아졌지만(state까지 flow로 생성하는 기반 모델에서 extubation 첫 1시간 state CRPS 1.031 → 0.708, direct conditioning 0.111), 그 개선의 대부분은 첫 state가 결정과 모순되는 표본을 걸러내는 filter 효과에서 왔다. 실제로 filtering만 정확히 수행한 state-constrained conditioning이 classifier guidance보다 성적이 나았고, 연속 생리값 예측에서는 classifier guidance가 결정 없는 생성보다도 떨어져 §2.3의 예측과 일치했다.

다만 direct conditioning 역시 extubation 쪽에서는 한계가 뚜렷했다. 충분히 학습한 뒤에도 extubation state skill은 0.04–0.07에 머물렀고, extubation 뒤 다시 invasive ventilation으로 전환되는 비율(reintubation)을 2–6시간 0.007(관측 0.046), 13–24시간 0.024(관측 0.088)로 크게 낮게 생성해 extubation 성공을 과신했다. 이는 유지 쪽 분포에 끌려가서 생긴 오차가 아니므로, unconditional 분포에서 멀어지게 밀어내는 CFG($w > 1$)를 쓰면 오히려 과신을 키우는 방향이 된다. 게다가 CFG는 state가 정해진 뒤의 연속값 생성에만 적용되므로, reintubation을 과소 예측하는 state model 자체의 오차에는 영향을 주지 못한다.

### 4.4 목표 4: Flow Matching

네 번째 가설도 실험 결과 기각되었다. 연속 생성기만 FM으로 바꾸자 전체 CRPS가 NF의 1.041배로 나빠졌고, 특히 가까운 시간대일수록 격차가 컸다(0–1시간 1.062배, 12–24시간 1.016배, 부록 D.1). 오차가 커진 이유는 분포가 넓게 퍼져서가 아니라 예측 중심 자체가 acidosis 쪽으로 치우쳤기(bias) 때문이다(pH −0.02 ~ −0.03, PaCO₂ +1.3 ~ +1.8, lactate +0.4 ~ +0.6). 이 bias 때문에 extubation 후 respiratory failure도 실제 관측(0.108)이나 NF(0.230)보다 훨씬 높은 0.346으로 과대 예측했다. 학습을 더 오래 시켜 CFM loss가 0.490에서 0.473으로 줄어들어도 NF와의 격차는 짧은 학습 때(1.019배)보다 오히려 커졌고, integration step을 16에서 64로 늘려도 CRPS는 0.4%만 변했다. CFG를 적용했을 때도 bias만 더 커졌다($w = 1.5$에서 1.045 → 1.056).

원인은 training objective의 차이에 있다. NF는 exact log-likelihood를 최대화하므로 조건부 분포의 중심이 조금만 어긋나도 objective가 즉각 나빠진다. 반면 FM의 regression loss는 데이터 자체에 내재된 irreducible noise variance가 대부분을 차지해, 작은 systematic bias에는 큰 penalty를 주지 않는다. 그렇게 velocity field에 남은 미세한 오차가 numerical integration을 거치며 표본 전체의 이동으로 누적된다. 특히 대부분 최댓값 6에 몰려 있는 GCS motor score처럼 상한이 있는 이산형 변수에서는 likelihood 학습이 뾰족한 분포를 정확히 잡아내는 반면, FM은 probability mass를 아래쪽으로 퍼뜨려 bias가 늘 음수로 나타났다. 결국 **FM은 velocity field에 누적된 systematic bias 때문에 exact likelihood로 학습한 NF보다 성능이 떨어졌다.**

## 5. 결론과 한계

불규칙하고 희소한 ICU 자료의 경과를 1시간 grid 위에서 생성하는 일은 기존 ProFITi에서 이산 state 분리, query 간 self-attention 제거, row diagonal dominance 제약을 도입해 구현할 수 있었고, 연속 생리값은 LOCF보다 정확했다. 다만 확률적 LOCF를 넘은 것은 자주 측정되는 변수에서였고, lactate·FiO₂와 후반 pH·SpO₂에서는 넘지 못했다. 그러나 observational data 기반의 g-computation은 positivity와 conditional exchangeability가 깨진 현실 데이터에서 extrapolation이 되었고, treatment 지정 시나리오는 generative order의 한계로 intervention이 아닌 conditioning에 머물렀다. Conditioning 기법 중 classifier guidance는 사실상 첫 state filter로 환원되었고 CFG($w > 1$)는 target distribution 자체를 왜곡했으며, extubation 시나리오는 direct conditioning을 했을 때만 baseline을 넘었다. 연속 생성기 비교에서도 FM은 velocity field의 bias로 인해 NF에 미치지 못했다. 이에 따라 최종 모델은 수정된 ProFITi(NF)에 direct conditioning과 시간별 state·treatment autoregressive categorical model을 결합한 구성으로 정리했다. 향후 treatment에 대한 진정한 intervention 효과를 추정하려면 state·treatment·생리값을 시각마다 번갈아 생성하는 sequential causal 구조가 필요하며, extubation 시나리오의 신뢰도를 높이려면 reintubation을 과소 예측하는 state model의 calibration이 뒷받침되어야 한다.

이 연구에는 몇 가지 한계도 남아 있다. Validation split의 extubation 사례가 302건으로 적고, 각 실험 비교를 single seed로만 수행했다. 실제로 같은 구조의 state model이라도 training seed에 따라 extubation state skill이 0.04–0.06 정도 달라졌기 때문에, 연속 생성기 비교는 이러한 변동의 영향을 받지 않는 연속 생리값 지표로 한정했다. 목표 1은 LOCF와 확률적 LOCF 외의 비교 대상(다른 생성 모델)이 없다. §3의 수정 중 연속 생리값 정확도에 준 영향을 누출 없는 grid 조건에서 잰 것은 query 간 self-attention 제거뿐이며, 이산 state 분리와 row diagonal dominance 제약의 영향은 그런 비교 모델이 없어 확인하지 못했다. 또한 FM은 기본 linear path 구성 하나만 시험해 다양한 변형을 비교하지 못했고, treatment 기록은 데이터셋에 저장 시각이 없어 leakage 차단이 완전하다고 보장하기 어렵다.

---

## 부록 A. 핵심 코드 (각주 포함)

별도 문서(appendix_code.md)로 첨부한다. 핵심 소스를 그대로 옮기고 묶음마다 본문과 연결되는 각주를 달았다. 수록 항목은 A.1 element-wise conditional affine(논문 식 14), A.2 SITA와 row diagonal dominance(식 8–10), A.3 Shiesh(식 12–13), A.4 conditional triangular flow(식 15), A.5 log-likelihood의 분해와 flow density(식 3), A.6 generative order(state → treatment → 생리값, §4.2), A.7 첫 state 제약, A.8 treatment 지정, A.9 conditional Flow Matching과 classifier-free guidance, A.10 classifier guidance, A.11 state-constrained conditioning, A.12 grid 생성과 실제 ABG 시각 판정, A.13 treatment를 지정한 생성이다.

## 부록 B. 참고문헌

- Yalavarthi, V. K., Scholz, R., Born, S., & Schmidt-Thieme, L. (2025). Probabilistic Forecasting of Irregularly Sampled Time Series with Missing Values via Conditional Normalizing Flows. *AAAI-25*, 21877–21885.
- Robins, J. (1986). A new approach to causal inference in mortality studies with a sustained exposure period—application to control of the healthy worker survivor effect. *Mathematical Modelling*, 7(9–12), 1393–1512. https://doi.org/10.1016/0270-0255(86)90088-6
- Villani, C. (2009). *Optimal Transport*. Springer. (Knothe–Rosenblatt rearrangement; 위 논문 §4에서 인용)
- Ho, J., & Salimans, T. (2022). Classifier-Free Diffusion Guidance. arXiv:2207.12598 (NeurIPS 2021 Workshop on Deep Generative Models and Downstream Applications).
- Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., & Le, M. (2023). Flow Matching for Generative Modeling. *ICLR 2023*. arXiv:2210.02747.
- Johnson, A. et al. MIMIC-IV (v3.1). PhysioNet.

## 부록 C. AI 활용 기록 【작성 예정】

- 전체 기록(RAW)과 AI·인간 기여 구분을 여기에 첨부한다.

## 부록 D. 세부 결과

### D.0 최종 NF 모델 대 LOCF·확률적 LOCF (test split)

CRPS 비율(1보다 작으면 모델이 나음). 괄호는 환자 단위 bootstrap 95% CI. 환자 수와 LOCF가 있는 질의 비율은 12–24h 기준이다.

| 변수 | 환자 | LOCF 있는 질의 | LOCF 대비 0–1h / 6–12h / 12–24h | 확률적 LOCF 대비 0–1h | 6–12h | 12–24h |
|---|---|---|---|---|---|---|
| HR | 1071 | 100% | 0.69 / 0.66 / 0.67 | 0.90 (0.88, 0.92) | 0.89 (0.87, 0.91) | 0.92 (0.89, 0.94) |
| MAP | 1070 | 100% | 0.62 / 0.61 / 0.63 | 0.82 (0.80, 0.85) | 0.83 (0.81, 0.85) | 0.87 (0.85, 0.89) |
| RR | 1071 | 100% | 0.63 / 0.61 / 0.62 | 0.78 (0.76, 0.80) | 0.80 (0.78, 0.82) | 0.82 (0.81, 0.84) |
| SpO₂ | 1070 | 100% | 0.68 / 0.71 / 0.85 | 0.84 (0.82, 0.87) | 0.91 (0.88, 0.94) | 1.10 (1.03, 1.17) |
| Temperature | 1026 | 98% | 0.69 / 0.61 / 0.61 | 0.92 (0.89, 0.95) | 0.83 (0.80, 0.85) | 0.83 (0.81, 0.86) |
| FiO₂ | 983 | 100% | 0.86 / 1.01 / 1.05 | 0.94 (0.87, 1.01) | 1.12 (1.08, 1.18) | 1.22 (1.16, 1.27) |
| PaO₂ | 661 | 98% | 0.56 / 0.63 / 0.62 | 0.72 (0.62, 0.82) | 0.80 (0.76, 0.85) | 0.81 (0.76, 0.86) |
| PaCO₂ | 661 | 98% | 0.68 / 0.68 / 0.69 | 0.91 (0.86, 0.95) | 0.93 (0.90, 0.96) | 0.95 (0.92, 0.97) |
| pH | 665 | 98% | 0.68 / 0.73 / 0.78 | 0.92 (0.87, 0.96) | 1.00 (0.97, 1.04) | 1.08 (1.02, 1.14) |
| Lactate | 462 | 94% | 0.89 / 1.00 / 0.90 | 1.09 (0.92, 1.30) | 1.24 (1.09, 1.41) | 1.12 (1.01, 1.24) |
| GCS motor | 1059 | 100% | 0.82 / 0.70 / 0.67 | 0.88 (0.83, 0.93) | 0.78 (0.74, 0.82) | 0.76 (0.73, 0.80) |
| RASS | 910 | 100% | 0.70 / 0.63 / 0.60 | 0.81 (0.76, 0.85) | 0.79 (0.76, 0.82) | 0.79 (0.77, 0.82) |
| 12변수 geometric mean | | | 0.702 / 0.704 / 0.713 | 0.873 (0.852, 0.893) | 0.900 (0.885, 0.916) | 0.928 (0.910, 0.948) |

- 전 구간 geometric mean: LOCF 대비 0.705(0.695, 0.715), 확률적 LOCF 대비 0.895(0.883, 0.908). Validation split은 각각 0.701, 0.893으로 같은 수준이다.
- 결정별: extubation 0.598 / 0.791, 유지 0.711 / 0.900(LOCF / 확률적 LOCF 대비).
- 확률적 LOCF의 경과 시간 구간(마지막 관측 → 질의 시각): 0–1, 1–3, 3–6, 6–12, 12–24, 24–48, 48h 이상. 잔차 분포는 train split 20,000 사례에서 모았다.

### D.1 NF 대 FM 변수별 비교 (validation split)

| 변수 | CRPS 비 FM/NF 0–1h | 6–12h | 12–24h | Bias(median − 관측) FM | NF |
|---|---|---|---|---|---|
| pH | 1.20 | 1.16 | 1.11 | −0.017 ~ −0.032 | −0.003 ~ −0.014 |
| PaCO₂ | 1.10 | 1.07 | 1.06 | +1.3 ~ +1.8 | −0.4 ~ −1.4 |
| Lactate | 1.21 | 1.19 | 1.33 | +0.4 ~ +0.6 | +0.2 ~ +0.3 |
| GCS motor | 1.15 | 1.15 | 1.19 | −0.13 ~ −0.36 | +0.01 ~ +0.09 |
| SpO₂ | 1.03 | 0.95 | 0.80 | | |
| FiO₂ | 0.98 | 0.92 | 0.90 | | |
| HR / MAP | 1.02 / 1.01 | 1.00 / 0.98 | 0.95 / 0.95 | | |
| 12변수 geometric mean | 1.062 | 1.034 | 1.016 | 전체 1.041 | |

- 관측값이 생성 분포의 10–90% 구간을 한쪽으로만 벗어나는 경향이 뚜렷했다(예: pH는 관측값의 21–28%가 분포 위쪽으로 벗어남). 실제 ABG 시각으로 판정한 respiratory failure 비율도 FM 0.194, NF 0.131로 격차가 유지되었다(관측 0.108).
- State skill과 reintubation 지표는 FM 쪽 모델이 더 높게 나왔지만(extubation 0–6h 0.083 대 0.038), respiratory support state model은 두 모델에서 구조가 같고 연속 생성기와 매개변수를 공유하지 않으므로 이는 training seed에 따른 변동이다.
- Validation loss 기준으로 선택한 epoch: FM 73 epoch 중 58번째, NF 49 epoch 중 44번째.
- Integration step 비교: validation split의 extubation 사례 전부와 유지 사례 1,000개에서 FM/NF 비율은 1.045(16 step) → 1.041(64 step), pH 12–24h bias는 −0.034 → −0.032, PaCO₂는 +2.24 → +2.11로 변화가 미미했다.

### D.2 결정 conditioning 진단

- Classifier guidance: extubation proposal 표본 rejection 68%, ESS 25%, ESS가 10% 미만인 사례 28%.

### D.3 Treatment를 지정한 생성 (최종 NF 모델, validation split, $t_0$에 해당 treatment 중인 사례, 12–24h "중단 − 유지")

| 시나리오 | 사례 | RASS | GCS motor | HR | MAP | Lactate | pH |
|---|---|---|---|---|---|---|---|
| Sedative 중단 | 323 | +0.41 (0.37, 0.44) | +0.24 (0.22, 0.26) | +4.1 (3.9, 4.4) | +2.1 (1.9, 2.2) | – | – |
| Vasopressor 중단 | 241 | +0.26 (0.24, 0.28) | +0.22 (0.19, 0.24) | +0.7 (0.6, 0.9) | −0.02 (−0.11, 0.07) | −0.15 (−0.29, −0.01) | +0.012 |

다른 treatment는 $t_0$ 시점의 상태로 고정했다. 세 시나리오(유지·중단·모델 생성)는 같은 난수를 공유해 state 경로와 base noise가 동일하다.

### D.4 Treatment 생성 세부 결과 (짧은 학습 설정)

- Treatment를 생성한 모델 / treatment 없는 모델의 CRPS 비율: lactate 0.86–0.92(bias 0.31 → 0.07), 후반 FiO₂ 0.92–0.96, PaO₂ 1.06.
- Treatment 이력을 입력으로만 넣은 모델 대비 treatment까지 함께 생성한 모델: reintubation 0.058 → 0.072, rescue ventilation 0.071 → 0.082(관측 0.117), hypoxemic respiratory failure(PaO₂) 0.044 → 0.036(관측 0.019), extubation 13–24h room air 비율 0.308 → 0.246(관측 0.194). 반면 hypercapnic respiratory failure와 death 비율은 관측에서 더 멀어졌고, 사례별 Brier score는 0.001–0.003 차이로 미미했다.
