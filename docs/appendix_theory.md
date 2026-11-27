# VentFlow 보충 자료 — 이론

[보고서](report.md) §2(이론)의 세부 설명과 수식, 그리고 §4.2의 해석을 정리한 자료다. §1–2는 보고서 §2.1(g-computation), §3은 §2.2(ProFITi와 Flow Matching), §4는 §2.3(결정 conditioning 방법), §5는 §4.2의 결과 해석에 대응한다. Counterfactual 관련 표기와 가정은 Wu et al. (2024)를, ProFITi의 표기와 식 번호는 Yalavarthi et al. (2025)를 따른다. 다만 ProFITi가 $f$를 flow의 변환으로 쓰므로, density는 모두 $p$로 적는다.

VentFlow에는 두 가지 질문이 있다. 첫째, 같은 과거 이력에서 지금 extubation을 하거나 invasive ventilation을 유지하면 이후 24시간 경과는 어떻게 달라지는가? 둘째, 이후 24시간 동안 sedative나 vasopressor의 투여 규칙을 바꾸면 경과는 어떻게 달라지는가? 첫 질문은 한 시점의 결정, 둘째 질문은 반복되는 treatment에 관한 것이다. 어느 쪽이든 counterfactual simulation은 환자의 이력을 고정하고 결정이나 treatment만 바꾼 뒤 모델이 생성한 경과를 읽는 일이다(Wang et al., 2026).

## 1. 한 시점의 결정과 g-formula

$H$는 결정 직전 48시간 이력, $A \in \{0, 1\}$은 실제 결정($0$은 extubation, $1$은 유지), $Y$는 이후 24시간 경과다. $Y(a)$는 결정을 $A = a$로 정했다면 관찰되었을 경과다. 한 환자에게는 실제 결정의 $Y(A)$만 관찰되고, 나머지 결정의 $Y(a)$가 counterfactual이다. $A=1$은 결정 시점에 invasive ventilation을 유지한다는 뜻이며, 이후 24시간 동안 계속 유지하도록 정하는 것은 별도의 intervention이다.

$Y(a)$의 분포는 $Y$의 marginal 분포와 다르고, $A = a$였던 환자들의 단순 조건부 분포 $p(y \mid h, a)$와도 일반적으로 다르다. 둘을 같게 만드는 표준 가정은 다음 세 가지다.

1. Consistency: 어떤 환자에게 $A = a$이면 $Y(a) = Y$이다.
2. Positivity: $P\{H = h\} \neq 0$이면 모든 $a$에 대해 $P\{A = a \mid H = h\} > 0$이다.
3. Conditional exchangeability(strong ignorability): 모든 $a$에 대해 $Y(a) \perp A \mid H = h$이다.

Positivity는 각 이력에서 두 결정이 모두 일어날 수 있다는 뜻이다. Conditional exchangeability는 결정과 경과에 함께 영향을 주는 변수가 모두 $H$에 들어 있다는 뜻, 즉 unmeasured confounder가 없다는 뜻이며, 자료만으로는 검증할 수 없다. Consistency를 적용하려면 비교하는 intervention을 명확히 정의해야 하며, 임상적으로 중요한 시행 방식이 여럿이면 그중 어느 것인지 명시해야 한다.

가정 3으로 $Y(a)$의 분포를 같은 $H = h$에서 실제로 $A = a$였던 사례의 분포로 옮기고, 가정 1로 그 사례의 관찰된 $Y$로 바꾼다. 가정 2는 이 조건부 분포가 자료에서 정의되게 한다.

$$
P\{Y(a)\in B\mid H=h\}
= P\{Y(a)\in B\mid H=h,A=a\}
= P\{Y\in B\mid H=h,A=a\}.
$$

$B$는 관심 있는 경과의 집합이다. 두 결정 모두에서 정의할 수 있는 예로는 ‘24시간 시점에 생존해 있고 invasive ventilation을 받지 않는다’가 있다. 대상 집단의 사건 확률을 구할 때는 같은 이력 집합 $h_1,\ldots,h_n$에 두 결정을 각각 대입하고, 결정별로 $\frac{1}{n}\sum_i \widehat P\{Y\in B\mid H=h_i,A=a\}$를 계산한다. 이처럼 두 시나리오에 같은 이력 분포를 사용하는 것이 standardization이다(Robins, 1986).

VentFlow는 각 $(h_i,a)$에서 24시간 경과를 여러 번 생성한다. 표본 중 $B$를 충족한 비율로 사건 확률을 근사할 수 있고, 연속 생리값의 분포도 같은 표본으로 요약할 수 있다. 두 결정에 대한 분포는 각각 식별되더라도 한 환자의 $Y(0)$과 $Y(1)$이 어떻게 짝지어지는지는 추가 가정이 필요하다. 같은 난수를 쓰면 모델 안에서 시나리오를 짝지을 수 있지만, 그 짝이 실제 환자의 개인별 효과를 식별해 주지는 않는다.

## 2. 시간별 treatment를 바꾸는 g-formula

$L_h$를 시간 $h$의 treatment를 정하기 직전에 알려진 생리값과 respiratory support state, $T_h$를 그다음 treatment로 두고, $\bar L_h = (L_1, \ldots, L_h)$, $\bar T_h = (T_1, \ldots, T_h)$로 이력을 적는다. 이전 vasopressor 투여는 현재 MAP에 영향을 줄 수 있고, 현재 MAP는 다음 투여 결정과 이후 경과 모두에 영향을 줄 수 있다. 따라서 각 시점의 상태를 이전 treatment의 결과로 먼저 갱신한 뒤 그 상태에 따라 다음 treatment를 정해야 한다.

1. 초기 이력 $H$와 결정 $A=a$에서 시작한다.
2. 이전까지 생성한 상태와 treatment를 바탕으로 $L_h$를 생성한다.
3. 관찰 자료에서 의료진이 treatment를 선택한 분포 대신, 비교할 규칙 $g_h(H,a,\bar L_h,\bar T_{h-1})$로 $T_h$를 정한다.
4. 생성한 $L_h$와 지정한 $T_h$를 이력에 추가하고 다음 시점으로 넘어간다.

고정 경로 $\bar t=(t_1,\ldots,t_K)$를 지정했을 때의 경과를 $Y(a, \bar t)$라 하자. $t_h$는 시각이 아니라 시간 $h$의 treatment 값이다. §1의 가정을 매 treatment 시점으로 확장하면 다음과 같다(Wu et al., 2024).

1. Consistency: $A = a$이고 $\bar T = \bar t$이면 $Y(a, \bar t) = Y$이다.
2. Positivity: $P\{H=h, A=a, \bar L_h = \bar l_h, \bar T_{h-1} = \bar t_{h-1}\} \neq 0$이면 모든 $t_h$에 대해 $P\{T_h = t_h \mid H=h, A=a, \bar L_h = \bar l_h, \bar T_{h-1} = \bar t_{h-1}\} > 0$이다.
3. Sequential exchangeability: 모든 $h$에 대해 $Y(a, \bar t) \perp T_h \mid H, A = a, \bar L_h, \bar T_{h-1} = \bar t_{h-1}$이다.

이 가정 아래에서 지정한 경로의 상태 분포는 매 시점의 상태 분포를 곱해 얻는다. 마지막 투여의 영향까지 평가하려면 마지막 투여 후 상태 $L_{K+1}$까지 생성한다.

$$
p\big(\bar l_{K+1}(a,\bar t)\mid H\big)
=\prod_{h=1}^{K+1}
p(l_h\mid H,A=a,\bar L_{h-1}=\bar l_{h-1},\bar T_{h-1}=\bar t_{h-1}).
$$

같은 분포는 각 시점 propensity $p(t_h \mid \cdot)$의 역수로 관찰 자료를 가중한 형태(IPTW)로도 쓸 수 있으며, Wu et al. (2024, Lemma 1)은 이 가중치로 conditional generative model을 학습한다. VentFlow는 가중 없이 위의 곱 형태(g-computation)를 따른다. 가정 2는 비교할 규칙이 만들어 내는 이력에서 그 규칙이 지정한 treatment를 실제로 관찰할 가능성이 있어야 한다는 뜻이고, 가정 3은 treatment 직전의 이력이 그 treatment와 이후 경과의 공통 원인을 충분히 담아야 한다는 뜻이다. 시간 순서는 이 가정들을 모델에 적용할 수 있게 해 주는 조건이다(Keil et al., 2014).

## 3. Conditional normalizing flow(ProFITi)와 Flow Matching

**문제 설정.** ProFITi(Yalavarthi et al., 2025)는 irregularly sampled multivariate time series(IMTS)의 probabilistic forecasting 모델이다. 과거 관측은 시각·변수·값의 triple로 이루어진 sequence $x^{\text{OBS}} = ((t_i^{\text{OBS}}, c_i^{\text{OBS}}, o_i^{\text{OBS}}))_{i=1:I}$로, 예측할 대상은 시각과 변수만 지정한 query $x^{\text{QRY}} = ((t_k^{\text{QRY}}, c_k^{\text{QRY}}))_{k=1:K}$로 나타내고, $y_k$를 $k$번째 query에 대한 answer로 하는 $y \in \mathbb{R}^K$를 예측한다. 측정되지 않은 값은 sequence에 넣지 않으므로 결측을 보간할 필요가 없다. 목표는 query 수로 정규화한 joint negative log-likelihood(njNLL)

$$
\ell_{\text{njNLL}}(\hat p; p) := -\mathbb{E}_{(x^{\text{OBS}}, x^{\text{QRY}}, y)\sim p}\ \frac{1}{|y|}\log \hat p(y \mid x^{\text{OBS}}, x^{\text{QRY}}) \qquad (1)
$$

를 최소화하는 conditional density model $\hat p$를 찾는 것이다. 논문은 모델이 갖춰야 할 조건으로 (1) $x^{\text{OBS}}$와 $x^{\text{QRY}}$에 대한 conditional density일 것, (2) query 수 $K$가 사례마다 달라도 될 것, (3) query 순서를 바꾸면 출력도 같은 순서로 바뀌어 density가 변하지 않을 것(permutation invariance, 식 2)을 든다. VentFlow에서 $x^{\text{OBS}}$는 결정 직전 48시간 이력 $H$이고, 결정 $a$와 생성된 state·treatment 경로가 조건으로 더해진다.

**Normalizing flow.** Normalizing flow는 base distribution $p_Z(z) := \mathcal{N}(z; 0_K, I_{K\times K})$와 invertible·differentiable map $f(z; \theta): \mathbb{R}^K \to \mathbb{R}^K$로 이루어진 density model이다.

$$
\hat p(y; \theta) := p_Z\big(f^{-1}(y; \theta)\big)\,\left|\det\left(\frac{\partial f^{-1}(y; \theta)}{\partial y}\right)\right| \qquad (3)
$$

는 적분이 1인 proper density이므로, negative log-likelihood를 gradient descent로 직접 최소화해 학습할 수 있다. Predictor $x$에 conditioning하려면 $f$를 $f(z; x, \theta)$로 두고 모든 $x$와 $\theta$에서 $z$에 대해 invertible하게 만들면 된다. 생성할 때는 $z \sim p_Z$를 뽑아 $f$를 적용한다.

**ProFITi의 변환.** ProFITi는 query와 $x^{\text{OBS}}$의 embedding $x_1, \ldots, x_K$(encoder GraFITi, 식 16)를 조건으로, 다음 세 층을 묶은 block을 $L$개 쌓아 $f^{-1}$을 만든다.

- SITA(sorted invertible triangular attention, 식 8–10): dense attention matrix는 inverse에 $O(K^3)$이 들므로 lower-triangular 행렬을 쓴다. 다만 단순히 위쪽을 가리면 permutation invariance가 깨지므로, query를 시각, 그다음 변수 순으로 정렬한 뒤 적용하고 원래 순서로 되돌린다.
  $$
  \pi := \operatorname{argsort}(x_1 S, \ldots, x_K S), \qquad
  A^{\text{tri}}(X) := \text{softplus-diag}\big(\text{lower-triang}(A(X, X))\big) + \epsilon I, \qquad
  \text{SITA}(Z, X) := \big(A^{\text{tri}}(X^{\pi}) \cdot Z^{\pi}\big)^{\pi^{-1}}
  $$
  Determinant는 대각 원소의 곱이므로 $O(K)$, inverse는 전진 대입으로 $O(K^2)$에 계산된다. Knothe–Rosenblatt rearrangement(Villani, 2009)에 따라 triangular Jacobian으로도 임의의 두 분포를 잇는 변환을 표현할 수 있어 표현력이 줄지 않는다. 보고서 §3의 수정은 여기에 $\sum_{j<k} |A^{\text{tri}}_{kj}| < 0.9\,A^{\text{tri}}_{kk}$의 row diagonal dominance 제약을 더한 것이다.
- Shiesh(식 12): invertible이고 실수 전체를 덮으며 gradient가 0이 되지 않는 activation이다. 논문 실험과 같이 $b = 1$로 고정했다.
  $$
  \text{Shiesh}(u; b) := \frac{1}{b}\sinh^{-1}\big(e^{b}\sinh(b\,u)\big)
  $$
- EL(elementwise linear transformation, 식 14): 앞의 두 층은 영점을 옮기지 못하므로, 조건별 scale과 translation을 더한다. $\text{NN}^{\text{sca}}$는 $\exp(\tanh(\cdot))$ 출력으로 양수이고 유계여서 inverse가 보장된다.
  $$
  \text{EL}(y_k; x_k) := y_k \cdot \text{NN}^{\text{sca}}(x_k) + \text{NN}^{\text{trs}}(x_k)
  $$

세 층을 합친 block은 $\text{profiti-block}(y; x) := \text{Shiesh}(\text{EL}(\text{SITA}(y; x); x))$(식 15)이며, 학습은 식 3을 식 1에 넣은 njNLL(식 17)을 최소화한다.

**Flow Matching.** Flow Matching(FM; Lipman et al., 2023)은 변환 $f$를 직접 정의하는 대신 noise에서 데이터로 흘러가는 velocity field를 학습한다. 같은 조건 embedding $x$ 아래에서, $z \sim p_Z$와 answer $y$를 직선으로 잇는 경로 $y_\tau = (1-\tau)z + \tau y$ 위의 점마다 신경망 $v_\theta$가 그 경로의 속도 $u = y - z$를 맞히도록 다음 regression loss(conditional flow matching, CFM loss)를 최소화한다.

$$
\ell_{\text{CFM}}(\theta) := \mathbb{E}_{\tau\sim U[0,1],\ z\sim p_Z,\ (x, y)\sim p}\ \sum_{k=1}^{K}\big(v_\theta(y_\tau, \tau; x)_k - u_k\big)^2 .
$$

생성할 때는 $z$에서 출발해 $dy/d\tau = v_\theta(y, \tau; x)$를 $\tau = 0$부터 1까지 midpoint method로 numerical integration한다. 신경망이 invertible할 필요가 없어 구조를 자유롭게 고를 수 있는 대신, 식 3과 같은 exact likelihood를 계산해 최적화하지는 않는다. 이 loss의 최솟값은 0이 아니라 데이터에 내재된 noise의 분산만큼 남으므로, 예측 중심의 작은 systematic bias가 loss에 차지하는 비중이 작다(보고서 §4.4).

## 4. 결정 $a$를 conditioning하는 네 가지 방법

1. **Direct conditioning.** 학습 단계부터 결정 $a$를 모델 입력에 넣어 $p(Y \mid H, a)$를 직접 학습한다. §1의 가정 아래에서 이 분포가 곧 $p(Y(a) \mid H)$이다.
2. **Classifier guidance.** 결정 없이 학습한 모델 $p(Y \mid H)$에서 proposal 표본을 뽑은 뒤, 별도로 학습한 classifier $p_\phi(a \mid H, Y)$의 확률로 importance resampling을 수행해 $p(Y \mid H, a) \propto p(Y \mid H)\,p_\phi(a \mid H, Y)$를 근사한다. Target distribution은 g-computation과 같지만, proposal distribution $p(Y \mid H)$가 target 영역을 충분히 덮어 주어야 제대로 작동한다. 덮지 못하면 대부분의 표본이 버려지고 effective sample size(ESS)가 작아진다.
3. **State-constrained conditioning.** 이 문제에서 결정 $a$는 extubation 직후 첫 시각의 respiratory support state로 정의된다. 결정 $a$와 양립하는 state의 집합을 $\mathcal{S}_a$라 하면 $A = a \Leftrightarrow S_1 \in \mathcal{S}_a$이므로
   $$
   p(Y \mid H, a) = \frac{p(Y \mid H)\,\mathbf{1}[S_1 \in \mathcal{S}_a]}{P\{S_1 \in \mathcal{S}_a \mid H\}}
   $$
   가 정확히 성립한다. Autoregressive state model의 첫 시각 분포를 $\mathcal{S}_a$로 truncate해 renormalize하면 rejection 없이 exact conditional 표본을 뽑을 수 있다. 경과 $Y$가 주어지면 결정 $a$는 이미 확정되므로 이론상 true classifier는 indicator function $\mathbf{1}[S_1 \in \mathcal{S}_a]$와 같다. 결국 classifier guidance는 이론적으로 이 방법과 같은 분포를 겨냥하며, 별도로 학습한 classifier는 approximation error만 더하는 셈이 된다.
4. **Classifier-free guidance(CFG; Ho & Salimans, 2022).** 학습 때 확률 0.1로 조건 $c$를 가려 conditional·unconditional 모델을 함께 배운 뒤, 생성 시 두 velocity의 linear combination $v_\varnothing + w\,(v_c - v_\varnothing)$을 적분한다. 이는 대략 다음 분포에서 표본을 뽑는 것에 해당한다.
   $$
   p(Y \mid H, c)^w\, p(Y \mid H)^{1-w} = p(Y \mid H, c)\left[\frac{p(c \mid H, Y)}{p(c \mid H)}\right]^{w-1}.
   $$
   $w = 1$이면 direct conditioning과 같지만, $w > 1$은 조건의 영향을 인위적으로 과장한 분포이므로 g-computation이 요구하는 $p(Y(a) \mid H)$가 아니며, 분포를 좁혀 calibration도 해친다. Wu et al. (2024)의 $(w+1)\epsilon_\theta(\cdot, a) - w\,\epsilon_\theta(\cdot)$ 표기에서는 $w+1$이 이 문서의 $w$에 해당한다.

## 5. VentFlow 결과의 해석

**Extubation 결정.** 보고서 §4.2에서 유지 사례의 72%는 추정 extubation propensity $\hat P\{A = 0 \mid H\}$가 0.05 미만이었다. 이 값은 해당 이력에서 extubation 자료가 드물고 모델 추정이 extrapolation에 의존할 수 있음을 보여준다(§1 가정 2). 0.05는 진단 기준이며 추정치가 그보다 작다는 사실만으로 실제 확률이 0이라고 판정할 수는 없다. 또한 spontaneous breathing trial(SBT) 결과나 의료진의 판단이 기록된 $H$에 충분히 담기지 않고 결정과 이후 경과에 모두 관련된다면 가정 3이 깨진다. 보고서의 rank correlation 0.40–0.45는 생리값 변화에 대한 예측 난이도를 보여주는 지표이며, 이 값만으로 unmeasured confounding의 크기를 판단할 수 없다.

**시간별 treatment.** 실제 구현은 24시간 respiratory support state 경로 $S$를 먼저 생성하고, 그 경로에 따라 treatment $T$를 생성한 뒤, $(S,T)$를 조건으로 연속 생리값 $Y_{\mathrm{cont}}$을 생성한다. 특정 $T$를 지정하면 기존 $S$ 경로 아래에서 생리값 생성기의 입력이 바뀐다. 예를 들어 기록에서 혈압이 안정된 뒤 vasopressor를 중단한 사례가 많다면, 모델은 중단과 안정된 생리값 사이의 관찰 연관성을 배울 수 있다. 보고서 부록 D.3의 ‘중단 − 유지’ 비교는 이 입력 변경에 대한 모델의 반응이다. 시간별 intervention을 평가하려면 §2의 순서, 즉 treatment 직전 생리 상태가 그 시점의 결정에 반영되고 지정한 treatment가 이후 생리 상태와 respiratory support state에 영향을 줄 수 있는 순서가 필요하다. 또한 실제 기록에서 함께만 나타나는 treatment 구성요소 중 하나만 바꾸면 자료에 한 번도 없는 시간을 입력하는 셈이 되어 positivity를 어기므로(Wang et al., 2026), treatment를 지정할 때는 그런 조합을 피해야 한다.

**평가 범위.** 실제로 관찰된 결정을 입력해 계산한 CRPS나 Brier score는 해당 결정 아래의 예측 성능을 평가한다. 상대 결정 아래의 경과는 같은 사례에서 관찰할 수 없으므로, 두 시나리오의 비교는 모델이 생성한 표본끼리의 비교이며 관찰된 미래가 counterfactual의 정답 역할을 하지 않는다(Wang et al., 2026). 두 시나리오 차이를 인과 효과로 해석할 근거는 §1–2의 식별 가정과 자료의 overlap에서 나온다.

## 참고문헌

- Ho, J., & Salimans, T. (2022). Classifier-Free Diffusion Guidance. arXiv:2207.12598.
- Keil, A. P., Edwards, J. K., Richardson, D. B., Naimi, A. I., & Cole, S. R. (2014). The parametric g-formula for time-to-event data: intuition and a worked example. *Epidemiology*, 25(6), 889–897. https://pmc.ncbi.nlm.nih.gov/articles/PMC4310506/
- Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., & Le, M. (2023). Flow Matching for Generative Modeling. *ICLR 2023*. arXiv:2210.02747.
- Robins, J. (1986). A new approach to causal inference in mortality studies with a sustained exposure period—application to control of the healthy worker survivor effect. *Mathematical Modelling*, 7(9–12), 1393–1512. https://doi.org/10.1016/0270-0255(86)90088-6
- Villani, C. (2009). *Optimal Transport*. Springer.
- Wang, F., Yang, Y., Balzarotti, C., & Kamaleswaran, R. (2026). Intervention Granularity Matters: Coherent Treatment Bundles in Counterfactual Simulation with Clinical World Models. arXiv:2609.21906.
- Wu, S., Zhou, W., Chen, M., & Zhu, S. (2024). Counterfactual Generative Models for Time-Varying Treatments. arXiv:2305.15742.
- Yalavarthi, V. K., Scholz, R., Born, S., & Schmidt-Thieme, L. (2025). Probabilistic Forecasting of Irregularly Sampled Time Series with Missing Values via Conditional Normalizing Flows. *AAAI-25*, 21877–21885.
