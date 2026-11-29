# VentFlow 보충 자료: 이론

이 자료는 [보고서](report.md) 2장(이론과 방법)에서 줄여 쓴 내용을 수식과 함께 자세히 풀어 쓰고, 보고서 부록 B.3의 결과를 이론에 비추어 해석한다. 이 자료에서 '1.2절'처럼 문서 이름 없이 쓴 장·절 번호는 이 자료의 것이고, 보고서의 장·부록은 '보고서 부록 B.3'처럼 문서 이름을 붙여 적는다. 이 자료의 각 장과 보고서의 대응은 다음과 같다.

| 이 자료 | 보고서 |
|---|---|
| 1장 ProFITi | 2장 첫 단락 |
| 2–3장 g-computation | 2장 셋째 단락 |
| 4장 결정을 conditioning하는 방법 | 2장 셋째 단락 |
| 5장 Flow Matching | 2장 둘째 단락, 부록 A.4 |
| 6장 결과의 해석 | 3장, 부록 B.4 |

이 자료는 counterfactual에 관한 표기와 가정을 Wu et al. (2024)에서, ProFITi의 표기와 식 번호를 Yalavarthi et al. (2025)에서 가져온다. 다만 ProFITi가 $f$를 flow의 변환을 가리키는 데 쓰므로, 이 자료는 확률밀도를 모두 $p$로 적는다.

## 1. Conditional normalizing flow: ProFITi

### 1.1 문제 설정

ProFITi(Yalavarthi et al., 2025)는 irregularly sampled multivariate time series(IMTS)의 미래 값을 확률분포로 예측하는 모델이다. 이 모델은 ICU 자료처럼 변수마다 측정 시각이 다르고 결측이 많은 시계열을 일정한 간격으로 맞추지 않고 그대로 다룬다.

ProFITi는 과거 관측을 시각, 변수, 값의 세 요소로 이루어진 sequence $x^{\text{OBS}} = ((t_i^{\text{OBS}}, c_i^{\text{OBS}}, o_i^{\text{OBS}}))_{i=1:I}$로 나타낸다. 이 sequence는 측정되지 않은 값을 아예 담지 않으므로, 모델은 결측을 보간할 필요가 없다. 예측할 대상은 시각과 변수만 지정한 query $x^{\text{QRY}} = ((t_k^{\text{QRY}}, c_k^{\text{QRY}}))_{k=1:K}$로 주어진다. 논문은 $k$번째 query에 대한 값 $y_k$를 모은 $y \in \mathbb{R}^K$를 answer라 부른다.

ProFITi의 목표는 query 수로 정규화한 joint negative log-likelihood(njNLL)를 최소화하는 conditional density model $\hat p$를 찾는 것이다.

$$
\ell_{\text{njNLL}}(\hat p; p) := -\mathbb{E}_{(x^{\text{OBS}}, x^{\text{QRY}}, y)\sim p}\ \frac{1}{|y|}\log \hat p(y \mid x^{\text{OBS}}, x^{\text{QRY}}) \qquad (1)
$$

논문은 이 모델이 갖추어야 할 조건으로 세 가지를 든다. 첫째, 모델은 과거 관측과 query에 대한 conditional density를 내야 한다. 둘째, 모델은 query 수 $K$가 사례마다 달라도 다룰 수 있어야 한다. 셋째, query의 순서를 바꾸면 모델의 출력도 같은 순서로 바뀌고 density 값은 변하지 않아야 한다(permutation invariance, 식 2).

VentFlow에서 $x^{\text{OBS}}$는 결정 직전 48시간 이력 $H$이고, 결정 $a$($0$은 extubation, $1$은 유지)와 생성된 state·treatment 경로가 여기에 조건으로 더해진다.

### 1.2 Normalizing flow

Normalizing flow는 간단한 base distribution $p_Z(z) := \mathcal{N}(z; 0_K, I_{K\times K})$를 invertible하고 미분 가능한 변환 $f(z; \theta): \mathbb{R}^K \to \mathbb{R}^K$로 옮겨 복잡한 분포를 만드는 density model이다. 변환이 invertible하므로, 모델은 어떤 $y$의 density든 change-of-variables 공식으로 정확히 계산할 수 있다.

$$
\hat p(y; \theta) := p_Z\big(f^{-1}(y; \theta)\big)\,\left|\det\left(\frac{\partial f^{-1}(y; \theta)}{\partial y}\right)\right| \qquad (3)
$$

이 식은 적분하면 1이 되는 proper density이므로, 모델은 negative log-likelihood를 gradient descent로 직접 최소화해 학습할 수 있다. 조건 $x$를 반영하려면 변환이 $f(z; x, \theta)$처럼 $x$에 의존하면서, 모든 $x$와 $\theta$에서 $z$에 대해 invertible하면 된다. 생성할 때 모델은 $z \sim p_Z$를 뽑아 $f$를 적용한다.

### 1.3 ProFITi의 변환

ProFITi는 먼저 encoder GraFITi로 각 query와 과거 관측을 embedding $x_1, \ldots, x_K$로 바꾼다(식 16). 그리고 이 embedding을 조건으로 하는 다음 세 층을 하나의 block으로 묶고, 이 block을 여러 개 쌓아 $f^{-1}$을 만든다.

**SITA(sorted invertible triangular attention, 식 8–10).** SITA는 query 사이의 상관관계를 표현하는 층이다. 일반적인 attention 행렬은 dense해서 inverse를 구하는 데 $O(K^3)$이 들므로, SITA는 lower-triangular 행렬을 쓴다. 그런데 단순히 위쪽 절반을 가리면 query 순서에 따라 결과가 달라져 permutation invariance가 깨진다. 그래서 SITA는 query를 시각, 그다음 변수 순으로 정렬한 뒤 적용하고, 결과를 원래 순서로 되돌린다.

$$
\pi := \operatorname{argsort}(x_1 S, \ldots, x_K S), \qquad
A^{\text{tri}}(X) := \text{softplus-diag}\big(\text{lower-triang}(A(X, X))\big) + \epsilon I, \qquad
\text{SITA}(Z, X) := \big(A^{\text{tri}}(X^{\pi}) \cdot Z^{\pi}\big)^{\pi^{-1}}
$$

Triangular 행렬의 determinant는 대각 원소의 곱이므로 $O(K)$에, inverse는 전진 대입으로 $O(K^2)$에 계산된다. Triangular 구조로 제한해도 표현력은 줄지 않는다. Knothe–Rosenblatt rearrangement(Villani, 2009)에 따르면 triangular Jacobian을 갖는 변환만으로도 임의의 두 분포를 서로 옮길 수 있기 때문이다.

보고서 부록 A.3의 ProFITi 수정 중 하나는 이 행렬에 $\sum_{j<k} |A^{\text{tri}}_{kj}| < 0.9\,A^{\text{tri}}_{kk}$라는 row diagonal dominance 제약을 더한 것이다. 이 제약이 없을 때, 학습 때보다 긴 query 목록(1시간 grid의 $K = 336$)으로 생성하면 inverse가 수치적으로 발산했다.

**Shiesh(식 12).** Shiesh는 분포를 비선형으로 휘게 하는 activation이다. Normalizing flow에 쓰는 activation은 invertible하고, 실수 전체를 덮으며, gradient가 0이 되는 곳이 없어야 한다. Shiesh는 이 조건을 모두 만족하며, inverse와 미분도 닫힌 형태로 주어진다. 이 연구는 논문 실험과 같이 $b = 1$로 고정했다.

$$
\text{Shiesh}(u; b) := \frac{1}{b}\sinh^{-1}\big(e^{b}\sinh(b\,u)\big)
$$

**EL(elementwise linear transformation, 식 14).** EL은 조건에 따라 각 값을 늘이고 옮기는 층이다. 앞의 두 층은 분포의 중심을 옮기지 못하므로 ProFITi는 이 층을 더한다. Scale을 내는 $\text{NN}^{\text{sca}}$는 $\exp(\tanh(\cdot))$ 형태의 출력을 가져 항상 양수이고 유계이므로, 이 층의 inverse는 항상 존재한다.

$$
\text{EL}(y_k; x_k) := y_k \cdot \text{NN}^{\text{sca}}(x_k) + \text{NN}^{\text{trs}}(x_k)
$$

세 층을 합친 block은 $\text{profiti-block}(y; x) := \text{Shiesh}(\text{EL}(\text{SITA}(y; x); x))$이다(식 15). ProFITi는 식 3을 식 1에 대입한 njNLL(식 17)을 최소화해 학습한다.

## 2. 한 시점의 결정에 대한 g-computation

### 2.1 질문과 표기

VentFlow가 답하려는 질문은 두 가지다. 첫째, 같은 이력을 가진 환자에게 지금 extubation을 할 때와 invasive ventilation을 유지할 때 이후 24시간의 경과는 어떻게 다른가? 둘째, 이후 24시간 동안 sedative나 vasopressor를 다르게 투여하면 경과는 어떻게 달라지는가? 첫째 질문은 한 시점에 한 번 내리는 결정에 관한 것이고, 둘째 질문은 시간마다 반복되는 treatment에 관한 것이다. 이 장은 첫째 질문을, 3장은 둘째 질문을 다룬다.

두 질문에 답하는 방식은 같다. VentFlow는 환자의 이력을 그대로 두고 결정이나 treatment만 바꾼 뒤, 모델이 생성한 경과를 비교한다. Wang et al. (2026)도 clinical world model을 이용한 counterfactual simulation을 이렇게 정의한다.

결정 직전 48시간의 이력을 $H$, 실제로 내려진 결정을 $A \in \{0, 1\}$($0$은 extubation, $1$은 유지), 이후 24시간의 경과를 $Y$라 하자. 그리고 결정을 $A = a$로 정했다면 관찰되었을 경과를 $Y(a)$라 하자. 환자마다 $Y(0)$과 $Y(1)$이 모두 정의되지만, 실제로 관찰되는 경과는 내려진 결정의 경과 하나뿐이다. 이 연구는 내려지지 않은 결정의 경과를 counterfactual이라 부른다.

여기서 $A = 1$은 결정 시점에 invasive ventilation을 유지한다는 뜻일 뿐, 이후 24시간 내내 유지한다는 뜻은 아니다. 24시간 동안 계속 유지하도록 정하는 것은 별개의 intervention이다.

### 2.2 식별 가정

우리가 알고 싶은 것은 $Y(a)$의 분포다. 그러나 이 분포는 실제로 $A = a$였던 환자들의 경과 분포 $p(y \mid h, a)$와 일반적으로 같지 않다. 의료진은 환자의 상태를 보고 결정을 내리므로, extubation을 받은 환자는 애초에 유지된 환자보다 상태가 좋았을 가능성이 크기 때문이다. 관찰 자료만으로 $Y(a)$의 분포를 구하려면 다음 세 가정이 필요하다.

1. **Consistency.** 어떤 환자에게 실제로 $A = a$였다면 $Y(a) = Y$이다.
2. **Positivity.** $P\{H = h\} \neq 0$인 모든 $h$와 모든 $a$에 대해 $P\{A = a \mid H = h\} > 0$이다.
3. **Conditional exchangeability(strong ignorability).** 모든 $a$에 대해 $Y(a) \perp A \mid H = h$이다.

Consistency는 실제로 내려진 결정의 경과가 곧 관찰된 경과라는 뜻이다. 이 가정은 당연해 보이지만, 비교하는 intervention이 명확히 정의되어 있을 때만 성립한다. 같은 "extubation"이라도 임상적으로 중요한 시행 방식이 여럿이라면, 연구자는 그중 어느 것을 비교하는지 밝혀야 한다.

Positivity는 어떤 이력을 가진 환자에게든 두 결정이 모두 실제로 내려질 수 있어야 한다는 뜻이다. 특정 이력에서 extubation이 한 번도 일어나지 않는다면, 모델은 그 이력에서 extubation 뒤의 경과를 자료로부터 배울 수 없다.

Conditional exchangeability는 결정과 경과에 함께 영향을 주는 요인이 모두 $H$에 들어 있다는 뜻, 즉 unmeasured confounder가 없다는 뜻이다. 이 가정이 성립하면, 같은 이력을 가진 환자들 사이에서 결정은 경과와 무관하게 내려진 것으로 볼 수 있다. 다만 이 가정은 자료만으로 검증되지 않는다.

### 2.3 g-formula

세 가정이 성립하면 $Y(a)$의 분포는 관찰 자료의 조건부 분포와 같아진다. 경과에 관한 임의의 사건 $B$에 대해 다음이 성립한다.

$$
P\{Y(a)\in B\mid H=h\}
= P\{Y(a)\in B\mid H=h,A=a\}
= P\{Y\in B\mid H=h,A=a\}.
$$

첫째 등호는 conditional exchangeability에서 나온다. 이 가정에 따르면, 이력이 같을 때 실제로 $A = a$였던 환자들의 $Y(a)$ 분포는 전체 환자의 $Y(a)$ 분포와 같다. 둘째 등호는 consistency에서 나온다. 실제로 $A = a$였던 환자에게는 $Y(a)$가 관찰된 $Y$와 같다. Positivity는 마지막 조건부 분포가 자료에서 정의되도록 보장한다. 이 관계가 g-formula다(Robins, 1986). 따라서 conditional generative model이 $p(Y \mid H, a)$를 학습하면, 학습된 분포가 곧 $p(Y(a) \mid H)$의 추정이 된다.

### 2.4 VentFlow에서의 계산

이 연구는 비교할 사건 $B$로 두 결정 모두에서 정의되는 사건을 고른다. 예를 들어 "24시간 시점에 생존해 있고 invasive ventilation을 받지 않는다"는 사건은 어느 결정 뒤에도 판정할 수 있다.

환자 집단 전체의 사건 확률을 비교할 때, VentFlow는 같은 이력 $h_1, \ldots, h_n$에 두 결정을 각각 대입하고 결정마다 $\frac{1}{n}\sum_i \widehat P\{Y\in B\mid H=h_i,A=a\}$를 계산한다. 두 시나리오가 같은 이력 분포를 공유하므로, 두 값의 차이는 이력의 차이가 아니라 결정의 차이에서 나온다. 이 방법을 standardization이라 한다.

VentFlow는 각 $(h_i, a)$마다 24시간 경과를 여러 번 생성한다. 생성된 표본 중 $B$를 만족한 표본의 비율이 사건 확률의 추정치가 되고, 같은 표본들은 연속 임상 변수의 분포도 요약해 준다.

한 가지 주의할 점이 있다. 위의 가정은 $Y(0)$과 $Y(1)$ 각각의 분포를 식별해 줄 뿐, 한 환자 안에서 두 경과가 어떻게 짝지어지는지는 알려 주지 않는다. VentFlow는 두 시나리오에 같은 난수를 써서 모델 안에서 짝을 지을 수 있지만, 그 짝이 실제 환자 개인의 효과를 뜻하지는 않는다.

## 3. 시간별 treatment에 대한 g-computation

### 3.1 표기와 생성 순서

시간 $h$에 treatment를 정하기 직전까지 알려진 임상 변수와 respiratory support state를 묶어 상태 $L_h$라 하고, 그 직후 정해지는 treatment를 $T_h$라 하자. 이 장에서 '상태'는 이 $L_h$를 가리킨다. 이 자료는 이력을 $\bar L_h = (L_1, \ldots, L_h)$, $\bar T_h = (T_1, \ldots, T_h)$로 적는다.

시간별 treatment에서는 상태와 treatment가 서로 영향을 주고받는다. 예를 들어 앞선 vasopressor 투여는 현재 MAP를 바꾸고, 현재 MAP는 다음 투여 여부와 이후 경과에 모두 영향을 준다. 따라서 treatment를 바꾼 시나리오를 만들려면 모델은 상태와 treatment를 시간마다 번갈아 생성해야 한다. 모델은 초기 이력 $H$와 결정 $A = a$에서 출발한다. 매 시간 $h$마다 모델은 먼저 지금까지 생성한 상태와 treatment를 바탕으로 $L_h$를 생성한다. 다음으로 모델은 의료진이 실제로 treatment를 고른 분포 대신, 비교하려는 규칙 $g_h(H, a, \bar L_h, \bar T_{h-1})$에 따라 $T_h$를 정한다. 마지막으로 모델은 $L_h$와 $T_h$를 이력에 더하고 다음 시간으로 넘어간다.

### 3.2 식별 가정

Treatment 경로 $\bar t = (t_1, \ldots, t_K)$를 지정했을 때의 경과를 $Y(a, \bar t)$라 하자. 여기서 $t_h$는 시각이 아니라 시간 $h$의 treatment 값이다. 2.2절의 식별 가정을 매 treatment 시점으로 넓힌 형태는 다음과 같다(Wu et al., 2024).

1. **Consistency.** 실제로 $A = a$이고 $\bar T = \bar t$였다면 $Y(a, \bar t) = Y$이다.
2. **Positivity.** $P\{H=h, A=a, \bar L_h = \bar l_h, \bar T_{h-1} = \bar t_{h-1}\} \neq 0$이면, 모든 $t_h$에 대해 $P\{T_h = t_h \mid H=h, A=a, \bar L_h = \bar l_h, \bar T_{h-1} = \bar t_{h-1}\} > 0$이다.
3. **Sequential exchangeability.** 모든 $h$에 대해 $Y(a, \bar t) \perp T_h \mid H, A = a, \bar L_h, \bar T_{h-1} = \bar t_{h-1}$이다.

Positivity는 비교하려는 규칙이 만들어 내는 이력에서, 그 규칙이 지정한 treatment가 실제로도 관찰될 수 있어야 한다는 뜻이다. Sequential exchangeability는 매 시점 treatment 직전의 이력이 그 treatment와 이후 경과의 공통 원인을 모두 담고 있어야 한다는 뜻이다.

### 3.3 g-formula

세 가정이 성립하면, treatment 경로 $\bar t$를 지정했을 때의 상태 $\bar L$의 분포는 시간마다의 상태 분포를 차례로 곱한 것과 같다. 마지막 투여의 효과까지 보려면 모델은 마지막 투여 뒤의 상태 $L_{K+1}$까지 생성해야 한다.

$$
p\big(\bar l_{K+1}(a,\bar t)\mid H\big)
=\prod_{h=1}^{K+1}
p(l_h\mid H,A=a,\bar L_{h-1}=\bar l_{h-1},\bar T_{h-1}=\bar t_{h-1}).
$$

각 인자는 그 시점까지의 상태와 treatment만으로 다음 상태를 생성하는 모델이다. 그러므로 3.1절의 생성 순서는 단지 구현상의 선택이 아니라, 이 가정들을 모델에 적용하기 위한 조건이다(Keil et al., 2014).

각 시점 propensity $p(t_h \mid \cdot)$의 역수로 관찰 자료를 가중하는 방식(IPTW)도 같은 분포를 나타낸다. Wu et al. (2024, Lemma 1)은 이 가중치로 conditional generative model을 학습한다. 반면 VentFlow는 가중치를 쓰지 않고 위의 곱 형태, 즉 g-computation을 따른다.

## 4. 결정을 conditioning하는 네 가지 방법

결정 $a$에 맞는 시나리오를 생성하려면 모델이 $p(Y \mid H, a)$에서 표본을 뽑아야 한다. 이 연구는 이를 위한 방법 네 가지를 비교했다.

**Direct conditioning.** Direct conditioning은 학습 단계부터 결정 $a$를 모델의 입력에 넣어 $p(Y \mid H, a)$를 직접 학습한다. 2.2절의 식별 가정이 성립하면 이 분포가 곧 $p(Y(a) \mid H)$이다.

**Classifier guidance.** Classifier guidance는 결정 없이 학습한 모델 $p(Y \mid H)$에서 표본을 뽑은 뒤, 별도로 학습한 classifier $p_\phi(a \mid H, Y)$의 확률을 가중치로 importance resampling을 한다. 이 방법은 다음 관계에 따라 $p(Y \mid H, a)$를 근사한다.

$$
p(Y \mid H, a) \propto p(Y \mid H)\,p_\phi(a \mid H, Y)
$$

이 방법의 목표 분포는 direct conditioning과 같다. 다만 이 방법은 출발점인 $p(Y \mid H)$가 결정 $a$ 뒤의 경과를 충분히 덮고 있어야 제대로 작동한다. 그렇지 않으면 뽑은 표본 대부분이 버려져 effective sample size(ESS)가 작아진다.

**State-constrained conditioning.** 이 문제에서 결정 $a$는 결정 시점 직후 첫 시각의 respiratory support state로 정의된다. 결정 $a$와 양립하는 state의 집합을 $\mathcal{S}_a$라 하면 $A = a \Leftrightarrow S_1 \in \mathcal{S}_a$이고, 따라서 다음 식이 정확히 성립한다.

$$
p(Y \mid H, a) = \frac{p(Y \mid H)\,\mathbf{1}[S_1 \in \mathcal{S}_a]}{P\{S_1 \in \mathcal{S}_a \mid H\}}
$$

즉 state-constrained conditioning은 autoregressive state model의 첫 시각 분포를 $\mathcal{S}_a$ 안으로 잘라 내고 다시 정규화해, 버리는 표본 없이 정확한 conditional 표본을 얻는다.

이 관계는 classifier guidance의 성격도 드러낸다. 경과 $Y$가 주어지면 첫 시각 state가 정해지므로 결정 $a$도 이미 확정된다. 따라서 이론적으로 올바른 classifier는 indicator function $\mathbf{1}[S_1 \in \mathcal{S}_a]$ 그 자체다. 결국 classifier guidance는 state-constrained conditioning과 같은 분포를 겨냥하며, 별도로 학습한 classifier는 근사 오차만 더할 뿐이다.

**Classifier-free guidance(CFG; Ho & Salimans, 2022).** CFG는 학습할 때 확률 0.1로 조건 $c$(결정 $a$와, 생성된 state·treatment 경로)를 가려, 조건이 있는 모델과 없는 모델을 하나의 신경망으로 함께 학습한다. 생성할 때 CFG는 5장의 FM이 학습하는 velocity field에서 조건부 velocity $v_c$와 조건 없는 velocity $v_\varnothing$를 $v_\varnothing + w\,(v_c - v_\varnothing)$으로 섞어 적분한다. 이 결합은 대략 다음 분포에서 표본을 뽑는 것에 해당한다.

$$
p(Y \mid H, c)^w\, p(Y \mid H)^{1-w} = p(Y \mid H, c)\left[\frac{p(c \mid H, Y)}{p(c \mid H)}\right]^{w-1}
$$

$w = 1$인 CFG는 direct conditioning과 같다. 그러나 $w > 1$이면 CFG의 표본 분포는 조건의 영향을 인위적으로 키운 분포가 되므로, g-computation이 요구하는 $p(Y(a) \mid H)$가 아니다. 이 분포는 폭도 좁아져 calibration을 해친다. 참고로 Wu et al. (2024)은 같은 결합을 $(w+1)\,\epsilon_\theta(\cdot, a) - w\,\epsilon_\theta(\cdot)$로 적으므로, 그 표기의 $w+1$이 이 자료의 $w$에 해당한다.

## 5. Flow Matching

Flow Matching(FM; Lipman et al., 2023)도 noise를 데이터로 옮기는 생성 모델이지만, 변환 $f$를 직접 정의하지 않는다. 대신 FM은 noise에서 데이터로 흘러가는 velocity field를 학습하고, 생성할 때 그 흐름을 따라간다.

FM의 학습 방식은 다음과 같다. FM은 noise $z \sim p_Z$와 answer $y$를 직선 $y_\tau = (1-\tau)z + \tau y$로 잇고, 이 직선 위의 한 점 $y_\tau$에서 신경망 $v_\theta$가 직선의 속도 $u = y - z$를 맞히게 한다. $v_\theta$는 ProFITi와 같은 조건 embedding $x$를 입력으로 받는다. 손실 함수는 다음의 regression loss(conditional flow matching, CFM loss)이다.

$$
\ell_{\text{CFM}}(\theta) := \mathbb{E}_{\tau\sim U[0,1],\ z\sim p_Z,\ (x, y)\sim p}\ \sum_{k=1}^{K}\big(v_\theta(y_\tau, \tau; x)_k - u_k\big)^2 .
$$

생성할 때 모델은 $z$에서 출발해 미분방정식 $dy/d\tau = v_\theta(y, \tau; x)$를 $\tau = 0$부터 1까지 midpoint method로 numerical integration한다.

FM은 신경망이 invertible할 필요가 없어 구조를 자유롭게 고를 수 있다. 그 대신 FM은 식 3과 같은 exact likelihood를 계산해 최적화하지 않는다. 같은 $(x, y_\tau, \tau)$에서도 데이터마다 정답 속도가 다르므로, CFM loss는 아무리 학습해도 0이 되지 않고 데이터에 내재된 noise의 분산만큼 남는다. 그래서 생성 분포의 중심이 조금 어긋나는 systematic bias는 loss 전체에서 차지하는 비중이 작고, velocity field의 구조가 중심을 옮기는 정보(예: 측정 패턴)를 쓸 수 있으면 그 치우침이 잘 바로잡히지 않는다. 아래는 VentFlow FM 생성기의 세 구성 요소(보고서 부록 A.4)의 이론적 근거다.

### 5.1 Query별 중심과 잔차 mixing

Query끼리 attention하는 velocity field에서는 query $k$의 속도가 다른 query의 존재, 곧 "무엇이 언제 측정되었는가"에 의존한다. 학습은 실제 측정 시각의 query로, 생성은 모든 변수를 매시간 묻는 grid로 하므로, 학습 자료의 "잦은 측정 = 중증" 패턴이 grid 생성에서 분포의 중심을 중증 쪽으로 옮긴다(1.3절에서 NF의 query 간 self-attention을 뺀 이유와 같다).

수정한 velocity field는 다음과 같다.

$$
v_\theta(y_\tau, \tau; x)_k = g_\theta(y_{\tau,k}, \tau, x_k) + c_\theta(x_k, \tau)\sum_{j \ne k} \alpha_{kj}(x, \tau)\,\big(y_{\tau,j} - \tau\, m_\theta(x_j)\big).
$$

$g_\theta$는 query $k$ 자신의 값과 조건만 보는 pointwise 네트워크이고, $m_\theta(x_j)$는 $x_j$만 보고 $y_j$의 조건부 평균을 regression으로 배우는 평균 head다. 직선 경로에서 $\mathbb{E}[y_{\tau,j} \mid x] = \tau\,\mathbb{E}[y_j \mid x_j]$이므로(base noise의 평균이 0일 때), $m_\theta$가 조건부 평균을 맞히면 mixing 항이 곱해지는 잔차의 평균은 0이다. 측정 패턴은 mixing 계수 $\alpha_{kj}$에만 들어가므로 상관의 세기는 바꿀 수 있어도 분포의 중심은 옮기지 못한다. Mixing은 SITA처럼 $\sum_j \lvert\alpha_{kj}\rvert < 1$로 묶은 선형 결합이다. 목표 분포가 Gaussian이면 최적 velocity는 $y_\tau$에 대해 선형이므로, 선형 mixing으로도 원리상 상관을 표현할 수 있다.

### 5.2 마지막 관측값을 중심으로 한 base noise

Base noise를 $z \sim \mathcal{N}(\mu(x), \Sigma)$로 두고 $\mu$를 각 query 변수의 마지막 관측값으로 정하면, FM은 $y - \mu$를 학습하고 생성 뒤 $\mu$를 더하는 것과 같다. $\mu$는 이력에서만 정해지므로 조건의 일부로 볼 수 있고, 운반 거리가 짧아져 가까운 시점의 오차가 준다. Classifier-free guidance의 무조건 쪽에도 같은 $\mu$를 쓴다.

### 5.3 Gaussian process base noise

CFM의 학습 목적은 base 분포 $p_Z$가 표준 Gaussian이 아니어도 성립한다. 필요한 조건은 학습과 생성에서 같은 $p_Z$를 쓰고, $z$가 조건 $x$가 주어졌을 때 $y$와 독립이라는 것뿐이다. 그러면 $v_\theta$가 CFM loss를 최소화할 때 $z \sim p_Z(\cdot \mid x)$에서 출발한 흐름의 끝은 $p(y \mid x)$를 따른다. 이 연구는 같은 변수 $v$의 query끼리 공분산이

$$
\mathrm{Cov}(z_k, z_j) = \rho_v + (1 - \rho_v)\exp\!\big(-\lvert t_k - t_j\rvert/\ell_v\big)
$$

인 Gaussian process를 쓰고, 다른 변수끼리는 0, 대각은 1로 두었다. 상수 kernel과 지수 kernel의 합이라 양의 준정부호이고, 대각이 1이라 query 하나만 보면 표준 Gaussian과 같다. 이 공분산은 query의 시각과 변수로만 정해지고 $y$를 보지 않으므로 위의 독립 조건을 지킨다. 이 점이 batch 안에서 $y$를 보고 noise를 다시 짝짓는 minibatch optimal transport coupling과 다르다. 조건이 사례마다 다른 이 문제에서 그런 coupling은 조건부 noise 분포를 $\mathcal{N}(0, I)$에서 벗어나게 해 학습과 생성이 어긋난다.

Gaussian process는 marginalization에 대해 일관된다. Query 집합에 query를 더해도 기존 query들의 결합 분포는 그대로다. 따라서 질의가 수십 개인 실제 측정 시각에서 학습하고 수백 개인 grid에서 생성해도, 같은 두 query의 noise 상관은 같다. 반면 query 사이 상관을 velocity의 mixing만으로 만들면, 정규화된 mixing 계수가 query 수에 따라 달라져 이런 일관성이 보장되지 않는다.

Noise에 상관이 있으면 pointwise 네트워크 $g_\theta$만으로도 그 상관이 출력으로 대부분 전달된다. 그래서 상관을 mixing이 처음부터 만들 필요가 없고, mixing은 나머지만 보정한다. 보고서 부록 B.1.2에서 같은 변수의 1시간 lag 상관이 실제와 맞은 것은 이 때문이다. $\rho_v$와 $\ell_v$는 CFM loss가 정해 주지 못하므로(loss는 base 분포의 모수를 식별하지 않는다), 학습 전에 조건부 잔차의 상관에서 추정해 고정했다. 다만 생성 경로의 상관은 noise의 상관보다 작게 나오는 경향이 있어, 잔차 상관에 정확히 맞춘 모수가 생성 결과의 상관을 맞춰 주지는 않는다.

변수 사이의 상관은 linear model of coregionalization으로 넣는다. 변수 $w$마다 시간 커널 $K_w$를 갖는 서로 독립인 GP $\varepsilon_w$를 두고, 같은 시각의 변수 간 상관 행렬 $R$(대각 1, 양의 준정부호)의 대칭 제곱근 $M = R^{1/2}$로 섞어 $z_k = \sum_w M_{v_k w}\,\varepsilon_w(t_k)$로 둔다. 그러면

$$
\mathrm{Cov}(z_k, z_j) = \sum_w M_{v_k w} M_{v_j w}\, K_w(t_k - t_j)
$$

이다. $MM^\top = R$이므로 같은 시각의 변수 간 상관은 정확히 $R$이고, $M$의 행 노름이 1이라 대각은 1이다. 양의 준정부호 행렬 $m_w m_w^\top$과 $K_w$의 Schur 곱을 더한 것이라 공분산으로 유효하며, 각 $\varepsilon_w$가 GP이므로 주변화 일관성도 그대로다. $M$이 단위 행렬에 가까우면 같은 변수 안의 상관은 대체로 자기 커널 $K_v$를 따르고, 변수 간 상관은 시간이 지나면 섞인 커널들을 따라 줄어든다. $R = I$이면 변수 간 상관이 없는 위의 GP와 같다.

## 6. VentFlow 결과의 해석

**Extubation 결정.** 보고서 부록 B.4에서 보고한 대로, 유지 사례의 72%는 추정 extubation propensity $\hat P\{A = 0 \mid H\}$가 0.05 미만이었다. 이런 이력에서는 extubation 사례가 드물어, 모델이 extubation 뒤의 경과를 자료에서 배우기보다 extrapolation에 의존하게 된다(2.2절의 positivity). 다만 0.05는 진단을 위한 기준일 뿐이며, 추정치가 이보다 작다는 사실만으로 실제 확률이 0이라는 근거가 되지는 않는다.

Conditional exchangeability도 의심스럽다. Spontaneous breathing trial(SBT) 결과나 의료진의 임상 판단은 extubation 결정과 이후 경과에 모두 영향을 주지만, 기록된 이력 $H$에 충분히 담기지 않는다. 보고서 부록 B.3의 rank correlation 0.40–0.45(과거 이력으로 예측한 향후 24시간 임상 변수 변화의 크기와 실제 변화 크기 사이의 값)는 이력만으로 임상 변수 변화를 예측하기가 얼마나 어려운지를 보여 주는 지표다. 이 값만으로는 unmeasured confounding의 크기를 알 수 없다.

**시간별 treatment.** VentFlow의 구현은 24시간 respiratory support state 경로 $S$를 먼저 생성하고, 그 경로에 따라 treatment $T$를 생성한 뒤, $(S, T)$를 조건으로 연속 임상 변수 $Y_{\mathrm{cont}}$를 생성한다. 이 구조에서 특정 $T$를 지정하는 일은, 이미 정해진 $S$ 경로 아래에서 임상 변수 생성기의 입력만 바꾼다.

Vasopressor를 예로 들면 이 구조의 문제가 드러난다. 실제 기록에서 의료진은 혈압이 안정된 뒤에 vasopressor를 끊는 경우가 많다. 그러면 모델은 "vasopressor 중단"과 "안정된 생리값" 사이의 관찰상 연관성을 배운다. 보고서 부록 B.3.1의 "중단 − 유지" 비교는 이렇게 입력을 바꾼 데 대한 모델의 반응이며, 약을 끊었을 때의 효과가 아니다. 시간별 intervention을 평가하려면 모델이 3.1절의 순서를 따라야 한다. 즉 treatment 직전의 생리 상태가 그 시점의 treatment 결정에 반영되고, 지정한 treatment가 이후의 생리 상태와 respiratory support state에 영향을 주어야 한다.

Treatment를 지정할 때 주의할 점이 하나 더 있다. 실제 기록에서 늘 함께 나타나는 treatment 구성요소 중 하나만 바꾼 입력은 자료에 한 번도 없었던 조합이다. 이런 입력은 positivity를 위반하며, 모델은 이런 입력에 의미 있게 반응하지 못할 수 있다(Wang et al., 2026).

**평가 범위.** 실제로 관찰된 결정을 넣어 계산한 CRPS나 Brier score는 그 결정 아래에서의 예측 성능을 평가한다. 반대 결정 아래의 경과는 같은 환자에게서 관찰할 수 없으므로, 두 시나리오의 비교는 모델이 생성한 표본끼리의 비교일 뿐이다. 관찰된 미래는 counterfactual의 정답 역할을 하지 못한다(Wang et al., 2026). 두 시나리오의 차이를 인과 효과로 해석할 근거는 2–3장의 식별 가정과, 두 결정이 모두 관찰되는 이력의 범위(overlap)에서만 나온다.

## 참고문헌

- Ho, J., & Salimans, T. (2022). Classifier-Free Diffusion Guidance. arXiv:2207.12598.
- Keil, A. P., Edwards, J. K., Richardson, D. B., Naimi, A. I., & Cole, S. R. (2014). The parametric g-formula for time-to-event data: intuition and a worked example. *Epidemiology*, 25(6), 889–897. https://pmc.ncbi.nlm.nih.gov/articles/PMC4310506/
- Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., & Le, M. (2023). Flow Matching for Generative Modeling. *ICLR 2023*. arXiv:2210.02747.
- Robins, J. (1986). A new approach to causal inference in mortality studies with a sustained exposure period—application to control of the healthy worker survivor effect. *Mathematical Modelling*, 7(9–12), 1393–1512. https://doi.org/10.1016/0270-0255(86)90088-6
- Villani, C. (2009). *Optimal Transport*. Springer.
- Wang, F., Yang, Y., Balzarotti, C., & Kamaleswaran, R. (2026). Intervention Granularity Matters: Coherent Treatment Bundles in Counterfactual Simulation with Clinical World Models. arXiv:2609.21906.
- Wu, S., Zhou, W., Chen, M., & Zhu, S. (2024). Counterfactual Generative Models for Time-Varying Treatments. arXiv:2305.15742.
- Yalavarthi, V. K., Scholz, R., Born, S., & Schmidt-Thieme, L. (2025). Probabilistic Forecasting of Irregularly Sampled Time Series with Missing Values via Conditional Normalizing Flows. *AAAI-25*, 21877–21885.
