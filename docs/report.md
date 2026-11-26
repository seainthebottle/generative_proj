# VentFlow: 기계환기 환자의 발관·유지 전략별 24시간 경과 생성

> 기말 프로젝트 보고서 초안(2026-11-26). 본문은 A4 3장 이내를 목표로 하고, 부록에 핵심 코드·참고문헌·AI 활용 기록을 둔다.
> `【결과 대기】` 표시는 실험이 끝나면 채운다.

## 핵심 문장 (5줄)

1. **발관할지 유지할지 정해야 하는 시점에서, 두 전략 각각의 24시간 생리 경과·호흡 지원 상태·처치를 하나의 조건부 생성 모델에서 표본으로 생성했다.**
2. **불규칙하게 측정된 연속 생리값은 조건부 정규화 흐름(ProFITi)으로, 시간별 호흡 지원 상태는 자기회귀 범주 사슬로 나누어 정확한 로그우도로 학습했다.**
3. **전략은 첫 1시간 호흡 지원 상태로 정해지므로, 전략 조건 없는 모델에서 첫 상태를 제한해 뽑는 것이 정확한 Bayes 조건화이며 분류기 guidance의 표본 낭비를 없앴다.** 【결과 대기: 수치】
4. **6시간 격자에서 판정한 호흡부전 과대 예측(발관 고탄산성 0.091 대 관측 0.043)은 대부분 판정 기회 차이였고, 실제 ABG 시각에서 판정하면 사라졌다(0.027).**
5. 【결과 대기: NF 대 FM, 처치 생성 효과】

---

## 1. 문제

- **임상 질문.** 침습 기계환기 중인 환자의 판단 시점 t₀에서 "지금 발관"(a = 0)과 "유지"(a = 1) 각각의 24시간 경과 분포 p(Y | H, a)를 추정한다. H는 t₀ 이전 48시간 이력이다.
- **자료.** MIMIC-IV v3.1, 환자 7,366명(학습 5,156·검증 1,105·시험 1,105), 판단 사례 777,145개 중 발관 1,846개.
- **생성 대상 Y.** (i) 연속 생리값 12종(HR, MAP, RR, SpO₂, FiO₂, pH, PaCO₂, PaO₂, lactate, 체온, RASS, GCS 운동)의 불규칙 측정, (ii) 시간별 호흡 지원 상태 S_h ∈ {실내 공기, 저유량 산소, HFNC, NIV, 침습 환기, 사망}, (iii) 시간별 처치 T_h(진정제·승압제 on/off). 【결과 대기: 처치】
- **결과 판정.** 생성된 경과에서 재삽관·구조 환기·호흡부전·사망 event를 판정한다.

## 2. 이론적 배경

### 2.1 불규칙 시계열 확률 예측 (Yalavarthi et al., 2025, §3)

관측을 집합 표기로 쓴다. 이력은 삼중항의 수열 $x^{OBS} = ((t_i^{OBS}, c_i^{OBS}, o_i^{OBS}))_{i=1:I}$(시각, 채널, 값)이고, 질의는 $x^{QRY} = ((t_k^{QRY}, c_k^{QRY}))_{k=1:K}$, 답은 $y \in \mathbb{R}^K$이다. 목표는 결합 조건부 밀도 $\hat p(y_1, \dots, y_K \mid x^{OBS}, x^{QRY})$를 찾는 것이며, 질의 수 K가 사례마다 다르므로 정규화 결합 음의 로그우도(njNLL)를 최소화한다.

$$\ell_{njNLL}(\hat p; p) := -\mathbb{E}_{(x^{OBS}, x^{QRY}, y) \sim p} \frac{1}{|y|} \log \hat p(y \mid x^{OBS}, x^{QRY}) \qquad \text{(논문 식 1)}$$

모델은 (요구 1) 조건부 밀도, (요구 2) 가변 길이 출력, (요구 3) 질의 순서에 대한 불변성(논문 식 2)을 만족해야 한다.

### 2.2 조건부 정규화 흐름 (논문 §4)

기저 분포 $p_Z(z) = \mathcal{N}(z; 0_K, I_{K \times K})$와 조건 x에 대해 가역인 사상 f로

$$\hat p(y; \theta) := p_Z\big(f^{-1}(y; \theta)\big)\,\Big|\det \frac{\partial f^{-1}(y; \theta)}{\partial y}\Big| \qquad \text{(논문 식 3)}$$

은 적분이 1인 밀도이고 경사 하강으로 음의 로그우도를 최소화할 수 있다. f를 조건 x에도 의존하게 하면 조건부 흐름이 된다. 질의 순서 불변성은 f가 질의 임베딩과 z에 대해 동변(equivariant)이면 성립한다(논문 식 4).

**SITA(정렬 가역 삼각 어텐션).** 질의 사이 의존을 표현하려고 조건 X로 만든 어텐션 행렬을 z에 곱한다. 일반 어텐션 행렬은 역행렬에 O(K³)이 들므로, 하삼각으로 제한하고 대각을 softplus로 양수로 만든다.

$$A_{tri}(X) := \text{softplus-diag}\big(\text{lower-triang}(A(X, X))\big) + \epsilon I, \qquad \text{SITA}(Z, X) := \big(A_{tri}(X^\pi) \cdot Z^\pi\big)^{\pi^{-1}} \qquad \text{(논문 식 9, 10)}$$

삼각 구조는 행렬식 O(K), 역변환 O(K²)이며, Knothe–Rosenblatt 재배열에 따라 표현력을 잃지 않는다(논문 §4, Villani 2009). 삼각 마스크가 동변성을 깨므로 질의를 (시각, 채널) 순으로 정렬한 뒤 적용하고 되돌린다(논문 식 8).

**Shiesh 활성화.** 흐름의 활성화는 가역(E1), 실수 전체 위로(E2), 기울기 0 없음(E3)을 만족해야 한다. ODE $\partial v / \partial \tau = \tanh(b \cdot v(\tau))$, $v(0) = u$의 해로 만든 함수

$$\text{Shiesh}(u; b) := \frac{1}{b}\sinh^{-1}\big(e^{b} \sinh(b \cdot u)\big) \qquad \text{(논문 식 12)}$$

는 명시적 역함수·미분(논문 식 13)과 (1, e^b] 범위의 유계 기울기를 갖는다.

**ProFITi 블록과 학습.** 원소별 선형 변환 $\text{EL}(y_k; x_k) := y_k \cdot NN_{sca}(x_k) + NN_{trs}(x_k)$(논문 식 14)과 합쳐 $\text{profiti-block}(y; x) := \text{Shiesh}(\text{EL}(\text{SITA}(y; x); x))$(논문 식 15)를 L개 쌓아 $f^{-1}$을 만들고, 식 1을 흐름으로 쓴 njNLL(논문 식 17)로 학습한다.

### 2.3 이 연구에서 바꾼 점

| 항목 | 논문 | 이 연구 | 이유 |
|---|---|---|---|
| 조건 인코더 | GraFITi(논문 식 16) | 이력 토큰 Transformer + 질의 cross-attention(질의끼리 self-attention 없음) | 질의끼리 보면 "자주 측정 = 중증" 패턴을 배워 격자 생성이 중증 쪽으로 치우쳤다(v4) |
| SITA 비대각 | 하삼각 + softplus 대각 | 비대각을 행 대각 우세로 제한: $\sum_j |A_{kj}| < \rho A_{kk}$, ρ = 0.9 | 학습(K ≤ 256)보다 긴 생성 질의(K = 336)에서 역변환이 폭주하지 않게(증폭 ≤ 1/(1−ρ)) |
| 범주 출력 | 해당 없음 | 호흡 지원 상태·사망을 흐름 밖의 자기회귀 범주 사슬로 | 흐름 + dequantization은 격자 생성에서 범주 질량이 새어 붕괴했다(v2) |
| 조건 | x^{OBS}, x^{QRY} | 전략 a(전략 조건 모델) 또는 없음(guidance 기반 모델) | 반사실 생성 |

### 2.4 모델 분해와 전략 조건화

$$\log p(Y \mid H, a) = \underbrace{\log p(S \mid H, a)}_{\text{상태 사슬}} + \underbrace{\log p(T \mid S, H, a)}_{\text{처치 사슬}} + \underbrace{\log p(Y_{연속} \mid S, T, H, a)}_{\text{ProFITi}}$$

세 성분은 매개변수를 공유하지 않아 성분별로 epoch를 고른다. 상태 사슬은 $p(S \mid H, a) = \prod_{h=1}^{24} p(S_h \mid S_{<h}, H, a)$이다. 처치 사슬은 【구현 중】.

### 2.5 guidance와 상태 제약 조건화

- **분류기 guidance.** 전략 없는 $p(Y \mid H)$와 분류기 $p_\phi(a \mid H, Y)$로 Bayes 규칙 $p(Y \mid H, a) \propto p(Y \mid H)\, p_\phi(a \mid H, Y)^{w}$(w = 1)을 importance resampling으로 근사한다. 제안 표본이 목표 분포를 덮어야 하는데, 학습 사례의 94%가 유지라 발관다운 제안 표본이 드물다.
- **상태 제약 조건화(이 연구).** 정의상 전략은 첫 시각 상태로 정해진다: $a = 0 \Leftrightarrow S_1 \in A_0 = \{0, 1, 2, 3\}$, $a = 1 \Leftrightarrow S_1 = 4$(사망은 양쪽 허용). 그러면
$$p(Y \mid H, a) = p(Y \mid H, S_1 \in A_a) = \frac{p(Y \mid H)\,\mathbf{1}[S_1 \in A_a]}{p(S_1 \in A_a \mid H)}$$
  이고, 사슬이 자기회귀이므로 첫 시각 분포를 $A_a$로 잘라 다시 정규화한 뒤 이어 뽑으면 이 분포에서 정확히 뽑는다. 거부 표집(정합성 필터)과 목표가 같지만 버리는 표본이 없다. 이때 분류기 $p_\phi(a \mid H, Y)$는 더할 정보가 없다.
- **classifier-free guidance(FM).** 【구현 예정】 학습 때 전략 조건을 확률 p로 빼고, 생성 때 $v_w = v(\cdot \mid \varnothing) + w\,\big(v(\cdot \mid a) - v(\cdot \mid \varnothing)\big)$를 쓴다(Ho & Salimans, 2022).

### 2.6 Flow Matching 【구현 예정】

같은 인코더·질의 구조·상태 사슬에서 연속 생성기만 조건부 Flow Matching(Lipman et al., 2023)으로 바꿔 ProFITi와 비교한다.

## 3. 평가 설계

- **격자 생성.** 실제 사용에서는 미래 측정 시각을 모르고, 실제 측정 시각을 질의로 주면 측정 패턴이 미래를 흘린다(FiO₂ 기록 = 산소 사용, 잦은 ABG = 악화). 평가는 1시간 격자(+1…+24h) × 모든 변수로 생성한다.
- **주 지표.** 시간별 6상태 범주 Brier와 관측 비율 기준선 대비 skill, event 예측 비율·Brier, 연속 변수 CRPS(실제 측정 시각이 속한 격자 시각과 비교).
- **실제 ABG 시각 판정(`_abgobs`).** 격자는 ABG를 하루 4번 판정하지만 실제 ABG는 발관 약 1.2회, 유지 약 2회다. 같은 생성 표본을 실제 ABG 시각에서만 판정해 판정 기회를 관측과 맞춘다(보정 비교용, 구분력에는 쓰지 않음).

## 4. 결과 (검증 분할)

### 4.1 버전 흐름 (docs/model_versions.md)

| 버전 | 바꾼 것 | 결과 |
|---|---|---|
| v2 | 상태도 흐름 | 격자에서 붕괴(skill −0.8 ~ −1.9) |
| v3–v4 | 상태를 범주 사슬로, 인과 decoder | 붕괴 해결, 격자 연속값이 중증 쪽으로 치우침 |
| v5 | 질의끼리 self-attention 제거 | 치우침 해소 |
| v6–v8 | 급변 점수 조건, 유도 지표 입력 | 이력만으로 급변 예측 상한(순위 상관 0.40–0.45)에 막혀 폐기 |

### 4.2 실제 ABG 시각 판정

| event (발관) | 관측 | 6시간 판정 (v6) | 실제 ABG 시각 판정 (v6) |
|---|---|---|---|
| respiratory_failure | 0.108 | 0.178 | 0.102 |
| 고탄산성 | 0.043 | 0.091 | 0.027 |

### 4.3 guidance 비교 【결과 대기】

| 방식 | 발관 상태 skill | 유지 상태 skill | 발관 버린 비율 / ESS |
|---|---|---|---|
| 전략 조건 p(Y\|H,a) | | | – |
| 분류기 guidance | | | |
| 상태 제약 조건화 | | | 0 / 100% |

### 4.4 처치 생성의 효과 【결과 대기】

### 4.5 NF 대 FM 【결과 대기】

## 5. 한계

- 관찰 자료이므로 교환가능성·positivity를 가정한다. 유지 사례의 72%가 p(발관 | H) < 0.05로, 이 환자들의 발관 경과는 외삽이다.
- 검증 발관 사례가 302개이고 모든 비교가 seed 하나라 skill 차이 0.01–0.02는 잡음일 수 있다.
- 승압제 구간과 처치 기록은 저장 시각이 없어 미래 정보 차단이 완전하지 않다.

---

## 부록 A. 핵심 코드 (각주 포함) 【정리 예정】

- `ventflow/models/profiti.py`: SITA(행 대각 우세), Shiesh, 조건부 affine, 흐름
- `ventflow/models/states.py`: 상태 사슬 `StateDecoder.sample(first_allowed)`
- `ventflow/guidance/sampler.py`: `GuidedSampler`(분류기 guidance), `ConstrainedSampler`(상태 제약 조건화)
- `ventflow/evaluate.py`: 격자 채점, `_abgobs`

## 부록 B. 참고문헌

- Yalavarthi, V. K., Scholz, R., Born, S., & Schmidt-Thieme, L. (2025). Probabilistic Forecasting of Irregularly Sampled Time Series with Missing Values via Conditional Normalizing Flows. *AAAI-25*, 21877–21885. (docs/references/00402-YalavarthiV.pdf)
- Villani, C. (2009). *Optimal Transport*. Springer. (Knothe–Rosenblatt 재배열; 위 논문 §4에서 인용)
- Ho, J., & Salimans, T. (2022). Classifier-Free Diffusion Guidance. arXiv:2207.12598. 【본문 인용 전 확인】
- Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., & Le, M. (2023). Flow Matching for Generative Modeling. *ICLR 2023*. 【본문 인용 전 확인】
- Johnson, A. et al. MIMIC-IV (v3.1). PhysioNet.

## 부록 C. AI 활용 기록 【작성 예정】

- 전체 기록(RAW)과 AI·인간 기여 구분을 여기에 붙인다.
