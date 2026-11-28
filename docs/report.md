<!--
작성 메모(렌더링되지 않음, 2026-11-27):
- 본문(1–4장)은 A4 3장 이내. 방법 세부는 부록 A, 세부 결과는 부록 B.
- 굵은 글씨는 가장 중요한 문장에만, 합쳐 5줄 이내(과제 조건). 지금 1장과 3장(목표 2·3·4)에 한 문장씩 4줄.
- 구도: 서론(배경 → 목표 네 가지)에서 목표를 밝히고, 목표별로 무엇이 안 되었고 왜인지를 이론으로 설명한다.
- 독자는 프로젝트 이력을 모른다: 내부 버전 이름·실행 이름·파일 경로·내부 용어를 본문에 쓰지 않는다.
- 주요 용어(임상·인과추론·ML)는 한국어로 옮기지 않고 영어로 쓴다(extubation, counterfactual, treatment, conditioning 등).-->

# VentFlow: 불규칙·희소한 ICU 자료에 생성 모델과 g-computation을 적용한 extubation 시나리오 예측과 실패 원인 분석

## 1. 서론

Intensive care unit(ICU)에서 invasive mechanical ventilation을 언제 끝낼지(extubation) 결정하는 것은 매우 까다로운 결정에 속한다. Extubation이 너무 이르면 불안정성 증대와 재삽관 위험이 커지고, 너무 늦으면 호흡기계 합병증과 재원 기간이 늘어나기 때문이다. 그런데 한 환자에게서는 두 선택 중 하나의 경과만 관찰되므로, 두 선택의 결과를 직접 비교할 수는 없다. Observational data로 이런 counterfactual 비교를 시도하는 고전적인 방법이 g-computation(Robins, 1986)이며, 여기에 conditional generative model을 outcome model로 쓰면 경과 전체의 분포를 시나리오로 생성할 수 있다. 다만 ICU 자료는 변수마다 측정 시각과 빈도가 제각각이어서, 일반적인 시계열 모델을 그대로 적용하기 쉽지 않다.

이 연구는 irregularly sampled time series를 위한 conditional normalizing flow(NF)인 ProFITi(Yalavarthi et al., 2025)를 출발점으로 삼아 네 가지 목표를 검증했다. 첫째, 불규칙하고 희소한 자료의 24시간 경과를 last observation carried forward(LOCF)와 확률적 LOCF(마지막 값에 경과 시간별 잔차 분포를 더한 baseline)보다 continuous ranked probability score(CRPS) 기준으로 정확하게 생성한다. 둘째, g-computation으로 결정이나 treatment를 바꾼 counterfactual 경과를 얻는다. 셋째, 드물게 일어나는 extubation에 대해서도 유지와 마찬가지로, 자료의 평균 state 비율로 예측하는 baseline보다 정확한 시나리오를 만든다. 넷째, 연속값 생성기를 Flow Matching(FM)으로 바꾸어 NF보다 정확하게 예측한다. 자료로는 Medical Information Mart for Intensive Care IV(MIMIC-IV) v3.1의 invasive mechanical ventilation 환자 7,366명에서 추출한 decision point(extubation 여부를 판단하는 시점) 777,145건(이 중 extubation 1,846건)을 사용했다(부록 A.1).

결론부터 말하면 **불규칙한 ICU 자료에 대한 생성 모델의 적용은 가능했지만, g-computation을 통한 발관 후 시나리오 생성과 Flow Matching으로의 전환을 통한 성능 향상은 목표에 이르지 못했다.**

## 2. 이론과 방법

이 실험의 모델은 인공호흡기 유지 여부 결정 시점 $t_0$ 이전 48시간의 이력 $H$와 결정 $a$(0: 발관, 1: 유지)를 입력으로 받아 이후 24시간의 경과 $Y$를 생성한다. $Y$는 시간별 respiratory support state $S$, 시간별 treatment $T$(sedative·vasopressor 투여 여부), 연속 임상 변수 12종 $Y_{\text{cont}}$로 이루어진다. 세 요소는 성격이 서로 달라서, 모델은 $Y$의 분포를 $p(Y \mid H, a) = p(S \mid H, a)\,p(T \mid S, H, a)\,p(Y_{\text{cont}} \mid S, T, H, a)$로 나누고 이산형 변수들로 구성된$S$와 $T$는 시간별 autoregressive categorical model로, 연속형 변수들로 구성된 $Y_{\text{cont}}$는 ProFITi 또는 FM으로 생성한다. ProFITi는 과거 관측과, 예측할 '시각–변수' 쌍의 목록(query)을 받아 Gaussian noise를 invertible map으로 변환해 그 값들을 생성하므로, 값들의 joint density를 정확히 계산하고 log-likelihood를 최대화해 학습할 수 있다. 반면 FM(Lipman et al., 2023)은 noise를 데이터 쪽으로 옮기는 속도(velocity field)를 regression loss로 학습하고, 생성할 때 이 속도를 따라 noise를 적분해 옮긴다.

원래의 ProFITi를 이 자료에 그대로 적용하자 이산 state의 생성, 측정 패턴의 학습, 많은 query를 생성할 때의 수치 안정성에서 문제가 드러나, 이 연구는 세 곳을 고쳤다(부록 A.3). 또한 실제 측정 시각을 query로 주면 '언제 무엇을 쟀는가'라는 미래 정보가 모델에 새어 들어가므로(예: FiO₂가 기록되었다는 사실은 산소 치료 중임을 알려 준다), 생성과 평가는 모두 1시간 간격의 grid에서 수행했다.

결정을 $a$로 정했다면 나타났을 경과를 $Y(a)$라 하자. g-computation은 세 가정에 기댄다. 실제로 내려진 결정의 경과가 곧 관찰된 경과이고(consistency), 어떤 이력에서든 두 결정이 모두 일어날 수 있으며(positivity), 결정과 경과에 함께 영향을 주는 요인이 모두 이력에 들어 있어야 한다(conditional exchangeability). 이 가정들이 성립하면 $p(Y(a) \mid H) = p(Y \mid H, a)$이므로(g-formula), 같은 이력에 두 결정을 각각 넣어 생성한 경과가 곧 counterfactual 시나리오가 된다. Treatment까지 지정하려면 같은 가정이 매 시각 성립해야 하고, 모델도 상태와 treatment를 시각마다 번갈아 생성해야 한다. 결정을 조건으로 거는 방법은 네 가지를 비교했다. Direct conditioning은 학습 단계부터 $a$를 입력에 넣는다. Classifier guidance와 state-constrained conditioning은 결정 없이 학습한 $p(Y \mid H)$에서 생성한 뒤, 각각 결정을 맞히는 classifier의 확률로 표본을 다시 뽑거나 첫 시각의 state를 결정에 맞는 값으로 제한한다. Classifier-free guidance(CFG)는 조건부 생성과 무조건부 생성을 가중치 $w$로 섞는다. 이 문제에서는 결정이 첫 시각의 state로 정해지므로, classifier guidance는 이론상 첫 시각 state가 결정과 맞지 않는 표본을 버리는 것과 같다. 또한 $w > 1$인 CFG는 결정의 효과를 과장한 분포에서 생성하므로 g-computation이 요구하는 분포가 아니다(보충 자료).

성능은 구성 요소마다 다르게 평가했다. 연속 임상 변수는 CRPS를 두 LOCF baseline과 비교했다. State는 평균 state 비율로 예측하는 baseline보다 Brier score가 얼마나 나아졌는지를 나타내는 skill score(이하 state skill, 0보다 크면 baseline보다 나음)로 평가했고, 주요 event는 예측 발생 비율을 실제 발생 비율과 비교했다. Counterfactual 경과에는 관측값이 없으므로, 실제로 내려진 결정을 조건으로 사례당 표본 100개를 생성해 채점했다. 모델과 설정은 validation split에서 골랐고, test split은 목표 1의 최종 성능을 잴 때만 썼다(부록 A.4).

## 3. 결과와 원인

아래 표는 네 목표의 결과를 요약한 것이다. 목표 1의 CRPS는 test split, 나머지는 validation split의 결과이며, 세부 결과는 부록 B에 있다.

| 목표 | 판정 | 핵심 수치 | 원인 |
|---|---|---|---|
| 1. 불규칙 자료 생성 | 일부 성립 | CRPS가 LOCF의 0.705배, 확률적 LOCF의 0.895배. FiO₂·lactate는 확률적 LOCF보다 나쁨 | 이력의 이득이 자주 측정되는 변수에 한정됨 |
| 2. g-computation | 실패 | 유지 사례의 72%에서 이력으로 추정한 extubation 확률 < 0.05. Vasopressor를 끊어도 MAP 변화 −0.02 | Positivity 위반, 생성 순서(treatment를 임상 변수보다 먼저 생성) |
| 3. 두 결정의 시나리오 | 유지 쪽만 성립 | Extubation 시나리오의 state skill이 양수인 것은 direct conditioning(0.04–0.07)뿐. 13–24시간 reintubation 비율 0.024(실제 0.088) | 사례 불균형, 생성 뒤 고치는 방법의 한계 |
| 4. FM | 기각 | CRPS가 NF의 1.041배. pH·PaCO₂·lactate가 acidosis 쪽으로 치우침 | 생성 분포 중심의 bias |

목표 1에서 최종 NF 모델은 모든 예측 구간에서 두 baseline보다 정확했지만, 확률적 LOCF와의 차이는 예측 시점이 멀어질수록 줄었다(0–1시간 0.873배, 12–24시간 0.928배). 자주 측정되는 HR·MAP·RR은 확률적 LOCF를 앞섰고, 드물게 측정되는 lactate와 의료진이 정하는 FiO₂는 뒤졌다.

목표 2는 결정과 treatment 양쪽에서 실패했다. 먼저 유지 사례 대부분은 extubation이 사실상 일어나지 않는 이력을 가지고 있어서, 이들에게 extubation을 대입한 시나리오는 자료에 근거가 없는 extrapolation이 되었다. 다음으로 treatment를 바꾸어 생성하자, sedative 중단은 RASS +0.41, HR +4.1처럼 임상적으로 그럴듯한 방향을 보였지만 vasopressor 중단에서는 MAP가 변하지 않고 lactate가 오히려 내려갔다. 모델이 treatment를 먼저 정한 뒤 같은 시각의 임상 변수를 생성하기 때문에, "vasopressor 중단"이 약을 끊는 행위가 아니라 "이미 안정된 환자"라는 증거로 작동한 것이다. 결국 **treatment를 지정해 생성한 경과는 causal intervention이 아니라 관찰된 treatment에 대한 단순 conditioning이었다.**

목표 3에서는 extubation이 decision point의 0.24%에 불과하다는 점이 걸림돌이었다. 결정 없이 학습한 모델은 extubation 환자의 경과도 유지 쪽으로 예측했고, 생성 뒤에 결정에 맞게 고치는 방법은 첫 시각의 state만 바로잡을 뿐이었다. Classifier guidance가 보인 개선도 대부분 첫 시각 state가 결정과 맞지 않는 표본을 버린 효과였다. **Extubation 시나리오는 결정을 학습 단계부터 직접 조건으로 넣었을 때만 관측 비율 baseline을 넘었다.** 그러나 이 경우에도 모델은 reintubation을 실제의 1/7–1/4 수준으로 낮게 생성했다.

목표 4에서 FM은 모든 예측 구간에서 NF보다 CRPS가 나빴다. 생성 분포의 중심이 acidosis 쪽으로 치우친 탓에 extubation 후 respiratory failure도 과대 예측했으며(FM 0.346, NF 0.230, 실제 0.108), 학습 기간이나 적분 단계 수를 늘려도 격차는 줄지 않았다. 원인은 작은 bias를 거의 벌하지 않는 FM의 regression loss로 추정되지만, FM의 velocity field가 query 간 self-attention으로 측정 패턴을 학습했을 가능성도 있어 이 실험만으로는 둘을 구분할 수 없다. 결국 **FM은 생성 분포 중심의 systematic bias 때문에 exact likelihood로 학습한 NF보다 성능이 떨어졌다.**

## 4. 결론과 한계

이상의 결과에 따라 최종 모델은 수정된 ProFITi(NF)에 direct conditioning과 시간별 state·treatment model을 결합한 구성으로 정했다. 이 연구에는 한계도 있다. Extubation 사례가 적고(validation 302건), 모든 비교를 학습 seed 하나로만 수행했으며, LOCF 외의 생성 모델과는 비교하지 않았다(부록 B.5). 또한 treatment의 intervention 효과를 추정하려면 상태와 treatment를 시각마다 번갈아 생성하는 sequential 구조가 필요하다.

---

[보충 자료. 이론의 세부 설명과 g-computation의 VentFlow 적용](appendix_theory.md)

## 부록 A. 방법 세부

### A.1 자료

실험에는 MIMIC-IV v3.1(Johnson et al.)의 invasive mechanical ventilation 환자 7,366명(train 5,156명, validation 1,105명, test 1,105명)에서 추출한 decision point 777,145건(이 중 extubation 1,846건)을 사용했다. 각 decision point에서 모델이 생성할 향후 24시간 경과 $Y$는 연속 임상 변수 12종의 불규칙 측정, 시간별 respiratory support state $S_h$(room air, low-flow oxygen, high-flow nasal cannula(HFNC), noninvasive ventilation(NIV), invasive ventilation, death), 시간별 treatment $T_h$(sedative 지속 주입 및 vasopressor on/off)로 구성된다. 연속 임상 변수 12종은 vital sign 5종(heart rate(HR), mean arterial pressure(MAP), respiratory rate(RR), pulse oximetry로 잰 oxygen saturation(SpO₂), body temperature), 의료진이 조절하는 산소 설정값인 fraction of inspired oxygen(FiO₂), arterial blood gas(ABG) 검사값 4종(arterial partial pressure of oxygen(PaO₂), PaCO₂, pH, lactate), 그리고 의식·진정 척도 2종(Glasgow Coma Scale의 motor score(GCS motor, 1–6), Richmond Agitation-Sedation Scale(RASS, −5–+4))이다.

### A.2 전체 모델 구성

이 연구의 모델은 invasive mechanical ventilation을 받는 ICU 환자의 decision 시점 $t_0$ 이전 48시간 이력을 받아 이후 24시간의 경과를 생성하며, 같은 이력에 유지와 extubation 두 결정을 각각 넣어 두 시나리오를 만든다. 그런데 A.1에서 정의한 $Y$의 세 구성 요소는 성격이 서로 다르다. Respiratory support state $S$와 treatment $T$는 매시간 하나의 범주를 갖는 이산 변수인 반면, 연속 임상 변수 $Y_{\text{cont}}$는 변수마다 측정 시각과 빈도가 다른 불규칙한 연속값이다. 이 차이를 반영하기 위해 이 연구는 $Y$의 분포를 세 개의 조건부 분포로 나누고, 각각을 다른 생성기로 학습했다.

$$p(Y \mid H, a) = p(S \mid H, a)\,p(T \mid S, H, a)\,p(Y_{\text{cont}} \mid S, T, H, a)$$

첫째 항과 둘째 항은 각각 24시간의 respiratory support state 경로와 시간별 treatment를 한 시각씩 차례로 뽑는 autoregressive categorical model이다. 셋째 항은 state와 treatment 경로가 정해진 뒤 24시간의 연속 임상 변수를 함께 생성하는 생성기이다. 이 생성기로는 두 가지를 비교했다(B.4). 하나는 A.3에서 수정한 ProFITi(NF)로, invertible map의 exact log-likelihood를 최대화해 학습한다. 다른 하나는 FM으로, ProFITi와 같은 방식으로 만든 조건 embedding을 입력으로 받는 velocity field를 regression loss로 학습하고, 생성할 때 이 velocity field를 numerical integration한다. 두 경우 모두 앞의 두 항(state model과 treatment model)은 같은 구조를 쓰며, 최종 모델에는 B.4의 비교 결과에 따라 NF를 썼다. 따라서 시나리오는 state → treatment → 연속 임상 변수의 순서로 생성되며, B.2에서 다루는 treatment 지정 생성의 한계는 이 순서에서 비롯된다.

연속 임상 변수를 생성할 시각은 1시간 간격의 grid로 고정했다. 원래의 ProFITi는 예측할 시각–변수 쌍(query)을 실제 측정 시각으로 받는다. 그러나 미래의 측정 시각은 그 자체로 정보를 담고 있어서, 예를 들어 FiO₂가 기록되었다는 사실만으로도 환자가 산소 치료 중임을 알 수 있다. 실제 측정 시각을 query로 주면 이런 미래 정보가 모델에 누출(leakage)되므로, 이 연구는 시나리오 생성과 평가를 모두 1시간 grid 위에서 수행했다.

### A.3 ProFITi의 수정

A.2의 구성을 원래의 ProFITi로 구현하자 몇 가지 구조적 문제가 드러나, 아래 표와 같이 모델을 수정했다.

| ProFITi에서 수정한 부분 | 원래 구조를 그대로 썼을 때 생긴 문제 |
|---|---|
| Respiratory support state·death를 flow 밖의 autoregressive categorical model로 분리 | 이산 state를 숫자로 두고 균일 잡음을 더해(dequantization) 연속값으로 flow에 넣자, 생성값이 반올림 경계를 넘어 엉뚱한 category로 나와 예측이 무너짐(state skill −0.8 ~ −1.9) |
| Query 간 self-attention 제거 | 측정 빈도 패턴("자주 재는 환자 = 중증")을 학습해 생성 결과가 중증 쪽으로 치우침(12–24h CRPS/LOCF: FiO₂ 1.47, lactate 1.20, pH 1.05 → 제거 후 0.89, 0.94, 0.74) |
| Sorted invertible triangular attention(SITA)의 off-diagonal 항을 row diagonal dominance($\sum_{j<k} \lvert A^{\text{tri}}_{kj}\rvert < 0.9\,A^{\text{tri}}_{kk}$)로 제한 | 학습 때보다 많은 query(1시간 grid의 $K = 336$개)를 한꺼번에 생성할 때 역변환 값이 수치적으로 폭주함 |
| 결정 $a$와 시간별 treatment model 추가 | 기존 구조에는 counterfactual 조건을 넣을 경로가 없음 |

### A.4 평가 지표와 절차

생성한 시나리오는 구성 요소마다 다른 오차 지표로 실제 관측과 비교했고, baseline이 있는 경우에는 같은 지표로 baseline도 채점했다.

| 채점 대상 | 오차 지표 | Baseline |
|---|---|---|
| 연속 임상 변수(vital sign 5종, FiO₂, ABG 검사값 4종, GCS motor·RASS) | 실제 측정값과, 그 측정이 속한 grid 시각의 생성 분포 사이의 CRPS | LOCF, 확률적 LOCF |
| 시간별 respiratory support state(room air, low-flow oxygen, HFNC, NIV, invasive ventilation, death) | 생성한 state 분포와 실제 state 사이의 Brier score | 단순 관측 비율 |
| 주요 event(reintubation, respiratory failure, death) | 생성한 표본에서의 발생 비율과 실제 발생 비율의 차이 | 없음 |

본문 3장과 부록 B에서 연속 임상 변수의 예측 성능은 모델의 CRPS를 baseline의 CRPS로 나눈 비율로 나타냈으며, 비율이 1보다 작으면 모델이 낫다는 뜻이다. 변수 여러 개를 묶어 말할 때는 변수별 비율의 geometric mean을 썼다. Respiratory support state의 예측 성능은 baseline 대비 Brier score 개선율인 skill score(이하 state skill)로 나타냈다. Skill score가 0보다 크면 모델이 baseline보다 낫다는 뜻이다.

연속 임상 변수의 두 baseline 중 LOCF는 마지막 관측값을 그대로 내는 점 예측이어서 CRPS가 절대 오차와 같다. 확률적 LOCF는 마지막 관측값에, train split에서 변수와 경과 시간 구간별로 모은 잔차 분포를 더한 것이다. 48시간 이력에 해당 변수의 관측이 없어 두 baseline을 만들 수 없는 query(lactate 6%, 나머지 변수 0–2%)는 비교에서 뺐다. 모델과 baseline의 비율은 환자별 평균을 먼저 구한 뒤 그 비로 냈다. 같은 환자의 decision point가 여러 번 들어가므로 95% confidence interval(CI)은 환자 단위 bootstrap(1,000회)으로 구했다.

Counterfactual 시나리오는 실제 관측값이 없어 채점할 수 없다. 따라서 모든 평가는 실제로 내려진 결정을 조건으로 사례당 표본 100개를 생성해 수행했다. 평가 사례는 split마다 extubation 전부와, 환자당 최대 4건의 유지 사례로 구성했다(validation: extubation 302건, 유지 4,301건; test: extubation 247건, 유지 4,290건).

모델과 설정은 모두 validation split에서 골랐고, test split은 최종 NF 모델의 연속 임상 변수 CRPS 비율(목표 1)을 잴 때 한 번만 썼다. 결정 conditioning 방법 비교와, treatment를 다루는 방식(쓰지 않음, 입력으로만 사용, 함께 생성)의 비교는 짧은 학습(12 epoch)으로, NF 대 FM 비교와 최종 모델 평가는 early stopping까지 학습한 모델로 수행했다.

## 부록 B. 세부 결과

본문 3장의 목표별 결과를 자세히 보인다. B.1의 첫 표와 B.1.1은 test split, 나머지는 모두 validation split 결과이다.

### B.1 목표 1: 불규칙·희소 자료의 생성

첫 번째 가설은 LOCF와 비교하면 성립했지만, 확률적 LOCF와 비교하면 일부 변수에서만 성립했다. 아래 표는 최종 NF 모델이 test split에서 생성한 연속 임상 변수의 CRPS를 두 baseline의 CRPS로 나눈 비율이다(12개 변수 geometric mean, 1보다 작으면 모델이 나음).

| 비교 baseline | 0–1시간 | 6–12시간 | 12–24시간 | 전체 (95% CI) |
|---|---|---|---|---|
| LOCF | 0.702 | 0.704 | 0.713 | 0.705 (0.695–0.715) |
| 확률적 LOCF | 0.873 | 0.900 | 0.928 | 0.895 (0.883–0.908) |

Validation split에서도 전체 비율이 각각 0.701, 0.893으로 같은 수준이었다. 모델은 모든 구간에서 두 baseline보다 나았지만, 확률적 LOCF와의 차이는 LOCF와의 차이보다 작았고 예측 시점이 멀수록 줄었다. 변수별로 보면(B.1.1) HR·MAP·RR·temperature·PaO₂·PaCO₂·RASS·GCS motor는 세 구간 모두에서 확률적 LOCF의 0.72–0.95배로 앞섰다. 반면 FiO₂(6–24시간 1.12–1.22배)와 lactate(6–24시간 1.12–1.24배)는 확률적 LOCF보다 나빴고, pH와 SpO₂도 12–24시간에는 1.08–1.10배로 뒤졌다.

즉 마지막 관측값만 쓰는 확률적 LOCF와 달리 48시간 이력 전체를 조건으로 쓴 이득은, 자주 측정되면서 시간에 따라 변하는 변수에서만 확인되었다. 뒤진 변수 중 lactate는 측정이 드물고 FiO₂는 의료진이 계단식으로 조정하는 설정값이어서, 원인이 sparsity인지 변수 자체의 변화 양상인지는 이 비교만으로 구분되지 않는다. 또한 비교 대상이 두 LOCF뿐이어서, 불규칙 시계열용 구조가 다른 생성 모델보다 낫다는 것까지 보인 것은 아니다. A.3의 ProFITi 수정은 LOCF를 이기기 위해서가 아니라 1시간 grid에서 시나리오를 생성하기 위해 필요했다. 수정 전 ProFITi도 LOCF보다는 나았지만, 실제 측정 시각을 query로 넣으면 측정 패턴을 통해 미래 정보가 누출되므로 시나리오 생성에 쓸 수 없다.

Sparsity는 평가 결과도 왜곡했다. 예를 들어 extubation 후 respiratory failure(ABG 기준)를 1시간 grid에서 6시간마다 판정하면 예측 발생 비율이 0.230으로 실제 발생 비율(0.108)의 두 배가 넘었다. 반면 같은 생성 표본을 실제 ABG가 측정된 시각(하루 평균 약 1.2회)에서만 판정하자 예측 발생 비율이 0.131로 내려와 실제 발생 비율에 훨씬 가까워졌다. 실제 임상에서는 검사를 자주 시행하지 않아 포착되지 않는 구간까지 grid 위에서 촘촘히 판정하면서 과대 예측처럼 보였던 셈이다.

#### B.1.1 최종 NF 모델 대 LOCF·확률적 LOCF (test split)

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

### B.2 목표 2: g-computation

두 번째 목표에서 모델은 결정 $a$와 시간별 treatment를 바꾼 시나리오를 형식상 모두 생성했지만, 그 시나리오를 intervention의 결과로 해석할 근거는 얻지 못했다.

먼저 extubation·유지 결정에 대해서는 causal inference의 가정이 자료 단계에서 이미 깨져 있었다. 유지 사례의 72%는 추정된 propensity $p(\text{extubation} \mid H)$가 0.05 미만이어서, 이 환자들에게 extubation을 대입한 시나리오는 사실상 extrapolation에 해당한다(positivity 위반). 또한 실제 extubation 결정에는 수치 이력 밖의 정보(spontaneous breathing trial(SBT) 결과, 의료진의 임상 판단 등)가 크게 작용한다. 과거 이력만으로 향후 24시간 임상 변수 변화의 크기를 예측했을 때 예측값과 실제값의 rank correlation이 0.40–0.45에 그쳤다는 점도 unmeasured confounding이 크다는 방증이며, counterfactual 경과는 실제 관측값이 없어 사후 검증도 불가능하다.

시간별 treatment에 대해서는 같은 환자에게 같은 난수를 고정한 채 treatment만 바꿔 생성하고, 12–24시간 임상 변수의 차이("중단 − 유지")를 비교했다. 대상은 $t_0$에 해당 treatment를 받고 있던 사례이며, 괄호는 95% CI이다(전체 결과는 B.2.1).

| 시나리오 | 사례 | RASS | GCS motor | HR | MAP | Lactate |
|---|---|---|---|---|---|---|
| Sedative 중단 | 323 | +0.41 | +0.24 | +4.1 | +2.1 | – |
| Vasopressor 중단 | 241 | +0.26 | +0.22 | +0.7 | −0.02 (−0.11, 0.07) | −0.15 (−0.29, −0.01) |

Sedative 중단은 각성도와 HR·MAP가 오르는, 임상적으로 그럴듯한 방향을 보였다. 그러나 vasopressor 중단에서는 MAP가 변하지 않고 lactate가 오히려 내려가, 혈압 저하와 lactate 상승을 일으켜야 하는 약리 효과와 반대였다. 원인은 모델의 generative order에 있다. 실제 임상에서는 의료진이 시각 $h$의 혈압과 lactate 같은 임상 변수 $L_h$를 보고 vasopressor $T_h$를 조절하지만($L_h \to T_h$), 이 연구의 모델은 24시간 respiratory support state를 먼저 뽑고 treatment를 정한 뒤 각 시각의 임상 변수를 같은 시각의 treatment에 conditioning해 생성한다($T_h \to L_h$). 그 결과 모델에게 "vasopressor 중단"은 약을 끊는 intervention이 아니라 "약을 끌 수 있을 만큼 이미 안정된 환자"라는 증거로 작동해, confounding by indication을 그대로 재현하고 말았다. 결국 treatment를 지정해 생성한 경과는 causal intervention이 아니라 관찰된 treatment에 대한 단순 conditioning이었다. 게다가 treatment $T$는 같은 이력 $H$에서 뽑히는 latent variable이므로 marginalize하면 $\sum_T p(T \mid H, a)\,p(Y \mid T, H, a) = p(Y \mid H, a)$가 되며, 실제로 treatment를 함께 생성한 모델의 연속 임상 변수 CRPS는 treatment를 쓰지 않은 모델의 0.996배로 차이가 없었다(B.2.2).

#### B.2.1 Treatment를 지정한 생성 (최종 NF 모델, validation split, $t_0$에 해당 treatment 중인 사례, 12–24h "중단 − 유지")

| 시나리오 | 사례 | RASS | GCS motor | HR | MAP | Lactate | pH |
|---|---|---|---|---|---|---|---|
| Sedative 중단 | 323 | +0.41 (0.37, 0.44) | +0.24 (0.22, 0.26) | +4.1 (3.9, 4.4) | +2.1 (1.9, 2.2) | – | – |
| Vasopressor 중단 | 241 | +0.26 (0.24, 0.28) | +0.22 (0.19, 0.24) | +0.7 (0.6, 0.9) | −0.02 (−0.11, 0.07) | −0.15 (−0.29, −0.01) | +0.012 |

다른 treatment는 $t_0$ 시점의 상태로 고정했다. 세 시나리오(유지·중단·모델 생성)는 같은 난수를 공유해 state 경로와 base noise가 동일하다.

#### B.2.2 Treatment 생성 세부 결과 (짧은 학습 설정)

- Treatment를 생성한 모델 / treatment 없는 모델의 CRPS 비율: lactate 0.86–0.92(bias 0.31 → 0.07), 후반 FiO₂ 0.92–0.96, PaO₂ 1.06.
- Treatment 이력을 입력으로만 넣은 모델 대비 treatment까지 함께 생성한 모델: reintubation 0.058 → 0.072, rescue ventilation 0.071 → 0.082(관측 0.117), hypoxemic respiratory failure(PaO₂) 0.044 → 0.036(관측 0.019), extubation 13–24h room air 비율 0.308 → 0.246(관측 0.194). 반면 hypercapnic respiratory failure와 death 비율은 관측에서 더 멀어졌고, 사례별 Brier score는 0.001–0.003 차이로 미미했다.

### B.3 목표 3: extubation 대 유지 시나리오

세 번째 가설은 유지 시나리오에서만 성립했다. Extubation 시나리오에서는 결정 없이 학습한 모델에 결정을 사후에 거는 두 방법(state-constrained conditioning, classifier guidance)이 모두 관측 비율 baseline을 밑돌았다. Extubation 시나리오가 관측 비율 baseline을 넘은 것은 결정을 학습 단계부터 직접 조건으로 넣었을 때뿐이었다. 아래 표는 세 conditioning 방법을 짧은 학습(12 epoch) 설정에서 비교한 결과이다.

| Conditioning 방법 | Extubation state skill (0–1h / 0–6h / 12–24h) | 유지 state skill (12–24h) | Extubation 사례의 표본 rejection 비율 / effective sample size(ESS) |
|---|---|---|---|
| Direct conditioning | 0.155 / 0.095 / 0.073 | 0.174 | – |
| State-constrained conditioning | −0.208 / −0.040 / −0.012 | 0.173 | 0% / 100% |
| Classifier guidance | −0.242 / −0.130 / −0.075 | 0.167 | 68% / 25% |

유지 시나리오는 세 방법 모두 관측 비율 baseline보다 나았지만, extubation 시나리오에서는 결과가 크게 갈렸다. 전체 decision point 중 extubation이 0.24%에 불과해 학습 시 extubation에 가중치를 주어도 여전히 학습 사례의 94%가 유지이기 때문에, 결정 없이 학습한 $p(Y \mid H)$는 extubation 환자의 경과조차 유지 쪽으로 예측하는 경향이 강했다. 그 위에 post-hoc conditioning을 얹어도, 설령 exact Bayesian conditioning(state-constrained)을 쓰더라도 첫 시각 state만 extubation에 맞춰 줄 뿐 이후 경과까지 바로잡지는 못했다. Classifier guidance 역시 결정 없이 학습한 모델의 생성보다는 나아졌지만(state를 categorical model 대신 flow로 생성하는 별도 기반 모델에서 extubation 첫 1시간 state CRPS 1.031 → 0.708, direct conditioning 0.111), 그 개선의 대부분은 첫 state가 결정과 모순되는 표본을 걸러내는 filter 효과에서 왔다. 실제로 filtering만 정확히 수행한 state-constrained conditioning이 classifier guidance보다 state skill이 높았고, 연속 임상 변수의 CRPS는 classifier guidance가 결정 없이 학습한 모델의 생성보다도 나빴다. 이는 classifier guidance가 첫 state filter에 classifier의 오차만 더한다는 보충 자료 4장의 이론적 예측과 일치한다.

Early stopping까지 학습한 최종 모델(direct conditioning)의 extubation 시나리오는 다음과 같았다.

| Extubation 시나리오의 지표 | 최종 모델 | 실제 |
|---|---|---|
| State skill | 0.04–0.07 | – |
| Reintubation 비율, 2–6시간 | 0.007 | 0.046 |
| Reintubation 비율, 13–24시간 | 0.024 | 0.088 |
| Respiratory failure 비율(ABG 기준, 실제 ABG 시각에서 판정) | 0.131 | 0.108 |

State skill은 관측 비율 baseline보다 나았고 respiratory failure 비율도 실제에 가까웠지만, extubation 뒤 다시 invasive ventilation으로 전환되는 비율(reintubation)은 실제의 1/4–1/7 수준으로 낮게 생성해 extubation 성공을 과신했다. 이는 유지 쪽 분포에 끌려가서 생긴 오차가 아니므로, unconditional 분포에서 멀어지게 밀어내는 CFG($w > 1$)를 쓰면 오히려 과신을 키우는 방향이 된다. 게다가 CFG는 state가 정해진 뒤의 연속 임상 변수 생성에만 적용되므로, reintubation을 과소 예측하는 state model 자체의 오차에는 영향을 주지 못한다.

#### B.3.1 결정 conditioning 진단

- Classifier guidance: extubation proposal 표본 rejection 68%, ESS 25%, ESS가 10% 미만인 사례 28%.

### B.4 목표 4: Flow Matching

네 번째 가설은 기각되었다. 아래 표는 연속 임상 변수 생성기만 NF에서 FM으로 바꾼 두 모델을 early stopping까지 학습해 비교한 결과이다. Bias는 생성 분포의 median에서 실제 측정값을 뺀 값의 시간 구간별 범위이다(B.4.1).

| 지표 | FM | NF | 실제 |
|---|---|---|---|
| 연속 임상 변수 CRPS, NF 대비 비율(0–1h / 6–12h / 12–24h / 전체) | 1.062 / 1.034 / 1.016 / 1.041 | 1 | – |
| pH bias | −0.017 ~ −0.032 | −0.003 ~ −0.014 | – |
| PaCO₂ bias | +1.3 ~ +1.8 | −0.4 ~ −1.4 | – |
| Lactate bias | +0.4 ~ +0.6 | +0.2 ~ +0.3 | – |
| GCS motor bias | −0.13 ~ −0.36 | +0.01 ~ +0.09 | – |
| Extubation 후 respiratory failure 비율(grid 6시간마다 / 실제 ABG 시각) | 0.346 / 0.194 | 0.230 / 0.131 | 0.108 |

FM은 모든 구간에서 NF보다 CRPS가 나빴고, 예측 시점이 가까울수록 격차가 컸다. 오차가 커진 이유는 FM의 생성 분포가 넓게 퍼져서가 아니라 분포의 중심 자체가 acidosis 쪽으로 치우쳤기(bias) 때문이며, 이 bias 때문에 extubation 후 respiratory failure도 크게 과대 예측했다. 학습을 더 오래 시켜 conditional flow matching(CFM) loss가 0.490에서 0.473으로 줄어들어도 NF 대비 CRPS 비율은 짧은 학습(12 epoch)의 1.019배보다 오히려 커졌다. Integration step을 16에서 64로 늘려도 이 비율은 1.045에서 1.041로 0.4%만 변했고(일부 사례로 잰 값), CFG를 적용하면 bias가 더 커지면서 비율이 1.045에서 1.056($w = 1.5$)으로 나빠졌다.

원인은 우선 training objective의 차이로 추정된다. NF는 exact log-likelihood를 최대화하므로 조건부 분포의 중심이 조금만 어긋나도 objective가 즉각 나빠진다. 반면 FM의 regression loss는 데이터 자체에 내재된 irreducible noise variance가 대부분을 차지해, 작은 systematic bias에는 큰 penalty를 주지 않는다. 그렇게 velocity field에 남은 미세한 오차가 numerical integration을 거치며 표본 전체의 이동으로 누적된다. 특히 대부분 최댓값 6에 몰려 있는 GCS motor score처럼 상한이 있는 이산형 변수에서는 NF의 likelihood 학습은 뾰족한 분포를 정확히 잡아내는 반면, FM은 probability mass를 아래쪽으로 퍼뜨려 bias가 늘 음수로 나타났다. 다만 다른 원인도 배제할 수 없다. 이 연구의 FM velocity field는 query끼리 self-attention하는 구조여서, A.3에서 NF의 query 간 self-attention을 제거하게 만든 측정 패턴 문제(학습 자료에서 잦은 측정은 중증의 표시)가 FM에서 다시 생겼을 수 있다. 치우침의 방향(pH 저하, PaCO₂·lactate 상승, GCS motor 저하)이 query 간 self-attention을 쓰던 수정 전 NF와 같다는 점이 이 가능성을 뒷받침하지만, 두 원인은 이 실험만으로 구분되지 않는다. 결국 FM은 생성 분포 중심의 systematic bias 때문에 exact likelihood로 학습한 NF보다 성능이 떨어졌다.

#### B.4.1 NF 대 FM 변수별 비교 (validation split)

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

### B.5 한계

이 연구에는 몇 가지 한계도 남아 있다. Validation split의 extubation 사례가 302건으로 적고, 각 실험 비교를 single seed로만 수행했다. 실제로 같은 구조의 state model이라도 training seed에 따라 extubation state skill이 0.04–0.06 정도 달라졌기 때문에, NF 대 FM 비교는 이러한 seed 변동의 영향을 받지 않는 연속 임상 변수의 CRPS로 한정했다. 목표 1은 LOCF와 확률적 LOCF 외의 비교 대상(다른 생성 모델)이 없다. A.3의 ProFITi 수정 중 연속 임상 변수의 CRPS에 준 영향을 누출 없는 grid 조건에서 잰 것은 query 간 self-attention 제거뿐이며, 이산 state 분리와 row diagonal dominance 제약의 영향은 그런 비교 모델이 없어 확인하지 못했다. 또한 FM은 query 간 self-attention을 쓰는 velocity field와 기본 linear path 구성 하나만 시험해, B.4의 두 원인 후보를 가를 변형(예: query 간 self-attention이 없는 velocity field)을 비교하지 못했고, treatment 기록은 데이터셋에 저장 시각이 없어 leakage 차단이 완전하다고 보장하기 어렵다.

## 부록 C. 핵심 코드 (각주 포함)

별도 문서(appendix_code.md)로 첨부한다. 핵심 소스를 그대로 옮기고 묶음마다 본문과 연결되는 각주를 달았다. 수록 항목은 C.1 element-wise conditional affine(논문 식 14), C.2 SITA와 row diagonal dominance(식 8–10), C.3 Shiesh(식 12–13), C.4 conditional triangular flow(식 15), C.5 log-likelihood의 분해와 flow density(식 3), C.6 generative order(state → treatment → 임상 변수, 부록 B.2), C.7 첫 state 제약, C.8 treatment 지정, C.9 conditional Flow Matching과 classifier-free guidance, C.10 classifier guidance, C.11 state-constrained conditioning, C.12 grid 생성과 실제 ABG 시각 판정, C.13 treatment를 지정한 생성이다.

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
