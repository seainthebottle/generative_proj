<!--
작성 메모(렌더링되지 않음, 2026-11-28 FM 중심 재구성):
- 본문(1–4장)은 A4 3장 이내. 방법 세부는 부록 A, 세부 결과는 부록 B.
- 굵은 글씨는 가장 중요한 문장에만, 합쳐 5줄 이내(과제 조건). 지금 1장 1줄, 3장(목표 2·3·4) 3줄.
- 구도: 서론(배경 → 목표 네 가지) → 목표별 최종 결과와 그 이유. 최종 모델(FM) 기준으로만 쓰고, 개발 과정의 이력(앞선 구성과의
  비교, 시행착오)은 쓰지 않는다. NF는 목표 1·2의 비교 대상으로만 나온다.
- 독자는 프로젝트 이력을 모른다: 내부 버전 이름·실행 이름·파일 경로·내부 용어를 본문에 쓰지 않는다.
- 주요 용어(임상·인과추론·ML)는 한국어로 옮기지 않고 영어로 쓴다(extubation, counterfactual, treatment, conditioning 등).
- 최종 FM은 GP base noise에 변수 간 상관(linear model of coregionalization)을 넣은 구성. 상태·처치 사슬은 검증 손실 최저 epoch,
  흐름은 cosine 학습률 60 epoch의 마지막 가중치(두 성분은 매개변수를 공유하지 않음). 목표 1의 NF 비교와 목표 2·3·4는 전체
  validation(extubation 302건, 유지 4,301건, 사례당 표본 100개), 목표 1의 LOCF 비교는 test split 결과(2026-11-29).
-->

# VentFlow: 불규칙·희소한 ICU 자료에서 Flow Matching으로 중환자 인공호흡기 발관 후 예측 경과 생성

## 1. 서론

Intensive care unit(ICU)에서 invasive mechanical ventilation을 언제 끝낼지(extubation) 결정하는 것은 매우 까다로운 결정에 속한다. Extubation이 너무 이르면 재삽관 위험이 커지고, 너무 늦으면 호흡기계 합병증과 재원 기간이 늘어난다. 특히 extubation 뒤 소수의 환자에게서 짧은 시간에 활력 징후가 크게 나빠지는 급변이 일어나며, 의료진이 알고 싶은 것은 평균적인 경과보다 이런 급변의 가능성이다. 한 환자에게서는 두 선택 중 하나의 경과만 관찰되므로, 두 선택의 결과를 비교하려면 observational data로 counterfactual을 추정해야 한다. 그 고전적인 방법이 g-computation(Robins, 1986)이며, conditional generative model을 outcome model로 쓰면 경과 전체의 분포를 시나리오로 생성할 수 있다. 다만 ICU 자료는 변수마다 측정 시각과 빈도가 제각각이어서 일반적인 시계열 모델을 그대로 적용하기 어렵다.

이 실험은 irregularly sampled time series를 위한 conditional normalizing flow(NF)인 ProFITi(Yalavarthi et al., 2025)의 조건 encoder를 바탕으로, 그 NF 생성기 대신 Flow Matching(FM; Lipman et al., 2023) 생성기를 새로 만들어 네 가지 목표를 검증했다. 첫째, 변수마다 측정 시각과 빈도가 다른 자료에서 향후 24시간의 연속 임상 변수를, 마지막 관측값을 이어 쓰는 LOCF·확률적 LOCF와 같은 encoder를 쓰는 NF보다 낮은 CRPS로 생성한다. 둘째, extubation 뒤 급변 경로를 실제 빈도로 생성하고 실제 급변 환자를 NF만큼 가려낸다. 셋째, decision point의 0.24%에 불과한 extubation 결정을 조건으로 거는 방법(direct conditioning, classifier guidance, state-constrained conditioning)을 비교해, extubation 뒤 respiratory support state를 관측 비율 baseline보다 정확하게 생성하는 방법을 찾는다. 넷째, g-computation으로 결정이나 treatment를 바꾼 counterfactual 경과를 얻는다.

결론부터 말하면 **FM은 NF보다 정확하면서 extubation 뒤 급변을 실제 빈도로 재현했지만, g-computation을 통한 counterfactual 시나리오는 목표에 이르지 못했다.**

## 2. 이론과 방법

본 실험은 Medical Information Mart for Intensive Care IV(MIMIC-IV) v3.1의 invasive mechanical ventilation 환자 7,366명에서 추출한 decision point(extubation 여부를 판단하는 시점) 777,145건(이 중 extubation 1,846건)을 사용했다(부록 A.1). 모델은 결정 시점 $t_0$ 이전 48시간의 이력 $H$와 결정 $a$(0: 발관, 1: 유지)를 받아 이후 24시간의 경과 $Y$를 생성한다. $Y$는 시간별 respiratory support state $S$, 시간별 treatment $T$(sedative·vasopressor 투여 여부), 연속 임상 변수 12종 $Y_{\text{cont}}$로 이루어진다. 모델은 $p(Y \mid H, a) = p(S \mid H, a)\,p(T \mid S, H, a)\,p(Y_{\text{cont}} \mid S, T, H, a)$로 나누어, $S$와 $T$는 시간별 autoregressive categorical model로, $Y_{\text{cont}}$는 FM으로 생성한다. FM은 Gaussian noise를 데이터 쪽으로 옮기는 속도(velocity field)를 regression loss로 학습하고, 생성할 때 이 속도를 따라 noise를 적분한다. 실제 측정 시각을 '시각–변수' 쌍(query)으로 주면 '언제 무엇을 쟀는가'라는 미래 정보가 새어 들어가므로(예: FiO₂ 기록은 산소 치료 중임을 알려 준다), 생성과 평가는 모두 1시간 간격의 grid에서 수행했다.

목표 1의 연속 임상 변수를 생성하기 위해 FM 생성기를 이 자료에 맞게 설계했다(부록 A.4). 첫째, 각 값의 평균 수준은 다른 query를 보지 않고 정하고, 다른 query는 값들이 함께 오르내리는 정도를 정할 때만 참고한다. 학습 자료에서는 상태가 나쁜 환자일수록 자주 검사하므로, 다른 query를 보고 평균 수준까지 정하게 하면 1시간마다 값을 생성하는 grid에서는 모든 환자를 자주 검사받는 중증 환자로 보고 값을 나쁜 쪽으로 치우치게 생성하기 때문이다. 둘째, FM이 생성을 시작하는 무작위 값(noise)을 각 변수의 마지막 관측값 주변에서 뽑는다. 출발점이 실제 값에 가까워 가까운 시점의 오차가 줄어든다. 정확도는 continuous ranked probability score(CRPS)로 재고, last observation carried forward(LOCF), 확률적 LOCF(마지막 값에 경과 시간별 잔차 분포를 더한 것), 같은 encoder 위의 NF와 비교했다.

목표 2의 급변을 재현하기 위한 설계는 다음과 같다. 셋째, 이 출발 noise를 시각마다 따로 뽑지 않고, 가까운 시각끼리, 그리고 pH와 PaCO₂처럼 함께 움직이는 변수끼리 비슷하게 흔들리도록 상관을 주어 뽑는다(Gaussian process, GP). 시각마다 따로 뽑으면 생성 경로가 시간마다 제각각 흔들려, 몇 시간에 걸쳐 한 방향으로 나빠지는 급변 경로나 두 변수가 함께 기준을 넘는 event가 드물게 생성되기 때문이다. 이 상관은 query의 시각과 변수만으로 정해지므로, 실제 측정 시각으로 학습하고 grid로 생성해도 같은 규칙이 적용된다(부록 A.4). 급변은 HR·MAP·RR·SpO₂의 $t_0$ 전후 6시간 평균·변동 변화를 유지 사례 분포로 표준화한 점수로 정의하고, 유지 사례 95백분위를 넘는 경로의 비율(급변 경로 비율)과, 그 비율로 실제 급변 환자를 가르는 AUROC로 평가했다. Respiratory failure 같은 주요 event는 예측 발생 비율을 실제와 비교했다.

목표 3의 결정별 시나리오는 결정 $a$를 조건으로 한 분포 $p(Y \mid H, a)$에서 생성해야 얻는다. 결정을 조건으로 거는 방법은 세 가지를 비교했다. Direct conditioning은 학습 단계부터 $a$를 입력에 넣는다. Classifier guidance와 state-constrained conditioning은 결정 없이 학습한 $p(Y \mid H)$에서 생성한 뒤, 각각 생성 경로로 결정을 맞히는 classifier의 확률로 표본을 다시 뽑거나 첫 시각의 state를 결정에 맞는 값으로 제한한다. 이 문제에서는 결정이 첫 시각의 state로 정해지므로 classifier guidance는 이론상 첫 시각 state가 결정과 맞지 않는 표본을 버리는 것과 같다. 같은 이유로, 결정 없이 학습할 때 드문 extubation 사례에 손실 가중을 주어도 결정별 경과는 바뀌지 않으므로 이 설정도 함께 비교했다. 가중치 $w > 1$인 classifier-free guidance는 결정의 효과를 과장한 분포여서 쓰지 않았다(부록 A.5). 생성한 state는 평균 state 비율 baseline 대비 Brier score 개선율(state skill, 0보다 크면 baseline보다 나음)로 평가했다.

목표 4에서는 이렇게 생성한 시나리오를 counterfactual로 해석할 수 있는지를 따졌다. 결정을 $a$로 정했다면 나타났을 경과를 $Y(a)$라 하자. g-computation은 실제로 내려진 결정의 경과가 곧 관찰된 경과이고(consistency), 어떤 이력에서든 두 결정이 모두 일어날 수 있으며(positivity), 결정과 경과에 함께 영향을 주는 요인이 모두 이력에 들어 있다는(conditional exchangeability) 가정에 기댄다. 이때 $p(Y(a) \mid H) = p(Y \mid H, a)$이므로, 같은 이력에 두 결정을 각각 넣어 생성한 경과가 곧 counterfactual 시나리오가 된다(부록 A.6). 시간별 treatment는 같은 난수를 고정한 채 treatment만 바꿔 생성해 비교했다(부록 A.7).

모든 평가는 실제로 내려진 결정을 조건으로 사례당 표본 100개를 생성해 수행했고, 모델과 설정은 validation split에서, 최종 성능은 test split에서 쟀다(부록 A.8).

## 3. 결과와 해석

아래 표는 네 목표의 결과를 요약한 것이다. 목표 1의 LOCF·확률적 LOCF 비교는 test split, 나머지는 validation split의 결과이며, 세부 결과는 부록 B에 있다.

| 목표 | 판정 | 핵심 수치 | 해석 |
|---|---|---|---|
| 1. 연속 임상 변수의 생성 정확도 | 성립 | Test CRPS가 LOCF의 0.67배, 확률적 LOCF의 0.85배(예외는 FiO₂ 12–24시간, 1.02배로 차이 없음). NF의 0.95배(12–24시간 0.92배) | Query별 중심이 측정 패턴에 의한 치우침을 막아 분포의 중심이 실제에 가까움(12–24시간 PaCO₂ bias −0.28 mmHg, NF −1.36 mmHg) |
| 2. Extubation 뒤 급변의 재현 | 대부분 성립 | 급변 경로 비율 11.0%(NF 12.6%, 실제 12.3%), 같은 시각 pH–PaCO₂ 상관 −0.33(실제 −0.39). 급변 판별 AUROC는 extubation 0.74(NF 0.77), 유지 0.79(NF 0.77) | 급변의 상당 부분은 이력으로 예측되지 않음. 생성한 SpO₂의 1시간 변화량이 실제보다 커서(SD 1.11배) SpO₂ 저산소를 과대 생성 |
| 3. 희소한 결정의 conditioning | 성립 | Extubation 직후 1시간 state skill(방법 비교용 짧은 학습): direct conditioning 0.16, extubation 가중 학습 뒤 state-constrained 0.07·classifier guidance 0.05 | 결정 없이 학습한 모델은 드문 extubation 경과를 덜 배움. 가중 학습으로 대부분 회복되나 direct conditioning이 가장 정확 |
| 4. g-computation | 실패 | 유지 사례의 72%에서 이력으로 추정한 extubation 확률 < 0.05. Vasopressor 중단 시 12–24시간 MAP +1.5 mmHg, lactate −0.08 mmol/L | 비슷한 이력의 extubation 사례가 드묾(positivity 위반). Treatment를 임상 변수보다 먼저 생성해, "vasopressor 중단"이 "이미 안정된 환자"라는 단서로 작동 |

목표 1에서 FM은 test split에서 LOCF보다 CRPS가 33%, 확률적 LOCF보다 15% 낮았다(95% CI 0.665–0.679, 0.845–0.861). 12개 변수 모두 LOCF보다 나았고, 확률적 LOCF보다는 FiO₂의 12–24시간(1.02배)을 뺀 모든 변수·시간 구간에서 나았다. 같은 encoder를 쓰는 NF와 비교하면 CRPS가 5% 낮았고, 예측 시점이 멀수록 격차가 커졌다(0–1시간 0.98배, 12–24시간 0.92배). 특히 SpO₂·lactate·pH·FiO₂의 12–24시간 CRPS가 NF의 0.80–0.87배였고, 생성 분포의 중심도 실제에 가까웠다(12–24시간 PaCO₂ bias −0.28 mmHg, NF −1.36 mmHg).

목표 2에서 FM은 extubation 뒤 급변 경로를 실제와 비슷한 빈도로 생성했고(11.0%, 실제 12.3%), 1시간 lag 상관(HR 0.88, 실제 0.88)과 같은 시각 pH–PaCO₂ 상관(−0.33, 실제 −0.39)도 실제에 가까웠다. Respiratory failure(12.0%, 실제 10.8%)와 tachypnea(4.2%, 실제 4.1%)도 실제 빈도에 가깝게 생성했다. 급변 환자를 가르는 AUROC는 extubation에서 NF보다 0.03 낮았고(302건에서 표준오차보다 작은 차이) 유지 사례에서는 0.02 높았다. 두 모델 모두 이력만으로 급변의 크기를 예측하는 상한(rank correlation 0.40–0.45) 근처에 있어, 누가 급변할지는 이력만으로 부분적으로만 예측되었다. 다만 FM이 생성한 SpO₂는 1시간 변화량의 SD가 실제의 1.11배로 커서, SpO₂ 저산소를 실제의 2.7배로 생성했다. 결국 **FM은 NF보다 정확하면서 급변을 대등하게 재현했다.**

목표 3에서는 extubation이 decision point의 0.24%에 불과하다는 점이 걸림돌이었다. 결정 없이 학습한 모델은 extubation 환자의 경과도 유지 쪽으로 생성했고, 생성 뒤에 결정을 거는 두 방법은 첫 시각의 state만 바로잡을 뿐 관측 비율 baseline에도 못 미쳤다(extubation 0–1시간 state skill −0.21, −0.24). Classifier guidance가 보인 개선도 대부분 첫 시각 state가 결정과 맞지 않는 표본을 버린 효과여서, 그 filtering만 정확히 수행한 state-constrained conditioning보다도 낮았다. 결정은 첫 시각 state로 정해지므로, 발관 여부 결정 없이 학습할 때 extubation 사례에 가중을 주어도 결정별 경과는 바뀌지 않는다. 이렇게 학습하자 두 방법 모두 baseline을 넘었고(0.07, 0.05), 12–24시간에서는 state-constrained conditioning이 direct conditioning과 같아졌다(0.072, 0.073). **사후 conditioning의 실패는 방법이 아니라 드문 extubation 경과를 덜 배운 탓이었고, 가장 정확한 방법은 direct conditioning이었다.** 최종 모델(direct conditioning)의 reintubation 비율은 9.1%로 실제(10.6%)에 가까웠다.

목표 4는 결정과 treatment 양쪽에서 실패했다. 먼저 유지 사례 대부분은 extubation이 사실상 일어나지 않는 이력을 가지고 있어서, 이들에게 extubation을 대입한 시나리오는 자료에 근거가 없는 extrapolation이 되었다. 다음으로 treatment를 바꾸어 생성하자, sedative 중단은 RASS +0.24, HR +3.4처럼 임상적으로 그럴듯한 방향을 보였지만 vasopressor 중단에서는 MAP가 오히려 1.5 mmHg 오르고 lactate가 내려갔다. 모델이 treatment를 먼저 정한 뒤 같은 시각의 임상 변수를 생성하기 때문에, 예컨대 "vasopressor 중단"은 약을 끊는 행위가 아니라 "이미 안정된 환자"라는 증거로 작동한다. 결국 **treatment를 지정해 생성한 경과는 causal intervention이 아니라 관찰된 treatment에 대한 단순 conditioning이었다.**

## 4. 결론과 한계

이 실험은 ProFITi의 조건 encoder 위에 새로 만든 FM 생성기를 두고, 시간별 state·treatment model과 direct conditioning을 결합해 extubation 뒤 24시간 경과를 생성했다. FM은 불규칙·희소한 자료에서 연속 임상 변수를 LOCF·확률적 LOCF와 NF보다 정확하게 생성했고(test CRPS 0.67배·0.85배, NF 대비 0.95배), extubation 뒤 급변 경로를 실제와 비슷한 빈도로 생성하며 급변 환자를 NF와 대등하게 가려냈다. 드문 결정은 학습 단계부터 조건으로 넣는 direct conditioning이 가장 정확했고, 생성 뒤에 결정을 거는 방법은 드문 extubation 사례에 가중을 주어 학습해야 baseline을 넘었다. 그러나 생성한 시나리오를 counterfactual로 해석할 근거는 얻지 못했다. 유지 사례 대부분은 비슷한 이력의 extubation 사례가 없었고, treatment를 지정한 생성은 관찰된 연관성을 재현할 뿐이었다. 따라서 이 모델은 실제로 내려진 결정 아래의 경과와 급변 가능성을 예측하는 데에는 쓸 수 있지만, 두 결정의 효과를 비교하는 도구로 쓰기는 아직 이르다.

이 실험에는 한계도 있다. Extubation 사례가 적고(validation 302건), 모든 비교를 학습 seed 하나로만 수행했으며, LOCF와 NF 외의 생성 모델과는 비교하지 않았다(부록 B.5). FM이 생성한 MAP·SpO₂는 1시간 변화량의 SD가 실제의 1.21배·1.11배로 커서 SpO₂ 저산소를 과대 생성했다. 또한 treatment의 intervention 효과를 추정하려면 상태와 treatment를 시각마다 번갈아 생성하는 sequential 구조가 필요하다.

---

## 부록 A. 이론과 방법 세부

이 장은 본문 2장의 이론과 방법을 상세히 서술한다. 이 부록은 counterfactual에 관한 표기와 가정을 Wu et al. (2024)에서, ProFITi의 표기와 식 번호를 Yalavarthi et al. (2025)에서 가져온다. 다만 ProFITi가 $f$를 flow의 변환을 가리키는 데 쓰므로, 이 부록은 확률밀도를 모두 $p$로 적는다.

### A.1 자료

실험에는 MIMIC-IV v3.1(Johnson et al.)의 invasive mechanical ventilation 환자 7,366명(train 5,156명, validation 1,105명, test 1,105명)에서 추출한 decision point 777,145건(이 중 extubation 1,846건)을 사용했다. 각 decision point에서 모델이 생성할 향후 24시간 경과 $Y$는 연속 임상 변수 12종의 불규칙 측정, 시간별 respiratory support state $S_h$(room air, low-flow oxygen, high-flow nasal cannula(HFNC), noninvasive ventilation(NIV), invasive ventilation, death), 시간별 treatment $T_h$(sedative 지속 주입 및 vasopressor on/off)로 구성된다. 연속 임상 변수 12종은 vital sign 5종(heart rate(HR), mean arterial pressure(MAP), respiratory rate(RR), pulse oximetry로 잰 oxygen saturation(SpO₂), body temperature), 의료진이 조절하는 산소 설정값인 fraction of inspired oxygen(FiO₂), arterial blood gas(ABG) 검사값 4종(arterial partial pressure of oxygen(PaO₂), PaCO₂, pH, lactate), 그리고 의식·진정 척도 2종(Glasgow Coma Scale의 motor score(GCS motor, 1–6), Richmond Agitation-Sedation Scale(RASS, −5–+4))이다.

### A.2 전체 모델 구성

모델은 invasive mechanical ventilation을 받는 ICU 환자의 decision 시점 $t_0$ 이전 48시간 이력을 받아 이후 24시간의 경과를 생성하며, 같은 이력에 유지와 extubation 두 결정을 각각 넣어 두 시나리오를 만든다. A.1의 $Y$를 이루는 세 요소는 성격이 서로 다르다. $S$와 $T$는 매시간 하나의 범주를 갖는 이산 변수인 반면, $Y_{\text{cont}}$는 변수마다 측정 시각과 빈도가 다른 불규칙한 연속값이다. 그래서 $Y$의 분포를 세 개의 조건부 분포로 나누고 각각을 다른 생성기로 학습했다.

$$p(Y \mid H, a) = p(S \mid H, a)\,p(T \mid S, H, a)\,p(Y_{\text{cont}} \mid S, T, H, a)$$

첫째 항과 둘째 항은 각각 24시간의 respiratory support state 경로와 시간별 treatment를 한 시각씩 차례로 뽑는 autoregressive categorical model이다. 셋째 항은 state와 treatment 경로가 정해진 뒤 24시간의 연속 임상 변수를 함께 생성하는 FM 생성기(A.4)이다. 비교 모델(NF)은 같은 자리에 A.3에서 수정한 ProFITi의 flow를 쓰며, 조건 encoder와 앞의 두 항은 같다. 따라서 시나리오는 state → treatment → 연속 임상 변수의 순서로 생성되며, B.4에서 다루는 treatment 지정 생성의 한계는 이 순서에서 비롯된다.

연속 임상 변수를 생성할 시각은 1시간 간격의 grid로 고정했다. 미래의 측정 시각은 그 자체로 정보를 담고 있어서, 예를 들어 FiO₂가 기록되었다는 사실만으로도 환자가 산소 치료 중임을 알 수 있다. 실제 측정 시각을 query로 주면 이런 미래 정보가 모델에 누출(leakage)되므로, 시나리오 생성과 평가를 모두 1시간 grid 위에서 수행했다.

### A.3 ProFITi: conditional normalizing flow와 그 수정

#### A.3.1 문제 설정

ProFITi(Yalavarthi et al., 2025)는 irregularly sampled multivariate time series(IMTS)의 미래 값을 확률분포로 예측하는 모델이다. 이 모델은 ICU 자료처럼 변수마다 측정 시각이 다르고 결측이 많은 시계열을 일정한 간격으로 맞추지 않고 그대로 다룬다.

ProFITi는 과거 관측을 시각, 변수, 값의 세 요소로 이루어진 sequence $x^{\text{OBS}} = ((t_i^{\text{OBS}}, c_i^{\text{OBS}}, o_i^{\text{OBS}}))_{i=1:I}$로 나타낸다. 이 sequence는 측정되지 않은 값을 아예 담지 않으므로, 모델은 결측을 보간할 필요가 없다. 예측할 대상은 시각과 변수만 지정한 query $x^{\text{QRY}} = ((t_k^{\text{QRY}}, c_k^{\text{QRY}}))_{k=1:K}$로 주어진다. 논문은 $k$번째 query에 대한 값 $y_k$를 모은 $y \in \mathbb{R}^K$를 answer라 부른다.

ProFITi의 목표는 query 수로 정규화한 joint negative log-likelihood(njNLL)를 최소화하는 conditional density model $\hat p$를 찾는 것이다.

$$
\ell_{\text{njNLL}}(\hat p; p) := -\mathbb{E}_{(x^{\text{OBS}}, x^{\text{QRY}}, y)\sim p}\ \frac{1}{|y|}\log \hat p(y \mid x^{\text{OBS}}, x^{\text{QRY}}) \qquad (1)
$$

논문은 이 모델이 갖추어야 할 조건으로 세 가지를 든다. 첫째, 모델은 과거 관측과 query에 대한 conditional density를 내야 한다. 둘째, 모델은 query 수 $K$가 사례마다 달라도 다룰 수 있어야 한다. 셋째, query의 순서를 바꾸면 모델의 출력도 같은 순서로 바뀌고 density 값은 변하지 않아야 한다(permutation invariance, 식 2).

VentFlow에서 $x^{\text{OBS}}$는 결정 직전 48시간 이력 $H$이고, 결정 $a$($0$은 extubation, $1$은 유지)와 생성된 state·treatment 경로가 여기에 조건으로 더해진다.

#### A.3.2 Normalizing flow

Normalizing flow는 간단한 base distribution $p_Z(z) := \mathcal{N}(z; 0_K, I_{K\times K})$를 invertible하고 미분 가능한 변환 $f(z; \theta): \mathbb{R}^K \to \mathbb{R}^K$로 옮겨 복잡한 분포를 만드는 density model이다. 변환이 invertible하므로, 모델은 어떤 $y$의 density든 change-of-variables 공식으로 정확히 계산할 수 있다.

$$
\hat p(y; \theta) := p_Z\big(f^{-1}(y; \theta)\big)\,\left|\det\left(\frac{\partial f^{-1}(y; \theta)}{\partial y}\right)\right| \qquad (3)
$$

이 식은 적분하면 1이 되는 proper density이므로, 모델은 negative log-likelihood를 gradient descent로 직접 최소화해 학습할 수 있다. 조건 $x$를 반영하려면 변환이 $f(z; x, \theta)$처럼 $x$에 의존하면서, 모든 $x$와 $\theta$에서 $z$에 대해 invertible하면 된다. 생성할 때 모델은 $z \sim p_Z$를 뽑아 $f$를 적용한다.

#### A.3.3 ProFITi의 변환

ProFITi는 먼저 encoder GraFITi로 각 query와 과거 관측을 embedding $x_1, \ldots, x_K$로 바꾼다(식 16). 그리고 이 embedding을 조건으로 하는 다음 세 층을 하나의 block으로 묶고, 이 block을 여러 개 쌓아 $f^{-1}$을 만든다.

**SITA(sorted invertible triangular attention, 식 8–10).** SITA는 query 사이의 상관관계를 표현하는 층이다. 일반적인 attention 행렬은 dense해서 inverse를 구하는 데 $O(K^3)$이 들므로, SITA는 lower-triangular 행렬을 쓴다. 그런데 단순히 위쪽 절반을 가리면 query 순서에 따라 결과가 달라져 permutation invariance가 깨진다. 그래서 SITA는 query를 시각, 그다음 변수 순으로 정렬한 뒤 적용하고, 결과를 원래 순서로 되돌린다.

$$
\pi := \operatorname{argsort}(x_1 S, \ldots, x_K S), \qquad
A^{\text{tri}}(X) := \text{softplus-diag}\big(\text{lower-triang}(A(X, X))\big) + \epsilon I, \qquad
\text{SITA}(Z, X) := \big(A^{\text{tri}}(X^{\pi}) \cdot Z^{\pi}\big)^{\pi^{-1}}
$$

Triangular 행렬의 determinant는 대각 원소의 곱이므로 $O(K)$에, inverse는 전진 대입으로 $O(K^2)$에 계산된다. Triangular 구조로 제한해도 표현력은 줄지 않는다. Knothe–Rosenblatt rearrangement(Villani, 2009)에 따르면 triangular Jacobian을 갖는 변환만으로도 임의의 두 분포를 서로 옮길 수 있기 때문이다.

부록 A.3의 ProFITi 수정 중 하나는 이 행렬에 $\sum_{j<k} |A^{\text{tri}}_{kj}| < 0.9\,A^{\text{tri}}_{kk}$라는 row diagonal dominance 제약을 더한 것이다. 이 제약이 없을 때, 학습 때보다 긴 query 목록(1시간 grid의 $K = 336$)으로 생성하면 inverse가 수치적으로 발산했다.

**Shiesh(식 12).** Shiesh는 분포를 비선형으로 휘게 하는 activation이다. Normalizing flow에 쓰는 activation은 invertible하고, 실수 전체를 덮으며, gradient가 0이 되는 곳이 없어야 한다. Shiesh는 이 조건을 모두 만족하며, inverse와 미분도 닫힌 형태로 주어진다. 이 실험은 논문 실험과 같이 $b = 1$로 고정했다.

$$
\text{Shiesh}(u; b) := \frac{1}{b}\sinh^{-1}\big(e^{b}\sinh(b\,u)\big)
$$

**EL(elementwise linear transformation, 식 14).** EL은 조건에 따라 각 값을 늘이고 옮기는 층이다. 앞의 두 층은 분포의 중심을 옮기지 못하므로 ProFITi는 이 층을 더한다. Scale을 내는 $\text{NN}^{\text{sca}}$는 $\exp(\tanh(\cdot))$ 형태의 출력을 가져 항상 양수이고 유계이므로, 이 층의 inverse는 항상 존재한다.

$$
\text{EL}(y_k; x_k) := y_k \cdot \text{NN}^{\text{sca}}(x_k) + \text{NN}^{\text{trs}}(x_k)
$$

세 층을 합친 block은 $\text{profiti-block}(y; x) := \text{Shiesh}(\text{EL}(\text{SITA}(y; x); x))$이다(식 15). ProFITi는 식 3을 식 1에 대입한 njNLL(식 17)을 최소화해 학습한다.

#### A.3.4 ProFITi의 수정

조건 encoder와 비교 모델(NF)은 원래의 ProFITi를 아래 표와 같이 수정한 것이다.

| ProFITi에서 수정한 부분 | 이유 |
|---|---|
| Respiratory support state·death를 flow 밖의 autoregressive categorical model로 분리 | 이산 state를 숫자로 두고 균일 잡음을 더해(dequantization) 연속값으로 생성하면, 생성값이 반올림 경계를 넘어 엉뚱한 category로 나옴 |
| Query 간 self-attention 제거 | 측정 빈도 패턴("자주 재는 환자 = 중증")을 학습해 grid 생성 결과가 중증 쪽으로 치우침 |
| Sorted invertible triangular attention(SITA)의 off-diagonal 항을 row diagonal dominance($\sum_{j<k} \lvert A^{\text{tri}}_{kj}\rvert < 0.9\,A^{\text{tri}}_{kk}$)로 제한(NF만) | 학습 때보다 많은 query(1시간 grid의 $K = 336$개)를 한꺼번에 생성할 때 역변환 값이 수치적으로 폭주함 |
| 결정 $a$와 시간별 treatment model 추가 | 기존 구조에는 counterfactual 조건을 넣을 경로가 없음 |

### A.4 FM 생성기

Flow Matching(FM; Lipman et al., 2023)도 noise를 데이터로 옮기는 생성 모델이지만, 변환 $f$를 직접 정의하지 않는다. 대신 FM은 noise에서 데이터로 흘러가는 velocity field를 학습하고, 생성할 때 그 흐름을 따라간다.

FM의 학습 방식은 다음과 같다. FM은 noise $z \sim p_Z$와 answer $y$를 직선 $y_\tau = (1-\tau)z + \tau y$로 잇고, 이 직선 위의 한 점 $y_\tau$에서 신경망 $v_\theta$가 직선의 속도 $u = y - z$를 맞히게 한다. $v_\theta$는 ProFITi와 같은 조건 embedding $x$를 입력으로 받는다. 손실 함수는 다음의 regression loss(conditional flow matching, CFM loss)이다.

$$
\ell_{\text{CFM}}(\theta) := \mathbb{E}_{\tau\sim U[0,1],\ z\sim p_Z,\ (x, y)\sim p}\ \sum_{k=1}^{K}\big(v_\theta(y_\tau, \tau; x)_k - u_k\big)^2 .
$$

생성할 때 모델은 $z$에서 출발해 미분방정식 $dy/d\tau = v_\theta(y, \tau; x)$를 $\tau = 0$부터 1까지 midpoint method(16단계)로 numerical integration한다.

FM은 신경망이 invertible할 필요가 없어 구조를 자유롭게 고를 수 있다. 그 대신 FM은 식 3과 같은 exact likelihood를 계산해 최적화하지 않는다. 같은 $(x, y_\tau, \tau)$에서도 데이터마다 정답 속도가 다르므로, CFM loss는 아무리 학습해도 0이 되지 않고 데이터에 내재된 noise의 분산만큼 남는다. 그래서 생성 분포의 중심이 조금 어긋나는 systematic bias는 loss 전체에서 차지하는 비중이 작고, velocity field의 구조가 중심을 옮기는 정보(예: 측정 패턴)를 쓸 수 있으면 그 치우침이 잘 바로잡히지 않는다. VentFlow FM 생성기의 세 구성 요소와 그 이유는 다음 표와 같고, 각각의 이론적 근거는 A.4.1–A.4.3에서 설명한다.

| 구성 요소 | 내용 | 이유 |
|---|---|---|
| Query별 중심과 잔차 mixing | Velocity를 query별 pointwise 네트워크(분포의 중심)와, 잔차 $y_{\tau,j} - \tau\, m(h_j)$에 거는 유계 선형 mixing(query 사이 상관)의 합으로 둔다. $m$은 $h_j$만 보는 평균 head | Query끼리 직접 참조하면 측정 패턴이 분포의 중심을 옮긴다. 측정 패턴을 mixing 계수에만 넣고 평균이 0인 잔차에 곱하면 중심은 옮기지 못한다 |
| 마지막 관측값 중심 | $z \sim \mathcal{N}(\mu, \Sigma)$, $\mu$는 각 query 변수의 마지막 관측값 | 운반 거리를 줄여 가까운 시점의 오차를 줄인다 |
| GP base noise | 변수 $w$마다 시간 커널 $K_w(\Delta t) = \rho_w + (1-\rho_w)\exp(-\lvert \Delta t\rvert/\ell_w)$의 독립 GP를 두고, 같은 시각의 변수 간 상관 행렬 $R$의 대칭 제곱근 $M = R^{1/2}$로 섞는다(linear model of coregionalization): $\mathrm{Cov}(z_k, z_j) = \sum_w M_{v_k w} M_{v_j w} K_w(t_k - t_j)$ | 독립 noise에서는 생성 경로가 시간마다 따로 흔들려 몇 시간에 걸친 일관된 변화(급변)가 드물고, 두 변수가 함께 기준을 넘어야 하는 event도 드물다. 같은 시각의 변수 간 상관은 정확히 $R$이고, 대각이 1이라 query별 분포는 그대로다 |

GP의 모수는 CFM loss가 정해 주지 않으므로 학습 전에 정해 고정했다. 평균 head로 계산한 train split의 조건부 잔차에서, 같은 변수 query 짝의 상관을 시간 차이 구간별로 모아 $\rho_w$(24시간 내내 함께 움직이는 성분의 비율)와 $\ell_w$(단기 변동의 기억 길이)를 짝 수 가중 최소제곱으로 맞췄다(예: HR $\rho = 0.23$, $\ell = 3.0$시간; temperature $\rho = 0.21$, $\ell = 5.0$시간). $R$은 같은 사례에서 0.5시간 안에 잰 서로 다른 변수 짝의 잔차 상관으로 정했다. 강한 짝은 pH–PaCO₂ −0.64, RASS–GCS motor +0.37, HR–temperature +0.29, pH–lactate −0.27, SpO₂–PaO₂ +0.27이었다. 변수 간 상관은 시간이 지나면 각 변수의 시간 커널을 따라 줄어든다(실제 pH–PaCO₂ 잔차 상관: 0시간 −0.64, 4.6시간 −0.30).

#### A.4.1 Query별 중심과 잔차 mixing

Query끼리 attention하는 velocity field에서는 query $k$의 속도가 다른 query의 존재, 곧 "무엇이 언제 측정되었는가"에 의존한다. 학습은 실제 측정 시각의 query로, 생성은 모든 변수를 매시간 묻는 grid로 하므로, 학습 자료의 "잦은 측정 = 중증" 패턴이 grid 생성에서 분포의 중심을 중증 쪽으로 옮긴다(A.3.3에서 NF의 query 간 self-attention을 뺀 이유와 같다).

수정한 velocity field는 다음과 같다.

$$
v_\theta(y_\tau, \tau; x)_k = g_\theta(y_{\tau,k}, \tau, x_k) + c_\theta(x_k, \tau)\sum_{j \ne k} \alpha_{kj}(x, \tau)\,\big(y_{\tau,j} - \tau\, m_\theta(x_j)\big).
$$

$g_\theta$는 query $k$ 자신의 값과 조건만 보는 pointwise 네트워크이고, $m_\theta(x_j)$는 $x_j$만 보고 $y_j$의 조건부 평균을 regression으로 배우는 평균 head다. 직선 경로에서 $\mathbb{E}[y_{\tau,j} \mid x] = \tau\,\mathbb{E}[y_j \mid x_j]$이므로(base noise의 평균이 0일 때), $m_\theta$가 조건부 평균을 맞히면 mixing 항이 곱해지는 잔차의 평균은 0이다. 측정 패턴은 mixing 계수 $\alpha_{kj}$에만 들어가므로 상관의 세기는 바꿀 수 있어도 분포의 중심은 옮기지 못한다. Mixing은 SITA처럼 $\sum_j \lvert\alpha_{kj}\rvert < 1$로 묶은 선형 결합이다. 목표 분포가 Gaussian이면 최적 velocity는 $y_\tau$에 대해 선형이므로, 선형 mixing으로도 원리상 상관을 표현할 수 있다.

#### A.4.2 마지막 관측값을 중심으로 한 base noise

Base noise를 $z \sim \mathcal{N}(\mu(x), \Sigma)$로 두고 $\mu$를 각 query 변수의 마지막 관측값으로 정하면, FM은 $y - \mu$를 학습하고 생성 뒤 $\mu$를 더하는 것과 같다. $\mu$는 이력에서만 정해지므로 조건의 일부로 볼 수 있고, 운반 거리가 짧아져 가까운 시점의 오차가 준다. Classifier-free guidance의 무조건 쪽에도 같은 $\mu$를 쓴다.

#### A.4.3 Gaussian process base noise

CFM의 학습 목적은 base 분포 $p_Z$가 표준 Gaussian이 아니어도 성립한다. 필요한 조건은 학습과 생성에서 같은 $p_Z$를 쓰고, $z$가 조건 $x$가 주어졌을 때 $y$와 독립이라는 것뿐이다. 그러면 $v_\theta$가 CFM loss를 최소화할 때 $z \sim p_Z(\cdot \mid x)$에서 출발한 흐름의 끝은 $p(y \mid x)$를 따른다. 이 실험은 같은 변수 $v$의 query끼리 공분산이

$$
\mathrm{Cov}(z_k, z_j) = \rho_v + (1 - \rho_v)\exp\!\big(-\lvert t_k - t_j\rvert/\ell_v\big)
$$

인 Gaussian process를 쓰고, 다른 변수끼리는 0, 대각은 1로 두었다. 상수 kernel과 지수 kernel의 합이라 양의 준정부호이고, 대각이 1이라 query 하나만 보면 표준 Gaussian과 같다. 이 공분산은 query의 시각과 변수로만 정해지고 $y$를 보지 않으므로 위의 독립 조건을 지킨다. 이 점이 batch 안에서 $y$를 보고 noise를 다시 짝짓는 minibatch optimal transport coupling과 다르다. 조건이 사례마다 다른 이 문제에서 그런 coupling은 조건부 noise 분포를 $\mathcal{N}(0, I)$에서 벗어나게 해 학습과 생성이 어긋난다.

Gaussian process는 marginalization에 대해 일관된다. Query 집합에 query를 더해도 기존 query들의 결합 분포는 그대로다. 따라서 질의가 수십 개인 실제 측정 시각에서 학습하고 수백 개인 grid에서 생성해도, 같은 두 query의 noise 상관은 같다. 반면 query 사이 상관을 velocity의 mixing만으로 만들면, 정규화된 mixing 계수가 query 수에 따라 달라져 이런 일관성이 보장되지 않는다.

Noise에 상관이 있으면 pointwise 네트워크 $g_\theta$만으로도 그 상관이 출력으로 대부분 전달된다. 그래서 상관을 mixing이 처음부터 만들 필요가 없고, mixing은 나머지만 보정한다. 부록 B.2.1에서 같은 변수의 1시간 lag 상관이 실제와 맞은 것은 이 때문이다. $\rho_v$와 $\ell_v$는 CFM loss가 정해 주지 못하므로(loss는 base 분포의 모수를 식별하지 않는다), 학습 전에 조건부 잔차의 상관에서 추정해 고정했다. 다만 생성 경로의 상관은 noise의 상관보다 작게 나오는 경향이 있어, 잔차 상관에 정확히 맞춘 모수가 생성 결과의 상관을 맞춰 주지는 않는다.

변수 사이의 상관은 linear model of coregionalization으로 넣는다. 변수 $w$마다 시간 커널 $K_w$를 갖는 서로 독립인 GP $\varepsilon_w$를 두고, 같은 시각의 변수 간 상관 행렬 $R$(대각 1, 양의 준정부호)의 대칭 제곱근 $M = R^{1/2}$로 섞어 $z_k = \sum_w M_{v_k w}\,\varepsilon_w(t_k)$로 둔다. 그러면

$$
\mathrm{Cov}(z_k, z_j) = \sum_w M_{v_k w} M_{v_j w}\, K_w(t_k - t_j)
$$

이다. $MM^\top = R$이므로 같은 시각의 변수 간 상관은 정확히 $R$이고, $M$의 행 노름이 1이라 대각은 1이다. 양의 준정부호 행렬 $m_w m_w^\top$과 $K_w$의 Schur 곱을 더한 것이라 공분산으로 유효하며, 각 $\varepsilon_w$가 GP이므로 주변화 일관성도 그대로다. $M$이 단위 행렬에 가까우면 같은 변수 안의 상관은 대체로 자기 커널 $K_v$를 따르고, 변수 간 상관은 시간이 지나면 섞인 커널들을 따라 줄어든다. $R = I$이면 변수 간 상관이 없는 위의 GP와 같다.

### A.5 결정을 conditioning하는 네 가지 방법

결정 $a$에 맞는 시나리오를 생성하려면 모델이 $p(Y \mid H, a)$에서 표본을 뽑아야 한다. 이 실험은 이를 위한 방법 네 가지를 비교했다.

**Direct conditioning.** Direct conditioning은 학습 단계부터 결정 $a$를 모델의 입력에 넣어 $p(Y \mid H, a)$를 직접 학습한다. g-computation의 식별 가정(A.6.2)이 성립하면 이 분포가 곧 counterfactual 경과의 분포 $p(Y(a) \mid H)$이다.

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

**결정별 가중 학습.** 결정이 첫 시각 state로 정해지므로, 결정 없이 학습할 때 결정 $a$의 사례에 손실 가중 $w_a$를 주면 모델이 배우는 분포는 $p_w(Y \mid H) \propto w_{a(Y)}\,p(Y \mid H)$이고, $p_w(Y \mid H, a) = p(Y \mid H, a)$이다. 가중은 $P\{A = a \mid H\}$만 바꾼다. 따라서 state-constrained conditioning은 가중 학습한 모델에서도 그대로 정확하고, classifier guidance는 실제 분포에서 학습한 classifier의 extubation odds에 가중비 $w_0 / w_1$을 곱해 보정하면 된다. 드문 extubation 사례에 가중을 주면 모델이 그 경과를 배우는 데 더 많은 학습 신호를 쓰게 된다.

이 관계는 classifier guidance의 성격도 드러낸다. 경과 $Y$가 주어지면 첫 시각 state가 정해지므로 결정 $a$도 이미 확정된다. 따라서 이론적으로 올바른 classifier는 indicator function $\mathbf{1}[S_1 \in \mathcal{S}_a]$ 그 자체다. 결국 classifier guidance는 state-constrained conditioning과 같은 분포를 겨냥하며, 별도로 학습한 classifier는 근사 오차만 더할 뿐이다.

**Classifier-free guidance(CFG; Ho & Salimans, 2022).** CFG는 학습할 때 확률 0.1로 조건 $c$(결정 $a$와, 생성된 state·treatment 경로)를 가려, 조건이 있는 모델과 없는 모델을 하나의 신경망으로 함께 학습한다. 생성할 때 CFG는 A.4의 FM이 학습하는 velocity field에서 조건부 velocity $v_c$와 조건 없는 velocity $v_\varnothing$를 $v_\varnothing + w\,(v_c - v_\varnothing)$으로 섞어 적분한다. 이 결합은 대략 다음 분포에서 표본을 뽑는 것에 해당한다.

$$
p(Y \mid H, c)^w\, p(Y \mid H)^{1-w} = p(Y \mid H, c)\left[\frac{p(c \mid H, Y)}{p(c \mid H)}\right]^{w-1}
$$

$w = 1$인 CFG는 direct conditioning과 같다. 그러나 $w > 1$이면 CFG의 표본 분포는 조건의 영향을 인위적으로 키운 분포가 되므로, g-computation이 요구하는 $p(Y(a) \mid H)$가 아니다. 이 분포는 폭도 좁아져 calibration을 해친다. 참고로 Wu et al. (2024)은 같은 결합을 $(w+1)\,\epsilon_\theta(\cdot, a) - w\,\epsilon_\theta(\cdot)$로 적으므로, 그 표기의 $w+1$이 이 부록의 $w$에 해당한다.

### A.6 한 시점의 결정에 대한 g-computation

#### A.6.1 질문과 표기

VentFlow가 답하려는 질문은 두 가지다. 첫째, 같은 이력을 가진 환자에게 지금 extubation을 할 때와 invasive ventilation을 유지할 때 이후 24시간의 경과는 어떻게 다른가? 둘째, 이후 24시간 동안 sedative나 vasopressor를 다르게 투여하면 경과는 어떻게 달라지는가? 첫째 질문은 한 시점에 한 번 내리는 결정에 관한 것이고, 둘째 질문은 시간마다 반복되는 treatment에 관한 것이다. 이 절(A.6)은 첫째 질문을, A.7은 둘째 질문을 다룬다.

두 질문에 답하는 방식은 같다. VentFlow는 환자의 이력을 그대로 두고 결정이나 treatment만 바꾼 뒤, 모델이 생성한 경과를 비교한다. Wang et al. (2026)도 clinical world model을 이용한 counterfactual simulation을 이렇게 정의한다.

결정 직전 48시간의 이력을 $H$, 실제로 내려진 결정을 $A \in \{0, 1\}$($0$은 extubation, $1$은 유지), 이후 24시간의 경과를 $Y$라 하자. 그리고 결정을 $A = a$로 정했다면 관찰되었을 경과를 $Y(a)$라 하자. 환자마다 $Y(0)$과 $Y(1)$이 모두 정의되지만, 실제로 관찰되는 경과는 내려진 결정의 경과 하나뿐이다. 이 실험은 내려지지 않은 결정의 경과를 counterfactual이라 부른다.

여기서 $A = 1$은 결정 시점에 invasive ventilation을 유지한다는 뜻일 뿐, 이후 24시간 내내 유지한다는 뜻은 아니다. 24시간 동안 계속 유지하도록 정하는 것은 별개의 intervention이다.

#### A.6.2 식별 가정

우리가 알고 싶은 것은 $Y(a)$의 분포다. 그러나 이 분포는 실제로 $A = a$였던 환자들의 경과 분포 $p(y \mid h, a)$와 일반적으로 같지 않다. 의료진은 환자의 상태를 보고 결정을 내리므로, extubation을 받은 환자는 애초에 유지된 환자보다 상태가 좋았을 가능성이 크기 때문이다. 관찰 자료만으로 $Y(a)$의 분포를 구하려면 다음 세 가정이 필요하다.

1. **Consistency.** 어떤 환자에게 실제로 $A = a$였다면 $Y(a) = Y$이다.
2. **Positivity.** $P\{H = h\} \neq 0$인 모든 $h$와 모든 $a$에 대해 $P\{A = a \mid H = h\} > 0$이다.
3. **Conditional exchangeability(strong ignorability).** 모든 $a$에 대해 $Y(a) \perp A \mid H = h$이다.

Consistency는 실제로 내려진 결정의 경과가 곧 관찰된 경과라는 뜻이다. 이 가정은 당연해 보이지만, 비교하는 intervention이 명확히 정의되어 있을 때만 성립한다. 같은 "extubation"이라도 임상적으로 중요한 시행 방식이 여럿이라면, 분석자는 그중 어느 것을 비교하는지 밝혀야 한다.

Positivity는 어떤 이력을 가진 환자에게든 두 결정이 모두 실제로 내려질 수 있어야 한다는 뜻이다. 특정 이력에서 extubation이 한 번도 일어나지 않는다면, 모델은 그 이력에서 extubation 뒤의 경과를 자료로부터 배울 수 없다.

Conditional exchangeability는 결정과 경과에 함께 영향을 주는 요인이 모두 $H$에 들어 있다는 뜻, 즉 unmeasured confounder가 없다는 뜻이다. 이 가정이 성립하면, 같은 이력을 가진 환자들 사이에서 결정은 경과와 무관하게 내려진 것으로 볼 수 있다. 다만 이 가정은 자료만으로 검증되지 않는다.

#### A.6.3 g-formula

세 가정이 성립하면 $Y(a)$의 분포는 관찰 자료의 조건부 분포와 같아진다. 경과에 관한 임의의 사건 $B$에 대해 다음이 성립한다.

$$
P\{Y(a)\in B\mid H=h\}
= P\{Y(a)\in B\mid H=h,A=a\}
= P\{Y\in B\mid H=h,A=a\}.
$$

첫째 등호는 conditional exchangeability에서 나온다. 이 가정에 따르면, 이력이 같을 때 실제로 $A = a$였던 환자들의 $Y(a)$ 분포는 전체 환자의 $Y(a)$ 분포와 같다. 둘째 등호는 consistency에서 나온다. 실제로 $A = a$였던 환자에게는 $Y(a)$가 관찰된 $Y$와 같다. Positivity는 마지막 조건부 분포가 자료에서 정의되도록 보장한다. 이 관계가 g-formula다(Robins, 1986). 따라서 conditional generative model이 $p(Y \mid H, a)$를 학습하면, 학습된 분포가 곧 $p(Y(a) \mid H)$의 추정이 된다.

#### A.6.4 VentFlow에서의 계산

이 실험은 비교할 사건 $B$로 두 결정 모두에서 정의되는 사건을 고른다. 예를 들어 "24시간 시점에 생존해 있고 invasive ventilation을 받지 않는다"는 사건은 어느 결정 뒤에도 판정할 수 있다.

환자 집단 전체의 사건 확률을 비교할 때, VentFlow는 같은 이력 $h_1, \ldots, h_n$에 두 결정을 각각 대입하고 결정마다 $\frac{1}{n}\sum_i \widehat P\{Y\in B\mid H=h_i,A=a\}$를 계산한다. 두 시나리오가 같은 이력 분포를 공유하므로, 두 값의 차이는 이력의 차이가 아니라 결정의 차이에서 나온다. 이 방법을 standardization이라 한다.

VentFlow는 각 $(h_i, a)$마다 24시간 경과를 여러 번 생성한다. 생성된 표본 중 $B$를 만족한 표본의 비율이 사건 확률의 추정치가 되고, 같은 표본들은 연속 임상 변수의 분포도 요약해 준다.

한 가지 주의할 점이 있다. 위의 가정은 $Y(0)$과 $Y(1)$ 각각의 분포를 식별해 줄 뿐, 한 환자 안에서 두 경과가 어떻게 짝지어지는지는 알려 주지 않는다. VentFlow는 두 시나리오에 같은 난수를 써서 모델 안에서 짝을 지을 수 있지만, 그 짝이 실제 환자 개인의 효과를 뜻하지는 않는다.

### A.7 시간별 treatment에 대한 g-computation

#### A.7.1 표기와 생성 순서

시간 $h$에 treatment를 정하기 직전까지 알려진 임상 변수와 respiratory support state를 묶어 상태 $L_h$라 하고, 그 직후 정해지는 treatment를 $T_h$라 하자. 이 장에서 '상태'는 이 $L_h$를 가리킨다. 이 부록은 이력을 $\bar L_h = (L_1, \ldots, L_h)$, $\bar T_h = (T_1, \ldots, T_h)$로 적는다.

시간별 treatment에서는 상태와 treatment가 서로 영향을 주고받는다. 예를 들어 앞선 vasopressor 투여는 현재 MAP를 바꾸고, 현재 MAP는 다음 투여 여부와 이후 경과에 모두 영향을 준다. 따라서 treatment를 바꾼 시나리오를 만들려면 모델은 상태와 treatment를 시간마다 번갈아 생성해야 한다. 모델은 초기 이력 $H$와 결정 $A = a$에서 출발한다. 매 시간 $h$마다 모델은 먼저 지금까지 생성한 상태와 treatment를 바탕으로 $L_h$를 생성한다. 다음으로 모델은 의료진이 실제로 treatment를 고른 분포 대신, 비교하려는 규칙 $g_h(H, a, \bar L_h, \bar T_{h-1})$에 따라 $T_h$를 정한다. 마지막으로 모델은 $L_h$와 $T_h$를 이력에 더하고 다음 시간으로 넘어간다.

#### A.7.2 식별 가정

Treatment 경로 $\bar t = (t_1, \ldots, t_K)$를 지정했을 때의 경과를 $Y(a, \bar t)$라 하자. 여기서 $t_h$는 시각이 아니라 시간 $h$의 treatment 값이다. A.6.2의 식별 가정을 매 treatment 시점으로 넓힌 형태는 다음과 같다(Wu et al., 2024).

1. **Consistency.** 실제로 $A = a$이고 $\bar T = \bar t$였다면 $Y(a, \bar t) = Y$이다.
2. **Positivity.** $P\{H=h, A=a, \bar L_h = \bar l_h, \bar T_{h-1} = \bar t_{h-1}\} \neq 0$이면, 모든 $t_h$에 대해 $P\{T_h = t_h \mid H=h, A=a, \bar L_h = \bar l_h, \bar T_{h-1} = \bar t_{h-1}\} > 0$이다.
3. **Sequential exchangeability.** 모든 $h$에 대해 $Y(a, \bar t) \perp T_h \mid H, A = a, \bar L_h, \bar T_{h-1} = \bar t_{h-1}$이다.

Positivity는 비교하려는 규칙이 만들어 내는 이력에서, 그 규칙이 지정한 treatment가 실제로도 관찰될 수 있어야 한다는 뜻이다. Sequential exchangeability는 매 시점 treatment 직전의 이력이 그 treatment와 이후 경과의 공통 원인을 모두 담고 있어야 한다는 뜻이다.

#### A.7.3 g-formula

세 가정이 성립하면, treatment 경로 $\bar t$를 지정했을 때의 상태 $\bar L$의 분포는 시간마다의 상태 분포를 차례로 곱한 것과 같다. 마지막 투여의 효과까지 보려면 모델은 마지막 투여 뒤의 상태 $L_{K+1}$까지 생성해야 한다.

$$
p\big(\bar l_{K+1}(a,\bar t)\mid H\big)
=\prod_{h=1}^{K+1}
p(l_h\mid H,A=a,\bar L_{h-1}=\bar l_{h-1},\bar T_{h-1}=\bar t_{h-1}).
$$

각 인자는 그 시점까지의 상태와 treatment만으로 다음 상태를 생성하는 모델이다. 그러므로 A.7.1의 생성 순서는 단지 구현상의 선택이 아니라, 이 가정들을 모델에 적용하기 위한 조건이다(Keil et al., 2014).

각 시점 propensity $p(t_h \mid \cdot)$의 역수로 관찰 자료를 가중하는 방식(IPTW)도 같은 분포를 나타낸다. Wu et al. (2024, Lemma 1)은 이 가중치로 conditional generative model을 학습한다. 반면 VentFlow는 가중치를 쓰지 않고 위의 곱 형태, 즉 g-computation을 따른다.

### A.8 평가 지표와 절차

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

Counterfactual 시나리오는 실제 관측값이 없어 채점할 수 없다. 따라서 모든 평가는 실제로 내려진 결정을 조건으로 사례당 표본 100개를 생성해 수행했다. 평가 사례는 split마다 extubation 전부와, 환자당 최대 4건의 유지 사례로 구성했다(validation: extubation 302건, 유지 4,301건; test: extubation 247건, 유지 4,290건). 모델과 설정은 모두 validation split에서 골랐고, test split은 최종 모델의 연속 임상 변수 CRPS 비율(목표 1)을 잴 때 한 번만 썼다. 결정 conditioning 방법의 비교는 짧은 학습(12 epoch)으로 수행했다. 최종 모델의 state·treatment model과 FM 생성기는 매개변수를 공유하지 않아 따로 학습하고 골랐다. State·treatment model은 validation loss가 가장 낮은 epoch를, FM 생성기는 학습률을 cosine으로 0까지 줄이며 60 epoch 학습한 마지막 가중치를 썼다. CFM loss는 일찍 평평해져, 학습률을 고정하면 최저 epoch가 학습률에 따른 가중치의 출렁임으로 정해지기 때문이다. NF는 early stopping까지 학습했다.

## 부록 B. 세부 결과

본문 3장의 목표별 결과를 자세히 보인다. 목표 1의 LOCF·확률적 LOCF 비교는 test split, 나머지는 모두 validation split 결과이다.

### B.1 목표 1: 연속 임상 변수의 생성 정확도

첫 번째 가설은 성립했다. 아래 표는 test split(extubation 247건, 유지 4,290건)에서 생성한 연속 임상 변수의 CRPS를 두 baseline의 CRPS로 나눈 비율이다(12개 변수 geometric mean, 1보다 작으면 모델이 나음).

| 비교 baseline | 0–1시간 | 6–12시간 | 12–24시간 | 전체 (95% CI) | Extubation 사례 전체 (95% CI) |
|---|---|---|---|---|---|
| LOCF | 0.692 | 0.662 | 0.654 | 0.672 (0.665, 0.679) | 0.596 (0.574, 0.618) |
| 확률적 LOCF | 0.861 | 0.846 | 0.851 | 0.853 (0.845, 0.861) | 0.789 (0.760, 0.815) |

NF와의 비교는 같은 조건 encoder·state model·treatment model에 연속 임상 변수 생성기만 FM과 NF로 달리 한 두 모델을, 전체 validation(extubation 302건, 유지 4,301건)에서 수행했다.

| 지표 | FM | NF |
|---|---|---|
| 연속 임상 변수 CRPS, NF 대비(0–1h / 6–12h / 12–24h / 전체) | 0.976 / 0.951 / 0.919 / 0.954 | 1 |
| 12–24h bias: pH / PaCO₂ / lactate | 0.000 / −0.28 / −0.11 | −0.014 / −1.36 / +0.22 |

FM은 모든 시간 구간에서 NF보다 정확했고, 예측 시점이 멀수록 격차가 컸다. 생성 분포의 중심도 FM이 실제에 더 가까웠다.

#### B.1.1 변수별 비교, NF 대비 (validation split, CRPS 비 FM/NF, 1보다 작으면 FM이 나음)

| 변수 | 0–1h | 6–12h | 12–24h | 12–24h bias FM | 12–24h bias NF |
|---|---|---|---|---|---|
| HR | 1.00 | 0.98 | 0.94 | −1.61 | −1.69 |
| MAP | 1.00 | 0.97 | 0.95 | −1.22 | −2.86 |
| RR | 1.02 | 0.99 | 0.98 | −0.21 | −0.29 |
| SpO₂ | 1.01 | 0.94 | 0.80 | +0.54 | +0.27 |
| Temperature | 0.98 | 0.99 | 0.96 | +0.01 | −0.06 |
| FiO₂ | 0.89 | 0.87 | 0.86 | −0.03 | −0.05 |
| PaO₂ | 1.01 | 0.98 | 0.95 | −8.56 | −3.03 |
| PaCO₂ | 0.99 | 1.00 | 0.96 | −0.28 | −1.36 |
| pH | 1.01 | 0.92 | 0.85 | 0.000 | −0.014 |
| Lactate | 0.81 | 0.82 | 0.87 | −0.11 | +0.22 |
| GCS motor | 1.01 | 0.99 | 0.98 | +0.01 | +0.09 |
| RASS | 1.01 | 0.98 | 0.96 | −0.14 | −0.01 |
| 12변수 geometric mean | 0.976 | 0.951 | 0.919 | 전체 0.954 | |

#### B.1.2 변수별 비교, LOCF·확률적 LOCF 대비 (test split)

| 변수 | LOCF 0–1h | LOCF 6–12h | LOCF 12–24h | 확률적 LOCF 0–1h | 확률적 LOCF 6–12h | 확률적 LOCF 12–24h |
|---|---|---|---|---|---|---|
| HR | 0.69 | 0.65 | 0.63 | 0.90 | 0.87 | 0.86 |
| MAP | 0.62 | 0.59 | 0.59 | 0.82 | 0.80 | 0.81 |
| RR | 0.64 | 0.61 | 0.61 | 0.80 | 0.80 | 0.81 |
| SpO₂ | 0.68 | 0.66 | 0.67 | 0.85 | 0.84 | 0.87 |
| Temperature | 0.70 | 0.60 | 0.60 | 0.93 | 0.82 | 0.81 |
| FiO₂ | 0.76 | 0.86 | 0.88 | 0.83 | 0.95 | 1.02 |
| PaO₂ | 0.56 | 0.61 | 0.59 | 0.72 | 0.78 | 0.78 |
| PaCO₂ | 0.70 | 0.68 | 0.68 | 0.94 | 0.94 | 0.93 |
| pH | 0.70 | 0.68 | 0.68 | 0.94 | 0.94 | 0.93 |
| Lactate | 0.77 | 0.75 | 0.76 | 0.94 | 0.93 | 0.93 |
| GCS motor | 0.84 | 0.68 | 0.65 | 0.89 | 0.76 | 0.74 |
| RASS | 0.69 | 0.61 | 0.57 | 0.80 | 0.76 | 0.76 |

FiO₂는 의료진이 정하는 설정값이어서 마지막 값이 그대로 유지되는 경우가 많고, 12–24시간에서는 확률적 LOCF와 비슷했다.

- 확률적 LOCF의 경과 시간 구간(마지막 관측 → 질의 시각): 0–1, 1–3, 3–6, 6–12, 12–24, 24–48, 48h 이상. 잔차 분포는 train split 20,000 사례에서 모았다.

### B.2 목표 2: extubation 뒤 급변의 재현

두 번째 가설은 대부분 성립했다. 아래 표는 B.1과 같은 두 모델을 같은 validation 사례에서 비교한 것이다.

| 지표 | FM | NF | 실제 |
|---|---|---|---|
| Extubation 급변 경로 비율 | 0.110 | 0.126 | 0.123 |
| Extubation 급변 판별 AUROC / rank correlation | 0.743 / 0.459 | 0.768 / 0.506 | – |
| 유지 급변 판별 AUROC | 0.785 | 0.769 | – |
| Extubation respiratory failure(실제 ABG 시각에서 판정) | 0.120 | 0.125 | 0.108 |
| Extubation tachypnea(RR > 35, 2시간 연속) | 0.042 | 0.067 | 0.041 |
| Extubation SpO₂ 저산소(SpO₂ < 90, 2시간 연속) | 0.036 | 0.015 | 0.014 |
| Extubation hypercapnic respiratory failure(pH < 7.35, PaCO₂ > 45 동시, 실제 ABG 시각에서 판정) | 0.032 | 0.030 | 0.042 |

급변 경로 비율은 두 모델 모두 실제와 비슷했지만, extubation 급변 환자를 가르는 능력은 NF가 조금 높았다(AUROC 0.03, rank correlation 0.05 차이). Extubation이 302건뿐이라 두 차이 모두 표준오차보다 작다. 유지 사례에서는 FM의 AUROC가 0.02 높았다. 두 모델 모두 판별력은 이력만으로 급변을 예측하는 상한(rank correlation 0.40–0.45) 근처에 머물렀다. Test split에서도 FM의 extubation 급변 경로 비율은 0.109(실제 0.114), AUROC는 0.774였다. Event에서는 FM이 respiratory failure와 tachypnea를 실제에 가깝게 생성했지만, SpO₂ 저산소는 실제의 2.7배로 과대였다. 생성한 SpO₂의 1시간 변화량이 실제보다 커서(SD 1.11배, B.2.1) 기준 근처의 경로가 기준을 넘나드는 일이 잦기 때문이다. 두 변수가 함께 기준을 넘는 hypercapnic respiratory failure는 두 모델 모두 실제보다 조금 낮았다. ABG 기준 respiratory failure를 1시간 grid에서 6시간마다 판정하면 FM의 예측 비율이 0.222로 실제의 2.1배가 되지만, 같은 표본을 실제 ABG 시각에서만 판정하면 0.120으로 줄어든다. 검사가 드물어 실제로는 포착되지 않는 구간까지 grid 위에서 촘촘히 판정하면 과대 예측처럼 보이는 셈이다.

#### B.2.1 시간·변수 간 결합 구조 (FM, extubation, 실제 짝과 같은 사례·시각)

| 짝 | 상관: 실제 / FM | 1시간 변화량 SD 비(FM/실제) | 극단값 지속 비율: 실제 / FM |
|---|---|---|---|
| HR, 연속 두 시간 | 0.882 / 0.882 | 0.98 | 0.59 / 0.57 (HR > 120) |
| MAP, 연속 두 시간 | 0.674 / 0.559 | 1.21 | 0.44 / 0.37 (MAP < 65) |
| RR, 연속 두 시간 | 0.604 / 0.625 | 1.00 | 0.21 / 0.20 (RR > 35) |
| SpO₂, 연속 두 시간 | 0.661 / 0.722 | 1.11 | 0.37 / 0.39 (SpO₂ < 90) |
| Temperature, 연속 두 시간 | 0.913 / 0.889 | 0.85 | – |
| pH–PaCO₂, 같은 시각 | −0.390 / −0.333 | – | 0.50 / 0.48 (두 기준 동시) |

같은 변수의 시간 상관과 같은 시각 pH–PaCO₂ 상관은 실제에 가까웠다. 급변 점수의 주성분인 몇 시간에 걸친 평균 변화가 실제처럼 표본 사이에서 퍼지려면 이 시간 상관이 필요하다. 1시간 변화량의 SD는 HR·RR에서 실제와 같았지만 MAP·SpO₂에서는 실제보다 21%·11% 컸고, MAP은 lag 상관도 낮았다(0.56, 실제 0.67). B.2의 SpO₂ 저산소 과대 생성은 이 1시간 변화량의 차이에서 온다.

### B.3 목표 3: 희소한 extubation 결정의 conditioning

세 번째 가설은 성립했고, 가장 정확한 방법은 direct conditioning이었다. 아래 표는 결정을 조건으로 거는 세 방법을 짧은 학습(12 epoch) 설정에서 비교한 결과이다. 사후 conditioning의 두 방법은 결정 없이 학습한 모델에 가중을 주지 않은 경우와, extubation 사례에 손실 가중 15를 준 경우(학습 사례 중 extubation 비중 약 6% → 약 50%)를 함께 보였다. 지표는 state model에서 나온다.

| Conditioning 방법 | Extubation state skill (0–1h / 0–6h / 12–24h) | 유지 state skill (12–24h) | Extubation 사례의 표본 rejection 비율 / effective sample size(ESS) | Extubation reintubation 비율(실제 0.106) |
|---|---|---|---|---|
| Direct conditioning | 0.155 / 0.095 / 0.073 | 0.174 | – | 0.103 |
| State-constrained conditioning | −0.208 / −0.040 / −0.012 | 0.173 | 0% / 100% | 0.064 |
| Classifier guidance | −0.242 / −0.130 / −0.075 | 0.167 | 68% / 25% | 0.064 |
| State-constrained conditioning, extubation 가중 학습 | 0.072 / 0.071 / 0.072 | 0.157 | 0% / 100% | 0.085 |
| Classifier guidance, extubation 가중 학습 | 0.045 / 0.045 / 0.043 | 0.144 | 31% / 66% | 0.081 |

유지 시나리오는 세 방법 모두 관측 비율 baseline보다 나았지만, extubation 시나리오에서는 결과가 크게 갈렸다. 전체 decision point 중 extubation이 0.24%에 불과해, 결정 없이 학습한 $p(Y \mid H)$는 extubation 환자의 경과조차 유지 쪽으로 예측하는 경향이 강했다. 그 위에 post-hoc conditioning을 얹어도, 설령 exact Bayesian conditioning(state-constrained)을 쓰더라도 첫 시각 state만 extubation에 맞춰 줄 뿐 이후 경과까지 바로잡지는 못했다. Classifier guidance는 결정 없이 학습한 모델의 생성보다는 나아졌지만(state를 categorical model 대신 flow로 생성하는 별도 기반 모델에서 extubation 첫 1시간 state CRPS 1.031 → 0.708, direct conditioning 0.111), 그 개선의 대부분은 첫 state가 결정과 모순되는 표본을 걸러내는 filter 효과에서 왔다. 실제로 filtering만 정확히 수행한 state-constrained conditioning이 classifier guidance보다 state skill이 높았고, 연속 임상 변수의 CRPS는 classifier guidance가 결정 없이 학습한 모델의 생성보다도 나빴다. 이는 classifier guidance가 첫 state filter에 classifier의 오차만 더한다는 부록 A.5의 이론적 예측과 일치한다.

결정 없이 학습할 때 extubation 사례에 가중을 주자 두 사후 방법 모두 관측 비율 baseline을 넘었다. State-constrained conditioning의 12–24시간 state skill은 direct conditioning과 같아졌고(0.072, 0.073), reintubation 비율도 실제에 가까워졌다(0.085). Classifier guidance도 버리는 표본이 68%에서 31%로 줄고 ESS가 25%에서 66%로 늘었지만, 여전히 state-constrained conditioning보다 낮아 classifier의 오차가 남았다. 가중의 대가로 유지 사례의 state skill은 0.17에서 0.14–0.16으로 조금 낮아졌다. 사후 conditioning이 실패한 원인은 방법 자체가 아니라 결정 없이 학습한 모델이 드문 extubation 경과를 덜 배운 데 있었다. 다만 가중 학습에서도 0–1시간 state skill은 direct conditioning의 절반 수준에 머물러, 결정을 처음부터 입력으로 넣는 방법이 가장 정확했다.

최종 모델(direct conditioning)의 extubation 시나리오는 다음과 같았다.

| Extubation 시나리오의 지표 | 최종 모델 | 실제 |
|---|---|---|
| State skill (0–1h / 6–12h / 12–24h) | 0.053 / 0.056 / 0.058 | – |
| Reintubation 비율(24시간) | 0.091 | 0.106 |
| Death 비율(24시간) | 0.013 | 0.018 |

#### B.3.1 결정 conditioning 진단

- Classifier guidance: extubation proposal 표본 rejection 68%, ESS 25%, ESS가 10% 미만인 사례 28%.
- Classifier guidance, extubation 가중 학습: rejection 31%, ESS 66%, ESS가 10% 미만인 사례 6%.

### B.4 목표 4: g-computation

네 번째 목표에서 모델은 결정 $a$와 시간별 treatment를 바꾼 시나리오를 형식상 모두 생성했지만, 그 시나리오를 intervention의 결과로 해석할 근거는 얻지 못했다.

먼저 extubation·유지 결정에 대해서는 causal inference의 가정이 자료 단계에서 이미 깨져 있었다. 유지 사례의 72%는 추정된 propensity $p(\text{extubation} \mid H)$가 0.05 미만이어서, 이 환자들에게 extubation을 대입한 시나리오는 사실상 extrapolation에 해당한다(positivity 위반). 또한 실제 extubation 결정에는 수치 이력 밖의 정보(spontaneous breathing trial(SBT) 결과, 의료진의 임상 판단 등)가 크게 작용한다. 과거 이력만으로 향후 24시간 임상 변수 변화의 크기를 예측했을 때 예측값과 실제값의 rank correlation이 0.40–0.45에 그쳤다는 점도 unmeasured confounding이 크다는 방증이며, counterfactual 경과는 실제 관측값이 없어 사후 검증도 불가능하다.

시간별 treatment에 대해서는 같은 환자에게 같은 난수를 고정한 채 treatment만 바꿔 생성하고, 12–24시간 임상 변수의 차이("중단 − 유지")를 비교했다. 대상은 $t_0$에 해당 treatment를 받고 있던 사례이다.

| 시나리오 | 사례 | RASS | GCS motor | HR | MAP | Lactate |
|---|---|---|---|---|---|---|
| Sedative 중단 | 323 | +0.24 (0.22, 0.26) | +0.18 (0.17, 0.19) | +3.4 (3.2, 3.5) | +2.5 (2.3, 2.6) | – |
| Vasopressor 중단 | 241 | +0.21 (0.20, 0.22) | +0.14 (0.13, 0.15) | +2.3 (2.2, 2.5) | +1.5 (1.4, 1.6) | −0.08 (−0.10, −0.07) |

괄호는 95% CI이다. Sedative 중단은 각성도와 HR·MAP가 오르는, 임상적으로 그럴듯한 방향을 보였다. 그러나 vasopressor 중단에서는 MAP가 오르고 lactate가 내려가, 혈압 저하와 lactate 상승을 일으켜야 하는 약리 효과와 반대였다. 원인은 모델의 generative order에 있다. 실제 임상에서는 의료진이 시각 $h$의 혈압과 lactate 같은 임상 변수 $L_h$를 보고 vasopressor $T_h$를 조절하지만($L_h \to T_h$), 이 모델은 24시간 respiratory support state를 먼저 뽑고 treatment를 정한 뒤 각 시각의 임상 변수를 같은 시각의 treatment에 conditioning해 생성한다($T_h \to L_h$). 그 결과 모델에게 "vasopressor 중단"은 약을 끊는 intervention이 아니라 "약을 끌 수 있을 만큼 이미 안정된 환자"라는 증거로 작동해, confounding by indication을 그대로 재현한다. 게다가 treatment $T$는 같은 이력 $H$에서 뽑히는 latent variable이므로 marginalize하면 $\sum_T p(T \mid H, a)\,p(Y \mid T, H, a) = p(Y \mid H, a)$가 된다.

#### B.4.1 Treatment를 지정한 생성 (validation split, $t_0$에 해당 treatment 중인 사례, 12–24h "중단 − 유지")

다른 treatment는 $t_0$ 시점의 상태로 고정했다. 세 시나리오(유지·중단·모델 생성)는 같은 난수를 공유해 state 경로와 base noise가 동일하다. 아래는 시간 구간별 "중단 − 유지" 차이다.

| 시나리오 | 변수 | 0–6h | 6–12h | 12–24h |
|---|---|---|---|---|
| Sedative 중단 | RASS | +0.18 | +0.22 | +0.24 |
| Sedative 중단 | HR | +2.9 | +3.5 | +3.4 |
| Sedative 중단 | MAP | +2.1 | +2.4 | +2.5 |
| Vasopressor 중단 | MAP | +0.8 | +1.1 | +1.5 |
| Vasopressor 중단 | Lactate | −0.04 | −0.08 | −0.08 |
| Vasopressor 중단 | pH | +0.003 | +0.004 | +0.005 |

두 시나리오 모두 차이가 시간이 지날수록 커지거나 유지되어, 지정한 treatment가 생성 경로 전체에 일관되게 반영되었다.

#### B.4.2 이론에 비춘 해석

**Extubation 결정.** 부록 B.4에서 보고한 대로, 유지 사례의 72%는 추정 extubation propensity $\hat P\{A = 0 \mid H\}$가 0.05 미만이었다. 이런 이력에서는 extubation 사례가 드물어, 모델이 extubation 뒤의 경과를 자료에서 배우기보다 extrapolation에 의존하게 된다(A.6.2의 positivity). 다만 0.05는 진단을 위한 기준일 뿐이며, 추정치가 이보다 작다는 사실만으로 실제 확률이 0이라는 근거가 되지는 않는다.

Conditional exchangeability도 의심스럽다. Spontaneous breathing trial(SBT) 결과나 의료진의 임상 판단은 extubation 결정과 이후 경과에 모두 영향을 주지만, 기록된 이력 $H$에 충분히 담기지 않는다. 부록 B.4의 rank correlation 0.40–0.45(과거 이력으로 예측한 향후 24시간 임상 변수 변화의 크기와 실제 변화 크기 사이의 값)는 이력만으로 임상 변수 변화를 예측하기가 얼마나 어려운지를 보여 주는 지표다. 이 값만으로는 unmeasured confounding의 크기를 알 수 없다.

**시간별 treatment.** VentFlow의 구현은 24시간 respiratory support state 경로 $S$를 먼저 생성하고, 그 경로에 따라 treatment $T$를 생성한 뒤, $(S, T)$를 조건으로 연속 임상 변수 $Y_{\mathrm{cont}}$를 생성한다. 이 구조에서 특정 $T$를 지정하는 일은, 이미 정해진 $S$ 경로 아래에서 임상 변수 생성기의 입력만 바꾼다.

Vasopressor를 예로 들면 이 구조의 문제가 드러난다. 실제 기록에서 의료진은 혈압이 안정된 뒤에 vasopressor를 끊는 경우가 많다. 그러면 모델은 "vasopressor 중단"과 "안정된 생리값" 사이의 관찰상 연관성을 배운다. 부록 B.4.1의 "중단 − 유지" 비교는 이렇게 입력을 바꾼 데 대한 모델의 반응이며, 약을 끊었을 때의 효과가 아니다. 시간별 intervention을 평가하려면 모델이 A.7.1의 순서를 따라야 한다. 즉 treatment 직전의 생리 상태가 그 시점의 treatment 결정에 반영되고, 지정한 treatment가 이후의 생리 상태와 respiratory support state에 영향을 주어야 한다.

Treatment를 지정할 때 주의할 점이 하나 더 있다. 실제 기록에서 늘 함께 나타나는 treatment 구성요소 중 하나만 바꾼 입력은 자료에 한 번도 없었던 조합이다. 이런 입력은 positivity를 위반하며, 모델은 이런 입력에 의미 있게 반응하지 못할 수 있다(Wang et al., 2026).

**평가 범위.** 실제로 관찰된 결정을 넣어 계산한 CRPS나 Brier score는 그 결정 아래에서의 예측 성능을 평가한다. 반대 결정 아래의 경과는 같은 환자에게서 관찰할 수 없으므로, 두 시나리오의 비교는 모델이 생성한 표본끼리의 비교일 뿐이다. 관찰된 미래는 counterfactual의 정답 역할을 하지 못한다(Wang et al., 2026). 두 시나리오의 차이를 인과 효과로 해석할 근거는 A.6–A.7의 식별 가정과, 두 결정이 모두 관찰되는 이력의 범위(overlap)에서만 나온다.

### B.5 한계

Validation split의 extubation 사례가 302건으로 적고, 각 실험 비교를 single seed로만 수행했다. 같은 구조의 state model이라도 training seed에 따라 extubation state skill이 0.04–0.06 정도 달라지므로, FM 대 NF 비교는 seed 변동의 영향을 덜 받는 연속 임상 변수의 CRPS와 급변 지표로 한정했다. 목표 1은 LOCF, 확률적 LOCF, NF 외의 비교 대상(다른 생성 모델)이 없다. FM의 GP base noise 모수는 조건부 잔차의 상관으로 정했는데, 생성 경로의 상관은 noise의 상관보다 작게 나오는 경향이 있어 최적이라고 할 수 없다. 변수 간 상관은 같은 시각의 상관 하나($R$)로 나타내고, 시간에 따른 감소는 각 변수의 시간 커널에 맡겼다. FM의 MAP·SpO₂ 생성 경로는 1시간 변화량이 실제보다 커서 SpO₂ 저산소를 과대 생성한다(B.2.1). A.3의 ProFITi 수정 중 이산 state 분리와 row diagonal dominance 제약의 영향은 비교 모델이 없어 확인하지 못했고, treatment 기록은 데이터셋에 저장 시각이 없어 leakage 차단이 완전하다고 보장하기 어렵다.

## 부록 C. 핵심 코드 (각주 포함)

별도 문서(appendix_code.md)로 첨부한다. 핵심 소스를 그대로 옮기고 묶음마다 본문과 연결되는 각주를 달았다. 수록 항목은 C.1 element-wise conditional affine(논문 식 14), C.2 SITA와 row diagonal dominance(식 8–10), C.3 Shiesh(식 12–13), C.4 conditional triangular flow(식 15), C.5 log-likelihood의 분해와 flow density(식 3), C.6 generative order(state → treatment → 임상 변수, 부록 B.4), C.7 첫 state 제약, C.8 treatment 지정, C.9 conditional Flow Matching과 classifier-free guidance, C.10 classifier guidance, C.11 state-constrained conditioning, C.12 grid 생성과 실제 ABG 시각 판정, C.13 treatment를 지정한 생성, C.14 FM의 query별 중심과 잔차 mixing, C.15 GP base noise(변수 간 상관 포함), C.16 GP base noise 모수의 맞춤이다.

## 부록 D. 참고문헌

- Yalavarthi, V. K., Scholz, R., Born, S., & Schmidt-Thieme, L. (2025). Probabilistic Forecasting of Irregularly Sampled Time Series with Missing Values via Conditional Normalizing Flows. *AAAI-25*, 21877–21885.
- Robins, J. (1986). A new approach to causal inference in mortality studies with a sustained exposure period—application to control of the healthy worker survivor effect. *Mathematical Modelling*, 7(9–12), 1393–1512. https://doi.org/10.1016/0270-0255(86)90088-6
- Keil, A. P., Edwards, J. K., Richardson, D. B., Naimi, A. I., & Cole, S. R. (2014). The parametric g-formula for time-to-event data: intuition and a worked example. *Epidemiology*, 25(6), 889–897. https://pmc.ncbi.nlm.nih.gov/articles/PMC4310506/
- Wu, S., Zhou, W., Chen, M., & Zhu, S. (2024). Counterfactual Generative Models for Time-Varying Treatments. arXiv:2305.15742.
- Wang, F., Yang, Y., Balzarotti, C., & Kamaleswaran, R. (2026). Intervention Granularity Matters: Coherent Treatment Bundles in Counterfactual Simulation with Clinical World Models. arXiv:2609.21906.
- Villani, C. (2009). *Optimal Transport*. Springer. (Knothe–Rosenblatt rearrangement; 부록 A.5에서 인용)
- Ho, J., & Salimans, T. (2022). Classifier-Free Diffusion Guidance. arXiv:2207.12598 (NeurIPS 2021 Workshop on Deep Generative Models and Downstream Applications).
- Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., & Le, M. (2023). Flow Matching for Generative Modeling. *ICLR 2023*. arXiv:2210.02747.
- Johnson, A. et al. MIMIC-IV (v3.1). PhysioNet.

## 부록 E. AI 활용 기록 【작성 예정】

- 전체 기록(RAW)과 AI·인간 기여 구분을 여기에 첨부한다.
