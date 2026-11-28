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
| 0 | 진단: `strategy_v10`(FM)과 `strategy_v9`(NF)를 실제 측정 시각 질의로 채점한다. 학습과 같은 측정 패턴을 보므로, 가설 A가 맞으면 FM의 치우침이 격자 채점보다 크게 준다. | 없음(평가만) | 명령 준비됨, 실행 전 |
| 1 | 측정 패턴 차단: 중심은 질의별 pointwise 네트워크가, 질의 사이 상관은 잔차에 거는 유계 선형 mixing이 맡는 `MixVelocityField`. | `--fm-arch mix` | 구현됨(`strategy_v12`), 실행 전 |
| 2 | 마지막 관측값 prior: base noise의 중심을 각 질의 변수의 마지막 관측값(anchor)으로 옮긴다. FM은 y − μ를 학습하고 생성 뒤 μ를 더한다. 운반 거리가 짧아져, FM이 특히 약했던 가까운 시점의 오차와 목표 속도의 분산이 줄 것으로 기대한다. | `--fm-prior locf` | 구현됨(`strategy_v13`), 실행 전 |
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
