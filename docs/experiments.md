# 실행 계획 (2026-11-26, 마감 12/1 수업 전)

PowerShell에서 한 줄씩, **위에서부터 하나씩** 실행한다(GPU 하나). 각 단계가 끝나면 결과를 확인하고 다음으로 간다.
모든 비교는 축소 설정(전체 자료, epoch 12)이다.

## 1단계. NF guidance 비교 (약 50분)

전략 조건 모델과, 전략 없는 p(Y|H) 위의 두 guidance 방식을 같은 격자 평가로 비교한다.

```powershell
python -m ventflow.train --run q_strat --strategy --discrete-states --derived-inputs all --epochs 12
python -m ventflow.train --run q_base --discrete-states --derived-inputs all --epochs 12
python -m ventflow.guidance.train_classifier --base q_base --run q_guided --epochs 10
python -m ventflow.evaluate --run q_strat --grid --batch-size 8 --samples 100
python -m ventflow.evaluate --run q_base --constrained --grid --batch-size 8 --samples 100
python -m ventflow.evaluate --classifier q_guided --grid --batch-size 8 --samples 100 --proposals 200
```

| 결과 폴더 | 방식 |
|---|---|
| `outputs/q_strat/*_val_grid.csv` | 전략 조건 p(Y\|H,a) |
| `outputs/q_base/*_val_constrained_grid.csv` | p(Y\|H) + 상태 제약 조건화 |
| `outputs/q_guided/*_val_grid.csv` | p(Y\|H) + 분류기 guidance |

## 2단계. 처치 생성 비교 (약 45분)

입력은 같고(처치 이력 포함) 처치 사슬만 다르다.

```powershell
python -m ventflow.data.treatments
python -m ventflow.train --run q_tx_in --strategy --discrete-states --derived-inputs all --treat-inputs --epochs 12
python -m ventflow.train --run q_tx --strategy --discrete-states --derived-inputs all --treat-chain --epochs 12
python -m ventflow.evaluate --run q_tx_in --grid --batch-size 8 --samples 100
python -m ventflow.evaluate --run q_tx --grid --batch-size 8 --samples 100
```

| 비교 | 보는 것 |
|---|---|
| `q_tx` 대 `q_tx_in` | 처치를 생성하면 생리 예측이 좋아지는가 |
| `q_tx_in` 대 `q_strat` | 처치 이력 입력의 효과 |

## 3단계. NF 대 FM (약 1–1.5시간)

같은 설정에서 연속 생성기만 다르다. FM 평가는 느려서 발관 전부 + 유지 1,000개(`--max-maintain 1000`)로 채점하고, NF도 같은 표본으로 다시 채점한다.

```powershell
python -m ventflow.train --run q_fm --strategy --discrete-states --derived-inputs all --generator fm --cfg-drop 0.1 --epochs 12
python -m ventflow.evaluate --run q_strat --grid --batch-size 8 --samples 50 --max-maintain 1000
python -m ventflow.evaluate --run q_fm --grid --batch-size 8 --samples 50 --max-maintain 1000 --fm-steps 8
python -m ventflow.evaluate --run q_fm --grid --batch-size 8 --samples 50 --max-maintain 1000 --fm-steps 8 --cfg-w 2
```

| 결과 | 방식 |
|---|---|
| `outputs/q_strat/*_val_grid_mm1000.csv` | NF(ProFITi) |
| `outputs/q_fm/*_val_grid_mm1000.csv` | FM, w = 1 |
| `outputs/q_fm/*_val_cfgw2_grid_mm1000.csv` | FM + classifier-free guidance, w = 2 |

FM 평가의 진행 속도가 너무 느리면 `--fm-steps`·`--samples`를 줄인다.

## 4단계. 최종 모델 (전체 크기, 결정 2026-11-26: 안 A = FM 최종)

1–3단계 결과(처치 사슬은 넣음, NF가 축소 설정에서 약 2% 나음, CFG w = 2는 나쁨)로 FM + 처치 사슬 + CFG를 최종으로 하고,
같은 크기의 NF를 함께 학습해 전체 크기 기준 NF 대 FM을 비교한다.

```powershell
python -m ventflow.train --run strategy_v10 --strategy --discrete-states --derived-inputs all --treat-chain --generator fm --cfg-drop 0.1 --epochs 80
python -m ventflow.train --run strategy_v9 --strategy --discrete-states --derived-inputs all --treat-chain --epochs 80
python -m ventflow.evaluate --run strategy_v9 --grid --batch-size 8 --samples 100
python -m ventflow.evaluate --run strategy_v10 --grid --batch-size 8 --samples 100 --fm-steps 16
python -m ventflow.evaluate --run strategy_v9 --grid --batch-size 8 --samples 50 --max-maintain 1000
python -m ventflow.evaluate --run strategy_v10 --grid --batch-size 8 --samples 50 --max-maintain 1000 --fm-steps 16
python -m ventflow.evaluate --run strategy_v10 --grid --batch-size 8 --samples 50 --max-maintain 1000 --fm-steps 16 --cfg-w 1.5
```

| 결과 | 내용 |
|---|---|
| `strategy_v9/*_val_grid.csv`, `strategy_v10/*_val_grid.csv` | 전체 검증 분할: NF 대 FM |
| `*_val_mm1000_grid.csv` | 빠른 표본: CFG 세기 비교의 기준 |
| `strategy_v10/*_val_cfgw1.5_mm1000_grid.csv` | FM + CFG w = 1.5 |

## 4-1단계. 결과 (2026-11-27)

전체 크기에서 NF가 나았다(CRPS 기하평균 FM/NF = 1.041, FM은 ABG 변수가 산증 쪽으로 치우침). FM은 처음 학습이
patience 5로 17 epoch에서 멈춰 `--patience 15`로 다시 학습했다(73 epoch, 58 선택). 적분 오차 확인:

```powershell
python -m ventflow.evaluate --run strategy_v10 --grid --batch-size 8 --samples 50 --max-maintain 1000 --fm-steps 64
```

결과: 64단계(`*_val_fmsteps64_mm1000_grid.csv`)도 16단계(`*_val_mm1000_grid.csv`)와 CRPS 0.4% 차이, 치우침 그대로 → 적분 오차는 원인이 아님. 이제 학습 설정과 다른 `--fm-steps`는 파일 이름에 `_fmsteps<N>`이 붙는다.

## 4-2단계. NF + classifier-free guidance (`strategy_v11`)

`strategy_v9`에 `--cfg-drop 0.1`만 더한다. 생성은 전략 조건 표본(제안 `--proposals`개)을 정확한 밀도 비
[p(Y|H,c)/p(Y|H,∅)]^(w−1)로 재표집한다(`guidance/sampler.py`의 `CFGSampler`).

```powershell
python -m ventflow.train --run strategy_v11 --strategy --discrete-states --derived-inputs all --treat-chain --cfg-drop 0.1 --epochs 80
python -m ventflow.evaluate --run strategy_v11 --grid --batch-size 8 --samples 50 --max-maintain 1000
python -m ventflow.evaluate --run strategy_v11 --grid --batch-size 8 --samples 50 --max-maintain 1000 --cfg-w 1.5 --proposals 200
python -m ventflow.evaluate --run strategy_v11 --grid --batch-size 8 --samples 50 --max-maintain 1000 --cfg-w 1.25 --proposals 200
```

| 결과 | 보는 것 |
|---|---|
| `strategy_v11/*_val_mm1000_grid.csv` 대 `strategy_v9/*_val_mm1000_grid.csv` | cfg_drop이 조건부 성능을 깎는가 |
| `strategy_v11/*_val_cfgw1.5_mm1000_grid.csv`, `_cfgw1.25_` | guidance 세기별 CRPS·event |
| `strategy_v11/guidance_diagnostics_val_cfgw*_mm1000_grid.csv` | ESS, 밀도 비 표준편차(가중치 쏠림) |

## 5단계. 화면 생성

```powershell
python -m ventflow.review.export --runs strategy_v10 strategy_v9
```

결과 요약 화면 명령은 구현 뒤 추가한다.

## 확인할 지표 (모든 단계 공통)

- 격자 상태 Brier skill(`heldout_state_brier_*.csv`): 발관·유지, 시간대별
- event 예측 비율·Brier(`heldout_events_*.csv`). 호흡부전 보정은 `_abgobs` 행으로
- 연속 변수 CRPS(`heldout_forecast_*.csv`)
- guidance: 버린 비율·ESS(`guidance_diagnostics_*.csv`)
