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

## 4단계. 최종 모델 (11/29, 시간이 되면)

1–3단계 결과로 고른 구성(생성기, 처치 사슬, guidance 형식)을 전체 크기(`--epochs 80`)로 다시 학습하고 같은 평가를 한다. 명령은 결과를 본 뒤 정한다.

## 5단계. 화면 생성

```powershell
python -m ventflow.review.export --runs <최종 모델> q_strat
```

결과 요약 화면 명령은 구현 뒤 추가한다.

## 확인할 지표 (모든 단계 공통)

- 격자 상태 Brier skill(`heldout_state_brier_*.csv`): 발관·유지, 시간대별
- event 예측 비율·Brier(`heldout_events_*.csv`). 호흡부전 보정은 `_abgobs` 행으로
- 연속 변수 CRPS(`heldout_forecast_*.csv`)
- guidance: 버린 비율·ESS(`guidance_diagnostics_*.csv`)
