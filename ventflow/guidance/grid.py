"""분류기 입력 격자와 생성 질의(project_plan.md 5.2의 2단계).

- 분류기 입력은 두 전략 모두에서 거의 매시간 기록되는 hr·map·rr·spo2의 1시간 격자(+1…+24h)다.
  support_state(전략 자체), FiO₂(기기별 값 패턴), 혈액가스·검사(전략별 측정 빈도 차이)는 넣지 않는다.
- 학습(실제 관측): 각 격자 시각까지의 마지막 관측값을 쓴다(직전 값 채우기). t₀ 이후 관측이 아직 없으면
  anchor(t₀ 이전 마지막 값), 그것도 없으면 0(정규화 중심). 결측 mask는 넣지 않는다.
- 생성: 같은 격자 시각의 질의를 사례 질의에 더해 한 번에 생성하고, 그 값을 분류기에 넣는다.
- 값은 모두 정규화 공간(features의 변환과 중심/척도를 거친 값)이다.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Sequence

import numpy as np

from ventflow.models.batch import CaseExample

CLASSIFIER_VARS = ("hr", "map", "rr", "spo2")
GRID_HOURS = np.arange(1, 25, dtype=np.float32)


def observed_grid(ex: CaseExample, var_codes: Sequence[int], hours: np.ndarray = GRID_HOURS) -> np.ndarray:
    """실제 관측 → [T, V] 격자. 각 시각 h에 h 이하의 마지막 관측값(없으면 anchor, 그것도 없으면 0)."""
    out = np.zeros((len(hours), len(var_codes)), dtype=np.float32)
    for j, code in enumerate(var_codes):
        init = float(ex.anchor[code, 0]) if ex.anchor[code, 2] > 0 else 0.0
        m = ex.query_var == code
        t, v = ex.query_time[m], ex.query_value[m]
        if not len(t):
            out[:, j] = init
            continue
        o = np.argsort(t, kind="stable")
        t, v = t[o], v[o]
        idx = np.searchsorted(t, hours, side="right") - 1
        out[:, j] = np.where(idx >= 0, v[np.clip(idx, 0, None)], init)
    return out


def measurement_mask(ex: CaseExample, var_codes: Sequence[int], hours: np.ndarray = GRID_HOURS) -> np.ndarray:
    """[T, V] bool: (h−1, h]에 실제 측정이 있었는지. 측정 패턴 누출 점검에만 쓴다(분류기 입력 아님)."""
    out = np.zeros((len(hours), len(var_codes)), dtype=bool)
    for j, code in enumerate(var_codes):
        t = ex.query_time[ex.query_var == code]
        if len(t):
            k = np.ceil(t).astype(int) - 1  # (h−1, h] → h−1
            k = k[(k >= 0) & (k < len(hours))]
            out[k, j] = True
    return out


def ensure_queries(ex: CaseExample, pairs: Sequence[tuple[float, int]], tol: float = 1e-4) -> tuple[CaseExample, np.ndarray]:
    """(시각, 출력 변수 번호) 질의가 사례에 있게 한다. 같은 질의가 이미 있으면 그것을 쓰고, 없으면 뒤에 더한다.

    돌려주는 사례의 앞 len(ex.query_time)개 질의는 원래 질의 그대로다(채점은 그 부분만 한다).
    idx[i]는 pairs[i]의 질의 위치.
    """
    qt, qv = ex.query_time, ex.query_var
    idx = np.empty(len(pairs), dtype=np.int64)
    add_t, add_v = [], []
    n = len(qt)
    for i, (t, code) in enumerate(pairs):
        hit = np.flatnonzero((qv == code) & (np.abs(qt - t) < tol))
        if len(hit):
            idx[i] = hit[0]
        else:
            idx[i] = n + len(add_t)
            add_t.append(t)
            add_v.append(code)
    if not add_t:
        return ex, idx
    return replace(
        ex,
        query_time=np.concatenate([qt, np.asarray(add_t, dtype=np.float32)]),
        query_var=np.concatenate([qv, np.asarray(add_v, dtype=np.int64)]),
        query_value=np.concatenate([ex.query_value, np.zeros(len(add_t), dtype=np.float32)]),
    ), idx


def grid_pairs(var_codes: Sequence[int], hours: np.ndarray = GRID_HOURS) -> list[tuple[float, int]]:
    """격자 질의 목록. 순서는 [시각 0의 변수들, 시각 1의 변수들, …] → reshape(T, V)로 격자가 된다."""
    return [(float(h), int(c)) for h in hours for c in var_codes]
