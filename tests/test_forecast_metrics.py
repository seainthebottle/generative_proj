"""평가 지표(ventflow.evaluation.forecast): 보정된 예측에서 꼬리·중앙값 지표가 기대값 근처인지."""

import numpy as np
import pytest

from ventflow.evaluation.forecast import query_metrics


def test_tail_and_median_metrics_on_calibrated_skewed_forecast():
    rng = np.random.default_rng(0)
    Q, n = 20000, 400
    # 천장이 있는 왼쪽 꼬리 분포(SpO₂ 비슷): 100 − 지수분포
    draw = lambda size: 100 - rng.exponential(2.0, size)  # noqa: E731
    y = draw(Q)
    samples = draw((n, Q))
    m = query_metrics(samples, y, np.full(Q, np.nan))
    assert abs(m["below_med"].mean() - 0.5) < 0.02
    assert abs(m["below_q10"].mean() - 0.1) < 0.02 and abs(m["above_q90"].mean() - 0.1) < 0.02
    assert abs(m["bias_mean"].mean()) < 0.05
    # 보정돼 있어도 중앙값 기준 bias는 양수(중앙값 > 평균): 비대칭 분포의 성질
    assert m["bias"].mean() > 0.4


def test_state_brier_values_and_order_free():
    from ventflow.evaluate import state_brier

    obs = np.array([4.0, 4.0, np.nan])
    # 실제 4에서: 4 70%·0 30%와 4 70%·NIV(3) 30%는 범주 Brier가 같다(번호 거리를 쓰지 않는다)
    p_far = np.array([0.3, 0, 0, 0, 0.7, 0])
    p_near = np.array([0, 0, 0, 0.3, 0.7, 0])
    b = state_brier(np.stack([p_far, p_near, p_far]), obs)
    assert b[0] == pytest.approx(0.09 + 0.09) and b[1] == pytest.approx(b[0]) and np.isnan(b[2])
    assert state_brier(np.eye(6)[[5]], np.array([5.0]))[0] == 0.0


def test_summarize_state_brier_skill_and_patient_average():
    from ventflow.evaluate import summarize_state_brier

    rng = np.random.default_rng(0)
    items = []
    for i in range(30):
        obs = np.where(rng.random(24) < 0.8, 1.0, 4.0)
        obs[20:] = np.nan if i % 3 == 0 else obs[20:]  # 일부는 퇴실(모름)
        perfect = np.eye(6)[np.nan_to_num(obs, nan=0).astype(int)]
        items.append({"subject_id": i // 2, "action": 0, "st_pred": perfect, "st_obs": obs})
    sb = summarize_state_brier(items, min_cell=5)
    assert set(sb.band) == {"0-1h", "0-6h", "6-12h", "12-24h"}
    assert (sb.brier == 0).all() and (sb.brier_base > 0).all() and (sb.skill == 1).all()
    assert (sb.patients == 15).all()
