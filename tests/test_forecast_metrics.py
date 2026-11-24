"""평가 지표(ventflow.evaluation.forecast): 보정된 예측에서 꼬리·중앙값 지표가 기대값 근처인지."""

import numpy as np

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
