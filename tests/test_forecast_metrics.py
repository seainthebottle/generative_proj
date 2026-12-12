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


def test_residual_locf_crps_matches_bruteforce_and_beats_point_locf():
    from ventflow.evaluation.forecast import ResidualLOCF, crps_samples

    rng = np.random.default_rng(1)
    n = 6000
    names = np.array(["hr"] * n)
    last = rng.normal(80, 10, n)
    gap = rng.uniform(0, 30, n)
    y = last + rng.normal(0, 1 + gap / 5, n)  # 경과 시간이 길수록 잔차가 넓다
    lvr = ResidualLOCF.fit(names, y, last, gap)
    c = lvr.crps(names, y, last, gap)
    b = ResidualLOCF.gap_bin(gap[:5])
    ref = [crps_samples((last[i] + lvr.quantiles[("hr", int(b[i]))])[:, None], y[i : i + 1])[0] for i in range(5)]
    assert np.allclose(c[:5], ref)
    assert c.mean() < np.abs(y - last).mean()  # 분포를 내면 점 LOCF(MAE)보다 CRPS가 작다
    assert np.isnan(lvr.crps(names[:2], y[:2], np.array([np.nan, 80.0]), gap[:2])[0])


def test_summarize_bootstrap_interval_and_geomean():
    import pandas as pd

    from ventflow.evaluation.forecast import summarize

    rng = np.random.default_rng(2)
    rows = []
    for v in ("hr", "map", "death"):
        for s in range(60):
            t = rng.uniform(0.01, 24, 20)
            lv = rng.uniform(1, 2, 20)
            rows.append(pd.DataFrame({"subject_id": s, "var": v, "time": t, "lv_abs_err": lv, "crps": 0.5 * lv,
                                      "lvr_crps": 0.8 * lv, **{k: 0.0 for k in ("abs_err", "bias", "bias_mean", "below_med",
                                      "covered", "below_q10", "above_q90", "exact", "within1", "lv_exact")}}))
    table, geo = summarize(pd.concat(rows), n_boot=200, seed=0)
    hr = table[(table["var"] == "hr") & (table.band == "12-24h")].iloc[0]
    assert hr.crps_vs_lv == 0.5 and hr.crps_vs_lv_lo == 0.5 and hr.crps_vs_lv_hi == 0.5
    assert hr.crps_vs_lvr == 0.625
    g = geo[(geo.baseline == "crps_vs_lv") & (geo.band == "all")].iloc[0]
    assert g.geomean == 0.5 and g.vars == 2  # death는 연속 생리값 기하평균에서 빠진다


def test_skill_bootstrap_interval_contains_point_estimate():
    import pandas as pd

    from ventflow.evaluate import skill_with_ci

    rng = np.random.default_rng(0)
    per_case = pd.DataFrame({"subject_id": np.repeat(np.arange(40), 2),
                             "brier": rng.uniform(0.1, 0.3, 80), "brier_base": rng.uniform(0.2, 0.4, 80)})
    skill, lo, hi = skill_with_ci(per_case, n_boot=500, seed=1)
    assert lo < skill < hi
    assert np.isnan(skill_with_ci(per_case, n_boot=0)[1])
