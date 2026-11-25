"""생성 후처리와 event 판정(ventflow.evaluation.events, 계획서 4.4). 합성 궤적만 쓴다."""

import numpy as np
import pandas as pd
import pytest

from ventflow.evaluation.events import (
    detect_events, follow_up_hours, observed_outcome, postprocess, summarize_events,
)

H = np.arange(1, 25, dtype=float)


def traj(ss=None, death=None, extra=()):
    """한 표본 궤적. ss·death: 길이 24 시간별 값. extra: (시각, 변수, 값) 목록."""
    t, n, v = [], [], []
    ss = np.full(24, 4.0) if ss is None else np.asarray(ss, float)
    death = np.zeros(24) if death is None else np.asarray(death, float)
    for h in range(24):
        t += [H[h], H[h]]
        n += ["support_state", "death"]
        v += [ss[h], death[h]]
    for tt, nn, vv in extra:
        t.append(tt)
        n.append(nn)
        v.append(vv)
    return np.array(t), np.array(n), np.array(v, float)[None, :]


def ev(ss=None, death=None, extra=(), strategy=0):
    t, n, v = traj(ss, death, extra)
    pp, _ = postprocess(t, n, v)
    return {k: float(x[0]) for k, x in detect_events(t, n, pp, strategy).items()}


def test_postprocess_death_monotone_and_clears_after_death():
    death = np.zeros(24)
    death[[5, 9]] = 1  # 6h에 1, 7h에 0으로 돌아갔다가 10h에 다시 1
    t, n, v = traj(death=death, extra=[(5.5, "hr", 80.0), (6.0, "hr", 90.0), (12.0, "hr", 70.0)])
    pp, dh = postprocess(t, n, v)
    d = pp[0, n == "death"]
    assert d[:5].sum() == 0 and (d[5:] == 1).all()  # 단조
    assert dh[0] == 6.0
    hr = pp[0, n == "hr"]
    assert hr[0] == 80.0 and np.isnan(hr[1]) and np.isnan(hr[2])  # 6h 이후는 지운다
    keep, _ = postprocess(t, n, v, clear_after_death=False)
    assert np.isfinite(keep[0, n == "hr"]).all()


def test_postprocess_room_air_fio2():
    ss = np.full(24, 1.0)
    ss[2] = 0  # 3h는 실내 공기
    t, n, v = traj(ss=ss, extra=[(2.5, "fio2", 0.5), (3.5, "fio2", 0.4)])
    pp, _ = postprocess(t, n, v)
    f = pp[0, n == "fio2"]
    assert f[0] == 0.21 and f[1] == 0.4  # (2,3]의 상태는 3h(실내 공기), (3,4]는 4h(저유량)


def test_support_state_events_only_on_extubation_path():
    ss = np.full(24, 1.0)
    ss[2] = 3
    ss[4:] = 4
    e = ev(ss=ss)
    assert e["rescue_ventilation"] == 3 and e["reintubation"] == 5
    e1 = ev(ss=ss, strategy=1)
    assert np.isnan(e1["reintubation"]) and np.isnan(e1["rescue_ventilation"])
    assert np.isinf(ev(ss=np.full(24, 1.0))["reintubation"])


def test_respiratory_failure_criteria():
    ss = np.full(24, 1.0)
    # 빈호흡: 4·5h 중앙값 > 35 → 5h. 한 시간만이면 판정하지 않는다
    assert ev(ss=ss, extra=[(3.5, "rr", 40), (4.5, "rr", 38)])["respiratory_failure"] == 5
    assert np.isinf(ev(ss=ss, extra=[(3.5, "rr", 40), (4.5, "rr", 30)])["respiratory_failure"])
    # 저산소성(SpO₂): FiO₂ 0.5에서 2·3h SpO₂ < 90 → 3h. FiO₂ 0.3이면 아님
    hyp = [(1.5, "spo2", 88), (2.5, "spo2", 87)]
    assert ev(ss=ss, extra=hyp + [(0.5, "fio2", 0.5)])["respiratory_failure"] == 3  # FiO₂는 직전 값을 이어 쓴다
    assert np.isinf(ev(ss=ss, extra=hyp + [(0.5, "fio2", 0.3)])["respiratory_failure"])
    assert np.isinf(ev(ss=np.zeros(24), extra=hyp + [(0.5, "fio2", 0.5)])["respiratory_failure"])  # 실내 공기 0.21
    # 저산소성(PaO₂ 1회), 고탄산성(같은 검체)
    assert ev(ss=ss, extra=[(6.5, "pao2", 55), (6.4, "fio2", 0.6)])["respiratory_failure"] == 6.5
    assert ev(ss=ss, extra=[(8.2, "ph", 7.30), (8.2, "paco2", 50)])["respiratory_failure"] == pytest.approx(8.2)
    assert np.isinf(ev(ss=ss, extra=[(8.2, "ph", 7.30), (9.0, "paco2", 50)])["respiratory_failure"])
    # 둘 이상(민감도 분석): 두 번째 기준의 시각
    both = ev(ss=ss, extra=[(8.2, "ph", 7.30), (8.2, "paco2", 50), (3.5, "rr", 40), (4.5, "rr", 38)])
    assert both["respiratory_failure"] == 5 and both["respiratory_failure_2plus"] == pytest.approx(8.2)
    # 기준별 분해
    assert both["rf_tachypnea"] == 5 and both["rf_hypercapnic"] == pytest.approx(8.2)
    assert np.isinf(both["rf_hypoxemic_spo2"]) and np.isinf(both["rf_hypoxemic_pao2"])
    assert ev(ss=ss, extra=[(6.5, "pao2", 55), (6.4, "fio2", 0.6)])["rf_hypoxemic_pao2"] == 6.5


def test_abg_schedule_limits_abg_criteria():
    from ventflow.evaluation.events import abg_schedule

    assert abg_schedule(6).tolist() == [6, 12, 18, 24]
    ss = np.full(24, 1.0)
    extra = [(5.0, "pao2", 55), (5.0, "fio2", 0.6), (5.0, "ph", 7.30), (5.0, "paco2", 50),
             (12.0, "pao2", 50), (12.0, "fio2", 0.6)]
    t, n, v = traj(ss=ss, extra=extra)
    pp, _ = postprocess(t, n, v)
    full = detect_events(t, n, pp, 0)
    sched = detect_events(t, n, pp, 0, abg_times=abg_schedule(6))
    assert full["rf_hypoxemic_pao2"][0] == 5 and full["rf_hypercapnic"][0] == 5
    assert sched["rf_hypoxemic_pao2"][0] == 12 and np.isinf(sched["rf_hypercapnic"][0])
    # ABG가 아닌 기준(SpO₂·RR)은 판정 시각 제한을 받지 않는다
    tt = [(3.5, "rr", 40), (4.5, "rr", 38)]
    t2, n2, v2 = traj(ss=ss, extra=tt)
    pp2, _ = postprocess(t2, n2, v2)
    assert detect_events(t2, n2, pp2, 0, abg_times=abg_schedule(6))["rf_tachypnea"][0] == 5


def test_death_event_and_observed_outcome_censoring():
    death = np.zeros(24)
    death[7:] = 1
    assert ev(death=death)["death"] == 8
    assert observed_outcome(5.0, 10.0) == 1.0
    assert observed_outcome(np.inf, 24.0) == 0.0
    assert np.isnan(observed_outcome(np.inf, 12.0))  # 12h에 퇴실, 그 전 event 없음 → 모름
    assert np.isnan(observed_outcome(20.0, 12.0))  # 추적이 끝난 뒤의 event는 관측된 것이 아니다
    assert np.isnan(observed_outcome(np.nan, 24.0))
    t = np.array([1.0, 2.0, 1.0, 2.0, 3.0])
    n = np.array(["support_state", "support_state", "death", "death", "death"])
    f = follow_up_hours(t, n)
    assert f["reintubation"] == 2 and f["death"] == 3


def test_summarize_events_patient_average_and_censoring():
    rng = np.random.default_rng(0)
    rows = []
    for subj in range(40):
        p = rng.uniform(0, 0.5)
        obs = float(rng.random() < p) if subj % 5 else np.nan  # 5명 중 1명 censoring
        rows.append({"subject_id": subj, "action": "extubation", "event": "reintubation", "p": p, "observed": obs})
    df = pd.DataFrame(rows)
    summ, cal = summarize_events(df)
    r = summ.iloc[0]
    assert r.patients == 32 and r.censored_frac == pytest.approx(0.2)
    elig = df.dropna()
    assert r.brier == pytest.approx(((elig.p - elig.observed) ** 2).mean(), abs=1e-4)
    assert set(cal.columns) >= {"bin", "cases", "predicted", "observed_rate"}
