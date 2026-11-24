"""support_state·death·FiO₂ 환산 테스트(합성 입력, 10.2)."""

import numpy as np
import pandas as pd

from ventflow.data.support import fio2_effective, hourly_states, state_at, truncate_at_extubation

T = pd.Timestamp("2150-01-01")


def h(x):
    return T + pd.Timedelta(hours=x)


VENT = pd.DataFrame(
    {
        "stay_id": [1, 1, 1, 1],
        "starttime": [h(0), h(52), h(70), h(80)],
        "endtime": [h(50), h(60), h(75), h(90)],
        "ventilation_status": ["InvasiveVent", "SupplementalOxygen", "HFNC", "Tracheostomy"],
    }
)


def _text(rows=()):
    return pd.DataFrame(list(rows), columns=["stay_id", "var", "charttime", "value_text"])


def _points(times):
    return pd.DataFrame({"stay_id": 1, "time": [h(t) for t in times]})


def test_state_mapping_and_gap_is_room_air():
    st, cov = state_at(_points([10, 51, 55, 72, 76]), VENT, _text())
    assert list(st) == [4, 0, 1, 2, 0]
    assert list(cov) == [True, False, True, True, False]
    # 구간 밖이라도 직전 4시간 안에 기기 기록이 있으면 그 기기로 정한다
    text = _text([(1, "o2_device", h(50.5), "Nasal cannula"), (1, "o2_device", h(75.5), "None")])
    st, _ = state_at(_points([51, 76, 79.9]), VENT, text)
    assert list(st) == [1, 0, 0]


def test_tracheostomy_depends_on_ventilator_mode():
    text = _text([(1, "ventilator_mode", h(81), "CPAP/PSV"), (1, "ventilator_mode", h(86), "Standby"),
                  (1, "o2_device", h(87), "Trach mask")])
    st, _ = state_at(_points([82, 88]), VENT, text)
    assert list(st) == [4, 1]


def test_truncate_at_extubation_fills_gap_with_next_interval():
    vent = pd.DataFrame(
        {"stay_id": [1, 1], "starttime": [h(0), h(51)], "endtime": [h(50), h(60)],
         "ventilation_status": ["InvasiveVent", "SupplementalOxygen"]}
    )
    ext = pd.DataFrame({"stay_id": [1], "vent_start": [h(0)], "t0": [h(48.5)]})
    v = truncate_at_extubation(vent, ext)
    assert v.endtime[0] == h(48.5) and v.starttime[1] == h(48.5)
    st, _ = state_at(_points([48, 49]), v, _text())
    assert list(st) == [4, 1]


def test_hourly_states_censoring_and_death():
    cases = pd.DataFrame(
        {
            "stay_id": [1, 1],
            "t0": [h(30), h(30)],
            "outtime": [h(40), h(40)],
            "death_time": [h(45), h(45)],
            "death_time_from_dod": [False, True],
        }
    )
    hs = hourly_states(cases, VENT, _text())
    a = hs[hs.case == 0].set_index("hour")
    assert a.support_state[0] == 4 and a.support_state[10] == -1  # 퇴실 후 -1
    assert a.death[14] == 0 and a.death[15] == 1  # 사망 시각을 알면 퇴실 후에도
    b = hs[hs.case == 1].set_index("hour")
    assert b.death[9] == 0 and b.death[10] == -1  # dod만 있으면 퇴실 전까지만


def test_fio2_effective_rules():
    obs = pd.DataFrame(
        {
            "stay_id": 1,
            "var": ["fio2", "fio2", "fio2", "oxygen_flow", "oxygen_flow"],
            "charttime": [h(10), h(55), h(72), h(56), h(51)],
            "available_time": [h(10), h(55), h(72), h(56), h(51)],
            "value": np.array([0.4, 0.35, 0.6, 3.0, 2.0], dtype=np.float32),
        }
    )
    text = _text([(1, "o2_device", h(53), "Nasal cannula")])
    f = fio2_effective(obs, VENT, text).set_index("charttime")
    assert f.loc[h(10), "value"] == np.float32(0.4) and not f.loc[h(10), "imputed"]
    assert h(55) not in f.index  # 비강 캐뉼라의 FiO₂ 기록은 쓰지 않고 유량으로 환산
    assert np.isclose(f.loc[h(56), "value"], 0.33) and f.loc[h(56), "imputed"]
    assert h(51) not in f.index  # 실내 공기(구간 밖)
    assert f.loc[h(72), "support_state"] == 2
