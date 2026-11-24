"""관측값 정리·이탈 준비 표시 테스트(합성 입력, 10.2)."""

import numpy as np
import pandas as pd

from ventflow.data import variables as V
from ventflow.data.observations import _Stats, filter_arterial, map_text_scores, tidy_numeric
from ventflow.data.readiness import latest_value_at, ne_at, readiness_flags, window_counts

T = pd.Timestamp("2150-01-01")


def h(x):
    return T + pd.Timedelta(hours=x)


def _obs(rows):
    return pd.DataFrame(rows, columns=["stay_id", "charttime", "available_time", "value"])


def test_latest_value_uses_latest_measurement_available_at_t0():
    cases = pd.DataFrame({"stay_id": [1, 1, 1, 2], "t0": [h(10), h(10.5), h(20), h(10)]})
    obs = _obs(
        [
            (1, h(6), h(6.1), 1.0),
            (1, h(9), h(10.2), 2.0),  # 9h 측정, 10.2h 저장 → t0=10에는 못 쓴다
            (1, h(8), h(9), 3.0),
            (2, h(1), h(1), 9.0),  # 6h 창 밖
        ]
    )
    v = latest_value_at(cases, obs)
    assert v[0] == 3.0  # 8h 값(9h 값은 아직 저장 전)
    assert v[1] == 2.0  # 저장된 뒤에는 측정 시각이 가장 늦은 9h 값
    assert np.isnan(v[2])  # 20h: 6h 안의 관측 없음
    assert np.isnan(v[3])


def test_late_entered_older_value_does_not_override():
    cases = pd.DataFrame({"stay_id": [1], "t0": [h(10)]})
    obs = _obs([(1, h(9), h(9.1), 5.0), (1, h(7), h(9.9), 1.0)])  # 7h 값이 나중에 입력됨
    assert latest_value_at(cases, obs)[0] == 5.0


def test_ne_at_zero_when_no_interval():
    cases = pd.DataFrame({"stay_id": [1, 1, 2], "t0": [h(5), h(15), h(5)]})
    ne = pd.DataFrame({"stay_id": [1], "starttime": [h(0)], "endtime": [h(10)], "ne_equivalent": [0.2]})
    assert list(ne_at(cases, ne)) == [0.2, 0.0, 0.0]


def test_readiness_flags():
    vals = {
        "fio2": np.array([0.4, 0.6, np.nan]),
        "peep": np.array([5, 5, 5.0]),
        "spo2": np.array([95, 95, 95.0]),
        "map": np.array([70, 70, 70.0]),
        "gcs_motor": np.array([6, np.nan, np.nan]),
        "rass": np.array([np.nan, 0, np.nan]),
    }
    f = readiness_flags(vals, np.array([0.0, 0.0, 0.0]))
    assert list(f.ready) == [True, False, False]
    assert bool(f.ready_consciousness[1]) and pd.isna(f.ready_consciousness[2])
    assert pd.isna(f.ready_fio2[2]) and f.ready_any_unknown[2]


def test_window_counts():
    cases = pd.DataFrame({"stay_id": [1, 2], "t0": [h(10), h(10)]})
    obs = pd.DataFrame({"stay_id": [1, 1, 1, 2], "charttime": [h(5), h(11), h(30), h(40)]})
    assert list(window_counts(cases, obs, -48, 0)) == [1, 0]
    assert list(window_counts(cases, obs, 0, 24)) == [2, 0]
    cap = pd.Series([h(10.5), h(40)])
    assert list(window_counts(cases, obs, 0, 24, cap_end=cap)) == [0, 0]


def test_tidy_numeric_converts_units_and_filters_range():
    df = pd.DataFrame(
        {
            "stay_id": 1,
            "itemid": [223761, 223762, 223835, 223835, 220045],
            "charttime": [h(1)] * 5,
            "storetime": [pd.NaT, h(1.1), h(1.1), h(1.1), h(1.1)],
            "valuenum": [98.6, 37.0, 40.0, 0.5, 500.0],
        }
    )
    out = tidy_numeric(df, V.itemid_to_variable("chart"), _Stats()).set_index("itemid")
    assert abs(out.loc[223761, "value"] - 37.0) < 1e-4
    assert np.allclose(sorted(out.loc[223835, "value"]), [0.4, 0.5])
    assert 220045 not in out.index  # HR 500은 범위 밖
    assert out.loc[223761, "available_time"] == h(1)  # storetime 없으면 charttime


def test_arterial_filter():
    df = pd.DataFrame(
        {
            "hadm_id": 1,
            "specimen_id": [10, 10, 20, 20, 30],
            "itemid": [52033, 50820, 52033, 50820, 50813],
            "value_text": ["ART.", None, "VEN.", None, None],
            "valuenum": [np.nan, 7.4, np.nan, 7.3, 2.0],
        }
    )
    out = filter_arterial(df, _Stats())
    assert list(out.itemid) == [50820, 50813]
    assert list(out.valuenum) == [7.4, 2.0]


def test_airway_text_mapped_to_ordinal_scores():
    df = pd.DataFrame(
        {
            "stay_id": 1,
            "itemid": [224373, 224373, 223991, 223905, 226169, 224373],
            "charttime": [h(1)] * 6,
            "storetime": [h(1.2)] * 5 + [pd.NaT],
            "valuenum": [np.nan] * 6,
            "value_text": ["Scant ", "Copious", "Weak", "Absent", "1", "Unknown"],
        }
    )
    st = _Stats()
    out = map_text_scores(df, V.itemid_to_variable("chart"), st)
    got = sorted(zip(out["var"], out.value.tolist()))
    assert got == [("cough_effort", 1.0), ("cough_reflex", 2.0), ("sputum_amount", 1.0), ("sputum_amount", 4.0),
                   ("subglottal_suction", 1.0)]
    assert st.d["sputum_amount"]["unmapped"] == 1  # 사전에 없는 값은 버린다
    assert (out.available_time == h(1.2)).all()


def test_no_sbt_or_nif_items_are_extracted():
    """SBT·NIF 기록은 의료진의 발관 고려를 담으므로 입력에 넣지 않는다(계획서 4.1)."""
    excluded = {224715, 224716, 224717, 224833, 224740, 224419}
    assert not excluded & set(V.chart_itemids())
