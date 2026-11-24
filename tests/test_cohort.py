"""M1 코호트·사례 구성 테스트. 실제 환자 자료 없이 형식만 같은 합성 표로 확인한다(10.2)."""

import pandas as pd
import pytest

from ventflow.data import queries as Q
from ventflow.data.cohort import CohortConfig, assign_splits, build_cases, classify_code_status

T = pd.Timestamp("2150-01-01 00:00")


def h(x):
    return T + pd.Timedelta(hours=x)


def _stays(rows):
    base = dict(hadm_id=0, first_careunit="MICU", gender="M", age=60.0, admission_type="EW",
                deathtime=pd.NaT, dod=pd.NaT, stay_seq=1)
    df = pd.DataFrame([{**base, **r} for r in rows])
    for c in ("intime", "outtime", "deathtime", "dod"):
        df[c] = pd.to_datetime(df[c])
    return df


def _vent(rows):
    return pd.DataFrame(rows, columns=["stay_id", "starttime", "endtime", "ventilation_status"])


def _procs(rows):
    df = pd.DataFrame(rows, columns=["stay_id", "itemid", "starttime"])
    df["storetime"] = df.starttime
    return df


def _code(rows=()):
    df = pd.DataFrame(list(rows), columns=["hadm_id", "available_time", "status"])
    df["available_time"] = pd.to_datetime(df.available_time)
    return df


def _one_stay(**kw):
    """입실 0h, 퇴실 200h, 침습 환기 10h–110h, 110h에 계획 발관."""
    stay = dict(subject_id=1, hadm_id=11, stay_id=101, intime=h(0), outtime=h(200))
    stay.update(kw.pop("stay", {}))
    vent = kw.pop("vent", [(101, h(10), h(110), "InvasiveVent")])
    procs = kw.pop("procs", [(101, Q.ITEM_EXTUBATION, h(110.5))])
    code = kw.pop("code", ())
    return _stays([stay]), _vent(vent), _procs(procs), _code(code)


def test_extubation_and_maintain_cases():
    cases, _ = build_cases(*_one_stay())
    ext = cases[cases.action == 0]
    mnt = cases[cases.action == 1]
    assert len(ext) == 1 and ext.t0.iloc[0] == h(110.5)
    # 유지: t₀ ≥ 입실+48h, ≥ 환기 시작+24h, t₀+1h ≤ 환기 끝, [t₀, t₀+1h]에 발관 없음
    assert mnt.t0.min() == h(48)
    assert mnt.t0.max() == h(109) - pd.Timedelta(hours=1) or mnt.t0.max() <= h(109)
    assert all(mnt.t0 + pd.Timedelta(hours=1) < h(110.5))
    assert (mnt.t0 >= h(34)).all()


def test_extubation_must_match_vent_end():
    cases, flow = build_cases(*_one_stay(procs=[(101, Q.ITEM_EXTUBATION, h(80))]))
    assert (cases.action == 0).sum() == 0
    # 구간 중간의 발관 기록 주변 정시는 유지 사례가 아니다(불일치 표시)
    mnt = cases[cases.action == 1]
    assert not ((mnt.t0 <= h(80)) & (mnt.t0 >= h(79))).any()


def test_extubation_within_2h_of_vent_end_caps_maintain():
    # 계획 발관 108.5h, 환기 구간 끝 110h(1.5h 차이) → 발관 사례, 유지 t₀는 발관 1h 전까지
    cases, _ = build_cases(*_one_stay(procs=[(101, Q.ITEM_EXTUBATION, h(108.5))]))
    assert (cases.action == 0).sum() == 1
    mnt = cases[cases.action == 1]
    assert mnt.t0.max() == h(107)
    # 2h 넘게 차이 나면 발관 사례가 아니다
    cases, _ = build_cases(*_one_stay(procs=[(101, Q.ITEM_EXTUBATION, h(107.5))]))
    assert (cases.action == 0).sum() == 0
    # 구간이 먼저 끝나고 1h 넘게 뒤의 발관 기록은 쓰지 않는다
    cases, _ = build_cases(*_one_stay(procs=[(101, Q.ITEM_EXTUBATION, h(111.5))]))
    assert (cases.action == 0).sum() == 0


def test_dod_only_death_censored_at_icu_discharge():
    # dod만 있고 퇴실(120h) 뒤 날짜 → 사망 결과로 쓰지 않는다
    stay = dict(outtime=h(120), dod=T + pd.Timedelta(days=6))
    cases, _ = build_cases(*_one_stay(stay=stay))
    assert not cases.death_24h.any()
    # deathtime이 있으면 쓴다
    cases, _ = build_cases(*_one_stay(stay=dict(outtime=h(120), deathtime=h(125))))
    assert cases[cases.action == 0].death_24h.all()


def test_exclusions():
    # 기관절개가 70h → 이후 t₀ 없음
    cases, _ = build_cases(*_one_stay(procs=[(101, Q.ITEM_EXTUBATION, h(110.5)), (101, Q.ITEM_TRACHEOSTOMY[0], h(70))]))
    assert (cases.t0 < h(70)).all()
    # 사망 90h → 이후 t₀ 없음
    cases, _ = build_cases(*_one_stay(stay=dict(deathtime=h(90))))
    assert (cases.t0 < h(90)).all() and (cases.action == 0).sum() == 0
    # 퇴실 100h
    cases, _ = build_cases(*_one_stay(stay=dict(outtime=h(100))))
    assert (cases.t0 < h(100)).all()
    # 미성년, 첫 입실 아님
    assert len(build_cases(*_one_stay(stay=dict(age=17.0)))[0]) == 0
    assert len(build_cases(*_one_stay(stay=dict(stay_seq=2)))[0]) == 0


def test_code_status_uses_latest_available_before_t0():
    code = [(11, h(60), "dni"), (11, h(80), "full")]
    cases, _ = build_cases(*_one_stay(code=code))
    excluded = (cases.t0 >= h(60)) & (cases.t0 < h(80))
    assert not excluded.any()
    assert (cases.t0 >= h(80)).any() and (cases.t0 < h(60)).any()


def test_short_ventilation_gives_no_cases():
    cases, _ = build_cases(*_one_stay(vent=[(101, h(40), h(60), "InvasiveVent")], procs=[(101, Q.ITEM_EXTUBATION, h(60))]))
    assert len(cases) == 0


def test_reintubation_outcome():
    vent = [(101, h(10), h(110), "InvasiveVent"), (101, h(110), h(120), "HFNC"), (101, h(120), h(150), "InvasiveVent")]
    cases, _ = build_cases(*_one_stay(vent=vent))
    ext = cases[cases.action == 0].iloc[0]
    assert ext.new_imv_24h and ext.niv_or_hfnc_24h


def test_split_is_patient_level():
    rows = [dict(subject_id=i, hadm_id=10 * i, stay_id=100 + i, intime=h(0), outtime=h(200)) for i in range(40)]
    vent = [(100 + i, h(10), h(110), "InvasiveVent") for i in range(40)]
    cases, _ = build_cases(_stays(rows), _vent(vent), _procs([]), _code())
    cases["split"] = assign_splits(cases, CohortConfig())
    assert cases.groupby("subject_id").split.nunique().max() == 1
    assert set(cases.split) == {"train", "val", "test"}


@pytest.mark.parametrize(
    "value,expected",
    [
        ("Full code", "full"),
        ("DNR / DNI", "dni"),
        ("DNR (do not resuscitate)", "dnr"),
        ("Comfort measures only", "cmo"),
        ("Do not resuscitate (DNR/DNI)", "dni"),
        ("DNAR (DO NOT attempt resuscitation for cardiac arrest) ", "dnr"),
        ("Resuscitate (Full code)", "full"),
        ("???", "unknown"),
    ],
)
def test_classify_code_status(value, expected):
    assert classify_code_status(value) == expected
