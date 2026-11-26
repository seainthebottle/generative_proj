"""유도 지표 이력 토큰(strategy_v8, train --derived-inputs): 짝지은 관측으로 만든 P/F, S/F, ROX, VE_corr, f/VT.

기준 측정마다 짝 변수의 직전 값(기준 시각 이전, 허용 간격 안)을 붙여 한 관측을 만든다. 시각은 기준 측정의 시각,
저장 시각(available_time)은 두 값 중 늦은 쪽이다. 그래서 t₀까지 저장된 값만 쓰는 이력 규칙(4.1)이 그대로 지켜진다.
걸러내기(evaluation/extra_features.derived_features)와 같은 정의다.

- pf_ratio = PaO₂ / FiO₂: PaO₂마다 직전 2시간 안 FiO₂(출력 변수 FiO₂, 기기별 환산값).
- sf_ratio = SpO₂ / FiO₂: SpO₂ ≤ 97%인 측정만(그 위는 FiO₂만 반영한다).
- rox = (SpO₂ / FiO₂) / RR: S/F마다 직전 1시간 안 RR(출력 변수 RR 정의).
- ve_corr = 분당 환기량(L/min) × PaCO₂ / 40: PaCO₂마다 직전 2시간 안 분당 환기량.
- f_vt = 장비 총 RR / 자발 일회 호흡량(L): 자발 일회 호흡량(≥ 50 mL)마다 직전 30분 안 총 RR.

학습 때 이력 관측에 붙이면 특성 공간(hist_vars)에 들어가고, CaseAssembler가 특성 공간에 이 변수가 있으면 같은
규칙으로 다시 만든다(평가·검토 화면도 같은 입력을 받는다).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DERIVED = ("pf_ratio", "sf_ratio", "rox", "ve_corr", "f_vt")
NEEDS_HIST = ("minute_volume", "tidal_volume_spontaneous", "respiratory_rate_total")  # 이력 관측(obs)에서
NEEDS_TARGET = ("pao2", "fio2", "spo2", "rr", "paco2")  # 출력 변수 관측(target_obs)에서
FIO2_GAP = pd.Timedelta(hours=2)
RR_GAP = pd.Timedelta(hours=1)
VT_GAP = pd.Timedelta(minutes=30)
SF_SPO2_MAX = 97.0
VT_MIN_ML = 50.0
COLS = ["stay_id", "var", "charttime", "available_time", "value"]


def _pair(base: pd.DataFrame, other: pd.DataFrame, gap: pd.Timedelta) -> pd.DataFrame:
    """base 행마다 other의 직전 값(같은 입실, 간격 ≤ gap). → base 열 + value_o, available_time(늦은 쪽)."""
    if not len(base) or not len(other):
        return base.iloc[:0].assign(value_o=np.array([], float))
    b = base.sort_values("charttime", kind="stable")
    o = other[["stay_id", "charttime", "available_time", "value"]].rename(
        columns={"charttime": "ct_o", "available_time": "av_o", "value": "value_o"}).sort_values("ct_o", kind="stable")
    m = pd.merge_asof(b, o, left_on="charttime", right_on="ct_o", by="stay_id", direction="backward", tolerance=gap)
    m = m[m.value_o.notna()]
    m["available_time"] = m[["available_time", "av_o"]].max(axis=1)
    return m.drop(columns=["ct_o", "av_o"])


def derived_obs(hist_obs: pd.DataFrame, target_obs: pd.DataFrame, names=DERIVED) -> pd.DataFrame:
    """유도 지표 관측 [stay_id, var, charttime, available_time, value]."""
    names = [n for n in names if n in DERIVED]
    t = target_obs[target_obs["var"].isin(NEEDS_TARGET)]
    h = hist_obs[hist_obs["var"].isin(NEEDS_HIST)]
    g = {v: d[COLS] for v, d in pd.concat([t, h], ignore_index=True)[COLS].groupby("var")}
    empty = pd.DataFrame(columns=COLS)
    get = lambda v: g.get(v, empty)  # noqa: E731
    parts = []

    def emit(name, df, value):
        ok = np.isfinite(value) & (value > 0)
        parts.append(df.loc[ok, ["stay_id", "charttime", "available_time"]].assign(var=name, value=value[ok])[COLS])

    if "pf_ratio" in names:
        m = _pair(get("pao2"), get("fio2"), FIO2_GAP)
        emit("pf_ratio", m, (m.value / m.value_o).to_numpy(float))
    if "sf_ratio" in names or "rox" in names:
        sp = get("spo2")
        m = _pair(sp[sp.value <= SF_SPO2_MAX], get("fio2"), FIO2_GAP)
        sf = (m.value / m.value_o).to_numpy(float)
        if "sf_ratio" in names:
            emit("sf_ratio", m, sf)
        if "rox" in names:
            base = m[["stay_id", "charttime", "available_time"]].assign(value=sf)
            r = _pair(base, get("rr"), RR_GAP)
            emit("rox", r, (r.value / r.value_o.where(r.value_o > 0)).to_numpy(float))
    if "ve_corr" in names:
        m = _pair(get("paco2"), get("minute_volume"), FIO2_GAP)
        emit("ve_corr", m, (m.value_o * m.value / 40.0).to_numpy(float))
    if "f_vt" in names:
        vt = get("tidal_volume_spontaneous")
        m = _pair(vt[vt.value >= VT_MIN_ML], get("respiratory_rate_total"), VT_GAP)
        emit("f_vt", m, (m.value_o / (m.value / 1000.0)).to_numpy(float))
    if not parts:
        return empty
    out = pd.concat(parts, ignore_index=True)
    out["stay_id"] = out.stay_id.astype(hist_obs.stay_id.dtype)
    return out
