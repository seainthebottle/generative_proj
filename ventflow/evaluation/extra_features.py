"""분석 전용 추가 입력(data/m2/extra, ne_equivalent) → 사례별 이력 특성. 급변 예측 비교(evaluation/abrupt.py
--extra)에만 쓴다. 모델 입력이 아니다.

묶음과 특성(모두 t₀ 시점에 알 수 있는 값만):
- vaso(승압제, 노르에피네프린 환산): 파생 구간에 저장 시각이 없어 t₀ − 1h까지만 쓴다(project_plan.md 4.1과 같은 처리).
  지금 용량, 24시간 최대 용량, 24시간 중 투여 시간.
- sed(진정제·마약성 진통제, 묶음별): available_time ≤ t₀인 투여만, 끝 시각은 t₀에서 자른다. 24시간 중 투여 시간,
  마지막 투여가 끝난 뒤 지난 시간(지금 투여 중이면 0, 24시간 안에 없으면 결측).
- comorbid(이전 입원 진단 코드): 동반 질환 표시와 이전 입원 수.
- wean(SBT·NIF·RSBI·cuff leak, 전략 연관): 24시간 안 기록 수, 마지막 수치, 마지막 기록 뒤 지난 시간.
- derived(P/F, S/F, ROX, VE_corr), fvt(f/VT): 이력에서 짝지은 값의 마지막·평균·최악값·기울기(derived_features).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SED_GROUPS = ("propofol", "dexmedetomidine", "benzodiazepine", "opioid", "ketamine")
WEAN_GROUPS = ("sbt", "nif", "rsbi", "cuff_leak")
COMORBID_COLS = ("copd", "asthma", "chf", "neuromuscular", "obesity", "osa", "ckd")
H = pd.Timedelta(hours=1)


class ExtraInputs:
    def __init__(self, m2: Path):
        extra = m2 / "extra"
        if not extra.exists():
            raise FileNotFoundError(f"{extra}가 없습니다. 먼저 python -m ventflow.data.extra_inputs 를 실행하세요.")
        self.ne = self._by_stay(pd.read_parquet(m2 / "ne_equivalent.parquet"))
        self.sed = self._by_stay(pd.read_parquet(extra / "sedation.parquet"))
        self.wean = self._by_stay(pd.read_parquet(extra / "weaning.parquet"))
        self.com = pd.read_parquet(extra / "comorbid.parquet").set_index("hadm_id")

    @staticmethod
    def _by_stay(df: pd.DataFrame) -> dict:
        return {int(k): g for k, g in df.groupby("stay_id")} if len(df) else {}

    def features(self, stay_id: int, hadm_id, t0: pd.Timestamp) -> dict:
        out = {}
        out.update(vaso_features(self.ne.get(int(stay_id)), t0))
        out.update(sedation_features(self.sed.get(int(stay_id)), t0))
        out.update(weaning_features(self.wean.get(int(stay_id)), t0))
        out.update(comorbid_features(self.com, hadm_id))
        return out


def _overlap_hours(start: pd.Series, end: pd.Series, lo: pd.Timestamp, hi: pd.Timestamp) -> float:
    s = start.clip(lower=lo)
    e = end.clip(upper=hi)
    return float(((e - s) / H).clip(lower=0).sum())


def vaso_features(g: pd.DataFrame | None, t0: pd.Timestamp) -> dict:
    hi = t0 - H  # 저장 시각이 없는 파생 구간: t₀ − 1h까지만
    lo = hi - 24 * H
    out = {"x_vaso_now": 0.0, "x_vaso_max24": 0.0, "x_vaso_hours24": 0.0}
    if g is None or not len(g):
        return out
    g = g[(g.starttime <= hi) & (g.endtime >= lo)]
    if not len(g):
        return out
    now = g[(g.starttime <= hi) & (g.endtime >= hi)]
    out["x_vaso_now"] = float(now.ne_equivalent.max()) if len(now) else 0.0
    out["x_vaso_max24"] = float(g.ne_equivalent.max())
    out["x_vaso_hours24"] = _overlap_hours(g.starttime, g.endtime, lo, hi)
    return out


def sedation_features(g: pd.DataFrame | None, t0: pd.Timestamp) -> dict:
    lo = t0 - 24 * H
    out = {}
    if g is not None and len(g):
        g = g[(g.available_time <= t0) & (g.starttime <= t0) & (g.endtime >= lo)]
    for grp in SED_GROUPS:
        out[f"x_sed_{grp}_hours24"] = 0.0
        out[f"x_sed_{grp}_since"] = np.nan
        if g is None or not len(g):
            continue
        d = g[g.group == grp]
        if not len(d):
            continue
        out[f"x_sed_{grp}_hours24"] = _overlap_hours(d.starttime, d.endtime, lo, t0)
        last_end = min(d.endtime.max(), t0)
        out[f"x_sed_{grp}_since"] = float((t0 - last_end) / H)
    out["x_sed_any_hours24"] = float(sum(out[f"x_sed_{g}_hours24"] for g in SED_GROUPS))
    return out


def weaning_features(g: pd.DataFrame | None, t0: pd.Timestamp) -> dict:
    lo = t0 - 24 * H
    out = {}
    if g is not None and len(g):
        g = g[(g.available_time <= t0) & (g.charttime <= t0) & (g.charttime >= lo)]
    for grp in WEAN_GROUPS:
        out[f"x_wean_{grp}_n24"] = 0.0
        out[f"x_wean_{grp}_last"] = np.nan
        out[f"x_wean_{grp}_since"] = np.nan
        if g is None or not len(g):
            continue
        d = g[g.group == grp].sort_values("charttime")
        if not len(d):
            continue
        out[f"x_wean_{grp}_n24"] = float(len(d))
        num = d.valuenum.dropna()
        if len(num):
            out[f"x_wean_{grp}_last"] = float(num.iloc[-1])
        out[f"x_wean_{grp}_since"] = float((t0 - d.charttime.iloc[-1]) / H)
    return out


def comorbid_features(com: pd.DataFrame, hadm_id) -> dict:
    if hadm_id is None or pd.isna(hadm_id) or int(hadm_id) not in com.index:
        return {f"x_com_{c}": np.nan for c in COMORBID_COLS} | {"x_com_n_prior": np.nan}
    r = com.loc[int(hadm_id)]
    return {f"x_com_{c}": float(r[c]) for c in COMORBID_COLS} | {"x_com_n_prior": float(r.n_prior_admissions)}


# ----------------------------------------------------------------------------- 유도 지표(짝지은 이력 값)
# 이력은 {변수: (t₀ 기준 상대 시각 h, 값)}이고 t₀까지 저장된 값만 담겨 있다(ReviewContext.display와 같은 규칙).
# 기준 측정마다 짝 변수의 직전 값(기준 시각 이전, 허용 간격 안)을 붙인다. 짝 값의 저장 시각도 t₀ 이전이다.
DERIVED_VARS = ("minute_volume", "tidal_volume_spontaneous", "respiratory_rate_total")  # 출력 변수 밖에서 더 필요한 이력
FIO2_GAP_H = 2.0
RR_GAP_H = 1.0
VT_GAP_H = 0.5
SF_SPO2_MAX = 97.0  # 그 위는 산소 해리 곡선이 평탄해 S/F가 FiO₂만 반영한다


def _pair(hist: dict, base: str, other: str, gap: float):
    """base 측정마다 other의 직전 값(간격 ≤ gap). → (base 시각, base 값, other 값). 짝이 없으면 other는 NaN."""
    if base not in hist:
        return np.array([]), np.array([]), np.array([])
    tb, xb = (np.asarray(a, float) for a in hist[base])
    if other not in hist or not len(hist[other][0]):
        return tb, xb, np.full(len(tb), np.nan)
    to, xo = (np.asarray(a, float) for a in hist[other])
    o = np.argsort(to, kind="stable")
    to, xo = to[o], xo[o]
    i = np.searchsorted(to, tb, side="right") - 1
    ok = (i >= 0) & (tb - to[np.clip(i, 0, None)] <= gap)
    return tb, xb, np.where(ok, xo[np.clip(i, 0, None)], np.nan)


def _summ(prefix: str, t: np.ndarray, x: np.ndarray, worst: str) -> dict:
    """지표 시계열 → 마지막 값, 6·24시간 평균, 24시간 최악값(worst = min|max), 6시간 기울기, 24시간 측정 수."""
    m = np.isfinite(x) & (t >= -24)
    t, x = t[m], x[m]
    out = {f"{prefix}_last": float(x[np.argmax(t)]) if len(t) else np.nan,
           f"{prefix}_mean24": float(x.mean()) if len(x) else np.nan,
           f"{prefix}_worst24": float(getattr(x, worst)()) if len(x) else np.nan,
           f"{prefix}_n24": float(len(x))}
    m6 = t >= -6
    out[f"{prefix}_mean6"] = float(x[m6].mean()) if m6.any() else np.nan
    out[f"{prefix}_slope6"] = (float(np.polyfit(t[m6], x[m6], 1)[0])
                               if m6.sum() >= 3 and np.ptp(t[m6]) > 0 else np.nan)
    return out


def derived_features(hist: dict) -> dict:
    """P/F, S/F, ROX, 보정 분당 환기량(VE × PaCO₂ / 40), f/VT.

    - P/F = PaO₂ / FiO₂: PaO₂마다 직전 2시간 안 FiO₂(환산값).
    - S/F = SpO₂ / FiO₂: SpO₂ ≤ 97%인 측정만.
    - ROX = (SpO₂ / FiO₂) / RR: S/F에 직전 1시간 안 RR(출력 RR 정의: 침습 환기 중 장비 총 RR).
    - VE_corr = VE(L/min) × PaCO₂ / 40: PaCO₂마다 직전 2시간 안 분당 환기량. ventilatory ratio는 예측 체중(키)이
      필요한데 키를 추출하지 않아 이것으로 대신한다.
    - f/VT = 장비 총 RR / 자발 일회 호흡량(L): 자발 일회 호흡량마다 직전 30분 안 총 RR. 자발 일회 호흡량은 압력
      지원 등 자발 호흡 모드에서만 기록된다.
    """
    out = {}
    t, pao2, fio2 = _pair(hist, "pao2", "fio2", FIO2_GAP_H)
    out |= _summ("x_der_pf", t, pao2 / fio2, "min")
    t, spo2, fio2 = _pair(hist, "spo2", "fio2", FIO2_GAP_H)
    keep = spo2 <= SF_SPO2_MAX
    t, sf = t[keep], (spo2 / fio2)[keep]
    out |= _summ("x_der_sf", t, sf, "min")
    t_rr, _, rr = _pair({"sf": (t, sf), **{k: v for k, v in hist.items() if k == "rr"}}, "sf", "rr", RR_GAP_H)
    out |= _summ("x_der_rox", t_rr, sf / np.where(rr > 0, rr, np.nan), "min")
    t, paco2, ve = _pair(hist, "paco2", "minute_volume", FIO2_GAP_H)
    out |= _summ("x_der_vecorr", t, ve * paco2 / 40.0, "max")
    t, vt, rrt = _pair(hist, "tidal_volume_spontaneous", "respiratory_rate_total", VT_GAP_H)
    out |= _summ("x_fvt", t, rrt / np.where(vt > 0, vt / 1000.0, np.nan), "max")
    return out


# 비교할 특성 묶음(이름 앞부분). wean은 의료진이 발관을 고려할 때 시행하는 기록이라 전략과 연관된다(계획서 4.1).
GROUPS = {"vaso": "x_vaso_", "sed": "x_sed_", "comorbid": "x_com_", "wean": "x_wean_", "derived": "x_der_", "fvt": "x_fvt_"}
LEAKY = ("wean",)
