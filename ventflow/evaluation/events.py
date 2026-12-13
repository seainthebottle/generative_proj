"""생성 후처리와 event 판정(project_plan.md 4.4, 7장 event 지표).

궤적은 (질의 시각 t[h], 변수 이름, 값[n, Q](원래 단위))로 다룬다. 생성 표본(n개)과 실제 관측(n = 1)에 같은
함수를 적용해, 관측과 생성의 측정 밀도가 같은 조건에서 event를 판정한다(4.4 "평가(관측 대비)").

후처리(postprocess):
- death: 반올림 → 시각 순 누적 최대값(한 번 1이면 계속 1). 처음 1이 된 정각 h 이후(t ≥ h)의 다른 변수는
  clear_after_death일 때 NaN으로 지운다. 사망은 (h−1, h] 안 어딘가에 일어났으므로 h 이후만 지운다.
- FiO₂: 그 시각의 support_state가 0(실내 공기)이면 0.21. 시각 t의 상태는 정각 ⌈t⌉의 시간별 상태로 읽는다.

event(처음 일어난 시각, 없으면 inf):
- death: death가 처음 1이 된 정각.
- reintubation: 발관 경로에서 support_state = 4가 처음 된 정각. 유지 경로에서는 정의하지 않는다(NaN).
- rescue_ventilation: 발관 경로에서 support_state ≥ 3이 처음 된 정각. 유지 경로에서는 NaN.
- respiratory_failure: 아래 하나 이상(4.4). respiratory_failure_2plus: 서로 다른 기준 둘 이상(민감도 분석).
  - 고탄산성: 같은 시각(같은 검체)의 pH < 7.35 이고 PaCO₂ > 45 mmHg.
  - 저산소성: FiO₂ ≥ 0.4에서 SpO₂ 시간 중앙값 < 90%가 2시간 연속, 또는 PaO₂ < 60 mmHg(1회).
  - 빈호흡: RR 시간 중앙값 > 35/min이 2시간 연속.
  시간 구간은 (h−1, h]를 정각 h로 묶는다. 값이 없는 시간은 기준을 만족하지 않는 것으로 본다.
  FiO₂는 그 시간 FiO₂ 값의 중앙값, 없으면 직전 시간의 값을 이어 쓰고, 실내 공기 시간은 0.21이다.
  유지 경로(침습 환기 중)에서는 의미가 다르다(4.4). 두 전략의 확률을 직접 비교해 해석하지 않는다.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

HOURS = 24
EVENTS = ("death", "reintubation", "rescue_ventilation", "respiratory_failure", "respiratory_failure_2plus")
# respiratory_failure의 기준별 분해(진단용). 어느 기준이 판정을 만드는지 본다.
RF_CRITERIA = ("rf_hypercapnic", "rf_hypoxemic_spo2", "rf_hypoxemic_pao2", "rf_tachypnea")
EXTUBATION_ONLY = ("reintubation", "rescue_ventilation")
MIN_CELL = 10


def _hour_of(t: np.ndarray) -> np.ndarray:
    """(h−1, h] → h, 1..24로 제한."""
    return np.clip(np.ceil(np.asarray(t) - 1e-9).astype(int), 1, HOURS)


def hourly(times, names, values, var: str, how: str = "last") -> np.ndarray:
    """[n, 25] 시간별 값(0열은 비움). how='last': 그 정각의 질의 값(시간별 상태), 'median': (h−1, h] 중앙값."""
    n = values.shape[0]
    out = np.full((n, HOURS + 1), np.nan)
    m = np.flatnonzero(names == var)
    if not len(m):
        return out
    t = times[m]
    if how == "last":
        for j in m[np.argsort(t, kind="stable")]:
            h = times[j]
            if abs(h - round(h)) < 1e-6 and 1 <= round(h) <= HOURS:
                out[:, int(round(h))] = values[:, j]
        return out
    hrs = _hour_of(t)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # 사망 뒤 지운 표본은 그 시간이 전부 NaN
        for h in np.unique(hrs):
            out[:, h] = np.nanmedian(values[:, m[hrs == h]], axis=1)
    return out


def _first_hour(mask: np.ndarray) -> np.ndarray:
    """[n, 25] bool → 처음 True인 정각(없으면 inf)."""
    any_ = mask.any(axis=1)
    return np.where(any_, mask.argmax(axis=1).astype(float), np.inf)


def postprocess(times, names, values, clear_after_death: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """4.4의 사후 제약. (값[n, Q], 사망 정각[n](없으면 inf))."""
    times, names = np.asarray(times, float), np.asarray(names)
    v = np.array(values, dtype=float, copy=True)
    n = v.shape[0]
    death_h = np.full(n, np.inf)
    d = np.flatnonzero(names == "death")
    if len(d):
        o = d[np.argsort(times[d], kind="stable")]
        dv = np.clip(np.rint(np.nan_to_num(v[:, o], nan=0.0)), 0, 1)
        dv = np.maximum.accumulate(dv, axis=1)
        v[:, o] = dv
        hit = dv > 0
        death_h = np.where(hit.any(axis=1), times[o][hit.argmax(axis=1)], np.inf)
        if clear_after_death:
            other = names != "death"
            v[:, other] = np.where(times[other][None, :] >= death_h[:, None], np.nan, v[:, other])
    f = np.flatnonzero(names == "fio2")
    if len(f):
        ss = hourly(times, names, v, "support_state")
        state = ss[:, _hour_of(times[f])]  # [n, |f|]
        v[:, f] = np.where(np.rint(state) == 0, 0.21, v[:, f])
    return v, death_h


def abg_schedule(every: float, horizon: int = HOURS) -> np.ndarray:
    """격자 생성의 ABG 판정 시각: every, 2·every, …(≤ horizon)."""
    return np.arange(every, horizon + 1e-9, every, dtype=float)


def detect_events(times, names, values, strategy: int, abg_times=None) -> dict[str, np.ndarray]:
    """표본별 event 처음 시각(h, 없으면 inf, 정의되지 않으면 NaN). values는 postprocess를 거친 값.

    abg_times: 주면 ABG 기준(PaO₂ < 60, 고탄산성)을 이 시각의 pH·PaCO₂·PaO₂에서만 판정한다. 격자 생성은 ABG를
    매시간 내므로, 그대로 쓰면 실제(하루 몇 번 측정)보다 판정 기회가 많아 관측과 비교할 수 없다(4.4).
    None이면 있는 ABG 값을 모두 쓴다(실제 관측, 실제 질의 생성).
    """
    times, names = np.asarray(times, float), np.asarray(names)
    if abg_times is None:
        on_abg = np.ones(len(times), dtype=bool)
    else:
        on_abg = np.isin(np.round(times, 4), np.round(np.asarray(abg_times, float), 4))
    v = np.asarray(values, float)
    n = v.shape[0]
    out: dict[str, np.ndarray] = {}
    ss = hourly(times, names, v, "support_state")
    death = hourly(times, names, v, "death")
    out["death"] = _first_hour(death >= 0.5)
    for ev, cond in (("reintubation", np.rint(ss) >= 4), ("rescue_ventilation", np.rint(ss) >= 3)):
        out[ev] = _first_hour(cond) if strategy == 0 else np.full(n, np.nan)

    # FiO₂: 시간 중앙값 → 직전 값 이어 쓰기 → 실내 공기 0.21
    fio2 = hourly(times, names, v, "fio2", how="median")
    for h in range(2, HOURS + 1):
        fio2[:, h] = np.where(np.isnan(fio2[:, h]), fio2[:, h - 1], fio2[:, h])
    fio2 = np.where(np.rint(ss) == 0, 0.21, fio2)
    with np.errstate(invalid="ignore"):
        two = lambda m: _first_hour(np.concatenate([np.zeros((n, 1), bool), m[:, 1:] & m[:, :-1]], axis=1))  # noqa: E731
        spo2 = hourly(times, names, v, "spo2", how="median")
        rr = hourly(times, names, v, "rr", how="median")
        t_tachy = two(rr > 35)
        t_hypox_spo2 = two((spo2 < 90) & (fio2 >= 0.4))

    t_pao2 = np.full(n, np.inf)
    p = np.flatnonzero((names == "pao2") & on_abg)
    for j in p[np.argsort(times[p], kind="stable")]:
        hit = (v[:, j] < 60) & (fio2[:, _hour_of(times[j])] >= 0.4)
        t_pao2 = np.where(hit & np.isinf(t_pao2), times[j], t_pao2)
    t_hyper = np.full(n, np.inf)
    ph, pc = np.flatnonzero((names == "ph") & on_abg), np.flatnonzero((names == "paco2") & on_abg)
    for j in ph[np.argsort(times[ph], kind="stable")]:
        same = pc[np.abs(times[pc] - times[j]) < 1e-4]
        if not len(same):
            continue
        hit = (v[:, j] < 7.35) & (v[:, same[0]] > 45)
        t_hyper = np.where(hit & np.isinf(t_hyper), times[j], t_hyper)

    out.update(rf_hypercapnic=t_hyper, rf_hypoxemic_spo2=t_hypox_spo2, rf_hypoxemic_pao2=t_pao2, rf_tachypnea=t_tachy)
    crit = np.stack([t_hyper, np.minimum(t_hypox_spo2, t_pao2), t_tachy], axis=1)  # [n, 3]
    out["respiratory_failure"] = crit.min(axis=1)
    srt = np.sort(crit, axis=1)
    out["respiratory_failure_2plus"] = srt[:, 1]  # 두 번째로 만족한 기준의 시각
    # 사망 뒤에는 판정하지 않는다(값이 지워져 있어 자연히 그렇다)
    return out


def observed_outcome(event_time: float, follow_h: float) -> float:
    """관측 event: 추적 안에 일어나면 1, 24h를 다 추적했는데 없으면 0, 그 전에 추적이 끝나면 NaN(censoring)."""
    if np.isnan(event_time):
        return np.nan
    if event_time <= min(follow_h, HOURS):
        return 1.0
    return 0.0 if follow_h >= HOURS else np.nan


def follow_up_hours(times, names) -> dict[str, float]:
    """실제 사례의 추적 길이: support_state·생리값은 시간별 상태가 있는 마지막 정각, death는 death 질의의 마지막 정각."""
    times, names = np.asarray(times, float), np.asarray(names)
    last = lambda var: float(times[names == var].max()) if (names == var).any() else 0.0  # noqa: E731
    ss_f = last("support_state")
    return {"death": last("death"), "reintubation": ss_f, "rescue_ventilation": ss_f,
            "respiratory_failure": ss_f, "respiratory_failure_2plus": ss_f, **{c: ss_f for c in RF_CRITERIA}}


def event_auroc(p: np.ndarray, observed: np.ndarray) -> float:
    """사례별 생성 확률로 실제 event를 가려내는 AUROC(동점은 절반). 한쪽 범주뿐이면 NaN.

    모든 사례에 같은 확률을 내는 관측 비율 기준선은 0.5이므로, 기준선이 결정을 아는지와 상관없이 환자별 구분만 잰다.
    """
    pos, neg = p[observed == 1], p[observed == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    greater = (pos[:, None] > neg[None, :]).mean()
    ties = (pos[:, None] == neg[None, :]).mean()
    return round(float(greater + 0.5 * ties), 4)


def summarize_events(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """사례별 표 [subject_id, action, event, p, observed] → (요약, 보정 구간표).

    요약은 환자 평균(2.3). observed가 NaN(censoring)인 사례는 관측 발생률·Brier에서 빼고 그 비율을 보고한다.
    10명 미만 셀은 감춘다.
    """
    rows, cal = [], []
    bins = [0, 0.02, 0.05, 0.1, 0.2, 0.4, 1.0001]
    for (action, ev), g in df.groupby(["action", "event"]):
        g = g[g.p.notna()]
        if not len(g):
            continue
        elig = g[g.observed.notna()]
        n_pt = elig.subject_id.nunique()
        row = {"action": action, "event": ev, "cases": len(g), "censored_frac": round(float(g.observed.isna().mean()), 4)}
        row["predicted_all"] = round(float(g.groupby("subject_id").p.mean().mean()), 4)
        if n_pt < MIN_CELL:
            row["patients"] = f"<{MIN_CELL}"
            rows.append(row)
            continue
        pm = elig.assign(brier=(elig.p - elig.observed) ** 2).groupby("subject_id")[["p", "observed", "brier"]].mean().mean()
        row.update(patients=int(n_pt), predicted=round(float(pm.p), 4), observed_rate=round(float(pm.observed), 4),
                   brier=round(float(pm.brier), 4),
                   brier_base=round(float(pm.observed * (1 - pm.observed)), 4),  # 발생률만 맞히는 기준선
                   auroc=event_auroc(elig.p.to_numpy(), elig.observed.to_numpy()))
        rows.append(row)
        b = pd.cut(elig.p, bins, right=False, labels=[f"{bins[i]}-{min(bins[i + 1], 1):g}" for i in range(len(bins) - 1)])
        for lab, gb in elig.groupby(b, observed=True):
            ok = gb.subject_id.nunique() >= MIN_CELL
            cal.append({"action": action, "event": ev, "bin": str(lab), "cases": len(gb) if ok else f"<{MIN_CELL}",
                        "predicted": round(float(gb.p.mean()), 4) if ok else None,
                        "observed_rate": round(float(gb.observed.mean()), 4) if ok else None})
    return pd.DataFrame(rows), pd.DataFrame(cal)
