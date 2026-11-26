"""시간별 호흡 지원 상태(support_state)·사망 상태와 FiO₂ 환산(project_plan.md 4.4).

support_state: 0 실내 공기, 1 저유량 산소, 2 HFNC, 3 NIV, 4 침습 환기.
- 원천은 mimiciv_derived.ventilation 구간이다(InvasiveVent 4, NonInvasiveVent 3, HFNC 2,
  SupplementalOxygen 1, None 0).
- Tracheostomy 구간: 직전 4시간 안에 환기 모드(Standby·Ambient 제외)가 기록되었으면 4,
  아니면 기기에 따라 HFNC면 2, 그 밖은 1.
- 어느 구간에도 속하지 않는 ICU 안의 시각은 직전 4시간 안의 O2 기기 기록으로 정한다(None 0, 비강 캐뉼라 등
  저유량 기기 1, HFNC 2, BiPAP·CPAP 마스크 3; 기관내관·기관절개관 기록은 쓰지 않는다). 기록이 없으면
  실내 공기(0)로 본다.
  구간 밖 비율을 집계로 보고한다.

FiO₂ 환산(학습 목표용 fio2_effective):
- support_state 0: 생성하지 않는다(생성 후 0.21로 채운다).
- 저유량 산소 + 비강 캐뉼라: 0.21 + 0.04 × O₂ 유량(L/min), 환산값 표시.
- 저유량 산소의 다른 기기, HFNC·NIV·침습 환기: FiO₂ 기록값(223835).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

STATUS_TO_STATE = {
    "None": 0,
    "SupplementalOxygen": 1,
    "HFNC": 2,
    "NonInvasiveVent": 3,
    "InvasiveVent": 4,
}
TRACH = "Tracheostomy"
NON_VENT_MODES = {"Standby", "Ambient"}
NASAL_CANNULA = "Nasal cannula"
HFNC_DEVICE = "High flow nasal cannula"
TRACH_VENT_LOOKBACK = pd.Timedelta(hours=4)
DEVICE_LOOKBACK = pd.Timedelta(hours=12)
ROOM_AIR_FIO2 = 0.21
GAP_DEVICE_LOOKBACK = pd.Timedelta(hours=4)
# 구간 밖 시각에 쓰는 O2 기기 기록 → support_state. 표에 없는 기기는 저유량 산소(1)로 본다.
DEVICE_TO_STATE = {
    "None": 0,
    "High flow nasal cannula": 2,
    "Bipap mask": 3,
    "CPAP mask": 3,
}
# 구간 밖 판정에 쓰지 않는 기기 기록: 인공 기도 자체는 산소 공급 방식을 알려 주지 않고, 발관 직전 기록이
# 남아 발관 직후를 침습 환기로 잘못 잡는다.
GAP_IGNORED_DEVICES = {"Endotracheal tube", "Tracheostomy tube"}


def _asof(points: pd.DataFrame, right: pd.DataFrame, right_time: str, tolerance=None) -> pd.DataFrame:
    """points[stay_id, time]에 대해 right에서 time 이하 가장 늦은 행을 붙인다. 입력 순서를 유지한다."""
    left = points[["stay_id", "time"]].reset_index(drop=True).reset_index()
    left["time"] = pd.to_datetime(left.time).astype("datetime64[ns]")
    r = right.dropna(subset=[right_time]).copy()
    r[right_time] = pd.to_datetime(r[right_time]).astype("datetime64[ns]")
    r["stay_id"] = r.stay_id.astype("int64")
    left["stay_id"] = left.stay_id.astype("int64")
    r = r.sort_values(right_time)
    m = pd.merge_asof(
        left.sort_values("time"), r, left_on="time", right_on=right_time, by="stay_id",
        direction="backward", tolerance=tolerance,
    )
    return m.set_index("index").sort_index()


def state_at(points: pd.DataFrame, vent: pd.DataFrame, text: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """각 (stay_id, time)의 support_state와 구간 포함 여부(False면 실내 공기로 간주한 것)."""
    m = _asof(points, vent[["stay_id", "starttime", "endtime", "ventilation_status"]], "starttime")
    covered = np.array((m.endtime.notna() & (m.time < m.endtime)).to_numpy(), copy=True)
    status = m.ventilation_status.where(covered)
    state = np.array(status.map(STATUS_TO_STATE).to_numpy(dtype=float), copy=True)

    is_trach = (status == TRACH).to_numpy()
    if is_trach.any():
        tp = points[is_trach]
        modes = text[(text["var"] == "ventilator_mode") & ~text.value_text.isin(NON_VENT_MODES)]
        mm = _asof(tp, modes[["stay_id", "charttime"]], "charttime", tolerance=TRACH_VENT_LOOKBACK)
        ventilated = mm.charttime.notna().to_numpy()
        dev = _asof(tp, text[text["var"] == "o2_device"][["stay_id", "charttime", "value_text"]], "charttime",
                    tolerance=DEVICE_LOOKBACK)
        hfnc = (dev.value_text == HFNC_DEVICE).to_numpy()
        state[is_trach] = np.where(ventilated, 4, np.where(hfnc, 2, 1))

    gap = ~covered
    if gap.any():
        gp = points[gap]
        devices = text[(text["var"] == "o2_device") & ~text.value_text.isin(GAP_IGNORED_DEVICES)]
        dev = _asof(gp, devices[["stay_id", "charttime", "value_text"]], "charttime",
                    tolerance=GAP_DEVICE_LOOKBACK).value_text
        mapped = dev.map(DEVICE_TO_STATE)
        mapped = mapped.where(dev.isna() | mapped.notna(), 1)  # 표에 없는 기기 → 1
        state[gap] = mapped.fillna(0).to_numpy()
    return state.astype(np.int8), covered


def hourly_states(
    cases: pd.DataFrame, vent: pd.DataFrame, text: pd.DataFrame, hours: range = range(0, 25)
) -> pd.DataFrame:
    """사례별 t₀ + k시간(k = 0..24)의 support_state와 death.

    - support_state는 ICU 퇴실(censoring) 전까지만 둔다(퇴실 이후는 -1).
    - death는 사망 시각을 알면 24시간까지, dod만 있으면 퇴실 전까지만 둔다(4.4). 모르는 칸은 -1.
    - 사망 이후 support_state는 -1(사망 시각 이후 다른 변수는 지운다).
    """
    k = np.asarray(list(hours))
    n = len(cases)
    idx = np.repeat(np.arange(n), len(k))
    hh = np.tile(k, n)
    c = cases.reset_index(drop=True)
    time = c.t0.to_numpy()[idx] + hh * np.timedelta64(1, "h")
    points = pd.DataFrame({"stay_id": c.stay_id.to_numpy()[idx], "time": time})
    state, covered = state_at(points, vent, text)

    outtime = c.outtime.to_numpy()[idx]
    death = c.death_time.to_numpy()[idx]
    from_dod = c.death_time_from_dod.to_numpy()[idx]
    in_icu = time < outtime
    dead = ~pd.isna(death) & (death <= time)
    death_known = ~from_dod | in_icu  # dod만 있으면 퇴실 전까지만 안다
    death_state = np.where(death_known, dead.astype(np.int8), -1).astype(np.int8)
    support = np.where(in_icu & ~dead, state, -1).astype(np.int8)
    return pd.DataFrame(
        {
            "case": idx,
            "hour": hh.astype(np.int8),
            "support_state": support,
            "interval_covered": covered & in_icu & ~dead,
            "death": death_state,
        }
    )


def fio2_effective(obs: pd.DataFrame, vent: pd.DataFrame, text: pd.DataFrame) -> pd.DataFrame:
    """학습 목표용 FiO₂ 관측. [stay_id, charttime, available_time, value, imputed, support_state]."""
    rec = obs[obs["var"] == "fio2"][["stay_id", "charttime", "available_time", "value"]]
    flow = obs[obs["var"] == "oxygen_flow"][["stay_id", "charttime", "available_time", "value"]]
    devices = text[text["var"] == "o2_device"][["stay_id", "charttime", "value_text"]]

    def annotate(df):
        p = df.rename(columns={"charttime": "time"})
        st, _ = state_at(p, vent, text)
        dev = _asof(p, devices, "charttime", tolerance=DEVICE_LOOKBACK).value_text.to_numpy()
        return st, dev

    out = []
    if len(rec):
        st, dev = annotate(rec)
        keep = (st >= 2) | ((st == 1) & (dev != NASAL_CANNULA))
        r = rec[keep].copy()
        r["imputed"] = False
        r["support_state"] = st[keep]
        out.append(r)
    if len(flow):
        st, dev = annotate(flow)
        keep = (st == 1) & (dev == NASAL_CANNULA)
        f = flow[keep].copy()
        f["value"] = np.clip(ROOM_AIR_FIO2 + 0.04 * f.value.to_numpy(dtype=float), ROOM_AIR_FIO2, 1.0).astype(np.float32)
        f["imputed"] = True
        f["support_state"] = st[keep]
        out.append(f)
    cols = ["stay_id", "charttime", "available_time", "value", "imputed", "support_state"]
    if not out:
        return pd.DataFrame(columns=cols)
    return pd.concat(out, ignore_index=True)[cols].sort_values(["stay_id", "charttime"]).reset_index(drop=True)


def truncate_at_extubation(vent: pd.DataFrame, ext_cases: pd.DataFrame, gap: pd.Timedelta = pd.Timedelta(hours=1)) -> pd.DataFrame:
    """발관 사례의 침습 환기 구간을 발관 시각(t₀)에서 끝낸다.

    파생 구간은 마지막 환기 기록 시각에서 끝나므로 발관 기록보다 최대 2시간 늦게 끝날 수 있다(2.3).
    그대로 두면 발관 직후가 침습 환기(4)로 잡힌다. 바로 다음 구간이 원래 끝 + 1h 안에 시작하면
    그 구간의 시작을 t₀로 당겨 빈틈을 메운다.
    """
    v = vent.copy().reset_index(drop=True)
    e = ext_cases[["stay_id", "vent_start", "t0"]].rename(columns={"vent_start": "starttime"})
    key = v.reset_index().merge(e, on=["stay_id", "starttime"])
    key = key[key.ventilation_status == "InvasiveVent"]
    for _, r in key.iterrows():
        i, t0, old_end = r["index"], r["t0"], v.at[r["index"], "endtime"]
        if t0 >= old_end:
            continue
        v.at[i, "endtime"] = t0
        nxt = v[(v.stay_id == r.stay_id) & (v.starttime >= old_end - gap) & (v.starttime <= old_end + gap)
                & (v.index != i)]
        if len(nxt):
            v.at[nxt.starttime.idxmin(), "starttime"] = t0
    return v


def main(argv=None) -> int:
    """data/m2/hourly_states.parquet, fio2_effective.parquet, support_summary.json을 만든다."""
    import argparse
    import json
    from pathlib import Path

    from ventflow.config.settings import PROJECT_ROOT

    ap = argparse.ArgumentParser(description="시간별 support_state·death와 FiO₂ 환산")
    ap.add_argument("--m1", default=str(PROJECT_ROOT / "data" / "m1"))
    ap.add_argument("--m2", default=str(PROJECT_ROOT / "data" / "m2"))
    ap.add_argument("--chunk", type=int, default=50_000, help="한 번에 처리할 사례 수")
    args = ap.parse_args(argv)
    m1, m2 = Path(args.m1), Path(args.m2)

    ns = "datetime64[ns]"
    cases = pd.read_parquet(m1 / "cases.parquet")
    for c in ("t0", "vent_start", "vent_end", "outtime", "death_time"):
        cases[c] = cases[c].astype(ns)
    vent = pd.read_parquet(m1 / "raw" / "ventilation.parquet")
    vent = vent[vent.stay_id.isin(cases.stay_id.unique())].copy()
    vent["starttime"], vent["endtime"] = vent.starttime.astype(ns), vent.endtime.astype(ns)
    vent = truncate_at_extubation(vent, cases[cases.action == 0])
    text = pd.read_parquet(m2 / "obs_text.parquet")
    text["charttime"] = text.charttime.astype(ns)
    obs = pd.read_parquet(m2 / "obs_chart.parquet", filters=[("var", "in", ["fio2", "oxygen_flow"])])
    for c in ("charttime", "available_time"):
        obs[c] = obs[c].astype(ns)

    from tqdm import tqdm

    parts = []
    for s in tqdm(range(0, len(cases), args.chunk), desc="시간별 상태", unit="묶음"):
        h = hourly_states(cases.iloc[s : s + args.chunk], vent, text)
        h["case"] += s
        parts.append(h)
    hourly = pd.concat(parts, ignore_index=True)
    hourly.to_parquet(m2 / "hourly_states.parquet", index=False)

    fio2 = fio2_effective(obs, vent, text)
    fio2.to_parquet(m2 / "fio2_effective.parquet", index=False)

    summary = summarize(cases, hourly, fio2)
    (m2 / "support_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _share(x: pd.Series, min_cell: int = 10):
    n = len(x)
    if n < min_cell:
        return None
    vc = x.value_counts()
    return {str(k): (round(v / n, 4) if v >= min_cell else f"<{min_cell}") for k, v in sorted(vc.items())}


def summarize(cases: pd.DataFrame, hourly: pd.DataFrame, fio2: pd.DataFrame) -> dict:
    action = cases.action.to_numpy()[hourly.case.to_numpy()]
    out: dict = {"support_state_by_hour": {}, "death_unknown_share": {}}
    for a, name in ((0, "extubation"), (1, "maintain")):
        h = hourly[action == a]
        out["support_state_by_hour"][name] = {
            int(k): _share(g.support_state[g.support_state >= 0]) for k, g in h.groupby("hour") if k in (0, 1, 2, 6, 12, 24)
        }
        alive = h[h.support_state >= 0]
        out.setdefault("outside_interval_share", {})[name] = round(float((~alive.interval_covered).mean()), 4)
        out["death_unknown_share"][name] = round(float((h.death < 0).mean()), 4)
    out["fio2_effective"] = {
        "rows": int(len(fio2)),
        "imputed_from_nasal_cannula_flow": round(float(fio2.imputed.mean()), 4) if len(fio2) else None,
        "by_support_state": _share(fio2.support_state),
    }
    return out


if __name__ == "__main__":
    raise SystemExit(main())
