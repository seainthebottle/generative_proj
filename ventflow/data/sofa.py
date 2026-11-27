"""발관 전 SOFA subscore 및 삽관·중환자실 재원 맥락 추출.

    python -m ventflow.data.sofa            # data/m2/sofa_raw.parquet 캐시가 있으면 재사용
    python -m ventflow.data.sofa --refresh  # PostgreSQL mimiciv_derived.sofa에서 다시 조회

산출(data/m2/):
- sofa_raw.parquet: 코호트 입실의 시간별 SOFA 원자료 캐시
- sofa_obs.parquet: 6개 SOFA subscore의 변화점(및 최대 8시간 간격) 이력 토큰 관측
- case_pre_context.parquet: 사례(cases.parquet 행 순서)별 t₀ 이전 SOFA subscore 6종·총점·24h 변화량,
  중환자실 입실 경과 시간, 삽관 지속/누적 시간, 입실 후 삽관까지 걸린 시간, 삽관 시각대(sin/cos)
- sofa_report.json: 전략별 집계 요약(화면에는 집계만 출력, 2.5)

누출 방지:
- mimiciv_derived.sofa는 1시간 창 (starttime, endtime]의 24시간 최악값이며 lab/승압제 저장 시각을
  따로 거르지 않으므로, available_time = endtime + 1h로 두어 t₀ 직전 1시간 안의 미저장 검사 누출을 막는다.
- procedureevents 삽관 시술(224385)은 storetime ≤ t₀인 기록만 참조하고, 없으면 vent_start를 쓴다.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ventflow.config.settings import PROJECT_ROOT, load_db_settings
from ventflow.data import queries as Q

SOFA_SUBSCORES = (
    "sofa_resp",
    "sofa_coag",
    "sofa_liver",
    "sofa_cv",
    "sofa_cns",
    "sofa_renal",
)
_DB_TO_COL = {
    "respiration_24hours": "sofa_resp",
    "coagulation_24hours": "sofa_coag",
    "liver_24hours": "sofa_liver",
    "cardiovascular_24hours": "sofa_cv",
    "cns_24hours": "sofa_cns",
    "renal_24hours": "sofa_renal",
    "sofa_24hours": "sofa_total",
}
CONTEXT_NUM_COLS = (
    *SOFA_SUBSCORES,
    "sofa_total",
    "sofa_delta_24h",
    "sofa_max_48h",
    "intub_elapsed_log1p_h",
    "cum_imv_log1p_h",
    "pre_intub_icu_log1p_h",
    "intub_hour_sin",
    "intub_hour_cos",
    "t0_hour_sin",
    "t0_hour_cos",
)
NS = "datetime64[ns]"
HOUR_NS = np.int64(3_600_000_000_000)
AVAIL_BUFFER_H = 1.0
MAX_TOKEN_GAP_H = 8.0


def fetch_sofa(stay_ids: list[int], raw_path: Path, refresh: bool = False) -> pd.DataFrame:
    if not refresh and raw_path.exists():
        print(f"SOFA 원자료 캐시 사용: {raw_path}", flush=True)
        return pd.read_parquet(raw_path)

    from ventflow.data.db import connect

    s = load_db_settings()
    sql = f"""
        select stay_id, starttime, endtime,
               respiration_24hours, coagulation_24hours, liver_24hours,
               cardiovascular_24hours, cns_24hours, renal_24hours, sofa_24hours
        from {s.schema_derived}.sofa
        where stay_id = any(%s)
        order by stay_id, endtime
    """
    with connect(s) as conn:
        cur = conn.execute(sql, (stay_ids,))
        df = pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])
    df = df.rename(columns=_DB_TO_COL)
    for c in ("starttime", "endtime"):
        df[c] = pd.to_datetime(df[c]).astype(NS)
    for c in (*SOFA_SUBSCORES, "sofa_total"):
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0).astype(np.float32)
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(raw_path, index=False)
    return df


def build_sofa_obs(sofa: pd.DataFrame) -> pd.DataFrame:
    """각 subscore가 바뀌거나 마지막 토큰 뒤 8시간이 지났을 때만 이력 토큰을 만든다."""
    if sofa.empty:
        return pd.DataFrame(columns=["stay_id", "var", "charttime", "available_time", "value"])
    sofa = sofa.sort_values(["stay_id", "endtime"], kind="stable")
    sid = sofa.stay_id.to_numpy()
    et = sofa.endtime.to_numpy(NS)
    av = (sofa.endtime + pd.Timedelta(hours=AVAIL_BUFFER_H)).to_numpy(NS)
    et_h = et.astype(np.int64) / float(HOUR_NS)
    new_stay = np.r_[True, sid[1:] != sid[:-1]]

    parts = []
    for col in SOFA_SUBSCORES:
        val = sofa[col].to_numpy(np.float32)
        keep = np.zeros(len(val), dtype=bool)
        last_v = np.nan
        last_h = -1e18
        for i in range(len(val)):
            if new_stay[i] or val[i] != last_v or (et_h[i] - last_h) >= MAX_TOKEN_GAP_H:
                keep[i] = True
                last_v = val[i]
                last_h = et_h[i]
        parts.append(
            pd.DataFrame(
                {
                    "stay_id": sid[keep],
                    "var": col,
                    "charttime": et[keep],
                    "available_time": av[keep],
                    "value": val[keep],
                }
            )
        )
    return pd.concat(parts, ignore_index=True).sort_values(["stay_id", "charttime"], kind="stable").reset_index(drop=True)


def _matched_intubation_time(cases: pd.DataFrame, procs: pd.DataFrame) -> pd.Series:
    """현재 환기 구간 시작(vent_start) 근처([-6h, +2h])의 삽관 시술 시각(storetime ≤ t₀). 없으면 vent_start."""
    out = cases.vent_start.astype(NS).copy()
    if procs.empty:
        return out
    p = procs[procs.itemid == Q.ITEM_INTUBATION][["stay_id", "starttime", "storetime"]].dropna(subset=["starttime"]).copy()
    if p.empty:
        return out
    p["starttime"] = pd.to_datetime(p.starttime).astype(NS)
    p["avail"] = pd.to_datetime(p.storetime).fillna(p.starttime).astype(NS)
    m = cases[["stay_id", "vent_start", "t0"]].reset_index().merge(p, on="stay_id")
    ok = (
        (m.avail <= m.t0)
        & (m.starttime >= m.vent_start - pd.Timedelta(hours=6))
        & (m.starttime <= m.vent_start + pd.Timedelta(hours=2))
        & (m.starttime <= m.t0)
    )
    m = m[ok].sort_values("starttime").drop_duplicates("index")
    if len(m):
        out.loc[m["index"].to_numpy()] = m["starttime"].to_numpy()
    return out


def _cumulative_imv_hours(cases: pd.DataFrame, vent: pd.DataFrame) -> np.ndarray:
    """입실 시작부터 t₀까지 누적 침습 환기(InvasiveVent) 시간(h)."""
    imv = vent[vent.ventilation_status == "InvasiveVent"][["stay_id", "starttime", "endtime"]].copy()
    if imv.empty:
        return np.zeros(len(cases), dtype=np.float64)
    imv["s"] = pd.to_datetime(imv.starttime).astype(NS).to_numpy().astype(np.int64)
    imv["e"] = pd.to_datetime(imv.endtime).astype(NS).to_numpy().astype(np.int64)
    by_stay = {int(k): (g.s.to_numpy(), g.e.to_numpy()) for k, g in imv.groupby("stay_id", sort=False)}

    t0_ns = cases.t0.astype(NS).to_numpy().astype(np.int64)
    in_ns = cases.intime.astype(NS).to_numpy().astype(np.int64)
    cum_h = np.zeros(len(cases), dtype=np.float64)
    groups = pd.Series(np.arange(len(cases))).groupby(cases.stay_id.to_numpy()).indices
    for sid, idx in groups.items():
        iv = by_stay.get(int(sid))
        if iv is None:
            continue
        s, e = iv
        lo = np.maximum(s[None, :], in_ns[idx, None])
        hi = np.minimum(e[None, :], t0_ns[idx, None])
        cum_h[idx] = np.maximum(0, hi - lo).sum(axis=1) / float(HOUR_NS)
    return cum_h


def _clock_sin_cos(ts: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    dt = pd.to_datetime(ts)
    frac_h = dt.dt.hour.to_numpy(float) + dt.dt.minute.to_numpy(float) / 60.0
    ang = 2.0 * math.pi * frac_h / 24.0
    return np.sin(ang).astype(np.float32), np.cos(ang).astype(np.float32)


def build_case_pre_context(
    cases: pd.DataFrame,
    sofa: pd.DataFrame,
    vent: pd.DataFrame,
    procs: pd.DataFrame,
) -> pd.DataFrame:
    """사례별 발관 전 요약 맥락 표(cases와 같은 행 순서)."""
    out = cases[["stay_id", "t0"]].copy()
    out["t0"] = out.t0.astype(NS)

    # 1) 삽관 시각·경과 시간·누적 환기 시간·입실 기간
    intub_t = _matched_intubation_time(cases, procs)
    intub_h = np.clip((cases.t0.astype(NS) - intub_t) / pd.Timedelta(hours=1), 0.0, None).to_numpy(float)
    icu_h = np.clip((cases.t0.astype(NS) - cases.intime.astype(NS)) / pd.Timedelta(hours=1), 0.0, None).to_numpy(float)
    pre_intub_h = np.clip((intub_t - cases.intime.astype(NS)) / pd.Timedelta(hours=1), 0.0, None).to_numpy(float)
    cum_imv_h = np.maximum(_cumulative_imv_hours(cases, vent), intub_h)

    out["icu_los_h"] = icu_h.astype(np.float32)
    out["intub_elapsed_h"] = intub_h.astype(np.float32)
    out["cum_imv_h"] = cum_imv_h.astype(np.float32)
    out["pre_intub_icu_h"] = pre_intub_h.astype(np.float32)
    out["intub_elapsed_log1p_h"] = np.log1p(intub_h).astype(np.float32)
    out["cum_imv_log1p_h"] = np.log1p(cum_imv_h).astype(np.float32)
    out["pre_intub_icu_log1p_h"] = np.log1p(pre_intub_h).astype(np.float32)
    out["intub_hour_sin"], out["intub_hour_cos"] = _clock_sin_cos(intub_t)
    out["t0_hour_sin"], out["t0_hour_cos"] = _clock_sin_cos(cases.t0)

    # 2) t₀ 이전 SOFA subscore 6종, 총점, 24h 변화량, 48h 최고점
    for c in (*SOFA_SUBSCORES, "sofa_total", "sofa_delta_24h", "sofa_max_48h"):
        out[c] = np.float32(0.0)
    out["sofa_known"] = np.int8(0)
    if sofa.empty:
        return out

    sf = sofa.copy()
    sf["avail"] = (sf.endtime + pd.Timedelta(hours=AVAIL_BUFFER_H)).astype(NS)
    sf = sf.sort_values("avail", kind="stable")

    left = out[["stay_id", "t0"]].reset_index().sort_values("t0", kind="stable")
    cur = pd.merge_asof(
        left,
        sf[["stay_id", "avail", *SOFA_SUBSCORES, "sofa_total"]],
        left_on="t0",
        right_on="avail",
        by="stay_id",
        direction="backward",
        allow_exact_matches=True,
    ).set_index("index").reindex(out.index)

    known = cur["sofa_total"].notna().to_numpy()
    out["sofa_known"] = known.astype(np.int8)
    for c in (*SOFA_SUBSCORES, "sofa_total"):
        out[c] = cur[c].fillna(0.0).to_numpy(np.float32)

    # 24시간 전 SOFA 총점과 비교한 변화량 (양수 = 악화, 음수 = 호전)
    left24 = left.copy()
    left24["t0_24"] = left24["t0"] - pd.Timedelta(hours=24)
    prev24 = pd.merge_asof(
        left24.sort_values("t0_24", kind="stable"),
        sf[["stay_id", "avail", "sofa_total"]].rename(columns={"sofa_total": "sofa_prev24"}),
        left_on="t0_24",
        right_on="avail",
        by="stay_id",
        direction="backward",
        allow_exact_matches=True,
    ).set_index("index").reindex(out.index)
    prev_val = prev24["sofa_prev24"].fillna(out["sofa_total"]).to_numpy(np.float32)
    out["sofa_delta_24h"] = (out["sofa_total"].to_numpy(np.float32) - prev_val).astype(np.float32)

    # 48시간 창 안 최고 SOFA 총점 (입실별로 빠르게 계산)
    av_ns = sf.avail.to_numpy(NS).astype(np.int64)
    tot_arr = sf.sofa_total.to_numpy(np.float32)
    sid_sf = sf.stay_id.to_numpy()
    starts = np.flatnonzero(np.r_[True, sid_sf[1:] != sid_sf[:-1]])
    ends = np.r_[starts[1:], len(sid_sf)]
    sf_slices = {int(sid_sf[a]): (av_ns[a:b], tot_arr[a:b]) for a, b in zip(starts, ends)}

    t0_ns = out.t0.to_numpy(NS).astype(np.int64)
    w48 = np.int64(48) * HOUR_NS
    max48 = out["sofa_total"].to_numpy(np.float32).copy()
    groups = pd.Series(np.arange(len(out))).groupby(out.stay_id.to_numpy()).indices
    for sid, idx in groups.items():
        sl = sf_slices.get(int(sid))
        if sl is None:
            continue
        t_s, v_s = sl
        hi_i = np.searchsorted(t_s, t0_ns[idx], side="right")
        lo_i = np.searchsorted(t_s, t0_ns[idx] - w48, side="left")
        for k_pos, (a_i, b_i) in enumerate(zip(lo_i, hi_i)):
            if b_i > a_i:
                max48[idx[k_pos]] = float(v_s[a_i:b_i].max())
    out["sofa_max_48h"] = max48
    return out


def summarize_context(cases: pd.DataFrame, ctx: pd.DataFrame, sofa_obs: pd.DataFrame) -> dict:
    rep: dict = {
        "cases": int(len(cases)),
        "stays": int(cases.stay_id.nunique()),
        "sofa_known_frac": round(float(ctx.sofa_known.mean()), 4),
        "sofa_obs_rows": int(len(sofa_obs)),
        "by_action": {},
    }
    cols = [*SOFA_SUBSCORES, "sofa_total", "sofa_delta_24h", "icu_los_h", "intub_elapsed_h", "cum_imv_h", "pre_intub_icu_h"]
    for a, name in ((0, "extubation"), (1, "maintain")):
        m = (cases.action == a).to_numpy()
        if int(m.sum()) < 10:
            continue
        sub = ctx.loc[m, cols]
        rep["by_action"][name] = {
            "cases": int(m.sum()),
            "means": {c: round(float(sub[c].mean()), 3) for c in cols},
            "medians": {c: round(float(sub[c].median()), 3) for c in cols},
        }
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="SOFA subscore 및 삽관·입실 경과 맥락 추출")
    ap.add_argument("--refresh", action="store_true", help="PostgreSQL에서 SOFA 다시 조회")
    ap.add_argument("--m1", default=str(PROJECT_ROOT / "data" / "m1"))
    ap.add_argument("--m2", default=str(PROJECT_ROOT / "data" / "m2"))
    args = ap.parse_args(argv)
    m1, m2 = Path(args.m1), Path(args.m2)
    t = time.time()

    cases = pd.read_parquet(m1 / "cases.parquet")
    for c in ("t0", "vent_start", "vent_end", "intime", "outtime"):
        cases[c] = pd.to_datetime(cases[c]).astype(NS)
    vent = pd.read_parquet(m1 / "raw" / "ventilation.parquet")
    procs = pd.read_parquet(m1 / "raw" / "procedures.parquet")

    stay_ids = sorted(cases.stay_id.astype(int).unique().tolist())
    sofa = fetch_sofa(stay_ids, m2 / "sofa_raw.parquet", refresh=args.refresh)
    print(f"SOFA 원자료 {len(sofa):,}행 적재 ({time.time() - t:.1f}s)", flush=True)

    sofa_obs = build_sofa_obs(sofa)
    sofa_obs.to_parquet(m2 / "sofa_obs.parquet", index=False)

    ctx = build_case_pre_context(cases, sofa, vent, procs)
    ctx.to_parquet(m2 / "case_pre_context.parquet", index=False)

    rep = summarize_context(cases, ctx, sofa_obs)
    rep["seconds"] = round(time.time() - t, 1)
    (m2 / "sofa_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    print(f"저장: {m2 / 'case_pre_context.parquet'}, {m2 / 'sofa_obs.parquet'} ({rep['seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
