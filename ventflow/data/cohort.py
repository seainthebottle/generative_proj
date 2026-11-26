"""M1: 코호트 선정과 판단 사례 구성(project_plan.md 2.2, 2.3).

    python -m ventflow.data.cohort            # data/m1/의 원자료 캐시가 있으면 재사용
    python -m ventflow.data.cohort --refresh  # PostgreSQL에서 다시 조회

산출(모두 data/m1/ 아래, 버전 관리 제외):
- raw/*.parquet: 조회 원자료 캐시
- cases.parquet: 판단 사례(발관·유지)와 분할, 24시간 기술 결과
- report.json: 집계 통계(10명 미만 셀은 감춤)

화면에는 집계만 출력한다(2.5).
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ventflow.config.settings import PROJECT_ROOT, load_db_settings

from . import queries as Q

HOUR = pd.Timedelta(hours=1)
MIN_CELL = 10  # 2.5: 이보다 작은 셀은 보고하지 않는다


@dataclass(frozen=True)
class CohortConfig:
    min_age: int = 18
    min_vent_hours: float = 24.0  # t₀까지 연속 침습 환기
    min_icu_hours: float = 48.0  # t₀ ≥ ICU 입실 + 48h (과거 창)
    # 계획 발관 기록과 환기 구간 끝의 허용 차이: 발관 기록이 구간 끝보다 2h 앞 ~ 1h 뒤.
    # 구간이 먼저 끝나고 1h 넘게 뒤에 남은 발관 기록은 임종 전 발관이 섞여 쓰지 않는다.
    extubation_before_end_hours: float = 2.0
    extubation_after_end_hours: float = 1.0
    candidate_window_hours: float = 1.0  # 후보 시각 창: [t₀, t₀ + 1h]의 발관 기록
    maintain_min_hours: float = 1.0  # 유지 사례: t₀ 이후 환기 지속 시간
    horizon_hours: float = 24.0
    split_seed: int = 7
    split_fractions: tuple[float, float, float] = (0.70, 0.15, 0.15)
    maintain_per_patient_k: int = 4  # 2.3 사례 표집 K (보고용 비율 계산에만 쓴다)


# ----------------------------------------------------------------------------- 코드 상태
_CODE_STATUS_EXACT = {
    "full code": "full",
    "resuscitate (full code)": "full",
    "full code  (attempt resuscitation)": "full",
    "dnr (do not resuscitate)": "dnr",
    "dnar (do not attempt resuscitation)  [dnr]": "dnr",
    "dnar (do not attempt resuscitation for cardiac arrest)": "dnr",
    "dnr / dni": "dni",
    "dni (do not intubate)": "dni",
    "dnar (do not attempt resuscitation) [dnr] / dni": "dni",
    "do not resuscitate (dnr/dni)": "dni",
    "comfort measures only": "cmo",
}


def classify_code_status(value: str) -> str:
    """full / dnr(소생술 거부만, 삽관은 허용) / dni / cmo / unknown."""
    v = " ".join(str(value).strip().lower().split()) if value is not None else ""
    raw = str(value).strip().lower() if value is not None else ""
    if raw in _CODE_STATUS_EXACT:
        return _CODE_STATUS_EXACT[raw]
    if v in _CODE_STATUS_EXACT:
        return _CODE_STATUS_EXACT[v]
    if "comfort" in v or "cmo" in v:
        return "cmo"
    if "dni" in v or "intubat" in v:
        return "dni"
    if "dnr" in v or "dnar" in v or "resuscitat" in v and "not" in v:
        return "dnr"
    if "full" in v:
        return "full"
    return "unknown"


# ----------------------------------------------------------------------------- 사례 구성
def select_cohort_stays(stays: pd.DataFrame, cfg: CohortConfig) -> tuple[pd.DataFrame, dict]:
    flow = {"icu_stays": len(stays), "patients": stays.subject_id.nunique()}
    s = stays[stays.stay_seq == 1]
    flow["first_icu_stays"] = len(s)
    s = s[s.age >= cfg.min_age].copy()
    flow["adult_first_icu_stays"] = len(s)
    # 사망 시각: 병원 내 사망 시각, 없으면 dod(날짜) 00:00 (11.3에서 처리 확정)
    s["death_time"] = s.deathtime.where(s.deathtime.notna(), pd.to_datetime(s.dod))
    s["death_time_from_dod"] = s.deathtime.isna() & s.dod.notna()
    return s, flow


def _exclusion_times(stay_ids, vent: pd.DataFrame, procs: pd.DataFrame) -> pd.Series:
    """t₀ 이전이면 제외하는 사건의 가장 이른 시각: 기관절개(시술 또는 환기 상태), 비계획 발관."""
    p = procs[procs.itemid.isin((*Q.ITEM_TRACHEOSTOMY, *Q.ITEM_UNPLANNED_EXTUBATION))]
    t1 = p.groupby("stay_id").starttime.min()
    t2 = vent[vent.ventilation_status == "Tracheostomy"].groupby("stay_id").starttime.min()
    t = pd.concat([t1, t2], axis=1).min(axis=1)
    return t.reindex(pd.Index(stay_ids, name="stay_id"))


def _latest_code_status(cases: pd.DataFrame, code: pd.DataFrame) -> pd.Series:
    """각 사례의 t₀ 시점(available_time ≤ t₀) 가장 최근의 해석 가능한 코드 상태. 없으면 'none'."""
    if code.empty:
        return pd.Series("none", index=cases.index)
    c = code[code.status != "unknown"].dropna(subset=["hadm_id", "available_time"]).copy()
    c["hadm_id"] = c.hadm_id.astype("int64")
    c = c.sort_values("available_time")[["hadm_id", "available_time", "status"]]
    left = cases[["hadm_id", "t0"]].reset_index().sort_values("t0")
    merged = pd.merge_asof(
        left, c, left_on="t0", right_on="available_time", by="hadm_id", direction="backward",
        allow_exact_matches=True,
    )
    return merged.set_index("index").status.reindex(cases.index).fillna("none")


_TIME_COLS = {"intime", "outtime", "deathtime", "dod", "starttime", "endtime", "storetime", "available_time"}
_INT_COLS = {"stay_id", "itemid", "subject_id"}


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    """시각은 datetime64[ns], ID는 int64로 맞춘다(merge_asof는 자료형이 같아야 한다)."""
    df = df.copy()
    for c in df.columns:
        if c in _TIME_COLS:
            df[c] = pd.to_datetime(df[c]).astype("datetime64[ns]")
        elif c in _INT_COLS:
            df[c] = df[c].astype("int64")
    return df


def build_cases(
    stays: pd.DataFrame,
    vent: pd.DataFrame,
    procs: pd.DataFrame,
    code: pd.DataFrame,
    cfg: CohortConfig = CohortConfig(),
) -> tuple[pd.DataFrame, dict]:
    """판단 사례 표(발관 action=0, 유지 action=1)와 단계별 집계."""
    stays, vent, procs, code = (_normalize(x) for x in (stays, vent, procs, code))
    cohort, flow = select_cohort_stays(stays, cfg)
    stay_cols = ["subject_id", "hadm_id", "stay_id", "intime", "outtime", "death_time", "death_time_from_dod"]
    cohort = cohort.set_index("stay_id", drop=False)

    imv = vent[(vent.ventilation_status == "InvasiveVent") & vent.stay_id.isin(cohort.index)].copy()
    imv["hours"] = (imv.endtime - imv.starttime) / HOUR
    imv = imv[imv.hours >= cfg.min_vent_hours].reset_index(drop=True)
    imv["episode_id"] = np.arange(len(imv))
    flow["stays_with_imv_ge_24h"] = imv.stay_id.nunique()

    excl = _exclusion_times(cohort.index, vent, procs)
    before = pd.Timedelta(hours=cfg.extubation_before_end_hours)
    after = pd.Timedelta(hours=cfg.extubation_after_end_hours)
    window = pd.Timedelta(hours=cfg.candidate_window_hours)

    # --- 발관 사례: 계획 발관 기록이 환기 구간 끝과 일치(구간 끝 −2h ~ +1h)하면 t₀ = 발관 시각
    ext = procs[(procs.itemid == Q.ITEM_EXTUBATION) & procs.stay_id.isin(cohort.index)]
    ext = ext[["stay_id", "starttime"]].rename(columns={"starttime": "t0"})
    m = ext.merge(imv[["stay_id", "episode_id", "starttime", "endtime"]], on="stay_id")
    m = m[(m.t0 >= m.starttime) & (m.t0 >= m.endtime - before) & (m.t0 <= m.endtime + after)]
    # 환기 구간이 실제로 끝난 시각: 일치한 계획 발관 기록이 구간 끝보다 앞서면 그 시각
    imv_stop = m.groupby("episode_id").t0.min().reindex(imv.episode_id).to_numpy()
    imv_stop = np.where(pd.isna(imv_stop), imv.endtime.to_numpy(), np.minimum(imv_stop, imv.endtime.to_numpy()))
    m = m[m.t0 - m.starttime >= pd.Timedelta(hours=cfg.min_vent_hours)]
    m = m.sort_values("t0").drop_duplicates("episode_id")  # 한 환기 구간에 발관 사례 하나
    flow["planned_extubation_records_in_cohort"] = len(ext)
    flow["planned_extubation_matched_to_imv_end"] = len(m)
    m["action"] = 0
    m["vent_start"], m["vent_end"] = m.starttime, m.endtime
    ext_cases = m[["stay_id", "episode_id", "t0", "action", "vent_start", "vent_end"]]

    # 비계획 발관이 계획 발관 직후 1h 안에 있으면 불일치로 본다
    unpl = procs[procs.itemid.isin(Q.ITEM_UNPLANNED_EXTUBATION)][["stay_id", "starttime"]]
    if len(unpl) and len(ext_cases):
        u = ext_cases.reset_index().merge(unpl, on="stay_id")
        bad = u[(u.starttime >= u.t0) & (u.starttime <= u.t0 + window)]["index"].unique()
        ext_cases = ext_cases.drop(index=bad)

    # --- 유지 사례: 환기 구간 안의 매 정시, t₀ 이후 1h 이상 환기 지속, [t₀, t₀+1h]에 발관 기록 없음.
    # 환기 지속은 구간 끝과 일치한 계획 발관 시각 중 이른 쪽까지로 본다.
    starts = (imv.starttime + pd.Timedelta(hours=cfg.min_vent_hours)).dt.ceil("h")
    ends = (pd.Series(imv_stop, index=imv.index) - pd.Timedelta(hours=cfg.maintain_min_hours)).dt.floor("h")
    n = ((ends - starts) / HOUR).fillna(-1).astype(int) + 1
    n = n.clip(lower=0)
    rep = imv.loc[imv.index.repeat(n)]
    offset = rep.groupby(level=0).cumcount().to_numpy()
    maint = pd.DataFrame(
        {
            "stay_id": rep.stay_id.to_numpy(),
            "episode_id": rep.episode_id.to_numpy(),
            "t0": starts.loc[rep.index].to_numpy() + offset * np.timedelta64(1, "h"),
            "action": 1,
            "vent_start": rep.starttime.to_numpy(),
            "vent_end": pd.Series(imv_stop, index=imv.index).loc[rep.index].to_numpy(),
        }
    )
    any_ext = procs[procs.itemid.isin((Q.ITEM_EXTUBATION, *Q.ITEM_UNPLANNED_EXTUBATION))]
    any_ext = any_ext[any_ext.stay_id.isin(cohort.index)][["stay_id", "starttime"]].dropna().sort_values("starttime")
    if len(maint) and len(any_ext):
        nxt = pd.merge_asof(
            maint.reset_index().sort_values("t0"), any_ext, left_on="t0", right_on="starttime",
            by="stay_id", direction="forward",
        ).set_index("index")
        conflict = nxt.starttime.notna() & (nxt.starttime <= nxt.t0 + window)
        maint = maint[~conflict.reindex(maint.index, fill_value=False)]

    cases = pd.concat([ext_cases, maint], ignore_index=True)
    for c in ("t0", "vent_start", "vent_end"):
        cases[c] = pd.to_datetime(cases[c]).astype("datetime64[ns]")
    cases["action"] = cases.action.astype(int)
    cases = cases.merge(cohort[stay_cols].reset_index(drop=True), on="stay_id")
    flow["candidates_before_exclusion"] = _counts(cases)

    # --- 추가 조건과 제외
    steps = [
        ("t0_ge_icu_intime_48h", cases.t0 >= cases.intime + pd.Timedelta(hours=cfg.min_icu_hours)),
        ("t0_lt_icu_outtime", cases.t0 < cases.outtime),
        ("t0_lt_death", cases.death_time.isna() | (cases.t0 < cases.death_time)),
    ]
    ex_t = excl.reindex(cases.stay_id).to_numpy()
    steps.append(("no_trach_or_unplanned_extubation_before_t0", pd.isna(ex_t) | (cases.t0.to_numpy() < ex_t)))
    keep = pd.Series(True, index=cases.index)
    for name, cond in steps:
        keep &= np.asarray(cond)
        flow[f"after_{name}"] = _counts(cases[keep])
    cases = cases[keep].copy()

    cases["code_status_at_t0"] = _latest_code_status(cases, code)
    cases = cases[~cases.code_status_at_t0.isin(["dni", "cmo"])].copy()
    flow["after_no_dni_or_cmo_at_t0"] = _counts(cases)

    cases = add_outcomes(cases, vent, cfg)
    cases = cases.sort_values(["subject_id", "t0", "action"]).reset_index(drop=True)
    return cases, flow


def add_outcomes(cases: pd.DataFrame, vent: pd.DataFrame, cfg: CohortConfig) -> pd.DataFrame:
    """(t₀, t₀ + 24h] 안의 기술 결과. 학습 입력으로 쓰지 않는다."""
    h = pd.Timedelta(hours=cfg.horizon_hours)
    end = cases.t0 + h
    # 4.4: 사망 시각을 모르면(dod만 있음) ICU 퇴실 전까지만 사망을 결과로 쓴다
    observable = ~cases.death_time_from_dod | (cases.death_time <= cases.outtime)
    cases["death_24h"] = cases.death_time.notna() & (cases.death_time <= end) & observable
    cases["icu_discharge_24h"] = (cases.outtime <= end) & ~(
        cases.death_time.notna() & (cases.death_time <= cases.outtime)
    )

    def first_start_after(status: tuple[str, ...]) -> np.ndarray:
        v = vent[vent.ventilation_status.isin(status)][["stay_id", "starttime"]].dropna().sort_values("starttime")
        left = cases[["stay_id", "t0"]].reset_index().sort_values("t0")
        left["t0x"] = left.t0 + pd.Timedelta(seconds=1)
        r = pd.merge_asof(left, v, left_on="t0x", right_on="starttime", by="stay_id", direction="forward")
        return r.set_index("index").starttime.reindex(cases.index).to_numpy()

    nxt_imv = first_start_after(("InvasiveVent", "Tracheostomy"))
    cases["new_imv_24h"] = pd.notna(nxt_imv) & (nxt_imv <= end.to_numpy())
    # NIV·HFNC: (t₀, t₀ + 24h]와 겹치는 구간이 있으면(발관 직후 예방적 사용 포함)
    niv = vent[vent.ventilation_status.isin(("NonInvasiveVent", "HFNC"))][["stay_id", "starttime", "endtime"]]
    pair = cases[["stay_id", "t0"]].reset_index().merge(niv, on="stay_id")
    hit = pair[(pair.endtime > pair.t0) & (pair.starttime <= pair.t0 + h)]["index"].unique()
    cases["niv_or_hfnc_24h"] = cases.index.isin(hit)
    cases["extubated_24h"] = (cases.action == 0) | (cases.vent_end <= end)
    return cases


def assign_splits(cases: pd.DataFrame, cfg: CohortConfig) -> pd.Series:
    """환자 단위 70/15/15 분할(seed 7). 같은 환자의 사례는 한 분할에만 들어간다."""
    subjects = np.sort(cases.subject_id.unique())
    rng = np.random.default_rng(cfg.split_seed)
    perm = rng.permutation(subjects)
    n_tr = int(round(cfg.split_fractions[0] * len(perm)))
    n_va = int(round(cfg.split_fractions[1] * len(perm)))
    lab = {**{s: "train" for s in perm[:n_tr]}, **{s: "val" for s in perm[n_tr : n_tr + n_va]},
           **{s: "test" for s in perm[n_tr + n_va :]}}
    return cases.subject_id.map(lab)


# ----------------------------------------------------------------------------- 집계
def _cell(n: int) -> int | str:
    return int(n) if n >= MIN_CELL else f"<{MIN_CELL}"


def _counts(df: pd.DataFrame) -> dict:
    out = {}
    for a, name in ((0, "extubation"), (1, "maintain")):
        d = df[df.action == a]
        out[name] = {"cases": _cell(len(d)), "patients": _cell(d.subject_id.nunique())}
    return out


def _rate(mask: pd.Series) -> dict:
    n, k = int(len(mask)), int(mask.sum())
    if n < MIN_CELL:
        return {"n": _cell(n)}
    return {"n": n, "events": _cell(k), "rate": round(k / n, 4) if k >= MIN_CELL else None}


def summarize(cases: pd.DataFrame, flow: dict, cfg: CohortConfig) -> dict:
    rep: dict = {"config": asdict(cfg), "flow": flow, "by_split": {}, "outcomes_24h": {}}
    for sp in ("train", "val", "test"):
        rep["by_split"][sp] = _counts(cases[cases.split == sp])

    outcomes = ["death_24h", "icu_discharge_24h", "new_imv_24h", "niv_or_hfnc_24h", "extubated_24h"]
    for a, name in ((0, "extubation"), (1, "maintain")):
        d = cases[cases.action == a]
        # 사례 단위와 환자 단위(환자별 평균 후 평균) 둘 다
        rep["outcomes_24h"][name] = {
            o: {**_rate(d[o]), "patient_mean": _patient_mean(d, o)} for o in outcomes
        }

    per_pt = cases.groupby(["subject_id", "action"]).size().unstack(fill_value=0)
    per_pt = per_pt.reindex(columns=[0, 1], fill_value=0)
    rep["cases_per_patient"] = {
        name: {q: float(per_pt[a][per_pt[a] > 0].quantile(q / 100)) for q in (10, 25, 50, 75, 90)}
        if (per_pt[a] > 0).sum() >= MIN_CELL else None
        for a, name in ((0, "extubation"), (1, "maintain"))
    }
    tr = cases[cases.split == "train"]
    n_ext = int((tr.action == 0).sum())
    n_mnt = int(tr[tr.action == 1].groupby("subject_id").size().clip(upper=cfg.maintain_per_patient_k).sum())
    rep["train_epoch_ratio_after_sampling"] = {
        "K": cfg.maintain_per_patient_k,
        "extubation": _cell(n_ext),
        "maintain": _cell(n_mnt),
        "extubation_fraction": round(n_ext / (n_ext + n_mnt), 4) if min(n_ext, n_mnt) >= MIN_CELL else None,
    }
    cs = cases.code_status_at_t0.value_counts()
    rep["code_status_at_t0"] = {k: _cell(v) for k, v in cs.items()}
    rep["death_time_from_dod_patients"] = _cell(cases.loc[cases.death_time_from_dod, "subject_id"].nunique())
    return rep


def _patient_mean(d: pd.DataFrame, col: str):
    g = d.groupby("subject_id")[col].mean()
    return round(float(g.mean()), 4) if len(g) >= MIN_CELL and d[col].sum() >= MIN_CELL else None


# ----------------------------------------------------------------------------- 실행
def load_raw(raw_dir: Path, refresh: bool) -> dict[str, pd.DataFrame]:
    names = ["stays", "ventilation", "procedures", "code_status"]
    paths = {n: raw_dir / f"{n}.parquet" for n in names}
    if not refresh and all(p.exists() for p in paths.values()):
        print(f"원자료 캐시 사용: {raw_dir}")
        return {n: pd.read_parquet(p) for n, p in paths.items()}

    from .db import connect

    s = load_db_settings()
    raw_dir.mkdir(parents=True, exist_ok=True)
    fetchers = {
        "stays": Q.fetch_stays,
        "ventilation": Q.fetch_ventilation,
        "procedures": Q.fetch_airway_procedures,
        "code_status": Q.fetch_code_status,
    }
    out = {}
    with connect(s) as conn:
        from tqdm import tqdm

        for n, f in tqdm(fetchers.items(), total=len(fetchers), desc="코호트 원자료 조회", unit="표"):
            t = time.time()
            df = f(conn, s)
            df.to_parquet(paths[n], index=False)
            out[n] = df
            print(f"조회 {n:12s} {len(df):>10,}행  {time.time() - t:6.1f}s")
    (raw_dir / "manifest.json").write_text(
        json.dumps({"mimic_version": s.mimic_version, "database": s.dbname,
                    "schemas": [s.schema_hosp, s.schema_icu, s.schema_derived],
                    "fetched_at": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2),
        encoding="utf-8",
    )
    return out


def _fix_types(raw: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    st = raw["stays"].copy()
    for c in ("intime", "outtime", "deathtime"):
        st[c] = pd.to_datetime(st[c])
    st["dod"] = pd.to_datetime(st["dod"])
    st["age"] = st["age"].astype(float)
    v = raw["ventilation"].copy()
    v["starttime"], v["endtime"] = pd.to_datetime(v.starttime), pd.to_datetime(v.endtime)
    p = raw["procedures"].copy()
    p["starttime"], p["storetime"] = pd.to_datetime(p.starttime), pd.to_datetime(p.storetime)
    c = raw["code_status"].copy()
    c["available_time"] = pd.to_datetime(c.available_time)
    c["hadm_id"] = c.hadm_id.astype("Int64")
    c["status"] = c.value.map(classify_code_status)
    return {"stays": st, "ventilation": v, "procedures": p, "code_status": c}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="M1 코호트·판단 사례 구성")
    ap.add_argument("--refresh", action="store_true", help="PostgreSQL에서 다시 조회")
    ap.add_argument("--out", default=str(PROJECT_ROOT / "data" / "m1"))
    args = ap.parse_args(argv)
    out = Path(args.out)
    cfg = CohortConfig()

    raw = _fix_types(load_raw(out / "raw", args.refresh))
    code = raw["code_status"]
    cases, flow = build_cases(raw["stays"], raw["ventilation"], raw["procedures"], code, cfg)
    cases["split"] = assign_splits(cases, cfg)
    cases.to_parquet(out / "cases.parquet", index=False)

    rep = summarize(cases, flow, cfg)
    rep["code_status_records"] = {k: _cell(v) for k, v in code.status.value_counts().items()}
    (out / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=2, default=str))
    print(f"\n저장: {out / 'cases.parquet'}, {out / 'report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
