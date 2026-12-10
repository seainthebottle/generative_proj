"""추가 입력 추출. 처음에는 분석 전용이었고, 지금은 일부를 학습 입력(train --more-inputs)과 처치 채널(therapy.py)에 쓴다.

    python -m ventflow.data.extra_inputs

산출(data/m2/extra/):
- weaning.parquet: SBT·NIF·RSBI·cuff leak 기록(chartevents). 발관을 고려할 때만 시행·측정하는 항목이라 전략과
  강하게 연관된다(project_plan.md 4.1, 입력 후보로 걸러내기 중). 항목은 d_items 이름으로 찾고,
  찾은 항목(itemid, 이름, 행 수)을 report.json과 화면에 낸다.
- sedation.parquet: 진정제·마약성 진통제 투여(inputevents: propofol, dexmedetomidine, midazolam, lorazepam,
  fentanyl, morphine, hydromorphone, ketamine). available_time = storetime(없으면 starttime).
- comorbid.parquet: 이번 입원 전 입원들의 진단 코드로 만든 동반 질환 표시(hadm_id별). 이번 입원의 진단 코드는
  퇴원 때 붙으므로 쓰지 않는다(미래 정보).
- bp.parquet: 수축기·이완기 혈압(SBP·DBP, chartevents: 동맥관 220050·220051, ART BP 225309·225310, 비침습
  220179·220180). 급변 점수에서 MAP 대신 SBP·DBP를 쓰는 정의를 자료로 먼저 비교하려고 뽑는다(evaluation/abrupt.py
  --bp). MAP(variables.py)처럼 동맥관·비침습 기록을 모두 쓰고, 범위 밖 값은 버린다.
- fluids.parquet: 정질액·교질액 주입(inputevents ordercategoryname이 FLUID_CATEGORIES, 단위 mL, 'Rewritten' 제외).
  처치 채널 fluid와 이력 토큰 tx_fluid(therapy.py).
- nmb.parquet: 근이완제(cisatracurium·vecuronium·rocuronium·atracurium, inputevents). 지속 주입(rate 있음)만
  처치 채널 nmb에 쓴다.
- urine.parquet: 소변량(mimiciv_derived.urine_output, mL). 이력 토큰 urine_output. 저장 시각이 없어 측정 시각으로 둔다.
- body.parquet: 입실별 체중(입실 체중 226512·226531(lb), 없으면 첫 일일 체중 224639)과 키(226730, 226707(inch)).
  정적 공변량(train --more-inputs body).
승압제(ne_equivalent.parquet)는 observations.py가 이미 추출한다.

    python -m ventflow.data.extra_inputs --only bp     # 혈압만(다른 파일과 report.json의 다른 항목은 그대로)

화면에는 집계만 출력한다(2.5).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from ventflow.config.settings import PROJECT_ROOT, load_db_settings

from .db import connect
from .observations import stay_windows

# d_items 이름(ILIKE) → 묶음. 이름으로 찾아 버전마다 itemid가 달라도 따라간다
WEANING_PATTERNS = {
    "sbt": ["%SBT%", "%Spontaneous Breathing Trial%"],
    "nif": ["%Negative Insp%", "NIF%", "% NIF%", "%(NIF)%"],  # "%NIF%"는 Significant 등과 겹친다
    "rsbi": ["%RSBI%", "%Rapid Shallow%"],
    "cuff_leak": ["%Cuff Leak%"],
}
SEDATION_PATTERNS = {
    "propofol": ["Propofol%"],
    "dexmedetomidine": ["Dexmedetomidine%"],
    "benzodiazepine": ["Midazolam%", "Lorazepam%"],
    "opioid": ["Fentanyl%", "Morphine%", "Hydromorphone%"],
    "ketamine": ["Ketamine%"],
}
# 혈압: 변수 → (itemid, 허용 범위). MAP은 variables.py(220052·220181·225312, 10–250)
BP_ITEMS = {"sbp": ((220050, 225309, 220179), 30.0, 300.0), "dbp": ((220051, 225310, 220180), 10.0, 200.0)}
NMB_PATTERNS = {"nmb": ["Cisatracurium%", "Vecuronium%", "Rocuronium%", "Atracurium%"]}
FLUID_CATEGORIES = ("02-Fluids (Crystalloids)", "03-IV Fluid Bolus", "04-Fluids (Colloids)")
# 체중·키: itemid → (변수, 환산)
BODY_ITEMS = {226512: ("weight_adm", 1.0), 226531: ("weight_adm", 0.45359237), 224639: ("weight_daily", 1.0),
              226730: ("height", 1.0), 226707: ("height", 2.54)}
BODY_RANGE = {"weight": (20.0, 300.0), "height": (120.0, 220.0)}
EXTRACTS = ("comorbid", "sedation", "weaning", "bp", "fluids", "nmb", "urine", "body")
# ICD 코드 앞부분(점 없음) → 동반 질환. (버전, 앞부분 목록)
COMORBID = {
    "copd": {9: ["490", "491", "492", "494", "496"], 10: ["J41", "J42", "J43", "J44", "J47"]},
    "asthma": {9: ["493"], 10: ["J45"]},
    "chf": {9: ["428", "40201", "40211", "40291", "40401", "40403", "40411", "40413", "40491", "40493"],
            10: ["I50", "I110", "I130", "I132"]},
    "neuromuscular": {9: ["3352", "358", "3570"], 10: ["G122", "G70", "G71", "G72", "G610"]},
    "obesity": {9: ["2780"], 10: ["E66"]},
    "osa": {9: ["32723"], 10: ["G4733"]},
    "ckd": {9: ["585"], 10: ["N18"]},
}


def find_items(conn, s, patterns: dict[str, list[str]], linksto: str) -> pd.DataFrame:
    rows = []
    for group, pats in patterns.items():
        cur = conn.execute(
            f"select itemid, label, category, linksto from {s.schema_icu}.d_items "
            "where linksto = %s and label ilike any(%s)", (linksto, pats))
        for itemid, label, category, lt in cur.fetchall():
            rows.append({"group": group, "itemid": int(itemid), "label": label, "category": category})
    df = pd.DataFrame(rows, columns=["group", "itemid", "label", "category"])
    return df.drop_duplicates("itemid")


def extract_weaning(conn, s, windows: pd.DataFrame, out: Path) -> list[dict]:
    items = find_items(conn, s, WEANING_PATTERNS, "chartevents")
    if not len(items):
        pd.DataFrame(columns=["stay_id", "group", "itemid", "charttime", "available_time", "valuenum", "value"]
                     ).to_parquet(out / "weaning.parquet", index=False)
        return []
    sql = f"""
        select ce.stay_id, ce.itemid, ce.charttime, ce.storetime, ce.valuenum, ce.value
        from {s.schema_icu}.chartevents ce
        join unnest(%(sid)s::int[], %(lo)s::timestamp[], %(hi)s::timestamp[]) as w(stay_id, lo, hi)
          on ce.stay_id = w.stay_id
        where ce.itemid = any(%(items)s) and ce.charttime >= w.lo and ce.charttime <= w.hi
    """
    cur = conn.execute(sql, {"sid": windows.stay_id.astype(int).tolist(),
                             "lo": windows.lo.dt.to_pydatetime().tolist(),
                             "hi": windows.hi.dt.to_pydatetime().tolist(),
                             "items": items.itemid.tolist()})
    df = pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])
    for c in ("charttime", "storetime"):
        df[c] = pd.to_datetime(df[c])
    df["available_time"] = df.storetime.fillna(df.charttime)
    df["group"] = df.itemid.map(items.set_index("itemid").group)
    df["valuenum"] = pd.to_numeric(df.valuenum, errors="coerce").astype(float)
    df[["stay_id", "group", "itemid", "charttime", "available_time", "valuenum", "value"]].to_parquet(
        out / "weaning.parquet", index=False)
    cnt = df.groupby("itemid").agg(rows=("stay_id", "size"), numeric=("valuenum", lambda x: int(x.notna().sum())))
    rep = []
    for r in items.itertuples():
        n = int(cnt.rows.get(r.itemid, 0))
        rep.append({"group": r.group, "itemid": r.itemid, "label": r.label, "category": r.category,
                    "rows": n, "numeric_rows": int(cnt.numeric.get(r.itemid, 0))})
    return rep


def extract_sedation(conn, s, windows: pd.DataFrame, out: Path) -> list[dict]:
    items = find_items(conn, s, SEDATION_PATTERNS, "inputevents")
    sql = f"""
        select ie.stay_id, ie.itemid, ie.starttime, ie.endtime, ie.storetime, ie.rate, ie.rateuom,
               ie.amount, ie.amountuom
        from {s.schema_icu}.inputevents ie
        join unnest(%(sid)s::int[], %(lo)s::timestamp[], %(hi)s::timestamp[]) as w(stay_id, lo, hi)
          on ie.stay_id = w.stay_id
        where ie.itemid = any(%(items)s) and ie.endtime >= w.lo and ie.starttime <= w.hi
    """
    cur = conn.execute(sql, {"sid": windows.stay_id.astype(int).tolist(),
                             "lo": windows.lo.dt.to_pydatetime().tolist(),
                             "hi": windows.hi.dt.to_pydatetime().tolist(),
                             "items": items.itemid.tolist() or [-1]})
    df = pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])
    for c in ("starttime", "endtime", "storetime"):
        df[c] = pd.to_datetime(df[c])
    df["available_time"] = df.storetime.fillna(df.starttime)
    df["group"] = df.itemid.map(items.set_index("itemid").group)
    for c in ("rate", "amount"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    df.to_parquet(out / "sedation.parquet", index=False)
    cnt = df.groupby("itemid").size()
    return [{"group": r.group, "itemid": r.itemid, "label": r.label, "rows": int(cnt.get(r.itemid, 0))}
            for r in items.itertuples()]


def _window_params(windows: pd.DataFrame) -> dict:
    return {"sid": windows.stay_id.astype(int).tolist(), "lo": windows.lo.dt.to_pydatetime().tolist(),
            "hi": windows.hi.dt.to_pydatetime().tolist()}


def extract_infusions(conn, s, windows: pd.DataFrame, out: Path, name: str, where: str, extra: dict) -> pd.DataFrame:
    """inputevents 중 where 조건 → <name>.parquet [stay_id, itemid, starttime, endtime, storetime, available_time,
    rate, rateuom, amount, amountuom]. 창과 겹치는 기록만."""
    sql = f"""
        select ie.stay_id, ie.itemid, ie.starttime, ie.endtime, ie.storetime, ie.rate, ie.rateuom,
               ie.amount, ie.amountuom
        from {s.schema_icu}.inputevents ie
        join unnest(%(sid)s::int[], %(lo)s::timestamp[], %(hi)s::timestamp[]) as w(stay_id, lo, hi)
          on ie.stay_id = w.stay_id
        where {where} and ie.endtime >= w.lo and ie.starttime <= w.hi
          and coalesce(ie.statusdescription, '') <> 'Rewritten'
    """
    cur = conn.execute(sql, {**_window_params(windows), **extra})
    df = pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])
    for c in ("starttime", "endtime", "storetime"):
        df[c] = pd.to_datetime(df[c])
    df["available_time"] = df.storetime.fillna(df.starttime)
    for c in ("rate", "amount"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    df.to_parquet(out / f"{name}.parquet", index=False)
    return df


def extract_fluids(conn, s, windows: pd.DataFrame, out: Path) -> dict:
    df = extract_infusions(conn, s, windows, out, "fluids",
                           "ie.ordercategoryname = any(%(cats)s) and lower(ie.amountuom) = 'ml'",
                           {"cats": list(FLUID_CATEGORIES)})
    return {"rows": len(df), "stays": int(df.stay_id.nunique()), "items": int(df.itemid.nunique()),
            "amount_ml_median": float(df.amount.median()) if len(df) else None}


def extract_nmb(conn, s, windows: pd.DataFrame, out: Path) -> list[dict]:
    items = find_items(conn, s, NMB_PATTERNS, "inputevents")
    df = extract_infusions(conn, s, windows, out, "nmb", "ie.itemid = any(%(items)s)",
                           {"items": items.itemid.tolist() or [-1]})
    cnt = df.groupby("itemid").agg(rows=("stay_id", "size"), with_rate=("rate", lambda x: int(x.notna().sum())))
    return [{"itemid": r.itemid, "label": r.label, "rows": int(cnt.rows.get(r.itemid, 0)),
             "with_rate": int(cnt.with_rate.get(r.itemid, 0))} for r in items.itertuples()]


def extract_urine(conn, s, windows: pd.DataFrame, out: Path) -> dict:
    """mimiciv_derived.urine_output → urine.parquet(obs_chart와 같은 형식, var urine_output)."""
    sql = f"""
        select u.stay_id, u.charttime, u.urineoutput
        from {s.schema_derived}.urine_output u
        join unnest(%(sid)s::int[], %(lo)s::timestamp[], %(hi)s::timestamp[]) as w(stay_id, lo, hi)
          on u.stay_id = w.stay_id
        where u.charttime >= w.lo and u.charttime <= w.hi
    """
    cur = conn.execute(sql, _window_params(windows))
    df = pd.DataFrame(cur.fetchall(), columns=["stay_id", "charttime", "value"])
    df["charttime"] = pd.to_datetime(df.charttime)
    df["value"] = pd.to_numeric(df.value, errors="coerce").astype(float)
    df = df[df.value.between(0, 5000)]
    df = df.assign(var="urine_output", itemid=-1, available_time=df.charttime)
    df[["stay_id", "var", "itemid", "charttime", "available_time", "value"]].to_parquet(out / "urine.parquet", index=False)
    return {"rows": len(df), "stays": int(df.stay_id.nunique())}


def extract_body(conn, s, stay_ids: list[int], out: Path) -> dict:
    """입실별 체중·키(입실마다 가장 이른 기록) → body.parquet [stay_id, weight_kg, height_cm]."""
    sql = f"""
        select ce.stay_id, ce.itemid, ce.charttime, ce.valuenum
        from {s.schema_icu}.chartevents ce
        where ce.stay_id = any(%(sid)s) and ce.itemid = any(%(items)s) and ce.valuenum is not null
    """
    cur = conn.execute(sql, {"sid": stay_ids, "items": list(BODY_ITEMS)})
    df = pd.DataFrame(cur.fetchall(), columns=["stay_id", "itemid", "charttime", "valuenum"])
    df["var"] = df.itemid.map({k: v for k, (v, _) in BODY_ITEMS.items()})
    df["value"] = df.valuenum.astype(float) * df.itemid.map({k: f for k, (_, f) in BODY_ITEMS.items()})
    lo_w, hi_w = BODY_RANGE["weight"]
    lo_h, hi_h = BODY_RANGE["height"]
    ok = (df["var"].str.startswith("weight") & df.value.between(lo_w, hi_w)) | (
        (df["var"] == "height") & df.value.between(lo_h, hi_h))
    first = df[ok].sort_values("charttime").groupby(["stay_id", "var"]).value.first().unstack()
    res = pd.DataFrame({"stay_id": stay_ids}).set_index("stay_id")
    w_adm = first.get("weight_adm", pd.Series(dtype=float))
    w_day = first.get("weight_daily", pd.Series(dtype=float))
    res["weight_kg"] = w_adm.reindex(res.index).fillna(w_day.reindex(res.index))
    res["height_cm"] = first.get("height", pd.Series(dtype=float)).reindex(res.index)
    res.reset_index().to_parquet(out / "body.parquet", index=False)
    return {"stays": len(res), "weight_known": int(res.weight_kg.notna().sum()),
            "height_known": int(res.height_cm.notna().sum()),
            "weight_median": float(res.weight_kg.median()), "height_median": float(res.height_cm.median())}


def extract_bp(conn, s, windows: pd.DataFrame, out: Path) -> dict:
    """SBP·DBP → bp.parquet [stay_id, var, itemid, charttime, available_time, value](obs_chart와 같은 형식)."""
    item_var = {i: v for v, (items, _, _) in BP_ITEMS.items() for i in items}
    sql = f"""
        select ce.stay_id, ce.itemid, ce.charttime, ce.storetime, ce.valuenum
        from {s.schema_icu}.chartevents ce
        join unnest(%(sid)s::int[], %(lo)s::timestamp[], %(hi)s::timestamp[]) as w(stay_id, lo, hi)
          on ce.stay_id = w.stay_id
        where ce.itemid = any(%(items)s) and ce.charttime >= w.lo and ce.charttime <= w.hi
          and ce.valuenum is not null
    """
    cur = conn.execute(sql, {"sid": windows.stay_id.astype(int).tolist(),
                             "lo": windows.lo.dt.to_pydatetime().tolist(),
                             "hi": windows.hi.dt.to_pydatetime().tolist(),
                             "items": list(item_var)})
    df = pd.DataFrame(cur.fetchall(), columns=["stay_id", "itemid", "charttime", "storetime", "valuenum"])
    for c in ("charttime", "storetime"):
        df[c] = pd.to_datetime(df[c])
    df["available_time"] = df.storetime.fillna(df.charttime)
    df["var"] = df.itemid.map(item_var)
    df["value"] = pd.to_numeric(df.valuenum, errors="coerce").astype(float)
    rep, keep = {}, pd.Series(False, index=df.index)
    for v, (_, lo, hi) in BP_ITEMS.items():
        m = df["var"] == v
        ok = m & df.value.between(lo, hi)
        keep |= ok
        rep[v] = {"rows": int(m.sum()), "out_of_range": int((m & ~ok).sum()),
                  "stays": int(df.loc[ok, "stay_id"].nunique())}
    df[keep][["stay_id", "var", "itemid", "charttime", "available_time", "value"]].to_parquet(
        out / "bp.parquet", index=False)
    return rep


def extract_comorbid(conn, s, hadm_ids: list[int], out: Path) -> dict:
    """이번 입원(hadm_id)보다 먼저 시작한 같은 환자의 입원들의 진단 코드 → 동반 질환 표시."""
    sql = f"""
        with cur as (
            select a.hadm_id, a.subject_id, a.admittime from {s.schema_hosp}.admissions a
            where a.hadm_id = any(%(hadm)s)
        )
        select cur.hadm_id, d.icd_code, d.icd_version
        from cur
        join {s.schema_hosp}.admissions p on p.subject_id = cur.subject_id and p.admittime < cur.admittime
        join {s.schema_hosp}.diagnoses_icd d on d.hadm_id = p.hadm_id
    """
    cur = conn.execute(sql, {"hadm": hadm_ids})
    dx = pd.DataFrame(cur.fetchall(), columns=["hadm_id", "icd_code", "icd_version"])
    cur = conn.execute(
        f"""select c.hadm_id, count(p.hadm_id) as n_prior
            from {s.schema_hosp}.admissions c
            left join {s.schema_hosp}.admissions p on p.subject_id = c.subject_id and p.admittime < c.admittime
            where c.hadm_id = any(%(hadm)s) group by c.hadm_id""", {"hadm": hadm_ids})
    res = pd.DataFrame(cur.fetchall(), columns=["hadm_id", "n_prior_admissions"])
    code = dx.icd_code.astype(str).str.strip().str.upper()
    for name, by_ver in COMORBID.items():
        hit = pd.Series(False, index=dx.index)
        for ver, prefixes in by_ver.items():
            hit |= (dx.icd_version == ver) & code.str.startswith(tuple(prefixes))
        res[name] = res.hadm_id.isin(dx.hadm_id[hit]).astype(int)
    res.to_parquet(out / "comorbid.parquet", index=False)
    return {"admissions": len(res), "with_prior_admission": int((res.n_prior_admissions > 0).sum()),
            **{k: int(res[k].sum()) for k in COMORBID}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="추가 입력 추출(수액·근이완제·소변량·체중/키·이탈 평가 등)")
    ap.add_argument("--cases", default=str(PROJECT_ROOT / "data" / "m1" / "cases.parquet"))
    ap.add_argument("--out", default=str(PROJECT_ROOT / "data" / "m2" / "extra"))
    ap.add_argument("--only", nargs="+", choices=EXTRACTS, default=list(EXTRACTS),
                    help="이것만 추출한다(나머지 파일과 report.json의 나머지 항목은 그대로)")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cases = pd.read_parquet(args.cases, columns=["stay_id", "hadm_id", "t0"])
    windows = stay_windows(cases)
    s = load_db_settings()
    t = time.time()
    rp = out / "report.json"
    report = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else {}
    pd.set_option("display.width", 200)
    with connect(s) as conn:
        if "comorbid" in args.only:
            print("동반 질환(이전 입원 진단 코드)…", flush=True)
            report["comorbid"] = extract_comorbid(conn, s, cases.hadm_id.dropna().astype(int).unique().tolist(), out)
            print("동반 질환(입원 수):", json.dumps(report["comorbid"], ensure_ascii=False))
        if "sedation" in args.only:
            print("진정제·마약성 진통제(inputevents)…", flush=True)
            report["sedation_items"] = extract_sedation(conn, s, windows, out)
            print("진정제 항목:\n" + pd.DataFrame(report["sedation_items"]).to_string(index=False))
        if "weaning" in args.only:
            print("SBT·NIF·RSBI·cuff leak(chartevents, 전체를 훑어 오래 걸릴 수 있음)…", flush=True)
            report["weaning_items"] = extract_weaning(conn, s, windows, out)
            print("이탈 평가 항목(발관 고려 때 시행, 전략 연관):\n"
                  + pd.DataFrame(report["weaning_items"]).to_string(index=False))
        if "bp" in args.only:
            print("SBP·DBP(chartevents)…", flush=True)
            report["bp"] = extract_bp(conn, s, windows, out)
            print("혈압(행 수, 범위 밖, 입실 수):", json.dumps(report["bp"], ensure_ascii=False))
        if "fluids" in args.only:
            print("수액(inputevents 정질액·교질액)…", flush=True)
            report["fluids"] = extract_fluids(conn, s, windows, out)
            print("수액:", json.dumps(report["fluids"], ensure_ascii=False))
        if "nmb" in args.only:
            print("근이완제(inputevents)…", flush=True)
            report["nmb_items"] = extract_nmb(conn, s, windows, out)
            print("근이완제 항목:\n" + pd.DataFrame(report["nmb_items"]).to_string(index=False))
        if "urine" in args.only:
            print("소변량(mimiciv_derived.urine_output)…", flush=True)
            report["urine"] = extract_urine(conn, s, windows, out)
            print("소변량:", json.dumps(report["urine"], ensure_ascii=False))
        if "body" in args.only:
            print("체중·키(chartevents, 전체를 훑어 오래 걸릴 수 있음)…", flush=True)
            report["body"] = extract_body(conn, s, windows.stay_id.astype(int).tolist(), out)
            print("체중·키:", json.dumps(report["body"], ensure_ascii=False))
    report.update(stays=len(windows), seconds=round(time.time() - t, 1))
    rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n저장: {out} ({report['seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
