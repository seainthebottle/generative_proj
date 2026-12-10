"""분석 전용 추가 입력 추출: 모델 입력이 아니다. 급변 예측에 도움이 되는지 재 보는 데만 쓴다.

    python -m ventflow.data.extra_inputs

산출(data/m2/extra/, 모델 학습·생성은 읽지 않는다):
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
EXTRACTS = ("comorbid", "sedation", "weaning", "bp")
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
    ap = argparse.ArgumentParser(description="분석 전용 추가 입력 추출(모델 입력 아님)")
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
    report.update(stays=len(windows), seconds=round(time.time() - t, 1))
    rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n저장: {out} ({report['seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
