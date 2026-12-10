"""관측값 추출(project_plan.md 2.4): PostgreSQL → data/m2/ 긴 형식 parquet.

    python -m ventflow.data.observations

- 대상: M1 판단 사례가 있는 입실의 [가장 이른 t₀ − 72h, 가장 늦은 t₀ + 24h](이력 창 72시간).
- chartevents·labevents는 itemid 인덱스가 없어 매번 전체를 훑으므로, 필요한 항목을 한 번의 스캔으로
  뽑아 스트리밍으로 저장한다.
- 단위 변환과 허용 범위 필터를 적용하고, available_time = storetime(없으면 charttime)을 붙인다.
- 혈액가스(pH·PaCO₂·PaO₂)는 같은 검체의 Specimen Type(52033)이 동맥혈인 것만 남긴다.

산출(data/m2/): obs.parquet(수치), obs_text.parquet(범주 기록), ne_equivalent.parquet,
obs_report.json(변수별 행 수·범위 밖 비율 등 집계). 화면에는 집계만 출력한다(2.5).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ventflow.config.settings import PROJECT_ROOT, load_db_settings

from . import variables as V
from .db import connect

BATCH = 500_000
OBS_SCHEMA = pa.schema(
    [
        ("stay_id", pa.int64()),
        ("var", pa.string()),
        ("itemid", pa.int32()),
        ("charttime", pa.timestamp("us")),
        ("available_time", pa.timestamp("us")),
        ("value", pa.float32()),
    ]
)
TEXT_SCHEMA = pa.schema(
    [
        ("stay_id", pa.int64()),
        ("var", pa.string()),
        ("itemid", pa.int32()),
        ("charttime", pa.timestamp("us")),
        ("available_time", pa.timestamp("us")),
        ("value_text", pa.string()),
    ]
)


def stay_windows(cases: pd.DataFrame, history_h: float = 72, horizon_h: float = 24) -> pd.DataFrame:
    g = cases.groupby("stay_id").agg(hadm_id=("hadm_id", "first"), lo=("t0", "min"), hi=("t0", "max"))
    g["lo"] = g.lo - pd.Timedelta(hours=history_h)
    g["hi"] = g.hi + pd.Timedelta(hours=horizon_h)
    return g.reset_index()


class _Stats:
    def __init__(self):
        self.d: dict[str, dict[str, int]] = {}

    def add(self, var: str, key: str, n: int):
        self.d.setdefault(var, {}).setdefault(key, 0)
        self.d[var][key] += int(n)


def tidy_numeric(df: pd.DataFrame, item_to_var: dict[int, str], stats: _Stats) -> pd.DataFrame:
    """원 행 → [stay_id, var, itemid, charttime, available_time, value]. 단위 변환과 범위 필터."""
    df = df.copy()
    df["var"] = df.itemid.map(item_to_var)
    df["available_time"] = df.storetime.fillna(df.charttime)
    out = []
    for var, g in df.groupby("var", sort=False):
        spec = V.BY_NAME[var]
        v = np.array(g.valuenum.to_numpy(dtype=float), copy=True)
        for item, f in spec.convert.items():
            m = g.itemid.to_numpy() == item
            v[m] = f(v[m])
        stats.add(var, "rows", len(g))
        ok = np.isfinite(v)
        stats.add(var, "missing_valuenum", (~ok).sum())
        if spec.lo is not None:
            rng = (v >= spec.lo) & (v <= spec.hi)
            stats.add(var, "out_of_range", (ok & ~rng).sum())
            ok &= rng
        g = g.loc[ok, ["stay_id", "var", "itemid", "charttime", "available_time"]].copy()
        g["value"] = v[ok].astype(np.float32)
        stats.add(var, "kept", len(g))
        out.append(g)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=OBS_SCHEMA.names)


def map_text_scores(df: pd.DataFrame, item_to_var: dict[int, str], stats: _Stats) -> pd.DataFrame:
    """범주 기록 → 순서 점수 수치 관측. 사전에 없는 값은 버리고 'unmapped'로 집계한다."""
    df = df.copy()
    df["var"] = df.itemid.map(item_to_var)
    df["available_time"] = df.storetime.fillna(df.charttime)
    out = []
    for var, g in df.groupby("var", sort=False):
        tmap = V.BY_NAME[var].text_map
        v = g.value_text.astype("string").str.strip().map(tmap).astype(float)
        ok = v.notna().to_numpy()
        stats.add(var, "rows", len(g))
        stats.add(var, "unmapped", (~ok).sum())
        g = g.loc[ok, ["stay_id", "var", "itemid", "charttime", "available_time"]].copy()
        g["value"] = v[ok].to_numpy(np.float32)
        stats.add(var, "kept", len(g))
        out.append(g)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=OBS_SCHEMA.names)


def _write(writer: pq.ParquetWriter, df: pd.DataFrame, schema: pa.Schema):
    if len(df):
        writer.write_table(pa.Table.from_pandas(df[schema.names], schema=schema, preserve_index=False))


def extract_chart(conn, s, windows: pd.DataFrame, out: Path, stats: _Stats):
    num_items = [i for v in V.VARIABLES if v.source == "chart" and not v.text for i in v.itemids]
    text_items = [i for v in V.VARIABLES if v.source == "chart" and v.text for i in v.itemids]
    mapped_items = [i for v in V.VARIABLES if v.source == "chart" and v.text_map for i in v.itemids]
    item_to_var = V.itemid_to_variable("chart")
    sql = f"""
        select ce.stay_id, ce.itemid, ce.charttime, ce.storetime, ce.valuenum,
               case when ce.itemid = any(%(text)s) then ce.value end as value_text
        from {s.schema_icu}.chartevents ce
        join unnest(%(sid)s::int[], %(lo)s::timestamp[], %(hi)s::timestamp[]) as w(stay_id, lo, hi)
          on ce.stay_id = w.stay_id
        where ce.itemid = any(%(items)s) and ce.charttime >= w.lo and ce.charttime <= w.hi
    """
    params = {
        "text": text_items + mapped_items,
        "items": num_items + text_items + mapped_items,
        "sid": windows.stay_id.astype(int).tolist(),
        "lo": windows.lo.dt.to_pydatetime().tolist(),
        "hi": windows.hi.dt.to_pydatetime().tolist(),
    }
    w_num = pq.ParquetWriter(out / "obs_chart.parquet", OBS_SCHEMA)
    w_txt = pq.ParquetWriter(out / "obs_text.parquet", TEXT_SCHEMA)
    from tqdm import tqdm

    n = 0
    bar = tqdm(desc="chartevents", unit="행", unit_scale=True)
    with conn.cursor(name="chart_stream") as cur:
        cur.itersize = BATCH
        cur.execute(sql, params)
        cols = None
        while True:
            rows = cur.fetchmany(BATCH)
            if not rows:
                break
            cols = cols or [d.name for d in cur.description]
            df = pd.DataFrame(rows, columns=cols)
            for c in ("charttime", "storetime"):
                df[c] = pd.to_datetime(df[c])
            is_mapped = df.itemid.isin(mapped_items)
            if is_mapped.any():
                _write(w_num, map_text_scores(df[is_mapped], item_to_var, stats), OBS_SCHEMA)
            df = df[~is_mapped]
            is_text = df.itemid.isin(text_items)
            t = df[is_text & df.value_text.notna()].copy()
            if len(t):
                t["var"] = t.itemid.map(item_to_var)
                t["available_time"] = t.storetime.fillna(t.charttime)
                for var, g in t.groupby("var"):
                    stats.add(var, "rows", len(g))
                    stats.add(var, "kept", len(g))
                _write(w_txt, t, TEXT_SCHEMA)
            _write(w_num, tidy_numeric(df[~is_text], item_to_var, stats), OBS_SCHEMA)
            n += len(df)
            bar.update(len(df))
    bar.close()
    w_num.close()
    w_txt.close()


def extract_lab(conn, s, windows: pd.DataFrame, out: Path, stats: _Stats):
    sql = f"""
        select le.hadm_id, le.specimen_id, le.itemid, le.charttime, le.storetime, le.valuenum,
               case when le.itemid = %(spec)s then le.value end as value_text
        from {s.schema_hosp}.labevents le
        join unnest(%(hadm)s::int[], %(lo)s::timestamp[], %(hi)s::timestamp[]) as w(hadm_id, lo, hi)
          on le.hadm_id = w.hadm_id
        where le.itemid = any(%(items)s) and le.charttime >= w.lo and le.charttime <= w.hi
    """
    params = {
        "spec": V.SPECIMEN_TYPE_ITEM,
        "items": V.lab_itemids(),
        "hadm": windows.hadm_id.astype(int).tolist(),
        "lo": windows.lo.dt.to_pydatetime().tolist(),
        "hi": windows.hi.dt.to_pydatetime().tolist(),
    }
    cur = conn.execute(sql, params)
    df = pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])
    for c in ("charttime", "storetime"):
        df[c] = pd.to_datetime(df[c])
    df = filter_arterial(df, stats)
    df["stay_id"] = df.hadm_id.map(windows.set_index("hadm_id").stay_id)
    tidy = tidy_numeric(df, V.itemid_to_variable("lab"), stats)
    pq.write_table(pa.Table.from_pandas(tidy[OBS_SCHEMA.names], schema=OBS_SCHEMA, preserve_index=False),
                   out / "obs_lab.parquet")
    print(f"  labevents   {len(df):>12,}행")


def filter_arterial(df: pd.DataFrame, stats: _Stats) -> pd.DataFrame:
    """혈액가스 변수는 같은 specimen_id의 Specimen Type이 동맥혈(ART.)인 행만 남긴다."""
    spec = df[df.itemid == V.SPECIMEN_TYPE_ITEM].set_index("specimen_id").value_text
    spec = spec[~spec.index.duplicated()]
    df = df[df.itemid != V.SPECIMEN_TYPE_ITEM].copy()
    art_items = {i for v in V.VARIABLES if v.arterial_only for i in v.itemids}
    is_bg = df.itemid.isin(art_items)
    stype = df.specimen_id.map(spec)
    keep = ~is_bg | (stype == V.ARTERIAL_SPECIMEN)
    item_to_var = V.itemid_to_variable("lab")
    for item, g in df[is_bg].groupby("itemid"):
        stats.add(item_to_var[item], "non_arterial_or_unknown_specimen", (~keep[g.index]).sum())
    return df[keep]


def extract_ne(conn, s, windows: pd.DataFrame, out: Path):
    sql = f"""
        select n.stay_id, n.starttime, n.endtime, n.norepinephrine_equivalent_dose as ne_equivalent
        from {s.schema_derived}.norepinephrine_equivalent_dose n
        where n.stay_id = any(%s)
    """
    cur = conn.execute(sql, (windows.stay_id.astype(int).tolist(),))
    df = pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])
    df["ne_equivalent"] = df.ne_equivalent.astype(float)
    df.to_parquet(out / "ne_equivalent.parquet", index=False)
    print(f"  NE equivalent {len(df):>10,}행")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="관측값 추출")
    ap.add_argument("--cases", default=str(PROJECT_ROOT / "data" / "m1" / "cases.parquet"))
    ap.add_argument("--out", default=str(PROJECT_ROOT / "data" / "m2"))
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cases = pd.read_parquet(args.cases, columns=["stay_id", "hadm_id", "t0"])
    windows = stay_windows(cases)
    s = load_db_settings()
    stats = _Stats()
    t = time.time()
    with connect(s) as conn:
        extract_ne(conn, s, windows, out)
        extract_lab(conn, s, windows, out, stats)
        extract_chart(conn, s, windows, out, stats)
    report = {
        "stays": len(windows),
        "mimic_version": s.mimic_version,
        "variables": stats.d,
        "seconds": round(time.time() - t, 1),
    }
    (out / "obs_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
