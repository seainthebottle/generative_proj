"""시간별 처치 자료(project_plan.md 11.4의 2): 진정제 지속 주입 on/off와 승압제 on/off.

    python -m ventflow.data.treatments

입력: data/m2/extra/sedation.parquet(ventflow.data.extra_inputs), data/m2/ne_equivalent.parquet(observations.py),
data/m1/cases.parquet, data/m1/raw/stays.parquet.

정의:
- 진정제(sedation): propofol·dexmedetomidine·benzodiazepine·ketamine의 지속 주입(rate가 있고 끝 > 시작). 마약성
  진통제와 일회 투여(push)는 넣지 않는다.
- 승압제(vasopressor): NE equivalent > 0 구간(mimiciv_derived, 저장 시각 없음).
- 한 시간 창 (t − 1h, t]에 주입 구간이 조금이라도 겹치면 on(1), 아니면 0.

산출(data/m2/):
- treat_case_hourly.parquet: 사례(stay_id, t0)마다 t₀ 기준 0…24시(창 (t₀+h−1, t₀+h])의 on/off를 비트로 담은
  tx_sedation_bits, tx_vasopressor_bits(비트 h = h시). 생성 목표(1…24시)다. 퇴실·사망 뒤 모름 처리는 조립 때
  시간별 상태(hourly_states)와 같게 한다.
- treat_obs.parquet: 입실마다 입실 시각부터 1시간 간격 시각 t의 on/off 관측(var tx_sedation, tx_vasopressor).
  이력 토큰으로 쓴다(train --treat-inputs). 저장 시각은 t로 둔다. 주입 기록의 저장 지연은 반영하지 않는다
  (승압제 구간과 같은 한계, 계획서 4.1).
화면에는 집계만 출력한다(2.5).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

SEDATIVES = ("propofol", "dexmedetomidine", "benzodiazepine", "ketamine")
TX_VARS = ("tx_sedation", "tx_vasopressor")
N_TX_HOURS = 25  # 0…24시
NS = "datetime64[ns]"


def merged_intervals(df: pd.DataFrame) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """[stay_id, starttime, endtime] → 입실마다 겹침을 합친 구간(시작·끝 정렬, ns 정수)."""
    out = {}
    if not len(df):
        return out
    df = df.sort_values(["stay_id", "starttime"], kind="stable")
    for sid, g in df.groupby("stay_id", sort=False):
        s = g.starttime.to_numpy(NS).astype(np.int64)
        e = g.endtime.to_numpy(NS).astype(np.int64)
        ms, me = [s[0]], [e[0]]
        for a, b in zip(s[1:], e[1:]):
            if a <= me[-1]:
                me[-1] = max(me[-1], b)
            else:
                ms.append(a)
                me.append(b)
        out[int(sid)] = (np.asarray(ms), np.asarray(me))
    return out


def overlaps(iv: tuple[np.ndarray, np.ndarray] | None, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """창 (lo, hi]마다 합친 구간 중 하나라도 겹치는가(시작 < hi, 끝 > lo). lo·hi는 ns 정수."""
    if iv is None or not len(iv[0]):
        return np.zeros(np.shape(lo), dtype=bool)
    s, e = iv
    idx = np.searchsorted(s, hi, side="left") - 1  # 시작 < hi인 마지막 구간
    ok = idx >= 0
    return ok & (e[np.clip(idx, 0, None)] > lo)


def case_bits(cases: pd.DataFrame, iv: dict) -> np.ndarray:
    """사례마다 0…24시 창의 on 비트 [N] int64."""
    H = np.int64(3_600_000_000_000)
    t0 = cases.t0.to_numpy(NS).astype(np.int64)
    bits = np.zeros(len(cases), dtype=np.int64)
    from tqdm import tqdm

    groups = pd.Series(np.arange(len(cases))).groupby(cases.stay_id.to_numpy()).indices
    for s, m in tqdm(groups.items(), total=len(groups), desc="사례별 처치 비트", unit="입실", leave=False):
        it = iv.get(int(s))
        if it is None:
            continue
        hrs = np.arange(N_TX_HOURS, dtype=np.int64)
        hi = t0[m, None] + hrs[None, :] * H
        on = overlaps(it, hi - H, hi)  # [n, 25]
        bits[m] = (on.astype(np.int64) << hrs[None, :]).sum(1)
    return bits


def unpack_bits(bits, hours: int = N_TX_HOURS) -> np.ndarray:
    """비트 → [..., hours] 0/1."""
    b = np.asarray(bits, dtype=np.int64)
    return ((b[..., None] >> np.arange(hours, dtype=np.int64)) & 1).astype(np.int8)


def stay_hourly_obs(stays: pd.DataFrame, iv: dict, var: str) -> pd.DataFrame:
    """입실마다 입실 시각 + k시간(k ≥ 1, 퇴실까지) 시각 t의 창 (t − 1h, t] on/off 관측."""
    H = pd.Timedelta(hours=1)
    from tqdm import tqdm

    rows = []
    for st in tqdm(stays.itertuples(index=False), total=len(stays), desc=f"이력 관측 {var}", unit="입실", leave=False):
        if pd.isna(st.intime) or pd.isna(st.outtime):
            continue
        n = int((st.outtime - st.intime) / H)
        if n < 1:
            continue
        t = pd.date_range(st.intime + H, periods=n, freq="h").to_numpy(NS)
        ti = t.astype(np.int64)
        on = overlaps(iv.get(int(st.stay_id)), ti - np.int64(3_600_000_000_000), ti)
        rows.append(pd.DataFrame({"stay_id": st.stay_id, "var": var, "charttime": t, "available_time": t,
                                  "value": on.astype(float)}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["stay_id", "var", "charttime", "available_time", "value"])


def sedation_intervals(sed: pd.DataFrame) -> pd.DataFrame:
    m = sed.group.isin(SEDATIVES) & sed.rate.notna() & (sed.endtime > sed.starttime)
    return sed.loc[m, ["stay_id", "starttime", "endtime"]]


def vasopressor_intervals(ne: pd.DataFrame) -> pd.DataFrame:
    m = (ne.ne_equivalent > 0) & (ne.endtime > ne.starttime)
    return ne.loc[m, ["stay_id", "starttime", "endtime"]]


def main(argv=None) -> int:
    from ventflow.config.settings import PROJECT_ROOT

    ap = argparse.ArgumentParser(description="시간별 처치(진정제·승압제 on/off)")
    ap.add_argument("--m1", default=str(PROJECT_ROOT / "data" / "m1"))
    ap.add_argument("--m2", default=str(PROJECT_ROOT / "data" / "m2"))
    args = ap.parse_args(argv)
    m1, m2 = Path(args.m1), Path(args.m2)
    t = time.time()
    cases = pd.read_parquet(m1 / "cases.parquet", columns=["stay_id", "t0", "action", "split"])
    cases["t0"] = cases.t0.astype(NS)
    stays = pd.read_parquet(m1 / "raw" / "stays.parquet", columns=["stay_id", "intime", "outtime"])
    stays = stays[stays.stay_id.isin(cases.stay_id.unique())]
    for c in ("intime", "outtime"):
        stays[c] = stays[c].astype(NS)
    sed = pd.read_parquet(m2 / "extra" / "sedation.parquet")
    ne = pd.read_parquet(m2 / "ne_equivalent.parquet")
    for df in (sed, ne):
        for c in ("starttime", "endtime"):
            df[c] = df[c].astype(NS)
    iv = {"tx_sedation": merged_intervals(sedation_intervals(sed)),
          "tx_vasopressor": merged_intervals(vasopressor_intervals(ne))}

    out = cases[["stay_id", "t0"]].copy()
    for v in TX_VARS:
        out[f"{v}_bits"] = case_bits(cases, iv[v])
    out.to_parquet(m2 / "treat_case_hourly.parquet", index=False)
    obs = pd.concat([stay_hourly_obs(stays, iv[v], v) for v in TX_VARS], ignore_index=True)
    obs.to_parquet(m2 / "treat_obs.parquet", index=False)

    summary = {"cases": len(cases), "stays": int(stays.stay_id.nunique()), "history_rows": int(len(obs))}
    for v in TX_VARS:
        on = unpack_bits(out[f"{v}_bits"].to_numpy())
        for a, name in ((0, "extubation"), (1, "maintain")):
            m = (cases.action == a).to_numpy()
            summary[f"{v}_{name}"] = {"t0_window": round(float(on[m, 0].mean()), 4),
                                      "hour_1": round(float(on[m, 1].mean()), 4),
                                      "hour_6": round(float(on[m, 6].mean()), 4),
                                      "hour_24": round(float(on[m, 24].mean()), 4)}
    (m2 / "treat_report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print(f"저장: {m2 / 'treat_case_hourly.parquet'}, {m2 / 'treat_obs.parquet'} ({time.time() - t:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
