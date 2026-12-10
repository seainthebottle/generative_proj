"""뷰어 전용: 코호트 규칙 중 'ICU 입실 후 48시간'만 줄여(기본 24시간) 고른 입실의 판단 사례를 더 만든다.

학습·평가 자료(cases.parquet 등)는 바꾸지 않는다. 고른 입실에 대해 cohort.build_cases를 줄인 규칙으로 다시 돌려
원래 코호트에 없던 이른 사례(t₀ < 입실 + 48h)만 골라 붙이고, 사례별 자료(시간별 상태, 처치 비트, 처치 채널,
이전 환기 횟수)를 같은 함수로 만든다. 모델은 48시간 이후 사례로만 학습했으므로 이 시점의 예측은 학습 분포 밖이다
(이력이 24–48시간으로 짧다).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

NS = "datetime64[ns]"
EARLY_COL = "viewer_early"


def build_early_cases(m1: Path, stay_ids: list[int], split: pd.Series, min_icu_h: float) -> pd.DataFrame:
    """고른 입실에서 줄인 규칙으로만 생기는 사례(t₀ < 입실 + 원래 기준). split은 stay_id → 분할."""
    from ventflow.data import cohort as C

    raw = C._fix_types(C.load_raw(m1 / "raw", refresh=False))
    st = raw["stays"][raw["stays"].stay_id.isin(stay_ids)]
    hadm = set(st.hadm_id.dropna().tolist())
    vent = raw["ventilation"][raw["ventilation"].stay_id.isin(stay_ids)]
    procs = raw["procedures"][raw["procedures"].stay_id.isin(stay_ids)]
    code = raw["code_status"][raw["code_status"].hadm_id.isin(hadm)]
    base = C.CohortConfig()
    cases, _ = C.build_cases(st, vent, procs, code, C.CohortConfig(min_icu_hours=min_icu_h))
    early = cases[cases.t0 < cases.intime + pd.Timedelta(hours=base.min_icu_hours)].copy()
    early["split"] = early.stay_id.map(split).to_numpy()
    for c in ("t0", "vent_start", "vent_end", "intime", "outtime", "death_time"):
        early[c] = early[c].astype(NS)
    return early.reset_index(drop=True)


def extend(cases: pd.DataFrame, hourly: pd.DataFrame, stay_ids: list[int], m1: Path, m2: Path,
           min_icu_h: float = 24.0) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """(cases + 이른 사례, hourly + 그 시간별 상태, 더한 수). 원래 사례의 위치는 그대로다."""
    from ventflow.data import support as S
    from ventflow.data import therapy as TH
    from ventflow.data import treatments as TX
    from ventflow.features.dataset import prior_imv_episodes

    split = cases.drop_duplicates("stay_id").set_index("stay_id").split
    new = build_early_cases(m1, stay_ids, split, min_icu_h)
    if not len(new):
        return cases, hourly, 0
    n0 = len(cases)
    sid = new.stay_id.unique().tolist()
    filt = [("stay_id", "in", sid)]

    vent_raw = pd.read_parquet(m1 / "raw" / "ventilation.parquet", filters=filt)
    vent_raw["starttime"], vent_raw["endtime"] = vent_raw.starttime.astype(NS), vent_raw.endtime.astype(NS)
    new["prior_imv_episodes"] = prior_imv_episodes(new, vent_raw).to_numpy()
    ext_all = pd.concat([cases.loc[cases.stay_id.isin(sid) & (cases.action == 0)], new[new.action == 0]])
    vent = S.truncate_at_extubation(vent_raw, ext_all)
    text = pd.read_parquet(m2 / "obs_text.parquet", filters=filt)
    text["charttime"] = text.charttime.astype(NS)
    hs = S.hourly_states(new, vent, text)
    hs = hs.sort_values(["case", "hour"])
    states = hs.support_state.to_numpy().reshape(len(new), -1)
    death = hs.death.to_numpy().reshape(len(new), -1)

    if any(c.endswith("_bits") for c in cases.columns):  # 처치 비트(data/treatments.py)
        sed = pd.read_parquet(m2 / "extra" / "sedation.parquet")
        ne = pd.read_parquet(m2 / "ne_equivalent.parquet")
        for df in (sed, ne):
            for c in ("starttime", "endtime"):
                df[c] = df[c].astype(NS)
        iv = {"tx_sedation": TX.merged_intervals(TX.sedation_intervals(sed)),
              "tx_vasopressor": TX.merged_intervals(TX.vasopressor_intervals(ne))}
        for v in TX.TX_VARS:
            new[f"{v}_bits"] = TX.case_bits(new, iv[v])

    attrs = dict(cases.attrs)
    if "therapy" in attrs:  # 처치 채널(data/therapy.py): 원래 배열 뒤에 붙인다
        samples, rates = TH.load_sources(m1, m2, sid)
        arr = TH.case_channels(new, states, death, samples, rates)
        base = np.asarray(attrs["therapy"].arr)
        attrs["therapy"] = TH.SharedArray(np.concatenate([base, arr]))
        new["therapy_idx"] = np.arange(len(base), len(base) + len(new))

    new[EARLY_COL] = True
    out = pd.concat([cases.assign(**{EARLY_COL: False}), new.reindex(columns=[*cases.columns, EARLY_COL])],
                    ignore_index=True)
    for c in ("t0", "vent_start", "vent_end", "intime", "outtime", "death_time"):
        out[c] = out[c].astype(NS)
    out[EARLY_COL] = out[EARLY_COL].astype(bool)
    out.attrs.update(attrs)
    hs = hs.assign(case=hs.case.to_numpy() + n0)
    return out, pd.concat([hourly, hs[hourly.columns]], ignore_index=True), len(new)
