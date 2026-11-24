"""M1 마무리: 이탈 준비 상태 표시와 변수별 결측률·측정 빈도(project_plan.md 2.2, 11.1).

    python -m ventflow.data.readiness

- 이탈 준비 표시는 선정 기준이 아니다. 각 t₀에 표시만 하고 하위군 분석·기술 통계에 쓴다.
  판정에는 최근 6시간 안에 측정되고 t₀까지 저장된 값만 쓰며, 그중 측정 시각이 가장 늦은 값을 쓴다
  (늦게 입력된 과거값이 최신 측정값을 덮어쓰지 않는다).
- 결측률·측정 빈도는 학습 표집 규칙(발관 사례 전부 + 환자별 유지 사례 최대 K개)으로 뽑은 사례에서 낸다.

cases.parquet에 ready_* 열을 더하고, data/m1/obs_summary.json에 집계를 쓴다. 화면에는 집계만 출력한다.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ventflow.config.settings import PROJECT_ROOT

MIN_CELL = 10
LOOKBACK = pd.Timedelta(hours=6)


# ----------------------------------------------------------------------------- 시점 값 조회
def latest_value_at(
    cases: pd.DataFrame, obs: pd.DataFrame, lookback: pd.Timedelta = LOOKBACK, max_steps: int = 50
) -> np.ndarray:
    """각 사례(stay_id, t0)에서 charttime ∈ [t0 − lookback, t0], available_time ≤ t0인 관측 중
    charttime이 가장 늦은 값. 없으면 NaN.

    obs: [stay_id, charttime, available_time, value]
    """
    out = np.full(len(cases), np.nan)
    if len(obs) == 0 or len(cases) == 0:
        return out
    o = obs.sort_values(["stay_id", "charttime"]).reset_index(drop=True)
    o_stay = o.stay_id.to_numpy()
    o_ct = o.charttime.to_numpy()
    o_av = o.available_time.to_numpy()
    o_val = o.value.to_numpy(dtype=float)

    c = cases[["stay_id", "t0"]].reset_index(drop=True)
    left = c.reset_index().sort_values("t0")
    right = o.reset_index().rename(columns={"index": "pos"})[["stay_id", "charttime", "pos"]].sort_values("charttime")
    m = pd.merge_asof(left, right, left_on="t0", right_on="charttime", by="stay_id", direction="backward")
    pos = m.set_index("index").pos.reindex(range(len(c))).to_numpy(dtype=float)
    t0 = c.t0.to_numpy()
    stay = c.stay_id.to_numpy()
    lo = t0 - lookback.to_timedelta64()

    pending = ~np.isnan(pos)
    p = np.where(pending, pos, 0).astype(np.int64)
    for _ in range(max_steps):
        if not pending.any():
            break
        idx = np.where(pending)[0]
        pp = p[idx]
        valid = (pp >= 0) & (o_stay[np.clip(pp, 0, None)] == stay[idx]) & (o_ct[np.clip(pp, 0, None)] >= lo[idx])
        # 범위를 벗어나면 이 사례는 값 없음으로 끝낸다
        pending[idx[~valid]] = False
        ok = valid & (o_av[np.clip(pp, 0, None)] <= t0[idx])
        out[idx[ok]] = o_val[pp[ok]]
        pending[idx[ok]] = False
        step = idx[valid & ~ok]
        p[step] -= 1
    return out


def ne_at(cases: pd.DataFrame, ne: pd.DataFrame) -> np.ndarray:
    """t₀를 포함하는 투여 구간(start ≤ t₀ < end)의 NE equivalent. 구간이 없으면 0(2.2)."""
    out = np.zeros(len(cases))
    if len(ne) == 0:
        return out
    n = ne.dropna(subset=["starttime"]).sort_values("starttime")
    left = cases[["stay_id", "t0"]].reset_index(drop=True).reset_index().sort_values("t0")
    m = pd.merge_asof(left, n, left_on="t0", right_on="starttime", by="stay_id", direction="backward")
    m = m.set_index("index").reindex(range(len(cases)))
    active = m.endtime.notna() & (m.t0 < m.endtime)
    out[active.to_numpy()] = m.loc[active, "ne_equivalent"].to_numpy(dtype=float)
    return out


# ----------------------------------------------------------------------------- 이탈 준비
CRITERIA = ["fio2", "peep", "spo2", "map", "vasopressor", "consciousness"]


def readiness_flags(values: dict[str, np.ndarray], ne: np.ndarray) -> pd.DataFrame:
    """항목별 충족(True)/미충족(False)/판정 불가(NA). 전체 ready는 모든 항목 충족일 때만 True."""

    def crit(x, cond):
        r = pd.array(cond, dtype="boolean")
        r[np.isnan(x)] = pd.NA
        return r

    f = pd.DataFrame(
        {
            "ready_fio2": crit(values["fio2"], values["fio2"] <= 0.5),
            "ready_peep": crit(values["peep"], values["peep"] <= 8),
            "ready_spo2": crit(values["spo2"], values["spo2"] >= 90),
            "ready_map": crit(values["map"], values["map"] >= 65),
            "ready_vasopressor": pd.array(ne <= 0.05, dtype="boolean"),
        }
    )
    g, r = values["gcs_motor"], values["rass"]
    cons = (g >= 5) | ((r >= -2) & (r <= 1))
    cons_known = cons | (~np.isnan(g) & ~np.isnan(r))
    c = pd.array(cons, dtype="boolean")
    c[~cons_known] = pd.NA
    f["ready_consciousness"] = c
    cols = [f"ready_{k}" for k in CRITERIA]
    all_met = f[cols].fillna(False).all(axis=1)
    f["ready"] = all_met  # 판정 불가 항목이 있으면 충족으로 보지 않는다
    f["ready_any_unknown"] = f[cols].isna().any(axis=1)
    return f


# ----------------------------------------------------------------------------- 결측률·측정 빈도
def analysis_sample(cases: pd.DataFrame, k: int = 4, seed: int = 7) -> pd.DataFrame:
    """발관 사례 전부 + 환자별 유지 사례 최대 K개(2.3의 학습 표집 규칙)."""
    rng = np.random.default_rng(seed)
    ext = cases[cases.action == 0]
    mnt = cases[cases.action == 1]
    key = rng.random(len(mnt))
    mnt = mnt.assign(_r=key).sort_values("_r").groupby("subject_id").head(k).drop(columns="_r")
    return pd.concat([ext, mnt]).sort_index()


def window_counts(cases: pd.DataFrame, obs: pd.DataFrame, start_h: float, end_h: float, cap_end=None) -> np.ndarray:
    """각 사례의 (t0 + start_h, t0 + end_h] 안 관측 수(charttime 기준). cap_end가 있으면 그 시각까지."""
    o = obs.sort_values(["stay_id", "charttime"])
    stays = np.sort(o.stay_id.unique())
    rank = {s: i for i, s in enumerate(stays)}
    base = pd.Timestamp("2100-01-01")

    def key(stay, t):
        r = pd.Series(stay).map(rank).to_numpy(dtype=float)
        h = (pd.to_datetime(t) - base) / pd.Timedelta(hours=1)
        return r * 1e7 + np.asarray(h, dtype=float)

    ok = np.sort(key(o.stay_id.to_numpy(), o.charttime.to_numpy()))
    lo_t = cases.t0 + pd.Timedelta(hours=start_h)
    hi_t = cases.t0 + pd.Timedelta(hours=end_h)
    if cap_end is not None:
        hi_t = pd.Series(np.minimum(hi_t.to_numpy(), cap_end.to_numpy()), index=cases.index)
    cnt = np.zeros(len(cases))
    has = cases.stay_id.isin(rank).to_numpy()
    if has.any():
        lo_k = key(cases.stay_id[has].to_numpy(), lo_t[has].to_numpy())
        hi_k = key(cases.stay_id[has].to_numpy(), hi_t[has].to_numpy())
        c = np.searchsorted(ok, hi_k, side="right") - np.searchsorted(ok, lo_k, side="right")
        cnt[has] = np.clip(c, 0, None)
    return cnt


def _cell(n):
    return int(n) if n >= MIN_CELL else f"<{MIN_CELL}"


def _frac(mask: np.ndarray):
    """비율. 분자나 여집합이 10 미만이면 값을 감추고 경계만 문자열로 쓴다(예: ">0.995")."""
    n, k = len(mask), int(mask.sum())
    if n < MIN_CELL:
        return None
    if k < MIN_CELL:
        return f"<{MIN_CELL / n:.4f}"
    if n - k < MIN_CELL:
        return f">{1 - MIN_CELL / n:.4f}"
    return round(k / n, 4)


def measurement_summary(sample: pd.DataFrame, obs: pd.DataFrame) -> dict:
    end = sample.outtime.copy()
    died = sample.death_time.notna() & (sample.death_time < end)
    end[died] = sample.death_time[died]
    out = {}
    for var, g in obs.groupby("var"):
        row = {}
        for a, name in ((0, "extubation"), (1, "maintain")):
            s = sample[sample.action == a]
            hist = window_counts(s, g, -48, 0)
            fu = window_counts(s, g, 0, 24, cap_end=end[s.index])
            fu1 = window_counts(s, g, 0, 1, cap_end=end[s.index])
            row[name] = {
                "cases": _cell(len(s)),
                "history48h_any": _frac(hist > 0),
                "history48h_median_count": float(np.median(hist)) if len(s) >= MIN_CELL else None,
                "followup24h_any": _frac(fu > 0),
                "followup24h_mean_count": round(float(fu.mean()), 2) if len(s) >= MIN_CELL else None,
                "followup_0_1h_any": _frac(fu1 > 0),
            }
        out[var] = row
    return out


def readiness_summary(cases: pd.DataFrame) -> dict:
    out = {}
    for a, name in ((0, "extubation"), (1, "maintain")):
        d = cases[cases.action == a]
        row = {"cases": _cell(len(d)), "ready": _frac(d.ready.to_numpy())}
        for k in CRITERIA:
            col = d[f"ready_{k}"]
            row[k] = {"met": _frac(col.fillna(False).to_numpy()), "unknown": _frac(col.isna().to_numpy())}
        out[name] = row
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="이탈 준비 표시와 결측률·측정 빈도")
    ap.add_argument("--m1", default=str(PROJECT_ROOT / "data" / "m1"))
    ap.add_argument("--m2", default=str(PROJECT_ROOT / "data" / "m2"))
    args = ap.parse_args(argv)
    m1, m2 = Path(args.m1), Path(args.m2)

    cases = pd.read_parquet(m1 / "cases.parquet")
    cases = cases.drop(columns=[c for c in cases.columns if c.startswith("ready")])
    obs = pd.concat(
        [pd.read_parquet(m2 / "obs_chart.parquet"), pd.read_parquet(m2 / "obs_lab.parquet")], ignore_index=True
    )
    for c in ("charttime", "available_time"):
        obs[c] = obs[c].astype("datetime64[ns]")
    ne = pd.read_parquet(m2 / "ne_equivalent.parquet")
    for c in ("starttime", "endtime"):
        ne[c] = pd.to_datetime(ne[c]).astype("datetime64[ns]")

    values = {}
    for v in ("fio2", "peep", "spo2", "map", "gcs_motor", "rass"):
        values[v] = latest_value_at(cases, obs[obs["var"] == v])
    flags = readiness_flags(values, ne_at(cases, ne))
    cases = pd.concat([cases.reset_index(drop=True), flags], axis=1)
    cases.to_parquet(m1 / "cases.parquet", index=False)

    sample = analysis_sample(cases)
    summary = {
        "readiness": readiness_summary(cases),
        "readiness_note": "판정 불가 항목이 있으면 ready=False. 값은 최근 6h, available_time ≤ t₀",
        "measurement_sample": {
            "rule": "발관 사례 전부 + 환자별 유지 사례 최대 4개(seed 7)",
            "extubation_cases": _cell(int((sample.action == 0).sum())),
            "maintain_cases": _cell(int((sample.action == 1).sum())),
        },
        "measurement": measurement_summary(sample, obs),
    }
    (m1 / "obs_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
