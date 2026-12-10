"""시간별 처치 채널(처치 사슬 확장): 생성에서 모델이 뽑거나, 실제값과 대조할 때 실제 처치로 고정한다.

    python -m ventflow.data.therapy

입력: data/m1/(cases.parquet, raw/stays.parquet), data/m2/(hourly_states.parquet, obs_chart.parquet,
fio2_effective.parquet, ne_equivalent.parquet, extra/sedation.parquet, extra/fluids.parquet, extra/nmb.parquet).
fluids·nmb는 ventflow.data.extra_inputs --only fluids nmb 로 먼저 뽑는다.

채널(사례마다 시간 창 (t₀ + h − 1, t₀ + h], h = 0…24. h = 0은 t₀ 직전 창)과 범주. −1은 모름.
- fio2: 실효 FiO₂(fio2_effective)의 창 끝 이전 마지막 기록(4시간 안). ≤0.30, ≤0.40, ≤0.50, ≤0.60, ≤0.80, >0.80.
  그 시간 상태가 실내 공기(0)이면 0.21로 보고 첫 구간.
- peep, ps(압력 지지), rr_set(설정 호흡수), vt_set(설정 일회호흡량): 환기기 설정. 그 시간 상태가 NIV(3)·침습 환기(4)가
  아니면 0(해당 없음), 맞으면 창 끝 이전 마지막 기록(4시간 안)의 구간 1…4. 기록이 없으면 peep은 모름이고,
  ps·rr_set·vt_set은 0(설정 없음)이다. 이 셋은 환기 모드에 따라 쓰지 않는 설정이라 기록이 없는 경우가 많다
  (첫 추출에서 유지 사례 1시의 기록 없음: ps 59%, rr_set 43%, vt_set 45%, peep 5%).
- fluid: 정질액·교질액 그 시간 주입량(mL, 주입 구간에 고르게 나눔): 0, ≤50, ≤150, ≤500, >500.
- vaso: NE equivalent 그 시간 평균(µg/kg/min): 0, ≤0.05, ≤0.15, ≤0.3, >0.3.
- sed: 진정제 지속 주입(propofol·dexmedetomidine·benzodiazepine·ketamine, data/treatments.py와 같은 정의) on/off.
- nmb: 근이완제 지속 주입 on/off.
상태가 모름(퇴실 뒤)이거나 사망인 시간은 모든 채널이 −1이다(조립 때 state_path로 다시 가린다).
h = 0 창은 측정 시각으로 정하고 저장 지연은 반영하지 않는다(처치 이력 토큰과 같은 한계).

산출(data/m2/):
- therapy_case_hourly.npy: [사례, 25, 채널] int8, cases.parquet 순서. 채널 순서는 CHANNELS.
- therapy_obs.parquet: 이력 토큰(입실 시각 + k시간, 창 (t − 1h, t]): tx_fluid(mL), tx_vaso_dose(µg/kg/min), tx_nmb(0/1).
  train --more-inputs therapy가 쓴다. 진정제·승압제 on/off 토큰은 treatments.py의 treat_obs.parquet.
- therapy_report.json: 채널별 범주 비율(발관·유지, 1·6·24시). 화면에는 집계만 출력한다(2.5).
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

NS = "datetime64[ns]"
N_H = 25  # 0…24시
LOCF_H = 4.0  # 설정·FiO₂ 기록을 이어 쓰는 최대 시간
VENT_STATES = (3, 4)
NMB_GROUP = "nmb"


@dataclass(frozen=True)
class Channel:
    name: str
    kind: str  # "sample"(마지막 기록) | "vent"(환기 설정, 해당 없음 0) | "rate"(시간 합·평균, 0 범주) | "on"
    edges: tuple[float, ...] = ()  # 구간 오른쪽 끝(≤)

    @property
    def size(self) -> int:
        if self.kind == "on":
            return 2
        if self.kind == "sample":
            return len(self.edges) + 1
        return len(self.edges) + 2  # 0(해당 없음·주입 없음) + 구간들 + 마지막 초과 구간


CHANNELS: tuple[Channel, ...] = (
    Channel("fio2", "sample", (0.30, 0.40, 0.50, 0.60, 0.80)),
    Channel("peep", "vent", (5.0, 8.0, 12.0)),
    Channel("ps", "vent", (5.0, 10.0, 15.0)),
    Channel("rr_set", "vent", (10.0, 16.0, 22.0)),
    Channel("vt_set", "vent", (400.0, 500.0, 600.0)),
    Channel("fluid", "rate", (50.0, 150.0, 500.0)),
    Channel("vaso", "rate", (0.05, 0.15, 0.3)),
    Channel("sed", "on"),
    Channel("nmb", "on"),
)
CHANNEL_NAMES = tuple(c.name for c in CHANNELS)
SIZES = tuple(c.size for c in CHANNELS)
# 처치 묶음 → 채널(evaluate --fix-treat 등에서 이름으로 고른다)
GROUPS = {
    "oxygen": ("fio2", "peep"),
    "ventilator": ("ps", "rr_set", "vt_set"),
    "fluid": ("fluid",),
    "drug": ("vaso", "sed", "nmb"),
}
MODE_DEPENDENT = ("ps", "rr_set", "vt_set")  # 환기 중 기록이 없으면 0(설정 없음)
VENT_VARS = {"peep": "peep", "ps": "pressure_support", "rr_set": "respiratory_rate_set", "vt_set": "tidal_volume_set"}
THERAPY_OBS_VARS = ("tx_fluid", "tx_vaso_dose", "tx_nmb")


class SharedArray:
    """DataFrame.attrs에 두는 배열 감싸개. pandas가 행을 꺼내거나 거를 때마다 attrs를 deepcopy하므로, 배열을 그대로
    두면 사례 하나 조립에 175MB를 복사한다(점검 학습에서 조립 속도가 초당 21사례). 복사하지 않고 같은 객체를 쓴다."""

    def __init__(self, arr):
        self.arr = arr

    def __deepcopy__(self, memo):
        return self

    def __copy__(self):
        return self

    def __getitem__(self, i):
        return self.arr[i]

    @property
    def shape(self):
        return self.arr.shape


def channel_indices(spec: str | None) -> tuple[int, ...]:
    """'all' | 묶음·채널 이름 쉼표 목록 → 채널 번호. None·빈 문자열이면 ()."""
    if not spec:
        return ()
    names: list[str] = []
    for tok in (t.strip() for t in spec.split(",")):
        if tok == "all":
            names += CHANNEL_NAMES
        elif tok in GROUPS:
            names += GROUPS[tok]
        elif tok in CHANNEL_NAMES:
            names.append(tok)
        else:
            raise ValueError(f"처치 채널·묶음 이름이 아닙니다: {tok} (채널 {', '.join(CHANNEL_NAMES)}, "
                             f"묶음 {', '.join(GROUPS)}, all)")
    return tuple(sorted({CHANNEL_NAMES.index(n) for n in names}))


def binned(ch: Channel, x: np.ndarray) -> np.ndarray:
    """값 → 범주(NaN은 −1). rate는 0이면 0, 나머지는 1부터. sample은 0부터. vent는 1부터(0은 해당 없음)."""
    x = np.asarray(x, dtype=float)
    # float32로 저장된 값(0.4 → 0.4000000059)이 경계 위로 넘어가지 않게 조금 낮춰 비교한다
    b = np.digitize(x - 1e-6 * np.maximum(1.0, np.abs(x)), ch.edges, right=True)  # ≤ 첫 끝 → 0
    if ch.kind == "rate":
        b = np.where(x <= 0, 0, b + 1)
    elif ch.kind == "vent":
        b = b + 1
    elif ch.kind == "on":
        b = (x > 0).astype(int)
    return np.where(np.isfinite(x), b, -1)


def hours_of(t) -> np.ndarray:
    return np.asarray(t, dtype=NS).astype(np.int64) / 3.6e12


# ----------------------------------------------------------------------------- 구간 적분
class Integrator:
    """입실 하나의 주입 기록(구간 [s, e]의 속도 r, 순간 투여량 a) → 임의 창 (lo, hi]의 적분량. 시각은 시간 단위."""

    def __init__(self, s: np.ndarray, e: np.ndarray, r: np.ndarray, bt: np.ndarray, ba: np.ndarray):
        o = np.argsort(s)
        self.s, self.rs = s[o], np.r_[0.0, np.cumsum(r[o])]
        self.rss = np.r_[0.0, np.cumsum((r * s)[o])]
        o = np.argsort(e)
        self.e, self.re = e[o], np.r_[0.0, np.cumsum(r[o])]
        self.ree = np.r_[0.0, np.cumsum((r * e)[o])]
        o = np.argsort(bt)
        self.bt, self.ba = bt[o], np.r_[0.0, np.cumsum(ba[o])]

    def cum(self, t: np.ndarray) -> np.ndarray:
        """F(t) = Σ r·(min(t, e) − s)⁺ + Σ_{b ≤ t} a."""
        i = np.searchsorted(self.s, t, side="left")
        j = np.searchsorted(self.e, t, side="left")
        k = np.searchsorted(self.bt, t, side="right")
        return (t * self.rs[i] - self.rss[i]) - (t * self.re[j] - self.ree[j]) + self.ba[k]

    def window(self, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        return self.cum(hi) - self.cum(lo)


def integrators(df: pd.DataFrame, rate_col: str | None, amount_col: str | None) -> dict[int, Integrator]:
    """[stay_id, starttime, endtime, (rate_col: 시간당 양) 또는 (amount_col: 총량)] → 입실별 Integrator.
    amount는 구간 길이로 나눠 시간당 속도로 바꾼다. 길이가 1분 미만이면 시작 시각의 순간 투여로 본다."""
    out = {}
    if not len(df):
        return out
    s = hours_of(df.starttime)
    e = hours_of(df.endtime)
    dur = e - s
    if rate_col is not None:
        r = df[rate_col].to_numpy(float)
        a = np.zeros(len(df))
    else:
        amt = df[amount_col].to_numpy(float)
        r = np.where(dur >= 1 / 60, amt / np.maximum(dur, 1e-9), 0.0)
        a = np.where(dur >= 1 / 60, 0.0, amt)
    ok = np.isfinite(s) & np.isfinite(e) & np.isfinite(r) & np.isfinite(a) & (dur >= 0)
    sid = df.stay_id.to_numpy()
    for k, m in pd.Series(np.flatnonzero(ok)).groupby(sid[ok]).indices.items():
        idx = np.flatnonzero(ok)[m]
        cont, bol = idx[a[idx] == 0], idx[a[idx] != 0]
        out[int(k)] = Integrator(s[cont], e[cont], r[cont], s[bol], a[bol])
    return out


# ----------------------------------------------------------------------------- 마지막 기록
def last_sample(series: dict[int, tuple[np.ndarray, np.ndarray]], sid: int, t: np.ndarray) -> np.ndarray:
    """입실 sid의 기록(정렬 시각, 값)에서 각 시각 t 이전(포함) 마지막 값. LOCF_H보다 오래됐으면 NaN."""
    if sid not in series:
        return np.full(t.shape, np.nan)
    ts, vs = series[sid]
    i = np.searchsorted(ts, t, side="right") - 1
    ok = (i >= 0) & (t - ts[np.clip(i, 0, None)] <= LOCF_H)
    return np.where(ok, vs[np.clip(i, 0, None)], np.nan)


def sorted_series(df: pd.DataFrame) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    df = df.sort_values(["stay_id", "charttime"], kind="stable")
    t, v, sid = hours_of(df.charttime), df.value.to_numpy(float), df.stay_id.to_numpy()
    return {int(k): (t[m], v[m]) for k, m in pd.Series(np.arange(len(df))).groupby(sid).indices.items()}


# ----------------------------------------------------------------------------- 사례별 채널
def case_channels(cases: pd.DataFrame, states: np.ndarray, death: np.ndarray, samples: dict, rates: dict) -> np.ndarray:
    """[N, 25, K] int8. states·death [N, 25]는 hourly_states(0…24시)."""
    from tqdm import tqdm

    N = len(cases)
    out = np.full((N, N_H, len(CHANNELS)), -1, dtype=np.int8)
    t0 = hours_of(cases.t0)
    hrs = np.arange(N_H, dtype=float)
    groups = pd.Series(np.arange(N)).groupby(cases.stay_id.to_numpy()).indices
    for sid, m in tqdm(groups.items(), total=len(groups), desc="사례별 처치 채널", unit="입실", leave=False):
        hi = t0[m, None] + hrs[None, :]  # 창 끝 [n, 25]
        lo = hi - 1.0
        st = states[m]
        for k, ch in enumerate(CHANNELS):
            if ch.kind in ("sample", "vent"):
                x = last_sample(samples[ch.name], int(sid), hi)
                if ch.kind == "sample":
                    x = np.where(st == 0, 0.21, x)
                b = binned(ch, x)
                if ch.kind == "vent":
                    if ch.name in MODE_DEPENDENT:
                        b = np.where(b < 0, 0, b)
                    b = np.where(np.isin(st, VENT_STATES), b, 0)
            else:
                it = rates[ch.name].get(int(sid))
                v = np.zeros(hi.shape) if it is None else it.window(lo, hi)
                if ch.kind == "on":
                    v = (v > 1e-9).astype(float)
                b = binned(ch, v)
            out[m, :, k] = b
        gone = (st < 0) | (death[m] == 1)
        out[m] = np.where(gone[..., None], -1, out[m])
    return out


def stay_obs(stays: pd.DataFrame, rates: dict) -> pd.DataFrame:
    """입실마다 입실 시각 + k시간(퇴실까지) 창 (t − 1h, t]의 수액량·승압제 평균 용량·근이완제 on/off(이력 토큰)."""
    rows = []
    for st in stays.itertuples(index=False):
        if pd.isna(st.intime) or pd.isna(st.outtime):
            continue
        n = int((st.outtime - st.intime) / pd.Timedelta(hours=1))
        if n < 1:
            continue
        t = pd.date_range(st.intime + pd.Timedelta(hours=1), periods=n, freq="h").to_numpy(NS)
        hi = hours_of(t)
        for var, ch in (("tx_fluid", "fluid"), ("tx_vaso_dose", "vaso"), ("tx_nmb", "nmb")):
            it = rates[ch].get(int(st.stay_id))
            v = np.zeros(n) if it is None else it.window(hi - 1.0, hi)
            if var == "tx_nmb":
                v = (v > 1e-9).astype(float)
            rows.append(pd.DataFrame({"stay_id": st.stay_id, "var": var, "charttime": t, "available_time": t,
                                      "value": v.astype(np.float32)}))
    cols = ["stay_id", "var", "charttime", "available_time", "value"]
    return pd.concat(rows, ignore_index=True)[cols] if rows else pd.DataFrame(columns=cols)


def load_sources(m1: Path, m2: Path, stay_ids: list) -> tuple[dict, dict]:
    """입실들의 환기 설정·FiO₂ 기록(samples)과 주입 적분기(rates). case_channels·stay_obs의 입력."""
    from .treatments import sedation_intervals

    filt = [("stay_id", "in", list(stay_ids))]
    print("환기 설정·FiO₂ 기록…", flush=True)
    chart = pd.read_parquet(m2 / "obs_chart.parquet", filters=filt + [("var", "in", list(VENT_VARS.values()))],
                            columns=["stay_id", "var", "charttime", "value"])
    chart["charttime"] = chart.charttime.astype(NS)
    samples = {ch: sorted_series(chart[chart["var"] == v]) for ch, v in VENT_VARS.items()}
    fio2 = pd.read_parquet(m2 / "fio2_effective.parquet", filters=filt, columns=["stay_id", "charttime", "value"])
    fio2["charttime"] = fio2.charttime.astype(NS)
    samples["fio2"] = sorted_series(fio2)

    print("주입 기록(수액·승압제·진정제·근이완제)…", flush=True)

    def _read(p: Path) -> pd.DataFrame:
        if not p.exists():
            raise FileNotFoundError(f"{p}가 없습니다. 먼저 python -m ventflow.data.extra_inputs --only fluids nmb sedation")
        df = pd.read_parquet(p)
        for c in ("starttime", "endtime"):
            df[c] = df[c].astype(NS)
        return df

    fl = _read(m2 / "extra" / "fluids.parquet")
    ne = _read(m2 / "ne_equivalent.parquet")
    sed = _read(m2 / "extra" / "sedation.parquet")
    nmb = _read(m2 / "extra" / "nmb.parquet")
    one = lambda d: d.assign(one=1.0)  # noqa: E731
    rates = {"fluid": integrators(fl, None, "amount"),
             "vaso": integrators(ne[(ne.ne_equivalent > 0) & (ne.endtime > ne.starttime)], "ne_equivalent", None),
             "sed": integrators(one(sedation_intervals(sed)), "one", None),
             "nmb": integrators(one(nmb[(nmb.endtime > nmb.starttime) & nmb.rate.notna()]), "one", None)}
    return samples, rates


def main(argv=None) -> int:
    from ventflow.config.settings import PROJECT_ROOT

    ap = argparse.ArgumentParser(description="시간별 처치 채널(FiO₂·환기 설정·수액·약물)")
    ap.add_argument("--m1", default=str(PROJECT_ROOT / "data" / "m1"))
    ap.add_argument("--m2", default=str(PROJECT_ROOT / "data" / "m2"))
    args = ap.parse_args(argv)
    m1, m2 = Path(args.m1), Path(args.m2)
    t = time.time()
    cases = pd.read_parquet(m1 / "cases.parquet", columns=["stay_id", "t0", "action"])
    cases["t0"] = cases.t0.astype(NS)
    hs = pd.read_parquet(m2 / "hourly_states.parquet", columns=["case", "hour", "support_state", "death"])
    if len(hs) != len(cases) * N_H:
        raise RuntimeError("hourly_states가 cases와 맞지 않습니다. ventflow.data.support를 다시 실행하세요.")
    hs = hs.sort_values(["case", "hour"])
    states = hs.support_state.to_numpy().reshape(len(cases), N_H)
    death = hs.death.to_numpy().reshape(len(cases), N_H)
    stay_ids = cases.stay_id.unique().tolist()

    samples, rates = load_sources(m1, m2, stay_ids)
    arr = case_channels(cases, states, death, samples, rates)
    np.save(m2 / "therapy_case_hourly.npy", arr)
    stays = pd.read_parquet(m1 / "raw" / "stays.parquet", columns=["stay_id", "intime", "outtime"])
    stays = stays[stays.stay_id.isin(stay_ids)]
    for c in ("intime", "outtime"):
        stays[c] = stays[c].astype(NS)
    obs = stay_obs(stays, rates)
    obs.to_parquet(m2 / "therapy_obs.parquet", index=False)

    act = cases.action.to_numpy()
    rep = {"cases": len(cases), "channels": {c.name: {"kind": c.kind, "edges": list(c.edges), "size": c.size}
                                             for c in CHANNELS}, "history_rows": int(len(obs)), "share": {}}
    for k, ch in enumerate(CHANNELS):
        d = {}
        for a, name in ((0, "extubation"), (1, "maintain")):
            for h in (0, 1, 6, 24):
                x = arr[act == a, h, k].astype(int)
                d[f"{name}_h{h}"] = {"unknown": round(float((x < 0).mean()), 4),
                                     **{str(c): round(float((x == c).mean()), 4) for c in range(ch.size)}}
        rep["share"][ch.name] = d
    (m2 / "therapy_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    for ch in CHANNELS:
        r = rep["share"][ch.name]
        print(f"{ch.name:7s} 모름(유지 1시) {r['maintain_h1']['unknown']:.3f}  "
              f"범주(유지 1시) {[r['maintain_h1'][str(c)] for c in range(ch.size)]}")
    print(f"저장: {m2 / 'therapy_case_hourly.npy'}, {m2 / 'therapy_obs.parquet'} ({time.time() - t:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
