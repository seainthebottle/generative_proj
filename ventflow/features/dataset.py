"""관측값 → CaseExample 조립(project_plan.md 4.1–4.4, 2.3).

유지 사례가 많아(수십만) 모든 사례의 이력 토큰을 미리 만들지 않는다. 입실별로 정렬한 배열(ObsStore)을
메모리에 두고, epoch마다 표집한 사례만 그때 조립한다.

- 이력 토큰: charttime ∈ [t₀ − 48h, t₀], available_time ≤ t₀. 특성 = [log1p(나이 h), log1p(저장 지연 h)].
- anchor: 출력 변수별 [마지막 정규화 값, log1p(경과 h), 관측 여부] (4.2). support_state는 t₀ 직전 상태
  (모든 사례에서 침습 환기 4), death는 [0, 0, 1](t₀에 생존). 전략이 H에 드러나지 않게 한다.
- 질의: (t₀, t₀ + 24h] 안, ICU 퇴실·사망 전 실제 관측. support_state·death는 1..24시간의 시간별 상태.
- state_path: 1..24시간 상태 경로(0..4 support_state, 5 사망, -1 모름). 이산 상태 사슬 모델의 학습 목표.
  그 모델을 학습할 때는 state_queries = False로 support_state·death 질의를 만들지 않는다(질의 상한 Q를 아낀다).
- 정적: 나이, log1p(환기 경과 h), log1p(ICU 경과 h) / 성별, ICU 종류, 입원 유형(범주).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ventflow.models.batch import CaseExample

from . import transforms as TR

BASE = np.datetime64("2100-01-01T00:00:00", "ns")
HISTORY_H = 48.0
HORIZON_H = 24.0
NS = "datetime64[ns]"


def hours(t) -> np.ndarray:
    return (np.asarray(t, dtype=NS) - BASE) / np.timedelta64(1, "h")


# ----------------------------------------------------------------------------- 입실별 배열
@dataclass
class _Block:
    """입실별로 연속 저장한 긴 형식 표. 같은 입실은 [offset[s], offset[s+1]) 범위."""

    var: np.ndarray
    t: np.ndarray
    avail: np.ndarray
    value: np.ndarray
    offsets: dict[int, tuple[int, int]]

    @classmethod
    def build(cls, df: pd.DataFrame, var_codes: dict[str, int]) -> "_Block":
        df = df[df["var"].isin(var_codes)].sort_values(["stay_id", "charttime"], kind="stable")
        stay = df.stay_id.to_numpy()
        starts = np.flatnonzero(np.r_[True, stay[1:] != stay[:-1]]) if len(stay) else np.array([], int)
        ends = np.r_[starts[1:], len(stay)]
        return cls(
            var=df["var"].map(var_codes).to_numpy(np.int32),
            t=hours(df.charttime),
            avail=hours(df.available_time),
            value=df.value.to_numpy(np.float64),
            offsets={int(stay[s]): (int(s), int(e)) for s, e in zip(starts, ends)},
        )

    def slice(self, stay_id: int):
        a, b = self.offsets.get(int(stay_id), (0, 0))
        return self.var[a:b], self.t[a:b], self.avail[a:b], self.value[a:b]


def build_target_obs(obs: pd.DataFrame, fio2_eff: pd.DataFrame, vent, text) -> pd.DataFrame:
    """출력 변수의 관측(4.4). rr은 침습 환기 중 장비 총 RR(없으면 일반 RR), 그 밖에는 일반 RR."""
    from ventflow.data.support import state_at

    direct = [v for v in TR.OUTPUT_VARS if v not in ("rr", "fio2", "support_state", "death")]
    parts = [obs[obs["var"].isin(direct)]]

    rr = obs[obs["var"] == "rr"]
    tot = obs[obs["var"] == "respiratory_rate_total"]
    st_rr, _ = state_at(rr.rename(columns={"charttime": "time"}), vent, text)
    st_tot, _ = state_at(tot.rename(columns={"charttime": "time"}), vent, text)
    tot_imv = tot[st_tot == 4]
    rr_imv = rr[st_rr == 4]
    # 침습 환기 중 일반 RR은 ±30분 안에 장비 총 RR이 없을 때만 쓴다
    if len(rr_imv) and len(tot_imv):
        l = rr_imv[["stay_id", "charttime"]].reset_index().sort_values("charttime")
        r = tot_imv[["stay_id", "charttime"]].rename(columns={"charttime": "ct"}).sort_values("ct")
        m = pd.merge_asof(l, r, left_on="charttime", right_on="ct", by="stay_id", direction="nearest",
                          tolerance=pd.Timedelta(minutes=30))
        rr_imv = rr_imv.loc[m.loc[m.ct.isna(), "index"]]
    parts += [rr[st_rr != 4], rr_imv, tot_imv.assign(var="rr")]
    parts.append(fio2_eff.assign(var="fio2")[["stay_id", "var", "charttime", "available_time", "value"]])
    cols = ["stay_id", "var", "charttime", "available_time", "value"]
    return pd.concat([p[cols] for p in parts], ignore_index=True)


# ----------------------------------------------------------------------------- 특성 공간
STATIC_NUM_LEGACY = ("age", "vent_elapsed_log1p_h", "icu_elapsed_log1p_h")
# prior_imv_log1p: 이번 입실에서 현재 환기 구간 이전의 침습 환기 구간 수(= 이전 발관 실패·재삽관 횟수), log1p
STATIC_NUM_DEFAULT = STATIC_NUM_LEGACY + ("prior_imv_log1p",)
# SOFA subscore 6종 + 총점·변화·최고점 + 삽관 경과/누적 시간·입실 후 삽관 지연·삽관/판단 시각대(data/sofa.py)
STATIC_NUM_CONTEXT = (
    "sofa_resp",
    "sofa_coag",
    "sofa_liver",
    "sofa_cv",
    "sofa_cns",
    "sofa_renal",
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
STATIC_NUM_EXTENDED = STATIC_NUM_DEFAULT + STATIC_NUM_CONTEXT


@dataclass
class FeatureSpace:
    hist_vars: list[str]
    out_vars: list[str] = field(default_factory=lambda: list(TR.OUTPUT_VARS))
    hist_scalers: dict[str, TR.Scaler] = field(default_factory=dict)
    out_scalers: dict[str, TR.Scaler] = field(default_factory=dict)
    static_scalers: dict[str, TR.Scaler] = field(default_factory=dict)
    cat_vocab: dict[str, list[str]] = field(default_factory=dict)
    # 정적 연속 공변량. 체크포인트마다 저장해, 목록이 늘어도 예전 모델은 학습 때의 목록으로 조립한다.
    static_num: tuple[str, ...] = field(default_factory=lambda: STATIC_NUM_DEFAULT)
    # 급변 점수 기준(features/abrupt.py의 AbruptReference.to_dict). 없으면 사례에 점수를 넣지 않는다.
    abrupt: dict | None = None
    # 급변 점수 예측기에 직접 넣는 t₀ 이전 구간 통계의 정의와 중심/척도(fit_abrupt_pre, strategy_v8). 없으면 넣지 않는다.
    abrupt_pre: dict | None = None
    # 분포형 급변·악화 분류기 직렬화 문자열(base64, guidance/abrupt_classifier.py). 없으면 쓰지 않는다.
    abrupt_clf_b64: str | None = None

    STATIC_CAT = ("gender", "first_careunit", "admission_type")

    @property
    def hist_codes(self):  # 이력 변수 ID는 1부터(0은 padding)
        return {v: i + 1 for i, v in enumerate(self.hist_vars)}

    @property
    def out_codes(self):
        return {v: i for i, v in enumerate(self.out_vars)}

    def cat_cardinalities(self) -> tuple[int, ...]:
        return tuple(len(self.cat_vocab[c]) + 1 for c in self.STATIC_CAT)  # 0 = 학습에 없던 값

    @classmethod
    def from_dict(cls, d: dict) -> "FeatureSpace":
        """체크포인트에 저장한 특성 공간. 평가·생성은 저장된 중심/척도를 그대로 쓴다(4.1)."""
        sc = lambda m: {k: TR.Scaler(**v) for k, v in m.items()}  # noqa: E731
        return cls(
            hist_vars=list(d["hist_vars"]),
            out_vars=list(d["out_vars"]),
            hist_scalers=sc(d["hist_scalers"]),
            out_scalers=sc(d["out_scalers"]),
            static_scalers=sc(d["static_scalers"]),
            cat_vocab={k: list(v) for k, v in d["cat_vocab"].items()},
            static_num=tuple(d.get("static_num", STATIC_NUM_LEGACY)),  # 키가 없으면 도입 전 체크포인트
            abrupt=d.get("abrupt"),
            abrupt_pre=d.get("abrupt_pre"),
            abrupt_clf_b64=d.get("abrupt_clf_b64"),
        )

    def to_raw(self, var: str, y: np.ndarray) -> np.ndarray:
        """정규화 값 → 원래 단위(역변환, ordinal 반올림, 범위 제한)."""
        return TR.OUTPUT_TRANSFORMS[var].inverse(self.out_scalers[var].inverse(y))

    def to_dict(self) -> dict:
        return {
            "hist_vars": self.hist_vars,
            "out_vars": self.out_vars,
            "hist_transforms": {v: TR.hist_transform(v).to_dict() for v in self.hist_vars},
            "out_transforms": {v: TR.OUTPUT_TRANSFORMS[v].to_dict() for v in self.out_vars},
            "hist_scalers": {k: vars(s) for k, s in self.hist_scalers.items()},
            "out_scalers": {k: vars(s) for k, s in self.out_scalers.items()},
            "static_scalers": {k: vars(s) for k, s in self.static_scalers.items()},
            "cat_vocab": self.cat_vocab,
            "static_num": list(self.static_num),
            "abrupt": self.abrupt,
            "abrupt_pre": self.abrupt_pre,
            "abrupt_clf_b64": self.abrupt_clf_b64,
            "logit_eps": TR.LOGIT_EPS,
        }


def fit_feature_space(
    hist_obs: pd.DataFrame, target_obs: pd.DataFrame, hourly: pd.DataFrame, cases: pd.DataFrame,
    stays: pd.DataFrame, train_stays: set[int], use_pre_context: bool = False,
) -> FeatureSpace:
    """중심/척도와 범주 사전을 학습 분할 자료로만 정한다(4.1)."""
    hist_vars = sorted(hist_obs["var"].unique())
    static_num = STATIC_NUM_EXTENDED if use_pre_context else STATIC_NUM_DEFAULT
    fs = FeatureSpace(hist_vars=hist_vars, static_num=static_num)
    h = hist_obs[hist_obs.stay_id.isin(train_stays)]
    for v, g in h.groupby("var"):
        fs.hist_scalers[v] = TR.Scaler.fit(TR.hist_transform(v).forward(g.value.to_numpy()))
    t = target_obs[target_obs.stay_id.isin(train_stays)]
    for v in fs.out_vars:
        tr = TR.OUTPUT_TRANSFORMS[v]
        if v in ("support_state", "death"):
            tc = cases.loc[cases.split == "train"].index
            hv = hourly[hourly.case.isin(tc)][v]
            vals = hv[hv >= 0].to_numpy(dtype=float)
        else:
            vals = t.loc[t["var"] == v, "value"].to_numpy()
        fs.out_scalers[v] = TR.Scaler.fit(tr.forward(vals), apply=tr.kind != "binary")
    tc = cases[cases.split == "train"]
    st = static_frame(tc, stays)
    for c in fs.static_num:
        fs.static_scalers[c] = TR.Scaler.fit(st[c].to_numpy())
    s = stays[stays.stay_id.isin(train_stays)]
    for c in fs.STATIC_CAT:
        fs.cat_vocab[c] = sorted(s[c].dropna().astype(str).unique().tolist())
    return fs


def prior_imv_episodes(cases: pd.DataFrame, vent: pd.DataFrame) -> pd.Series:
    """사례별로, 같은 입실에서 현재 환기 구간 시작 전에 끝난 침습 환기 구간 수(이전 재삽관 횟수).

    vent는 mimiciv_derived.ventilation 구간(발관 시각으로 자르기 전). 끝난 구간만 세므로 t₀ 이후 정보가 없다.
    """
    imv = vent.loc[vent.ventilation_status == "InvasiveVent", ["stay_id", "endtime"]]
    m = cases[["stay_id", "vent_start"]].reset_index().merge(imv, on="stay_id")
    m = m[m.endtime < m.vent_start]
    return m.groupby("index").size().reindex(cases.index, fill_value=0).astype(int)


def static_frame(cases: pd.DataFrame, stays: pd.DataFrame) -> pd.DataFrame:
    s = stays.set_index("stay_id")
    out = pd.DataFrame(index=cases.index)
    out["age"] = cases.stay_id.map(s.age).astype(float).to_numpy()
    out["vent_elapsed_log1p_h"] = np.log1p((cases.t0 - cases.vent_start) / pd.Timedelta(hours=1))
    out["icu_elapsed_log1p_h"] = np.log1p((cases.t0 - cases.intime) / pd.Timedelta(hours=1))
    if "prior_imv_episodes" in cases:
        out["prior_imv_log1p"] = np.log1p(cases.prior_imv_episodes.to_numpy(dtype=float))
    for c in STATIC_NUM_CONTEXT:
        if c in cases.columns:
            out[c] = cases[c].to_numpy(dtype=float)
    for c in FeatureSpace.STATIC_CAT:
        out[c] = cases.stay_id.map(s[c]).astype(str).to_numpy()
    return out


# ----------------------------------------------------------------------------- 조립
class CaseAssembler:
    def __init__(self, fs: FeatureSpace, hist_obs: pd.DataFrame, target_obs: pd.DataFrame,
                 hourly: pd.DataFrame, cases: pd.DataFrame, stays: pd.DataFrame):
        self.fs = fs
        from .derived import DERIVED, derived_obs

        need = [v for v in fs.hist_vars if v in DERIVED]
        if need and not hist_obs["var"].isin(need).any():  # 유도 지표 토큰을 쓰는 모델(train --derived-inputs)
            hist_obs = pd.concat([hist_obs, derived_obs(hist_obs, target_obs, need)], ignore_index=True)
        self.hist = _Block.build(hist_obs, fs.hist_codes)
        self.targ = _Block.build(target_obs, fs.out_codes)
        # 이력 값은 미리 변환·정규화해 둔다(입력에는 잡음이 없다)
        hv = np.empty_like(self.hist.value)
        for v, code in fs.hist_codes.items():
            m = self.hist.var == code
            hv[m] = fs.hist_scalers[v](TR.hist_transform(v).forward(self.hist.value[m]))
        self.hist_norm = hv.astype(np.float32)

        from .abrupt import AbruptReference

        self.abrupt_ref = AbruptReference.from_dict(fs.abrupt)
        self._abrupt_cache: dict[int, float] = {}
        self.abrupt_clf = None  # AbruptClassifierSuite(있으면 example 조립 시 전략별 예측 부착)
        if fs.abrupt_clf_b64:
            import base64
            from ventflow.guidance.abrupt_classifier import AbruptClassifierSuite

            self.abrupt_clf = AbruptClassifierSuite.from_bytes(base64.b64decode(fs.abrupt_clf_b64.encode("ascii")))
        self._clf_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        self.cases = cases
        self.state_queries = True  # False: support_state·death 질의를 만들지 않는다(이산 상태 사슬 학습)
        self.t0h = hours(cases.t0)
        end = cases.outtime.copy()
        died = cases.death_time.notna() & (cases.death_time < end)
        end[died] = cases.death_time[died]
        self.end_h = hours(end)
        hs = hourly.sort_values(["case", "hour"])
        self.hourly_ss = hs.support_state.to_numpy().reshape(len(cases), -1)
        self.hourly_death = hs.death.to_numpy().reshape(len(cases), -1)
        st = static_frame(cases, stays)
        self.static_num = np.stack(
            [fs.static_scalers[c](st[c].to_numpy()) for c in fs.static_num], axis=1
        ).astype(np.float32)
        self.static_cat = np.stack(
            [st[c].map({v: i + 1 for i, v in enumerate(fs.cat_vocab[c])}).fillna(0).to_numpy() for c in fs.STATIC_CAT],
            axis=1,
        ).astype(np.int64)

    def abrupt_parts(self, i: int, hours: int | None = None, variables=None) -> tuple[np.ndarray, np.ndarray]:
        """사례 i의 급변 점수 재료: 이전 구간 통계 [V, 2](t₀ 직전 hours시간 평균·SD, t₀까지 저장된 값)와 실제 특성 [2V]."""
        from . import abrupt as AB

        hours = hours or AB.WINDOW_H
        variables = tuple(variables or AB.VARS)
        c = self.cases.iloc[i]
        t0, end = self.t0h[i], self.end_h[i]
        tv, tt, tav, tval = self.targ.slice(c.stay_id)
        codes = self.fs.out_codes
        hist, fut = {}, {}
        for v in variables:
            m = tv == codes[v]
            h = m & (tt >= t0 - hours) & (tt <= t0) & (tav <= t0)
            f = m & (tt > t0) & (tt <= t0 + hours) & (tt < end)
            if h.any():
                hist[v] = (tt[h] - t0, tval[h])
            if f.any():
                fut[v] = (tt[f] - t0, tval[f])
        return AB.pre_stats(hist, hours, variables), AB.features_real(hist, fut, hours, variables)

    def abrupt_pre_raw(self, i: int, variables, hours: float) -> np.ndarray:
        """사례 i의 t₀ 이전 구간 통계 [V, 3]: 평균, SD(측정 3개 이상), 측정 수. t₀까지 저장된 출력 변수 관측."""
        c = self.cases.iloc[i]
        t0 = self.t0h[i]
        tv, tt, tav, tval = self.targ.slice(c.stay_id)
        out = np.full((len(variables), 3), np.nan)
        for k, v in enumerate(variables):
            m = (tv == self.fs.out_codes[v]) & (tt >= t0 - hours) & (tt <= t0) & (tav <= t0)
            x = tval[m]
            out[k, 2] = len(x)
            if len(x):
                out[k, 0] = x.mean()
            if len(x) >= 3:
                out[k, 1] = x.std(ddof=1)
        return out

    def abrupt_pre(self, i: int) -> np.ndarray | None:
        """급변 점수 예측기 입력 [5V]: 변수마다 (평균 z, SD z, log1p(측정 수), 평균 있음, SD 있음). 결측 z는 0."""
        spec = self.fs.abrupt_pre
        if not spec:
            return None
        raw = self.abrupt_pre_raw(i, spec["vars"], spec["hours"])
        c, sc = np.asarray(spec["center"], float).reshape(-1, 2), np.asarray(spec["scale"], float).reshape(-1, 2)
        z = (raw[:, :2] - c) / sc
        has = np.isfinite(z)
        feat = np.concatenate([np.where(has, z, 0.0), np.log1p(raw[:, 2:3]), has.astype(float)], axis=1)
        return feat.reshape(-1).astype(np.float32)

    def abrupt_score(self, i: int) -> float:
        """사례 i의 실제 급변 점수 s(관찰된 전략의 기준). 기준이 없거나 잴 수 없으면 NaN."""
        if self.abrupt_ref is None:
            return float("nan")
        if i not in self._abrupt_cache:
            _, feat = self.abrupt_parts(i, self.abrupt_ref.hours, self.abrupt_ref.vars)
            self._abrupt_cache[i] = float(self.abrupt_ref.score(feat[None], int(self.cases.action.iat[i]))[0])
        return self._abrupt_cache[i]

    def _out_value(self, var: str, raw: np.ndarray, rng) -> np.ndarray:
        tr = TR.OUTPUT_TRANSFORMS[var]
        x = TR.dequantize(raw, tr, rng) if rng is not None else raw
        return self.fs.out_scalers[var](tr.forward(x))

    def example(self, i: int, rng: np.random.Generator | None) -> CaseExample:
        """사례 i(cases의 위치). rng가 있으면 출력값에 dequantization 잡음을 넣는다(학습)."""
        c = self.cases.iloc[i]
        t0, end = self.t0h[i], self.end_h[i]
        fs = self.fs

        var, t, av, _ = self.hist.slice(c.stay_id)
        a, b = self.hist.offsets.get(int(c.stay_id), (0, 0))
        m = (t >= t0 - HISTORY_H) & (t <= t0) & (av <= t0)
        hist_feat = np.stack([np.log1p(t0 - t[m]), np.log1p(np.clip(av[m] - t[m], 0, None))], axis=1)

        tv, tt, tav, tval = self.targ.slice(c.stay_id)
        anchor = np.zeros((len(fs.out_vars), 3), dtype=np.float32)
        hist_t = (tt >= t0 - HISTORY_H) & (tt <= t0) & (tav <= t0)
        for v, code in fs.out_codes.items():
            if v in ("support_state", "death"):
                continue
            mm = np.flatnonzero(hist_t & (tv == code))
            if len(mm):
                j = mm[np.argmax(tt[mm])]  # 측정 시각이 가장 늦은 값
                anchor[code] = [self._out_value(v, tval[j : j + 1], None)[0], np.log1p(t0 - tt[j]), 1.0]
        # support_state anchor는 t₀ 직전 상태다. 코호트 정의상 모든 사례가 t₀까지 침습 환기(4)이므로 상수다.
        # t₀ 시점 상태를 쓰면 발관 사례는 이미 4가 아니어서 전략이 H에 드러난다(원칙 3·4 위반).
        anchor[fs.out_codes["support_state"]] = [self._out_value("support_state", np.array([4.0]), None)[0], 0.0, 1.0]
        anchor[fs.out_codes["death"]] = [0.0, 0.0, 1.0]

        fut = (tt > t0) & (tt <= t0 + HORIZON_H) & (tt < end)
        q_time, q_var, q_val = [tt[fut] - t0], [tv[fut]], []
        raw = tval[fut]
        vals = np.empty(len(raw))
        for v, code in fs.out_codes.items():
            mm = tv[fut] == code
            if mm.any():
                vals[mm] = self._out_value(v, raw[mm], rng)
        q_val.append(vals)
        for name, arr in (("support_state", self.hourly_ss[i]), ("death", self.hourly_death[i])):
            if not self.state_queries:
                break
            hrs = np.arange(1, len(arr))
            ok = arr[1:] >= 0
            q_time.append(hrs[ok].astype(float))
            q_var.append(np.full(ok.sum(), fs.out_codes[name]))
            q_val.append(self._out_value(name, arr[1:][ok].astype(float), rng))

        act = int(c.action)
        clf_extra = self.clf_inputs(i, act)
        return CaseExample(
            hist_var=var[m].astype(np.int64),
            hist_value=self.hist_norm[a:b][m],
            hist_feat=hist_feat.astype(np.float32),
            static=self.static_num[i],
            static_cat=self.static_cat[i],
            anchor=anchor,
            query_time=np.concatenate(q_time).astype(np.float32),
            query_var=np.concatenate(q_var).astype(np.int64),
            query_value=np.concatenate(q_val).astype(np.float32),
            strategy=act,
            group_id=int(c.subject_id),
            state_path=state_path(self.hourly_ss[i], self.hourly_death[i]),
            abrupt=self.abrupt_score(i),
            abrupt_pre=self.abrupt_pre(i),
            **clf_extra,
            **self.treat_target(i),
        )

    def prewarm_clf(self, positions, strategies=None) -> None:
        """사례 묶음 중 캐시에 없는 항목만 모아 행렬 한 번(predict_from_matrix)으로 일괄 예측한다(단건 호출 대비 ~50배 단축)."""
        if self.abrupt_clf is None or len(positions) == 0:
            return
        acts = self.cases.action.to_numpy()
        miss_pos, miss_act, miss_keys = [], [], []
        for idx, p in enumerate(positions):
            pi = int(p)
            ai = int(acts[pi] if strategies is None else strategies[idx])
            key = (pi, ai)
            if key in self._clf_cache:
                continue
            if key in self.abrupt_clf.oof_store:
                self._clf_cache[key] = self.abrupt_clf.oof_store[key]
                continue
            miss_pos.append(pi)
            miss_act.append(ai)
            miss_keys.append(key)
        if not miss_pos:
            return
        from ventflow.guidance.abrupt_classifier import extract_matrix

        X = extract_matrix(
            self.abrupt_clf_asm_ref(),
            np.asarray(miss_pos, dtype=np.int64),
            strategies=np.asarray(miss_act, dtype=np.int64),
            include_context=self.abrupt_clf.include_context,
            desc=None,
        )
        pred = self.abrupt_clf.predict_from_matrix(X)
        cf_all, bp_all = pred["clf_feat"], pred["bin_probs"]
        for k_idx, key in enumerate(miss_keys):
            self._clf_cache[key] = (cf_all[k_idx], bp_all[k_idx])

    def abrupt_clf_asm_ref(self):
        return self

    def clf_inputs(self, i: int, strategy: int) -> dict:
        """분포형 급변·악화 분류기가 연결되어 있으면 (clf_feat, abrupt_cdf)를 돌려준다."""
        if self.abrupt_clf is None:
            return {}
        key = (int(i), int(strategy))
        if key not in self._clf_cache:
            self._clf_cache[key] = self.abrupt_clf.case_arrays(self, int(i), int(strategy))
        cf, cdf = self._clf_cache[key]
        return {"clf_feat": cf, "abrupt_cdf": cdf}

    def treat_target(self, i: int) -> dict:
        """사례 i의 처치 경로 [24](진정제 + 2·승압제, 사망·관측 끝 뒤 −1)와 t₀ 직전 창의 처치. 자료가 없으면 빈 dict."""
        c = self.cases
        if "tx_sedation_bits" not in c:
            return {}
        from ventflow.data.treatments import unpack_bits

        sed = unpack_bits(int(c["tx_sedation_bits"].iat[i]))
        vas = unpack_bits(int(c["tx_vasopressor_bits"].iat[i]))
        cls = (sed + 2 * vas).astype(np.int64)  # [25] 0…24시
        sp = state_path(self.hourly_ss[i], self.hourly_death[i])
        tp = np.where((sp >= 0) & (sp != 5), cls[1:25], -1)
        return {"treat_path": tp, "treat0": int(cls[0])}


def state_path(ss: np.ndarray, death: np.ndarray) -> np.ndarray:
    """시간별 배열(0..24시) → 1..24시 경로. 사망 5, support_state 0..4, 그 밖(퇴실 뒤 등) -1."""
    ss, death = np.asarray(ss)[1:25], np.asarray(death)[1:25]
    return np.where(death == 1, 5, np.where(ss >= 0, ss, -1)).astype(np.int64)


def fit_abrupt_reference(asm: "CaseAssembler", positions: np.ndarray, hours: int | None = None,
                         progress: bool = True, variables=None):
    """학습 분할 사례들(positions)의 실제 특성으로 급변 점수 기준을 맞춘다(표준화는 유지 사례, 점수 분위수는 전략별).
    진행도는 tqdm 막대로 보인다."""
    from tqdm import tqdm

    from .abrupt import VARS, WINDOW_H, AbruptReference

    hours = hours or WINDOW_H
    VARS = tuple(variables or VARS)  # noqa: N806 (v6 정의를 다시 쓰려면 ("hr", "map", "spo2"))
    act = asm.cases.action.to_numpy()
    by = {}
    with tqdm(total=len(positions), desc="급변 점수 기준", unit="사례", disable=not progress) as bar:
        for a, name in ((0, "발관"), (1, "유지")):
            pos = positions[act[positions] == a]
            if not len(pos):
                continue
            bar.set_postfix_str(f"{name} 사례")
            rows = []
            for p in pos:
                rows.append(asm.abrupt_parts(int(p), hours, VARS)[1])
                bar.update(1)
            by[a] = np.stack(rows)
    return AbruptReference.fit(by, hours=hours, variables=VARS)


def fit_abrupt_pre(asm: "CaseAssembler", positions: np.ndarray, variables, hours: float) -> dict:
    """급변 점수 예측기 입력(t₀ 이전 구간 평균·SD)의 중심/척도를 학습 분할 사례로 정한다(중앙값, IQR/1.349)."""
    raw = np.stack([asm.abrupt_pre_raw(int(p), variables, hours)[:, :2] for p in positions])  # [N, V, 2]
    center, scale = np.zeros(raw.shape[1:]), np.ones(raw.shape[1:])
    for k in range(raw.shape[1]):
        for j in range(2):
            x = raw[:, k, j][np.isfinite(raw[:, k, j])]
            if len(x) >= 10:
                q1, q2, q3 = np.percentile(x, [25, 50, 75])
                center[k, j], scale[k, j] = q2, ((q3 - q1) / 1.349) or 1.0
    return {"vars": list(variables), "hours": float(hours), "center": center.reshape(-1).tolist(),
            "scale": scale.reshape(-1).tolist()}


def sample_cases(cases: pd.DataFrame, split: str, k: int, rng: np.random.Generator) -> np.ndarray:
    """학습 표집 규칙(2.3): 발관 사례 전부 + 환자별 유지 사례 최대 K개. cases의 위치 배열."""
    pos = np.flatnonzero((cases.split == split).to_numpy())
    sub = cases.iloc[pos]
    ext = pos[(sub.action == 0).to_numpy()]
    mnt_pos = pos[(sub.action == 1).to_numpy()]
    subj = cases.subject_id.to_numpy()[mnt_pos]
    order = rng.permutation(len(mnt_pos))
    s_sorted = subj[order]
    keep = pd.Series(s_sorted).groupby(s_sorted).cumcount().to_numpy() < k
    return np.sort(np.r_[ext, mnt_pos[order][keep]])
