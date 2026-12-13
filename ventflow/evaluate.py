"""학습한 모델을 검증(또는 테스트) 분할에서 채점하고 마지막 값 유지 기준선과 비교한다(7장, 11.1 M3).

    python -m ventflow.evaluate --run profiti_base             # 검증 분할
    python -m ventflow.evaluate --run profiti_base --split test   # 모든 선택이 끝난 뒤 한 번만(5.3)
    python -m ventflow.evaluate --run profiti_strategy --propensity propensity   # 사례별 p(발관|H) 기록
    python -m ventflow.evaluate --run profiti_strategy --propensity propensity --positivity-min 0.05  # 대상 범위만 채점
    python -m ventflow.evaluate --classifier guided_row            # 비교 분석: p(Y|H) + guidance(관찰된 전략으로 생성)

전략 조건 모델은 관찰된 전략을 조건으로 생성하고, 첫 1시간 support_state가 전략과 모순되는 표본을 버린다
(정합성 필터, --no-filter로 끔). 사례별 버린 비율은 generation_diagnostics_<split>.csv에 쓴다.

산출: outputs/<run>/heldout_forecast_<split>.csv (변수 × 시간대 환자 평균 지표),
heldout_events_<split>.csv·heldout_events_calibration_<split>.csv (24시간 event 확률, 관측 발생률, Brier, 보정 구간),
heldout_hourly_states_<split>.csv (시간별 support_state 상태 비율과 death 비율: 예측 대 관측, 7장 상태 지표),
heldout_state_brier_<split>.csv (시간별 6상태 범주 Brier와 관측 비율 기준선, 시간대별 환자 평균),
heldout_pairs_<split>.csv (시간·변수 간 결합 구조: 같은 변수 1시간 lag와 같은 시각 변수 쌍의 상관, 변화량 SD,
꼬리 지속 비율, 관측 대 생성. evaluation/pairs.py).

--grid는 급변 점수 비례도 본다(heldout_abrupt_<split>_grid.csv): 사례마다 실제 급변 점수 s와, 생성 경과에서
같은 함수(features/abrupt.py)로 잰 s의 평균을 비교한다. 실제로 급변한 환자일수록 생성도 급격해야 한다.
slope(생성 평균을 실제에 회귀)는 이상적인 예측기라도 이력으로 설명되는 분산 비율만큼만 나온다. 보정은
calib_slope(실제를 생성 평균에 회귀, 1이면 보정, 1보다 크면 생성 쪽 차이가 눌림, 작으면 과장)로 본다.
급변 조건 모델에 --abrupt-actual을 주면 예측 대신 실제 s를 조건으로 생성한다(구조 점검용, 예측 성능 아님).

--grid: 격자 전용 채점. 실제 관측 질의 없이 1시간 격자(+1…+24h) × 모든 출력 변수로 생성해 event와 상태만 채점한다
(실제 사용과 같은 조건). 사례의 실제 질의로 생성하면 질의 패턴이 미래를 흘리므로(FiO₂ 기록 = 산소 사용, 퇴실·사망 뒤
질의 없음, 잦은 ABG = 악화) event·상태 지표는 이것을 주 지표로 본다. 산출 파일 이름에 _grid가 붙고 연속 지표는 없다.
주의: 격자에서는 PaO₂·pH·PaCO₂도 매시간 생성되므로 ABG 기준 respiratory_failure는 실제(드문 측정)보다 판정 기회가 많다.
그래서 ABG 기준은 --abg-every 간격(기본 6h)에서 판정하고, 함께 사례마다 실제 ABG를 잰 시각에서만 판정한 행(event 이름
끝 _abgobs)을 낸다. 관측은 ABG를 잰 환자만 고탄산성 등이 잡히므로, 관측과 비교할 때는 _abgobs가 공정한 쪽이다.
생성 질의에는 support_state·death의 1시간 격자(+1…+24h)를 더해 4.4의 사후 제약(사망 단조, 실내 공기 FiO₂ 0.21)과
event 판정에 쓴다. 1차 지표는 원래 질의에서만 채점하며, 사망 뒤 값 지우기는 event 판정에만 적용한다.
guidance면 outputs/<classifier>/에 같은 표와 guidance_diagnostics_<split>.csv(사례별 p(발관|H), 버린 비율, ESS,
신뢰 낮음·positivity 표시)를 쓴다. 화면에는 집계만 출력한다.
"""

from __future__ import annotations

import argparse
import json
import warnings
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from ventflow.config import seed_everything, select_device
from ventflow.config.settings import PROJECT_ROOT
from ventflow.evaluation.events import (
    EVENTS, HOURS, RF_CRITERIA, abg_schedule, detect_events, follow_up_hours, hourly, observed_outcome, postprocess, summarize_events,
)

N_STATES = 5
N_STATES6 = 6  # 0..4 support_state, 5 사망
STATE_BANDS = [("0-1h", 0, 1), ("0-6h", 0, 6), ("6-12h", 6, 12), ("12-24h", 12, 24)]  # 시각 h ∈ (lo, hi]
from ventflow.evaluation.forecast import GAP_EDGES, ResidualLOCF, query_metrics, summarize
from ventflow.evaluation.pairs import PairAccumulator, case_pairs
from ventflow.guidance.grid import ensure_queries
from ventflow.features.dataset import CaseAssembler, FeatureSpace, build_target_obs, sample_cases
from ventflow.models.training import load_checkpoint
from ventflow.train import load_inputs


def grid_example(ex, n_out_vars: int):
    """실제 관측 질의를 버리고 1시간 격자(+1…+24h) × 모든 출력 변수 질의만 둔 사례(격자 전용 채점).

    실제로 쓸 때는 미래 측정 시각을 모르므로 격자에서 생성한다. 사례의 실제 질의로 생성하면 질의 패턴
    (FiO₂ 기록 여부 = 산소 사용, 퇴실·사망 뒤 질의 없음, 상태가 나쁠 때 잦은 ABG)이 미래 정보를 흘린다.
    """
    t = np.repeat(np.arange(1, HOURS + 1, dtype=np.float32), n_out_vars)
    v = np.tile(np.arange(n_out_vars, dtype=np.int64), HOURS)
    return replace(ex, query_time=t, query_var=v, query_value=np.zeros(len(t), dtype=np.float32))


def _generated(gen, samples: np.ndarray, fs):
    """생성 표본(정규화) → 원래 단위와 4.4 사후 제약. 유효 표본이 없으면 None."""
    names = np.array(fs.out_vars)
    sm = samples[np.isfinite(samples).all(axis=1)]
    if not len(sm):
        return None
    g_names, g_t = names[gen.query_var], gen.query_time.astype(float)
    raw = np.empty_like(sm, dtype=float)
    for code in np.unique(gen.query_var):
        m = gen.query_var == code
        raw[:, m] = fs.to_raw(names[code], sm[:, m])
    keep, _ = postprocess(g_t, g_names, raw, clear_after_death=False)  # 1차 지표·상태용
    ev, _ = postprocess(g_t, g_names, raw, clear_after_death=True)  # event용
    return {"t": g_t, "names": g_names, "raw": raw, "keep": keep, "ev": ev}


def _observed(ex, fs):
    """실제 관측(원래 단위)과 anchor(마지막 값)."""
    names = np.array(fs.out_vars)
    q = len(ex.query_time)
    raw_y, last, gap = np.empty(q), np.full(q, np.nan), np.full(q, np.nan)
    t = ex.query_time.astype(float)
    for code in np.unique(ex.query_var):
        m = ex.query_var == code
        raw_y[m] = fs.to_raw(names[code], ex.query_value[m])
        if ex.anchor[code, 2] > 0:
            last[m] = fs.to_raw(names[code], np.array([ex.anchor[code, 0]]))[0]
            gap[m] = t[m] + np.expm1(float(ex.anchor[code, 1]))  # 마지막 관측 → 질의 시각(h)
    return {"t": t, "names": names[ex.query_var], "raw": raw_y, "last": last, "gap": gap}


def _lvr(o: dict, lvr) -> np.ndarray | None:
    """확률적 LOCF 기준선의 질의별 CRPS(기준선이 없으면 None)."""
    return None if lvr is None else lvr.crps(o["names"], o["raw"], o["last"], o["gap"])


def _events_states(ex, g: dict, o: dict, abg_times=None) -> tuple[list[dict], dict]:
    """event 행(생성 대 관측, 같은 판정 함수)과 시간별 상태(예측 대 관측)."""
    ev_gen = detect_events(g["t"], g["names"], g["ev"], ex.strategy, abg_times)  # 관찰된 전략으로 생성했으므로 그 전략의 정의
    obs_pp, _ = postprocess(o["t"], o["names"], o["raw"][None, :], clear_after_death=True)
    ev_obs = detect_events(o["t"], o["names"], obs_pp, ex.strategy)
    follow = follow_up_hours(o["t"], o["names"])
    ev_rows = []
    for e in EVENTS + RF_CRITERIA:
        gt = ev_gen[e]
        p_e = float(np.mean(gt <= HOURS)) if not np.isnan(gt).all() else np.nan
        ev_rows.append({"subject_id": ex.group_id, "action": ex.strategy, "event": e, "p": p_e,
                        "observed": observed_outcome(float(ev_obs[e][0]), follow[e])})
    # 시간별 상태: 예측(표본 비율) 대 관측. death는 단조 적용 전(모델이 낸 그대로)·후를 함께 본다
    ss = np.rint(hourly(g["t"], g["names"], g["keep"], "support_state")[:, 1:])  # [n, 24]
    d_mono = hourly(g["t"], g["names"], g["keep"], "death")[:, 1:]
    st = np.where(d_mono == 1, 5, ss)  # 6상태: 사망이면 5
    ss_obs = hourly(o["t"], o["names"], o["raw"][None, :], "support_state")[0, 1:]  # 모르면 NaN
    d_obs = hourly(o["t"], o["names"], o["raw"][None, :], "death")[0, 1:]
    hs = {
        "subject_id": int(ex.group_id),
        "action": int(ex.strategy),
        "st_pred": np.stack([(st == k).mean(0) for k in range(N_STATES6)], axis=1),  # [24, 6]
        "st_obs": np.where(d_obs == 1, 5.0, ss_obs),  # 사망이면 5, 아니면 support_state, 둘 다 모르면 NaN
        "ss_pred": np.stack([(ss == k).mean(0) for k in range(N_STATES)], axis=1),  # [24, K]
        "ss_obs": ss_obs,
        "death_raw": np.clip(np.rint(hourly(g["t"], g["names"], g["raw"], "death")[:, 1:]), 0, 1).mean(0),
        "death_mono": d_mono.mean(0),
        "death_obs": d_obs,
    }
    return ev_rows, hs


def score_case(ex, ext, samples: np.ndarray, fs, lvr=None) -> tuple[pd.DataFrame | None, list[dict], dict | None]:
    """사례 하나의 1차 지표(원래 질의), event 행, 시간별 상태(예측 대 관측).

    ex: 원래 사례(실제 관측), ext: 생성에 쓴 사례(ex의 질의 뒤에 support_state·death 격자를 더한 것),
    samples: ext 질의의 정규화 표본 [n, Q_ext](정합성 필터로 모자란 행은 NaN).
    """
    g = _generated(ext, samples, fs)
    if g is None:
        return None, [], None
    o = _observed(ex, fs)
    q = len(ex.query_time)
    ev_rows, hs = _events_states(ex, g, o)
    hs["pairs"] = case_pairs(g, o)
    met = query_metrics(g["keep"][:, :q], o["raw"], o["last"], _lvr(o, lvr))
    met_df = pd.DataFrame({"subject_id": ex.group_id, "action": ex.strategy, "var": o["names"],
                           "time": ex.query_time, "gap": o["gap"], **met})
    return met_df, ev_rows, hs


def grid_index(ex, n_out_vars: int) -> np.ndarray:
    """실제 질의 (t, 변수) → grid_example 안의 위치. (h−1, h]의 측정은 h시 격자 값과 비교한다(⌈t⌉)."""
    h = np.clip(np.ceil(ex.query_time.astype(float) - 1e-6), 1, HOURS).astype(int)
    return (h - 1) * n_out_vars + ex.query_var


def _mnt_p95(ref) -> float:
    """유지 사례 A의 95백분위(급변 경로의 문턱)."""
    from ventflow.features import abrupt as AB

    q = ref.score_q.get(1)
    return float(np.interp(95.0, AB._P, q)) if q is not None else np.nan


def abrupt_compare(g: dict, strategy: int, pre: np.ndarray, s_actual: float, ref,
                   feat_actual: np.ndarray | None = None, obs: dict | None = None) -> dict:
    """생성 표본의 급변 점수(실제와 같은 함수, 이전 구간 통계는 실제 이력)와 실제 점수.

    진단(feat_actual·obs를 주면):
    - 특성별 실제 값(a_<특성>)과 생성 표본 평균(g_<특성>): 평균 변화와 변동 변화 중 무엇을 덜 따라가는지.
    - 급변 경로 비율 frac_gen_over: 생성 표본 중 A가 유지 95백분위를 넘는 비율. 실제는 over_actual(0/1).
    - 상한 s_obsgrid: 실제 측정을 생성과 같은 1시간 격자((h−1, h] 중앙값)로 옮겨 잰 s. 격자로 재는 차이 때문에
      완벽한 모델도 실제 s를 이만큼만 재현한다.
    """
    from ventflow.features import abrupt as AB

    grid = {v: hourly(g["t"], g["names"], g["keep"], v)[:, 1: ref.hours + 1] for v in AB.base_vars(ref.vars)}
    F = AB.features_grid(pre, grid, ref.hours, ref.vars)
    s_gen, A_gen = ref.score(F, strategy), ref.magnitude(F)
    fin = s_gen[np.isfinite(s_gen)]
    out = {"s_actual": s_actual, "s_gen_mean": float(fin.mean()) if len(fin) else np.nan,
           "s_gen_sd": float(fin.std()) if len(fin) else np.nan}
    thr = _mnt_p95(ref)
    okA = np.isfinite(A_gen)
    out["frac_gen_over"] = float(np.mean(A_gen[okA] > thr)) if okA.any() and np.isfinite(thr) else np.nan
    names = [f"{v}_dmu" for v in ref.vars] + [f"{v}_lsr" for v in ref.vars]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # 생성 표본에 값이 없는 특성
        gm = np.nanmean(F, axis=0)
    for k, nm in enumerate(names):
        out[f"g_{nm}"] = float(gm[k])
    if feat_actual is not None:
        A = float(ref.magnitude(np.asarray(feat_actual)[None])[0])
        out["A_actual"] = A
        out["over_actual"] = float(A > thr) if np.isfinite(A) and np.isfinite(thr) else np.nan
        for k, nm in enumerate(names):
            out[f"a_{nm}"] = float(feat_actual[k])
    if obs is not None:
        og = {v: hourly(obs["t"], obs["names"], obs["raw"][None, :], v, "median")[:, 1: ref.hours + 1]
              for v in AB.base_vars(ref.vars)}
        out["s_obsgrid"] = float(ref.score(AB.features_grid(pre, og, ref.hours, ref.vars), strategy)[0])
    return out


def _slope(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    return float(np.polyfit(x[m], y[m], 1)[0]) if m.sum() >= 10 and np.ptp(x[m]) > 0 else np.nan


def _auroc(score: np.ndarray, label: np.ndarray) -> float:
    m = np.isfinite(score) & np.isfinite(label)
    s, y = score[m], label[m].astype(bool)
    if y.sum() < 10 or (~y).sum() < 10:
        return np.nan
    r = pd.Series(s).rank().to_numpy()
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def summarize_abrupt_features(rows: list[dict], min_cell: int = 10) -> pd.DataFrame:
    """전략 × 특성별: 실제 값에 대한 생성 평균의 기울기(slope), 반대 방향 보정 기울기(calib_slope: 실제를 생성
    평균에 회귀, 1이면 보정), 순위 상관, 실제·생성 퍼짐(사례 사이 SD)."""
    df = pd.DataFrame(rows)
    feats = sorted({c[2:] for c in df.columns if c.startswith("a_")}) if len(df) else []
    out = []
    for a, name in ((0, "extubation"), (1, "maintain")):
        d = df[df.action == a]
        for f in feats:
            x, y = d[f"a_{f}"].to_numpy(float), d[f"g_{f}"].to_numpy(float)
            m = np.isfinite(x) & np.isfinite(y)
            if m.sum() < min_cell:
                out.append({"action": name, "feature": f, "cases": f"<{min_cell}"})
                continue
            out.append({"action": name, "feature": f, "cases": int(m.sum()), "slope": round(_slope(x, y), 3),
                        "calib_slope": round(_slope(y, x), 3),
                        "spearman": round(float(pd.Series(x[m]).rank().corr(pd.Series(y[m]).rank())), 3),
                        "sd_actual": round(float(x[m].std()), 3), "sd_gen_mean": round(float(y[m].std()), 3)})
    return pd.DataFrame(out)


def summarize_abrupt_tail(rows: list[dict], min_cell: int = 10) -> pd.DataFrame:
    """전략별 급변 경로 비율: 실제 급변(유지 95백분위 초과) 비율 대 생성 표본의 급변 비율 평균(보정),
    실제 급변 사례와 아닌 사례의 생성 급변 비율(구분), 생성 급변 비율로 실제 급변을 가르는 AUROC,
    보정 기울기(실제 급변 0/1을 생성 급변 비율에 회귀, 1이면 보정),
    격자 상한(실제 측정을 격자로 옮겨 잰 s와 실제 s의 순위 상관·기울기)."""
    df = pd.DataFrame(rows)
    out = []
    for a, name in ((0, "extubation"), (1, "maintain")):
        if not len(df) or "over_actual" not in df:
            out.append({"action": name, "cases": f"<{min_cell}"})
            continue
        d = df[df.action == a]
        d = d[np.isfinite(d.over_actual.astype(float)) & np.isfinite(d.frac_gen_over.astype(float))]
        n = len(d)
        if n < min_cell:
            out.append({"action": name, "cases": f"<{min_cell}"})
            continue
        r = {"action": name, "cases": n, "actual_over_rate": round(float(d.over_actual.mean()), 3),
             "gen_over_rate": round(float(d.frac_gen_over.mean()), 3)}
        for lab, sub in (("over", d[d.over_actual == 1]), ("not_over", d[d.over_actual == 0])):
            r[f"gen_over_rate_if_{lab}"] = round(float(sub.frac_gen_over.mean()), 3) if len(sub) >= min_cell else f"<{min_cell}"
        r["auroc_gen_over"] = round(_auroc(d.frac_gen_over.to_numpy(float), d.over_actual.to_numpy(float)), 3)
        # 보정 기울기: 실제 급변(0/1)을 생성 급변 비율(예측 확률)에 선형 회귀. 1이면 보정, 1보다 크면 생성 비율의
        # 사례 간 차이가 눌림(위험한 환자도 덜 위험하게 냄), 작으면 과장
        r["calib_slope_gen_over"] = round(_slope(d.frac_gen_over.to_numpy(float), d.over_actual.to_numpy(float)), 3)
        if "s_obsgrid" in d:
            x, y = d.s_actual.to_numpy(float), d.s_obsgrid.to_numpy(float)
            m = np.isfinite(x) & np.isfinite(y)
            r["ceiling_spearman"] = round(float(pd.Series(x[m]).rank().corr(pd.Series(y[m]).rank())), 3) if m.sum() >= min_cell else np.nan
            r["ceiling_slope"] = round(_slope(x, y), 3)
        out.append(r)
    return pd.DataFrame(out)


def summarize_abrupt(rows: list[dict], min_cell: int = 10) -> pd.DataFrame:
    """전략별: 실제 s와 생성 s 평균의 순위 상관(Spearman), 기울기(slope: 생성 평균을 실제에 회귀),
    보정 기울기·절편(calib_slope·calib_intercept: 실제를 생성 평균에 회귀, 보정되면 1·0), 평균, 생성 내 퍼짐."""
    df = pd.DataFrame(rows)
    out = []
    for a, name in ((0, "extubation"), (1, "maintain")):
        d = df[(df.action == a) & np.isfinite(df.s_actual) & np.isfinite(df.s_gen_mean)] if len(df) else df
        n = len(d)
        if n < min_cell:
            out.append({"action": name, "cases": f"<{min_cell}"})
            continue
        slope = float(np.polyfit(d.s_actual, d.s_gen_mean, 1)[0])
        c_slope, c_icpt = np.polyfit(d.s_gen_mean, d.s_actual, 1)
        out.append({"action": name, "cases": n,
                    "spearman": round(float(d.s_actual.rank().corr(d.s_gen_mean.rank())), 3),
                    "slope": round(slope, 3),
                    "calib_slope": round(float(c_slope), 3), "calib_intercept": round(float(c_icpt), 3),
                    "mean_actual": round(float(d.s_actual.mean()), 3), "sd_actual": round(float(d.s_actual.std()), 3),
                    "mean_gen": round(float(d.s_gen_mean.mean()), 3), "sd_gen_mean": round(float(d.s_gen_mean.std()), 3),
                    "within_sd_gen": round(float(d.s_gen_sd.mean()), 3)})
    return pd.DataFrame(out)


ABG_VARS = ("ph", "paco2", "pao2")
# 실제 ABG 시각에서만 ABG 기준을 판정한 행(이름 뒤에 붙임). ABG를 쓰지 않는 event는 같으므로 만들지 않는다
ABG_EVENTS = ("respiratory_failure", "respiratory_failure_2plus", "rf_hypercapnic", "rf_hypoxemic_pao2")
ABGOBS = "_abgobs"


def actual_abg_hours(ex, fs) -> np.ndarray:
    """사례에서 실제로 ABG(pH·PaCO₂·PaO₂)를 잰 시각이 속한 격자 시각 ⌈t⌉(1…24h). 없으면 빈 배열."""
    codes = [fs.out_codes[v] for v in ABG_VARS if v in fs.out_codes]
    t = ex.query_time[np.isin(ex.query_var, codes)].astype(float)
    return np.unique(np.clip(np.ceil(t - 1e-6), 1, HOURS))


def score_grid_case(ex, grid, samples: np.ndarray, fs, abg_every: float | None = 6.0, abrupt_info=None, lvr=None
                    ) -> tuple[pd.DataFrame | None, list[dict], dict | None]:
    """격자 전용 채점: grid_example(ex)로 생성한 표본으로 채점한다.

    event·상태는 score_case와 같다. 1차 지표는 실제 측정값을 그 시각이 속한 시간(⌈t⌉시)의 격자 생성값과
    비교한다. 실제 질의로 생성한 점수와 차이가 크면, 흐름이 질의 패턴에 기대고 있다는 뜻이다(격자로 생성하는
    검토 화면의 연속 경로도 같은 영향을 받는다). 측정 시각과 격자 시각이 최대 1시간 다르다.
    """
    g = _generated(grid, samples, fs)
    if g is None:
        return None, [], None
    o = _observed(ex, fs)
    # ABG 기준은 실제 측정 빈도에 맞춘 시각에서만 판정한다(abg_every; None이면 매시간 전부)
    ev_rows, hs = _events_states(ex, g, o, abg_schedule(abg_every) if abg_every else None)
    hs["pairs"] = case_pairs(g, o)  # 관측 짝의 사례·시간에서 생성(⌈t⌉시 격자 값)과 비교
    # 같은 생성 표본을, 그 사례에서 실제로 ABG를 잰 시각에서만 ABG 기준으로 판정한다(event 이름 + _abgobs).
    # 생성은 실제 측정 시각을 보지 않으므로 질의 패턴이 새지 않고, 관측과 판정 기회(측정 여부·횟수)가 같아진다.
    ev_alt = detect_events(g["t"], g["names"], g["ev"], ex.strategy, actual_abg_hours(ex, fs))
    obs_of = {r["event"]: r["observed"] for r in ev_rows}
    for e in ABG_EVENTS:
        gt = ev_alt[e]
        ev_rows.append({"subject_id": ex.group_id, "action": ex.strategy, "event": e + ABGOBS,
                        "p": float(np.mean(gt <= HOURS)) if not np.isnan(gt).all() else np.nan, "observed": obs_of[e]})
    met = query_metrics(g["keep"][:, grid_index(ex, len(fs.out_vars))], o["raw"], o["last"], _lvr(o, lvr))
    met_df = pd.DataFrame({"subject_id": ex.group_id, "action": ex.strategy, "var": o["names"],
                           "time": ex.query_time, "gap": o["gap"], **met})
    if abrupt_info is not None:  # (기준, 이전 값 [V, 2], 실제 s[, 실제 특성 [2V]])
        feat = abrupt_info[3] if len(abrupt_info) > 3 else None
        hs["abrupt"] = abrupt_compare(g, ex.strategy, abrupt_info[1], abrupt_info[2], abrupt_info[0], feat, o)
    return met_df, ev_rows, hs


def state_brier(pred: np.ndarray, obs: np.ndarray) -> np.ndarray:
    """범주 Brier Σ_k (p_k − 1{obs = k})². pred [..., K], obs [...](NaN이면 NaN). 0(완벽) ~ 2."""
    k = np.arange(pred.shape[-1])
    onehot = (obs[..., None] == k).astype(float)
    b = np.square(pred - onehot).sum(-1)
    return np.where(np.isfinite(obs), b, np.nan)


def state_brier_cases(items: list[dict]) -> pd.DataFrame:
    """사례 × 시간대별 6상태 범주 Brier와 기준선(관측을 아는 시간대가 없는 사례는 뺀다).

    기준선은 같은 분할·전략·시각의 관측 상태 비율을 모든 사례에 똑같이 내는 예측이다(그 분할 자체에서
    구하므로 기준선에 약간 유리하다). 결정을 이미 아는 기준이라 skill은 결정 이상의 환자별 구분을 잰다.
    """
    rows = []
    for a, name in ((0, "extubation"), (1, "maintain")):
        it = [x for x in items if x["action"] == a]
        if not it:
            continue
        pred = np.stack([x["st_pred"] for x in it])  # [N, 24, 6]
        obs = np.stack([x["st_obs"] for x in it])  # [N, 24]
        subj = np.array([x["subject_id"] for x in it])
        case = np.array([x.get("case", -1) for x in it])
        known = np.isfinite(obs)
        clim = np.stack([[(obs[known[:, h], h] == k).mean() if known[:, h].any() else np.nan
                          for k in range(N_STATES6)] for h in range(HOURS)])  # [24, 6]
        b_model = state_brier(pred, obs)
        b_base = state_brier(np.broadcast_to(clim, pred.shape), obs)
        hours = np.arange(1, HOURS + 1)
        for band, lo, hi in STATE_BANDS:
            hm = (hours > lo) & (hours <= hi)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # 관측을 모르는 시간대만 있는 사례(아래에서 뺀다)
                per_case = pd.DataFrame({"action": name, "band": band, "case": case, "subject_id": subj,
                                         "brier": np.nanmean(b_model[:, hm], axis=1),
                                         "brier_base": np.nanmean(b_base[:, hm], axis=1),
                                         "n": known[:, hm].sum(1)})
            rows.append(per_case[per_case.n > 0])
    cols = ["action", "band", "case", "subject_id", "brier", "brier_base", "n"]
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=cols)


def skill_with_ci(per_case: pd.DataFrame, n_boot: int = 0, seed: int = 7) -> tuple[float, float, float]:
    """환자 평균 Brier로 낸 skill = 1 − brier / brier_base와 환자 단위 bootstrap 95% 구간(n_boot = 0이면 NaN)."""
    pm = per_case.groupby("subject_id")[["brier", "brier_base"]].mean()
    skill = float(1 - pm.brier.mean() / pm.brier_base.mean()) if pm.brier_base.mean() > 0 else float("nan")
    if n_boot <= 0 or len(pm) < 2:
        return skill, float("nan"), float("nan")
    b, base = pm.brier.to_numpy(), pm.brier_base.to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(pm), size=(n_boot, len(pm)))
    boot = 1 - b[idx].mean(1) / base[idx].mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return skill, float(lo), float(hi)


def summarize_state_brier(items: list[dict], min_cell: int = 10, n_boot: int = 0, seed: int = 7) -> pd.DataFrame:
    """관찰된 전략 × 시간대별 6상태 범주 Brier(환자 평균)와 기준선, skill과 환자 단위 bootstrap 구간.

    상태 번호 사이 거리를 쓰지 않는다(CRPS는 0과 4 사이 중간값(2·3)을 내면 손해가 작아, 실제로 드문 NIV를
    섞어 낸 예측이 점수에서 유리하다). 기준선은 state_brier_cases를 본다.
    """
    cases = state_brier_cases(items)
    rows = []
    actions = [name for a, name in ((0, "extubation"), (1, "maintain")) if any(x["action"] == a for x in items)]
    for name in actions:
        for band, _, _ in STATE_BANDS:
            per_case = cases[(cases.action == name) & (cases.band == band)]
            n_pt = per_case.subject_id.nunique()
            if n_pt < min_cell:
                rows.append({"action": name, "band": band, "patients": f"<{min_cell}", "case_hours": None,
                             "brier": None, "brier_base": None, "skill": None, "skill_lo": None, "skill_hi": None})
                continue
            pm = per_case.groupby("subject_id")[["brier", "brier_base"]].mean().mean()
            skill, lo, hi = skill_with_ci(per_case, n_boot, seed)
            rows.append({"action": name, "band": band, "patients": int(n_pt), "case_hours": int(per_case.n.sum()),
                         "brier": round(float(pm.brier), 4), "brier_base": round(float(pm.brier_base), 4),
                         "skill": _round_or_none(skill), "skill_lo": _round_or_none(lo),
                         "skill_hi": _round_or_none(hi)})
    return pd.DataFrame(rows)


def _round_or_none(x: float, digits: int = 4):
    return round(x, digits) if np.isfinite(x) else None


def summarize_hourly_states(items: list[dict], min_cell: int = 10) -> pd.DataFrame:
    """관찰된 전략 × 시각별로 상태 비율(예측 대 관측)과 death 비율. 관측을 아는 사례끼리 비교한다."""
    rows = []
    for a, name in ((0, "extubation"), (1, "maintain")):
        it = [x for x in items if x["action"] == a]
        if not it:
            continue
        ss_pred = np.stack([x["ss_pred"] for x in it])  # [N, 24, K]
        ss_obs = np.stack([x["ss_obs"] for x in it])  # [N, 24]
        d_raw = np.stack([x["death_raw"] for x in it])
        d_mono = np.stack([x["death_mono"] for x in it])
        d_obs = np.stack([x["death_obs"] for x in it])
        for h in range(HOURS):
            row = {"action": name, "hour": h + 1}
            known = np.isfinite(ss_obs[:, h])
            row["ss_cases"] = int(known.sum()) if known.sum() >= min_cell else f"<{min_cell}"
            for k in range(N_STATES):
                row[f"ss{k}_pred"] = round(float(ss_pred[known, h, k].mean()), 4) if known.sum() >= min_cell else None
                row[f"ss{k}_obs"] = round(float((ss_obs[known, h] == k).mean()), 4) if known.sum() >= min_cell else None
            dk = np.isfinite(d_obs[:, h])
            ok = dk.sum() >= min_cell
            row["death_cases"] = int(dk.sum()) if ok else f"<{min_cell}"
            row["death_pred_raw"] = round(float(d_raw[dk, h].mean()), 4) if ok else None
            row["death_pred"] = round(float(d_mono[dk, h].mean()), 4) if ok else None
            row["death_obs"] = round(float(d_obs[dk, h].mean()), 4) if ok else None
            rows.append(row)
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="예측 모델 채점(NF·FM)")
    ap.add_argument("--run", default="profiti_base")
    ap.add_argument("--classifier", default=None, help="전략 분류기 실행 이름. 주면 기반 모델 + guidance로 채점")
    ap.add_argument("--cfg-w", type=float, default=1.0,
                    help="classifier-free guidance 세기 w(1이면 조건부 그대로). FM은 속도 결합, NF는 밀도 비 재표집"
                         "(제안 표본 --proposals개). 파일 이름 _cfgw<w>")
    ap.add_argument("--fm-steps", type=int, default=None, help="FM 생성 적분 단계 수(기본은 학습 설정)")
    ap.add_argument("--treat-w", type=float, default=1.0,
                    help="처치 guidance 세기(FM, train --treat-drop 모델). 처치가 만드는 속도 차이를 w배로. 파일 이름 _tw<w>")
    ap.add_argument("--max-maintain", type=int, default=None,
                    help="빠른 비교: 유지 사례를 무작위 N개만(발관 사례는 모두). 파일 이름 _mm<N>")
    ap.add_argument("--constrained", action="store_true",
                    help="--run의 p(Y|H) 모델(이산 상태 사슬)을 첫 시각 상태 제약으로 전략별 조건화해 채점(파일 이름 _constrained)")
    ap.add_argument("--physiology-comparison", action="store_true",
                    help="FM의 첫 상태를 전략에 맞게 제한하고 공통 생리 격자로 채점")
    ap.add_argument("--shared-path-from", default=None,
                    help="공통 경로 비교: 이 실행(결정을 입력으로 받는 FM)이 뽑은 상태·처치 경로 위에서 --run의 FM이 연속값만 "
                         "생성한다. --physiology-classifier를 주면 그 gradient를 더한다(파일 이름 _sharedpath_<실행>)")
    ap.add_argument("--physiology-classifier", help="생성 중 분류기 실행 이름. --physiology-comparison 또는 --shared-path-from 필요")
    ap.add_argument("--physiology-strength", type=float, default=1.0, help="생성 중 분류기 기울기 배율")
    ap.add_argument("--proposals", type=int, default=200, help="guidance 제안 표본 수(M)")
    ap.add_argument("--w", type=float, default=1.0, help="guidance 강도. 1이 Bayes 규칙(평가 기본값)")
    ap.add_argument("--no-filter", action="store_true", help="전략 조건 모델의 정합성 필터를 끈다(버린 비율은 그대로 기록)")
    ap.add_argument("--max-rounds", type=int, default=4, help="정합성 필터로 모자란 표본을 다시 뽑는 최대 횟수")
    ap.add_argument("--propensity", default=None, help="positivity 분류기 실행 이름(train_classifier --propensity)")
    ap.add_argument("--positivity-min", type=float, default=None,
                    help="주면 p(발관|H)가 [x, 1-x] 안인 사례만 채점(대상 범위). 기본은 제외 없음")
    ap.add_argument("--abg-every", type=float, default=6.0,
                    help="격자 채점에서 ABG 기준(PaO₂, 고탄산성)을 판정하는 간격(h). 0이면 매시간 전부(예전 동작)")
    ap.add_argument("--abrupt-actual", action="store_true",
                    help="급변 조건 모델을 실제 급변 점수로 생성(구조 점검용: 점수만큼 급격해지는가. 예측 성능이 아님)")
    ap.add_argument("--fix-treat", default=None,
                    help="실제값과 대조: 처치 채널 사슬 모델(train --therapy-chain)에서 이 처치를 실제로 쓰인 그대로 넣고 생성한다. "
                         "all | 묶음 oxygen(FiO₂·PEEP), ventilator(압력 지지·설정 호흡수·설정 일회호흡량), fluid, "
                         "drug(승압제 용량·진정제·근이완제) | 채널 이름(쉼표로). 실제 처치는 t₀ 이후 정보라 예측 성능이 아니다"
                         "(파일 이름 _fix<묶음>)")
    ap.add_argument("--grid", action="store_true",
                    help="격자 전용 채점: 실제 질의 없이 1시간 격자로 생성해 event·상태만 채점(파일 이름 _grid)")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--n-boot", type=int, default=1000,
                    help="CRPS/기준선 비율의 환자 단위 bootstrap 횟수(0이면 구간을 내지 않음)")
    ap.add_argument("--lvr-cases", type=int, default=20000,
                    help="확률적 LOCF 기준선(잔차 분포)을 맞출 학습 분할 사례 수(0이면 기준선을 만들지 않음)")
    ap.add_argument("--samples", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--max-history", type=int, default=1024)
    ap.add_argument("--m1", default=str(PROJECT_ROOT / "data" / "m1"))
    ap.add_argument("--m2", default=str(PROJECT_ROOT / "data" / "m2"))
    args = ap.parse_args(argv)

    if args.physiology_classifier and not (args.physiology_comparison or args.shared_path_from):
        ap.error("--physiology-classifier requires --physiology-comparison or --shared-path-from")
    if args.shared_path_from and (args.classifier or args.constrained or args.physiology_comparison
                                  or args.cfg_w != 1 or args.treat_w != 1):
        ap.error("--shared-path-from requires a standalone FM comparison")
    if args.physiology_comparison and (args.classifier or args.constrained or args.cfg_w != 1 or args.treat_w != 1):
        ap.error("--physiology-comparison requires a standalone FM comparison")
    if not np.isfinite(args.physiology_strength) or args.physiology_strength < 0:
        ap.error("--physiology-strength must be finite and nonnegative")

    seed_everything(args.seed)
    device = select_device(args.device)
    sampler = None
    if args.classifier:
        from ventflow.guidance.classifier import load_classifier
        from ventflow.guidance.sampler import GuidanceConfig, GuidedSampler

        run = PROJECT_ROOT / "outputs" / args.classifier
        clf, payload = load_classifier(run / "classifier.pt", device)
        model, extra = load_checkpoint(PROJECT_ROOT / "outputs" / payload["base_run"] / "model.pt", device)
        fs = FeatureSpace.from_dict(extra["feature_space"])
        gcfg = GuidanceConfig(n_proposals=args.proposals, n_out=args.samples, w=args.w, max_history=args.max_history)
        sampler = GuidedSampler(model, clf, fs, payload["variables"], device, gcfg,
                                base_ext_weight=float(extra.get("ext_weight", 1.0)))
        print(f"guidance: 기반 {payload['base_run']}, 분류기 {args.classifier}, M={args.proposals}, w={args.w}")
    else:
        run = PROJECT_ROOT / "outputs" / args.run
        model, extra = load_checkpoint(run / "model.pt", device)
        fs = FeatureSpace.from_dict(extra["feature_space"])
        if args.constrained:
            from ventflow.guidance.sampler import ConstrainedSampler

            sampler = ConstrainedSampler(model, fs, device, n_out=args.samples, batch_size=args.batch_size,
                                         max_history=args.max_history)
            print(f"상태 제약 조건화: 기반 {args.run}(p(Y|H)), 첫 시각 상태를 관찰된 전략으로 제한")
        if args.shared_path_from:
            from ventflow.guidance.physiology import PhysiologyClassifier, flow_signature
            from ventflow.guidance.sampler import SharedPathSampler

            path_model, path_extra = load_checkpoint(PROJECT_ROOT / "outputs" / args.shared_path_from / "model.pt", device)
            key = lambda d: json.dumps(d, sort_keys=True, default=float)  # noqa: E731
            if key(path_extra["feature_space"]) != key(extra["feature_space"]):
                ap.error("--shared-path-from and --run use different feature spaces")
            physiology_classifier = None
            if args.physiology_classifier:
                path = PROJECT_ROOT / "outputs" / args.physiology_classifier / "physiology.pt"
                checkpoint = torch.load(path, map_location=device, weights_only=True)
                if checkpoint["signature"] != flow_signature(model, fs):
                    ap.error("Classifier and FM checkpoints use different feature spaces or FM noise settings")
                physiology_classifier = PhysiologyClassifier().to(device).eval()
                physiology_classifier.load_state_dict(checkpoint["state_dict"])
            try:
                sampler = SharedPathSampler(path_model, model, fs, device, n_out=args.samples,
                                            batch_size=args.batch_size, max_history=args.max_history,
                                            classifier=physiology_classifier, strength=args.physiology_strength)
            except ValueError as error:
                ap.error(str(error))
            print(f"공통 경로 비교: 상태·처치 경로는 {args.shared_path_from}, 연속값은 {args.run}"
                  + (f" + 생리 분류기 {args.physiology_classifier}(w={args.physiology_strength:g})"
                     if physiology_classifier is not None else ""))
        if args.physiology_comparison:
            from ventflow.guidance.physiology import PhysiologyClassifier, flow_signature
            from ventflow.guidance.sampler import ConstrainedSampler

            if not (model.is_fm and model.cfg.discrete_states):
                ap.error("--physiology-comparison requires FM with discrete states")
            physiology_classifier = None
            if args.physiology_classifier:
                path = PROJECT_ROOT / "outputs" / args.physiology_classifier / "physiology.pt"
                checkpoint = torch.load(path, map_location=device, weights_only=True)
                if checkpoint["signature"] != flow_signature(model, fs):
                    ap.error("Classifier and FM checkpoints use different feature spaces or FM noise settings")
                physiology_classifier = PhysiologyClassifier().to(device).eval()
                physiology_classifier.load_state_dict(checkpoint["state_dict"])
            sampler = ConstrainedSampler(
                model, fs, device, n_out=args.samples, batch_size=args.batch_size,
                max_history=args.max_history, physiology_comparison=True,
                classifier=physiology_classifier, strength=args.physiology_strength)
    model.eval()
    if getattr(model, "is_fm", False):
        model.cfg_w = args.cfg_w
        if args.fm_steps:
            model.flow.steps = args.fm_steps
        print(f"FM 생성: 적분 {model.flow.steps}단계, classifier-free guidance w = {model.cfg_w:g}")
        if args.treat_w != 1.0:
            if not getattr(model.cfg, "treat_drop", 0.0):
                print("주의: treat_drop 없이 학습한 모델이라 처치만 '모름'인 조건을 거의 배우지 않았다")
            model.treat_w = args.treat_w
            print(f"처치 guidance w_t = {args.treat_w:g}")
    elif args.cfg_w != 1.0:
        if sampler is not None or getattr(model.encoder, "strategy_null", None) is None:
            ap.error("NF의 --cfg-w에는 --cfg-drop으로 학습한 전략 조건 모델이 필요하다(--classifier·--constrained와 함께 못 씀).")
        from ventflow.guidance.sampler import CFGSampler

        sampler = CFGSampler(model, fs, device, w=args.cfg_w, n_out=args.samples, n_proposals=args.proposals,
                             batch_size=args.batch_size, max_history=args.max_history)
        print(f"NF classifier-free guidance: w = {args.cfg_w:g}, 제안 표본 {sampler.n_proposals}개를 "
              f"밀도 비^(w−1)로 재표집해 {args.samples}개")

    cases, hourly, stays, obs, fio2, vent, text = load_inputs(Path(args.m1), Path(args.m2), extra.get("limit_patients"), args.seed)
    target_obs = build_target_obs(obs, fio2, vent, text)
    asm = CaseAssembler(fs, obs, target_obs, hourly, cases, stays)
    # 학습 때 검증 표집과 같은 규칙·seed
    pos = sample_cases(cases, args.split, args.k, np.random.default_rng(args.seed + 1))
    if args.max_maintain is not None:  # 빠른 비교: 발관 사례는 모두, 유지 사례는 무작위 N개(seed 고정이라 모델끼리 같다)
        act = cases.action.to_numpy()[pos]
        mnt = pos[act == 1]
        keep = np.random.default_rng(args.seed + 3).choice(len(mnt), size=min(args.max_maintain, len(mnt)), replace=False)
        pos = np.sort(np.r_[pos[act == 0], mnt[keep]])
        print(f"빠른 비교: 발관 {int((act == 0).sum())}개 + 유지 {len(keep)}개(--max-maintain)")
    from tqdm import tqdm

    abrupt_ref = None
    if args.grid:  # 급변 점수 비례도: 모델의 기준을 쓰고, 없으면 학습 분할에서 같은 규칙으로 맞춘다
        from ventflow.features.abrupt import AbruptReference
        from ventflow.features.dataset import fit_abrupt_reference

        abrupt_ref = AbruptReference.from_dict(fs.abrupt)
        if abrupt_ref is None:
            abrupt_ref = fit_abrupt_reference(asm, sample_cases(cases, "train", args.k, np.random.default_rng(args.seed + 7)))
            asm.abrupt_ref = abrupt_ref
            print("급변 점수 기준: 모델에 없어 학습 분할에서 맞춤")
    if args.abrupt_actual:
        if not getattr(model.cfg, "abrupt_cond", False):
            ap.error("--abrupt-actual은 급변 조건 모델(--abrupt로 학습)에만 쓴다.")
        model.abrupt_mode = "actual"
        print("주의: 실제 급변 점수로 생성합니다(구조 점검용, 예측 성능 아님)")
    if args.fix_treat:
        from ventflow.data.therapy import CHANNEL_NAMES, channel_indices

        if not fs.therapy:
            ap.error("--fix-treat은 처치 채널 사슬 모델(train --therapy-chain)에만 쓴다.")
        try:
            fixed = channel_indices(args.fix_treat)
        except ValueError as e:
            ap.error(str(e))
        model.fix_actual = fixed  # sampler들도 같은 model 객체로 생성한다
        print("주의: 실제 처치로 고정해 생성합니다(" + ", ".join(CHANNEL_NAMES[k] for k in fixed)
              + "). t₀ 이후 정보이므로 예측 성능이 아니라 처치가 실제와 같을 때의 경과 대조입니다.")
    examples = [asm.example(i, rng=None) for i in pos]
    names = np.array(fs.out_vars)
    lvr = None
    if args.lvr_cases > 0:  # 확률적 LOCF: 학습 분할의 y − 마지막 값을 변수 × 경과 시간 구간별로 모은다
        tr = sample_cases(cases, "train", args.k, np.random.default_rng(args.seed + 11))
        tr = np.sort(np.random.default_rng(args.seed + 12).choice(tr, size=min(args.lvr_cases, len(tr)), replace=False))
        parts_o = [_observed(asm.example(i, rng=None), fs) for i in tqdm(tr, desc="확률적 LOCF 기준선(학습 분할)", unit="사례")]
        cat = lambda k: np.concatenate([o[k] for o in parts_o])  # noqa: E731
        lvr = ResidualLOCF.fit(cat("names"), cat("raw"), cat("last"), cat("gap"))
        (run / "baseline_locf_residual.json").write_text(json.dumps(
            {"cases": len(tr), "gap_edges_h": [float(x) for x in GAP_EDGES],
             "quantiles": lvr.to_dict()}), encoding="utf-8")
        print(f"확률적 LOCF 기준선: 학습 분할 사례 {len(tr):,}개의 잔차 분포(변수 × 경과 시간 구간)")
    print(f"{args.split} 사례 {len(examples):,}, 장치 {device}")

    # positivity: 사례별 p(발관 | H)와 대상 범위
    p_ext = np.full(len(examples), np.nan)
    if args.propensity:
        from ventflow.guidance.classifier import load_classifier, propensity_extubation

        pclf, ppay = load_classifier(PROJECT_ROOT / "outputs" / args.propensity / "classifier.pt", device)
        pbase, pextra = load_checkpoint(PROJECT_ROOT / "outputs" / ppay["base_run"] / "model.pt", device)
        pfs = FeatureSpace.from_dict(pextra["feature_space"])
        key = lambda f: json.dumps(f.to_dict(), sort_keys=True, default=float)  # noqa: E731
        pex = examples if key(pfs) == key(fs) else [
            CaseAssembler(pfs, obs, target_obs, hourly, cases, stays).example(i, rng=None) for i in pos]
        p_ext = propensity_extubation(pbase, pclf, pex, device, max_history=args.max_history)
        print(f"positivity 분류기 {args.propensity}(기반 {ppay['base_run']}): p(발관|H) 계산")
    elif args.positivity_min is not None:
        ap.error("--positivity-min에는 --propensity가 필요하다.")
    in_scope = np.ones(len(examples), dtype=bool)
    if args.positivity_min is not None:
        lo = args.positivity_min
        in_scope = (p_ext >= lo) & (p_ext <= 1 - lo)

    cond = None
    if sampler is None:
        from ventflow.generation import ConditionalSampler, FilterConfig

        fcfg = FilterConfig(enabled=not args.no_filter, max_rounds=args.max_rounds, batch_size=args.batch_size,
                            max_history=args.max_history)
        cond = ConditionalSampler(model, fs, device, fcfg)
    # event 판정·사후 제약용 support_state·death 1시간 격자(이미 있는 질의는 그대로 쓴다)
    evt_pairs = [(float(h), fs.out_codes[v]) for h in range(1, HOURS + 1) for v in ("support_state", "death")]
    rows, diags, event_rows, hourly_items = [], [], [], []

    bar = tqdm(total=len(examples), desc="생성·채점" + (" (격자)" if args.grid else ""), unit="사례")
    for s in range(0, len(examples), args.batch_size):
        orig = examples[s : s + args.batch_size]
        if args.grid:
            chunk = [grid_example(ex, len(fs.out_vars)) for ex in orig]
        else:
            chunk = [ensure_queries(ex, evt_pairs)[0] for ex in orig]
        generation_start = perf_counter() if extra.get("frozen_path_from") else None
        if sampler is not None:  # 관찰된 전략으로 guidance 생성(7장: 실제 관측된 전략에서 채점)
            per_ex, d = sampler.sample(chunk, [ex.strategy for ex in chunk], seed=args.seed + s)
        else:  # 전략 조건 모델은 관찰된 전략으로 생성 + 정합성 필터. p(Y|H)는 그대로
            strategies = [ex.strategy for ex in chunk] if cond.conditional else None
            per_ex, d = cond.sample(chunk, strategies, args.samples, seed=args.seed + s)
        if generation_start is not None:
            seconds_per_case = (perf_counter() - generation_start) / len(chunk)
            for diag in d:
                diag["generation_seconds_per_case"] = seconds_per_case
        # p(발관|H): positivity 분류기(--propensity)가 있으면 그 값, 없으면 표집기가 낸 값(guidance·상태 제약)
        diags += [dict(x, case=int(pos[s + b]), observed=int(ex.strategy),
                       p_extubation_given_H=float(p_ext[s + b]) if np.isfinite(p_ext[s + b])
                       else float(x.get("p_extubation_given_H", np.nan)),
                       in_scope=bool(in_scope[s + b])) for b, (x, ex) in enumerate(zip(d, orig))]
        for b, ex in enumerate(orig):
            if not in_scope[s + b]:
                continue
            if args.grid:
                p_i = int(pos[s + b])
                pre_i, feat_i = asm.abrupt_parts(p_i, abrupt_ref.hours, abrupt_ref.vars)
                info = (abrupt_ref, pre_i, asm.abrupt_score(p_i), feat_i)
                met_df, ev_rows, hs = score_grid_case(ex, chunk[b], per_ex[b], fs, args.abg_every or None, info, lvr)
            else:
                met_df, ev_rows, hs = score_case(ex, chunk[b], per_ex[b], fs, lvr)
            if hs is not None:  # 표본이 하나도 없으면 실패 사례(진단에 기록)
                if met_df is not None:
                    rows.append(met_df)
                event_rows += [{**r, "case": int(pos[s + b])} for r in ev_rows]
                hs["case"] = int(pos[s + b])
                hourly_items.append(hs)
        bar.update(len(orig))  # 이 묶음의 생성·채점이 끝난 뒤
    bar.close()
    suffix = f"_w{args.w:g}" if sampler is not None and args.w != 1.0 and not args.constrained else ""
    suffix += "_constrained" if args.constrained else ""
    if args.physiology_comparison:
        suffix += (f"_physiology_{args.physiology_classifier}_w{args.physiology_strength:g}"
                   if args.physiology_classifier else "_physiology_off")
    if args.shared_path_from:
        suffix += f"_sharedpath_{args.shared_path_from}"
        suffix += (f"_physiology_{args.physiology_classifier}_w{args.physiology_strength:g}"
                   if args.physiology_classifier else "")
    suffix += f"_cfgw{args.cfg_w:g}" if args.cfg_w != 1.0 else ""
    suffix += f"_tw{args.treat_w:g}" if args.treat_w != 1.0 else ""
    if args.fm_steps and args.fm_steps != int(getattr(model.cfg, "fm_steps", 16)):  # 학습 설정과 다른 적분 단계 수
        suffix += f"_fmsteps{args.fm_steps}"
    suffix += f"_mm{args.max_maintain}" if args.max_maintain is not None else ""
    suffix += "_nofilter" if args.no_filter and sampler is None else ""
    suffix += f"_pos{args.positivity_min:g}" if args.positivity_min is not None else ""
    suffix += "_grid" if args.grid else ""
    suffix += "_actual" if args.abrupt_actual else ""
    suffix += ("_fix" + args.fix_treat.replace(",", "-")) if args.fix_treat else ""  # 실제 처치로 고정한 대조  # 실제 급변 점수로 생성한 점검 결과는 따로
    if args.grid:
        print("격자 전용 채점: 실제 관측 질의 없이 1시간 격자 × 모든 출력 변수로 생성. "
              "1차 지표는 실제 측정값 대 ⌈t⌉시 격자 생성값")
        sched = abg_schedule(args.abg_every) if args.abg_every else np.arange(1, HOURS + 1)
        print(f"  ABG 기준 판정 시각(--abg-every {args.abg_every:g}): {', '.join(f'{t:g}' for t in sched)}h")
        print(f"  event 이름 끝 {ABGOBS}: 같은 생성 표본을 사례마다 실제 ABG를 잰 시각(⌈t⌉시)에서만 판정(관측과 판정 기회가 같음)")
        # 판정 간격을 정하는 근거: 실제 ABG(pH) 측정 수(24h, 관측된 전략별). 집계만 출력한다
        ph_code = fs.out_codes["ph"]
        n_abg = pd.DataFrame({"action": [ex.strategy for ex in examples],
                              "n": [int(np.sum(ex.query_var == ph_code)) for ex in examples]})
        q = n_abg.groupby("action").n.describe(percentiles=[0.25, 0.5, 0.75, 0.9])
        q.index = q.index.map({0: "발관 관찰", 1: "유지 관찰"})
        print("  실제 ABG(pH) 측정 수 / 24h (관찰된 전략별):")
        print(q.round(2).to_string())
    df = pd.concat(rows, ignore_index=True)
    # 질의별 원자료: 구간·층화 분석을 다시 생성하지 않고 할 수 있게 남긴다
    df[["subject_id", "action", "var", "time", "gap", "crps", "lv_abs_err", "lvr_crps", "covered", "bias"]].to_csv(
        run / f"heldout_queries_{args.split}{suffix}.csv.gz", index=False)
    # 관찰된 전략별(7장: 실제 관측된 전략에서 채점)과 전체
    parts, geos = [], []
    for name, sub in (("all", df), ("extubation", df[df.action == 0]), ("maintain", df[df.action == 1])):
        out = summarize(sub, n_boot=args.n_boot, seed=args.seed)
        t_, g_ = out if isinstance(out, tuple) else (out, pd.DataFrame())
        parts.append(t_.assign(action=name))
        geos.append(g_.assign(action=name))
    table = pd.concat(parts, ignore_index=True)
    table.to_csv(run / f"heldout_forecast_{args.split}{suffix}.csv", index=False)
    geo = pd.concat(geos, ignore_index=True)
    if len(geo):
        geo.to_csv(run / f"heldout_forecast_geomean_{args.split}{suffix}.csv", index=False)
    if args.grid:
        rows_ab = [dict(h["abrupt"], action=h["action"], subject_id=h["subject_id"]) for h in hourly_items if "abrupt" in h]
        ab = summarize_abrupt(rows_ab)
        ab.to_csv(run / f"heldout_abrupt_{args.split}{suffix}.csv", index=False)
        ab_f = summarize_abrupt_features(rows_ab)
        ab_f.to_csv(run / f"heldout_abrupt_features_{args.split}{suffix}.csv", index=False)
        ab_t = summarize_abrupt_tail(rows_ab)
        ab_t.to_csv(run / f"heldout_abrupt_tail_{args.split}{suffix}.csv", index=False)
        with pd.option_context("display.width", 220):
            print("급변 점수 비례도(관찰된 전략별): 실제 s 대 생성 경과의 s 평균 — 순위 상관, 기울기(1이면 비례), 평균·퍼짐")
            print("  within_sd_gen: 한 사례 안 생성 표본들의 s 퍼짐(평균)")
            print(ab.to_string(index=False))
            print("\n급변 특성별 비례도: 실제 특성 대 생성 표본 평균(dmu = 평균 변화, lsr = 변동(SD) 변화의 log 비)")
            print(ab_f.to_string(index=False))
            print("\n급변 경로 비율: 실제 급변(유지 95백분위 초과) 비율 대 생성 표본 중 급변 비율, 실제 급변 여부별 생성 비율,")
            print("  auroc_gen_over = 생성 급변 비율로 실제 급변을 가르는 정도. ceiling_* = 실제 측정을 격자로 옮겨 잰 s(재현 상한)")
            print(ab_t.to_string(index=False))
    hs_df = summarize_hourly_states(hourly_items)
    hs_df.to_csv(run / f"heldout_hourly_states_{args.split}{suffix}.csv", index=False)
    with pd.option_context("display.width", 220):
        print("시간별 상태(관찰된 전략별, 관측을 아는 사례): support_state 비율과 death 비율 — 예측(pred) 대 관측(obs)")
        print("  death_pred_raw는 단조 적용 전(모델이 매시간 낸 값), death_pred는 적용 후")
        show = [c for c in ["action", "hour"] + [f"ss{k}_{w}" for k in range(N_STATES) for w in ("pred", "obs")]
                + ["death_pred_raw", "death_pred", "death_obs"] if c in hs_df]
        print(hs_df[hs_df.hour.isin([1, 3, 6, 12, 24])][show].to_string(index=False))
    pacc = PairAccumulator()
    for h in hourly_items:
        if "pairs" in h:
            pacc.add({0: "extubation", 1: "maintain"}[h["action"]], h["pairs"])
    pr_df = pacc.summary()
    pr_df.to_csv(run / f"heldout_pairs_{args.split}{suffix}.csv", index=False)
    if len(pr_df):
        with pd.option_context("display.width", 240, "display.max_rows", 200):
            print("결합 구조(관측 대 생성, 관측 짝의 사례·시간): lag1 = 같은 변수 연속 두 시간, cross = 같은 시간 두 변수")
            print("  sd_diff_ratio = 생성/관측 변화량 SD(1보다 크면 생성이 시간마다 더 흔들림), "
                  "persist = 두 값 모두 임계 넘음 / 첫 값 넘음")
            cols = [c for c in ("action", "kind", "pair", "pairs", "obs_corr", "gen_corr", "sd_diff_ratio",
                                "obs_joint", "gen_joint", "obs_persist", "gen_persist") if c in pr_df]
            print(pr_df[pr_df.action != "all"][cols].to_string(index=False))
    sb_df = summarize_state_brier(hourly_items, n_boot=args.n_boot, seed=args.seed)
    sb_df.to_csv(run / f"heldout_state_brier_{args.split}{suffix}.csv", index=False)
    # 사례별 값: 방법끼리 같은 사례만 골라 짝지어 비교할 수 있게 남긴다(scripts/summarize_exp2.py)
    state_brier_cases(hourly_items).to_csv(run / f"heldout_state_brier_cases_{args.split}{suffix}.csv", index=False)
    with pd.option_context("display.width", 200):
        print("6상태(0..4 support_state, 5 사망) 범주 Brier, 환자 평균: 낮을수록 좋음(0~2). "
              "brier_base = 관측 상태 비율 예측, skill = 1 − brier/brier_base")
        print(sb_df.to_string(index=False))
    ev_df = pd.DataFrame(event_rows)
    # 사례별 event 확률: 환자별 구분(AUROC)과 방법끼리 같은 사례 비교에 쓴다(scripts/summarize_exp2.py)
    ev_df.assign(action=ev_df.action.map({0: "extubation", 1: "maintain"})).to_csv(
        run / f"heldout_events_cases_{args.split}{suffix}.csv", index=False)
    ev_sum, ev_cal = summarize_events(ev_df.assign(action=ev_df.action.map({0: "extubation", 1: "maintain"})))
    ev_sum.to_csv(run / f"heldout_events_{args.split}{suffix}.csv", index=False)
    ev_cal.to_csv(run / f"heldout_events_calibration_{args.split}{suffix}.csv", index=False)
    with pd.option_context("display.width", 200):
        print("24시간 event(관찰된 전략별, 환자 평균): 예측 확률, 관측 발생률, Brier(발생률 기준선), censoring 비율")
        print("  유지 경로의 respiratory_failure는 '환기 보조 아래 악화'라 발관 경로와 의미가 다르다(4.4)")
        print("  rf_*는 respiratory_failure의 기준별 분해(고탄산성, 저산소성 SpO₂·PaO₂, 빈호흡): 어느 기준이 판정을 만드는지")
        cols = [c for c in ("action", "event", "patients", "predicted", "observed_rate", "brier", "brier_base", "censored_frac")
                if c in ev_sum]
        print(ev_sum[cols].to_string(index=False))
    dg = pd.DataFrame(diags)
    label = {0: "발관 관찰", 1: "유지 관찰"}
    if args.propensity:
        print("p(발관|H) 분포(관찰된 전략별, 학습 표집 분포에서의 확률):")
        q = dg.groupby("observed").p_extubation_given_H.describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95])
        q.index = q.index.map(label)
        print(q.round(4).to_string())
        for c in (0.01, 0.02, 0.05, 0.1):
            r = dg.groupby("observed").p_extubation_given_H.apply(lambda x, c=c: float((x < c).mean()))
            print(f"  p(발관|H) < {c}: " + ", ".join(f"{label[k]} {v:.3f}" for k, v in r.items()))
    if args.positivity_min is not None:
        ex_frac = dg.groupby("observed").in_scope.apply(lambda x: float(1 - x.mean()))
        print(f"대상 범위 [{args.positivity_min}, {1 - args.positivity_min}] 밖으로 제외: "
              + ", ".join(f"{label[k]} {v:.3f}" for k, v in ex_frac.items()) + " (채점은 대상 범위 안 사례만)")
    if sampler is None:
        dg.to_csv(run / f"generation_diagnostics_{args.split}{suffix}.csv", index=False)
        if cond.conditional:
            agg = dg.groupby("observed").agg(cases=("case", "size"), discard_frac=("discard_frac", "mean"),
                                             discard_median=("discard_frac", "median"),
                                             short=("n_kept", lambda x: float((x < args.samples).mean())),
                                             failed=("failed", "sum"))
            agg.index = agg.index.map(label)
            note = " (필터 꺼짐: 버린 비율은 켰을 때의 값)" if args.no_filter else ""
            print(f"정합성 필터(관찰된 전략으로 생성): 버린 비율 평균·중앙값, 표본이 {args.samples}개보다 모자란 사례 비율, 실패 사례 수{note}")
            print(agg.round(3).to_string())
    else:
        dg.to_csv(run / f"guidance_diagnostics_{args.split}{suffix}.csv", index=False)
        agg = dg.groupby("strategy").agg(
            cases=("case", "size"), discard_frac=("discard_frac", "mean"), ess_frac_median=("ess_frac", "median"),
            low_ess=("low_ess", "mean"), positivity_flag=("positivity_flag", "mean"), failed=("failed", "sum"),
            p_ext_median=("p_extubation_given_H", "median"),
            **({"log_ratio_sd_median": ("log_ratio_sd", "median")} if "log_ratio_sd" in dg else {}))
        agg.index = agg.index.map({0: "발관", 1: "유지"})
        print("guidance 진단(관찰된 전략별): 버린 비율 평균, ESS/M 중앙값, 신뢰 낮음·positivity 표시 비율, 실패 사례 수")
        print(agg.round(3).to_string())
    with pd.option_context("display.max_rows", 200, "display.width", 200):
        piv = table.pivot_table(index="var", columns=["action", "band"], values="crps_vs_lv", aggfunc="first")
        print("CRPS / 마지막 값 유지 MAE (1보다 작으면 기준선보다 좋음)")
        print(piv.round(3).to_string())
        if table.get("crps_vs_lvr") is not None and table.crps_vs_lvr.notna().any():
            piv2 = table.pivot_table(index="var", columns=["action", "band"], values="crps_vs_lvr", aggfunc="first")
            print("CRPS / 확률적 LOCF(마지막 값 + 경과 시간별 잔차 분포) CRPS")
            print(piv2.round(3).to_string())
        if len(geo):
            print(f"연속 생리값 기하평균(환자 단위 bootstrap {args.n_boot}회 95% 구간)")
            print(geo.to_string(index=False))
    print(f"저장: {run} (파일 이름 접미사 '{args.split}{suffix}')")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
