"""분포형 급변·악화 분류기(Distributional Abrupt & Deterioration Classifier).

    python -m ventflow.guidance.abrupt_classifier --run exp_abrupt_clf --ablate-context

목적:
1. 발관 전 정보(SOFA subscore 6종·총점·24h 변화량, 중환자실 입실 기간, 삽관 지속/누적 시간, 입실 후 삽관 지연,
   삽관·판단 시각대, 생체징후·ABG·유도 지표 추세, 진정제·승압제 노출)만으로:
   - 연속적인 급변 점수 s ∈ [-3, 3]의 조건부 분포 p_φ(s | H, a)를 8개 분위 구간 다중 범주 분류기 + 문턱별
     temperature 보정으로 추정해 급변환자(상위 구간) 탐지력(AUROC)과 보정된 연속 점수 표집을 동시에 달성한다.
   - 발관 후 임상 악화(재삽관, 구조 환기, 24시간 사망) 확률을 보정된 분류기로 예측한다.
2. 모든 단계(특성 추출, 라벨 계산, 교차검증·앙상블 적합, 검증 채점)에 실시간 진행 막대(tqdm)와 경과 시간 로그를
   출력해 무응답 대기 구간이 생기지 않게 한다.
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from dataclasses import dataclass, field
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
from tqdm import tqdm

from ventflow.config import seed_everything
from ventflow.config.settings import PROJECT_ROOT

# 연속 급변 점수 s ∈ [-3, 3]를 쪼개는 누적 분류 문턱 분위수(상위 20% = 0.80, 상위 10% = 0.90, 상위 4% = 0.96 포함)
QUANTILES: tuple[float, ...] = (0.10, 0.25, 0.45, 0.65, 0.80, 0.90, 0.96)
THRESHOLDS: np.ndarray = np.array([NormalDist().inv_cdf(q) for q in QUANTILES], dtype=np.float64)
KNOTS: np.ndarray = np.concatenate([[-3.0], THRESHOLDS, [3.0]])  # 길이 K + 2 = 9, 구간 K + 1 = 8개
N_BINS = len(KNOTS) - 1
IDX_TOP20 = QUANTILES.index(0.80)
IDX_TOP10 = QUANTILES.index(0.90)
CLF_FEAT_DIM = 8

VITAL_VARS = ("hr", "map", "spo2", "rr", "temperature")
EXTRA_HIST_VARS = (
    "ph", "paco2", "pao2", "lactate", "fio2", "rass", "gcs_motor",
    "peep", "pressure_support", "minute_volume", "tidal_volume_spontaneous",
    "cough_reflex", "cough_effort", "sputum_amount",
    "creatinine", "wbc", "hb", "bicarbonate",
    "pf_ratio", "sf_ratio", "rox", "ve_corr", "f_vt",
)
WORST_DIR = {
    "ph": "min", "paco2": "max", "pao2": "min", "lactate": "max", "fio2": "max",
    "rass": "min", "gcs_motor": "min", "peep": "max", "pressure_support": "max",
    "minute_volume": "max", "tidal_volume_spontaneous": "min",
    "cough_reflex": "max", "cough_effort": "max", "sputum_amount": "max",
    "creatinine": "max", "wbc": "max", "hb": "min", "bicarbonate": "min",
    "pf_ratio": "min", "sf_ratio": "min", "rox": "min", "ve_corr": "max", "f_vt": "max",
}
CONTEXT_COLS = (
    "sofa_resp", "sofa_coag", "sofa_liver", "sofa_cv", "sofa_cns", "sofa_renal",
    "sofa_total", "sofa_delta_24h", "sofa_max_48h",
    "intub_elapsed_log1p_h", "cum_imv_log1p_h", "pre_intub_icu_log1p_h",
    "intub_hour_sin", "intub_hour_cos", "t0_hour_sin", "t0_hour_cos",
)


def _logit(p: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    c = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(c / (1.0 - c))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(x, dtype=np.float64), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x))


def _fit_temp(logits: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(logits) & np.isfinite(y)
    if m.sum() < 20 or len(np.unique(y[m])) < 2:
        return 1.0
    lg, yt = logits[m], y[m]
    grid = np.exp(np.linspace(np.log(0.4), np.log(4.0), 81))
    losses = []
    for T in grid:
        p = np.clip(_sigmoid(lg / T), 1e-7, 1.0 - 1e-7)
        losses.append(-float(np.mean(yt * np.log(p) + (1.0 - yt) * np.log(1.0 - p))))
    return float(grid[int(np.argmin(losses))])


def _fast_slope(t: np.ndarray, x: np.ndarray) -> float:
    mt = float(t.mean())
    dt = t - mt
    denom = float(np.dot(dt, dt))
    if denom <= 1e-6:
        return np.nan
    return float(np.dot(dt, x - float(x.mean())) / denom)


def feature_names(include_context: bool = True) -> list[str]:
    names = [
        "strategy",
        "age",
        "vent_elapsed_log1p_h",
        "icu_elapsed_log1p_h",
        "prior_imv_log1p",
        "cat_gender",
        "cat_careunit",
        "cat_admtype",
        "treat0_sed",
        "treat0_vaso",
        "tx_sed_mean6",
        "tx_sed_mean24",
        "tx_sed_stop_6_24",
        "tx_vaso_mean6",
        "tx_vaso_mean24",
    ]
    if include_context:
        names += [*CONTEXT_COLS, "sofa_recovery_48h", "imv_share_icu"]
        names += [
            "ext_x_sofa_resp",
            "ext_x_sofa_total",
            "ext_x_intub_log1p",
            "ext_x_cum_imv_log1p",
            "ext_x_icu_log1p",
        ]
    for v in VITAL_VARS:
        names += [
            f"v_{v}_last", f"v_{v}_age_log1p", f"v_{v}_mean6", f"v_{v}_sd6",
            f"v_{v}_range6", f"v_{v}_slope6", f"v_{v}_n6_log1p",
            f"v_{v}_mean24", f"v_{v}_sd24", f"v_{v}_d_6_24", f"v_{v}_lsr_6_24",
        ]
    for v in EXTRA_HIST_VARS:
        names += [f"h_{v}_last", f"h_{v}_age_log1p", f"h_{v}_mean24", f"h_{v}_worst24"]
    return names


def non_context_column_indices() -> np.ndarray:
    """전체 특성 행렬(include_context=True)에서 SOFA·삽관 맥락 열만 뺀 열 위치 배열(재추출 없이 즉시 슬라이스)."""
    full = feature_names(True)
    base_set = set(feature_names(False))
    return np.array([j for j, nm in enumerate(full) if nm in base_set], dtype=np.int64)


class _FastColumns:
    """pandas iloc 반복 오버헤드를 없애기 위해 필요한 열을 NumPy 배열로 한 번만 꺼내 둔다."""

    def __init__(self, asm):
        c = asm.cases
        n = len(c)
        self.stay_id = c.stay_id.to_numpy(np.int64)
        self.action = c.action.to_numpy(np.int64)
        t0_ns = c.t0.to_numpy("datetime64[ns]").astype(np.int64)
        vs_ns = c.vent_start.to_numpy("datetime64[ns]").astype(np.int64)
        in_ns = c.intime.to_numpy("datetime64[ns]").astype(np.int64)
        h_ns = 3_600_000_000_000.0
        self.vent_l = np.log1p(np.maximum(0.0, (t0_ns - vs_ns) / h_ns))
        self.icu_h = np.maximum(0.0, (t0_ns - in_ns) / h_ns)
        self.icu_l = np.log1p(self.icu_h)
        self.prior_l = (
            np.log1p(c.prior_imv_episodes.to_numpy(np.float64))
            if "prior_imv_episodes" in c.columns else np.zeros(n, dtype=np.float64)
        )
        if "age" in asm.fs.static_scalers:
            self.age = asm.fs.static_scalers["age"].inverse(asm.static_num[:, 0])
        else:
            self.age = np.full(n, np.nan)
        if "tx_sedation_bits" in c.columns:
            self.t0_sed = (c["tx_sedation_bits"].to_numpy(np.int64) & 1).astype(np.float64)
            self.t0_vaso = (c["tx_vasopressor_bits"].to_numpy(np.int64) & 1).astype(np.float64)
        else:
            self.t0_sed = np.full(n, np.nan)
            self.t0_vaso = np.full(n, np.nan)
        self.ctx = {
            col: (c[col].to_numpy(np.float64) if col in c.columns else np.full(n, np.nan))
            for col in CONTEXT_COLS
        }


def _get_fast_cols(asm) -> _FastColumns:
    fc = getattr(asm, "_fast_clf_cols", None)
    if fc is None:
        fc = _FastColumns(asm)
        asm._fast_clf_cols = fc
    return fc


def extract_case_row(asm, i: int, strategy: int | None = None, include_context: bool = True) -> np.ndarray:
    """사례 i의 t₀ 시점 발관 전 특성 벡터 [F]. 미래 정보를 일절 읽지 않는다."""
    fc = _get_fast_cols(asm)
    act = float(fc.action[i] if strategy is None else strategy)
    is_ext = 1.0 - act
    t0 = float(asm.t0h[i])
    stay_id = int(fc.stay_id[i])

    vent_l = float(fc.vent_l[i])
    icu_h = float(fc.icu_h[i])
    icu_l = float(fc.icu_l[i])
    cats = asm.static_cat[i]

    hv, ht, hav, hval = asm.hist.slice(stay_id)
    hm24 = (ht >= t0 - 24.0) & (ht <= t0) & (hav <= t0)
    hv24, ht24, hval24 = hv[hm24], ht[hm24] - t0, hval[hm24]
    hcodes = asm.fs.hist_codes

    def _tx_means(vname: str) -> tuple[float, float]:
        code = hcodes.get(vname, -1)
        if code < 0:
            return np.nan, np.nan
        m = hv24 == code
        if not m.any():
            return 0.0, 0.0
        tt, xx = ht24[m], hval24[m]
        m6 = tt >= -6.0
        return (float(xx[m6].mean()) if m6.any() else 0.0), float(xx.mean())

    sed6, sed24 = _tx_means("tx_sedation")
    vas6, vas24 = _tx_means("tx_vasopressor")
    sed_stop = (sed24 - sed6) if (np.isfinite(sed6) and np.isfinite(sed24)) else np.nan

    row = [
        act, float(fc.age[i]), vent_l, icu_l, float(fc.prior_l[i]),
        float(cats[0]), float(cats[1]), float(cats[2]),
        float(fc.t0_sed[i]), float(fc.t0_vaso[i]), sed6, sed24, sed_stop, vas6, vas24,
    ]

    if include_context:
        ctx_vals = [float(fc.ctx[col][i]) for col in CONTEXT_COLS]
        s_tot = float(fc.ctx["sofa_total"][i])
        s_max = float(fc.ctx["sofa_max_48h"][i])
        s_resp = float(fc.ctx["sofa_resp"][i])
        intub_l = float(fc.ctx["intub_elapsed_log1p_h"][i])
        if not np.isfinite(intub_l):
            intub_l = vent_l
        cum_l = float(fc.ctx["cum_imv_log1p_h"][i])
        if not np.isfinite(cum_l):
            cum_l = vent_l
        cum_h = float(np.expm1(cum_l)) if np.isfinite(cum_l) else np.nan
        rec48 = (s_max - s_tot) if (np.isfinite(s_max) and np.isfinite(s_tot)) else np.nan
        imv_share = (cum_h / max(icu_h, 1.0)) if np.isfinite(cum_h) else np.nan
        row += ctx_vals + [
            rec48, imv_share,
            is_ext * s_resp, is_ext * s_tot, is_ext * intub_l, is_ext * cum_l, is_ext * icu_l,
        ]

    tv, tt, tav, tval = asm.targ.slice(stay_id)
    tm24 = (tt >= t0 - 24.0) & (tt <= t0) & (tav <= t0)
    tv24, tt24, tval24 = tv[tm24], tt[tm24] - t0, tval[tm24]
    ocodes = asm.fs.out_codes

    for v in VITAL_VARS:
        code = ocodes.get(v, -1)
        m = tv24 == code
        if not m.any():
            row += [np.nan] * 11
            continue
        rel_t, x = tt24[m], tval24[m]
        j_last = int(np.argmax(rel_t))
        last = float(x[j_last])
        age_l = float(np.log1p(max(0.0, -float(rel_t[j_last]))))
        mean24 = float(x.mean())
        sd24 = float(x.std(ddof=1)) if len(x) >= 3 else np.nan
        m6 = rel_t >= -6.0
        n6 = int(m6.sum())
        n6_l = float(np.log1p(n6))
        if n6 > 0:
            x6, t6 = x[m6], rel_t[m6]
            mean6 = float(x6.mean())
            sd6 = float(x6.std(ddof=1)) if n6 >= 3 else np.nan
            rng6 = float(x6.max() - x6.min()) if n6 >= 2 else np.nan
            slope6 = _fast_slope(t6, x6) if n6 >= 3 else np.nan
            d_6_24 = mean6 - mean24
            lsr = float(np.log((sd6 + 1.0) / (sd24 + 1.0))) if (np.isfinite(sd6) and np.isfinite(sd24)) else np.nan
        else:
            mean6 = sd6 = rng6 = slope6 = d_6_24 = lsr = np.nan
        row += [last, age_l, mean6, sd6, rng6, slope6, n6_l, mean24, sd24, d_6_24, lsr]

    for v in EXTRA_HIST_VARS:
        if v in ocodes:
            m = tv24 == ocodes[v]
            rel_t, x = (tt24[m], tval24[m]) if m.any() else (np.empty(0), np.empty(0))
        elif v in hcodes:
            m = hv24 == hcodes[v]
            rel_t, x = (ht24[m], hval24[m]) if m.any() else (np.empty(0), np.empty(0))
        else:
            rel_t, x = np.empty(0), np.empty(0)
        if not len(x):
            row += [np.nan, np.nan, np.nan, np.nan]
            continue
        j_last = int(np.argmax(rel_t))
        last = float(x[j_last])
        age_l = float(np.log1p(max(0.0, -float(rel_t[j_last]))))
        mean24 = float(x.mean())
        worst = float(x.min() if WORST_DIR.get(v, "max") == "min" else x.max())
        row += [last, age_l, mean24, worst]

    return np.asarray(row, dtype=np.float32)


def extract_matrix(asm, positions: np.ndarray, strategies: np.ndarray | None = None,
                   include_context: bool = True, desc: str | None = None) -> np.ndarray:
    it = range(len(positions))
    if desc:
        it = tqdm(it, desc=desc, unit="사례", leave=True)
    rows = [
        extract_case_row(asm, int(positions[k]), None if strategies is None else int(strategies[k]), include_context)
        for k in it
    ]
    return np.stack(rows, axis=0) if rows else np.zeros((0, len(feature_names(include_context))), dtype=np.float32)


def clinical_targets(asm, positions: np.ndarray) -> dict[str, np.ndarray]:
    """사례별 24시간 상태 기반 임상 악화 라벨(모르면 NaN). 벡터화로 즉시 계산한다."""
    act = asm.cases.action.to_numpy()[positions]
    ss = asm.hourly_ss[positions, 1:25]
    dd = asm.hourly_death[positions, 1:25]
    sp = np.where(dd == 1, 5, np.where(ss >= 0, ss, -1))  # [N, 24]

    known_any = (sp >= 0).any(axis=1)
    known_all = (sp >= 0).all(axis=1)
    died = (sp == 5).any(axis=1)

    death24 = np.where(known_any & (died | known_all), died.astype(np.float64), np.nan)

    late = sp[:, 1:]  # 2..24h
    hit_imv = (late == 4).any(axis=1)
    esc_hfnc = np.isin(sp[:, 0], (0, 1)) & (late == 2).any(axis=1)
    hit_rescue = hit_imv | (late == 3).any(axis=1) | esc_hfnc

    is_ext = act == 0
    reintub = np.where(is_ext & known_any & (hit_imv | known_all | died), hit_imv.astype(np.float64), np.nan)
    rescue = np.where(is_ext & known_any & (hit_rescue | known_all | died), hit_rescue.astype(np.float64), np.nan)
    return {"reintub": reintub, "rescue": rescue, "death24": death24}


def _active_columns(X: np.ndarray) -> np.ndarray:
    """유효하고 서로 다른 유한값이 최소 2개 이상인 열 번호만 골라 sklearn HGB binning 오류를 원천 차단."""
    keep = []
    for j in range(X.shape[1]):
        col = X[:, j]
        fin = col[np.isfinite(col)]
        if len(fin) >= 2 and float(fin.min()) < float(fin.max()):
            keep.append(j)
    return np.asarray(keep, dtype=np.int64)


def _make_gbm(seed: int, n_rows: int):
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.05,
        max_leaf_nodes=11,
        min_samples_leaf=min(35, max(4, n_rows // 8)),
        l2_regularization=4.0,
        early_stopping=n_rows >= 150,
        validation_fraction=0.15,
        n_iter_no_change=20,
        random_state=seed,
    )


def _fit_ensemble_models(X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray, n_seeds: int, base_seed: int,
                         bar=None) -> tuple[list, np.ndarray]:
    cols = _active_columns(X)
    if len(cols) == 0:
        if bar is not None:
            bar.update(n_seeds)
        return [], cols
    Xs = X[:, cols]
    yi = y.astype(int)
    models = []
    for sd in range(n_seeds):
        models.append(_make_gbm(base_seed + sd, len(Xs)).fit(Xs, yi, sample_weight=sample_weight))
        if bar is not None:
            bar.update(1)
    return models, cols


def _balanced_action_weights(action: np.ndarray) -> np.ndarray:
    w = np.ones(len(action), dtype=np.float64)
    n0, n1 = int((action == 0).sum()), int((action == 1).sum())
    if n0 > 0 and n1 > 0:
        w[action == 0] = 0.5 * len(action) / n0
        w[action == 1] = 0.5 * len(action) / n1
    return w


def _multiclass_exceed(models: list, classes_list: list[np.ndarray], Xs: np.ndarray, n_bins: int = N_BINS) -> np.ndarray:
    """다중 범주 모델들의 8개 구간 확률 평균 → 누적 초과 확률 P(b > k) = P(s > τ_k) [N, K]."""
    probs = np.zeros((len(Xs), n_bins), dtype=np.float64)
    for m, cls_arr in zip(models, classes_list):
        p = m.predict_proba(Xs)
        for j, c_val in enumerate(cls_arr):
            if 0 <= int(c_val) < n_bins:
                probs[:, int(c_val)] += p[:, j]
    probs /= max(len(models), 1)
    probs = np.clip(probs, 1e-6, 1.0)
    probs /= probs.sum(axis=1, keepdims=True)
    # 초과 확률 P(s > τ_k) = 구간 k+1 .. n_bins-1 확률의 합
    cdf_inner = np.cumsum(probs, axis=1)[:, :-1]
    return np.clip(1.0 - cdf_inner, 1e-5, 1.0 - 1e-5)


@dataclass
class MultiBinDistModel:
    """8개 급변 구간 다중 범주 GBM 앙상블 + 문턱별·전략별 temperature 보정."""

    models: list = field(default_factory=list)
    classes_list: list[np.ndarray] = field(default_factory=list)
    active_cols: np.ndarray | None = None
    temps_by_action: dict[int, np.ndarray] = field(default_factory=dict)
    fallback_exceed: np.ndarray = field(default_factory=lambda: 1.0 - np.asarray(QUANTILES, dtype=np.float64))

    def predict_exceed(self, X: np.ndarray, action: np.ndarray) -> np.ndarray:
        if not self.models:
            return np.broadcast_to(self.fallback_exceed, (len(X), len(self.fallback_exceed))).copy()
        Xs = X[:, self.active_cols] if self.active_cols is not None else X
        raw_ex = _multiclass_exceed(self.models, self.classes_list, Xs)
        lg = _logit(raw_ex)
        t0 = self.temps_by_action.get(0, np.ones(lg.shape[1]))
        t1 = self.temps_by_action.get(1, np.ones(lg.shape[1]))
        T = np.where((action == 0)[:, None], t0[None, :], t1[None, :])
        return _sigmoid(lg / T)


@dataclass
class ThresholdEnsemble:
    models: list = field(default_factory=list)
    active_cols: np.ndarray | None = None
    temp_by_action: dict[int, float] = field(default_factory=lambda: {0: 1.0, 1: 1.0})
    const_prob: float | None = None

    def raw_logit(self, X: np.ndarray) -> np.ndarray:
        if self.const_prob is not None or not self.models:
            p = 0.5 if self.const_prob is None else self.const_prob
            return np.full(len(X), float(_logit(p)), dtype=np.float64)
        Xs = X[:, self.active_cols] if self.active_cols is not None else X
        ps = np.mean([m.predict_proba(Xs)[:, 1] for m in self.models], axis=0)
        return _logit(ps)

    def predict_proba(self, X: np.ndarray, action: np.ndarray) -> np.ndarray:
        lg = self.raw_logit(X)
        T = np.where(action == 0, self.temp_by_action.get(0, 1.0), self.temp_by_action.get(1, 1.0))
        return _sigmoid(lg / T)


@dataclass
class AbruptClassifierSuite:
    """분포형 연속 급변 분류기 + 발관 악화 분류기 묶음."""

    include_context: bool = True
    abrupt_vars: tuple[str, ...] = ("hr", "map", "spo2", "rr")
    thresholds: np.ndarray = field(default_factory=lambda: THRESHOLDS.copy())
    knots: np.ndarray = field(default_factory=lambda: KNOTS.copy())
    bin_means: np.ndarray = field(default_factory=lambda: 0.5 * (KNOTS[:-1] + KNOTS[1:]))
    prior_bin_probs: dict[int, np.ndarray] = field(default_factory=dict)
    dist_model: MultiBinDistModel | None = None
    ord_models: list[ThresholdEnsemble] = field(default_factory=list)  # 구버전 직렬화 호환용
    event_models: dict[str, ThresholdEnsemble] = field(default_factory=dict)
    logit_scale: float = 3.0
    oof_store: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)

    @classmethod
    def fit(
        cls,
        asm,
        train_pos: np.ndarray,
        n_folds: int = 5,
        n_seeds: int = 3,
        seed: int = 7,
        include_context: bool = True,
        precomputed_X: np.ndarray | None = None,
        precomputed_s: np.ndarray | None = None,
        precomputed_ev: dict[str, np.ndarray] | None = None,
        label: str = "주 분류기",
    ) -> "AbruptClassifierSuite":
        X = precomputed_X if precomputed_X is not None else extract_matrix(
            asm, train_pos, include_context=include_context, desc=f"{label}: 학습 특성 추출"
        )
        act = asm.cases.action.to_numpy()[train_pos].astype(int)
        subj = asm.cases.subject_id.to_numpy()[train_pos]
        if precomputed_s is not None:
            s_true = precomputed_s
        else:
            s_true = np.array(
                [asm.abrupt_score(int(p)) for p in tqdm(train_pos, desc=f"{label}: 실제 급변 점수 계산", unit="사례", leave=True)],
                dtype=np.float64,
            )
        ev = precomputed_ev if precomputed_ev is not None else clinical_targets(asm, train_pos)

        ab_vars = tuple(asm.abrupt_ref.vars) if asm.abrupt_ref is not None else ("hr", "map", "spo2", "rr")
        suite = cls(include_context=include_context, abrupt_vars=ab_vars)

        fin_s = s_true[np.isfinite(s_true)]
        b_means = 0.5 * (suite.knots[:-1] + suite.knots[1:])
        for b in range(len(b_means)):
            lo, hi = suite.knots[b], suite.knots[b + 1]
            mb = (fin_s >= lo) & (fin_s <= hi) if b == 0 else (fin_s > lo) & (fin_s <= hi)
            if mb.sum() >= 5:
                b_means[b] = float(fin_s[mb].mean())
        suite.bin_means = b_means
        for a in (0, 1):
            sa = s_true[(act == a) & np.isfinite(s_true)]
            if len(sa) >= 10:
                cnt, _ = np.histogram(np.clip(sa, -3.0, 3.0), bins=suite.knots)
                p_prior = (cnt + 0.5) / (cnt.sum() + 0.5 * len(cnt))
            else:
                p_prior = np.diff([0.0, *QUANTILES, 1.0])
            suite.prior_bin_probs[a] = p_prior.astype(np.float64)

        uniq_subj = np.unique(subj)
        rng = np.random.default_rng(seed)
        perm_subj = rng.permutation(uniq_subj)
        K_folds = max(2, n_folds)
        subj_to_fold = {int(s): int(idx % K_folds) for idx, s in enumerate(perm_subj)}
        folds = np.array([subj_to_fold[int(s)] for s in subj], dtype=int)

        # 전체 GBM 학습 횟수 = (7개 누적 문턱 + 3개 악화 이벤트) × (OOF K_folds × 1 seed + 최종 앙상블 n_final_seeds)
        n_final = max(1, min(n_seeds, 2))
        n_targets = len(suite.thresholds) + 3
        total_fits = n_targets * (K_folds + n_final)
        bar = tqdm(total=total_fits, desc=f"{label}: 순서형 누적 GBM 학습", unit="모델", leave=True)

        # 1) 누적 급변 문턱 이진 분류기 P(s > τ_k | H, a): 순서(s > τ_k)를 직접 학습해 순위 상관·상위 꼬리 AUROC 극대화
        valid_s = np.isfinite(s_true)
        w_all = _balanced_action_weights(act)
        oof_exceed = np.zeros((len(train_pos), len(suite.thresholds)), dtype=np.float64)

        for k_idx, tau in enumerate(suite.thresholds):
            y_bin = (s_true > tau).astype(np.float64)
            oof_lg = np.full(len(train_pos), np.nan)
            p_default = float(y_bin[valid_s].mean()) if valid_s.any() else float(1.0 - QUANTILES[k_idx])
            for f in range(K_folds):
                tr = valid_s & (folds != f)
                va = folds == f
                if tr.sum() < 20 or len(np.unique(y_bin[tr])) < 2:
                    oof_lg[va] = _logit(p_default)
                    bar.update(1)
                    continue
                ms, cols = _fit_ensemble_models(X[tr], y_bin[tr], w_all[tr], 1, seed + 100 * k_idx + 10 * f, bar=bar)
                if ms:
                    oof_lg[va] = _logit(ms[0].predict_proba(X[va][:, cols])[:, 1])
                else:
                    oof_lg[va] = _logit(p_default)

            temps = {}
            for a in (0, 1):
                ma = valid_s & (act == a)
                temps[a] = _fit_temp(oof_lg[ma], y_bin[ma]) if ma.sum() >= 20 else 1.0
                oof_exceed[act == a, k_idx] = _sigmoid(oof_lg[act == a] / temps[a])

            if valid_s.sum() >= 20 and len(np.unique(y_bin[valid_s])) == 2:
                full_ms, cols = _fit_ensemble_models(
                    X[valid_s], y_bin[valid_s], w_all[valid_s], n_final, seed + 1000 + 100 * k_idx, bar=bar
                )
                ens = ThresholdEnsemble(models=full_ms, active_cols=cols, temp_by_action=temps) if full_ms else (
                    ThresholdEnsemble(const_prob=p_default)
                )
            else:
                bar.update(n_final)
                ens = ThresholdEnsemble(const_prob=p_default)
            suite.ord_models.append(ens)

        # 2) 임상 악화 분류기 (재삽관, 구조 환기, 24h 사망)
        oof_ev: dict[str, np.ndarray] = {}
        for ev_idx, (ev_name, only_ext) in enumerate((("reintub", True), ("rescue", True), ("death24", False))):
            y_ev = ev[ev_name]
            ok = np.isfinite(y_ev) & ((act == 0) if only_ext else np.ones(len(act), dtype=bool))
            w_ev = np.ones(len(act), dtype=np.float64) if only_ext else _balanced_action_weights(act)
            oof_lg = np.full(len(train_pos), np.nan)
            base_rate = float(y_ev[ok].mean()) if ok.sum() >= 5 else 0.05

            for f in range(K_folds):
                tr = ok & (folds != f)
                va = folds == f
                if tr.sum() < 15 or len(np.unique(y_ev[tr])) < 2:
                    oof_lg[va] = _logit(base_rate)
                    bar.update(1)
                    continue
                ms, cols = _fit_ensemble_models(X[tr], y_ev[tr], w_ev[tr], 1, seed + 5000 + 100 * ev_idx + 10 * f, bar=bar)
                if ms:
                    oof_lg[va] = _logit(np.mean([m.predict_proba(X[va][:, cols])[:, 1] for m in ms], axis=0))
                else:
                    oof_lg[va] = _logit(base_rate)

            temps = {}
            for a in (0, 1):
                ma = ok & (act == a)
                temps[a] = _fit_temp(oof_lg[ma], y_ev[ma]) if ma.sum() >= 20 else 1.0
            T_vec = np.where(act == 0, temps[0], temps[1])
            oof_ev[ev_name] = _sigmoid(oof_lg / T_vec)

            if ok.sum() >= 15 and len(np.unique(y_ev[ok])) == 2:
                full_ms, cols = _fit_ensemble_models(
                    X[ok], y_ev[ok], w_ev[ok], n_final, seed + 8000 + 100 * ev_idx, bar=bar
                )
                suite.event_models[ev_name] = (
                    ThresholdEnsemble(models=full_ms, active_cols=cols, temp_by_action=temps)
                    if full_ms else ThresholdEnsemble(const_prob=base_rate)
                )
            else:
                bar.update(n_final)
                suite.event_models[ev_name] = ThresholdEnsemble(const_prob=base_rate)

        bar.close()
        cf_oof, cdf_oof = suite._pack_arrays(oof_exceed, oof_ev, act)
        for idx, p in enumerate(train_pos):
            suite.oof_store[(int(p), int(act[idx]))] = (cf_oof[idx], cdf_oof[idx])
        return suite

    def _exceed_to_bins(self, exceed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ex = np.clip(np.asarray(exceed, dtype=np.float64), 1e-5, 1.0 - 1e-5)
        ex_mono = np.minimum.accumulate(ex, axis=1)
        cdf_inner = 1.0 - ex_mono
        cdf = np.concatenate([np.zeros((len(ex), 1)), cdf_inner, np.ones((len(ex), 1))], axis=1)
        bins = np.clip(np.diff(cdf, axis=1), 1e-6, 1.0)
        bins = bins / bins.sum(axis=1, keepdims=True)
        return ex_mono, bins

    def _pack_arrays(self, exceed: np.ndarray, ev_probs: dict[str, np.ndarray], action: np.ndarray
                     ) -> tuple[np.ndarray, np.ndarray]:
        ex_mono, bin_probs = self._exceed_to_bins(exceed)
        mu = (bin_probs * self.bin_means[None, :]).sum(axis=1)
        var = (bin_probs * np.square(self.bin_means[None, :] - mu[:, None])).sum(axis=1)
        widths = np.diff(self.knots)
        var = var + (bin_probs * (np.square(widths)[None, :] / 12.0)).sum(axis=1)
        sd = np.sqrt(np.clip(var, 1e-4, None))
        scale = float(getattr(self, "logit_scale", 1.0))
        cf = np.stack(
            [
                mu,
                sd,
                _logit(ex_mono[:, IDX_TOP20], eps=1e-3) / scale,
                _logit(ex_mono[:, IDX_TOP10], eps=1e-3) / scale,
                _logit(ev_probs["reintub"], eps=1e-3) / scale,
                _logit(ev_probs["rescue"], eps=1e-3) / scale,
                _logit(ev_probs["death24"], eps=1e-3) / scale,
                (action == 0).astype(np.float64),
            ],
            axis=1,
        ).astype(np.float32)
        return cf, bin_probs.astype(np.float32)

    def predict_from_matrix(self, X: np.ndarray) -> dict[str, np.ndarray]:
        action = np.rint(X[:, 0]).astype(int)
        if self.dist_model is not None:
            exceed = self.dist_model.predict_exceed(X, action)
        else:
            exceed = np.stack([m.predict_proba(X, action) for m in self.ord_models], axis=1)
        ev_probs = {k: m.predict_proba(X, action) for k, m in self.event_models.items()}
        ex_mono, bin_probs = self._exceed_to_bins(exceed)
        cf, cdf = self._pack_arrays(ex_mono, ev_probs, action)
        return {
            "clf_feat": cf,
            "bin_probs": cdf,
            "mu": cf[:, 0],
            "sd": cf[:, 1],
            "p_top20": ex_mono[:, IDX_TOP20],
            "p_top10": ex_mono[:, IDX_TOP10],
            **{f"p_{k}": v for k, v in ev_probs.items()},
        }

    def case_arrays(self, asm, i: int, strategy: int, use_oof: bool = True) -> tuple[np.ndarray, np.ndarray]:
        key = (int(i), int(strategy))
        if use_oof and key in self.oof_store:
            return self.oof_store[key]
        X = extract_case_row(asm, int(i), int(strategy), self.include_context)[None, :]
        pred = self.predict_from_matrix(X)
        return pred["clf_feat"][0], pred["bin_probs"][0]

    def log_density(self, bin_probs: np.ndarray, s: np.ndarray) -> np.ndarray:
        widths = np.diff(self.knots)
        sc = np.clip(np.asarray(s, dtype=np.float64), -3.0 + 1e-6, 3.0 - 1e-6)
        b = np.clip(np.searchsorted(self.knots[1:-1], sc, side="left"), 0, len(widths) - 1)
        p = np.take_along_axis(np.asarray(bin_probs, dtype=np.float64), b[..., None], axis=-1).squeeze(-1)
        w = widths[b]
        return np.log(np.clip(p / w, 1e-8, None))

    def log_prior_density(self, s: np.ndarray, strategy: int) -> np.ndarray:
        prior = self.prior_bin_probs.get(int(strategy))
        if prior is None:
            prior = np.diff([0.0, *QUANTILES, 1.0])
        return self.log_density(np.broadcast_to(prior, (*np.shape(s), len(prior))), s)

    def to_bytes(self) -> bytes:
        slim = AbruptClassifierSuite(
            include_context=self.include_context,
            abrupt_vars=self.abrupt_vars,
            thresholds=self.thresholds,
            knots=self.knots,
            bin_means=self.bin_means,
            prior_bin_probs=self.prior_bin_probs,
            dist_model=self.dist_model,
            ord_models=self.ord_models,
            event_models=self.event_models,
            logit_scale=float(getattr(self, "logit_scale", 1.0)),
            oof_store={},
        )
        return pickle.dumps(slim, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def from_bytes(data: bytes | None) -> "AbruptClassifierSuite | None":
        if not data:
            return None
        import io
        import ventflow.guidance.abrupt_classifier as _mod

        class _CompatUnpickler(pickle.Unpickler):
            def find_class(self, module: str, name: str):
                if module == "__main__" and hasattr(_mod, name):
                    return getattr(_mod, name)
                return super().find_class(module, name)

        suite = _CompatUnpickler(io.BytesIO(data)).load()
        # 구버전(commit 9ff5cb1) 피클에 새 필드가 없을 때 기본값 보완
        if not hasattr(suite, "dist_model"):
            suite.dist_model = None
        if not hasattr(suite, "ord_models"):
            suite.ord_models = []
        if not hasattr(suite, "logit_scale"):
            suite.logit_scale = 1.0
        return suite


def load_abrupt_Threads_or_artifact(path: str | Path) -> dict:
    """abrupt_classifier.pkl 파일을 __main__ 이름공간과 무관하게 안전하게 읽는다."""
    import io
    import ventflow.guidance.abrupt_classifier as _mod

    class _CompatUnpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str):
            if module == "__main__" and hasattr(_mod, name):
                return getattr(_mod, name)
            return super().find_class(module, name)

    with open(path, "rb") as fp:
        return _CompatUnpickler(io.BytesIO(fp.read())).load()


def sample_continuous_from_bins_torch(bin_probs, u, knots=KNOTS):
    """PyTorch 텐서 위에서 구간 확률 bin_probs [B, K+1]와 균일 난수 u [n, B]로 연속 급변 점수 s [n, B]를 역CDF 표집."""
    import torch

    bp = bin_probs.clamp(min=1e-6)
    bp = bp / bp.sum(dim=-1, keepdim=True)
    cdf = torch.cumsum(bp, dim=-1)
    cdf_pad = torch.cat([torch.zeros_like(cdf[:, :1]), cdf], dim=-1)
    kn = torch.as_tensor(knots, device=bp.device, dtype=bp.dtype)

    u_clamped = u.clamp(1e-6, 1.0 - 1e-6)
    ub = u_clamped.transpose(0, 1).contiguous()
    b = torch.searchsorted(cdf.contiguous(), ub, right=False).clamp(0, bp.shape[-1] - 1)
    lo_c = cdf_pad.gather(1, b)
    hi_c = cdf_pad.gather(1, b + 1)
    frac = ((ub - lo_c) / (hi_c - lo_c).clamp(min=1e-6)).clamp(0.0, 1.0)
    lo_k = kn[b]
    hi_k = kn[b + 1]
    s = lo_k + frac * (hi_k - lo_k)
    return s.transpose(0, 1).clamp(-3.0, 3.0)


def evaluate_suite(
    suite: AbruptClassifierSuite,
    asm,
    positions: np.ndarray,
    n_boot: int = 500,
    seed: int = 7,
    precomputed_X: np.ndarray | None = None,
    precomputed_s: np.ndarray | None = None,
    precomputed_ev: dict[str, np.ndarray] | None = None,
) -> dict:
    from sklearn.metrics import brier_score_loss, roc_auc_score

    X = precomputed_X if precomputed_X is not None else extract_matrix(
        asm, positions, include_context=suite.include_context, desc="검증 특성 추출"
    )
    pred = suite.predict_from_matrix(X)
    act = asm.cases.action.to_numpy()[positions].astype(int)
    s_true = (
        precomputed_s if precomputed_s is not None
        else np.array([asm.abrupt_score(int(p)) for p in tqdm(positions, desc="검증 실제 급변 점수", unit="사례", leave=True)], dtype=np.float64)
    )
    ev = precomputed_ev if precomputed_ev is not None else clinical_targets(asm, positions)
    rng = np.random.default_rng(seed)
    tau20, tau10 = suite.thresholds[IDX_TOP20], suite.thresholds[IDX_TOP10]

    abrupt_rows = []
    for a, name in ((0, "extubation"), (1, "maintain")):
        m = (act == a) & np.isfinite(s_true)
        if m.sum() < 10:
            continue
        y, mu, sd = s_true[m], pred["mu"][m], pred["sd"][m]
        p20, p10 = pred["p_top20"][m], pred["p_top10"][m]
        y20, y10 = (y > tau20).astype(int), (y > tau10).astype(int)
        sp = float(pd.Series(mu).rank().corr(pd.Series(y).rank()))
        nll = -float(suite.log_density(pred["bin_probs"][m], y).mean())
        nll0 = float(np.mean(0.5 * y**2 + 0.5 * np.log(2 * np.pi)))
        row = {
            "action": name,
            "cases": int(m.sum()),
            "spearman": round(sp, 3),
            "auroc_top20": round(float(roc_auc_score(y20, p20)), 3) if len(np.unique(y20)) == 2 else np.nan,
            "auroc_top10": round(float(roc_auc_score(y10, p10)), 3) if len(np.unique(y10)) == 2 else np.nan,
            "pred_top20_rate": round(float(p20.mean()), 3),
            "obs_top20_rate": round(float(y20.mean()), 3),
            "nll_dist_clf": round(nll, 4),
            "nll_null": round(nll0, 4),
            "sd_mu": round(float(mu.std()), 3),
            "mean_sigma": round(float(sd.mean()), 3),
        }
        if a == 0 and n_boot:
            boots = [
                float(pd.Series(mu[ii]).rank().corr(pd.Series(y[ii]).rank()))
                for ii in (rng.integers(0, len(y), len(y)) for _ in range(n_boot))
            ]
            row["spearman_lo"], row["spearman_hi"] = (round(float(v), 3) for v in np.nanquantile(boots, [0.025, 0.975]))
        abrupt_rows.append(row)

    event_rows = []
    for ev_name, only_ext in (("reintub", True), ("rescue", True), ("death24", False)):
        for a, name in ((0, "extubation"), (1, "maintain")):
            if only_ext and a == 1:
                continue
            m = (act == a) & np.isfinite(ev[ev_name])
            if m.sum() < 10:
                continue
            y = ev[ev_name][m].astype(int)
            p = pred[f"p_{ev_name}"][m]
            obs_r = float(y.mean())
            brier = float(brier_score_loss(y, p))
            brier0 = obs_r * (1.0 - obs_r)
            event_rows.append({
                "action": name,
                "event": ev_name,
                "cases": int(m.sum()),
                "events": int(y.sum()) if y.sum() >= 10 else "<10",
                "auroc": round(float(roc_auc_score(y, p)), 3) if len(np.unique(y)) == 2 else np.nan,
                "pred_rate": round(float(p.mean()), 4),
                "obs_rate": round(obs_r, 4) if y.sum() >= 10 else None,
                "brier": round(brier, 4),
                "brier_base": round(brier0, 4),
                "skill": round(1.0 - brier / brier0, 4) if brier0 > 0 else np.nan,
            })
    return {"abrupt": abrupt_rows, "events": event_rows}


def main(argv=None) -> int:
    from ventflow.features.abrupt import VARS as ABRUPT_VARS
    from ventflow.features.derived import DERIVED, derived_obs
    from ventflow.features.dataset import (
        CaseAssembler, build_target_obs, fit_abrupt_reference, fit_feature_space, sample_cases,
    )
    from ventflow.train import load_inputs

    ap = argparse.ArgumentParser(description="분포형 급변·악화 분류기 학습 및 검증")
    ap.add_argument("--run", default="abrupt_clf_v1")
    ap.add_argument("--abrupt-vars", default=None, help="급변 점수 변수(기본 hr,map,spo2,rr)")
    ap.add_argument("--train-k", type=int, default=8, help="분류기 학습에 쓸 환자별 유지 사례 수")
    ap.add_argument("--val-k", type=int, default=4, help="검증 표집 유지 사례 수(evaluate.py 기본값과 동일)")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--ablate-context", action="store_true", help="SOFA·삽관 맥락 제외 기준선과 함께 비교")
    ap.add_argument("--limit-patients", type=int, default=None)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--m1", default=str(PROJECT_ROOT / "data" / "m1"))
    ap.add_argument("--m2", default=str(PROJECT_ROOT / "data" / "m2"))
    args = ap.parse_args(argv)

    seed_everything(args.seed)
    ab_vars = tuple(v.strip() for v in args.abrupt_vars.split(",")) if args.abrupt_vars else ABRUPT_VARS
    t0 = time.time()
    log = lambda msg: print(f"[{time.time() - t0:5.1f}s] {msg}", flush=True)  # noqa: E731

    log("1/5 원자료(cases, obs, SOFA·삽관 맥락) 적재 중…")
    cases, hourly, stays, obs, fio2, vent, text = load_inputs(Path(args.m1), Path(args.m2), args.limit_patients, args.seed)
    log("  목표 변수·유도 지표(P/F, S/F, ROX, VE_corr, f/VT) 조립 중…")
    target_obs = build_target_obs(obs, fio2, vent, text)
    d_obs = derived_obs(obs, target_obs, DERIVED)
    obs = pd.concat([obs, d_obs], ignore_index=True)

    has_ctx = "sofa_total" in cases.columns
    train_stays = set(cases.loc[cases.split == "train", "stay_id"].tolist())
    log("2/5 특성 공간 정규화 및 CaseAssembler 인덱스 구성 중…")
    fs = fit_feature_space(obs, target_obs, hourly, cases, stays, train_stays, use_pre_context=has_ctx)
    asm = CaseAssembler(fs, obs, target_obs, hourly, cases, stays)

    log("3/5 급변 점수 기준(AbruptReference) 적합 중…")
    ref_pos = sample_cases(cases, "train", args.val_k, np.random.default_rng(args.seed + 7))
    ref = fit_abrupt_reference(asm, ref_pos, variables=ab_vars)
    fs.abrupt = ref.to_dict()
    asm.abrupt_ref = ref

    train_pos = sample_cases(cases, "train", args.train_k, np.random.default_rng(args.seed + 11))
    val_pos = sample_cases(cases, "val", args.val_k, np.random.default_rng(args.seed + 1))

    log(f"4/5 학습 사례({len(train_pos):,}개)·검증 사례({len(val_pos):,}개) 특성 행렬 및 라벨 준비 중…")
    X_tr = extract_matrix(asm, train_pos, include_context=has_ctx, desc="학습 특성 추출")
    s_tr = np.array([asm.abrupt_score(int(p)) for p in tqdm(train_pos, desc="학습 급변 라벨", unit="사례", leave=True)], dtype=np.float64)
    ev_tr = clinical_targets(asm, train_pos)

    X_va = extract_matrix(asm, val_pos, include_context=has_ctx, desc="검증 특성 추출")
    s_va = np.array([asm.abrupt_score(int(p)) for p in tqdm(val_pos, desc="검증 급변 라벨", unit="사례", leave=True)], dtype=np.float64)
    ev_va = clinical_targets(asm, val_pos)

    log("5/5 분포형 급변·악화 분류기 학습 및 검증 채점 중…")
    suite = AbruptClassifierSuite.fit(
        asm, train_pos, n_folds=args.folds, n_seeds=args.seeds, seed=args.seed,
        include_context=has_ctx, precomputed_X=X_tr, precomputed_s=s_tr, precomputed_ev=ev_tr,
        label="SOFA·삽관 포함 분류기",
    )
    val_res = evaluate_suite(
        suite, asm, val_pos, seed=args.seed,
        precomputed_X=X_va, precomputed_s=s_va, precomputed_ev=ev_va,
    )

    ablation = None
    if args.ablate_context and has_ctx:
        log("비교 실험: SOFA·삽관 맥락 열을 제외한 기준 분류기 학습 중(특성 재추출 없이 즉시 슬라이스)…")
        base_cols = non_context_column_indices()
        base_suite = AbruptClassifierSuite.fit(
            asm, train_pos, n_folds=args.folds, n_seeds=args.seeds, seed=args.seed,
            include_context=False, precomputed_X=X_tr[:, base_cols], precomputed_s=s_tr, precomputed_ev=ev_tr,
            label="맥락 제외 기준선",
        )
        ablation = evaluate_suite(
            base_suite, asm, val_pos, seed=args.seed,
            precomputed_X=X_va[:, base_cols], precomputed_s=s_va, precomputed_ev=ev_va,
        )

    out = PROJECT_ROOT / "outputs" / args.run
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "abrupt_classifier.pkl", "wb") as fp:
        pickle.dump({"suite_bytes": suite.to_bytes(), "abrupt_ref": ref.to_dict()}, fp)

    pd.DataFrame(val_res["abrupt"]).to_csv(out / "val_abrupt_metrics.csv", index=False)
    pd.DataFrame(val_res["events"]).to_csv(out / "val_event_metrics.csv", index=False)
    report = {
        "run": args.run,
        "include_sofa_and_intubation_context": has_ctx,
        "abrupt_vars": list(ab_vars),
        "train_cases": int(len(train_pos)),
        "val_cases": int(len(val_pos)),
        "seconds": round(time.time() - t0, 1),
        "val_abrupt": val_res["abrupt"],
        "val_events": val_res["events"],
        "ablation_without_context": ablation,
    }
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    pd.set_option("display.width", 220)
    print("\n[검증 분할 — 분포형 연속 급변 분류기 성능]")
    print(pd.DataFrame(val_res["abrupt"]).to_string(index=False))
    print("\n[검증 분할 — 발관 악화(재삽관·구조환기·사망) 분류기 성능]")
    print(pd.DataFrame(val_res["events"]).to_string(index=False))
    if ablation is not None:
        print("\n[비교: SOFA·삽관 맥락 제외 시 급변 분류기 성능]")
        print(pd.DataFrame(ablation["abrupt"]).to_string(index=False))
        print("\n[비교: SOFA·삽관 맥락 제외 시 악화 분류기 성능]")
        print(pd.DataFrame(ablation["events"]).to_string(index=False))
    log(f"완료! 저장: {out / 'abrupt_classifier.pkl'}, {out / 'report.json'}")
    return 0


if __name__ == "__main__":
    # __main__으로 실행할 때도 피클에 정식 모듈 경로(ventflow.guidance.abrupt_classifier)가 기록되게 한다
    from ventflow.guidance.abrupt_classifier import main as _entry_main

    raise SystemExit(_entry_main())
