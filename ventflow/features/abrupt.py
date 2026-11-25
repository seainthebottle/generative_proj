"""급변 점수: t₀ 전후 생리 지표(HR, MAP, SpO₂)의 평균과 변동(편차)이 얼마나 급격히 바뀌었는가.

검증(evaluation/abrupt.py, 2026-11-25)에서 고른 정의(A_physio)다. 실제 경과와 생성 경과에 똑같이 적용한다.

1. 변수(HR, MAP, SpO₂)마다 이전 구간 [t₀ − 6h, t₀](t₀까지 저장된 값)과 이후 구간 (t₀, t₀ + 6h]을 비교한다.
   - 평균 변화 Δμ = 이후 평균 − 이전 평균
   - 변동 변화 r = log((이후 SD + ε) / (이전 SD + ε)). SD는 구간 측정이 3개 이상일 때만.
   RR·FiO₂·PaO₂는 쓰지 않는다(이전 값이 기계 기록·설정 아래 값이라 발관 때 측정 방식 전환이 섞인다).
2. 각 특성을 유지 사례(평탄한 경과의 기준, 학습 분할)의 분포로 표준화한다: z = (값 − 중앙값) / (MAD × 1.4826).
3. 급변 정도 A = √(평균 z²)(잴 수 있는 특성들). 방향은 보지 않는다(변화의 크기).
4. 모델 조건으로 쓰는 점수 s = Φ⁻¹(A의 같은 전략 학습 분할 사례들 사이 백분위), [−3, 3]. A는 꼬리가 길어 그대로
   넣기 어렵기 때문이다. 전략도 조건으로 들어가므로 같은 전략 안의 상대 위치로 충분하다.
잴 수 있는 특성이 없으면 s는 모름(NaN).

검증 결과(학습 분할): 발관 사례 중 유지 95백분위를 넘는 비율 11%(유지는 5%), 99백분위 6.9 대 3.3(긴 꼬리).
이력만으로 예측: 검증 분할 순위 상관 0.37, AUROC 0.71(상위 20%).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from statistics import NormalDist

import numpy as np

VARS = ("hr", "map", "spo2")
EPS = {"hr": 1.0, "map": 1.0, "spo2": 0.5}
WINDOW_H = 6
MIN_SD_N = 3
NQ = 201
S_CLIP = 3.0
MIN_N = 10
_P = np.linspace(0.0, 100.0, NQ)
_INV = np.vectorize(NormalDist().inv_cdf)
N_FEAT = 2 * len(VARS)  # [변수별 Δμ..., 변수별 r...]


def window_stats(times, values, lo: float, hi: float, left_closed: bool) -> tuple[float, float]:
    """구간 측정의 평균과 SD(측정 3개 이상일 때). 측정이 없으면 (NaN, NaN)."""
    t, v = np.asarray(times, float), np.asarray(values, float)
    m = ((t >= lo) if left_closed else (t > lo)) & (t <= hi)
    n = int(m.sum())
    if not n:
        return np.nan, np.nan
    return float(v[m].mean()), (float(v[m].std(ddof=1)) if n >= MIN_SD_N else np.nan)


def pre_stats(history: dict, window: float = WINDOW_H) -> np.ndarray:
    """{변수: (시각, 값)}(t ≤ 0) → [V, 2] 이전 구간 평균·SD."""
    return np.array([window_stats(*history[v], -window, 0.0, True) if v in history else (np.nan, np.nan) for v in VARS])


def _features(pre: np.ndarray, mu1: np.ndarray, sd1: np.ndarray) -> np.ndarray:
    """pre [V, 2], 이후 평균·SD [..., V] → [..., 2V] (Δμ, r)."""
    eps = np.array([EPS[v] for v in VARS])
    dmu = mu1 - pre[:, 0]
    with np.errstate(invalid="ignore"):
        lsr = np.log((sd1 + eps) / (pre[:, 1] + eps))
    return np.concatenate([dmu, lsr], axis=-1)


def features_real(history: dict, future: dict, window: float = WINDOW_H) -> np.ndarray:
    """실제 경과 → [2V]."""
    post = np.array([window_stats(*future[v], 0.0, window, False) if v in future else (np.nan, np.nan) for v in VARS])
    return _features(pre_stats(history, window), post[:, 0], post[:, 1])


def features_grid(pre: np.ndarray, grid: dict, hours: int = WINDOW_H) -> np.ndarray:
    """생성 경과: 이전 구간 통계 [V, 2]와 {변수: [n, ≥hours] 1..hours시 격자 값} → [n, 2V]."""
    n = len(next(iter(grid.values())))
    mu1 = np.full((n, len(VARS)), np.nan)
    sd1 = np.full((n, len(VARS)), np.nan)
    for j, v in enumerate(VARS):
        if v in grid:
            x = np.asarray(grid[v], float)[:, :hours]
            ok = np.isfinite(x).sum(1)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # 사망 뒤 등 값이 없는 표본
                mu1[:, j] = np.where(ok > 0, np.nanmean(x, axis=1), np.nan)
                sd1[:, j] = np.where(ok >= MIN_SD_N, np.nanstd(x, axis=1, ddof=1), np.nan)
    return _features(pre, mu1, sd1)


def _pct(x: np.ndarray, q: np.ndarray) -> np.ndarray:
    """분위수 격자 q(NQ점)에서 x의 백분위(0–100). x가 격자의 같은 값 여러 개와 같으면 그 분위들의 가운데."""
    x = np.asarray(x, float)
    lin = np.interp(x, q, _P, left=0.0, right=100.0)
    lo, hi = np.searchsorted(q, x, "left"), np.searchsorted(q, x, "right")
    mid = (_P[np.clip(lo, 0, NQ - 1)] + _P[np.clip(hi - 1, 0, NQ - 1)]) / 2
    return np.where(np.isfinite(x), np.where(hi > lo, mid, lin), np.nan)


@dataclass
class AbruptReference:
    """center·scale: [2V](유지 사례 기준 표준화), score_q[a]: [NQ](전략 a 학습 분할 사례의 A 분위수)."""

    hours: int = WINDOW_H
    center: np.ndarray = field(default_factory=lambda: np.full(N_FEAT, np.nan))
    scale: np.ndarray = field(default_factory=lambda: np.full(N_FEAT, np.nan))
    score_q: dict = field(default_factory=dict)

    @classmethod
    def fit(cls, by_strategy: dict, hours: int = WINDOW_H) -> "AbruptReference":
        """by_strategy: {전략: [N, 2V] 학습 분할 특성}. 표준화는 유지(1) 사례로, 점수 분위수는 전략별로."""
        ref = cls(hours=hours)
        base = by_strategy.get(1, next(iter(by_strategy.values())))
        for k in range(N_FEAT):
            x = base[:, k]
            x = x[np.isfinite(x)]
            if len(x) < MIN_N:
                continue
            med = float(np.median(x))
            s = 1.4826 * float(np.median(np.abs(x - med)))
            if s <= 0:
                q1, q3 = np.percentile(x, [25, 75])
                s = (q3 - q1) / 1.349
            if s > 0:
                ref.center[k], ref.scale[k] = med, s
        for a, F in by_strategy.items():
            A = ref.magnitude(F)
            A = A[np.isfinite(A)]
            ref.score_q[int(a)] = np.percentile(A, _P) if len(A) >= MIN_N else np.full(NQ, np.nan)
        return ref

    def magnitude(self, F: np.ndarray) -> np.ndarray:
        """[N, 2V] → 급변 정도 A [N] = √(평균 z²). 잴 수 있는 특성이 없으면 NaN."""
        Z = (np.asarray(F, float) - self.center) / self.scale
        ok = np.isfinite(Z).any(axis=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # 잴 수 있는 특성이 없는 사례(아래에서 NaN)
            m = np.nanmean(np.where(np.isfinite(Z), Z ** 2, np.nan), axis=1)
        return np.where(ok, np.sqrt(m), np.nan)

    def score(self, F: np.ndarray, strategy: int) -> np.ndarray:
        """[N, 2V] 특성 → 급변 점수 s [N](같은 전략 안의 정규 점수, 모르면 NaN)."""
        a = int(strategy)
        if a not in self.score_q:
            return np.full(len(F), np.nan)
        p = _pct(self.magnitude(F), self.score_q[a]) / 100.0
        p = np.clip(p, 0.5 / 1000, 1 - 0.5 / 1000)
        s = np.where(np.isfinite(p), _INV(np.nan_to_num(p, nan=0.5)), np.nan)
        return np.clip(s, -S_CLIP, S_CLIP)

    def to_dict(self) -> dict:
        return {"definition": "physio_mean_sd", "hours": self.hours, "vars": list(VARS),
                "center": np.asarray(self.center, float).tolist(), "scale": np.asarray(self.scale, float).tolist(),
                "score_q": {str(a): np.asarray(q, float).tolist() for a, q in self.score_q.items()}}

    @classmethod
    def from_dict(cls, d: dict | None) -> "AbruptReference | None":
        if not d:
            return None
        if d.get("definition") != "physio_mean_sd":
            raise ValueError("예전 정의의 급변 점수 기준입니다(features/abrupt.py가 바뀌었음). 모델을 다시 학습하세요.")
        return cls(hours=int(d["hours"]), center=np.asarray(d["center"], float), scale=np.asarray(d["scale"], float),
                   score_q={int(a): np.asarray(q, float) for a, q in d["score_q"].items()})
