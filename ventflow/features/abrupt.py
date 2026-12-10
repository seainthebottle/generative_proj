"""급변 점수: t₀ 전후 HR, MAP, SpO₂, RR, 체온의 평균과 변동(편차)이 얼마나 급격히 바뀌었는가.

실제 경과와 생성 경과에 똑같이 적용한다. 기본 정의(2026-12-10 개정): 변수 HR·MAP·SpO₂·RR·체온, 전후 6시간(12시간은 검증에서 구분력·예측력이 떨어져 되돌림).
급변 점수는 발관·유지 구분이 아니라 생리 지표의 급변을 재는 것이라 임상 조기경보(NEWS2)처럼 체온을 넣는다.
산소화를 S/F로 바꾼 정의(VARS의 spo2 → sf)도 시험했으나 쓰지 않는다: 인공호흡 중 FiO₂가 거의 고정이라 유지 기준
척도가 작은데, 발관 때 FiO₂가 장비 설정에서 비강 캐뉼라 추정값으로 바뀌어 S/F가 기계적으로 뛴다(발관 |z| 중앙값
9.4 대 SpO₂ 1.1, 발관 급변 비율 27% 대 11%). S/F 계산(DERIVED, sf_series)은 비교용으로 남긴다.
이전 정의(2026-11-25, v7·보고서 B.2)는 HR·MAP·SpO₂·RR이었다.
처음 정의(A_physio, v6)는 HR·MAP·SpO₂, 전후 6시간이었다. 기준(AbruptReference)이 자기 변수와 구간을 함께
저장하므로 예전 체크포인트는 그 정의 그대로 쓴다.

1. 변수마다 이전 구간 [t₀ − W, t₀](t₀까지 저장된 값)과 이후 구간 (t₀, t₀ + W]을 비교한다(W = 6h).
   - 평균 변화 Δμ = 이후 평균 − 이전 평균
   - 변동 변화 r = log((이후 SD + ε) / (이전 SD + ε)). SD는 구간 측정이 3개 이상일 때만.
   RR의 이전 값은 인공호흡 중 기록(설정 호흡수 영향)이라 발관 때 측정 상황 전환이 섞이지만 연구자 판단으로 넣는다.
   체온은 6시간 구간 측정이 3개 미만인 경우가 많아 그때는 변동 변화 r이 NaN이고 평균 변화 Δμ만 들어간다.
   (비교용) S/F = SpO₂ / FiO₂: SpO₂ 측정마다 직전 FIO2_GAP_H시간 안 FiO₂(환산값, 기록 간격이 보통 4시간)를 붙이고,
   SpO₂ > 97%는 뺀다(산소 해리 곡선이 평탄해 S/F가 FiO₂만 반영). 짝은 t₀ 같은 쪽 안에서만 찾는다(이력의 SpO₂는
   이력의 FiO₂, 이후의 SpO₂는 이후의 FiO₂). 발관 때 산소 기구가 바뀌어 t₀ 전 FiO₂는 이후에 맞지 않기 때문이다.
   생성 경과는 격자 시각마다 생성한 SpO₂ / FiO₂(같은 규칙으로 SpO₂ > 97% 제외). PaO₂는 드물어 쓰지 않는다.
2. 각 특성을 유지 사례(평탄한 경과의 기준, 학습 분할)의 분포로 표준화한다: z = (값 − 중앙값) / (MAD × 1.4826).
3. 급변 정도 A = √(평균 z²)(잴 수 있는 특성들). 방향은 보지 않는다(변화의 크기).
4. 모델 조건으로 쓰는 점수 s = Φ⁻¹(A의 같은 전략 학습 분할 사례들 사이 백분위), [−3, 3]. A는 꼬리가 길어 그대로
   넣기 어렵기 때문이다. 전략도 조건으로 들어가므로 같은 전략 안의 상대 위치로 충분하다.
잴 수 있는 특성이 없으면 s는 모름(NaN).

처음 정의의 검증 결과(학습 분할): 발관 사례 중 유지 95백분위를 넘는 비율 11%(유지는 5%), 99백분위 6.9 대 3.3.
이력만으로 예측: 검증 분할 순위 상관 0.37, AUROC 0.71(상위 20%). 개정 정의는 evaluation/abrupt.py로 다시 확인한다.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from statistics import NormalDist

import numpy as np

VARS = ("hr", "map", "spo2", "rr", "temperature")
LEGACY_VARS = ("hr", "map", "spo2")  # 처음 정의(v6). 변수 목록이 없는 기준은 이것
EPS = {"hr": 1.0, "map": 1.0, "spo2": 0.5, "rr": 1.0, "temperature": 0.1, "sf": 5.0}  # 체온 °C
# 유도 변수 → 재료 출력 변수. 재료로 계산하고, 급변 점수에는 유도 변수만 들어간다
DERIVED = {"sf": ("spo2", "fio2")}
SF_SPO2_MAX = 97.0
FIO2_GAP_H = 6.0  # FiO₂ 기록 간격의 약 95백분위
WINDOW_H = 6
MIN_SD_N = 3
NQ = 201
S_CLIP = 3.0
MIN_N = 10
_P = np.linspace(0.0, 100.0, NQ)
_INV = np.vectorize(NormalDist().inv_cdf)
N_FEAT = 2 * len(VARS)  # 기본 정의의 특성 수 [변수별 Δμ..., 변수별 r...]


def base_vars(variables) -> tuple:
    """급변 변수 → 관측·생성에서 가져올 출력 변수(유도 변수는 재료로 바꿈)."""
    out = []
    for v in variables:
        for b in DERIVED.get(v, (v,)):
            if b not in out:
                out.append(b)
    return tuple(out)


def sf_series(spo2, fio2, gap: float = FIO2_GAP_H) -> tuple[np.ndarray, np.ndarray]:
    """(시각, SpO₂), (시각, FiO₂) → (시각, S/F). SpO₂마다 직전(같은 시각 포함) gap시간 안 FiO₂, SpO₂ > 97%는 뺀다."""
    ts, xs = (np.asarray(a, float) for a in spo2)
    if fio2 is None or not len(fio2[0]) or not len(ts):
        return np.array([]), np.array([])
    tf, xf = (np.asarray(a, float) for a in fio2)
    o = np.argsort(tf, kind="stable")
    tf, xf = tf[o], xf[o]
    i = np.searchsorted(tf, ts, side="right") - 1
    j = np.clip(i, 0, None)
    ok = (i >= 0) & (ts - tf[j] <= gap) & (xs <= SF_SPO2_MAX) & (xf[j] > 0)
    return ts[ok], xs[ok] / xf[j][ok]


def add_derived(obs: dict, variables=VARS) -> dict:
    """{변수: (시각, 값)}에 유도 변수(S/F)를 더한다. 이미 있으면 그대로. t₀ 한쪽(이력 또는 이후)의 관측만 넘긴다."""
    if "sf" in variables and "sf" not in obs and "spo2" in obs:
        t, x = sf_series(obs["spo2"], obs.get("fio2"))
        if len(t):
            obs = {**obs, "sf": (t, x)}
    return obs


def derive_grid(grid: dict, variables=VARS) -> dict:
    """격자 {변수: [n, T]}에 유도 변수를 더한다. S/F는 SpO₂ > 97%인 칸을 NaN으로."""
    if "sf" in variables and "sf" not in grid and "spo2" in grid and "fio2" in grid:
        sp, fi = np.asarray(grid["spo2"], float), np.asarray(grid["fio2"], float)
        with np.errstate(invalid="ignore", divide="ignore"):
            grid = {**grid, "sf": np.where((sp <= SF_SPO2_MAX) & (fi > 0), sp / fi, np.nan)}
    return grid


def window_stats(times, values, lo: float, hi: float, left_closed: bool) -> tuple[float, float]:
    """구간 측정의 평균과 SD(측정 3개 이상일 때). 측정이 없으면 (NaN, NaN)."""
    t, v = np.asarray(times, float), np.asarray(values, float)
    m = ((t >= lo) if left_closed else (t > lo)) & (t <= hi)
    n = int(m.sum())
    if not n:
        return np.nan, np.nan
    return float(v[m].mean()), (float(v[m].std(ddof=1)) if n >= MIN_SD_N else np.nan)


def pre_stats(history: dict, window: float = WINDOW_H, variables=VARS) -> np.ndarray:
    """{변수: (시각, 값)}(t ≤ 0) → [V, 2] 이전 구간 평균·SD. 유도 변수는 재료로 계산한다."""
    history = add_derived(history, variables)
    return np.array([window_stats(*history[v], -window, 0.0, True) if v in history else (np.nan, np.nan)
                     for v in variables]).reshape(len(variables), 2)


def _features(pre: np.ndarray, mu1: np.ndarray, sd1: np.ndarray, variables=VARS) -> np.ndarray:
    """pre [V, 2], 이후 평균·SD [..., V] → [..., 2V] (Δμ, r)."""
    eps = np.array([EPS[v] for v in variables])
    dmu = mu1 - pre[:, 0]
    with np.errstate(invalid="ignore"):
        lsr = np.log((sd1 + eps) / (pre[:, 1] + eps))
    return np.concatenate([dmu, lsr], axis=-1)


def features_real(history: dict, future: dict, window: float = WINDOW_H, variables=VARS) -> np.ndarray:
    """실제 경과 → [2V]. history는 t₀ 이전, future는 t₀ 이후 관측만(유도 변수 짝도 각자 안에서)."""
    future = add_derived(future, variables)
    post = np.array([window_stats(*future[v], 0.0, window, False) if v in future else (np.nan, np.nan)
                     for v in variables]).reshape(len(variables), 2)
    return _features(pre_stats(history, window, variables), post[:, 0], post[:, 1], variables)


def features_grid(pre: np.ndarray, grid: dict, hours: int = WINDOW_H, variables=VARS) -> np.ndarray:
    """생성 경과: 이전 구간 통계 [V, 2]와 {변수: [n, ≥hours] 1..hours시 격자 값} → [n, 2V].
    grid에는 base_vars(variables)의 출력 변수를 넣는다(유도 변수는 여기서 계산)."""
    grid = derive_grid(grid, variables)
    n = len(next(iter(grid.values())))
    mu1 = np.full((n, len(variables)), np.nan)
    sd1 = np.full((n, len(variables)), np.nan)
    for j, v in enumerate(variables):
        if v in grid:
            x = np.asarray(grid[v], float)[:, :hours]
            ok = np.isfinite(x).sum(1)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # 사망 뒤 등 값이 없는 표본
                mu1[:, j] = np.where(ok > 0, np.nanmean(x, axis=1), np.nan)
                sd1[:, j] = np.where(ok >= MIN_SD_N, np.nanstd(x, axis=1, ddof=1), np.nan)
    return _features(pre, mu1, sd1, variables)


def _pct(x: np.ndarray, q: np.ndarray) -> np.ndarray:
    """분위수 격자 q(NQ점)에서 x의 백분위(0–100). x가 격자의 같은 값 여러 개와 같으면 그 분위들의 가운데."""
    x = np.asarray(x, float)
    lin = np.interp(x, q, _P, left=0.0, right=100.0)
    lo, hi = np.searchsorted(q, x, "left"), np.searchsorted(q, x, "right")
    mid = (_P[np.clip(lo, 0, NQ - 1)] + _P[np.clip(hi - 1, 0, NQ - 1)]) / 2
    return np.where(np.isfinite(x), np.where(hi > lo, mid, lin), np.nan)


@dataclass
class AbruptReference:
    """vars·hours: 정의(변수, 전후 구간 길이). center·scale: [2V](유지 사례 기준 표준화),
    score_q[a]: [NQ](전략 a 학습 분할 사례의 A 분위수)."""

    hours: int = WINDOW_H
    center: np.ndarray = field(default_factory=lambda: np.full(N_FEAT, np.nan))
    scale: np.ndarray = field(default_factory=lambda: np.full(N_FEAT, np.nan))
    score_q: dict = field(default_factory=dict)
    vars: tuple = VARS

    @classmethod
    def fit(cls, by_strategy: dict, hours: int = WINDOW_H, variables=VARS) -> "AbruptReference":
        """by_strategy: {전략: [N, 2V] 학습 분할 특성}. 표준화는 유지(1) 사례로, 점수 분위수는 전략별로."""
        nf = 2 * len(variables)
        ref = cls(hours=hours, center=np.full(nf, np.nan), scale=np.full(nf, np.nan), vars=tuple(variables))
        base = by_strategy.get(1, next(iter(by_strategy.values())))
        for k in range(nf):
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
        return {"definition": "physio_mean_sd", "hours": self.hours, "vars": list(self.vars),
                "center": np.asarray(self.center, float).tolist(), "scale": np.asarray(self.scale, float).tolist(),
                "score_q": {str(a): np.asarray(q, float).tolist() for a, q in self.score_q.items()}}

    @classmethod
    def from_dict(cls, d: dict | None) -> "AbruptReference | None":
        if not d:
            return None
        if d.get("definition") != "physio_mean_sd":
            raise ValueError("예전 정의의 급변 점수 기준입니다(features/abrupt.py가 바뀌었음). 모델을 다시 학습하세요.")
        return cls(hours=int(d["hours"]), center=np.asarray(d["center"], float), scale=np.asarray(d["scale"], float),
                   score_q={int(a): np.asarray(q, float) for a, q in d["score_q"].items()},
                   vars=tuple(d.get("vars") or LEGACY_VARS))
