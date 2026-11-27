"""7장 1차 지표(연속·순서형)와 마지막 값 유지 기준선.

실제 관측된 전략에서 실제 측정 시각의 값으로 채점한다. 원래 단위로 되돌린 값으로 계산하고,
사례 평균이 아니라 환자 평균으로 낸다(2.3). 시간대: 0–1, 0–6, 6–12, 12–24h.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BANDS = [("0-1h", 0, 1), ("0-6h", 0, 6), ("6-12h", 6, 12), ("12-24h", 12, 24)]
ORDINAL = {"rass", "gcs_motor", "support_state", "death"}
NOT_PHYSIO = {"support_state", "death"}  # 보고서의 "연속 생리값 12종"에서 빠지는 출력
MIN_CELL = 10
# 확률적 LOCF 기준선의 경과 시간 구간(h): 마지막 관측부터 질의 시각까지
GAP_EDGES = np.array([0.0, 1.0, 3.0, 6.0, 12.0, 24.0, 48.0, np.inf])
RESID_LEVELS = (np.arange(1, 100) - 0.5) / 99  # 잔차 분포를 99개 분위수(같은 가중치 표본)로 저장


def crps_samples(samples: np.ndarray, y: np.ndarray) -> np.ndarray:
    """표본 기반 CRPS. samples [n, Q], y [Q]. E|X − y| − ½E|X − X'|."""
    n = samples.shape[0]
    term1 = np.abs(samples - y[None, :]).mean(0)
    s = np.sort(samples, axis=0)
    w = (2 * np.arange(1, n + 1) - n - 1)[:, None]
    term2 = (w * s).sum(0) / (n * n)  # = ½E|X − X'|
    return term1 - term2


class ResidualLOCF:
    """확률적 LOCF 기준선: 마지막 값 + (변수 × 경과 시간 구간)별 경험적 잔차 분포.

    점예측인 LOCF는 CRPS가 MAE와 같아, 분포를 내는 어떤 모델이든 이기기 쉽다. 이 기준선은 학습 분할에서
    y − 마지막 값의 분포를 변수와 경과 시간(마지막 관측 → 질의 시각)별로 모아 둔 것으로, 이력의 다른 정보는
    쓰지 않는다. 모델이 이것보다 나으면 이득은 '분포를 낸다는 것'이 아니라 이력을 조건으로 쓴 데서 온다.
    """

    def __init__(self, quantiles: dict[tuple[str, int], np.ndarray]):
        self.quantiles = quantiles  # (변수, 구간 번호) → 잔차 분위수 [99]

    @staticmethod
    def gap_bin(gap: np.ndarray) -> np.ndarray:
        return np.clip(np.searchsorted(GAP_EDGES, gap, side="right") - 1, 0, len(GAP_EDGES) - 2)

    @classmethod
    def fit(cls, names: np.ndarray, y: np.ndarray, last: np.ndarray, gap: np.ndarray, min_n: int = 50) -> "ResidualLOCF":
        """names·y·last·gap: 학습 분할 질의(원래 단위). 표본이 min_n보다 적은 구간은 그 변수 전체 잔차를 쓴다."""
        ok = np.isfinite(last) & np.isfinite(y) & np.isfinite(gap)
        names, r, b = names[ok], (y - last)[ok], cls.gap_bin(gap[ok])
        qs = {}
        for v in np.unique(names):
            mv = names == v
            pooled = np.quantile(r[mv], RESID_LEVELS)
            for k in range(len(GAP_EDGES) - 1):
                m = mv & (b == k)
                qs[(str(v), k)] = np.quantile(r[m], RESID_LEVELS) if m.sum() >= min_n else pooled
        return cls(qs)

    def crps(self, names: np.ndarray, y: np.ndarray, last: np.ndarray, gap: np.ndarray) -> np.ndarray:
        """질의별 CRPS(마지막 값이 없거나 맞춘 변수가 아니면 NaN)."""
        out = np.full(len(y), np.nan)
        b = self.gap_bin(np.nan_to_num(gap, nan=0.0))
        has = np.isfinite(last)
        for v in np.unique(names[has]):
            for k in np.unique(b[has & (names == v)]):
                q = self.quantiles.get((str(v), int(k)))
                if q is None:
                    continue
                m = has & (names == v) & (b == k)
                out[m] = crps_samples(last[m][None, :] + q[:, None], y[m])
        return out

    def to_dict(self) -> dict:
        return {f"{v}|{k}": q.tolist() for (v, k), q in self.quantiles.items()}


def query_metrics(samples: np.ndarray, y: np.ndarray, last: np.ndarray,
                  lvr_crps: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """질의별 지표. samples [n, Q](원래 단위), y [Q], last [Q](없으면 NaN), lvr_crps [Q](확률적 LOCF의 CRPS)."""
    med = np.median(samples, axis=0)
    q10, q90 = np.quantile(samples, [0.1, 0.9], axis=0)
    return {
        "lvr_crps": np.full(len(y), np.nan) if lvr_crps is None else lvr_crps,
        "abs_err": np.abs(med - y),
        "bias": med - y,
        # 중앙값 기준 bias는 SpO₂처럼 한쪽이 막힌 비대칭 분포에서 보정이 맞아도 0이 아니다.
        # 평균 기준 bias와 실제 < 중앙값 비율(보정되면 0.5)을 함께 본다.
        "bias_mean": samples.mean(0) - y,
        "below_med": (y < med).astype(float),
        "crps": crps_samples(samples, y),
        "covered": ((y >= q10) & (y <= q90)).astype(float),
        "below_q10": (y < q10).astype(float),  # 아래 꼬리(보정되면 0.1)
        "above_q90": (y > q90).astype(float),  # 위 꼬리(보정되면 0.1)
        "exact": (np.round(med) == y).astype(float),
        "within1": (np.abs(np.round(med) - y) <= 1).astype(float),
        "lv_abs_err": np.abs(last - y),
        "lv_exact": (np.round(last) == y).astype(float),
    }


def _boot_weights(subjects: np.ndarray, n_boot: int, seed: int) -> tuple[dict, np.ndarray]:
    """환자 단위 cluster bootstrap 가중치. 반환: 환자 → 열 번호, W [n_boot, 환자 수](환자별 뽑힌 횟수).

    decision point는 한 환자에게서 시간마다 반복되므로 질의나 사례가 아니라 환자를 다시 뽑는다. 모든 변수·시간대가
    같은 W를 쓰므로 변수끼리 묶은 지표(기하평균)의 구간도 같은 재표집에서 낸다.
    """
    ids = np.unique(subjects)
    rng = np.random.default_rng(seed)
    W = rng.multinomial(len(ids), np.full(len(ids), 1.0 / len(ids)), size=n_boot).astype(float)
    return {s: i for i, s in enumerate(ids)}, W


def _ratio_draws(pm: pd.DataFrame, num: str, den: str, col: dict, W: np.ndarray) -> np.ndarray:
    """환자 평균 표 pm(index = 환자)에서 Σw·num / Σw·den의 bootstrap 표본 [n_boot]."""
    sub = pm[[num, den]].dropna()
    idx = np.array([col[s] for s in sub.index])
    w = W[:, idx]
    with np.errstate(invalid="ignore", divide="ignore"):
        return (w @ sub[num].to_numpy()) / (w @ sub[den].to_numpy())


def summarize(df: pd.DataFrame, n_boot: int = 0, seed: int = 0) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """질의별 표 → 변수 × 시간대 환자 평균. df: [subject_id, var, time, abs_err, ..., lv_abs_err, lvr_crps].

    기준선 비교는 마지막 값이 있는 질의에서만 한다(lv_*가 NaN이 아닌 질의). 비율은 환자 평균의 비다.
    crps_vs_lv: 점 LOCF(MAE) 대비, crps_vs_lvr: 확률적 LOCF(ResidualLOCF) 대비.
    n_boot > 0이면 두 비율에 환자 단위 bootstrap 95% 구간(_lo, _hi)을 붙이고, 연속 생리값(NOT_PHYSIO 제외)의
    시간대별 기하평균 표를 함께 반환한다: (표, 기하평균 표).
    """
    rows = []
    metrics = ["abs_err", "bias", "bias_mean", "below_med", "crps", "covered", "below_q10", "above_q90", "exact", "within1"]
    if "lvr_crps" not in df:
        df = df.assign(lvr_crps=np.nan)
    col, W = _boot_weights(df.subject_id.to_numpy(), n_boot, seed) if n_boot > 0 else ({}, None)
    draws: dict[tuple[str, str, str], np.ndarray] = {}  # (기준선, 변수, 시간대) → bootstrap 비율
    point: dict[tuple[str, str, str], float] = {}
    for var, g in df.groupby("var"):
        for band, lo, hi in BANDS:
            b = g[(g.time > lo) & (g.time <= hi)]
            comp = b[b.lv_abs_err.notna()]
            n_pt = comp.subject_id.nunique()
            if n_pt < MIN_CELL:
                rows.append({"var": var, "band": band, "patients": f"<{MIN_CELL}"})
                continue
            pmt = comp.groupby("subject_id")[metrics + ["lv_abs_err", "lv_exact", "lvr_crps"]].mean()
            pm = pmt.mean()
            row = {"var": var, "band": band, "patients": int(n_pt), "queries": int(len(comp)),
                   "lv_available": round(len(comp) / max(len(b), 1), 3)}
            row.update({k: round(float(pm[k]), 4) for k in ("abs_err", "bias", "bias_mean", "below_med", "crps", "covered",
                                                             "below_q10", "above_q90")})
            row["lv_abs_err"] = round(float(pm["lv_abs_err"]), 4)  # 점예측의 CRPS는 MAE와 같다
            row["lvr_crps"] = round(float(pm["lvr_crps"]), 4) if np.isfinite(pm["lvr_crps"]) else None
            if var in ORDINAL:
                row.update(exact=round(float(pm["exact"]), 4), within1=round(float(pm["within1"]), 4),
                           lv_exact=round(float(pm["lv_exact"]), 4))
            for name, den in (("crps_vs_lv", "lv_abs_err"), ("crps_vs_lvr", "lvr_crps")):
                ok = np.isfinite(pm[den]) and pm[den] > 0
                row[name] = round(float(pm["crps"] / pm[den]), 3) if ok else None
                if ok:
                    point[(name, var, band)] = float(pm["crps"] / pm[den])
                if ok and W is not None:
                    d = _ratio_draws(pmt, "crps", den, col, W)
                    draws[(name, var, band)] = d
                    row[f"{name}_lo"], row[f"{name}_hi"] = (round(float(x), 3) for x in np.nanquantile(d, [0.025, 0.975]))
            rows.append(row)
    table = pd.DataFrame(rows)
    if W is None:
        return table
    geo = []
    for name in ("crps_vs_lv", "crps_vs_lvr"):
        for band in [b for b, _, _ in BANDS] + ["all"]:
            keys = [k for k in point if k[0] == name and k[1] not in NOT_PHYSIO and (band == "all" or k[2] == band)]
            if not keys:
                continue
            gp = float(np.exp(np.mean([np.log(point[k]) for k in keys])))
            gd = np.exp(np.mean(np.log(np.stack([draws[k] for k in keys])), axis=0))
            lo_, hi_ = np.nanquantile(gd, [0.025, 0.975])
            geo.append({"baseline": name, "band": band, "cells": len(keys), "vars": len({k[1] for k in keys}),
                        "geomean": round(gp, 3), "lo": round(float(lo_), 3), "hi": round(float(hi_), 3)})
    return table, pd.DataFrame(geo)
