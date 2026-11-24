"""7장 1차 지표(연속·순서형)와 마지막 값 유지 기준선.

실제 관측된 전략에서 실제 측정 시각의 값으로 채점한다. 원래 단위로 되돌린 값으로 계산하고,
사례 평균이 아니라 환자 평균으로 낸다(2.3). 시간대: 0–1, 0–6, 6–12, 12–24h.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BANDS = [("0-1h", 0, 1), ("0-6h", 0, 6), ("6-12h", 6, 12), ("12-24h", 12, 24)]
ORDINAL = {"rass", "gcs_motor", "support_state", "death"}
MIN_CELL = 10


def crps_samples(samples: np.ndarray, y: np.ndarray) -> np.ndarray:
    """표본 기반 CRPS. samples [n, Q], y [Q]. E|X − y| − ½E|X − X'|."""
    n = samples.shape[0]
    term1 = np.abs(samples - y[None, :]).mean(0)
    s = np.sort(samples, axis=0)
    w = (2 * np.arange(1, n + 1) - n - 1)[:, None]
    term2 = (w * s).sum(0) / (n * n)  # = ½E|X − X'|
    return term1 - term2


def query_metrics(samples: np.ndarray, y: np.ndarray, last: np.ndarray) -> dict[str, np.ndarray]:
    """질의별 지표. samples [n, Q](원래 단위), y [Q], last [Q](없으면 NaN)."""
    med = np.median(samples, axis=0)
    q10, q90 = np.quantile(samples, [0.1, 0.9], axis=0)
    return {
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


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """질의별 표 → 변수 × 시간대 환자 평균. df: [subject_id, var, time, abs_err, ..., lv_abs_err].

    기준선 비교는 마지막 값이 있는 질의에서만 한다(lv_*가 NaN이 아닌 질의).
    """
    rows = []
    metrics = ["abs_err", "bias", "bias_mean", "below_med", "crps", "covered", "below_q10", "above_q90", "exact", "within1"]
    for var, g in df.groupby("var"):
        for band, lo, hi in BANDS:
            b = g[(g.time > lo) & (g.time <= hi)]
            comp = b[b.lv_abs_err.notna()]
            n_pt = comp.subject_id.nunique()
            if n_pt < MIN_CELL:
                rows.append({"var": var, "band": band, "patients": f"<{MIN_CELL}"})
                continue
            pm = comp.groupby("subject_id")[metrics + ["lv_abs_err", "lv_exact"]].mean().mean()
            row = {"var": var, "band": band, "patients": int(n_pt), "queries": int(len(comp)),
                   "lv_available": round(len(comp) / max(len(b), 1), 3)}
            row.update({k: round(float(pm[k]), 4) for k in ("abs_err", "bias", "bias_mean", "below_med", "crps", "covered",
                                                             "below_q10", "above_q90")})
            row["lv_abs_err"] = round(float(pm["lv_abs_err"]), 4)  # 점예측의 CRPS는 MAE와 같다
            if var in ORDINAL:
                row.update(exact=round(float(pm["exact"]), 4), within1=round(float(pm["within1"]), 4),
                           lv_exact=round(float(pm["lv_exact"]), 4))
            row["crps_vs_lv"] = round(float(pm["crps"] / pm["lv_abs_err"]), 3) if pm["lv_abs_err"] > 0 else None
            rows.append(row)
    return pd.DataFrame(rows)
