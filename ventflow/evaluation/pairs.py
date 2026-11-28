"""생성 표본의 시간·변수 간 결합 구조 진단(관측 대 생성).

값 하나하나의 분포(CRPS, bias, 분위수 보정)가 맞아도, 표본이 시간마다 따로 흔들리면 "2시간 연속" 기준
(빈호흡, SpO₂ 저산소)이나 "같은 검체 두 값 동시" 기준(고탄산성)의 event가 모자라거나 남는다(fm_plan.md).
여기서는 사례의 관측에서 짝을 만들고, 생성 표본의 같은 사례·같은 시간 짝과 비교한다.

- lag1: 같은 변수의 시간 중앙값이 연속 두 시간(h, h+1)에 모두 관측된 짝. 상관, 변화량 y_{h+1} − y_h의 SD,
  꼬리 지속(두 시간 모두 임계값을 넘는 비율 / 첫 시간이 넘는 비율)을 본다.
- cross: 같은 시간(h)에 두 변수가 모두 관측된 짝. 상관과 (정의된 경우) 동시 조건 비율을 본다.

짝은 관측된 사례·시간에서만 만들고, 생성은 같은 사례·시간의 표본 n개를 각각 1/n 가중으로 넣는다. 모델이
보정되어 있으면 (사례·시간을 모은) 짝의 분포가 관측과 같아야 하므로, 상관·변화량 SD·지속 비율이 관측과 같아야 한다.
사례 사이의 차이도 함께 섞인 pooled 통계라서 "조건부 상관" 자체는 아니지만, 관측과 생성을 같은 방식으로 모으므로
비교는 공정하다. 시간 구간은 event와 같이 (h−1, h]를 정각 h로 묶은 중앙값이다(events.hourly).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .events import HOURS, hourly

# 꼬리 지속을 볼 임계값(event 기준과 같은 값, HR·MAP은 참고용)
TAILS = {"rr": (">", 35.0), "spo2": ("<", 90.0), "hr": (">", 120.0), "map": ("<", 65.0)}
LAG_VARS = ("hr", "map", "rr", "spo2", "temperature", "ph", "paco2", "pao2", "lactate")
# (a, b, a 조건, b 조건). 조건이 있으면 동시 만족 비율을 함께 낸다(ph·paco2 = 고탄산성 기준)
CROSS_PAIRS = (
    ("ph", "paco2", ("<", 7.35), (">", 45.0)),
    ("ph", "lactate", None, None),
    ("paco2", "pao2", None, None),
    ("hr", "map", None, None),
    ("hr", "rr", None, None),
    ("rr", "spo2", None, None),
)
MIN_PAIRS = 30
# 통계 배열 칸: 가중치 합, Σx, Σy, Σx², Σy², Σxy, Σ(동시 조건), Σ(첫 값 조건)
_W, _SX, _SY, _SXX, _SYY, _SXY, _SJ, _SM = range(8)


def _cond(x: np.ndarray, c) -> np.ndarray:
    op, thr = c
    return x > thr if op == ">" else x < thr


def _stats(x: np.ndarray, y: np.ndarray, w: np.ndarray, ca=None, cb=None) -> np.ndarray:
    """가중 짝 (x, y, w)의 충분 통계 [8]."""
    s = np.zeros(8)
    if not len(x):
        return s
    s[_W], s[_SX], s[_SY] = w.sum(), (w * x).sum(), (w * y).sum()
    s[_SXX], s[_SYY], s[_SXY] = (w * x * x).sum(), (w * y * y).sum(), (w * x * y).sum()
    if ca is not None:
        a = _cond(x, ca)
        s[_SM] = (w * a).sum()
        s[_SJ] = (w * (a & _cond(y, cb))).sum()
    return s


def _specs(names: set[str]) -> list[tuple[str, str, str, str, object, object]]:
    """(kind, 이름, a, b, a 조건, b 조건). 출력 변수에 없는 짝은 뺀다."""
    out = [("lag1", v, v, v, TAILS.get(v), TAILS.get(v)) for v in LAG_VARS if v in names]
    out += [("cross", f"{a}-{b}", a, b, ca, cb) for a, b, ca, cb in CROSS_PAIRS if a in names and b in names]
    return out


def case_pairs(g: dict, o: dict) -> dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]:
    """사례 하나의 짝 통계. g: 생성(evaluate._generated, keep [n, Q] 원래 단위), o: 관측(evaluate._observed).
    반환: (kind, 이름) → (관측 통계 [8], 생성 통계 [8]). 관측 짝이 없는 항목은 뺀다."""
    names = set(map(str, o["names"])) & set(map(str, g["names"]))
    obs_h, gen_h = {}, {}

    def get(v):
        if v not in obs_h:
            obs_h[v] = hourly(o["t"], o["names"], o["raw"][None, :], v, how="median")[0, 1:]  # [24]
            gen_h[v] = hourly(g["t"], g["names"], g["keep"], v, how="median")[:, 1:]  # [n, 24]
        return obs_h[v], gen_h[v]

    out = {}
    for kind, label, a, b, ca, cb in _specs(names):
        oa, ga = get(a)
        ob, gb = get(b)
        if kind == "lag1":
            ia, ib = np.arange(HOURS - 1), np.arange(1, HOURS)
        else:
            ia = ib = np.arange(HOURS)
        hit = np.isfinite(oa[ia]) & np.isfinite(ob[ib])
        if not hit.any():
            continue
        ia, ib = ia[hit], ib[hit]
        so = _stats(oa[ia], ob[ib], np.ones(len(ia)), ca, cb)
        x, y = ga[:, ia].ravel(), gb[:, ib].ravel()
        ok = np.isfinite(x) & np.isfinite(y)
        n = ga.shape[0]
        sg = _stats(x[ok], y[ok], np.full(int(ok.sum()), 1.0 / n), ca, cb)
        out[(kind, label)] = (so, sg)
    return out


class PairAccumulator:
    """사례별 case_pairs를 관찰된 전략별(+ all)로 더한다."""

    def __init__(self):
        self.sums: dict[tuple[str, str, str], list] = {}  # (action, kind, 이름) → [관측, 생성, 사례 수]

    def add(self, action: str, pairs: dict) -> None:
        for (kind, label), (so, sg) in pairs.items():
            for a in (action, "all"):
                cur = self.sums.setdefault((a, kind, label), [np.zeros(8), np.zeros(8), 0])
                cur[0] += so
                cur[1] += sg
                cur[2] += 1

    @staticmethod
    def _corr_sd(s: np.ndarray) -> tuple[float, float]:
        w = s[_W]
        mx, my = s[_SX] / w, s[_SY] / w
        vx, vy = s[_SXX] / w - mx * mx, s[_SYY] / w - my * my
        cov = s[_SXY] / w - mx * my
        corr = cov / np.sqrt(vx * vy) if vx > 0 and vy > 0 else np.nan
        vd = vx + vy - 2 * cov  # Var(y − x)
        return float(corr), float(np.sqrt(max(vd, 0.0)))

    def summary(self, min_pairs: int = MIN_PAIRS) -> pd.DataFrame:
        rows = []
        for (action, kind, label), (so, sg, n_case) in sorted(self.sums.items()):
            if so[_W] < min_pairs or sg[_W] <= 0:
                continue
            oc, od = self._corr_sd(so)
            gc, gd = self._corr_sd(sg)
            row = {"action": action, "kind": kind, "pair": label, "cases": n_case, "pairs": int(so[_W]),
                   "obs_corr": round(oc, 3), "gen_corr": round(gc, 3),
                   "obs_sd_diff": round(od, 4), "gen_sd_diff": round(gd, 4),
                   "sd_diff_ratio": round(gd / od, 3) if od > 0 else np.nan}
            if so[_SM] > 0 or sg[_SM] > 0:  # 꼬리·동시 조건이 정의된 짝
                row.update(obs_first=round(so[_SM] / so[_W], 4), gen_first=round(sg[_SM] / sg[_W], 4),
                           obs_joint=round(so[_SJ] / so[_W], 4), gen_joint=round(sg[_SJ] / sg[_W], 4),
                           obs_persist=round(so[_SJ] / so[_SM], 3) if so[_SM] > 0 else np.nan,
                           gen_persist=round(sg[_SJ] / sg[_SM], 3) if sg[_SM] > 0 else np.nan)
            rows.append(row)
        return pd.DataFrame(rows)
