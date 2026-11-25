"""급변 가정 검증(모델 학습 전, 자료만 본다).

가정: 발관 후 급변 환자는 여러 지표의 평균과 변동(편차)이 함께 급격히 바뀐다. 인공호흡을 유지하는 환자는 대체로
평탄하게 조금씩 움직인다. 이 정도를 정량화해 이력으로 예측할 수 있다면, 생성할 때 급변 가능성을 조건으로 쓴다.

급변 정도 A(사례마다 연속 값):
- 변수: RR, HR, SpO₂, MAP, FiO₂, PaO₂. 이전 구간 [t₀ − 6h, t₀](t₀까지 저장된 값), 이후 구간 (t₀, t₀ + 6h].
- 변수마다 두 가지: 평균 변화 Δμ = 이후 평균 − 이전 평균, 변동 변화 r = log((이후 SD + ε) / (이전 SD + ε)).
  SD는 구간 측정이 3개 이상일 때만. PaO₂는 드물어 평균 변화만 쓰는 경우가 많다.
- 표준화: 유지 사례(평탄한 경과의 기준)의 같은 특성 분포로 z = (값 − 중앙값) / (MAD × 1.4826).
- A = √(평균 z²)(잴 수 있는 특성들). 어느 한 지표라도 크게 바뀌면 커진다. 방향은 보지 않는다(급격한 변화의 크기).

검증:
① 발관 사례의 A가 유지 사례보다 큰가(분포 비교, 유지 95백분위를 넘는 비율).
② 발관 사례 안에서 평탄한 군과 급변 군이 갈리는가(분포 모양: 분위수, 긴 꼬리).
③ A를 이력(t₀ 이전 정보)만으로 예측할 수 있는가: 학습 분할 발관 사례로 간단한 모델(gradient boosting)을 맞추고
   검증 분할에서 순위 상관과 AUROC(상위 20%를 급변으로 볼 때)를 본다.
변수별 결과도 함께 낸다. RR·FiO₂·PaO₂의 이전 값은 인공호흡 중 기계 기록·설정 아래 값이라, 발관 사례의 변화에
측정 방식 전환이 섞인다. 그래서 생리 지표만(HR, MAP, SpO₂)으로 만든 A_physio와, 여기에 RR을 더한 A_physio_rr
(모델이 쓰는 현재 정의, features/abrupt.py)도 따로 낸다. 전후 구간 길이는 --window(기본 6시간).

    python -m ventflow.evaluation.abrupt                 # 전후 6시간
    python -m ventflow.evaluation.abrupt --window 12     # 12시간 구간(비교용)
산출: outputs/abrupt_check/*.csv. 화면에는 집계만, 10 미만 셀은 숨긴다.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

VARS = ("rr", "hr", "spo2", "map", "fio2", "pao2")
PHYSIO = ("hr", "map", "spo2")  # 발관 전후 같은 방식으로 재는 지표
PHYSIO_RR = ("hr", "map", "spo2", "rr")  # 모델이 쓰는 현재 정의
EPS = {"rr": 1.0, "hr": 1.0, "spo2": 0.5, "map": 1.0, "fio2": 0.01, "pao2": 5.0}
WIN = 6.0  # 전후 구간 길이(h). --window로 바꾼다
MIN_SD_N = 3
MIN_CELL = 10
TOP_FRAC = 0.2
SCORES = ("A", "A_physio", "A_physio_rr")


def window_stats(times, values, lo: float, hi: float, left_closed: bool) -> tuple[float, float, int]:
    """구간 측정의 평균, SD(측정 3개 이상일 때), 개수."""
    t, v = np.asarray(times, float), np.asarray(values, float)
    m = ((t >= lo) if left_closed else (t > lo)) & (t <= hi)
    n = int(m.sum())
    if not n:
        return np.nan, np.nan, 0
    return float(v[m].mean()), float(v[m].std(ddof=1)) if n >= MIN_SD_N else np.nan, n


def change_features(d: dict) -> dict:
    """표시 자료(ReviewContext.display) → {변수_dmu, 변수_lsr}."""
    out = {}
    for v in VARS:
        mu0, sd0, _ = window_stats(*d["history"][v], -WIN, 0.0, True) if v in d["history"] else (np.nan, np.nan, 0)
        mu1, sd1, _ = window_stats(*d["actual"][v], 0.0, WIN, False) if v in d["actual"] else (np.nan, np.nan, 0)
        out[f"{v}_dmu"] = mu1 - mu0
        out[f"{v}_lsr"] = np.log((sd1 + EPS[v]) / (sd0 + EPS[v])) if np.isfinite(sd0) and np.isfinite(sd1) else np.nan
    return out


def history_features(d: dict) -> dict:
    """이력(t ≤ t₀)만: 변수별 마지막 값, 직전 6시간 평균·SD·기울기·측정 수, 직전 24시간 평균·SD."""
    out = {}
    for v in VARS:
        t, x = (np.asarray(d["history"][v][0], float), np.asarray(d["history"][v][1], float)) if v in d["history"] else (np.array([]), np.array([]))
        out[f"h_{v}_last"] = float(x[np.argmax(t)]) if len(t) else np.nan
        for w in (6, 24):
            m = t >= -w
            out[f"h_{v}_mean{w}"] = float(x[m].mean()) if m.any() else np.nan
            out[f"h_{v}_sd{w}"] = float(x[m].std(ddof=1)) if m.sum() >= MIN_SD_N else np.nan
        m = t >= -6
        out[f"h_{v}_n6"] = int(m.sum())
        out[f"h_{v}_slope6"] = float(np.polyfit(t[m], x[m], 1)[0]) if m.sum() >= MIN_SD_N and np.ptp(t[m]) > 0 else np.nan
    return out


def fit_scale(df: pd.DataFrame, cols) -> dict:
    """기준 집단(유지 사례)의 특성별 중앙값·척도(MAD × 1.4826, 0이면 IQR/1.349)."""
    sc = {}
    for c in cols:
        x = df[c].to_numpy(float)
        x = x[np.isfinite(x)]
        if len(x) < MIN_CELL:
            continue
        med = float(np.median(x))
        s = 1.4826 * float(np.median(np.abs(x - med)))
        if s <= 0:
            q1, q3 = np.percentile(x, [25, 75])
            s = (q3 - q1) / 1.349
        if s > 0:
            sc[c] = (med, s)
    return sc


def composite(df: pd.DataFrame, scale: dict, variables=VARS) -> np.ndarray:
    """A = √(평균 z²), 잴 수 있는 특성만. 하나도 없으면 NaN."""
    zs = []
    for v in variables:
        for f in ("dmu", "lsr"):
            c = f"{v}_{f}"
            if c in scale:
                med, s = scale[c]
                zs.append((df[c].to_numpy(float) - med) / s)
    Z = np.stack(zs, axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.sqrt(np.nanmean(Z ** 2, axis=1))


def compare(a: np.ndarray, b: np.ndarray, qs=(0.5, 0.75, 0.9, 0.95, 0.99)) -> dict:
    """두 집단(발관 a, 유지 b)의 분위수와 b의 95백분위를 넘는 비율."""
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < MIN_CELL or len(b) < MIN_CELL:
        return {"n_ext": len(a), "n_mnt": len(b)}
    thr = np.quantile(b, 0.95)
    out = {"n_ext": len(a), "n_mnt": len(b)}
    for q in qs:
        out[f"ext_p{int(q * 100)}"] = round(float(np.quantile(a, q)), 3)
        out[f"mnt_p{int(q * 100)}"] = round(float(np.quantile(b, q)), 3)
    out["ext_over_mnt_p95"] = round(float((a > thr).mean()), 3)
    return out


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    return float(pd.Series(x[m]).rank().corr(pd.Series(y[m]).rank())) if m.sum() >= MIN_CELL else np.nan


def main(argv=None) -> int:
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.metrics import roc_auc_score
    from tqdm import tqdm

    from ventflow.config.settings import PROJECT_ROOT
    from ventflow.review.context import ReviewContext
    from ventflow.features.dataset import static_frame

    ap = argparse.ArgumentParser(description="급변 가정 검증(자료만)")
    ap.add_argument("--m1", default=str(PROJECT_ROOT / "data" / "m1"))
    ap.add_argument("--m2", default=str(PROJECT_ROOT / "data" / "m2"))
    ap.add_argument("--n-maintain", type=int, default=6000, help="분할별 유지 사례 표본 수(환자당 하나)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--window", type=float, default=6.0, help="전후 구간 길이(h)")
    ap.add_argument("--out", default=str(PROJECT_ROOT / "outputs" / "abrupt_check"))
    args = ap.parse_args(argv)
    global WIN
    WIN = float(args.window)
    print(f"전후 구간: {WIN:g}시간")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ctx = ReviewContext(Path(args.m1), Path(args.m2))
    cases = ctx.cases
    rng = np.random.default_rng(args.seed)
    pos = {}
    for sp in ("train", "val"):
        ext = np.flatnonzero(((cases.split == sp) & (cases.action == 0)).to_numpy())
        mnt = np.flatnonzero(((cases.split == sp) & (cases.action == 1)).to_numpy())
        mnt = mnt[rng.permutation(len(mnt))]
        _, first = np.unique(cases.subject_id.to_numpy()[mnt], return_index=True)  # 환자당 하나
        mnt = mnt[np.sort(first)][: args.n_maintain]
        pos[sp] = np.r_[ext, mnt]

    rows = []
    for sp, ps in pos.items():
        st = static_frame(cases.iloc[ps], ctx.stays)
        for k, p in enumerate(tqdm(ps, desc=f"특성 계산 ({sp})", unit="사례")):
            d = ctx.display(int(p))
            rows.append({"split": sp, "action": int(cases.action.iat[p]), **change_features(d), **history_features(d),
                         "s_age": float(st.age.iat[k]), "s_vent_h": float(np.expm1(st.vent_elapsed_log1p_h.iat[k])),
                         "s_icu_h": float(np.expm1(st.icu_elapsed_log1p_h.iat[k])),
                         "s_prior_imv": float(cases.prior_imv_episodes.iat[p]) if "prior_imv_episodes" in cases else np.nan})
    df = pd.DataFrame(rows)
    chg = [f"{v}_{f}" for v in VARS for f in ("dmu", "lsr")]
    scale = fit_scale(df[(df.split == "train") & (df.action == 1)], chg)  # 유지 사례(평탄한 기준)
    df["A"] = composite(df, scale)
    df["A_physio"] = composite(df, scale, PHYSIO)
    df["A_physio_rr"] = composite(df, scale, PHYSIO_RR)

    pd.set_option("display.width", 220)
    # 변수별: 발관 대 유지의 표준화 특성(|z|) 중앙값과 90백분위
    rep = []
    for c in chg:
        if c not in scale:
            continue
        med, s = scale[c]
        for sp in ("train", "val"):
            z = np.abs((df[c] - med) / s)
            e, m = z[(df.split == sp) & (df.action == 0)].dropna(), z[(df.split == sp) & (df.action == 1)].dropna()
            if len(e) >= MIN_CELL and len(m) >= MIN_CELL:
                rep.append({"feature": c, "split": sp, "n_ext": len(e), "n_mnt": len(m),
                            "ext_med": round(e.median(), 2), "mnt_med": round(m.median(), 2),
                            "ext_p90": round(e.quantile(0.9), 2), "mnt_p90": round(m.quantile(0.9), 2)})
    rep = pd.DataFrame(rep)
    rep.to_csv(out / "per_feature.csv", index=False)
    print("\n변수별 변화의 크기 |z|(유지 사례 기준으로 표준화): 발관(ext) 대 유지(mnt) — 중앙값, 90백분위")
    print("  dmu = 평균 변화, lsr = 변동(SD) 변화. rr·fio2·pao2는 이전 값이 기계 기록·설정 아래 값")
    print(rep[rep.split == "train"].drop(columns="split").to_string(index=False))

    # ① ② 급변 정도 A의 분포
    res = []
    for col in SCORES:
        for sp in ("train", "val"):
            a = df.loc[(df.split == sp) & (df.action == 0), col].to_numpy()
            b = df.loc[(df.split == sp) & (df.action == 1), col].to_numpy()
            res.append({"score": col, "split": sp, **compare(a, b)})
    res = pd.DataFrame(res)
    res.to_csv(out / "distribution.csv", index=False)
    print("\n① ② 급변 정도 A 분포: 발관(ext) 대 유지(mnt) 분위수, 발관 중 유지 95백분위를 넘는 비율(유지는 정의상 5%)")
    print("  A = 모든 지표, A_physio = HR·MAP·SpO₂, A_physio_rr = HR·MAP·SpO₂·RR(현재 정의)")
    print(res.to_string(index=False))
    for col in SCORES:  # 발관 사례 분포 모양(구간별 사례 수)
        a = df.loc[(df.split == "train") & (df.action == 0), col].dropna()
        cnt = pd.cut(a, [0, 0.5, 1, 1.5, 2, 3, 4, 6, np.inf], right=False).value_counts(sort=False)
        print(f"  [train 발관] {col} 구간별 사례 수: " + ", ".join(
            f"{iv.left:g}–{iv.right:g}: {n if n >= MIN_CELL else '<10'}" for iv, n in cnt.items()))

    # ③ 이력만으로 A를 예측할 수 있는가(발관 사례)
    feats = [c for c in df.columns if c.startswith(("h_", "s_"))]
    pred = []
    for col in SCORES:
        tr = df[(df.split == "train") & (df.action == 0) & np.isfinite(df[col])]
        va = df[(df.split == "val") & (df.action == 0) & np.isfinite(df[col])]
        if len(tr) < 50 or len(va) < MIN_CELL:
            continue
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20,
                                          l2_regularization=1.0, random_state=args.seed)
        m.fit(tr[feats], np.log1p(tr[col]))
        p_tr, p_va = m.predict(tr[feats]), m.predict(va[feats])
        thr = np.quantile(tr[col], 1 - TOP_FRAC)
        y_va = (va[col] > thr).astype(int).to_numpy()
        auc = roc_auc_score(y_va, p_va) if 0 < y_va.sum() < len(y_va) else np.nan
        pred.append({"score": col, "n_train": len(tr), "n_val": len(va),
                     "spearman_train": round(spearman(p_tr, tr[col].to_numpy()), 3),
                     "spearman_val": round(spearman(p_va, va[col].to_numpy()), 3),
                     "auroc_val_top20": round(float(auc), 3), "val_top20_cases": int(y_va.sum())})
    pred = pd.DataFrame(pred)
    pred.to_csv(out / "predictability.csv", index=False)
    print("\n③ 이력만으로 급변 정도 예측(발관 사례, 학습 분할로 맞추고 검증 분할에서 평가)")
    print("  spearman = 예측과 실제 A의 순위 상관, auroc_val_top20 = 학습 분할 상위 20%를 급변으로 볼 때의 구분력(0.5 = 우연)")
    print(pred.to_string(index=False))
    print(f"\n저장: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
