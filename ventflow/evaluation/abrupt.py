"""급변 가정 검증(모델 학습 전, 자료만 본다).

가정: 발관 후 급변 환자는 여러 지표의 평균과 변동(편차)이 함께 급격히 바뀐다. 인공호흡을 유지하는 환자는 대체로
평탄하게 조금씩 움직인다. 이 정도를 정량화해 이력으로 예측할 수 있다면, 생성할 때 급변 가능성을 조건으로 쓴다.

급변 정도 A(사례마다 연속 값):
- 변수: RR, HR, SpO₂, MAP, 체온, FiO₂, PaO₂. 이전 구간 [t₀ − 6h, t₀](t₀까지 저장된 값), 이후 구간 (t₀, t₀ + 6h].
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
측정 방식 전환이 섞인다. 그래서 생리 지표만(HR, MAP, SpO₂)으로 만든 A_physio, 여기에 RR을 더한 A_physio_rr(2026-11-25 정의),
체온까지 더한 A_physio_rr_t(현재 정의, features/abrupt.py), 여기서 SpO₂를 S/F로 바꾼 A_sf(비교용, 채택하지 않음)도 따로 낸다. 전후 구간 길이는 --window(기본 6시간).

    python -m ventflow.evaluation.abrupt                 # 전후 6시간
    python -m ventflow.evaluation.abrupt --window 12     # 12시간 구간(비교용)
    python -m ventflow.evaluation.abrupt --bp            # MAP 대신 SBP·DBP를 쓴 점수도(A_physio_bp, A_physio_rr_bp)
    python -m ventflow.evaluation.abrupt --extra         # ④ 추가 입력 후보(승압제·진정제·동반 질환·SBT·유도 지표 등) 비교

③④의 예측: 발관 사례가 적어(학습 약 1.3천) 기본으로 유지 사례도 함께 학습하고(전략을 특성으로, 전략별 총 가중
같게, --train-on), 강하게 규제한 GBM을 seed 여러 개(--n-seeds)로 맞춰 평균한다. 평가는 검증 분할 발관 사례에서만.
학습 분할 유지 사례를 환자당 여러 개 쓰려면 --maintain-per-patient.

④(--extra): ③의 이력 특성에 후보 묶음을 더했을 때 검증 분할 순위 상관·AUROC가 얼마나 오르는지, 검증 사례를
다시 뽑는 bootstrap으로 기준(③의 특성) 대비 차이와 95% 구간을 낸다. 후보는 data/m2/extra(분석 전용 추출,
ventflow.data.extra_inputs)와 ne_equivalent, 이력의 짝지은 값(P/F·S/F·ROX·VE_corr·f/VT)에서 만든다
(evaluation/extra_features.py). SBT·NIF·RSBI(wean)는 발관을 고려할 때 시행하는 기록이라 전략과 연관된다(계획서 4.1). 묶음별 기록 비율을 발관·유지로 나눠 함께 낸다.
산출: outputs/abrupt_check/*.csv. 화면에는 집계만, 10 미만 셀은 숨긴다.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from ventflow.features import abrupt as AB

VARS = ("rr", "hr", "spo2", "sf", "map", "temperature", "fio2", "pao2")
PHYSIO = ("hr", "map", "spo2")  # 발관 전후 같은 방식으로 재는 지표
PHYSIO_RR = ("hr", "map", "spo2", "rr")  # 2026-11-25 정의(v7, 보고서 B.2)
PHYSIO_RR_T = ("hr", "map", "spo2", "rr", "temperature")  # 현재 정의(features/abrupt.py)
PHYSIO_SF = ("hr", "map", "sf", "rr", "temperature")  # SpO₂ → S/F(비교용, 발관 때 FiO₂ 기록 전환으로 튐)
EPS = {"rr": 1.0, "hr": 1.0, "spo2": 0.5, "map": 1.0, "temperature": 0.1, "fio2": 0.01, "pao2": 5.0,
       "sbp": 1.0, "dbp": 1.0, "sf": 5.0}
WIN = 6.0  # 전후 구간 길이(h). --window로 바꾼다
MIN_SD_N = 3
MIN_CELL = 10
TOP_FRAC = 0.2
SCORES = ("A", "A_physio", "A_physio_rr", "A_physio_rr_t", "A_sf")
# --bp: MAP 대신 SBP·DBP(data/m2/extra/bp.parquet, 분석 전용 추출). VARS에 붙이고 아래 점수를 더한다
BP_VARS = ("sbp", "dbp")
BP_SCORES = {"A_physio_bp": ("hr", "sbp", "dbp", "spo2"),  # A_physio의 MAP → SBP·DBP
             "A_physio_rr_bp": ("hr", "sbp", "dbp", "spo2", "rr")}  # 현재 정의(A_physio_rr)의 MAP → SBP·DBP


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


def _model(seed: int, kind: str = "reg"):
    """급변 정도 회귀(log1p A) 또는 event 분류. 발관 사례가 적어(학습 1.3천) 강하게 규제하고, 학습 행 안에서
    떼어 낸 15%로 일찍 멈춘다."""
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

    cls = HistGradientBoostingRegressor if kind == "reg" else HistGradientBoostingClassifier
    return cls(max_iter=500, learning_rate=0.05, max_leaf_nodes=7, min_samples_leaf=50, l2_regularization=3.0,
               early_stopping=True, validation_fraction=0.15, n_iter_no_change=30, random_state=seed)


def train_rows(df: pd.DataFrame, col: str, train_on: str) -> pd.DataFrame:
    """학습 행: train_on = "extubation"(발관 사례만) | "both"(유지 사례도, 전략을 특성으로)."""
    m = (df.split == "train") & np.isfinite(df[col])
    if train_on == "extubation":
        m &= df.action == 0
    return df[m]


def fit_predict(tr: pd.DataFrame, targets: list, feats: list, col: str, seed: int, n_seeds: int = 1,
                kind: str = "reg"):
    """seed n_seeds개로 맞춘 예측의 평균과 seed별 예측. targets: 예측할 표 목록. → ([평균 예측], [[seed별 예측]]).
    kind = "reg"(log1p 급변 정도) | "clf"(0/1 event, 예측은 확률)."""
    feats = usable_features(tr, feats)
    if tr.action.nunique() > 1:
        feats = feats + ["action"]
    # 두 전략을 함께 학습하면 전략별 총 가중을 같게 둔다(유지 사례가 몇 배 많다)
    n = tr.action.value_counts()
    w = (len(tr) / (len(n) * tr.action.map(n))).to_numpy(float)
    y = np.log1p(tr[col]) if kind == "reg" else tr[col].astype(int)
    per = [[] for _ in targets]
    for k in range(n_seeds):
        m = _model(seed + k, kind)
        m.fit(tr[feats], y, sample_weight=w)
        for i, t in enumerate(targets):
            per[i].append(m.predict(t[feats]) if kind == "reg" else m.predict_proba(t[feats])[:, 1])
    return [np.mean(q, axis=0) for q in per], per


def extra_display(block, variables, stay_id: int, t0h: float, end_h: float,
                  history_h: float = 48.0, horizon_h: float = 24.0) -> tuple[dict, dict]:
    """출력 변수 밖 관측(_Block)의 이력과 실제 경과를 표시 자료(ReviewContext.display)와 같은 규칙으로.
    이력: t₀ − history_h ~ t₀, t₀까지 저장된 값. 경과: (t₀, t₀ + horizon_h], 퇴실·사망 전. 상대 시각(h)."""
    var, t, av, val = block.slice(stay_id)
    hist = (t >= t0h - history_h) & (t <= t0h) & (av <= t0h)
    fut = (t > t0h) & (t <= t0h + horizon_h) & (t < end_h)
    h, f = {}, {}
    for code, v in enumerate(variables):
        for m, dst in ((hist, h), (fut, f)):
            mm = m & (var == code)
            if mm.any():
                o = np.argsort(t[mm], kind="stable")
                dst[v] = [(t[mm] - t0h)[o], val[mm][o]]
    return h, f


def extra_history(block, variables, stay_id: int, t0h: float, history_h: float = 48.0) -> dict:
    """출력 변수 밖 이력(_Block)을 표시 자료와 같은 규칙으로: t₀ − history_h ~ t₀, t₀까지 저장된 값. 상대 시각(h)."""
    var, t, av, val = block.slice(stay_id)
    m = (t >= t0h - history_h) & (t <= t0h) & (av <= t0h)
    out = {}
    for code, v in enumerate(variables):
        mm = m & (var == code)
        if mm.any():
            o = np.argsort(t[mm], kind="stable")
            out[v] = [(t[mm] - t0h)[o], val[mm][o]]
    return out


def usable_features(tr: pd.DataFrame, feats: list) -> list:
    """학습 분할에서 서로 다른 값이 2개 이상인 특성만(전부 결측·상수인 열은 HistGradientBoosting이 받지 못한다)."""
    return [f for f in feats if tr[f].nunique(dropna=True) >= 2]


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    pos, neg = y == 1, y == 0
    if pos.sum() < 2 or neg.sum() < 2:
        return np.nan
    r = pd.Series(p).rank().to_numpy()
    return float((r[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * neg.sum()))


def compare_feature_sets(df: pd.DataFrame, base: list, sets: dict, col: str, seed: int, n_boot: int = 500,
                         train_on: str = "both", n_seeds: int = 3) -> pd.DataFrame:
    """검증 분할 발관 사례에서 순위 상관·AUROC(학습 분할 발관 상위 20%). 묶음마다 기준(base) 대비 차이와 검증 사례
    bootstrap 95% 구간(같은 재표본에서 짝지어 비교). 예측은 seed n_seeds개 평균이고, seed_sd_spearman은 seed만
    바꿨을 때 순위 상관의 표준편차(모형 적합 자체의 흔들림)."""
    tr = train_rows(df, col, train_on)
    va = df[(df.split == "val") & (df.action == 0) & np.isfinite(df[col])]
    tr_ext = tr[tr.action == 0]
    if len(tr_ext) < 50 or len(va) < MIN_CELL:
        return pd.DataFrame()
    y = va[col].to_numpy()
    top = (y > np.quantile(tr_ext[col], 1 - TOP_FRAC)).astype(int)
    preds, seed_sd = {}, {}
    from tqdm import tqdm

    for name, extra in tqdm({"base": [], **sets}.items(), total=len(sets) + 1, desc=f"④ {col}", unit="묶음"):
        (p,), (per,) = fit_predict(tr, [va], base + extra, col, seed, n_seeds)
        preds[name] = p
        seed_sd[name] = float(np.std([spearman(q, y) for q in per], ddof=1)) if n_seeds > 1 else np.nan
    rng = np.random.default_rng(seed)
    idx = [rng.integers(0, len(y), len(y)) for _ in range(n_boot)]

    def stats(p, ii):
        return spearman(p[ii], y[ii]), _auc(top[ii], p[ii])

    all_i = np.arange(len(y))
    full = {k: stats(v, all_i) for k, v in preds.items()}
    base_b = np.array([stats(preds["base"], ii) for ii in idx])
    out = []
    for name, p in preds.items():
        r = {"score": col, "train_on": train_on, "features": name,
             "n_extra": len(usable_features(tr, sets.get(name, []))), "n_train": len(tr), "n_val": len(y),
             "spearman_val": round(full[name][0], 3), "auroc_val_top20": round(full[name][1], 3),
             "seed_sd_spearman": round(seed_sd[name], 3)}
        if name != "base":
            b = np.array([stats(p, ii) for ii in idx]) - base_b
            for k, nm in ((0, "spearman"), (1, "auroc")):
                d = b[:, k][np.isfinite(b[:, k])]
                r[f"d_{nm}"] = round(full[name][k] - full["base"][k], 3)
                r[f"d_{nm}_lo"] = round(float(np.quantile(d, 0.025)), 3)
                r[f"d_{nm}_hi"] = round(float(np.quantile(d, 0.975)), 3)
        out.append(r)
    return pd.DataFrame(out)


EVENT_TARGETS = ("respiratory_failure", "rf_hypercapnic", "rf_hypoxemic", "rf_tachypnea", "reintubation",
                 "rescue_ventilation", "death")
MIN_POS_TRAIN = 30


def event_labels(d: dict, variables) -> dict:
    """실제 경과의 event(4.4 판정, 24시간). 1 발생, 0 없음, NaN 모름(24시간 전 추적 종료) 또는 해당 없음.
    rf_hypoxemic = SpO₂ 기준 또는 PaO₂ 기준."""
    from ventflow.evaluation.events import EVENTS, RF_CRITERIA
    from ventflow.review.export import observed_events

    ev = observed_events(d, variables, EVENTS + RF_CRITERIA)
    f = lambda e: np.nan if ev[e] is None else float(ev[e])  # noqa: E731
    out = {f"y_{e}": f(e) for e in EVENTS + RF_CRITERIA}
    a, b = out["y_rf_hypoxemic_spo2"], out["y_rf_hypoxemic_pao2"]
    out["y_rf_hypoxemic"] = 1.0 if (a == 1 or b == 1) else (0.0 if (a == 0 and b == 0) else np.nan)
    return out


def compare_event_sets(df: pd.DataFrame, base: list, sets: dict, event: str, seed: int, n_boot: int = 500,
                       n_seeds: int = 3) -> pd.DataFrame:
    """event 하나: 학습 분할 두 전략(전략을 특성으로, 전략별 총 가중 같게)으로 분류기를 맞추고, 검증 분할에서
    전략별 AUROC·Brier skill(학습 분할 같은 전략 발생률 기준). 묶음마다 기준(base) 대비 차이와 검증 사례
    bootstrap 95% 구간."""
    col = f"y_{event}"
    tr = df[(df.split == "train") & np.isfinite(df[col])]
    if tr[col].sum() < MIN_POS_TRAIN or tr[col].nunique() < 2:
        return pd.DataFrame()
    vas = {nm: df[(df.split == "val") & (df.action == a) & np.isfinite(df[col])] for a, nm in ((0, "extubation"), (1, "maintain"))}
    vas = {nm: v for nm, v in vas.items() if v[col].sum() >= MIN_CELL and (1 - v[col]).sum() >= MIN_CELL}
    if not vas:
        return pd.DataFrame()
    names = list(vas)
    preds = {}
    from tqdm import tqdm

    for name, extra in tqdm({"base": [], **sets}.items(), total=len(sets) + 1, desc=f"⑤ {event}", unit="묶음"):
        p, _ = fit_predict(tr, [vas[nm] for nm in names], base + extra, col, seed, n_seeds, kind="clf")
        preds[name] = dict(zip(names, p))
    rng = np.random.default_rng(seed)
    out = []
    for nm in names:
        y = vas[nm][col].to_numpy(int)
        act = 0 if nm == "extubation" else 1
        rate = float(tr.loc[tr.action == act, col].mean())
        brier0 = lambda ii: float(np.mean((rate - y[ii]) ** 2))  # noqa: E731

        def stats(p, ii):
            return _auc(y[ii], p[ii]), 1 - float(np.mean((p[ii] - y[ii]) ** 2)) / max(brier0(ii), 1e-12)

        idx = [rng.integers(0, len(y), len(y)) for _ in range(n_boot)]
        all_i = np.arange(len(y))
        base_b = np.array([stats(preds["base"][nm], ii) for ii in idx])
        for name in preds:
            p = preds[name][nm]
            full = stats(p, all_i)
            r = {"event": event, "eval": nm, "features": name, "n_extra": len(usable_features(tr, sets.get(name, []))),
                 "n_train": len(tr), "n_val": len(y), "val_events": int(y.sum()),
                 "auroc": round(full[0], 3), "brier_skill": round(full[1], 3)}
            if name != "base":
                b = np.array([stats(p, ii) for ii in idx]) - base_b
                f0 = stats(preds["base"][nm], all_i)
                for k, key in ((0, "auroc"), (1, "brier_skill")):
                    d = b[:, k][np.isfinite(b[:, k])]
                    r[f"d_{key}"] = round(full[k] - f0[k], 3)
                    r[f"d_{key}_lo"] = round(float(np.quantile(d, 0.025)), 3)
                    r[f"d_{key}_hi"] = round(float(np.quantile(d, 0.975)), 3)
            out.append(r)
    return pd.DataFrame(out)


def main(argv=None) -> int:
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
    ap.add_argument("--extra", action="store_true", help="④ 추가 입력 후보 비교(data/m2/extra 필요)")
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--train-on", default="both", choices=["both", "extubation"],
                    help="③④ 예측 학습 행: both = 유지 사례도(전략을 특성으로), extubation = 발관 사례만(예전 방식)")
    ap.add_argument("--n-seeds", type=int, default=3, help="③④ 예측을 seed 몇 개로 맞춰 평균하는가")
    ap.add_argument("--maintain-per-patient", type=int, default=1,
                    help="학습 분할 유지 사례를 환자당 몇 개까지(검증 분할은 1). 예측 학습 행을 늘린다")
    ap.add_argument("--bp", action="store_true",
                    help="MAP 대신 SBP·DBP를 쓴 점수(A_physio_bp, A_physio_rr_bp)도 낸다(data/m2/extra/bp.parquet 필요)")
    args = ap.parse_args(argv)
    global WIN, VARS, SCORES
    WIN = float(args.window)
    print(f"전후 구간: {WIN:g}시간")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ctx = ReviewContext(Path(args.m1), Path(args.m2))
    cases = ctx.cases
    extra = None
    if args.extra:
        from .extra_features import ExtraInputs, derived_features

        extra = ExtraInputs(Path(args.m2))
        from ventflow.features.dataset import _Block

        from .extra_features import DERIVED_VARS

        dcodes = {v: i for i, v in enumerate(DERIVED_VARS)}
        dblock = _Block.build(ctx.obs, dcodes)
    bblock = None
    if args.bp:
        from ventflow.features.dataset import _Block

        bp_path = Path(args.m2) / "extra" / "bp.parquet"
        if not bp_path.exists():
            ap.error(f"{bp_path}가 없습니다. 먼저 python -m ventflow.data.extra_inputs --only bp 를 실행하세요.")
        bblock = _Block.build(pd.read_parquet(bp_path), {v: i for i, v in enumerate(BP_VARS)})
        VARS = VARS + BP_VARS
        SCORES = SCORES + tuple(BP_SCORES)
    rng = np.random.default_rng(args.seed)
    pos = {}
    for sp in ("train", "val"):
        ext = np.flatnonzero(((cases.split == sp) & (cases.action == 0)).to_numpy())
        mnt = np.flatnonzero(((cases.split == sp) & (cases.action == 1)).to_numpy())
        mnt = mnt[rng.permutation(len(mnt))]
        k = args.maintain_per_patient if sp == "train" else 1
        subj = cases.subject_id.to_numpy()[mnt]
        rank = pd.Series(subj).groupby(subj).cumcount().to_numpy()
        mnt = mnt[rank < k][: args.n_maintain * k]  # 환자당 k개
        pos[sp] = np.r_[ext, mnt]

    rows = []
    for sp, ps in pos.items():
        st = static_frame(cases.iloc[ps], ctx.stays)
        for k, p in enumerate(tqdm(ps, desc=f"특성 계산 ({sp})", unit="사례")):
            d = ctx.display(int(p))
            # S/F: 이력은 이력의 FiO₂, 이후는 이후의 FiO₂와 짝짓는다(features/abrupt.py와 같은 규칙)
            d["history"], d["actual"] = AB.add_derived(d["history"], ("sf",)), AB.add_derived(d["actual"], ("sf",))
            if bblock is not None:
                bh, bf = extra_display(bblock, BP_VARS, int(cases.stay_id.iat[p]), ctx.t0h[p], ctx.end_h[p])
                d["history"], d["actual"] = {**d["history"], **bh}, {**d["actual"], **bf}
            if extra is not None:
                d["history"] = {**d["history"], **extra_history(dblock, DERIVED_VARS, int(cases.stay_id.iat[p]), ctx.t0h[p])}
            rows.append({"split": sp, "action": int(cases.action.iat[p]), **change_features(d), **history_features(d),
                         "s_age": float(st.age.iat[k]), "s_vent_h": float(np.expm1(st.vent_elapsed_log1p_h.iat[k])),
                         "s_icu_h": float(np.expm1(st.icu_elapsed_log1p_h.iat[k])),
                         "s_prior_imv": float(cases.prior_imv_episodes.iat[p]) if "prior_imv_episodes" in cases else np.nan,
                         **(extra.features(int(cases.stay_id.iat[p]), cases.hadm_id.iat[p], cases.t0.iat[p])
                            | derived_features(d["history"]) | event_labels(d, ctx.vars) if extra is not None else {})})
    df = pd.DataFrame(rows)
    chg = [f"{v}_{f}" for v in VARS for f in ("dmu", "lsr")]
    scale = fit_scale(df[(df.split == "train") & (df.action == 1)], chg)  # 유지 사례(평탄한 기준)
    df["A"] = composite(df, scale)
    df["A_physio"] = composite(df, scale, PHYSIO)
    df["A_physio_rr"] = composite(df, scale, PHYSIO_RR)
    df["A_physio_rr_t"] = composite(df, scale, PHYSIO_RR_T)
    df["A_sf"] = composite(df, scale, PHYSIO_SF)
    if bblock is not None:
        for col, vs in BP_SCORES.items():
            df[col] = composite(df, scale, vs)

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
    print("  A = 모든 지표, A_physio = HR·MAP·SpO₂, A_physio_rr = +RR, A_physio_rr_t = +RR·체온(현재 정의), A_sf = SpO₂ → S/F(비교)")
    if bblock is not None:
        print("  A_physio_bp = HR·SBP·DBP·SpO₂, A_physio_rr_bp = HR·SBP·DBP·SpO₂·RR(MAP을 SBP·DBP로 바꾼 정의)")
    print(res.to_string(index=False))
    for col in SCORES:  # 발관 사례 분포 모양(구간별 사례 수)
        a = df.loc[(df.split == "train") & (df.action == 0), col].dropna()
        cnt = pd.cut(a, [0, 0.5, 1, 1.5, 2, 3, 4, 6, np.inf], right=False).value_counts(sort=False)
        print(f"  [train 발관] {col} 구간별 사례 수: " + ", ".join(
            f"{iv.left:g}–{iv.right:g}: {n if n >= MIN_CELL else '<10'}" for iv, n in cnt.items()))

    # ③ 이력만으로 A를 예측할 수 있는가(평가는 발관 사례)
    feats = [c for c in df.columns if c.startswith(("h_", "s_"))]
    pred = []
    for train_on in dict.fromkeys((args.train_on, "extubation")):
        for col in SCORES:
            tr = train_rows(df, col, train_on)
            va = df[(df.split == "val") & (df.action == 0) & np.isfinite(df[col])]
            tr_ext = tr[tr.action == 0]
            if len(tr_ext) < 50 or len(va) < MIN_CELL:
                continue
            (p_tr, p_va), (_, per) = fit_predict(tr, [tr_ext, va], feats, col, args.seed, args.n_seeds)
            thr = np.quantile(tr_ext[col], 1 - TOP_FRAC)
            y_va = (va[col] > thr).astype(int).to_numpy()
            auc = roc_auc_score(y_va, p_va) if 0 < y_va.sum() < len(y_va) else np.nan
            sp_seeds = [spearman(q, va[col].to_numpy()) for q in per]
            pred.append({"score": col, "train_on": train_on, "n_train": len(tr), "n_val": len(va),
                         "spearman_train_ext": round(spearman(p_tr, tr_ext[col].to_numpy()), 3),
                         "spearman_val": round(spearman(p_va, va[col].to_numpy()), 3),
                         "seed_sd_spearman": round(float(np.std(sp_seeds, ddof=1)), 3) if len(sp_seeds) > 1 else np.nan,
                         "auroc_val_top20": round(float(auc), 3), "val_top20_cases": int(y_va.sum())})
    pred = pd.DataFrame(pred)
    pred.to_csv(out / "predictability.csv", index=False)
    print("\n③ 이력만으로 급변 정도 예측(검증 분할 발관 사례에서 평가). train_on = 학습 행(both: 유지 사례도, 전략을 특성으로)")
    print("  spearman = 예측과 실제 A의 순위 상관, auroc_val_top20 = 학습 분할 발관 상위 20%를 급변으로 볼 때의 구분력(0.5 = 우연)")
    print(f"  예측은 seed {args.n_seeds}개 평균, seed_sd_spearman = seed만 바꿨을 때의 흔들림")
    print(pred.to_string(index=False))

    if extra is not None:
        from .extra_features import GROUPS, LEAKY

        cols = {g: [c for c in df.columns if c.startswith(pref)] for g, pref in GROUPS.items()}
        # 묶음별 기록 비율(학습 분할, 발관 대 유지): 전략과의 연관 정도를 본다
        avail = []
        for g, cs in cols.items():
            flag = ([c for c in cs if c != "x_com_n_prior"] if g == "comorbid"
                    else [c for c in cs if c.endswith(("_n24", "_hours24", "_now"))])
            has = (df[flag].fillna(0) > 0).any(axis=1)
            for a, nm in ((0, "extubation"), (1, "maintain")):
                m = (df.split == "train") & (df.action == a)
                avail.append({"group": g, "action": nm, "cases": int(m.sum()), "with_record": round(float(has[m].mean()), 3)})
        avail = pd.DataFrame(avail)
        avail.to_csv(out / "extra_availability.csv", index=False)
        print("\n④ 추가 입력 후보: 24시간 안 기록이 있는 사례 비율(학습 분할). wean(SBT·NIF·RSBI)은 발관 고려 때 시행(전략 연관)")
        print(avail.pivot(index="group", columns="action", values="with_record").to_string())
        base = [c for c in df.columns if c.startswith(("h_", "s_"))]
        no_leak = [c for g, cs in cols.items() if g not in LEAKY for c in cs]
        sets = {**{f"+{g}": cs for g, cs in cols.items()}, "+all_no_leak": no_leak,
                "+all": [c for cs in cols.values() for c in cs]}
        cmp = pd.concat([compare_feature_sets(df, base, sets, col, args.seed, args.n_boot, args.train_on, args.n_seeds)
                         for col in ("A_physio_rr_t", "A_sf", "A_physio_rr", "A_physio")], ignore_index=True)
        cmp.to_csv(out / "extra_predictability.csv", index=False)
        print(f"\n④ 이력 특성(③) + 후보 묶음으로 급변 정도 예측(학습 행 {args.train_on}, 검증 분할 발관 사례). d_* = 기준(base) 대비 차이,")
        print(f"  [lo, hi] = 검증 사례 bootstrap({args.n_boot}회) 95% 구간. 구간이 0을 넘으면 개선이 우연보다 크다")
        print(cmp.to_string(index=False))

        # ⑤ 같은 후보 묶음으로 실제 event 예측(4.4 판정)
        ev_tab = pd.concat([compare_event_sets(df, base, sets, e, args.seed, args.n_boot, args.n_seeds)
                            for e in EVENT_TARGETS], ignore_index=True)
        ev_tab.to_csv(out / "extra_events.csv", index=False)
        print("\n⑤ 이력 특성(③) + 후보 묶음으로 24시간 event 예측(학습: 두 전략, 평가: 검증 분할 전략별)")
        print("  auroc, brier_skill(학습 분할 같은 전략 발생률 대비). d_* = 기준 대비 차이와 bootstrap 95% 구간")
        if len(ev_tab):
            show = ev_tab[["event", "eval", "features", "val_events", "auroc", "brier_skill", "d_auroc", "d_auroc_lo",
                           "d_auroc_hi", "d_brier_skill", "d_brier_skill_lo", "d_brier_skill_hi"]]
            print(show.to_string(index=False))
    print(f"\n저장: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
