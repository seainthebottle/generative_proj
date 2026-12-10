"""급변 조건 모델의 급변 점수 예측기 p(s | H, a) 진단(생성 없음).

    python -m ventflow.evaluation.abrupt_head --run strategy_v6
    python -m ventflow.evaluation.abrupt_head --run strategy_v7

평가 사례는 evaluate와 같은 표집(발관 전부 + 환자별 유지 최대 K개, seed + 1)이다. 사례마다 실제 s(모델에 저장된
기준으로 잰 값)와 예측 평균 μ·표준편차 σ를 비교한다.

- spearman: μ와 실제 s의 순위 상관(발관은 검증 사례 bootstrap 95% 구간).
- auroc_top20: s > Φ⁻¹(0.8)(같은 전략 학습 분할 상위 20%, s의 정의상)을 급변으로 볼 때 μ의 구분력.
- nll / nll_null: 예측 분포와 N(0, 1)(정보 없음)의 음의 로그우도. s는 학습 분할에서 전략별로 N(0, 1)이 되게 만든 점수다.
- cover80: 실제 s가 예측 80% 구간 안에 드는 비율(0.8이면 보정이 맞음).
- 이력만 쓴 GBM 기준선(evaluation/abrupt.py의 ③, outputs/abrupt_check/predictability.csv)이 있으면 함께 보인다.
  GBM은 급변 정도 A를 예측하고 s는 A의 전략 내 순위 변환이라 순위 상관끼리 비교할 수 있다(평가 사례는 검증 분할 발관
  사례 전부로 같다). 모델 기준이 HR·MAP·SpO₂이면 A_physio, RR까지면 A_physio_rr 행과 비교한다.
산출: outputs/<run>/abrupt_head_<split>.csv(집계), 화면에는 집계만.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

TOP_Z = NormalDist().inv_cdf(0.8)
Z90 = NormalDist().inv_cdf(0.9)
MIN_CELL = 10


def _spearman(x, y) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    return float(pd.Series(x[m]).rank().corr(pd.Series(y[m]).rank())) if m.sum() >= MIN_CELL else np.nan


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    pos, neg = y == 1, y == 0
    if pos.sum() < 2 or neg.sum() < 2:
        return np.nan
    r = pd.Series(p).rank().to_numpy()
    return float((r[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * neg.sum()))


def summarize_head(s: np.ndarray, mu: np.ndarray, sd: np.ndarray, action: np.ndarray, n_boot: int = 500,
                   seed: int = 7) -> pd.DataFrame:
    """전략별 예측기 지표. s 실제 점수(NaN = 모름), mu·sd 예측."""
    out = []
    rng = np.random.default_rng(seed)
    for a, name in ((0, "extubation"), (1, "maintain")):
        m = (action == a) & np.isfinite(s)
        if m.sum() < MIN_CELL:
            continue
        y, p, q = s[m], mu[m], sd[m]
        nll = float(np.mean(0.5 * ((y - p) / q) ** 2 + np.log(q) + 0.5 * np.log(2 * np.pi)))
        nll0 = float(np.mean(0.5 * y ** 2 + 0.5 * np.log(2 * np.pi)))
        r = {"action": name, "cases": int(m.sum()), "spearman": round(_spearman(p, y), 3),
             "auroc_top20": round(_auc((y > TOP_Z).astype(int), p), 3), "top20_cases": int((y > TOP_Z).sum()),
             "nll": round(nll, 4), "nll_null": round(nll0, 4),
             "cover80": round(float(np.mean(np.abs(y - p) <= Z90 * q)), 3),
             "mean_s": round(float(y.mean()), 3), "mean_mu": round(float(p.mean()), 3),
             "sd_mu": round(float(p.std()), 3), "mean_sigma": round(float(q.mean()), 3)}
        if a == 0 and n_boot:
            b = [_spearman(p[ii], y[ii]) for ii in (rng.integers(0, len(y), len(y)) for _ in range(n_boot))]
            r["spearman_lo"], r["spearman_hi"] = (round(float(v), 3) for v in np.nanquantile(b, [0.025, 0.975]))
        out.append(r)
    return pd.DataFrame(out)


def main(argv=None) -> int:
    import torch
    from tqdm import tqdm

    from ventflow.config import seed_everything, select_device
    from ventflow.config.settings import PROJECT_ROOT
    from ventflow.features.dataset import CaseAssembler, FeatureSpace, build_target_obs, sample_cases
    from ventflow.models.batch import collate_examples
    from ventflow.models.training import load_checkpoint
    from ventflow.train import load_inputs

    ap = argparse.ArgumentParser(description="급변 점수 예측기 진단")
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-history", type=int, default=1024)
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--m1", default=str(PROJECT_ROOT / "data" / "m1"))
    ap.add_argument("--m2", default=str(PROJECT_ROOT / "data" / "m2"))
    args = ap.parse_args(argv)

    import time

    t_start = time.time()
    log = lambda msg: print(f"[{time.time() - t_start:5.0f}s] {msg}", flush=True)  # noqa: E731
    seed_everything(args.seed)
    device = select_device(args.device)
    run = PROJECT_ROOT / "outputs" / args.run
    model, extra = load_checkpoint(run / "model.pt", device)
    model.eval()
    if not getattr(model.cfg, "abrupt_cond", False):
        ap.error(f"{args.run}은 급변 조건 모델(--abrupt)이 아닙니다.")
    fs = FeatureSpace.from_dict(extra["feature_space"])
    log(f"모델 {args.run} 적재({device}). 자료 적재 중(1–2분)…")
    cases, hourly, stays, obs, fio2, vent, text = load_inputs(Path(args.m1), Path(args.m2), extra.get("limit_patients"), args.seed)
    asm = CaseAssembler(fs, obs, build_target_obs(obs, fio2, vent, text), hourly, cases, stays)
    log("자료 적재 끝. 사례 입력 조립(사례마다 실제 급변 점수도 계산)…")
    if asm.abrupt_ref is None:
        ap.error("모델에 급변 점수 기준이 없습니다.")
    pos = sample_cases(cases, args.split, args.k, np.random.default_rng(args.seed + 1))  # evaluate와 같은 표집
    examples = [asm.example(i, rng=None) for i in tqdm(pos, desc="사례 조립", unit="사례")]

    rng = np.random.default_rng(args.seed)
    mus, sds = [], []
    for b in tqdm(range(0, len(examples), args.batch_size), desc="예측기", unit="묶음"):
        batch = collate_examples(examples[b : b + args.batch_size], 256, args.max_history, rng).to(device)
        mu, sd = model.predict_abrupt(batch)
        mus.append(mu.float().cpu().numpy()); sds.append(sd.float().cpu().numpy())
    mu, sd = np.concatenate(mus), np.concatenate(sds)
    s = np.array([float(ex.abrupt) for ex in examples])
    action = np.array([int(ex.strategy) for ex in examples])

    tab = summarize_head(s, mu, sd, action, args.n_boot, args.seed)
    tab.insert(0, "run", args.run)
    tab.insert(1, "abrupt_vars", "+".join(asm.abrupt_ref.vars))
    tab.to_csv(run / f"abrupt_head_{args.split}.csv", index=False)
    pd.set_option("display.width", 220)
    print(f"\n급변 점수 예측기 {args.run}(기준 변수 {', '.join(asm.abrupt_ref.vars)}), {args.split} 분할")
    print(tab.drop(columns=["run", "abrupt_vars"]).to_string(index=False))

    ref = PROJECT_ROOT / "outputs" / "abrupt_check" / "predictability.csv"
    if ref.exists() and args.split == "val":
        g = pd.read_csv(ref)
        score = {("hr", "map", "spo2"): "A_physio", ("hr", "map", "spo2", "rr"): "A_physio_rr",
                 ("hr", "map", "spo2", "rr", "temperature"): "A_physio_rr_t"}.get(tuple(asm.abrupt_ref.vars), "")
        g = g[g.score == score]
        if len(g):
            print(f"\n비교: 이력만 쓴 GBM 기준선({score}, 검증 분할 발관 사례, outputs/abrupt_check/predictability.csv)")
            cols = [c for c in ("train_on", "n_train", "spearman_val", "seed_sd_spearman", "auroc_val_top20") if c in g]
            print(g[cols].to_string(index=False))
    print(f"\n저장: {run / f'abrupt_head_{args.split}.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
