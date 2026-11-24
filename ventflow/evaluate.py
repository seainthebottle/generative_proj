"""학습한 모델을 검증(또는 테스트) 분할에서 채점하고 마지막 값 유지 기준선과 비교한다(7장, 11.1 M3).

    python -m ventflow.evaluate --run profiti_base             # 검증 분할
    python -m ventflow.evaluate --run profiti_base --split test   # 모든 선택이 끝난 뒤 한 번만(5.3)

산출: outputs/<run>/heldout_forecast_<split>.csv (변수 × 시간대 환자 평균 지표). 화면에는 집계만 출력한다.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ventflow.config import seed_everything, select_device
from ventflow.config.settings import PROJECT_ROOT
from ventflow.evaluation.forecast import query_metrics, summarize
from ventflow.features.dataset import CaseAssembler, FeatureSpace, build_target_obs, sample_cases
from ventflow.models import collate_examples
from ventflow.models.training import load_checkpoint
from ventflow.train import load_inputs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="ProFITi 채점")
    ap.add_argument("--run", default="profiti_base")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--samples", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--max-history", type=int, default=1024)
    ap.add_argument("--m1", default=str(PROJECT_ROOT / "data" / "m1"))
    ap.add_argument("--m2", default=str(PROJECT_ROOT / "data" / "m2"))
    args = ap.parse_args(argv)

    seed_everything(args.seed)
    device = select_device(args.device)
    run = PROJECT_ROOT / "outputs" / args.run
    model, extra = load_checkpoint(run / "model.pt", device)
    model.eval()
    fs = FeatureSpace.from_dict(extra["feature_space"])

    cases, hourly, stays, obs, fio2, vent, text = load_inputs(Path(args.m1), Path(args.m2), extra.get("limit_patients"), args.seed)
    target_obs = build_target_obs(obs, fio2, vent, text)
    asm = CaseAssembler(fs, obs, target_obs, hourly, cases, stays)
    # 학습 때 검증 표집과 같은 규칙·seed
    pos = sample_cases(cases, args.split, args.k, np.random.default_rng(args.seed + 1))
    examples = [asm.example(i, rng=None) for i in pos]
    names = np.array(fs.out_vars)
    print(f"{args.split} 사례 {len(examples):,}, 장치 {device}")

    gen = torch.Generator().manual_seed(args.seed)
    rows = []
    for s in range(0, len(examples), args.batch_size):
        chunk = examples[s : s + args.batch_size]
        batch = collate_examples(chunk, max_queries=None, max_history=args.max_history, pad_multiple=64).to(device)
        samp = model.sample(batch, args.samples, generator=gen).cpu().numpy()  # [n, B, Q]
        for b, ex in enumerate(chunk):
            q = len(ex.query_time)
            sm, y, var = samp[:, b, :q], ex.query_value, ex.query_var
            raw_s, raw_y, last = np.empty_like(sm, dtype=float), np.empty(q), np.full(q, np.nan)
            for code in np.unique(var):
                m = var == code
                v = names[code]
                raw_s[:, m] = fs.to_raw(v, sm[:, m])
                raw_y[m] = fs.to_raw(v, y[m])
                if ex.anchor[code, 2] > 0:
                    last[m] = fs.to_raw(v, np.array([ex.anchor[code, 0]]))[0]
            met = query_metrics(raw_s, raw_y, last)
            rows.append(pd.DataFrame({"subject_id": ex.group_id, "action": ex.strategy, "var": names[var],
                                      "time": ex.query_time, **met}))
    df = pd.concat(rows, ignore_index=True)
    # 관찰된 전략별(7장: 실제 관측된 전략에서 채점)과 전체
    parts = [summarize(df).assign(action="all")]
    for a, name in ((0, "extubation"), (1, "maintain")):
        parts.append(summarize(df[df.action == a]).assign(action=name))
    table = pd.concat(parts, ignore_index=True)
    out = run / f"heldout_forecast_{args.split}.csv"
    table.to_csv(out, index=False)
    with pd.option_context("display.max_rows", 200, "display.width", 200):
        piv = table.pivot_table(index="var", columns=["action", "band"], values="crps_vs_lv", aggfunc="first")
        print("CRPS / 마지막 값 유지 MAE (1보다 작으면 기준선보다 좋음)")
        print(piv.round(3).to_string())
    print(f"저장: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
