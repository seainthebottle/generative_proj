"""Decision-matched probabilistic LOCF baseline for experiment 2 (actual extubations).

The ordinary probabilistic LOCF (ventflow.evaluation.forecast.ResidualLOCF, fitted by ventflow.evaluate) adds residuals
pooled over the whole train split, where almost every decision point keeps the ventilator, so it predicts that nothing
changes. After an extubation sedation stops and oxygen support changes, so that baseline is wrong by construction for
RASS, GCS motor or FiO2. This baseline knows the decision as both experiment 2 methods do: the last value before t0
plus the residual (y - last value) distribution of the train split's actual extubations, by variable and time since
the last observation. It uses no evaluation data and nothing of the history but the last value, so a model that beats
it has used the history to tell patients apart.

The baseline does not depend on the generator, so it is computed once per split and merged into every arm's query file
by scripts/summarize_exp2.py (keys: subject, variable, query time and gap).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ventflow.evaluate import _observed  # noqa: E402
from ventflow.evaluation.forecast import GAP_EDGES, ResidualLOCF  # noqa: E402
from ventflow.features.dataset import CaseAssembler, FeatureSpace, build_target_obs  # noqa: E402
from ventflow.train import load_inputs  # noqa: E402

EXTUBATION = 0


def baseline_path(split: str) -> Path:
    return PROJECT_ROOT / "outputs" / f"baseline_locf_extubation_{split}.csv.gz"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="re_v21", help="Run whose feature space defines the queries.")
    parser.add_argument("--split", default="val", choices=("val", "test"))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--m1", default=str(PROJECT_ROOT / "data" / "m1"))
    parser.add_argument("--m2", default=str(PROJECT_ROOT / "data" / "m2"))
    args = parser.parse_args(argv)

    import torch

    extra = torch.load(PROJECT_ROOT / "outputs" / args.run / "model.pt", map_location="cpu",
                       weights_only=False).get("extra", {})
    fs = FeatureSpace.from_dict(extra["feature_space"])
    cases, hourly, stays, obs, fio2, vent, text = load_inputs(
        Path(args.m1), Path(args.m2), extra.get("limit_patients"), args.seed)
    asm = CaseAssembler(fs, obs, build_target_obs(obs, fio2, vent, text), hourly, cases, stays)
    from tqdm import tqdm

    split, action = cases.split.to_numpy(), cases.action.to_numpy()
    train = np.flatnonzero((split == "train") & (action == EXTUBATION))
    parts = [_observed(asm.example(i, rng=None), fs) for i in tqdm(train, desc="train extubations", unit="case")]
    cat = lambda k: np.concatenate([o[k] for o in parts])  # noqa: E731
    lvx = ResidualLOCF.fit(cat("names"), cat("raw"), cat("last"), cat("gap"))
    out = baseline_path(args.split)
    out.with_suffix("").with_suffix(".json").write_text(json.dumps(
        {"train_extubations": len(train), "gap_edges_h": [float(x) for x in GAP_EDGES],
         "quantiles": lvx.to_dict()}), encoding="utf-8")

    rows = []
    for i in tqdm(np.flatnonzero((split == args.split) & (action == EXTUBATION)), desc=f"{args.split} extubations"):
        ex = asm.example(i, rng=None)
        o = _observed(ex, fs)
        rows.append(pd.DataFrame({"subject_id": ex.group_id, "var": o["names"], "time": ex.query_time,
                                  "gap": o["gap"], "lvx_crps": lvx.crps(o["names"], o["raw"], o["last"], o["gap"])}))
    df = pd.concat(rows, ignore_index=True)
    df.to_csv(out, index=False)
    print(f"Decision-matched probabilistic LOCF: {len(train):,} train extubations, {len(rows):,} {args.split} "
          f"extubations, {len(df):,} queries -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
