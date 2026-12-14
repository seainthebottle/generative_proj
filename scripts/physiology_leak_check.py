"""Look for decision leaks in the physiology classifier inputs on validation.

The improved classifier (--variables with RASS, GCS motor and temperature, --context) separates extubation from
ventilator kept almost perfectly, even from the context alone. This script ranks every input by how well it alone
tells the two decisions apart (univariate AUROC, oriented so that 0.5 is no signal and 1 perfect):
- context: each anchor (last value, log1p age, observed flag) of the continuous outputs, each static feature and
  each category of the last-hour treatment before t0 per therapy channel, with its share in each decision;
- grid: per classifier variable, the 24-hour mean of the filled grid, the number of hours whose filled value changes
  (with last-value filling this follows how often the variable is charted) and the number of hours with an actual
  measurement after t0.
A measurement-frequency feature or a treatment category near 1 points at a leak rather than physiology.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ventflow.config import seed_everything, select_device  # noqa: E402
from ventflow.config.settings import PROJECT_ROOT  # noqa: E402
from ventflow.data.therapy import CHANNEL_NAMES  # noqa: E402
from ventflow.features.dataset import sample_cases  # noqa: E402
from ventflow.guidance.grid import GRID_HOURS, measurement_mask, observed_grid  # noqa: E402
from ventflow.guidance.physiology import ClassifierData, case_context  # noqa: E402

VARIABLES = ("hr", "map", "rr", "spo2", "temperature", "rass", "gcs_motor")


def oriented_auroc(labels: np.ndarray, values: np.ndarray) -> float:
    if np.allclose(values, values[0]):
        return 0.5
    a = roc_auc_score(labels, values)
    return max(a, 1 - a)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="exp2_fm_base")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--top", type=int, default=25)
    args = parser.parse_args(argv)
    seed_everything(args.seed)
    device = select_device("cpu")
    data = ClassifierData(args.base, PROJECT_ROOT / "data" / "m1", PROJECT_ROOT / "data" / "m2", device, args.seed,
                          VARIABLES)
    fs = data.fs
    # every therapy channel, also those the classifier leaves out, to show why they are left out
    spec = {**data.context_spec, "therapy_channels": list(range(len(data.context_spec["therapy_sizes"])))}
    # the classifier's validation cases, drawn as in ClassifierData.dataset
    rng = np.random.default_rng(args.seed + 2)
    examples = [data.assembler.example(p, rng) for p in sample_cases(data.cases, "val", args.k, rng)]
    labels = np.array([ex.strategy for ex in examples])
    extubation = labels == 0
    print(f"validation cases {len(labels)}: extubation {extubation.sum()}, ventilator kept {(~extubation).sum()}")

    names = []
    inverse = {code: name for name, code in fs.out_codes.items()}
    for code in spec["anchor_codes"]:
        names += [f"anchor {inverse[code]} {part}" for part in ("value", "log1p age", "observed")]
    names += [f"static {name}" for name in fs.static_num[: spec["static_dim"]]]
    channels = CHANNEL_NAMES if len(CHANNEL_NAMES) == len(spec["therapy_sizes"]) else \
        [f"channel {k}" for k in range(len(spec["therapy_sizes"]))]
    for channel, size in zip(channels, spec["therapy_sizes"]):
        names += [f"last-hour {channel} = {c}" for c in range(size)]
    context = case_context(examples, spec)
    rows = []
    for j, name in enumerate(names):
        x = context[:, j]
        rows.append({"input": name, "auroc": oriented_auroc(labels, x),
                     "extubation_mean": float(x[extubation].mean()), "kept_mean": float(x[~extubation].mean())})

    codes = [fs.out_codes[v] for v in VARIABLES]
    grids = np.stack([observed_grid(ex, codes) for ex in examples])  # [N, T, V]
    measured = np.stack([measurement_mask(ex, codes) for ex in examples])
    for v, name in enumerate(VARIABLES):
        g = grids[:, :, v]
        features = {"24h mean (filled grid)": g.mean(1),
                    "hours whose filled value changes": (np.abs(np.diff(g, axis=1)) > 1e-6).sum(1),
                    "hours with a measurement": measured[:, :, v].sum(1)}
        for feature, x in features.items():
            rows.append({"input": f"grid {name}: {feature}", "auroc": oriented_auroc(labels, x),
                         "extubation_mean": float(x[extubation].mean()), "kept_mean": float(x[~extubation].mean())})

    table = pd.DataFrame(rows).sort_values("auroc", ascending=False)
    out = PROJECT_ROOT / "outputs" / "physiology_leak_check_val.csv"
    table.round(4).to_csv(out, index=False)
    with pd.option_context("display.width", 160, "display.max_colwidth", 60):
        print(table.head(args.top).round(3).to_string(index=False))
        print("\ngrid inputs:")
        print(table[table.input.str.startswith("grid")].round(3).to_string(index=False))
    print(f"saved {out.relative_to(PROJECT_ROOT)} ({len(GRID_HOURS)} grid hours)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
