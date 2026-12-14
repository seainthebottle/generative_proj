"""Discrimination of the experiment 2 physiology classifier on validation.

The classifier scores how much a (noisy) 24-hour grid of its variables after t0 (HR, MAP, RR and SpO2 for the original
one) looks like an extubated patient's, given the last values before t0 (the LOCF center) and, when it was trained
with --context, the case before t0. Classifier guidance pushes the generated grid along its gradient,
so it can only steer generation toward what it can tell apart. This script reports its AUROC and log loss for the
actual decision on the validation cases at fixed noise levels tau of the FM path (tau = 1 is the actual grid,
tau = 0 pure noise around the center, where only the center part of the classifier is informative), with the
constant-rate log loss as reference. Several noise draws are averaged per tau.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ventflow.config import seed_everything, select_device  # noqa: E402
from ventflow.config.settings import PROJECT_ROOT  # noqa: E402
from ventflow.guidance.physiology import ClassifierData, load_physiology_classifier  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classifier", default="exp2_physiology")
    parser.add_argument("--taus", default="0,0.25,0.5,0.75,0.9,1")
    parser.add_argument("--draws", type=int, default=5, help="Noise draws per tau.")
    parser.add_argument("--k", type=int, help="Validation draws per case; default the classifier's training value (4).")
    parser.add_argument("--seed", type=int, help="Seed of the case draws; default the classifier's training seed (7).")
    parser.add_argument("--device", default="cpu", choices=("auto", "cuda", "mps", "cpu"))
    args = parser.parse_args(argv)
    device = select_device(args.device)
    classifier, payload = load_physiology_classifier(PROJECT_ROOT / "outputs" / args.classifier / "physiology.pt",
                                                     device)
    seed = args.seed if args.seed is not None else int(payload.get("seed", 7))
    k = args.k if args.k is not None else int(payload.get("k", 4))
    seed_everything(seed)
    data = ClassifierData(payload["base_run"], PROJECT_ROOT / "data" / "m1", PROJECT_ROOT / "data" / "m2",
                          device, seed, classifier.variables)
    if data.signature != payload["signature"]:
        parser.error("the classifier was trained for a different FM noise or feature space")
    y, center, context, target = data.dataset("val", k, seed + 2)  # the classifier's own validation cases
    labels = target.cpu().numpy()
    rate = labels.mean()
    constant = -(rate * np.log(rate) + (1 - rate) * np.log(1 - rate))
    rows = []
    generator = torch.Generator().manual_seed(seed + 11)
    with torch.no_grad():
        for tau in (float(t) for t in args.taus.split(",")):
            aurocs, losses = [], []
            for _ in range(args.draws if tau < 1 else 1):
                t = torch.full((len(y),), tau, device=device)
                logit = classifier(data.noisy(y, center, t, generator), center, t, context)
                aurocs.append(roc_auc_score(labels, logit.cpu().numpy()))
                losses.append(torch.nn.functional.binary_cross_entropy_with_logits(logit, target).item())
            rows.append({"tau": tau, "auroc": np.mean(aurocs), "auroc_sd": np.std(aurocs),
                         "log_loss": np.mean(losses), "constant_log_loss": constant})
    table = pd.DataFrame(rows).round(4)
    print(f"validation cases {len(labels)}, share with strategy 1 (ventilator kept) {rate:.3f}")
    print(table.to_string(index=False))
    out = PROJECT_ROOT / "outputs" / args.classifier / "classifier_auroc_val.csv"
    table.to_csv(out, index=False)
    print(f"saved {out.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
