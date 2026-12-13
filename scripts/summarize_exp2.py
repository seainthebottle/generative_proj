"""Collect experiment 2 (extubation conditioning) results into one table.

Every row is scored on the actual extubation cases of the split, against what was observed:
- the six-state Brier of the hourly support states (lower is better), reported as is. The observed-rate row
  predicts the hourly state proportions of the extubated cases in this split for everyone; it already knows the
  decision, so it is a reference point and not a denominator;
- the generated 24-hour reintubation and death rates next to the observed rates;
- the AUROC of the per-case generated probability for the actual reintubation or death. A constant prediction
  scores 0.5, so this measures patient-level discrimination whatever the reference knows.

Two views are written:
- each arm on its own scored cases;
- all arms on the cases every available arm scored, with the paired patient-level bootstrap difference in
  Brier against the decision-free FM (the effect of conditioning) and against direct conditioning.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

OUTPUTS = Path(__file__).resolve().parents[1] / "outputs"
ARMS = (  # (label, run directory, file suffix, diagnostics file prefix); variants follow their method
    ("Decision-free FM, no conditioning", "exp2_fm_base", "", "generation"),
    ("Direct conditioning", "re_v21", "", "generation"),
    ("Direct conditioning, no first-hour filter", "re_v21", "_nofilter", "generation"),
    ("Classifier guidance", "exp2_guided", "", "guidance"),
    ("Classifier guidance, extubation weight 15", "exp2_guided_w15", "", "guidance"),
    ("Classifier guidance, exact classifier (state-constrained)", "exp2_fm_base", "_constrained", "guidance"),
    ("Classifier guidance, exact classifier, extubation weight 15", "exp2_fm_base_w15", "_constrained", "guidance"),
)
REFERENCE = "Direct conditioning"
UNCONDITIONED = "Decision-free FM, no conditioning"
BANDS = ("0-1h", "0-6h", "6-12h", "12-24h")
EVENTS = ("reintubation", "death")


def paired_brier_difference(arm: pd.DataFrame, ref: pd.DataFrame, n_boot: int, seed: int) -> str:
    """Brier(arm) − Brier(ref) on the same cases, patient means, with a patient-level bootstrap 95% interval."""
    m = arm.merge(ref[["case", "brier"]], on="case", suffixes=("", "_ref"))
    pm = m.groupby("subject_id")[["brier", "brier_ref"]].mean()
    d = (pm.brier - pm.brier_ref).to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(d), size=(n_boot, len(d)))
    lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
    return f"{d.mean():+.4f} ({lo:+.4f}, {hi:+.4f})"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="val", choices=("val", "test"))
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--run-suffix", default="",
                        help="Suffix of every arm's run directory and of the summary files, e.g. _l3.")
    args = parser.parse_args(argv)
    tag = args.run_suffix

    rows, cases, event_cases, base_row = [], {}, {}, None
    for label, run, suffix, diag in ARMS:
        run += tag
        brier = OUTPUTS / run / f"heldout_state_brier_{args.split}{suffix}_grid.csv"
        if not brier.is_file():
            rows.append({"method": label, "status": f"missing {brier.relative_to(OUTPUTS.parent)}"})
            continue
        table = pd.read_csv(brier)
        table = table[table.action == "extubation"].set_index("band")
        row = {"method": label, "patients": table.loc["0-1h", "patients"]}
        for band in BANDS:
            row[f"brier_{band}"] = table.loc[band, "brier"]
        if label == REFERENCE:
            base_row = {"method": "Observed-rate reference (knows the decision)",
                        **{f"brier_{band}": table.loc[band, "brier_base"] for band in BANDS}}
        events = OUTPUTS / run / f"heldout_events_{args.split}{suffix}_grid.csv"
        if events.is_file():
            e = pd.read_csv(events)
            e = e[e.action == "extubation"].set_index("event")
            for ev in EVENTS:
                if ev in e.index:
                    row[f"{ev}_generated"] = e.loc[ev, "predicted"]
                    row[f"{ev}_observed"] = e.loc[ev, "observed_rate"]
                    row[f"{ev}_brier"] = e.loc[ev, "brier"]
                    if "auroc" in e:
                        row[f"{ev}_auroc"] = e.loc[ev, "auroc"]
        diagnostics = OUTPUTS / run / f"{diag}_diagnostics_{args.split}{suffix}_grid.csv"
        if diagnostics.is_file():
            d = pd.read_csv(diagnostics)
            d = d[d.observed == 0]
            row["discard_frac"] = round(float(d.discard_frac.mean()), 3)
            if "ess_frac" in d:
                row["ess_frac"] = round(float(d.ess_frac.mean()), 3)
        per_case = OUTPUTS / run / f"heldout_state_brier_cases_{args.split}{suffix}_grid.csv"
        if per_case.is_file():
            c = pd.read_csv(per_case)
            cases[label] = c[c.action == "extubation"]
        rows.append(row)
    if base_row is not None:
        rows.insert(0, base_row)
    own = pd.DataFrame(rows)
    own.to_csv(OUTPUTS / f"exp2_summary{tag}_{args.split}.csv", index=False)
    print("Extubation cases, each arm on its own cases. Brier: six hourly states, patient means (lower is better). "
          "Event columns: generated vs observed 24-hour rate, and AUROC of the per-case probability (0.5 = no "
          "patient-level discrimination).")
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(own.to_string(index=False))

    if len(cases) < 2:
        print("Per-case files are missing; re-run the evaluations to compare arms on common cases.")
        return 0
    common = set.intersection(*(set(c.case) for c in cases.values()))
    paired = []
    for label, c in cases.items():
        row = {"method": label, "cases": len(common)}
        for band in BANDS:
            a = c[(c.band == band) & c.case.isin(common)]
            row[f"brier_{band}"] = round(float(a.groupby("subject_id").brier.mean().mean()), 4)
            for name, ref_label in (("vs_unconditioned", UNCONDITIONED), ("vs_direct", REFERENCE)):
                if ref_label in cases and label != ref_label:
                    r = cases[ref_label]
                    r = r[(r.band == band) & r.case.isin(common)]
                    row[f"diff_{name}_{band}"] = paired_brier_difference(a, r, args.n_boot, args.seed)
        paired.append(row)
    paired = pd.DataFrame(paired)
    path = OUTPUTS / f"exp2_summary_common{tag}_{args.split}.csv"
    paired.to_csv(path, index=False)
    print(f"\nSame {len(common)} extubation cases for every arm. diff = Brier(arm) − Brier(reference), "
          "negative is better, paired patient bootstrap 95% interval.")
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(paired.to_string(index=False))
    print(f"Saved {OUTPUTS / f'exp2_summary{tag}_{args.split}.csv'} and {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
