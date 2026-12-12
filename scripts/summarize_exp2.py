"""Collect experiment 2 (extubation conditioning) results into one table.

Every row is scored on the actual extubation cases of the split. The Brier baseline predicts, for every case,
the hourly proportion of support states observed after extubation in that same split, so it already knows the
decision. A skill above 0 therefore means the method separates patients beyond the decision itself; the effect of
conditioning is the gap to the decision-free row.

Two views are written:
- each arm on its own scored cases, with the patient-level bootstrap interval from evaluate;
- all arms on the cases every available arm scored, with the same per-case baseline (taken from the reference
  arm), and the paired patient-level bootstrap difference in skill against the reference arm.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

OUTPUTS = Path(__file__).resolve().parents[1] / "outputs"
ARMS = (  # (label, run directory, file suffix, diagnostics file prefix)
    ("Decision-free FM, no conditioning", "exp2_fm_base", "", "generation"),
    ("Direct conditioning", "re_v21", "", "generation"),
    ("Direct conditioning, no first-hour filter", "re_v21", "_nofilter", "generation"),
    ("State-constrained conditioning", "exp2_fm_base", "_constrained", "guidance"),
    ("Post-hoc resampling", "exp2_guided", "", "guidance"),
    ("State-constrained conditioning, extubation weight 15", "exp2_fm_base_w15", "_constrained", "guidance"),
    ("Post-hoc resampling, extubation weight 15", "exp2_guided_w15", "", "guidance"),
)
REFERENCE = "Direct conditioning"
BANDS = ("0-1h", "0-6h", "12-24h")


def paired_difference(arm: pd.DataFrame, ref: pd.DataFrame, n_boot: int, seed: int) -> tuple[float, float, float]:
    """Skill(arm) − skill(ref) on the same cases and baseline, with a patient-level bootstrap 95% interval."""
    m = arm.merge(ref[["case", "brier", "brier_base"]], on="case", suffixes=("", "_ref"))
    pm = m.groupby("subject_id")[["brier", "brier_ref", "brier_base_ref"]].mean()
    a, r, base = (pm[c].to_numpy() for c in ("brier", "brier_ref", "brier_base_ref"))
    diff = float((r.mean() - a.mean()) / base.mean())  # (1 − a/base) − (1 − r/base)
    idx = np.random.default_rng(seed).integers(0, len(pm), size=(n_boot, len(pm)))
    boot = (r[idx].mean(1) - a[idx].mean(1)) / base[idx].mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return diff, float(lo), float(hi)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="val", choices=("val", "test"))
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)

    rows, cases = [], {}
    for label, run, suffix, diag in ARMS:
        brier = OUTPUTS / run / f"heldout_state_brier_{args.split}{suffix}_grid.csv"
        if not brier.is_file():
            rows.append({"method": label, "status": f"missing {brier.relative_to(OUTPUTS.parent)}"})
            continue
        table = pd.read_csv(brier)
        table = table[table.action == "extubation"].set_index("band")
        row = {"method": label, "patients": table.loc["0-1h", "patients"]}
        for band in BANDS:
            row[f"skill_{band}"] = table.loc[band, "skill"]
            if "skill_lo" in table:
                row[f"ci_{band}"] = f"{table.loc[band, 'skill_lo']:.3f}, {table.loc[band, 'skill_hi']:.3f}"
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
    own = pd.DataFrame(rows)
    own.to_csv(OUTPUTS / f"exp2_summary_{args.split}.csv", index=False)
    print("Extubation cases, each arm on its own cases. Baseline = observed hourly state proportions after "
          "extubation in this split (it already knows the decision).")
    print(own.to_string(index=False))

    if REFERENCE not in cases or len(cases) < 2:
        print("Per-case files are missing; re-run the evaluations to compare arms on common cases.")
        return 0
    common = set.intersection(*(set(c.case) for c in cases.values()))
    ref = cases[REFERENCE]
    paired = []
    for label, c in cases.items():
        row = {"method": label, "cases": len(common)}
        for band in BANDS:
            a = c[(c.band == band) & c.case.isin(common)]
            r = ref[(ref.band == band) & ref.case.isin(common)]
            m = a.merge(r[["case", "brier_base"]], on="case", suffixes=("_own", ""))
            pm = m.groupby("subject_id")[["brier", "brier_base"]].mean()
            row[f"skill_{band}"] = round(float(1 - pm.brier.mean() / pm.brier_base.mean()), 4)
            if label != REFERENCE:
                diff, lo, hi = paired_difference(a, r, args.n_boot, args.seed)
                row[f"diff_vs_direct_{band}"] = f"{diff:+.4f} ({lo:+.4f}, {hi:+.4f})"
        paired.append(row)
    paired = pd.DataFrame(paired)
    path = OUTPUTS / f"exp2_summary_common_{args.split}.csv"
    paired.to_csv(path, index=False)
    print(f"\nSame {len(common)} extubation cases for every arm, baseline from '{REFERENCE}'. "
          "diff_vs_direct = skill(arm) − skill(direct), paired patient bootstrap 95% interval.")
    print(paired.to_string(index=False))
    print(f"Saved {OUTPUTS / f'exp2_summary_{args.split}.csv'} and {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
