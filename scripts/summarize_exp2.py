"""Collect experiment 2 (extubation conditioning) results into one table.

Every arm is scored on the actual extubation cases of the split, with t0 at the extubation, against what each patient
actually showed in the next 24 hours, on three aspects:
- accuracy: the CRPS of the 12 continuous clinical variables at the measured times, as the ratio to the probabilistic
  LOCF of the same queries (the last value before t0 plus train residuals; it does not use the decision), geometric
  mean over variables with a patient-level bootstrap 95% interval. Below 1 means the model is better;
- calibration: the share of actual values inside the generated 80% interval (target 0.80), averaged over the 10
  continuous variables (GCS motor and RASS are integer scores, so their intervals cover more by construction), and
  the median bias per variable;
- discrimination: the AUROC of the generated abrupt-change fraction for the actual abrupt change after extubation
  (report A.8), and for 24-hour reintubation and death the generated and observed rates, the Brier score of the
  per-case probability and, when saved, its AUROC.

The per-variable CRPS (patient mean, in the variable's unit), 80% coverage and median bias are written separately.
When per-case event probabilities are saved, the event Brier difference against direct conditioning gets a paired
patient-level bootstrap 95% interval.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ventflow.evaluation.forecast import BANDS as CRPS_BANDS, MIN_CELL, NOT_PHYSIO, ORDINAL  # noqa: E402

OUTPUTS = Path(__file__).resolve().parents[1] / "outputs"
ARMS = (  # (label, run directory, file suffix); variants follow their method
    ("Direct conditioning", "re_v21", ""),
    ("Direct conditioning, no first-hour filter", "re_v21", "_nofilter"),
    # Classifier guidance on the decision-free state chain. The decision is the first support state, so the
    # classifier p(a | s_1, H) is its indicator and guidance renormalises the first step (report A.5).
    ("Classifier guidance", "exp2_fm_base", "_constrained"),
    ("Classifier guidance, extubation weight 15", "exp2_fm_base_w15", "_constrained"),
)
REFERENCE = "Direct conditioning"
EVENTS = ("reintubation", "death")
EXTUBATION = 0  # action code of extubation in the query files
BANDS = [*CRPS_BANDS, ("0-24h", 0, 24)]
BAND_NAMES = [b for b, _, _ in BANDS]


def extubation_queries(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path)
    return d[(d.action == EXTUBATION) & ~d["var"].isin(NOT_PHYSIO)]


def locf_ratio(d: pd.DataFrame, n_boot: int, seed: int) -> dict[str, str]:
    """Per band: geometric mean over variables of mean CRPS / mean probabilistic-LOCF CRPS (patient means, queries
    with a last value), with a patient-level bootstrap 95% interval."""
    q = d[d.lvr_crps.notna()]
    ids = np.unique(q.subject_id)
    col = {s: i for i, s in enumerate(ids)}
    W = np.random.default_rng(seed).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=n_boot).astype(float)
    out = {}
    for band, lo, hi in BANDS:
        point, draws = [], []
        for _, g in q[(q.time > lo) & (q.time <= hi)].groupby("var"):
            pm = g.groupby("subject_id")[["crps", "lvr_crps"]].mean()
            if len(pm) < MIN_CELL:
                continue
            w = W[:, [col[s] for s in pm.index]]
            point.append(np.log(pm.crps.mean() / pm.lvr_crps.mean()))
            draws.append(np.log((w @ pm.crps.to_numpy()) / (w @ pm.lvr_crps.to_numpy())))
        if point:
            lo_, hi_ = np.nanquantile(np.exp(np.mean(draws, axis=0)), [0.025, 0.975])
            out[band] = f"{np.exp(np.mean(point)):.3f} ({lo_:.3f}, {hi_:.3f})"
    return out


def by_variable(d: pd.DataFrame) -> pd.DataFrame:
    """Per variable and band: patient mean CRPS (variable's unit), 80% coverage and median bias."""
    rows = []
    for var, g in d.groupby("var"):
        for band, lo, hi in BANDS:
            x = g[(g.time > lo) & (g.time <= hi)]
            if x.subject_id.nunique() < MIN_CELL:
                continue
            pm = x.groupby("subject_id")[["crps", "covered", "bias"]].mean().mean()
            rows.append({"var": var, "band": band, "crps": round(float(pm.crps), 4),
                         "coverage80": round(float(pm.covered), 3), "bias": round(float(pm.bias), 4)})
    return pd.DataFrame(rows)


def event_brier_difference(arm: pd.DataFrame, ref: pd.DataFrame, n_boot: int, seed: int) -> str:
    """Brier(arm) − Brier(ref) of one event on the same cases, patient means, patient-level bootstrap 95% interval."""
    m = arm.merge(ref[["case", "p"]], on="case", suffixes=("", "_ref"))
    m = m[m.observed.notna()]
    d = m.assign(d=(m.p - m.observed) ** 2 - (m.p_ref - m.observed) ** 2).groupby("subject_id").d.mean().to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(d), size=(n_boot, len(d)))
    lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
    return f"{d.mean():+.4f} ({lo:+.4f}, {hi:+.4f})"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="val", choices=("val", "test"))
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--run-suffix", default="",
                        help="Suffix of every arm's run directory and of the summary files, e.g. _l3.")
    args = parser.parse_args(argv)
    tag = args.run_suffix

    rows, per_var, cases = [], [], {}
    for label, run, suffix in ARMS:
        run += tag
        queries = OUTPUTS / run / f"heldout_queries_{args.split}{suffix}_grid.csv.gz"
        if not queries.is_file():
            rows.append({"method": label, "status": f"missing {queries.relative_to(OUTPUTS.parent)}"})
            continue
        d = extubation_queries(queries)
        row = {"method": label, **{f"crps_vs_locf_{b}": v for b, v in locf_ratio(d, args.n_boot, args.seed).items()}}
        v = by_variable(d).assign(method=label)
        per_var.append(v)
        whole = v[v.band == "0-24h"]
        row["coverage80_continuous"] = round(float(whole[~whole["var"].isin(ORDINAL)].coverage80.mean()), 3)
        row["coverage80_all"] = round(float(whole.coverage80.mean()), 3)
        tail = OUTPUTS / run / f"heldout_abrupt_tail_{args.split}{suffix}_grid.csv"
        if tail.is_file():
            t = pd.read_csv(tail)
            t = t[t.action == "extubation"].iloc[0]
            row.update(abrupt_observed=t.actual_over_rate, abrupt_generated=t.gen_over_rate, abrupt_auroc=t.auroc_gen_over)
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
        per_case = OUTPUTS / run / f"heldout_events_cases_{args.split}{suffix}_grid.csv"
        if per_case.is_file():
            c = pd.read_csv(per_case)
            cases[label] = c[c.action == "extubation"]
        rows.append(row)

    if REFERENCE in cases:
        for row in rows:
            label = row["method"]
            if label not in cases or label == REFERENCE:
                continue
            a, r = cases[label], cases[REFERENCE]
            for ev in EVENTS:
                row[f"{ev}_brier_diff"] = event_brier_difference(
                    a[a.event == ev], r[r.event == ev], args.n_boot, args.seed)
    summary = pd.DataFrame(rows)
    path = OUTPUTS / f"exp2_summary{tag}_{args.split}.csv"
    summary.to_csv(path, index=False)
    print("Actual extubation cases, t0 at the extubation. crps_vs_locf: CRPS / probabilistic LOCF CRPS, geometric mean "
          "over the 12 variables (below 1 = model better). coverage80: share of actual values in the generated 80% "
          "interval (target 0.80). abrupt_auroc: generated abrupt-change fraction vs actual abrupt change. Events: "
          "generated vs observed 24-hour rate and Brier of the per-case probability.")
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(summary.to_string(index=False))

    var_path = OUTPUTS / f"exp2_by_variable{tag}_{args.split}.csv"
    if per_var:
        table = pd.concat(per_var).pivot_table(index=["var", "band"], columns="method",
                                               values=["crps", "coverage80", "bias"])
        order = pd.MultiIndex.from_tuples(sorted(table.index, key=lambda k: (k[0], BAND_NAMES.index(k[1]))),
                                          names=["var", "band"])
        table = table.reindex(index=order)
        table.to_csv(var_path)
        print("\nBy variable: patient mean CRPS (variable's unit), 80% coverage, median bias (generated − actual).")
        with pd.option_context("display.width", 250, "display.max_columns", 40):
            print(table.xs("0-24h", level="band").to_string())
    print(f"Saved {path} and {var_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
