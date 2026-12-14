"""Collect experiment 2 (extubation conditioning) results into one table.

Every arm is scored on the actual extubation cases of the split, with t0 at the extubation, against what each patient
actually showed in the next 24 hours, on three aspects:
- accuracy: the CRPS of the 12 continuous clinical variables at the measured times, as the ratio to the
  decision-matched probabilistic LOCF of the same queries (the last value before t0 plus the residuals of the train
  split's actual extubations, scripts/extubation_locf.py), geometric mean over variables with a patient-level
  bootstrap 95% interval. Below 1 means the model is better. Like both methods this baseline knows the decision, so a
  ratio below 1 means the history was used to tell patients apart. The ratio to the ordinary probabilistic LOCF
  (pooled train residuals, mostly ventilator kept) is kept as a secondary column;
- calibration: the share of actual values inside the generated 80% interval (target 0.80), averaged over the 10
  continuous variables (GCS motor and RASS are integer scores, so their intervals cover more by construction), and
  the median bias per variable;
- discrimination: the AUROC of the generated abrupt-change fraction for the actual abrupt change after extubation
  (report A.8), and for 24-hour reintubation and death the generated and observed rates, the Brier score of the
  per-case probability and, when saved, its AUROC.

The per-variable CRPS (patient mean, in the variable's unit), 80% coverage and median bias are written separately.
By default (--design shared) both methods generate the continuous variables on the same support-state and treatment
paths drawn by the direct-conditioning model, so reintubation and death are the same for both and only the continuous
variables differ; --design pathfree does the same with a decision-free FM that does not see those paths, so the
decision reaches its continuous variables only through the classifier; --design constrained summarizes the earlier
first-state-constraint runs. --strengths 1,2,4 adds one classifier guidance row per gradient scale (shared and
pathfree designs) and writes the tables with a _w1-2-4 suffix; --classifiers exp2_physiology,exp2_physiology_v2 does
the same per physiology classifier (suffix _exp2_physiology-exp2_physiology_v2).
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
SHARED = "_sharedpath_re_v21"
MAINTAIN = "_mm50"  # experiment 2 scores extubations only, so the shared-path runs keep just 50 maintain cases
DESIGNS = {
    # Main design: both methods generate the continuous variables on the same support-state and treatment paths,
    # drawn by the direct-conditioning model with its first state matched to the decision. On the state chain any
    # exact classifier is the indicator of the first state, so guidance there would only repeat that constraint;
    # the comparison is therefore how each method puts the decision into the continuous variables.
    "shared": (
        ("Direct conditioning", "re_v21", SHARED + MAINTAIN),
        # Decision-free FM plus the gradient of a separately trained physiology classifier (A.5).
        ("Classifier guidance", "exp2_fm_base", SHARED + "_physiology_exp2_physiology_w1" + MAINTAIN),
        # Same decision-free FM on the same paths without the gradient: what the guidance itself adds.
        ("Decision-free FM, no gradient", "exp2_fm_base", SHARED + MAINTAIN),
    ),
    # Same paths, but the decision-free FM's continuous generator does not see them (trained with the paths unknown),
    # so the decision reaches its continuous variables only through the classifier. Under "shared" the first state
    # already carries the decision to the decision-free FM, and the gradient adds it a second time.
    "pathfree": (
        ("Direct conditioning", "re_v21", SHARED + MAINTAIN),
        ("Classifier guidance", "exp2_fm_pathfree", SHARED + "_physiology_exp2_physiology_w1" + MAINTAIN),
        ("Decision-free FM, no gradient", "exp2_fm_pathfree", SHARED + MAINTAIN),
    ),
    # Earlier design: classifier guidance on the decision-free state chain, i.e. the first-state constraint.
    "constrained": (
        ("Direct conditioning", "re_v21", ""),
        ("Direct conditioning, no first-hour filter", "re_v21", "_nofilter"),
        ("Classifier guidance", "exp2_fm_base", "_constrained"),
        ("Classifier guidance, extubation weight 15", "exp2_fm_base_w15", "_constrained"),
    ),
}
REFERENCE = "Direct conditioning"
CLASSIFIER = "exp2_physiology"  # physiology classifier of the DESIGNS guidance arms
EVENTS = ("reintubation", "death")
EXTUBATION = 0  # action code of extubation in the query files
BANDS = [*CRPS_BANDS, ("0-24h", 0, 24)]
BAND_NAMES = [b for b, _, _ in BANDS]


KEYS = ["subject_id", "var", "time", "gap"]


def extubation_queries(path: Path, baseline: pd.DataFrame | None) -> pd.DataFrame:
    """Extubation queries of one arm; with the decision-matched baseline merged as lvx_crps when it is available."""
    d = pd.read_csv(path)
    d = d[(d.action == EXTUBATION) & ~d["var"].isin(NOT_PHYSIO)].copy()
    if baseline is not None:
        d["time"], d["gap"] = d.time.round(4), d.gap.round(4)
        n = len(d)
        d = d.merge(baseline, on=KEYS, how="left", validate="many_to_one")
        assert len(d) == n
    return d


def load_baseline(split: str) -> pd.DataFrame | None:
    path = OUTPUTS / f"baseline_locf_extubation_{split}.csv.gz"
    if not path.is_file():
        print(f"{path.name} missing: run scripts/extubation_locf.py --split {split} for the decision-matched LOCF.")
        return None
    b = pd.read_csv(path)
    b["time"], b["gap"] = b.time.round(4), b.gap.round(4)
    return b.drop_duplicates(KEYS)


def locf_ratio(d: pd.DataFrame, n_boot: int, seed: int, column: str = "lvr_crps") -> dict[str, str]:
    """Per band: geometric mean over variables of mean CRPS / mean baseline CRPS (patient means, queries with a last
    value), with a patient-level bootstrap 95% interval."""
    q = d[d[column].notna()].rename(columns={column: "base_crps"})
    ids = np.unique(q.subject_id)
    col = {s: i for i, s in enumerate(ids)}
    W = np.random.default_rng(seed).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=n_boot).astype(float)
    out = {}
    for band, lo, hi in BANDS:
        point, draws = [], []
        for _, g in q[(q.time > lo) & (q.time <= hi)].groupby("var"):
            pm = g.groupby("subject_id")[["crps", "base_crps"]].mean()
            if len(pm) < MIN_CELL:
                continue
            w = W[:, [col[s] for s in pm.index]]
            point.append(np.log(pm.crps.mean() / pm.base_crps.mean()))
            draws.append(np.log((w @ pm.crps.to_numpy()) / (w @ pm.base_crps.to_numpy())))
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


def arms(design: str, strengths: list[float], classifiers: list[str] | None = None) -> list[tuple[str, str, str]]:
    """The design's arms, with the classifier guidance arm repeated for every classifier and gradient scale.
    Labels name the scale when there are several and the classifier when it is not the default one."""
    classifiers = classifiers or [CLASSIFIER]
    out = []
    for label, run, suffix in DESIGNS[design]:
        tail = f"_physiology_{CLASSIFIER}_w1" + MAINTAIN
        if not suffix.endswith(tail):
            out.append((label, run, suffix))
            continue
        stem = suffix[: -len(tail)]
        for classifier in classifiers:
            for w in strengths:
                notes = ([classifier] if classifiers != [CLASSIFIER] else []) + ([f"w={w:g}"] if strengths != [1.0] else [])
                out.append((f"{label} ({', '.join(notes)})" if notes else label, run,
                            f"{stem}_physiology_{classifier}_w{w:g}{MAINTAIN}"))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="val", choices=("val", "test"))
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--design", choices=tuple(DESIGNS), default="shared",
                        help="shared: both methods on the same state and treatment paths (main); pathfree: the same paths, "
                             "but the decision-free FM does not see them; constrained: the earlier first-state "
                             "constraint on the decision-free state chain.")
    parser.add_argument("--strengths", default="1",
                        help="Comma-separated classifier gradient scales (evaluate --physiology-strength) for the "
                             "shared and pathfree designs; each gets its own Classifier guidance row, e.g. 1,2,4.")
    parser.add_argument("--classifiers", default=CLASSIFIER,
                        help="Comma-separated physiology classifier runs (evaluate --physiology-classifier) for the "
                             "shared and pathfree designs; each gets its own Classifier guidance rows.")
    parser.add_argument("--run-suffix", default="",
                        help="Suffix of every arm's run directory and of the summary files, e.g. _l3.")
    args = parser.parse_args(argv)
    tag = args.run_suffix
    name = tag + ("" if args.design == "shared" else f"_{args.design}")
    try:
        strengths = [float(w) for w in args.strengths.split(",")]
    except ValueError:
        parser.error("--strengths takes comma-separated numbers, e.g. 1,2,4")
    if any(not np.isfinite(w) or w <= 0 for w in strengths):
        parser.error("--strengths must be positive")
    if strengths != [1.0]:
        if args.design == "constrained":
            parser.error("--strengths applies to the shared and pathfree designs")
        name += "_w" + "-".join(f"{w:g}" for w in strengths)
    classifiers = [c.strip() for c in args.classifiers.split(",") if c.strip()]
    if not classifiers:
        parser.error("--classifiers needs at least one run")
    if classifiers != [CLASSIFIER]:
        if args.design == "constrained":
            parser.error("--classifiers applies to the shared and pathfree designs")
        name += "_" + "-".join(classifiers)

    rows, per_var, cases = [], [], {}
    baseline = load_baseline(args.split)
    for label, run, suffix in arms(args.design, strengths, classifiers):
        run += tag
        queries = OUTPUTS / run / f"heldout_queries_{args.split}{suffix}_grid.csv.gz"
        if not queries.is_file():
            rows.append({"method": label, "status": f"missing {queries.relative_to(OUTPUTS.parent)}"})
            continue
        d = extubation_queries(queries, baseline)
        row = {"method": label}
        if baseline is not None:
            row.update({f"crps_vs_extubation_locf_{b}": v
                        for b, v in locf_ratio(d, args.n_boot, args.seed, "lvx_crps").items()})
        row.update({f"crps_vs_locf_{b}": v for b, v in locf_ratio(d, args.n_boot, args.seed).items()})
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
    if not per_var:
        print("\n".join(r["status"] for r in rows))
        print("No arm has results yet; nothing written.")
        return 1
    summary = pd.DataFrame(rows)
    path = OUTPUTS / f"exp2_summary{name}_{args.split}.csv"
    summary.to_csv(path, index=False)
    print("Actual extubation cases, t0 at the extubation. crps_vs_extubation_locf: CRPS / decision-matched probabilistic "
          "LOCF CRPS (train extubation residuals); crps_vs_locf: the same against the ordinary probabilistic LOCF. "
          "Geometric mean over the 12 variables (below 1 = model better). coverage80: share of actual values in the generated 80% "
          "interval (target 0.80). abrupt_auroc: generated abrupt-change fraction vs actual abrupt change. Events: "
          "generated vs observed 24-hour rate and Brier of the per-case probability.")
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(summary.to_string(index=False))

    var_path = OUTPUTS / f"exp2_by_variable{name}_{args.split}.csv"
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
