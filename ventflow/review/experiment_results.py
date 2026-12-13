"""Read aggregate outputs of experiment 2 on the shared state and treatment paths (run_experiments.py).

Every arm generates the continuous variables on the paths drawn by re_v21 with the first state matched to the
decision, so only the continuous variables differ:
- re_v21: direct conditioning (the decision is an input);
- exp2_fm_base: decision-free FM that still sees the paths, whose first state carries the decision;
- exp2_fm_pathfree: decision-free FM that does not see the paths, so with guidance on the decision reaches the
  continuous variables only through the physiology classifier.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
from statistics import mean

PAGE_PATH = Path(__file__).with_suffix(".html")
SHARED = "_sharedpath_re_v21"
MAINTAIN = "_mm50"
GUIDED = "_physiology_exp2_physiology_w1"
# (run, guidance on, label shown above the run's columns)
CONDITIONS = (
    ("re_v21", False, "Direct conditioning"),
    ("exp2_fm_base", False, "Decision-free FM, sees paths"),
    ("exp2_fm_base", True, "Decision-free FM, sees paths"),
    ("exp2_fm_pathfree", False, "Decision-free FM, no paths"),
    ("exp2_fm_pathfree", True, "Decision-free FM, no paths"),
)


def _rows(path):
    try:
        with path.open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))
    except FileNotFoundError:
        return []


def _number(value):
    try:
        result = float(value)
    except (ValueError, TypeError):
        return None
    return result if math.isfinite(result) else None


def read_results(outputs: Path):
    results = []
    for model, enabled, label in CONDITIONS:
        directory = outputs / model
        suffix = f"val{SHARED}{GUIDED if enabled else ''}{MAINTAIN}_grid"
        diagnostics = _rows(directory / f"guidance_diagnostics_{suffix}.csv")
        scores = _rows(directory / f"heldout_forecast_{suffix}.csv") if diagnostics else []
        timings = {}
        for code, action in (("0", "extubation"), ("1", "maintain")):
            values = [_number(row.get("generation_seconds_per_case")) for row in diagnostics
                      if row.get("strategy") == code]
            finite = [value for value in values if value is not None]
            timings[action] = mean(finite) if finite else None
        metrics = []
        for row in scores:
            if not {"var", "band", "action", "crps"} <= row.keys() or row["var"] in {"death", "support_state"}:
                continue
            metrics.append({**{key: row[key] for key in ("var", "band", "action")},
                            **{key: _number(row.get(key)) for key in ("crps", "crps_vs_lvr", "patients")}})
        results.append({"model": model, "label": label, "guided": enabled, "metrics": metrics, "timings": timings,
                        "trained": (directory / "model.pt").is_file()})
    return results
