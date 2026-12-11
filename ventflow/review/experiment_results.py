"""Read aggregate outputs for the four physiology guidance comparisons."""
from __future__ import annotations

import csv
import math
import re
from pathlib import Path
from statistics import mean

PAGE_PATH = Path(__file__).with_suffix(".html")
CONDITIONS = (
    ("exp2_fm_base", False, None),
    ("exp2_fm_base", True, "physiology_retry.log"),
    ("re_v21", False, "physiology_off_retry.log"),
    ("re_v21", True, "physiology_on_retry.log"),
)
PROGRESS = re.compile(r"생성·채점[^\r\n]*?\|\s*(\d+)/(\d+)")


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


def _progress(path):
    try:
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - 32768))
            tail = stream.read().decode("utf-8", errors="replace")
    except FileNotFoundError:
        return None
    if "Traceback (most recent call last)" in tail:
        return {"error": True}
    matches = PROGRESS.findall(tail)
    if matches:
        done, total = map(int, matches[-1])
        return {"done": done, "total": total}
    return {}


def read_results(outputs: Path):
    results = []
    for model, enabled, log in CONDITIONS:
        directory = outputs / model
        mode = "exp2_physiology_w1" if enabled else "off"
        suffix = f"val_physiology_{mode}_grid"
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
        results.append({"model": model, "guided": enabled, "metrics": metrics, "timings": timings,
                        "progress": _progress(directory / log) if log and not metrics else None})
    return results
