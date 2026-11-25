"""급변 가정 검증(ventflow.evaluation.abrupt). 합성 자료만 쓴다."""

import numpy as np
import pandas as pd

from ventflow.evaluation.abrupt import (
    VARS, change_features, compare, composite, fit_scale, history_features, window_stats,
)


def test_window_stats():
    mu, sd, n = window_stats([-7, -5, -3, -1, 0.0], [100, 1, 2, 3, 4], -6, 0, True)
    assert n == 4 and mu == 2.5 and abs(sd - np.std([1, 2, 3, 4], ddof=1)) < 1e-9
    mu, sd, n = window_stats([0.0, 0.5, 6.0, 6.5], [9, 1, 2, 9], 0, 6, False)  # (0, 6]
    assert n == 2 and mu == 1.5 and np.isnan(sd)


def _display(rng, jump=0.0, noise_post=1.0):
    h = np.arange(-6, 0.1, 0.5)
    f = np.arange(0.5, 6.1, 0.5)
    hist = {v: [h.tolist(), (80 + rng.normal(0, 1, len(h))).tolist()] for v in VARS}
    act = {v: [f.tolist(), (80 + jump + rng.normal(0, noise_post, len(f))).tolist()] for v in VARS}
    return {"history": hist, "actual": act}


def test_flat_vs_abrupt_composite():
    rng = np.random.default_rng(0)
    flat = pd.DataFrame([change_features(_display(rng)) for _ in range(200)])
    sc = fit_scale(flat, [c for c in flat.columns])
    abrupt = pd.DataFrame([change_features(_display(rng, jump=15, noise_post=6)) for _ in range(50)])
    a_flat, a_abr = composite(flat, sc), composite(abrupt, sc)
    assert np.median(a_abr) > 5 * np.median(a_flat)
    c = compare(a_abr, a_flat)
    assert c["ext_over_mnt_p95"] > 0.9 and c["n_ext"] == 50
    assert set(compare(a_abr[:5], a_flat).keys()) == {"n_ext", "n_mnt"}  # 작은 집단은 분위수를 내지 않는다


def test_change_features_variance_and_history():
    rng = np.random.default_rng(1)
    d = _display(rng, jump=0, noise_post=10)
    f = change_features(d)
    assert f["hr_lsr"] > 1.0 and abs(f["hr_dmu"]) < 10  # 평균은 비슷하고 변동이 커짐
    h = history_features(d)
    assert np.isfinite(h["h_hr_last"]) and h["h_hr_n6"] == 13 and np.isfinite(h["h_hr_slope6"])
    del d["history"]["pao2"]
    assert np.isnan(change_features(d)["pao2_dmu"]) and np.isnan(history_features(d)["h_pao2_last"])
