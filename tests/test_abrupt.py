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


def test_extra_features_time_rules():
    from ventflow.evaluation.extra_features import comorbid_features, sedation_features, vaso_features, weaning_features

    t0 = pd.Timestamp("2150-01-02 12:00")
    h = pd.Timedelta(hours=1)
    ne = pd.DataFrame({"starttime": [t0 - 10 * h, t0 - 0.5 * h], "endtime": [t0 - 2 * h, t0 + 3 * h],
                       "ne_equivalent": [0.1, 0.5]})
    v = vaso_features(ne, t0)  # t₀ − 30분에 시작한 0.5는 t₀ − 1h 뒤라 쓰지 않는다
    assert v["x_vaso_now"] == 0.0 and v["x_vaso_max24"] == 0.1 and abs(v["x_vaso_hours24"] - 8) < 1e-9
    sed = pd.DataFrame({"group": ["propofol", "propofol", "opioid"],
                        "starttime": [t0 - 30 * h, t0 - 5 * h, t0 - 1 * h],
                        "endtime": [t0 - 20 * h, t0 + 5 * h, t0 + 1 * h],
                        "available_time": [t0 - 30 * h, t0 - 5 * h, t0 + 0.5 * h]})  # opioid는 t₀ 뒤에 저장
    s = sedation_features(sed, t0)
    assert abs(s["x_sed_propofol_hours24"] - (4 + 5)) < 1e-9 and s["x_sed_propofol_since"] == 0.0
    assert s["x_sed_opioid_hours24"] == 0.0 and np.isnan(s["x_sed_opioid_since"])
    w = pd.DataFrame({"group": ["sbt", "rsbi", "rsbi"], "charttime": [t0 - 3 * h, t0 - 2 * h, t0 + 1 * h],
                      "available_time": [t0 - 3 * h, t0 - 2 * h, t0 + 1 * h], "valuenum": [np.nan, 80.0, 150.0]})
    f = weaning_features(w, t0)
    assert f["x_wean_sbt_n24"] == 1 and f["x_wean_rsbi_last"] == 80.0 and f["x_wean_rsbi_since"] == 2.0
    assert f["x_wean_nif_n24"] == 0 and np.isnan(f["x_wean_nif_last"])
    com = pd.DataFrame({"hadm_id": [5], "n_prior_admissions": [2], "copd": [1], "asthma": [0], "chf": [0],
                        "neuromuscular": [0], "obesity": [1], "osa": [0], "ckd": [0]}).set_index("hadm_id")
    c = comorbid_features(com, 5)
    assert c["x_com_copd"] == 1 and c["x_com_n_prior"] == 2 and np.isnan(comorbid_features(com, 6)["x_com_copd"])


def test_compare_feature_sets_detects_signal():
    from ventflow.evaluation.abrupt import compare_feature_sets

    rng = np.random.default_rng(0)
    n = 1200
    sig = rng.normal(size=n)
    df = pd.DataFrame({"split": np.where(np.arange(n) < 900, "train", "val"), "action": 0,
                       "h_noise": rng.normal(size=n), "x_good": sig, "x_junk": rng.normal(size=n)})
    df["A"] = np.exp(0.8 * sig + rng.normal(0, 0.5, n))
    t = compare_feature_sets(df, ["h_noise"], {"+good": ["x_good"]}, "A", 0, n_boot=100).set_index("features")
    assert t.loc["+good", "d_auroc_lo"] > 0 and t.loc["+good", "spearman_val"] > 0.6
    t = compare_feature_sets(df, ["x_good"], {"+junk": ["x_junk"]}, "A", 0, n_boot=100).set_index("features")
    assert abs(t.loc["+junk", "d_spearman"]) < 0.05 and t.loc["+junk", "d_spearman_lo"] < 0.01


def test_compare_feature_sets_skips_constant_columns():
    from ventflow.evaluation.abrupt import compare_feature_sets

    rng = np.random.default_rng(1)
    n = 600
    df = pd.DataFrame({"split": np.where(np.arange(n) < 450, "train", "val"), "action": 0,
                       "h_a": rng.normal(size=n), "x_const": 0.0, "x_nan": np.nan})
    df["A"] = np.exp(rng.normal(size=n))
    t = compare_feature_sets(df, ["h_a"], {"+dead": ["x_const", "x_nan"]}, "A", 0, n_boot=20).set_index("features")
    assert t.loc["+dead", "n_extra"] == 0 and np.isfinite(t.loc["+dead", "spearman_val"])


def test_derived_features_pairing():
    from ventflow.evaluation.extra_features import derived_features

    hist = {"pao2": ([-5.0, -1.0], [80.0, 60.0]), "fio2": ([-8.0, -1.5], [0.4, 0.5]),
            "spo2": ([-1.0, -0.5], [99.0, 92.0]), "rr": ([-0.8], [23.0]),
            "paco2": ([-1.0], [50.0]), "minute_volume": ([-1.2], [8.0]),
            "tidal_volume_spontaneous": ([-2.0, -0.2], [400.0, 0.0]), "respiratory_rate_total": ([-2.1], [20.0])}
    f = derived_features(hist)
    # PaO₂ −5h: 직전 FiO₂(−8h)는 2시간 밖 → 짝 없음. −1h: FiO₂ 0.5(−1.5h) → 120
    assert f["x_der_pf_last"] == 120.0 and f["x_der_pf_n24"] == 1
    # SpO₂ 99는 빼고 92/0.5 = 184, RR 23(−0.8h) → ROX 8
    assert f["x_der_sf_last"] == 184.0 and abs(f["x_der_rox_last"] - 184 / 23) < 1e-9
    assert abs(f["x_der_vecorr_last"] - 8 * 50 / 40) < 1e-9
    # VT 400(−2h)와 RR 20(−2.1h) → 50. VT 0은 버리고, −0.2h의 RR 짝은 30분 밖
    assert f["x_fvt_last"] == 50.0 and f["x_fvt_n24"] == 1
    assert np.isnan(derived_features({})["x_der_pf_last"])


def test_compare_feature_sets_uses_maintain_rows():
    from ventflow.evaluation.abrupt import compare_feature_sets

    rng = np.random.default_rng(2)
    n_ext, n_mnt = 300, 3000  # 발관 학습 행만으로는 신호를 배우기 어렵고, 유지 사례에 같은 관계가 있다
    act = np.r_[np.zeros(n_ext + 150, int), np.ones(n_mnt, int)]
    split = np.r_[np.repeat("train", n_ext), np.repeat("val", 150), np.repeat("train", n_mnt)]
    sig = rng.normal(size=len(act))
    df = pd.DataFrame({"split": split, "action": act, "h_noise": rng.normal(size=len(act)), "x_good": sig})
    df["A"] = np.exp(0.8 * sig + rng.normal(0, 0.5, len(act)))
    both = compare_feature_sets(df, ["h_noise"], {"+good": ["x_good"]}, "A", 0, n_boot=50).set_index("features")
    assert both.loc["+good", "n_train"] == n_ext + n_mnt and both.loc["+good", "spearman_val"] > 0.6
    assert np.isfinite(both.loc["base", "seed_sd_spearman"])
    ext = compare_feature_sets(df, ["h_noise"], {"+good": ["x_good"]}, "A", 0, n_boot=50,
                               train_on="extubation").set_index("features")
    assert ext.loc["+good", "n_train"] == n_ext


def test_compare_event_sets_detects_signal():
    from ventflow.evaluation.abrupt import compare_event_sets

    rng = np.random.default_rng(3)
    n_tr_e, n_va_e, n_tr_m, n_va_m = 1200, 400, 3000, 800
    act = np.r_[np.zeros(n_tr_e + n_va_e, int), np.ones(n_tr_m + n_va_m, int)]
    split = np.r_[np.repeat("train", n_tr_e), np.repeat("val", n_va_e), np.repeat("train", n_tr_m), np.repeat("val", n_va_m)]
    sig = rng.normal(size=len(act))
    p = 1 / (1 + np.exp(-(-1.5 + 1.5 * sig)))
    df = pd.DataFrame({"split": split, "action": act, "h_noise": rng.normal(size=len(act)), "x_good": sig,
                       "y_respiratory_failure": (rng.random(len(act)) < p).astype(float)})
    t = compare_event_sets(df, ["h_noise"], {"+good": ["x_good"]}, "respiratory_failure", 0, n_boot=50, n_seeds=1)
    t = t.set_index(["eval", "features"])
    for ev in ("extubation", "maintain"):
        assert t.loc[(ev, "+good"), "d_auroc_lo"] > 0 and t.loc[(ev, "+good"), "auroc"] > 0.7
    assert compare_event_sets(df.assign(y_respiratory_failure=0.0), ["h_noise"], {}, "respiratory_failure", 0).empty


def test_summarize_head_metrics():
    from ventflow.evaluation.abrupt_head import summarize_head

    rng = np.random.default_rng(4)
    n = 2000
    mu = rng.normal(0, 0.6, n)
    s = mu + rng.normal(0, 0.8, n)  # 예측 평균 + 잔차(sd 0.8)
    action = np.r_[np.zeros(n // 2, int), np.ones(n // 2, int)]
    t = summarize_head(s, mu, np.full(n, 0.8), action, n_boot=50).set_index("action")
    assert t.loc["extubation", "spearman"] > 0.5 and abs(t.loc["maintain", "cover80"] - 0.8) < 0.05
    assert t.loc["extubation", "nll"] < t.loc["extubation", "nll_null"]
    assert t.loc["extubation", "spearman_lo"] < t.loc["extubation", "spearman"] < t.loc["extubation", "spearman_hi"]
