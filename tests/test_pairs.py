"""결합 구조 진단(evaluation/pairs.py). 합성 궤적만 쓴다."""

import numpy as np

from ventflow.evaluation.pairs import PairAccumulator, case_pairs


def _traj(rng, n_cases=40):
    """사례마다 RR이 천천히 움직이는(시간 상관이 큰) 24시간 궤적과 같은 시각의 SpO₂."""
    out = []
    for _ in range(n_cases):
        base = rng.normal(25, 8)
        rr = base + np.cumsum(rng.normal(0, 1.0, 24))
        spo2 = 96 - 0.2 * (rr - 25) + rng.normal(0, 1, 24)
        out.append((rr, spo2))
    return out


def _dicts(rr, spo2, gen_rr, gen_spo2):
    t = np.arange(1, 25, dtype=float)
    o = {"t": np.r_[t, t], "names": np.array(["rr"] * 24 + ["spo2"] * 24), "raw": np.r_[rr, spo2]}
    g = {"t": np.r_[t, t], "names": o["names"], "keep": np.concatenate([gen_rr, gen_spo2], axis=1)}
    return g, o


def test_identical_generation_matches_observed():
    rng = np.random.default_rng(0)
    acc = PairAccumulator()
    for rr, spo2 in _traj(rng):
        g, o = _dicts(rr, spo2, np.tile(rr, (5, 1)), np.tile(spo2, (5, 1)))
        acc.add("maintain", case_pairs(g, o))
    s = acc.summary(min_pairs=10).set_index(["action", "kind", "pair"])
    r = s.loc[("maintain", "lag1", "rr")]
    assert abs(r.obs_corr - r.gen_corr) < 1e-9 and abs(r.sd_diff_ratio - 1) < 1e-9
    assert abs(r.obs_persist - r.gen_persist) < 1e-9 or np.isnan(r.obs_persist)
    c = s.loc[("maintain", "cross", "rr-spo2")]
    assert abs(c.obs_corr - c.gen_corr) < 1e-9 and c.obs_corr < 0
    assert ("all", "lag1", "rr") in s.index


def test_jittery_generation_is_flagged():
    """사례 평균은 맞지만 시간마다 독립으로 흔들리는 생성: 변화량 SD가 커지고 lag1 상관이 준다."""
    rng = np.random.default_rng(1)
    acc = PairAccumulator()
    for rr, spo2 in _traj(rng):
        gen = rr.mean() + rng.normal(0, rr.std() + 1, (20, 24))
        g, o = _dicts(rr, spo2, gen, np.tile(spo2, (20, 1)))
        acc.add("extubation", case_pairs(g, o))
    r = acc.summary(min_pairs=10).set_index(["action", "kind", "pair"]).loc[("extubation", "lag1", "rr")]
    assert r.sd_diff_ratio > 1.5 and r.gen_corr < r.obs_corr


def test_missing_hours_make_no_pairs():
    t = np.array([1.0, 3.0])  # 연속 두 시간이 없다
    o = {"t": t, "names": np.array(["rr", "rr"]), "raw": np.array([20.0, 22.0])}
    g = {"t": t, "names": o["names"], "keep": np.array([[20.0, 22.0]])}
    assert ("lag1", "rr") not in case_pairs(g, o)
