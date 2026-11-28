"""상관 base noise 모수 추정(fit_fm_noise.py). 합성 잔차만 쓴다."""

import numpy as np

from ventflow.fit_fm_noise import INDEPENDENT, cross_pair_table, fit_cross, fit_curve, pair_table


def _gp_cases(rho, ell, nugget=0.0, n_cases=1500, seed=0):
    """사례마다 변수 0을 매시간 24번(잔차는 알려진 η·ρ·ℓ의 가우시안), 변수 1을 6시간마다(독립 잡음) 잰다."""
    rng = np.random.default_rng(seed)
    t0, t1 = np.arange(1.0, 25.0), np.arange(6.0, 25.0, 6.0)
    K = (1 - nugget) * (rho + (1 - rho) * np.exp(-np.abs(t0[:, None] - t0[None, :]) / ell)) + nugget * np.eye(24)
    L = np.linalg.cholesky(K + 1e-9 * np.eye(24))
    var = np.r_[np.zeros(24, int), np.ones(len(t1), int)]
    return [(np.r_[t0, t1], var, np.r_[L @ rng.normal(size=24), rng.normal(size=len(t1))]) for _ in range(n_cases)]


def test_recovers_known_parameters():
    cases = _gp_cases(0.4, 3.0)
    tab = pair_table(cases, 2)
    fit = fit_curve(tab[0], min_pairs=100)
    assert abs(fit["rho"] - 0.4) < 0.08 and 2.0 < fit["ell"] < 4.5 and fit["nugget"] < 0.06 and not fit["fallback"]
    fit1 = fit_curve(tab[1], min_pairs=100)  # 변수 1은 독립 잡음
    assert fit1["rho"] < 0.08


def test_few_pairs_fall_back_to_independent():
    cases = [(np.array([1.0, 2.0]), np.array([0, 0]), np.array([0.1, -0.2]))] * 3
    fit = fit_curve(pair_table(cases, 1)[0], min_pairs=100)
    assert fit["fallback"] and fit["rho"] == INDEPENDENT["rho"] and fit["ell"] == INDEPENDENT["ell"]


def test_recovers_nugget():
    """바로 옆 시각 상관이 1보다 작은 잔차(nugget): η·ρ·ℓ를 함께 되찾는다."""
    fit = fit_curve(pair_table(_gp_cases(0.2, 6.0, nugget=0.35, seed=1), 2)[0], min_pairs=100)
    assert abs(fit["nugget"] - 0.35) < 0.06 and abs(fit["rho"] - 0.2) < 0.1 and 3.0 < fit["ell"] < 12.0


def test_recovers_cross_correlation():
    """두 변수를 같은 시각에 재고, 잔차의 같은 시각 상관이 −0.5이고 시간이 지나면 사라지는 자료: c ≈ −0.5."""
    rng = np.random.default_rng(2)
    t = np.arange(1.0, 13.0)
    cases = []
    for _ in range(800):
        a = rng.normal(size=12)
        b = -0.5 * a + np.sqrt(1 - 0.25) * rng.normal(size=12)
        cases.append((np.r_[t, t], np.r_[np.zeros(12, int), np.ones(12, int)], np.r_[a, b]))
    tab = cross_pair_table(cases, 2)
    same_time = tab[(0, 1)][0]
    assert abs(same_time["corr"] + 0.5) < 0.05
    fit = fit_cross(tab, 2, min_pairs=100)
    assert abs(fit["matrix"][0, 1] + 0.5) < 0.05
    assert np.allclose(np.diag(fit["matrix"]), 1) and np.linalg.eigvalsh(fit["matrix"]).min() > 0


def test_two_param_fit_has_no_nugget():
    fit = fit_curve(pair_table(_gp_cases(0.2, 6.0, nugget=0.35, seed=1), 2)[0], min_pairs=100, nugget=False)
    assert fit["nugget"] == 0.0


def test_cross_matrix_is_repaired_to_positive_definite():
    """같은 시각 상관이 서로 모순되면(양의 정부호가 아니면) 대각 1인 양의 정부호로 고친다."""
    rows = lambda c: [{"dt": 0.0, "corr": c, "n": 1000}]  # noqa: E731
    tab = {(0, 1): rows(0.9), (0, 2): rows(0.9), (1, 2): rows(-0.9)}
    R = fit_cross(tab, 3, min_pairs=100)["matrix"]
    assert np.allclose(np.diag(R), 1) and np.linalg.eigvalsh(R).min() > 0
