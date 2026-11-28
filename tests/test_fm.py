"""조건부 Flow Matching 생성기(models/fm.py)와 classifier-free guidance. 합성 자료만 쓴다."""

import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from ventflow.config import seed_everything, select_device
from ventflow.models import ProFITi, ProFITiConfig, collate_examples
from ventflow.models.fm import MixVelocityField, VelocityField, integrate, make_velocity_field
from ventflow.models.training import TrainConfig, fit

from .test_states import _cfg as _state_cfg
from .test_states import _examples


def _cfg(**kw):
    return _state_cfg(path_arch="decoder", state_encoder=True, generator="fm", fm_layers=2, fm_steps=12, **kw)


def _shift(exs, effect=2.0):
    """발관(a = 0) 사례의 연속값을 effect만큼 올린다(전략 효과)."""
    out = []
    for e in exs:
        y = e.query_value.copy()
        cont = e.query_var < 2
        y[cont] += effect * (e.strategy == 0)
        out.append(replace(e, query_value=y))
    return out


def test_velocity_zero_init_is_identity_and_masks():
    cfg = _cfg()
    f = VelocityField(cfg)
    z = torch.randn(3, 5)
    mask = torch.tensor([[1, 1, 1, 0, 0]] * 3, dtype=torch.bool)
    y = integrate(f, z, torch.zeros(3, 5, cfg.d_model), mask, steps=4)
    assert torch.allclose(y[mask], z[mask]) and (y[~mask] == 0).all()  # 출력층이 0이라 속도 0


def test_mix_velocity_zero_init_is_identity_and_masks():
    cfg = _cfg(fm_arch="mix")
    f = make_velocity_field(cfg)
    assert isinstance(f, MixVelocityField)
    z = torch.randn(3, 5)
    mask = torch.tensor([[1, 1, 1, 0, 0]] * 3, dtype=torch.bool)
    y = integrate(f, z, torch.randn(3, 5, cfg.d_model), mask, steps=4)
    assert torch.allclose(y[mask], z[mask]) and (y[~mask] == 0).all()  # 출력 head와 mixing 세기가 0이라 속도 0


def test_mix_velocity_center_ignores_other_queries():
    """잔차가 모두 0이면(y_j = τ·m(h_j)) 속도는 pointwise 중심 g뿐이라, 다른 질의가 있든 없든 같다(측정 패턴 무관).
    mixing 계수의 행 정규화는 질의 수에 따라 달라지지만, 평균이 0인 잔차에만 곱해지므로 중심은 옮기지 않는다."""
    torch.manual_seed(0)
    cfg = _cfg(fm_arch="mix")
    f = MixVelocityField(cfg).eval()
    with torch.no_grad():  # 0 초기화된 head를 흔들어 mixing이 실제로 작동하게 한다
        for lin in (f.out[1], f.mix_gain):
            lin.weight.normal_(0, 0.5)
            lin.bias.normal_(0, 0.5)
    d = cfg.d_model
    h = torch.randn(1, 6, d)
    tau = torch.tensor([0.6])
    with torch.no_grad():
        y_extra = tau * f.mean_of(h)  # 모든 질의의 잔차 = 0
    few = torch.tensor([[1, 1, 1, 0, 0, 0]], dtype=torch.bool)
    many = torch.ones(1, 6, dtype=torch.bool)
    with torch.no_grad():
        v_few = f(y_extra, tau, h, few)
        v_many = f(y_extra, tau, h, many)
        v_shift = f(y_extra + torch.tensor([[0, 0, 0, 1.0, 1.0, 1.0]]), tau, h, many)
    assert torch.allclose(v_few[:, :3], v_many[:, :3], atol=1e-5)
    assert not torch.allclose(v_many[:, :3], v_shift[:, :3], atol=1e-3)  # 잔차가 있으면 mixing으로 상관을 전한다


def test_mix_cfm_loss_includes_mean_head():
    from ventflow.models.fm import cfm_loss

    torch.manual_seed(0)
    cfg = _cfg(fm_arch="mix")
    f = MixVelocityField(cfg)
    y, h = torch.randn(2, 4), torch.randn(2, 4, cfg.d_model)
    mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]], dtype=torch.bool)
    loss = cfm_loss(f, y, h, mask, torch.Generator().manual_seed(0))
    assert loss.shape == (2,) and (loss <= 0).all()
    loss.sum().backward()
    assert f.mean[-1].weight.grad is not None and f.mean[-1].weight.grad.abs().sum() > 0  # 평균 head도 학습된다


def test_fm_arch_validation():
    with pytest.raises(ValueError):
        make_velocity_field(_cfg(fm_arch="bogus"))


def test_fm_mix_trains_and_samples():
    seed_everything(0)
    train = _shift(_examples(128, seed=1, with_state_queries=False))
    val = _shift(_examples(32, seed=2, with_state_queries=False))
    m = ProFITi(_cfg(fm_arch="mix", query_self_attn=False))
    assert isinstance(m.flow, MixVelocityField)
    hist = fit(m, train, val, TrainConfig(epochs=2, batch_size=32, lr=3e-3, patience=10, max_queries=32),
               select_device("cpu"), log=lambda s: None)
    assert np.isfinite(hist["best_val_nll_flow"])
    m.eval()
    b = collate_examples(_examples(4, seed=3))
    s = m.sample(b, 5, generator=torch.Generator().manual_seed(0))
    assert s.shape[:2] == (5, 4) and torch.isfinite(s[:, (b.query_var < 2) & b.query_mask]).all()


def test_fm_prior_locf_mean_and_decode():
    """fm_prior = "locf": μ는 질의 변수의 anchor 마지막 값(관측 없으면 0)이고, 속도가 0이면 생성값 = z + μ."""
    torch.manual_seed(0)
    m = ProFITi(_cfg(fm_arch="mix", fm_prior="locf", query_self_attn=False)).eval()
    exs = _examples(3, seed=5)
    exs[0] = replace(exs[0], anchor=np.concatenate([exs[0].anchor[:, :2], np.zeros_like(exs[0].anchor[:, 2:])], -1))
    b = collate_examples(exs)
    c = m.condition(b)
    mu = m._fm_prior_mean(b.anchor, c["var"])
    want = b.anchor[torch.arange(3)[:, None], c["var"], 0] * b.anchor[torch.arange(3)[:, None], c["var"], 2]
    assert torch.allclose(mu, want) and (mu[0] == 0).all()  # 사례 0은 관측 없음
    fmask = m.flow_mask(c["var"], c["mask"])
    z = torch.randn(mu.shape)
    with torch.no_grad():
        y = m._decode(z, c["h"], fmask, None, mu)
    assert torch.allclose(y[fmask], (z + mu)[fmask], atol=1e-6)


def test_fm_prior_validation():
    with pytest.raises(ValueError):
        ProFITi(_state_cfg(fm_prior="locf"))  # NF에는 쓰지 않는다
    with pytest.raises(ValueError):
        ProFITi(_cfg(fm_prior="bogus"))
    assert ProFITi(_cfg())._fm_prior_mean(torch.zeros(1, 4, 3), torch.zeros(1, 2, dtype=torch.long)) is None


def test_config_validation_and_legacy_default():
    with pytest.raises(ValueError):
        ProFITi(_state_cfg(path_arch="decoder", state_encoder=False, cfg_drop=0.1))  # 전용 상태 인코더 필요
    assert ProFITi(_state_cfg(path_arch="decoder", state_encoder=True, cfg_drop=0.1)).encoder.strategy_null is not None
    d = _state_cfg().to_dict()
    for k in ("generator", "fm_layers", "fm_steps", "fm_arch", "fm_prior", "cfg_drop"):
        d.pop(k)
    old = ProFITiConfig.from_dict(d)
    assert old.generator == "nf" and old.fm_arch == "attn" and old.fm_prior == "none"  # 예전 체크포인트


def test_fm_learns_strategy_effect_and_cfg_strengthens_it():
    seed_everything(0)
    train = _shift(_examples(384, seed=1, with_state_queries=False))
    val = _shift(_examples(64, seed=2, with_state_queries=False))
    m = ProFITi(_cfg(cfg_drop=0.2))
    assert m.encoder.strategy_null is not None
    hist = fit(m, train, val, TrainConfig(epochs=10, batch_size=32, lr=3e-3, patience=10, max_queries=32),
               select_device("cpu"), log=lambda s: None)
    assert np.isfinite(hist["best_val_nll_flow"])
    m.eval()
    base = _examples(8, seed=3)
    b0 = collate_examples([replace(e, strategy=0) for e in base])
    b1 = collate_examples([replace(e, strategy=1) for e in base])
    cont = (b0.query_var < 2) & b0.query_mask

    def gap(w):
        m.cfg_w = w
        s0 = m.sample(b0, 40, generator=torch.Generator().manual_seed(0))
        s1 = m.sample(b1, 40, generator=torch.Generator().manual_seed(0))
        return (torch.nanmean(s0[:, cont]) - torch.nanmean(s1[:, cont])).item()

    g1, g2 = gap(1.0), gap(2.0)
    assert g1 > 1.0, g1  # 조건부 생성이 전략 효과(+2)를 낸다
    assert g2 > g1 + 0.3, (g1, g2)  # w > 1이면 전략 차이가 커진다
    m.cfg_w = 1.0


def test_nf_cfg_density_ratio_resampling_strengthens_effect():
    """NF classifier-free guidance: 정확한 밀도 비 r로 exp((w−1)·r) 재표집하면 전략 차이가 커진다."""
    seed_everything(0)
    train = _shift(_examples(384, seed=1, with_state_queries=False))
    val = _shift(_examples(64, seed=2, with_state_queries=False))
    m = ProFITi(_state_cfg(path_arch="decoder", state_encoder=True, cfg_drop=0.2))
    fit(m, train, val, TrainConfig(epochs=10, batch_size=32, lr=3e-3, patience=10, max_queries=32),
        select_device("cpu"), log=lambda s: None)
    m.eval()
    base = _examples(8, seed=3)
    b0 = collate_examples([replace(e, strategy=0) for e in base])
    b1 = collate_examples([replace(e, strategy=1) for e in base])
    cont = (b0.query_var < 2) & b0.query_mask
    M = 200

    m.cfg_w = 1.0
    m.sample(b0, 4, generator=torch.Generator().manual_seed(0))
    assert m.last_log_ratio is None  # w = 1이면 밀도 비를 계산하지 않는다

    def gap(w):
        means = []
        for b in (b0, b1):
            m.cfg_w = 2.0  # 밀도 비를 내게 한다(NF는 표본 자체는 w와 무관)
            s = m.sample(b, M, generator=torch.Generator().manual_seed(0))  # [M, B, Q]
            r = m.last_log_ratio.double()  # [M, B]
            assert r.shape == (M, b.batch_size) and torch.isfinite(r).all()
            lw = (w - 1.0) * r
            p = torch.softmax(lw, dim=0)  # 사례별 정규화 가중치
            v = torch.where(cont.unsqueeze(0), s, torch.zeros_like(s)).double()
            per_case = (p.unsqueeze(-1) * v).sum(0).sum(-1) / cont.sum(-1)
            means.append(per_case.mean().item())
        return means[0] - means[1]

    g1, g2 = gap(1.0), gap(2.0)
    m.cfg_w = 1.0
    assert g1 > 1.0, g1
    assert g2 > g1 + 0.1, (g1, g2)


def test_cfg_sampler_end_to_end():
    from ventflow.guidance.sampler import CFGSampler

    from .test_states import CENTER, SCALE, SS

    class _FS:
        out_codes = {"support_state": SS}

        @staticmethod
        def to_raw(var, x):
            return np.rint(np.asarray(x) * SCALE + CENTER)

    seed_everything(0)
    m = ProFITi(_state_cfg(path_arch="decoder", state_encoder=True, cfg_drop=0.2)).eval()
    with pytest.raises(ValueError):
        CFGSampler(ProFITi(_state_cfg(path_arch="decoder", state_encoder=True)), _FS(), torch.device("cpu"), w=1.5)
    sp = CFGSampler(m, _FS(), torch.device("cpu"), w=1.5, n_out=10, n_proposals=30, batch_size=3)
    exs = _examples(5, seed=4)
    outs, diags = sp.sample(exs, [0, 1, 0, 1, 1], seed=0)
    assert len(outs) == 5 and all(o.shape == (10, len(e.query_time)) for o, e in zip(outs, exs))
    for d in diags:
        assert 0 <= d["discard_frac"] <= 1 and 0 <= d["ess_frac"] <= 1
    assert m.cfg_w == 1.0  # 끝나면 되돌린다


def _shaken_mix(**kw):
    torch.manual_seed(0)
    cfg = _cfg(fm_arch="mix", **kw)
    f = MixVelocityField(cfg).eval()
    with torch.no_grad():  # 0 초기화된 head를 흔들어 mixing이 실제로 작동하게 한다
        for lin in (f.out[1], f.mix_gain):
            lin.weight.normal_(0, 0.5)
            lin.bias.normal_(0, 0.5)
    return cfg, f


def test_mix_local_neighbors():
    _, f = _shaken_mix(fm_mix_norm="local", fm_mix_window=2.0, fm_mix_cross=1.0)
    time = torch.tensor([[1.0, 2.0, 4.0, 1.0, 1.5]])
    var = torch.tensor([[0, 0, 0, 1, 1]])
    nb = f.neighbors(time, var)[0]
    assert nb[0, 1] and not nb[0, 2]  # 같은 변수: |Δt| = 1 ≤ 2, 3 > 2
    assert nb[1, 2]  # |Δt| = 2 ≤ 2(경계 포함)
    assert nb[0, 3] and nb[0, 4] and not nb[1, 3]  # 다른 변수: |Δt| < 1만(0, 0.5는 이웃, 1은 아님)


def test_mix_local_coefficients_ignore_far_queries():
    """local: 이웃 밖 질의를 더해도 기존 질의의 속도가 그대로다(잔차가 있어도). all은 정규화 분모가 바뀌어 달라진다."""
    d = _cfg().d_model
    torch.manual_seed(1)
    h = torch.randn(1, 5, d)
    y = torch.randn(1, 5)
    tau = torch.tensor([0.5])
    time = torch.tensor([[1.0, 2.0, 1.0, 10.0, 12.0]])  # 3, 4번은 멀리 떨어진 질의
    var = torch.tensor([[0, 0, 1, 0, 1]])
    few = torch.tensor([[1, 1, 1, 0, 0]], dtype=torch.bool)
    many = torch.ones(1, 5, dtype=torch.bool)
    _, f = _shaken_mix(fm_mix_norm="local")
    with torch.no_grad():
        v_few, v_many = f(y, tau, h, few, time, var), f(y, tau, h, many, time, var)
    assert torch.allclose(v_few[:, :3], v_many[:, :3], atol=1e-6)
    _, f_all = _shaken_mix()
    with torch.no_grad():
        a_few, a_many = f_all(y, tau, h, few), f_all(y, tau, h, many)
    assert not torch.allclose(a_few[:, :3], a_many[:, :3], atol=1e-4)
    with pytest.raises(ValueError):
        f(y, tau, h, many)  # local에는 time·var가 필요하다


def test_fm_mix_local_trains_and_samples():
    seed_everything(0)
    train = _shift(_examples(64, seed=1, with_state_queries=False))
    val = _shift(_examples(16, seed=2, with_state_queries=False))
    m = ProFITi(_cfg(fm_arch="mix", fm_mix_norm="local", query_self_attn=False))
    assert m.flow.norm == "local"
    hist = fit(m, train, val, TrainConfig(epochs=1, batch_size=32, lr=3e-3, patience=10, max_queries=32),
               select_device("cpu"), log=lambda s: None)
    assert np.isfinite(hist["best_val_nll_flow"])
    m.eval()
    b = collate_examples(_examples(4, seed=3))
    s = m.sample(b, 5, generator=torch.Generator().manual_seed(0))
    assert torch.isfinite(s[:, (b.query_var < 2) & b.query_mask]).all()
    with pytest.raises(ValueError):
        make_velocity_field(_cfg(fm_arch="mix", fm_mix_norm="bogus"))


# ----- 상관 base noise(fm_noise = "gp") -----

def _gp_cfg(**kw):
    n = _cfg().n_out_vars
    rho = [0.5, 0.2] + [0.0] * (n - 2)
    ell = [3.0, 1.0] + [1e-3] * (n - 2)
    return _cfg(fm_arch="mix", fm_noise="gp", fm_noise_rho=tuple(rho), fm_noise_ell=tuple(ell),
                query_self_attn=False, **kw)


def test_gp_covariance_values_and_blocks():
    from ventflow.models.fm import GP_JITTER, gp_covariance

    time = torch.tensor([[1.0, 2.0, 5.0, 1.0, 0.0]])
    var = torch.tensor([[0, 0, 0, 1, 0]])
    mask = torch.tensor([[1, 1, 1, 1, 0]], dtype=torch.bool)
    rho, ell, nug = torch.tensor([0.5, 0.2]), torch.tensor([3.0, 1.0]), torch.tensor([0.3, 0.0])
    S = gp_covariance(time, var, mask, rho, ell, nug)[0]
    assert torch.allclose(S.diagonal(), torch.ones(5))  # 대각 1: 질의별 분포는 N(0, 1) 그대로
    k = lambda dt: 0.7 * (0.5 + 0.5 * math.exp(-dt / 3.0))  # noqa: E731  (1 − η)·[ρ + (1 − ρ)e^(−Δt/ℓ)]
    assert torch.isclose(S[0, 1], torch.tensor((1 - GP_JITTER) * k(1.0)))
    assert torch.isclose(S[0, 2], torch.tensor((1 - GP_JITTER) * k(4.0)))
    assert S[0, 3] == 0 and S[3, 0] == 0  # 다른 변수는 독립
    assert (S[4, :4] == 0).all() and S[4, 4] == 1  # mask 밖은 단위 행


def test_gp_covariance_is_marginally_consistent():
    """질의를 더해도 기존 질의끼리의 공분산이 같다(격자 생성에서 희석이 생기지 않는다)."""
    from ventflow.models.fm import gp_covariance

    rho, ell = torch.tensor([0.4, 0.1]), torch.tensor([2.0, 5.0])
    t_few, v_few = torch.tensor([[1.0, 3.0, 2.0]]), torch.tensor([[0, 0, 1]])
    t_many = torch.cat([t_few, torch.arange(1.0, 25.0)[None]], dim=1)
    v_many = torch.cat([v_few, torch.zeros(1, 24, dtype=torch.long)], dim=1)
    nug = torch.tensor([0.25, 0.5])
    S_few = gp_covariance(t_few, v_few, torch.ones(1, 3, dtype=torch.bool), rho, ell, nug)
    S_many = gp_covariance(t_many, v_many, torch.ones(1, 27, dtype=torch.bool), rho, ell, nug)
    assert torch.allclose(S_few, S_many[:, :3, :3])


def test_correlated_noise_has_target_covariance():
    from ventflow.models.fm import correlated_noise, gp_covariance

    torch.manual_seed(0)
    N = 20000
    time = torch.tensor([[1.0, 2.0, 6.0, 1.0, 0.0]]).expand(N, 5)
    var = torch.tensor([[0, 0, 0, 1, 0]]).expand(N, 5)
    mask = torch.tensor([[1, 1, 1, 1, 0]], dtype=torch.bool).expand(N, 5)
    rho, ell, nug = torch.tensor([0.5, 0.2]), torch.tensor([3.0, 1.0]), torch.tensor([0.4, 0.0])
    eps = torch.randn(N, 5)
    z = correlated_noise(eps, time, var, mask, rho, ell, nug)
    emp = (z.T @ z) / N
    want = gp_covariance(time[:1], var[:1], mask[:1], rho, ell, nug)[0]
    assert torch.allclose(emp[:4, :4], want[:4, :4], atol=0.03)
    assert torch.equal(z[:, 4], eps[:, 4])  # mask 밖은 그대로


def test_gp_noise_validation():
    with pytest.raises(ValueError):
        ProFITi(_cfg(fm_noise="bogus"))
    with pytest.raises(ValueError):
        ProFITi(_cfg(fm_arch="mix", fm_noise="gp"))  # 모수 길이가 n_out_vars가 아니다
    with pytest.raises(ValueError):
        n = _cfg().n_out_vars
        ProFITi(_cfg(fm_arch="mix", fm_noise="gp", fm_noise_rho=(1.0,) * n, fm_noise_ell=(1.0,) * n))  # ρ < 1
    with pytest.raises(ValueError):
        n = _cfg().n_out_vars
        ProFITi(_cfg(fm_arch="mix", fm_noise="gp", fm_noise_rho=(0.1,) * n, fm_noise_ell=(1.0,) * n,
                     fm_noise_nugget=(1.0,) * n))  # η < 1
    assert ProFITi(_gp_cfg()).fm_nug.abs().sum() == 0  # nugget이 비어 있으면 η = 0
    with pytest.raises(ValueError):
        ProFITi(_state_cfg(fm_noise="gp"))  # NF에는 쓰지 않는다
    d = _cfg().to_dict()
    for k in ("fm_noise", "fm_noise_rho", "fm_noise_ell", "fm_noise_nugget"):
        d.pop(k)
    assert ProFITiConfig.from_dict(d).fm_noise == "iid"  # 예전 체크포인트


def test_gp_noise_used_in_decode():
    """속도가 0(초기화)이면 생성값 = base noise이므로, gp에서는 같은 변수 질의끼리 상관이 생긴다."""
    torch.manual_seed(0)
    m = ProFITi(_gp_cfg()).eval()
    N, Q = 4000, 3
    time = torch.tensor([[1.0, 2.0, 1.0]]).expand(N, Q)
    var = torch.tensor([[0, 0, 1]]).expand(N, Q)
    mask = torch.ones(N, Q, dtype=torch.bool)
    z = torch.randn(N, Q)
    with torch.no_grad():
        y = m._decode(z, torch.zeros(N, Q, m.cfg.d_model), mask, None, None, time, var)
    c = torch.corrcoef(y.T)
    assert abs(c[0, 1] - (0.5 + 0.5 * math.exp(-1 / 3))) < 0.05 and abs(c[0, 2]) < 0.05
    with pytest.raises(ValueError):
        m._decode(z, torch.zeros(N, Q, m.cfg.d_model), mask)  # gp에는 time·var가 필요하다


def test_fm_gp_trains_samples_and_residuals():
    seed_everything(0)
    train = _shift(_examples(64, seed=1, with_state_queries=False))
    val = _shift(_examples(16, seed=2, with_state_queries=False))
    m = ProFITi(_gp_cfg())
    hist = fit(m, train, val, TrainConfig(epochs=1, batch_size=32, lr=3e-3, patience=10, max_queries=32),
               select_device("cpu"), log=lambda s: None)
    assert np.isfinite(hist["best_val_nll_flow"])
    m.eval()
    b = collate_examples(_examples(4, seed=3))
    s = m.sample(b, 5, generator=torch.Generator().manual_seed(0))
    assert torch.isfinite(s[:, (b.query_var < 2) & b.query_mask]).all()
    r = m.fm_residuals(b)
    cont = r["var"] < 2  # 연속 변수(흐름 질의)
    ok = torch.isfinite(r["e"])
    assert ok.any() and not (ok & ~cont).any()  # 흐름 질의 밖(상태·padding)은 NaN
