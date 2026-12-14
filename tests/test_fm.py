"""조건부 Flow Matching generator(models/fm.py)와 classifier-free guidance. 합성 자료만 쓴다."""

import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from ventflow.config import seed_everything, select_device
from ventflow.models import ForecastModel, ModelConfig, collate_examples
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
    m = ForecastModel(_cfg(fm_arch="mix", query_self_attn=False))
    assert isinstance(m.flow.field, MixVelocityField)
    hist = fit(m, train, val, TrainConfig(epochs=2, batch_size=32, lr=3e-3, patience=10, max_queries=32),
               select_device("cpu"), log=lambda s: None)
    assert np.isfinite(hist["best_val_nll_flow"])
    m.eval()
    b = collate_examples(_examples(4, seed=3))
    s = m.sample(b, 5, generator=torch.Generator().manual_seed(0))
    assert s.shape[:2] == (5, 4) and torch.isfinite(s[:, (b.query_var < 2) & b.query_mask]).all()


def test_lr_cosine_uses_last_flow_epoch_without_early_stopping():
    seed_everything(0)
    train = _shift(_examples(64, seed=1, with_state_queries=False))
    val = _shift(_examples(16, seed=2, with_state_queries=False))
    m = ForecastModel(_cfg(fm_arch="mix", query_self_attn=False))
    hist = fit(m, train, val, TrainConfig(epochs=4, batch_size=32, lr=3e-3, patience=1, max_queries=32, lr_cosine=True),
               select_device("cpu"), log=lambda s: None)
    assert len(hist["val_nll_flow"]) == 4  # patience = 1이어도 끝까지 돈다
    assert hist["best_epoch_flow"] == 4  # 흐름은 마지막 epoch


def test_fm_prior_locf_mean_and_decode():
    """fm_prior = "locf": μ는 질의 변수의 anchor 마지막 값(관측 없으면 0)이고, 속도가 0이면 생성값 = z + μ."""
    torch.manual_seed(0)
    m = ForecastModel(_cfg(fm_arch="mix", fm_prior="locf", query_self_attn=False)).eval()
    exs = _examples(3, seed=5)
    exs[0] = replace(exs[0], anchor=np.concatenate([exs[0].anchor[:, :2], np.zeros_like(exs[0].anchor[:, 2:])], -1))
    b = collate_examples(exs)
    c = m.condition(b)
    mu = m.flow.prior_mean(b.anchor, c["var"])
    want = b.anchor[torch.arange(3)[:, None], c["var"], 0] * b.anchor[torch.arange(3)[:, None], c["var"], 2]
    assert torch.allclose(mu, want) and (mu[0] == 0).all()  # 사례 0은 관측 없음
    fmask = m.flow_mask(c["var"], c["mask"])
    z = torch.randn(mu.shape)
    with torch.no_grad():
        y = m.flow.decode(z, c["h"], fmask, time=c["time"], var=c["var"], anchor=b.anchor)
    assert torch.allclose(y[fmask], (z + mu)[fmask], atol=1e-6)


def test_fm_prior_validation():
    with pytest.raises(ValueError):
        ForecastModel(_state_cfg(fm_prior="locf"))  # NF에는 쓰지 않는다
    with pytest.raises(ValueError):
        ForecastModel(_cfg(fm_prior="bogus"))
    assert ForecastModel(_cfg()).flow.prior_mean(torch.zeros(1, 4, 3), torch.zeros(1, 2, dtype=torch.long)) is None


def test_config_validation_and_legacy_default():
    with pytest.raises(ValueError):
        ForecastModel(_state_cfg(path_arch="decoder", state_encoder=False, cfg_drop=0.1))  # 전용 상태 인코더 필요
    assert ForecastModel(_state_cfg(path_arch="decoder", state_encoder=True, cfg_drop=0.1)).encoder.strategy_null is not None
    d = _state_cfg().to_dict()
    for k in ("generator", "fm_layers", "fm_steps", "fm_arch", "fm_prior", "cfg_drop"):
        d.pop(k)
    old = ModelConfig.from_dict(d)
    assert old.generator == "nf" and old.fm_arch == "attn" and old.fm_prior == "none"  # 예전 체크포인트


def test_fm_learns_strategy_effect_and_cfg_strengthens_it():
    seed_everything(0)
    train = _shift(_examples(384, seed=1, with_state_queries=False))
    val = _shift(_examples(64, seed=2, with_state_queries=False))
    m = ForecastModel(_cfg(cfg_drop=0.2))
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
    m = ForecastModel(_state_cfg(path_arch="decoder", state_encoder=True, cfg_drop=0.2))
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
    m = ForecastModel(_state_cfg(path_arch="decoder", state_encoder=True, cfg_drop=0.2)).eval()
    with pytest.raises(ValueError):
        CFGSampler(ForecastModel(_state_cfg(path_arch="decoder", state_encoder=True)), _FS(), torch.device("cpu"), w=1.5)
    sp = CFGSampler(m, _FS(), torch.device("cpu"), w=1.5, n_out=10, n_proposals=30, batch_size=3)
    exs = _examples(5, seed=4)
    outs, diags = sp.sample(exs, [0, 1, 0, 1, 1], seed=0)
    assert len(outs) == 5 and all(o.shape == (10, len(e.query_time)) for o, e in zip(outs, exs))
    for d in diags:
        assert 0 <= d["discard_frac"] <= 1 and 0 <= d["ess_frac"] <= 1
    assert m.cfg_w == 1.0  # 끝나면 되돌린다


def test_legacy_local_mix_keys_are_ignored():
    """지운 local mixing의 설정 키(strategy_v12–v15 체크포인트, 값은 기본값 "all")가 있어도 읽힌다."""
    d = _cfg(fm_arch="mix").to_dict()
    d.update(fm_mix_norm="all", fm_mix_window=3.0, fm_mix_cross=1.0)
    assert isinstance(ForecastModel(ModelConfig.from_dict(d)).flow.field, MixVelocityField)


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
        ForecastModel(_cfg(fm_noise="bogus"))
    with pytest.raises(ValueError):
        ForecastModel(_cfg(fm_arch="mix", fm_noise="gp"))  # 모수 길이가 n_out_vars가 아니다
    with pytest.raises(ValueError):
        n = _cfg().n_out_vars
        ForecastModel(_cfg(fm_arch="mix", fm_noise="gp", fm_noise_rho=(1.0,) * n, fm_noise_ell=(1.0,) * n))  # ρ < 1
    with pytest.raises(ValueError):
        n = _cfg().n_out_vars
        ForecastModel(_cfg(fm_arch="mix", fm_noise="gp", fm_noise_rho=(0.1,) * n, fm_noise_ell=(1.0,) * n,
                     fm_noise_nugget=(1.0,) * n))  # η < 1
    assert ForecastModel(_gp_cfg()).flow.nugget.abs().sum() == 0  # nugget이 비어 있으면 η = 0
    with pytest.raises(ValueError):
        ForecastModel(_state_cfg(fm_noise="gp"))  # NF에는 쓰지 않는다
    d = _cfg().to_dict()
    for k in ("fm_noise", "fm_noise_rho", "fm_noise_ell", "fm_noise_nugget"):
        d.pop(k)
    assert ModelConfig.from_dict(d).fm_noise == "iid"  # 예전 체크포인트


def test_gp_noise_used_in_decode():
    """속도가 0(초기화)이면 생성값 = base noise이므로, gp에서는 같은 변수 질의끼리 상관이 생긴다."""
    torch.manual_seed(0)
    m = ForecastModel(_gp_cfg()).eval()
    N, Q = 4000, 3
    time = torch.tensor([[1.0, 2.0, 1.0]]).expand(N, Q)
    var = torch.tensor([[0, 0, 1]]).expand(N, Q)
    mask = torch.ones(N, Q, dtype=torch.bool)
    z = torch.randn(N, Q)
    with torch.no_grad():
        y = m.flow.decode(z, torch.zeros(N, Q, m.cfg.d_model), mask, time=time, var=var)
    c = torch.corrcoef(y.T)
    assert abs(c[0, 1] - (0.5 + 0.5 * math.exp(-1 / 3))) < 0.05 and abs(c[0, 2]) < 0.05
    with pytest.raises(ValueError):
        m.flow.decode(z, torch.zeros(N, Q, m.cfg.d_model), mask)  # gp에는 time·var가 필요하다


def test_fm_gp_trains_samples_and_residuals():
    seed_everything(0)
    train = _shift(_examples(64, seed=1, with_state_queries=False))
    val = _shift(_examples(16, seed=2, with_state_queries=False))
    m = ForecastModel(_gp_cfg())
    hist = fit(m, train, val, TrainConfig(epochs=1, batch_size=32, lr=3e-3, patience=10, max_queries=32),
               select_device("cpu"), log=lambda s: None)
    assert np.isfinite(hist["best_val_nll_flow"])
    m.eval()
    b = collate_examples(_examples(4, seed=3))
    s = m.sample(b, 5, generator=torch.Generator().manual_seed(0))
    assert torch.isfinite(s[:, (b.query_var < 2) & b.query_mask]).all()
    from ventflow.fit_fm_noise import batch_residuals

    r = batch_residuals(m, b)
    cont = r["var"] < 2  # 연속 변수(흐름 질의)
    ok = torch.isfinite(r["e"])
    assert ok.any() and not (ok & ~cont).any()  # 흐름 질의 밖(상태·padding)은 NaN


def test_gp_coregionalization_values_psd_and_consistency():
    """변수 간 상관(LMC): Σ_kj = Σ_w M[v_k, w] M[v_j, w] K_w(Δt), M = R^½. 같은 시각 변수 간 상관 = R, 대각 1,
    양의 정부호, 질의를 더해도 기존 블록 그대로, M = I면 변수 간 상관 없는 GP와 같다."""
    from ventflow.models.fm import GP_JITTER, coregionalization_mix, gp_covariance

    rho, ell = torch.tensor([0.3, 0.2]), torch.tensor([3.0, 2.0])
    R = torch.tensor([[1.0, -0.6], [-0.6, 1.0]], dtype=torch.float64)
    M = coregionalization_mix(R).float()
    assert torch.allclose(M @ M.T, R.float(), atol=1e-6)
    t = torch.tensor([[1.0, 1.0, 2.0]])
    v = torch.tensor([[0, 1, 0]])
    m = torch.ones(1, 3, dtype=torch.bool)
    S = gp_covariance(t, v, m, rho, ell, mix=M)[0]
    assert torch.allclose(S.diagonal(), torch.ones(3), atol=1e-6)
    assert torch.isclose(S[0, 1], torch.tensor((1 - GP_JITTER) * -0.6), atol=1e-6)  # 같은 시각: 정확히 R
    k0, k1 = (lambda d: 0.3 + 0.7 * math.exp(-d / 3.0)), (lambda d: 0.2 + 0.8 * math.exp(-d / 2.0))
    want = M[0, 0] ** 2 * k0(1.0) + M[0, 1] ** 2 * k1(1.0)  # 같은 변수 1시간: 두 커널의 혼합
    assert torch.isclose(S[0, 2], (1 - GP_JITTER) * want, atol=1e-6)
    torch.linalg.cholesky(S)
    t2 = torch.cat([t, torch.arange(3.0, 13.0)[None]], 1)
    v2 = torch.cat([v, torch.tensor([[0, 1] * 5])], 1)
    S2 = gp_covariance(t2, v2, torch.ones(1, 13, dtype=torch.bool), rho, ell, mix=M)
    assert torch.allclose(S2[0, :3, :3], S, atol=1e-6)
    torch.linalg.cholesky(S2[0])
    assert torch.allclose(gp_covariance(t2, v2, torch.ones(1, 13, dtype=torch.bool), rho, ell, mix=torch.eye(2)),
                          gp_covariance(t2, v2, torch.ones(1, 13, dtype=torch.bool), rho, ell), atol=1e-6)


def test_gp_cross_config_validation_and_use():
    n = _cfg().n_out_vars
    R = torch.eye(n)
    R[0, 1] = R[1, 0] = -0.5
    base = dict(fm_arch="mix", fm_noise="gp", fm_noise_rho=(0.2,) * n, fm_noise_ell=(2.0,) * n, query_self_attn=False)
    m = ForecastModel(_cfg(**base, fm_noise_cross=tuple(R.flatten().tolist()))).eval()
    N = 4000
    time = torch.tensor([[1.0, 1.0]]).expand(N, 2)
    var = torch.tensor([[0, 1]]).expand(N, 2)
    with torch.no_grad():
        y = m.flow.decode(torch.randn(N, 2), torch.zeros(N, 2, m.cfg.d_model), torch.ones(N, 2, dtype=torch.bool),
                          time=time, var=var)
    assert abs(torch.corrcoef(y.T)[0, 1] - (-0.5)) < 0.05  # 속도 0이면 생성값 = noise: 같은 시각 상관 = R
    bad = R.clone()
    bad[0, 1] = bad[1, 0] = 1.5
    with pytest.raises(ValueError):
        ForecastModel(_cfg(**base, fm_noise_cross=tuple(bad.flatten().tolist())))
    assert ForecastModel(_cfg(**base)).flow.mix is None  # 기본: 변수 간 상관 없음


def test_generator_registry_and_build_model():
    """cfg.generator로 연속값 generator를 고르고, 골격(ForecastModel)은 같다."""
    from ventflow.models import ContinuousGenerator, build_generator, build_model
    from ventflow.models.fm import FMGenerator
    from ventflow.models.nf import ProFITiFlow

    nf, fm = build_model(_state_cfg()), build_model(_cfg())
    assert type(nf) is type(fm) is ForecastModel
    assert isinstance(nf.flow, ProFITiFlow) and isinstance(fm.flow, FMGenerator)
    assert isinstance(nf.flow, ContinuousGenerator) and isinstance(fm.flow, ContinuousGenerator)
    assert not nf.is_fm and fm.is_fm
    with pytest.raises(ValueError):
        build_generator(_state_cfg(generator="bogus"))


def test_fm_legacy_checkpoint_keys_load():
    """field가 flow 자체였던 예전 FM 체크포인트(flow.*)를 flow.field.*로 바꿔 읽는다."""
    m = ForecastModel(_cfg(fm_arch="mix"))
    sd = m.state_dict()
    old = {(k.replace("flow.field.", "flow.", 1) if k.startswith("flow.field.") else k): v.clone() + 1.0
           for k, v in sd.items()}
    m2 = ForecastModel(_cfg(fm_arch="mix"))
    m2.load_state_dict(old)
    for k, v in m2.state_dict().items():
        assert torch.equal(v, sd[k] + 1.0), k


@pytest.mark.parametrize("conditioned,path_free", [(False, False), (True, False), (False, True)])
def test_physiology_guidance_changes_only_continuous_samples(conditioned, path_free):
    from ventflow.features.dataset import FeatureSpace
    from ventflow.guidance.physiology import PhysiologyClassifier
    from ventflow.guidance.sampler import ConstrainedSampler

    torch.manual_seed(3)
    cfg = replace(_cfg(fm_arch="mix"), n_strategies=2 if conditioned else 0, fm_steps=2, flow_path_free=path_free,
                  n_out_vars=6, fm_noise="gp", fm_noise_rho=(0.2,) * 6, fm_noise_ell=(2.0,) * 6)
    model = ForecastModel(cfg).eval()
    fs = FeatureSpace(hist_vars=[], out_vars=["hr", "spo2", "support_state", "death", "map", "rr"])
    examples = [replace(ex, anchor=np.pad(ex.anchor, ((0, 2), (0, 0)))) for ex in _examples(2)]
    args = (model, fs, torch.device("cpu"))
    options = dict(n_out=3, physiology_comparison=True)
    strategies = [ex.strategy for ex in examples]
    plain, _ = ConstrainedSampler(*args, **options).sample(examples, strategies, seed=11)
    path = model.last_path.clone()
    guided, diagnostics = ConstrainedSampler(
        *args, **options, classifier=PhysiologyClassifier().eval()).sample(examples, strategies, seed=11)
    assert torch.equal(model.last_path, path)
    for ex, y, yg, diag in zip(examples, plain, guided, diagnostics):
        state = np.isin(ex.query_var, [2, 3])
        np.testing.assert_array_equal(y[:, state], yg[:, state])
        assert np.isfinite(yg).all()
        assert not np.allclose(y[:, ~state], yg[:, ~state])
        assert diag["generation_seconds_per_case"] > 0


def test_shared_path_sampler_keeps_paths_and_changes_only_continuous_samples():
    """공통 경로 비교: 모든 비교 대상이 결정 조건 모델이 뽑은 같은 상태 경로를 쓰고, 연속값만 다르다."""
    from ventflow.features.dataset import FeatureSpace
    from ventflow.guidance.physiology import PhysiologyClassifier
    from ventflow.guidance.sampler import SharedPathSampler

    torch.manual_seed(5)
    base = dict(fm_arch="mix", fm_steps=2, n_out_vars=6, fm_noise="gp", fm_noise_rho=(0.2,) * 6, fm_noise_ell=(2.0,) * 6)
    direct = ForecastModel(replace(_cfg(), n_strategies=2, **base)).eval()
    free = ForecastModel(replace(_cfg(), n_strategies=0, **base)).eval()
    fs = FeatureSpace(hist_vars=[], out_vars=["hr", "spo2", "support_state", "death", "map", "rr"])
    examples = [replace(ex, anchor=np.pad(ex.anchor, ((0, 2), (0, 0)))) for ex in _examples(3)]
    strategies = [ex.strategy for ex in examples]
    cpu = torch.device("cpu")
    arms = {
        "direct": SharedPathSampler(direct, direct, fs, cpu, n_out=3),
        "free": SharedPathSampler(direct, free, fs, cpu, n_out=3),
        "guided": SharedPathSampler(direct, free, fs, cpu, n_out=3, classifier=PhysiologyClassifier().eval()),
    }
    out = {name: sampler.sample(examples, strategies, seed=11)[0] for name, sampler in arms.items()}
    assert free.fixed_paths is None and direct.fixed_paths is None
    for b, ex in enumerate(examples):
        state = np.isin(ex.query_var, [2, 3])
        for name in ("free", "guided"):
            np.testing.assert_array_equal(out["direct"][b][:, state], out[name][b][:, state])
            assert np.isfinite(out[name][b]).all()
        assert not np.allclose(out["free"][b][:, ~state], out["guided"][b][:, ~state])
        # 학습 전 velocity는 0이라 생성값 = 시작 잡음: 두 모델이 같은 잡음을 쓴다(짝지은 비교)
        np.testing.assert_allclose(out["direct"][b][:, ~state], out["free"][b][:, ~state], atol=1e-5)
    with pytest.raises(ValueError):
        SharedPathSampler(free, free, fs, cpu)  # 경로 모델은 결정을 입력으로 받아야 한다
    with pytest.raises(ValueError):
        SharedPathSampler(direct, direct, fs, cpu, classifier=PhysiologyClassifier().eval())


@pytest.mark.parametrize("path_free", [False, True])
def test_flow_path_free_ignores_future_paths(path_free):
    """flow_path_free면 연속값 generator는 t₀ 이후 상태 경로를 보지 않는다. 상태 출력은 그대로 경로에서 채운다."""
    torch.manual_seed(3)
    model = ForecastModel(replace(_cfg(), n_strategies=0, flow_path_free=path_free))
    with torch.no_grad():  # 0으로 시작하는 velocity 출력층도 경로에 반응하도록 흔든다
        for p in model.parameters():
            p.add_(0.1 * torch.randn_like(p))
    model.eval()
    examples = _examples(3)
    batch = collate_examples(examples, max_queries=None)
    other = replace(batch, state_path=torch.where(batch.state_path == 1, 4, 1))
    with torch.no_grad():
        flow, flow_other = (model.log_prob_parts(b)["flow"] for b in (batch, other))
        path = torch.where(model.sample_paths(batch, 2, torch.Generator().manual_seed(0)) == 1, 1, 4)
        samples = []
        for p in (path, 5 - path):  # 저유량 산소(1)와 침습 환기(4)를 맞바꾼 경로
            model.fixed_paths = (p, None)
            samples.append(model.sample(batch, 2, generator=torch.Generator().manual_seed(1)).numpy())
        model.fixed_paths = None
    # 반환은 배치의 질의 순서 [n, B, Q]다. 상태·사망 질의(변수 2, 3)와 연속값 질의를 나눠 비교한다.
    state = np.broadcast_to((batch.query_var >= 2).numpy(), samples[0].shape)
    if path_free:
        torch.testing.assert_close(flow, flow_other)
        np.testing.assert_allclose(samples[0][~state], samples[1][~state], atol=1e-6)
    else:
        assert not torch.allclose(flow, flow_other)
        assert not np.allclose(samples[0][~state], samples[1][~state])
    assert not np.array_equal(samples[0][state], samples[1][state])  # 상태 출력은 경로를 따른다


def test_graph_history_reads_queries_independently_and_keeps_path_frozen():
    torch.manual_seed(7)
    cfg = _cfg(fm_arch="mix", query_self_attn=False, n_hist_feats=2)
    source = ForecastModel(cfg).eval()
    model = ForecastModel(replace(cfg, history_encoder="grafiti")).eval()
    path_state = {k: value.clone() for k, value in source.state_dict().items()
                  if source.component_of(k) == "path"}
    model.load_state_dict({**model.state_dict(), **path_state})
    train = _examples(8, seed=1, with_state_queries=False)
    batch = collate_examples(train)
    memory, valid = model.encoder.encode_history(batch)
    encoder = model.encoder
    query = (batch.query_time, batch.query_var, batch.query_mask)
    full = encoder.condition_queries(memory, valid, *query)
    subset = encoder.condition_queries(memory, valid, *(tensor[:, :2] for tensor in query))
    torch.testing.assert_close(full[:, :2], subset, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(model.first_state_probs(batch), source.first_state_probs(batch))

    report = fit(model, train, train[:4], TrainConfig(epochs=1, batch_size=4),
                 torch.device("cpu"), log=lambda _: None, freeze_path=True)
    assert np.isfinite(report["best_val_nll"])
    for key, value in path_state.items():
        torch.testing.assert_close(model.state_dict()[key], value, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("generator", ["fm", "nf"])
def test_original_grafiti_conditions_both_generators_without_target_values(generator, tmp_path):
    from ventflow.models.training import load_checkpoint, save_checkpoint

    cfg = replace(_cfg(fm_arch="mix", query_self_attn=False, n_hist_feats=2),
                  generator=generator, history_encoder="grafiti-original",
                  grafiti_query_channels=(1, 2, 3, 4))
    model = ForecastModel(cfg).eval()
    examples = _examples(3, seed=4)
    batch = collate_examples(examples, pad_multiple=64)
    condition = model.condition(batch)
    changed = replace(batch, query_value=batch.query_value + 500)
    torch.testing.assert_close(model.condition(changed)["h"], condition["h"])
    assert type(model.state_encoder) is type(model.encoder)
    assert torch.isfinite(condition["h"]).all()
    nll, counts = model.log_prob(batch)
    (-nll.sum() / counts.sum()).backward()
    assert model.encoder.layers[0].channel_attention.query.weight.grad is not None

    path = tmp_path / "model.pt"
    save_checkpoint(path, model)
    restored, _ = load_checkpoint(path)
    restored.eval()
    gen = torch.Generator().manual_seed(9)
    first = model.sample(batch, 2, generator=gen)
    second = restored.sample(batch, 2, generator=gen.manual_seed(9))
    torch.testing.assert_close(first, second, equal_nan=True)


@pytest.mark.parametrize("ema", [0.0, 0.9])
def test_resume_matches_uninterrupted_training(tmp_path, ema):
    """epoch 3 도중 끊긴 학습을 checkpoint에서 이으면 끊기지 않은 학습과 같은 가중치와 history가 나온다."""
    train = _shift(_examples(64, seed=1, with_state_queries=False))
    val = _shift(_examples(16, seed=2, with_state_queries=False))
    cfg = TrainConfig(epochs=4, batch_size=32, lr=3e-3, patience=10, max_queries=32, lr_cosine=True, ema_decay=ema)
    dev = select_device("cpu")

    seed_everything(0)
    ref = ForecastModel(_cfg(fm_arch="mix", query_self_attn=False))
    ref_hist = fit(ref, train, val, cfg, dev, log=lambda s: None)

    class Stop(Exception):
        pass

    def stop_at_third(line):
        if line.startswith("epoch   3"):
            raise Stop

    ckpt = tmp_path / "checkpoint.pt"
    seed_everything(0)
    m = ForecastModel(_cfg(fm_arch="mix", query_self_attn=False))
    with pytest.raises(Stop):
        fit(m, train, val, cfg, dev, log=stop_at_third, checkpoint=ckpt)
    assert torch.load(ckpt, weights_only=False)["epoch"] == 1  # 두 epoch까지 저장됨

    seed_everything(123)  # 새 프로세스처럼 RNG와 가중치를 바꾼 뒤 잇는다
    m = ForecastModel(_cfg(fm_arch="mix", query_self_attn=False))
    hist = fit(m, train, val, cfg, dev, log=lambda s: None, checkpoint=ckpt, resume=True)
    assert hist["val_nll"] == pytest.approx(ref_hist["val_nll"], rel=1e-5)
    assert hist["best_epoch_flow"] == ref_hist["best_epoch_flow"]
    for k, v in ref.state_dict().items():
        torch.testing.assert_close(m.state_dict()[k], v)

    other = replace(cfg, lr=1e-3)
    with pytest.raises(ValueError, match="학습 설정"):
        fit(ForecastModel(_cfg(fm_arch="mix", query_self_attn=False)), train, val, other, dev,
            log=lambda s: None, checkpoint=ckpt, resume=True)


def test_physiology_classifier_with_context_guides_and_round_trips(tmp_path):
    """변수를 고르고 t₀ 이전 맥락(anchor, 정적 변수, 직전 치료 one-hot)을 읽는 분류기: 격자 질의가 그 변수로 바뀌고,
    맥락이 gradient에 들어가며, 체크포인트에서 같은 구조로 다시 읽힌다."""
    from ventflow.features.dataset import FeatureSpace
    from ventflow.guidance.physiology import (PhysiologyClassifier, case_context, context_spec, context_width,
                                              load_physiology_classifier)
    from ventflow.guidance.sampler import SharedPathSampler

    torch.manual_seed(5)
    base = dict(fm_arch="mix", fm_steps=2, n_out_vars=6, fm_noise="gp", fm_noise_rho=(0.2,) * 6, fm_noise_ell=(2.0,) * 6)
    direct = ForecastModel(replace(_cfg(), n_strategies=2, **base)).eval()
    free = ForecastModel(replace(_cfg(), n_strategies=0, **base)).eval()
    fs = FeatureSpace(hist_vars=[], out_vars=["hr", "spo2", "support_state", "death", "map", "rr"])
    examples = [replace(ex, anchor=np.pad(ex.anchor, ((0, 2), (0, 0)))) for ex in _examples(3)]
    spec = context_spec(fs, (6, 5, 5, 5, 5, 5, 5, 2, 2))
    assert spec["anchor_codes"] == [0, 1, 4, 5]
    assert spec["therapy_channels"] == [5, 6, 7, 8]  # FiO2와 환기 설정은 t0 상태로 정해져 결정이 새므로 뺀다
    treat0 = np.array([1, 0, 0, 0, 0, 2, -1, 1, 0])
    ctx = case_context([replace(ex, treat0=treat0) for ex in examples], spec)
    assert ctx.shape == (3, context_width(spec)) == (3, 3 * 4 + len(fs.static_num) + 14)
    # 수액 범주 2, 승압제 모름, 진정제 켜짐, 근이완제 꺼짐
    np.testing.assert_array_equal(ctx[:, -14:], [[0, 0, 1, 0, 0] + [0] * 5 + [0, 1, 1, 0]] * 3)
    old = {k: v for k, v in spec.items() if k != "therapy_channels"}  # 고치기 전 체크포인트는 모든 채널을 읽는다
    assert context_width(old) == 3 * 4 + len(fs.static_num) + 40

    clf = PhysiologyClassifier(("hr", "map"), spec, hidden=16, layers=2).eval()
    x, center = torch.randn(3, 48), torch.zeros(3, 48)
    tau, target = torch.full((3,), 0.5), torch.ones(3)
    c = torch.as_tensor(ctx)
    assert not torch.allclose(clf.velocity_score(x, center, tau, target, c),
                              clf.velocity_score(x, center, tau, target, c + 1.0))
    with pytest.raises(ValueError):
        clf(x, center, tau)  # 맥락을 읽는 분류기에 맥락이 없으면 멈춘다

    strategies = [ex.strategy for ex in examples]
    cpu = torch.device("cpu")
    plain = SharedPathSampler(direct, free, fs, cpu, n_out=3).sample(examples, strategies, seed=11)[0]
    guided = SharedPathSampler(direct, free, fs, cpu, n_out=3, classifier=clf).sample(examples, strategies, seed=11)[0]
    for ex, y, yg in zip(examples, plain, guided):
        cont = ~np.isin(ex.query_var, [2, 3])
        assert np.isfinite(yg).all() and not np.allclose(y[:, cont], yg[:, cont])

    path = tmp_path / "physiology.pt"
    torch.save({"state_dict": clf.state_dict(), "config": clf.config(), "signature": {}}, path)
    loaded, _ = load_physiology_classifier(path, cpu)
    assert loaded.variables == ("hr", "map") and loaded.context == spec
    torch.testing.assert_close(loaded(x, center, tau, c), clf(x, center, tau, c))
    old = tmp_path / "old.pt"  # config 없는 예전 체크포인트는 원래 네 변수 분류기
    torch.save({"state_dict": PhysiologyClassifier().state_dict(), "signature": {}}, old)
    assert load_physiology_classifier(old, cpu)[0].variables == ("hr", "map", "rr", "spo2")
