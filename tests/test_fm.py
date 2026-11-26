"""조건부 Flow Matching 생성기(models/fm.py)와 classifier-free guidance. 합성 자료만 쓴다."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from ventflow.config import seed_everything, select_device
from ventflow.models import ProFITi, ProFITiConfig, collate_examples
from ventflow.models.fm import VelocityField, integrate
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


def test_config_validation_and_legacy_default():
    with pytest.raises(ValueError):
        ProFITi(_state_cfg(path_arch="decoder", state_encoder=False, cfg_drop=0.1))  # 전용 상태 인코더 필요
    assert ProFITi(_state_cfg(path_arch="decoder", state_encoder=True, cfg_drop=0.1)).encoder.strategy_null is not None
    d = _state_cfg().to_dict()
    for k in ("generator", "fm_layers", "fm_steps", "cfg_drop"):
        d.pop(k)
    assert ProFITiConfig.from_dict(d).generator == "nf"  # 예전 체크포인트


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
