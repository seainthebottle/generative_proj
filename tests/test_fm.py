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
        ProFITi(_state_cfg(path_arch="decoder", state_encoder=True, cfg_drop=0.1))  # NF에는 CFG 없음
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
