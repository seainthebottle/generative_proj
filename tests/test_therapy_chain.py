"""처치 채널 사슬(TherapyDecoder, data/therapy.py)과 실제 처치 고정(fix_actual). 합성 자료만 쓴다."""

from dataclasses import replace

import numpy as np
import torch

from ventflow.config import seed_everything, select_device
from ventflow.models import ForecastModel, collate_examples
from ventflow.models.states import DEAD
from ventflow.models.training import TrainConfig, fit

from .test_states import _cfg as _state_cfg
from .test_states import _examples

SIZES = (3, 2)  # 채널 0: 3범주(FiO₂ 구간 흉내), 채널 1: on/off


def _cfg(**kw):
    return _state_cfg(path_arch="decoder", state_encoder=True, treat_chain=True, therapy_sizes=SIZES, **kw)


def _with_therapy(exs, seed=0, effect=1.5):
    """채널 0은 사례마다 상수(0·1·2), 채널 1은 채널 0이 2이면 켜진다. 연속값은 채널 0 × effect/2만큼 낮다."""
    rng = np.random.default_rng(seed)
    out = []
    for e in exs:
        c0 = int(rng.integers(0, 3))
        tp = np.stack([np.full(24, c0), np.full(24, int(c0 == 2))], axis=1).astype(np.int64)
        sp = e.state_path
        tp = np.where(((sp >= 0) & (sp != DEAD))[:, None], tp, -1)
        y = e.query_value.copy()
        cont = e.query_var < 2
        hrs = np.clip(np.ceil(e.query_time).astype(int), 1, 24) - 1
        y[cont] -= effect / 2 * np.maximum(tp[hrs, 0], 0)[cont]
        out.append(replace(e, query_value=y, treat_path=tp, treat0=np.array([c0, int(c0 == 2)])))
    return out


def test_shapes_log_prob_and_legacy_batch():
    seed_everything(0)
    m = ForecastModel(_cfg()).eval()
    b = collate_examples(_with_therapy(_examples(6, with_state_queries=False)))
    assert tuple(b.treat_path.shape) == (6, 24, 2) and tuple(b.treat0.shape) == (6, 2)
    p = m.log_prob_parts(b)
    assert p["treat"].shape == (6,) and (p["treat_n"] <= 48).all() and torch.isfinite(p["treat"]).all()
    lp, _ = m.log_prob(b)
    assert torch.allclose(lp, p["flow"] + p["path"] + p["treat"])
    # 처치 없는 사례와 섞여도 [B, 24, K]로 맞춘다
    mix = collate_examples(_with_therapy(_examples(2, with_state_queries=False)) + _examples(1, with_state_queries=False))
    assert tuple(mix.treat_path.shape) == (3, 24, 2) and (mix.treat_path[2] == -1).all()


def test_training_and_fix_actual_channels():
    seed_everything(0)
    train = _with_therapy(_examples(384, seed=1, with_state_queries=False), seed=1)
    val = _with_therapy(_examples(64, seed=2, with_state_queries=False), seed=2)
    m = ForecastModel(_cfg())
    cfg = TrainConfig(epochs=8, batch_size=32, lr=3e-3, patience=8, max_queries=32)
    hist = fit(m, train, val, cfg, select_device("cpu"), log=lambda s: None)
    assert "best_val_nll_treat" in hist
    m.eval()
    exs = _with_therapy(_examples(8, seed=3), seed=3)
    b = collate_examples(exs)
    # 채널 0만 실제로 고정: 채널 0은 실제와 같고, 채널 1은 모델이 (채널 0을 보고) 뽑는다
    m.fix_actual = (0,)
    m.sample(b, 20, generator=torch.Generator().manual_seed(0))
    t = m.last_treat
    assert t.shape == (20, 8, 24, 2)
    act = b.treat_path[..., 0].unsqueeze(0).expand(20, -1, -1)
    known = (act >= 0) & (t[..., 0] >= 0)
    assert torch.equal(t[..., 0][known], act[known])
    on = t[..., 1][known & (act == 2)]
    off = t[..., 1][known & (act == 0)]
    assert on.float().mean() > off.float().mean() + 0.3  # 같은 시간의 앞 채널(고정한 값)을 본다
    # 지정 시나리오(fixed_treat)가 실제 고정보다 먼저다
    m.fixed_treat = torch.zeros(8, 24, 2, dtype=torch.long)
    m.sample(b, 5, generator=torch.Generator().manual_seed(0))
    assert (m.last_treat[m.last_treat >= 0] == 0).all()
    m.fixed_treat, m.fix_actual = None, ()
