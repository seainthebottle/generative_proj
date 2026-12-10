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


def _fm_cfg(**kw):
    return _cfg(generator="fm", fm_arch="mix", cfg_drop=0.1, **kw)


def test_treat_drop_hides_groups_only_in_training():
    seed_everything(0)
    m = ForecastModel(_fm_cfg(treat_drop=0.3, therapy_groups=((0,), (1,))))
    tp = torch.ones(4000, 24, 2, dtype=torch.long)
    t0 = torch.ones(4000, 2, dtype=torch.long)
    m.train()
    a, b0 = m._drop_treat(tp, t0)
    hid = (a[:, 0, :] < 0)
    assert abs(hid.all(-1).float().mean().item() - 0.3) < 0.03  # 전부 가림
    one = hid.any(-1) & ~hid.all(-1)
    assert abs(one.float().mean().item() - 0.3) < 0.03  # 한 묶음만
    assert torch.equal(b0 < 0, hid) and ((a < 0).all(1) == hid).all()  # 시간 전체·treat0 같이
    m.eval()
    a, _ = m._drop_treat(tp, t0)
    assert (a == 1).all()


def test_therapy_film_starts_as_identity_and_trains():
    seed_everything(0)
    exs = _with_therapy(_examples(6, with_state_queries=False))
    b = collate_examples(exs)
    base = ForecastModel(_fm_cfg()).eval()
    film = ForecastModel(_fm_cfg(therapy_film=True)).eval()
    film.load_state_dict(base.state_dict(), strict=False)  # 공통 매개변수 같게, 처치 FiLM은 0 초기화
    pb, pf = base.log_prob_parts(b), film.log_prob_parts(b)
    assert torch.allclose(pb["flow"], pf["flow"], atol=1e-5)
    # 학습하면 처치 표현이 쓰인다: 몇 걸음 뒤 FiLM·처치 표현(treat_film)에 gradient가 흐른다
    film.train()
    opt = torch.optim.Adam(film.parameters(), lr=1e-2)
    for _ in range(3):
        opt.zero_grad()
        lp, _ = film.log_prob(b)
        (-lp.sum()).backward()
        opt.step()
    for pre in ("flow.field.films", "treat_film."):
        g = [p.grad for n, p in film.named_parameters() if n.startswith(pre)]
        assert g and any(x is not None and x.abs().sum() > 0 for x in g), pre


def test_treat_guidance_changes_samples_only_when_w_differs():
    seed_everything(0)
    m = ForecastModel(_fm_cfg(therapy_film=True, treat_drop=0.2)).eval()
    with torch.no_grad():  # 처치 효과가 있는 모델 흉내: FiLM·처치 덧셈을 0이 아니게
        for n, p in m.named_parameters():
            if n.startswith("flow.field."):  # 출력 head도 0으로 시작하므로 모두 흔든다
                p.normal_(0, 0.5)
    b = collate_examples(_with_therapy(_examples(4, seed=5), seed=5))
    y1 = m.sample(b, 6, generator=torch.Generator().manual_seed(0))
    m.treat_w = 1.0
    y1b = m.sample(b, 6, generator=torch.Generator().manual_seed(0))
    m.treat_w = 3.0
    y3 = m.sample(b, 6, generator=torch.Generator().manual_seed(0))
    m.treat_w = 1.0
    ok = torch.isfinite(y1) & torch.isfinite(y3)
    assert torch.allclose(y1[ok], y1b[ok]) and not torch.allclose(y1[ok], y3[ok])
