"""이산 상태 사슬(ventflow.models.states)과 ForecastModel 통합. 합성 사례만 쓴다."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from ventflow.config import seed_everything, select_device
from ventflow.features.dataset import state_path
from ventflow.models import ForecastModel, collate_examples
from ventflow.models.states import DEAD, START, StatePathModel, carry_alive, hour_index
from ventflow.models.training import TrainConfig, evaluate_nll_parts, fit, load_checkpoint, save_checkpoint

from .synthetic import make_examples, small_config

SS, DEATH = 2, 3  # 합성 출력 변수 4개 중 상태 질의로 쓸 번호
CENTER, SCALE = 3.0, 1.5


def _cfg(**kw):
    return small_config(n_strategies=2, discrete_states=True, ss_var=SS, death_var=DEATH,
                        ss_center=CENTER, ss_scale=SCALE, n_path_layers=1, **kw)


def _path(strategy: int, rng) -> np.ndarray:
    """발관이면 저유량 산소(1), 가끔 재삽관(4). 유지면 침습 환기(4), 가끔 사망. 뒤쪽은 가끔 퇴실(-1)."""
    if strategy == 0:
        p = np.ones(24, int)
        if rng.random() < 0.3:
            p[int(rng.integers(3, 20)):] = 4
    else:
        p = np.full(24, 4)
        if rng.random() < 0.2:
            p[int(rng.integers(2, 20)):] = DEAD
    if rng.random() < 0.3:
        p[int(rng.integers(12, 24)):] = -1
    return p


def _examples(n, seed=0, with_state_queries=True):
    """연속 질의(변수 0·1) + 경로. with_state_queries면 1..24시의 상태 질의도 넣는다(평가 형식)."""
    rng = np.random.default_rng(seed + 100)
    out = []
    for ex in make_examples(n, seed=seed):
        keep = ex.query_var < 2
        path = _path(ex.strategy, rng)
        t, v, y = [ex.query_time[keep]], [ex.query_var[keep]], [ex.query_value[keep]]
        if with_state_queries:
            h = np.flatnonzero(path >= 0) + 1.0
            ss = carry_alive(torch.as_tensor(path[None])).numpy()[0][h.astype(int) - 1]
            t += [h, h]
            v += [np.full(len(h), SS), np.full(len(h), DEATH)]
            y += [(ss - CENTER) / SCALE, (path[h.astype(int) - 1] == DEAD).astype(float)]
        out.append(replace(ex, query_time=np.concatenate(t).astype(np.float32),
                           query_var=np.concatenate(v).astype(np.int64),
                           query_value=np.concatenate(y).astype(np.float32), state_path=path))
    return out


def _model(seed=0, **kw):
    seed_everything(seed)
    return ForecastModel(_cfg(**kw)).eval()


V4 = dict(path_arch="decoder", state_encoder=True)
ARCHS = pytest.mark.parametrize("arch", [{}, V4], ids=["ctx", "decoder"])


def test_state_path_from_hourly_arrays():
    ss = np.r_[4, 1, 1, 4, -1, -1] + np.zeros(6, int)
    death = np.r_[0, 0, 0, 0, 1, 1]
    ss25, d25 = np.full(25, -1), np.full(25, -1)
    ss25[:6], d25[:6] = ss, death
    p = state_path(ss25, d25)
    assert p.shape == (24,)
    assert p[:5].tolist() == [1, 1, 4, DEAD, DEAD] and (p[5:] == -1).all()


def test_helpers():
    assert hour_index(torch.tensor([0.2, 1.0, 1.01, 23.9, 24.0])).tolist() == [0, 0, 1, 23, 23]
    p = torch.tensor([[1, 1, DEAD, DEAD, -1]])
    assert carry_alive(p).tolist() == [[1, 1, 1, 1, 1]]
    assert StatePathModel.previous(torch.tensor([[1, -1, 4]])).tolist() == [[START, 1, 6]]


def test_collate_state_path_default_and_stack():
    exs = _examples(3)
    b = collate_examples(exs)
    assert b.state_path.shape == (3, 24) and torch.equal(b.state_path[0], torch.as_tensor(exs[0].state_path))
    b0 = collate_examples(make_examples(2))
    assert b0.state_path.shape == (2, 24) and (b0.state_path == -1).all()


@ARCHS
def test_log_prob_parts_counts(arch):
    m = _model(**arch)
    exs = _examples(6)
    b = collate_examples(exs)
    p = m.log_prob_parts(b)
    assert torch.isfinite(p["flow"]).all() and torch.isfinite(p["path"]).all()
    # 흐름은 연속 질의만, 사슬은 아는 시각 중 사망 뒤 고정 칸을 뺀 수
    n_cont = torch.tensor([int((e.query_var < 2).sum()) for e in exs])
    assert torch.equal(p["flow_n"].cpu(), n_cont)
    for i, e in enumerate(exs):
        sp = e.state_path
        prev = np.r_[START, sp[:-1]]
        assert int(p["path_n"][i]) == int(((sp >= 0) & (prev != DEAD)).sum())
    # 상태 질의 값은 흐름 밀도에 영향이 없다(사슬이 맡는다)
    b2 = collate_examples(exs)
    st = (b2.query_var == SS) | (b2.query_var == DEATH)
    b2.query_value[st] += 7.0
    assert torch.allclose(m.log_prob_parts(b2)["flow"], p["flow"])
    # 경로가 다르면 흐름 밀도도 달라진다(연속 값이 경로를 조건으로 받는다)
    b3 = collate_examples(exs)
    b3.state_path[:] = 0
    assert not torch.allclose(m.log_prob_parts(b3)["flow"], p["flow"])


def test_requires_state_path():
    m = _model()
    b = collate_examples(_examples(2))
    b.state_path = torch.empty(0, 24, dtype=torch.long)
    with pytest.raises(ValueError):
        m.log_prob(b)


@ARCHS
def test_sample_state_queries_are_valid_and_monotone(arch):
    m = _model(**arch)
    exs = _examples(4, with_state_queries=True)
    b = collate_examples(exs)
    s1 = m.sample(b, 20, generator=torch.Generator().manual_seed(3))
    s2 = m.sample(b, 20, generator=torch.Generator().manual_seed(3))
    assert torch.equal(torch.nan_to_num(s1), torch.nan_to_num(s2))
    valid = b.query_mask.unsqueeze(0).expand_as(s1)
    assert torch.isfinite(s1[valid]).all() and torch.isnan(s1[~valid]).all()
    for i, e in enumerate(exs):
        q = len(e.query_time)
        x = s1[:, i, :q].numpy()
        d = x[:, e.query_var == DEATH]
        assert set(np.unique(d)) <= {0.0, 1.0}
        order = np.argsort(e.query_time[e.query_var == DEATH])
        assert (np.diff(d[:, order], axis=1) >= 0).all()  # 사망은 흡수 상태
        ss = x[:, e.query_var == SS] * SCALE + CENTER
        assert np.allclose(ss, np.round(ss), atol=1e-5) and ss.min() >= 0 and ss.max() <= 4


@ARCHS
def test_sample_paths_absorbing(arch):
    m = _model(**arch)
    with torch.no_grad():
        for p_ in m.states.head.parameters():  # 사망 쪽 로짓을 키워 사망 경로가 나오게 한다
            p_.zero_()
        m.states.head[1].bias[DEAD] = 1.0
    b = collate_examples(_examples(3))
    paths = m.sample_paths(b, 50, generator=torch.Generator().manual_seed(0))
    assert paths.shape == (150, 24)
    dead = paths == DEAD
    assert dead.any()
    first = torch.where(dead.any(1), dead.float().argmax(1), torch.full((150,), 24))
    after = torch.arange(24)[None] >= first[:, None]
    assert (paths[after] == DEAD).all()


@ARCHS
def test_checkpoint_roundtrip(tmp_path, arch):
    m = _model(**arch)
    b = collate_examples(_examples(3))
    lp, _ = m.log_prob(b)
    save_checkpoint(tmp_path / "m.pt", m)
    m2, _ = load_checkpoint(tmp_path / "m.pt")
    lp2, _ = m2.eval().log_prob(b)
    assert torch.allclose(lp, lp2)
    assert m2.cfg.discrete_states and m2.cfg.ss_var == SS


@ARCHS
def test_training_learns_strategy_dependent_paths(arch):
    """발관 → 저유량 산소, 유지 → 침습 환기를 배우고, 사슬 NLL이 크게 줄어든다."""
    seed_everything(0)
    train, val = _examples(256, seed=1, with_state_queries=False), _examples(64, seed=2, with_state_queries=False)
    m = ForecastModel(_cfg(**arch))
    cfg = TrainConfig(epochs=8, batch_size=32, lr=3e-3, patience=8, max_queries=32)
    dev = select_device("cpu")
    before = evaluate_nll_parts(m, val, cfg, dev)
    hist = fit(m, train, val, cfg, dev, log=lambda s: None)
    after = evaluate_nll_parts(m, val, cfg, dev)
    assert after["path"] < before["path"] - 0.5, (before, after)
    assert "best_val_nll_path" in hist and "best_val_nll_flow" in hist
    m.eval()
    exs = _examples(20, seed=3)
    for a, want in ((0, 1), (1, 4)):
        b = collate_examples([replace(e, strategy=a) for e in exs])
        first = m.sample_paths(b, 20, generator=torch.Generator().manual_seed(0))[:, 0]
        assert (first == want).float().mean() > 0.9


def test_decoder_cases_do_not_leak_across_batch():
    """decoder 사슬의 cross-attention은 사례별 memory만 본다: 묶어서 계산해도 따로 계산한 것과 같다."""
    m = _model(**V4)
    exs = _examples(4)
    p_all = m.log_prob_parts(collate_examples(exs))["path"]
    for i, e in enumerate(exs):
        p_one = m.log_prob_parts(collate_examples([e]))["path"]
        assert torch.allclose(p_all[i], p_one[0], atol=1e-4)


def test_separate_components_have_disjoint_gradients():
    m = _model(**V4)
    assert m.separate_components and not _model().separate_components
    m.train()
    p = m.log_prob_parts(collate_examples(_examples(4)))
    for loss, own in ((-p["path"].sum(), "path"), (-p["flow"].sum(), "flow")):
        m.zero_grad()
        loss.backward(retain_graph=True)
        for name, w in m.named_parameters():
            if m.component_of(name) != own and w.grad is not None:
                assert w.grad.abs().max() == 0, name
    assert m.component_of("state_encoder.encoder.layers.0.linear1.weight") == "path"
    assert m.component_of("encoder.encoder.layers.0.linear1.weight") == "flow"


def test_fit_selects_epoch_per_component():
    seed_everything(0)
    m = ForecastModel(_cfg(**V4))
    cfg = TrainConfig(epochs=4, batch_size=32, lr=3e-3, patience=4, max_queries=32)
    val = _examples(32, seed=2, with_state_queries=False)
    hist = fit(m, _examples(64, seed=1, with_state_queries=False), val, cfg, select_device("cpu"), log=lambda s: None)
    assert 1 <= hist["best_epoch_path"] <= 4 and 1 <= hist["best_epoch_flow"] <= 4
    # 선택한 각 성분의 검증 NLL은 그 성분의 epoch별 최솟값과 같다(합친 모델을 다시 평가한 값)
    assert hist["best_val_nll_path"] == pytest.approx(min(hist["val_nll_path"]), abs=1e-5)
    assert hist["best_val_nll_flow"] == pytest.approx(min(hist["val_nll_flow"]), abs=1e-5)


def test_old_discrete_config_defaults_to_ctx_shared():
    from ventflow.models import ModelConfig

    d = _cfg().to_dict()
    d.pop("path_arch")
    d.pop("state_encoder")
    c = ModelConfig.from_dict(d)
    assert c.path_arch == "ctx" and not c.state_encoder


def test_first_state_constraint_samples_only_allowed_first_state():
    import torch

    from ventflow.config import seed_everything
    from ventflow.models import ForecastModel, collate_examples
    from tests.synthetic import make_examples, small_config

    seed_everything(0)
    cfg = small_config(discrete_states=True, ss_var=0, death_var=1, ss_center=3.0, ss_scale=1.0, n_path_layers=1,
                       path_arch="decoder", state_encoder=True)
    m = ForecastModel(cfg).eval()
    b = collate_examples(make_examples(3, seed=1))
    allowed = torch.zeros(3, 6, dtype=torch.bool)
    allowed[0, [0, 1, 2, 3, 5]] = True  # 발관
    allowed[1, [4, 5]] = True  # 유지
    allowed[2, [2]] = True
    p1 = m.first_state_probs(b)
    assert p1.shape == (3, 6) and torch.allclose(p1.sum(-1), torch.ones(3))
    c = m.condition(b)
    path = m.sample_paths(b, 50, generator=torch.Generator().manual_seed(0), cond=c, first_allowed=allowed)
    first = path.reshape(50, 3, 24)[:, :, 0]
    assert set(first[:, 0].tolist()) <= {0, 1, 2, 3, 5} and set(first[:, 1].tolist()) <= {4, 5}
    assert (first[:, 2] == 2).all()
    y = m.sample(b, 5, generator=torch.Generator().manual_seed(0), first_allowed=allowed)
    assert y.shape[:2] == (5, 3)
