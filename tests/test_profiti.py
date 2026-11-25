import numpy as np
import pytest
import torch

from ventflow.config import select_device, seed_everything
from ventflow.models import ProFITi, collate_examples
from ventflow.models.profiti import Shiesh
from ventflow.models.training import TrainConfig, evaluate_nll, fit, load_checkpoint, save_checkpoint

from .synthetic import make_examples, small_config

MPS = torch.backends.mps.is_available()


def _model(seed=0, **cfg):
    seed_everything(seed)
    m = ProFITi(small_config(**cfg))
    m.eval()
    return m


def _batch(n=4, seed=0, **kw):
    return collate_examples(make_examples(n, seed=seed, **kw), rng=np.random.default_rng(0))


def _randomize_flow(model, scale=0.1):
    """초기화 직후의 흐름은 항등에 가깝다. 검사가 의미 있도록 흐름 가중치를 흔든다."""
    g = torch.Generator().manual_seed(123)
    with torch.no_grad():
        for p in model.flow.parameters():
            p.add_(scale * torch.randn(p.shape, generator=g))


def test_shiesh_inverse_and_large_values():
    act = Shiesh()
    u = torch.tensor([[-50.0, -19.9, -3.0, 0.0, 0.7, 19.9, 20.1, 80.0]])
    mask = torch.ones_like(u, dtype=torch.bool)
    v, logdet = act(u, None, mask)
    assert torch.isfinite(v).all() and torch.isfinite(logdet).all()
    assert torch.allclose(act.inverse(v, None, mask), u, atol=1e-4)


@pytest.mark.parametrize("Q", [16, 256, 1024])
def test_sita_inverse_bounded_for_long_query_sets(Q):
    """행 대각 우세라 역변환 증폭이 Q와 무관하게 1/(d_min(1−ρ))로 묶인다. 점수가 포화돼도 마찬가지."""
    from ventflow.models.profiti import SITA

    torch.manual_seed(0)
    sita = SITA(8, 4, rho=0.9).double()
    with torch.no_grad():  # tanh 점수를 ±1로 포화시키는 최악에 가까운 설정
        sita.q.weight.mul_(50)
        sita.k.weight.mul_(50)
    h = torch.randn(2, Q, 8, dtype=torch.float64)
    mask = torch.ones(2, Q, dtype=torch.bool)
    A, diag = sita.matrix(h, mask)
    off_row = (A - torch.diag_embed(diag)).abs().sum(-1)
    assert (off_row < 0.9 * diag).all()
    z = torch.randn(2, Q, dtype=torch.float64)
    y = sita.inverse(z, h, mask)
    bound = z.abs().amax(-1) / (diag.amin(-1) * (1 - 0.9))
    assert torch.isfinite(y).all() and (y.abs().amax(-1) <= bound + 1e-9).all()
    z_back, _ = sita(y, h, mask)
    assert torch.allclose(z_back, z, atol=1e-8)


def test_legacy_checkpoint_config_uses_sqrt_norm():
    from ventflow.models import ProFITiConfig

    d = small_config().to_dict()
    d.pop("sita_norm")
    assert ProFITiConfig.from_dict(d).sita_norm == "sqrt"
    assert ProFITiConfig.from_dict(small_config().to_dict()).sita_norm == "row"


def test_flow_is_invertible():
    m = _model()
    _randomize_flow(m)
    b = _batch()
    c = m.condition(b)
    y = torch.gather(b.query_value, 1, c["perm"])
    z, _ = m.flow(y, c["h"], c["mask"])
    y_back = m.flow.inverse(z, c["h"], c["mask"])
    assert torch.allclose(y_back[c["mask"]], y[c["mask"]], atol=1e-4)


def test_logdet_matches_autograd_and_is_triangular():
    m = _model().double()
    _randomize_flow(m)
    b = _batch(n=1, n_queries=(6, 7))
    b = type(b)(**{k: (v.double() if v.is_floating_point() else v) for k, v in vars(b).items()})
    c = m.condition(b)
    h, mask = c["h"], c["mask"]
    y0 = torch.gather(b.query_value, 1, c["perm"])

    def f(y):
        return m.flow(y.unsqueeze(0), h, mask)[0].squeeze(0)

    J = torch.autograd.functional.jacobian(f, y0.squeeze(0))
    _, logdet = m.flow(y0, h, mask)
    sign, logabs = torch.linalg.slogdet(J)
    assert sign > 0
    assert torch.allclose(logabs, logdet.squeeze(0), atol=1e-8)
    # 정렬된 순서에서 z_i는 y_j (j > i)에 의존하지 않는다
    assert torch.allclose(torch.triu(J, diagonal=1), torch.zeros_like(J))


def test_log_prob_ignores_padding_and_input_order():
    m = _model()
    _randomize_flow(m)
    ex = make_examples(1, seed=3)[0]
    longer = make_examples(1, seed=4, n_queries=(60, 61))[0]
    b_alone = collate_examples([ex])
    b_padded = collate_examples([ex, longer])
    lp_alone, n_alone = m.log_prob(b_alone)
    lp_padded, n_padded = m.log_prob(b_padded)
    assert n_alone[0] == n_padded[0]
    assert torch.allclose(lp_alone[0], lp_padded[0], atol=1e-4)

    perm = np.random.default_rng(0).permutation(len(ex.query_time))
    ex_perm = type(ex)(**{**vars(ex), "query_time": ex.query_time[perm], "query_var": ex.query_var[perm], "query_value": ex.query_value[perm]})
    lp_perm, _ = m.log_prob(collate_examples([ex_perm]))
    assert torch.allclose(lp_alone, lp_perm, atol=1e-4)


def test_sample_shape_padding_and_reproducibility():
    m = _model()
    _randomize_flow(m)
    b = _batch(n=3)
    s1 = m.sample(b, n_samples=5, generator=torch.Generator().manual_seed(1))
    s2 = m.sample(b, n_samples=5, generator=torch.Generator().manual_seed(1))
    assert s1.shape == (5, 3, b.query_time.shape[1])
    valid = b.query_mask.unsqueeze(0).expand_as(s1)
    assert torch.isfinite(s1[valid]).all()
    assert torch.isnan(s1[~valid]).all()
    assert torch.equal(torch.nan_to_num(s1), torch.nan_to_num(s2))


def test_strategy_conditioned_variant_requires_strategy():
    m = _model(n_strategies=2)
    b = _batch()
    lp, _ = m.log_prob(b)
    assert torch.isfinite(lp).all()
    b.strategy[:] = -1
    with pytest.raises(ValueError):
        m.log_prob(b)


def test_checkpoint_roundtrip(tmp_path):
    m = _model()
    _randomize_flow(m)
    b = _batch()
    lp, _ = m.log_prob(b)
    save_checkpoint(tmp_path / "model.pt", m, extra={"note": "test"})
    m2, extra = load_checkpoint(tmp_path / "model.pt")
    m2.eval()
    lp2, _ = m2.log_prob(b)
    assert extra == {"note": "test"}
    assert torch.allclose(lp, lp2)


@pytest.mark.skipif(not MPS, reason="MPS 없음")
def test_mps_matches_cpu():
    m = _model()
    _randomize_flow(m)
    b = _batch()
    lp_cpu, _ = m.log_prob(b)
    s_cpu = m.sample(b, 4, generator=torch.Generator().manual_seed(0))
    dev = torch.device("mps")
    m_mps = m.to(dev)
    b_mps = b.to(dev)
    lp_mps, _ = m_mps.log_prob(b_mps)
    s_mps = m_mps.sample(b_mps, 4, generator=torch.Generator().manual_seed(0)).cpu()
    assert torch.allclose(lp_cpu, lp_mps.cpu(), rtol=1e-3, atol=1e-2)
    valid = ~torch.isnan(s_cpu)
    assert torch.allclose(s_cpu[valid], s_mps[valid], atol=1e-2)


def test_training_reduces_nll(tmp_path):
    seed_everything(0)
    train = make_examples(256, seed=1)
    val = make_examples(64, seed=2)
    m = ProFITi(small_config())
    cfg = TrainConfig(epochs=8, batch_size=32, lr=3e-3, patience=8, max_queries=32)
    device = select_device("cpu")
    before = evaluate_nll(m, val, cfg, device)
    hist = fit(m, train, val, cfg, device, log=lambda s: None)
    after = evaluate_nll(m, val, cfg, device)
    assert after < before - 0.5, (before, after)
    assert hist["best_val_nll"] == pytest.approx(after, abs=1e-6)


def test_ext_weight_parts_and_weighted_mean():
    """가중 NLL은 전략별 NLL의 (가중치 × 질의 수) 가중 평균이고, 가중치 1이면 보통 평균과 같다."""
    from ventflow.models.training import evaluate_nll_parts

    seed_everything(0)
    m = _model(n_strategies=2)
    _randomize_flow(m)
    val = make_examples(40, seed=3)
    device = select_device("cpu")
    p1 = evaluate_nll_parts(m, val, TrainConfig(max_queries=32), device)
    assert p1["weighted"] == pytest.approx(p1["unweighted"], rel=1e-6)
    p5 = evaluate_nll_parts(m, val, TrainConfig(max_queries=32, ext_weight=5.0), device)
    assert p5["unweighted"] == pytest.approx(p1["unweighted"], rel=1e-6)
    lo, hi = sorted([p5["extubation"], p5["maintain"]])
    assert lo - 1e-6 <= p5["weighted"] <= hi + 1e-6
    # 발관 쪽으로 옮겨 간다
    assert abs(p5["weighted"] - p5["extubation"]) < abs(p1["weighted"] - p1["extubation"])


def test_fit_records_strategy_parts():
    seed_everything(0)
    m = ProFITi(small_config(n_strategies=2))
    cfg = TrainConfig(epochs=2, batch_size=32, max_queries=32, ext_weight=3.0)
    hist = fit(m, make_examples(64, seed=1), make_examples(32, seed=2), cfg, select_device("cpu"), log=lambda s: None)
    for k in ("val_nll_unweighted", "val_nll_extubation", "val_nll_maintain"):
        assert len(hist[k]) == 2
    assert "best_val_nll_extubation" in hist


def test_query_isolation_without_self_attention():
    """query_self_attn = False면 h_k가 다른 질의(측정 패턴)를 보지 않는다. 켜면 본다."""
    from dataclasses import replace

    ex = make_examples(1, seed=5)[0]
    more = replace(ex, query_time=np.r_[ex.query_time, np.arange(1, 25, dtype=np.float32)],
                   query_var=np.r_[ex.query_var, np.zeros(24, dtype=np.int64)],
                   query_value=np.r_[ex.query_value, np.zeros(24, dtype=np.float32)])
    q = len(ex.query_time)
    for self_attn, same in ((False, True), (True, False)):
        m = _model(query_self_attn=self_attn)
        h = []
        for e in (ex, more):
            b = collate_examples([e])
            mem, valid = m.encoder.encode_history(b)
            h.append(m.encoder.condition_queries(mem, valid, b.query_time, b.query_var, b.query_mask)[0, :q])
        assert torch.allclose(h[0], h[1], atol=1e-5) == same


def test_query_isolated_model_trains_and_samples():
    seed_everything(0)
    m = ProFITi(small_config(query_self_attn=False))
    cfg = TrainConfig(epochs=4, batch_size=32, lr=3e-3, patience=4, max_queries=32)
    val = make_examples(32, seed=2)
    before = evaluate_nll(m, val, cfg, select_device("cpu"))
    fit(m, make_examples(128, seed=1), val, cfg, select_device("cpu"), log=lambda s: None)
    assert evaluate_nll(m, val, cfg, select_device("cpu")) < before
    s = m.eval().sample(_batch(n=2), 4, generator=torch.Generator().manual_seed(0))
    assert torch.isfinite(s[~torch.isnan(s)]).all()


def test_old_config_keeps_query_self_attention():
    from ventflow.models import ProFITiConfig

    d = small_config().to_dict()
    d.pop("query_self_attn")
    assert ProFITiConfig.from_dict(d).query_self_attn
