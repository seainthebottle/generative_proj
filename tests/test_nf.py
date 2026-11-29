"""ProFITi NF 흐름 층(models/nf.py): Shiesh·SITA의 역변환, log-determinant, 예전 설정의 SITA 정규화."""

import numpy as np
import pytest
import torch

from ventflow.config import seed_everything
from ventflow.models import ForecastModel, collate_examples
from ventflow.models.nf import Shiesh

from .synthetic import make_examples, small_config


def _model(seed=0, **cfg):
    seed_everything(seed)
    m = ForecastModel(small_config(**cfg))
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
    from ventflow.models.nf import SITA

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
    from ventflow.models import ModelConfig

    d = small_config().to_dict()
    d.pop("sita_norm")
    assert ModelConfig.from_dict(d).sita_norm == "sqrt"
    assert ModelConfig.from_dict(small_config().to_dict()).sita_norm == "row"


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
