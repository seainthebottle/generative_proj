"""전략 조건 생성의 정합성 필터(ventflow.generation)와 positivity 분류기. 합성 입력만 쓴다."""

import numpy as np
import pytest
import torch

from ventflow.config import seed_everything, select_device
from ventflow.features import transforms as TR
from ventflow.features.dataset import FeatureSpace
from ventflow.generation import ConditionalSampler, FilterConfig, consistent_first_hour
from ventflow.guidance.classifier import ClassifierConfig, StrategyClassifier, propensity_extubation
from ventflow.guidance.grid import ensure_queries
from ventflow.guidance.sampler import GuidedSampler
from ventflow.guidance.train_classifier import ClfTrainConfig, fit_classifier, make_items
from ventflow.models import ProFITi

from .synthetic import make_examples, small_config

OUT = ["hr", "spo2", "support_state", "death"]
SS = OUT.index("support_state")


def _fs(ss_center=0.0, ss_scale=1.0):
    sc = {v: TR.Scaler(0.0, 1.0, v != "death") for v in OUT}
    sc["support_state"] = TR.Scaler(ss_center, ss_scale, True)
    return FeatureSpace(hist_vars=[f"h{i}" for i in range(6)], out_vars=OUT, out_scalers=sc)


def _model(n_strategies=2):
    seed_everything(0)
    m = ProFITi(small_config(n_strategies=n_strategies))
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for p in m.flow.parameters():
            p.add_(0.1 * torch.randn(p.shape, generator=g))
    return m.eval()


def test_consistent_first_hour():
    ss = np.array([0, 1, 2, 3, 4])
    assert consistent_first_hour(ss, 0).tolist() == [True, True, True, True, False]
    assert consistent_first_hour(ss, 1).tolist() == [False, False, False, False, True]


def test_filter_keeps_only_consistent_samples_and_reports_discard():
    # support_state 원래 단위 ≈ 3.5 + 정규화값 → 대략 절반이 4(침습 환기)
    s = ConditionalSampler(_model(), _fs(3.5, 1.0), torch.device("cpu"), FilterConfig(max_rounds=6, batch_size=4))
    ex = [ensure_queries(e, [(1.0, SS)])[0] for e in make_examples(4, seed=3)]  # 돌려받는 표본에 +1h support_state 포함
    for a in (0, 1):
        out, diag = s.sample(ex, [a] * 4, n=30, seed=0)
        for e, o, d in zip(ex, out, diag):
            j = ensure_queries(e, [(1.0, SS)])[1][0]
            fin = np.isfinite(o).all(axis=1)
            assert o.shape == (30, len(e.query_time)) and d["n_kept"] == fin.sum()
            assert consistent_first_hour(s.fs.to_raw("support_state", o[fin, j]), a).all()
            assert 0 < d["discard_frac"] < 1 and not d["failed"]


def test_filter_failure_and_disabled_and_unconditional():
    fs = _fs(4.0, 1e-3)  # 항상 4
    s = ConditionalSampler(_model(), fs, torch.device("cpu"), FilterConfig(max_rounds=2))
    ex = make_examples(2, seed=4)
    out, diag = s.sample(ex, [0, 1], n=10, seed=0)
    assert diag[0]["failed"] and np.isnan(out[0]).all() and diag[0]["discard_frac"] == 1
    assert not diag[1]["failed"] and diag[1]["discard_frac"] == 0 and np.isfinite(out[1]).all()
    off = ConditionalSampler(_model(), fs, torch.device("cpu"), FilterConfig(enabled=False))
    out, diag = off.sample(ex, [0, 0], n=10, seed=0)
    assert np.isfinite(out[0]).all() and diag[0]["discard_frac"] == 1  # 걸러지지 않지만 모순 비율은 기록
    with pytest.raises(ValueError):
        s.sample(ex, None, n=5, seed=0)
    plain = ConditionalSampler(_model(0), fs, torch.device("cpu"))
    out, diag = plain.sample(ex, None, n=5, seed=0)
    assert np.isfinite(out[0]).all() and diag[0]["strategy"] == -1


def test_propensity_classifier_history_only():
    seed_everything(0)
    base = _model(0)
    clf = StrategyClassifier(ClassifierConfig(d_model=32, n_grid_vars=0, hidden=16))
    assert not clf.uses_grid
    items = make_items(make_examples(64, seed=1), [])
    assert items[0][1].shape == (24, 0)
    hist = fit_classifier(base, clf, items, items[:32], ClfTrainConfig(epochs=2, batch_size=16), select_device("cpu"),
                          log=lambda s: None)
    assert np.isfinite(hist["best_val_loss"])
    p = propensity_extubation(base, clf, [c[0] for c in items[:10]], torch.device("cpu"), batch_size=4)
    assert p.shape == (10,) and ((p >= 0) & (p <= 1)).all()
    with pytest.raises(ValueError):  # 이력만 보는 분류기는 guidance에 못 쓴다
        GuidedSampler(base, clf, _fs(), [], torch.device("cpu"))
    with pytest.raises(ValueError):  # 격자 분류기로 positivity를 내지 않는다
        propensity_extubation(base, StrategyClassifier(ClassifierConfig(d_model=32)), [c[0] for c in items[:2]],
                              torch.device("cpu"))
