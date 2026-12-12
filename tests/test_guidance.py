"""2단계 guidance(ventflow.guidance): 격자, 분류기, importance resampling·정합성 필터. 합성 입력만 쓴다."""

import numpy as np
import pytest
import torch

from ventflow.config import seed_everything, select_device
from ventflow.features import transforms as TR
from ventflow.features.dataset import FeatureSpace
from ventflow.guidance.classifier import ClassifierConfig, StrategyClassifier
from ventflow.guidance.grid import ensure_queries, grid_pairs, measurement_mask, observed_grid
from ventflow.guidance.sampler import GuidanceConfig, GuidedSampler, effective_sample_size, resample
from ventflow.guidance.train_classifier import (
    ClfTrainConfig, calibration_metrics, fit_classifier, fit_temperature, make_items, predict_logits,
)
from ventflow.models import CaseExample, ForecastModel

from .synthetic import make_examples, small_config

OUT = ["hr", "spo2", "support_state", "death"]
GVARS = ("hr", "spo2")


def _ex(qt, qv, qy, anchor=None):
    anchor = anchor if anchor is not None else np.zeros((4, 3), np.float32)
    return CaseExample(
        hist_var=np.array([1]), hist_value=np.zeros(1, np.float32), hist_feat=np.zeros((1, 2), np.float32),
        static=np.zeros(3, np.float32), static_cat=np.zeros(2, np.int64), anchor=anchor.astype(np.float32),
        query_time=np.asarray(qt, np.float32), query_var=np.asarray(qv, np.int64), query_value=np.asarray(qy, np.float32),
        strategy=0,
    )


def test_observed_grid_locf_and_anchor():
    anchor = np.zeros((4, 3), np.float32)
    anchor[0] = [5.0, 0.1, 1.0]  # hr의 t₀ 이전 마지막 값
    ex = _ex([0.5, 2.0, 2.5, 7.2], [0, 0, 0, 1], [1.0, 2.0, 3.0, 9.0], anchor)
    g = observed_grid(ex, [0, 1], hours=np.array([0.25, 1, 2, 3, 8], np.float32))
    assert g[:, 0].tolist() == [5.0, 1.0, 2.0, 3.0, 3.0]  # 첫 관측 전에는 anchor
    assert g[:, 1].tolist() == [0.0, 0.0, 0.0, 0.0, 9.0]  # anchor도 없으면 0
    m = measurement_mask(ex, [0, 1], hours=np.arange(1, 9, dtype=np.float32))
    assert m[:, 0].nonzero()[0].tolist() == [0, 1, 2]  # (0,1], (1,2], (2,3]
    assert m[:, 1].nonzero()[0].tolist() == [7]


def test_ensure_queries_reuses_and_appends():
    ex = _ex([1.0, 3.3], [2, 0], [4.0, 1.0])
    ex2, idx = ensure_queries(ex, [(1.0, 2), (1.0, 0), (2.0, 0)])
    assert idx.tolist() == [0, 2, 3]
    assert ex2.query_time[:2].tolist() == ex.query_time.tolist()  # 원래 질의는 앞에 그대로
    assert ex2.query_var[2:].tolist() == [0, 0]
    assert len(grid_pairs([0, 1])) == 48


def test_ess_and_resample():
    assert effective_sample_size(np.ones(10)) == pytest.approx(10)
    assert effective_sample_size(np.array([1.0, 0, 0, 0])) == pytest.approx(1)
    assert effective_sample_size(np.zeros(3)) == 0
    idx = resample(np.array([0.0, 1.0, 3.0]), 4000, torch.Generator().manual_seed(0))
    frac = np.bincount(idx, minlength=3) / 4000
    assert frac[0] == 0 and abs(frac[2] - 0.75) < 0.03


def test_classifier_log_prob_and_temperature():
    clf = StrategyClassifier(ClassifierConfig(d_model=8, n_grid_vars=2)).eval()
    ctx, grid = torch.randn(5, 8), torch.randn(5, 24, 2)
    logit = clf(ctx, grid)
    p0 = StrategyClassifier.log_prob(logit, torch.zeros(5, dtype=torch.long)).exp()
    p1 = StrategyClassifier.log_prob(logit, torch.ones(5, dtype=torch.long)).exp()
    assert torch.allclose(p0 + p1, torch.ones(5))
    clf.temperature.fill_(2.0)
    assert torch.allclose(clf(ctx, grid), logit / 2)


def test_fit_temperature_recovers_scale():
    rng = np.random.default_rng(0)
    true = rng.normal(0, 1.5, 20000)
    y = (rng.random(20000) < 1 / (1 + np.exp(-true))).astype(float)
    assert fit_temperature(3.0 * true, y) == pytest.approx(3.0, rel=0.1)


# ----------------------------------------------------------------------------- 표집
def _fs(ss_center=0.0, ss_scale=1.0, death_center=0.0, death_scale=1.0):
    sc = {v: TR.Scaler(0.0, 1.0, v != "death") for v in OUT}
    sc["support_state"] = TR.Scaler(ss_center, ss_scale, True)
    sc["death"] = TR.Scaler(death_center, death_scale, death_scale != 1.0)
    return FeatureSpace(hist_vars=[f"h{i}" for i in range(6)], out_vars=OUT, out_scalers=sc)


class _HrLover(StrategyClassifier):
    """격자 hr 평균이 클수록 유지(a=1) 쪽. guidance가 표본을 그쪽으로 옮기는지 보려는 고정 분류기."""

    def forward(self, ctx, grid):
        return 40.0 * (grid[..., 0].mean(1) - 0.2)  # 0 근처에 두어야 확률이 포화되지 않는다


def _sampler(fs, **cfg):
    seed_everything(0)
    base = ForecastModel(small_config())
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():  # 흐름을 흔들어 표본에 변동을 준다
        for p in base.flow.parameters():
            p.add_(0.1 * torch.randn(p.shape, generator=g))
    clf = _HrLover(ClassifierConfig(d_model=32, n_grid_vars=2))
    return GuidedSampler(base, clf, fs, GVARS, torch.device("cpu"), GuidanceConfig(**cfg))


def test_guidance_shifts_samples_and_reports_diagnostics():
    # support_state를 항상 4(침습 환기)로 만들어 유지(a=1) 표본은 필터를 모두 통과하게 한다
    from ventflow.models import collate_examples

    # death도 항상 0(생존)으로 둔다: +1h 사망 표본은 두 전략 모두와 맞아 필터를 통과하기 때문이다
    s = _sampler(_fs(ss_center=4.0, ss_scale=1e-3, death_scale=1e-3), n_proposals=300, n_out=200, chunk=100)
    # 분류기 격자 질의를 사례 질의에 미리 넣어, 돌려받는 표본에서 격자 hr를 직접 비교한다
    ex = [ensure_queries(e, s.pairs)[0] for e in make_examples(3, seed=5)]
    out1, d1 = s.sample(ex, [1, 1, 1], seed=0)
    out0, d0 = s.sample(ex, [0, 0, 0], seed=0)
    for b, e in enumerate(ex):
        assert out1[b].shape == (200, len(e.query_time))
        g = ensure_queries(e, s.pairs)[1][: s.T * s.V].reshape(s.T, s.V)[:, 0]  # 격자 hr 위치
        plain = s.base.sample(collate_examples([e]), 300, generator=torch.Generator().manual_seed(0))[:, 0].numpy()
        pm = plain[:, g].mean(1)  # 표본별 격자 hr 평균(분류기가 보는 값)
        assert out1[b][:, g].mean() > pm.mean() + 0.3 * pm.std()  # hr가 큰 표본 쪽으로 옮겨 간다
        assert d1[b]["discard_frac"] == 0 and 1 <= d1[b]["ess"] <= 300 and not d1[b]["failed"]
        assert 0 <= d1[b]["p_extubation_given_H"] <= 1
        # 발관(a=0)인데 첫 1시간이 모두 침습 환기 → 모두 버려지고 실패로 표시, 표본은 NaN
        assert d0[b]["discard_frac"] == 1 and d0[b]["failed"] and np.isnan(out0[b]).all()


def test_base_ext_weight_shifts_classifier_odds():
    # 발관을 w배 가중해 학습한 기반이면 분류기의 발관 odds를 w배 해야 한다(logit은 유지의 log odds)
    ex = [ensure_queries(e, _sampler(_fs()).pairs)[0] for e in make_examples(2, seed=5)]
    s1 = _sampler(_fs(ss_center=4.0, ss_scale=1e-3), n_proposals=50, n_out=20, chunk=50)
    _, d1 = s1.sample(ex, [1, 1], seed=0)
    s10 = _sampler(_fs(ss_center=4.0, ss_scale=1e-3), n_proposals=50, n_out=20, chunk=50)
    s10.logit_shift = -float(np.log(10.0))
    _, d10 = s10.sample(ex, [1, 1], seed=0)
    for a, b in zip(d1, d10):
        assert b["p_extubation_given_H"] > a["p_extubation_given_H"]
    s = GuidedSampler(s1.base, s1.clf, s1.fs, GVARS, torch.device("cpu"), base_ext_weight=10.0)
    assert s.logit_shift == pytest.approx(-np.log(10.0))
    with pytest.raises(ValueError):
        GuidedSampler(s1.base, s1.clf, s1.fs, GVARS, torch.device("cpu"), base_ext_weight=0.0)


def test_guidance_rejects_strategy_conditioned_base():
    seed_everything(0)
    base = ForecastModel(small_config(n_strategies=2))
    clf = StrategyClassifier(ClassifierConfig(d_model=32, n_grid_vars=2))
    with pytest.raises(ValueError):
        GuidedSampler(base, clf, _fs(), GVARS, torch.device("cpu"))


def test_fit_classifier_learns_strategy_signal():
    """합성 사례는 전략에 따라 값의 추세가 달라진다. 고정한 인코더 위의 분류기가 그 차이를 배워야 한다."""
    seed_everything(0)
    base = ForecastModel(small_config())
    codes = [0, 1]
    train = make_items(make_examples(400, seed=1, n_queries=(30, 60)), codes)
    val = make_items(make_examples(200, seed=2, n_queries=(30, 60)), codes)
    clf = StrategyClassifier(ClassifierConfig(d_model=32, n_grid_vars=2, hidden=32))
    cfg = ClfTrainConfig(epochs=15, batch_size=32, lr=3e-3, patience=15)
    device = select_device("cpu")
    hist = fit_classifier(base, clf, train, val, cfg, device, log=lambda s: None)
    assert all(not p.requires_grad for p in base.parameters())  # 기반 모델은 고정
    logit = predict_logits(base, clf, val, cfg, device)
    y = np.array([c[2] for c in val], dtype=float)
    m = calibration_metrics(1 / (1 + np.exp(-logit)), y)
    assert m["auroc"] > 0.65, m
    assert hist["best_val_loss"] < np.log(2)


def test_guided_forecaster_on_review_grid():
    from ventflow.review.forecaster import EXTUBATION, MAINTAIN, GuidedForecaster, QueryGrid

    s = _sampler(_fs(), n_proposals=40, chunk=20)
    f = GuidedForecaster("guided", s.base, s.fs, torch.device("cpu"), s)
    assert f.conditions == (EXTUBATION, MAINTAIN)
    grid = QueryGrid.hourly(OUT)
    out = f.sample_examples(make_examples(2, seed=7), grid, EXTUBATION, n_samples=10, seed=0)
    assert out.shape == (2, 10, 24, 4)
    assert len(f.diagnostics["extubation"]) == 2


def test_carried_forward_frac_by_strategy():
    from ventflow.guidance.train_classifier import carried_forward_frac

    a = _ex([0.5, 1.5, 2.5], [0, 0, 0], [1, 2, 3])  # hr: 1~3h 측정, 4~24h 반복
    a.strategy = 0
    b = _ex(np.arange(0.5, 24, 1.0), np.zeros(24), np.zeros(24))  # hr: 매시간 측정
    b.strategy = 1
    out = carried_forward_frac([(a, None, 0), (b, None, 1)], [0], ["hr"])
    assert out["extubation"]["hr"] == pytest.approx(21 / 24, abs=1e-4)
    assert out["maintain"]["hr"] == 0
