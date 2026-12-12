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
from ventflow.models import ForecastModel

from .synthetic import make_examples, small_config

OUT = ["hr", "spo2", "support_state", "death"]
SS = OUT.index("support_state")


def _fs(ss_center=0.0, ss_scale=1.0):
    sc = {v: TR.Scaler(0.0, 1.0, v != "death") for v in OUT}
    sc["support_state"] = TR.Scaler(ss_center, ss_scale, True)
    return FeatureSpace(hist_vars=[f"h{i}" for i in range(6)], out_vars=OUT, out_scalers=sc)


def _model(n_strategies=2):
    seed_everything(0)
    m = ForecastModel(small_config(n_strategies=n_strategies))
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for p in m.flow.parameters():
            p.add_(0.1 * torch.randn(p.shape, generator=g))
    return m.eval()


def test_consistent_first_hour():
    ss = np.array([0, 1, 2, 3, 4])
    assert consistent_first_hour(ss, 0).tolist() == [True, True, True, True, False]
    assert consistent_first_hour(ss, 1).tolist() == [False, False, False, False, True]
    # +1h 사망 표본은 support_state 칸이 직전 상태(침습 환기 4)로 채워져도 두 전략 모두와 맞다
    dead = np.array([False, False, False, False, True])
    assert consistent_first_hour(ss, 0, dead).tolist() == [True, True, True, True, True]
    assert consistent_first_hour(np.array([0, 4]), 1, np.array([True, False])).tolist() == [True, True]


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


def test_evaluate_scoring_pipeline_end_to_end():
    """evaluate.py의 사례별 채점(score_case)과 요약이 합성 입력에서 끝까지 도는지."""
    import pandas as pd

    from ventflow.evaluate import score_case
    from ventflow.evaluation.events import EVENTS, HOURS, summarize_events
    from ventflow.evaluation.forecast import summarize

    fs = _fs(3.0, 1.0)
    s = ConditionalSampler(_model(), fs, torch.device("cpu"), FilterConfig(max_rounds=3, batch_size=4))
    pairs = [(float(h), fs.out_codes[v]) for h in range(1, HOURS + 1) for v in ("support_state", "death")]
    orig = make_examples(12, seed=9)
    ext = [ensure_queries(e, pairs)[0] for e in orig]
    per_ex, diag = s.sample(ext, [e.strategy for e in orig], n=20, seed=0)
    rows, ev_rows, hss = [], [], []
    for e, x, smp in zip(orig, ext, per_ex):
        met, evr, hs = score_case(e, x, smp, fs)
        if met is not None:
            assert len(met) == len(e.query_time)
            assert hs["ss_pred"].shape == (24, 5) and np.allclose(hs["ss_pred"].sum(1), 1)
            assert ((hs["death_mono"] >= hs["death_raw"] - 1e-9)).all()  # 단조 적용은 사망 비율을 줄이지 않는다
            rows.append(met)
            ev_rows += evr
            hss.append(hs)
    assert rows and len(ev_rows) == len(rows) * (len(EVENTS) + 4)  # + respiratory_failure 기준별 분해
    for r in ev_rows:
        assert np.isnan(r["p"]) or 0 <= r["p"] <= 1
        if r["event"] in ("reintubation", "rescue_ventilation") and r["action"] == 1:
            assert np.isnan(r["p"])  # 유지 경로에서는 정의하지 않는다
    summarize(pd.concat(rows, ignore_index=True))
    ev = pd.DataFrame(ev_rows)
    summarize_events(ev.assign(action=ev.action.map({0: "extubation", 1: "maintain"})))
    from ventflow.evaluate import summarize_hourly_states

    t = summarize_hourly_states(hss, min_cell=1)
    assert set(t.action) <= {"extubation", "maintain"} and t.hour.between(1, 24).all()
    from ventflow.evaluate import summarize_state_brier

    for hs in hss:
        assert hs["st_pred"].shape == (24, 6) and np.allclose(hs["st_pred"].sum(1), 1)
    sb = summarize_state_brier(hss, min_cell=1)
    assert len(sb) == 8  # 전략 2 × 시간대 4(합성 사례는 관측 상태가 없어 값은 숨겨진다)
    ok = sb[sb.brier.notna()]
    assert ok.brier.between(0, 2).all() and ok.brier_base.between(0, 2).all()


@pytest.mark.parametrize("arch", [{}, dict(path_arch="decoder", state_encoder=True)], ids=["ctx", "decoder"])
def test_discrete_state_model_through_filter_and_scoring(arch):
    """이산 상태 사슬 모델도 같은 생성·채점 경로를 지난다. 상태 질의는 정확한 범주 값이고 사망은 단조다."""
    from ventflow.evaluate import score_case
    from ventflow.evaluation.events import HOURS

    fs = _fs(3.0, 1.0)
    seed_everything(0)
    m = ForecastModel(small_config(n_strategies=2, discrete_states=True, ss_var=SS, death_var=OUT.index("death"),
                             ss_center=3.0, ss_scale=1.0, n_path_layers=1, **arch)).eval()
    s = ConditionalSampler(m, fs, torch.device("cpu"), FilterConfig(max_rounds=8, batch_size=4))
    pairs = [(float(h), fs.out_codes[v]) for h in range(1, HOURS + 1) for v in ("support_state", "death")]
    orig = make_examples(8, seed=5)
    ext = [ensure_queries(e, pairs)[0] for e in orig]
    per_ex, diag = s.sample(ext, [e.strategy for e in orig], n=10, seed=0)
    scored = 0
    for e, x, smp, d in zip(orig, ext, per_ex, diag):
        ok = np.isfinite(smp).all(axis=1)
        assert ok.sum() == d["n_kept"]
        raw_ss = fs.to_raw("support_state", smp[ok][:, x.query_var == SS])
        assert np.isin(raw_ss, [0, 1, 2, 3, 4]).all()
        first = smp[ok][:, (x.query_var == SS) & (x.query_time == 1.0)][:, 0] + 3.0
        dead1 = smp[ok][:, (x.query_var == OUT.index("death")) & (x.query_time == 1.0)][:, 0] >= 0.5
        assert consistent_first_hour(first, e.strategy, dead1).all()
        dq = x.query_var == OUT.index("death")
        dd = smp[ok][:, dq][:, np.argsort(x.query_time[dq])]
        assert (np.diff(dd, axis=1) >= 0).all()
        met, evr, hs = score_case(e, x, smp, fs)
        if met is not None:
            scored += 1
            assert np.allclose(hs["death_raw"], hs["death_mono"])  # 사슬이 이미 단조
    assert scored > 0



@pytest.mark.parametrize("discrete", [False, True], ids=["flow", "chain"])
def test_grid_only_scoring(discrete):
    """격자 전용 채점: 실제 질의를 버린 1시간 격자로 생성해 event·상태만 채점한다."""
    from ventflow.evaluate import grid_example, score_grid_case, summarize_state_brier
    from ventflow.evaluation.events import EVENTS, HOURS

    fs = _fs(3.0, 1.0)
    seed_everything(0)
    kw = dict(discrete_states=True, ss_var=SS, death_var=OUT.index("death"), ss_center=3.0, ss_scale=1.0,
              n_path_layers=1, path_arch="decoder", state_encoder=True) if discrete else {}
    m = ForecastModel(small_config(n_strategies=2, **kw)).eval()
    s = ConditionalSampler(m, fs, torch.device("cpu"), FilterConfig(max_rounds=8, batch_size=4))
    orig = make_examples(6, seed=4)
    grids = [grid_example(e, len(OUT)) for e in orig]
    g = grids[0]
    assert len(g.query_time) == HOURS * len(OUT) and set(g.query_var) == set(range(len(OUT)))
    assert g.strategy == orig[0].strategy and g.group_id == orig[0].group_id
    assert np.array_equal(g.anchor, orig[0].anchor) and np.array_equal(g.hist_var, orig[0].hist_var)
    per_ex, _ = s.sample(grids, [e.strategy for e in orig], n=10, seed=0)
    items = []
    for e, x, smp in zip(orig, grids, per_ex):
        met, ev_rows, hs = score_grid_case(e, x, smp, fs)
        if hs is None:
            continue
        assert len(ev_rows) == len(EVENTS) + 4 + 4  # + 실제 ABG 시각 판정(_abgobs) 4개
        by = {r["event"]: r for r in ev_rows}
        assert by["rf_hypercapnic_abgobs"]["observed"] is by["rf_hypercapnic"]["observed"] or (
            np.isnan(by["rf_hypercapnic_abgobs"]["observed"]) and np.isnan(by["rf_hypercapnic"]["observed"]))
        assert len(met) == len(e.query_time) and np.isfinite(met.crps).all()
        assert hs["st_pred"].shape == (24, 6) and np.allclose(hs["st_pred"].sum(1), 1)
        items.append(hs)
    assert items
    assert len(summarize_state_brier(items, min_cell=1)) > 0



def test_actual_abg_hours_and_no_abg_means_no_abg_event():
    from types import SimpleNamespace

    from ventflow.evaluate import actual_abg_hours
    from ventflow.evaluation.events import detect_events

    fs = SimpleNamespace(out_codes={"hr": 0, "ph": 1, "paco2": 2, "pao2": 3})
    ex = SimpleNamespace(query_time=np.array([0.5, 3.0, 3.2, 7.9, 30.0], np.float32), query_var=np.array([1, 2, 1, 0, 3]))
    assert actual_abg_hours(ex, fs).tolist() == [1.0, 3.0, 4.0, 24.0]  # 7.9h는 hr, 30h는 24로 자름
    # 격자 생성값이 고탄산성이어도 실제 ABG가 없는 사례는 ABG 기준으로 판정하지 않는다
    t = np.repeat(np.arange(1, 25, dtype=float), 2)
    names = np.tile(np.array(["ph", "paco2"]), 24)
    v = np.tile(np.array([7.2, 60.0]), 24)[None, :]
    assert np.isinf(detect_events(t, names, v, 1, np.array([]))["rf_hypercapnic"][0])
    assert detect_events(t, names, v, 1, np.array([3.0]))["rf_hypercapnic"][0] == 3.0
