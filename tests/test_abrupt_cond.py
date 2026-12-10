"""급변 점수(features/abrupt.py)와 급변 조건 모델(abrupt_cond). 합성 자료만 쓴다."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch

from ventflow.config import seed_everything, select_device
from ventflow.features.abrupt import N_FEAT, VARS, AbruptReference, features_grid, features_real, pre_stats
from ventflow.models import ForecastModel, collate_examples
from ventflow.models.training import TrainConfig, evaluate_nll_parts, fit

from .test_states import SS, DEATH, CENTER, SCALE, _examples
from .synthetic import small_config


def _feats(rng, n, jump=0.0, sd_scale=1.0):
    """[n, 2V] 특성: 평균 변화(Δμ)와 변동 변화(log SD 비)."""
    dmu = rng.normal(0, 3, (n, len(VARS))) + jump
    lsr = rng.normal(0, 0.3, (n, len(VARS))) + np.log(sd_scale)
    return np.concatenate([dmu, lsr], axis=1)


def test_reference_score_properties():
    rng = np.random.default_rng(0)
    mnt, ext = _feats(rng, 800), _feats(rng, 600)
    ref = AbruptReference.fit({0: ext, 1: mnt})
    s = ref.score(ext, 0)
    assert abs(np.nanmean(s)) < 0.05 and 0.9 < np.nanstd(s) < 1.1  # 같은 전략 안에서 정규 점수
    big = ext[:3].copy()
    big[0, 0], big[1, 0], big[2, 0] = 10, 20, 40
    sb = ref.score(big, 0)
    assert sb[0] < sb[1] <= sb[2] <= 3.0
    assert ref.magnitude(big)[2] > ref.magnitude(big)[0]
    assert np.isnan(ref.score(np.full((1, N_FEAT), np.nan), 0)[0])
    back = AbruptReference.from_dict(json.loads(json.dumps(ref.to_dict())))
    assert np.allclose(back.score(ext, 0), s, equal_nan=True)
    with pytest.raises(ValueError):  # 예전 정의의 기준은 거부한다
        AbruptReference.from_dict({"hours": 6, "change_q": {}, "score_q": {}})


def test_features_real_and_grid_agree():
    hist = {"hr": ([-5.0, -3.0, -1.0], [80.0, 82.0, 84.0]), "spo2": ([-2.0, -1.0], [95.0, 95.0]),
            "fio2": ([-8.0], [0.5])}
    fut = {"hr": ([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [90.0, 100.0, 110.0, 100.0, 90.0, 100.0])}
    f = features_real(hist, fut)
    j = VARS.index("hr")
    assert f[j] == pytest.approx(np.mean([90, 100, 110, 100, 90, 100]) - 82)  # Δμ
    assert f[len(VARS) + j] == pytest.approx(np.log((np.std([90, 100, 110, 100, 90, 100], ddof=1) + 1) / (2 + 1)))
    assert np.isnan(f[VARS.index("spo2")])  # 이후 측정 없음
    pre = pre_stats(hist)
    sf_vars = ("hr", "sf")
    assert pre_stats(hist, variables=sf_vars)[1, 0] == pytest.approx(190.0)  # 95 / 0.5, FiO₂는 구간 밖(−8h)이어도 6시간 안 짝
    g = features_grid(pre, {"hr": np.array([[90.0, 100.0, 110.0, 100.0, 90.0, 100.0]])})
    assert np.allclose(g[0, [j, len(VARS) + j]], f[[j, len(VARS) + j]])


def test_sf_pairing_and_grid():
    from ventflow.features.abrupt import add_derived, base_vars, derive_grid, sf_series

    assert base_vars(("hr", "map", "sf", "rr")) == ("hr", "map", "spo2", "fio2", "rr")
    assert base_vars(VARS) == VARS
    # 직전 FiO₂만, 6시간 안, SpO₂ > 97% 제외
    t, x = sf_series(([1.0, 2.0, 3.0, 9.0], [92.0, 99.0, 94.0, 90.0]), ([0.5, 2.5], [0.4, 0.5]))
    assert np.allclose(t, [1.0, 3.0]) and np.allclose(x, [230.0, 188.0])
    assert "sf" not in add_derived({"spo2": ([1.0], [95.0])}, ("sf",))  # FiO₂ 없으면 S/F 없음
    g = derive_grid({"spo2": np.array([[95.0, 99.0]]), "fio2": np.array([[0.5, 0.5]])}, ("sf",))
    assert g["sf"][0, 0] == pytest.approx(190.0) and np.isnan(g["sf"][0, 1])


def _cfg(**kw):
    return small_config(n_strategies=2, discrete_states=True, ss_var=SS, death_var=DEATH, ss_center=CENTER,
                        ss_scale=SCALE, n_path_layers=1, path_arch="decoder", state_encoder=True, abrupt_cond=True, **kw)


def _with_abrupt(exs, seed=0, effect=1.5):
    """급변 점수 s ~ N(0,1)이고 연속 값이 s만큼 시간에 비례해 오른다(급변할수록 크게 움직인다)."""
    rng = np.random.default_rng(seed)
    out = []
    for e in exs:
        s = float(np.clip(rng.normal(), -3, 3))
        y = e.query_value.copy()
        cont = e.query_var < 2
        y[cont] += effect * s * e.query_time[cont] / 24.0 * 3
        out.append(replace(e, query_value=y, abrupt=s if rng.random() > 0.1 else float("nan")))
    return out


def test_requires_decoder_chain():
    with pytest.raises(ValueError):
        ForecastModel(small_config(abrupt_cond=True))
    with pytest.raises(ValueError):
        ForecastModel(_cfg().__class__(**{**_cfg().to_dict(), "path_arch": "ctx", "static_cat_cardinalities": (2, 3)}))


def test_log_prob_parts_and_components():
    seed_everything(0)
    m = ForecastModel(_cfg()).eval()
    b = collate_examples(_with_abrupt(_examples(6)))
    assert b.abrupt.shape == (6,)
    p = m.log_prob_parts(b)
    known = torch.isfinite(b.abrupt)
    assert torch.equal(p["abrupt_n"], known.long()) and torch.isfinite(p["abrupt"]).all()
    assert (p["abrupt"][~known] == 0).all()
    # 급변 점수 예측기·사슬의 s 임베딩은 사슬 성분, 흐름의 s 임베딩은 흐름 성분
    names = dict(m.named_parameters())
    assert m.component_of("states.abrupt_head.1.weight") == "path" and "states.abrupt_head.1.weight" in names
    assert m.component_of("path_cond.s_emb.lin.weight") == "flow" and "path_cond.s_emb.lin.weight" in names
    m.train()
    m.zero_grad()
    (-p["flow"].sum()).backward(retain_graph=True)
    assert all(w.grad is None or w.grad.abs().max() == 0 for n, w in m.named_parameters() if m.component_of(n) == "path")


def test_training_learns_abrupt_effect_and_sampling_uses_it():
    seed_everything(0)
    train = _with_abrupt(_examples(256, seed=1, with_state_queries=False), seed=1)
    val = _with_abrupt(_examples(64, seed=2, with_state_queries=False), seed=2)
    m = ForecastModel(_cfg())
    cfg = TrainConfig(epochs=6, batch_size=32, lr=3e-3, patience=6, max_queries=32)
    hist = fit(m, train, val, cfg, select_device("cpu"), log=lambda s: None)
    assert "best_val_nll_abrupt" in hist
    m.eval()
    # 실제 점수로 생성: s가 큰 사례일수록 연속 값이 크게 오른다
    base = _examples(8, seed=3)
    hi = [replace(e, abrupt=2.5, strategy=0) for e in base]
    lo = [replace(e, abrupt=-2.5, strategy=0) for e in base]
    m.abrupt_mode = "actual"
    g = torch.Generator().manual_seed(0)
    s_hi = m.sample(collate_examples(hi), 30, generator=g)
    s_lo = m.sample(collate_examples(lo), 30, generator=torch.Generator().manual_seed(0))
    b = collate_examples(hi)
    late = (b.query_var < 2) & (b.query_time > 12)
    diff = (torch.nanmean(s_hi[:, late]) - torch.nanmean(s_lo[:, late])).item()
    assert diff > 1.0, diff
    assert torch.allclose(m.last_abrupt, torch.full_like(m.last_abrupt, -2.5))
    # 예측 모드: 예측 분포에서 뽑는다(사례·표본마다 다름), 재현 가능
    m.abrupt_mode = "predict"
    a = m.sample(collate_examples(base), 10, generator=torch.Generator().manual_seed(1))
    s1 = m.last_abrupt.clone()
    a2 = m.sample(collate_examples(base), 10, generator=torch.Generator().manual_seed(1))
    assert torch.equal(torch.nan_to_num(a), torch.nan_to_num(a2)) and torch.equal(s1, m.last_abrupt)
    assert s1.std() > 0.05 and s1.abs().max() <= 3.0


def test_summarize_abrupt_and_compare():
    from ventflow.evaluate import abrupt_compare, summarize_abrupt

    rng = np.random.default_rng(0)
    rows = []
    for i in range(40):
        s = rng.normal()
        rows.append({"action": 0, "subject_id": i, "s_actual": s, "s_gen_mean": 0.5 * s + rng.normal(0, 0.1), "s_gen_sd": 0.8})
    t = summarize_abrupt(rows)
    r = t[t.action == "extubation"].iloc[0]
    assert r.cases == 40 and r.spearman > 0.9 and 0.4 < r.slope < 0.6
    assert t[t.action == "maintain"].iloc[0].cases == "<10"
    # 격자 생성 표본에서 같은 함수로 점수를 잰다
    ref = AbruptReference.fit({0: _feats(rng, 300), 1: _feats(rng, 300)})
    T = np.arange(1, 25, dtype=float)
    names = np.repeat(np.array(list(VARS)), 24)
    times = np.tile(T, len(VARS))
    pre = np.tile([80.0, 1.0], (len(VARS), 1))  # 이전 평균 80, SD 1
    calm = rng.normal(80, 1, (5, len(names)))
    wild = calm.copy()
    wild[:, (names == "hr") & (times <= 6)] = rng.normal(130, 15, (5, 6))  # HR 평균·변동 급변
    lo = abrupt_compare({"t": times, "names": names, "keep": calm}, 0, pre, 0.1, ref)
    hi = abrupt_compare({"t": times, "names": names, "keep": wild}, 0, pre, 0.1, ref)
    assert hi["s_gen_mean"] > 2.5 > lo["s_gen_mean"] and hi["s_actual"] == 0.1


def test_review_abrupt_prediction():
    from types import SimpleNamespace

    from ventflow.review.forecaster import ModelForecaster

    seed_everything(0)
    m = ForecastModel(_cfg()).eval()
    fake = SimpleNamespace(model=m, batch_size=4, max_history=1024, device=torch.device("cpu"))
    exs = _with_abrupt(_examples(6))
    p0 = ModelForecaster.abrupt_prediction(fake, exs, 0)
    p1 = ModelForecaster.abrupt_prediction(fake, exs, 1)
    assert p0.shape == (6, 2) and np.isfinite(p0).all() and (p0[:, 1] > 0).all()
    assert not np.allclose(p0, p1)  # 전략이 조건으로 들어간다
    fake.model = ForecastModel(small_config())
    assert ModelForecaster.abrupt_prediction(fake, exs, 0) is None


def test_definition_rr_12h_and_legacy_reference():
    from ventflow.features.abrupt import LEGACY_VARS, WINDOW_H

    assert "rr" in VARS and WINDOW_H == 6
    hist = {"rr": ([-11.0, -5.0, -3.0, -1.0], [99.0, 15.0, 14.0, 13.0])}  # -11h는 구간 밖
    fut = {"rr": ([1.0, 3.0, 5.0, 7.0], [30.0, 32.0, 34.0, 99.0])}  # 7h는 구간 밖
    f = features_real(hist, fut)
    assert f[VARS.index("rr")] == pytest.approx(32.0 - 14.0)
    # 예전(v6) 기준: 변수 목록이 없으면 HR·MAP·SpO₂, 자기 구간(6h)을 그대로 쓴다
    rng = np.random.default_rng(0)
    old = AbruptReference.fit({0: _feats(rng, 200)[:, :6], 1: _feats(rng, 200)[:, :6]}, hours=6, variables=LEGACY_VARS)
    d = old.to_dict()
    del d["vars"]
    back = AbruptReference.from_dict(d)
    assert back.vars == LEGACY_VARS and back.hours == 6
    F = features_grid(np.tile([80.0, 1.0], (3, 1)), {"hr": rng.normal(80, 1, (4, 24))}, back.hours, back.vars)
    assert F.shape == (4, 6) and np.isfinite(back.score(F, 0)).all()


def test_film_identity_at_init_and_component():
    seed_everything(0)
    m = ForecastModel(_cfg(abrupt_film=True)).eval()
    assert m.path_cond.film is not None and m.component_of("path_cond.film.net.2.weight") == "flow"
    h = torch.randn(3, 5, m.cfg.d_model)
    t = torch.rand(3, 5) * 24
    assert torch.equal(m.path_cond.film(h, t, torch.tensor([0.0, 2.0, float("nan")])), h)  # 0으로 시작
    b = collate_examples(_with_abrupt(_examples(4)))
    p = m.log_prob_parts(b)
    assert torch.isfinite(p["flow"]).all()
    with pytest.raises(ValueError):
        ForecastModel(small_config(n_strategies=2, discrete_states=True, ss_var=SS, death_var=DEATH, ss_center=CENTER,
                             ss_scale=SCALE, path_arch="decoder", state_encoder=True, abrupt_film=True))


def test_film_learns_abrupt_effect():
    seed_everything(0)
    train = _with_abrupt(_examples(256, seed=1, with_state_queries=False), seed=1)
    val = _with_abrupt(_examples(64, seed=2, with_state_queries=False), seed=2)
    m = ForecastModel(_cfg(abrupt_film=True))
    fit(m, train, val, TrainConfig(epochs=6, batch_size=32, lr=3e-3, patience=6, max_queries=32),
        select_device("cpu"), log=lambda s: None)
    m.eval()
    m.abrupt_mode = "actual"
    base = _examples(8, seed=3)
    hi = collate_examples([replace(e, abrupt=2.5, strategy=0) for e in base])
    lo = collate_examples([replace(e, abrupt=-2.5, strategy=0) for e in base])
    s_hi = m.sample(hi, 30, generator=torch.Generator().manual_seed(0))
    s_lo = m.sample(lo, 30, generator=torch.Generator().manual_seed(0))
    late = (hi.query_var < 2) & (hi.query_time > 12)
    assert (torch.nanmean(s_hi[:, late]) - torch.nanmean(s_lo[:, late])).item() > 1.0


def test_abrupt_diagnostics():
    from ventflow.evaluate import abrupt_compare, summarize_abrupt_features, summarize_abrupt_tail

    rng = np.random.default_rng(1)
    ref = AbruptReference.fit({0: _feats(rng, 400), 1: _feats(rng, 400)})
    T = np.arange(1, 25, dtype=float)
    names = np.repeat(np.array(list(VARS)), 24)
    times = np.tile(T, len(VARS))
    pre = np.tile([80.0, 1.0], (len(VARS), 1))
    rows = []
    for i in range(60):
        wild = i % 3 == 0
        keep = rng.normal(80, 1, (20, len(names)))
        if wild:
            keep[:, (names == "hr") & (times <= 6)] = rng.normal(130, 15, (20, 6))
        feat = np.zeros(2 * len(VARS))
        feat[0] = 50.0 if wild else 0.0
        obs = {"t": times, "names": names, "raw": keep[0]}
        r = abrupt_compare({"t": times, "names": names, "keep": keep}, 0, pre, 2.0 if wild else -0.5, ref, feat, obs)
        rows.append(dict(r, action=0, subject_id=i))
    assert {"frac_gen_over", "over_actual", "s_obsgrid", "a_hr_dmu", "g_hr_lsr"} <= set(rows[0])
    t = summarize_abrupt_tail(rows).set_index("action")
    e = t.loc["extubation"]
    assert e.cases == 60 and abs(e.actual_over_rate - 1 / 3) < 0.01 and e.auroc_gen_over > 0.9
    assert e.gen_over_rate_if_over > e.gen_over_rate_if_not_over
    assert t.loc["maintain"].cases == "<10"
    f = summarize_abrupt_features(rows)
    hr = f[(f.action == "extubation") & (f.feature == "hr_dmu")].iloc[0]
    assert hr.cases == 60 and hr.slope > 0.5


def test_abrupt_weight_scales_objective_only():
    seed_everything(0)
    m = ForecastModel(_cfg()).eval()
    b = collate_examples(_with_abrupt(_examples(6)))
    p = m.log_prob_parts(b)
    lp1, n1 = m.log_prob(b)
    lp5, n5 = m.log_prob(b, abrupt_weight=5.0)
    assert torch.allclose(lp5 - lp1, 4 * p["abrupt"], atol=1e-5)
    assert torch.allclose(n5 - n1, 4 * p["abrupt_n"].float())
    # 예전 구조(이전 구간 통계 없음)는 매개변수 이름이 v6·v7 체크포인트와 같다
    assert "states.abrupt_head.0.weight" in dict(m.named_parameters()) and m.states.abrupt_norm is None


def test_abrupt_pre_head_learns_from_pre_stats():
    seed_everything(0)
    rng = np.random.default_rng(5)

    def with_pre(exs):
        out = []
        for e in _with_abrupt(exs, seed=int(rng.integers(1e6)), effect=0.0):
            s = e.abrupt if np.isfinite(e.abrupt) else 0.0
            out.append(replace(e, abrupt_pre=np.array([s + rng.normal(0, 0.3), 0, 1, 1], dtype=np.float32)))
        return out

    train = with_pre(_examples(256, seed=1, with_state_queries=False))
    val = with_pre(_examples(64, seed=2, with_state_queries=False))
    m = ForecastModel(_cfg(abrupt_pre_dim=4))
    assert m.states.abrupt_norm is not None
    with pytest.raises(ValueError):
        m.log_prob_parts(collate_examples(_with_abrupt(_examples(4))))  # 이전 구간 통계 없음
    cfg = TrainConfig(epochs=8, batch_size=32, lr=3e-3, patience=8, max_queries=32, abrupt_weight=20.0)
    fit(m, train, val, cfg, select_device("cpu"), log=lambda s: None)
    m.eval()
    b = collate_examples(val)
    mu, sd = m.predict_abrupt(b)
    ok = torch.isfinite(b.abrupt)
    r = np.corrcoef(mu[ok].numpy(), b.abrupt[ok].numpy())[0, 1]
    assert r > 0.7, r
