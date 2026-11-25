"""급변 점수(features/abrupt.py)와 급변 조건 모델(abrupt_cond). 합성 자료만 쓴다."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch

from ventflow.config import seed_everything, select_device
from ventflow.features.abrupt import N_FEAT, VARS, AbruptReference, features_grid, features_real, pre_stats
from ventflow.models import ProFITi, collate_examples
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
    hist = {"hr": ([-5.0, -3.0, -1.0], [80.0, 82.0, 84.0]), "spo2": ([-2.0, -1.0], [97.0, 97.0])}
    fut = {"hr": ([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [90.0, 100.0, 110.0, 100.0, 90.0, 100.0])}
    f = features_real(hist, fut)
    j = VARS.index("hr")
    assert f[j] == pytest.approx(np.mean([90, 100, 110, 100, 90, 100]) - 82)  # Δμ
    assert f[len(VARS) + j] == pytest.approx(np.log((np.std([90, 100, 110, 100, 90, 100], ddof=1) + 1) / (2 + 1)))
    assert np.isnan(f[VARS.index("spo2")])  # 이후 측정 없음
    pre = pre_stats(hist)
    g = features_grid(pre, {"hr": np.array([[90.0, 100.0, 110.0, 100.0, 90.0, 100.0]])})
    assert np.allclose(g[0, [j, len(VARS) + j]], f[[j, len(VARS) + j]])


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
        ProFITi(small_config(abrupt_cond=True))
    with pytest.raises(ValueError):
        ProFITi(_cfg().__class__(**{**_cfg().to_dict(), "path_arch": "ctx", "static_cat_cardinalities": (2, 3)}))


def test_log_prob_parts_and_components():
    seed_everything(0)
    m = ProFITi(_cfg()).eval()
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
    m = ProFITi(_cfg())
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
