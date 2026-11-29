"""처치 사슬(TreatDecoder, strategy_v9). 합성 자료만 쓴다."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from ventflow.config import seed_everything, select_device
from ventflow.models import ForecastModel, collate_examples
from ventflow.models.states import DEAD
from ventflow.models.training import TrainConfig, evaluate_nll_parts, fit

from .test_states import _cfg as _state_cfg
from .test_states import _examples


def _cfg(**kw):
    return _state_cfg(path_arch="decoder", state_encoder=True, treat_chain=True, **kw)


def _with_treat(exs, seed=0, effect=1.5):
    """처치는 전략과 덜 겹치게: 발관이면 30%, 유지면 70%가 진정제(1)를 쓴다(흐름이 전략 대신 처치로 설명하도록).
    진정제를 쓰는 시각의 연속값은 effect만큼 낮다."""
    rng = np.random.default_rng(seed)
    out = []
    for e in exs:
        on = int(rng.random() < (0.3 if e.strategy == 0 else 0.7))
        tp = np.full(24, on, dtype=np.int64)
        if rng.random() < 0.2:
            tp[int(rng.integers(5, 20)):] = 1 - on
        sp = e.state_path
        tp = np.where((sp >= 0) & (sp != DEAD), tp, -1)
        y = e.query_value.copy()
        cont = e.query_var < 2
        hrs = np.clip(np.ceil(e.query_time).astype(int), 1, 24) - 1
        y[cont] -= effect * (np.maximum(tp[hrs], 0)[cont] == 1)
        out.append(replace(e, query_value=y, treat_path=tp, treat0=1))
    return out


def test_log_prob_parts_components_and_validation():
    seed_everything(0)
    m = ForecastModel(_cfg()).eval()
    b = collate_examples(_with_treat(_examples(6, with_state_queries=False)))
    p = m.log_prob_parts(b)
    assert p["treat"].shape == (6,) and (p["treat_n"] <= 24).all() and torch.isfinite(p["treat"]).all()
    names = dict(m.named_parameters())
    assert m.component_of("treats.head.1.weight") == "path" and "treats.head.1.weight" in names
    assert m.component_of("treat_cond.weight") == "flow" and "treat_cond.weight" in names
    lp, n = m.log_prob(b)
    assert torch.allclose(lp, p["flow"] + p["path"] + p["treat"])
    with pytest.raises(ValueError):
        ForecastModel(_state_cfg(path_arch="ctx", treat_chain=True))
    # 처치 경로 없이 넣으면 사례가 모두 −1이라 항이 0개
    b0 = collate_examples(_examples(3, with_state_queries=False))
    assert (m.log_prob_parts(b0)["treat_n"] == 0).all()


def test_training_learns_treatment_and_flow_uses_it():
    seed_everything(0)
    train = _with_treat(_examples(384, seed=1, with_state_queries=False), seed=1)
    val = _with_treat(_examples(64, seed=2, with_state_queries=False), seed=2)
    m = ForecastModel(_cfg())
    cfg = TrainConfig(epochs=8, batch_size=32, lr=3e-3, patience=8, max_queries=32)
    hist = fit(m, train, val, cfg, select_device("cpu"), log=lambda s: None)
    assert "best_val_nll_treat" in hist and hist["best_val_nll_treat"] < 0.9  # 처음 log 4 ≈ 1.39
    m.eval()
    base = [replace(e, strategy=0) for e in _examples(8, seed=3)]
    m.sample(collate_examples(base), 20, generator=torch.Generator().manual_seed(0))
    t = m.last_treat
    assert t.shape == (20, 8, 24) and (t[t >= 0] == 0).float().mean() > 0.55  # 발관이면 진정제를 더 자주 끔
    # 처치를 지정하면 그대로 따르고, 진정제를 켜면 연속값이 낮아진다
    b = collate_examples(base)
    m.fixed_treat = torch.ones(8, 24, dtype=torch.long)
    on = m.sample(b, 30, generator=torch.Generator().manual_seed(1))
    assert (m.last_treat[m.last_treat >= 0] == 1).all()
    m.fixed_treat = torch.zeros(8, 24, dtype=torch.long)
    off = m.sample(b, 30, generator=torch.Generator().manual_seed(1))
    m.fixed_treat = None
    cont = (b.query_var < 2) & b.query_mask
    assert (torch.nanmean(off[:, cont]) - torch.nanmean(on[:, cont])).item() > 0.7
    parts = evaluate_nll_parts(m, val, cfg, select_device("cpu"))
    assert "treat" in parts and "pathall_weighted" in parts


def test_scenarios_are_paired_and_classes():
    """처치 시나리오(review/scenarios.py): 같은 seed면 처치만 바꿔도 상태 경로가 같다(공통 난수)."""
    from ventflow.review.forecaster import QueryGrid
    from ventflow.review.scenarios import scenario_class, summarize

    assert scenario_class("vasopressor", 1, 1) == {"keep": 3, "stop": 1}
    assert scenario_class("vasopressor", 0, 1) == {"keep": 2, "stop": 0}
    assert scenario_class("sedation", 1, 1) == {"keep": 3, "stop": 2}
    assert scenario_class("sedation", 1, 0) == {"keep": 1, "stop": 0}

    seed_everything(0)
    m = ForecastModel(_cfg()).eval()
    b = collate_examples([replace(e, strategy=1, treat0=3) for e in _examples(4, seed=5)])
    paths, ys = [], []
    for cls in (3, 1):
        m.fixed_treat = torch.full((4, 24), cls, dtype=torch.long)
        ys.append(m.sample(b, 6, generator=torch.Generator().manual_seed(2)))
        paths.append(m.last_path.clone())
    m.fixed_treat = None
    assert torch.equal(paths[0], paths[1])

    grid = QueryGrid.hourly(["map", "hr", "lactate", "ph", "rass", "gcs_motor", "death"])
    rng = np.random.default_rng(0)
    arr = {sc: rng.normal(size=(5, 4, 24, 7)) + (1.0 if sc == "stop" else 0.0) for sc in ("keep", "stop", "natural")}
    for sc in arr:
        arr[sc][..., 6] = 0.0
    arr["stop"][0, :, 20:, 6] = 1.0  # 사례 0은 20시 뒤 사망: 그 뒤 값은 평균에서 뺀다
    tab, traj = summarize(arr, grid, "vasopressor")
    r = tab[(tab["var"] == "map") & (tab.band == "0-6h")].iloc[0]
    assert r.cases == 5 and 0.3 < r.diff_stop_minus_keep < 1.7 and r.ci_lo < r.diff_stop_minus_keep < r.ci_hi
    assert len(traj["map"]["keep"]) == 24
