"""검토 화면(ventflow.review): 요약, ForecastModel 어댑터, payload·HTML. 합성 입력만 쓴다."""

import json
import re

import numpy as np
import pandas as pd
import pytest
import torch

from ventflow.features import transforms as TR
from ventflow.features.dataset import FeatureSpace
from ventflow.models import ForecastModel
from ventflow.review.export import build_payload, render_html, summarize
from ventflow.review.forecaster import EXTUBATION, MAINTAIN, UNCONDITIONAL, ModelForecaster, QueryGrid

from .synthetic import N_OUT_VARS, make_examples, small_config

OUT = ["hr", "spo2", "support_state", "death"]  # 합성 모델의 출력 4개
assert len(OUT) == N_OUT_VARS


def _fs():
    return FeatureSpace(hist_vars=[f"h{i}" for i in range(6)], out_vars=OUT,
                        out_scalers={v: TR.Scaler(0.0, 1.0, v != "death") for v in OUT})


def _forecaster(n_strategies=0):
    torch.manual_seed(0)
    m = ForecastModel(small_config(n_strategies=n_strategies))
    return ModelForecaster("synthetic", m, _fs(), torch.device("cpu"), batch_size=3)


def test_summarize_kinds():
    rng = np.random.default_rng(0)
    n, T = 50, 24
    vars_ = ("hr", "support_state", "death", "map")
    s = np.full((n, T, len(vars_)), np.nan)
    s[:, :, 0] = rng.normal(80, 5, (n, T))
    s[:, :, 1] = rng.integers(0, 5, (n, T))
    s[:, :, 2] = rng.integers(0, 2, (n, T))
    out = summarize(s, vars_, n_paths=3)
    assert "map" not in out  # 모델이 내지 않은 변수
    hr = out["hr"]
    assert len(hr["q50"]) == T and len(hr["paths"]) == 3
    assert all(a <= b <= c for a, b, c in zip(hr["q10"], hr["q50"], hr["q90"]))
    dist = np.array(out["support_state"]["dist"])
    assert dist.shape == (T, 5) and np.allclose(dist.sum(1), 1, atol=1e-2)
    assert all(0 <= p <= 1 for p in out["death"]["p"])


@pytest.mark.parametrize("n_strategies,conds", [(0, (UNCONDITIONAL,)), (2, (EXTUBATION, MAINTAIN))])
def test_model_adapter_shapes_and_conditions(n_strategies, conds):
    f = _forecaster(n_strategies)
    assert f.conditions == conds
    grid = QueryGrid.hourly(["hr", "map", "spo2", "support_state", "death"])
    ex = make_examples(5, seed=1)
    s = f.sample_examples(ex, grid, conds[0], n_samples=7, seed=3)
    assert s.shape == (5, 7, 24, 5)
    assert np.isnan(s[..., 1]).all()  # map은 이 모델의 출력이 아님
    for j in (0, 2, 3, 4):
        assert np.isfinite(s[..., j]).all()
    assert set(np.unique(s[..., 3])) <= {0, 1, 2, 3, 4}
    assert ((s[..., 2] >= 0) & (s[..., 2] <= 100)).all()  # spo2 범위 제한
    # 같은 seed면 같은 결과
    s2 = f.sample_examples(ex, grid, conds[0], n_samples=7, seed=3)
    assert np.array_equal(s, s2, equal_nan=True)


def test_strategy_condition_changes_samples():
    f = _forecaster(2)
    with torch.no_grad():
        f.model.encoder.strategy_emb.weight.mul_(20)  # 전략 효과를 키워 차이가 보이게
    grid = QueryGrid.hourly(["hr"])
    ex = make_examples(3, seed=2)
    a = f.sample_examples(ex, grid, EXTUBATION, 20, seed=0)
    b = f.sample_examples(ex, grid, MAINTAIN, 20, seed=0)
    assert not np.allclose(a, b)


class _Fake:
    name, kind, info = "fake", "Fake", {"note": "</script><b>x</b>"}
    conditions = (EXTUBATION, MAINTAIN)


def _payload():
    grid = QueryGrid.hourly(["hr", "support_state", "death"])
    displays = [{"observed": i % 2, "history": {"hr": [[-2.0, -1.0], [80.0, 82.0]]}, "actual": {"hr": [[0.5], [85.0]]},
                 "actual_support": [4] * 25, "actual_death": [0] * 25, "obs_end_h": None, "obs_end_reason": None,
                 "ready": {"fio2": True, "peep": None}} for i in range(3)]
    rng = np.random.default_rng(0)

    def sample_fn(f, cond):
        s = np.empty((3, 10, 24, 3))
        s[..., 0] = rng.normal(80 + 5 * cond.strategy, 3, (3, 10, 24))
        s[..., 1] = rng.integers(0, 5, (3, 10, 24))
        s[..., 2] = 0
        return s

    return build_payload([_Fake()], displays, sample_fn, grid, 10, 2, {"split": "val", "seed": 0, "created": "x"})


def test_payload_structure():
    p = _payload()
    assert [s["id"] for s in p["series"]] == ["fake:extubation", "fake:maintain"]
    assert [c["id"] for c in p["cases"]] == ["C001", "C002", "C003"]
    assert set(p["cases"][0]["forecasts"]) == {"fake:extubation", "fake:maintain"}
    assert [v["key"] for v in p["meta"]["variables"]] == ["hr", "support_state", "death"]


def test_render_html_embeds_valid_json_and_escapes_script():
    p = _payload()
    html = render_html(p)
    assert "__REVIEW_DATA__" not in html
    m = re.search(r'<script type="application/json" id="review-data">(.*?)</script>', html, re.S)
    assert m is not None
    assert "</script>" not in m.group(1)
    assert json.loads(m.group(1)) == p
    assert "http://" not in html.replace("http://www.w3.org/2000/svg", "") and "https://" not in html  # 외부 요청 없음


def test_summarize_ignores_filtered_nan_rows():
    rng = np.random.default_rng(1)
    s = np.full((20, 24, 2), np.nan)
    s[:12, :, 0] = rng.normal(80, 5, (12, 24))
    s[:12, :, 1] = rng.integers(0, 5, (12, 24))
    out = summarize(s, ("hr", "support_state"), n_paths=5)
    assert all(np.isfinite(out["hr"]["q50"])) and all(np.isfinite(p).all() for p in np.array(out["hr"]["paths"]))
    assert np.allclose(np.array(out["support_state"]["dist"]).sum(1), 1, atol=1e-2)


def test_postprocess_grid_death_and_room_air():
    from ventflow.review.export import postprocess_grid

    times = np.arange(1, 25, dtype=float)
    vars_ = ("hr", "fio2", "support_state", "death")
    s = np.zeros((3, 24, 4))
    s[..., 0] = 80.0
    s[..., 1] = 0.5
    s[..., 2] = 1.0
    s[0, 10, 3] = 1  # 표본 0: 11h에 사망(이후 0으로 돌아가도 단조로 1)
    s[1, :, 2] = 0  # 표본 1: 내내 실내 공기
    s[2] = np.nan  # 표본 2: 정합성 필터로 비운 행
    out = postprocess_grid(s, times, vars_)
    assert (out[0, 10:, 3] == 1).all() and np.isnan(out[0, 10:, 0]).all() and (out[0, :10, 0] == 80).all()
    assert (out[1, :, 1] == 0.21).all() and (out[1, :, 0] == 80).all()
    assert np.isnan(out[2]).all()
    summ = summarize(out, vars_, n_paths=2)
    dist = np.array(summ["support_state"]["dist"], dtype=float)
    assert np.allclose(dist[:10].sum(1), 1) and dist[15, 0] == 1  # 15h에 살아 있는 표본은 표본 1(실내 공기)뿐


def test_payload_events_and_observed_outcomes():
    p = _payload()
    assert p["meta"]["events"] == ["death", "reintubation", "rescue_ventilation", "respiratory_failure"]
    c0 = p["cases"][0]
    ev = c0["events"]["fake:extubation"]
    assert 0 <= ev["reintubation"] <= 1 and ev["death"] == 0.0
    assert c0["events"]["fake:maintain"]["reintubation"] is None  # 유지 경로에서는 정의하지 않는다
    # 실제: 24시간 내내 침습 환기(4), 사망 없음 → 발관 관찰이면 재삽관 발생, 유지 관찰이면 해당 없음
    assert c0["observed"] == 0 and c0["observed_events"]["reintubation"] == 1 and c0["observed_events"]["death"] == 0
    assert p["cases"][1]["observed_events"]["reintubation"] is None


def test_select_subjects_labels_and_cap():
    import pandas as pd

    from ventflow.review.export import select_subjects

    cases = pd.DataFrame({"subject_id": [1, 1, 1, 1, 2, 2, 3], "action": [0, 0, 1, 1, 1, 1, 0]})
    pos, names = select_subjects(cases, [2, 9, 1], max_per=2, rng=np.random.default_rng(0))
    assert names == ["P1-1", "P3-1", "P3-2"]  # 없는 환자(9)는 건너뛰되 번호는 지정 순서
    assert cases.subject_id.to_numpy()[pos].tolist() == [2, 1, 1]
    assert cases.action.to_numpy()[pos].tolist() == [1, 0, 0]  # 발관 사례 먼저, 상한 2


def test_abrupt_actual_and_generated():
    from ventflow.features.abrupt import N_FEAT, VARS, AbruptReference
    from ventflow.review.export import actual_abrupt, generated_abrupt, select_cases

    rng = np.random.default_rng(0)
    F = lambda n: np.concatenate([rng.normal(0, 3, (n, len(VARS))), rng.normal(0, 0.3, (n, len(VARS)))], axis=1)
    ref = AbruptReference.fit({0: F(300), 1: F(300)})
    pre = np.tile([80.0, 1.0], (len(VARS), 1))
    calm, wild = np.zeros(N_FEAT), np.zeros(N_FEAT)
    wild[0], wild[len(VARS)] = 40.0, 2.0
    a, b = actual_abrupt(ref, pre, calm, 0), actual_abrupt(ref, pre, wild, 0)
    assert b["A"] > a["A"] and b["over_mnt_p95"] and not a["over_mnt_p95"] and b["pct"] > a["pct"]
    assert b["vars"]["hr"]["post"] == 120.0 and b["vars"]["hr"]["sd_ratio"] > 7
    variables = ("hr", "map", "spo2", "rr")
    flat = rng.normal(80, 1, (20, 24, 4))
    jump = flat.copy()
    jump[:, :6, 0] = rng.normal(130, 15, (20, 6))
    g0, g1 = generated_abrupt(ref, pre, flat, variables, 0), generated_abrupt(ref, pre, jump, variables, 0)
    assert g1["s_mean"] > g0["s_mean"] and g1["A_med"] > g0["A_med"]
    assert generated_abrupt(ref, pre, flat[..., 3:], ("temperature",), 0) == {}
    cases = pd.DataFrame({"split": ["val"] * 8, "action": [0, 0, 0, 1, 1, 1, 0, 1], "subject_id": range(8)})
    p = select_cases(cases, "val", 4, np.random.default_rng(0), only=0)
    assert len(p) == 4 and (cases.action.to_numpy()[p] == 0).all()


def test_template_no_duplicate_functions():
    """같은 이름의 함수 선언이 두 번 있으면 브라우저가 스크립트 전체를 멈춘다."""
    from collections import Counter

    from ventflow.review.export import TEMPLATE

    names = re.findall(r"^\s*function\s+(\w+)\s*\(", TEMPLATE.read_text(encoding="utf-8"), re.M)
    assert not [n for n, k in Counter(names).items() if k > 1]
