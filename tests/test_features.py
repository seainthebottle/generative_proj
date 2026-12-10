"""특성 조립 테스트(10.2): 미래 정보 누출, 분할 누출, 변환 왕복, 결측 처리. 합성 입력만 쓴다."""

import numpy as np
import pandas as pd
import pytest

from ventflow.features import transforms as TR
from ventflow.features.dataset import CaseAssembler, FeatureSpace, fit_feature_space, sample_cases

T = pd.Timestamp("2150-01-01")


def h(x):
    return T + pd.Timedelta(hours=x)


def _setup(val_extreme=False):
    cases = pd.DataFrame(
        {
            "stay_id": [1, 2],
            "subject_id": [10, 20],
            "t0": [h(100), h(100)],
            "vent_start": [h(50), h(50)],
            "intime": [h(0), h(0)],
            "outtime": [h(115), h(200)],
            "death_time": [pd.NaT, pd.NaT],
            "death_time_from_dod": [False, False],
            "action": [0, 1],
            "split": ["train", "val"],
            "prior_imv_episodes": [0, 1],
        }
    )
    for c in ("t0", "vent_start", "intime", "outtime", "death_time"):
        cases[c] = cases[c].astype("datetime64[ns]")
    stays = pd.DataFrame(
        {"stay_id": [1, 2], "age": [60.0, 70.0], "gender": ["M", "F"], "first_careunit": ["MICU", "SICU"],
         "admission_type": ["EW", "URGENT"]}
    )
    rows = [
        # stay 1 (train)
        (1, "hr", h(40), h(40), 80.0),  # 48h 창 밖, 72h 창 안
        (1, "hr", h(90), h(90.1), 90.0),
        (1, "hr", h(99), h(101), 95.0),  # 측정은 t₀ 전, 저장은 t₀ 후 → 입력 아님
        (1, "hr", h(105), h(105), 100.0),  # 미래
        (1, "lactate", h(95), h(96), 2.0),
        (1, "hr", h(120), h(120), 110.0),  # 퇴실(115h) 후
        # stay 2 (val)
        (2, "hr", h(90), h(90), 1e4 if val_extreme else 85.0),
        (2, "hr", h(110), h(110), 88.0),
    ]
    obs = pd.DataFrame(rows, columns=["stay_id", "var", "charttime", "available_time", "value"])
    for c in ("charttime", "available_time"):
        obs[c] = obs[c].astype("datetime64[ns]")
    hourly = pd.DataFrame(
        {
            "case": np.repeat([0, 1], 25),
            "hour": np.tile(np.arange(25), 2),
            "support_state": np.r_[np.full(16, 1), np.full(9, -1), np.full(25, 4)],
            "death": np.r_[np.zeros(16), np.full(9, -1), np.zeros(25)].astype(int),
        }
    )
    return cases, stays, obs, hourly


def _asm(val_extreme=False):
    cases, stays, obs, hourly = _setup(val_extreme)
    fs = fit_feature_space(obs, obs, hourly, cases, stays, train_stays={1})
    return fs, CaseAssembler(fs, obs, obs, hourly, cases, stays)


def test_history_has_no_future_or_unstored_records():
    fs, asm = _asm()
    ex = asm.example(0, rng=None)
    hr = fs.hist_codes["hr"]
    # 72h 창 안, t₀까지 저장된 hr은 40h·90h 값 둘(99h는 t₀ 뒤 저장, 105h는 미래)
    assert (ex.hist_var == hr).sum() == 2
    age_h = np.expm1(ex.hist_feat[:, 0])
    assert (age_h >= 0).all() and (age_h <= 72 + 1e-4).all()


def test_legacy_checkpoint_keeps_48h_history():
    fs, _ = _asm()
    d = fs.to_dict()
    del d["history_h"]  # 키가 없는 예전 체크포인트
    old = FeatureSpace.from_dict(d)
    assert old.history_h == 48.0
    cases, stays, obs, hourly = _setup()
    ex = CaseAssembler(old, obs, obs, hourly, cases, stays).example(0, rng=None)
    assert (ex.hist_var == old.hist_codes["hr"]).sum() == 1  # 40h 값은 48h 창 밖


def test_history_starts_no_earlier_than_icu_admission():
    fs, _ = _asm()
    cases, stays, obs, hourly = _setup()
    cases["intime"] = cases["intime"] + pd.Timedelta(hours=60)  # 입실 60h → 창 [60h, 100h]
    ex = CaseAssembler(fs, obs, obs, hourly, cases, stays).example(0, rng=None)
    assert (ex.hist_var == fs.hist_codes["hr"]).sum() == 1


def test_queries_are_after_t0_within_horizon_and_before_discharge():
    fs, asm = _asm()
    ex = asm.example(0, rng=None)
    assert (ex.query_time > 0).all() and (ex.query_time <= 24).all()
    hr_q = ex.query_time[ex.query_var == fs.out_codes["hr"]]
    assert list(hr_q) == [5.0]  # 105h만. 120h는 퇴실 후
    ss_q = ex.query_time[ex.query_var == fs.out_codes["support_state"]]
    assert ss_q.max() == 15  # 퇴실 뒤 시간별 상태는 질의가 아니다


def test_anchor_missing_is_zero_and_flagged():
    fs, asm = _asm()
    ex = asm.example(0, rng=None)
    a_pao2 = ex.anchor[fs.out_codes["pao2"]]
    assert list(a_pao2) == [0, 0, 0]
    a_hr = ex.anchor[fs.out_codes["hr"]]
    assert a_hr[2] == 1 and np.isclose(np.expm1(a_hr[1]), 10.0)  # 90h 값, 10시간 전
    assert list(ex.anchor[fs.out_codes["death"]]) == [0, 0, 1]
    assert np.isfinite(ex.hist_value).all() and np.isfinite(ex.anchor).all()


def test_scalers_use_train_split_only():
    fs_a, _ = _asm(val_extreme=False)
    fs_b, _ = _asm(val_extreme=True)
    assert vars(fs_a.hist_scalers["hr"]) == vars(fs_b.hist_scalers["hr"])
    assert vars(fs_a.out_scalers["hr"]) == vars(fs_b.out_scalers["hr"])


def test_dequantization_only_on_outputs_and_only_with_rng():
    fs, asm = _asm()
    a = asm.example(0, rng=None)
    b = asm.example(0, rng=np.random.default_rng(0))
    assert np.array_equal(a.hist_value, b.hist_value)
    ss = a.query_var == fs.out_codes["support_state"]
    assert not np.array_equal(a.query_value[ss], b.query_value[ss])


@pytest.mark.parametrize("name", list(TR.OUTPUT_TRANSFORMS))
def test_output_transform_roundtrip_and_bounds(name):
    t = TR.OUTPUT_TRANSFORMS[name]
    x = {
        "spo2": np.array([0.0, 50, 90, 100]),
        "fio2": np.array([0.21, 0.4, 1.0]),
        "rass": np.array([-5.0, 0, 4]),
        "gcs_motor": np.array([1.0, 6]),
        "support_state": np.array([0.0, 4]),
        "death": np.array([0.0, 1]),
        "lactate": np.array([0.3, 2, 20]),
    }.get(name, np.array([0.0, 10, 100]))
    z = t.forward(x)
    assert np.isfinite(z).all()
    back = t.inverse(z)
    tol = 0.11 if t.kind == "logit" else 1e-6  # logit은 경계를 ε만큼 안쪽으로 당긴다
    assert np.allclose(back, x, atol=tol)


def test_sample_cases_keeps_all_extubation_and_k_maintain():
    cases = pd.DataFrame(
        {"subject_id": [1] * 10 + [2] * 3, "action": [0] + [1] * 9 + [1] * 3, "split": "train"}
    )
    pos = sample_cases(cases, "train", 4, np.random.default_rng(0))
    s = cases.iloc[pos]
    assert (s.action == 0).sum() == 1
    assert s[s.action == 1].groupby("subject_id").size().to_dict() == {1: 4, 2: 3}


def test_crps_matches_definition_and_point_mass():
    from ventflow.evaluation.forecast import crps_samples

    rng = np.random.default_rng(0)
    s = rng.normal(size=(200, 3))
    y = np.array([0.0, 1.0, -2.0])
    brute = np.abs(s - y).mean(0) - 0.5 * np.abs(s[:, None, :] - s[None, :, :]).mean((0, 1))
    assert np.allclose(crps_samples(s, y), brute)
    assert np.allclose(crps_samples(np.full((10, 1), 3.0), np.array([1.0])), 2.0)  # 점예측은 MAE


def test_feature_space_roundtrip():
    from ventflow.features.dataset import FeatureSpace

    fs, _ = _asm()
    fs2 = FeatureSpace.from_dict(fs.to_dict())
    assert vars(fs2.out_scalers["hr"]) == vars(fs.out_scalers["hr"])
    y = fs.out_scalers["hr"](np.array([80.0]))
    assert np.allclose(fs2.to_raw("hr", y), 80.0)


def test_strategy_not_revealed_in_anchor_or_static():
    """두 전략이 같은 H를 공유해야 한다(원칙 3·4): 전략에 따라 정해지는 값이 입력에 없어야 한다."""
    fs, asm = _asm()
    a, b = asm.example(0, None), asm.example(1, None)  # 발관(t₀ 상태 1), 유지(t₀ 상태 4)
    code = fs.out_codes["support_state"]
    assert np.array_equal(a.anchor[code], b.anchor[code])
    assert np.array_equal(a.anchor[fs.out_codes["death"]], b.anchor[fs.out_codes["death"]])


def test_prior_imv_episodes_counts_only_finished_earlier_episodes():
    from ventflow.features.dataset import prior_imv_episodes

    cases = pd.DataFrame({"stay_id": [1, 1, 2], "vent_start": [h(10), h(60), h(10)]})
    vent = pd.DataFrame({
        "stay_id": [1, 1, 1, 1, 2],
        "starttime": [h(0), h(10), h(30), h(60), h(10)],
        "endtime": [h(5), h(25), h(50), h(90), h(40)],
        "ventilation_status": ["InvasiveVent", "InvasiveVent", "HFNC", "InvasiveVent", "InvasiveVent"],
    })
    # 사례 0: h(5)에 끝난 구간 1개. 사례 1: h(5)·h(25) 2개(HFNC는 세지 않음). 사례 2: 없음
    assert prior_imv_episodes(cases, vent).tolist() == [1, 2, 0]


def test_legacy_feature_space_keeps_three_static_covariates():
    from ventflow.features.dataset import STATIC_NUM_LEGACY, FeatureSpace

    fs, _ = _asm()
    d = fs.to_dict()
    assert len(fs.static_num) == 4
    d.pop("static_num")
    assert FeatureSpace.from_dict(d).static_num == STATIC_NUM_LEGACY


def test_dequantization_width_discrete_vs_integer_recorded():
    """이산 출력은 폭 0.5(반올림 경계와 0.25 여유), 정수로 기록된 연속값은 폭 1."""
    rng = np.random.default_rng(0)
    x = np.zeros(20000)
    for name, width in (("death", 0.5), ("support_state", 0.5), ("rass", 0.5), ("gcs_motor", 0.5), ("hr", 1.0)):
        t = TR.OUTPUT_TRANSFORMS[name]
        d = TR.dequantize(x, t, rng)
        assert d.min() >= -width / 2 and d.max() < width / 2
        assert d.max() - d.min() > 0.95 * width
        if width < 1:
            assert np.array_equal(np.rint(d), x)  # 반올림하면 원래 범주


def test_derived_obs_pairs_and_availability():
    import pandas as pd

    from ventflow.features.derived import derived_obs

    T = pd.Timestamp("2150-01-01 12:00")
    h = pd.Timedelta(hours=1)

    def rows(var, items):  # (시각 오프셋 h, 저장 지연 h, 값)
        return [{"stay_id": 1, "var": var, "charttime": T + o * h, "available_time": T + (o + d) * h, "value": v}
                for o, d, v in items]

    target = pd.DataFrame(rows("pao2", [(0, 0.5, 60.0), (-5, 0, 80.0)]) + rows("fio2", [(-1, 0, 0.5), (-8, 0, 0.4)])
                          + rows("spo2", [(0, 0, 99.0), (0.2, 0, 92.0)]) + rows("rr", [(-0.5, 0, 23.0)])
                          + rows("paco2", [(0, 0, 50.0)]))
    hist = pd.DataFrame(rows("minute_volume", [(-1, 1.5, 8.0)]) + rows("tidal_volume_spontaneous", [(0, 0, 400.0), (1, 0, 30.0)])
                        + rows("respiratory_rate_total", [(-0.25, 0, 20.0)]))
    d = derived_obs(hist, target)
    g = {v: x.reset_index(drop=True) for v, x in d.groupby("var")}
    assert len(g["pf_ratio"]) == 1 and g["pf_ratio"].value[0] == 120.0  # −5h PaO₂의 FiO₂(−8h)는 2시간 밖
    assert g["pf_ratio"].available_time[0] == T + 0.5 * h
    assert len(g["sf_ratio"]) == 1 and g["sf_ratio"].value[0] == 184.0  # SpO₂ 99는 뺀다
    assert abs(g["rox"].value[0] - 184 / 23) < 1e-9
    assert g["ve_corr"].value[0] == 10.0 and g["ve_corr"].available_time[0] == T + 0.5 * h  # 분당 환기량이 늦게 저장
    assert len(g["f_vt"]) == 1 and g["f_vt"].value[0] == 50.0  # VT 30 mL는 뺀다


def test_assembler_rebuilds_derived_tokens_and_pre_stats():
    from ventflow.features.dataset import fit_abrupt_pre
    from ventflow.features.derived import derived_obs

    cases, stays, obs, hourly = _setup()
    extra = pd.DataFrame([(1, "pao2", h(95), h(95.5), 70.0), (1, "fio2", h(94), h(94), 0.5),
                          (1, "hr", h(97), h(97), 100.0), (1, "hr", h(98), h(98), 110.0)],
                         columns=["stay_id", "var", "charttime", "available_time", "value"])
    for c in ("charttime", "available_time"):
        extra[c] = extra[c].astype("datetime64[ns]")
    obs = pd.concat([obs, extra], ignore_index=True)
    train_obs = pd.concat([obs, derived_obs(obs, obs, ["pf_ratio"])], ignore_index=True)  # 학습: 붙여서 특성 공간을 맞춘다
    fs = fit_feature_space(train_obs, obs, hourly, cases, stays, train_stays={1})
    assert "pf_ratio" in fs.hist_vars
    asm0 = CaseAssembler(fs, train_obs, obs, hourly, cases, stays)
    fs.abrupt_pre = fit_abrupt_pre(asm0, np.array([0, 1]), ("hr", "map", "spo2", "rr"), 6.0)
    asm = CaseAssembler(fs, obs, obs, hourly, cases, stays)  # 평가: 유도 지표가 없는 관측에서 다시 만든다
    ex = asm.example(0, rng=None)
    assert (ex.hist_var == fs.hist_codes["pf_ratio"]).sum() == 1
    assert ex.abrupt_pre.shape == (20,) and np.isfinite(ex.abrupt_pre).all()
    assert ex.abrupt_pre[2] == pytest.approx(np.log1p(2))  # 94–100h 안 hr: 97·98h(90h는 6시간 밖, 99h는 저장이 t₀ 뒤)
    fs2 = type(fs).from_dict(fs.to_dict())
    assert fs2.abrupt_pre == fs.abrupt_pre


def test_therapy_target_from_channel_array():
    """처치 채널 사슬: cases.attrs['therapy'][therapy_idx] [25, K] → 1…24시 경로(관측 끝 뒤 −1)와 t₀ 직전 창."""
    fs, _ = _asm()
    fs.therapy = ["a", "b"]
    cases, stays, obs, hourly = _setup()
    arr = np.zeros((2, 25, 2), dtype=np.int8)
    arr[0, :, 0] = np.arange(25) % 3
    arr[0, 0, 1] = 1
    cases["therapy_idx"] = [0, 1]
    cases.attrs["therapy"] = arr
    ex = CaseAssembler(fs, obs, obs, hourly, cases, stays).example(0, rng=None)
    assert ex.treat_path.shape == (24, 2) and list(ex.treat0) == [0, 1]
    assert ex.treat_path[0, 0] == 1 and (ex.treat_path[15:] == -1).all()  # 사례 0은 15시 뒤 상태 모름(퇴실)
