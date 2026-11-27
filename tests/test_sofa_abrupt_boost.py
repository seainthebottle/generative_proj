"""합성 입력 기반 단위 테스트: SOFA·삽관 맥락, 분포형 급변 분류기, 발관 예측 보강 모델, 사후 재표집."""

from __future__ import annotations

import base64
import json

import numpy as np
import pandas as pd
import torch

from ventflow.data import queries as Q
from ventflow.data.sofa import SOFA_SUBSCORES, build_case_pre_context, build_sofa_obs
from ventflow.features import transforms as TR
from ventflow.features.dataset import (
    CaseAssembler,
    FeatureSpace,
    fit_abrupt_reference,
    fit_feature_space,
)
from ventflow.guidance.abrupt_classifier import (
    CLF_FEAT_DIM,
    KNOTS,
    AbruptClassifierSuite,
    sample_continuous_from_bins_torch,
)
from ventflow.guidance.sampler import AbruptGuidedSampler
from ventflow.models import ProFITi, ProFITiConfig, collate_examples
from ventflow.models.training import TrainConfig, evaluate_nll_parts, load_checkpoint, save_checkpoint


def _synthetic_assembly(n_stays: int = 24, seed: int = 7):
    rng = np.random.default_rng(seed)
    t_base = pd.Timestamp("2150-01-01 00:00:00")
    stays_rows, cases_rows, vent_rows, proc_rows, sofa_rows, obs_rows, hourly_rows = [], [], [], [], [], [], []
    case_idx = 0

    for sid in range(1, n_stays + 1):
        intime = t_base + pd.Timedelta(days=sid)
        outtime = intime + pd.Timedelta(hours=120)
        sp = "train" if sid <= 16 else "val"
        stays_rows.append({
            "subject_id": 1000 + sid,
            "hadm_id": 2000 + sid,
            "stay_id": sid,
            "intime": intime,
            "outtime": outtime,
            "age": float(45 + sid),
            "gender": "M" if sid % 2 == 0 else "F",
            "first_careunit": "MICU",
            "admission_type": "EW EMER.",
        })
        v_start = intime + pd.Timedelta(hours=4)
        v_end = intime + pd.Timedelta(hours=80)
        vent_rows.append({"stay_id": sid, "starttime": v_start, "endtime": v_end, "ventilation_status": "InvasiveVent"})
        proc_rows.append({
            "stay_id": sid,
            "itemid": Q.ITEM_INTUBATION,
            "starttime": v_start + pd.Timedelta(minutes=15),
            "storetime": v_start + pd.Timedelta(minutes=30),
        })

        for hr in range(1, 96):
            et = intime + pd.Timedelta(hours=hr)
            resp = int((sid + hr // 12) % 4)
            cv = int((sid % 3))
            sofa_rows.append({
                "stay_id": sid,
                "starttime": et - pd.Timedelta(hours=1),
                "endtime": et,
                "sofa_resp": float(resp),
                "sofa_coag": 0.0,
                "sofa_liver": 0.0,
                "sofa_cv": float(cv),
                "sofa_cns": 1.0,
                "sofa_renal": float(sid % 2),
                "sofa_total": float(resp + cv + 1 + (sid % 2)),
            })

        for action, t0_off in ((1, 52), (0, 72)):
            t0 = intime + pd.Timedelta(hours=t0_off)
            cases_rows.append({
                "subject_id": 1000 + sid,
                "hadm_id": 2000 + sid,
                "stay_id": sid,
                "t0": t0,
                "vent_start": v_start,
                "vent_end": v_end,
                "intime": intime,
                "outtime": outtime,
                "death_time": pd.NaT,
                "action": action,
                "split": sp,
                "prior_imv_episodes": sid % 2,
            })
            high_risk = (sid % 3 == 0) and (action == 0)
            for h in range(25):
                if h == 0:
                    ss, d = 4, 0
                elif action == 1:
                    ss, d = 4, 0
                else:
                    ss = 4 if (high_risk and h >= 6) else 1
                    d = 0
                hourly_rows.append({"case": case_idx, "hour": h, "support_state": ss, "death": d})
            case_idx += 1

        # 생체징후 관측(이력 + 미래)
        for h_off in range(10, 100, 2):
            ct = intime + pd.Timedelta(hours=h_off)
            jump = 25.0 if (sid % 3 == 0 and h_off > 72) else rng.normal(0, 2.0)
            for vname, base in (("hr", 80.0 + jump), ("map", 75.0 - 0.5 * jump), ("spo2", 97.0), ("rr", 18.0 + 0.3 * jump),
                                ("ph", 7.40), ("paco2", 40.0), ("pao2", 95.0), ("fio2", 0.35), ("lactate", 1.2),
                                ("temperature", 36.8), ("rass", -1.0), ("gcs_motor", 6.0)):
                obs_rows.append({
                    "stay_id": sid,
                    "var": vname,
                    "charttime": ct,
                    "available_time": ct,
                    "value": float(np.clip(base + rng.normal(0, 1.0), 0.21 if vname == "fio2" else -5, 99.5 if vname == "spo2" else 200)),
                })

    stays = pd.DataFrame(stays_rows)
    cases = pd.DataFrame(cases_rows)
    vent = pd.DataFrame(vent_rows)
    procs = pd.DataFrame(proc_rows)
    sofa = pd.DataFrame(sofa_rows)
    obs = pd.DataFrame(obs_rows)
    hourly = pd.DataFrame(hourly_rows)

    sofa_obs = build_sofa_obs(sofa)
    ctx = build_case_pre_context(cases, sofa, vent, procs)
    for col in ctx.columns:
        if col not in ("stay_id", "t0"):
            cases[col] = ctx[col].to_numpy()
    hist_obs = pd.concat([obs, sofa_obs], ignore_index=True)
    target_obs = obs[obs["var"].isin([v for v in TR.OUTPUT_VARS if v not in ("support_state", "death")])].copy()
    return cases, hourly, stays, hist_obs, target_obs, sofa, vent, procs


def test_sofa_and_intubation_leakage_guard():
    cases, _, _, _, _, sofa, vent, procs = _synthetic_assembly(n_stays=6)
    t0_first = cases.loc[0, "t0"]
    sid_first = int(cases.loc[0, "stay_id"])
    # t₀ 직전 30분(endtime = t₀ - 0.5h → available_time = t₀ + 0.5h > t₀)에 극단적인 SOFA 20점을 주입해도 t₀ 시점 맥락에 누출되지 않아야 함
    leaked_sofa = pd.concat([
        sofa,
        pd.DataFrame([{
            "stay_id": sid_first,
            "starttime": t0_first - pd.Timedelta(minutes=90),
            "endtime": t0_first - pd.Timedelta(minutes=30),
            "sofa_resp": 4.0, "sofa_coag": 4.0, "sofa_liver": 4.0,
            "sofa_cv": 4.0, "sofa_cns": 4.0, "sofa_renal": 4.0, "sofa_total": 24.0,
        }]),
    ], ignore_index=True)
    # storetime > t₀인 삽관 시술도 참조하지 않아야 함
    late_proc = pd.DataFrame([{
        "stay_id": sid_first,
        "itemid": Q.ITEM_INTUBATION,
        "starttime": cases.loc[0, "vent_start"] + pd.Timedelta(hours=1),
        "storetime": t0_first + pd.Timedelta(hours=2),
    }])
    ctx_clean = build_case_pre_context(cases.iloc[:2], sofa, vent, pd.DataFrame(columns=procs.columns))
    ctx_leak_test = build_case_pre_context(cases.iloc[:2], leaked_sofa, vent, late_proc)
    assert float(ctx_leak_test.loc[0, "sofa_total"]) == float(ctx_clean.loc[0, "sofa_total"])
    assert float(ctx_leak_test.loc[0, "intub_elapsed_h"]) == float(ctx_clean.loc[0, "intub_elapsed_h"])


def test_distributional_abrupt_classifier_and_boosted_profiti(tmp_path):
    cases, hourly, stays, hist_obs, target_obs, _, _, _ = _synthetic_assembly(n_stays=24)
    train_stays = set(cases.loc[cases.split == "train", "stay_id"].tolist())
    fs = fit_feature_space(hist_obs, target_obs, hourly, cases, stays, train_stays, use_pre_context=True)
    for c in SOFA_SUBSCORES:
        assert c in fs.hist_vars
        assert c in fs.static_num

    asm = CaseAssembler(fs, hist_obs, target_obs, hourly, cases, stays)
    asm.state_queries = False
    train_pos = np.flatnonzero((cases.split == "train").to_numpy())
    val_pos = np.flatnonzero((cases.split == "val").to_numpy())

    ref = fit_abrupt_reference(asm, train_pos, progress=False)
    fs.abrupt = ref.to_dict()
    asm.abrupt_ref = ref

    suite = AbruptClassifierSuite.fit(asm, train_pos, n_folds=3, n_seeds=1, seed=7, include_context=True)
    fs.abrupt_clf_b64 = base64.b64encode(suite.to_bytes()).decode("ascii")
    # FeatureSpace.to_dict()가 JSON 직렬화 가능한지 검증(evaluate.py 호환)
    dumped = json.dumps(fs.to_dict(), sort_keys=True, default=float)
    fs_reloaded = FeatureSpace.from_dict(json.loads(dumped))
    asm2 = CaseAssembler(fs_reloaded, hist_obs, target_obs, hourly, cases, stays)
    asm2.state_queries = False
    assert asm2.abrupt_clf is not None

    # 계층화 역CDF 표집 점검: 연속 값이며 [-3, 3] 범위 안이고 확률 합이 1인지 확인
    ex0 = asm2.example(int(val_pos[0]), rng=None)
    assert ex0.clf_feat is not None and ex0.clf_feat.shape == (CLF_FEAT_DIM,)
    assert ex0.abrupt_cdf is not None and np.isclose(ex0.abrupt_cdf.sum(), 1.0, atol=1e-4)
    u = torch.linspace(0.02, 0.98, 50).unsqueeze(1).expand(50, 2)
    bp = torch.as_tensor(np.stack([ex0.abrupt_cdf, ex0.abrupt_cdf]), dtype=torch.float32)
    s_drawn = sample_continuous_from_bins_torch(bp, u)
    assert s_drawn.shape == (50, 2)
    assert torch.all((s_drawn >= -3.0) & (s_drawn <= 3.0))
    assert float(s_drawn[:, 0].std()) > 0.2  # 상수로 뭉개지지 않음

    # 발관 예측 보강 + 분포형 급변 분류기 결합 ProFITi 순전파·역전파·생성·체크포인트 점검
    ss_sc = fs_reloaded.out_scalers["support_state"]
    cfg = ProFITiConfig(
        n_hist_vars=len(fs_reloaded.hist_vars),
        n_out_vars=len(fs_reloaded.out_vars),
        n_hist_feats=2,
        n_static=len(fs_reloaded.static_num),
        static_cat_cardinalities=fs_reloaded.cat_cardinalities(),
        n_strategies=2,
        d_model=32,
        n_heads=4,
        n_enc_layers=1,
        n_dec_layers=1,
        dim_ff=64,
        n_flow_blocks=2,
        query_self_attn=False,
        discrete_states=True,
        ss_var=fs_reloaded.out_codes["support_state"],
        death_var=fs_reloaded.out_codes["death"],
        ss_center=float(ss_sc.center),
        ss_scale=float(ss_sc.scale),
        path_arch="decoder",
        state_encoder=True,
        abrupt_cond=True,
        abrupt_film=True,
        query_anchor_cond=True,
        strategy_heads=True,
        clf_cond_dim=CLF_FEAT_DIM,
        abrupt_clf_bins=len(KNOTS) - 1,
        abrupt_var_film=True,
    )
    model = ProFITi(cfg)
    exs = [asm2.example(int(i), np.random.default_rng(i)) for i in train_pos[:6]]
    batch = collate_examples(exs, max_queries=32, max_history=128, pad_multiple=16)

    logp, n = model.log_prob(batch)
    loss = -logp.sum() / n.sum()
    loss.backward()
    assert model.states.head_ext[-1].weight.grad is not None
    assert model.states.head[-1].weight.grad is not None
    assert model.path_cond.var_film.net[-1].weight.grad is not None

    # 검증 NLL 평가 루프(nan 없음 확인)
    parts = evaluate_nll_parts(model, exs, TrainConfig(batch_size=4, ext_weight=5.0), torch.device("cpu"))
    assert np.isfinite(parts["weighted"]) and np.isfinite(parts["path_ext"])
    assert "abrupt" not in parts

    # 저장·복원 및 생성, 사후 AbruptGuidedSampler 동작 확인
    ckpt = tmp_path / "model.pt"
    save_checkpoint(ckpt, model, extra={"feature_space": fs_reloaded.to_dict()})
    loaded, _ = load_checkpoint(ckpt, "cpu")
    loaded.eval()
    smp = loaded.sample(batch, n_samples=8, generator=torch.Generator().manual_seed(0))
    assert smp.shape == (8, len(exs), batch.query_time.shape[1])

    val_exs = [asm2.example(int(i), rng=None) for i in val_pos[:3]]
    guided = AbruptGuidedSampler(
        loaded, asm2.abrupt_clf, asm2.abrupt_ref, asm2, fs_reloaded,
        torch.device("cpu"), w=1.0, n_out=6, n_proposals=12, batch_size=2,
    )
    outs, diags = guided.sample(val_exs, [ex.strategy for ex in val_exs], seed=7, positions=val_pos[:3])
    assert len(outs) == 3 and outs[0].shape[0] == 6
    assert all(not d["failed"] for d in diags)
