"""ProFITi 학습(project_plan.md 5.2의 1단계).

    python -m ventflow.train --run profiti_base                 # p(Y | H)
    python -m ventflow.train --run profiti_strategy --strategy  # 전략 조건 기준선 p(Y | H, a) (5.5)
    python -m ventflow.train --run strategy_v3 --strategy --discrete-states  # support_state·death를 이산 상태 사슬로
    python -m ventflow.train --run smoke --limit-patients 300 --epochs 2   # 빠른 점검

입력: data/m1/(cases.parquet, raw/), data/m2/(obs_*.parquet, hourly_states.parquet, fio2_effective.parquet).
산출: outputs/<run>/model.pt, report.json. 화면에는 집계만 출력한다.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ventflow.config import seed_everything, select_device
from ventflow.config.settings import PROJECT_ROOT
from ventflow.data.support import truncate_at_extubation
from ventflow.features.dataset import (
    CaseAssembler,
    FeatureSpace,
    build_target_obs,
    fit_feature_space,
    prior_imv_episodes,
    sample_cases,
)
from ventflow.models import ProFITi, ProFITiConfig
from ventflow.models.training import TrainConfig, fit, save_checkpoint, write_report

NS = "datetime64[ns]"


TREAT_VARS = ("tx_sedation", "tx_vasopressor")  # data/treatments.py의 이력 관측 변수
from ventflow.data.sofa import CONTEXT_NUM_COLS, SOFA_SUBSCORES


def load_inputs(m1: Path, m2: Path, limit_patients: int | None, seed: int):
    cases = pd.read_parquet(m1 / "cases.parquet")
    for c in ("t0", "vent_start", "vent_end", "intime", "outtime", "death_time"):
        cases[c] = cases[c].astype(NS)
    tx_path = m2 / "treat_case_hourly.parquet"
    if tx_path.exists():  # 시간별 처치(ventflow.data.treatments): 사례 순서가 cases와 같아야 한다
        tx = pd.read_parquet(tx_path)
        same = len(tx) == len(cases) and (tx.stay_id.to_numpy() == cases.stay_id.to_numpy()).all() and (
            tx.t0.astype(NS).to_numpy() == cases.t0.to_numpy()).all()
        if not same:
            raise RuntimeError("treat_case_hourly가 cases와 맞지 않습니다. ventflow.data.treatments를 다시 실행하세요.")
        for v in TREAT_VARS:
            cases[f"{v}_bits"] = tx[f"{v}_bits"].to_numpy()
    ctx_path = m2 / "case_pre_context.parquet"
    if ctx_path.exists():  # 발관 전 SOFA subscore 및 삽관·재원 기간 맥락(ventflow.data.sofa)
        ctx = pd.read_parquet(ctx_path)
        same = len(ctx) == len(cases) and (ctx.stay_id.to_numpy() == cases.stay_id.to_numpy()).all() and (
            ctx.t0.astype(NS).to_numpy() == cases.t0.to_numpy()).all()
        if not same:
            raise RuntimeError("case_pre_context가 cases와 맞지 않습니다. ventflow.data.sofa를 다시 실행하세요.")
        for col in (*CONTEXT_NUM_COLS, "icu_los_h", "intub_elapsed_h", "cum_imv_h", "pre_intub_icu_h", "sofa_known"):
            if col in ctx.columns:
                cases[col] = ctx[col].to_numpy()
    hourly = pd.read_parquet(m2 / "hourly_states.parquet")
    if len(hourly) != len(cases) * 25:
        raise RuntimeError("hourly_states가 cases와 맞지 않습니다. ventflow.data.support를 다시 실행하세요.")
    if limit_patients:
        rng = np.random.default_rng(seed)
        keep = set()
        for sp in ("train", "val", "test"):
            subj = cases.loc[cases.split == sp, "subject_id"].unique()
            n = max(1, int(limit_patients * {"train": 0.7, "val": 0.15, "test": 0.15}[sp]))
            keep |= set(rng.choice(subj, size=min(n, len(subj)), replace=False).tolist())
        pos = np.flatnonzero(cases.subject_id.isin(keep).to_numpy())
        remap = -np.ones(len(cases), dtype=np.int64)
        remap[pos] = np.arange(len(pos))
        hourly = hourly[np.isin(hourly.case.to_numpy(), pos)].copy()
        hourly["case"] = remap[hourly.case.to_numpy()]
        cases = cases.iloc[pos].reset_index(drop=True)

    stays = pd.read_parquet(m1 / "raw" / "stays.parquet")
    stays["age"] = stays.age.astype(float)
    stay_ids = set(cases.stay_id.unique().tolist())
    filt = [("stay_id", "in", list(stay_ids))]
    obs = pd.concat(
        [pd.read_parquet(m2 / "obs_chart.parquet", filters=filt), pd.read_parquet(m2 / "obs_lab.parquet", filters=filt)],
        ignore_index=True,
    )
    if (m2 / "treat_obs.parquet").exists():  # 처치 이력 관측. 특성 공간에 넣을지는 train --treat-inputs가 정한다
        obs = pd.concat([obs, pd.read_parquet(m2 / "treat_obs.parquet", filters=filt)], ignore_index=True)
    if (m2 / "sofa_obs.parquet").exists():  # SOFA subscore 이력 관측. 특성 공간에 넣을지는 train --sofa-inputs가 정한다
        obs = pd.concat([obs, pd.read_parquet(m2 / "sofa_obs.parquet", filters=filt)], ignore_index=True)
    for c in ("charttime", "available_time"):
        obs[c] = obs[c].astype(NS)
    fio2 = pd.read_parquet(m2 / "fio2_effective.parquet", filters=filt)
    for c in ("charttime", "available_time"):
        fio2[c] = fio2[c].astype(NS)
    vent = pd.read_parquet(m1 / "raw" / "ventilation.parquet")
    vent = vent[vent.stay_id.isin(stay_ids)].copy()
    vent["starttime"], vent["endtime"] = vent.starttime.astype(NS), vent.endtime.astype(NS)
    cases["prior_imv_episodes"] = prior_imv_episodes(cases, vent)
    vent = truncate_at_extubation(vent, cases[cases.action == 0])
    text = pd.read_parquet(m2 / "obs_text.parquet", filters=filt)
    text["charttime"] = text.charttime.astype(NS)
    return cases, hourly, stays, obs, fio2, vent, text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="ProFITi 학습")
    ap.add_argument("--run", default="profiti_base")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--strategy", action="store_true", help="전략 조건 기준선 p(Y|H,a)")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--k", type=int, default=4, help="환자별 유지 사례 표집 수(2.3)")
    ap.add_argument("--max-queries", type=int, default=256)
    ap.add_argument("--max-history", type=int, default=1024)
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--flow-blocks", type=int, default=3)
    ap.add_argument("--limit-patients", type=int, default=None)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--ext-weight", type=float, default=1.0,
                    help="발관 사례 손실 가중치(전략 조건 모델 전용). p(Y|H)에 쓰면 관찰 분포가 바뀌어 guidance 전제가 깨진다")
    ap.add_argument("--discrete-states", action="store_true",
                    help="support_state·death를 흐름 대신 시간별 6상태 범주 사슬로 낸다(models/states.py)")
    ap.add_argument("--query-self-attn", action="store_true",
                    help="질의 decoder에서 질의끼리 self-attention(예전 방식). 기본은 끈다: 조건 h_k가 다른 질의"
                         "(측정 패턴)를 보지 않게(encoder.py 설명)")
    ap.add_argument("--path-arch", default="decoder", choices=["decoder", "ctx"],
                    help="상태 사슬 구조. ctx는 strategy_v3의 예전 구조(비교용)")
    ap.add_argument("--shared-state-encoder", action="store_true",
                    help="상태 사슬이 흐름과 이력 인코더를 공유(strategy_v3 방식). 기본은 전용 인코더 + 성분별 epoch 선택")
    ap.add_argument("--abrupt", action="store_true",
                    help="급변 점수 s를 조건으로(이력으로 s를 예측, 상태 사슬·연속 흐름이 s를 조건으로). --discrete-states 필요")
    ap.add_argument("--no-abrupt-film", action="store_true",
                    help="급변 점수를 흐름 조건에 시각별 FiLM으로 직접 넣지 않는다(strategy_v6 방식). 기본은 넣는다")
    ap.add_argument("--abrupt-vars", default=None,
                    help="급변 점수 변수(쉼표로). 기본은 features/abrupt.py의 VARS(hr,map,spo2,rr). v6 정의는 hr,map,spo2")
    ap.add_argument("--abrupt-weight", type=float, default=1.0,
                    help="급변 점수 항의 학습 가중(사례당 1항이라 1이면 거의 학습되지 않는다, strategy_v8)")
    ap.add_argument("--abrupt-pre", action="store_true",
                    help="급변 점수 예측기에 t₀ 이전 6시간 통계(HR·MAP·SpO₂·RR 평균·SD·측정 수)를 직접 넣는다(strategy_v8)")
    ap.add_argument("--derived-inputs", default=None,
                    help="유도 지표 이력 토큰(쉼표로, features/derived.py): pf_ratio,sf_ratio,rox,ve_corr,f_vt 또는 all")
    ap.add_argument("--treat-inputs", action="store_true",
                    help="t₀ 이전 시간별 진정제·승압제 on/off를 이력 토큰으로(ventflow.data.treatments 필요)")
    ap.add_argument("--treat-chain", action="store_true",
                    help="t₀ 이후 시간별 처치를 상태 경로 뒤에 생성하는 처치 사슬(strategy_v9). --treat-inputs를 함께 켠다")
    ap.add_argument("--generator", default="nf", choices=["nf", "fm"],
                    help="연속 생성기: nf(ProFITi 정규화 흐름) | fm(조건부 Flow Matching, models/fm.py)")
    ap.add_argument("--fm-layers", type=int, default=3, help="FM velocity 네트워크의 질의 self-attention 층 수")
    ap.add_argument("--fm-steps", type=int, default=16, help="FM 생성의 중점법 적분 단계 수")
    ap.add_argument("--cfg-drop", type=float, default=0.0,
                    help="classifier-free guidance 학습: 흐름 쪽 조건(전략·상태·처치 경로)을 통째로 뺄 확률(전략 조건 모델, NF·FM, 예 0.1)")
    ap.add_argument("--sofa-inputs", action="store_true",
                    help="발관 전 SOFA subscore 6종·총점·24h 변화량, 중환자실 입실 기간, 삽관 시간/지속시간 맥락을 입력에 추가(ventflow.data.sofa 필요)")
    ap.add_argument("--ext-boost", action="store_true",
                    help="발관 예측 보강: 질의별 직전 anchor·전략 직접 조건화 + StateDecoder 전략별 전용 head + 발관 가중치 보강(기본 ext_weight=5)")
    ap.add_argument("--abrupt-clf", action="store_true",
                    help="분포형 급변·악화 분류기(AbruptClassifierSuite)를 학습해 연속 급변 점수 역CDF 표집 + 변수별 강화 FiLM + 악화 위험 조건화 결합")
    ap.add_argument("--abrupt-clf-k", type=int, default=8,
                    help="--abrupt-clf 학습에 사용할 환자당 유지 사례 표집 수")
    ap.add_argument("--m1", default=str(PROJECT_ROOT / "data" / "m1"))
    ap.add_argument("--m2", default=str(PROJECT_ROOT / "data" / "m2"))
    args = ap.parse_args(argv)
    if args.abrupt_clf:
        args.abrupt = True
    if args.ext_boost:
        if not args.strategy or not args.discrete_states:
            ap.error("--ext-boost에는 --strategy --discrete-states가 필요합니다.")
        if args.ext_weight == 1.0:
            args.ext_weight = 5.0
    if args.cfg_drop > 0 and (not args.strategy or not args.discrete_states):
        ap.error("--cfg-drop은 --strategy --discrete-states에서만 쓴다.")
    if args.treat_chain:
        args.treat_inputs = True
        if not args.discrete_states:
            ap.error("--treat-chain에는 --discrete-states가 필요하다.")
    if args.ext_weight != 1.0 and not args.strategy:
        ap.error("--ext-weight는 --strategy(전략 조건 모델)에서만 쓴다. p(Y|H)는 관찰 분포를 그대로 학습해야 한다(5.2).")
    if args.ext_weight <= 0:
        ap.error("--ext-weight는 0보다 커야 한다.")
    if (args.abrupt_vars or args.abrupt_weight != 1.0 or args.abrupt_pre) and not args.abrupt:
        ap.error("--abrupt-vars·--abrupt-weight·--abrupt-pre에는 --abrupt가 필요하다.")
    if args.abrupt_weight <= 0:
        ap.error("--abrupt-weight는 0보다 커야 한다.")
    from ventflow.features.abrupt import VARS as ABRUPT_VARS
    from ventflow.features.derived import DERIVED

    abrupt_vars = tuple(v.strip() for v in args.abrupt_vars.split(",")) if args.abrupt_vars else ABRUPT_VARS
    if set(abrupt_vars) - set(ABRUPT_VARS):
        ap.error(f"--abrupt-vars는 {', '.join(ABRUPT_VARS)} 중에서 고른다.")
    derived = ()
    if args.derived_inputs:
        derived = DERIVED if args.derived_inputs == "all" else tuple(v.strip() for v in args.derived_inputs.split(","))
        if set(derived) - set(DERIVED):
            ap.error(f"--derived-inputs는 {', '.join(DERIVED)} 또는 all.")

    seed_everything(args.seed)
    device = select_device(args.device)
    out = PROJECT_ROOT / "outputs" / args.run
    out.mkdir(parents=True, exist_ok=True)
    print(f"장치: {device}")

    t = time.time()
    log_step = lambda msg: print(f"[{time.time() - t:5.1f}s] {msg}", flush=True)  # noqa: E731
    log_step("1/4 원자료(cases, obs, 처치, SOFA·삽관 맥락) 적재 중…")
    cases, hourly, stays, obs, fio2, vent, text = load_inputs(Path(args.m1), Path(args.m2), args.limit_patients, args.seed)
    log_step("2/4 목표 변수(build_target_obs) 조립 중…")
    target_obs = build_target_obs(obs, fio2, vent, text)
    if args.treat_inputs:
        if not obs["var"].isin(TREAT_VARS).any():
            ap.error("처치 이력이 없습니다. 먼저 python -m ventflow.data.treatments 를 실행하세요.")
    else:
        obs = obs[~obs["var"].isin(TREAT_VARS)]
    if args.treat_chain and "tx_sedation_bits" not in cases:
        ap.error("처치 경로가 없습니다. 먼저 python -m ventflow.data.treatments 를 실행하세요.")
    if args.sofa_inputs:
        if "sofa_total" not in cases.columns or not obs["var"].isin(SOFA_SUBSCORES).any():
            ap.error("SOFA·삽관 맥락 자료가 없습니다. 먼저 python -m ventflow.data.sofa 를 실행하세요.")
    else:
        obs = obs[~obs["var"].isin(SOFA_SUBSCORES)]
    if derived:  # 유도 지표를 이력 관측에 붙여 특성 공간(hist_vars, 중심/척도)에 넣는다
        from ventflow.features.derived import derived_obs

        d_obs = derived_obs(obs, target_obs, derived)
        obs = pd.concat([obs, d_obs], ignore_index=True)
        print("유도 지표 관측: " + ", ".join(f"{v} {n:,}" for v, n in d_obs["var"].value_counts().items()))
    train_stays = set(cases.loc[cases.split == "train", "stay_id"].tolist())
    log_step("3/4 특성 공간 정규화 및 CaseAssembler 인덱스 구성 중…")
    fs = fit_feature_space(obs, target_obs, hourly, cases, stays, train_stays, use_pre_context=args.sofa_inputs)
    asm = CaseAssembler(fs, obs, target_obs, hourly, cases, stays)
    asm.state_queries = not args.discrete_states  # 이산 사슬은 state_path로 배우므로 상태 질의가 필요 없다
    if args.abrupt:
        if not args.discrete_states:
            ap.error("--abrupt에는 --discrete-states가 필요하다.")
        from ventflow.features.dataset import fit_abrupt_reference

        t1 = time.time()
        ref_pos = sample_cases(cases, "train", args.k, np.random.default_rng(args.seed + 7))
        ref = fit_abrupt_reference(asm, ref_pos, variables=abrupt_vars)
        fs.abrupt = ref.to_dict()
        asm.abrupt_ref = ref
        print(f"급변 점수 기준({', '.join(abrupt_vars)}): 학습 분할 사례 {len(ref_pos):,}개, {time.time() - t1:.0f}s")
        if args.abrupt_pre and not args.abrupt_clf:
            from ventflow.features.dataset import fit_abrupt_pre

            fs.abrupt_pre = fit_abrupt_pre(asm, ref_pos, ("hr", "map", "spo2", "rr"), 6.0)
        if args.abrupt_clf:
            import base64
            from ventflow.guidance.abrupt_classifier import AbruptClassifierSuite, evaluate_suite

            t_clf = time.time()
            log_step("4/4 분포형 급변·악화 분류기 적합 시작…")
            clf_pos = sample_cases(cases, "train", args.abrupt_clf_k, np.random.default_rng(args.seed + 11))
            suite = AbruptClassifierSuite.fit(
                asm, clf_pos, n_folds=5, n_seeds=3, seed=args.seed, include_context=("sofa_total" in cases.columns)
            )
            fs.abrupt_clf_b64 = base64.b64encode(suite.to_bytes()).decode("ascii")
            asm.abrupt_clf = suite  # train 분할 사례는 OOF 예측을, val/test 사례는 앙상블 예측을 반환
            val_preview = evaluate_suite(suite, asm, sample_cases(cases, "val", args.k, np.random.default_rng(args.seed + 1)),
                                         n_boot=0, seed=args.seed)
            print(f"분포형 급변·악화 분류기 적합 완료 ({len(clf_pos):,}개 학습 사례, {time.time() - t_clf:.0f}s)")
            print("  검증 급변 분류기 요약:", json.dumps(val_preview["abrupt"], ensure_ascii=False))
            print("  검증 악화 분류기 요약:", json.dumps(val_preview["events"], ensure_ascii=False))
    print(f"입력 준비 {time.time() - t:.0f}s")

    val_pos = sample_cases(cases, "val", args.k, np.random.default_rng(args.seed + 1))
    val_rng = np.random.default_rng(args.seed + 2)
    from tqdm import tqdm

    asm.prewarm_clf(val_pos)
    val_examples = [asm.example(i, val_rng) for i in tqdm(val_pos, desc="검증 사례 조립", unit="사례")]

    ratios = []

    def train_examples(epoch: int):
        t1 = time.time()
        pos = sample_cases(cases, "train", args.k, np.random.default_rng(args.seed + 100 + epoch))
        rng = np.random.default_rng(args.seed + 10_000 + epoch)
        asm.prewarm_clf(pos)
        ex = [asm.example(i, rng) for i in tqdm(pos, desc=f"epoch {epoch + 1} 사례 조립", unit="사례", leave=False)]
        n_ext = int((cases.action.to_numpy()[pos] == 0).sum())
        ratios.append({"extubation": n_ext, "maintain": len(pos) - n_ext})
        print(f"  epoch {epoch + 1} 사례 {len(pos):,} (발관 {n_ext:,}) 조립 {time.time() - t1:.0f}s", flush=True)
        return ex

    cfg_model = ProFITiConfig(
        n_hist_vars=len(fs.hist_vars),
        n_out_vars=len(fs.out_vars),
        n_hist_feats=2,
        n_static=len(fs.static_num),
        static_cat_cardinalities=fs.cat_cardinalities(),
        n_strategies=2 if args.strategy else 0,
        d_model=args.d_model,
        n_flow_blocks=args.flow_blocks,
        query_self_attn=args.query_self_attn,
        generator=args.generator,
        fm_layers=args.fm_layers,
        fm_steps=args.fm_steps,
        cfg_drop=args.cfg_drop,
    )
    if args.discrete_states:
        ss = fs.out_scalers["support_state"]
        cfg_model.discrete_states = True
        cfg_model.ss_var, cfg_model.death_var = fs.out_codes["support_state"], fs.out_codes["death"]
        cfg_model.ss_center, cfg_model.ss_scale = float(ss.center), float(ss.scale)
        cfg_model.path_arch = args.path_arch
        cfg_model.state_encoder = not args.shared_state_encoder
        cfg_model.abrupt_cond = args.abrupt
        cfg_model.abrupt_film = args.abrupt and not args.no_abrupt_film
        cfg_model.abrupt_pre_dim = 5 * len(fs.abrupt_pre["vars"]) if fs.abrupt_pre else 0
        cfg_model.treat_chain = args.treat_chain
        cfg_model.query_anchor_cond = bool(args.ext_boost)
        cfg_model.strategy_heads = bool(args.ext_boost)
        if args.abrupt_clf:
            from ventflow.guidance.abrupt_classifier import CLF_FEAT_DIM, KNOTS

            cfg_model.clf_cond_dim = CLF_FEAT_DIM
            cfg_model.abrupt_clf_bins = len(KNOTS) - 1
            cfg_model.abrupt_var_film = not args.no_abrupt_film
    model = ProFITi(cfg_model)
    cfg = TrainConfig(
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, patience=args.patience,
        max_queries=args.max_queries, max_history=args.max_history, seed=args.seed, ext_weight=args.ext_weight,
        abrupt_weight=args.abrupt_weight,
    )
    hist = fit(model, train_examples, val_examples, cfg, device)

    q_counts = [len(e.query_time) for e in val_examples]
    h_counts = [len(e.hist_var) for e in val_examples]
    extra = {
        "feature_space": fs.to_dict(),
        "strategy_conditioned": args.strategy,
        "discrete_states": args.discrete_states,
        "abrupt_cond": args.abrupt,
        "abrupt_film": bool(args.abrupt and not args.no_abrupt_film),
        "abrupt_vars": list(abrupt_vars) if args.abrupt else None,
        "abrupt_weight": args.abrupt_weight,
        "abrupt_pre": bool(fs.abrupt_pre),
        "derived_inputs": list(derived),
        "treat_inputs": bool(args.treat_inputs),
        "treat_chain": bool(args.treat_chain),
        "sofa_inputs": bool(args.sofa_inputs),
        "ext_boost": bool(args.ext_boost),
        "abrupt_clf": bool(args.abrupt_clf),
        "generator": args.generator,
        "cfg_drop": args.cfg_drop,
        "cases": {sp: int((cases.split == sp).sum()) for sp in ("train", "val", "test")},
        "val_sample": {"cases": len(val_examples), "extubation": int((cases.action.to_numpy()[val_pos] == 0).sum())},
        "train_epoch_ratio": ratios,
        "val_queries_per_case": {q: float(np.percentile(q_counts, q)) for q in (50, 90, 99)},
        "val_history_tokens_per_case": {q: float(np.percentile(h_counts, q)) for q in (50, 90, 99)},
        "limit_patients": args.limit_patients,
    }
    save_checkpoint(out / "model.pt", model, extra=extra)
    write_report(out / "report.json", hist, cfg, device, extra={k: v for k, v in extra.items() if k != "feature_space"})
    print(json.dumps({k: hist[k] for k in ("best_epoch", "best_val_nll", "best_val_nll_unweighted",
                                          "best_val_nll_extubation", "best_val_nll_maintain",
                                          "best_val_nll_path", "best_val_nll_flow",
                                          "best_epoch_path", "best_epoch_flow", "best_val_nll_abrupt") if k in hist},
                     ensure_ascii=False))
    print(f"저장: {out / 'model.pt'}, {out / 'report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
