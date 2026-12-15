"""예측 모델 학습(project_plan.md 5.2의 1단계). 연속값 generator는 --generator nf(ProFITi) | fm.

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
from ventflow.models import ModelConfig, build_model
from ventflow.models.training import TrainConfig, fit, load_checkpoint, save_checkpoint, write_report

NS = "datetime64[ns]"


TREAT_VARS = ("tx_sedation", "tx_vasopressor")  # data/treatments.py의 이력 관측 변수
# train --more-inputs 묶음 → 이력 변수(또는 정적 공변량). 고르지 않은 묶음의 변수는 이력에서 뺀다(예전 실행과 같은 입력).
MORE_INPUTS = {
    "labs": ("platelets", "bilirubin", "glucose"),  # observations.py(variables.py)
    "therapy": ("tx_fluid", "tx_vaso_dose", "tx_nmb"),  # data/therapy.py의 therapy_obs.parquet
    "urine": ("urine_output",),  # extra_inputs urine.parquet
    # 이탈 평가(extra_inputs weaning.parquet). 발관을 고려할 때 시행하므로 의사의 발관 의도가 입력에 드러난다
    # (처치 결정이 이력에 새어 들어가 발관·유지 조건 비교와 양성성이 약해진다). 따로 켜고 끄며 비교한다.
    "weaning": ("sbt_started", "sbt_success", "sbt_stopped", "sbt_deferred", "rsbi_deferred", "nif"),
    "body": (),  # 정적: weight_kg, height_cm(+ 기록 여부). extra_inputs body.parquet
}
BODY_STATIC = ("weight_kg", "height_cm", "weight_known", "height_known")


def load_fm_noise(path: str, out_vars: list[str]) -> dict:
    """fit_fm_noise.py가 쓴 모수 파일 → ModelConfig의 fm_noise_rho·fm_noise_ell·fm_noise_nugget(변수 번호 순).
    파일에 없는 변수(상태·사망 등 흐름 밖)는 ρ = 0, ℓ = 1e-3(사실상 독립), nugget이 없는 예전 파일은 η = 0."""
    full = json.loads(Path(path).read_text(encoding="utf-8"))
    d = full["vars"]
    get = lambda v, k, default: float(d[v].get(k, default)) if v in d else default  # noqa: E731
    out = {"fm_noise_rho": tuple(get(v, "rho", 0.0) for v in out_vars),
           "fm_noise_ell": tuple(get(v, "ell", 1e-3) for v in out_vars),
           "fm_noise_nugget": tuple(get(v, "nugget", 0.0) for v in out_vars)}
    x = full.get("cross")
    if x:  # 변수 간 상관 R: 파일의 변수 순서 → out_vars 순서(없는 변수는 단위 행)
        pos = {v: i for i, v in enumerate(x["vars"])}
        R = [[1.0 if a == b else (float(x["matrix"][pos[a]][pos[b]]) if a in pos and b in pos else 0.0)
              for b in out_vars] for a in out_vars]
        out.update(fm_noise_cross=tuple(r for row in R for r in row))
    return out


# 이탈 평가 itemid(MIMIC-IV) → (이력 변수, 값). 값이 "yesno"면 Yes 1·No 0, "mark"면 기록 자체를 1로.
# RSBI 수치 항목은 없고 'RSBI Deferred'(사유 문자열)만 있다. cuff leak 항목은 찾지 못했다(첫 추출).
WEANING_ITEMS = {224715: ("sbt_started", "yesno"), 224717: ("sbt_success", "yesno"), 224716: ("sbt_stopped", "mark"),
                 224833: ("sbt_deferred", "mark"), 224740: ("rsbi_deferred", "mark"), 224419: ("nif", "num")}


def weaning_obs(w: pd.DataFrame) -> pd.DataFrame:
    """이탈 평가 기록(extra_inputs weaning.parquet) → 이력 관측(WEANING_ITEMS). NIF는 부호 표기가 섞여 절댓값(cmH₂O),
    150 넘는 값은 버린다."""
    cols = ["stay_id", "var", "charttime", "available_time", "value"]
    if not len(w):
        return pd.DataFrame(columns=cols)
    num = pd.to_numeric(w.valuenum, errors="coerce").astype(float).abs()
    kind = w.itemid.map({k: v[1] for k, v in WEANING_ITEMS.items()})
    txt = w.value.astype(str).str.strip().str.lower()
    val = np.where(kind == "yesno", np.where(txt == "yes", 1.0, np.where(txt == "no", 0.0, np.nan)),
                   np.where(kind == "mark", 1.0, num))
    out = pd.DataFrame({"stay_id": w.stay_id, "var": w.itemid.map({k: v[0] for k, v in WEANING_ITEMS.items()}),
                        "charttime": w.charttime, "available_time": w.available_time, "value": val})
    ok = out["var"].notna() & np.isfinite(out.value) & ~((out["var"] == "nif") & (out.value > 150))
    return out[ok][cols]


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
    th_path = m2 / "therapy_case_hourly.npy"
    if th_path.exists():  # 처치 채널(data/therapy.py) [사례, 25, K], cases 순서. 조립(CaseAssembler)이 attrs로 읽는다
        arr = np.load(th_path, mmap_mode="r")
        if arr.shape[0] != len(cases):
            raise RuntimeError("therapy_case_hourly가 cases와 맞지 않습니다. ventflow.data.therapy를 다시 실행하세요.")
        from ventflow.data.therapy import SharedArray

        cases["therapy_idx"] = np.arange(len(cases))
        cases.attrs["therapy"] = SharedArray(arr)  # 행 접근마다 복사되지 않게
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
        attrs = dict(cases.attrs)
        cases = cases.iloc[pos].reset_index(drop=True)
        cases.attrs.update(attrs)  # 처치 채널 배열(therapy_idx가 가리킨다)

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
    # 추가 이력(train --more-inputs가 고른다): 처치 채널 이력, 소변량, 이탈 평가
    for f in (m2 / "therapy_obs.parquet", m2 / "extra" / "urine.parquet"):
        if f.exists():
            obs = pd.concat([obs, pd.read_parquet(f, filters=filt, columns=["stay_id", "var", "charttime",
                                                                             "available_time", "value"])],
                            ignore_index=True)
    if (m2 / "extra" / "weaning.parquet").exists():
        obs = pd.concat([obs, weaning_obs(pd.read_parquet(m2 / "extra" / "weaning.parquet", filters=filt))],
                        ignore_index=True)
    if (m2 / "extra" / "body.parquet").exists():
        stays = stays.merge(pd.read_parquet(m2 / "extra" / "body.parquet"), on="stay_id", how="left")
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
    ap = argparse.ArgumentParser(description="예측 모델 학습(NF·FM)")
    ap.add_argument("--run", default="profiti_base")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--strategy", action="store_true", help="전략 조건 기준선 p(Y|H,a)")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--resume", action="store_true",
                    help="outputs/<run>/checkpoint.pt에서 이어 학습한다(같은 인자로 다시 실행).")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=ModelConfig.dropout, help="모델 dropout 확률")
    ap.add_argument("--weight-decay", type=float, default=TrainConfig.weight_decay, help="AdamW weight decay")
    ap.add_argument("--history-drop", type=float, default=0.0, help="학습 중 이력 토큰 삭제 확률")
    ap.add_argument("--history-min-fraction", type=float, default=1.0,
                    help="학습 중 최근 이력에서 남길 토큰 비율의 하한")
    ap.add_argument("--ema-decay", type=float, default=0.0,
                    help="검증과 체크포인트에 사용할 EMA 계수. 0이면 끔")
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--lr-cosine", action="store_true",
                    help="학습률을 epochs에 걸쳐 cosine으로 줄이고 흐름 성분은 마지막 epoch를 쓴다(early stopping 없음)")
    ap.add_argument("--k", type=int, default=4, help="환자별 유지 사례 표집 수(2.3)")
    ap.add_argument("--max-queries", type=int, default=256)
    ap.add_argument("--max-history", type=int, default=1024)
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--flow-blocks", type=int, default=3)
    ap.add_argument("--enc-layers", type=int, default=ModelConfig.n_enc_layers,
                    help="이력 인코더 층 수(GraFITi는 그래프 층 수)")
    ap.add_argument("--history-encoder", choices=("transformer", "grafiti-original", "grafiti"),
                    default=ModelConfig.history_encoder,
                    help="조건 인코더(기본: Transformer). grafiti는 이전 실험의 이력 전용 그래프 버전이다.")
    ap.add_argument("--hist-time-enc", action="store_true",
                    help="이력 토큰에 측정 경과 시간의 Fourier encoding(sin/cos, 주기 24h/n)을 더한다. "
                         "기본은 log1p(경과 h)를 선형으로만 넣는다. --history-encoder transformer 또는 grafiti")
    ap.add_argument("--freeze-path-from", help="이 실행의 상태·처치 사슬을 복사해 고정한다")
    ap.add_argument("--flow-path-free", action="store_true",
                    help="연속값 generator가 t₀ 이후 상태·처치 경로를 조건으로 받지 않는다(학습과 생성 모두 '모름'). "
                         "결정은 첫 상태로 정해지므로, 실험 2 classifier guidance에서 결정이 분류기로만 들어가게 한다")
    ap.add_argument("--limit-patients", type=int, default=None)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--ext-weight", type=float, default=1.0,
                    help="발관 사례 손실 가중치. 결정은 첫 시각 상태로 정해지므로 가중은 p(a|H)만 바꾸고 결정별 경과 "
                         "p(Y|H,a)는 그대로 둔다. p(Y|H)에 쓰면 상태 제약 조건화는 그대로, 분류기 guidance는 기반의 "
                         "ext_weight로 분류기 odds를 보정한다(guidance/sampler.py)")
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
    ap.add_argument("--history-h", type=float, default=72.0,
                    help="이력 창(시간). 입실 뒤 이보다 짧으면 입실 이후만 쓴다. 72시간은 data/m2를 72시간 창으로 다시 추출해야 한다")
    ap.add_argument("--treat-inputs", action="store_true",
                    help="t₀ 이전 시간별 진정제·승압제 on/off를 이력 토큰으로(ventflow.data.treatments 필요)")
    ap.add_argument("--more-inputs", default=None,
                    help="추가 입력 묶음(쉼표로) 또는 all: " + ", ".join(MORE_INPUTS)
                         + ". labs 혈소판·빌리루빈·혈당, therapy 수액·승압제 용량·근이완제 이력, urine 소변량, "
                           "weaning SBT 시행·성공·중단·보류, RSBI 보류, NIF(발관 의도가 드러남), body 체중·키(정적)")
    ap.add_argument("--therapy-chain", action="store_true",
                    help="처치 사슬을 처치 채널(data/therapy.py: FiO₂·PEEP·환기기 설정·수액·승압제 용량·진정제·근이완제)로. "
                         "--treat-chain을 함께 켠다. 생성에서 채널마다 실제 처치로 고정할 수 있다(evaluate --fix-treat)")
    ap.add_argument("--treat-drop", type=float, default=0.0,
                    help="--therapy-chain: 학습 때 generator에 주는 처치를 사례마다 이 확률로 전부, 또 이 확률로 한 묶음만 "
                         "'모름'으로(처치 guidance evaluate --treat-w의 비교 조건). 권장 0.2")
    ap.add_argument("--therapy-film", action="store_true",
                    help="--therapy-chain + FM mix: k·k−1·k−2시 처치와 t₀ 대비 변화를 FM velocity 층마다 FiLM으로 넣는다")
    ap.add_argument("--treat-chain", action="store_true",
                    help="t₀ 이후 시간별 처치를 상태 경로 뒤에 생성하는 처치 사슬(strategy_v9). --treat-inputs를 함께 켠다")
    ap.add_argument("--generator", default="nf", choices=["nf", "fm"],
                    help="연속값 generator: nf(ProFITi 정규화 흐름) | fm(조건부 Flow Matching, models/fm.py)")
    ap.add_argument("--fm-layers", type=int, default=3, help="FM velocity 네트워크의 층 수(attn: self-attention 층, mix: pointwise 블록)")
    ap.add_argument("--fm-arch", default="attn", choices=["attn", "mix"],
                    help="FM velocity 구조(models/fm.py). attn: 질의 self-attention(예전, 측정 패턴을 볼 수 있음) | "
                         "mix: pointwise 중심 + 잔차 선형 mixing(측정 패턴이 생성값의 중심을 옮기지 못하게)")
    ap.add_argument("--fm-noise", default="iid", choices=["iid", "gp"],
                    help="FM base noise 공분산. iid: 단위 행렬 | gp: 같은 변수 질의끼리 사례 공통 + 시간 AR(1) 상관"
                         "(--fm-noise-params의 ρ·ℓ, models/fm.py)")
    ap.add_argument("--fm-noise-params", default=None,
                    help="--fm-noise gp의 모수 파일(python -m ventflow.fit_fm_noise가 쓴 fm_noise.json)")
    ap.add_argument("--fm-prior", default="none", choices=["none", "locf"],
                    help="FM base noise의 중심. none: N(0, I) | locf: 질의 변수의 마지막 관측값(anchor)을 중심으로")
    ap.add_argument("--fm-steps", type=int, default=16, help="FM 생성의 중점법 적분 단계 수")
    ap.add_argument("--cfg-drop", type=float, default=0.0,
                    help="classifier-free guidance 학습: 흐름 쪽 조건(전략·상태·처치 경로)을 통째로 뺄 확률(전략 조건 모델, NF·FM, 예 0.1)")
    ap.add_argument("--m1", default=str(PROJECT_ROOT / "data" / "m1"))
    ap.add_argument("--m2", default=str(PROJECT_ROOT / "data" / "m2"))
    args = ap.parse_args(argv)
    if args.history_encoder == "grafiti" and args.query_self_attn:
        ap.error("--history-encoder grafiti에는 독립 미래 질의가 필요하다.")
    if args.history_encoder == "grafiti-original" and args.hist_time_enc:
        ap.error("--hist-time-enc는 grafiti-original 인코더에 쓰지 않는다(시간 노드가 따로 있다).")
    if args.history_encoder == "grafiti-original" and args.query_self_attn:
        ap.error("--query-self-attn을 쓰려면 --history-encoder transformer를 지정한다.")
    if args.freeze_path_from:
        if not args.discrete_states or args.shared_state_encoder:
            ap.error("--freeze-path-from에는 전용 상태 인코더를 쓰는 이산 상태 사슬이 필요하다.")
        if (PROJECT_ROOT / "outputs" / args.freeze_path_from).resolve() == (PROJECT_ROOT / "outputs" / args.run).resolve():
            ap.error("--freeze-path-from과 --run에는 서로 다른 실행 이름을 사용한다.")
    for name in ("dropout", "history_drop", "ema_decay"):
        if not 0.0 <= getattr(args, name) < 1.0:
            ap.error(f"--{name.replace('_', '-')}는 [0, 1)이어야 한다.")
    if not 0.0 < args.history_min_fraction <= 1.0:
        ap.error("--history-min-fraction은 (0, 1]이어야 한다.")
    if not np.isfinite(args.weight_decay) or args.weight_decay < 0.0:
        ap.error("--weight-decay는 0 이상의 유한값이어야 한다.")
    if args.fm_prior != "none" and args.generator != "fm":
        ap.error("--fm-prior는 --generator fm에서만 쓴다.")
    if args.fm_noise == "gp" and (args.generator != "fm" or not args.fm_noise_params):
        ap.error("--fm-noise gp에는 --generator fm과 --fm-noise-params가 필요하다.")
    if args.cfg_drop > 0 and (not args.strategy or not args.discrete_states):
        ap.error("--cfg-drop은 --strategy --discrete-states에서만 쓴다.")
    if args.flow_path_free and (not args.discrete_states or args.strategy):
        ap.error("--flow-path-free는 결정 없이(--strategy 없이) 학습하는 --discrete-states 모델에서만 쓴다.")
    if args.therapy_chain:
        args.treat_chain = True
    if args.treat_chain:
        args.treat_inputs = True
        if not args.discrete_states:
            ap.error("--treat-chain에는 --discrete-states가 필요하다.")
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
    ckpt = out / "checkpoint.pt"  # epoch마다 덮어쓰고, model.pt를 쓴 뒤 지운다
    if ckpt.exists() and not args.resume:
        ap.error(f"이어 학습용 체크포인트가 남아 있습니다: {ckpt}. 이어 하려면 --resume, 새로 하려면 파일을 지우세요.")
    if args.resume and not ckpt.exists():
        ap.error(f"이어 학습할 체크포인트가 없습니다: {ckpt}")
    print(f"장치: {device}")

    t = time.time()
    print("자료 적재 중…", flush=True)
    cases, hourly, stays, obs, fio2, vent, text = load_inputs(Path(args.m1), Path(args.m2), args.limit_patients, args.seed)
    target_obs = build_target_obs(obs, fio2, vent, text)
    if args.treat_inputs:
        if not obs["var"].isin(TREAT_VARS).any():
            ap.error("처치 이력이 없습니다. 먼저 python -m ventflow.data.treatments 를 실행하세요.")
    else:
        obs = obs[~obs["var"].isin(TREAT_VARS)]
    if args.treat_chain and "tx_sedation_bits" not in cases:
        ap.error("처치 경로가 없습니다. 먼저 python -m ventflow.data.treatments 를 실행하세요.")
    more = ()
    if args.more_inputs:
        more = tuple(MORE_INPUTS) if args.more_inputs == "all" else tuple(v.strip() for v in args.more_inputs.split(","))
        if set(more) - set(MORE_INPUTS):
            ap.error(f"--more-inputs는 {', '.join(MORE_INPUTS)} 또는 all.")
    drop = [v for g, vs in MORE_INPUTS.items() if g not in more for v in vs]
    obs = obs[~obs["var"].isin(drop)]
    for g in more:
        if MORE_INPUTS[g] and not obs["var"].isin(MORE_INPUTS[g]).any():
            ap.error(f"--more-inputs {g}의 자료가 없습니다(ventflow.data.observations·extra_inputs·therapy를 먼저 실행).")
    if "body" in more and "weight_kg" not in stays:
        ap.error("--more-inputs body: data/m2/extra/body.parquet가 없습니다(extra_inputs --only body).")
    if args.therapy_chain and "therapy" not in cases.attrs:
        ap.error("처치 채널이 없습니다. 먼저 python -m ventflow.data.therapy 를 실행하세요.")
    if derived:  # 유도 지표를 이력 관측에 붙여 특성 공간(hist_vars, 중심/척도)에 넣는다
        from ventflow.features.derived import derived_obs

        d_obs = derived_obs(obs, target_obs, derived)
        obs = pd.concat([obs, d_obs], ignore_index=True)
        print("유도 지표 관측: " + ", ".join(f"{v} {n:,}" for v, n in d_obs["var"].value_counts().items()))
    train_stays = set(cases.loc[cases.split == "train", "stay_id"].tolist())
    fs = fit_feature_space(obs, target_obs, hourly, cases, stays, train_stays)
    fs.history_h = args.history_h
    if "body" in more:  # 정적 공변량을 늘리면 중심/척도도 다시 맞춘다
        from ventflow.features.dataset import refit_static

        fs.static_num = tuple(fs.static_num) + BODY_STATIC
        refit_static(fs, cases, stays)
    if args.therapy_chain:
        from ventflow.data.therapy import CHANNEL_NAMES

        fs.therapy = list(CHANNEL_NAMES)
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
        if args.abrupt_pre:
            from ventflow.features.dataset import fit_abrupt_pre

            fs.abrupt_pre = fit_abrupt_pre(asm, ref_pos, ("hr", "map", "spo2", "rr"), 6.0)
    print(f"입력 준비 {time.time() - t:.0f}s")

    val_pos = sample_cases(cases, "val", args.k, np.random.default_rng(args.seed + 1))
    val_rng = np.random.default_rng(args.seed + 2)
    from tqdm import tqdm

    val_examples = [asm.example(i, val_rng) for i in tqdm(val_pos, desc="검증 사례 조립", unit="사례")]

    ratios = []

    def train_examples(epoch: int):
        t1 = time.time()
        pos = sample_cases(cases, "train", args.k, np.random.default_rng(args.seed + 100 + epoch))
        rng = np.random.default_rng(args.seed + 10_000 + epoch)
        ex = [asm.example(i, rng) for i in tqdm(pos, desc=f"epoch {epoch + 1} 사례 조립", unit="사례", leave=False)]
        n_ext = int((cases.action.to_numpy()[pos] == 0).sum())
        ratios.append({"extubation": n_ext, "maintain": len(pos) - n_ext})
        print(f"  epoch {epoch + 1} 사례 {len(pos):,} (발관 {n_ext:,}) 조립 {time.time() - t1:.0f}s", flush=True)
        return ex

    cfg_model = ModelConfig(
        n_hist_vars=len(fs.hist_vars),
        n_out_vars=len(fs.out_vars),
        n_hist_feats=2,
        n_static=len(fs.static_num),
        static_cat_cardinalities=fs.cat_cardinalities(),
        n_strategies=2 if args.strategy else 0,
        d_model=args.d_model,
        n_enc_layers=args.enc_layers,
        dropout=args.dropout,
        n_flow_blocks=args.flow_blocks,
        query_self_attn=args.query_self_attn,
        history_encoder=args.history_encoder,
        hist_time_enc=args.hist_time_enc,
        grafiti_query_channels=(tuple(fs.hist_codes.get(var, len(fs.hist_vars) + index + 1)
                                      for index, var in enumerate(fs.out_vars))
                                if args.history_encoder == "grafiti-original" else ()),
        generator=args.generator,
        fm_layers=args.fm_layers,
        fm_arch=args.fm_arch,
        fm_prior=args.fm_prior,
        fm_noise=args.fm_noise,
        **(load_fm_noise(args.fm_noise_params, fs.out_vars) if args.fm_noise == "gp" else {}),
        fm_steps=args.fm_steps,
        cfg_drop=args.cfg_drop,
        flow_path_free=args.flow_path_free,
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
        if args.therapy_chain:
            from ventflow.data.therapy import SIZES

            from ventflow.data.therapy import GROUPS, channel_indices

            cfg_model.therapy_sizes = SIZES
            cfg_model.therapy_groups = tuple(channel_indices(g) for g in GROUPS)
            cfg_model.treat_drop = args.treat_drop
            cfg_model.therapy_film = args.therapy_film
    elif args.treat_drop or args.therapy_film:
        ap.error("--treat-drop·--therapy-film에는 --therapy-chain이 필요하다.")
    model = build_model(cfg_model)
    if args.freeze_path_from:
        source, source_extra = load_checkpoint(PROJECT_ROOT / "outputs" / args.freeze_path_from / "model.pt")
        source_cfg = source.cfg.to_dict()
        target_cfg = cfg_model.to_dict()
        # 사슬과 무관한 generator 조건 설정은 달라도 된다.
        diff = sorted(key for key in source_cfg if key not in ("history_encoder", "flow_path_free")
                      and source_cfg[key] != target_cfg[key])
        if source_cfg["treat_drop"] == target_cfg["treat_drop"] == 0.0 and "therapy_groups" in diff:
            diff.remove("therapy_groups")
        if diff:
            ap.error(f"고정할 체크포인트와 구조 설정이 다릅니다: {diff}")
        if FeatureSpace.from_dict(source_extra["feature_space"]).to_dict() != fs.to_dict():
            ap.error("고정할 체크포인트와 특성 공간이 다릅니다.")
        state = model.state_dict()
        state.update({key: value for key, value in source.state_dict().items() if model.component_of(key) == "path"})
        model.load_state_dict(state)
        del source
    cfg = TrainConfig(
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, patience=args.patience,
        max_queries=args.max_queries, max_history=args.max_history, seed=args.seed, ext_weight=args.ext_weight,
        abrupt_weight=args.abrupt_weight, lr_cosine=args.lr_cosine,
        weight_decay=args.weight_decay, ema_decay=args.ema_decay,
        history_drop=args.history_drop, history_min_fraction=args.history_min_fraction,
    )
    hist = fit(model, train_examples, val_examples, cfg, device, freeze_path=bool(args.freeze_path_from),
               checkpoint=ckpt, resume=args.resume)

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
        "therapy_chain": bool(args.therapy_chain),
        "treat_drop": args.treat_drop,
        "therapy_film": bool(args.therapy_film),
        "more_inputs": list(more),
        "history_h": args.history_h,
        "generator": args.generator,
        "history_encoder": args.history_encoder,
        "hist_time_enc": bool(args.hist_time_enc),
        "frozen_path_from": args.freeze_path_from,
        "fm_arch": args.fm_arch if args.generator == "fm" else None,
        "fm_prior": args.fm_prior if args.generator == "fm" else None,
        "fm_noise": ({"kind": args.fm_noise, "params": args.fm_noise_params,
                      "rho": dict(zip(fs.out_vars, cfg_model.fm_noise_rho)),
                      "ell": dict(zip(fs.out_vars, cfg_model.fm_noise_ell)),
                      "nugget": dict(zip(fs.out_vars, cfg_model.fm_noise_nugget)),
                      "cross": bool(cfg_model.fm_noise_cross)}
                     if args.fm_noise == "gp" else None),
        "cfg_drop": args.cfg_drop,
        "flow_path_free": args.flow_path_free,
        "ext_weight": args.ext_weight,
        "cases": {sp: int((cases.split == sp).sum()) for sp in ("train", "val", "test")},
        "val_sample": {"cases": len(val_examples), "extubation": int((cases.action.to_numpy()[val_pos] == 0).sum())},
        "train_epoch_ratio": ratios,
        "val_queries_per_case": {q: float(np.percentile(q_counts, q)) for q in (50, 90, 99)},
        "val_history_tokens_per_case": {q: float(np.percentile(h_counts, q)) for q in (50, 90, 99)},
        "limit_patients": args.limit_patients,
    }
    save_checkpoint(out / "model.pt", model, extra=extra)
    ckpt.unlink(missing_ok=True)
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
